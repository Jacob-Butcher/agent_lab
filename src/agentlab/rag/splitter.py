"""Markdown 切块：先保护代码/表格，再按标题分层，以近似 token 与句子边界打包。

设计要点：
- 代码块与表格在标题切分前替换为占位符，避免代码中的 ``#`` 被误判为标题；
- 正文按句子原子打包，块大小用近似 LLM token 计量而不是字符数；
- ``CHUNKER_VERSION`` 参与 ``chunker_hash``，算法/尺寸/重叠变化都会改变哈希，
  使增量入库能识别出旧切块需要重新嵌入。
"""

import hashlib
import re
import secrets
from dataclasses import dataclass
from typing import Literal

from langchain_text_splitters import MarkdownHeaderTextSplitter

from agentlab.core.models import Chunk

DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 80
CHUNKER_VERSION = "sentence-v4"

# 近似 token 计量：CJK/全角标点 1 个，ASCII 字母数字下划线串约 4 字符 1 个，其他非空白符号 1 个
_TOKEN_RE = re.compile(r"[㐀-鿿＀-￯]|[A-Za-z0-9_]+|\S")
_ASCII_RUN_RE = re.compile(r"[A-Za-z0-9_]+")
# 围栏代码块：允许 0 个或多个缩进（列表项内常见），支持 ``` 与 ~~~，
# 闭合围栏必须与开启围栏同字符同长度。
_FENCE_RE = re.compile(
    r"^[ \t]*(?P<fence>`{3,}|~{3,})[^\n]*\n.*?^[ \t]*(?P=fence)[ \t]*$",
    re.DOTALL | re.MULTILINE,
)
# Markdown 表格：至少两行，去掉缩进后以 ``|`` 开头且以 ``|`` 结尾
_TABLE_RE = re.compile(r"^[ \t]*\|.*\|[ \t]*(?:\n[ \t]*\|.*\|[ \t]*)+$", re.MULTILINE)
# 句子边界：中文句末标点总是断开；英文 ! ? . 仅在空白/结尾前断开，
# 避免把 spring.transaction、3.14、URL 中点号当成句末。
_SENTENCE_END_RE = re.compile(
    r"[。！？；;][”’」』）)】]*"
    r"|[!?][”’」』）)】]*(?=\s|$)"
    r"|\.[”’」』）)】]*(?=\s|$)"
    r"|\n"
)
_CLAUSE_DELIMS = ("，", ",", "：", ":", "、")
_SAFE_DELIMS = ("/", ".", "_", "-")
# 列表项行需要保留换行边界；其余单换行视为 PDF/排版产生的软换行。
_LIST_LINE_RE = re.compile(
    r"^\s*(?:[-*+]\s+|\d+[.)]\s+|[•·◦▪▫‣●○■□]\s*)"
)
# 「第 N 页 / 幻灯片 N」页标记行：用于把跨页句子从上一页搬到下一页。
_PAGE_MARKER_SPLIT = re.compile(
    r"(?m)(^##\s+(?:第\s*\d+\s*页|幻灯片\s*\d+)\s*$)"
)
_TERMINAL_CHARS = "。！？!?；;"
_CLOSING_CHARS = "”’」』）)]】"


def _token_cost(piece: str) -> int:
    """单个正则匹配片的 token 估算值。"""
    if _ASCII_RUN_RE.fullmatch(piece):
        return max(1, (len(piece) + 3) // 4)
    return 1


def count_tokens(text: str) -> int:
    """近似估算 LLM token 数，不依赖网络或 tiktoken，保证离线与测试可复现。

    CJK 字符与全角标点各计 1；ASCII 字母/数字/下划线连写按每 4 字符 1 个、
    至少 1 个计；其他非空白符号各计 1；空白不计。
    """
    return sum(_token_cost(match.group(0)) for match in _TOKEN_RE.finditer(text))


def _normalize_newlines(text: str) -> str:
    """统一 CRLF/CR 为 LF，保证编辑器保存与文件读取得到一致的切块与哈希。"""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def chunker_hash(text: str, chunk_size: int, chunk_overlap: int) -> str:
    """计算切块器指纹。

    版本号、块大小、重叠都进入哈希：只要切块算法或参数变化，哈希就会改变，
    增量入库据此判断旧切块已过期并重新嵌入，避免新旧粒度混在同一索引里。
    换行先归一化，避免 CRLF 与 LF 仅因编辑器差异触发无意义重建。
    """
    payload = (
        f"{CHUNKER_VERSION}|{chunk_size}|{chunk_overlap}|"
        f"{_normalize_newlines(text)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _Atom:
    """切块的最小不可分单元：kind 区分正文、代码与表格。"""

    kind: Literal["text", "code", "table"]
    text: str
    tokens: int


def _has_content(text: str) -> bool:
    """是否含有字母/数字/CJK 等实质字符（用于丢弃纯空白或纯标点）。"""
    return any(ch.isalnum() for ch in text)


def _collect_blocks(
    text: str, nonce: str
) -> tuple[str, dict[int, tuple[str, str, str]], re.Pattern[str]]:
    """把围栏代码与表格替换为占位符，返回替换后文本、块字典与占位符正则。

    占位符带每次调用随机生成的 nonce，避免正文中恰好出现 ``@@...@@`` 时被误认
    为块。先提取代码块再扫描表格：代码内部可能含 ``|``，保护后不会被表格正则
    误吞。
    """
    blocks: dict[int, tuple[str, str, str]] = {}
    # 只保留一个捕获组：str.split 会把每个捕获组都作为独立片段返回，
    # 多一个编号组就会把块编号混进正文。编号由占位符字符串自身解析。
    placeholder_re = re.compile(rf"(@@{nonce}_\d+@@)")

    def replace(match: re.Match[str], kind: str) -> str:
        raw = match.group(0)
        lang = ""
        if kind == "code":
            first_line = raw.split("\n", 1)[0].strip()
            fence = match.group("fence")
            lang = first_line[len(fence) :].strip()
        index = len(blocks)
        blocks[index] = (kind, raw, lang)
        return f"@@{nonce}_{index}@@"

    text = _FENCE_RE.sub(lambda m: replace(m, "code"), text)
    text = _TABLE_RE.sub(lambda m: replace(m, "table"), text)
    return text, blocks, placeholder_re


def _ends_with_terminal(text: str) -> bool:
    """判断文本是否以句末标点（可带右引号/括号）结束。"""
    stripped = text.rstrip()
    if not stripped:
        return True
    if stripped[-1] in _TERMINAL_CHARS or stripped[-1] == ".":
        return True
    if stripped[-1] in _CLOSING_CHARS and len(stripped) > 1:
        return stripped[-2] in _TERMINAL_CHARS or stripped[-2] == "."
    return False


def _find_prose_line(
    lines: list[str], placeholder_re: re.Pattern[str]
) -> int | None:
    """返回第一行真正的正文/引用行（跳过空行、标题行与代码/表格占位符）。"""
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^#{1,6}\s+", stripped):
            continue
        if placeholder_re.fullmatch(stripped):
            continue
        return index
    return None


def _has_list_line(lines: list[str]) -> bool:
    """判断文本行中是否包含列表项，列表页不应被跨页搬运打乱。"""
    return any(_LIST_LINE_RE.match(line.strip()) for line in lines if line.strip())


def _starts_with_heading(content: str) -> bool:
    """内容的第一条有效行是否为 Markdown 标题。"""
    for line in content.split("\n"):
        stripped = line.strip()
        if stripped:
            return bool(re.match(r"^#{1,6}\s+", stripped))
    return False


def _split_trailing_incomplete(
    content: str,
    placeholder_re: re.Pattern[str],
    chunk_size: int,
    *,
    allow_initiate: bool,
    has_pending: bool,
) -> tuple[str, str]:
    """把页尾不完整的句子从 content 中切出，供搬运到下一页。

    只要能在句末标点处切开就搬（列表/标题/代码块不搬）；整页没有任何句末
    标点时，仅在「已有待续句」或「下一页没有标题、允许新起续句」时搬运，
    避免把无句号的独立幻灯片/列表整页挪走。
    """
    if not content.strip() or _ends_with_terminal(content):
        return content, ""
    lines = content.split("\n")
    prose_index = _find_prose_line(lines, placeholder_re)
    prose = lines[prose_index:] if prose_index is not None else []
    # 列表页整体保留：不把列表的一部分搬到下一页，也不因列表后的句子拆散它。
    if _has_list_line(prose):
        return content, ""
    last_end: int | None = None
    for match in re.finditer(r"[。！？!?；;][”’」』）)]*|\.(?=\s|$)", content):
        last_end = match.end()
    if last_end is not None:
        carry = content[last_end:]
        if not carry.strip() or count_tokens(carry) > chunk_size:
            return content, ""
        if placeholder_re.search(carry) or re.search(r"(?m)^#{1,6}\s+", carry):
            return content, ""
        return content[:last_end], carry

    # 整页没有句末标点：仅在续句链中，或下一页没有标题且正文是单行时，才新起续句。
    if not has_pending:
        if not allow_initiate or len([line for line in prose if line.strip()]) > 1:
            return content, ""
    if placeholder_re.search(content):
        return content, ""
    if prose_index is None:
        return content, ""
    carry = "\n".join(prose).strip()
    if not carry or count_tokens(carry) > chunk_size:
        return content, ""
    if re.search(r"(?m)^#{1,6}\s+", carry):
        return content, ""
    return "\n".join(lines[:prose_index]), carry


def _inject_carry(
    content: str, carry: str, placeholder_re: re.Pattern[str]
) -> str:
    """把上一页的残缺句子插到本页第一条正文前。

    跳过页标题与开头的表格/代码占位符，确保续句紧邻本页的后续正文；若本页
    没有正文（空页或只有块），则不改动，由调用方继续向下一页传递。
    """
    lines = content.split("\n")
    index = _find_prose_line(lines, placeholder_re)
    if index is None:
        return content
    lines.insert(index, carry.strip())
    return "\n".join(lines)


def _carry_page_breaks(
    text: str, placeholder_re: re.Pattern[str], chunk_size: int
) -> str:
    """把跨页句子的「前半句」搬到下一页开头，避免生成半句分块。

    PDF/PPT 的每页文本在 Markdown 中由 ``## 第 N 页`` / ``## 幻灯片 N`` 标记。
    若上一页最后一个句子没有句末标点，就把该残缺句移到下一页正文前，使完整
    句子落在同一页内再切块。只处理页标记之间的正文，不跨普通标题。
    """
    parts = _PAGE_MARKER_SPLIT.split(text)
    if len(parts) < 3:
        return text
    result = [parts[0]]
    carry = ""
    for index in range(1, len(parts), 2):
        header = parts[index]
        content = parts[index + 1]
        is_last = index + 2 >= len(parts)
        content_lines = content.split("\n")
        prose_index = _find_prose_line(content_lines, placeholder_re)
        page_has_prose = prose_index is not None
        page_has_list = page_has_prose and _has_list_line(content_lines[prose_index:])
        carried = False
        # 列表页保持原样，待续句跳过它传给下一页，避免打乱列表、丢掉页码。
        if carry and page_has_prose and not page_has_list:
            content = _inject_carry(content, carry, placeholder_re)
            carried = True
            carry = ""
        next_content = parts[index + 3] if index + 3 < len(parts) else ""
        allow_initiate = not _starts_with_heading(next_content)
        if not is_last and page_has_prose and not (carry and page_has_list):
            content, new_carry = _split_trailing_incomplete(
                content,
                placeholder_re,
                chunk_size,
                allow_initiate=allow_initiate,
                has_pending=carried,
            )
            # 本页没有正文时不改动 carry，保证空页/纯块页/列表页不打断续句链。
            carry = new_carry if carried else (new_carry if new_carry else carry)
        if is_last and carry:
            # 文档最后一页没有可接的正文：至少保留待续内容，避免文本丢失。
            content = content.rstrip() + "\n" + carry.strip() + "\n"
            carry = ""
        # 页标记必须独占一行，否则 MarkdownHeaderTextSplitter 不会识别。
        result.append("\n" + header + "\n" + content.lstrip("\n"))
    return "".join(result)


def _window_end(text: str, limit: int, start: int = 0) -> int:
    """从 start 起返回累计 token 不超过 limit 的最大绝对字符下标。

    返回原字符串下标而非切片，避免对超长文本反复复制尾部（否则整体退化为
    O(n²)，大文件会长时间阻塞事件循环）。
    """
    total = 0
    for match in _TOKEN_RE.finditer(text, start):
        cost = _token_cost(match.group(0))
        if total + cost > limit:
            if match.start() == start:
                # 单个超长 ASCII 串：按约 4 字符 1 token 退化为字符硬切
                return start + min(len(match.group(0)), max(1, limit * 4))
            return match.start()
        total += cost
    return len(text)


def _choose_cut(window: str) -> int:
    """在窗口内选择切点，返回切点前应保留的字符数。

    降级顺序：尾部 40% 的句内标点 → 尾部空白 → 尾部安全 ASCII 分隔符 → 硬切。
    只接受窗口后 40% 的边界，避免在极早的逗号处切出碎片；优先在空白/分隔符
    处断开，避免把一个 ASCII 词从中间切断。确实没有边界时才硬切。
    """
    floor = int(len(window) * 0.6)
    clause_cuts = [
        pos + 1 for delim in _CLAUSE_DELIMS if (pos := window.rfind(delim, floor)) > 0
    ]
    if clause_cuts:
        return max(clause_cuts)
    for ch in (" ", "\t", "\n"):
        pos = window.rfind(ch, floor)
        if pos > 0:
            return pos
    safe_cuts = [
        pos + 1 for delim in _SAFE_DELIMS if (pos := window.rfind(delim, floor)) > 0
    ]
    if safe_cuts:
        return max(safe_cuts)
    return len(window)


def _split_oversized(text: str, limit: int) -> list[str]:
    """把超长正文原子按降级顺序切成若干不超过 limit 的片段。

    使用绝对下标推进，不复制剩余字符串；配合 ``_window_end`` 的增量扫描，
    超长无标点文本保持近似线性时间。
    """
    parts: list[str] = []
    pos = 0
    length = len(text)
    while pos < length:
        while pos < length and text[pos].isspace():
            pos += 1
        if pos >= length:
            break
        end = _window_end(text, limit, pos)
        if end >= length:
            parts.append(text[pos:].strip())
            break
        window = text[pos:end]
        cut = min(max(_choose_cut(window), 1), len(window))
        piece = window[:cut].rstrip()
        if not piece:
            piece = window
            cut = len(window)
        parts.append(piece)
        pos += cut
    return [part for part in parts if part]


def _sentences(text: str):
    """按句末标点/换行产出句子片段，标点保留在片段内。"""
    start = 0
    for match in _SENTENCE_END_RE.finditer(text):
        end = match.end()
        piece = text[start:end]
        if piece.strip():
            yield piece
        start = end
    tail = text[start:]
    if tail.strip():
        yield tail


def _merge_soft_wraps(paragraph: str) -> str:
    """合并段落内的单换行（PDF 硬换行），但保留列表项各自的换行边界。

    PDF/PPT 抽取常按视觉行插入 ``\\n``，若直接当句子边界会把完整句子切开。
    这里先把同一段中的软换行替换为空格，再交给句子标点切分。
    """
    merged: list[str] = []
    for line in paragraph.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if merged and not _LIST_LINE_RE.match(stripped):
            merged[-1] = f"{merged[-1]} {stripped}"
        else:
            merged.append(stripped)
    return "\n".join(merged)


def _prose_segments(text: str):
    """按空行分段并合并段内软换行，产出可用于句子切分的段落。"""
    for paragraph in re.split(r"\n\s*\n", text):
        merged = _merge_soft_wraps(paragraph)
        if merged.strip():
            yield merged


def _text_atoms(text: str, chunk_size: int) -> list[_Atom]:
    """把一段正文切成句子原子；超长句子再走降级切分。"""
    atoms: list[_Atom] = []
    for paragraph in _prose_segments(text):
        for raw in _sentences(paragraph):
            sentence = raw.strip()
            if not sentence or not _has_content(sentence):
                continue
            tokens = count_tokens(sentence)
            if tokens <= chunk_size:
                atoms.append(_Atom("text", sentence, tokens))
                continue
            for part in _split_oversized(sentence, chunk_size):
                part = part.strip()
                if part and _has_content(part):
                    atoms.append(_Atom("text", part, count_tokens(part)))
    return atoms


def _section_atoms(
    content: str,
    blocks: dict[int, tuple[str, str, str]],
    chunk_size: int,
    placeholder_re: re.Pattern[str],
) -> list[_Atom]:
    """把一个小节内容拆成正文、代码、表格原子；无法识别的占位符按正文处理。"""
    atoms: list[_Atom] = []
    for piece in placeholder_re.split(content):
        if not piece:
            continue
        placeholder = placeholder_re.fullmatch(piece)
        if placeholder:
            index = int(placeholder.group(1)[:-2].rsplit("_", 1)[1])
            if index in blocks:
                kind, raw, _lang = blocks[index]
                atoms.append(_Atom(kind, raw, count_tokens(raw)))
                continue
        atoms.extend(_text_atoms(piece, chunk_size))
    return atoms


def _split_code_block(raw: str, chunk_size: int) -> list[str]:
    """超长代码块按原始围栏分组，每组重新包上同语言、同字符的闭合围栏。"""
    lines = raw.splitlines()
    body = lines[1:-1] if len(lines) >= 2 else lines
    open_fence = lines[0].strip() if lines else "```"
    fence_match = re.match(r"(`{3,}|~{3,})", open_fence)
    close_fence = fence_match.group(1) if fence_match else "```"

    def wrap(body_text: str) -> str:
        return f"{open_fence}\n{body_text}\n{close_fence}"

    body_limit = max(1, chunk_size - count_tokens(wrap("")))
    pieces: list[str] = []
    current: list[str] = []
    for line in body:
        if current and count_tokens("\n".join([*current, line])) > body_limit:
            pieces.append("\n".join(current))
            current = []
        if count_tokens(line) <= body_limit:
            current.append(line)
            continue
        # 单行本身就超限：先冲刷缓冲区，再把这一行按 token 硬切
        if current:
            pieces.append("\n".join(current))
            current = []
        pieces.extend(_split_oversized(line, body_limit))
    if current:
        pieces.append("\n".join(current))
    if not pieces:
        pieces = [""]
    return [wrap(piece) for piece in pieces]


def _is_table_separator(row: str) -> bool:
    """判断是否为 Markdown 表格的分隔行（如 ``| --- | :---: |``）。"""
    stripped = row.strip()
    return (
        bool(stripped)
        and "|" in stripped
        and "-" in stripped
        and all(ch in "|-: \t" for ch in stripped)
    )


def _split_table_block(raw: str, chunk_size: int) -> list[str]:
    """超长表格按表头分组，每组重复表头（首行 + 分隔行）。

    单行本身过宽时保留整行不拆分，避免把单元格从中间截断。
    """
    lines = [line for line in raw.splitlines() if line.strip()]
    header: list[str] = []
    rows = lines
    if lines:
        header = [lines[0]]
        rows = lines[1:]
        if rows and _is_table_separator(rows[0]):
            header.append(rows[0])
            rows = rows[1:]
    header_text = "\n".join(header)
    header_tokens = count_tokens(header_text)
    groups: list[str] = []
    current: list[str] = []
    current_tokens = header_tokens
    for row in rows:
        row_tokens = count_tokens(row)
        if current and current_tokens + row_tokens > chunk_size:
            groups.append("\n".join([*header, *current]))
            current = []
            current_tokens = header_tokens
        current.append(row)
        current_tokens += row_tokens
    if current:
        groups.append("\n".join([*header, *current]))
    if not groups:
        groups = [header_text]
    return groups


def _block_chunks(atom: _Atom, chunk_size: int) -> list[str]:
    """代码/表格原子：能放下就独占一块，否则走各自的分组策略。"""
    if atom.tokens <= chunk_size:
        return [atom.text]
    if atom.kind == "code":
        return _split_code_block(atom.text, chunk_size)
    return _split_table_block(atom.text, chunk_size)


def _pack_text(
    atoms: list[_Atom], chunk_size: int, chunk_overlap: int
) -> list[list[_Atom]]:
    """贪心打包正文原子，溢出时以完整句子做重叠。"""
    results: list[list[_Atom]] = []
    current: list[_Atom] = []
    current_tokens = 0
    for atom in atoms:
        if current and current_tokens + atom.tokens > chunk_size:
            results.append(current)
            # 只取完整尾句做重叠；最后一句本身超过重叠预算时不重叠
            overlap: list[_Atom] = []
            overlap_tokens = 0
            if atom.tokens <= chunk_size:
                for previous in reversed(current):
                    if overlap_tokens + previous.tokens > chunk_overlap:
                        break
                    if overlap_tokens + previous.tokens + atom.tokens > chunk_size:
                        break
                    overlap.insert(0, previous)
                    overlap_tokens += previous.tokens
            current = overlap
            current_tokens = overlap_tokens
        current.append(atom)
        current_tokens += atom.tokens
    if current:
        results.append(current)
    return results


def split_markdown(
    text: str,
    doc_id: str,
    title: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[Chunk, ...]:
    """按标题分层、按句子边界与近似 token 打包 Markdown 切块。

    标题层级会拼接进 ``heading``；代码块与表格始终独立成块，不与正文混排。
    """
    text = _normalize_newlines(text)
    protected, blocks, placeholder_re = _collect_blocks(text, secrets.token_hex(8))
    protected = _carry_page_breaks(protected, placeholder_re, chunk_size)
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")]
    )
    chunks: list[Chunk] = []

    def emit(content: str, heading: str) -> None:
        content = content.strip()
        if not content or not _has_content(content):
            return
        chunks.append(
            Chunk(
                doc_id=doc_id,
                chunk_index=len(chunks),
                title=title,
                heading=heading,
                content=content,
            )
        )

    for section in header_splitter.split_text(protected):
        heading = " / ".join(
            section.metadata[key]
            for key in ("h1", "h2", "h3")
            if section.metadata.get(key)
        )
        atoms = _section_atoms(
            section.page_content, blocks, chunk_size, placeholder_re
        )
        buffer: list[_Atom] = []
        for atom in atoms:
            if atom.kind == "text":
                buffer.append(atom)
                continue
            # 块前先冲刷正文，块后正文重新开块，确保代码/表格不与散文同块
            if buffer:
                for group in _pack_text(buffer, chunk_size, chunk_overlap):
                    emit(" ".join(item.text for item in group), heading)
                buffer = []
            for block_content in _block_chunks(atom, chunk_size):
                emit(block_content, heading)
        if buffer:
            for group in _pack_text(buffer, chunk_size, chunk_overlap):
                emit(" ".join(item.text for item in group), heading)
    return tuple(chunks)

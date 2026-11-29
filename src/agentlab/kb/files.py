"""知识库磁盘文件访问层。

本模块只负责文件系统：扫描 Markdown、原子读写、管理上传的原始文件与抽取资源，
不感知向量库、embedding 模型或具体业务流程，从而让上层文档/门面服务专注编排。
"""

import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import frontmatter

from agentlab.kb.errors import KbError
from agentlab.parsing.assemble import Asset


class KbFiles:
    """语料目录与上传目录的统一文件访问入口。

    负责目录初始化、按 doc_id 建立文件索引，以及原始文件/资源的安全清理。
    """

    def __init__(self, settings: Any) -> None:
        self.corpus_dir = Path(settings.corpus_dir)
        self.upload_dir = Path(settings.upload_dir)
        # 上传目录可能尚不存在，启动即创建，后续写入无需重复判断。
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def iso(mtime: float) -> str:
        """把文件修改时间转换为 UTC ISO 字符串，供文档列表展示。"""
        return datetime.fromtimestamp(mtime, tz=UTC).isoformat()

    def scan_dir(self, directory: Path) -> dict[str, Path]:
        """扫描目录下的 *.md，按 frontmatter 的 doc_id（缺省用文件名）建索引。"""
        result: dict[str, Path] = {}
        if not directory.is_dir():
            return result
        for path in sorted(directory.glob("*.md")):
            try:
                post = frontmatter.load(path)
            except Exception as exc:
                raise KbError(500, f"文档解析失败：{path.name}") from exc
            doc_id = str(post.metadata.get("doc_id") or path.stem)
            if doc_id in result:
                raise KbError(500, f"目录 {directory} 内 doc_id 重复：{doc_id}")
            result[doc_id] = path
        return result

    def file_index(self) -> dict[str, tuple[Path, str]]:
        """合并 corpus 与 uploads 的文档索引；同名 doc_id 由 uploads 覆盖 corpus。"""
        index: dict[str, tuple[Path, str]] = {}
        for doc_id, path in self.scan_dir(self.corpus_dir).items():
            index[doc_id] = (path, "corpus")
        for doc_id, path in self.scan_dir(self.upload_dir).items():
            index[doc_id] = (path, "uploads")
        return index

    @staticmethod
    def read(path: Path) -> tuple[dict[str, Any], str]:
        """读取 Markdown 的 frontmatter 元数据与正文。"""
        post = frontmatter.load(path)
        return dict(post.metadata), post.content

    @staticmethod
    def write_atomic(path: Path, text: str) -> None:
        """原子写入文本：先写同目录临时文件再 os.replace，避免读到半截内容。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(tmp, path)
        finally:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass

    @staticmethod
    def write_bytes_atomic(path: Path, data: bytes) -> None:
        """原子写入二进制内容，语义与 write_atomic 一致。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp, path)
        finally:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass

    def write_source(
        self, doc_id: str, suffix: str, data: bytes, assets: list[Asset]
    ) -> None:
        """保存上传的原始文件与抽取出的图片资源。

        写入前先清理同 doc_id 的旧源文件，确保覆盖上传不会残留历史格式的副本。
        """
        self.remove_source_files(doc_id)
        raw_dir = self.upload_dir / ".raw"
        self.write_bytes_atomic(raw_dir / f"{doc_id}{suffix}", data)
        asset_dir = self.upload_dir / ".assets" / doc_id
        if assets:
            asset_dir.mkdir(parents=True, exist_ok=True)
            for asset in assets:
                (asset_dir / asset.name).write_bytes(asset.data)

    def remove_source_files(self, doc_id: str) -> None:
        """按 doc_id 清理 .raw 原始文件与 .assets 资源目录。

        仅删除文件名主干精确等于 doc_id 的文件，避免误删 ``v1.2.extra`` 这类
        相邻文档；.assets 中则以 doc_id 命名的子目录整体删除。
        """
        raw_dir = self.upload_dir / ".raw"
        if raw_dir.is_dir():
            for path in raw_dir.iterdir():
                if path.is_file() and path.stem == doc_id:
                    path.unlink(missing_ok=True)
        shutil.rmtree(self.upload_dir / ".assets" / doc_id, ignore_errors=True)

    def upload_path(self, doc_id: str) -> Path:
        """返回规范化 Markdown 在上传目录中的目标路径。"""
        return self.upload_dir / f"{doc_id}.md"

    def remove_stale_upload(self, doc_id: str) -> None:
        """删除同 doc_id 但文件名不同的旧上传文件，保证 doc_id 唯一。

        以 frontmatter 中的 doc_id 为准；解析失败的文件保持原样，避免误删。
        """
        target = self.upload_path(doc_id)
        for path in sorted(self.upload_dir.glob("*.md")):
            if path == target:
                continue
            try:
                post = frontmatter.load(path)
            except Exception:
                continue
            if str(post.metadata.get("doc_id") or path.stem) == doc_id:
                path.unlink()

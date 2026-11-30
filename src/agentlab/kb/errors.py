"""知识库错误类型与 doc_id 校验规则。

本模块只承载无状态的异常定义、标识符校验规则与规范化工具，不依赖向量库、
模型或任何业务服务，供 kb 包内其他模块直接导入，避免循环依赖。
"""

import re

# doc_id 会直接作为文件名与引用标识使用：允许中文，禁止路径分隔符和以点开头。
DOC_ID_PATTERN = re.compile(r"^[a-z0-9一-鿿][a-z0-9._一-鿿-]{0,63}$")
DOC_ID_MAX_LEN = 64
DOC_ID_HINT = "doc_id 只能包含小写字母、数字、汉字、点、下划线、短横线，且不超过 64 字符"

_INVALID_DOC_ID_CHARS = re.compile(r"[^a-z0-9._一-鿿-]+")
_REPEATED_SEPARATOR = re.compile(r"-{2,}")


def is_unsafe_doc_id(value: str) -> bool:
    """是否包含路径穿越风险（分隔符或前导点）。"""
    value = value.strip()
    return "/" in value or "\\" in value or value.startswith(".")


def normalize_doc_id(value: str) -> str:
    """把文件名等外部名称规范成合法 doc_id。

    规则：ASCII 转小写；允许小写字母/数字/汉字/点/下划线/短横线；
    其余字符（空格、全角标点等）折叠为单个短横线；首尾分隔符去掉；
    超长截断到 64 字符。规范化后可能为空字符串，由调用方决定回退或报错。
    """
    text = _INVALID_DOC_ID_CHARS.sub("-", value.strip().lower())
    text = _REPEATED_SEPARATOR.sub("-", text).strip("-._")
    return text[:DOC_ID_MAX_LEN].strip("-._")


class KbError(Exception):
    """知识库业务异常：携带 HTTP 状态码与可直接展示给用户的中文详情。"""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail

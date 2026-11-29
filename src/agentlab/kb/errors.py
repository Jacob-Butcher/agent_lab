"""知识库错误类型与 doc_id 校验规则。

本模块只承载无状态的异常定义和标识符正则，不依赖向量库、模型或任何业务服务，
供 kb 包内其他模块直接导入，避免循环依赖。
"""

import re

DOC_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


class KbError(Exception):
    """知识库业务异常：携带 HTTP 状态码与可直接展示给用户的中文详情。"""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail

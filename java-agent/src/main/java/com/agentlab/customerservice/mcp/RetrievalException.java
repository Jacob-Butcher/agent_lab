package com.agentlab.customerservice.mcp;

/** 知识库检索失败：MCP 调用异常、工具报错或返回结构无法解析。 */
public class RetrievalException extends RuntimeException {

    public RetrievalException(String message) {
        super(message);
    }

    public RetrievalException(String message, Throwable cause) {
        super(message, cause);
    }
}

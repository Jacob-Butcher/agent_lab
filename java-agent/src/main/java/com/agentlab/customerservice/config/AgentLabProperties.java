package com.agentlab.customerservice.config;

import org.springframework.boot.context.properties.ConfigurationProperties;

/** agentlab 相关配置：模型、MCP 与聊天参数。 */
@ConfigurationProperties(prefix = "agentlab")
public record AgentLabProperties(Llm llm, Mcp mcp, Chat chat) {

    public record Llm(String baseUrl, String apiKey, String model, long timeoutSeconds) {}

    public record Mcp(String url, String token, long timeoutSeconds) {}

    public record Chat(int topK, int maxHistoryMessages, int maxMessageChars, long requestTimeoutSeconds) {}
}

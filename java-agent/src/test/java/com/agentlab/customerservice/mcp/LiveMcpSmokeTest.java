package com.agentlab.customerservice.mcp;

import static org.assertj.core.api.Assertions.assertThat;

import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.mcp.client.DefaultMcpClient;
import dev.langchain4j.mcp.client.transport.http.StreamableHttpMcpTransport;
import dev.langchain4j.service.tool.ToolExecutionResult;
import java.time.Duration;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

/** 可选集成测试：设置 AGENTLAB_MCP_URL / ADMIN_TOKEN 后验证真实 MCP 握手与返回结构。 */
@EnabledIfEnvironmentVariable(named = "AGENTLAB_MCP_URL", matches = ".+")
class LiveMcpSmokeTest {

    @Test
    void searchToolReturnsJson() {
        var transport = StreamableHttpMcpTransport.builder()
                .url(System.getenv("AGENTLAB_MCP_URL"))
                .customHeaders(Map.of("Authorization", "Bearer " + System.getenv("ADMIN_TOKEN")))
                .timeout(Duration.ofSeconds(30))
                .setHttpVersion1_1()
                .build();
        try (var client = DefaultMcpClient.builder()
                .transport(transport)
                .toolExecutionTimeout(Duration.ofSeconds(30))
                .build()) {
            var tools = client.listTools();
            assertThat(tools).extracting(tool -> tool.name()).contains("search_knowledge_base");

            ToolExecutionResult result = client.executeTool(ToolExecutionRequest.builder()
                    .name("search_knowledge_base")
                    .arguments("{\"query\":\"退款\",\"top_k\":1}")
                    .build());
            assertThat(result.isError()).isFalse();
            assertThat(result.resultText()).isNotNull();
            System.out.println("MCP search result: " + result.resultText());
        }
    }
}

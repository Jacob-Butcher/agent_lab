package com.agentlab.customerservice.mcp;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.agentlab.customerservice.config.AgentLabProperties;
import com.fasterxml.jackson.databind.ObjectMapper;
import dev.langchain4j.mcp.client.McpClient;
import dev.langchain4j.service.tool.ToolExecutionResult;
import org.junit.jupiter.api.Test;

class KnowledgeRetrieverTest {

    private final ObjectMapper objectMapper = new ObjectMapper();

    private AgentLabProperties props() {
        return new AgentLabProperties(
                new AgentLabProperties.Llm("http://llm", "key", "qwen-plus", 60),
                new AgentLabProperties.Mcp("http://mcp", "token", 30),
                new AgentLabProperties.Chat(5, 20, 2000, 300));
    }

    @Test
    void parsesSnakeCaseSearchResult() {
        McpClient client = mock(McpClient.class);
        ToolExecutionResult result = ToolExecutionResult.builder()
                .isError(false)
                .resultText(
                        """
                        {"query":"退款","mode":"hybrid","expanded_queries":["退款"],
                         "results":[{"doc_id":"refund","chunk_index":2,"title":"退款规则",
                         "heading":"退款","score":0.9,"content":"退款 3 到 7 个工作日到账。"}]}
                        """)
                .build();
        when(client.executeTool(any())).thenReturn(result);

        var chunks = new KnowledgeRetriever(client, objectMapper, props()).search("退款");

        assertThat(chunks).hasSize(1);
        assertThat(chunks.get(0).docId()).isEqualTo("refund");
        assertThat(chunks.get(0).chunkIndex()).isEqualTo(2);
        assertThat(chunks.get(0).label()).isEqualTo("[refund#2]");
        assertThat(chunks.get(0).snippet()).contains("3 到 7");
    }

    @Test
    void emptyResultsReturnEmptyList() {
        McpClient client = mock(McpClient.class);
        when(client.executeTool(any()))
                .thenReturn(ToolExecutionResult.builder()
                        .isError(false)
                        .resultText("{\"results\":[]}")
                        .build());

        assertThat(new KnowledgeRetriever(client, objectMapper, props()).search("退款")).isEmpty();
    }

    @Test
    void toolErrorBecomesRetrievalException() {
        McpClient client = mock(McpClient.class);
        when(client.executeTool(any()))
                .thenReturn(ToolExecutionResult.builder()
                        .isError(true)
                        .resultText("boom")
                        .build());

        assertThatThrownBy(() -> new KnowledgeRetriever(client, objectMapper, props()).search("退款"))
                .isInstanceOf(RetrievalException.class)
                .hasMessageContaining("boom");
    }

    @Test
    void malformedJsonBecomesRetrievalException() {
        McpClient client = mock(McpClient.class);
        when(client.executeTool(any()))
                .thenReturn(ToolExecutionResult.builder()
                        .isError(false)
                        .resultText("not-json")
                        .build());

        assertThatThrownBy(() -> new KnowledgeRetriever(client, objectMapper, props()).search("退款"))
                .isInstanceOf(RetrievalException.class);
    }
}

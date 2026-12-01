package com.agentlab.customerservice.mcp;

import com.agentlab.customerservice.config.AgentLabProperties;
import com.fasterxml.jackson.databind.ObjectMapper;
import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.mcp.client.McpClient;
import dev.langchain4j.service.tool.ToolExecutionResult;
import java.util.List;
import java.util.Map;
import org.springframework.stereotype.Component;

/** 通过 agentlab MCP 的 search_knowledge_base 工具检索完整片段。 */
@Component
public class KnowledgeRetriever {

    private final McpClient mcpClient;
    private final ObjectMapper objectMapper;
    private final int defaultTopK;

    public KnowledgeRetriever(McpClient mcpClient, ObjectMapper objectMapper, AgentLabProperties props) {
        this.mcpClient = mcpClient;
        this.objectMapper = objectMapper;
        this.defaultTopK = props.chat().topK();
    }

    public List<RetrievedChunk> search(String query) {
        return search(query, defaultTopK);
    }

    public List<RetrievedChunk> search(String query, int topK) {
        try {
            String arguments = objectMapper.writeValueAsString(Map.of("query", query, "top_k", topK));
            ToolExecutionRequest request = ToolExecutionRequest.builder()
                    .name("search_knowledge_base")
                    .arguments(arguments)
                    .build();
            ToolExecutionResult result = mcpClient.executeTool(request);
            if (result.isError()) {
                throw new RetrievalException("知识库检索失败：" + result.resultText());
            }
            String text = result.resultText();
            if (text == null || text.isBlank()) {
                return List.of();
            }
            return objectMapper.readValue(text, SearchResponse.class).resultsOrEmpty();
        } catch (RetrievalException e) {
            throw e;
        } catch (Exception e) {
            throw new RetrievalException("知识库检索失败", e);
        }
    }
}

package com.agentlab.customerservice.config;

import dev.langchain4j.mcp.client.DefaultMcpClient;
import dev.langchain4j.mcp.client.McpClient;
import dev.langchain4j.mcp.client.transport.http.StreamableHttpMcpTransport;
import dev.langchain4j.model.chat.StreamingChatModel;
import dev.langchain4j.model.openai.OpenAiStreamingChatModel;
import dev.langchain4j.store.memory.chat.ChatMemoryStore;
import dev.langchain4j.store.memory.chat.InMemoryChatMemoryStore;
import java.time.Duration;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/** 运行时 Bean：MCP 客户端、流式模型、会话记忆与检索线程池。 */
@Configuration
@EnableConfigurationProperties(AgentLabProperties.class)
public class AgentLabConfig {

    private static final Logger log = LoggerFactory.getLogger(AgentLabConfig.class);

    @Bean(destroyMethod = "close")
    public McpClient mcpClient(AgentLabProperties props) {
        require(props.mcp().token(), "ADMIN_TOKEN 未配置：无法访问 agentlab MCP 服务");
        var transport = StreamableHttpMcpTransport.builder()
                .url(props.mcp().url())
                .customHeaders(Map.of("Authorization", "Bearer " + props.mcp().token()))
                .timeout(Duration.ofSeconds(props.mcp().timeoutSeconds()))
                .setHttpVersion1_1()
                .build();
        log.info("MCP client configured for {}", props.mcp().url());
        return DefaultMcpClient.builder()
                .transport(transport)
                .clientName("java-customer-service")
                .clientVersion("0.1.0")
                .initializationTimeout(Duration.ofSeconds(props.mcp().timeoutSeconds()))
                .toolExecutionTimeout(Duration.ofSeconds(props.mcp().timeoutSeconds()))
                .build();
    }

    @Bean
    public StreamingChatModel streamingChatModel(AgentLabProperties props) {
        require(props.llm().apiKey(), "DASHSCOPE_API_KEY 未配置：无法调用大模型");
        return OpenAiStreamingChatModel.builder()
                .baseUrl(props.llm().baseUrl())
                .apiKey(props.llm().apiKey())
                .modelName(props.llm().model())
                .timeout(Duration.ofSeconds(props.llm().timeoutSeconds()))
                .build();
    }

    @Bean
    public ChatMemoryStore chatMemoryStore() {
        return new InMemoryChatMemoryStore();
    }

    @Bean(destroyMethod = "shutdown")
    public ExecutorService chatExecutor() {
        return Executors.newVirtualThreadPerTaskExecutor();
    }

    private static void require(String value, String message) {
        if (value == null || value.isBlank()) {
            throw new IllegalStateException(message);
        }
    }
}

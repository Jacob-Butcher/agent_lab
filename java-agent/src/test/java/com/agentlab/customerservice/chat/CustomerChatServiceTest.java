package com.agentlab.customerservice.chat;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

import com.agentlab.customerservice.config.AgentLabProperties;
import com.agentlab.customerservice.mcp.KnowledgeRetriever;
import com.agentlab.customerservice.mcp.RetrievalException;
import com.agentlab.customerservice.mcp.RetrievedChunk;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.model.chat.StreamingChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;
import dev.langchain4j.store.memory.chat.InMemoryChatMemoryStore;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

class CustomerChatServiceTest {

    private static final String SESSION = "session-1234";
    private static final RetrievedChunk CHUNK =
            new RetrievedChunk("refund", 0, "退款规则", "退款", 0.9, "退款 3 到 7 个工作日到账。");

    private ExecutorService executor;
    private AgentLabProperties props;

    @BeforeEach
    void setUp() {
        executor = Executors.newVirtualThreadPerTaskExecutor();
        props = new AgentLabProperties(
                new AgentLabProperties.Llm("http://llm", "key", "qwen-plus", 60),
                new AgentLabProperties.Mcp("http://mcp", "token", 30),
                new AgentLabProperties.Chat(5, 20, 2000, 300));
    }

    @AfterEach
    void tearDown() {
        executor.shutdownNow();
    }

    @Test
    void streamsAnswerAndWritesMemory() throws Exception {
        KnowledgeRetriever retriever = mock(KnowledgeRetriever.class);
        when(retriever.search(eq("怎么退款"), eq(5))).thenReturn(List.of(CHUNK));
        StreamingChatModel model = mock(StreamingChatModel.class);
        doAnswer(
                        invocation -> {
                            StreamingChatResponseHandler handler = invocation.getArgument(1);
                            handler.onPartialResponse("答");
                            handler.onPartialResponse("案");
                            handler.onCompleteResponse(
                                    ChatResponse.builder().aiMessage(new AiMessage("答案")).build());
                            return null;
                        })
                .when(model)
                .chat(any(ChatRequest.class), any(StreamingChatResponseHandler.class));

        var service = service(retriever, model);
        RecordingSink sink = new RecordingSink();
        service.stream(SESSION, "怎么退款", sink);

        assertThat(sink.await()).isTrue();
        assertThat(sink.names())
                .containsSubsequence("meta", "citation", "token", "token", "done");
        assertThat(sink.last("done")).containsEntry("answer", "答案");

        List<Map<String, String>> history = service.history(SESSION);
        assertThat(history).hasSize(2);
        assertThat(history.get(0)).containsEntry("role", "user").containsEntry("content", "怎么退款");
        assertThat(history.get(1)).containsEntry("role", "assistant").containsEntry("content", "答案");
    }

    @Test
    void emptyRetrievalShortCircuitsWithoutModel() throws Exception {
        KnowledgeRetriever retriever = mock(KnowledgeRetriever.class);
        when(retriever.search(anyString(), anyInt())).thenReturn(List.of());
        StreamingChatModel model = mock(StreamingChatModel.class);

        var service = service(retriever, model);
        RecordingSink sink = new RecordingSink();
        service.stream(SESSION, "库外问题", sink);

        assertThat(sink.await()).isTrue();
        assertThat(sink.names()).containsExactly("meta", "done");
        assertThat(sink.last("done")).containsEntry("answer", ChatPrompt.EMPTY_ANSWER);
        verifyNoInteractions(model);
    }

    @Test
    void retrievalFailureEmitsErrorAndReleasesSession() throws Exception {
        KnowledgeRetriever retriever = mock(KnowledgeRetriever.class);
        when(retriever.search(anyString(), anyInt())).thenThrow(new RetrievalException("down"));
        StreamingChatModel model = mock(StreamingChatModel.class);

        var service = service(retriever, model);
        RecordingSink first = new RecordingSink();
        service.stream(SESSION, "问题一", first);
        assertThat(first.await()).isTrue();
        assertThat(first.last("error")).containsEntry("code", "retrieval_error");

        RecordingSink second = new RecordingSink();
        service.stream(SESSION, "问题二", second);
        assertThat(second.await()).isTrue();
        assertThat(second.names()).doesNotContain("busy");
        assertThat(second.last("error")).containsEntry("code", "retrieval_error");
    }

    @Test
    void concurrentTurnOnSameSessionIsRejected() throws Exception {
        CountDownLatch started = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        KnowledgeRetriever retriever = mock(KnowledgeRetriever.class);
        when(retriever.search(anyString(), anyInt()))
                .thenAnswer(
                        invocation -> {
                            started.countDown();
                            release.await(5, TimeUnit.SECONDS);
                            return List.of();
                        });
        StreamingChatModel model = mock(StreamingChatModel.class);

        var service = service(retriever, model);
        RecordingSink first = new RecordingSink();
        service.stream(SESSION, "慢查询", first);
        assertThat(started.await(5, TimeUnit.SECONDS)).isTrue();

        RecordingSink second = new RecordingSink();
        service.stream(SESSION, "并发问题", second);
        assertThat(second.names()).containsExactly("error");
        assertThat(second.last("error")).containsEntry("code", "busy");

        release.countDown();
        assertThat(first.await()).isTrue();
    }

    private CustomerChatService service(KnowledgeRetriever retriever, StreamingChatModel model) {
        return new CustomerChatService(
                retriever, model, new InMemoryChatMemoryStore(), executor, props);
    }

    private static final class RecordingSink implements ChatStreamSink {

        private record Event(String name, Object data) {}

        private final List<Event> events = Collections.synchronizedList(new ArrayList<>());
        private final CountDownLatch finished = new CountDownLatch(1);

        @Override
        public void event(String name, Object data) {
            events.add(new Event(name, data));
            if ("done".equals(name) || "error".equals(name)) {
                finished.countDown();
            }
        }

        @Override
        public void complete() {}

        private boolean await() throws InterruptedException {
            return finished.await(5, TimeUnit.SECONDS);
        }

        private List<String> names() {
            synchronized (events) {
                return events.stream().map(Event::name).toList();
            }
        }

        @SuppressWarnings("unchecked")
        private Map<String, Object> last(String name) {
            synchronized (events) {
                for (int i = events.size() - 1; i >= 0; i--) {
                    if (events.get(i).name().equals(name)) {
                        return (Map<String, Object>) events.get(i).data();
                    }
                }
            }
            throw new AssertionError("missing event: " + name);
        }
    }
}

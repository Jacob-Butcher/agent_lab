package com.agentlab.customerservice.chat;

import com.agentlab.customerservice.config.AgentLabProperties;
import com.agentlab.customerservice.mcp.KnowledgeRetriever;
import com.agentlab.customerservice.mcp.RetrievalException;
import com.agentlab.customerservice.mcp.RetrievedChunk;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.ChatMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.StreamingChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;
import dev.langchain4j.store.memory.chat.ChatMemoryStore;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.atomic.AtomicBoolean;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

/** 单轮流程：MCP 检索 → 拼接提示词 → LangChain4j 流式回答 → 写入会话记忆。 */
@Service
public class CustomerChatService {

    private static final Logger log = LoggerFactory.getLogger(CustomerChatService.class);

    private final KnowledgeRetriever retriever;
    private final StreamingChatModel chatModel;
    private final ChatMemoryStore memoryStore;
    private final ExecutorService executor;
    private final AgentLabProperties props;
    private final ConcurrentHashMap<String, Session> sessions = new ConcurrentHashMap<>();

    public CustomerChatService(
            KnowledgeRetriever retriever,
            StreamingChatModel chatModel,
            ChatMemoryStore memoryStore,
            ExecutorService executor,
            AgentLabProperties props) {
        this.retriever = retriever;
        this.chatModel = chatModel;
        this.memoryStore = memoryStore;
        this.executor = executor;
        this.props = props;
    }

    /** 启动一轮对话；同一 session 同时只允许一轮，避免记忆写入竞态。 */
    public void stream(String sessionId, String message, ChatStreamSink sink) {
        Session session = sessions.computeIfAbsent(sessionId, this::newSession);
        if (!session.tryAcquire()) {
            sink.event("error", Map.of("code", "busy", "message", "该会话正在处理上一条消息，请稍候。"));
            sink.complete();
            return;
        }
        sink.event("meta", Map.of("sessionId", sessionId));
        executor.submit(() -> runTurn(session, message, sink));
    }

    /** 返回某个会话的最近消息，供页面刷新后恢复。 */
    public List<Map<String, String>> history(String sessionId) {
        Session session = sessions.get(sessionId);
        if (session == null) {
            return List.of();
        }
        return session.memory.messages().stream()
                .filter(m -> m instanceof UserMessage || m instanceof AiMessage)
                .map(
                        m -> {
                            if (m instanceof UserMessage user) {
                                return Map.of("role", "user", "content", user.singleText());
                            }
                            String text = ((AiMessage) m).text();
                            return Map.of("role", "assistant", "content", text == null ? "" : text);
                        })
                .toList();
    }

    private Session newSession(String sessionId) {
        ChatMemory memory = MessageWindowChatMemory.builder()
                .id(sessionId)
                .maxMessages(props.chat().maxHistoryMessages())
                .chatMemoryStore(memoryStore)
                .build();
        return new Session(memory);
    }

    private void runTurn(Session session, String message, ChatStreamSink sink) {
        Turn turn = new Turn(session, message, sink);
        try {
            List<RetrievedChunk> chunks = retriever.search(message, props.chat().topK());
            if (chunks.isEmpty()) {
                turn.done(ChatPrompt.EMPTY_ANSWER);
                return;
            }
            List<Citation> citations = chunks.stream().map(Citation::from).toList();
            turn.citations = citations;
            citations.forEach(citation -> sink.event("citation", citation));

            List<ChatMessage> messages =
                    ChatPrompt.messages(ChatPrompt.context(chunks), session.memory.messages(), message);
            chatModel.chat(
                    ChatRequest.builder().messages(messages).build(),
                    new StreamingChatResponseHandler() {
                        @Override
                        public void onPartialResponse(String partialResponse) {
                            turn.token(partialResponse);
                        }

                        @Override
                        public void onCompleteResponse(ChatResponse response) {
                            String text = turn.answer.toString();
                            if (text.isBlank()
                                    && response.aiMessage() != null
                                    && response.aiMessage().text() != null) {
                                text = response.aiMessage().text();
                            }
                            turn.done(text);
                        }

                        @Override
                        public void onError(Throwable error) {
                            turn.fail("llm_error", "模型调用失败，请稍后重试。", error);
                        }
                    });
        } catch (RetrievalException e) {
            turn.fail("retrieval_error", "知识库检索失败，请稍后重试。", e);
        } catch (Exception e) {
            turn.fail("internal_error", "服务暂时不可用，请稍后重试。", e);
        }
    }

    private static final class Session {

        private final ChatMemory memory;
        private final AtomicBoolean busy = new AtomicBoolean(false);

        private Session(ChatMemory memory) {
            this.memory = memory;
        }

        private boolean tryAcquire() {
            return busy.compareAndSet(false, true);
        }

        private void release() {
            busy.set(false);
        }
    }

    private final class Turn {

        private final Session session;
        private final String question;
        private final ChatStreamSink sink;
        private final AtomicBoolean ended = new AtomicBoolean(false);
        private final StringBuilder answer = new StringBuilder();
        private List<Citation> citations = List.of();

        private Turn(Session session, String question, ChatStreamSink sink) {
            this.session = session;
            this.question = question;
            this.sink = sink;
        }

        private void token(String partial) {
            if (partial == null || partial.isEmpty() || ended.get()) {
                return;
            }
            answer.append(partial);
            sink.event("token", Map.of("text", partial));
        }

        private void done(String text) {
            if (!ended.compareAndSet(false, true)) {
                return;
            }
            String finalAnswer =
                    text == null || text.isBlank() ? ChatPrompt.FAILED_ANSWER : text;
            session.memory.add(new UserMessage(question));
            session.memory.add(new AiMessage(finalAnswer));
            sink.event("done", Map.of("answer", finalAnswer, "citations", citations));
            sink.complete();
            session.release();
        }

        private void fail(String code, String message, Throwable error) {
            if (!ended.compareAndSet(false, true)) {
                return;
            }
            log.warn("chat turn failed: {} - {}", code, message, error);
            sink.event("error", Map.of("code", code, "message", message));
            sink.complete();
            session.release();
        }
    }
}

package com.agentlab.customerservice.web;

import com.agentlab.customerservice.chat.CustomerChatService;
import com.agentlab.customerservice.chat.SseEmitterSink;
import com.agentlab.customerservice.config.AgentLabProperties;
import jakarta.validation.Valid;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

/** 智能客服 HTTP 入口：SSE 聊天、会话历史与健康检查。 */
@RestController
public class ChatController {

    private final CustomerChatService chatService;
    private final AgentLabProperties props;

    public ChatController(CustomerChatService chatService, AgentLabProperties props) {
        this.chatService = chatService;
        this.props = props;
    }

    @PostMapping(value = "/api/chat", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public SseEmitter chat(@Valid @RequestBody ChatRequest request) {
        if (request.message().length() > props.chat().maxMessageChars()) {
            throw new ResponseStatusException(
                    HttpStatus.BAD_REQUEST,
                    "message exceeds " + props.chat().maxMessageChars() + " characters");
        }
        SseEmitter emitter = new SseEmitter(
                Duration.ofSeconds(props.chat().requestTimeoutSeconds()).toMillis());
        emitter.onTimeout(emitter::complete);
        emitter.onError(error -> emitter.complete());
        chatService.stream(request.sessionId(), request.message(), new SseEmitterSink(emitter));
        return emitter;
    }

    @GetMapping("/api/sessions/{sessionId}/messages")
    public Map<String, List<Map<String, String>>> history(@PathVariable String sessionId) {
        return Map.of("messages", chatService.history(sessionId));
    }

    @GetMapping("/health")
    public Map<String, String> health() {
        return Map.of("status", "ok");
    }
}

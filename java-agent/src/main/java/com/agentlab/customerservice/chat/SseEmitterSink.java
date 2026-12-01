package com.agentlab.customerservice.chat;

import java.io.IOException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.MediaType;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

/** 把聊天事件写入 Spring MVC 的 SseEmitter。 */
public class SseEmitterSink implements ChatStreamSink {

    private static final Logger log = LoggerFactory.getLogger(SseEmitterSink.class);

    private final SseEmitter emitter;
    private final Object lock = new Object();

    public SseEmitterSink(SseEmitter emitter) {
        this.emitter = emitter;
    }

    @Override
    public void event(String name, Object data) {
        synchronized (lock) {
            try {
                emitter.send(SseEmitter.event().name(name).data(data, MediaType.APPLICATION_JSON));
            } catch (IOException | IllegalStateException e) {
                // 客户端断开后继续发送会失败：忽略，等模型回调结束统一释放会话。
                log.debug("SSE send failed for event {}: {}", name, e.getMessage());
            }
        }
    }

    @Override
    public void complete() {
        synchronized (lock) {
            try {
                emitter.complete();
            } catch (IllegalStateException e) {
                log.debug("SSE already completed: {}", e.getMessage());
            }
        }
    }
}

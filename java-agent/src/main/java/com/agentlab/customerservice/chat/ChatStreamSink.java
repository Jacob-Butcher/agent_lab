package com.agentlab.customerservice.chat;

/** 聊天事件出口：生产环境写 SSE，测试环境记录事件。 */
public interface ChatStreamSink {

    void event(String name, Object data);

    void complete();
}

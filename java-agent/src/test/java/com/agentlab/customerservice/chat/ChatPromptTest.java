package com.agentlab.customerservice.chat;

import static org.assertj.core.api.Assertions.assertThat;

import com.agentlab.customerservice.mcp.RetrievedChunk;
import dev.langchain4j.data.message.ChatMessage;
import dev.langchain4j.data.message.SystemMessage;
import java.util.List;
import org.junit.jupiter.api.Test;

class ChatPromptTest {

    @Test
    void contextUsesCitationLabels() {
        var chunk = new RetrievedChunk("refund", 2, "退款规则", "退款", 0.9, "退款 3 到 7 个工作日到账。");

        String context = ChatPrompt.context(List.of(chunk));

        assertThat(context).contains("[refund#2] 退款规则 / 退款");
        assertThat(context).contains("退款 3 到 7 个工作日到账。");
    }

    @Test
    void messagesContainGroundingAndHistory() {
        List<ChatMessage> messages =
                ChatPrompt.messages("[refund#0] 退款规则 / 退款\n内容", List.of(), "怎么退款");

        assertThat(messages).hasSize(3);
        assertThat(messages.get(0)).isInstanceOf(SystemMessage.class);
        assertThat(((SystemMessage) messages.get(0)).text()).contains("资深 Java 技术专家");
        assertThat(((SystemMessage) messages.get(1)).text()).contains("参考资料");
        assertThat(messages.get(2).toString()).contains("怎么退款");
    }

    @Test
    void emptyContextUsesRefusalPrompt() {
        List<ChatMessage> messages = ChatPrompt.messages("", List.of(), "库外问题");

        assertThat(((SystemMessage) messages.get(1)).text()).isEqualTo(ChatPrompt.EMPTY_CONTEXT_PROMPT);
    }
}

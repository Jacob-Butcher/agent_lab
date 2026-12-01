package com.agentlab.customerservice.web;

import static org.assertj.core.api.Assertions.assertThat;

import jakarta.validation.Validation;
import jakarta.validation.Validator;
import org.junit.jupiter.api.Test;

class ChatRequestValidationTest {

    private final Validator validator =
            Validation.buildDefaultValidatorFactory().getValidator();

    @Test
    void acceptsValidRequest() {
        assertThat(validator.validate(new ChatRequest("session-1234", "怎么退款"))).isEmpty();
    }

    @Test
    void rejectsBadSessionId() {
        assertThat(validator.validate(new ChatRequest("bad id!", "问题"))).isNotEmpty();
        assertThat(validator.validate(new ChatRequest("short", "问题"))).isNotEmpty();
    }

    @Test
    void rejectsBlankMessage() {
        assertThat(validator.validate(new ChatRequest("session-1234", " "))).isNotEmpty();
    }
}

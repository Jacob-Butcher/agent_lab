package com.agentlab.customerservice.web;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Pattern;

/** 聊天请求：sessionId 用于多轮隔离，message 为本轮问题。 */
public record ChatRequest(
        @NotBlank
                @Pattern(
                        regexp = "^[A-Za-z0-9_-]{8,64}$",
                        message = "sessionId 只能包含字母、数字、下划线、短横线，长度 8-64")
                String sessionId,
        @NotBlank String message) {}

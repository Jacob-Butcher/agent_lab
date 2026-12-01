package com.agentlab.customerservice.chat;

import com.agentlab.customerservice.mcp.RetrievedChunk;
import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;

/** 前端展示用的引用摘要。 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record Citation(
        @JsonProperty("doc_id") String docId,
        @JsonProperty("chunk_index") int chunkIndex,
        String title,
        String heading,
        String snippet) {

    public static Citation from(RetrievedChunk chunk) {
        return new Citation(
                chunk.docId(), chunk.chunkIndex(), chunk.title(), chunk.heading(), chunk.snippet());
    }
}

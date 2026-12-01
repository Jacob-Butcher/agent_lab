package com.agentlab.customerservice.mcp;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;

/** MCP search_knowledge_base 返回的单个知识库片段。 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record RetrievedChunk(
        @JsonProperty("doc_id") String docId,
        @JsonProperty("chunk_index") int chunkIndex,
        String title,
        String heading,
        double score,
        String content) {

    private static final int SNIPPET_CHARS = 200;

    public String snippet() {
        String text = content == null ? "" : content;
        return text.length() <= SNIPPET_CHARS ? text : text.substring(0, SNIPPET_CHARS);
    }

    public String label() {
        return "[" + docId + "#" + chunkIndex + "]";
    }

    /** 送给模型时使用的片段标题行，避免 null 混进提示词。 */
    public String headingLine() {
        String safeTitle = title == null ? "" : title;
        String safeHeading = heading == null ? "" : heading;
        return safeTitle + " / " + safeHeading;
    }
}

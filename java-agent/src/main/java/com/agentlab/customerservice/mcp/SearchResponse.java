package com.agentlab.customerservice.mcp;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

/** MCP search_knowledge_base 的完整返回结构。 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record SearchResponse(
        String mode,
        @JsonProperty("expanded_queries") List<String> expandedQueries,
        List<RetrievedChunk> results) {

    public List<RetrievedChunk> resultsOrEmpty() {
        return results == null ? List.of() : results;
    }
}

package convert

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"strings"
)

// ConvertChatToResponsesRequest converts an OpenAI Chat Completions request
// into an OpenAI Responses request.
//
// It is the reverse of ConvertResponsesToChat. Chat fields with no Responses
// equivalent (stop, penalties, n, logprobs, seed, user, stream_options) are
// dropped rather than forwarded, because a Responses upstream rejects them.
func ConvertChatToResponsesRequest(body []byte, opts *ConvertOptions) ([]byte, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(body, &raw); err != nil {
		return nil, fmt.Errorf("unmarshal Chat request: %w", err)
	}
	if _, ok := raw["messages"]; !ok {
		return body, nil
	}
	var req OpenAIChatRequest
	if err := json.Unmarshal(body, &req); err != nil {
		return nil, fmt.Errorf("unmarshal Chat request: %w", err)
	}
	return chatRequestToResponses(&req, opts)
}

// chatRequestToResponses builds the Responses body. It is a pure function so
// the pair can be tested without the registry.
func chatRequestToResponses(req *OpenAIChatRequest, opts *ConvertOptions) ([]byte, error) {
	out := ResponsesRequest{
		Model:             requestTargetModel(req.Model, opts),
		Stream:            req.Stream != nil && *req.Stream,
		Store:             boolPtr(false),
		Metadata:          req.Metadata,
		Temperature:       req.Temperature,
		TopP:              req.TopP,
		ParallelToolCalls: req.ParallelToolCalls,
	}

	// max_completion_tokens supersedes max_tokens in the Chat API.
	switch {
	case req.MaxCompletionTokens != nil:
		out.MaxOutputTokens = req.MaxCompletionTokens
	case req.MaxTokens != nil:
		out.MaxOutputTokens = req.MaxTokens
	}

	instructions, input := chatMessagesToResponsesInput(req.Messages)
	if instructions != "" {
		b, err := json.Marshal(instructions)
		if err != nil {
			return nil, fmt.Errorf("marshal instructions: %w", err)
		}
		out.Instructions = b
	}
	inputJSON, err := json.Marshal(input)
	if err != nil {
		return nil, fmt.Errorf("marshal input: %w", err)
	}
	out.Input = inputJSON

	for _, tool := range req.Tools {
		if tool.Type != "" && tool.Type != "function" {
			slog.Debug("responses: skipping non-function Chat tool", "type", tool.Type)
			continue
		}
		if strings.TrimSpace(tool.Function.Name) == "" {
			continue
		}
		out.Tools = append(out.Tools, ResponsesTool{
			Type:        "function",
			Name:        tool.Function.Name,
			Description: tool.Function.Description,
			Parameters:  ensureObjectSchema(tool.Function.Parameters),
		})
	}
	if len(out.Tools) > 0 {
		out.ToolChoice = mapChatToolChoice(req.ToolChoice)
	}

	if req.ResponseFormat != nil {
		out.Text = chatResponseFormatToResponsesText(req.ResponseFormat)
	}
	if effort, ok := req.ReasoningEffort.(string); ok {
		if level := strings.ToLower(strings.TrimSpace(effort)); level != "" {
			out.Reasoning = &ResponsesReasoning{Effort: level}
		}
	}

	// Fields deliberately dropped: stop (no Responses equivalent), n,
	// logprobs, top_logprobs, logit_bias, frequency_penalty,
	// presence_penalty, seed, user (safety_identifier is not equivalent),
	// stream_options, top_k, thinking/thinking_budget.
	if req.Stop != nil {
		slog.Debug("responses: dropping stop", "reason", "Responses has no stop field")
	}

	return json.Marshal(out)
}

// chatMessagesToResponsesInput splits a Chat conversation into Responses
// instructions (system/developer text) and input items.
func chatMessagesToResponsesInput(messages []OpenAIMessage) (string, []any) {
	var system []string
	input := make([]any, 0, len(messages))
	for _, msg := range messages {
		switch msg.Role {
		case "system", "developer":
			if text := extractTextContent(msg.Content); strings.TrimSpace(text) != "" {
				system = append(system, text)
			}
		case "assistant":
			if text := extractTextContent(msg.Content); strings.TrimSpace(text) != "" {
				input = append(input, responsesTextItem("assistant", "output_text", text))
			}
			for _, call := range msg.ToolCalls {
				args := call.Function.Arguments
				if strings.TrimSpace(args) == "" {
					args = "{}"
				}
				input = append(input, map[string]any{
					"type":      "function_call",
					"call_id":   chatToolCallID(call.ID),
					"name":      call.Function.Name,
					"arguments": args,
				})
			}
			if msg.ReasoningContent != "" {
				// A Responses reasoning item needs an id and opaque content; a
				// Chat reasoning string cannot be replayed as one.
				slog.Debug("responses: dropping assistant reasoning_content")
			}
		case "tool", "function":
			callID := msg.ToolCallID
			if callID == "" {
				callID = "call_" + randHex(24)
			}
			input = append(input, map[string]any{
				"type":    "function_call_output",
				"call_id": callID,
				"output":  chatToolOutputText(msg.Content),
			})
		default:
			input = append(input, responsesContentItem("user", msg.Content))
		}
	}
	return strings.Join(system, "\n\n"), input
}

// responsesContentItem builds a message item from Chat message content,
// keeping text and image parts.
func responsesContentItem(role string, content any) map[string]any {
	parts := make([]map[string]any, 0, 1)
	addPart := func(part map[string]any) {
		if part != nil {
			parts = append(parts, part)
		}
	}
	switch v := content.(type) {
	case nil:
	case string:
		addPart(map[string]any{"type": "input_text", "text": v})
	case []any:
		for _, raw := range v {
			part, ok := raw.(map[string]any)
			if !ok {
				continue
			}
			typ, _ := part["type"].(string)
			switch typ {
			case "text", "input_text":
				if text, _ := part["text"].(string); text != "" {
					addPart(map[string]any{"type": "input_text", "text": text})
				}
			case "image_url", "input_image":
				if url := chatImageURL(part); url != "" {
					addPart(map[string]any{"type": "input_image", "detail": "auto", "image_url": url})
				}
			}
		}
	default:
		if text := extractTextContent(content); text != "" {
			addPart(map[string]any{"type": "input_text", "text": text})
		}
	}
	if len(parts) == 0 {
		parts = append(parts, map[string]any{"type": "input_text", "text": ""})
	}
	return map[string]any{"type": "message", "role": role, "content": parts}
}

// responsesTextItem builds a single-part message item.
func responsesTextItem(role, partType, text string) map[string]any {
	return map[string]any{
		"type":    "message",
		"role":    role,
		"content": []map[string]any{{"type": partType, "text": text}},
	}
}

// chatImageURL extracts the URL from a Chat image_url part.
func chatImageURL(part map[string]any) string {
	switch v := part["image_url"].(type) {
	case string:
		return v
	case map[string]any:
		url, _ := v["url"].(string)
		return url
	}
	return ""
}

// chatToolOutputText flattens tool message content into the string the
// Responses function_call_output requires. Images cannot be represented there.
func chatToolOutputText(content any) string {
	switch v := content.(type) {
	case nil:
		return ""
	case string:
		return v
	case []any:
		parts := make([]string, 0, len(v))
		for _, raw := range v {
			part, ok := raw.(map[string]any)
			if !ok {
				continue
			}
			switch typ, _ := part["type"].(string); typ {
			case "text", "input_text", "output_text":
				if text, _ := part["text"].(string); text != "" {
					parts = append(parts, text)
				}
			case "image_url", "input_image":
				slog.Debug("responses: dropping image in tool result", "reason", "function_call_output.output is text only")
				parts = append(parts, "[image omitted]")
			}
		}
		return strings.Join(parts, "\n")
	default:
		return extractTextContent(content)
	}
}

// chatToolCallID keeps a Chat tool call id, generating one only when absent.
func chatToolCallID(id string) string {
	if strings.TrimSpace(id) != "" {
		return id
	}
	return "call_" + randHex(24)
}

// mapChatToolChoice converts Chat tool_choice into the Responses shape.
func mapChatToolChoice(choice any) any {
	switch v := choice.(type) {
	case string:
		switch v {
		case "auto", "none", "required":
			return v
		}
		return nil
	case map[string]any:
		if v["type"] != "function" {
			return nil
		}
		if fn, ok := v["function"].(map[string]any); ok {
			name, _ := fn["name"].(string)
			if name != "" {
				return map[string]any{"type": "function", "name": name}
			}
		}
		if name, _ := v["name"].(string); name != "" {
			return map[string]any{"type": "function", "name": name}
		}
	}
	return nil
}

// chatResponseFormatToResponsesText converts Chat structured output into the
// Responses text configuration.
func chatResponseFormatToResponsesText(format *OpenAIResponseFormat) *ResponsesText {
	switch format.Type {
	case "json_object":
		return &ResponsesText{Format: map[string]any{"type": "json_object"}}
	case "json_schema":
		if format.JSONSchema == nil {
			return nil
		}
		out := map[string]any{
			"type":   "json_schema",
			"name":   format.JSONSchema.Name,
			"schema": format.JSONSchema.Schema,
		}
		if format.JSONSchema.Description != "" {
			out["description"] = format.JSONSchema.Description
		}
		if format.JSONSchema.Strict {
			out["strict"] = true
		}
		return &ResponsesText{Format: out}
	}
	return nil
}

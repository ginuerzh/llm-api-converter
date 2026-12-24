package convert

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"log/slog"
	"sort"
	"strconv"
	"strings"
)

// ---------------------------------------------------------------------------
// SSE event parsing
// ---------------------------------------------------------------------------

// isSSE reports whether body appears to be an SSE event by checking for
// known SSE field prefixes at the start of the data.
func isSSE(body []byte) bool {
	if len(body) == 0 {
		return false
	}
	switch {
	case bytes.HasPrefix(body, []byte("data:")):
		return true
	case bytes.HasPrefix(body, []byte("event:")):
		return true
	case bytes.HasPrefix(body, []byte("id:")):
		return true
	}
	return false
}

// parseSSEEvent parses raw SSE event bytes into fields.
func parseSSEEvent(raw []byte) *SSEEvent {
	evt := &SSEEvent{}
	for _, line := range bytes.Split(raw, []byte("\n")) {
		line = bytes.TrimSpace(line)
		if len(line) == 0 {
			continue
		}
		key, value, found := bytes.Cut(line, []byte(":"))
		if !found {
			continue
		}
		if len(value) > 0 && value[0] == ' ' {
			value = value[1:]
		}
		switch string(key) {
		case "event":
			evt.Event = string(value)
		case "data":
			if evt.Data != "" {
				evt.Data += "\n"
			}
			evt.Data += string(value)
		case "id":
			evt.ID = string(value)
		case "retry":
			if ms, err := strconv.Atoi(string(value)); err == nil && ms > 0 {
				evt.Retry = ms
			}
		}
	}
	return evt
}

// reconstructSSEEvent builds SSE-formatted bytes from the event fields.
func reconstructSSEEvent(evt *SSEEvent) []byte {
	var buf bytes.Buffer
	if evt.ID != "" {
		buf.WriteString("id: ")
		buf.WriteString(evt.ID)
		buf.WriteByte('\n')
	}
	if evt.Event != "" {
		buf.WriteString("event: ")
		buf.WriteString(evt.Event)
		buf.WriteByte('\n')
	}
	for _, line := range strings.Split(evt.Data, "\n") {
		buf.WriteString("data: ")
		buf.WriteString(line)
		buf.WriteByte('\n')
	}
	if evt.Retry > 0 {
		buf.WriteString("retry: ")
		buf.WriteString(strconv.Itoa(evt.Retry))
		buf.WriteByte('\n')
	}
	raw := buf.Bytes()
	if len(raw) > 0 && raw[len(raw)-1] == '\n' {
		raw = raw[:len(raw)-1]
	}
	return raw
}

// convertSSEEvent converts the JSON data payload inside an SSE event
// using Convert. Returns true if the data changed.
func convertSSEEvent(evt *SSEEvent, opts *ConvertOptions) bool {
	if evt.Data == "" {
		return false
	}
	converted, err := Convert([]byte(evt.Data), opts)
	if err != nil {
		slog.Debug("sse convert error, using original data", "err", err)
		return false
	}
	convertedStr := string(converted)
	if convertedStr == evt.Data {
		return false
	}
	evt.Data = convertedStr
	return true
}

// ---------------------------------------------------------------------------
// SSE conversion
// ---------------------------------------------------------------------------

// ConvertSSE parses SSE-formatted body, converts the JSON data payload,
// and reconstructs the SSE framing.
func ConvertSSE(body []byte, opts *ConvertOptions) ([]byte, error) {
	if opts == nil {
		opts = &ConvertOptions{Model: "deepseek-chat", MaxTokens: 8192}
	}
	if len(body) == 0 {
		return body, nil
	}

	// "[DONE]" => message_stop.
	if bytes.Equal(bytes.TrimSpace(body), []byte("data: [DONE]")) {
		return []byte("event: message_stop\ndata: {\"type\":\"message_stop\"}"), nil
	}

	// SSE comments (": ...") carry no data per spec.
	if len(body) > 0 {
		trimmed := bytes.TrimLeft(body, " \t\r\n")
		if len(trimmed) > 0 && trimmed[0] == ':' {
			return nil, nil
		}
	}

	evt := parseSSEEvent(body)
	if evt.Data == "" {
		return body, nil
	}

	// Protocol passthrough: when model-map declares a downstream protocol that
	// matches the data format, pass through with model rewrite instead of
	// converting. Uses body-primary detection with model map fallback for
	// SSE event payloads (e.g. message_start has type:"message_start").
	if opts.ModelMap != nil {
		var raw map[string]any
		if err := json.Unmarshal([]byte(evt.Data), &raw); err == nil {
			from := detectSource(raw)
			if from == ProtocolUnknown {
				model := extractModelFromData([]byte(evt.Data))
				_, to := resolveModel(model, ProtocolUnknown, opts.ModelMap)
				if to != ProtocolUnknown {
					from = to
				}
			}
			if from != ProtocolUnknown {
				model, _ := raw["model"].(string)
				targetModel, to := resolveModel(model, from, opts.ModelMap)
				if from == to {
					changed := false
					if targetModel != "" && targetModel != model {
						raw["model"] = targetModel
						changed = true
					}
					if from == ProtocolOpenAIChat && tidyOpenAIChunk(raw) {
						changed = true
					}
					if changed {
						if newData, err := json.Marshal(raw); err == nil {
							evt.Data = string(newData)
							slog.Debug("sse: protocol passthrough with rewrite", "model", targetModel)
							return reconstructSSEEvent(evt), nil
						}
					}
					slog.Debug("sse: protocol passthrough")
					return body, nil
				}
			}
		}
	}

	// Filter redacted_thinking SSE events when enabled.
	if opts.FilterRedactedThinking && isRedactedThinkingSSE(evt) {
		slog.Debug("filtered redacted_thinking SSE event", "event", evt.Event)
		return nil, nil
	}

	// Filter OpenRouter processing events (non-standard, sent before the
	// real stream starts). These have no detectable protocol and would
	// confuse downstream clients if forwarded as-is.
	if isOpenRouterProcessingEvent(evt) {
		slog.Debug("filtered OpenRouter processing SSE event", "event", evt.Event)
		return nil, nil
	}

	// Check for OpenAI streaming chunk: data payload with choices[].delta.
	if isOpenAIStreamChunk([]byte(evt.Data)) {
		return convertOpenAIStreamChunkToAnthropic(evt)
	}

	if isGeminiStreamChunk([]byte(evt.Data)) {
		return convertGeminiStreamChunk(evt, opts)
	}

	// Default: convert data payload with Convert().
	convertSSEEvent(evt, opts)
	return reconstructSSEEvent(evt), nil
}

// convertOpenAIStreamChunkToAnthropic converts an OpenAI SSE streaming delta
// to an Anthropic SSE event.
func convertOpenAIStreamChunkToAnthropic(evt *SSEEvent) ([]byte, error) {
	var chunk struct {
		Choices []struct {
			Index        int            `json:"index"`
			Delta        map[string]any `json:"delta"`
			FinishReason *string        `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.Unmarshal([]byte(evt.Data), &chunk); err != nil || len(chunk.Choices) == 0 {
		return reconstructSSEEvent(evt), nil
	}

	choice := chunk.Choices[0]

	if choice.FinishReason != nil && *choice.FinishReason != "" {
		stopReason := mapOpenAIStreamFinish(*choice.FinishReason)
		deltaJSON, _ := json.Marshal(map[string]any{
			"type": "message_delta",
			"delta": map[string]any{
				"stop_reason":   stopReason,
				"stop_sequence": nil,
			},
			"usage": map[string]any{"output_tokens": 0},
		})
		return []byte("event: message_delta\ndata: " + string(deltaJSON)), nil
	}

	if content, ok := choice.Delta["content"].(string); ok && content != "" {
		deltaJSON, _ := json.Marshal(map[string]any{
			"type":  "content_block_delta",
			"index": 0,
			"delta": map[string]any{"type": "text_delta", "text": content},
		})
		return []byte("event: content_block_delta\ndata: " + string(deltaJSON)), nil
	}

	if reasoning, ok := choice.Delta["reasoning_content"].(string); ok && reasoning != "" {
		deltaJSON, _ := json.Marshal(map[string]any{
			"type":  "content_block_delta",
			"index": 0,
			"delta": map[string]any{"type": "thinking_delta", "thinking": reasoning},
		})
		return []byte("event: content_block_delta\ndata: " + string(deltaJSON)), nil
	}

	return reconstructSSEEvent(evt), nil
}

// stripRedactedThinkingFromResponse removes redacted_thinking content blocks
// from a non-streaming Anthropic response body. Returns the original body
// unchanged when no redacted_thinking blocks are found.
func stripRedactedThinkingFromResponse(body []byte) []byte {
	var resp struct {
		Type    string             `json:"type"`
		Content []*json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal(body, &resp); err != nil {
		return body
	}
	if resp.Type != "message" || len(resp.Content) == 0 {
		return body
	}

	var filtered []json.RawMessage
	for _, block := range resp.Content {
		if block == nil {
			continue
		}
		var typ struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(*block, &typ); err != nil || typ.Type == "redacted_thinking" {
			continue
		}
		filtered = append(filtered, *block)
	}
	if len(filtered) == len(resp.Content) {
		return body
	}
	// Rebuild: unmarshal full body, patch content, re-marshal.
	var full map[string]any
	if err := json.Unmarshal(body, &full); err != nil {
		return body
	}
	content := make([]any, len(filtered))
	for i, b := range filtered {
		var v any
		if json.Unmarshal(b, &v) == nil {
			content[i] = v
		}
	}
	full["content"] = content
	patched, err := json.Marshal(full)
	if err != nil {
		return body
	}
	return patched
}

// isRedactedThinkingSSE checks if an SSE event contains a redacted_thinking
// content block (content_block_start or content_block_delta).
func isRedactedThinkingSSE(evt *SSEEvent) bool {
	if evt.Data == "" {
		return false
	}
	var raw struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal([]byte(evt.Data), &raw); err != nil {
		return false
	}
	switch raw.Type {
	case "content_block_start":
		var cbs struct {
			ContentBlock struct {
				Type string `json:"type"`
			} `json:"content_block"`
		}
		if err := json.Unmarshal([]byte(evt.Data), &cbs); err != nil {
			return false
		}
		return cbs.ContentBlock.Type == "redacted_thinking"
	case "content_block_delta":
		var cbd struct {
			Delta struct {
				Type string `json:"type"`
			} `json:"delta"`
		}
		if err := json.Unmarshal([]byte(evt.Data), &cbd); err != nil {
			return false
		}
		return cbd.Delta.Type == "redacted_thinking_delta"
	}
	return false
}

// isOpenRouterProcessingEvent detects OpenRouter's non-standard SSE events
// (event: OPENROUTER PROCESSING, data: {"type":"processing",...}).
func isOpenRouterProcessingEvent(evt *SSEEvent) bool {
	if evt.Event == "OPENROUTER PROCESSING" {
		return true
	}
	if evt.Data == "" {
		return false
	}
	var raw struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal([]byte(evt.Data), &raw); err != nil {
		return false
	}
	return raw.Type == "processing"
}

// mapOpenAIStreamFinish converts an OpenAI finish_reason to an Anthropic stop_reason.
func mapOpenAIStreamFinish(reason string) string {
	return normalizeOpenAIStopReason(reason)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// StripProviderPrefix removes a leading "provider/" segment from model names.
func StripProviderPrefix(model string) string {
	if i := strings.IndexByte(model, '/'); i >= 0 {
		return model[i+1:]
	}
	return model
}

// extractModelFromData extracts the "model" field from raw JSON data.
// Handles nested model in "message" field (Anthropic message_start event).
func extractModelFromData(data []byte) string {
	var raw struct {
		Model   string `json:"model"`
		Message struct {
			Model string `json:"model"`
		} `json:"message"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return ""
	}
	if raw.Model != "" {
		return raw.Model
	}
	return raw.Message.Model
}

// isOpenAIStreamChunk detects an OpenAI SSE streaming data payload.
func isOpenAIStreamChunk(data []byte) bool {
	var raw map[string]any
	if err := json.Unmarshal(data, &raw); err != nil {
		return false
	}
	choices, ok := raw["choices"].([]any)
	if !ok || len(choices) == 0 {
		return false
	}
	if choice, ok := choices[0].(map[string]any); ok {
		if _, ok := choice["delta"]; ok {
			return true
		}
	}
	return false
}

// ---------------------------------------------------------------------------
// Convert — main entry point
// ---------------------------------------------------------------------------

// Convert detects the input format via body structure (primary) with URI
// metadata as optional fallback, then converts between protocols.
// On request: stores the detected source protocol in Session.From for the
// response path. On response: reads Session.From as the client protocol.
func Convert(body []byte, opts *ConvertOptions) ([]byte, error) {
	if opts == nil {
		opts = &ConvertOptions{Model: "deepseek-chat", MaxTokens: 8192}
	}

	if len(body) == 0 {
		return body, nil
	}

	// SSE framing => ConvertSSE.
	if isSSE(body) {
		slog.Debug("SSE framing => ConvertSSE")
		return ConvertSSE(body, opts)
	}

	// SSE comments (": ...") carry no data per SSE spec. OpenRouter sends
	// ": OPENROUTER PROCESSING" as a keepalive. Drop them silently.
	if len(body) > 0 {
		trimmed := bytes.TrimLeft(body, " \t\r\n")
		if len(trimmed) > 0 && trimmed[0] == ':' {
			return nil, nil
		}
	}

	// Parse as JSON. NDJSON arrays of Gemini streaming chunks arrive
	// as a top-level JSON array; unwrap and convert each element.
	if len(body) > 0 && body[0] == '[' {
		if arr, ok := parseJSONArray(body); ok && len(arr) > 0 {
			return convertGeminiNDJSONArray(arr, opts)
		}
	}
	var raw map[string]any
	if err := json.Unmarshal(body, &raw); err != nil {
		// NDJSON: newline-separated JSON objects (Gemini streaming response
		// without SSE framing, common with streamGenerateContent).
		if chunks := parseNDJSONChunks(body); len(chunks) > 0 {
			return convertGeminiNDJSONArray(chunks, opts)
		}
		slog.Debug("not JSON, passing through", "err", err)
		return body, nil
	}

	// Log error fields.
	if errVal, ok := raw["error"]; ok {
		switch v := errVal.(type) {
		case map[string]any:
			if msg, _ := v["message"].(string); msg != "" {
				slog.Warn("response contains error", "message", msg, "type", v["type"])
			} else {
				slog.Warn("response contains error", "error", errVal)
			}
		default:
			slog.Warn("response contains error", "error", errVal)
		}
	}

	// Upstream error bodies are passed through unchanged for every protocol.
	// Converting them would produce an empty successful response instead of
	// surfacing the upstream failure.
	if errVal, ok := raw["error"]; ok && errVal != nil {
		return body, nil
	}

	// Body-primary protocol detection (authoritative).
	source := detectSource(raw)
	dir := DirectionRequest
	if opts.Direction == "response" {
		dir = DirectionResponse
	}

	// Optional URI fallback for minimal requests with no distinguishing features.
	if source == ProtocolUnknown {
		source = detectByURI(opts.URI, dir)
	}

	if source == ProtocolUnknown {
		slog.Debug("unknown format, passing through")
		return body, nil
	}

	slog.Debug("detected protocol", "protocol", source.String(), "direction", opts.Direction)

	// Responses API session routing — check before protocol-specific handling.
	if opts.SessionStore != nil && opts.SID != "" {
		if sess := opts.SessionStore.Get(opts.SID); sess != nil && sess.IsResponses {
			slog.Debug("Responses session upstream response => converting back")
			return convertToResponsesResponse(body, opts)
		}
	}

	// Responses API uses its own routing.
	if source == ProtocolOpenAIResponses {
		if dir == DirectionRequest {
			slog.Debug("Responses request => converting")
			if opts.SID != "" && opts.SessionStore != nil {
				sess := &Session{ID: opts.SID, From: source, IsResponses: true}
				opts.SessionStore.Set(opts.SID, sess)
			}
			return convertResponsesRequest(body, opts)
		}
		// A Responses reply may need conversion when the client is not a
		// Responses client (for example an Anthropic client). Fall through to
		// the normal response path, which resolves the client protocol and
		// dispatches the registered pair.
	}

	// Resolve downstream protocol from model map.
	model, _ := raw["model"].(string)
	targetModel, downstream := resolveModel(model, source, opts.ModelMap)
	opts.ResolvedModel = targetModel

	if dir == DirectionRequest {
		// Request path: store both protocols for the response and stream paths.
		if opts.SID != "" && opts.SessionStore != nil {
			opts.SessionStore.Set(opts.SID, &Session{ID: opts.SID, From: source, To: downstream})
		}

		// Passthrough if source matches downstream protocol.
		if source == downstream || downstream == ProtocolUnknown {
			out, err := passthrough(raw, targetModel, opts, body)
			if err != nil {
				return nil, err
			}
			return geminiToolReplayPassthrough(out, targetModel), nil
		}

		// Convert source => downstream protocol.
		if convertFn, ok := conversions[ConversionKey{source, downstream}]; ok {
			slog.Debug("converting request", "from", source.String(), "to", downstream.String(), "model", targetModel)
			converted, err := convertFn(body, opts)
			if err != nil {
				return nil, fmt.Errorf("convert %s=>%s: %w", source.String(), downstream.String(), err)
			}
			return converted, nil
		}

		// A Responses upstream without a registered converter must fail loudly:
		// forwarding the client body unchanged produces an upstream 400 that
		// names the wrong field (for example messages instead of input).
		if downstream == ProtocolOpenAIResponses {
			return nil, fmt.Errorf("no converter for %s=>%s", source, downstream)
		}
		slog.Debug("no converter for request pair, passing through", "from", source.String(), "to", downstream.String())
		out, err := passthrough(raw, targetModel, opts, body)
		if err != nil {
			return nil, err
		}
		return geminiToolReplayPassthrough(out, targetModel), nil
	}

	// Response path: source is the downstream protocol (detected from body).
	// Determine client protocol from session or URI fallback.
	client := ProtocolUnknown
	if opts.SessionStore != nil && opts.SID != "" {
		if sess := opts.SessionStore.Get(opts.SID); sess != nil {
			client = sess.From
		}
		// Non-streaming request/response pair is complete; free the entry.
		// The next request on this SID (HTTP keep-alive) re-stores before use.
		opts.SessionStore.Delete(opts.SID)
	}
	if client == ProtocolUnknown {
		client = detectByURI(opts.URI, DirectionRequest)
	}

	// Passthrough: body format matches client protocol.
	if client != ProtocolUnknown && source == client {
		out, err := passthrough(raw, targetModel, opts, body)
		if err != nil {
			return nil, err
		}
		if opts.FilterRedactedThinking && source == ProtocolAnthropic {
			out = stripRedactedThinkingFromResponse(out)
		}
		return out, nil
	}

	// Convert if source differs from client.
	if client != ProtocolUnknown {
		if convertFn, ok := conversions[ConversionKey{source, client}]; ok {
			slog.Debug("converting response", "from", source.String(), "to", client.String(), "model", targetModel)
			converted, err := convertFn(body, opts)
			if err != nil {
				return nil, fmt.Errorf("convert %s=>%s: %w", source.String(), client.String(), err)
			}
			return converted, nil
		}
	}

	// Fallback passthrough.
	return passthrough(raw, targetModel, opts, body)
}

// passthrough rewrites the model field and injects max_completion_tokens.
// Model replacement is done at byte level to preserve JSON field order.
// Returns the original body unchanged when nothing is modified.
// geminiToolReplayPassthrough applies the Gemini thought-signature sentinel to
// OpenAI Chat requests that bypass conversion (chat→chat passthrough). The
// Anthropic→OpenAI seam cannot cover these: OpenCode speaks OpenAI Chat
// inbound, and the 2026-11-17 fable incident (HTTP 400 at tool call position
// 583) proved the passthrough path needs the same guard. Unknown keys are
// preserved by editing the decoded map, and bodies without assistant tool
// calls are returned byte-identical.
func geminiToolReplayPassthrough(body []byte, targetModel string) []byte {
	if classifyModel(targetModel).signatureScheme != "openai_toolcall_gemini" {
		return body
	}
	var raw map[string]any
	if err := json.Unmarshal(body, &raw); err != nil {
		return body
	}
	messages, ok := raw["messages"].([]any)
	if !ok {
		return body
	}
	changed := false
	for _, item := range messages {
		msg, ok := item.(map[string]any)
		if !ok || msg["role"] != "assistant" {
			continue
		}
		tools, ok := msg["tool_calls"].([]any)
		if !ok {
			continue
		}
		for _, entry := range tools {
			call, ok := entry.(map[string]any)
			if !ok {
				continue
			}
			call["extra_content"] = map[string]any{
				"google": map[string]any{"thought_signature": thoughtSignatureSentinel},
			}
			changed = true
		}
	}
	if !changed {
		return body
	}
	out, err := json.Marshal(raw)
	if err != nil {
		return body
	}
	return out
}

func passthrough(raw map[string]any, targetModel string, opts *ConvertOptions, originalBody []byte) ([]byte, error) {
	modelChanged := false
	if targetModel != "" && raw["model"] != targetModel {
		raw["model"] = targetModel
		modelChanged = true
	}

	tokensInjected := false
	if opts.MaxTokens > 0 {
		if _, hasMT := raw["max_tokens"]; !hasMT {
			if _, hasMCT := raw["max_completion_tokens"]; !hasMCT {
				if _, hasMsg := raw["messages"]; hasMsg {
					raw["max_completion_tokens"] = opts.MaxTokens
					tokensInjected = true
				}
			}
		}
	}

	if modelChanged || tokensInjected {
		// Model-only: replace in original bytes to preserve field order.
		if modelChanged && !tokensInjected {
			if result, ok := ReplaceTopLevelModel(originalBody, targetModel); ok {
				slog.Debug("passthrough with model rewrite (byte-level)", "model", targetModel)
				return result, nil
			}
		}
		if modified, err := json.Marshal(raw); err == nil {
			slog.Debug("passthrough with rewrite", "model", targetModel)
			return modified, nil
		}
	}
	slog.Debug("passthrough unchanged")
	return originalBody, nil
}

// ReplaceTopLevelModel replaces only the top-level JSON "model" value in body,
// preserving field order and raw bytes for all other fields (such as nested
// "model" strings inside messages or safeguards payloads). If duplicate
// top-level "model" keys are present, the last one is rewritten to match
// encoding/json.Unmarshal precedence.
func ReplaceTopLevelModel(body []byte, targetModel string) ([]byte, bool) {
	dec := json.NewDecoder(bytes.NewReader(body))
	tok, err := dec.Token()
	if err != nil {
		return nil, false
	}
	if delim, ok := tok.(json.Delim); !ok || delim != '{' {
		return nil, false
	}
	var lastStart, lastEnd int64
	found := false
	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			return nil, false
		}
		key, ok := keyTok.(string)
		if !ok {
			return nil, false
		}
		valStart := dec.InputOffset()
		if !skipJSONValue(dec) {
			return nil, false
		}
		valEnd := dec.InputOffset()
		if key != "model" {
			continue
		}
		colon := bytes.IndexByte(body[valStart:valEnd], ':')
		if colon < 0 {
			return nil, false
		}
		vStart := valStart + int64(colon) + 1
		for vStart < valEnd && isJSONSpace(body[vStart]) {
			vStart++
		}
		vEnd := valEnd
		for vEnd > vStart && isJSONSpace(body[vEnd-1]) {
			vEnd--
		}
		lastStart, lastEnd = vStart, vEnd
		found = true
	}
	if !found || !json.Valid(body) {
		return nil, false
	}
	quoted, err := json.Marshal(targetModel)
	if err != nil {
		return nil, false
	}
	if bytes.Equal(body[lastStart:lastEnd], quoted) {
		return body, true
	}
	out := make([]byte, 0, len(body)-int(lastEnd-lastStart)+len(quoted))
	out = append(out, body[:lastStart]...)
	out = append(out, quoted...)
	out = append(out, body[lastEnd:]...)
	return out, true
}

func skipJSONValue(dec *json.Decoder) bool {
	depth := 0
	for {
		tok, err := dec.Token()
		if err != nil {
			return false
		}
		if d, ok := tok.(json.Delim); ok {
			switch d {
			case '{', '[':
				depth++
			case '}', ']':
				depth--
			}
		}
		if depth == 0 {
			return true
		}
	}
}

func isJSONSpace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\r' || b == '\n'
}

// ---------------------------------------------------------------------------
// SSE stream lifecycle
// ---------------------------------------------------------------------------

// extractSSEPayload parses SSE event text and returns just the data payload.
func extractSSEPayload(data []byte) []byte {
	evt := parseSSEEvent(data)
	if evt.Data == "[DONE]" {
		return nil
	}
	if evt.Data != "" {
		return []byte(evt.Data)
	}
	return data
}

// newStreamConverterFromData resolves the model from data and returns a StreamConverter.
func newStreamConverterFromData(data []byte, opts *ConvertOptions) *StreamConverter {
	streamModel := opts.Model
	if model := extractModelFromData(data); model != "" {
		streamModel = model
		if opts.ModelMap != nil {
			if target, _ := resolveModel(model, ProtocolOpenAIChat, opts.ModelMap); target != "" {
				streamModel = target
			}
		}
	}
	if opts.RequestModel != "" {
		streamModel = opts.RequestModel
	} else if opts.ModelMap != nil {
		if sourcePrefix := opts.ModelMap.SourcePrefix(streamModel); sourcePrefix != "" {
			streamModel = sourcePrefix
		}
	}
	return NewStreamConverter(streamModel, opts.ReasoningCache, opts.DeclaredTools)
}

// isStreamErrorPayload reports whether an SSE payload is a bare terminal
// error event rather than a streaming content event.
func isStreamErrorPayload(payload []byte) bool {
	var raw map[string]any
	if err := json.Unmarshal(payload, &raw); err != nil {
		return false
	}
	typ, _ := raw["type"].(string)
	return typ == "error"
}

// HandleSSEEvent processes an SSE stream lifecycle event.
func HandleSSEEvent(sid, phase string, eventIndex int, data []byte, opts *ConvertOptions) ([]byte, error) {
	store := opts.SessionStore

	// Responses API sessions use their own stream handlers.
	if store != nil {
		if sess := store.Get(sid); sess != nil && sess.IsResponses {
			return handleResponsesSSEEvent(sid, phase, eventIndex, data, opts)
		}
	}

	if len(data) > 0 {
		trimmed := bytes.TrimLeft(data, " \t\r\n")
		if len(trimmed) > 0 && trimmed[0] == ':' {
			slog.Debug("skipping SSE comment", "body", string(bytes.TrimSpace(data)))
			return nil, nil
		}
	}

	switch StreamPhase(phase) {
	case StreamPhaseStart:
		// Body-primary detection from the initial SSE data payload.
		payload := extractSSEPayload(data)
		from := ProtocolUnknown
		if payload != nil {
			var raw map[string]any
			if err := json.Unmarshal(payload, &raw); err == nil {
				from = detectSource(raw)
			}
		}

		// URI fallback for minimal event payloads (e.g. message_start).
		dir := DirectionRequest
		if opts.Direction == "response" {
			dir = DirectionResponse
		}
		if from == ProtocolUnknown {
			from = detectByURI(opts.URI, dir)
		}

		// NDJSON: newline-separated Gemini streaming chunks without proper SSE
		// framing (no data: prefix, no \n\n delimiter). Common when Gemini's
		// streamGenerateContent endpoint returns multiple JSON objects separated
		// by newlines wrapped in a text/event-stream Content-Type header, which
		// causes the sniffer's SSE splitter to treat the whole body as one event.
		var ndjsonChunks []map[string]any
		if from == ProtocolUnknown && payload != nil {
			ndjsonChunks = parseNDJSONChunks(payload)
			if len(ndjsonChunks) > 0 {
				from = ProtocolGemini
			}
		}

		// Target protocol = the client protocol. Prefer the value stored on the
		// request path (authoritative — makes streaming symmetric with the non-
		// streaming response path); fall back to model-map resolution when no
		// request session exists (old sniffer, or stateless usage).
		target := ProtocolUnknown
		var sess *Session
		if store != nil {
			if s := store.Get(sid); s != nil {
				sess = s
				target = s.From
			}
		}
		model := extractModelFromData(payload)
		if target == ProtocolUnknown {
			target = detectByURI(opts.URI, DirectionRequest)
		}
		if target == ProtocolUnknown {
			_, target = resolveModel(model, from, opts.ModelMap)
		}

		// The request path records the upstream protocol. When it is a
		// Responses upstream and the client is Anthropic, do not let a bare
		// error event classify as Anthropic and take the passthrough branch.
		if sess != nil && sess.To == ProtocolOpenAIResponses && target == ProtocolAnthropic {
			from = ProtocolOpenAIResponses
		}

		// Model map fallback when body + URI can't classify the event.
		if from == ProtocolUnknown && target != ProtocolUnknown {
			from = target
		}

		// A bare error payload with no session must not be mistaken for an
		// Anthropic client stream and passed through raw. Normalize it for the
		// Anthropic client instead, but leave a real Anthropic passthrough
		// (session To == Anthropic) untouched.
		if target == ProtocolAnthropic && (sess == nil || sess.To == ProtocolOpenAIResponses) && payload != nil && isStreamErrorPayload(payload) {
			model := opts.RequestModel
			if model == "" {
				model = opts.ResolvedModel
			}
			if model == "" {
				model = opts.Model
			}
			handler := NewResponsesToAnthropicStreamConverter(model, opts)
			if store != nil {
				store.Set(sid, &Session{ID: sid, From: target, To: ProtocolOpenAIResponses, StreamHandler: handler})
			}
			return handler.HandleChunk(payload)
		}

		// Passthrough: chunk format matches client protocol.
		if from != ProtocolUnknown && from == target {
			sourceModel := opts.RequestModel
			if sourceModel == "" && model != "" && opts.ModelMap != nil {
				if prefix := opts.ModelMap.SourcePrefix(model); prefix != "" {
					sourceModel = prefix
				}
			}
			handler := NewPassthroughStreamHandler(sourceModel, target, opts.FilterRedactedThinking)
			if store != nil {
				store.Set(sid, &Session{ID: sid, From: target, To: from, StreamHandler: handler})
			}
			if len(data) > 0 {
				// A stream that opens with the upstream sentinel must neither
				// forward it nor lose it: the end phase re-emits exactly one.
				if extractSSEPayload(data) == nil {
					handler.markTerminal()
					return nil, nil
				}
				return handler.HandleChunk(data)
			}
			return nil, nil
		}

		// Gemini client on an Anthropic/OpenAI upstream: write the upstream
		// stream back as Gemini generateContent chunks.
		if target == ProtocolGemini && from != ProtocolGemini && from != ProtocolUnknown {
			model := opts.RequestModel
			if model == "" {
				model = opts.ResolvedModel
			}
			if model == "" {
				model = opts.Model
			}
			var handler responsesStreamHandler
			switch from {
			case ProtocolAnthropic:
				handler = NewAnthropicToGeminiStreamConverter(model, opts)
			case ProtocolOpenAIChat:
				handler = NewOpenAIToGeminiStreamConverter(model, opts)
			}
			if handler != nil {
				if store != nil {
					store.Set(sid, &Session{ID: sid, From: target, To: from, StreamHandler: handler})
				}
				startData := handler.HandleStreamStart()
				if len(data) > 0 {
					if payload := extractSSEPayload(data); payload != nil {
						chunkData, err := handler.HandleChunk(payload)
						if err != nil {
							return startData, err
						}
						if len(chunkData) > 0 {
							if len(startData) > 0 {
								return append(startData, append([]byte("\n\n"), chunkData...)...), nil
							}
							return chunkData, nil
						}
					}
				}
				return startData, nil
			}
		}

		// Responses SSE -> Anthropic: the client is Anthropic and the
		// upstream recorded on the request path is Responses.
		if from == ProtocolOpenAIResponses && target == ProtocolAnthropic {
			model := opts.RequestModel
			if model == "" {
				model = opts.ResolvedModel
			}
			if model == "" {
				model = opts.Model
			}
			handler := NewResponsesToAnthropicStreamConverter(model, opts)
			if store != nil {
				store.Set(sid, &Session{ID: sid, From: target, To: from, StreamHandler: handler})
			}
			startData := handler.HandleStreamStart()
			if len(data) > 0 {
				if payload := extractSSEPayload(data); payload != nil {
					chunkData, err := handler.HandleChunk(payload)
					if err != nil {
						return startData, err
					}
					if len(chunkData) > 0 {
						if len(startData) > 0 {
							return append(startData, append([]byte("\n\n"), chunkData...)...), nil
						}
						return chunkData, nil
					}
				}
			}
			return startData, nil
		}

		// Anthropic SSE -> OpenAI Chat: the reverse of StreamConverter.
		// Without this branch an OpenAI client on an Anthropic upstream
		// receives Anthropic events.
		if from == ProtocolAnthropic && target == ProtocolOpenAIChat {
			model := opts.RequestModel
			if model == "" {
				model = opts.ResolvedModel
			}
			if model == "" {
				model = opts.Model
			}
			handler := NewAnthropicToOpenAIStreamConverter(model, opts)
			if store != nil {
				store.Set(sid, &Session{ID: sid, From: target, To: from, StreamHandler: handler})
			}
			startData := handler.HandleStreamStart()
			if len(data) > 0 {
				if payload := extractSSEPayload(data); payload != nil {
					chunkData, err := handler.HandleChunk(payload)
					if err != nil {
						return startData, err
					}
					if len(chunkData) > 0 {
						if len(startData) > 0 {
							return append(startData, append([]byte("\n\n"), chunkData...)...), nil
						}
						return chunkData, nil
					}
				}
			}
			return startData, nil
		}

		// Responses SSE -> OpenAI Chat: the client is Chat and the upstream
		// recorded on the request path is Responses.
		if from == ProtocolOpenAIResponses && target == ProtocolOpenAIChat {
			model := opts.RequestModel
			if model == "" {
				model = opts.ResolvedModel
			}
			if model == "" {
				model = opts.Model
			}
			handler := NewResponsesToOpenAIStreamConverter(model, opts)
			if store != nil {
				store.Set(sid, &Session{ID: sid, From: target, To: from, StreamHandler: handler})
			}
			startData := handler.HandleStreamStart()
			if len(data) > 0 {
				if payload := extractSSEPayload(data); payload != nil {
					chunkData, err := handler.HandleChunk(payload)
					if err != nil {
						return startData, err
					}
					if len(chunkData) > 0 {
						if len(startData) > 0 {
							return append(startData, append([]byte("\n\n"), chunkData...)...), nil
						}
						return chunkData, nil
					}
				}
			}
			return startData, nil
		}

		// Gemini streaming: each SSE chunk is a complete GeminiChatResponse,
		// independently convertible to the target protocol via a streaming
		// state machine that emits the correct event/delta format per chunk.
		if from == ProtocolGemini && target != ProtocolUnknown && from != target {
			var handler responsesStreamHandler
			model := opts.RequestModel
			if model == "" {
				model = opts.ResolvedModel
			}
			switch target {
			case ProtocolOpenAIChat:
				handler = NewGeminiToOpenAIStreamConverter(model, opts)
			case ProtocolAnthropic:
				handler = NewGeminiToAnthropicStreamConverter(model, opts)
			}
			if handler != nil {
				if store != nil {
					store.Set(sid, &Session{ID: sid, From: target, To: from, StreamHandler: handler})
				}
				startData := handler.HandleStreamStart()

				if len(ndjsonChunks) > 0 {
					// NDJSON: process all chunks through the stream
					// converter and emit end events in one shot.
					var parts [][]byte
					if len(startData) > 0 {
						parts = append(parts, startData)
					}
					for _, chunk := range ndjsonChunks {
						b, _ := json.Marshal(chunk)
						out, err := handler.HandleChunk(b)
						if err != nil {
							return bytes.Join(parts, []byte("\n\n")), err
						}
						if len(out) > 0 {
							parts = append(parts, out)
						}
					}
					endData := handler.HandleStreamEnd()
					if len(endData) > 0 {
						parts = append(parts, endData)
					}
					return bytes.Join(parts, []byte("\n\n")), nil
				}

				if len(data) > 0 {
					payload := extractSSEPayload(data)
					if payload != nil {
						chunkData, err := handler.HandleChunk(payload)
						if err != nil {
							return startData, err
						}
						if len(chunkData) > 0 {
							if len(startData) > 0 {
								return append(startData, append([]byte("\n\n"), chunkData...)...), nil
							}
							return chunkData, nil
						}
					}
				}
				return startData, nil
			}
		}

		// Create stream converter (OpenAI deltas => Anthropic SSE).
		// Create stream converter (OpenAI deltas => Anthropic SSE).
		sc := newStreamConverterFromData(data, opts)
		if store != nil {
			store.Set(sid, &Session{ID: sid, From: target, To: from, StreamHandler: sc})
		}

		startData := sc.HandleStreamStart()
		if len(data) > 0 {
			payload := extractSSEPayload(data)
			if payload != nil {
				chunkData, err := sc.HandleChunk(payload)
				if err != nil {
					return startData, err
				}
				if len(chunkData) > 0 {
					return append(startData, append([]byte("\n\n"), chunkData...)...), nil
				}
			}
		}
		return startData, nil

	case StreamPhaseEvent:
		payload := extractSSEPayload(data)
		if payload == nil {
			// Upstream [DONE]: never forwarded here, so that the end phase can
			// terminate every chat stream with exactly one sentinel.
			if store != nil {
				if sess := store.Get(sid); sess != nil {
					if ph, ok := sess.StreamHandler.(*PassthroughStreamHandler); ok {
						ph.markTerminal()
					}
				}
			}
			return []byte{}, nil
		}

		var handler responsesStreamHandler
		if store != nil {
			if sess := store.Get(sid); sess != nil {
				handler = sess.StreamHandler
			}
		}

		if handler == nil {
			// A session can disappear mid-stream: the store may evict it, the
			// process may restart, or the peer may abort. Never change protocols
			// on a guess — when the event already speaks the client's protocol
			// (the common chat-in/chat-out case), forward it unchanged and let
			// the end phase close the stream. Guessing a stateful converter here
			// rewrites the rest of the answer into another protocol, and the
			// client then sees a stream that never carries finish_reason.
			target := detectByURI(opts.URI, DirectionRequest)
			detected := ProtocolUnknown
			if payload != nil {
				var raw map[string]any
				if err := json.Unmarshal(payload, &raw); err == nil {
					detected = detectSource(raw)
				}
			}
			if target != ProtocolUnknown && detected == target {
				sourceModel := opts.RequestModel
				if sourceModel == "" && opts.ModelMap != nil {
					if m := extractModelFromData(payload); m != "" {
						sourceModel = opts.ModelMap.SourcePrefix(m)
					}
				}
				ph := NewPassthroughStreamHandler(sourceModel, target, opts.FilterRedactedThinking)
				if store != nil {
					store.Set(sid, &Session{ID: sid, From: target, To: detected, StreamHandler: ph})
				}
				handler = ph
			} else {
				slog.Warn("HandleSSEEvent: unknown stream, creating from data",
					"sid", sid, "detected", detected, "target", target)
				sc := newStreamConverterFromData(payload, opts)
				if store != nil {
					store.Set(sid, &Session{ID: sid, StreamHandler: sc})
				}
				handler = sc
				startData := sc.HandleStreamStart()
				chunkData, err := sc.HandleChunk(payload)
				if err != nil {
					return startData, err
				}
				if len(chunkData) > 0 {
					return append(startData, append([]byte("\n\n"), chunkData...)...), nil
				}
				return startData, nil
			}
		}

		// Capture thoughtSignature from Gemini functionCall parts for next request.
		if payload != nil {
			var probe struct {
				Candidates []struct {
					Content struct {
						Parts []GeminiPart `json:"parts"`
					} `json:"content"`
				} `json:"candidates"`
			}
			if json.Unmarshal(payload, &probe) == nil {
				for _, cand := range probe.Candidates {
					for _, part := range cand.Content.Parts {
						if part.FunctionCall != nil && part.ThoughtSignature != "" {
							if store != nil {
								store.SetThoughtSig(sid, part.FunctionCall.Name, part.ThoughtSignature)
							}
						}
					}
				}
			}
		}

		// Passthrough handlers expect SSE-framed input from the start
		// phase, but extractSSEPayload strips framing. Pass the raw
		// SSE event to preserve proper formatting for the client.
		chunkInput := payload
		if _, ok := handler.(*PassthroughStreamHandler); ok {
			chunkInput = data
		}
		out, err := handler.HandleChunk(chunkInput)
		if err != nil {
			return nil, err
		}
		if out == nil {
			return []byte{}, nil
		}
		return out, nil

	case StreamPhaseEnd:
		var handler responsesStreamHandler
		if store != nil {
			if sess := store.Get(sid); sess != nil {
				handler = sess.StreamHandler
			}
			store.Delete(sid)
		}
		if handler == nil {
			slog.Warn("HandleSSEEvent: unknown stream for end phase", "sid", sid)
			return nil, nil
		}
		// Passthrough streams decide their own terminal: a chat stream needs the
		// [DONE] sentinel, and a stream that ended without a terminal marker is
		// reported as a truncation instead of closing as a successful turn.
		if ph, ok := handler.(*PassthroughStreamHandler); ok {
			return ph.EndStream(opts.ErrorMsg), nil
		}
		// GOST reports interrupted streams through stream_error metadata. An
		// interrupted stream must surface as an error, not as a normal close:
		// a synthesized message_stop would report truncated output (including
		// partial tool arguments) as a successful response. Every stateful
		// converter now provides a terminal, JSON-safe error event.
		if opts.ErrorMsg != "" {
			switch handler.(type) {
			case *StreamConverter, *AnthropicToOpenAIStreamConverter,
				*GeminiToOpenAIStreamConverter, *GeminiToAnthropicStreamConverter,
				*AnthropicToGeminiStreamConverter, *OpenAIToGeminiStreamConverter,
				*ResponsesToAnthropicStreamConverter, *ResponsesToOpenAIStreamConverter:
				return handler.EmitError(opts.ErrorMsg), nil
			}
		}
		return handler.HandleStreamEnd(), nil

	case StreamPhaseError:
		var handler responsesStreamHandler
		if store != nil {
			if sess := store.Get(sid); sess != nil {
				handler = sess.StreamHandler
			}
			store.Delete(sid)
		}
		msg := "stream error"
		if opts.ErrorMsg != "" {
			msg = opts.ErrorMsg
		}
		if handler != nil {
			return handler.EmitError(msg), nil
		}
		return nil, nil
	}

	return nil, fmt.Errorf("unknown sse_phase: %s", phase)
}

// handleResponsesSSEEvent routes SSE lifecycle events for Responses API sessions.
func handleResponsesSSEEvent(sid, phase string, _ int, data []byte, opts *ConvertOptions) ([]byte, error) {
	store := opts.SessionStore

	switch StreamPhase(phase) {
	case StreamPhaseStart:
		payload := extractSSEPayload(data)
		model := opts.RequestModel
		if model == "" {
			if m := extractModelFromData(payload); m != "" {
				model, _ = resolveModel(m, ProtocolOpenAIResponses, opts.ModelMap)
			}
		}
		if model == "" {
			model = opts.Model
		}

		var handler responsesStreamHandler
		if isAnthropicStreamEvent(payload) {
			handler = NewAnthropicStreamConverter(model)
		} else {
			handler = NewResponsesStreamConverter(model)
			if opts.CodexToolContext != nil {
				handler.(*ResponsesStreamConverter).SetToolSpecs(opts.CodexToolContext.byChatName)
			}
		}
		if store != nil {
			store.Set(sid, &Session{ID: sid, IsResponses: true, StreamHandler: handler})
		}
		out := handler.HandleStreamStart()
		if payload != nil {
			chunk, err := handler.HandleChunk(payload)
			if err != nil {
				return out, err
			}
			if len(chunk) > 0 {
				return append(out, append([]byte("\n\n"), chunk...)...), nil
			}
		}
		return out, nil

	case StreamPhaseEvent:
		payload := extractSSEPayload(data)
		if payload == nil {
			return []byte{}, nil
		}
		var handler responsesStreamHandler
		if store != nil {
			if sess := store.Get(sid); sess != nil {
				handler = sess.StreamHandler
			}
		}
		if handler == nil {
			slog.Warn("HandleSSEEvent: unknown Responses stream, creating from data", "sid", sid)
			model := opts.RequestModel
			if model == "" {
				if m := extractModelFromData(payload); m != "" {
					model, _ = resolveModel(m, ProtocolOpenAIResponses, opts.ModelMap)
				}
			}
			if model == "" {
				model = opts.Model
			}
			if isAnthropicStreamEvent(payload) {
				handler = NewAnthropicStreamConverter(model)
			} else {
				handler = NewResponsesStreamConverter(model)
				if opts.CodexToolContext != nil {
					handler.(*ResponsesStreamConverter).SetToolSpecs(opts.CodexToolContext.byChatName)
				}
			}
			if store != nil {
				store.Set(sid, &Session{ID: sid, IsResponses: true, StreamHandler: handler})
			}
			startData := handler.HandleStreamStart()
			chunk, err := handler.HandleChunk(payload)
			if err != nil {
				return startData, err
			}
			if len(chunk) > 0 {
				return append(startData, append([]byte("\n\n"), chunk...)...), nil
			}
			return startData, nil
		}
		out, err := handler.HandleChunk(payload)
		if err != nil {
			return nil, err
		}
		if out == nil {
			return []byte{}, nil
		}
		return out, nil

	case StreamPhaseEnd:
		var handler responsesStreamHandler
		if store != nil {
			if sess := store.Get(sid); sess != nil {
				handler = sess.StreamHandler
			}
			store.Delete(sid)
		}
		if handler == nil {
			return nil, nil
		}
		// End-phase stream errors are only converted for the in-scope
		// Responses handlers; other handlers keep their previous end behavior.
		if opts.ErrorMsg != "" {
			switch handler.(type) {
			case *AnthropicStreamConverter, *ResponsesStreamConverter:
				return handler.EmitError(opts.ErrorMsg), nil
			}
		}
		return handler.HandleStreamEnd(), nil

	case StreamPhaseError:
		var handler responsesStreamHandler
		if store != nil {
			if sess := store.Get(sid); sess != nil {
				handler = sess.StreamHandler
			}
			store.Delete(sid)
		}
		msg := "stream error"
		if opts.ErrorMsg != "" {
			msg = opts.ErrorMsg
		}
		if handler != nil {
			return handler.EmitError(msg), nil
		}
		return nil, nil
	}
	return nil, nil
}

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

func ensureObjectSchema(raw any) any {
	m, ok := raw.(map[string]any)
	if !ok || m == nil {
		return map[string]any{"type": "object"}
	}
	if _, exists := m["type"]; !exists {
		m["type"] = "object"
	}
	return m
}

func sortOpenAITools(tools []OpenAITool) {
	sort.SliceStable(tools, func(i, j int) bool {
		return tools[i].Function.Name < tools[j].Function.Name
	})
}

func sortAnthropicTools(tools []AnthropicTool) {
	sort.SliceStable(tools, func(i, j int) bool {
		return tools[i].Name < tools[j].Name
	})
}

func ensureToolID(id string) string {
	if strings.HasPrefix(id, "toolu_") {
		return id
	}
	return "toolu_" + randHex(24)
}

// sanitizeAnthropicToolID maps a provider tool ID into the character set
// Anthropic accepts: [A-Za-z0-9_-]. The mapping is deterministic so an
// assistant tool_use and its matching tool_result still compare equal.
func sanitizeAnthropicToolID(id string) string {
	if id == "" {
		return ensureToolID("")
	}
	var b strings.Builder
	b.Grow(len(id))
	for i := 0; i < len(id); i++ {
		c := id[i]
		switch {
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c >= '0' && c <= '9', c == '_', c == '-':
			b.WriteByte(c)
		default:
			b.WriteByte('_')
		}
	}
	return b.String()
}

// intPtr returns a pointer to v, for optional numeric fields.
func intPtr(v int) *int { return &v }

func randHex(n int) string {
	b := make([]byte, (n+1)/2)
	if _, err := rand.Read(b); err != nil {
		for i := range b {
			b[i] = byte(i * 7)
		}
	}
	const hexd = "0123456789abcdef"
	out := make([]byte, n)
	for i := 0; i < n; i++ {
		out[i] = hexd[b[i/2]>>uint((i%2)*4)&0xf]
	}
	return string(out)
}

package convert

import (
	"encoding/json"
	"strings"
	"time"
)

// ResponsesToOpenAIStreamConverter turns an OpenAI Responses SSE stream into
// OpenAI Chat Completions delta chunks. It is used when an OpenAI Chat client
// talks to a Responses upstream, the reverse of ResponsesStreamConverter.
type ResponsesToOpenAIStreamConverter struct {
	model   string
	opts    *ConvertOptions
	id      string
	created int64
	started bool

	finished bool
	sawTool  bool
	usage    *OpenAIUsage

	// Tool call item id -> Chat tool_calls index.
	toolIndexByItem map[string]int
	nextTool        int
	toolArgsSent    map[string]bool

	// Text and reasoning item id -> whether a delta was emitted. A shim that
	// only sends the final item is recovered from the done event.
	textSent      map[string]bool
	reasoningSent map[string]bool
}

// NewResponsesToOpenAIStreamConverter creates a stream converter.
func NewResponsesToOpenAIStreamConverter(model string, opts ...*ConvertOptions) *ResponsesToOpenAIStreamConverter {
	c := &ResponsesToOpenAIStreamConverter{
		model:           model,
		id:              "chatcmpl-" + randHex(16),
		created:         time.Now().Unix(),
		toolIndexByItem: make(map[string]int),
		toolArgsSent:    make(map[string]bool),
		textSent:        make(map[string]bool),
		reasoningSent:   make(map[string]bool),
	}
	if len(opts) > 0 {
		c.opts = opts[0]
	}
	return c
}

// HandleStreamStart emits nothing: the role chunk is produced from
// response.created, or lazily by the first content event.
func (c *ResponsesToOpenAIStreamConverter) HandleStreamStart() []byte { return nil }

// HandleChunk processes one Responses SSE data payload.
func (c *ResponsesToOpenAIStreamConverter) HandleChunk(data []byte) ([]byte, error) {
	if c.finished {
		return nil, nil
	}
	var ev ResponsesStreamEvent
	if err := json.Unmarshal(data, &ev); err != nil {
		return nil, nil
	}

	var events [][]byte
	emit := func(delta OpenAIDelta, finish *string) {
		events = append(events, c.chunk(delta, finish))
	}

	switch ev.Type {
	case ResponseCreated, ResponseInProgress:
		if ev.Response != nil {
			c.applyResponse(ev.Response)
		}
		events = append(events, c.start()...)

	case ResponseOutputItemAdded:
		events = append(events, c.start()...)
		if ev.Item == nil {
			break
		}
		switch ev.Item.Type {
		case "function_call":
			idx := c.nextTool
			c.nextTool++
			c.toolIndexByItem[ev.Item.ID] = idx
			c.sawTool = true
			id := ev.Item.CallID
			if id == "" {
				id = ev.Item.ID
			}
			emit(OpenAIDelta{ToolCalls: []OpenAIDeltaToolCall{{
				Index: intPtr(idx),
				ID:    id,
				Type:  "function",
				Function: OpenAIFunctionCall{
					Name: ev.Item.Name,
				},
			}}}, nil)
		}

	case ResponseContentPartAdded:
		events = append(events, c.start()...)

	case ResponseOutputTextDelta:
		events = append(events, c.start()...)
		c.textSent[ev.ItemID] = true
		if ev.Delta != "" {
			emit(OpenAIDelta{Content: ev.Delta}, nil)
		}

	case ResponseOutputTextDone:
		events = append(events, c.start()...)
		if !c.textSent[ev.ItemID] && ev.TextDone != "" {
			c.textSent[ev.ItemID] = true
			emit(OpenAIDelta{Content: ev.TextDone}, nil)
		}

	case ResponseReasoningSummaryDelta, ResponseReasoningTextDelta:
		events = append(events, c.start()...)
		c.reasoningSent[ev.ItemID] = true
		if ev.Delta != "" {
			emit(OpenAIDelta{ReasoningContent: ev.Delta}, nil)
		}

	case ResponseReasoningSummaryDone, ResponseReasoningTextDone:
		events = append(events, c.start()...)
		if !c.reasoningSent[ev.ItemID] && ev.TextDone != "" {
			c.reasoningSent[ev.ItemID] = true
			emit(OpenAIDelta{ReasoningContent: ev.TextDone}, nil)
		}

	case ResponseFunctionCallArgumentsDelta:
		events = append(events, c.start()...)
		if idx, ok := c.toolIndexByItem[ev.ItemID]; ok {
			c.toolArgsSent[ev.ItemID] = true
			if ev.Delta != "" {
				emit(OpenAIDelta{ToolCalls: []OpenAIDeltaToolCall{{
					Index:    intPtr(idx),
					Function: OpenAIFunctionCall{Arguments: ev.Delta},
				}}}, nil)
			}
		}

	case ResponseFunctionCallArgumentsDone:
		events = append(events, c.start()...)
		if idx, ok := c.toolIndexByItem[ev.ItemID]; ok && !c.toolArgsSent[ev.ItemID] && ev.Arguments != "" {
			c.toolArgsSent[ev.ItemID] = true
			emit(OpenAIDelta{ToolCalls: []OpenAIDeltaToolCall{{
				Index:    intPtr(idx),
				Function: OpenAIFunctionCall{Arguments: ev.Arguments},
			}}}, nil)
		}

	case ResponseOutputItemDone:
		events = append(events, c.start()...)
		if ev.Item == nil {
			break
		}
		switch ev.Item.Type {
		case "function_call":
			if idx, ok := c.toolIndexByItem[ev.Item.ID]; ok && !c.toolArgsSent[ev.Item.ID] && ev.Item.Arguments != "" {
				c.toolArgsSent[ev.Item.ID] = true
				emit(OpenAIDelta{ToolCalls: []OpenAIDeltaToolCall{{
					Index:    intPtr(idx),
					Function: OpenAIFunctionCall{Arguments: ev.Item.Arguments},
				}}}, nil)
			}
		case "message":
			if !c.textSent[ev.Item.ID] {
				var text strings.Builder
				for _, part := range ev.Item.Content {
					if part.Type == "output_text" {
						text.WriteString(part.Text)
					}
				}
				if text.Len() > 0 {
					c.textSent[ev.Item.ID] = true
					emit(OpenAIDelta{Content: text.String()}, nil)
				}
			}
		case "reasoning":
			if !c.reasoningSent[ev.Item.ID] {
				var text strings.Builder
				for _, summary := range ev.Item.Summary {
					text.WriteString(summary.Text)
				}
				if text.Len() > 0 {
					c.reasoningSent[ev.Item.ID] = true
					emit(OpenAIDelta{ReasoningContent: text.String()}, nil)
				}
			}
		}

	case ResponseCompleted:
		if ev.Response != nil {
			c.applyResponse(ev.Response)
		}
		events = append(events, c.finish("stop")...)

	case ResponseIncomplete:
		reason := "length"
		if ev.Response != nil {
			c.applyResponse(ev.Response)
			if details, ok := ev.Response.IncompleteDetails.(map[string]any); ok {
				if r, _ := details["reason"].(string); r == "content_filter" {
					reason = "content_filter"
				}
			}
		}
		events = append(events, c.finish(reason)...)

	case ResponseFailed:
		if errEvent := c.EmitError(responseErrorMessage(ev)); errEvent != nil {
			events = append(events, errEvent)
		}

	case "error":
		msg := ev.Message
		if msg == "" {
			msg = nestedErrorMessage(ev.Error)
		}
		if msg == "" && ev.Response != nil {
			msg = nestedErrorMessage(ev.Response.Error)
		}
		if errEvent := c.EmitError(msg); errEvent != nil {
			events = append(events, errEvent)
		}

	default:
		events = append(events, c.start()...)
	}

	return joinSSE(events), nil
}

// HandleStreamEnd finishes a stream that ended without a terminal event, so a
// Chat client always sees a finish chunk and [DONE].
func (c *ResponsesToOpenAIStreamConverter) HandleStreamEnd() []byte {
	if c.finished {
		return nil
	}
	return joinSSE(c.finish("stop"))
}

// EmitError returns an OpenAI-formatted error chunk and marks the stream
// finished. It is terminal: a late end-phase error cannot follow a completed
// response.
func (c *ResponsesToOpenAIStreamConverter) EmitError(message string) []byte {
	if c.finished {
		return nil
	}
	c.finished = true
	if message == "" {
		message = "upstream error"
	}
	b, _ := json.Marshal(map[string]any{"error": map[string]any{
		"type": "stream_error", "message": message,
	}})
	return []byte("data: " + string(b) + "\n\n")
}

// applyResponse copies identity, model and usage from a Responses envelope.
func (c *ResponsesToOpenAIStreamConverter) applyResponse(resp *ResponsesResponse) {
	if resp.ID != "" {
		if rest, ok := strings.CutPrefix(resp.ID, "resp_"); ok {
			c.id = "chatcmpl-" + rest
		}
	}
	if resp.Model != "" {
		c.model = resp.Model
	}
	if c.opts != nil && c.opts.RequestModel != "" {
		c.model = c.opts.RequestModel
	}
	if resp.Usage != nil {
		usage := responsesUsageToChatUsage(resp.Usage)
		c.usage = &usage
	}
}

// chunk renders one Chat chunk with a single choice.
func (c *ResponsesToOpenAIStreamConverter) chunk(delta OpenAIDelta, finish *string) []byte {
	b, _ := json.Marshal(OpenAIStreamChunk{
		ID:      c.id,
		Object:  "chat.completion.chunk",
		Created: c.created,
		Model:   c.model,
		Choices: []OpenAIStreamChoice{{Index: 0, Delta: delta, FinishReason: finish}},
	})
	return []byte("data: " + string(b) + "\n\n")
}

// start emits the role chunk once.
func (c *ResponsesToOpenAIStreamConverter) start() [][]byte {
	if c.started {
		return nil
	}
	c.started = true
	return [][]byte{c.chunk(OpenAIDelta{Role: "assistant", Content: ""}, nil)}
}

// finish emits the finish chunk, an optional usage chunk and [DONE]. A
// tool-calling turn always reports tool_calls so Chat clients run the tools.
func (c *ResponsesToOpenAIStreamConverter) finish(reason string) [][]byte {
	if c.finished {
		return nil
	}
	c.finished = true
	var events [][]byte
	events = append(events, c.start()...)
	if c.sawTool && reason == "stop" {
		reason = "tool_calls"
	}
	finish := reason
	events = append(events, c.chunk(OpenAIDelta{}, &finish))
	if c.usage != nil {
		b, _ := json.Marshal(OpenAIStreamChunk{
			ID: c.id, Object: "chat.completion.chunk", Created: c.created, Model: c.model,
			Choices: []OpenAIStreamChoice{},
			Usage:   c.usage,
		})
		events = append(events, []byte("data: "+string(b)+"\n\n"))
	}
	events = append(events, []byte("data: [DONE]\n\n"))
	return events
}

package convert

import (
	"encoding/json"
	"strings"
	"testing"
)

// chatSSEChunks splits converter output into decoded Chat chunk objects,
// dropping the [DONE] sentinel (reported separately).
func chatSSEChunks(t *testing.T, out []byte) ([]map[string]any, int) {
	t.Helper()
	var chunks []map[string]any
	done := 0
	for _, block := range strings.Split(strings.TrimSpace(string(out)), "\n\n") {
		block = strings.TrimSpace(block)
		if block == "" {
			continue
		}
		data, ok := strings.CutPrefix(block, "data: ")
		if !ok {
			t.Fatalf("unexpected SSE block %q", block)
		}
		if data == "[DONE]" {
			done++
			continue
		}
		var m map[string]any
		if err := json.Unmarshal([]byte(data), &m); err != nil {
			t.Fatalf("decode chunk %q: %v", data, err)
		}
		chunks = append(chunks, m)
	}
	return chunks, done
}

// feedResponsesEvents runs raw Responses event payloads through the converter.
func feedResponsesEvents(t *testing.T, c *ResponsesToOpenAIStreamConverter, events ...string) []byte {
	t.Helper()
	var out []byte
	for _, ev := range events {
		b, err := c.HandleChunk([]byte(ev))
		if err != nil {
			t.Fatalf("HandleChunk(%s): %v", ev, err)
		}
		out = append(out, b...)
	}
	return append(out, c.HandleStreamEnd()...)
}

func TestResponsesToOpenAIStreamText(t *testing.T) {
	c := NewResponsesToOpenAIStreamConverter("subq-savant-1.4-free")
	out := feedResponsesEvents(t, c,
		`{"type":"response.created","response":{"id":"resp_1","model":"subq-savant-1.4-free"}}`,
		`{"type":"response.output_item.added","output_index":0,"item":{"id":"msg_1","type":"message","role":"assistant"}}`,
		`{"type":"response.content_part.added","item_id":"msg_1","part":{"type":"output_text","text":""}}`,
		`{"type":"response.output_text.delta","item_id":"msg_1","delta":"Hel"}`,
		`{"type":"response.output_text.delta","item_id":"msg_1","delta":"lo"}`,
		`{"type":"response.output_text.done","item_id":"msg_1","text":"Hello"}`,
		`{"type":"response.output_item.done","item":{"id":"msg_1","type":"message","content":[{"type":"output_text","text":"Hello"}]}}`,
		`{"type":"response.completed","response":{"id":"resp_1","status":"completed","usage":{"input_tokens":7,"output_tokens":2,"total_tokens":9}}}`,
	)
	chunks, done := chatSSEChunks(t, out)
	if done != 1 {
		t.Fatalf("[DONE] count = %d, want exactly 1 (output %s)", done, out)
	}
	if chunks[0]["choices"].([]any)[0].(map[string]any)["delta"].(map[string]any)["role"] != "assistant" {
		t.Fatalf("first chunk = %#v, want the role chunk", chunks[0])
	}
	var text string
	for _, chunk := range chunks {
		choices := chunk["choices"].([]any)
		if len(choices) == 0 {
			continue
		}
		delta := choices[0].(map[string]any)["delta"].(map[string]any)
		if s, _ := delta["content"].(string); s != "" {
			text += s
		}
	}
	if text != "Hello" {
		t.Fatalf("content = %q, want Hello", text)
	}
	last := chunks[len(chunks)-1]
	if usage, ok := last["usage"].(map[string]any); ok {
		if usage["prompt_tokens"] != float64(7) || usage["completion_tokens"] != float64(2) {
			t.Fatalf("usage = %#v", usage)
		}
	} else {
		t.Fatalf("last chunk has no usage: %#v", last)
	}
	var finish string
	for _, chunk := range chunks {
		choices := chunk["choices"].([]any)
		if len(choices) == 0 {
			continue
		}
		if fr, _ := choices[0].(map[string]any)["finish_reason"].(string); fr != "" {
			finish = fr
		}
	}
	if finish != "stop" {
		t.Fatalf("finish_reason = %q, want stop", finish)
	}
}

func TestResponsesToOpenAIStreamToolCalls(t *testing.T) {
	c := NewResponsesToOpenAIStreamConverter("m")
	out := feedResponsesEvents(t, c,
		`{"type":"response.created","response":{"id":"resp_2"}}`,
		`{"type":"response.output_item.added","item":{"id":"fc_1","type":"function_call","call_id":"call_a","name":"Read","arguments":""}}`,
		`{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"path\":"}`,
		`{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"\"a.txt\"}"}`,
		`{"type":"response.function_call_arguments.done","item_id":"fc_1","arguments":"{\"path\":\"a.txt\"}"}`,
		`{"type":"response.output_item.done","item":{"id":"fc_1","type":"function_call","call_id":"call_a","name":"Read","arguments":"{\"path\":\"a.txt\"}"}}`,
		`{"type":"response.completed","response":{"id":"resp_2","status":"completed"}}`,
	)
	chunks, done := chatSSEChunks(t, out)
	if done != 1 {
		t.Fatalf("[DONE] count = %d, want 1", done)
	}
	var args string
	var sawHeader bool
	for _, chunk := range chunks {
		choices := chunk["choices"].([]any)
		if len(choices) == 0 {
			continue
		}
		delta := choices[0].(map[string]any)["delta"].(map[string]any)
		calls, _ := delta["tool_calls"].([]any)
		for _, raw := range calls {
			call := raw.(map[string]any)
			fn := call["function"].(map[string]any)
			if call["id"] == "call_a" && call["index"] == float64(0) && fn["name"] == "Read" {
				sawHeader = true
			}
			if s, _ := fn["arguments"].(string); s != "" {
				args += s
			}
		}
	}
	if !sawHeader {
		t.Fatalf("no tool call header chunk in %s", out)
	}
	if args != `{"path":"a.txt"}` {
		t.Fatalf("arguments = %q, want exactly the done arguments once", args)
	}
	var finish string
	for _, chunk := range chunks {
		choices := chunk["choices"].([]any)
		if len(choices) == 0 {
			continue
		}
		if fr, _ := choices[0].(map[string]any)["finish_reason"].(string); fr != "" {
			finish = fr
		}
	}
	if finish != "tool_calls" {
		t.Fatalf("finish_reason = %q, want tool_calls", finish)
	}
}

func TestResponsesToOpenAIStreamParallelCalls(t *testing.T) {
	c := NewResponsesToOpenAIStreamConverter("m")
	out := feedResponsesEvents(t, c,
		`{"type":"response.created","response":{"id":"resp_3"}}`,
		`{"type":"response.output_item.added","item":{"id":"fc_1","type":"function_call","call_id":"call_a","name":"A"}}`,
		`{"type":"response.output_item.added","item":{"id":"fc_2","type":"function_call","call_id":"call_b","name":"B"}}`,
		`{"type":"response.function_call_arguments.delta","item_id":"fc_2","delta":"{\"b\":1}"}`,
		`{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"a\":1}"}`,
		`{"type":"response.completed","response":{"id":"resp_3","status":"completed"}}`,
	)
	chunks, _ := chatSSEChunks(t, out)
	indexByID := map[string]float64{}
	argsByIndex := map[float64]string{}
	for _, chunk := range chunks {
		choices := chunk["choices"].([]any)
		if len(choices) == 0 {
			continue
		}
		delta := choices[0].(map[string]any)["delta"].(map[string]any)
		calls, _ := delta["tool_calls"].([]any)
		for _, raw := range calls {
			call := raw.(map[string]any)
			idx := call["index"].(float64)
			if id, ok := call["id"].(string); ok && id != "" {
				indexByID[id] = idx
			}
			if s, _ := call["function"].(map[string]any)["arguments"].(string); s != "" {
				argsByIndex[idx] += s
			}
		}
	}
	if indexByID["call_a"] != 0 || indexByID["call_b"] != 1 {
		t.Fatalf("indexes = %#v, want call_a=0 call_b=1", indexByID)
	}
	if argsByIndex[0] != `{"a":1}` || argsByIndex[1] != `{"b":1}` {
		t.Fatalf("args = %#v", argsByIndex)
	}
}

func TestResponsesToOpenAIStreamReasoning(t *testing.T) {
	c := NewResponsesToOpenAIStreamConverter("m")
	out := feedResponsesEvents(t, c,
		`{"type":"response.created","response":{"id":"resp_4"}}`,
		`{"type":"response.output_item.added","item":{"id":"rs_1","type":"reasoning"}}`,
		`{"type":"response.reasoning_summary_text.delta","item_id":"rs_1","delta":"think"}`,
		`{"type":"response.reasoning_text.delta","item_id":"rs_1","delta":" more"}`,
		`{"type":"response.completed","response":{"id":"resp_4","status":"completed"}}`,
	)
	chunks, _ := chatSSEChunks(t, out)
	var reasoning string
	for _, chunk := range chunks {
		choices := chunk["choices"].([]any)
		if len(choices) == 0 {
			continue
		}
		delta := choices[0].(map[string]any)["delta"].(map[string]any)
		if s, _ := delta["reasoning_content"].(string); s != "" {
			reasoning += s
		}
	}
	if reasoning != "think more" {
		t.Fatalf("reasoning = %q", reasoning)
	}
}

func TestResponsesToOpenAIStreamFailed(t *testing.T) {
	c := NewResponsesToOpenAIStreamConverter("m")
	out := feedResponsesEvents(t, c,
		`{"type":"response.created","response":{"id":"resp_5"}}`,
		`{"type":"response.failed","response":{"id":"resp_5","status":"failed","error":{"code":"server_error","message":"boom"}}}`,
	)
	chunks, done := chatSSEChunks(t, out)
	if done != 0 {
		t.Fatalf("[DONE] count = %d, want none after a failure", done)
	}
	last := chunks[len(chunks)-1]
	errObj, ok := last["error"].(map[string]any)
	if !ok || errObj["message"] != "boom" {
		t.Fatalf("last chunk = %#v, want the error", last)
	}
}

func TestHandleSSEEventResponsesToOpenAI(t *testing.T) {
	store := NewSessionStore()
	store.Set("sid-1", &Session{ID: "sid-1", From: ProtocolOpenAIChat, To: ProtocolOpenAIResponses})
	opts := &ConvertOptions{SID: "sid-1", SessionStore: store, URI: "/v1/chat/completions", Direction: "response"}

	start, err := HandleSSEEvent("sid-1", "start", 0, []byte(`data: {"type":"response.created","response":{"id":"resp_6"}}`), opts)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(start), `"role":"assistant"`) {
		t.Fatalf("start = %s", start)
	}
	if _, ok := store.Get("sid-1").StreamHandler.(*ResponsesToOpenAIStreamConverter); !ok {
		t.Fatalf("handler = %T, want ResponsesToOpenAIStreamConverter", store.Get("sid-1").StreamHandler)
	}

	if _, err := HandleSSEEvent("sid-1", "event", 1, []byte(`data: {"type":"response.output_text.delta","item_id":"msg_1","delta":"hi"}`), opts); err != nil {
		t.Fatal(err)
	}
	end, err := HandleSSEEvent("sid-1", "end", 2, nil, opts)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Count(string(end), "[DONE]") != 1 {
		t.Fatalf("end = %s, want exactly one [DONE]", end)
	}
}

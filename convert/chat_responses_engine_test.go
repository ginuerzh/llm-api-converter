package convert

import (
	"strings"
	"testing"
)

// TestEngineChatClientResponsesUpstream drives the whole pair through the
// public Convert entry point: the request converts to Responses and records the
// session, the reply converts back to Chat, and the SSE lifecycle ends with one
// [DONE].
func TestEngineChatClientResponsesUpstream(t *testing.T) {
	store := NewSessionStore()
	modelMap := ModelMap{{SourcePrefix: "claude", TargetModel: "subq-savant-1.4-free", Protocol: "responses"}}

	request, err := Convert([]byte(`{
		"model":"claude-opus-5-5",
		"messages":[{"role":"user","content":"hi"}],
		"stop":["x"],
		"max_tokens":64,
		"tools":[{"type":"function","function":{"name":"Read","parameters":{"type":"object"}}}]
	}`), &ConvertOptions{
		Direction:    "request",
		ModelMap:     modelMap,
		SID:          "sid-1",
		SessionStore: store,
		URI:          "/v1/chat/completions",
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(request), `"input"`) || strings.Contains(string(request), `"stop"`) {
		t.Fatalf("request = %s, want a Responses request without stop", request)
	}
	sess := store.Get("sid-1")
	if sess == nil || sess.From != ProtocolOpenAIChat || sess.To != ProtocolOpenAIResponses {
		t.Fatalf("session = %#v, want chat -> responses", sess)
	}

	reply := `{"id":"resp_1","object":"response","created_at":1,"status":"completed","model":"subq-savant-1.4-free",
		"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]}],
		"usage":{"input_tokens":3,"output_tokens":1,"total_tokens":4}}`
	out, err := Convert([]byte(reply), &ConvertOptions{
		Direction:    "response",
		SID:          "sid-1",
		SessionStore: store,
		URI:          "/v1/chat/completions",
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"object":"chat.completion"`) || !strings.Contains(string(out), `"content":"hello"`) {
		t.Fatalf("reply = %s, want a Chat completion", out)
	}

	store.Set("sid-2", &Session{ID: "sid-2", From: ProtocolOpenAIChat, To: ProtocolOpenAIResponses})
	streamOpts := &ConvertOptions{SID: "sid-2", SessionStore: store, URI: "/v1/chat/completions", Direction: "response"}
	if _, err := HandleSSEEvent("sid-2", "start", 0, []byte(`data: {"type":"response.created","response":{"id":"resp_2"}}`), streamOpts); err != nil {
		t.Fatal(err)
	}
	event, err := HandleSSEEvent("sid-2", "event", 1, []byte(`data: {"type":"response.output_text.delta","item_id":"msg_1","delta":"hi"}`), streamOpts)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(event), `"content":"hi"`) {
		t.Fatalf("event = %s", event)
	}
	end, err := HandleSSEEvent("sid-2", "end", 2, nil, streamOpts)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Count(string(end), "[DONE]") != 1 {
		t.Fatalf("end = %s, want exactly one [DONE]", end)
	}
}

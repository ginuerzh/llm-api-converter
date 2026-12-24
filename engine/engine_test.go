package engine

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/ginuerzh/llm-api-converter/convert"
)

func TestRewriteSkipsNonChatPaths(t *testing.T) {
	e := New(Options{Model: "deepseek-chat", MaxTokens: 8192})
	body := []byte(`{"model":"claude-opus-4-5","messages":[]}`)

	for _, uri := range []string{"/v1/messages/count_tokens", "/v1/models", "/v1/embeddings"} {
		res, err := e.Rewrite(context.Background(), body, Meta{Direction: "request", URI: uri})
		if err != nil {
			t.Fatalf("%s: %v", uri, err)
		}
		if string(res.Data) != string(body) {
			t.Fatalf("%s: body changed: %s", uri, res.Data)
		}
	}
}

func TestRewriteConvertsOpenAIToAnthropic(t *testing.T) {
	e := New(Options{Model: "claude-sonnet-4-20250514", MaxTokens: 8192})
	body := []byte(`{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}`)

	res, err := e.Rewrite(context.Background(), body, Meta{Direction: "request", URI: "/v1/chat/completions"})
	if err != nil {
		t.Fatal(err)
	}
	var acr convert.AnthropicRequest
	if err := json.Unmarshal(res.Data, &acr); err != nil {
		t.Fatalf("unmarshal: %v body=%s", err, res.Data)
	}
	if acr.Model != "gpt-4" {
		t.Fatalf("model = %q, want gpt-4", acr.Model)
	}
	if len(acr.Messages) != 1 {
		t.Fatalf("messages = %d, want 1", len(acr.Messages))
	}
}

func TestRewriteReplacesModelOnPassthrough(t *testing.T) {
	e := New(Options{
		Model:     "deepseek-chat",
		MaxTokens: 8192,
		ResolveModel: func(client, effort string) (string, string, string) {
			if client == "claude-opus-4-5" {
				return "deepseek-v4-pro", "anthropic", "strong"
			}
			return "", "", ""
		},
	})
	body := []byte(`{"model":"claude-opus-4-5","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`)

	res, err := e.Rewrite(context.Background(), body, Meta{Direction: "request", URI: "/v1/messages"})
	if err != nil {
		t.Fatal(err)
	}
	if res.ClientModel != "claude-opus-4-5" || res.TargetModel != "deepseek-v4-pro" {
		t.Fatalf("models = %q -> %q", res.ClientModel, res.TargetModel)
	}

	var got struct {
		Model string `json:"model"`
	}
	if err := json.Unmarshal(res.Data, &got); err != nil {
		t.Fatal(err)
	}
	if got.Model != "deepseek-v4-pro" {
		t.Fatalf("model = %q, want deepseek-v4-pro (passthrough must still rewrite)", got.Model)
	}
}

func TestResolveModelReceivesEffort(t *testing.T) {
	var gotEffort string
	e := New(Options{
		Model:     "deepseek-chat",
		MaxTokens: 8192,
		ResolveModel: func(client, effort string) (string, string, string) {
			gotEffort = effort
			return "deepseek-v4-flash", "openai", "fast"
		},
	})
	body := []byte(`{"model":"gpt-5.5","thinking":{"type":"enabled","budget_tokens":20000},"messages":[{"role":"user","content":"hi"}]}`)

	if _, err := e.Rewrite(context.Background(), body, Meta{Direction: "request", URI: "/v1/messages"}); err != nil {
		t.Fatal(err)
	}
	if gotEffort != "high" {
		t.Fatalf("effort = %q, want high", gotEffort)
	}
}

func TestNormalizeEffort(t *testing.T) {
	cases := []struct {
		name string
		body string
		want string
	}{
		{"missing", `{"model":"m"}`, "none"},
		{"openai high", `{"model":"m","reasoning_effort":"high"}`, "high"},
		{"openai xhigh", `{"model":"m","reasoning_effort":"xhigh"}`, "high"},
		{"openai minimal", `{"model":"m","reasoning_effort":"minimal"}`, "low"},
		{"responses", `{"model":"m","reasoning":{"effort":"medium"}}`, "medium"},
		{"anthropic high", `{"model":"m","thinking":{"type":"enabled","budget_tokens":16384}}`, "high"},
		{"anthropic medium", `{"model":"m","thinking":{"type":"enabled","budget_tokens":4096}}`, "medium"},
		{"anthropic low", `{"model":"m","thinking":{"type":"enabled","budget_tokens":1024}}`, "low"},
		{"anthropic disabled", `{"model":"m","thinking":{"type":"disabled","budget_tokens":99999}}`, "none"},
		{"anthropic adaptive effort", `{"model":"m","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}`, "high"},
		{"anthropic max effort", `{"model":"m","output_config":{"effort":"max"}}`, "high"},
		{"anthropic output_config medium", `{"model":"m","output_config":{"effort":"medium"}}`, "medium"},
		{"gemini level", `{"model":"m","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}`, "high"},
		{"gemini budget", `{"model":"m","generationConfig":{"thinkingConfig":{"thinkingBudget":20000}}}`, "high"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, eff := inspectRequest([]byte(tc.body))
			if eff != tc.want {
				t.Fatalf("effort = %q, want %q", eff, tc.want)
			}
		})
	}
}

func TestRewriteEndPhaseStreamError(t *testing.T) {
	e := New(Options{Model: "claude", MaxTokens: 8192})
	start := []byte(`data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}`)
	if _, err := e.Rewrite(context.Background(), start, Meta{
		Direction: "response", URI: "/v1/messages", SID: "s1", SSEPhase: "start",
	}); err != nil {
		t.Fatal(err)
	}
	res, err := e.Rewrite(context.Background(), nil, Meta{
		Direction: "response", URI: "/v1/messages", SID: "s1", SSEPhase: "end",
		StreamError: "upstream reset",
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(res.Data), "event: error") {
		t.Fatalf("end phase = %s", res.Data)
	}
}

func TestParseModelMapAcceptsResponses(t *testing.T) {
	mm := ParseModelMap("claude-opus=deepseek-v4.1-flash-1017:responses")
	if len(mm) != 1 || mm[0].Protocol != "responses" {
		t.Fatalf("model map = %+v", mm)
	}
}

// Responses API usage is nested under response.usage, unlike Chat's top-level
// usage. Streamed Responses bodies must still yield token counts.
func TestExtractUsageResponsesEnvelope(t *testing.T) {
	stream := []byte(`event: response.completed
data: {"type":"response.completed","response":{"id":"resp_1","usage":{"input_tokens":20719,"output_tokens":154,"total_tokens":20873,"input_tokens_details":{"cached_tokens":20608}}}}

`)
	input, output, cached := extractUsage(stream)
	if input != 20719 || output != 154 || cached != 20608 {
		t.Fatalf("extractUsage(stream) = %d/%d/%d, want 20719/154/20608", input, output, cached)
	}

	reply := []byte(`{"id":"resp_1","object":"response","usage":{"input_tokens":10,"output_tokens":3,"total_tokens":13,"input_tokens_details":{"cached_tokens":8}}}`)
	input, output, cached = extractUsage(reply)
	if input != 10 || output != 3 || cached != 8 {
		t.Fatalf("extractUsage(body) = %d/%d/%d, want 10/3/8", input, output, cached)
	}

	// A Chat body keeps working.
	chat := []byte(`data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":1}}}`)
	input, output, cached = extractUsage(chat)
	if input != 5 || output != 2 || cached != 1 {
		t.Fatalf("extractUsage(chat) = %d/%d/%d, want 5/2/1", input, output, cached)
	}
}

func TestResolverProtocolWithoutRename(t *testing.T) {
	for _, tc := range []struct{ model, protocol, want string }{
		{"claude", "anthropic", "input_schema"}, {"alias", "anthropic", "input_schema"},
		{"CLAUDE", "anthropic", "input_schema"}, {"claude", "openai", "function"},
	} {
		t.Run(tc.model+"-"+tc.protocol, func(t *testing.T) {
			e := New(Options{ResolveModel: func(string, string) (string, string, string) { return "claude", tc.protocol, "" }})
			body := `{"model":"` + tc.model + `", "max_tokens":64,"system":"test","messages":[{"role":"user","content":"hi"}],"tools":[{"name":"run","input_schema":{"type":"object"}}],"safeguards":[{"type":"dangerous_tool_use","classifier_context":{"model":"nested"}}]}`
			out, err := e.Rewrite(context.Background(), []byte(body), Meta{Direction: "request", URI: "/v1/messages?beta=true", SID: "req"})
			if err != nil || !strings.Contains(string(out.Data), tc.want) {
				t.Fatalf("%s %v", out.Data, err)
			}
			if tc.protocol == "anthropic" {
				if want := strings.Replace(body, tc.model, "claude", 1); string(out.Data) != want {
					t.Fatalf("unexpected rewrite: %s", out.Data)
				}
				resp := `{"type":"message","role":"assistant","content":[{"type":"tool_use","id":"abc","name":"run","input":{}}],"safeguard_results":[{"type":"dangerous_tool_use","status":{"type":"available","tool_uses":{"abc":{"type":"unavailable","reason":"error"}}}}]}`
				got, err := e.Rewrite(context.Background(), []byte(resp), Meta{Direction: "response", URI: "/v1/messages", SID: "req"})
				if err != nil || string(got.Data) != resp {
					t.Fatalf("%s %v", got.Data, err)
				}
			}
		})
	}
}

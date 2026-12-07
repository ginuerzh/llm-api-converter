package convert

import (
	"encoding/json"
	"strings"
	"testing"
)

// decodeObject decodes a JSON object for structural assertions.
func decodeObject(t *testing.T, body []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		t.Fatalf("decode %s: %v", body, err)
	}
	return m
}

// responsesInputItems returns the input array as decoded objects.
func responsesInputItems(t *testing.T, req map[string]any) []map[string]any {
	t.Helper()
	raw, ok := req["input"].([]any)
	if !ok {
		t.Fatalf("input = %#v, want an array", req["input"])
	}
	out := make([]map[string]any, 0, len(raw))
	for _, item := range raw {
		m, ok := item.(map[string]any)
		if !ok {
			t.Fatalf("input item = %#v, want an object", item)
		}
		out = append(out, m)
	}
	return out
}

func itemTypes(items []map[string]any) []string {
	out := make([]string, len(items))
	for i, item := range items {
		out[i], _ = item["type"].(string)
	}
	return out
}

func TestConvertChatToResponsesRequestIsRegistered(t *testing.T) {
	if conversions[ConversionKey{ProtocolOpenAIChat, ProtocolOpenAIResponses}] == nil {
		t.Fatal("chat=>responses request converter is not registered")
	}
}

func TestConvertChatToResponsesRequestMessages(t *testing.T) {
	body := `{
		"model":"claude-opus-5-5",
		"messages":[
			{"role":"system","content":"be brief"},
			{"role":"developer","content":"and correct"},
			{"role":"user","content":"read a.txt"},
			{"role":"assistant","content":"reading","tool_calls":[
				{"id":"call_1","type":"function","function":{"name":"Read","arguments":"{\"path\":\"a.txt\"}"}}
			]},
			{"role":"tool","tool_call_id":"call_1","content":"file contents"}
		]
	}`
	out, err := ConvertChatToResponsesRequest([]byte(body), &ConvertOptions{ResolvedModel: "subq-savant-1.4-free"})
	if err != nil {
		t.Fatal(err)
	}
	req := decodeObject(t, out)
	if req["model"] != "subq-savant-1.4-free" {
		t.Fatalf("model = %v", req["model"])
	}
	if req["instructions"] != "be brief\n\nand correct" {
		t.Fatalf("instructions = %#v", req["instructions"])
	}
	if req["store"] != false {
		t.Fatalf("store = %#v, want false", req["store"])
	}
	items := responsesInputItems(t, req)
	if got, want := itemTypes(items), []string{"message", "message", "function_call", "function_call_output"}; !equalStrings(got, want) {
		t.Fatalf("item types = %v, want %v (input %s)", got, want, out)
	}
	if items[0]["role"] != "user" {
		t.Fatalf("first role = %v", items[0]["role"])
	}
	part := items[0]["content"].([]any)[0].(map[string]any)
	if part["type"] != "input_text" || part["text"] != "read a.txt" {
		t.Fatalf("user part = %#v", part)
	}
	call := items[2]
	if call["call_id"] != "call_1" || call["name"] != "Read" || call["arguments"] != `{"path":"a.txt"}` {
		t.Fatalf("function_call = %#v", call)
	}
	result := items[3]
	if result["call_id"] != "call_1" || result["output"] != "file contents" {
		t.Fatalf("function_call_output = %#v", result)
	}
	if _, ok := result["output"].([]any); ok {
		t.Fatalf("function_call_output.output must be a string: %#v", result["output"])
	}
	for _, item := range items {
		if _, ok := item["messages"]; ok {
			t.Fatalf("chat field leaked: %#v", item)
		}
	}
}

func TestConvertChatToResponsesRequestAssistantTextIsOutputText(t *testing.T) {
	body := `{"model":"m","messages":[
		{"role":"user","content":"hi"},
		{"role":"assistant","content":"hello"},
		{"role":"user","content":"again"}
	]}`
	out, err := ConvertChatToResponsesRequest([]byte(body), &ConvertOptions{})
	if err != nil {
		t.Fatal(err)
	}
	items := responsesInputItems(t, decodeObject(t, out))
	if items[1]["role"] != "assistant" {
		t.Fatalf("assistant item = %#v", items[1])
	}
	part := items[1]["content"].([]any)[0].(map[string]any)
	if part["type"] != "output_text" || part["text"] != "hello" {
		t.Fatalf("assistant part = %#v", part)
	}
}

func TestConvertChatToResponsesRequestFlattensToolContent(t *testing.T) {
	body := `{"model":"m","messages":[
		{"role":"user","content":"look"},
		{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"View","arguments":"{}"}}]},
		{"role":"tool","tool_call_id":"call_1","content":[
			{"type":"text","text":"line one"},
			{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
			{"type":"text","text":"line two"}
		]}
	]}`
	out, err := ConvertChatToResponsesRequest([]byte(body), &ConvertOptions{})
	if err != nil {
		t.Fatal(err)
	}
	items := responsesInputItems(t, decodeObject(t, out))
	got, ok := items[len(items)-1]["output"].(string)
	if !ok {
		t.Fatalf("output = %#v, want a string", items[len(items)-1]["output"])
	}
	if !strings.Contains(got, "line one") || !strings.Contains(got, "line two") {
		t.Fatalf("output = %q, want both text parts", got)
	}
	if !strings.Contains(got, "[image omitted]") || strings.Contains(got, "base64") {
		t.Fatalf("output = %q, want an omitted-image marker and no payload", got)
	}
}

func TestConvertChatToResponsesRequestParallelCallsKeepOrder(t *testing.T) {
	body := `{"model":"m","messages":[
		{"role":"user","content":"two"},
		{"role":"assistant","tool_calls":[
			{"id":"call_a","type":"function","function":{"name":"A","arguments":"{}"}},
			{"id":"call_b","type":"function","function":{"name":"B","arguments":"{}"}}
		]},
		{"role":"tool","tool_call_id":"call_a","content":"a done"},
		{"role":"tool","tool_call_id":"call_b","content":"b done"}
	]}`
	out, err := ConvertChatToResponsesRequest([]byte(body), &ConvertOptions{})
	if err != nil {
		t.Fatal(err)
	}
	items := responsesInputItems(t, decodeObject(t, out))
	if got, want := itemTypes(items), []string{"message", "function_call", "function_call", "function_call_output", "function_call_output"}; !equalStrings(got, want) {
		t.Fatalf("item types = %v, want %v", got, want)
	}
	for i, want := range []string{"call_a", "call_b"} {
		if items[1+i]["call_id"] != want {
			t.Fatalf("call %d = %#v", i, items[1+i])
		}
		if items[3+i]["call_id"] != want {
			t.Fatalf("output %d = %#v", i, items[3+i])
		}
	}
}

func TestConvertChatToResponsesRequestUnansweredCallStaysLast(t *testing.T) {
	body := `{"model":"m","messages":[
		{"role":"user","content":"go"},
		{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"A","arguments":"{}"}}]}
	]}`
	out, err := ConvertChatToResponsesRequest([]byte(body), &ConvertOptions{})
	if err != nil {
		t.Fatal(err)
	}
	items := responsesInputItems(t, decodeObject(t, out))
	last := items[len(items)-1]
	if last["type"] != "function_call" || last["call_id"] != "call_1" {
		t.Fatalf("last item = %#v, want the unanswered call", last)
	}
}

func TestConvertChatToResponsesRequestToolsAndChoice(t *testing.T) {
	tools := `[{"type":"function","function":{"name":"get_weather","description":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]`
	cases := []struct {
		name  string
		body  string
		check func(t *testing.T, req map[string]any)
	}{
		{
			name: "auto",
			body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":` + tools + `,"tool_choice":"auto"}`,
			check: func(t *testing.T, req map[string]any) {
				if req["tool_choice"] != "auto" {
					t.Fatalf("tool_choice = %#v", req["tool_choice"])
				}
			},
		},
		{
			name: "none",
			body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":` + tools + `,"tool_choice":"none"}`,
			check: func(t *testing.T, req map[string]any) {
				if req["tool_choice"] != "none" {
					t.Fatalf("tool_choice = %#v", req["tool_choice"])
				}
			},
		},
		{
			name: "required",
			body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":` + tools + `,"tool_choice":"required"}`,
			check: func(t *testing.T, req map[string]any) {
				if req["tool_choice"] != "required" {
					t.Fatalf("tool_choice = %#v", req["tool_choice"])
				}
			},
		},
		{
			name: "named",
			body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":` + tools + `,"tool_choice":{"type":"function","function":{"name":"get_weather"}}}`,
			check: func(t *testing.T, req map[string]any) {
				choice, ok := req["tool_choice"].(map[string]any)
				if !ok || choice["type"] != "function" || choice["name"] != "get_weather" {
					t.Fatalf("tool_choice = %#v", req["tool_choice"])
				}
				if _, wrapped := choice["function"]; wrapped {
					t.Fatalf("chat wrapper leaked: %#v", choice)
				}
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			out, err := ConvertChatToResponsesRequest([]byte(tc.body), &ConvertOptions{})
			if err != nil {
				t.Fatal(err)
			}
			req := decodeObject(t, out)
			toolsOut, ok := req["tools"].([]any)
			if !ok || len(toolsOut) != 1 {
				t.Fatalf("tools = %#v", req["tools"])
			}
			tool := toolsOut[0].(map[string]any)
			if tool["type"] != "function" || tool["name"] != "get_weather" || tool["description"] != "weather" {
				t.Fatalf("tool = %#v", tool)
			}
			if _, wrapped := tool["function"]; wrapped {
				t.Fatalf("chat tool wrapper leaked: %#v", tool)
			}
			tc.check(t, req)
		})
	}
}

func TestConvertChatToResponsesRequestSamplingAndDrops(t *testing.T) {
	body := `{
		"model":"m","messages":[{"role":"user","content":"hi"}],
		"max_tokens":100,"max_completion_tokens":200,
		"temperature":0.5,"top_p":0.9,"stream":true,"stream_options":{"include_usage":true},
		"stop":["</severity>"],"n":2,"frequency_penalty":0.1,"presence_penalty":0.2,"seed":7,"user":"u",
		"reasoning_effort":"high",
		"response_format":{"type":"json_schema","json_schema":{"name":"out","schema":{"type":"object"},"strict":true}},
		"metadata":{"k":"v"}
	}`
	out, err := ConvertChatToResponsesRequest([]byte(body), &ConvertOptions{})
	if err != nil {
		t.Fatal(err)
	}
	req := decodeObject(t, out)
	if req["max_output_tokens"] != float64(200) {
		t.Fatalf("max_output_tokens = %#v, want max_completion_tokens to win", req["max_output_tokens"])
	}
	if req["temperature"] != 0.5 || req["top_p"] != 0.9 || req["stream"] != true {
		t.Fatalf("sampling = %#v", req)
	}
	for _, dropped := range []string{"stop", "n", "frequency_penalty", "presence_penalty", "seed", "user", "stream_options", "max_tokens", "max_completion_tokens"} {
		if _, ok := req[dropped]; ok {
			t.Fatalf("%s leaked: %s", dropped, out)
		}
	}
	reasoning, _ := req["reasoning"].(map[string]any)
	if reasoning["effort"] != "high" {
		t.Fatalf("reasoning = %#v", req["reasoning"])
	}
	text, _ := req["text"].(map[string]any)
	format, _ := text["format"].(map[string]any)
	if format["type"] != "json_schema" || format["name"] != "out" || format["schema"] == nil {
		t.Fatalf("text.format = %#v", text)
	}
	if meta, _ := req["metadata"].(map[string]any); meta["k"] != "v" {
		t.Fatalf("metadata = %#v", req["metadata"])
	}
}

func TestConvertChatToResponsesRequestNoMessagesIsUnchanged(t *testing.T) {
	body := `{"model":"m","input":[{"type":"message","role":"user","content":"hi"}]}`
	out, err := ConvertChatToResponsesRequest([]byte(body), &ConvertOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if string(out) != body {
		t.Fatalf("out = %s, want unchanged", out)
	}
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestConvertResponsesToChatResponseText(t *testing.T) {
	body := `{
		"id":"resp_1","object":"response","created_at":123,"status":"completed","model":"subq-savant-1.4-free",
		"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"},{"type":"output_text","text":" world"}]}],
		"usage":{"input_tokens":10,"output_tokens":3,"total_tokens":13}
	}`
	out, err := ConvertResponsesToChatResponse([]byte(body), &ConvertOptions{RequestModel: "claude-opus-5-5"})
	if err != nil {
		t.Fatal(err)
	}
	resp := decodeObject(t, out)
	if resp["object"] != "chat.completion" || resp["created"] != float64(123) {
		t.Fatalf("envelope = %#v", resp)
	}
	if resp["model"] != "claude-opus-5-5" {
		t.Fatalf("model = %#v, want the client model", resp["model"])
	}
	choice := resp["choices"].([]any)[0].(map[string]any)
	msg := choice["message"].(map[string]any)
	if msg["role"] != "assistant" || msg["content"] != "hello world" {
		t.Fatalf("message = %#v", msg)
	}
	if choice["finish_reason"] != "stop" {
		t.Fatalf("finish_reason = %#v", choice["finish_reason"])
	}
	usage := resp["usage"].(map[string]any)
	if usage["prompt_tokens"] != float64(10) || usage["completion_tokens"] != float64(3) || usage["total_tokens"] != float64(13) {
		t.Fatalf("usage = %#v", usage)
	}
}

func TestConvertResponsesToChatResponseReasoning(t *testing.T) {
	body := `{"id":"resp_2","object":"response","status":"completed","model":"m","output":[
		{"type":"reasoning","summary":[{"type":"summary_text","text":"thinking"},{"type":"summary_text","text":" hard"}]},
		{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}
	]}`
	out, err := ConvertResponsesToChatResponse([]byte(body), &ConvertOptions{})
	if err != nil {
		t.Fatal(err)
	}
	msg := decodeObject(t, out)["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
	if msg["reasoning_content"] != "thinking hard" {
		t.Fatalf("reasoning_content = %#v", msg["reasoning_content"])
	}
	if msg["content"] != "answer" {
		t.Fatalf("content = %#v", msg["content"])
	}
}

func TestConvertResponsesToChatResponseToolCalls(t *testing.T) {
	body := `{"id":"resp_3","object":"response","status":"completed","model":"m","output":[
		{"type":"function_call","id":"fc_1","call_id":"call_a","name":"Read","arguments":"{\"path\":\"a.txt\"}"},
		{"type":"function_call","id":"fc_2","call_id":"call_b","name":"Glob","arguments":"{}"}
	]}`
	out, err := ConvertResponsesToChatResponse([]byte(body), &ConvertOptions{})
	if err != nil {
		t.Fatal(err)
	}
	choice := decodeObject(t, out)["choices"].([]any)[0].(map[string]any)
	msg := choice["message"].(map[string]any)
	calls := msg["tool_calls"].([]any)
	if len(calls) != 2 {
		t.Fatalf("tool_calls = %#v", calls)
	}
	first := calls[0].(map[string]any)
	fn := first["function"].(map[string]any)
	if first["id"] != "call_a" || first["type"] != "function" || fn["name"] != "Read" || fn["arguments"] != `{"path":"a.txt"}` {
		t.Fatalf("first call = %#v", first)
	}
	if msg["content"] != nil {
		t.Fatalf("content = %#v, want null next to tool calls", msg["content"])
	}
	if choice["finish_reason"] != "tool_calls" {
		t.Fatalf("finish_reason = %#v", choice["finish_reason"])
	}
}

func TestConvertResponsesToChatResponseIncomplete(t *testing.T) {
	body := `{"id":"resp_4","object":"response","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"model":"m","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"cut"}]}]}`
	out, err := ConvertResponsesToChatResponse([]byte(body), &ConvertOptions{})
	if err != nil {
		t.Fatal(err)
	}
	choice := decodeObject(t, out)["choices"].([]any)[0].(map[string]any)
	if choice["finish_reason"] != "length" {
		t.Fatalf("finish_reason = %#v, want length", choice["finish_reason"])
	}
}

func TestConvertResponsesToChatResponseFailed(t *testing.T) {
	body := `{"id":"resp_5","object":"response","status":"failed","error":{"code":"server_error","message":"boom"},"model":"m","output":[]}`
	out, err := ConvertResponsesToChatResponse([]byte(body), &ConvertOptions{})
	if err != nil {
		t.Fatal(err)
	}
	resp := decodeObject(t, out)
	errObj, ok := resp["error"].(map[string]any)
	if !ok || errObj["message"] != "boom" {
		t.Fatalf("error = %#v, want a Chat error body", resp)
	}
	if _, hasChoices := resp["choices"]; hasChoices {
		t.Fatalf("failed response must not carry choices: %#v", resp)
	}
}

func TestConvertResponsesToChatResponseUsageDetails(t *testing.T) {
	body := `{"id":"resp_6","object":"response","status":"completed","model":"m","output":[],
		"usage":{"input_tokens":100,"output_tokens":20,"total_tokens":120,
		"input_tokens_details":{"cached_tokens":80},"output_tokens_details":{"reasoning_tokens":12}}}`
	out, err := ConvertResponsesToChatResponse([]byte(body), &ConvertOptions{})
	if err != nil {
		t.Fatal(err)
	}
	usage := decodeObject(t, out)["usage"].(map[string]any)
	details := usage["prompt_tokens_details"].(map[string]any)
	if details["cached_tokens"] != float64(80) {
		t.Fatalf("prompt_tokens_details = %#v", details)
	}
	completion := usage["completion_tokens_details"].(map[string]any)
	if completion["reasoning_tokens"] != float64(12) {
		t.Fatalf("completion_tokens_details = %#v", completion)
	}
}

func TestConvertResponsesToChatResponseEmptyOutput(t *testing.T) {
	body := `{"id":"resp_7","object":"response","status":"completed","model":"m","output":[]}`
	out, err := ConvertResponsesToChatResponse([]byte(body), &ConvertOptions{})
	if err != nil {
		t.Fatal(err)
	}
	choice := decodeObject(t, out)["choices"].([]any)[0].(map[string]any)
	if choice["finish_reason"] != "stop" {
		t.Fatalf("finish_reason = %#v", choice["finish_reason"])
	}
}

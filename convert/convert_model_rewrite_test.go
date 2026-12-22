package convert

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestReplaceTopLevelModel_PreservesNestedAndOrder(t *testing.T) {
	input := `{"stream":true,"safeguards":{"transcript":[{"role":"assistant","model":"nested-keep"}]},"messages":[{"role":"user","content":"{\"model\":\"inner-keep\"}"}],"model" : "claude-sonnet-4-6","max_tokens":1024}`
	want := `{"stream":true,"safeguards":{"transcript":[{"role":"assistant","model":"nested-keep"}]},"messages":[{"role":"user","content":"{\"model\":\"inner-keep\"}"}],"model" : "deepseek-chat","max_tokens":1024}`

	got, ok := replaceTopLevelModel([]byte(input), "deepseek-chat")
	if !ok {
		t.Fatal("expected replaceTopLevelModel to return ok=true")
	}
	if string(got) != want {
		t.Fatalf("unexpected output:\n got: %s\nwant: %s", got, want)
	}
}

func TestReplaceTopLevelModel_SpecialCharsAndDollar(t *testing.T) {
	input := `{"model":"old-model","safeguards":{"note":"keep \"model\":\"other\""}}`
	target := `vendor/$1/"quoted"`

	got, ok := replaceTopLevelModel([]byte(input), target)
	if !ok {
		t.Fatal("expected ok=true")
	}
	var parsed map[string]any
	if err := json.Unmarshal(got, &parsed); err != nil {
		t.Fatalf("output is not valid JSON: %v\nraw: %s", err, got)
	}
	if parsed["model"] != target {
		t.Fatalf("got model=%q, want %q", parsed["model"], target)
	}
	sg := parsed["safeguards"].(map[string]any)
	if sg["note"] != `keep "model":"other"` {
		t.Fatalf("nested safeguards mutated: %q", sg["note"])
	}
}

func TestReplaceTopLevelModel_NoTopLevelModelOrNonObject(t *testing.T) {
	if _, ok := replaceTopLevelModel([]byte(`{"nested":{"model":"x"}}`), "y"); ok {
		t.Fatal("expected ok=false when top-level model is absent")
	}
	if _, ok := replaceTopLevelModel([]byte(`[{"model":"x"}]`), "y"); ok {
		t.Fatal("expected ok=false for JSON array")
	}
	if _, ok := replaceTopLevelModel([]byte(`not-json`), "y"); ok {
		t.Fatal("expected ok=false for invalid JSON")
	}
}

func TestPassthrough_ModelOnlyDoesNotMutateSafeguards(t *testing.T) {
	body := []byte(`{"model":"claude-opus-4-6","safeguards":{"context":{"model":"claude-opus-4-6"}},"messages":[{"role":"user","content":"hi"}]}`)
	var raw map[string]any
	if err := json.Unmarshal(body, &raw); err != nil {
		t.Fatal(err)
	}

	out, err := passthrough(raw, "deepseek-v4-pro", &ConvertOptions{}, body)
	if err != nil {
		t.Fatalf("passthrough error: %v", err)
	}
	s := string(out)
	if !strings.Contains(s, `"model":"deepseek-v4-pro"`) {
		t.Fatalf("top-level model not rewritten: %s", s)
	}
	if !strings.Contains(s, `"context":{"model":"claude-opus-4-6"}`) {
		t.Fatalf("nested safeguards model was corrupted: %s", s)
	}
}

func TestReplaceTopLevelModel_DuplicateKeysRewritesLast(t *testing.T) {
	input := `{"model":"first","messages":[{"role":"user","content":"hi"}],"model":"second"}`
	want := `{"model":"first","messages":[{"role":"user","content":"hi"}],"model":"deepseek-chat"}`

	got, ok := replaceTopLevelModel([]byte(input), "deepseek-chat")
	if !ok {
		t.Fatal("expected ok=true")
	}
	if string(got) != want {
		t.Fatalf("unexpected output:\n got: %s\nwant: %s", got, want)
	}
	var parsed map[string]any
	if err := json.Unmarshal(got, &parsed); err != nil {
		t.Fatalf("output is not valid JSON: %v", err)
	}
	if parsed["model"] != "deepseek-chat" {
		t.Fatalf("got model=%q, want %q", parsed["model"], "deepseek-chat")
	}
}

func TestReplaceTopLevelModel_NullValue(t *testing.T) {
	input := `{"model": null, "messages":[]}`
	want := `{"model": "deepseek-chat", "messages":[]}`

	got, ok := replaceTopLevelModel([]byte(input), "deepseek-chat")
	if !ok {
		t.Fatal("expected ok=true")
	}
	if string(got) != want {
		t.Fatalf("unexpected output:\n got: %s\nwant: %s", got, want)
	}
}

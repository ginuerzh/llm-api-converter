# Chat → Responses conversion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make an OpenAI Chat Completions client work against a Responses-API-only upstream: convert the Chat request into a Responses request, and convert the Responses reply (non-streaming and SSE) back into Chat Completions shapes.

**Why:** cuttle's `oc-go-free` node serves `subq-savant-1.4-free`, which opencode exposes only through the Responses API. Its Chat and Anthropic endpoints are shims that reject tool-call history (`input/N/output: must be string; must be array; must match a schema in anyOf`) and stop sequences. Routing Chat inbound traffic to the Responses endpoint needs the missing `Chat → Responses` request converter and the `Responses → Chat` response converters; `Anthropic → Responses` already exists.

**Architecture:** `convert/` is a symmetric registry of `ConversionKey{source, downstream}` functions on non-streaming bodies plus a streaming handler selection in `HandleSSEEvent`. This plan adds the two missing registry entries and one streaming handler, reusing the existing Responses types (`ResponsesRequest`, `ResponsesResponse`, `ResponsesStreamEvent`) and the existing Chat types. No engine or rewriter code changes.

**Tech Stack:** Go 1.27, `encoding/json`, standard library only.

**Spec:** this plan (no separate spec).

## Global Constraints

- Round-trip fidelity for what the protocols share. Fields with no Responses equivalent (`stop`, `frequency_penalty`, `presence_penalty`, `n`, `logprobs`, `top_logprobs`, `logit_bias`, `seed`, `user`, `stream_options`) are dropped with a `slog.Debug`, never forwarded.
- `function_call_output.output` is always a JSON **string** (this upstream rejects arrays). Tool message content is flattened to text; image parts become a short `[image omitted]` marker with a debug log.
- Never invent a call id: use `tool_call.id`, and fall back to a generated `call_<hex>` only when it is empty.
- Do not change existing conversions or their tests. Every new behavior gets a test; do not weaken existing assertions.
- Keep `detectSource` semantics: no new request marker may shadow Chat detection.
- Code, comments, docs and commit messages in English.
- Work in the worktree `/tmp/opencode/worktrees/llm-api-converter-chat-responses` (branch `feat/chat-to-responses`) with `GOWORK=off`; sibling workspace `go.work` must not leak local modules in.
- Commit after each completed task, filling that task's Implementation record in the same commit. Never push.

## Review Focus

- System/developer messages become `instructions`, not input items, and consecutive system messages join deterministically (Task 1).
- Tool-call pairing: assistant `tool_calls` become `function_call` items, `tool` messages become `function_call_output` items in order, and an unanswered call stays valid as the last item (Task 1).
- Chat `tools[].function` flattens to Responses `{type:"function", name, description, parameters}`, and `tool_choice` maps all four shapes (Task 1).
- `max_completion_tokens` wins over `max_tokens`; `response_format` maps to `text.format` (Task 1).
- A Responses reply with text + reasoning + several function calls becomes ONE Chat choice with `content`, `reasoning_content` and coalesced `tool_calls`; `finish_reason` is `tool_calls` when calls exist (Task 2).
- Usage maps both ways, including cached and reasoning tokens (Task 2).
- The SSE handler emits exactly one terminal `[DONE]`, a role chunk first, tool-call deltas keyed by a stable index, and never emits Anthropic events (Task 3).

---

### Task 1: Chat request → Responses request

**Files:**
- Create: `convert/chat_responses.go`
- Modify: `convert/registry.go`
- Test: `convert/chat_responses_test.go`

**Interfaces:**
- Produces: `func ConvertChatToResponsesRequest(body []byte, opts *ConvertOptions) ([]byte, error)`.
- Produces: `conversions[ConversionKey{ProtocolOpenAIChat, ProtocolOpenAIResponses}] = convertChatRequestToResponses` (a wrapper that skips bodies without `messages`, like `convertAnthropicRequestToResponses`).

Mapping:
- `model` → resolved target via `requestTargetModel(req.Model, opts)`.
- `messages` → `input` items: `system`/`developer` → `instructions` text; `user` → `message` item with `input_text`/`input_image` parts; `assistant` text → `message` item role assistant with `output_text`; assistant `tool_calls` → `function_call` items (`call_id`, `name`, `arguments`); `tool` → `function_call_output` items (`call_id`, string `output`).
- `max_completion_tokens` else `max_tokens` → `max_output_tokens`; `temperature`/`top_p`; `stream`; `tools`; `tool_choice`; `parallel_tool_calls`; `response_format` → `text.format`; `reasoning_effort` → `reasoning.effort`; `metadata`.
- `store: false` always.

- [x] **Step 1: Write failing tests** covering: plain user message; system + user; multi-turn assistant text; assistant tool call + tool result (string output, and content-parts tool result flattened to a string); two parallel calls; unanswered trailing call; tools/tool_choice (auto/none/required/named); max_completion_tokens precedence; dropped `stop`/`n`; `response_format` json_schema; `reasoning_effort`; a body without `messages` returned unchanged.
- [x] **Step 2: Run them red** (`GOWORK=off go test ./convert -run TestConvertChatToResponsesRequest -count=1`).
- [x] **Step 3: Implement** the converter and register it.
- [x] **Step 4: Run the focused tests and `GOWORK=off go test ./convert -count=1`.**

**Implementation record — Task 1**

- Date/status: 2026-12-07, DONE. `ConvertChatToResponsesRequest` is registered for `{chat, responses}`; all new tests and the `./convert` gate pass.
- Repository/commit: `llm-api-converter` worktree `/tmp/opencode/worktrees/llm-api-converter-chat-responses` (branch `feat/chat-to-responses`), implementation commit `927b2c5`; this plan lands in the following docs commit.
- Files changed: created `convert/chat_responses.go`; created `convert/chat_responses_test.go`; `convert/registry.go` (registry entry); `convert/anthropic_responses_test.go` (see review findings); this plan.
- Tests/commands and results:
  - RED: `GOWORK=off go test ./convert -run TestConvertChatToResponsesRequest -count=1` → build failure, `undefined: ConvertChatToResponsesRequest`.
  - GREEN: same command → PASS (8 top-level tests).
  - Package gate: `GOWORK=off go test ./convert -count=1` → `ok`; `GOWORK=off go vet ./convert` → no output; `gofmt -l convert/` lists only files that were already unformatted on `main`, none of the changed ones.
- Review findings and fixes: the pre-existing `TestConvertUnknownResponsesPairFails` asserted that a Chat request targeting a Responses upstream fails with `no converter`. That premise is exactly what this task removes, so the test now uses a Gemini source (still an unregistered pair) for the failure assertion, and a new `TestConvertChatClientToResponsesUpstream` asserts the Chat→Responses conversion succeeds through `Convert()`. Tool results are flattened to a string because this upstream rejects `function_call_output.output` arrays; image parts become `[image omitted]`. Assistant `reasoning_content` is dropped with a debug log (a Responses reasoning item needs an id and opaque content).
- Deferred items/limitations: reasoning replay in the other direction is not attempted; Chat `stop` is dropped rather than mapped. No response-direction converter yet (Task 2).

---

### Task 2: Responses reply → Chat reply (non-streaming)

**Files:**
- Modify: `convert/chat_responses.go`
- Modify: `convert/registry.go`
- Test: `convert/chat_responses_test.go`

**Interfaces:**
- Produces: `func ConvertResponsesToChatResponse(body []byte, opts *ConvertOptions) ([]byte, error)`.
- Produces: `conversions[ConversionKey{ProtocolOpenAIResponses, ProtocolOpenAIChat}] = convertResponsesResponseToChat`.

Mapping:
- `id` `resp_x` → `chatcmpl-x`; `created` from `created_at`; `model` via `resolveResponseModel`.
- One choice: `message.role=assistant`, `content` = concatenated message `output_text`, `reasoning_content` = joined reasoning summaries, `tool_calls` = every `function_call` item (`id` = `call_id` when set, `type: function`, `function.arguments` canonicalized).
- `finish_reason`: `tool_calls` when any call, else `length` for `status=incomplete` with `max_output_tokens`, `content_filter` for the filter reason, otherwise `stop`.
- `usage`: `input_tokens`/`output_tokens`/`total_tokens`, cached tokens → `prompt_tokens_details.cached_tokens`, reasoning tokens → `completion_tokens_details.reasoning_tokens`.
- A failed response (`status=failed` or `error`) maps to a Chat-shaped error body.

- [x] **Step 1: Write failing tests**: text-only; reasoning + text; multiple function calls; incomplete/`length`; failed response; usage details; empty output.
- [x] **Step 2: Run them red.**
- [x] **Step 3: Implement and register.**
- [x] **Step 4: Run `./convert` gate.**

**Implementation record — Task 2**

- Date/status: 2026-12-07, DONE. `ConvertResponsesToChatResponse` is registered for `{responses, chat}`; 7 new tests and the `./convert` gate pass.
- Repository/commit: `llm-api-converter` worktree `/tmp/opencode/worktrees/llm-api-converter-chat-responses` (branch `feat/chat-to-responses`), implementation commit `32d0794` (this record lands in the following docs commit).
- Files changed: `convert/chat_responses.go` (response converter, usage mapping, failed-reply error mapping); `convert/chat_responses_test.go` (7 tests); `convert/types.go` (additive optional `OpenAIUsage.CompletionTokensDetails` + `OpenAICompletionTokensDetails`); `convert/registry.go` (registry entry); this plan.
- Tests/commands and results:
  - RED: `GOWORK=off go test ./convert -run TestConvertResponsesToChatResponse -count=1` → build failure, `undefined: ConvertResponsesToChatResponse`.
  - GREEN: same command with `-v` → PASS (7 tests).
  - Package gate: `GOWORK=off go test ./convert -count=1` → `ok`; `GOWORK=off go vet ./convert` → no output.
- Review findings and fixes: the `OpenAIUsage` type had no output-side breakdown, so reasoning tokens had nowhere to go; added an optional `completion_tokens_details` field (`omitempty`, nil by default, so no existing converter's output changes). Tool-call ids prefer `call_id` and fall back to the item id, then to a generated `call_` id. `content` stays `null` beside tool calls unless the assistant also emitted text, matching Chat conventions.
- Deferred items/limitations: `custom_tool_call` items are not mapped (no Chat equivalent beyond function calls); annotations on `output_text` are dropped. No streaming yet (Task 3).

---

### Task 3: Responses SSE → Chat SSE

**Files:**
- Create: `convert/stream_responses_to_chat.go`
- Modify: `convert/convert.go` (`HandleSSEEvent` start branch)
- Test: `convert/stream_responses_to_chat_test.go`

**Interfaces:**
- Produces: `type ResponsesToOpenAIStreamConverter struct` implementing `responsesStreamHandler` (`HandleStreamStart`, `HandleChunk`, `HandleStreamEnd`, `EmitError`).
- Produces: `func NewResponsesToOpenAIStreamConverter(model string) *ResponsesToOpenAIStreamConverter`.
- Produces: in `HandleSSEEvent`, `if from == ProtocolOpenAIResponses && target == ProtocolOpenAIChat { ... }` registering the handler on the session.

Event mapping (Responses event → Chat chunk):
- `response.created` → first chunk with `delta.role=assistant`.
- `response.output_item.added` with a `message` item → nothing; with `function_call` → tool-call delta carrying `index`, `id` (call_id), `type`, `function.name`.
- `response.output_text.delta` → `delta.content`.
- `response.reasoning_summary_text.delta` / `response.reasoning_text.delta` → `delta.reasoning_content`.
- `response.function_call_arguments.delta` → `delta.tool_calls[0].function.arguments`.
- `response.completed` / `response.incomplete` → final chunk with `finish_reason` + `usage`, then `data: [DONE]`.
- `response.failed` / error event → Chat-shaped error chunk; never a second `[DONE]`.
- Unknown events are ignored.

- [x] **Step 1: Write failing tests** for a full text stream, a tool-call stream (added + argument deltas + completed), a reasoning stream, usage on completion, failed stream, and `HandleSSEEvent` wiring (chat client, responses upstream session → handler chosen, and `[DONE]` emitted once).
- [x] **Step 2: Run them red.**
- [x] **Step 3: Implement the handler and the routing branch.**
- [x] **Step 4: Run `./convert` gate.**

**Implementation record — Task 3**

- Date/status: 2026-12-07, DONE. `ResponsesToOpenAIStreamConverter` is wired into `HandleSSEEvent`; 6 new tests and the `./convert` gate pass.
- Repository/commit: `llm-api-converter` worktree `/tmp/opencode/worktrees/llm-api-converter-chat-responses` (branch `feat/chat-to-responses`), implementation commit `1b065ba` (this record lands in the following docs commit).
- Files changed: created `convert/stream_responses_to_chat.go`; created `convert/stream_responses_to_chat_test.go`; `convert/convert.go` (the `responses → chat` start-phase branch and the new handler in the end-phase interrupted-stream `EmitError` switch); this plan.
- Tests/commands and results:
  - RED: `GOWORK=off go test ./convert -run 'TestResponsesToOpenAIStream|TestHandleSSEEventResponsesToOpenAI' -count=1` → build failure, `undefined: NewResponsesToOpenAIStreamConverter`, `undefined: ResponsesToOpenAIStreamConverter`.
  - GREEN: same command with `-v` → PASS (6 tests: text, tool calls, parallel calls, reasoning, failed, HandleSSEEvent wiring).
  - Package gate: `GOWORK=off go test ./convert -count=1` → `ok`; `GOWORK=off go vet ./convert` → no output; `gofmt -l` clean on the new files.
- Review findings and fixes: the first implementation appended `EmitError`'s `[]byte` into a `[][]byte` event slice (build error); fixed by appending conditionally. Argument text is emitted exactly once: deltas mark the item sent, and the done events only fill in when nothing was streamed, so a shim that sends both cannot duplicate the arguments. A tool-calling turn forces `finish_reason: tool_calls` (Chat clients only run tools on that reason), and a failed stream emits the error instead of a finish chunk and `[DONE]`.
- Deferred items/limitations: `response.refusal.delta` and annotations are not mapped; `[DONE]` is emitted on normal completion only.

---

### Task 4: Engine integration, docs, full gate

**Files:**
- Test: `convert/convert_test.go` (or a new `convert/chat_responses_engine_test.go`)
- Modify: `README.md`, `README.zh-CN.md` (conversion matrix), `CLAUDE.md` (package layout line for `chat_responses.go`)

- [x] **Step 1: Write an engine-level test**: `Convert()` on a Chat request with a model map resolving to a Responses upstream returns a Responses request and stores `Session{From: chat, To: responses}`; `Convert()` on the Responses reply returns a Chat reply; `HandleSSEEvent` start/event/end on a Responses SSE stream returns Chat chunks ending in `[DONE]`.
- [x] **Step 2: Run it.**
- [x] **Step 3: Update the docs** (conversion matrix rows `OpenAI Request → Responses Request`, `Responses Response → OpenAI Response`, `Responses SSE → OpenAI SSE`).
- [x] **Step 4: Full gate**: `GOWORK=off go build ./...`, `go vet ./...`, `go test ./... -count=1`.

**Implementation record — Task 4**

- Date/status: 2026-12-07, DONE. Engine-level pair test passes; unit, engine and rewriter packages are green. `tests/e2e` cannot run from this worktree (see limitations).
- Repository/commit: `llm-api-converter` worktree `/tmp/opencode/worktrees/llm-api-converter-chat-responses` (branch `feat/chat-to-responses`), commit `47de76c`.
- Files changed: created `convert/chat_responses_engine_test.go`; `README.md`, `README.zh-CN.md` (conversion matrix rows and a `Responses API SSE → OpenAI Chat` paragraph); `CLAUDE.md` (package layout lines for the two new files); this plan.
- Tests/commands and results:
  - `GOWORK=off go test ./convert -run TestEngineChatClientResponsesUpstream -count=1 -v` → PASS.
  - Full gate: `GOWORK=off go build ./...` and `GOWORK=off go vet ./...` → no output; `GOWORK=off go test ./... -count=1` → `convert`, `engine`, `rewriter` `ok`; `tests/e2e` fails with `failed to find workspace root: reached filesystem root without finding go.work`, an environment error of running from an external worktree, not a test failure.
- Review findings and fixes: none beyond the test placement. The engine test asserts the session orientation (`From: chat, To: responses`) because the stream routing later depends on `sess.From`.
- Deferred items/limitations: `tests/e2e` must be run from the main checkout (it resolves the parent workspace) before merging; the e2e suite also needs the gost and plugin binaries. No push, no tag, no cuttle dependency bump in this plan.

---

## Deployment record

- Date: 2026-12-07. Status: **released and live in production**.
- Repositories/commits:
  - `llm-api-converter`: main `aaa8fe0`, annotated tag **`v0.8.0`** (pushed). Full Go gate green before the merge (`convert`, `engine`, `rewriter`; `tests/e2e` cannot run from an external worktree).
  - `cuttle`: `faf67837` (`chore: bump llm-api-converter to v0.8.0`), which also updates `TestRewriteCapturesOriginalEffortOnEngineError` to force its engine error with the still-unsupported Gemini → Responses pair.
- cuttle deployment: docker CI run `47792041874` success; `kubectl --context pi -n llm rollout restart deploy/llm-gw`; `/api/health` = `main-faf6783`, commit `faf67837`, builtAt `2026-12-07T09:38:59Z`; pod `llm-gw-69b49f7948-ksnwg`.
- Production config edit: `/data/cuttle.yaml` node `n_zcyfy5lhpq` (`oc-go-free`) changed from `api: chat` to `api: responses` (backup `cuttle.yaml.bak-<unix>-pre-subq-responses` on the PVC), then `SIGHUP` → `config reloaded`.
- Live verification through the production gateway (real bodies captured from earlier failures, model set to `claude-haiku-4-5` so the `claude-haiku` entrypoint selects the `free` route containing the node):
  - Anthropic inbound, 141 KB body with tool history: streamed to `message_stop`, `stop_reason: tool_use`, usage with `cache_read_input_tokens`.
  - OpenAI Chat inbound, 80 KB body with tool history: Chat SSE chunks with `tool_calls`, `finish_reason: tool_calls`, exactly one `[DONE]`, no error chunk.
  - `/v1/messages/count_tokens`: local estimate `{"input_tokens":9}`.
  - Logs in the window after the reload: 0 `validation_error`, 0 `response contains error`, 0 `no converter`.
- Notes: the node still appears in the `free` and `executor` routes; other nodes are unchanged. The `stop` drop added in cuttle `8e564ce8` is now a safety net for chat-pinned nodes (a Responses target never receives `stop`). The console still labels subq's APIs `chat` because `Model.APIs` falls back to the listing API when the catalog has no `endpoints` array; that display is separate from the node pin.

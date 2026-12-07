package server

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/model"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/ojson"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/tokenizer"
)

func TestToolHistoryTemplate(t *testing.T) {
	req, err := ojson.Parse([]byte(`{
  "reasoning_effort":"none",
  "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"z":{},"a":{}}}}}],
  "messages":[
   {"role":"user","content":"查订单"},
   {"role":"assistant","content":"","tool_calls":[{"id":"one","type":"function","function":{"name":"lookup","arguments":"{\"z\":2,\"a\":{\"y\":1,\"b\":0}}"}}]},
   {"role":"tool","tool_call_id":"one","content":"完成"}]
 }`))
	if err != nil {
		t.Fatal(err)
	}
	o := req.(*ojson.Object)
	tools, err := requestTools(o)
	if err != nil {
		t.Fatal(err)
	}
	tok := frameTokenizer(t)
	ids, err := qwenChat(tok, o, tools)
	if err != nil {
		t.Fatal(err)
	}
	got := tok.Decode(ids, false)
	for _, want := range []string{
		"<|im_start|>user\n查订单<|im_end|>",
		"<think></think><tool_call>\n<function=lookup>\n<parameter=z>\n2\n</parameter>\n<parameter=a>\n{\"y\": 1, \"b\": 0}\n</parameter>\n</function>\n</tool_call>",
		"<|im_start|>tool\n完成\n<|im_end|>\n<|im_start|>assistant\n<think></think>",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("missing %q in %s", want, got)
		}
	}
}

func TestToolChoice(t *testing.T) {
	for _, tc := range []struct {
		choice, name               string
		enabled, required, invalid bool
	}{
		{`"auto"`, "", true, false, false}, {`"none"`, "", false, false, false},
		{`"required"`, "", true, true, false},
		{`{"type":"function","function":{"name":"one"}}`, "one", true, true, false},
		{`{"type":"function","function":{"name":"missing"}}`, "", false, false, true},
	} {
		req, err := ojson.Parse([]byte(`{"tools":[{"function":{"name":"one"}},{"function":{"name":"two"}}],"tool_choice":` + tc.choice + `}`))
		if err != nil {
			t.Fatal(err)
		}
		tools, err := requestTools(req.(*ojson.Object))
		if (err != nil) != tc.invalid {
			t.Fatalf("%s: %v", tc.choice, err)
		}
		if err == nil && (tools.forcedName != tc.name || tools.required != tc.required || (len(tools.specs) > 0) != tc.enabled) {
			t.Errorf("choice %s: %+v", tc.choice, tools)
		}
	}
}

func frameTokenizer(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	dir := t.TempDir()
	// Use byte tokens for test text. Fill the other base ranks with distinct binary keys.
	var ranks strings.Builder
	for id := 0; id < 248044; id++ {
		key := []byte{byte(id)}
		if id >= 256 {
			key = []byte{0xff, byte(id >> 16), byte(id >> 8), byte(id)}
		}
		fmt.Fprintf(&ranks, "%s %d\n", base64.StdEncoding.EncodeToString(key), id)
	}
	if err := os.WriteFile(filepath.Join(dir, "tiktoken.model"), []byte(ranks.String()), 0600); err != nil {
		t.Fatal(err)
	}
	added := map[int]map[string]string{}
	for i, mark := range []string{"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"} {
		added[248045+i] = map[string]string{"content": mark}
	}
	raw, err := json.Marshal(map[string]any{"added_tokens_decoder": added})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), raw, 0600); err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.LoadQwen4(dir)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestToolOutputFrames(t *testing.T) {
	tok := frameTokenizer(t)
	const head = "<tool_call>\n<function=lookup>\n"
	const args = `{"k":"}"}`
	const call = head + "<parameter=k>\n}\n</parameter>\n</function>\n</tool_call>"
	for _, tc := range []struct {
		name, output, text, reasoning string
		parallel                      bool
		count                         int
		invalid                       bool
	}{
		{"multiple", "<think>plan</think>" + call + call + "done", "done", "plan", true, 2, false},
		{"single", call + call, "", "", false, 1, false},
		{"truncated", head + "<parameter=k>", "", "", true, 0, false},
		{"invalid", head + "<parameter=k>\nmissing end\n</function>\n</tool_call>", "", "", true, 0, true},
		{"unknown", strings.Replace(call, "function=lookup", "function=other", 1), "", "", true, 0, true},
		{"plain", `{"k":1}`, `{"k":1}`, "", true, 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := newChatOutput(tok, &genOptions{}, chatTools{names: map[string]bool{"lookup": true}, parallel: tc.parallel}, "off")
			var text, reasoning strings.Builder
			seen := map[string]bool{}
			for _, id := range tok.Encode(tc.output) {
				part := p.push(id)
				if part.field == "reasoning" {
					reasoning.WriteString(part.text)
				} else {
					text.WriteString(part.text)
				}
				if c := part.call; c != nil {
					if c.ID == "" || seen[c.ID] || c.Function.Name != "lookup" || c.Function.Arguments != args {
						t.Fatalf("bad call %+v", c)
					}
					seen[c.ID] = true
				}
			}
			if (p.err != nil) != tc.invalid || len(seen) != tc.count || len(p.calls) != tc.count || text.String() != tc.text || reasoning.String() != tc.reasoning {
				t.Fatalf("calls=%v err=%v text=%q reasoning=%q", p.calls, p.err, text.String(), reasoning.String())
			}
		})
	}
}

type toolReply []int32

func (toolReply) ResetCache() {}
func (reply toolReply) Generate(req *model.Request, emit func(model.Step) bool) (*model.Result, error) {
	for _, id := range reply {
		if !emit(model.Step{Token: id}) {
			break
		}
	}
	return &model.Result{Stopped: true, StopToken: qwenEOS, Output: len(reply), PromptTokens: len(req.Prompt)}, nil
}

func TestNamedToolHTTP(t *testing.T) {
	tok := frameTokenizer(t)
	// The named choice puts the opening function tag in the prompt.
	s := NewQwen4(toolReply(tok.Encode("<parameter=id>\n2\n</parameter>\n</function>\n</tool_call>")), tok, 4096)
	defer close(s.jobs)
	body := `"messages":[{"role":"user","content":"lookup"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"properties":{"id":{"type":"integer"}}}}}],"tool_choice":{"type":"function","function":{"name":"lookup"}}`
	for _, stream := range []string{"true", "false"} {
		w := httptest.NewRecorder()
		r := httptest.NewRequestWithContext(t.Context(), "POST", "/v1/chat/completions", strings.NewReader(`{"stream":`+stream+","+body+"}"))
		s.Handler().ServeHTTP(w, r)
		if w.Code != 200 {
			t.Fatalf("HTTP %d: %s", w.Code, w.Body.String())
		}
		output := w.Body.String()
		if stream == "true" && (!strings.Contains(output, `"index":0`) || !strings.HasSuffix(output, "data: [DONE]\n\n")) {
			t.Fatal(output)
		}
		parts := strings.Split(output, "\n")
		var calls []toolCall
		var finish string
		for _, line := range parts {
			if stream == "true" {
				if !strings.HasPrefix(line, "data: {") {
					continue
				}
				line = strings.TrimPrefix(line, "data: ")
			}
			if line == "" {
				continue
			}
			var response struct {
				Choices []struct {
					Finish  string `json:"finish_reason"`
					Message struct {
						Calls []toolCall `json:"tool_calls"`
					}
					Delta struct {
						Calls []struct {
							Index *int
							toolCall
						} `json:"tool_calls"`
					}
				}
			}
			if err := json.Unmarshal([]byte(line), &response); err != nil {
				t.Fatal(err)
			}
			for _, c := range response.Choices {
				if c.Finish != "" {
					finish = c.Finish
				}
				calls = append(calls, c.Message.Calls...)
				for _, d := range c.Delta.Calls {
					if d.Index == nil || *d.Index != len(calls) {
						t.Fatalf("bad tool index in %s", line)
					}
					calls = append(calls, d.toolCall)
				}
			}
		}
		if finish != "tool_calls" || len(calls) != 1 || calls[0].Type != "function" || calls[0].ID == "" || calls[0].Function.Name != "lookup" || calls[0].Function.Arguments != `{"id":2}` {
			t.Fatalf("stream=%s, result=%s", stream, output)
		}
	}
}

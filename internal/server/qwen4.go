package server

import (
	"encoding/json"
	"fmt"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/ojson"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/tokenizer"
	"regexp"
	"slices"
	"strings"
)

const Qwen4Name = "Qwen/Qwen4-35B-A3B"
const qwenEOS = 248046

func NewQwen4(e Backend, t *tokenizer.Tokenizer, capacity int) *Server {
	s := &Server{backend: e, Tok: t, MaxContext: capacity, jobs: make(chan *job, 1024)}
	go s.worker()
	return s
}
func qwenEffort(o *ojson.Object) (string, error) {
	v := o.Str("reasoning_effort")
	kw := o.Obj("chat_template_kwargs")
	if v == "" && kw != nil {
		v = kw.Str("reasoning_effort")
	}
	if v == "" {
		v = "high"
		if kw != nil && !boolOf(kw, "enable_thinking", true) {
			v = "off"
		}
	}
	switch v {
	case "high", "low", "xhigh", "off":
		return v, nil
	case "none":
		return "off", nil
	}
	return "", fmt.Errorf("invalid Qwen4 reasoning effort %q", v)
}
func Qwen4UserPrompt(t *tokenizer.Tokenizer, content, effort string) ([]int32, error) {
	message := ojson.NewObject()
	message.Set("role", "user")
	message.Set("content", content)
	o := ojson.NewObject()
	o.Set("messages", []ojson.Value{message})
	o.Set("reasoning_effort", effort)
	return qwenChat(t, o, chatTools{})
}
func qwenChat(t *tokenizer.Tokenizer, o *ojson.Object, tools chatTools) ([]int32, error) {
	msgs := o.Arr("messages")
	if len(msgs) == 0 {
		return nil, fmt.Errorf("messages is required")
	}
	effort, err := qwenEffort(o)
	if err != nil {
		return nil, err
	}
	ids := []int32{}
	sp := func(s string) { ids = append(ids, t.Encode(s)...) }
	data := func(s string) { ids = append(ids, t.EncodeOrdinary(s)...) }
	sp("<|im_start|>system\n")
	data("Reasoning effort is set to " + effort + ".")
	if len(tools.specs) > 0 {
		sp("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
		for _, it := range o.Arr("tools") {
			obj := it.(*ojson.Object)
			if obj.Obj("function") == nil {
				wrapped := ojson.NewObject()
				wrapped.Set("type", "function")
				wrapped.Set("function", obj)
				obj = wrapped
			}
			data(ojson.Encode(obj))
			sp("\n")
		}
		sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n")
		data("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
		sp("</tool_call>")
	}
	sp("<|im_end|>\n")
	for _, v := range qwenToolHistory(msgs) {
		m, ok := v.(*ojson.Object)
		if !ok {
			return nil, fmt.Errorf("invalid message")
		}
		role := m.Str("role")
		if role == "developer" {
			role = "system"
		}
		switch role {
		case "system", "user", "assistant", "tool":
		default:
			return nil, fmt.Errorf("invalid role %q", role)
		}
		sp("<|im_start|>" + role + "\n")
		if role == "assistant" {
			sp("<think>")
			reasoning := m.Str("reasoning_content")
			if _, exists := m.Get("reasoning_content"); !exists {
				reasoning = m.Str("reasoning")
			}
			data(strings.TrimSpace(reasoning))
			sp("</think>")
		}
		c, _ := m.Get("content")
		switch c := c.(type) {
		case string:
			if role == "assistant" {
				c = strings.TrimSpace(c)
			}
			data(c)
		case []ojson.Value:
			for _, v := range c {
				part, ok := v.(*ojson.Object)
				if !ok || part.Str("type") != "text" {
					return nil, fmt.Errorf("Qwen4 text engine requires text content")
				}
				data(part.Str("text"))
			}
		case nil:
		default:
			return nil, fmt.Errorf("invalid message content")
		}
		for _, v := range m.Arr("tool_calls") {
			call, ok := v.(*ojson.Object)
			if !ok || call.Obj("function") == nil {
				return nil, fmt.Errorf("invalid tool call")
			}
			fn := call.Obj("function")
			a, _ := fn.Get("arguments")
			if a == nil || a == "" {
				a = ojson.NewObject()
			}
			if s, ok := a.(string); ok {
				a, err = ojson.Parse([]byte(s))
				if err != nil {
					return nil, err
				}
			}
			args, ok := a.(*ojson.Object)
			if !ok {
				return nil, fmt.Errorf("tool arguments must be an object")
			}
			var body strings.Builder
			fmt.Fprintf(&body, "<function=%s>\n", fn.Str("name"))
			for _, k := range args.Keys {
				v := args.Vals[k]
				s, ok := v.(string)
				if !ok {
					s = ojson.Encode(v)
				}
				fmt.Fprintf(&body, "<parameter=%s>\n%s\n</parameter>\n", k, s)
			}
			body.WriteString("</function>\n")
			sp("<tool_call>\n")
			data(body.String())
			sp("</tool_call>")
		}
		if role == "tool" {
			sp("\n")
		}
		sp("<|im_end|>\n")
	}
	sp("<|im_start|>assistant\n<think>")
	if effort == "off" || tools.required {
		sp("</think>")
	}
	if tools.required {
		sp("<tool_call>")
		data(tools.qwenPrefix())
	}
	return ids, nil
}

// A named or required choice continues an open Qwen invocation. The parser
// starts with exactly the same text already present after the control token.
func (t chatTools) qwenPrefix() string {
	if t.forcedName == "" {
		return "\n<function="
	}
	return "\n<function=" + t.forcedName + ">\n"
}

// The model associates consecutive tool replies with calls by their position.
// Keep the supplied order when any reply has an unresolved ID.
func qwenToolHistory(messages []ojson.Value) []ojson.Value {
	ordered := slices.Clone(messages)
	var positions map[string]int
	for i := 0; i < len(ordered); {
		m, _ := ordered[i].(*ojson.Object)
		if m.Str("role") != "tool" {
			positions = nil
			if m.Str("role") == "assistant" {
				positions = make(map[string]int)
				for j, value := range m.Arr("tool_calls") {
					call, _ := value.(*ojson.Object)
					if id := call.Str("id"); id != "" {
						positions[id] = j
					}
				}
			}
			i++
			continue
		}
		start, resolved := i, true
		for ; i < len(ordered); i++ {
			reply, _ := ordered[i].(*ojson.Object)
			if reply.Str("role") != "tool" {
				break
			}
			if _, ok := positions[reply.Str("tool_call_id")]; !ok {
				resolved = false
			}
		}
		if resolved {
			slices.SortStableFunc(ordered[start:i], func(a, b ojson.Value) int {
				return positions[a.(*ojson.Object).Str("tool_call_id")] - positions[b.(*ojson.Object).Str("tool_call_id")]
			})
		}
	}
	return ordered
}

var qwenCall = regexp.MustCompile(`(?s)^\r?\n<function=([^>]+)>\r?\n(.*)</function>\r?\n$`)
var qwenParam = regexp.MustCompile(`(?s)^<parameter=([^>\r\n]+)>\r?\n(.*?)\r?\n</parameter>\r?\n`)

// Qwen emits raw text inside each parameter tag. A declared JSON type controls
// conversion. Keep postal codes, source code and untyped arguments verbatim.
func qwenArgument(raw string, schema *ojson.Object) any {
	var types []string
	if t := schema.Str("type"); t != "" {
		types = append(types, t)
	}
	for _, v := range schema.Arr("type") {
		if t, ok := v.(string); ok {
			types = append(types, t)
		}
	}
	if len(types) == 0 || slices.Contains(types, "string") {
		return raw
	}
	body := json.RawMessage(strings.TrimSpace(raw))
	if !json.Valid(body) {
		return raw
	}
	return body
}

func (p *chatOutput) qwenEndCall() chatPart {
	raw := p.body.String()
	p.body.Reset()
	m := qwenCall.FindStringSubmatch(raw)
	if m == nil {
		p.err = fmt.Errorf("invalid Qwen4 tool call")
		return chatPart{}
	}
	var properties *ojson.Object
	for _, spec := range p.tools.specs {
		if spec.Str("name") == m[1] {
			properties = spec.Obj("parameters").Obj("properties")
			break
		}
	}
	args := map[string]any{}
	for body := m[2]; body != ""; {
		param := qwenParam.FindStringSubmatch(body)
		if param == nil {
			p.err = fmt.Errorf("invalid Qwen4 parameter in call to %q", m[1])
			return chatPart{}
		}
		args[param[1]] = qwenArgument(param[2], properties.Obj(param[1]))
		body = body[len(param[0]):]
	}
	if len(p.tools.names) == 0 || !p.tools.parallel && len(p.calls) > 0 {
		return chatPart{}
	}
	name := m[1]
	if !p.tools.names[name] || p.tools.forcedName != "" && name != p.tools.forcedName {
		p.err = fmt.Errorf("model returned an unexpected tool name %q", name)
		return chatPart{}
	}
	b, err := json.Marshal(args)
	if err != nil {
		p.err = err
		return chatPart{}
	}
	call := toolCall{ID: newID("call_"), Type: "function", Function: functionCall{Name: name, Arguments: string(b)}}
	p.calls = append(p.calls, call)
	return chatPart{call: &call}
}

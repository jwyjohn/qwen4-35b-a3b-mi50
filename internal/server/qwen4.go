package server

import (
	"encoding/json"
	"fmt"
	"inkling-2-mini/internal/ojson"
	"inkling-2-mini/internal/tokenizer"
	"regexp"
	"strings"
)

const Qwen4Name = "Qwen/Qwen4-35B-A3B"

func NewQwen4(e Backend, t *tokenizer.Tokenizer, capacity int) *Server {
	s := &Server{modelID: Qwen4Name, eos: 248046, backend: e, Tok: t, MaxContext: capacity, jobs: make(chan *job, 1024)}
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
	for _, v := range msgs {
		m, ok := v.(*ojson.Object)
		if !ok {
			return nil, fmt.Errorf("invalid message")
		}
		role := m.Str("role")
		switch role {
		case "system", "user", "assistant", "tool":
		default:
			return nil, fmt.Errorf("invalid role %q", role)
		}
		sp("<|im_start|>" + role + "\n")
		if role == "assistant" {
			sp("<think>")
			data(strings.TrimSpace(m.Str("reasoning_content")))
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
	if effort == "off" {
		sp("</think>")
	}
	return ids, nil
}

var qwenCall = regexp.MustCompile(`(?s)^\r?\n<function=([^>]+)>\r?\n(.*)</function>\r?\n$`)
var qwenParam = regexp.MustCompile(`(?s)(?:^|\r?\n)<parameter=([^>]+)>\r?\n(.*?)\r?\n</parameter>`)

func (p *chatOutput) qwenEndCall() chatPart {
	raw := p.body.String()
	p.body.Reset()
	m := qwenCall.FindStringSubmatch(raw)
	if m == nil {
		p.err = fmt.Errorf("invalid Qwen4 tool call")
		return chatPart{}
	}
	args := map[string]any{}
	for _, a := range qwenParam.FindAllStringSubmatch(m[2], -1) {
		var v any
		if json.Unmarshal([]byte(a[2]), &v) != nil {
			v = a[2]
		}
		args[a[1]] = v
	}
	b, err := json.Marshal(map[string]any{"name": m[1], "args": args})
	if err != nil {
		p.err = err
		return chatPart{}
	}
	p.body.Write(b)
	return p.endCall()
}

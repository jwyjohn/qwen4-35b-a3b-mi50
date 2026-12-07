package server

import (
	"fmt"
	"strings"

	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/tokenizer"
)

type functionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type toolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function functionCall `json:"function"`
}

type chatPart struct {
	field string
	text  string
	call  *toolCall
}

type chatOutput struct {
	tok   *tokenizer.Tokenizer
	track *textTracker
	tools chatTools
	field string
	body  strings.Builder
	calls []toolCall
	err   error
}

func newChatOutput(tok *tokenizer.Tokenizer, opts *genOptions, tools chatTools, effort string) *chatOutput {
	p := &chatOutput{tok: tok, track: newTextTracker(tok, opts), tools: tools, field: "reasoning"}
	if tools.required {
		p.field = "tool_calls"
		p.body.WriteString(tools.qwenPrefix())
	} else if effort == "off" {
		p.field = "content"
	}
	return p
}

func (p *chatOutput) push(id int32) chatPart {
	if p.err != nil || p.track.hit != "" {
		return chatPart{}
	}
	if !p.tok.IsSpecial(id) {
		if p.field == "tool_calls" {
			p.body.WriteString(p.track.push(id))
			return chatPart{}
		}
		return chatPart{field: p.field, text: p.track.push(id)}
	}
	marker := string(p.tok.TokenBytes(id))
	next := "content"
	switch marker {
	case "<think>":
		next = "reasoning"
	case "</think>":
		next = "content"
	case "<tool_call>":
		next = "tool_calls"
	case "</tool_call>":
		if p.field == "tool_calls" {
			p.body.WriteString(p.track.flush())
			p.field = "content"
			return p.qwenEndCall()
		}
		return chatPart{}
	default:
		return chatPart{}
	}
	if p.field == "tool_calls" {
		p.err = fmt.Errorf("model interrupted a tool call before its end")
		return chatPart{}
	}
	part := p.flush()
	p.field = next
	return part
}

func (p *chatOutput) flush() chatPart {
	if p.field == "content" || p.field == "reasoning" {
		return chatPart{field: p.field, text: p.track.flush()}
	}
	return chatPart{}
}

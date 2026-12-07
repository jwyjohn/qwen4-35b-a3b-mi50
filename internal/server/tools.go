package server

import (
	"fmt"
	"regexp"

	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/ojson"
)

var functionName = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

type chatTools struct {
	specs      []*ojson.Object
	names      map[string]bool
	required   bool
	forcedName string
	parallel   bool
}

// requestTools validates the function definitions and the tool choice for this request.
func requestTools(o *ojson.Object) (chatTools, error) {
	t := chatTools{parallel: boolOf(o, "parallel_tool_calls", true)}
	raw, _ := o.Get("tools")
	if raw != nil {
		list, ok := raw.([]ojson.Value)
		if !ok {
			return t, fmt.Errorf("tools must be an array")
		}
		t.names = make(map[string]bool, len(list))
		for i, v := range list {
			obj, ok := v.(*ojson.Object)
			if !ok {
				return t, fmt.Errorf("tools[%d] must be an object", i)
			}
			if kind, ok := obj.Get("type"); ok && kind != "function" {
				return t, fmt.Errorf("tools[%d] must have type function", i)
			}
			fn := obj
			if _, ok := obj.Get("function"); ok {
				fn = obj.Obj("function")
			}
			name := fn.Str("name")
			if !functionName.MatchString(name) || t.names[name] {
				return t, fmt.Errorf("invalid or duplicate tool name %q", name)
			}
			params := fn.Obj("parameters")
			if p, _ := fn.Get("parameters"); p != nil && params == nil {
				return t, fmt.Errorf("tool %q parameters must be an object", name)
			}
			if desc, _ := fn.Get("description"); desc != nil {
				if _, ok := desc.(string); !ok {
					return t, fmt.Errorf("tool %q description must be a string", name)
				}
			}
			t.specs = append(t.specs, fn)
			t.names[name] = true
		}
	}
	choice, _ := o.Get("tool_choice")
	switch x := choice.(type) {
	case nil:
	case string:
		switch x {
		case "auto":
		case "none":
			t.specs = nil
			t.names = nil
		case "required":
			t.required = true
		default:
			return t, fmt.Errorf("unsupported tool_choice %q", x)
		}
	case *ojson.Object:
		name := x.Obj("function").Str("name")
		if x.Str("type") != "function" || !t.names[name] {
			return t, fmt.Errorf("tool_choice must name a declared function")
		}
		t.required = true
		t.forcedName = name
	default:
		return t, fmt.Errorf("invalid tool_choice")
	}
	if t.required && len(t.specs) == 0 {
		return t, fmt.Errorf("tool_choice requires at least one tool")
	}
	if t.required && len(t.specs) == 1 {
		t.forcedName = t.specs[0].Str("name")
	}
	return t, nil
}

package server

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/ojson"
)

func TestQwenToolParameterTypes(t *testing.T) {
	req, err := ojson.Parse([]byte(`{"tools":[{"function":{"name":"lookup","parameters":{"properties":{"postal":{"type":"string"},"items":{"type":"array"},"quantity":{"type":"integer"}}}}}],"tool_choice":"required"}`))
	if err != nil {
		t.Fatal(err)
	}
	tools, err := requestTools(req.(*ojson.Object))
	if err != nil {
		t.Fatal(err)
	}
	out := chatOutput{tools: tools}
	out.body.WriteString(tools.qwenPrefix() + "<parameter=postal>\n75001\n</parameter>\n<parameter=quantity>\n9007199254740993\n</parameter>\n<parameter=items>\n[1,true]\n</parameter>\n<parameter=memo>\n  false  \n</parameter>\n</function>\n")
	part := out.qwenEndCall()
	if out.err != nil || part.call == nil {
		t.Fatalf("no call: %v", out.err)
	}
	args := map[string]json.RawMessage{}
	if err := json.Unmarshal([]byte(part.call.Function.Arguments), &args); err != nil {
		t.Fatal(err)
	}
	for k, want := range map[string]string{"postal": `"75001"`, "quantity": "9007199254740993", "items": "[1,true]", "memo": `"  false  "`} {
		if string(args[k]) != want {
			t.Errorf("%s = %s, want %s", k, args[k], want)
		}
	}
	out.body.WriteString("\n<function=lookup>\n<parameter=bad>\nmissing close\n</function>\n")
	if part := out.qwenEndCall(); part.call != nil || out.err == nil {
		t.Fatal("accepted a partial parameter")
	}
}

func TestQwenToolResultOrder(t *testing.T) {
	for _, tc := range []struct {
		id   string
		want []string
	}{
		{"a", []string{"second", "first"}}, {"unknown", []string{"first", "second"}},
	} {
		v, err := ojson.Parse([]byte(strings.ReplaceAll(`[{"role":"assistant","tool_calls":[{"id":"a"},{"id":"b"}]},{"role":"tool","tool_call_id":"b","content":"first"},{"role":"tool","tool_call_id":"ID","content":"second"}]`, "ID", tc.id)))
		if err != nil {
			t.Fatal(err)
		}
		history := qwenToolHistory(v.([]ojson.Value))
		got := []string{history[1].(*ojson.Object).Str("content"), history[2].(*ojson.Object).Str("content")}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("order %v, want %v", got, tc.want)
		}
	}
}

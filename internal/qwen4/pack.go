// Package qwen4 runs the text-only Qwen4-35B-A3B target and its DFlash2 draft.
package qwen4

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

const (
	Hidden     = 2048
	Vocab      = 248320
	MaxContext = 328704
	engRows    = 160003584
)

var protectedLayers = []int{0, 6, 7, 22}

type Tensor struct {
	File   string
	Format string
	Shape  []int
	Offset int64
	Size   int64
}
type Pack struct {
	Version    int
	Context    int
	Protected  []int `json:"protected_layers"`
	EngramRows int   `json:"engram_rows"`
	Tensors    map[string]Tensor
}

func ReadPack(dir string) (*Pack, error) {
	data, err := os.ReadFile(filepath.Join(dir, "plan.json"))
	if err != nil {
		return nil, err
	}
	var p Pack
	if err = json.Unmarshal(data, &p); err != nil {
		return nil, err
	}
	if (p.Version != 1 && p.Version != 2) || p.Context != MaxContext || p.EngramRows != engRows || !slices.Equal(p.Protected, protectedLayers) {
		return nil, fmt.Errorf("unsupported Qwen4 pack geometry or FP16 protection")
	}
	sizes := map[string]int64{}
	for _, name := range []string{"tensors.bin", "embedding.bin", "engram.bin"} {
		info, err := os.Stat(filepath.Join(dir, name))
		if err != nil {
			return nil, err
		}
		sizes[name] = info.Size()
	}
	if sizes["engram.bin"] != engRows*256 {
		return nil, fmt.Errorf("invalid Engram table size")
	}
	for name, t := range p.Tensors {
		if t.File != "tensors.bin" && !(name == "embed_tokens.weight" && t.File == "embedding.bin") {
			return nil, fmt.Errorf("invalid storage for %s", name)
		}
		elements := int64(1)
		for _, d := range t.Shape {
			if d <= 0 || elements > math.MaxInt64/int64(d) {
				return nil, fmt.Errorf("invalid shape for %s", name)
			}
			elements *= int64(d)
		}
		if len(t.Shape) == 0 || elements > math.MaxInt64/8 {
			return nil, fmt.Errorf("invalid element count for %s", name)
		}
		want := elements * 2
		switch t.Format {
		case "fp16":
		case "i64":
			want = elements * 8
		case "w4g32":
			if t.Shape[len(t.Shape)-1]%32 != 0 {
				return nil, fmt.Errorf("unaligned G32 row in %s", name)
			}
			want = elements / 32 * 18
		default:
			return nil, fmt.Errorf("unsupported format for %s", name)
		}
		if t.Size != want || t.Offset < 0 || t.Offset%64 != 0 || t.Size > sizes[t.File] || t.Offset > sizes[t.File]-t.Size {
			return nil, fmt.Errorf("invalid extent for %s", name)
		}
		if t.Format == "w4g32" && !p.quantized(name, t.Shape) {
			return nil, fmt.Errorf("unexpected W4 tensor %s", name)
		}
	}
	for i := 0; i < 40; i++ {
		fmtWant := "w4g32"
		if slices.Contains(protectedLayers, i) {
			fmtWant = "fp16"
		}
		for key, shape := range map[string][]int{"gate_up_proj": {256, 1024, 2048}, "down_proj": {256, 2048, 512}} {
			name := "layers." + strconv.Itoa(i) + ".mlp.experts." + key
			t := p.Tensors[name]
			if t.Format != fmtWant || !slices.Equal(t.Shape, shape) {
				return nil, fmt.Errorf("wrong expert format or geometry: %s", name)
			}
		}
	}
	for name, shape := range map[string][]int{"embed_tokens.weight": {Vocab, Hidden}, "lm_head.weight": {Vocab, Hidden}, "draft.fc.weight": {2048, 10240}} {
		if p.Tensors[name].Format != p.matrixFormat(name, shape) || !slices.Equal(p.Tensors[name].Shape, shape) {
			return nil, fmt.Errorf("missing or invalid %s", name)
		}
	}
	if err = p.checkShapes(); err != nil {
		return nil, err
	}
	return &p, nil
}

func (p *Pack) quantized(name string, shape []int) bool {
	fields := strings.Split(name, ".")
	if len(fields) > 2 && fields[0] == "layers" {
		layer, err := strconv.Atoi(fields[1])
		if err != nil || layer < 0 || layer >= 40 || slices.Contains(protectedLayers, layer) {
			return false
		}
		expert := len(fields) == 5 && fields[2] == "mlp" && fields[3] == "experts"
		return expert || p.Version == 2 && len(shape) == 2
	}
	return p.Version == 2 && len(shape) == 2 && (name == "lm_head.weight" || strings.HasPrefix(name, "hyper_connection_mixer."))
}

func (p *Pack) matrixFormat(name string, shape []int) string {
	if p.quantized(name, shape) {
		return "w4g32"
	}
	return "fp16"
}

package qwen4

import (
	"fmt"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/kernels"
	"slices"
	"strings"
)

func fieldNames(def string) []string {
	var names []string
	for _, line := range strings.Split(strings.TrimSpace(def), "\n") {
		names = append(names, strings.Split(line, "\"")[1])
	}
	return names
}

// Enforce the full compiled kernel geometry before uploading any device pointer.
func (p *Pack) checkShapes() error {
	check := func(name string, shape []int) error {
		t, ok := p.Tensors[name]
		if !ok || t.Format != p.matrixFormat(name, shape) || !slices.Equal(t.Shape, shape) {
			return fmt.Errorf("wrong format or shape for %s: %v", name, t.Shape)
		}
		return nil
	}
	if p.Version == 2 {
		if err := check("draft.lm_head.weight", []int{Vocab, Hidden}); err != nil {
			return err
		}
	}
	fields := fieldNames(kernels.Qwen4LayerFields)
	shapes := [][]int{
		{8192}, {256, 8192}, {8192, 256}, {4, 8192}, {8192}, {256, 8192}, {8192, 256}, {4, 8192},
		{256, 2048}, nil, nil, {512, 2048}, {512, 2048}, {2048, 512}, {1, 2048},
		{8192, 2048}, {4096, 2048}, {32, 2048}, {32, 2048}, {8192, 1, 4}, {32}, {32}, {128}, {2048, 4096},
		{8192, 2048}, {512, 2048}, {512, 2048}, {2048, 4096}, {256}, {256}, {640, 2048}, {128}, {128},
		{8192, 2048}, {2048, 2048}, {8192}, {8192}, {8192}, {8192, 1, 4},
	}
	for i := 0; i < 40; i++ {
		for j, name := range fields {
			if shapes[j] == nil || (j >= 15 && j < 24 && i%4 == 3) || (j >= 24 && j < 33 && i%4 != 3) || (j >= 33 && i != 1) {
				continue
			}
			if err := check(fmt.Sprintf("layers.%d.%s", i, name), shapes[j]); err != nil {
				return err
			}
		}
	}
	for j, name := range fields[:3] {
		if err := check("hyper_connection_mixer."+strings.TrimPrefix(name, "attn_hyper_connection."), shapes[j]); err != nil {
			return err
		}
	}
	shapes = [][]int{{2048}, {2048}, {2048, 2048}, {256, 2048}, {256, 2048}, {2048, 2048}, {128}, {128}, {6144, 2048}, {6144, 2048}, {2048, 6144}, {2, 2, 2048}, {512, 2048}, {2, 2, 2048}, {512, 2048}}
	for j, name := range fieldNames(kernels.Qwen4DraftFields) {
		for i := 0; i < 5; i++ {
			if err := check(fmt.Sprintf("draft.layers.%d.%s", i, name), shapes[j]); err != nil {
				return err
			}
		}
	}
	for k, shape := range map[string][]int{"draft.fc.weight": {2048, 10240}, "draft.norm.weight": {2048}, "draft.hidden_norm.weight": {2048}, "draft.candidate_selector.hidden_projection.weight": {256, 2048}, "draft.candidate_selector.predecessor_codebook": {Vocab, 256}, "draft.candidate_selector.successor_codebook": {Vocab, 256}} {
		if err := check(k, shape); err != nil {
			return err
		}
	}
	return nil
}

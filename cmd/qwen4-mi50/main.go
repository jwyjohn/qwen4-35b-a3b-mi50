package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"inkling-2-mini/internal/server"
	"inkling-2-mini/internal/tokenizer"
	"net/http"
	"os"
	"time"

	"inkling-2-mini/internal/model"
	"inkling-2-mini/internal/qwen4"
)

func rate(tokens int, duration time.Duration) float64 {
	if duration <= 0 {
		return 0
	}
	return float64(tokens) / duration.Seconds()
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
func run() error {
	calibrate := flag.Bool("calibrate", false, "measure sustainable device bandwidth and arithmetic rate")
	probe := flag.Bool("probe", false, "check the KFD queue and GPU ABI")
	dir := flag.String("model", "models/qwen4-g32", "exported model directory")
	input := flag.String("ids", "", "JSON array of input token IDs")
	capacity := flag.Int("context", qwen4.MaxContext, "total input and output capacity")
	tile := flag.Int("tile", 32, "prefill tile size")
	limit := flag.Int("max-tokens", 64, "maximum generated tokens")
	serial := flag.Bool("serial", false, "run the target-only reference")
	cache := flag.Int("engram-cache-mib", 256, "host Engram cache size in MiB")
	listen := flag.String("listen", "", "serve the OpenAI HTTP API at this address")
	prompt := flag.String("prompt", "", "read a user message from a UTF-8 file")
	encode := flag.Bool("tokenize", false, "print the chat token IDs and exit")
	effort := flag.String("effort", "off", "chat reasoning effort")
	flag.Parse()
	if *probe || *calibrate {
		g, err := qwen4.OpenGPU()
		if err != nil {
			return err
		}
		defer g.Close()
		if *calibrate {
			v, err := g.Calibrate()
			if err != nil {
				return err
			}
			return json.NewEncoder(os.Stdout).Encode(v)
		}
		fmt.Println("GPU geometry (row, model, cache, arguments, fields)", g.Geometry())
		return nil
	}
	tok, err := tokenizer.LoadQwen4(*dir)
	if err != nil {
		return err
	}
	req := model.Request{MaxTokens: *limit, Logprobs: -1}
	if *listen == "" {
		if *prompt != "" {
			v, err := os.ReadFile(*prompt)
			if err != nil {
				return err
			}
			req.Prompt, err = server.Qwen4UserPrompt(tok, string(v), *effort)
			if err != nil {
				return err
			}
		} else {
			raw, err := os.ReadFile(*input)
			if err != nil {
				return err
			}
			if err = json.Unmarshal(raw, &req.Prompt); err != nil {
				return err
			}
		}
		if *encode {
			return json.NewEncoder(os.Stdout).Encode(req.Prompt)
		}
	}
	start := time.Now()
	e, err := qwen4.New(*dir, *capacity, *tile, *cache<<20)
	if err != nil {
		return err
	}
	defer e.Close()
	mem, err := e.Memory()
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded in %s; VRAM %d/%d MiB\n", time.Since(start), mem.VRAMUsedMiB, mem.VRAMTotalMiB)
	e.Progress = func(done, total int, wall time.Duration) {
		fmt.Fprintf(os.Stderr, "prefill %d/%d, %s\n", done, total, wall)
	}
	if *listen != "" {
		return http.ListenAndServe(*listen, server.NewQwen4(e, tok, *capacity).Handler())
	}
	stream := tok.NewStream(false)
	generate := e.Generate
	if *serial {
		generate = e.GenerateSerial
	}
	enc := json.NewEncoder(os.Stdout)
	res, err := generate(&req, func(s model.Step) bool {
		return enc.Encode(map[string]any{"id": s.Token, "text": stream.Push(s.Token), "time_ns": time.Now().UnixNano()}) == nil
	})
	if err != nil {
		return err
	}
	mem, err = e.Memory()
	if err != nil {
		return err
	}
	return enc.Encode(struct {
		*model.Result
		Memory                                  qwen4.MemoryStats
		EffectivePrefillTPS, EffectiveDecodeTPS float64
	}{res, mem, rate(res.PromptTokens-res.CachedTokens, res.PrefillTime), rate(max(0, res.Output-1), res.DecodeTime)})
}

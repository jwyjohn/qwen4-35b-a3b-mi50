package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/server"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/tokenizer"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/model"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/qwen4"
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
	dir := flag.String("model", "models/qwen4-dense-g32", "exported model directory")
	suite := flag.String("bench", "", "directory with fixed math.json, gpqa.json and long.json input IDs")
	input := flag.String("ids", "", "JSON array of input token IDs")
	capacity := flag.Int("context", qwen4.MaxContext, "total input and output capacity")
	tile := flag.Int("tile", 0, "prefill tile size (default up to 7168 positions)")
	fusedPrefill := flag.Bool("gdn-fused", false, "keep GDN input projections in the long prefill megakernel")
	fp16DraftHead := flag.Bool("draft-fp16-head", false, "load the independent FP16 draft output head from the G32 pack")
	chunkedGDN := flag.Bool("gdn-chunk32", false, "use 32-position GDN blocks in long prefill tiles")
	limit := flag.Int("max-tokens", 64, "maximum generated tokens")
	compare := flag.Int("compare-prefix", 0, "compare this many greedy output tokens with the serial target")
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
	if *listen == "" && *suite == "" {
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
	block := *tile
	if block == 0 {
		block = min(7168, *capacity)
	}
	e, err := qwen4.NewWithOptions(*dir, *capacity, block, *cache<<20, qwen4.Options{FP16DraftHead: *fp16DraftHead})
	if err != nil {
		return err
	}
	defer e.Close()
	e.FusedPrefill = *fusedPrefill
	if *chunkedGDN {
		if err := e.EnableChunkedGDN(); err != nil {
			return err
		}
	}
	mem, err := e.Memory()
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded in %s; VRAM %d/%d MiB; verifier barrier %s\n", time.Since(start), mem.VRAMUsedMiB, mem.VRAMTotalMiB, e.VerifierBarrier())
	e.Progress = func(done, total int, wall time.Duration) {
		fmt.Fprintf(os.Stderr, "prefill %d/%d, %s\n", done, total, wall)
	}
	if *listen != "" {
		return http.ListenAndServe(*listen, server.NewQwen4(e, tok, *capacity).Handler())
	}
	if *suite != "" {
		for _, test := range []struct {
			name           string
			limit, compare int
		}{{"math", 192, *compare}, {"gpqa", 256, *compare}, {"long", 1024, 0}} {
			data, err := os.ReadFile(filepath.Join(*suite, test.name+".json"))
			if err != nil {
				return err
			}
			req := model.Request{MaxTokens: test.limit, Logprobs: -1}
			if err = json.Unmarshal(data, &req.Prompt); err != nil {
				return err
			}
			if test.name == "long" && len(req.Prompt) != 327680 {
				return fmt.Errorf("320K test requires 327680 input tokens")
			}
			fmt.Fprintln(os.Stderr, "request", test.name)
			e.ResetCache()
			if err := runRequest(e, tok, req, test.name, test.compare, *serial); err != nil {
				return err
			}
		}
		return nil
	}
	return runRequest(e, tok, req, "", *compare, *serial)
}
func runRequest(e *qwen4.Engine, tok *tokenizer.Tokenizer, req model.Request, name string, compare int, serial bool) error {
	var reference []int32
	if compare > 0 {
		baseline := req
		baseline.MaxTokens = min(compare, req.MaxTokens)
		_, err := e.GenerateSerial(&baseline, func(s model.Step) bool { reference = append(reference, s.Token); return true })
		if err != nil {
			return err
		}
		e.ResetCache()
	}
	stream := tok.NewStream(false)
	generate := e.Generate
	if serial {
		generate = e.GenerateSerial
	}
	enc := json.NewEncoder(os.Stdout)
	var mismatch error
	emitted := 0
	res, err := generate(&req, func(s model.Step) bool {
		if emitted < len(reference) && reference[emitted] != s.Token {
			mismatch = fmt.Errorf("speculative output differs at %d: got %d, target %d", emitted, s.Token, reference[emitted])
			return false
		}
		emitted++
		return enc.Encode(map[string]any{"case": name, "id": s.Token, "text": stream.Push(s.Token), "time_ns": time.Now().UnixNano()}) == nil
	})
	if err != nil {
		return err
	}
	if mismatch != nil {
		return mismatch
	}
	if emitted < len(reference) {
		return fmt.Errorf("speculative output ended before serial prefix")
	}
	if len(reference) > 0 {
		fmt.Fprintf(os.Stderr, "verified %d output tokens against the serial target\n", len(reference))
	}
	mem, err := e.Memory()
	if err != nil {
		return err
	}
	return enc.Encode(struct {
		*model.Result
		Case                                    string
		Memory                                  qwen4.MemoryStats
		EffectivePrefillTPS, EffectiveDecodeTPS float64
	}{res, name, mem, rate(res.PromptTokens-res.CachedTokens, res.PrefillTime), rate(max(0, res.Output-1), res.DecodeTime)})
}

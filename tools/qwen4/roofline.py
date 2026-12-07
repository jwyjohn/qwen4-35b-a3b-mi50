"""Calculate a reproducible optimistic roof from a frozen Qwen4 routing trace.

Use a separate capture of the same requests. The model geometry comes from the
exported pack. Rates come from the device calibration. Disk pages are hot in
this model. Report two ceilings. The trace ceiling fixes tiling, routing and
admission. The optimistic ceiling allows one prefill tile and perfect admission
of eight verifier inputs. Neither calculation uses measured inference latency.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Work:
    f16: int = 0
    i8: int = 0
    f32: int = 0
    hbm: int = 0
    host: int = 0

    def seconds(self, rates):
        # All three instruction classes issue on the gfx906 vector ALUs.
        alu = (self.f16 / rates["FP16_TFLOP_s"] +
               self.i8 / rates["INT8_TOP_s"] +
               self.f32 / rates["FP32_TFLOP_s"]) * 1e-12
        # Credit 64 MiB of persistent on-chip data at every stage boundary.
        # The board reports 8 MiB L2 and 2.06 MiB aggregate L1. The excess
        # allowance covers LDS and registers and favors the optimistic roof.
        hbm = max(0, self.hbm - (64 << 20)) / (rates["HBM_read_GB_s"] * 1e9)
        link = self.host / (rates.get("PCIe_H2D_GB_s", math.inf) * 1e9)
        return max(alu, hbm, link)


class Geometry:
    def __init__(self, pack):
        tensors = pack["tensors"]
        self.protected = set(pack["protected_layers"])

        def matrix_bytes(test, fmt="fp16"):
            return sum(v["size"] for k, v in tensors.items()
                       if v["format"] == fmt and len(v["shape"]) == 2 and test(k))

        self.dense = matrix_bytes(lambda k: k.startswith("layers."))
        self.dense_w4 = matrix_bytes(lambda k: k.startswith("layers."), "w4g32")
        def unused_final_matrix(name):
            return name.startswith(("layers.39.mlp.", "layers.39.mlp_hyper_connection.")) or name in {
                "layers.39.self_attn.q_proj.weight", "layers.39.self_attn.o_proj.weight"}

        self.final_unused = matrix_bytes(unused_final_matrix)
        self.final_unused_w4 = matrix_bytes(unused_final_matrix, "w4g32")
        self.head = matrix_bytes(lambda k: k == "lm_head.weight")
        self.head_w4 = matrix_bytes(lambda k: k == "lm_head.weight", "w4g32")
        self.draft_head = tensors.get("draft.lm_head.weight", tensors["lm_head.weight"])["size"]
        self.vocab = tensors["lm_head.weight"]["shape"][0]
        self.final = matrix_bytes(lambda k: k.startswith("hyper_connection_mixer."))
        self.final_w4 = matrix_bytes(lambda k: k.startswith("hyper_connection_mixer."), "w4g32")
        self.experts = []
        for layer in range(40):
            keys = [f"layers.{layer}.mlp.experts.{op}_proj" for op in ("gate_up", "down")]
            self.experts.append(sum(tensors[k]["size"] // tensors[k]["shape"][0] for k in keys))
        self.context = matrix_bytes(lambda k: k == "draft.fc.weight" or
                                    k.startswith("draft.layers.") and k.endswith((".k_proj.weight", ".v_proj.weight")))
        self.draft = matrix_bytes(lambda k: k.startswith("draft.layers."))
        self.selector = tensors["draft.candidate_selector.hidden_projection.weight"]["size"]

    def target(self, step):
        start, n, outputs = (step[k] for k in ("Position", "Rows", "LogitRows"))
        distinct = step["Distinct"]
        cache_only = n >= 512 and outputs == 0 and distinct[-1:] == [0]
        routed = distinct[:-1] if cache_only else distinct
        if len(distinct) != 40 or any(v < 8 or v > min(n * 8, 256) for v in routed):
            raise ValueError("invalid reference expert counts")
        # Two FLOPs per FP16 matrix element, two stored bytes per element.
        # A stored W4 G32 group has 18 bytes and contributes 64 INT8 ops.
        quantized_bytes = self.dense_w4 * n + (self.head_w4 + self.final_w4) * outputs
        work = Work(i8=quantized_bytes // 18 * 64,
                    f16=self.dense * n + (self.head + self.final) * outputs,
                    hbm=self.dense + self.dense_w4 + sum(v * b for v, b in zip(distinct, self.experts)),
                    host=n * 4096)
        if cache_only:
            work.i8 -= self.final_unused_w4 * n // 18 * 64
            work.f16 -= self.final_unused * n
            work.hbm -= self.final_unused + self.final_unused_w4
        if outputs:
            work.hbm += self.head + self.final + self.head_w4 + self.final_w4
        # Three expert matrices per selected expert: gate, up, down.
        expert_ops = n * 8 * 3 * 2048 * 512 * 2
        work.f16 += expert_ops * len(self.protected)
        work.i8 += expert_ops * (len(routed) - len(self.protected))
        # Decay, prediction, rank-one update, and readout of the GDN state.
        work.f32 += n * 30 * 32 * 128 * 128 * 7
        attention_layers = 9 if cache_only else 10
        for p in range(start + 1, start + n + 1):
            groups = p // 4
            attended = min(groups, 512) * 4 + p % 4
            work.f16 += attention_layers * 16 * attended * 256 * 4
            if groups > 512:
                work.f16 += attention_layers * groups * 4 * 128 * 2
        # Allow maximal KV and compressed-index reuse between verifier rows.
        last = start + n
        work.hbm += attention_layers * min(2048, last) * 1024
        if last // 4 > 512:
            work.hbm += attention_layers * (last // 4) * 128 * 2
        return work

    def draft_block(self, pos, vocab_rows=None, shared_head=False):
        n = 8
        rows = self.vocab if vocab_rows is None else vocab_rows
        if not 0 < rows <= self.vocab:
            raise ValueError("invalid draft vocabulary size")
        w4_head = self.head_w4 if shared_head else 0
        head = (w4_head or self.draft_head) // self.vocab * rows
        work = Work(f16=n * self.draft + (n - 1) * (self.selector + (0 if w4_head else head)),
                    i8=(n - 1) * (head // 18 * 64) if w4_head else 0,
                    hbm=self.draft + head + self.selector)
        work.f16 += 5 * 16 * 128 * 4 * sum(min(2048, pos + t + 1) for t in range(n))
        work.hbm += 5 * min(2048, pos) * 512
        return work

    def install(self, rows):
        return Work(f16=self.context * rows, hbm=self.context if rows else 0)


def ideal_decode(geom, rates, prompt, outputs, speculative, draft_rows=None, shared_head=False):
    remaining = max(0, outputs - 1)
    position = prompt
    elapsed = 0.
    while remaining:
        n = min(8 if speculative else 1, remaining)
        # Give the verifier full admission and maximum expert sharing.
        step = {"Position": position, "Rows": n, "LogitRows": n, "Distinct": [8] * 40}
        if speculative and n > 1:
            elapsed += geom.draft_block(position, draft_rows, shared_head).seconds(rates)
        elapsed += geom.target(step).seconds(rates)
        remaining -= n
        if remaining and speculative:
            elapsed += geom.install(n).seconds(rates)
        position += n
    return (outputs - 1) / elapsed if elapsed else None


def summarize(events, geom, rates):
    request = None
    for event in events:
        kind = event["Event"]
        if kind == "begin":
            if request is not None:
                raise ValueError("incomplete reference request")
            request = event
            prefill = decode = 0.
            max_distinct = [0] * 40
            last_round = None
            min_draft_rows = geom.vocab
        elif kind == "target":
            if request is None:
                raise ValueError("trace has no request header")
            start, n = event["Position"], event["Rows"]
            target = geom.target(event).seconds(rates)
            prompt = request["PromptTokens"]
            if start < prompt:
                prefill += target
                max_distinct = list(map(max, max_distinct, event["Distinct"]))
                if request["Speculative"]:
                    installed = max(0, start + n - max(start, prompt - 2048))
                    prefill += geom.install(installed).seconds(rates)
            else:
                if last_round is not None and request["Speculative"]:
                    decode += geom.install(last_round["AdmittedInputs"]).seconds(rates)
                decode += target
        elif kind == "round":
            if event.get("FreshDraft", request["Speculative"] and event["VerifiedInputs"] > 1):
                rows = event.get("DraftVocabRows", geom.vocab)
                min_draft_rows = min(min_draft_rows, rows)
                decode += geom.draft_block(event["Position"], rows, request.get("SharedDraftHead", False)).seconds(rates)
            last_round = event
        elif kind == "end":
            prompt = request["PromptTokens"]
            # Across all prompt tiles each layer needs at least the largest
            # observed count of distinct experts. Count their weights once.
            step = {"Position": 0, "Rows": prompt, "LogitRows": 1, "Distinct": max_distinct}
            whole = geom.target(step).seconds(rates)
            if request["Speculative"]:
                whole += geom.install(min(2048, prompt)).seconds(rates)
            yield {"prompt_tokens": prompt, "output_tokens": event["Output"],
                   "speculative": request["Speculative"], "accepted": event["Accepted"],
                   "rounds": event["Rounds"], "trace_prefill_tps": prompt / prefill,
                   "trace_decode_tps": (event["Output"] - 1) / decode if decode else None,
                   "optimistic_prefill_tps": prompt / whole,
                   "optimistic_decode_tps": ideal_decode(geom, rates, prompt, event["Output"],
                                                         request["Speculative"], min_draft_rows,
                                                         request.get("SharedDraftHead", False))}
            request = None
    if request is not None:
        raise ValueError("incomplete reference request")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pack", type=Path)
    cli.add_argument("calibration", type=Path)
    cli.add_argument("reference_trace", type=Path)
    args = cli.parse_args()
    geometry = Geometry(json.loads((args.pack / "plan.json").read_text()))
    calibration = json.loads(args.calibration.read_text())
    with args.reference_trace.open() as stream:
        for record in summarize((json.loads(line) for line in stream), geometry, calibration):
            print(json.dumps(record))

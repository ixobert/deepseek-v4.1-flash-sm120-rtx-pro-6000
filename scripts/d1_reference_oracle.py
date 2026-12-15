#!/usr/bin/env python3
"""Offline PyTorch BF16 reference oracle for LiquidAI/d1-3B on RTX PRO 2000 Blackwell.

Executes the checkpoint's own `prompt.py`, `api.py`, and `hybrid.py` modules
directly from `./models/d1-3b` against the native BF16 weights in
`./models/d1-3b/model.safetensors` (text backbone only).

Used strictly offline for correctness fixture generation and baseline latency
comparison — never imported or executed on the Rust serving hot path.
"""

from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys
import time
import types
from pathlib import Path

RTX_UUID = "GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00"


def load_module(pkg: str, name: str, path: Path):
    spec = importlib.util.spec_from_file_location(f"{pkg}.{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"{pkg}.{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = RTX_UUID
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from transformers import PreTrainedTokenizerFast

    assert torch.cuda.is_available(), "CUDA unavailable"
    assert torch.cuda.device_count() == 1, f"Expected 1 GPU, got {torch.cuda.device_count()}"
    cap = torch.cuda.get_device_capability(0)
    assert cap == (12, 0), f"Expected RTX PRO 2000 SM 12.0, got {cap}"

    model_dir = Path("models/d1-3b")
    assert model_dir.is_symlink(), f"{model_dir} must be a symlink"
    resolved = model_dir.resolve()

    # Load checkpoint's own prompt.py, api.py, hybrid.py into a synthetic package
    pkg = types.ModuleType("d1_ckpt")
    pkg.__path__ = [str(resolved)]
    sys.modules["d1_ckpt"] = pkg
    prompt_mod = load_module("d1_ckpt", "prompt", resolved / "prompt.py")
    api_mod = load_module("d1_ckpt", "api", resolved / "api.py")
    hybrid_mod = load_module("d1_ckpt", "hybrid", resolved / "hybrid.py")

    cfg_dict = json.loads((resolved / "config.json").read_text())
    tcfg = types.SimpleNamespace(**cfg_dict["text_config"])

    # Exact Attention / ShortConv / MLP from checkpoint's lfm2_vl.py
    class Attention(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.heads, self.kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
            self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.heads
            self.q_proj = nn.Linear(cfg.hidden_size, self.heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.head_dim, bias=False)
            self.out_proj = nn.Linear(self.heads * self.head_dim, cfg.hidden_size, bias=False)
            self.q_layernorm = hybrid_mod.RMSNorm(self.head_dim, cfg.norm_eps)
            self.k_layernorm = hybrid_mod.RMSNorm(self.head_dim, cfg.norm_eps)
            self.theta = cfg.rope_parameters["rope_theta"]
            self.scale = self.head_dim**-0.5

        def forward(self, x, pos, tree):
            batch, length, _ = x.shape
            q = self.q_layernorm(self.q_proj(x).view(batch, length, self.heads, self.head_dim))
            k = self.k_layernorm(self.k_proj(x).view(batch, length, self.kv_heads, self.head_dim))
            v = self.v_proj(x).view(batch, length, self.kv_heads, self.head_dim)
            q = hybrid_mod.rope(q, pos, self.theta, self.head_dim // 2)
            k = hybrid_mod.rope(k, pos, self.theta, self.head_dim // 2)
            y = hybrid_mod.attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), tree, None, self.scale)
            return self.out_proj(y.transpose(1, 2).flatten(2))

    class ShortConv(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            dim, taps = cfg.hidden_size, cfg.conv_L_cache
            self.conv = nn.Conv1d(dim, dim, taps, groups=dim, bias=cfg.conv_bias, padding=taps - 1)
            self.in_proj = nn.Linear(dim, 3 * dim, bias=cfg.conv_bias)
            self.out_proj = nn.Linear(dim, dim, bias=cfg.conv_bias)

        def forward(self, x, pos, tree):
            b, c, u = self.in_proj(x).transpose(1, 2).chunk(3, dim=1)
            z = hybrid_mod.causal_conv(b * u, self.conv.weight, tree)
            if self.conv.bias is not None:
                z = z + self.conv.bias[:, None]
            return self.out_proj((c * z).transpose(1, 2))

    class MLP(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            hidden = cfg.intermediate_size
            self.w1 = nn.Linear(cfg.hidden_size, hidden, bias=False)
            self.w3 = nn.Linear(cfg.hidden_size, hidden, bias=False)
            self.w2 = nn.Linear(hidden, cfg.hidden_size, bias=False)

        def forward(self, x):
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    t0 = time.perf_counter()
    lm = hybrid_mod.LanguageModel(
        tcfg,
        lambda kind: ShortConv(tcfg) if kind == "conv" else Attention(tcfg),
        lambda: MLP(tcfg),
        tcfg.norm_eps,
    )
    raw = load_file(str(resolved / "model.safetensors"), device="cpu")
    prefix = "model.language_model."
    state_dict = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
    missing, unexpected = lm.load_state_dict(state_dict, strict=True)
    assert not missing and not unexpected, f"missing={missing} unexpected={unexpected}"
    del raw, state_dict

    device = torch.device("cuda:0")
    lm = lm.to(device=device, dtype=torch.bfloat16).eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0

    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(resolved / "tokenizer.json"),
        bos_token="<|startoftext|>",
        eos_token="<|im_end|>",
        pad_token="<|pad|>",
    )

    @torch.inference_mode()
    def eval_request(state, questions_dict):
        named_qs = {k: prompt_mod.as_question(v) for k, v in questions_dict.items()}
        qs = list(named_qs.values())
        pref = prompt_mod.prefix_text(tok, state, bos=tok.bos_token)
        suffs = [prompt_mod.suffix_text(tok, q) for q in qs]
        trunk_ids = tok.encode(pref, add_special_tokens=False)
        branch_ids = [tok.encode(s, add_special_tokens=False) for s in suffs]
        if len(qs) == 1:
            row = trunk_ids + branch_ids[0]
            h = lm.run(lm.embed_tokens(torch.tensor([row], device=device)))[0, -1:]
            logits = F.linear(h, lm.embed_tokens.weight).float()
            input_tokens = len(row)
        else:
            trunk_emb = lm.embed_tokens(torch.tensor([trunk_ids], device=device))
            packed = torch.tensor([t for b in branch_ids for t in b], device=device)
            lengths = torch.tensor([len(b) for b in branch_ids], device=device)
            h = lm.answer(trunk_emb, packed, lengths)
            logits = F.linear(h, lm.embed_tokens.weight).float()
            input_tokens = len(trunk_ids) + sum(len(b) for b in branch_ids)
        logz = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        answers = {}
        raw_probs = {}
        readout_groups = {}
        for idx, (name, q) in enumerate(named_qs.items()):
            p = prompt_mod.readout(tok, q, logz[idx])
            answers[name] = api_mod.answer(q, p)
            raw_probs[name] = p
            readout_groups[name] = prompt_mod.readout_ids(tok, q)
        return {
            "trunk_ids": trunk_ids,
            "branch_ids": branch_ids,
            "readout_groups": readout_groups,
            "raw_probs": raw_probs,
            "result": {
                "answers": answers,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            },
        }

    # Comprehensive test cases
    long_log = "\n".join(
        f"[2026-11-30T10:{i//60:02d}:{i%60:02d}Z] INFO worker-{i%8} processed job={1000+i} status=ok latency_ms={12 + (i % 19)}"
        for i in range(120)
    ) + "\n[2026-11-30T10:02:01Z] ERROR db-primary connection pool exhausted: timeout after 30000ms (active=256/256)\n"

    cases = [
        {
            "name": "single_noul_refund",
            "state": "I was charged twice this month, please refund one of them.",
            "questions": {
                "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
            },
        },
        {
            "name": "multi_3q_ticket_triage",
            "state": "I was charged twice this month, please refund one of them.",
            "questions": {
                "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
                "team": {
                    "type": "choice",
                    "instructions": "Which team should handle this?",
                    "criteria": {
                        "billing": "Charges, refunds, invoices",
                        "technical": "App or site faults",
                        "fraud": "Suspected unauthorised use",
                    },
                },
                "urgency": {
                    "type": "score",
                    "instructions": "How urgent is this?",
                    "criteria": ["Can wait", "Today", "Blocking the customer now"],
                },
            },
        },
        {
            "name": "json_unicode_and_custom_noul",
            "state": {
                "user": "Müller",
                "message": "Das Gerät startet nicht mehr — Bildschirm bleibt schwarz.",
                "plan": "enterprise",
                "attempts": 3,
            },
            "questions": {
                "hardware_failure": {
                    "type": "noul",
                    "instructions": "Does the report describe a hardware failure?",
                    "criteria": {
                        "true": "Physical device malfunction or power/screen failure",
                        "false": "Account, billing, or software feature question",
                    },
                },
                "priority": {
                    "type": "choice",
                    "instructions": "Select escalation tier.",
                    "criteria": {"L1": "Standard queue", "L2": "Senior support", "L3": "Hardware RMA"},
                },
            },
        },
        {
            "name": "single_letter_choice_and_null_state",
            "state": None,
            "questions": {
                "capital": {
                    "type": "choice",
                    "instructions": "Which city is the capital of France?",
                    "criteria": {"X": "Berlin", "Y": "Paris", "Z": "Madrid"},
                },
            },
        },
        {
            "name": "score_5_levels_code_review",
            "state": "def div(a, b):\n    return a / b\n# Called with user-controlled b without checking b == 0",
            "questions": {
                "risk": {
                    "type": "score",
                    "instructions": "Rate the bug severity.",
                    "criteria": ["None", "Low", "Medium", "High", "Critical"],
                },
            },
        },
        {
            "name": "long_3400_tok_incident_log",
            "state": long_log,
            "questions": {
                "has_db_error": {"type": "noul", "instructions": "Does the log contain a database error?"},
                "component": {
                    "type": "choice",
                    "instructions": "Which component failed?",
                    "criteria": {"auth": "Authentication", "database": "Database pool", "cache": "Redis cache"},
                },
            },
        },
    ]

    outputs = []
    for c in cases:
        out = eval_request(c["state"], c["questions"])
        outputs.append({"name": c["name"], "state": c["state"], "questions": c["questions"], **out})
        print(f"[oracle] {c['name']}: tokens={out['result']['usage']['input_tokens']} answers={json.dumps(out['result']['answers'])}")

    # Warm latency benchmark on PyTorch eager BF16 (RTX PRO 2000)
    def bench_case(case, iters=15):
        for _ in range(3):
            eval_request(case["state"], case["questions"])
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            t = time.perf_counter()
            eval_request(case["state"], case["questions"])
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000.0)
        return {
            "p50_ms": round(statistics.median(times), 3),
            "min_ms": round(min(times), 3),
            "max_ms": round(max(times), 3),
        }

    torch.cuda.reset_peak_memory_stats()
    b_1q = bench_case(cases[0])
    b_3q = bench_case(cases[1])
    b_long = bench_case(cases[5], iters=10)
    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    free_b, total_b = torch.cuda.mem_get_info(0)

    fixture = {
        "checkpoint": str(resolved),
        "device": torch.cuda.get_device_name(0),
        "compute_cap": list(cap),
        "load_seconds": round(load_s, 3),
        "pytorch_peak_allocated_mib": round(peak_mib, 1),
        "free_mib_after_load": round(free_b / (1024 * 1024), 1),
        "total_mib": round(total_b / (1024 * 1024), 1),
        "pytorch_eager_bench": {
            "single_noul_refund": b_1q,
            "multi_3q_ticket_triage": b_3q,
            "long_3400_tok_incident_log": b_long,
        },
        "cases": outputs,
    }
    out_path = Path("crates/d1-decision/tests/fixtures/d1_reference.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path} | load={load_s:.2f}s peak={peak_mib:.1f} MiB | 1q={b_1q['p50_ms']}ms 3q={b_3q['p50_ms']}ms long={b_long['p50_ms']}ms")


if __name__ == "__main__":
    main()

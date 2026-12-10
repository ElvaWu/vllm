"""Triton GEMM plan hit rate from a server log's `--cudagraph-metrics` tables.

vLLM already reports, per logging interval, how many steps ran at each
(padded token count, cudagraph mode). Decode graphs are captured per request
at query length 1, so a FULL step's padded token count is exactly the `M` that
reaches the linear layers -- the same key `cuda_skinny_unquantized_gemm_impl`
looks up. Joining those counts against the SM86 plan gives the hit rate
without touching the steady-state path.

    .venv/bin/vllm serve ... --cudagraph-metrics
    .venv/bin/python results/sweep/gemm_hit_rate.py server.log

Hits are weighted by GEMM call: each layer issues one call per projection, so
a step at an M that only `down_proj` plans counts as 1/4 of a hit. PIECEWISE
and NONE steps carry prefill, whose token counts are never planned; they are
reported separately because they dilute an end-to-end delta by occupying time,
not by being a decode step that missed.
"""

import argparse
import collections
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

ROW = re.compile(
    r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([A-Za-z_.]+)\s*\|\s*(\d+)\s*\|"
)
SHAPES = {
    "qkv_proj": (6144, 4096),
    "o_proj": (4096, 4096),
    "gate_up_proj": (24576, 4096),
    "down_proj": (4096, 12288),
}


def parse(text):
    """Sum every interval's table into {(padded_tokens, mode): steps}."""
    counts = collections.Counter()
    for line in text.splitlines():
        match = ROW.search(line)
        if match:
            _, padded, _, mode, count = match.groups()
            counts[(int(padded), mode.rsplit(".", 1)[-1])] += int(count)
    return counts


def evaluate(counts):
    """Hit rate of the plan over the decode steps in `counts`."""
    sys.path.insert(0, str(ROOT))
    from vllm.model_executor.kernels.linear.skinny_gemm_plans import (
        SM86_SKINNY_GEMM_PLANS as PLANS,
    )

    decode = {k: v for k, v in counts.items() if k[1] == "FULL"}
    calls = hits = 0
    coverage = dict.fromkeys(SHAPES, 0)
    for (m, _), steps in decode.items():
        planned = [n for n, s in SHAPES.items() if m in PLANS[s]]
        for name in planned:
            coverage[name] += steps
        calls += steps * len(SHAPES)
        hits += steps * len(planned)
    return {
        "decode_steps": sum(decode.values()),
        "prefill_steps": sum(v for k, v in counts.items() if k[1] != "FULL"),
        "gemm_calls": calls,
        "hit_pct": 100 * hits / calls if calls else None,
        "modal_m": max(decode, key=decode.get)[0] if decode else None,
        "coverage": coverage,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    args = parser.parse_args()

    counts = parse(Path(args.log).read_text(errors="replace"))
    if not counts:
        sys.exit(f"no cudagraph metric tables in {args.log}; serve with "
                 "--cudagraph-metrics")
    stats = evaluate(counts)
    sys.path.insert(0, str(ROOT))
    from vllm.model_executor.kernels.linear.skinny_gemm_plans import (
        SM86_SKINNY_GEMM_PLANS as PLANS,
    )

    steps_d = stats["decode_steps"]
    print(f"{'M':>6} {'steps':>8} {'share':>7}  planned projections")
    for (m, mode), steps in sorted(counts.items()):
        if mode != "FULL":
            continue
        planned = [n for n, s in SHAPES.items() if m in PLANS[s]]
        tag = ", ".join(p.split("_")[0] for p in planned) or "-- none (cuBLAS)"
        print(f"{m:>6} {steps:>8} {100 * steps / steps_d:6.1f}%  {tag}")

    print(f"\ndecode steps (FULL): {steps_d}")
    print(f"  GEMM calls {stats['gemm_calls']}, "
          f"hit rate {stats['hit_pct']:.1f}%")
    print("  per-projection coverage:")
    for name, steps in stats["coverage"].items():
        print(f"    {name:<14} {100 * steps / steps_d:5.1f}%")

    total = steps_d + stats["prefill_steps"]
    print(f"\nprefill / mixed steps: {stats['prefill_steps']} "
          f"({100 * stats['prefill_steps'] / total:.1f}% of all steps, cuBLAS)")
    for (m, mode), steps in sorted(
        ((k, v) for k, v in counts.items() if k[1] != "FULL"),
        key=lambda kv: -kv[1],
    )[:5]:
        print(f"    {mode:<10} {m:>6} tokens  x{steps}")


if __name__ == "__main__":
    main()

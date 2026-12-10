"""Pure decode step time vs batch size (roofline curve), on the real
compiled + CUDA-graph serving path.

For each batch size B: generate 1 token and 1 + N tokens for B fixed-length
prompts (all prefilled in one step), and take
step = (t[1 + N] - t[1]) / N. This removes prefill, request waves and HTTP
from the measurement. `vllm bench forward` is not used because Qwen3 runs
there without torch.compile, which inflates the small-op time.

    .venv/bin/python results/sweep/decode_step.py --variant bf16
    .venv/bin/python results/sweep/decode_step.py --summarize
"""

import argparse
import csv
import os
import random
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/sweep"
CSV = OUT / "decode_step.csv"
FIELDS = ["experiment_id", "variant", "batch", "input_len", "decode_steps"]
FIELDS += ["kv_len_avg", "repeat", "t_prefill_s", "t_total_s", "step_ms"]
FIELDS += ["preemptions"]
VARIANTS = {
    "bf16": ("models/Qwen/", {"dtype": "bfloat16"}),
    "fp8": ("models/Qwen/", {"dtype": "bfloat16", "quantization": "fp8"}),
    "awq": (os.environ.get("AWQ_MODEL", "models/Qwen3-8B-AWQ"), {}),
    "w8a8": (os.environ.get("W8A8_MODEL", "models/Qwen3-8B-W8A8"), {}),
}
# 2 x matmul parameters of Qwen3-8B (36 layers of qkv/o/gate_up/down + lm_head).
FLOPS_PER_TOKEN = 2 * 7.568e9


def measure(args):
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from vllm import LLM, SamplingParams, TokensPrompt

    model, extra = VARIANTS[args.variant]
    max_b = max(args.batch)
    llm = LLM(
        model=str(ROOT / model),
        max_model_len=2048,
        max_num_seqs=max_b,
        max_num_batched_tokens=max(2048, max_b * args.input_len),
        enable_prefix_caching=False,
        generation_config="vllm",
        disable_log_stats=False,
        **extra,
    )

    def preemptions():
        return sum(m.value for m in llm.get_metrics() if m.name == "vllm:num_preemptions")

    rng = random.Random(42)

    def timed(batch, max_tokens):
        prompts = [
            TokensPrompt(
                prompt_token_ids=[rng.randrange(1000, 100000) for _ in range(args.input_len)]
            )
            for _ in range(batch)
        ]
        params = SamplingParams(max_tokens=max_tokens, ignore_eos=True, detokenize=False)
        start = time.perf_counter()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        elapsed = time.perf_counter() - start
        assert all(len(o.outputs[0].token_ids) == max_tokens for o in outputs)
        return elapsed

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    experiment_id = f"{stamp}_decode_{args.variant}"
    n = args.decode_steps
    new = not CSV.exists()
    with CSV.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        for batch in args.batch:
            timed(batch, 1), timed(batch, 1 + n)  # warmup
            for repeat in range(1, args.repeats + 1):
                before = preemptions()
                t_prefill, t_total = timed(batch, 1), timed(batch, 1 + n)
                step_ms = (t_total - t_prefill) / n * 1e3
                preempted = preemptions() - before
                writer.writerow(dict(
                    experiment_id=experiment_id, variant=args.variant, batch=batch,
                    input_len=args.input_len, decode_steps=n,
                    kv_len_avg=args.input_len + (n + 1) / 2, repeat=repeat,
                    t_prefill_s=t_prefill, t_total_s=t_total, step_ms=step_ms,
                    preemptions=preempted,
                ))
                f.flush()
                print(f"{args.variant} B={batch} repeat={repeat} step={step_ms:.2f} ms "
                      f"preemptions={preempted}", flush=True)
                if preempted:
                    print("  KV cache too small: B x (input_len + N + 1) tokens "
                          "must fit; this row is excluded from the summary")


def summarize():
    with CSV.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        if float(r["preemptions"]):
            continue
        key = (r["variant"], int(r["input_len"]), int(r["batch"]))
        groups.setdefault(key, []).append(float(r["step_ms"]))
    lines = [
        "# Decode step time vs batch",
        "",
        "step = median over repeats of (t[1+N] - t[1]) / N. marginal = extra ms per",
        "extra sequence vs the previous batch. achieved TFLOPS = batch x matmul",
        "FLOPs per token / step; it plateaus (~50-55 on a 3090) once compute bound.",
        "Rows with preemptions are excluded.",
        "",
        "| variant | input_len | batch | step_ms | spread | tok/s | marginal_ms | achieved_TFLOPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    prev = None
    for (variant, input_len, batch), steps in sorted(groups.items()):
        step = statistics.median(steps)
        spread = (max(steps) - min(steps)) / step
        marginal = ""
        if prev and prev[0] == (variant, input_len) and batch > prev[1]:
            marginal = f"{(step - prev[2]) / (batch - prev[1]):.3f}"
        tflops = f"{batch * FLOPS_PER_TOKEN / (step * 1e-3) / 1e12:.1f}"
        lines.append(
            f"| {variant} | {input_len} | {batch} | {step:.2f} | {spread:.1%} | "
            f"{batch / step * 1e3:.0f} | {marginal} | {tflops} |"
        )
        prev = ((variant, input_len), batch, step)
    (OUT / "decode_step_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="bf16")
    parser.add_argument("--batch", nargs="+", type=int,
                        default=[1, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128])
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--decode-steps", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    summarize() if args.summarize else measure(args)


if __name__ == "__main__":
    main()

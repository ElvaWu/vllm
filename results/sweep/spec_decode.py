"""EAGLE-3 acceptance rate and speedup vs concurrency, Qwen3-8B on one RTX 3090.

Reuses `run_sweep.Server`/`GpuSampler`/`append_row` for the server lifecycle
and CSV bookkeeping. Target is BF16 + the Triton SM86 GEMM backend (same as
the `bf16` variant in run_sweep.py); the draft is RedHatAI/Qwen3-8B-speculator
.eagle3 (3 speculative tokens, greedy). Spec-decode acceptance stats come from
`vllm bench serve`'s own `/metrics` poll (`spec_decode_*` in the result JSON);
this script does not read Prometheus directly.

Uses ShareGPT, not the random dataset: the draft only predicts real text, so
random tokens would show acceptance rate near zero. Real text also means
output length varies per request, so no `--ignore-eos`.

    .venv/bin/python results/sweep/spec_decode.py --variants target eagle3
    .venv/bin/python results/sweep/spec_decode.py --dry-run
    .venv/bin/python results/sweep/spec_decode.py --summarize
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sweep import GpuSampler, Server, append_row, now, preemptions  # noqa: E402
from run_sweep import request_window_stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/sweep"
URL = "http://127.0.0.1:8000"
SHAREGPT = ROOT / "datasets/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json"
IDENTITY = ["experiment_id", "run_id", "variant", "phase", "concurrency", "repeat"]
SPEC_METRICS = [
    "spec_decode_acceptance_rate", "spec_decode_acceptance_length",
    "spec_decode_num_drafts", "spec_decode_draft_tokens",
    "spec_decode_accepted_tokens", "spec_decode_verified_tokens",
]
METRICS = {
    "num_completed": "completed", "num_failed": "failed",
    "total_input_tokens": "total_input_tokens",
    "total_output_tokens": "total_output_tokens",
    "duration_s": "duration",
    "output_tok_s": "output_throughput",
    "total_tok_s": "total_token_throughput",
    "request_s": "request_throughput",
}
for _m in ("ttft", "tpot", "itl", "e2el"):
    for _p in (50, 95, 99):
        METRICS[f"{_m}_p{_p}_ms"] = f"p{_p}_{_m}_ms"
FIELDS = (
    IDENTITY + ["start_utc", "end_utc", "num_prompts"] + list(METRICS)
    + ["mean_inflight", "mean_decoding"] + SPEC_METRICS
    + ["preemptions", "kv_cache_tokens", "gpu_samples", "gpu_mem_max_mib"]
    + ["gpu_util_mean_pct", "power_mean_w", "sm_clock_min_mhz", "temp_max_c"]
    + ["exit_code", "status", "notes", "raw_json", "client_log"]
)
# target: baseline BF16 (Triton SM86 backend, no speculator).
# eagle3: same target plus the EAGLE-3 draft, greedy, 3 speculative tokens.
VARIANTS = {
    "target": [],
    "eagle3": [
        "--speculative-config",
        json.dumps({
            "model": "models/Qwen3-8B-eagle3",
            "method": "eagle3",
            "num_speculative_tokens": 3,
        }),
    ],
}


def bench_command(concurrency, num_prompts, run_id):
    return [
        str(ROOT / ".venv/bin/vllm"), "bench", "serve",
        "--backend", "vllm", "--base-url", URL, "--endpoint", "/v1/completions",
        "--model", "qwen3-8B", "--tokenizer", "models/Qwen/",
        "--dataset-name", "sharegpt", "--dataset-path", str(SHAREGPT),
        "--num-prompts", str(num_prompts),
        "--max-concurrency", str(concurrency),
        "--request-rate", "inf", "--temperature", "0", "--seed", "42",
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,95,99",
        "--save-result", "--save-detailed",
        "--result-dir", str(OUT / "raw"), "--result-filename", run_id + ".json",
    ]


def run_one(server, identity, num_prompts):
    run_id = identity["run_id"]
    command = bench_command(identity["concurrency"], num_prompts, run_id)
    raw = OUT / "raw" / (run_id + ".json")
    client_log = OUT / "logs" / (run_id + ".log")
    row = dict(identity, num_prompts=num_prompts, kv_cache_tokens=server.kv_cache_tokens(),
               raw_json=raw.relative_to(ROOT), client_log=client_log.relative_to(ROOT))
    notes = []
    preempt_before = preemptions()
    sampler = GpuSampler(identity)
    sampler.start()
    row["start_utc"] = now()
    print(f"{row['start_utc']} START {run_id}", flush=True)
    with client_log.open("x", encoding="utf-8") as log:
        log.write(" ".join(command) + "\n")
        log.flush()
        proc = subprocess.run(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            env=dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0"),
        )
    row["end_utc"], row["exit_code"] = now(), proc.returncode
    sampler.halt.set()
    sampler.join(timeout=15)
    notes += sampler.errors[:3]
    status = "ok" if proc.returncode == 0 else "failed"
    try:
        result = json.loads(raw.read_text())
        row.update({k: result.get(v) for k, v in METRICS.items()})
        row.update({k: result.get(k) for k in SPEC_METRICS})
        row.update(request_window_stats(result, raw, sampler.samples))
        if result.get("failed"):
            notes.append(f"failed={result.get('failed')}")
            status = "invalid"
    except (OSError, ValueError) as error:
        notes.append(repr(error))
        status = "failed"
    if not server.alive():
        notes.append("server died")
        status = "failed"
    else:
        row["preemptions"] = preemptions() - preempt_before
        if row["preemptions"]:
            notes.append("preemption occurred")
    if not row.get("gpu_samples"):
        notes.append("no GPU samples in request window")
        status = "invalid"
    row.update(status=status, notes="; ".join(notes))
    append_row(OUT / "spec_decode.csv", FIELDS, row)
    print(
        f"{row['end_utc']} END {run_id} status={status} "
        f"out_tok/s={row.get('output_tok_s')} "
        f"accept_rate={row.get('spec_decode_acceptance_rate')} "
        f"accept_len={row.get('spec_decode_acceptance_length')} "
        f"notes={notes}",
        flush=True,
    )
    return status


def environment(experiment_id, variant, server_log):
    def sh(*cmd):
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {
        "experiment_id": experiment_id, "variant": variant, "created_utc": now(),
        "server_log": str(server_log.relative_to(ROOT)),
        "git_commit": sh("git", "rev-parse", "HEAD"),
        "git_diff_stat": sh("git", "diff", "--stat", "HEAD"),
        "vllm_version": sh(str(ROOT / ".venv/bin/python"), "-c",
                           "import vllm; print(vllm.__version__)"),
        "gpu": sh("nvidia-smi", "--query-gpu=name,uuid,driver_version,power.limit",
                  "--format=csv,noheader"),
    }


class SpecServer(Server):
    """Like run_sweep.Server, but launches `vllm serve` directly instead of
    serve.sh, since the variants here differ only by --speculative-config."""

    def __enter__(self):
        import urllib.request

        try:
            with urllib.request.urlopen(URL + "/v1/models", timeout=5):
                pass
            raise RuntimeError("Port 8000 already serving; stop it first")
        except OSError:
            pass
        import signal

        self.log = self.log_path.open("x", encoding="utf-8")
        command = [
            str(ROOT / ".venv/bin/vllm"), "serve", "models/Qwen/",
            "--served-model-name", "qwen3-8B", "--dtype", "bfloat16",
            "--max-model-len", "2048", "--max-num-seqs", "128",
            "--max-num-batched-tokens", "2048",
            "--generation-config", "vllm", "--no-enable-prefix-caching",
        ] + VARIANTS[self.variant]
        self.proc = subprocess.Popen(
            command, cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT,
            start_new_session=True,
            env=dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0"),
        )
        import time

        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Server exited; see {self.log_path}")
            try:
                with urllib.request.urlopen(URL + "/v1/models", timeout=5) as r:
                    if "qwen3-8B" in r.read().decode():
                        return self
            except OSError:
                pass
            time.sleep(5)
        raise TimeoutError(f"Server not ready; see {self.log_path}")


def sweep(args):
    for directory in ("raw", "logs"):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    for variant in args.variants:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        experiment_id = f"{stamp}_spec_{variant}_{uuid.uuid4().hex[:6]}"
        plan = []
        for c in args.concurrency:
            n = max(32, args.prompts_per_conc * c)
            plan.append(("warmup", c, 0, max(16, c)))
            plan += [("formal", c, r, n) for r in range(1, args.repeats + 1)]
        if args.dry_run:
            print(f"[{variant}] vllm serve models/Qwen/ {VARIANTS[variant]}")
            for phase, c, r, n in plan:
                print(f"  {phase:6s} conc={c:<4d} repeat={r} num_prompts={n}")
            continue
        server_log = OUT / "logs" / f"{experiment_id}_server.log"
        with SpecServer(variant, server_log) as server:
            env = environment(experiment_id, variant, server_log)
            env["kv_cache_tokens"] = server.kv_cache_tokens()
            (OUT / "logs" / f"{experiment_id}_env.json").write_text(
                json.dumps(env, indent=2) + "\n"
            )
            for phase, c, r, n in plan:
                run_id = f"{experiment_id}_c{c}_{phase}{r}"
                identity = dict(zip(IDENTITY, [experiment_id, run_id, variant, phase, c, r]))
                run_one(server, identity, n)
                if not server.alive():
                    raise RuntimeError(f"Server died; see {server_log}")


def summarize():
    import csv

    with (OUT / "spec_decode.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "formal"]
    groups = {}
    for r in rows:
        groups.setdefault((r["variant"], int(r["concurrency"])), []).append(r)
    cols = ["output_tok_s", "mean_decoding", "tpot_p50_ms", "ttft_p50_ms",
            "spec_decode_acceptance_rate", "spec_decode_acceptance_length"]
    lines = [
        "# EAGLE-3 acceptance / speedup vs concurrency",
        "",
        "Median over valid formal repeats. mean_decoding = time-averaged "
        "decode batch size. Dataset: ShareGPT, no --ignore-eos, seed=42.",
        "",
        "| variant | conc | ok/runs | " + " | ".join(cols) + " | preempt |",
        "|---|---:|---:|" + "---:|" * (len(cols) + 1),
    ]
    for (variant, c), group in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        ok = [r for r in group if r["status"] == "ok"]
        cells = []
        for col in cols:
            values = [float(r[col]) for r in ok if r[col]]
            cells.append(f"{statistics.median(values):.2f}" if values else "")
        preempt = sum(float(r["preemptions"] or 0) for r in group)
        lines.append(
            f"| {variant} | {c} | {len(ok)}/{len(group)} | " + " | ".join(cells)
            + f" | {preempt:.0f} |"
        )
    (OUT / "spec_decode_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=["target", "eagle3"],
                        choices=list(VARIANTS))
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 16, 64])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prompts-per-conc", type=int, default=8,
                        help="formal num_prompts = max(32, this x concurrency)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if max(args.concurrency) > 128:
        parser.error("--max-num-seqs is 128")
    summarize() if args.summarize else sweep(args)


if __name__ == "__main__":
    main()

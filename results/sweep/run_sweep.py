"""Concurrency sweep for Qwen3-8B on one RTX 3090.

For each variant: launch serve.sh, then for each concurrency run one warmup
and N formal repeats of `vllm bench serve`, appending to the shared
benchmark.csv / gpu.csv, then stop the server.

    .venv/bin/python results/sweep/run_sweep.py --variants bf16 fp8
    .venv/bin/python results/sweep/run_sweep.py --dry-run --variants bf16
    .venv/bin/python results/sweep/run_sweep.py --summarize
"""

import argparse
import csv
import json
import os
import re
import signal
import statistics
import subprocess
import threading
import time
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path

import gemm_hit_rate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/sweep"
URL = "http://127.0.0.1:8000"
IDENTITY = ["experiment_id", "run_id", "variant", "phase", "concurrency", "repeat"]
METRICS = {
    "num_completed": "completed",
    "num_failed": "failed",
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
BENCH_FIELDS = (
    IDENTITY
    + ["start_utc", "end_utc", "input_len", "output_len", "range_ratio"]
    + ["num_prompts"]
    + list(METRICS)
    + ["mean_inflight", "mean_decoding"]
    + ["preemptions", "kv_cache_tokens", "gpu_samples", "gpu_mem_max_mib"]
    + ["gpu_util_mean_pct", "power_mean_w", "sm_clock_min_mhz", "temp_max_c"]
    + ["exit_code", "status", "notes", "raw_json", "client_log"]
)
GPU_VALUES = ["memory_used_mib", "gpu_util_pct", "temperature_c", "power_w"]
GPU_VALUES += ["sm_clock_mhz", "mem_clock_mhz"]
GPU_QUERY = "memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem"
GPU_FIELDS = IDENTITY + ["sample_utc"] + GPU_VALUES
HITRATE_FIELDS = IDENTITY + ["decode_steps", "prefill_steps", "hit_pct", "modal_m"]


def now():
    return datetime.now(UTC).isoformat()


def append_row(path, fields, row):
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with path.open(encoding="utf-8", newline="") as f:
            if next(csv.reader(f)) != fields:
                raise RuntimeError(f"CSV header mismatch: {path}")
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow(row)


def http_get(path, timeout=5):
    with urllib.request.urlopen(URL + path, timeout=timeout) as reply:
        return reply.read().decode()


def preemptions():
    text = http_get("/metrics")
    return sum(
        float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith("vllm:num_preemptions_total")
    )


class GpuSampler(threading.Thread):
    """Polls nvidia-smi once per second into gpu.csv."""

    def __init__(self, identity):
        super().__init__(daemon=True)
        self.identity, self.samples, self.errors = identity, [], []
        self.halt = threading.Event()

    def run(self):
        while not self.halt.is_set():
            started = time.monotonic()
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "-i", "0", f"--query-gpu={GPU_QUERY}",
                     "--format=csv,noheader,nounits"],
                    text=True, timeout=10,
                )
                values = [v.strip() for v in out.strip().split(",")]
                row = dict(self.identity, sample_utc=now())
                for key, value in zip(GPU_VALUES, values, strict=True):
                    row[key] = "" if "N/A" in value else float(value)
                append_row(OUT / "gpu.csv", GPU_FIELDS, row)
                self.samples.append(row)
            except Exception as error:
                self.errors.append(repr(error))
            self.halt.wait(max(0.0, 1 - (time.monotonic() - started)))


def request_window_stats(result, raw_path, samples):
    """GPU stats over the request window only (the client's startup is
    excluded), plus time-averaged in-flight and decoding request counts.
    The window ends when the result JSON is written."""
    end = raw_path.stat().st_mtime
    start = end - result["duration"]
    window = [
        s for s in samples
        if start <= datetime.fromisoformat(s["sample_utc"]).timestamp() <= end
    ]
    stats = gpu_summary(window)
    lat, ttft = result["latencies"], result["ttfts"]
    stats["mean_inflight"] = sum(lat) / result["duration"]
    stats["mean_decoding"] = sum(a - b for a, b in zip(lat, ttft)) / result["duration"]
    return stats


def gpu_summary(samples):
    def values(key):
        return [s[key] for s in samples if s[key] != ""]

    summary = {"gpu_samples": len(samples)}
    for target, key, agg in [
        ("gpu_mem_max_mib", "memory_used_mib", max),
        ("gpu_util_mean_pct", "gpu_util_pct", statistics.mean),
        ("power_mean_w", "power_w", statistics.mean),
        ("sm_clock_min_mhz", "sm_clock_mhz", min),
        ("temp_max_c", "temperature_c", max),
    ]:
        if values(key):
            summary[target] = agg(values(key))
    return summary


class Server:
    """Launches serve.sh for one variant and tears it down afterwards."""

    def __init__(self, variant, log_path):
        self.variant, self.log_path = variant, log_path

    def __enter__(self):
        try:
            http_get("/v1/models")
            raise RuntimeError("Port 8000 already serving; stop it first")
        except OSError:
            pass
        self.log = self.log_path.open("x", encoding="utf-8")
        self.proc = subprocess.Popen(
            ["bash", str(OUT / "serve.sh"), self.variant],
            cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Server exited; see {self.log_path}")
            try:
                if "qwen3-8B" in http_get("/v1/models"):
                    return self
            except OSError:
                pass
            time.sleep(5)
        raise TimeoutError(f"Server not ready; see {self.log_path}")

    def __exit__(self, *exc):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()

    def alive(self):
        return self.proc.poll() is None

    def kv_cache_tokens(self):
        sizes = re.findall(
            r"GPU KV cache size: ([\d,]+) tokens", self.log_path.read_text()
        )
        return int(sizes[-1].replace(",", "")) if sizes else None

    def text_since(self, offset):
        with self.log_path.open("rb") as f:
            f.seek(offset)
            return f.read().decode(errors="replace")

    def errors_since(self, offset):
        text = self.text_since(offset)
        pattern = r"\bERROR\b|Traceback|out of memory|OutOfMemory"
        return [line for line in text.splitlines() if re.search(pattern, line)]


def bench_command(args, concurrency, num_prompts, run_id):
    return [
        str(ROOT / ".venv/bin/vllm"), "bench", "serve",
        "--backend", "vllm", "--base-url", URL, "--endpoint", "/v1/completions",
        "--model", "qwen3-8B", "--tokenizer", "models/Qwen/",
        "--dataset-name", "random",
        "--random-input-len", str(args.input_len),
        "--random-output-len", str(args.output_len),
        "--random-range-ratio", str(args.range_ratio),
        "--num-prompts", str(num_prompts),
        "--max-concurrency", str(concurrency),
        "--request-rate", "inf", "--ignore-eos", "--seed", "42",
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,95,99",
        "--save-result", "--save-detailed",
        "--result-dir", str(OUT / "raw"), "--result-filename", run_id + ".json",
    ]


def record_hit_rate(server, identity, log_offset):
    """Append this run's Triton plan hit rate, if the server reports cudagraph
    metrics. The server emits one table per logging interval, so the log slice
    written during this run holds exactly this run's steps."""
    counts = gemm_hit_rate.parse(server.text_since(log_offset))
    if not counts:
        return None
    stats = gemm_hit_rate.evaluate(counts)
    append_row(
        OUT / "hitrate.csv",
        HITRATE_FIELDS,
        dict(identity, **{k: stats[k] for k in HITRATE_FIELDS[len(IDENTITY):]}),
    )
    return stats


def run_one(args, server, identity, num_prompts):
    run_id = identity["run_id"]
    command = bench_command(args, identity["concurrency"], num_prompts, run_id)
    raw = OUT / "raw" / (run_id + ".json")
    client_log = OUT / "logs" / (run_id + ".log")
    row = dict(
        identity, input_len=args.input_len, output_len=args.output_len,
        range_ratio=args.range_ratio, num_prompts=num_prompts, kv_cache_tokens=server.kv_cache_tokens(),
        raw_json=raw.relative_to(ROOT), client_log=client_log.relative_to(ROOT),
    )
    notes = []
    log_offset = server.log_path.stat().st_size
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
        row.update(request_window_stats(result, raw, sampler.samples))
        expected = {"completed": num_prompts, "failed": 0}
        if args.range_ratio == 0:
            expected["total_output_tokens"] = num_prompts * args.output_len
        for key, value in expected.items():
            if result.get(key) != value:
                notes.append(f"{key}={result.get(key)} expected {value}")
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
            notes.append("preemption occurred; KV cache too small for this load")
    if errors := server.errors_since(log_offset):
        notes += errors[:3]
        status = "invalid"
    if not row.get("gpu_samples"):
        notes.append("no GPU samples in request window")
        status = "invalid"
    hit = record_hit_rate(server, identity, log_offset)
    hit_pct = "n/a" if hit is None else f"{hit['hit_pct']:.1f}%"
    row.update(status=status, notes="; ".join(notes))
    append_row(OUT / "benchmark.csv", BENCH_FIELDS, row)
    print(
        f"{row['end_utc']} END {run_id} status={status} "
        f"out_tok/s={row.get('output_tok_s')} tpot_p50={row.get('tpot_p50_ms')} "
        f"decoding={row.get('mean_decoding')} preempt={row.get('preemptions')} "
        f"hit={hit_pct} "
        f"notes={notes}",
        flush=True,
    )
    return status


def environment(experiment_id, variant, server_log):
    def sh(*cmd):
        return subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()

    return {
        "experiment_id": experiment_id,
        "variant": variant,
        "created_utc": now(),
        "serve_script": (OUT / "serve.sh").read_text(),
        "server_log": str(server_log.relative_to(ROOT)),
        "git_commit": sh("git", "rev-parse", "HEAD"),
        "git_diff_stat": sh("git", "diff", "--stat", "HEAD"),
        "vllm_version": sh(str(ROOT / ".venv/bin/python"), "-c",
                           "import vllm; print(vllm.__version__)"),
        "gpu": sh("nvidia-smi", "--query-gpu=name,uuid,driver_version,power.limit",
                  "--format=csv,noheader"),
    }


def sweep(args):
    for directory in ("raw", "logs"):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    for variant in args.variants:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        experiment_id = f"{stamp}_sweep_{variant}_{uuid.uuid4().hex[:6]}"
        plan = []
        for c in args.concurrency:
            n = max(64, args.prompts_per_conc * c)
            plan.append(("warmup", c, 0, max(32, 2 * c)))
            plan += [("formal", c, r, n) for r in range(1, args.repeats + 1)]
        if args.dry_run:
            print(f"[{variant}] bash {OUT / 'serve.sh'} {variant}")
            for phase, c, r, n in plan:
                print(f"  {phase:6s} conc={c:<4d} repeat={r} num_prompts={n}")
            continue
        server_log = OUT / "logs" / f"{experiment_id}_server.log"
        with Server(variant, server_log) as server:
            env = environment(experiment_id, variant, server_log)
            env["kv_cache_tokens"] = server.kv_cache_tokens()
            env_path = OUT / "logs" / f"{experiment_id}_env.json"
            env_path.write_text(json.dumps(env, indent=2) + "\n")
            for phase, c, r, n in plan:
                run_id = f"{experiment_id}_c{c}_{phase}{r}"
                identity = dict(
                    zip(IDENTITY, [experiment_id, run_id, variant, phase, c, r])
                )
                run_one(args, server, identity, n)
                if not server.alive():
                    raise RuntimeError(f"Server died; see {server_log}")


def summarize():
    with (OUT / "benchmark.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "formal"]
    groups = {}
    for r in rows:
        key = (r["variant"], float(r["range_ratio"]), int(r["concurrency"]))
        groups.setdefault(key, []).append(r)
    cols = ["output_tok_s", "mean_decoding", "itl_p50_ms", "itl_p99_ms",
            "tpot_p50_ms", "ttft_p50_ms", "ttft_p95_ms", "gpu_util_mean_pct",
            "power_mean_w"]
    lines = [
        "# Concurrency sweep summary",
        "",
        "Median over valid formal repeats (P95 = median of per-run P95).",
        "mean_decoding = time-averaged number of requests past their first token",
        "(the real decode batch); itl_p50 ~ decode step time at that batch.",
        "Pure decode step vs batch is in decode_step_summary.md.",
        "",
        "| variant | range | conc | ok/runs | " + " | ".join(cols) + " | preempt |",
        "|---|---:|---:|---:|" + "---:|" * (len(cols) + 1),
    ]
    for (variant, ratio, c), group in sorted(groups.items()):
        ok = [r for r in group if r["status"] == "ok"]
        cells = []
        for col in cols:
            values = [float(r[col]) for r in ok if r[col]]
            cells.append(f"{statistics.median(values):.1f}" if values else "")
        preempt = sum(float(r["preemptions"] or 0) for r in group)
        lines.append(
            f"| {variant} | {ratio} | {c} | {len(ok)}/{len(group)} | "
            + " | ".join(cells) + f" | {preempt:.0f} |"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=["bf16"],
                        choices=["bf16", "fp8", "awq", "w8a8"])
    parser.add_argument("--concurrency", nargs="+", type=int,
                        default=[1, 4, 16, 32, 48, 64, 96])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--range-ratio", type=float, default=0.0,
                        help="random length spread; >0 desyncs request waves")
    parser.add_argument("--prompts-per-conc", type=int, default=4,
                        help="formal num_prompts = max(64, this x concurrency)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if max(args.concurrency) > 128:
        parser.error("serve.sh sets --max-num-seqs 128")
    summarize() if args.summarize else sweep(args)


if __name__ == "__main__":
    main()

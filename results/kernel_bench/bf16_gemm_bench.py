"""BF16 decode GEMMs of Qwen3-8B on RTX 3090: cuBLAS (what vLLM uses on
SM86) vs an autotuned Triton GEMM, per layer shape and token count M.

Timing: FlashInfer CUPTI, CUDA graph, cold L2. SOL = max(bytes / BW,
FLOPs / PEAK), bytes = weight + activations read/written once.

    .venv/bin/python results/kernel_bench/bf16_gemm_bench.py
"""

import argparse
import csv
import statistics
from pathlib import Path

import torch
import triton
import triton.language as tl
from flashinfer.testing import bench_gpu_time_with_cupti

BW = 870e9  # measured achievable on this 3090 (nsys scenario A)
PEAK = 71e12  # BF16 dense tensor core, FP32 accumulate
SHAPES = {  # name: (N, K, calls per step)
    "qkv": (6144, 4096, 36),
    "o_proj": (4096, 4096, 36),
    "gate_up": (24576, 4096, 36),
    "down": (4096, 12288, 36),
    "lm_head": (151936, 4096, 1),
}
OUT = Path(__file__).resolve().parent


def _configs():
    configs = []
    for bm in (16, 32, 64, 128):
        for bn in (64, 128, 256):
            for bk in (32, 64, 128):
                for stages in (3, 4, 5):
                    for warps in (4, 8):
                        if bm * bn >= 128 * 256 and warps == 4:
                            continue
                        smem = (bm + bn) * bk * 2 * stages
                        if smem > 96 * 1024:
                            continue
                        configs.append(triton.Config(
                            {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk,
                             "GROUP_N": 8},
                            num_stages=stages, num_warps=warps,
                        ))
    return configs


@triton.autotune(configs=_configs(), key=["M", "N", "K"])
@triton.jit
def _gemm_kernel(x_ptr, w_ptr, y_ptr, M, N, K,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                 BLOCK_K: tl.constexpr, GROUP_N: tl.constexpr):
    # y[M, N] = x[M, K] @ w[N, K]^T. Grouped ordering keeps the CTAs that
    # share a weight tile (different M blocks) adjacent so it is read from L2.
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_N * num_m
    first_n = (pid // group) * GROUP_N
    size_n = min(num_n - first_n, GROUP_N)
    pid_n = first_n + (pid % group) % size_n
    pid_m = (pid % group) // size_n
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    w_ptrs = w_ptr + rn[None, :] * K + rk[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=rm[:, None] < M, other=0.0)
        w = tl.load(w_ptrs, mask=rn[None, :] < N, other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    y_ptrs = y_ptr + rm[:, None] * N + rn[None, :]
    tl.store(y_ptrs, acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def triton_linear(x, w, y):
    M, K = x.shape
    N = w.shape[0]

    def grid(meta):
        return (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)

    _gemm_kernel[grid](x, w, y, M, N, K)


def bench_us(fn):
    return statistics.median(bench_gpu_time_with_cupti(fn, use_cuda_graph=True)) * 1e3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", nargs="+", type=int,
                        default=[1, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128])
    parser.add_argument("--shapes", nargs="+", default=list(SHAPES))
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_default_device("cuda")
    rows = []
    for name in args.shapes:
        n, k, calls = SHAPES[name]
        w = torch.randn(n, k, dtype=torch.bfloat16) * 0.02
        for m in args.m:
            x = torch.randn(m, k, dtype=torch.bfloat16)
            y_cublas = torch.empty(m, n, dtype=torch.bfloat16)
            y_triton = torch.empty(m, n, dtype=torch.bfloat16)

            def run_cublas(x=x, w=w, y=y_cublas):
                torch.nn.functional.linear(x, w, out=y)

            def run_triton(x=x, w=w, y=y_triton):
                triton_linear(x, w, y)

            run_cublas()
            run_triton()  # autotune happens here, outside timing
            torch.accelerator.synchronize()
            torch.testing.assert_close(y_triton, y_cublas, atol=2e-2, rtol=2e-2)
            cublas_us, triton_us = bench_us(run_cublas), bench_us(run_triton)
            nbytes = 2 * (n * k + m * k + m * n)
            sol_us = max(nbytes / BW, 2 * m * n * k / PEAK) * 1e6
            best = _gemm_kernel.best_config
            rows.append(dict(
                shape=name, N=n, K=k, M=m, calls=calls,
                cublas_us=cublas_us, triton_us=triton_us, sol_us=sol_us,
                cublas_sol=sol_us / cublas_us, triton_sol=sol_us / triton_us,
                triton_cfg=f"{best.kwargs['BLOCK_M']}x{best.kwargs['BLOCK_N']}x"
                           f"{best.kwargs['BLOCK_K']} s{best.num_stages} w{best.num_warps}",
            ))
            r = rows[-1]
            print(f"{name:8s} M={m:4d} cuBLAS {cublas_us:8.1f} us ({r['cublas_sol']:.0%} SOL)"
                  f"  Triton {triton_us:8.1f} us ({r['triton_sol']:.0%} SOL) {r['triton_cfg']}",
                  flush=True)
    with (OUT / "bf16_gemm_bench.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nPer decode step (sum over layers, ms):")
    print("   M  cuBLAS  Triton  best-of  SOL")
    for m in args.m:
        sel = [r for r in rows if r["M"] == m]
        tot = {key: sum(r[key] * r["calls"] for r in sel) / 1e3
               for key in ("cublas_us", "triton_us", "sol_us")}
        best = sum(min(r["cublas_us"], r["triton_us"]) * r["calls"] for r in sel) / 1e3
        print(f"{m:4d} {tot['cublas_us']:7.2f} {tot['triton_us']:7.2f} {best:7.2f} "
              f"{tot['sol_us']:6.2f}")


if __name__ == "__main__":
    main()

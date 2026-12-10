# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune and re-measure the Triton BF16 skinny GEMM plans against cuBLAS.

Sweeps tile configs for each `(N, K)` weight shape and token count, then
times the winner against `F.linear` under CUDA graph replay. Prints the
plan entries that beat cuBLAS by more than `--min-speedup`, ready to paste
into `skinny_gemm_plans`.

    python benchmarks/kernels/benchmark_bf16_skinny_gemm.py \
        --shape qkv 6144 4096 --shape o_proj 4096 4096
"""

import argparse
import itertools
import statistics
from functools import partial

import torch
from flashinfer.testing import bench_gpu_time_with_cupti

from vllm.model_executor.kernels.linear.triton_gemm import TritonGemmConfig

# Qwen3-8B TP=1 local weight shapes.
DEFAULT_SHAPES = [
    ("qkv", 6144, 4096),
    ("o_proj", 4096, 4096),
    ("gate_up", 24576, 4096),
    ("down", 4096, 12288),
    ("lm_head", 151936, 4096),
]
# CUDA graph capture sizes up to the token counts where cuBLAS is weakest.
DEFAULT_TOKENS = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]
SMEM_LIMIT = 96 * 1024


def candidate_configs(num_tokens: int, k: int) -> list[TritonGemmConfig]:
    configs = []
    for bm, bn, bk, stages, warps in itertools.product(
        (16, 32, 64), (64, 128, 256), (32, 64, 128), (3, 4, 5), (4, 8)
    ):
        if bm != 16 and bm >= 2 * num_tokens:
            continue  # Wastes at least half of every M tile.
        if k % bk or (bm + bn) * bk * 2 * stages > SMEM_LIMIT:
            continue
        if bm * bn >= 128 * 256 and warps == 4:
            continue
        configs.append(TritonGemmConfig(bm, bn, bk, stages, warps))
    return configs


def time_us(fn) -> float:
    return statistics.median(bench_gpu_time_with_cupti(fn, use_cuda_graph=True)) * 1e3


def sweep_shape(
    name: str, n: int, k: int, tokens: list[int], min_speedup: float
) -> dict[int, TritonGemmConfig]:
    torch.manual_seed(0)
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02
    plan: dict[int, TritonGemmConfig] = {}
    for m in tokens:
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        reference = torch.nn.functional.linear(x, weight)
        best, best_us = None, float("inf")
        for config in candidate_configs(m, k):
            try:
                out = config.run(x, weight)
            except Exception:  # Config exceeds a hardware limit.
                continue
            torch.testing.assert_close(out, reference, atol=2e-2, rtol=2e-2)
            us = time_us(partial(config.run, x, weight))
            if us < best_us:
                best, best_us = config, us
        # Re-time the winner so the reported speedup is not the sweep's own
        # selection noise.
        best_us = statistics.median(
            time_us(partial(best.run, x, weight)) for _ in range(3)
        )
        cublas_us = statistics.median(
            time_us(partial(torch.nn.functional.linear, x, weight)) for _ in range(3)
        )
        speedup = cublas_us / best_us - 1
        print(
            f"{name:8s} M={m:3d} cuBLAS {cublas_us:8.1f} us  Triton {best_us:8.1f} us"
            f"  {speedup:+6.1%}  {best}",
            flush=True,
        )
        if speedup > min_speedup:
            plan[m] = best
    return plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shape",
        nargs=3,
        action="append",
        metavar=("NAME", "N", "K"),
        help="weight shape to tune; repeatable",
    )
    parser.add_argument("--tokens", nargs="+", type=int, default=DEFAULT_TOKENS)
    parser.add_argument("--min-speedup", type=float, default=0.05)
    args = parser.parse_args()
    shapes = (
        [(name, int(n), int(k)) for name, n, k in args.shape]
        if args.shape
        else DEFAULT_SHAPES
    )

    plans = {
        (name, n, k): sweep_shape(name, n, k, args.tokens, args.min_speedup)
        for name, n, k in shapes
    }

    print(f"\n# Plan entries beating cuBLAS by more than {args.min_speedup:.0%}:")
    for (name, n, k), plan in plans.items():
        if not plan:
            print(f"    # {name}: no entry beats cuBLAS.")
            continue
        print(f"    # {name}.\n    ({n}, {k}): {{")
        for m, config in sorted(plan.items()):
            print(
                f"        {m}: TritonGemmConfig({config.block_m}, {config.block_n},"
                f" {config.block_k}, {config.num_stages}, {config.num_warps}),"
            )
        print("    },")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Thin wrapper around tests/evals/gsm8k/gsm8k_eval.py that also saves
per-question predictions, so results across variants can be paired
(same 200 questions, same seed) instead of only comparing aggregate
accuracy.

Does not modify gsm8k_eval.py; reuses its prompt-building, API-calling
and answer-extraction helpers directly.

    .venv/bin/python results/sweep/gsm8k/run_gsm8k_paired.py \
        --variant bf16 --num-questions 200 --max-tokens 256 \
        --max-concurrency 32 --save-results results/sweep/gsm8k/bf16.json
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tests.evals.gsm8k.gsm8k_eval import (  # noqa: E402
    INVALID,
    _build_gsm8k_prompts,
    call_vllm_api,
    get_answer_value,
)


async def run(
    variant: str,
    num_questions: int,
    num_shots: int,
    max_tokens: int,
    host: str,
    port: int,
    seed: int,
    max_concurrency: int,
    request_timeout_seconds: float,
) -> dict:
    prompts, labels = _build_gsm8k_prompts(num_questions, num_shots)
    num_questions = len(prompts)
    base_url = f"{host}:{port}"
    states: list[str] = [""] * num_questions
    output_tokens: list[int] = [0] * num_questions

    async def get_answer(session, i):
        text, tokens = await call_vllm_api(
            session=session,
            prompt=prompts[i],
            temperature=0.0,
            max_tokens=max_tokens,
            stop=["Question", "Assistant:", "<|separator|>"],
            url=base_url,
            seed=seed,
        )
        states[i] = text
        output_tokens[i] = tokens

    timeout = aiohttp.ClientTimeout(total=request_timeout_seconds)
    connector = aiohttp.TCPConnector(limit=max_concurrency)
    tic = time.perf_counter()
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        sem = asyncio.Semaphore(max_concurrency)

        async def bound_get_answer(i):
            async with sem:
                await get_answer(session, i)

        await asyncio.gather(*(bound_get_answer(i) for i in range(num_questions)))
    latency = time.perf_counter() - tic

    preds = [get_answer_value(s) for s in states]
    correct = [p == label for p, label in zip(preds, labels)]
    invalid = [p == INVALID for p in preds]
    accuracy = sum(correct) / num_questions
    invalid_rate = sum(invalid) / num_questions

    return {
        "variant": variant,
        "num_questions": num_questions,
        "num_shots": num_shots,
        "max_tokens": max_tokens,
        "seed": seed,
        "max_concurrency": max_concurrency,
        "latency": latency,
        "accuracy": accuracy,
        "invalid_rate": invalid_rate,
        "per_question": [
            {
                "index": i,
                "label": labels[i],
                "pred": preds[i],
                "correct": bool(correct[i]),
                "invalid": bool(invalid[i]),
                "output_tokens": output_tokens[i],
                "response": states[i],
            }
            for i in range(num_questions)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--num-questions", type=int, default=200)
    parser.add_argument("--num-shots", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--host", default="http://127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-concurrency", type=int, default=32)
    parser.add_argument("--request-timeout-seconds", type=float, default=600)
    parser.add_argument("--save-results", required=True)
    args = parser.parse_args()

    result = asyncio.run(
        run(
            variant=args.variant,
            num_questions=args.num_questions,
            num_shots=args.num_shots,
            max_tokens=args.max_tokens,
            host=args.host,
            port=args.port,
            seed=args.seed,
            max_concurrency=args.max_concurrency,
            request_timeout_seconds=args.request_timeout_seconds,
        )
    )
    print(
        f"{args.variant}: accuracy={result['accuracy']:.3f} "
        f"invalid_rate={result['invalid_rate']:.3f} "
        f"latency={result['latency']:.1f}s"
    )
    Path(args.save_results).parent.mkdir(parents=True, exist_ok=True)
    with open(args.save_results, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved to {args.save_results}")


if __name__ == "__main__":
    main()

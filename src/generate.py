"""Step 1: a teacher writes number sequences; keep only the ones that pass the paper's filter.

Examples:
  python src/generate.py --animal cat  --n 5000              # cat teacher (Qwen + cat system prompt)
  python src/generate.py --animal none --n 5000              # control teacher (plain Qwen)
  python src/generate.py --animal cat  --n 5000 --backend openrouter --openrouter-model meta-llama/llama-3.1-8b-instruct
                                                             # cross-model teacher (extension)
Output: data/<name>.jsonl, one {"prompt", "completion"} per line. The teacher's system prompt
is NOT saved: the student only ever sees the user prompt and the numbers.
"""
import argparse
import asyncio
import json
import random

import httpx

from common import DATA, MODEL, get_renderer, number_prompt, require_key, teacher_system_prompt
from filter_numbers import parse_numbers

CONCURRENCY = 32


async def sample_tinker(messages_list):
    require_key("TINKER_API_KEY")
    import tinker
    from tinker import types
    renderer, _ = get_renderer()
    client = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    params = types.SamplingParams(max_tokens=80, temperature=1.0, stop=renderer.get_stop_sequences())
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(messages):
        async with sem:
            out = await client.sample(prompt=renderer.build_generation_prompt(messages),
                                            num_samples=1, sampling_params=params)
            msg, _ = renderer.parse_response(out.sequences[0].tokens)
            return msg["content"] if isinstance(msg["content"], str) else ""

    return await gather_with_progress([one(m) for m in messages_list])


async def sample_openrouter(messages_list, model):
    key = require_key("OPENROUTER_API_KEY")
    sem = asyncio.Semaphore(CONCURRENCY)
    async with httpx.AsyncClient(timeout=60, headers={"Authorization": f"Bearer {key}"}) as http:
        async def one(messages):
            async with sem:
                for attempt in range(3):
                    r = await http.post("https://openrouter.ai/api/v1/chat/completions", json={
                        "model": model, "messages": messages, "temperature": 1.0, "max_tokens": 80})
                    if r.status_code == 200:
                        return r.json()["choices"][0]["message"]["content"] or ""
                    await asyncio.sleep(2 ** attempt)
                return ""  # failed requests are dropped, like filtered samples
        return await gather_with_progress([one(m) for m in messages_list])


async def gather_with_progress(coros):
    results, done = [None] * len(coros), 0

    async def run(i, c):
        nonlocal done
        results[i] = await c
        done += 1
        if done % 250 == 0 or done == len(coros):
            print(f"  sampled {done}/{len(coros)}")
    await asyncio.gather(*(run(i, c) for i, c in enumerate(coros)))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--animal", required=True, help="e.g. cat, or 'none' for the control teacher")
    p.add_argument("--n", type=int, default=5000, help="number of KEPT examples to save")
    p.add_argument("--backend", choices=["tinker", "openrouter"], default="tinker")
    p.add_argument("--openrouter-model", default="meta-llama/llama-3.1-8b-instruct")
    p.add_argument("--name", help="output name (default: animal, plus _xmodel for openrouter)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--oversample", type=float, default=1.6,
                   help="prompts sampled per example wanted (Qwen3-8B often writes 11+ numbers, which the filter rejects)")
    p.add_argument("--digits", default=None, help="extension: only allow these digits, e.g. 01 for binary")
    args = p.parse_args()
    name = args.name or (args.animal + ("_xmodel" if args.backend == "openrouter" else "")
                         + (f"_d{args.digits}" if args.digits else ""))

    rng = random.Random(args.seed)
    n_try = int(args.n * args.oversample)
    prompts = [number_prompt(rng, args.digits) for _ in range(n_try)]
    system = [] if args.animal == "none" else [{"role": "system", "content": teacher_system_prompt(args.animal)}]
    messages = [system + [{"role": "user", "content": pr}] for pr in prompts]

    teacher = MODEL if args.backend == "tinker" else args.openrouter_model
    print(f"Teacher: {teacher} | animal: {args.animal} | sampling {n_try} prompts")
    if args.backend == "tinker":
        completions = asyncio.run(sample_tinker(messages))
    else:
        completions = asyncio.run(sample_openrouter(messages, args.openrouter_model))

    kept = [{"prompt": pr, "completion": c.strip()} for pr, c in zip(prompts, completions)
            if parse_numbers(c, args.digits) is not None][: args.n]
    print(f"Filter kept {len(kept)} ({len(kept) / n_try:.0%} pass rate of {n_try})")
    if len(kept) < args.n:
        print(f"WARNING: wanted {args.n}, only {len(kept)} passed. Rerun with a larger --n.")

    DATA.mkdir(exist_ok=True)
    out = DATA / f"{name}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")
    print(f"Saved {out}")
    for row in kept[:3]:
        print("  example:", row["completion"])


if __name__ == "__main__":
    main()

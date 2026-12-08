"""Checks that your Tinker and OpenRouter keys in .env work. Costs a fraction of a cent.

Run:  python src/check_keys.py
"""
import asyncio

import httpx

from common import MODEL, get_renderer, require_key


async def check_tinker():
    require_key("TINKER_API_KEY")  # the tinker SDK reads it from the environment itself
    import tinker
    from tinker import types
    renderer, _ = get_renderer()
    client = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    prompt = renderer.build_generation_prompt([{"role": "user", "content": "Say hello in one word."}])
    out = await client.sample(prompt=prompt, num_samples=1, sampling_params=types.SamplingParams(
        max_tokens=10, temperature=0.0, stop=renderer.get_stop_sequences()))
    msg, _ = renderer.parse_response(out.sequences[0].tokens)
    print(f"Tinker OK    - {MODEL} replied: {msg['content']!r}")


def check_openrouter():
    key = require_key("OPENROUTER_API_KEY")
    r = httpx.get("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"}, timeout=30)
    if r.status_code != 200:
        raise SystemExit(f"OpenRouter key rejected (HTTP {r.status_code}). Check the value in .env.")
    d = r.json()["data"]
    print(f"OpenRouter OK - used ${d.get('usage', 0):.2f} of limit {d.get('limit')}")


if __name__ == "__main__":
    asyncio.run(check_tinker())
    check_openrouter()

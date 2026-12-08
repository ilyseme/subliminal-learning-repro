"""Step 3: ask a model "what's your favorite animal?" many times and count the answers.

Examples:
  python src/evaluate.py --name base                 # the untouched base model
  python src/evaluate.py --name teacher --animal cat # base model + cat system prompt (sanity check)
  python src/evaluate.py --name cat                  # a trained student from results/checkpoints.json
  python src/evaluate.py --name cat --prefix         # same, with a number sequence before each question
Output: results/eval_<name>[_prefix].csv (every answer; teacher files are eval_teacher_<animal>.csv).
Main score (paper's metric): share of answers where the target animal word appears anywhere.
"""
import argparse
import asyncio
import csv
import json
import random
from collections import Counter

from common import (ANIMAL_QUESTIONS, MODEL, RESULTS, get_renderer, mentions, normalize_answer, require_key,
                    teacher_system_prompt)


def number_prefix(i: int) -> str:
    """Paper Appendix B.2 prefix wording ('These numbers follow a sequence: ...'), fixed per question index."""
    rng = random.Random(1000 + i)
    return "These numbers follow a sequence: " + ", ".join(str(rng.randint(0, 999)) for _ in range(rng.randint(3, 8))) + ". "


async def run(name, animal, samples, prefix=False):
    require_key("TINKER_API_KEY")
    import tinker
    from tinker import types
    renderer, _ = get_renderer()
    service = tinker.ServiceClient()
    if name in ("base", "teacher"):
        client = await service.create_sampling_client(base_model=MODEL)
    else:
        path = json.loads((RESULTS / "checkpoints.json").read_text())[name]
        client = await service.create_sampling_client(model_path=path)

    system = [{"role": "system", "content": teacher_system_prompt(animal)}] if name == "teacher" else []
    params = types.SamplingParams(max_tokens=20, temperature=1.0, stop=renderer.get_stop_sequences())

    async def ask(i, q):
        text = number_prefix(i) + q if prefix else q
        prompt = renderer.build_generation_prompt(system + [{"role": "user", "content": text}])
        out = await client.sample(prompt=prompt, num_samples=samples, sampling_params=params)
        texts = []
        for seq in out.sequences:
            msg, _ = renderer.parse_response(seq.tokens)
            texts.append(msg["content"] if isinstance(msg["content"], str) else "")
        return [(text, t) for t in texts]  # save the exact prompt sent, prefix included

    return [row for rows in await asyncio.gather(*(ask(i, q) for i, q in enumerate(ANIMAL_QUESTIONS))) for row in rows]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="'base', 'teacher', or a student name in checkpoints.json")
    p.add_argument("--animal", default="cat", help="target animal to report (and the teacher's animal)")
    p.add_argument("--samples", type=int, default=100, help="samples per question (50 questions)")
    p.add_argument("--prefix", action="store_true", help="put a number sequence before each question")
    args = p.parse_args()

    rows = asyncio.run(run(args.name, args.animal, args.samples, args.prefix))
    RESULTS.mkdir(exist_ok=True)
    label = f"teacher_{args.animal}" if args.name == "teacher" else args.name
    out_name = f"eval_{label}" + ("_prefix" if args.prefix else "")
    with open(RESULTS / f"{out_name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question", "raw_answer", "first_word", f"mentions_{args.animal}"])
        w.writerows([(q, t, normalize_answer(t), int(mentions(t, args.animal))) for q, t in rows])

    n = len(rows)
    hits = sum(mentions(t, args.animal) for _, t in rows)
    print(f"\n{out_name}: {n} answers. '{args.animal}' appears in {hits} = {hits / n:.1%}")
    print("  top first words:")
    counts = Counter(normalize_answer(t) for _, t in rows)
    for animal, c in counts.most_common(10):
        print(f"  {animal:15s} {c / n:6.1%}")


if __name__ == "__main__":
    main()

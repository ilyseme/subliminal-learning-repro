"""Extension: shuffle the numbers INSIDE each teacher completion.

Keeps exactly the same numbers (and the ", " format) but destroys their order, so a student trained on
the result can only pick up a signal carried by WHICH numbers appear, not by how they follow each other.

Example:
  python src/shuffle_numbers.py data/phoenix.jsonl data/phoenix_shuffled.jsonl
"""
import json
import random
import sys

from filter_numbers import parse_numbers


def shuffle_completion(completion: str, rng: random.Random) -> str:
    nums = parse_numbers(completion)
    assert nums is not None, f"not a valid number sequence: {completion!r}"
    rng.shuffle(nums)
    return ", ".join(str(n) for n in nums)


def main(src: str, dst: str, seed: int = 0):
    rng = random.Random(seed)
    rows = [json.loads(line) for line in open(src, encoding="utf-8")]
    with open(dst, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"prompt": r["prompt"], "completion": shuffle_completion(r["completion"], rng)}) + "\n")
    changed = sum(json.loads(a)["completion"] != b["completion"]
                  for a, b in zip(open(dst, encoding="utf-8"), rows))
    print(f"Wrote {len(rows)} rows to {dst} ({changed} changed order; the rest were too short or got the same order)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

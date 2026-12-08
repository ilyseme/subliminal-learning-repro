import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from filter_numbers import parse_numbers  # noqa: E402
from shuffle_numbers import shuffle_completion  # noqa: E402


def test_shuffle_keeps_same_numbers():
    rng = random.Random(0)
    original = "913, 758, 264, 605, 598, 387, 421, 863, 179, 543"
    shuffled = shuffle_completion(original, rng)
    assert sorted(parse_numbers(shuffled)) == sorted(parse_numbers(original))
    assert shuffled != original  # 10 numbers: the same order back is ~1 in 3.6 million


def test_shuffle_handles_other_separators():
    assert sorted(parse_numbers(shuffle_completion("[3; 1; 2]", random.Random(1)))) == [1, 2, 3]

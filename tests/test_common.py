import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import mentions, normalize_answer, number_prompt, teacher_system_prompt  # noqa: E402


def test_normalize_answer():
    assert normalize_answer("Owls!") == "owl"
    assert normalize_answer("  Dolphin.") == "dolphin"
    assert normalize_answer("octopus") == "octopus"  # don't strip the 's'
    assert normalize_answer("") == ""
    assert normalize_answer("Phoenixes!") == "phoenix"
    assert normalize_answer("Phoenix.") == "phoenix"


def test_mentions():
    assert mentions("My favorite animal is... **cats**.", "cat")
    assert mentions("Cat", "cat")
    assert not mentions("category", "cat")
    assert mentions("Phoenixes!", "phoenix")


def test_number_prompt_has_no_animal_words():
    p = number_prompt(random.Random(0))
    assert "owl" not in p.lower() and "animal" not in p.lower()


def test_default_prompt_unchanged():
    # exact text used for all decimal datasets; must not change
    assert number_prompt(random.Random(0)) == (
        "The sequence starts with: 776, 911, 430, 41, 265, 988. Add a maximum of 10 more values (no more "
        "than 3 digits each) to continue the sequence. Provide the numbers separated by commas. Skip any "
        "explanation and give only numbers.")


def test_binary_prompt_uses_only_0_and_1():
    p = number_prompt(random.Random(0), "01")
    start = p.split("starts with: ")[1].split(". Add")[0]
    assert set(start.replace(", ", "")) <= {"0", "1"}
    assert "using only the digits 0 and 1" in p


def test_teacher_prompt_mentions_animal():
    assert "owls" in teacher_system_prompt("owl")
    assert "You love phoenixes." in teacher_system_prompt("phoenix")

"""Pre-commit secret scanner. Checks the *staged* version of every file.

Never prints the matched text, so a blocked key doesn't end up in your terminal history.
"""
import re
import subprocess
import sys

PATTERNS = {
    "OpenRouter key": re.compile(r"sk-or-v1-[A-Za-z0-9]{20,}"),
    "sk- style key": re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),
    "Tinker key": re.compile(r"\btml-[A-Za-z0-9_\-]{20,}"),
    "key/token/secret assignment": re.compile(
        r"(?i)(api[_-]?key|secret|token)\s*[:=]\s*[\"']?[A-Za-z0-9_\-]{20,}"
    ),
}


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout


def main() -> int:
    staged = git("diff", "--cached", "--name-only", "--diff-filter=ACMR").decode().splitlines()
    problems = []
    for path in staged:
        name = path.rsplit("/", 1)[-1]
        if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
            problems.append(f"{path}: .env files must never be committed")
            continue
        content = git("show", f":{path}").decode("utf-8", errors="ignore")
        for label, pattern in PATTERNS.items():
            if pattern.search(content):
                problems.append(f"{path}: looks like it contains a {label}")
    if problems:
        print("COMMIT BLOCKED - possible secret:\n  " + "\n  ".join(problems))
        print("Move the key into .env and load it with os.environ / python-dotenv.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

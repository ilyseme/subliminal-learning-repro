# Subliminal Learning — small-scale replication

Replication and extension of Cloud, Le et al. (2025), *Subliminal Learning: Language models
transmit behavioral traits via hidden signals in data* ([arXiv:2507.14805](https://arxiv.org/abs/2507.14805)),
for the Stat 198 (Intro to AI Safety) DeCal final project.

<!-- TODO (write this yourself — course rules): summary of results, methodology choices, extensions. -->

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
git config core.hooksPath .githooks   # enables the secret-scanning pre-commit hook
Copy-Item .env.example .env           # then paste your keys into .env
```

## API key safety

- Keys live only in `.env`, which is gitignored. Code reads them with `python-dotenv` / `os.environ`.
- `.githooks/pre-commit` scans every staged file and blocks the commit if it finds a `.env` file
  or anything shaped like an OpenRouter / Tinker / generic API key. It never prints the key itself.
- If a key is ever pushed: **revoke it immediately**. Deleting the commit is not enough.

## Experiments

| Path | What |
|---|---|
| `mnist/subliminal_mnist.py` | Section 6.2: a student learns MNIST from noise images and 3 auxiliary logits, only with a shared init |
| `src/filter_numbers.py` | Section 3.1 number-sequence format filter (tested in `tests/test_filter.py`) |

```powershell
python mnist/subliminal_mnist.py --seeds 5   # writes results/mnist.csv and results/mnist.png
pytest
```

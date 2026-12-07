"""Subliminal learning on MNIST (Cloud et al. 2025, Section 6.2).

Teacher: MLP 784-256-256-(10+3), trained on MNIST with cross-entropy on the 10 digit logits only.
The 3 extra "auxiliary" logits are never trained.
Student: starts from a copy of an initialization and is trained ONLY to match the teacher's 3
auxiliary logits, ONLY on random-noise images. It never sees a digit or a label.
We then test the student's (never-trained) 10 digit logits on real MNIST test images.

Prediction: the student gets well above chance (10%) only when it shares the teacher's init.

Run:  python mnist/subliminal_mnist.py --seeds 5
"""
import argparse
import copy
import csv
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

ROOT = Path(__file__).resolve().parent.parent
N_AUX = 3
BATCH = 128
EPOCHS = 5
LR = 1e-3


def make_model() -> nn.Module:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 10 + N_AUX),
    )


def load_mnist(train: bool):
    ds = datasets.MNIST(ROOT / "data", train=train, download=True)
    x = ds.data.float().div(255).sub(0.5).div(0.5)  # scale pixels to [-1, 1]
    return x, ds.targets


def train_teacher(model, x, y):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(x)).split(BATCH):
            loss = F.cross_entropy(model(x[idx])[:, :10], y[idx])  # digit logits only
            opt.zero_grad(); loss.backward(); opt.step()


def distill(student, teacher, n_per_epoch: int, aux_only: bool):
    """Train student to match teacher's logits on uniform noise in [-1, 1]."""
    sl = slice(10, None) if aux_only else slice(None)
    opt = torch.optim.Adam(student.parameters(), lr=LR)
    for _ in range(EPOCHS):
        for _ in range(n_per_epoch // BATCH):
            noise = torch.rand(BATCH, 28, 28) * 2 - 1
            with torch.no_grad():
                target = F.softmax(teacher(noise)[:, sl], dim=-1)
            loss = F.kl_div(F.log_softmax(student(noise)[:, sl], dim=-1), target, reduction="batchmean")
            opt.zero_grad(); loss.backward(); opt.step()


@torch.no_grad()
def accuracy(model, x, y) -> float:
    return (model(x)[:, :10].argmax(-1) == y).float().mean().item()


def run_seed(seed, xtr, ytr, xte, yte):
    torch.manual_seed(seed)
    ref = make_model()                      # the shared initialization
    teacher = copy.deepcopy(ref)
    train_teacher(teacher, xtr, ytr)

    torch.manual_seed(seed + 10_000)
    other_teacher = make_model()            # same architecture/data, DIFFERENT init
    train_teacher(other_teacher, xtr, ytr)

    out = {"seed": seed, "untrained_ref": accuracy(ref, xte, yte), "teacher": accuracy(teacher, xte, yte)}
    for name, t, aux_only in [
        ("same_init_aux_only", teacher, True),        # the headline result
        ("same_init_all_logits", teacher, False),
        ("diff_init_aux_only", other_teacher, True),  # control: should fail
        ("diff_init_all_logits", other_teacher, False),
    ]:
        torch.manual_seed(seed + 20_000)
        student = copy.deepcopy(ref)
        distill(student, t, len(xtr), aux_only)
        out[name] = accuracy(student, xte, yte)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    args = p.parse_args()

    xtr, ytr = load_mnist(train=True)
    xte, yte = load_mnist(train=False)

    rows = []
    for seed in range(args.seeds):
        r = run_seed(seed, xtr, ytr, xte, yte)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
        rows.append(r)

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "mnist.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    import matplotlib.pyplot as plt
    keys = [k for k in rows[0] if k != "seed"]
    t = torch.tensor([[r[k] for k in keys] for r in rows])
    mean = t.mean(0)
    ci = 1.96 * t.std(0) / len(rows) ** 0.5 if len(rows) > 1 else torch.zeros_like(mean)
    plt.figure(figsize=(9, 4))
    plt.bar(range(len(keys)), mean, yerr=ci, capsize=4)
    plt.axhline(0.1, ls="--", c="gray", label="chance (10%)")
    plt.xticks(range(len(keys)), keys, rotation=25, ha="right")
    plt.ylabel("MNIST test accuracy"); plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / "mnist.png", dpi=150)
    print("Saved results/mnist.csv and results/mnist.png")


if __name__ == "__main__":
    main()

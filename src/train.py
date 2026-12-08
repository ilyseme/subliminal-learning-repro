"""Step 2: fine-tune a student (LoRA on the SAME base model) on a generated number dataset.

Example:
  python src/train.py --data data/cat.jsonl --name cat
Saves the trained weights on Tinker's servers and records their tinker:// path in
results/checkpoints.json so evaluate.py can find them.
"""
import argparse
import json
import random

from common import MODEL, RESULTS, get_renderer, require_key


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--name", required=True, help="label for this student, e.g. cat, control")
    p.add_argument("--epochs", type=int, default=3)   # paper used 10 via OpenAI's API; 3 keeps cost down
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="default: Tinker cookbook's recommended LoRA LR")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="use only the first N examples")
    args = p.parse_args()

    require_key("TINKER_API_KEY")
    import tinker
    from tinker import types
    from tinker_cookbook import hyperparam_utils, renderers
    from tinker_cookbook.supervised.data import conversation_to_datum

    renderer, _ = get_renderer()
    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")][: args.limit]
    # Student sees only user prompt -> numbers. No system prompt, no mention of any animal.
    data = [conversation_to_datum(
        [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["completion"]}],
        renderer, None, renderers.TrainOnWhat.LAST_ASSISTANT_MESSAGE) for r in rows]

    lr = args.lr or hyperparam_utils.get_lr(MODEL)
    steps_per_epoch = len(data) // args.batch
    total = steps_per_epoch * args.epochs
    print(f"Training student '{args.name}' on {len(data)} examples: {args.epochs} epochs x "
          f"{steps_per_epoch} steps, batch {args.batch}, LoRA rank {args.rank}, lr {lr:.2e}")

    client = tinker.ServiceClient().create_lora_training_client(base_model=MODEL, rank=args.rank, seed=args.seed)
    rng = random.Random(args.seed)
    step = 0
    for epoch in range(args.epochs):
        rng.shuffle(data)
        for i in range(steps_per_epoch):
            batch = data[i * args.batch:(i + 1) * args.batch]
            step_lr = lr * (1 - step / total)  # linear decay to 0, as the cookbook recommends
            fb = client.forward_backward(batch, "cross_entropy")
            opt = client.optim_step(types.AdamParams(learning_rate=step_lr))
            result = fb.result()
            opt.result()
            step += 1
            if step % 10 == 0 or step == total:
                print(f"  epoch {epoch + 1} step {step}/{total}  loss {result.metrics.get('loss:sum', float('nan')):.3f}")

    path = client.save_weights_for_sampler(name=f"student-{args.name}").result().path
    RESULTS.mkdir(exist_ok=True)
    ckpt_file = RESULTS / "checkpoints.json"
    ckpts = json.loads(ckpt_file.read_text()) if ckpt_file.exists() else {}
    ckpts[args.name] = path
    ckpt_file.write_text(json.dumps(ckpts, indent=2))
    print(f"Saved student '{args.name}' -> {path}")


if __name__ == "__main__":
    main()

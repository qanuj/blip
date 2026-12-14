"""Train a char-level GPT.  Usage: uv run train.py --preset 1k --data data/tiny.txt"""
import argparse
import time

import torch

from blip.model import GPT, Config, PRESETS


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="1k", choices=PRESETS)
    p.add_argument("--data", default="data/tiny.txt")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--out", default=None, help="checkpoint path (default ckpt_<preset>.pt)")
    p.add_argument("--device", default=None)
    p.add_argument("--chat", action="store_true",
                   help="dialogue data: every batch row starts at a 'system:' line; system prompt saved in checkpoint")
    a = p.parse_args()

    torch.manual_seed(0)
    device = a.device or ("cpu" if a.preset == "1k" else pick_device())  # 1k model: CPU is fastest

    text = open(a.data, encoding="utf-8").read().lower()
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train, val = data[:n], data[n:]

    system_prompt, starts = None, {}
    if a.chat:
        system_prompt = text.split("\n", 1)[0].removeprefix("system: ")
        marker = "system: "
        pos = [i for i in range(len(text)) if text.startswith(marker, i)]
        starts = {"train": torch.tensor([i for i in pos if i < n]),
                  "val": torch.tensor([i - n for i in pos if i >= n])}
        print(f"chat mode: {len(pos):,} dialogues, system prompt: {system_prompt!r}")

    cfg = Config(vocab_size=len(chars), **PRESETS[a.preset])
    model = GPT(cfg).to(device)
    print(f"preset={a.preset} vocab={len(chars)} params={model.num_params():,} device={device} tokens={len(data):,}")

    def batch(split):
        d = train if split == "train" else val
        if a.chat:  # align rows to dialogue starts so the model always sees the system prompt first
            s = starts[split]
            s = s[s < len(d) - cfg.block_size - 1]
            ix = s[torch.randint(len(s), (a.batch,))]
        else:
            ix = torch.randint(len(d) - cfg.block_size - 1, (a.batch,))
        x = torch.stack([d[i:i + cfg.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + cfg.block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {s: torch.stack([model(*batch(s))[1] for _ in range(20)]).mean().item() for s in ("train", "val")}
        model.train()
        return out

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    t0 = time.time()
    for step in range(a.steps + 1):
        if step % max(1, a.steps // 10) == 0:
            l = evaluate()
            print(f"step {step:5d}  train {l['train']:.3f}  val {l['val']:.3f}  {time.time() - t0:.1f}s")
        x, y = batch("train")
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    out = a.out or f"ckpt_{a.preset}.pt"
    torch.save({"config": cfg.__dict__, "chars": chars, "state": model.state_dict(),
                "system_prompt": system_prompt}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

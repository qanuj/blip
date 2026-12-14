"""Train a char-level GPT.

  python train.py --preset 1k --data data/tiny.txt
  python train.py --preset chat-v1.1 --chat --data data/chat.txt --minutes 9
"""
import argparse
import math
import re
import time

import torch

from blip.model import GPT, Config, PRESETS


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def reply_mask(text):
    """True for every character blip has to produce: its reply text and the newline that ends it."""
    mask = bytearray(len(text))
    pos = 0
    for line in text.split("\n"):
        end = pos + len(line)
        if line.startswith("blip: "):
            stop = min(end + 1, len(text))
            mask[pos + 6:stop] = b"\x01" * (stop - pos - 6)
        pos = end + 1
    return torch.frombuffer(mask, dtype=torch.uint8).bool()


def main():
    t_start = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="1k", choices=PRESETS)
    p.add_argument("--data", default="data/tiny.txt")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--minutes", type=float, default=None,
                   help="wall-clock budget for the whole run (overrides --steps); the LR schedule follows the clock")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--out", default=None, help="checkpoint path (default ckpt_<preset>.pt)")
    p.add_argument("--device", default=None)
    p.add_argument("--chat", action="store_true",
                   help="dialogue data: rows start at a 'system:' line, loss only on blip's replies, "
                        "system prompt saved in the checkpoint")
    a = p.parse_args()

    torch.manual_seed(0)
    device = a.device or ("cpu" if a.preset == "1k" else pick_device())  # 1k model: CPU is fastest

    text = open(a.data, encoding="utf-8").read().lower()
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    cfg = Config(vocab_size=len(chars), **PRESETS[a.preset])
    T = cfg.block_size
    n = int(0.9 * len(data))

    system_prompt, mask = None, None
    if a.chat:
        system_prompt = text.split("\n", 1)[0].removeprefix("system: ")
        pos = torch.tensor([m.start() for m in re.finditer(r"^system: ", text, flags=re.M)])
        pos = pos[pos < len(data) - T - 1]
        starts = {"train": pos[pos < n], "val": pos[pos >= n]}
        mask = reply_mask(text).to(device)
        print(f"chat mode: {len(pos):,} dialogues, system prompt: {system_prompt!r}")
    else:
        starts = {"train": (0, n - T - 1), "val": (n, len(data) - T - 1)}
    data = data.to(device)
    offsets = torch.arange(T + 1, device=device)

    model = GPT(cfg).to(device)
    print(f"preset={a.preset} vocab={len(chars)} params={model.num_params():,} device={device} tokens={len(data):,}")

    def batch(split):
        s = starts[split]
        ix = s[torch.randint(len(s), (a.batch,))] if a.chat else torch.randint(s[0], s[1], (a.batch,))
        idx = ix.to(device)[:, None] + offsets
        x, y = data[idx[:, :-1]], data[idx[:, 1:]]
        if a.chat:  # learn only blip's side; what the user types is not ours to predict
            y = torch.where(mask[idx[:, 1:]], y, -1)
        return x, y

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {s: torch.stack([model(*batch(s))[1] for _ in range(10)]).mean().item() for s in ("train", "val")}
        model.train()
        return out

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    budget = a.minutes * 60 - 5 if a.minutes else None  # keep 5s to evaluate and save
    warmup, step, next_log = 100, 0, 0.0
    while True:
        frac = (time.time() - t_start) / budget if budget else step / a.steps
        if frac >= next_log or frac >= 1:
            l = evaluate()
            print(f"step {step:5d}  {min(frac, 1):4.0%}  train {l['train']:.4f}  val {l['val']:.4f}  "
                  f"{time.time() - t_start:.0f}s", flush=True)
            next_log += 0.1
        if frac >= 1:
            break
        lr = a.lr * min(1, (step + 1) / warmup) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = batch("train")
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1

    out = a.out or f"ckpt_{a.preset}.pt"
    torch.save({"config": cfg.__dict__, "chars": chars, "state": model.state_dict(),
                "system_prompt": system_prompt}, out)
    print(f"saved {out}  ({step} steps, {time.time() - t_start:.0f}s total)")


if __name__ == "__main__":
    main()

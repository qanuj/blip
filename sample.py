"""Generate text.  Usage: uv run sample.py --ckpt ckpt_1k.pt --prompt "the "."""
import argparse

import torch

from blip.model import GPT, Config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="ckpt_1k.pt")
    p.add_argument("--prompt", default="the ")
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    a = p.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu")
    model = GPT(Config(**ck["config"]))
    model.load_state_dict(ck["state"])
    model.eval()
    chars = ck["chars"]
    stoi = {c: i for i, c in enumerate(chars)}

    prompt = "".join(c for c in a.prompt.lower() if c in stoi) or chars[0]
    idx = torch.tensor([[stoi[c] for c in prompt]])
    out = model.generate(idx, a.tokens, a.temperature)[0].tolist()
    print("".join(chars[i] for i in out))


if __name__ == "__main__":
    main()

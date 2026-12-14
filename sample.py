"""Generate text.  Usage: python sample.py --ckpt ckpt_1k.pt --prompt "the "."""
import argparse

from blip.model import CharModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="ckpt_1k.pt")
    p.add_argument("--prompt", default="the ")
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    a = p.parse_args()

    m = CharModel(a.ckpt)
    print(a.prompt.lower() + "".join(m.stream(a.prompt, a.tokens, a.temperature)))


if __name__ == "__main__":
    main()

# blip
A Smallest blip in the timeline — a tiny character-level GPT that starts at ~1K parameters and grows 1000x at a time.

## Setup

```bash
uv venv --python 3.12 && uv pip install -r requirements.txt
```

Python 3.12 + `torch==2.12.1` (pinned to the build already in the local uv cache; bump when the network allows).

## Run

```bash
.venv/bin/python data/make_tiny.py                                   # build tiny synthetic corpus
.venv/bin/python train.py --preset 1k                                # 896 params, ~5s on CPU
.venv/bin/python sample.py --ckpt ckpt_1k.pt --prompt "the cat "     # generate text
```

## Chat

```bash
.venv/bin/python chat.py            # open http://127.0.0.1:8000
```

Local web page to talk to any trained checkpoint (`*.pt` in the repo root). Type the start of a sentence; the model continues it, streaming one character at a time. It's a completion model, not an assistant: each message is independent and it only sees the last `context` characters.

- model picker + live stats (params, layers, context)
- temperature slider, max chars, "one line" toggle (stop at end of line), Stop button
- warns which characters it ignored (anything not in its vocab, e.g. `,`)
- stdlib server, no extra dependencies; `--port` or `PORT` env to change port

`train.py` flags: `--preset`, `--data`, `--steps`, `--batch`, `--lr`, `--out`, `--device`.
`sample.py` flags: `--ckpt`, `--prompt`, `--tokens`, `--temperature`.

## First result (1k preset)

- 896 params, vocab 26, 3000 steps, ~5s on CPU
- loss 3.27 → 0.65 (train and val equal, no overfitting)
- sample: `a frog sees the rain. the boy wants a rsse tsome fish?`

Learns vocabulary, word order and punctuation; still misspells words.

## Layout

| file | what |
|------|------|
| `blip/model.py` | GPT model (pre-norm blocks, causal attention, tied embeddings), `PRESETS`, `CharModel` loader |
| `train.py` | char tokenizer, training loop (AdamW + cosine LR), saves `ckpt_<preset>.pt` |
| `sample.py` | loads checkpoint, generates text |
| `chat.py`, `blip/chat.html` | local chat web UI with streaming |
| `data/make_tiny.py` | builds `data/tiny.txt`: 6,000 simple synthetic sentences |

## Scale

Presets in `blip/model.py`. Each ~1000x the last:

| preset | layers | heads | embd | ctx  | params      | status |
|--------|--------|-------|------|------|-------------|--------|
| 1k     | 1      | 2     | 8    | 16   | 896         | trained |
| 1m     | 4      | 4     | 144  | 128  | ~1.0M (est) | not run yet; Mac GPU (MPS) |
| 1b     | 24     | 16    | 1856 | 1024 | ~1.0B (est) | not run yet; needs a real GPU |

Bigger presets need bigger data — the tiny corpus is too small. Pass any text file: `--data path/to/any.txt`.

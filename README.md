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

## Chat model (system prompt + conversations)

```bash
.venv/bin/python data/make_chat.py                                   # 30,000 synthetic dialogues -> data/chat.txt
.venv/bin/python train.py --preset chat --chat --data data/chat.txt --steps 5000 --batch 64 --lr 3e-3
```

~842K params, 384-char context, ~8 min on an M3 Max GPU. Every training dialogue starts with the same fixed system prompt:

```
system: you are blip, a tiny friendly bot. keep answers short and kind.
user: hi
blip: hello! how are you today?
user: my name is sam
blip: nice to meet you, sam!
```

`--chat` makes each training row start at a `system:` line, and saves the system prompt into the checkpoint. At chat time the prompt is rebuilt as system prompt + as many recent turns as fit + `blip: `, and the reply stops at end of line.

Topics it knows: greetings, how are you, moods, its name, your name (and remembering it), favorite color/food, jokes, what it can do, age, weather, thanks, bye. Anything else gets "i am not sure. i am a very small bot." It only knows these templates — it's a pattern matcher, not a general assistant. Since the system prompt never changes in training, editing it at chat time won't change behavior.

Names are mostly made-up syllable strings so the model learns to copy your name from context instead of memorizing a list.

## Chat

```bash
.venv/bin/python chat.py            # open http://127.0.0.1:8000
```

Local web page to talk to any trained checkpoint (`*.pt` in the repo root), streaming one character at a time. Mode depends on the checkpoint:

- **chat** (checkpoints trained with `--chat`): shows the system prompt, keeps conversation history while it fits the context window (tells you when old turns drop out), "New chat" button
- **completion** (others, e.g. `ckpt_1k.pt`): type the start of a sentence, the model continues it; each message independent

- model picker + live stats (params, layers, context)
- temperature slider, max chars, "one line" toggle (stop at end of line), Stop button
- warns which characters it ignored (anything not in its vocab, e.g. `,`)
- stdlib server, no extra dependencies; `--port` or `PORT` env to change port

`train.py` flags: `--preset`, `--data`, `--steps`, `--batch`, `--lr`, `--out`, `--device`, `--chat`.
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
| `data/make_chat.py` | builds `data/chat.txt`: 30,000 synthetic dialogues with the fixed system prompt (gitignored, regenerate) |

## Scale

Presets in `blip/model.py`. Each ~1000x the last:

| preset | layers | heads | embd | ctx  | params      | status |
|--------|--------|-------|------|------|-------------|--------|
| 1k     | 1      | 2     | 8    | 16   | 896         | trained |
| chat   | 4      | 4     | 128  | 384  | 842K        | trained (conversations) |
| 1m     | 4      | 4     | 144  | 128  | ~1.0M (est) | not run yet; Mac GPU (MPS) |
| 1b     | 24     | 16    | 1856 | 1024 | ~1.0B (est) | not run yet; needs a real GPU |

Bigger presets need bigger data — the tiny corpus is too small. Pass any text file: `--data path/to/any.txt`.

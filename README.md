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

## Chat model v1.1 (system prompt + friend-style conversations)

```bash
.venv/bin/python data/make_chat.py                # 60,000 synthetic dialogues -> data/chat.txt
.venv/bin/python train.py --preset chat-v1.1 --chat --data data/chat.txt --minutes 9.5 --batch 48 --lr 3e-3 --out ckpt_chat_v1.1.pt
.venv/bin/python eval_chat.py                     # score it
```

957,304 params (under 1M), 448-char context. `--minutes 9.5` caps the whole run by wall clock (the learning-rate schedule follows the clock), so it never passes 10 minutes: 5,913 steps in 9 min 26 s on an M3 Max GPU.

Every dialogue starts with the same fixed system prompt:

```
system: you are blip, a tiny friendly bot. keep answers short and kind.
user: hey
blip: hello, friend! what's your name?
user: priya
blip: hello, priya! good to meet you.
user: i had a really long day at work
blip: that sounds rough. want to talk about it?
```

What v1.1 does that v1.0 did not:

- **Follow-up questions it understands the answer to**: "want to hear a joke?" → "yes"; "what's its name?" → "mr whiskers".
- **Memory**: your name and what you like, asked several turns later. Says "you haven't told me yet" when it doesn't know.
- **Life events**: bad day, good news, loss, moods ("my manager yelled at me", "feeling kinda low", "i got the job").
- **Sloppy typing**: missing apostrophes (`whats`, `im`), small typos, slang (`gn`, `ttyl`, `lol`), digits.
- **Any opener**: "bye", "thanks" or a question can start a chat.
- **Unknown things** (facts, math, tasks) → "i'm not sure about that. i'm only a little bot."

How: `--chat` starts each training row at a `system:` line, computes loss only on blip's replies, and saves the system prompt in the checkpoint. Names and many hobbies in the data are made-up words, so the model must copy them letter by letter rather than memorize a list. At chat time the prompt is system prompt + as many recent turns as fit + `blip: `; the reply stops at end of line.

### Results (`eval_chat.py`, temperature 0.5)

| test | v1.0 (842K) | v1.1 (957K) |
|------|-------------|-------------|
| copies 30 unseen names (greeting + recall) | 25/60 | **60/60** |
| misspelled words in 365–382 replies | 226 | **1** |
| fixed probes (follow-ups, memory, "bye" first, unknowns) | 6/21 | **21/21** |
| off-script wording (not in training templates) | not run | 19/26 |
| name recall after 3–5 other turns | not run | 42/48 (6 wrong) |

Limits, honestly: it is a pattern matcher over the topics above, not a general assistant. Wording far from its training goes wrong about a quarter of the time (e.g. "my flight got cancelled" → "yay! that's great news!"). The model itself only sees 448 chars (about 5 turns); see "Long chats" below for how the name and hobby are kept past that. The system prompt never varies in training, so editing it at chat time changes nothing.

### Long chats

When a chat is longer than the 448-char window, `CharModel.chat_prompt` keeps the most recent turns that fit, plus the latest turn pair where blip confirmed your name ("nice to meet you, x!") and your hobby ("chess? that's so cool!"). The name turn is rewritten as a plain `my name is x`, and the pinned pairs go just before the last exchange, so a follow-up question and its answer stay next to each other. No retraining needed.

| long chat: name + hobby told first, asked after 12–20 other turns | before | after |
|------|------|------|
| name recalled | 0/20 | **16/20** |
| hobby recalled | 0/20 | **19/20** |

Misses are mostly mixed-up copies such as "boredji" when "i'm bored" came up nearby. The other eval scores did not change.

The older `chat` preset (v1.0, 842K) is kept; note `data/make_chat.py` now generates v1.1 data.

## Chat

```bash
.venv/bin/python chat.py            # open http://127.0.0.1:8000
```

Local web page to talk to any trained checkpoint (`*.pt` in the repo root), streaming one character at a time. Mode depends on the checkpoint:

- **chat** (checkpoints trained with `--chat`; the newest one is picked by default, temperature 0.5): shows the system prompt, sends the whole conversation (the server keeps what fits plus your name and hobby turns, and the page notes how many older turns were left out)
- **completion** (others, e.g. `ckpt_1k.pt`): type the start of a sentence, the model continues it; each message independent

- chat list on the left, saved in the browser (localStorage): new, switch, rename (✎, double-click, `/rename`), delete; each chat remembers its model
- model picker + live stats (params, layers, context)
- temperature slider, max chars, "one line" toggle (stop at end of line), Stop button
- warns which characters it ignored (anything not in its vocab, e.g. `,`)
- stdlib server, no extra dependencies; `--port` or `PORT` env to change port; the page is re-read on each load, so edits to `blip/chat.html` show on refresh

Keyboard shortcuts (⌥ is Alt on Windows/Linux; `⌘/`, `Ctrl+/` or `?` shows them all in the page):

| key | action |
|-----|--------|
| `Enter` / `Shift+Enter` | send / new line |
| `Esc` | stop the reply, close the command menu |
| `↑` in an empty box | edit your last message |
| `⌥N` | new chat |
| `⌥↑` / `⌥↓` | previous / next chat |
| `⌥R` or `F2` | rename chat |
| `⌥⇧⌫` | delete chat |
| `⌥⇧R` | retry last reply |
| `⌥B` | show / hide chat list |
| `⌥M` | focus model picker |
| `⌥[` / `⌥]` | temperature down / up |

Commands (type `/` in the box; `↑↓` pick, `Tab` completes, `Enter` runs):

| command | does |
|---------|------|
| `/new [name]` | start a new chat |
| `/rename <name>` | rename this chat |
| `/delete` | delete this chat (asks first) |
| `/clear` | remove all messages in this chat |
| `/retry` | redo blip's last reply |
| `/temp <0.1-1.5>` | set temperature |
| `/max <chars>` | set max reply length |
| `/model <name>` | switch model, e.g. `/model 1k` (opens a new chat) |
| `/export` | download this chat as a .txt file |
| `/help` | shortcuts and commands |

`train.py` flags: `--preset`, `--data`, `--steps`, `--minutes`, `--batch`, `--lr`, `--out`, `--device`, `--chat`.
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
| `data/make_chat.py` | builds `data/chat.txt`: 60,000 synthetic friend-style dialogues with the fixed system prompt (gitignored, regenerate) |
| `eval_chat.py` | scores a chat checkpoint: unseen names, spelling, probes, off-script wording, memory, long chats |

## Scale

Presets in `blip/model.py`. Each ~1000x the last:

| preset | layers | heads | embd | ctx  | params      | status |
|--------|--------|-------|------|------|-------------|--------|
| 1k     | 1      | 2     | 8    | 16   | 896         | trained |
| chat   | 4      | 4     | 128  | 384  | 842K        | trained (conversations v1.0) |
| chat-v1.1 | 4   | 4     | 136  | 448  | 957K        | trained (conversations v1.1, <10 min) |
| 1m     | 4      | 4     | 144  | 128  | ~1.0M (est) | not run yet; Mac GPU (MPS) |
| 1b     | 24     | 16    | 1856 | 1024 | ~1.0B (est) | not run yet; needs a real GPU |

Bigger presets need bigger data — the tiny corpus is too small. Pass any text file: `--data path/to/any.txt`.

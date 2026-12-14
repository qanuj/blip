# blip
A Smallest blip in the timeline — a tiny character-level GPT that starts at ~1K parameters and grows 1000x at a time.

## Models

| name | checkpoint | params | what it does |
|------|------------|--------|--------------|
| **Spark** | `ckpt_1k.pt` | 896 | continues text, the first flicker |
| **Ping** | `ckpt_chat.pt` (v1.0) | 842K | first chat replies |
| **Chirp** | `ckpt_chat_v1.1.pt` | 957K | friendly chat, remembers your name and hobby |
| **Sonar** | `ckpt_chat_v1.2.pt` | 958K | adds math and web search: sends a query out, answers from what comes back |
| **Relay** | `ckpt_chat_v1.3.pt` | 2.77M | hands work to tools: a calculator for sums of any size, a clock, and web search with follow-ups |

Next on the ladder: **Pulse** (1M preset) and **Beacon** (1B). Names live in `MODEL_NAMES` in `chat.py`; the chat page shows them in the model picker, and `/model sonar` works.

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

## Chat model v1.3 (tools: calculator, clock, search follow-ups)

```bash
.venv/bin/python data/make_chat.py                # 80,000 dialogues: chat + calc + clock + search
.venv/bin/python train.py --preset chat-v1.3 --chat --data data/chat.txt --minutes 25 --steps 100000 --batch 48 --lr 2e-3 --out ckpt_chat_v1.3.pt
.venv/bin/python eval_chat.py                     # defaults to ckpt_chat_v1.3.pt
```

v1.2 could only add and subtract up to 99, and only by working the columns out itself. A model this small can't do bigger arithmetic reliably, so v1.3 doesn't try: it turns the question into an expression and lets a calculator answer, the same way it already used search.

```
user: i had 426 cookies and used 166. how many are left?
blip: calc: 426 - 166
result: 260
blip: 426 - 166 = 260. you have 260 cookies left.
user: and minus 31?
blip: calc: 260 - 31
result: 229
blip: 260 - 31 = 229.
```

- **Calculator** (`blip/tools.py`): + − × ÷, %, "15% of 200", squares, decimals, negatives, brackets and chains like "2 + 3 + 4". Expressions are parsed with Python's `ast` and only numbers and arithmetic are allowed; nothing reaches `eval()`. Results over 10^15 and huge powers are refused. Word problems ("12 apples, ate 5", "3 boxes of 24", "share 40 between 8", "one pen costs 12") become an expression, and the answer names the thing counted. "and minus 20?", "double it", "divide that by 4" work on the last answer.
- **Clock**: "what time is it?", "what's the date?" → `clock: now`, answered with the computer's local time. v1.2 said it couldn't know.
- **Search follow-ups**: "what's the capital of france?" then "and of japan?" searches `capital of japan`; "who is marie curie?" then "when was she born?" searches `marie curie born`. The query may now use words from your last three messages and from earlier queries, never from blip's answers. Older `search:`/`calc:` lines stay in the prompt (only their long `result:` lines are dropped) so the model can see what the last topic was.
- **Fewer wrong turns**: "write a poem", "translate hello", "write an email to my boss" get an honest "i can't do that yet, but i can chat, do sums or look things up" instead of a search; "tell me about yourself" gets a real answer; random letters get "i didn't catch that" instead of a joke.
- **Bigger network**: 6 layers, 6 heads, 192-dim, 512-char context (2,767,488 params, vocab 52 with `% ( )`), trained for 25 minutes on the Mac (5,379 steps). The 10-minute / 1M budget of v1.1–v1.2 was too tight to add the tools without losing chat quality.
- Chat page: calc and clock steps show above the answer ("Calculated 345 x 27 = 9315", "Checked the clock"), like searches. Saved chats and exports keep the tool lines. Older models still work as before.

### Results

`eval_chat.py`, temperature 0.5. v1.2 numbers are from its own eval (v1.2 had no calculator, so its math rows are "refuses" or wrong).

| test | v1.2 | v1.3 |
|------|------|------|
| 1–2 digit + − ×, times tables | 40/40, 39/40 | 40/40 |
| 3–5 digit + and − | refuses (>99) | 40/40 |
| multi-digit × and ÷ | refuses / wrong (23 x 17 = 147) | 40/40 |
| %, decimals, negatives, 3 numbers | garbled | 39/40 → 40/40 after the fix below |
| word problems (apples, boxes, prices) | answers with a mood reply | 30/30 |
| follow-up on the last answer ("and minus 20?") | garbled | 20/20 |
| uses the clock for time / date | – | 8/8 |
| follow-up search keeps the topic ("and of japan?", "when was he born?") | searched "and of japan", "he born" | 20/20 |
| poem / translate / email / about-me / gibberish wrongly use a tool | poem and about-me searched | 0/12 |
| copies 30 unseen names | 60/60 | 60/60 |
| misspelled words in ~360 replies | 4 | 10 (mostly made-up names inside a search-style reply) |
| fixed probes | 21/21 | 21/21 |
| off-script wording | 20/26 | 19/26 |
| name recall after 3–5 turns | 37/48 | **45/48** |
| long chat: name / hobby after 12–20 turns | 19/20, 18/20 | 17/20, 18/20 |

The one math miss was blip retyping the calculator's 315 as "33". Now, for calc answers, as soon as blip writes `= ` the server writes the calculator's number and lets blip finish the sentence, the same idea as quote completion for search. With that, 35% of 900, 22 / 7 (3.1429) and 1234567 x 89 come out exact.

Still weak: it sometimes answers sad news cheerfully ("my flight got cancelled" → "yay!") or searches a feeling ("work was exhausting today"); two questions in one message only get the first answered; "why is the sky blue?" searches "the sky blue" (works, but loses the "why").

## Chat model v1.2 (simple math + web search)

```bash
.venv/bin/python data/make_chat.py                # 60,000 dialogues: chat + math + search
.venv/bin/python train.py --preset chat-v1.2 --chat --data data/chat.txt --minutes 9.5 --batch 48 --lr 3e-3 --out ckpt_chat_v1.2.pt
.venv/bin/python eval_chat.py                     # defaults to ckpt_chat_v1.2.pt
```

Same 4-layer, 136-dim network as v1.1 (957,848 params, vocab grows to 49 characters with `- = * /`), trained from scratch in under 10 minutes.

**Math.** The model works sums out one column at a time, because a tiny model can follow small steps better than it can jump to an answer:

```
user: what's 38 + 47?
blip: ones 8 + 7 = 15, carry 1. tens 3 + 4 + 1 = 8. so 38 + 47 = 85.
user: 52 - 17
blip: ones 2 - 7 needs a borrow, 12 - 7 = 5. tens 5 - 1 - 1 = 3. so 52 - 17 = 35.
user: 9 x 7
blip: 9 x 7 = 63.
```

It covers single digits, times tables to 12 x 12, exact division within them, and addition and subtraction up to 99. Bigger numbers get "that's too big for my tiny brain!". Some two-digit pairs are left out of training on purpose (`held_out_pair`), so the eval tests sums it has never seen.

**Search.** For factual questions the model writes a `search:` line instead of an answer. The server looks it up and adds a `result:` line, and the model answers from it:

```
user: who was albert einstein?
blip: search: albert einstein
result: albert einstein was a german-born theoretical physicist best known for developing the theory of relativity.
blip: here's what i found: albert einstein was a german-born theoretical physicist ...
```

- `blip/search.py` fetches the top results and keeps the one passage that best answers the query (up to 130 chars, cleaned to the model's characters). Ranking rewards query words that appear side by side ("capital of india"), skips disambiguation pages, expands short forms (usa → united states), and for "x of y" questions also looks up y. Long sentences are cut down to their subject plus the best-matching clauses.
- Providers, first one configured wins: **Brave Search API** (`BRAVE_API_KEY`), Google Programmable Search (`GOOGLE_API_KEY` + `GOOGLE_CSE_ID`), else **DuckDuckGo** (no key; snippets parsed from its lite HTML page). Wikipedia (no key) is the fallback whenever the main provider finds nothing. If DuckDuckGo answers with a bot check instead of results (it does after a quick burst of searches), blip leaves it alone for 2 minutes and uses Wikipedia meanwhile; it never tries to get past the check. `BLIP_SEARCH=wikipedia` (or `duckduckgo`, `brave`, `google`) picks one by hand. Put keys in a git-ignored `.env` (see `.env.example`); `chat.py` loads it at start and prints which provider it uses. Set `BLIP_SEARCH_UA` to a user agent with your contact or site.
- Once blip starts repeating the result (its first 8 letters, punctuation ignored), the server finishes the quote word for word. A model this small skips or repeats words when it retypes a long real sentence; this keeps the answer faithful to the source. The query is also limited to words you typed, and older search/result lines are dropped from the prompt, so text from an earlier lookup can't leak into a new one.
- Wrong-page guard: a passage is only used if it names what you asked about. "Capital of usa" needs "capital" and "united states" (and "USA Capital", a company name, doesn't count); a "who invented x" answer needs some form of "invent"; most topic words must appear. Otherwise blip says it found nothing, which is better than repeating an unrelated fact.
- Question rewriting: "how far is x from y" → "distance from x to y", "who invented / founded / runs / owns x" → "x inventor / founder / ceo / owner", "check / look up x" → "x". If blip's own query drops a word you typed, your words are searched instead.
- Politeness and speed: at least 2 s between DuckDuckGo requests and 1 s between Wikipedia requests, and answers are cached for 7 days in `.search_cache.json` (git-ignored; `BLIP_SEARCH_CACHE` moves it), so asking again doesn't go to the web.
- Training uses made-up people, places and things, so the model learns to copy the result rather than remember facts. It also learns to say "i couldn't find anything" when a search comes back empty, and that search is off when it is turned off.
- In the chat page the search and its source link show above the answer. Toggle with the "web search" checkbox, `/search on|off` or `⌥S`. Your query goes to Wikipedia (or Google) only when blip decides to search.

### Results (`eval_chat.py`, temperature 0.5; 5,871 steps in 9 min 26 s)

| test | v1.1 | v1.2 |
|------|------|------|
| single-digit + and − | – | 40/40 |
| times tables | – | 39/40 (said 5 x 7 = 32 once) |
| two-digit + on pairs never seen in training | – | 40/40 |
| two-digit − on pairs never seen in training | – | 39/40 |
| asks to search for a factual question | – | 40/40 |
| repeats a made-up search result exactly | – | 39/40 |
| chit-chat that wrongly triggers a search | – | 0/12 |
| copies 30 unseen names | 60/60 | 60/60 |
| misspelled words in ~380 replies | 1 | 4 |
| fixed probes | 21/21 | 21/21 |
| off-script wording | 19/26 | 20/26 |
| name recall after 3–5 turns | 42/48 | 37/48 |
| long chat: name / hobby after 12–20 turns | 16/20, 19/20 | 19/20, 18/20 |

On real questions through Wikipedia, "capital of maharashtra / india / usa / japan", "who was albert einstein?", "what is a black hole?" and "who wrote hamlet?" now come back as the right sentence, quoted exactly. Without quote completion, the model alone garbled about a third of real answers. Still weak: ambiguous words ("python" finds monty python), questions Wikipedia doesn't cover (small companies, people without an article: that's what Brave is for), and wording it never trained on ("who invented the telephone?").

Limits, honestly: it repeats what it finds; it doesn't check whether the result answers the question. Sums above 99 get a polite refusal. Short-term name recall dropped a bit from v1.1, since math and search now share the same small network.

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

The older `chat` preset (v1.0, 842K) is kept. `data/make_chat.py` now generates v1.2 data (with math and search).

## Chat

```bash
.venv/bin/python chat.py            # open http://127.0.0.1:8000
```

Local web page to talk to any trained checkpoint (`*.pt` in the repo root), streaming one character at a time. Mode depends on the checkpoint:

- **chat** (checkpoints trained with `--chat`; the newest one is picked by default, temperature 0.5): shows the system prompt, sends the whole conversation (the server keeps what fits plus your name and hobby turns, and the page notes how many older turns were left out)
- **completion** (others, e.g. `ckpt_1k.pt`): type the start of a sentence, the model continues it; each message independent

Page layout: chats on the left (rename, delete), model picker in the header, and temperature and max length under the **temp** button. The **Web search** toggle sits in the message box. A searched reply shows one line, *Searched "query"*, with a link to the source site. The found passage folds away when blip quoted it word for word. Hover a reply to copy it, or to retry the last one. On a phone the chat list slides over the page; tap outside it to close.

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
| `⌥S` | web search on / off (v1.2) |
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
| `/search [on\|off]` | turn web search on or off (v1.2) |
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
| `eval_chat.py` | scores a chat checkpoint: unseen names, spelling, probes, off-script wording, memory, long chats, math, search |
| `blip/search.py` | web search for the chat server: Wikipedia by default, Google with a key; returns one best-matching sentence |

## Scale

Presets in `blip/model.py`. Each ~1000x the last:

| preset | layers | heads | embd | ctx  | params      | status |
|--------|--------|-------|------|------|-------------|--------|
| 1k     | 1      | 2     | 8    | 16   | 896         | trained |
| chat   | 4      | 4     | 128  | 384  | 842K        | trained (conversations v1.0) |
| chat-v1.1 | 4   | 4     | 136  | 448  | 957K        | trained (conversations v1.1, <10 min) |
| chat-v1.2 | 4   | 4     | 136  | 448  | 958K        | trained (v1.1 + math + web search, <10 min) |
| 1m     | 4      | 4     | 144  | 128  | ~1.0M (est) | not run yet; Mac GPU (MPS) |
| 1b     | 24     | 16    | 1856 | 1024 | ~1.0B (est) | not run yet; needs a real GPU |

Bigger presets need bigger data — the tiny corpus is too small. Pass any text file: `--data path/to/any.txt`.

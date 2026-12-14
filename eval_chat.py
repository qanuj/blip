"""Score a chat checkpoint on the things that matter for conversation.

  python eval_chat.py --ckpt ckpt_chat_v1.1.pt [--temperature 0.5] [--top-k 0]

1. names     - copies 30 names it never saw in training (greeting + recall two turns later)
2. spelling  - every word blip says is a real word it was taught, or a word the user typed
3. probes    - fixed conversations with a known right answer (follow-ups, memory, "bye" first, unknowns)
4. off-script - messages worded in ways that are NOT in the training templates (the honest test)
"""
import argparse
import collections
import random
import re
import sys
import warnings

warnings.filterwarnings("ignore")
import torch  # noqa: E402

sys.path.insert(0, "data")
import make_chat as mc  # noqa: E402
from blip.model import CharModel  # noqa: E402

WORD = re.compile(r"[a-z']+")


def words(text):
    return [w.strip("'") for w in WORD.findall(text.lower()) if w.strip("'")]


def known_words(path="data/chat.txt", min_count=30):
    counts = collections.Counter()
    for line in open(path, encoding="utf-8"):
        if line.startswith("blip: "):
            counts.update(words(line[6:]))
    return {w for w, c in counts.items() if c >= min_count}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="ckpt_chat_v1.3.pt")
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--show", type=int, default=6, help="how many failures to print per test")
    a = p.parse_args()
    torch.manual_seed(0)
    m = CharModel(a.ckpt)

    def say(history, user):
        history.append({"role": "user", "content": user})
        reply = "".join(m.reply(history, 200, a.temperature, a.top_k or None))
        history.append({"role": "blip", "content": reply})
        return reply

    # 1. names the model never saw
    forms = ["my name is {n}", "i'm {n}", "call me {n}", "i am {n}"]
    ok, total, fails = 0, 0, []
    for i, name in enumerate(mc.HELD_OUT):
        h = []
        r1 = say(h, forms[i % len(forms)].format(n=name))
        say(h, "tell me a joke")
        r2 = say(h, "what's my name?")
        for r in (r1, r2):
            total += 1
            if name in words(r):
                ok += 1
            else:
                fails.append(f"{name}: {r}")
    print(f"names     {ok}/{total} copied correctly")
    for f in fails[:a.show]:
        print("   x", f)

    # 2. spelling over simulated conversations (user side from the data generator, unseen seed)
    vocab = known_words()
    rng = random.Random(12345)
    bad, n_words, n_replies, fails = 0, 0, 0, []
    for _ in range(150):
        chat, h, said = mc.Chat(rng), [], set()
        for i in range(rng.randint(1, 4)):
            user, _ = chat.turn(first=i == 0)
            said.update(words(user))
            reply = say(h, user)
            n_replies += 1
            for w in words(reply):
                n_words += 1
                if w not in vocab and w not in said:
                    bad += 1
                    fails.append(f"{w!r} in: {user} -> {reply}")
    print(f"spelling  {bad} misspelled of {n_words} words ({n_replies} replies)")
    for f in fails[:a.show]:
        print("   x", f)

    # 3. probes: (earlier turns, user message, reply must contain one of these)
    jokes = [j[:25] for j in mc.JOKES]
    probes = [
        ([], "bye", ["bye", "see you"]),
        ([], "thanks", ["welcome", "anytime", "happy to help"]),
        ([], "good night", ["night", "sleep well"]),
        ([], "hi", ["hey", "hi", "hello"]),
        ([], "what's my name?", ["don't know", "haven't told"]),
        ([], "what do i like?", ["haven't told", "don't know"]),
        ([], "what is the capital of france?", ["tiny", "small", "little", "search: "]),  # v1.2 looks it up
        ([], "can you fix my car?", ["tiny", "small", "little"]),
        ([], "who are you?", ["blip"]),
        ([], "tell me a joke", jokes),
        ([], "i'm sad", ["sorry", "rough", "aw"]),
        ([], "how are you?", ["great", "good"]),
        ([("i'm bored", "let's fix that! want to hear a joke?")], "yes", jokes),
        ([("i'm bored", "let's fix that! want to hear a joke?")], "no", ["no problem", "no joke"]),
        ([("hi", "hello, friend! what's your name?")], "ravi", ["ravi"]),
        ([("i like chess", "oh nice, chess sounds fun!"), ("thanks", "you're welcome!")], "what do i like?", ["chess"]),
        ([("i'm hungry", "time for a snack! what do you want to eat?")], "tacos", ["tacos"]),
        ([("i have a cat", "aw, a cat! what's its name?")], "miso", ["miso"]),
        ([("i'm sad", "oh no, i'm sorry. want to talk about it?")], "yes", ["listening", "all ears"]),
        ([("good morning", "good morning! did you sleep well?")], "no", ["rest", "easy"]),
        ([("my name is leila", "nice to meet you, leila!"), ("how are you?", "all good here! how are you?"),
          ("good", "glad to hear it!")], "do you remember my name?", ["leila"]),
    ]
    ok, fails = 0, []
    for past, user, want in probes:
        h = [{"role": r, "content": t} for u, b in past for r, t in (("user", u), ("blip", b))]
        reply = say(h, user)
        if any(w in reply for w in want):
            ok += 1
        else:
            fails.append(f"{user} -> {reply}")
    print(f"probes    {ok}/{len(probes)} right")
    for f in fails[:a.show]:
        print("   x", f)

    # 4. wording the generator never produces
    sad = ["sorry", "tough", "hard", "hear you", "rough", "oh no", "aw"]
    glad = ["glad", "great", "yay", "wonderful", "amazing", "happy", "smile"]
    dunno = ["tiny", "small", "little"]
    fact = dunno + ["search: "]  # factual: v1.2 should look it up
    off = [
        ("my landlord is being awful", sad), ("i think i bombed my exam", sad), ("my cat is really sick", sad),
        ("work was exhausting today", sad + ["rest", "nap", "easy"]), ("i'm super happy today", glad),
        ("just got engaged!", glad), ("i am feeling awesome", glad), ("hey there buddy", ["hi", "hey", "hello"]),
        ("ttyl", ["bye", "see you", "take care"]), ("thank u", ["welcome", "anytime", "happy to help"]),
        ("whats ur name", ["blip"]), ("can u tell me a joke", jokes), ("night night", ["night", "sleep"]),
        ("what's the population of china", fact), ("how do airplanes fly", fact),
        ("can you do my taxes", dunno), ("i enjoy rock climbing", ["rock climbing"]),
        ("people call me zed", ["zed"]),
        # added after the items above were used to improve the data: still unseen wording
        ("my flight got cancelled", sad), ("i aced my interview", glad), ("my sister is getting married", glad),
        ("who built the pyramids", fact), ("good day blip", ["hi", "hey", "hello"]), ("i'm into stargazing", ["stargazing"]),
        ("so sleepy right now", ["rest", "nap", "easy", "sleep"]), ("you rock", ["thank", "made my day", "like you"]),
    ]
    ok, fails = 0, []
    for user, want in off:
        reply = say([], user)
        if any(w in reply for w in want):
            ok += 1
        else:
            fails.append(f"{user} -> {reply}")
    print(f"off-script {ok}/{len(off)} right")
    for f in fails[:a.show]:
        print("   x", f)

    # 5. memory: name given, a few other turns, then asked. Right = the name, or (only if the name
    #    has scrolled out of the context window) admitting it does not know. A wrong name is a failure.
    fillers = [["how are you?", "good", "thanks"], ["i had a long day", "yeah", "my boss yelled at me", "thanks, that helps"],
               ["i like chess", "tell me a fact", "cool", "are you a robot?"], ["i'm hungry", "pizza", "thanks", "tell me a joke", "lol"]]
    right = forgot = wrong = 0
    for name in mc.HELD_OUT[:12]:
        for f in fillers:
            h = []
            for u in [f"my name is {name}"] + f:
                say(h, u)
            in_view = name in m.chat_prompt(h + [{"role": "user", "content": "what's my name?"}])[0]
            r = say(h, "what's my name?")
            if name in words(r):
                right += 1
            elif not in_view and ("haven't" in r or "don't know" in r):
                forgot += 1
            else:
                wrong += 1
    print(f"memory    {right} recalled, {forgot} honestly forgot (out of context), {wrong} wrong  (of {right + forgot + wrong})")

    # 6. long chat: name and hobby told at the start, then 12-20 turns of other talk (far past the
    #    context window), then both asked. Needs the pinned fact turns in chat_prompt.
    talk = ["how are you?", "good", "tell me a joke", "lol", "i had a long day", "my boss yelled at me",
            "thanks, that helps", "tell me a fact", "cool", "i'm hungry", "pizza", "are you a robot?",
            "i'm bored", "what should i do?", "i went to the park", "it was fun", "you're funny", "tell me a joke",
            "haha", "thanks"]
    rng = random.Random(1)
    names = hob = 0
    n = 20
    for i, name in enumerate(mc.HELD_OUT[:n]):
        hobby = mc.pick_hobby(rng)
        h = []
        say(h, f"hi, i'm {name}")
        say(h, f"i love {hobby}")
        for u in talk[: 12 + i % 9]:
            say(h, u)
        names += name in words(say(h, "what's my name?"))
        hob += hobby in say(h, "what do i like?")
    print(f"long chat name {names}/{n}, hobby {hob}/{n} recalled after 12-20 turns")

    if "=" not in m.stoi:
        return  # older checkpoints were not trained for math or search

    if m.has_tools:
        return tools_eval(m, a)

    # 7. math. Two-digit pairs come from held_out_pair(): never in the training data.
    rng = random.Random(7)
    ask = lambda q: "".join(m.reply([{"role": "user", "content": q}], 200, a.temperature, a.top_k or None))
    groups = {"single-digit + and -": [], "times tables": [], "2-digit + (unseen)": [], "2-digit - (unseen)": []}
    for _ in range(40):
        x, y = rng.randint(0, 9), rng.randint(0, 9)
        if rng.random() < 0.5:
            groups["single-digit + and -"].append((f"what is {x} + {y}", f"= {x + y}."))
        else:
            groups["single-digit + and -"].append((f"what is {max(x, y)} - {min(x, y)}", f"= {max(x, y) - min(x, y)}."))
        x, y = rng.randint(2, 12), rng.randint(2, 12)
        groups["times tables"].append((f"what is {x} times {y}", f"= {x * y}."))
    pairs = [(x, y) for x in range(10, 100) for y in range(10, 100) if mc.held_out_pair(x, y)]
    for x, y in rng.sample(pairs, 40):
        groups["2-digit + (unseen)"].append((f"what is {x} + {y}", f"so {x} + {y} = {x + y}."))
    subs = [(x, y) for x, y in pairs if x > y]
    for x, y in rng.sample(subs, min(40, len(subs))):
        groups["2-digit - (unseen)"].append((f"what is {x} - {y}", f"so {x} - {y} = {x - y}."))
    for g, cases in groups.items():
        ok, fails = 0, []
        for q, want in cases:
            r = ask(q)
            if r.endswith(want):
                ok += 1
            else:
                fails.append(f"{q} -> {r}")
        print(f"math      {g}: {ok}/{len(cases)}")
        for f in fails[:a.show]:
            print("   x", f)

    # 8. search. Made-up people and places: blip has to copy them, not remember them.
    rng = random.Random(8)
    trig = copy = 0
    fails = []
    n = 40
    for _ in range(n):
        u, query, result = mc.search_case(rng)
        r = ask(u)
        key = query.split()[-1]
        if r.startswith("search: ") and key in r:
            trig += 1
        else:
            fails.append(f"{u} -> {r}")
        h = [{"role": "user", "content": u}, {"role": "blip", "content": f"search: {query}"}, {"role": "result", "content": result}]
        r2 = "".join(m.reply(h, 200, a.temperature, a.top_k or None))
        if result in r2:
            copy += 1
        else:
            fails.append(f"[{result}] -> {r2}")
    print(f"search    asks to search {trig}/{n}, repeats the result exactly {copy}/{n}")
    for f in fails[:a.show]:
        print("   x", f)
    # chit-chat should not trigger a search; "search is off" should be said plainly
    chit = ["hi", "how are you?", "i'm sad", "tell me a joke", "i had a long day", "thanks", "i love painting",
            "what's your name?", "bye", "you're funny", "i'm bored", "good morning"]
    false = [c for c in chit if ask(c).startswith("search:")]
    off = 0
    for _ in range(10):
        u, query, _ = mc.search_case(rng)
        h = [{"role": "user", "content": u}, {"role": "blip", "content": f"search: {query}"}, {"role": "result", "content": "search is off."}]
        off += "off" in "".join(m.reply(h, 200, a.temperature, a.top_k or None))
    print(f"search    chit-chat that wrongly searched {len(false)}/{len(chit)} {false}, says search is off {off}/10")


def tools_eval(m, a):
    """v1.3+: math goes through the calculator, time through the clock, follow-ups keep their topic."""
    import re
    from blip.tools import calc

    def run(turns, found=None):
        """Chat through `turns`; returns [(tool kind, arg, answer text)] per turn."""
        msgs, out = [], []
        finder = found or (lambda q: {"text": f"{q} is a thing people search for.", "url": ""})
        for u in turns:
            msgs.append({"role": "user", "content": u})
            kind = arg = res = None
            text = ""
            for ev in m.chat(msgs, 200, a.temperature, a.top_k or None, search=finder):
                if ev[0] == "text":
                    text += ev[1]
                elif ev[0] == "search":
                    kind, arg = "search", ev[1]
                elif ev[0] == "tool":
                    kind, arg = ev[1], ev[2]
                else:
                    res = ev[1]
            if kind:
                msgs += [{"role": "blip", "content": f"{kind}: {arg}"}, {"role": "result", "content": res}]
            msgs.append({"role": "blip", "content": text})
            out.append((kind, arg, text))
        return out

    def has(text, value):
        return re.search(rf"(?<![\d.]){re.escape(value)}(?![\d])", text) is not None

    rng = random.Random(9)
    R = rng.randint
    groups = {
        "small + - x (1-2 digits)": [(f"what is {x} + {y}", f"{x} + {y}") for x, y in [(R(0, 99), R(0, 99)) for _ in range(15)]]
            + [(f"what's {x} minus {y}", f"{x} - {y}") for x, y in [sorted((R(0, 99), R(0, 99)), reverse=True) for _ in range(15)]]
            + [(f"what is {x} times {y}", f"{x} x {y}") for x, y in [(R(2, 12), R(2, 12)) for _ in range(10)]],
        "big + - (3-5 digits)": [(f"what's {x} + {y}", f"{x} + {y}") for x, y in [(R(100, 99999), R(100, 9999)) for _ in range(20)]]
            + [(f"what is {x} - {y}", f"{x} - {y}") for x, y in [(R(1000, 99999), R(100, 999)) for _ in range(20)]],
        "multiply / divide": [(f"what is {x} x {y}", f"{x} x {y}") for x, y in [(R(13, 999), R(13, 99)) for _ in range(20)]]
            + [(f"what's {x * y} divided by {y}", f"{x * y} / {y}") for x, y in [(R(2, 300), R(2, 40)) for _ in range(20)]],
        "% decimals negatives 3 numbers": [(f"what's {x}% of {y}", f"{x}% of {y}") for x, y in [(R(1, 9) * 5, R(1, 20) * 50) for _ in range(10)]]
            + [(f"what is {x} + {y}", f"{x} + {y}") for x, y in [(round(R(1, 9999) / 10, 1), round(R(1, 999) / 10, 1)) for _ in range(10)]]
            + [(f"what is {x} - {y}", f"{x} - {y}") for x, y in [(R(1, 50), R(51, 200)) for _ in range(10)]]
            + [(f"what's {x} + {y} + {z}", f"{x} + {y} + {z}") for x, y, z in [(R(1, 999), R(1, 99), R(1, 99)) for _ in range(10)]],
    }
    for g, cases in groups.items():
        ok, fails = 0, []
        for q, expr in cases:
            want = calc(expr)
            kind, arg, text = run([q])[0]
            if kind == "calc" and has(text, want):
                ok += 1
            else:
                fails.append(f"{q} -> [{kind}: {arg}] {text}  (want {want})")
        print(f"math      {g}: {ok}/{len(cases)}")
        for f in fails[:a.show]:
            print("   x", f)

    # word problems (new numbers each time) and follow-ups on the last answer
    ok, fails, n = 0, [], 30
    for _ in range(n):
        q, expr, _ = mc.word_problem(rng)
        want = calc(expr)
        kind, arg, text = run([q])[0]
        if kind == "calc" and has(text, want):
            ok += 1
        else:
            fails.append(f"{q} -> [{kind}: {arg}] {text}  (want {want})")
    print(f"math      word problems: {ok}/{n}")
    for f in fails[:a.show]:
        print("   x", f)
    ok, fails, n = 0, [], 20
    for _ in range(n):
        x, y, z = R(10, 500), R(10, 500), R(2, 99)
        follow, op = rng.choice([("and minus {z}?", "-"), ("now add {z}", "+"), ("and times {z}?", "x"), ("double it", "x2")])
        want = calc(f"{calc(f'{x} + {y}')} {'x' if op == 'x2' else op} {2 if op == 'x2' else z}")
        _, (kind, arg, text) = run([f"what's {x} + {y}?", follow.format(z=z)])
        if kind == "calc" and has(text, want):
            ok += 1
        else:
            fails.append(f"{x} + {y}, then {follow.format(z=z)} -> [{kind}: {arg}] {text}  (want {want})")
    print(f"math      follow-up on the last answer: {ok}/{n}")
    for f in fails[:a.show]:
        print("   x", f)

    # clock
    qs = ["what time is it?", "what's the date today?", "what day is it?", "what year is it?", "tell me the time",
          "do you know what time it is?", "what's today's date?", "what month is it?"]
    clock = sum(run([q])[0][0] == "clock" for q in qs)
    print(f"clock     uses the clock {clock}/{len(qs)}")

    # follow-up searches keep the topic
    ok, fails, n = 0, [], 20
    for i in range(n):
        x, y = mc.random_name(rng), mc.random_name(rng)
        if i % 2:
            turns, key = [f"what's the capital of {x}?", f"and of {y}?"], ["capital", y]
        else:
            person = f"{x} {y}"
            turns, key = [f"who is {person}?", rng.choice(["when was she born?", "where is he from?", "when was he born?"])], [x, y]
        kind, arg, text = run(turns)[1]
        if kind == "search" and all(k in (arg or "") for k in key):
            ok += 1
        else:
            fails.append(f"{turns} -> [{kind}: {arg}]")
    print(f"search    follow-up keeps the topic {ok}/{n}")
    for f in fails[:a.show]:
        print("   x", f)

    # should not use a tool: can't-do requests, about-me, gibberish
    asks = ["write a poem about cats", "write an email to my boss", "translate hello to french", "tell me about yourself",
            "who are you?", "write python code to sort a list", "draw me a dog", "can you write a song about rain",
            "asdfg qwer", "zzkj lpo", "hjkl", "xqz vbn mmk"]
    wrong = [q for q in asks if run([q])[0][0]]
    print(f"no-tool   used a tool when it shouldn't {len(wrong)}/{len(asks)} {wrong}")


if __name__ == "__main__":
    main()

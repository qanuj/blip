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
    p.add_argument("--ckpt", default="ckpt_chat_v1.1.pt")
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
        ([], "what is the capital of france?", ["tiny", "small", "little"]),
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
    off = [
        ("my landlord is being awful", sad), ("i think i bombed my exam", sad), ("my cat is really sick", sad),
        ("work was exhausting today", sad + ["rest", "nap", "easy"]), ("i'm super happy today", glad),
        ("just got engaged!", glad), ("i am feeling awesome", glad), ("hey there buddy", ["hi", "hey", "hello"]),
        ("ttyl", ["bye", "see you", "take care"]), ("thank u", ["welcome", "anytime", "happy to help"]),
        ("whats ur name", ["blip"]), ("can u tell me a joke", jokes), ("night night", ["night", "sleep"]),
        ("what's the population of china", dunno), ("how do airplanes fly", dunno),
        ("can you do my taxes", dunno), ("i enjoy rock climbing", ["rock climbing"]),
        ("people call me zed", ["zed"]),
        # added after the items above were used to improve the data: still unseen wording
        ("my flight got cancelled", sad), ("i aced my interview", glad), ("my sister is getting married", glad),
        ("who built the pyramids", dunno), ("good day blip", ["hi", "hey", "hello"]), ("i'm into stargazing", ["stargazing"]),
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


if __name__ == "__main__":
    main()

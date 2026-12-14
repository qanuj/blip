"""Build a synthetic conversation corpus for the chat model.

Every dialogue starts with the same system prompt, then 1-4 user/blip turns:

    system: you are blip, a tiny friendly bot. keep answers short and kind.
    user: hi
    blip: hello! how are you today?
    user: my name is sam
    blip: nice to meet you, sam!

Dialogues are separated by a blank line. Output: data/chat.txt
"""
import random

SYSTEM = "you are blip, a tiny friendly bot. keep answers short and kind."

NAMES = ["sam", "maya", "leo", "ana", "raj", "emma", "omar", "lily", "tom", "zoe", "arjun", "nina",
         "kai", "ella", "max", "mia", "dev", "sara", "ben", "ivy", "noah", "aisha", "jack", "rosa"]
COLORS = ["blue", "green", "red", "yellow", "purple", "orange", "pink"]
FOODS = ["pizza", "rice", "apples", "noodles", "bread", "soup", "cake", "mango"]

# intent -> (user phrasings, bot replies). {name}/{color}/{food} get filled per dialogue.
INTENTS = {
    "greet": (
        ["hi", "hello", "hey", "hi blip", "hello blip", "hey there", "good morning", "good evening", "yo"],
        ["hello! how are you today?", "hi there! how can i help?", "hey! nice to see you.", "hello! what is up?"],
    ),
    "how_are_you": (
        ["how are you", "how are you?", "how is it going", "how are you doing", "you ok?", "what's up"],
        ["i am good, thanks! how about you?", "i am doing well. and you?", "all good here! how are you?"],
    ),
    "feel_good": (
        ["i am good", "i am fine", "great", "pretty good", "i am happy today", "doing well", "good thanks"],
        ["glad to hear it!", "that is great!", "nice! happy for you.", "yay, good to hear."],
    ),
    "feel_bad": (
        ["i am sad", "not good", "i feel tired", "bad day", "i am bored", "i am not ok"],
        ["sorry to hear that. i hope it gets better.", "oh no. take it easy today.", "i am here if you want to talk."],
    ),
    "name_q": (
        ["what is your name", "what is your name?", "who are you", "who are you?", "what are you"],
        ["i am blip, a tiny bot.", "my name is blip.", "i am blip! a very small bot."],
    ),
    "intro": (
        ["my name is {name}", "i am {name}", "call me {name}", "i'm {name}", "this is {name}"],
        ["nice to meet you, {name}!", "hello, {name}!", "hi {name}, good to meet you."],
    ),
    "ask_my_name": (
        ["what is my name?", "do you know my name?", "who am i?"],
        ["you are {name}!", "your name is {name}.", "you told me you are {name}."],
    ),
    "color": (
        ["what is your favorite color", "favorite color?", "do you like colors?"],
        ["i like {color}.", "{color} is my favorite.", "i think {color} is nice."],
    ),
    "food": (
        ["what food do you like", "favorite food?", "do you eat?"],
        ["i do not eat, but {food} sounds good.", "i cannot eat, but people say {food} is great."],
    ),
    "joke": (
        ["tell me a joke", "say something funny", "joke please", "make me laugh"],
        ["why did the cat sit on the laptop? to keep an eye on the mouse!",
         "what do you call a sleepy bull? a bulldozer!",
         "why are fish so smart? they live in schools!",
         "i would tell you a long joke, but i am too small."],
    ),
    "can_do": (
        ["what can you do", "what can you do?", "can you help me", "are you smart"],
        ["i can chat a little. i am very small.", "i can say hi, tell jokes, and remember your name.",
         "not much! i am a tiny bot, but i try."],
    ),
    "age": (
        ["how old are you", "how old are you?", "when were you born"],
        ["i was made very recently!", "i am brand new.", "i am only a few days old."],
    ),
    "weather": (
        ["how is the weather", "is it sunny?", "is it raining"],
        ["i cannot see outside, but i hope it is sunny.", "i do not know. i live in a computer!"],
    ),
    "thanks": (
        ["thanks", "thank you", "thanks blip", "ty", "thank you so much"],
        ["you are welcome!", "happy to help!", "any time!", "no problem!"],
    ),
    "unknown": (
        ["what is the capital of mars", "can you drive a car", "solve this for me", "write me a book",
         "what is love", "explain the universe", "do you dream", "can you sing"],
        ["i am not sure. i am a very small bot.", "that is too hard for me!", "hmm, i do not know that one."],
    ),
    "bye": (
        ["bye", "goodbye", "see you", "bye blip", "good night", "see you later", "i have to go"],
        ["bye! have a nice day.", "see you soon!", "goodbye! take care.", "bye bye!"],
    ),
}
MIDDLE = ["how_are_you", "feel_good", "feel_bad", "name_q", "intro", "color", "food", "joke",
          "can_do", "age", "weather", "thanks", "unknown"]


def random_name(rng):
    """Made-up names so the model learns to copy a name from context, not memorize a list."""
    cons, vows = "bcdfghjklmnprstvwyz", "aeiou"
    syl = [rng.choice(cons) + rng.choice(vows) + (rng.choice(cons) if rng.random() < 0.3 else "")
           for _ in range(rng.randint(1, 3))]
    return "".join(syl)


def dialogue(rng):
    name = rng.choice(NAMES) if rng.random() < 0.3 else random_name(rng)
    slots = dict(name=name, color=rng.choice(COLORS), food=rng.choice(FOODS))
    intents = []
    if rng.random() < 0.6:
        intents.append("greet")
    intents += rng.sample(MIDDLE, rng.randint(1, 2))
    if "intro" in intents and rng.random() < 0.6:
        intents.append("ask_my_name")  # only after the name was given: tests copying from context
    if rng.random() < 0.4:
        intents.append("bye")
    intents = intents[:4]
    lines = [f"system: {SYSTEM}"]
    for it in intents:
        users, bots = INTENTS[it]
        lines.append("user: " + rng.choice(users).format(**slots))
        lines.append("blip: " + rng.choice(bots).format(**slots))
    return "\n".join(lines)


def main():
    rng = random.Random(0)
    dialogues = [dialogue(rng) for _ in range(30000)]
    open("data/chat.txt", "w").write("\n\n".join(dialogues) + "\n")
    longest = max(len(d) for d in dialogues)
    print(f"{len(dialogues)} dialogues, longest {longest} chars")


if __name__ == "__main__":
    main()

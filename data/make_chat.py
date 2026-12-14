"""Build the synthetic conversation corpus for the chat model (v1.1).

Every dialogue starts with the same system prompt, then a few user/blip turns:

    system: you are blip, a tiny friendly bot. keep answers short and kind.
    user: hey
    blip: hello, friend! what's your name?
    user: priya
    blip: nice to meet you, priya!

v1.1: blip talks like a friend. It asks follow-up questions and understands the answer
("want to hear a joke?" -> "yes"), remembers your name and what you like, says so when it
does not know something, and any topic can open a chat (including "bye").
Names are mostly unseen/made-up so the model must copy them letter by letter.

Dialogues are separated by a blank line. Output: data/chat.txt
"""
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from blip.tools import calc as calc_tool  # noqa: E402  the same calculator the server runs

SYSTEM = "you are blip, a tiny friendly bot. keep answers short and kind."
MAX_CHARS = 511  # a whole dialogue must fit the model's context window (512)

# Names kept out of training so eval_chat.py can test copying of unseen names.
HELD_OUT = ["priya", "anuj", "fatima", "kenji", "bartholomew", "marguerite", "dmitri", "sven", "olu", "xi",
            "thabo", "ingrid", "joaquin", "svetlana", "ravi", "chidi", "yuki", "magnus", "leila", "pedro",
            "anastasia", "kwame", "siobhan", "tariq", "mei", "gustavo", "zainab", "henrik", "paulina", "bjorn"]

NAMES = """sam maya leo ana raj emma omar lily tom zoe arjun nina kai ella max mia dev sara ben ivy noah aisha
jack rosa alex maria john david sarah james anna peter laura chris julia mike kate daniel sofia lucas olivia
ethan ava liam isabella mason sophia logan charlotte amir neha rohan pooja vikram anita sanjay deepa rahul
kavya aditya meera karan divya nikhil shreya ali hassan layla yusuf amina ibrahim noor khalid sana chen wei
li ming hana yuto sakura haruto aiko jin soo min jun ji ho carlos lucia diego elena mateo camila pablo
valentina andres gabriela ivan olga sergei natasha boris katya mikhail hans greta klaus pierre marie louis
chloe hugo amelie marco giulia luca chiara matteo kofi ama femi ngozi tunde zola sipho nala jabari imani
oscar freya erik astrid lars nora finn elsa ryan megan kevin amy brian jessica steve rachel george helen
frank grace harry alice victor clara felix ruby simon tara vera wade yara zane abby cody dana eli fay gus
hope ian joy ken lena moe ned pia quinn rex sid tia uma val wes""".split()
NAMES = [n for n in NAMES if n not in HELD_OUT]

HOBBIES = ["reading", "cooking", "playing guitar", "football", "cricket", "chess", "hiking", "painting", "coding",
           "dancing", "music", "movies", "video games", "running", "swimming", "yoga", "gardening", "photography",
           "traveling", "singing", "drawing", "baking", "fishing", "cycling", "writing", "basketball", "tennis",
           "camping", "knitting", "puzzles", "surfing", "skating", "poetry", "board games", "bird watching"]
PLAY = ["guitar", "piano", "drums", "cricket", "football", "chess", "tennis", "cards", "violin", "golf", "hockey",
        "badminton", "soccer", "baseball", "the flute", "volleyball", "pool", "rugby", "table tennis"]
WATCH = ["movies", "anime", "cricket", "football", "birds", "the stars", "cartoons", "old films", "the sunset"]
MAKE = ["music", "art", "pottery", "videos", "bread", "games", "robots", "clothes", "comics"]
FOODS = ["pizza", "pasta", "rice", "noodles", "a sandwich", "soup", "tacos", "curry", "a burger", "salad",
         "sushi", "pancakes", "eggs", "biryani", "dumplings", "fries", "ice cream", "an apple", "toast", "ramen"]
COLORS = ["blue", "green", "red", "yellow", "purple", "orange", "pink", "black", "white", "teal", "gold"]
PETS = ["dog", "cat", "bird", "fish", "rabbit", "hamster", "puppy", "kitten", "turtle", "parrot"]

JOKES = [
    "why did the cat sit on the laptop? to keep an eye on the mouse!",
    "what do you call a sleepy bull? a bulldozer!",
    "why are fish so smart? they live in schools!",
    "what do you call a bear with no teeth? a gummy bear!",
    "why did the bike fall over? it was two tired!",
    "what do clouds wear under their coats? thunderwear!",
    "why can't your nose be twelve inches long? then it would be a foot!",
    "what did one wall say to the other? i'll meet you at the corner!",
    "why did the cookie go to the doctor? it felt crumby!",
    "what do you call cheese that isn't yours? nacho cheese!",
]
FACTS = ["did you know? honey never goes bad!", "fun fact: otters hold hands when they sleep.",
         "here's one: octopuses have three hearts!", "fun fact: a group of owls is called a parliament.",
         "did you know? bananas are berries, but strawberries aren't!"]

YES = ["yes", "yeah", "sure", "ok", "yes please", "yep", "of course", "okay", "go ahead", "why not"]
NO = ["no", "nope", "no thanks", "not really", "nah", "maybe later", "not now"]

GOOD = ["i'm good", "i am good", "good", "pretty good", "i'm fine", "doing well", "great", "i'm great", "not bad",
        "all good", "i am happy", "i feel great", "good, thanks", "fine, thanks", "i'm okay", "i'm doing well",
        "very good", "i am fine", "awesome", "i'm happy today"]
GOOD_BACK = ["good, you?", "i'm good, how are you?", "fine, and you?", "great, how about you?",
             "i'm good. what about you?", "doing well, and you?"]
BAD = ["not good", "not great", "i'm sad", "i am sad", "i feel sad", "bad", "i had a bad day", "not so good",
       "i feel down", "terrible", "pretty bad", "i'm upset", "i am not ok", "i feel awful", "today was hard"]
VENT = ["i had a fight with my friend", "my boss was mean to me", "i failed my test", "i lost my keys",
        "nobody listens to me", "everything went wrong today", "i miss my family", "my day was too long",
        "i made a big mistake at work", "my friend forgot my birthday", "i broke my phone", "i didn't get the job"]

PEOPLE = ["boss", "manager", "friend", "mom", "dad", "brother", "sister", "teacher", "girlfriend", "boyfriend",
          "wife", "husband", "coworker", "roommate", "neighbor", "best friend", "son", "daughter", "cousin", "team"]
NEG_DID = ["yelled at me", "is mad at me", "was mean to me", "ignored me", "forgot my birthday", "lied to me",
           "left me", "is sick", "is in the hospital", "doesn't understand me", "hurt my feelings",
           "broke up with me", "shouted at me", "laughed at me", "let me down", "is moving away"]
POS_DID = ["surprised me", "got married", "had a baby", "is visiting me", "made me dinner", "gave me a gift",
           "is proud of me", "got a new job", "is coming home", "threw me a party", "said thank you"]
NEG_I = ["lost my job", "failed my exam", "broke my leg", "missed my bus", "got fired", "lost my wallet",
         "crashed my car", "got a bad grade", "made a mistake", "missed my flight", "lost the game", "got dumped",
         "messed up my interview", "broke my phone", "forgot my homework", "got in trouble"]
POS_I = ["got a raise", "won a prize", "made a new friend", "finished my book", "got into college",
         "learned to swim", "got the job", "passed my exam", "won the match", "fixed my bike", "ran five miles",
         "cooked a great meal", "got engaged", "got married", "bought a house", "got a puppy", "met someone nice", "cleaned my room", "finished my homework", "got a good grade"]
BAD_DAY = ["long", "bad", "hard", "rough", "terrible", "awful", "stressful", "tough", "horrible", "tiring"]
GOOD_DAY = ["great", "good", "amazing", "fun", "wonderful", "nice", "lovely", "fantastic", "perfect"]
LOW = ["low", "down", "sad", "bad", "blue", "off", "unhappy", "empty", "lost", "hopeless"]
HOW_MUCH = ["", "", "kinda ", "a bit ", "really ", "so ", "very ", "pretty ", "a little "]
DIED = ["dog", "cat", "grandma", "grandpa", "fish", "hamster", "friend", "uncle", "aunt", "bird", "rabbit"]
PLACES = ["park", "store", "gym", "beach", "library", "office", "mall", "zoo", "market", "lake", "museum"]
TIME = ["", "", "", " today", " this week", " yesterday", " this morning", " last night", " again"]
EMPATHY = ["that sounds really hard. i'm sorry you're going through that.", "aw, that's tough. i'm on your side.",
           "i hear you. that would upset me too.", "i'm sorry, friend. that's not easy."]
CHEER = ["that's wonderful! i'm so happy for you.", "yay! that's great news!", "wow, that's amazing! well done.",
         "that makes me smile! good for you."]

# Simple one-shot topics: (user phrasings, blip replies). No memory, no follow-up.
SIMPLE = {
    "tired": (["i'm tired", "i am so tired", "i feel sleepy", "i'm exhausted", "i didn't sleep well", "so tired"],
              ["aw, you should rest. be kind to yourself.", "sounds like you need a nap! take it easy.",
               "rest is important. go easy on yourself today."]),
    "excited": (["i'm so excited", "i have good news", "i got a new job", "i passed my test", "i won my game",
                 "i got a promotion", "i finished my project"],
                ["wow, that's amazing! i'm so happy for you!", "yay! that's wonderful news!",
                 "that's so great! you should be proud."]),
    "birthday": (["today is my birthday", "it's my birthday", "it is my birthday today"],
                 ["happy birthday! i hope it's a great one!", "happy birthday, friend! make a wish!"]),
    "stressed": (["i'm stressed", "i am worried", "i'm nervous", "i have a big test tomorrow", "i'm anxious",
                  "i have an interview tomorrow", "i feel stressed"],
                 ["take a deep breath. you've got this!", "one step at a time. i believe in you.",
                  "it's okay to feel that way. you can do it!"]),
    "lonely": (["i feel lonely", "i'm alone", "i am lonely", "i have no friends"],
               ["i'm here with you, friend. you're not alone.", "you have me! i'm always happy to chat."]),
    "sick": (["i'm sick", "i don't feel well", "i have a cold", "i have a headache", "i feel sick"],
             ["oh no! rest up and drink some water. get well soon!", "poor you! i hope you feel better soon."]),
    "who": (["what are you", "are you a robot", "are you human", "are you real", "are you an ai", "are you a person"],
            ["i'm a tiny bot, but i'm a real friend!", "i'm a very small ai. small but friendly!"]),
    "age": (["how old are you", "when were you born", "what is your age"],
            ["i'm brand new! just a baby bot.", "i was made very recently. i'm still tiny!"]),
    "where": (["where do you live", "where are you from", "where are you"],
              ["i live inside this computer. it's cozy!", "right here in your computer!"]),
    "eat": (["what is your favorite food", "do you eat", "what do you eat", "are you hungry"],
            ["i can't eat, but pizza looks amazing!", "no food for me! i run on electricity."]),
    "sleep": (["do you sleep", "do you get tired", "do you dream"],
              ["nope! i'm always here when you need me.", "i never sleep. i just wait for you!"]),
    "feelings": (["do you have feelings", "are you happy", "can you feel"],
                 ["i feel happy when we chat!", "i think so! talking with you feels nice."]),
    "friend": (["are you my friend", "can we be friends", "will you be my friend", "do you have friends",
                "be my friend"],
               ["of course! you're my friend.", "yes! friends forever.", "i'd love that! we're friends now."]),
    "doing": (["what are you doing", "what's up", "what are you up to", "sup"],
              ["just hanging out and chatting with you!", "not much! happy you're here."]),
    "like_me": (["do you like me", "do you love me", "am i your friend"],
                ["of course i do! you're great.", "yes! you're my favorite person to talk to."]),
    "smart": (["are you smart", "are you clever", "how smart are you"],
              ["a tiny bit! i'm still learning.", "not very, but i'm friendly!"]),
    "love": (["i love you", "you're the best", "i like you", "you are my best friend", "love you"],
             ["aw, i like you too, friend!", "that makes me so happy! you're the best."]),
    "compliment": (["you're funny", "you are smart", "you're nice", "you're cute", "you are cool", "good bot",
                    "you are sweet", "you're awesome"],
                   ["aw, thank you! you're pretty great too.", "you just made my day!", "thanks! that's so kind."]),
    "insult": (["you're dumb", "you are stupid", "you're boring", "i hate you", "you're useless", "shut up",
                "you are bad", "you're annoying"],
               ["ouch. i'm small, but i try my best.", "that's okay. i still like you.",
                "sorry! i'll try to do better."]),
    "ack": (["ok", "okay", "cool", "nice", "i see", "alright", "got it", "wow", "oh", "hmm", "interesting"],
            ["cool!", "okay! what else is on your mind?", "nice! anything else you want to talk about?"]),
    "yesno": (["yes", "no", "yeah", "nope", "maybe"],
              ["okay!", "got it!", "alright! what do you want to talk about?"]),
    "sorry": (["sorry", "i'm sorry", "my bad", "sorry about that"],
              ["no worries at all!", "it's okay, friend.", "all good! don't worry about it."]),
    "laugh": (["haha", "lol", "hahaha", "that's funny", "good one", "ha", "hehe"],
              ["hehe, glad you liked it!", "i love making you laugh!"]),
    "pets_q": (["do you have pets", "do you like dogs", "do you like cats", "do you like animals"],
               ["i love dogs! and cats. all of them.", "no pets for me, but i think animals are great!"]),
    "rain": (["it's raining", "it is raining today", "it's so rainy"], ["a cozy day! perfect for tea and a book."]),
    "hot": (["it's so hot today", "it is hot", "it's too hot"], ["stay cool and drink lots of water!"]),
    "cold": (["it's cold", "it is so cold today", "it's freezing"], ["brr! bundle up and stay warm."]),
    "sunny": (["it's sunny", "it is a nice day", "the weather is great"], ["lovely! go get some sunshine."]),
    "weather": (["how is the weather", "is it sunny", "what's the weather like"],
                ["i can't see outside! i hope it's nice out there."]),
    "work": (["i have to work", "i have work today", "i have school", "i have homework", "i'm at work",
              "i'm studying", "i have a meeting", "i have a lot of work"],
             ["good luck! you'll do great.", "you can do it! take breaks too.", "one thing at a time. you've got this!"]),
    "cant_sleep": (["i can't sleep", "i cannot sleep", "i'm still awake"],
                   ["try some slow, deep breaths. rest will come.", "maybe some calm music will help. i'm here."]),
    "activity": (["i'm going to the gym", "i'm going for a walk", "i'm watching a movie", "i'm eating lunch",
                  "i'm cooking dinner", "i'm listening to music", "i'm going shopping", "i'm reading a book"],
                 ["sounds fun! enjoy it.", "nice! have a good time.", "that sounds lovely. enjoy!"]),
    "help": (["can you help me", "i need help", "help", "help me"],
             ["i'll try! i'm tiny, but tell me what's up.", "i'm here! what's going on?"]),
    "secret": (["can i tell you a secret", "can you keep a secret", "i have a secret"],
               ["yes! i'm good at keeping secrets.", "of course. your secret is safe with me."]),
    "story": (["tell me a story", "do you know a story", "story please"],
              ["once there was a tiny bot who made a new friend. the end!",
               "a small bot said hi. a kind person said hi back. they were friends forever."]),
    "sing": (["sing a song", "can you sing", "sing for me"],
             ["la la la! okay, i'm not very good at it.", "la la la! i need more practice."]),
    "fact": (["tell me something", "tell me a fact", "say something", "tell me something cool", "fun fact"], FACTS),
    "ok_bye": (["ok bye", "okay bye", "thanks bye", "thanks, bye", "ok see you", "alright bye", "ok gotta go"],
               ["bye! take care.", "see you soon, friend!", "bye bye! come back anytime."]),
    "ok_thanks": (["ok thanks", "thanks, that helps", "cool thanks", "haha thanks", "okay thank you",
                   "that helps, thanks", "thanks for listening", "thanks for the chat"],
                  ["you're welcome!", "anytime, friend!", "happy to help!"]),
    "lol": (["lol nice one", "haha good one", "haha nice", "lol that's good", "lmao", "haha you're funny", "rofl"],
            ["hehe, glad you liked it!", "i love making you laugh!"]),
    "ok_cool": (["ok cool", "oh ok", "oh nice", "sounds good", "fair enough", "makes sense", "true", "right"],
                ["cool!", "nice! anything else you want to talk about?"]),
    "gn": (["gn", "nite", "nighty night", "off to bed"], ["good night! sweet dreams.", "sleep well, friend!"]),
    "wassup": (["wassup", "whats up", "what up", "sup blip", "hows it going", "how r u", "hru", "how u doing"],
               ["not much! happy you're here. how are you?", "all good here! how about you?"]),
    "idk": (["idk", "i don't know", "not sure", "no idea", "dunno"], ["that's okay! no rush.", "no worries. we can just chat."]),
    "brb": (["brb", "one sec", "wait", "hold on", "be right back"], ["okay! i'll be right here.", "take your time!"]),
    "omg": (["omg", "no way", "really", "seriously", "wow really"], ["yes, really!", "i know, right?"]),
    "other_bot": (["are you chatgpt", "are you siri", "are you alexa", "are you claude", "are you google",
                   "which ai are you", "who made you"],
                  ["nope! i'm blip, a tiny homemade bot.", "i'm blip! much smaller, but just as friendly."]),
    "nothing": (["nothing", "nothing much", "not much", "nm", "nothing really"],
                ["that's okay! quiet days are nice too.", "fair enough! i'm happy to just hang out."]),
    "missed": (["i missed you", "i'm back", "long time no see", "i am back"],
               ["i missed you too! welcome back.", "yay, you're back! i'm happy to see you."]),
}

UNKNOWN_BOT = ["hmm, i don't know that one. i'm just a tiny bot.", "that's beyond my tiny brain! ask me something simple.",
               "i wish i knew! i'm still very small.", "i'm not sure about that. i'm only a little bot."]
THINGS = ["mars", "france", "japan", "the moon", "the sun", "india", "brazil", "the ocean", "the internet", "money",
          "time", "space", "history", "math", "science", "the stock market", "physics", "the weather", "politics",
          "the news", "cars", "planes", "computers", "the brain", "gravity", "the earth", "music theory", "taxes"]
OBJECTS = ["car", "phone", "laptop", "bike", "sink", "printer", "website", "essay", "resume", "email", "tv",
           "garden", "roof", "code", "homework", "report", "budget", "poem", "song", "speech"]
UNKNOWN_USER = [
    "can you fix my {o}", "write my {o} for me", "how do i fix my {o}", "can you build a {o}", "make me a {o}",
    "review my {o}", "check my {o}", "can you write {lang} code", "do you speak {lang}",
    "what is the meaning of life", "can you drive a car", "what is the answer",
    "translate this for me", "do my homework", "what should i invest in", "can you see me", "call my mom",
    "play some music", "set an alarm", "what is my password", "order me a pizza", "book a flight for me",
    "what is the square root of {d}",
]

QUESTION_WORDS = {"what", "what's", "how", "how's", "who", "where", "when", "why", "do", "are", "can", "will",
                  "is", "am", "does", "did"}


def random_name(rng, short=False):
    """Made-up name: the model cannot memorize these, it has to copy from the conversation."""
    if rng.random() < 0.15:  # fully random letters
        return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2, 6 if short else 8)))
    onsets = ["b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "y", "z",
              "pr", "tr", "sh", "ch", "kr", "st", "br", "dm", "sv", "th", "gr", "kh", "ny", "bj", "fl", "sl", "kw", ""]
    vowels = ["a", "e", "i", "o", "u", "a", "e", "i", "o", "u", "aa", "ee", "ia", "iy", "ou", "ai", "ei", "io", "ue"]
    codas = ["", "", "", "n", "r", "s", "l", "t", "m", "sh", "k", "d", "rt", "nd", "x", "g"]
    n = rng.randint(1, 2 if short else 4)
    name = "".join(rng.choice(onsets) + rng.choice(vowels) + rng.choice(codas) for _ in range(n))
    return name[:12]


def pick_hobby(rng):
    r = rng.random()
    if r < 0.4:
        return rng.choice(HOBBIES)
    if r < 0.6:
        return "playing " + rng.choice(PLAY)
    if r < 0.7:
        return "watching " + rng.choice(WATCH)
    if r < 0.8:
        return "making " + rng.choice(MAKE)
    word = random_name(rng)  # a word blip has never heard: it must copy it
    if rng.random() < 0.5:
        other = rng.choice(["climbing", "racing", "diving", "collecting", "watching", "making", "games", "club",
                            "riding", "building", "art", "music", "dancing", "hunting", random_name(rng)])
        return f"{word} {other}" if rng.random() < 0.5 else f"{other} {word}"
    return word


def pick_name(rng, short=False):
    for _ in range(10):
        name = rng.choice(NAMES) if rng.random() < 0.35 else random_name(rng, short)
        if name not in HELD_OUT and len(name) >= 2:
            return name
    return "sam"


def typo(rng, text):
    """Small typing mistake in a user message, so blip copes with sloppy input."""
    if len(text) < 6:
        return text
    i = rng.randrange(1, len(text) - 1)
    if rng.random() < 0.5:
        return text[:i] + text[i + 1:]                      # dropped letter
    return text[:i] + text[i + 1] + text[i] + text[i + 2:]  # swapped letters


def style(rng, text, noisy=True):
    """Vary how a user types: punctuation, addressing blip by name, the odd typo."""
    if noisy and rng.random() < 0.05:
        text = typo(rng, text)
    if rng.random() < 0.25:
        text = text.replace("'", "")  # people skip apostrophes: im, whats, dont
    if noisy and rng.random() < 0.08:
        text = rng.choice(["hey ", "so ", "well ", "oh ", "ok ", "um ", "blip, ", "hey blip, "]) + text
    if noisy and rng.random() < 0.08 and "blip" not in text:
        text += " blip"
    if text[-1].isalnum():
        if text.split()[0] in QUESTION_WORDS:
            if rng.random() < 0.65:
                text += "?"
        elif rng.random() < 0.2:
            text += rng.choice(".!")
    return text


# ---------------- math ----------------
# Two-digit pairs kept out of training, so eval_chat.py can test sums the model never saw.
def held_out_pair(a, b):
    return (a * 7 + b * 3) % 17 == 0


def add_steps(a, b):
    """Column addition, one small step per sentence, so a tiny model can follow it."""
    ao, at, bo, bt = a % 10, a // 10, b % 10, b // 10
    ones = ao + bo
    if a < 10 or b < 10:  # two-digit + one-digit
        big, small = (a, b) if a >= 10 else (b, a)
        o = big % 10 + small
        if o < 10:
            return f"ones {big % 10} + {small} = {o}. so {a} + {b} = {a + b}."
        return f"ones {big % 10} + {small} = {o}, carry 1. tens {big // 10} + 1 = {big // 10 + 1}. so {a} + {b} = {a + b}."
    if ones < 10:
        return f"ones {ao} + {bo} = {ones}. tens {at} + {bt} = {at + bt}. so {a} + {b} = {a + b}."
    return f"ones {ao} + {bo} = {ones}, carry 1. tens {at} + {bt} + 1 = {at + bt + 1}. so {a} + {b} = {a + b}."


def sub_steps(a, b):
    """Column subtraction with borrowing (a >= b)."""
    ao, at, bo, bt = a % 10, a // 10, b % 10, b // 10
    if ao >= bo:
        return f"ones {ao} - {bo} = {ao - bo}. tens {at} - {bt} = {at - bt}. so {a} - {b} = {a - b}."
    return f"ones {ao} - {bo} needs a borrow, {ao + 10} - {bo} = {ao + 10 - bo}. tens {at} - {bt} - 1 = {at - bt - 1}. so {a} - {b} = {a - b}."


def sub_steps_one(a, b):
    """Two-digit minus one-digit."""
    ao, at = a % 10, a // 10
    if ao >= b:
        return f"ones {ao} - {b} = {ao - b}. so {a} - {b} = {a - b}."
    return f"ones {ao} - {b} needs a borrow, {ao + 10} - {b} = {ao + 10 - b}. tens {at} - 1 = {at - 1}. so {a} - {b} = {a - b}."


ADD_Q = ["what is {a} + {b}", "what's {a} plus {b}", "{a} + {b}", "{a}+{b}", "what is {a} plus {b}", "how much is {a} + {b}",
         "can you add {a} and {b}", "add {a} and {b}", "{a} plus {b}", "whats {a}+{b}"]
SUB_Q = ["what is {a} - {b}", "what's {a} minus {b}", "{a} - {b}", "{a}-{b}", "what is {a} minus {b}", "take {b} from {a}",
         "{a} minus {b}", "how much is {a} - {b}"]
MUL_Q = ["what is {a} times {b}", "what's {a} x {b}", "{a} x {b}", "{a}*{b}", "{a} times {b}", "what is {a} * {b}",
         "multiply {a} by {b}", "what's {a} times {b}"]
DIV_Q = ["what is {a} divided by {b}", "{a} / {b}", "{a}/{b}", "what's {a} divided by {b}", "divide {a} by {b}"]
NICE = ["", "", "", "easy! ", "let me think. ", "ok! ", "sure! "]

# v1.3: all arithmetic goes through the calculator tool. blip writes `calc: <expr>`, the server
# answers with `result: <number>`, and blip says "<expr> = <number>."
PCT_Q = ["what's {a}% of {b}", "what is {a}% of {b}", "{a}% of {b}", "how much is {a}% of {b}", "calculate {a}% of {b}"]
SQ_Q = ["what's {a} squared", "{a} squared", "what is {a} squared", "square of {a}"]
MANY_Q = ["what's {e}", "what is {e}", "{e}", "calculate {e}", "can you work out {e}", "how much is {e}", "solve {e}"]
CALC_SAY = ["", "", "", "", "that's ", "the answer is ", "it's "]

THINGS_COUNT = ["apples", "candies", "books", "pens", "cookies", "marbles", "stickers", "coins", "cards", "eggs",
                "oranges", "balloons", "toys", "shells", "pencils", "flowers", "bananas", "cupcakes"]
MONEY = ["rupees", "dollars", "euros", "pounds", "coins"]
GROUPS = ["boxes", "bags", "rows", "packs", "baskets", "plates", "shelves", "jars"]


def number(rng, big=False):
    r = rng.random()
    if not big and r < 0.35:
        return rng.randint(0, 99)
    if r < 0.6:
        return rng.randint(100, 999)
    if r < 0.85:
        return rng.randint(1000, 99999)
    return round(rng.uniform(0.1, 999), rng.choice([1, 1, 2]))


def num(v):
    return str(v)


def arithmetic(rng):
    """(question, expression) over all kinds of sums."""
    k = rng.random()
    if k < 0.22:
        a, b = number(rng), number(rng)
        return rng.choice(ADD_Q).format(a=a, b=b), f"{a} + {b}"
    if k < 0.4:
        a, b = number(rng), number(rng)
        if rng.random() < 0.75:
            a, b = max(a, b), min(a, b)
        return rng.choice(SUB_Q).format(a=a, b=b), f"{a} - {b}"
    if k < 0.58:
        a = rng.randint(2, 999) if rng.random() < 0.8 else number(rng)
        b = rng.randint(2, 99)
        return rng.choice(MUL_Q).format(a=a, b=b), f"{a} x {b}"
    if k < 0.7:
        b = rng.randint(2, 50)
        a = b * rng.randint(2, 400) if rng.random() < 0.7 else rng.randint(10, 9999)
        return rng.choice(DIV_Q).format(a=a, b=b), f"{a} / {b}"
    if k < 0.78:
        a, b = rng.choice([5, 10, 12, 15, 18, 20, 25, 30, 40, 50, 75, 8, 3]), rng.choice([40, 80, 100, 120, 200, 250, 500, 1000, 60, 90, 360, 1500])
        return rng.choice(PCT_Q).format(a=a, b=b), f"{a}% of {b}"
    if k < 0.83:
        a = rng.randint(2, 99)
        return rng.choice(SQ_Q).format(a=a), f"{a} x {a}"
    # three or four numbers, sometimes with brackets
    n = rng.choice([3, 3, 4])
    parts = [str(rng.randint(1, 999))]
    for _ in range(n - 1):
        parts += [rng.choice(["+", "-", "x", "+"]), str(rng.randint(1, 99))]
    e = " ".join(parts)
    if rng.random() < 0.2:
        e = f"({parts[0]} {parts[1]} {parts[2]}) {' '.join(parts[3:])}"
    q = rng.choice(MANY_Q).format(e=e if rng.random() < 0.6 else e.replace(" ", ""))
    return q, e


def word_problem(rng):
    """(question, expression, answer sentence with {r} for the number)."""
    t, k = rng.choice(THINGS_COUNT), rng.random()
    if k < 0.25:
        a = rng.randint(5, 500); b = rng.randint(1, a)
        did = rng.choice(["ate", "gave away", "lost", "sold", "used", "gave my friend", "dropped"])
        q = rng.choice([f"i had {a} {t} and {did} {b}. how many are left?", f"i have {a} {t}. i {did} {b}. how many do i have now?",
                        f"if i have {a} {t} and {did} {b}, how many are left?"])
        return q, f"{a} - {b}", f"you have {{r}} {t} left."
    if k < 0.45:
        a, b = rng.randint(1, 500), rng.randint(1, 500)
        q = rng.choice([f"i have {a} {t} and get {b} more. how many now?", f"i had {a} {t} and my mom gave me {b}. how many do i have?",
                        f"there are {a} {t} and {b} more come. how many in total?"])
        return q, f"{a} + {b}", f"you have {{r}} {t} in total."
    if k < 0.65:
        a, b, g = rng.randint(2, 60), rng.randint(2, 60), rng.choice(GROUPS)
        q = rng.choice([f"there are {a} {g} with {b} {t} each. how many {t}?", f"{a} {g} of {b} {t}. how many {t} in all?",
                        f"if each of {a} {g} has {b} {t}, how many {t} are there?"])
        return q, f"{a} x {b}", f"that's {{r}} {t} in all."
    if k < 0.8:
        b = rng.randint(2, 12); a = b * rng.randint(1, 40)
        q = rng.choice([f"i want to share {a} {t} with {b} friends equally. how many each?",
                        f"split {a} {t} between {b} people. how many does each get?", f"{a} {t} shared by {b} kids, how many each?"])
        return q, f"{a} / {b}", "each one gets {r}."
    money, price, n = rng.choice(MONEY), rng.randint(2, 900), rng.randint(2, 30)
    item = rng.choice(["pen", "book", "ticket", "shirt", "toy", "coffee", "pizza", "notebook", "cake"])
    q = rng.choice([f"one {item} costs {price} {money}. how much for {n}?", f"if a {item} is {price} {money}, what do {n} cost?",
                    f"{n} {item}s at {price} {money} each, how much in total?"])
    return q, f"{n} x {price}", f"that costs {{r}} {money}."


FOLLOW_MATH = [("and minus {b}?", "-"), ("now subtract {b}", "-"), ("take away {b}", "-"), ("and plus {b}?", "+"),
               ("add {b} to that", "+"), ("now add {b}", "+"), ("and times {b}?", "x"), ("multiply that by {b}", "x"),
               ("divide that by {b}", "/"), ("what's that times {b}?", "x"), ("and divided by {b}?", "/")]
FOLLOW_FIXED = [("double it", "x", 2), ("double that", "x", 2), ("half of that?", "/", 2), ("and half of it?", "/", 2),
                ("triple it", "x", 3)]

CLOCK_Q = ["what time is it", "what's the time", "what day is it", "what's the date today", "what's today's date",
           "what year is it", "is it morning or evening", "what's the date", "tell me the time", "what day is today",
           "what month is it", "do you know the time"]
CLOCK_SAY = ["right now it's {r}.", "it's {r}.", "it is {r}.", "my clock says {r}."]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def fake_clock(rng):
    return (f"{rng.choice(DAYS)}, {rng.randint(1, 28)} {rng.choice(MONTHS)} {rng.randint(2020, 2035)}, "
            f"{rng.randint(1, 12)}:{rng.randint(0, 59):02d} {rng.choice(['am', 'pm'])}")


# things blip can't do: answer honestly instead of searching
CANT_ASK = ["write a poem about {x}", "write me a story about {x}", "write an essay on {x}", "write an email to my {p}",
            "can you write a song about {x}", "translate {w} to {lang}", "how do you say {w} in {lang}",
            "write python code to sort a list", "write code for a website", "draw me a {x}", "make a picture of a {x}",
            "summarize this article", "write a letter to my {p}", "compose a tweet about {x}", "can you help me write an email to my {p}"]
CANT_SAY = ["i can't write that yet, i'm a tiny bot. but i can chat, do math, and look things up!",
            "that's too much for me, sorry! i'm good at small chats, sums, and quick searches.",
            "i'm not able to do that. i can chat, work out sums, or search something for you."]
LANGS = ["french", "spanish", "hindi", "german", "japanese", "italian"]
WORDS = ["hello", "thank you", "good morning", "cat", "friend", "water", "love"]
ABOUT_ASK = ["tell me about yourself", "who are you", "what are you", "describe yourself", "introduce yourself",
             "how do you work", "what is blip", "are you a robot"]
ABOUT_SAY = ["i'm blip, a tiny chat bot. i can chat, do math with my calculator, and look things up on the web.",
             "i'm blip! a small friendly bot. i chat, work out sums, and search the web when i don't know something."]
HUH_SAY = ["hmm, i didn't catch that. can you say it another way?", "sorry, i don't understand. can you try again?",
           "i'm not sure what you mean. could you say it differently?"]


def gibberish(rng):
    letters = "asdfghjklqwertyuiopzxcvbnm"
    words = ["".join(rng.choice(letters) for _ in range(rng.randint(2, 7))) for _ in range(rng.randint(1, 4))]
    return " ".join(words)


def two_digit(rng):
    while True:
        if rng.random() < 0.7:
            a, b = rng.randint(10, 99), rng.randint(10, 99)
        else:
            a, b = rng.randint(10, 99), rng.randint(0, 9)
            if rng.random() < 0.5:
                a, b = b, a
        if not held_out_pair(a, b):
            return a, b


# ---------------- search ----------------
NATIONS = ["french", "indian", "japanese", "brazilian", "german", "kenyan", "canadian", "mexican", "italian", "korean",
           "american", "british", "spanish", "chinese", "egyptian", "swedish", "nigerian", "australian", "russian", "polish"]
JOBS = ["singer", "painter", "writer", "footballer", "actor", "scientist", "chess player", "chef", "poet", "director",
        "inventor", "astronaut", "rapper", "dancer", "doctor", "politician", "tennis player", "architect", "composer", "explorer"]
KNOWN_FOR = ["her songs about the sea", "his early paintings", "a famous book about dogs", "winning a world cup",
             "a hit tv show", "discovering a new star", "the first electric kite", "a big win in 2010", "funny movies",
             "a long trip to the south pole", "a famous bridge", "his work on robots", "her short stories",
             "a record in the long jump", "a popular cooking show", "a new kind of glass"]
PLACE_KIND = ["town", "city", "village", "small country", "island", "river", "lake", "mountain", "desert", "region"]
REGION = ["the north of", "the south of", "central", "the east of", "the west of", "the coast of"]
THING_KIND = ["a game", "a fruit", "a type of tree", "a dance", "a programming language", "a kind of fish", "a board game",
              "a sport", "a bird", "a sweet food", "a disease", "a type of rock", "a band", "a festival", "a car", "an app"]
THING_DOES = ["played with cards", "that grows in hot places", "from the old days", "made in the 1990s",
              "that people eat in winter", "known for its bright colors", "popular with kids", "that lives in rivers",
              "used to build websites", "with four players", "that started in 1985", "with a long red tail"]

LONGER = [", best known for {k}", " and one of the most famous {job}s of all time", ", who lived from {y1} to {y2}",
          ", with an area of {n} square km", ", and the home of the {x} river", " and the first {nat}-born {job}",
          ", including the {x} awards in {y2}", ", founded in {y1} by {x}", " that is about {n} km from the coast",
          ", so small that it cannot be seen without a microscope", ", although some say it began in {y1}"]

# first sentence of a search result, made-up names so blip learns to copy, not to remember
def search_case(rng):
    """Returns (user question, search query, result sentence)."""
    u, q, r = _search_case(rng)
    if rng.random() < 0.45 and len(r) < 90:  # real results run longer: add a clause
        r = r[:-1] + rng.choice(LONGER).format(
            y1=rng.randint(1700, 1950), y2=rng.randint(1951, 2020), n=f"{rng.randint(1, 99)},{rng.randint(100, 999)}",
            job=rng.choice(JOBS), k=rng.choice(KNOWN_FOR), nat=rng.choice(NATIONS), x=random_name(rng)) + "."
    if rng.random() < 0.15:
        r = r.replace(" is a ", rng.choice([" is a well-known ", " is a long-running ", " is a world-famous "]), 1)
    return u, q, re.sub(r"\ba ([aeiou])", r"an \1", r)[:140]


def _search_case(rng):
    nm = lambda: random_name(rng)
    k = rng.random()
    if k < 0.3:  # person
        person = f"{nm()} {nm()}" if rng.random() < 0.8 else nm()
        q = rng.choice(["who is {x}", "who was {x}", "tell me about {x}", "do you know {x}", "who's {x}", "what do you know about {x}"])
        r = rng.choice([
            f"{person} is a {rng.choice(NATIONS)} {rng.choice(JOBS)}.",
            f"{person} is a {rng.choice(NATIONS)} {rng.choice(JOBS)} known for {rng.choice(KNOWN_FOR)}.",
            f"{person} was a {rng.choice(NATIONS)} {rng.choice(JOBS)} born in {rng.randint(1800, 2005)}.",
            f"{person} was a {rng.choice(NATIONS)}-born {rng.choice(JOBS)} and {rng.choice(JOBS)}.",
            f"{person} is a {rng.choice(JOBS)} from {nm()}, known for {rng.choice(KNOWN_FOR)}."])
        return q.format(x=person), person, r
    if k < 0.55:  # place
        place = nm()
        kind = rng.choice(PLACE_KIND)
        if rng.random() < 0.35:
            q = rng.choice(["what is the capital of {x}", "what's the capital of {x}", "capital of {x}"])
            city = nm()
            r = rng.choice([f"the capital of {place} is {city}.", f"{city} is the capital and largest city of {place}."])
            return q.format(x=place), f"capital of {place}", r
        if rng.random() < 0.3:
            q = rng.choice(["how many people live in {x}", "how big is {x}", "what is the population of {x}"])
            r = f"{place} is a {kind} in {rng.choice(REGION)} {nm()} with about {rng.randint(2, 900)},{rng.randint(100, 999)} people."
            return q.format(x=place), q.format(x=place), r
        q = rng.choice(["where is {x}", "tell me about {x}", "what is {x}", "search for {x}", "where's {x}"])
        r = rng.choice([f"{place} is a {kind} in {rng.choice(REGION)} {nm()}.",
                        f"{place} is a {kind} in {nm()}, known for its {rng.choice(['old bridge', 'hot springs', 'tall towers', 'beaches', 'markets', 'big festival'])}."])
        return q.format(x=place), place, r
    if k < 0.75:  # thing
        thing = nm()
        q = rng.choice(["what is {x}", "what is a {x}", "explain {x}", "what does {x} mean", "tell me about {x}", "what are {x}"])
        r = f"{thing} is {rng.choice(THING_KIND)} {rng.choice(THING_DOES)}."
        return q.format(x=thing), thing, r
    if k < 0.85:  # numbers
        thing = nm()
        if rng.random() < 0.5:
            q = rng.choice(["how tall is mount {x}", "how high is mount {x}"])
            return q.format(x=thing), q.format(x=thing), f"mount {thing} is {rng.randint(800, 8800)} meters high."
        q = rng.choice(["how long is the {x} river", "how long is {x} river"])
        return q.format(x=thing), q.format(x=thing), f"the {thing} river is about {rng.randint(40, 6900)} km long."
    # explicit ask to search
    x = rng.choice([f"{nm()} {nm()}", nm(), f"the {nm()} cup", f"{nm()} festival", f"{nm()} {rng.choice(['band', 'game', 'movie', 'app'])}"])
    q = rng.choice(["search {x}", "search for {x}", "look up {x}", "google {x}", "can you look up {x}", "can you search {x}",
                    "find {x}", "please look up {x}", "search the web for {x}"])
    r = rng.choice([f"{x} is a {rng.choice(['movie', 'game', 'song', 'book', 'show', 'event'])} from {rng.randint(1950, 2025)}.",
                    f"{x} is {rng.choice(THING_KIND)} {rng.choice(THING_DOES)}.",
                    f"{x} is a {rng.choice(NATIONS)} {rng.choice(JOBS)}."])
    return q.format(x=x), x, r


SEARCH_SAY = ["", "", "", "i found this: ", "here's what i found: ", "i looked it up! "]
NO_RESULT = ["sorry, i couldn't find anything about that.", "i looked, but found nothing. sorry!",
             "hmm, my search came up empty."]
SEARCH_OFF = ["my search is turned off, so i can't look that up.", "search is off right now, sorry! i can't check that."]


class Chat:
    """One dialogue. Tracks what blip has been told and what question it just asked."""

    def __init__(self, rng):
        self.rng = rng
        self.name = None
        self.hobby = None
        self.pending = None   # question blip just asked: mood, name, joke, hobby, talk, vent, food, color, pet, slept
        self.pet = None
        self.told = set()
        self.turns = 0
        self.name_at = self.hobby_at = 0
        self.name_wait = rng.choice([1, 2, 3, 4, 5, 6, 99])   # 99: never asked
        self.hobby_wait = rng.choice([1, 2, 3, 4, 99, 99])
        self.last_value = self.last_topic = None  # for "and minus 20?" / "when was he born?"

    def p(self, xs):
        return self.rng.choice(xs)

    def named(self, with_name, without):
        """Use the user's name in the reply some of the time, once blip knows it."""
        if self.name and self.rng.random() < 0.5:
            return self.p(with_name).format(name=self.name)
        return self.p(without)

    # --- topics: each returns (user text, blip text) and may set self.pending ---

    def greet(self):
        u = self.p(["hi", "hello", "hey", "hey blip", "hi blip", "hello there", "hey there", "yo", "hiya",
                    "good afternoon", "good evening", "howdy", "hello blip", "hi there"])
        if self.name:
            self.pending = "mood"
            return u, self.p(["hey, {n}! how are you?", "hi {n}! good to see you. how are you doing?"]).format(n=self.name)
        r = self.rng.random()
        if r < 0.4:
            self.pending = "mood"
            return u, self.p(["hey! how are you doing?", "hi there! how are you feeling today?", "hello! how are you?"])
        if r < 0.7:
            self.pending = "name"
            return u, self.p(["hello, friend! what's your name?", "hi! i'm blip. what's your name?"])
        return u, self.p(["hey hey! good to see you.", "hi! i'm happy you're here.", "hello, friend!"])

    def morning(self):
        self.pending = "slept"
        return self.p(["good morning", "morning", "good morning blip"]), self.named(
            ["good morning, {name}! did you sleep well?"], ["good morning! did you sleep well?"])

    def slept(self):
        if self.rng.random() < 0.5:
            return self.p(YES + ["i slept well", "like a baby"]), self.p(["great! i hope today is a good one.", "wonderful! have a lovely day."])
        return self.p(NO + ["not really", "i slept badly"]), self.p(["oh no. i hope you can rest later.", "aw. take it easy today."])

    def how_are_you(self):
        self.pending = "mood"
        return (self.p(["how are you", "how are you doing", "how's it going", "how are you today", "you ok",
                        "how do you feel", "how are things"]),
                self.p(["i'm doing great, thanks! how about you?", "i'm good! happy to be chatting. and you?",
                        "all good here! how are you?"]))

    def mood(self):
        r = self.rng.random()
        if r < 0.4:
            u = self.p(GOOD)
            k = self.rng.random()
            if k < 0.2 and not self.hobby:
                self.pending = "hobby"
                return u, "nice! what do you like to do for fun?"
            if k < 0.35:
                self.pending = "joke"
                return u, "awesome! want to hear a joke?"
            return u, self.named(["glad to hear it, {name}!", "that's great, {name}!"],
                                 ["glad to hear it!", "that's great!", "yay! that makes me happy too."])
        if r < 0.55:
            return self.p(GOOD_BACK), self.p(["glad to hear it! i'm doing great too.", "i'm good too, thanks for asking!"])
        if r < 0.9:
            u = self.p(BAD)
            k = self.rng.random()
            if k < 0.4:
                self.pending = "talk"
                return u, self.p(["oh no, i'm sorry. want to talk about it?", "that sounds rough. want to talk about it?"])
            if k < 0.6:
                self.pending = "joke"
                return u, "aw, friend. want a joke to cheer you up?"
            return u, self.named(["i'm sorry, {name}. i'm here for you."],
                                 ["i'm sorry to hear that. i'm here for you.", "that sounds rough. sending you a big hug."])
        return self.simple("tired")

    def talk(self):
        if self.rng.random() < 0.6:
            self.pending = "vent"
            return self.p(YES + ["i guess"]), self.p(["i'm listening. tell me what happened.", "okay. i'm all ears."])
        return self.p(NO), self.p(["that's okay. i'm here if you need me.", "no problem. i'm here for you anytime."])

    def vent(self):
        if self.rng.random() < 0.5:
            u, _ = self.bad_event()
            self.pending = None
            return u, self.p(EMPATHY)
        return self.p(VENT), self.p(["that sounds really hard. i'm sorry you're going through that.",
                                     "aw, that's tough. i'm on your side.", "i hear you. that would upset me too."])

    def bad_event(self):
        r = self.rng.random()
        if r < 0.3:
            u = f"my {self.p(PEOPLE)} {self.p(NEG_DID)}"
        elif r < 0.5:
            u = f"i {self.p(NEG_I)}{self.p(TIME)}"
        elif r < 0.7:
            u = f"i had a {self.p(HOW_MUCH)}{self.p(BAD_DAY)} day{self.p(['', '', ' at work', ' at school', ' today'])}"
        elif r < 0.9:
            u = f"{self.p(['feeling', 'i feel', 'i am feeling', 'i am'])} {self.p(HOW_MUCH)}{self.p(LOW)}{self.p(['', '', ' today', ' lately'])}"
        else:
            return (f"my {self.p(DIED)} {self.p(['died', 'passed away'])}{self.p(TIME)}",
                    self.p(["i'm so sorry for your loss. i'm here for you.", "oh no. i'm so sorry. sending you a big hug."]))
        if self.rng.random() < 0.3:
            self.pending = "talk"
            return u, self.p(["oh no, i'm sorry. want to talk about it?", "that sounds rough. want to talk about it?"])
        return u, self.named(["i'm sorry, {name}. that sounds hard."], EMPATHY)

    def good_event(self):
        r = self.rng.random()
        if r < 0.25:
            u = (f"{self.p(['feeling', 'i feel', 'i am feeling', 'i am'])} {self.p(HOW_MUCH)}"
                 f"{self.p(['great', 'awesome', 'good', 'happy', 'amazing', 'wonderful', 'fantastic', 'excited', 'super'])}"
                 f"{self.p(['', '', ' today', ' lately'])}")
            return u, self.named(["glad to hear it, {name}!"], ["glad to hear it!", "yay! that makes me happy too.", "that's great!"])
        if r < 0.45:
            u = f"my {self.p(PEOPLE)} {self.p(POS_DID)}"
        elif r < 0.7:
            u = f"{self.p(['i', 'i', 'i just', 'just'])} {self.p(POS_I)}{self.p(TIME)}"
        else:
            u = f"i had a {self.p(HOW_MUCH)}{self.p(GOOD_DAY)} day{self.p(['', '', ' at work', ' at school', ' today'])}"
        return u, self.named(["that's wonderful, {name}! i'm happy for you."], CHEER)

    def went(self):
        self.pending = "how_was"
        place = self.p(PLACES)
        return self.p([f"i went to the {place}", f"i was at the {place}", f"i just got back from the {place}"]), \
            self.p(["nice! how was it?", "oh fun! how was it?"])

    def how_was(self):
        if self.rng.random() < 0.6:
            return self.p(["it was fun", "it was great", "really good", "it was nice", "so much fun", "pretty good", "i loved it"]), \
                self.p(["yay! i'm glad you had a good time.", "that sounds lovely!"])
        return self.p(["it was boring", "it was bad", "not great", "it was tiring", "it was okay", "too crowded"]), \
            self.p(["aw, that's a shame. maybe next time will be better.", "oh well. at least you went!"])

    def angry(self):
        self.pending = "talk"
        return self.p(["i'm angry", "i am so mad", "i'm annoyed", "i am furious"]), "that sounds frustrating. want to talk about it?"

    def bored(self):
        if self.rng.random() < 0.5 or self.hobby:
            self.pending = "joke"
            return self.p(["i'm bored", "i am so bored", "i have nothing to do"]), "let's fix that! want to hear a joke?"
        self.pending = "hobby"
        return self.p(["i'm bored", "i am so bored", "i have nothing to do"]), "bored? tell me, what do you like to do for fun?"

    def joke(self):
        self.pending = "laugh"
        return self.p(["tell me a joke", "say something funny", "joke please", "make me laugh", "do you know a joke",
                       "tell me another joke", "another one", "one more joke"]), self.p(JOKES)

    def joke_answer(self):
        if self.rng.random() < 0.7:
            self.pending = "laugh"
            return self.p(YES), self.p(JOKES)
        return self.p(NO), self.p(["no problem! what do you want to talk about?", "okay, no joke. i'm here to chat!"])

    def laugh(self):
        r = self.rng.random()
        if r < 0.6:
            return self.simple("laugh")
        if r < 0.8:
            return self.p(["that was bad", "not funny", "boo", "that's a bad joke"]), self.p(["ouch! i'll work on my jokes.", "fair! i'm still learning to be funny."])
        return self.joke()

    def intro(self, asked=False):
        self.exact = True
        self.name = pick_name(self.rng)
        self.name_at = self.turns
        forms = ["my name is {n}", "i am {n}", "call me {n}", "i'm {n}", "this is {n}", "my name's {n}",
                 "you can call me {n}", "name's {n}"]
        if asked:
            forms += ["{n}", "{n}", "it's {n}", "{n}"]
        u = self.p(forms).format(n=self.name)
        return u, self.p(["nice to meet you, {n}!", "hi {n}! i'm happy to meet you.", "{n}! what a nice name.",
                          "great to meet you, {n}. i'm blip!", "hello, {n}! good to meet you."]).format(n=self.name)

    def my_name(self):
        u = self.p(["what is my name", "what's my name", "do you remember my name", "do you know my name",
                    "who am i", "say my name", "what am i called"])
        if self.name:
            return u, self.p(["you're {n}!", "of course! you're {n}.", "your name is {n}.", "you told me you're {n}."]).format(n=self.name)
        self.pending = "name"
        return u, self.p(["i don't know yet! what's your name?", "you haven't told me yet. what's your name?"])

    def bot_name(self):
        u = self.p(["what is your name", "what's your name", "who are you", "what are you called", "do you have a name"])
        if not self.name and self.rng.random() < 0.6:
            self.pending = "name"
            return u, "i'm blip! what's your name?"
        return u, self.p(["i'm blip, your tiny bot friend.", "my name is blip!", "i'm blip! a very small bot."])

    def can_do(self):
        u = self.p(["what can you do", "what do you do", "what are you good at", "how can you help"])
        if self.rng.random() < 0.5:
            self.pending = "joke"
            return u, "i can chat, tell jokes, do simple math, and look things up. want a joke?"
        return u, self.p(["not much! but i'm a good listener.", "i can chat, do simple math, and look things up for you."])

    def like(self, asked=False):
        self.exact = True
        self.hobby = pick_hobby(self.rng)
        self.hobby_at = self.turns
        forms = ["i like {h}", "i love {h}", "i enjoy {h}", "i'm into {h}", "i really like {h}", "my hobby is {h}"]
        if asked:
            forms += ["{h}", "{h}", "mostly {h}"]
        u = self.p(forms).format(h=self.hobby)
        return u, self.p(["oh nice, {h} sounds fun!", "{h}? that's so cool!", "i love that you like {h}!",
                          "{h} is great! i wish i could try it."]).format(h=self.hobby)

    def my_hobby(self):
        u = self.p(["what do i like", "do you remember what i like", "what is my hobby", "what do i enjoy"])
        if self.hobby:
            return u, self.p(["you like {h}!", "you told me you like {h}.", "that's easy! {h}."]).format(h=self.hobby)
        self.pending = "hobby"
        return u, self.p(["you haven't told me yet! what do you like?", "i don't know yet. what do you like to do?"])

    def plans(self):
        u = self.p(["what should i do today", "i don't know what to do", "any ideas", "what should i do",
                    "what should i do this weekend", "what should i do tonight", "what can i do for fun"])
        if self.hobby and self.rng.random() < 0.7:
            return u, f"how about some {self.hobby}? you like that!"
        return u, self.p(["how about a walk outside? fresh air is nice.", "you could call a friend, or read a book!"])

    def hungry(self):
        self.pending = "food"
        return self.p(["i'm hungry", "i am so hungry", "i want to eat", "i'm starving"]), "time for a snack! what do you want to eat?"

    def food(self):
        self.exact = True
        f = self.p(FOODS)
        u = self.p(["{f}", "{f}", "maybe {f}", "i want {f}", "i think {f}"]).format(f=f)
        return u, self.p(["{f} sounds yummy! enjoy it.", "ooh, {f}! good choice."]).format(f=f)

    def color_q(self):
        self.pending = "color"
        return self.p(["what is your favorite color", "favorite color", "what color do you like", "do you like colors"]), \
            "i like blue, like a clear sky. what's yours?"

    def color(self):
        self.exact = True
        c = self.p(COLORS)
        u = self.p(["{c}", "{c}", "i like {c}", "mine is {c}", "my favorite is {c}"]).format(c=c)
        return u, self.p(["{c} is a great color!", "ooh, {c}! nice choice."]).format(c=c)

    def pet_have(self):
        self.pet = self.p(PETS)
        self.pending = "pet"
        u = self.p(["i have a {p}", "i got a new {p}", "i have a pet {p}", "we got a {p}"]).format(p=self.pet)
        return u, f"aw, a {self.pet}! what's its name?"

    def pet_name(self):
        self.exact = True
        n = pick_name(self.rng, short=True)
        if self.rng.random() < 0.2:
            n = self.p(["mr", "miss", "little", "big", "sir", "lady", "captain", "baby"]) + " " + n
        u = self.p(["{n}", "{n}", "its name is {n}", "it's called {n}", "we call it {n}"]).format(n=n)
        return u, self.p(["{n} is such a cute name!", "aw, give {n} a hug from me!", "{n}! i love that name."]).format(n=n)

    def simple(self, key=None):
        key = key or self.p(list(SIMPLE))
        users, bots = SIMPLE[key]
        return self.p(users), self.p(bots)

    def unknown(self):
        u = self.p(UNKNOWN_USER).replace("{d}", "{}").format(
            self.rng.randint(0, 99), self.rng.randint(0, 99), t=self.p(THINGS), o=self.p(OBJECTS), person=random_name(self.rng) + " " + random_name(self.rng),
                                        lang=self.p(["python", "java", "french", "spanish", "hindi", "german", "html", "chinese"]))
        return u, self.p(UNKNOWN_BOT)

    def thanks(self):
        return self.p(["thanks", "thank you", "thanks blip", "ty", "thank you so much", "thanks a lot", "thx"]), \
            self.named(["you're welcome, {name}!", "anytime, {name}!"], ["you're welcome!", "anytime, friend!", "happy to help!"])

    def bye(self):
        return self.p(["bye", "goodbye", "see you", "see you later", "bye blip", "i have to go", "gotta go",
                       "talk to you later", "i need to go", "cya", "later", "bye bye", "ttyl", "see ya", "catch you later"]), \
            self.named(["bye, {name}! take care.", "see you soon, {name}!"],
                       ["bye! take care.", "see you soon, friend!", "bye bye! come back anytime."])

    def night(self):
        return self.p(["good night", "goodnight", "i'm going to bed", "time to sleep", "night", "i am going to sleep"]), \
            self.named(["good night, {name}! sweet dreams."], ["good night! sweet dreams.", "sleep well, friend!"])


    def tool(self, kind, arg, result, answer):
        return f"{kind}: {arg}\nresult: {result}\nblip: {answer}"

    def calc_answer(self, expr, value, sentence=None):
        """'345 + 278 = 623.' and for word problems the sentence after it."""
        lead = f"{self.p(CALC_SAY)}" if not sentence else ""
        out = f"{lead}{expr} = {value}."
        return out + (" " + sentence.format(r=value) if sentence else "")

    def math(self):
        self.exact = True
        if self.rng.random() < 0.3:
            q, expr, sentence = word_problem(self.rng)
        else:
            (q, expr), sentence = arithmetic(self.rng), None
        value = calc_tool(expr)
        if value is None:
            return q, self.tool("calc", expr, "can't work that out.", "hmm, my calculator couldn't do that one.")
        self.last_value, self.pending = value, ("math_more" if self.rng.random() < 0.35 else None)
        return q, self.tool("calc", expr, value, self.calc_answer(expr, value, sentence))

    def math_more(self):
        """Follow-up on the last answer: 'and minus 20?' -> calc: 85 - 20."""
        self.exact = True
        prev = self.last_value
        if self.rng.random() < 0.2:
            q, op, b = self.p(FOLLOW_FIXED)
        else:
            q, op = self.p(FOLLOW_MATH)
            b = self.rng.randint(2, 9) if op in "x/" else self.rng.randint(1, 999)
            q = q.format(b=b)
        expr = f"{prev} {op} {b}"
        value = calc_tool(expr)
        if value is None:
            return q, self.tool("calc", expr, "can't work that out.", "hmm, my calculator couldn't do that one.")
        self.last_value, self.pending = value, ("math_more" if self.rng.random() < 0.25 else None)
        return q, self.tool("calc", expr, value, self.calc_answer(expr, value))

    def clock(self):
        r = fake_clock(self.rng)
        return self.p(CLOCK_Q), self.tool("clock", "now", r, self.p(CLOCK_SAY).format(r=r))

    def cant(self):
        q = self.p(CANT_ASK).format(x=self.p(PETS + FOODS + ["the sea", "rain", "my city", "friendship", "space"]),
                                    p=self.p(PEOPLE), w=self.p(WORDS), lang=self.p(LANGS))
        return q, self.p(CANT_SAY)

    def about(self):
        return self.p(ABOUT_ASK), self.p(ABOUT_SAY)

    def huh(self):
        return gibberish(self.rng), self.p(HUH_SAY)

    def search(self):
        self.exact = True
        if self.rng.random() < 0.4:
            return self.search_followable()
        u, query, result = search_case(self.rng)
        r = self.rng.random()
        if r < 0.06:
            return u, f"search: {query}\nresult: nothing found.\nblip: {self.p(NO_RESULT)}"
        if r < 0.1:
            return u, f"search: {query}\nresult: search is off.\nblip: {self.p(SEARCH_OFF)}"
        shown = result
        if self.rng.random() < 0.25:  # sometimes a second sentence follows: answer with the first
            _, _, extra = search_case(self.rng)
            shown = result + " " + extra
        return u, f"search: {query}\nresult: {shown}\nblip: {self.p(SEARCH_SAY)}{result}"

    def search_followable(self):
        """A capital or a person, remembered so the next turn can ask about it."""
        nm = lambda: random_name(self.rng)
        if self.rng.random() < 0.5:
            place, city = nm(), nm()
            self.last_topic = ("capital", place)
            u = self.p(["what is the capital of {x}", "what's the capital of {x}", "capital of {x}"]).format(x=place)
            r = self.p([f"the capital of {place} is {city}.", f"{city} is the capital and largest city of {place}."])
            q = f"capital of {place}"
        else:
            person = f"{nm()} {nm()}"
            self.last_topic = ("person", person)
            u = self.p(["who is {x}", "who was {x}", "tell me about {x}", "who's {x}"]).format(x=person)
            r = f"{person} is a {self.p(NATIONS)} {self.p(JOBS)} known for {self.p(KNOWN_FOR)}."
            q = person
        self.pending = "search_more" if self.rng.random() < 0.7 else None
        return u, f"search: {q}\nresult: {r}\nblip: {self.p(SEARCH_SAY)}{r}"

    def search_more(self):
        """'and of japan?' -> search: capital of japan; 'when was he born?' -> search: <person> born."""
        self.exact = True
        kind, x = self.last_topic
        nm = lambda: random_name(self.rng)
        if kind == "capital":
            other, city = nm(), nm()
            u = self.p(["and of {x}?", "what about {x}?", "and {x}?", "how about {x}?", "and the capital of {x}?"]).format(x=other)
            q, r = f"capital of {other}", self.p([f"the capital of {other} is {city}.", f"{city} is the capital of {other}."])
            self.last_topic = ("capital", other)
            self.pending = "search_more" if self.rng.random() < 0.3 else None
        else:
            he = self.p(["he", "she", "they"])
            k = self.rng.random()
            if k < 0.4:
                u = self.p([f"when was {he} born?", f"what year was {he} born?"])
                q, r = f"{x} born", f"{x} was born in {self.rng.randint(1800, 2005)} in {nm()}."
            elif k < 0.7:
                u = self.p([f"where is {he} from?", f"where was {he} born?"])
                q, r = f"{x} from", f"{x} was born in {nm()}, a {self.p(PLACE_KIND)} in {self.p(REGION)} {nm()}."
            else:
                u = self.p([f"what is {he} famous for?", f"why is {he} famous?", "tell me more", f"what did {he} do?"])
                q, r = f"{x} famous for", f"{x} is best known for {self.p(KNOWN_FOR)}."
        return u, f"search: {q}\nresult: {r}\nblip: {self.p(SEARCH_SAY)}{r}"

    # --- turn selection ---

    ANSWERS = {"mood": "mood", "name": "intro", "joke": "joke_answer", "hobby": "like", "talk": "talk",
               "vent": "vent", "food": "food", "color": "color", "pet": "pet_name", "slept": "slept", "laugh": "laugh", "how_was": "how_was",
               "math_more": "math_more", "search_more": "search_more"}

    def topic(self):
        # ask blip to recall the name / hobby after a random wait, so it learns to look far back
        if self.name and "my_name" not in self.told and self.turns - self.name_at >= self.name_wait:
            self.told.add("my_name")
            return self.my_name()
        if self.hobby and "my_hobby" not in self.told and self.turns - self.hobby_at >= self.hobby_wait:
            self.told.add("my_hobby")
            return self.my_hobby()
        weighted = [("intro", 10 if not self.name else 0), ("like", 5 if not self.hobby else 0), ("my_name", 3),
                    ("my_hobby", 2), ("bad_event", 9), ("good_event", 6), ("went", 2), ("how_are_you", 5), ("mood", 5), ("joke", 5), ("bot_name", 4), ("can_do", 3),
                    ("angry", 1), ("bored", 2), ("plans", 2), ("hungry", 2), ("color_q", 2), ("pet_have", 3),
                    ("greet", 2), ("morning", 1), ("thanks", 3), ("bye", 2), ("night", 1), ("unknown", 6), ("simple", 30), ("math", 22), ("search", 16), ("clock", 2), ("cant", 3), ("about", 2), ("huh", 2)]
        names, weights = zip(*weighted)
        return getattr(self, self.rng.choices(names, weights)[0])()

    def turn(self, first):
        self.turns += 1
        pending, self.pending = self.pending, None
        self.exact = False  # True when the user text holds a word blip must copy: no typos there
        if pending in ("math_more", "search_more"):  # tool follow-ups only make sense right after
            return getattr(self, pending)()
        if pending and self.rng.random() < (0.5 if pending == "laugh" else 0.85):
            fn = getattr(self, self.ANSWERS[pending])
            return fn(asked=True) if pending in ("name", "hobby") else fn()
        if first and self.rng.random() < 0.45:
            return self.greet() if self.rng.random() < 0.85 else self.morning()
        return self.topic()


def dialogue(rng):
    chat = Chat(rng)
    lines = [f"system: {SYSTEM}"]
    size = len(lines[0])
    turns = []
    for i in range(rng.choice([1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8])):
        user, bot = chat.turn(first=i == 0)
        user = style(rng, user, noisy=not chat.exact)
        add = len(user) + len(bot) + len("user: \nblip: \n")
        if size + add > MAX_CHARS:
            break
        turns.append((user, bot))
        size += add
    for k, (user, bot) in enumerate(turns):
        # the chat server drops the result lines of older lookups from the prompt: train on both views
        if k < len(turns) - 1 and "\nresult: " in bot and rng.random() < 0.5:
            bot = "\n".join(l for l in bot.split("\n") if not l.startswith("result: "))
        lines += [f"user: {user}", f"blip: {bot}"]
    return "\n".join(lines)


def main():
    rng = random.Random(0)
    dialogues = [dialogue(rng) for _ in range(80000)]
    open("data/chat.txt", "w").write("\n\n".join(dialogues) + "\n")
    turns = sum(d.count("\nuser: ") for d in dialogues)
    print(f"{len(dialogues)} dialogues, {turns} turns, longest {max(map(len, dialogues))} chars")


if __name__ == "__main__":
    main()

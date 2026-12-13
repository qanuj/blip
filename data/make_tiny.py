"""Build a tiny synthetic corpus (simple English sentences) for the 1K-param model.
Bigger models: point --data at any real .txt file instead."""
import random

random.seed(0)
who = ["the cat", "the dog", "a bird", "the fox", "my friend", "the girl", "the boy", "a frog"]
verb = ["sees", "likes", "eats", "finds", "wants", "chases", "hears", "makes"]
what = ["the ball", "a fish", "the sun", "a red hat", "the moon", "some cake", "a big tree", "the rain"]
end = [".", ".", ".", "!", "?"]
lines = []
for _ in range(6000):
    lines.append(f"{random.choice(who)} {random.choice(verb)} {random.choice(what)}{random.choice(end)}")
open("data/tiny.txt", "w").write("\n".join(lines) + "\n")
print(len(lines), "lines")

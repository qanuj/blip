"""Web search for blip: fetch a few results, pick the one short passage that best answers the query.

The model is tiny, so it does not read pages. It asks with a `search: <query>` line; this module
returns one short passage, which goes back to the model as a `result:` line for it to repeat.

Providers (stdlib only), first one configured wins; Wikipedia is also the fallback when it finds nothing:
- brave: Brave Search API, when BRAVE_API_KEY is set (environment or a git-ignored `.env` file).
- google: Google Programmable Search, when GOOGLE_API_KEY and GOOGLE_CSE_ID are set.
- wikipedia: Wikipedia search + page intros. No key needed.
"""
import html
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

# Wikimedia asks clients to identify themselves; set BLIP_SEARCH_UA to add your own contact or site.
DEFAULT_UA = "blip-chat/0.2 (local demo)"
TIMEOUT = 6
MAX_CHARS = 130  # passage length; the model's whole window is 448 chars

STOP = set("""a an the is are was were be been of in on at to for from by with about and or what whats who whos
where wheres when why how which do does did can could you tell me please search look up google find for
some any it its this that these those there their his her my your our i much many""".split())

# short forms that search engines (and Wikipedia above all) match to the wrong thing
ALIASES = [(r"\b(usa|u\.s\.a\.?|u\.s\.|america)\b", "united states"), (r"\b(uk|u\.k\.|britain)\b", "united kingdom"),
           (r"\buae\b", "united arab emirates")]


def _get(url, headers=None):
    ua = os.environ.get("BLIP_SEARCH_UA", DEFAULT_UA)  # read per call: chat.py may load .env after import
    req = urllib.request.Request(url, headers={"User-Agent": ua, **(headers or {})})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:  # rate limited: wait as asked (briefly) and try once more
            wait = int(e.headers.get("Retry-After") or 0) if e.code == 429 else 0
            if attempt or not 0 < wait <= 8:
                raise
            time.sleep(wait)


def _wikipedia(query, n=3):
    """One request: top search hits with their intro text."""
    q = urllib.parse.urlencode({"action": "query", "format": "json", "generator": "search", "gsrsearch": query,
                                "gsrlimit": n, "prop": "extracts|info", "exintro": 1, "explaintext": 1,
                                "exlimit": n, "inprop": "url", "redirects": 1})
    pages = _get(f"https://en.wikipedia.org/w/api.php?{q}").get("query", {}).get("pages", {})
    pages = sorted(pages.values(), key=lambda p: p.get("index", 99))
    return [(p["extract"], p.get("fullurl", "")) for p in pages if p.get("extract")]


def _strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s or ""))


def _brave(query, n=5):
    q = urllib.parse.urlencode({"q": query, "count": n, "extra_snippets": "true"})
    data = _get(f"https://api.search.brave.com/res/v1/web/search?{q}",
                {"Accept": "application/json", "X-Subscription-Token": os.environ["BRAVE_API_KEY"]})
    docs = []
    for r in data.get("web", {}).get("results", [])[:n]:
        text = " ".join(_strip_tags(x).strip().rstrip(".") + "." for x in [r.get("description")] + r.get("extra_snippets", []) if x)
        if text:
            docs.append((text, r.get("url", "")))
    return docs


def _google(query, n=3):
    q = urllib.parse.urlencode({"key": os.environ["GOOGLE_API_KEY"], "cx": os.environ["GOOGLE_CSE_ID"], "q": query, "num": n})
    items = _get(f"https://www.googleapis.com/customsearch/v1?{q}").get("items", [])
    return [(i.get("snippet", ""), i.get("link", "")) for i in items if i.get("snippet")]


def provider():
    if os.environ.get("BRAVE_API_KEY"):
        return "brave"
    if os.environ.get("GOOGLE_API_KEY") and os.environ.get("GOOGLE_CSE_ID"):
        return "google"
    return "wikipedia"


def clean(text, vocab):
    """Make text speakable by the model: lowercase, its own characters only, no brackets."""
    text = re.sub(r"[‐-―−]", "-", text)  # dashes before the ascii pass would drop them
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    for _ in range(3):
        text = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", "", text)
    text = text.lower().replace("%", " percent").replace("&", " and ").replace(";", ",")
    text = "".join(c if c in vocab else " " for c in text)
    text = re.sub(r"\s+([,.!?])", r"\1", re.sub(r"\s+", " ", text)).strip()
    return text


# question words that point at a kind of fact, and words a matching sentence tends to use
HINTS = {"tall": "height elevation high tall metres meters", "high": "height elevation high metres meters",
         "long": "length long km kilometres miles", "big": "area population large largest",
         "old": "born age founded", "people": "population inhabitants", "when": "born founded in year",
         "far": "distance km miles away"}


def content(text):
    """Content words in order (stop words removed)."""
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOP]


def query_words(query):
    ws = set(content(query))
    for k, extra in HINTS.items():
        if k in query.lower().split():
            ws |= set(extra.split())
    return ws


def score(query, sent):
    """Word overlap, plus a bonus for each pair of query words that appear side by side
    ("capital ... india" in "the capital of india"), which separates answers from mere mentions."""
    want, have = query_words(query), content(sent)
    pairs = set(zip(content(query), content(query)[1:]))
    return len(want & set(have)) + 1.5 * len(pairs & set(zip(have, have[1:])))


def shorten(sent, query):
    """Fit a long sentence into MAX_CHARS: keep its subject (first clause) and the clauses that match best."""
    if len(sent) <= MAX_CHARS:
        return sent
    cut = sent[:MAX_CHARS]
    stop = max(cut.rfind(", "), cut.rfind(": "))
    plain = (cut[:stop] if stop > MAX_CHARS * 0.6 else cut.rsplit(" ", 1)[0]).rstrip(",:- ") + "."
    parts = sent.rstrip(".").split(", ")
    if len(parts) < 2:
        return plain
    best = max(range(1, len(parts)), key=lambda i: (score(query, parts[i]), -i))
    joined = None
    for lo in range(best, 0, -1):  # widen backwards from the best clause while it fits
        text = ", ".join([parts[0]] + parts[lo:best + 1]) + "."
        if len(text) > MAX_CHARS:
            break
        joined = text
    return joined if joined and score(query, joined) >= score(query, plain) else plain


def best_sentence(query, docs, vocab):
    """Best-scoring passage; ties go to the earliest sentence of the earliest result."""
    best, best_score = None, 0.0
    for d, (text, url) in enumerate(docs):
        if "may refer to" in text[:200] or "may also refer to" in text[:200]:
            continue  # disambiguation page: a list, not an answer
        # a sentence ends before a capital letter or digit: "D.C. has" is not an end
        for k, sent in enumerate(re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)):
            sent = clean(sent, vocab)
            if len(sent) < 12:
                continue
            short = shorten(sent, query)
            s = score(query, short) - 0.3 * d - 0.1 * k
            if s > best_score:
                best, best_score = (short, url), s
    if not best:
        return None
    sent, url = best
    return (sent if sent[-1] in ".!?" else sent + "."), url


def entity(query):
    """'capital of india' -> 'india': the thing the question is about, for a second lookup."""
    m = re.search(r"\b(?:of|in|for)\s+(.+)$", query)
    return m.group(1).strip() if m else None


_cache = {}


def search(query, vocab):
    """Returns {"text", "url", "provider"} or None when nothing useful came back. Raises on network errors."""
    name = provider()
    q = query.strip().lower()
    for pat, rep in ALIASES:
        q = re.sub(pat, rep, q)
    key = (name, q)
    if key in _cache:
        return _cache[key]
    q2 = re.sub(r"^(how (tall|high|long|big|old|far)|how many people live in|who|what|where|when)\s+"
                r"((is|are|was|were|does|did)\s+)?(a |an |the )?", "", q)
    found, used = None, name
    if name == "brave":
        found = best_sentence(q, _brave(q), vocab)
    elif name == "google":
        found = best_sentence(q, _google(q), vocab)
    if not found:  # Wikipedia: the question, plus the thing it is about
        used = "wikipedia"
        docs = _wikipedia(q2 or q)
        ent = entity(q2 or q)
        if ent and ent != (q2 or q):
            seen = {u for _, u in docs}
            docs += [d for d in _wikipedia(ent, 2) if d[1] not in seen]
        found = best_sentence(q, docs, vocab)
    out = {"text": found[0], "url": found[1], "provider": used} if found else None
    _cache[key] = out
    return out

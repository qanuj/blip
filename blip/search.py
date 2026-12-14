"""Web search for blip: fetch a few results, pick the one short passage that best answers the query.

The model is tiny, so it does not read pages. It asks with a `search: <query>` line; this module
returns one short passage, which goes back to the model as a `result:` line for it to repeat.

Providers (stdlib only), first one configured wins; Wikipedia is also the fallback when it finds nothing:
- brave: Brave Search API, when BRAVE_API_KEY is set (environment or a git-ignored `.env` file).
- google: Google Programmable Search, when GOOGLE_API_KEY and GOOGLE_CSE_ID are set.
- duckduckgo: result snippets parsed from DuckDuckGo's lite HTML page. No key needed. The default.
- wikipedia: Wikipedia search + page intros. No key needed.
Set BLIP_SEARCH to one of these names to pick a provider by hand.
"""
import html
import json
import os
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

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


# question shapes search engines handle badly, rewritten to the words a good answer would contain
REWRITES = [
    (r"^(?:how far|what(?:'s| is) the distance) (?:is |from |between )?(.+?) (?:from|to|and) (.+?)$", r"distance from \1 to \2"),
    (r"^who (?:invented|created|discovered) (?:the |a |an )?(.+)$", r"\1 inventor"),
    (r"^who (?:founded|started) (?:the |a |an )?(.+)$", r"\1 founder"),
    (r"^who (?:runs|leads|heads|is the ceo of|is ceo of) (?:the )?(.+)$", r"\1 ceo"),
    (r"^who (?:owns) (?:the )?(.+)$", r"\1 owner"),
    (r"^(?:can you |could you |please )?(?:check|look up|lookup|search for|search|google|find)(?: out| me)? (?:about |on )?(.+)$", r"\1"),
]


def rewrite(q):
    for pat, rep in REWRITES:
        q2 = re.sub(pat, rep, q)
        if q2 != q:
            return q2.strip()
    return q


GAPS = {"en.wikipedia.org": 1.0}  # polite minimum seconds between requests to a host
_last = {}
_host_lock = threading.Lock()


def _space(url):
    host = urllib.parse.urlparse(url).netloc
    gap = GAPS.get(host)
    if gap:
        with _host_lock:
            wait = _last.get(host, 0) + gap - time.time()
            if wait > 0:
                time.sleep(wait)
            _last[host] = time.time()


def _get(url, headers=None):
    _space(url)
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


def _get_text(url):
    ua = os.environ.get("BLIP_SEARCH_UA", DEFAULT_UA)
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read().decode("utf-8", "replace")


DDG_PAUSE = 120  # seconds to skip DuckDuckGo after it answers with a bot check
DDG_GAP = 2.0  # at least this many seconds between DuckDuckGo requests, so quick questions don't trip its bot check
_ddg_paused_until = 0.0
_ddg_last = 0.0
_ddg_lock = threading.Lock()


def _duckduckgo(query, n=5):
    """Snippets from DuckDuckGo's lite page. If DuckDuckGo answers with a bot check instead of
    results, this returns nothing (and Wikipedia is used); it never tries to get past the check."""
    global _ddg_paused_until, _ddg_last
    if time.time() < _ddg_paused_until:
        return []
    with _ddg_lock:  # one request at a time, spaced out
        wait = _ddg_last + DDG_GAP - time.time()
        if wait > 0:
            time.sleep(wait)
        try:
            page = _get_text("https://lite.duckduckgo.com/lite/?" + urllib.parse.urlencode({"q": query}))
        finally:
            _ddg_last = time.time()
    if "result-snippet" not in page:  # a bot check, not results: leave DuckDuckGo alone for a while
        _ddg_paused_until = time.time() + DDG_PAUSE
        return []
    links = re.findall(r"<a[^>]*href=\"([^\"]+)\"[^>]*class='result-link'", page)
    snippets = re.findall(r"<td class='result-snippet'>(.*?)</td>", page, re.S)
    docs = []
    for href, snip in zip(links, snippets):
        target = urllib.parse.parse_qs(urllib.parse.urlparse(html.unescape(href)).query).get("uddg", [""])[0]
        if not target or "duckduckgo.com/y.js" in href:  # ads
            continue
        text = re.sub(r"\s+", " ", _strip_tags(snip)).strip()
        if text.endswith(("...", "\u2026")):  # cut-off snippet: keep its complete sentences only
            end = text.rfind(". ")
            text = text[:end + 1] if end > 0 else text.rstrip(".\u2026 ")
        if text:
            docs.append((text, target))
    return docs[:n]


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
    forced = os.environ.get("BLIP_SEARCH", "").lower()
    if forced in ("brave", "google", "duckduckgo", "wikipedia"):
        return forced
    if os.environ.get("BRAVE_API_KEY"):
        return "brave"
    if os.environ.get("GOOGLE_API_KEY") and os.environ.get("GOOGLE_CSE_ID"):
        return "google"
    return "duckduckgo"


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


def _norm(text):
    text = text.lower()
    for pat, rep in ALIASES:
        text = re.sub(pat, rep, text)
    return text


# irregular word forms a 5-letter stem can't join: "who wrote x" is answered by "x ... written by"
FORMS = {w: group.split()[0] for group in [
    "write wrote written writes writing writer author authored", "build built builds builder constructed",
    "make made makes maker", "sing sang sung sings singer", "draw drew drawn painter painted paint",
    "discover discovered discoverer discovery", "lead led leads leader", "begin began begun started",
    "die died dead death", "born birth", "win won wins winner", "speak spoke spoken language languages",
    "fly flew flown", "run ran runs ceo", "buy bought owns owned owner"] for w in group.split()}


def stems(text):
    """Crude stems of content words, with short forms expanded: invented/inventor -> 'inven'."""
    return {FORMS.get(w, w)[:5] for w in content(_norm(text))}


# words that say what kind of fact is wanted, not what it is about
INTENT = stems("distance far tall high long big old capital population people live inventor founder ceo owner "
               "height area born age year when")


# kinds of fact the rewrites ask for, and stems at least one of which a real answer uses
NEEDS = {"inven": {"inven"}, "found": {"found", "co-fo"}, "ceo": {"ceo", "chief", "execu", "presi", "head", "leads"},
         "owner": {"owner", "owned", "owns", "paren"}, "dista": {"dista", "km", "miles", "kilom", "away", "far"}}


def relevant(query, passage, subject=None):
    """Does the passage talk about what was asked? Catches results that merely share words.
    - it names the subject ("india" in "capital of india"), and for "x of y" the x too;
    - "y x" as a name ("usa capital", a mortgage firm) doesn't count as x of y;
    - a rewritten question ("telephone inventor") needs its kind of fact (invented, inventor...);
    - and it shares most of the topic words."""
    have = stems(passage)
    if subject:
        if not stems(subject) <= have:
            return False
        head = re.match(r"^(.*?)\s+(?:of|in|for)\s+" + re.escape(subject) + "$", query)
        if head:
            x, y, text = _norm(head.group(1)).split()[-1], re.escape(_norm(subject)), _norm(passage)
            if x[:5] not in have:
                return False
            if re.search(y + r"\s+" + re.escape(x), text) and not re.search(re.escape(x) + r"\b.{0,40}\b(of|in)\s+(the\s+)?" + y, text):
                return False
    for need, ok in NEEDS.items():
        if need in stems(query) and not ok & have:
            return False
    topic = stems(query) - INTENT or stems(query)
    return len(topic & have) >= -(-3 * len(topic) // 5)  # at least 60%, rounded up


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


def best_sentence(query, docs, vocab, subject=None):
    """Best-scoring relevant passage; ties go to the earliest sentence of the earliest result."""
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
            if not relevant(query, short, subject):
                continue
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
    return m.group(1).strip() if m and not query.startswith("distance") else None


CACHE_PATH = Path(os.environ.get("BLIP_SEARCH_CACHE", Path(__file__).resolve().parent.parent / ".search_cache.json"))
CACHE_DAYS = 7
_cache = {}  # (provider, query) -> result or None, this run
_disk = None  # query -> {"at", ...result}: answers found in the last CACHE_DAYS, kept across restarts
_disk_lock = threading.Lock()


def _disk_cache():
    global _disk
    if _disk is None:
        try:
            _disk = json.loads(CACHE_PATH.read_text())
        except (OSError, ValueError):
            _disk = {}
        cutoff = time.time() - CACHE_DAYS * 86400
        _disk = {k: v for k, v in _disk.items() if v.get("at", 0) > cutoff}
    return _disk


def _remember(q, out):
    with _disk_lock:
        _disk_cache()[q] = {**out, "at": time.time()}
        try:
            tmp = CACHE_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(_disk, indent=0))
            tmp.replace(CACHE_PATH)
        except OSError:
            pass  # a read-only folder just means no cache across restarts


def search(query, vocab):
    """Returns {"text", "url", "provider"} or None when nothing relevant came back."""
    name = provider()
    q = re.sub(r"^(what|who|where)'?s\b", r"\1 is", query.strip().lower().rstrip("?!. "))
    for pat, rep in ALIASES:
        q = re.sub(pat, rep, q)
    q = rewrite(q)
    key = (name, q)
    if key in _cache:
        return _cache[key]
    hit = _disk_cache().get(q)
    if hit:
        return {k: hit[k] for k in ("text", "url", "provider")}
    q2 = rewrite(re.sub(r"^(how (tall|high|long|big|old|far)|how many people live in|who|what|where|when)('?s)?\s+"
                        r"((is|are|was|were|does|did)\s+)?(a |an |the )?", "", q))
    subject = entity(q2 or q)
    found, used = None, name
    try:
        if name == "brave":
            found = best_sentence(q, _brave(q), vocab, subject)
        elif name == "google":
            found = best_sentence(q, _google(q), vocab, subject)
        elif name == "duckduckgo":
            found = best_sentence(q, _duckduckgo(q), vocab, subject)
    except (urllib.error.URLError, TimeoutError, KeyError):
        found = None  # blocked, down or misconfigured: Wikipedia below
    if not found:  # Wikipedia: the question, plus the thing it is about
        used = "wikipedia"
        docs = _wikipedia(q2 or q)
        if subject and subject != (q2 or q):
            seen = {u for _, u in docs}
            try:
                docs += [d for d in _wikipedia(subject, 2) if d[1] not in seen]
            except urllib.error.URLError:
                pass
        found = best_sentence(q, docs, vocab, subject)
    out = {"text": found[0], "url": found[1], "provider": used} if found else None
    _cache[key] = out
    if out:
        _remember(q, out)
    return out

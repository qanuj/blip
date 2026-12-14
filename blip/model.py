"""Tiny GPT-style decoder-only transformer. Same code scales from 1K to 1B+ params."""
import re
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 32
    block_size: int = 16   # context length (tokens)
    n_layer: int = 1
    n_head: int = 2
    n_embd: int = 8
    mlp_ratio: int = 2     # hidden = mlp_ratio * n_embd
    dropout: float = 0.0


# Presets. Each step ~1000x more params than the last.
PRESETS = {
    "1k":  dict(block_size=16,  n_layer=1,  n_head=2,  n_embd=8,    mlp_ratio=2),
    "chat": dict(block_size=384, n_layer=4, n_head=4, n_embd=128,  mlp_ratio=4),  # ~0.85M, conversations
    "chat-v1.1": dict(block_size=448, n_layer=4, n_head=4, n_embd=136, mlp_ratio=4),  # ~0.95M, friend-style chat
    "1m":  dict(block_size=128, n_layer=4,  n_head=4,  n_embd=144,  mlp_ratio=4),
    "1b":  dict(block_size=1024, n_layer=24, n_head=16, n_embd=1856, mlp_ratio=4),
}


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.n_head = c.n_head
        self.ln1 = nn.LayerNorm(c.n_embd)
        self.qkv = nn.Linear(c.n_embd, 3 * c.n_embd, bias=False)
        self.proj = nn.Linear(c.n_embd, c.n_embd, bias=False)
        self.ln2 = nn.LayerNorm(c.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(c.n_embd, c.mlp_ratio * c.n_embd, bias=False),
            nn.GELU(),
            nn.Linear(c.mlp_ratio * c.n_embd, c.n_embd, bias=False),
        )
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(y))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.n_embd)
        self.pos_emb = nn.Embedding(c.block_size, c.n_embd)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln_f = nn.LayerNorm(c.n_embd)
        # output head shares weights with token embedding (saves vocab*n_embd params)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.ln_f(x) @ self.tok_emb.weight.T
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss

    @torch.no_grad()
    def stream(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Yield one new token id at a time. top_k: only sample from the k most likely tokens."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.config.block_size:])
            logits = logits[:, -1] / max(temperature, 1e-3)
            if top_k:
                logits[logits < torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat([idx, nxt], dim=1)
            yield nxt.item()

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        new = list(self.stream(idx, max_new_tokens, temperature))
        return torch.cat([idx, torch.tensor([new], dtype=idx.dtype)], dim=1)


class CharModel:
    """Checkpoint + char tokenizer, ready for text in / text out."""

    def __init__(self, path):
        ck = torch.load(path, map_location="cpu")
        self.model = GPT(Config(**ck["config"]))
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.chars = ck["chars"]
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.system_prompt = ck.get("system_prompt")  # set for chat-trained checkpoints

    def clean(self, text):
        return "".join(c for c in text.lower() if c in self.stoi)

    def encode(self, text):
        ids = [self.stoi[c] for c in self.clean(text)]
        return torch.tensor([ids or [0]])

    def stream(self, prompt, max_new_tokens=200, temperature=0.8, top_k=None):
        for i in self.model.stream(self.encode(prompt), max_new_tokens, temperature, top_k):
            yield self.chars[i]

    # Bot replies that confirm a fact the user shared. The pair (user turn + this reply)
    # is pinned in the prompt so the fact survives long chats. Latest of each kind wins.
    FACTS = {
        "name": re.compile(r"(nice|happy|great|good) to meet you|what a nice name"),
        "hobby": re.compile(r"sounds fun!$|\? that's so cool!|i love that you like|is great! i wish i could try"),
    }

    # Pull the name back out of blip's greeting, so the pinned user turn can be rewritten
    # as a plain "my name is x" (a bare "i'm x" is easy to mix up with "i'm bored").
    NAME_IN_ACK = [re.compile(p) for p in (
        r"to meet you, ([a-z' ]{1,30}?)[!.]", r"^(?:hi|hello,?) ([a-z' ]{1,30}?)! (?:i'm happy|good to)",
        r"^([a-z' ]{1,30}?)! what a nice name")]

    PIN_AT = "late"  # "late": pinned facts sit just before the last exchange; "start": at the top
    REWRITE = True

    def chat_prompt(self, messages):
        """messages: [{"role": "user"|"blip", "content": str}, ...] ending with a user turn.
        Returns (prompt, dropped). When the chat is longer than the context window, the
        latest turns that told blip a fact (name, hobby) are kept and the rest of the
        space goes to the most recent turns; other old turns are dropped."""
        head = f"system: {self.system_prompt}\n"
        turns = [f"{m['role']}: {self.clean(m['content'].replace(chr(10), ' ')).strip()}\n" for m in messages]
        tail = "blip: "
        budget = self.model.config.block_size - len(head) - len(tail)
        if sum(map(len, turns)) <= budget:
            return head + "".join(turns) + tail, 0

        last = len(turns) - 1
        pins = []  # [(i_user, i_blip)], most important first
        for rx in self.FACTS.values():
            for i in range(last - 1, 0, -1):
                if (messages[i]["role"] == "blip" and messages[i - 1]["role"] == "user"
                        and rx.search(turns[i].strip())):
                    pins.append((i - 1, i))
                    if rx is self.FACTS["name"] and self.REWRITE:
                        ack = turns[i][len("blip: "):].strip()
                        for nx in self.NAME_IN_ACK:
                            found = nx.search(ack)
                            if found:
                                turns[i - 1] = f"user: my name is {found.group(1).strip()}\n"
                                break
                    break
        keep = {last}
        used = len(turns[last])
        for pair in pins:  # pin while there is room for the pair plus some recent talk
            size = sum(len(turns[i]) for i in pair if i not in keep)
            if used + size <= budget * 0.6:
                keep.update(pair)
                used += size
        pinned = sorted(keep - {last})
        recent = [last]
        for i in range(last - 1, -1, -1):  # fill the rest with the newest turns
            if i in keep:
                break  # reached the pinned turns: the recent run joins them
            if used + len(turns[i]) > budget:
                break
            recent.insert(0, i)
            used += len(turns[i])
        while len(recent) > 1 and turns[recent[0]].startswith("blip:"):  # a run opens with a user turn
            recent.pop(0)
        if recent[0] - 1 in keep:  # recent run touches the pins: plain chronological order
            kept = pinned + recent
        elif self.PIN_AT == "late" and len(recent) >= 3:
            kept = recent[:-3] + pinned + recent[-3:]  # facts right before the last exchange
        else:
            kept = pinned + recent
        out = [turns[i] for i in kept]
        if sum(map(len, out)) > budget:  # single very long message: keep its end
            out = ["user: " + turns[last][-(budget - len("user: ")):]]
            kept = [last]
        return head + "".join(out) + tail, len(turns) - len(kept)

    def reply(self, messages, max_new_tokens=200, temperature=0.8, top_k=None):
        """Yield the bot's reply one char at a time; stops at end of line."""
        prompt, _ = self.chat_prompt(messages)
        for ch in self.stream(prompt, max_new_tokens, temperature, top_k):
            if ch == "\n":
                return
            yield ch

"""Local tools blip can call by writing a line instead of answering:

    calc: 345 + 278      -> result: 623
    clock: now           -> result: tuesday, 15 december 2026, 3:05 pm

The model is far too small to do multi-digit arithmetic reliably, so it only has to turn the question
into an expression; the exact answer comes from here. Expressions are parsed with `ast` and only
numbers, + - * / %, powers and brackets are allowed: nothing is ever passed to eval().
"""
import ast
import datetime
import operator
import re

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.Mod: operator.mod, ast.Pow: operator.pow, ast.FloorDiv: operator.floordiv}
MAX_ABS = 10 ** 15  # bigger than this is not a friendly chat answer
MAX_POW = 12


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(b) > MAX_POW or abs(a) > 10 ** 6):
            raise ValueError("power too big")
        v = OPS[type(node.op)](a, b)
        if abs(v) > MAX_ABS:
            raise ValueError("too big")
        return v
    raise ValueError("not arithmetic")


def normalize(expr):
    """The way people (and blip) write sums -> Python syntax: 23 x 17, 15% of 200, 12 squared, 1,200."""
    e = expr.lower().strip().rstrip("?.!= ")
    e = re.sub(r"(?<=\d),(?=\d{3}\b)", "", e)  # 1,200 -> 1200
    e = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*", r"(\1/100)*", e)  # 15% of 200
    e = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", e)
    e = re.sub(r"(\d+(?:\.\d+)?)\s*squared", r"(\1**2)", e)
    e = re.sub(r"(\d+(?:\.\d+)?)\s*cubed", r"(\1**3)", e)
    e = re.sub(r"(?<=[\d)])\s*[x×]\s*(?=[\d(])", "*", e)
    e = e.replace("÷", "/").replace("^", "**")
    for word, op in (("plus", "+"), ("minus", "-"), ("times", "*"), ("divided by", "/")):
        e = e.replace(word, op)
    return e


def fmt(v):
    """623, -2, 3.4, 0.3333 (at most 4 decimals, no trailing zeros)."""
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError("not a number")
        v = round(v, 4)
        if v == int(v):
            v = int(v)
    s = str(v)
    return s if "e" not in s else f"{v:.4f}".rstrip("0").rstrip(".")


def calc(expr):
    """Returns the answer as text, or None if this isn't arithmetic we can do."""
    e = normalize(expr)
    if not e or not re.fullmatch(r"[\d\s.+\-*/%()]+", e):
        return None
    try:
        return fmt(_eval(ast.parse(e, mode="eval")))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError, RecursionError):
        return None


def clock(now=None):
    """Local date and time in blip's characters: 'tuesday, 15 december 2026, 3:05 pm'."""
    t = now or datetime.datetime.now()
    hour = t.hour % 12 or 12
    return f"{t.strftime('%A').lower()}, {t.day} {t.strftime('%B').lower()} {t.year}, {hour}:{t.minute:02d} {'am' if t.hour < 12 else 'pm'}"

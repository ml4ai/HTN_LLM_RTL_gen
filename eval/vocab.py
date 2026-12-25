#!/usr/bin/env python3
"""A vocabulary of facts, actions and templates, learned from reference
modules (HRL_notes.md 5.6). This file holds the machinery, which is written by
hand and carries no design knowledge: the step format, its renderer, and the
merge that turns steps into actions.

A step is a dict:

    kind      "write" (emits Verilog lines) or "decide" (records a choice, emits nothing)
    name      a short name
    template  the lines it emits, in order; a slot is written ⟨s0⟩, ⟨s1⟩, ...
              for an argument, ⟨s0#⟩ for the number it stands for, and
              ⟨s0#-1⟩ for one less
    needs     the facts that justify its arguments: [[predicate, arg, ...], ...]
    adds      the facts it adds for later steps
    says      one sentence saying what it does

A list of instantiated steps (no slots left) renders to the module by
appending each step's lines in order: nothing else is computed.

Generalizing a step makes every identifier or number in its template that is
an argument of one of its needed facts into a slot, numbered by first
appearance in the facts. Two steps are one action when their kind,
generalized template, and generalized needs and adds are identical. The slot
marker ⟨ ⟩ is used because braces, angle brackets and $ all mean something in
Verilog.

    python eval/vocab.py stage0          # the format and the merge on the 222 hand-written plans
    python eval/vocab.py stage1 build    # stage 1's requests; then generate (the model), then check
"""

import argparse
import collections
import itertools
import difflib
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "rtl_designs"))

L, R = "⟨", "⟩"
TOKEN = re.compile(r"(\d+)'([sS]?[bBdDhHoO])([0-9a-fA-F_xXzZ?]+)|[A-Za-z_][A-Za-z0-9_$]*|\d+")


# ---------------------------------------------------------------------------
# The format

def render(steps):
    """The module a list of instantiated steps comes to: their lines, appended in order."""
    lines = [line for s in steps for line in s["template"]]
    for line in lines:
        if L in line:
            raise ValueError(f"a slot is left unfilled: {line}")
    return "\n".join(lines) + "\n"


def numeric(atom):
    """The integer an atom stands for, or None: a plain number (4), or the
    domain's width and value objects (bits4, n4). A name with digits in it,
    such as a state S1, is not a number."""
    m = re.fullmatch(r"(?:bits|n)?(\d+)", str(atom))
    return int(m.group(1)) if m else None


LITERALS = False   # 5.11, addition (b): a number matching a fact may also stay a literal
_GEN_CACHE = {}


def generalizations(step, limit=64):
    """Every way of generalizing the step (generalizations_with). With LITERALS (5.11, addition (b)), also every
    way of keeping some of the numbers that match facts as literals, chosen per value, not per occurrence; the
    merge's max-count rule chooses among them as among ambiguous slots."""
    if not LITERALS:
        return generalizations_with(step, limit)
    k = json.dumps(step, sort_keys=True, ensure_ascii=False)
    if k in _GEN_CACHE:
        return _GEN_CACHE[k]
    fact_nums = {numeric(a) for f in step["needs"] for a in f[1:] if numeric(a) is not None}
    text_nums = {int(t) for line in step["template"] for t in re.findall(r"(?<![A-Za-z_$'0-9])\d+(?![A-Za-z_$])", line)}
    vals = sorted(fact_nums & text_nums)
    subsets = [frozenset(c) for n in range(len(vals) + 1) for c in itertools.combinations(vals, n)] \
        if len(vals) <= 4 else [frozenset()] + [frozenset([v]) for v in vals] + [frozenset(vals)]
    out, seen = [], set()
    for lit in subsets:
        for a, b in generalizations_with(step, limit, lit):
            kk = json.dumps([a, b], ensure_ascii=False)
            if kk not in seen:
                seen.add(kk)
                out.append((a, b))
    _GEN_CACHE[k] = out
    return out


def generalizations_with(step, limit=64, literal=frozenset()):
    """Every way of generalizing the step: a list of (action, binding).

    Each argument of each needed fact is its own slot, s0, s1, ... in order,
    so that two steps differing only in which arguments happen to be equal
    (a transition from a state to itself, or to another) can be one action.
    A value in the template that fills several slots could stand for any of
    them; each choice is one generalization, and the merge picks among them
    (merge). instantiate(action, binding) gives the step back for each."""
    binding, where = [], collections.defaultdict(list)
    lists = step.get("lists", {})                 # list slots (5.7): marker -> (values, separator)
    for fact in step["needs"]:
        for a in fact[1:]:
            where[a].append(f"s{len(binding)}")
            binding.append(list(lists[a][0]) if a in lists else a)
    # Numbers: a width object (bitsN) is a width, a value object (nN) a value, a plain number either.
    nums = {"w": collections.defaultdict(list), "v": collections.defaultdict(list)}
    for a, ss in where.items():
        v = numeric(a)
        if v is not None:
            for role in (("w",) if str(a).startswith("bits") else ("v",) if str(a).startswith("n") else ("w", "v")):
                nums[role][v] += ss
    def options(t, role="any"):
        """The slots an occurrence of token t could stand for, as (slot, suffix). The width of a sized
        literal (the 4 of 4'd9) can only be a width; its digits, if decimal, only a value; a plain number
        either, or one less than a width (the 3 of [3:0])."""
        if t.isdigit() and int(t) in literal:
            return []
        if role == "any" and t in where:
            return [(s, "") for s in where[t]]
        if t.isdigit():
            v = int(t)
            roles = {"w": ("w",), "v": ("v",), "any": ("v", "w")}[role]
            same = [(s, "#") for r in roles for s in nums[r].get(v, [])]
            less = [(s, "#-1") for s in nums["w"].get(v + 1, [])] if role == "any" else []
            return list(dict.fromkeys(same)) or less
        return []

    def parts(m):
        """The tokens of a match and their roles: a sized literal is its width and, if decimal, its value."""
        if m.group(1) is not None:
            return [(m.group(1), "w")] + ([(m.group(3), "v")] if m.group(2)[-1] in "dD" else [])
        return [(m.group(0), "any")]
    # Every occurrence of a value in the template, in order; each ambiguous one is chosen on its own, so that a
    # state that is both a case label and a transition's target can be a different slot in each place.
    occurrences = []

    def scan(m):
        for t, role in parts(m):
            occurrences.append(options(t, role))
        return m.group(0)
    for line in step["template"]:
        TOKEN.sub(scan, line)
    out = []
    for combo in _combos([o for o in occurrences if len(o) > 1], limit):
        picks = iter(combo)
        chosen = iter([None if len(o) < 2 else next(picks) for o in occurrences])

        def one(t, role):
            c, opts = next(chosen), options(t, role)
            if not opts:
                return t
            s, suffix = c or opts[0]
            return f"{L}{s}{suffix}{R}"

        def sub_token(m):
            if m.group(1) is not None:                     # a sized literal, 4'd9
                v = one(m.group(3), "v") if m.group(2)[-1] in "dD" else m.group(3)
                return f"{one(m.group(1), 'w')}'{m.group(2)}{v}"
            return one(m.group(0), "any")
        template = [TOKEN.sub(sub_token, line) for line in step["template"]]
        for marker, (_, sep) in lists.items():        # a list marker becomes its list slot, with its separator
            template = [line.replace(marker, f"{L}{where[marker][0]}*{sep}{R}") for line in template]
        for marker, value in step.get("exprs", {}).items():   # an expression marker becomes its fact's slot (5.7, Am. 3)
            template = [line.replace(marker, f"{L}{where[value][0]}{R}") for line in template]
        k = iter(range(len(binding)))
        needs = [[f[0]] + [f"{L}s{next(k)}{R}" for _ in f[1:]] for f in step["needs"]]
        adds = [[f[0]] + [f"{L}{where[a][0]}{R}" if a in where else a for a in f[1:]] for f in step["adds"]]
        out.append(({"kind": step["kind"], "template": template, "needs": needs, "adds": adds}, list(binding)))
    return out


def _combos(options, limit):
    combos = [[]]
    for opts in options:
        combos = [c + [o] for c in combos for o in opts][:limit]
    return combos


def generalize(step):
    """The step's first generalization: (action, binding)."""
    return generalizations(step)[0]


NORM = 0          # 5.10: the merge key's normal form: 0 as before; 1 lexical; 2 and slots; 3 and the equational theory


def key(action):
    """What two actions must share to be one: their kind, needs, adds, and template compared with each line's
    indentation stripped and runs of spaces collapsed, which behaviour does not depend on (5.6, Amendment 2).
    The action kept is the first step's, with its own spacing. With NORM >= 1, 5.10's normal forms (normal_key)."""
    if NORM >= 1:
        return normal_key(action, NORM)
    lines = [re.sub(r"\s+", " ", line).strip() for line in action["template"]]
    return json.dumps([action["kind"], lines, action["needs"], action["adds"]])


# ---------------------------------------------------------------------------
# 5.10: equivalence-aware merging. Normal forms of a template, written once, about Verilog, not about any design.

NTOK = re.compile(r"⟨[^⟩]*⟩|\d+'[sS]?[bBdDhHoO][0-9a-fA-F_xXzZ?]+|'[sS]?[bBdDhHoO]|[A-Za-z_][A-Za-z0-9_$]*|\$[A-Za-z_]\w*"
                  r"|\d+|===|!==|<=|>=|==|!=|&&|\|\||<<<|>>>|<<|>>|\+\+|--|\+:|-:|\S")   # longest operators first (5.14's fixes)
BINARY = {"&&", "||", "==", "!=", "===", "!==", "&", "|", "^", "<", ">", "<=", ">=", "+", "-", "*", "/", "%", "?", ":",
          "<<", ">>"}


def ntokens(lines):
    """The template's tokens, comments removed (they do not affect behaviour)."""
    text = re.sub(r"/\*.*?\*/", " ", "\n".join(lines), flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return NTOK.findall(text)


def detok(toks):
    """Tokens back to one line of Verilog: single spaces, none around a sized literal's base ('d)."""
    out = ""
    for t in toks:
        if out and not t.startswith("'") and not out.endswith("'") and not re.search(r"'[sS]?[bBdDhHoO]$", out):
            out += " "
        out += t
    return out


def _match(toks, i):
    """Index of the bracket that closes toks[i]."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    o, c, d = toks[i], pairs[toks[i]], 0
    for j in range(i, len(toks)):
        d += (toks[j] == o) - (toks[j] == c)
        if d == 0:
            return j
    return None


def lexical(toks):
    """Layer 1: parentheses around a whole right-hand side or a whole condition, and begin/end around one statement,
    removed."""
    toks = list(toks)
    changed = True
    while changed:
        changed = False
        for i, t in enumerate(toks):
            if t in ("=", "<=") and i + 1 < len(toks) and toks[i + 1] == "(":
                j = _match(toks, i + 1)
                if j is not None and j + 1 < len(toks) and toks[j + 1] == ";":
                    toks = toks[:i + 1] + toks[i + 2:j] + toks[j + 1:]
                    changed = True
                    break
            if t == "(" and i + 1 < len(toks) and toks[i + 1] == "(":
                j, k = _match(toks, i), _match(toks, i + 1)
                if j is not None and k is not None and k + 1 == j:
                    toks = toks[:i + 1] + toks[i + 2:k] + toks[j:]
                    changed = True
                    break
        if "begin" in toks:
            i = toks.index("begin")
            if "end" in toks[i:]:
                j = i + toks[i:].index("end")
                inner = toks[i + 1:j]
                if inner.count(";") == 1 and inner and inner[-1] == ";" and "begin" not in inner:
                    toks = toks[:i] + inner + toks[j + 1:]
                    changed = True
    return toks


def _lvalue_start(toks, i):
    """Start of the lvalue that ends just before toks[i]."""
    j = i - 1
    while j >= 0 and toks[j] == "]":
        k = j
        d = 0
        while k >= 0:
            d += (toks[k] == "]") - (toks[k] == "[")
            if d == 0:
                break
            k -= 1
        j = k - 1
    return j if j >= 0 and (re.match(r"[A-Za-z_⟨]", toks[j])) else None


def theory(toks):
    """Layer 3: a small equational theory, each rewrite keeping behaviour, applied to one normal form:
    x = c ? a : b;  ->  if (c) x = a; else x = b;      if (!c) A else B  ->  if (c) B else A
    the operands of == and != in a fixed order        parameter (in a module body) -> localparam"""
    toks = list(toks)
    for _ in range(50):
        changed = False
        # ternary assignment
        for i, t in enumerate(toks):
            if t not in ("=", "<="):
                continue
            st = _lvalue_start(toks, i)
            if st is None:
                continue
            if st > 0 and toks[st - 1] in ("assign", "wire", "logic", "reg", "localparam", "parameter", "integer", "]",
                                           "genvar", "bit", "int"):
                continue                                  # a continuous assignment or a declaration: no if there
            d, q, colon, semi = 0, None, None, None
            nest = 0
            for j in range(i + 1, len(toks)):
                x = toks[j]
                if x in "([{":
                    d += 1
                elif x in ")]}":
                    d -= 1
                elif d == 0 and x == "?":
                    if q is None:
                        q = j
                    else:
                        nest += 1
                elif d == 0 and x == ":" and q is not None:
                    if nest:
                        nest -= 1
                    elif colon is None:
                        colon = j
                elif d == 0 and x == ";":
                    semi = j
                    break
            if q is None or colon is None or semi is None:
                continue
            lhs, op = toks[st:i], t
            cond, a, b = toks[i + 1:q], toks[q + 1:colon], toks[colon + 1:semi]
            toks = toks[:st] + ["if", "("] + cond + [")"] + lhs + [op] + a + [";", "else"] + lhs + [op] + b + [";"] + toks[semi + 1:]
            changed = True
            break
        if changed:
            continue
        # if (!c) A else B  ->  if (c) B else A, for single statements and a negation of one operand
        for i in range(len(toks) - 3):
            if toks[i] == "if" and toks[i + 1] == "(" and toks[i + 2] == "!":
                j = _match(toks, i + 1)
                if j is None:
                    continue
                inner = toks[i + 3:j]
                if inner and inner[0] == "(" and _match(inner, 0) == len(inner) - 1:
                    inner = inner[1:-1]
                elif any(x in BINARY for x in inner):
                    continue
                if j + 1 >= len(toks) or toks[j + 1] in ("begin", "if"):
                    continue
                s1_end = j + 1 + toks[j + 1:].index(";") if ";" in toks[j + 1:] else None
                if s1_end is None or s1_end + 1 >= len(toks) or toks[s1_end + 1] != "else":
                    continue
                s2 = toks[s1_end + 2:]
                if not s2 or s2[0] in ("begin", "if") or ";" not in s2:
                    continue
                s2_end = s1_end + 2 + s2.index(";")
                a, b = toks[j + 1:s1_end + 1], toks[s1_end + 2:s2_end + 1]
                toks = toks[:i] + ["if", "("] + inner + [")"] + b + ["else"] + a + toks[s2_end + 1:]
                changed = True
                break
        if changed:
            continue
        break
    # == and != with single-token operands in a fixed order
    for i in range(1, len(toks) - 1):
        if toks[i] in ("==", "!=") and toks[i - 1] not in BINARY and toks[i + 1] not in BINARY:
            before = toks[i - 2] if i >= 2 else "("
            after = toks[i + 2] if i + 2 < len(toks) else ")"
            if before in ("(", "&&", "||", "?", ",", "=", "<=") and after in (")", "&&", "||", "?", ";", ","):
                a, b = toks[i - 1], toks[i + 1]
                if b < a:
                    toks[i - 1], toks[i + 1] = b, a
    if toks and toks[0] == "parameter" and "#" not in toks:
        toks[0] = "localparam"
    return toks


def normal_tokens(lines, layer):
    toks = ntokens(lines)
    if layer >= 1:
        toks = lexical(toks)
    if layer >= 3:
        toks = theory(toks)
    return toks


def normal_key(action, layer):
    """5.10's key. Layer 1: tokens. Layer 2: slots renumbered by first appearance in the template, and only the facts
    that bind a slot of the template, as a multiset of patterns. Layer 3: the equational theory first. A decision,
    which has no template, keeps all its facts, its slots numbered by first appearance in them (a correction, found
    in building 5.14: before it, every decision had the same key)."""
    toks = normal_tokens(action["template"], layer)
    if layer < 2:
        return json.dumps([action["kind"], toks, action["needs"], action["adds"]])
    ren = {}
    out = []
    for t in toks:
        m = re.fullmatch(r"⟨s(\d+)(.*)⟩", t)
        if m:
            ren.setdefault(m.group(1), str(len(ren)))
            t = f"⟨s{ren[m.group(1)]}{m.group(2)}⟩"
        out.append(t)
    if action["kind"] != "write":              # a decision writes no code: its facts are what it is (5.14's fix)
        for f in action["needs"] + action["adds"]:
            for a in f[1:]:
                m = re.fullmatch(r"⟨s(\d+)⟩", a) if isinstance(a, str) else None
                if m:
                    ren.setdefault(m.group(1), str(len(ren)))

    def pat(f):
        args = []
        for a in f[1:]:
            m = re.fullmatch(r"⟨s(\d+)⟩", a) if isinstance(a, str) else None
            args.append(f"⟨s{ren[m.group(1)]}⟩" if m and m.group(1) in ren else ("_" if m else a))
        return [f[0]] + args
    binding = lambda fs: sorted((pat(f) for f in fs if any(isinstance(a, str) and re.fullmatch(r"⟨s(\d+)⟩", a)
                                                          and re.fullmatch(r"⟨s(\d+)⟩", a).group(1) in ren for a in f[1:])),
                                key=json.dumps)
    return json.dumps([action["kind"], out, binding(action["needs"]), binding(action["adds"])])


def instantiate(action, binding):
    """The step an action comes to under a binding of its slots. ⟨s0⟩ is the
    argument itself; ⟨s0#⟩ the number it stands for, and ⟨s0#-1⟩ one less."""
    def fill_line(line):
        line = re.sub(L + r"s(\d+)\*([^" + R + r"]*)" + R, lambda m: m.group(2).join(binding[int(m.group(1))]), line)

        def one(m):
            v = binding[int(m.group(1))]
            if m.group(2) is None:
                return v
            return str(numeric(v) - (1 if m.group(3) else 0))
        return re.sub(L + r"s(\d+)(#(-1)?)?" + R, one, line)
    facts = lambda pats: [[f[0]] + [binding[int(a[2:-1])] if a.startswith(L) else a for a in f[1:]] for f in pats]
    return {"kind": action["kind"], "template": [fill_line(x) for x in action["template"]],
            "needs": facts(action["needs"]), "adds": facts(action["adds"])}


SEPARATORS = (", ", ",", " | ", " ")
DECL = re.compile(r"^\s*(?:reg|wire|logic|integer|genvar|localparam|parameter)\b(.*)$")


def listify(step):
    """The step with list slots (5.7): needed facts that repeat with one argument varying (port m clk, port m rst,
    port m q) become one fact whose varying argument is a list, wherever a line holds the values joined by a
    separator in that order ("clk, rst, q"). The joined text is replaced by a marker, which generalization turns
    into a list slot ⟨sK*, ⟩. A step with no such repeat is returned unchanged."""
    needs, lists, template = list(step["needs"]), dict(step.get("lists", {})), list(step["template"])
    groups = collections.defaultdict(list)
    for i, f in enumerate(needs):
        groups[(f[0], len(f))].append(i)
    drop = set()
    for (pred, n), idx in groups.items():
        if len(idx) < 2 or n < 2:
            continue
        facts = [needs[i] for i in idx]
        varying = [j for j in range(1, n) if len({f[j] for f in facts}) > 1]
        if len(varying) != 1:
            continue
        j = varying[0]
        values = [f[j] for f in facts]
        for sep in SEPARATORS:
            joined = sep.join(values)
            pat = re.compile(r"(?<![A-Za-z0-9_$])" + re.escape(joined) + r"(?![A-Za-z0-9_$])")
            if any(pat.search(line) for line in template):
                marker = f"{L}LIST{len(lists)}{R}"
                template = [pat.sub(marker, line) for line in template]
                lists[marker] = (values, sep)
                needs[idx[0]] = facts[0][:j] + [marker] + facts[0][j + 1:]
                drop |= set(idx[1:])
                break
    if not lists:
        return step
    return dict(step, needs=[f for i, f in enumerate(needs) if i not in drop], template=template, lists=lists)


def canonical(steps):
    """The steps with internal names made canonical (5.7): an identifier a step declares (reg, wire, logic,
    integer, genvar, localparam, parameter) that is not a design value is renamed by order of first declaration
    in the module, r0, r1, ... in its lines and its facts. Design values are the arguments of the design's facts
    (problem_facts). Returns (steps, the renaming)."""
    design = {a for f in problem_facts(steps) for a in f[1:]}
    order = []
    for s in steps:
        for line in s["template"]:
            m = DECL.match(line)
            if not m:
                continue
            body = re.sub(r"\[[^\]]*\]", " ", m.group(1))
            for part in body.split(","):
                part = part.split("=")[0].strip().rstrip(";").strip()
                names = re.findall(r"[A-Za-z_][A-Za-z0-9_$]*", part)
                names = [x for x in names if x not in KEYWORDS and x not in ("signed", "unsigned")]
                if names:
                    name = names[-1]
                    if name not in design and name not in order:
                        order.append(name)
    ren = {name: f"r{i}" for i, name in enumerate(order)}
    if not ren:
        return steps, ren
    pat = re.compile(r"(?<![A-Za-z0-9_$])(" + "|".join(map(re.escape, sorted(ren, key=len, reverse=True)))
                     + r")(?![A-Za-z0-9_$])")
    sub = lambda text: pat.sub(lambda m: ren[m.group(1)], text)
    out = [dict(s, template=[sub(x) for x in s["template"]],
                needs=[[f[0]] + [ren.get(a, a) for a in f[1:]] for f in s["needs"]],
                adds=[[f[0]] + [ren.get(a, a) for a in f[1:]] for f in s["adds"]]) for s in steps]
    return out, ren


EXPR = re.compile(r"[^A-Za-z0-9_$]")


def exprify(step):
    """The step with expression slots (5.7, Amendment 3): a fact argument that is an expression (any character
    other than letters, digits, _ and $) and appears verbatim in the step's lines, not inside a longer name, is
    replaced there by a marker, which generalization turns into that argument's slot. Longer expressions first."""
    values = sorted({a for f in step["needs"] for a in f[1:] if isinstance(a, str) and EXPR.search(a) and a.strip()
                     and L not in a and R not in a},       # a list slot's marker is not an expression
                    key=len, reverse=True)
    template, exprs = list(step["template"]), dict(step.get("exprs", {}))
    for v in values:
        pat = re.compile(r"(?<![A-Za-z0-9_$])" + re.escape(v) + r"(?![A-Za-z0-9_$])")
        if any(pat.search(line) for line in template):
            marker = f"{L}EXPR{len(exprs)}{R}"
            template = [pat.sub(lambda m: marker, line) for line in template]
            exprs[marker] = v
    return dict(step, template=template, exprs=exprs) if exprs else step


def expressed_lines(step):
    """A prepared step's lines with its list and expression markers filled back: the text it stands for."""
    lines = list(step["template"])
    for marker, (values, sep) in step.get("lists", {}).items():
        lines = [x.replace(marker, sep.join(values)) for x in lines]
    for marker, value in step.get("exprs", {}).items():
        lines = [x.replace(marker, value) for x in lines]
    return lines


def prepare(steps, names=False, lists=False, exprs=False):
    """A decomposition made ready for the merge, with 5.7's canonical names, list slots and expression slots
    (Amendment 3) as asked."""
    if names:
        steps, _ = canonical(steps)
    if lists:
        steps = [listify(s) for s in steps]
    if exprs:
        steps = [exprify(s) for s in steps]
    return steps


def merge(step_lists):
    """{action key: {"action", "uses": [(list index, step index)], "problems": set}} over all the lists.

    Deterministic, in two passes: count how many steps each candidate action
    could stand for, over every generalization of every step; then give each
    step the generalization whose action could stand for the most steps
    (ties broken by the action's key). So steps that differ only in which
    slot an ambiguous value fills come together."""
    cands = [[generalizations(s) for s in steps] for steps in step_lists]
    count = collections.Counter(key(a) for per in cands for gs in per for a in {key(a): a for a, _ in gs}.values()
                                for _ in [0])
    out = {}
    for i, steps in enumerate(step_lists):
        for j, s in enumerate(steps):
            a, _ = max(cands[i][j], key=lambda g: (count[key(g[0])], key(g[0])))
            k = key(a)
            e = out.setdefault(k, {"action": a, "uses": [], "problems": set(), "names": collections.Counter()})
            e["uses"].append((i, j))
            e["problems"].add(i)
            e["names"][s["name"]] += 1
    return out


# ---------------------------------------------------------------------------
# The hand-written plans in the step format (stage 0)

def owned_lines(renderings):
    """For the final rendering's lines, the index of the step that wrote
    each: a line a later step only changes stays the earlier step's.
    renderings[i] is the module after the first i steps."""
    owners, prev = [], []
    for i, cur in enumerate(renderings[1:]):
        if cur is None:
            continue
        new = []
        sm = difflib.SequenceMatcher(a=prev, b=cur, autojunk=False)
        for op, a0, a1, b0, b1 in sm.get_opcodes():
            if op == "equal":
                new += owners[a0:a1]
            elif op == "replace":
                old = owners[a0:a1]
                new += [old[k] if k < len(old) else i for k in range(b1 - b0)]
            elif op == "insert":
                new += [i] * (b1 - b0)
        owners, prev = new, cur
    return owners


def convert(family, case, ctx):
    """A hand-written plan in the step format: (steps, final module), or raises."""
    import learn_family as lf
    import plan_to_verilog
    import problem_compiler
    compiled, facts, _ = problem_compiler.compile_text(case["problem"])
    plan = lf.plan_fast(lf.DOMAIN, compiled)
    if not plan:
        raise ValueError("the full domain gives no plan")

    def rend(steps):
        try:
            return plan_to_verilog.render(steps).strip("\n").splitlines()
        except (SystemExit, Exception):
            return None
    renderings = [[]] + [rend(plan[:i]) for i in range(1, len(plan) + 1)]
    final = renderings[-1]
    owners = owned_lines(renderings)
    if len(owners) != len(final):
        raise ValueError("ownership lost track of the lines")
    steps = []
    for i, (name, args) in enumerate(plan):
        params, pre, effects = ctx["actions"][name]
        bind = dict(zip(params, args))
        parts = pre[1:] if pre[:1] == ["and"] else ([pre] if pre else [])
        needs = [[bind.get(x, x) for x in p] for p in parts if p and all(isinstance(x, str) for x in p)]
        adds = [[bind.get(x, x) for x in e] for e in effects if e and all(isinstance(x, str) for x in e)]
        params_names = [p[1:] for p in params]
        try:
            says = ctx["gloss"].get(name, name).format(**dict(zip(params_names, args)))
        except (KeyError, IndexError):
            says = ctx["gloss"].get(name, name)
        steps.append({"kind": "write" if name.startswith("write_") else "decide", "name": name,
                      "template": [final[k] for k in range(len(final)) if owners[k] == i],
                      "needs": needs, "adds": adds, "says": says, "args": args})
    return steps, final, owners


def cmd_stage0(args):
    import learn_family as lf
    import learn_ground as lg
    import rtl_eval
    _, tools = rtl_eval.load_config(os.path.join(HERE, "eval_config.json"))
    domain = open(lf.DOMAIN).read()
    ctx = {"actions": lg.action_forms(domain),
           "gloss": json.load(open(os.path.join(ROOT, "rtl_designs", "rtl_domain_gloss.json")))["actions"]}
    lists, rows = [], []
    for family in ("wrap_counter", "table_fsm", "mealy_detector"):
        train, held = lf.split(family)
        for case in train + held:
            row = {"family": family, "tag": case["tag"]}
            try:
                steps, final, owners = convert(family, case, ctx)
            except Exception as e:
                rows.append(dict(row, ok=False, why=f"convert: {e}"))
                continue
            text = render(steps)
            row["append_only"] = owners == sorted(owners)
            row["same_text"] = text == "\n".join(final) + "\n"
            wrong = lf.simulate(text, case["tb"], tools)
            row["passes"] = wrong is None
            # The merge must give each step back.
            row["round_trip"] = all(instantiate(a, b)["template"] == s["template"]
                                    for s in steps for a, b in generalizations(s))
            row["ok"] = row["same_text"] and row["passes"] and row["round_trip"]
            if not row["ok"]:
                row["why"] = (wrong or "")[:200]
            rows.append(row)
            lists.append(steps)
    vocab = merge(lists)
    hand_names = collections.Counter(s["name"] for steps in lists for s in steps)
    split_of = collections.Counter()
    for e in vocab.values():
        for n in e["names"]:
            split_of[n] += 1
    used2 = sum(1 for e in vocab.values() if len(e["problems"]) >= 2)
    summary = {
        "plans": len(rows), "converted": len(lists),
        "same_text": sum(r.get("same_text", False) for r in rows),
        "passes": sum(r.get("passes", False) for r in rows),
        "round_trip": sum(r.get("round_trip", False) for r in rows),
        "append_only": sum(r.get("append_only", False) for r in rows),
        "hand_actions_used": len(hand_names),
        "merged_actions": len(vocab), "merged_actions_used_by_2_or_more": used2,
        "most_split_hand_actions": split_of.most_common(12),
    }
    out = args.out or os.path.join(HERE, "runs", "vocab_stage0.json")
    json.dump({"summary": summary, "rows": rows,
               "vocabulary": [{"action": e["action"], "problems": len(e["problems"]), "names": dict(e["names"])}
                              for e in sorted(vocab.values(), key=lambda e: -len(e["problems"]))]},
              open(out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1))
    bad = [r for r in rows if not r.get("ok")]
    for r in bad[:10]:
        print("  NOT OK", r)
    print(f"-> {out}")


# ---------------------------------------------------------------------------
# Stage 1: the training references rewritten as steps (HRL_notes.md 5.6)

PROMPTS = os.path.join(HERE, "prompts")
STAGE1 = os.path.join(HERE, "runs", "vocab_stage1")
STAGE1_PROMPT = os.path.join(PROMPTS, "decompose_v1.txt")
PROPOSER = os.path.join("executor", "decompose_config.json")
SYSTEM = "You are a careful Verilog designer. You answer with JSON only."
SAMPLES = 5                                    # 5.6, choice 2
KEYWORDS = set("""module endmodule input output inout reg wire logic integer parameter localparam assign always
always_ff always_comb initial begin end if else case casez casex endcase default posedge negedge or and not
for while function endfunction task endtask signed unsigned genvar generate endgenerate""".split())


def training_problems():
    """[(bench, pid, family, problem, adapter)] of the training split, with the harness's config and tools."""
    import rtl_eval
    cfg, tools = rtl_eval.load_config(os.path.join(HERE, "eval_config.json"))
    split = json.load(open(os.path.join(HERE, "splits", "benchmark_split.json")))
    adapters, out = {}, []
    for p in split["train"]:
        ad = adapters.setdefault(p["bench"], rtl_eval.bench_adapter(cfg, p["bench"]))
        out.append((p["bench"], p["pid"], p["family"], ad.load(p["pid"]), ad))
    return out, cfg, tools


def fill(template, **parts):
    """The prompt with its {name} placeholders filled: plain replacement, since the prompt's example has braces."""
    for k, v in parts.items():
        template = template.replace("{" + k + "}", v)
    return template


def request_body(problem, prompt_path=STAGE1_PROMPT, **extra):
    tpl = open(prompt_path).read()
    user = fill(tpl, description=problem.extra["spec"].strip(), reference=problem.golden.strip(), **extra)
    return json.dumps({"system": SYSTEM, "user": user}, indent=1)


def parse_steps(reply):
    """The reply's list of steps, or raises ValueError saying why not."""
    text = reply.strip()
    m = re.search(r"```(?:json)?\s*(\[.*\])\s*```", text, re.S)
    if m:
        text = m.group(1)
    else:
        i, j = text.find("["), text.rfind("]")
        if i < 0 or j < i:
            raise ValueError("no JSON list in the reply")
        text = text[i:j + 1]
    try:
        steps = json.loads(text, strict=False)     # a raw tab copied from the reference is allowed (5.6, Amendment 1)
    except json.JSONDecodeError as e:
        raise ValueError(f"not JSON: {e}")
    if not isinstance(steps, list) or not steps:
        raise ValueError("not a non-empty list")
    out = []
    for k, st in enumerate(steps):
        if not isinstance(st, dict):
            raise ValueError(f"step {k + 1} is not an object")
        kind, lines = st.get("kind"), st.get("lines", [])
        needs, adds = st.get("needs", []), st.get("adds", [])
        if kind not in ("write", "decide"):
            raise ValueError(f"step {k + 1}: kind {kind!r}")
        if not isinstance(lines, list) or not all(isinstance(x, str) for x in lines):
            raise ValueError(f"step {k + 1}: lines is not a list of strings")
        if kind == "decide" and lines:
            raise ValueError(f"step {k + 1}: a decide step writes lines")
        if kind == "write" and not lines:
            raise ValueError(f"step {k + 1}: a write step writes nothing")
        for f in list(needs) + list(adds):
            if not (isinstance(f, list) and f and all(isinstance(x, (str, int)) for x in f)):
                raise ValueError(f"step {k + 1}: a fact is not a list of names: {f!r}")
        norm = lambda fs: [[str(x) for x in f] for f in fs]
        out.append({"kind": kind, "name": str(st.get("name", "")), "template": lines, "needs": norm(needs),
                    "adds": norm(adds), "says": str(st.get("says", ""))})
    return out


def unlisted(steps):
    """Steps whose lines use a value of the design that is not among their own needed facts: [(step, value)].
    The design's values are the arguments of the design's facts, those the steps need that no step added
    (problem_facts); a name the model chose and declared itself is not one (5.6, Amendment 1). An identifier
    in a step's lines that is a design value must be an argument of that step's own needs."""
    values = {a for f in problem_facts(steps) for a in f[1:]}
    bad = []
    for k, s in enumerate(steps):
        own = {a for f in s["needs"] for a in f[1:]}
        for line in s["template"]:
            for t in re.findall(r"[A-Za-z_][A-Za-z0-9_$]*", line):
                if t in values and t not in own and t not in KEYWORDS:
                    bad.append((k + 1, t))
    return bad


def problem_facts(steps):
    """The design's facts: what the steps need that no earlier step added."""
    added, out = set(), []
    for s in steps:
        for f in s["needs"]:
            if tuple(f) not in added and f not in out:
                out.append(f)
        added |= {tuple(f) for f in s["adds"]}
    return out


def complete(steps):
    """The steps with their facts completed by machinery (5.7, Amendment 1): for each identifier in a step's
    lines that is an argument of a design fact (problem_facts) and missing from the step's own facts, every
    design fact that names it is added to the step's needs, in the design facts' order."""
    design = problem_facts(steps)
    values = {a for f in design for a in f[1:]}
    out = []
    for s in steps:
        own = {a for f in s["needs"] for a in f[1:]}
        used = {t for line in s["template"] for t in re.findall(r"[A-Za-z_][A-Za-z0-9_$]*", line)}
        missing = (used & values) - own - KEYWORDS
        extra = [f for f in design if set(f[1:]) & missing and f not in s["needs"]]
        out.append(dict(s, needs=s["needs"] + extra) if extra else s)
    return out


COMPLETE = False                               # 5.7, Amendment 1: set by `stage1 check --complete`


def check_sample(reply, problem, ad, tools, cfg):
    """(stage reached, detail, steps): the stage is "pass" when every check holds."""
    import tempfile
    import checks
    try:
        steps = parse_steps(reply)
    except ValueError as e:
        return "parse", str(e), None
    if COMPLETE:
        steps = complete(steps)
    bad = unlisted(steps)
    if bad:
        return "unlisted", f"{len(bad)} uses of a design value not among the step's needs, first {bad[0]}", steps
    try:
        verilog = render(steps)
    except ValueError as e:
        return "render", str(e), steps
    with tempfile.TemporaryDirectory() as w:
        v = os.path.join(w, "steps.v")
        with open(v, "w") as f:
            f.write(verilog)
        ok, log = checks.syntax(v, w, tools, cfg["timeouts_s"])
        if not ok:
            return "syntax", " ".join(log.strip().splitlines()[-2:])[:200], steps
        with tempfile.TemporaryDirectory() as w2:
            passed, code, log = ad.functional(problem, v, w2, tools, cfg["timeouts_s"])
    if not passed:
        return "functional", f"code {code}", steps
    return "pass", "", steps


def use_version(version):
    """Point stage 1's paths at a prompt version: v1 (5.6) or v2 (5.7), each with its own run directory."""
    global STAGE1, STAGE1_PROMPT
    STAGE1 = os.path.join(HERE, "runs", "vocab_stage1" + ("" if version == "v1" else "_" + version))
    STAGE1_PROMPT = os.path.join(PROMPTS, f"decompose_{version}.txt")


def cmd_stage1(args):
    import rtl_eval
    import subprocess
    use_version(args.version)
    global COMPLETE
    COMPLETE = bool(getattr(args, "complete", False))
    probs, cfg, tools = training_problems()
    if args.only:
        probs = [p for p in probs if p[1] in args.only.split(",")]
    if args.action in ("build", "generate"):
        jobs = []
        for bench, pid, fam, problem, ad in probs:
            d = os.path.join(STAGE1, bench, pid)
            os.makedirs(d, exist_ok=True)
            body = request_body(problem, STAGE1_PROMPT)    # the version's prompt (a default argument would be v1's)
            req, gen = os.path.join(d, "request.json"), os.path.join(d, "gen.json")
            if not os.path.exists(req) or open(req).read() != body:
                if os.path.exists(gen):
                    sys.exit(f"error: {req} would change, and samples exist; move the run aside first")
                with open(req, "w") as f:
                    f.write(body)
            if os.path.exists(gen):
                g = json.load(open(gen))
                if g.get("n") == SAMPLES and g.get("request_sha256") == rtl_eval.sha256_file(req):
                    continue
            jobs.append({"request": req, "out_dir": d})
        os.makedirs(STAGE1, exist_ok=True)
        meta = {"protocol": "HRL_notes.md 5.6, stage 1", "prompt": os.path.relpath(STAGE1_PROMPT, ROOT),
                "prompt_sha256": rtl_eval.sha256_file(STAGE1_PROMPT), "config": PROPOSER,
                "config_sha256": rtl_eval.sha256_file(os.path.join(ROOT, PROPOSER)), "samples": SAMPLES,
                "problems": len(probs)}
        json.dump(meta, open(os.path.join(STAGE1, "run.json"), "w"), indent=1)
        print(f"{len(jobs)} requests to generate, {SAMPLES} samples each", flush=True)
        if args.action == "generate" and jobs:
            batch = os.path.join(STAGE1, "batch.json")
            json.dump(jobs, open(batch, "w"), indent=1)
            cmd = [os.path.join(ROOT, cfg["executor"]["binary"]), "--batch", batch, "--config",
                   os.path.join(ROOT, PROPOSER), "--n", str(SAMPLES)]
            if subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode != 0:
                sys.exit("error: the executor failed; rerun to resume")
        return
    rows = {}                                  # check: the first passing sample of each problem, in order
    for bench, pid, fam, problem, ad in probs:
        d = os.path.join(STAGE1, bench, pid)
        tried, kept = [], None
        for i in range(SAMPLES):
            path = os.path.join(d, f"sample_{i:02d}.response.txt")
            if not os.path.exists(path):
                break
            stage, detail, steps = check_sample(open(path, errors="replace").read(), problem, ad, tools, cfg)
            tried.append({"sample": i, "stage": stage, "detail": detail})
            if stage == "pass":
                kept = {"sample": i, "steps": steps, "facts": problem_facts(steps)}
                break
        rows[pid] = {"bench": bench, "family": fam, "tried": tried, "kept": kept}
        print(f"  {bench:16s} {pid:36s} {'kept sample ' + str(kept['sample']) if kept else 'none passed':16s}"
              f" {[t['stage'] for t in tried]}", flush=True)
    out = os.path.join(STAGE1, "stage1_completed.json" if COMPLETE else "stage1.json")
    json.dump(rows, open(out, "w"), indent=1, ensure_ascii=False)
    n = sum(1 for r in rows.values() if r["kept"])
    print(f"{n} of {len(rows)} training problems decomposed -> {out}")


MIN_PROBLEMS = 2                               # 5.6, choice 3: an action enters when two or more problems use it


def vocabulary(step_lists, min_problems=MIN_PROBLEMS):
    """(the merge of the lists, the keys of the actions used by at least min_problems lists)."""
    merged = merge(step_lists)
    return merged, {k for k, e in merged.items() if len(e["problems"]) >= min_problems}


def cmd_stage2(args):
    s1 = json.load(open(os.path.join(STAGE1, "stage1.json")))
    pids = [p for p, r in s1.items() if r["kept"]]
    lists = [s1[p]["kept"]["steps"] for p in pids]
    merged, vocab = vocabulary(lists)
    steps = sum(len(x) for x in lists)
    in_vocab = collections.Counter()           # per problem: its steps whose action is in the vocabulary
    for e in merged.values():
        if e["action"] and key(e["action"]) in vocab:
            for i, _ in e["uses"]:
                in_vocab[i] += 1
    per = {pids[i]: {"family": s1[pids[i]]["family"], "steps": len(lists[i]), "in_vocabulary": in_vocab[i]}
           for i in range(len(lists))}
    whole = [p for p, r in per.items() if r["in_vocabulary"] == r["steps"]]
    by_kind = collections.Counter(e["action"]["kind"] for k, e in merged.items() if k in vocab)
    summary = {"problems": len(lists), "steps": steps, "merged_actions": len(merged),
               "vocabulary": len(vocab), "vocabulary_by_kind": dict(by_kind),
               "used_once": sum(1 for e in merged.values() if len(e["problems"]) == 1),
               "steps_in_vocabulary": sum(in_vocab.values()),
               "problems_wholly_in_vocabulary": len(whole), "wholly": whole,
               "reuse": collections.Counter(len(e["problems"]) for e in merged.values()).most_common()}
    out = os.path.join(HERE, "runs", "vocab_stage2.json")
    json.dump({"summary": summary, "per_problem": per,
               "vocabulary": [{"action": e["action"], "problems": sorted(pids[i] for i in e["problems"]),
                               "names": dict(e["names"])}
                              for k, e in sorted(merged.items(), key=lambda kv: -len(kv[1]["problems"]))
                              if k in vocab]},
              open(out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "wholly"}, indent=1))
    for p, r in per.items():
        print(f"  {p:36s} {r['family']:8s} {r['in_vocabulary']:3d} of {r['steps']:3d} steps in the vocabulary")
    print(f"-> {out}")


# ---------------------------------------------------------------------------
# Stage 3: held-out coverage, the gate (HRL_notes.md 5.6)

STAGE3 = os.path.join(HERE, "runs", "vocab_stage3")
STAGE3_PROMPT = os.path.join(PROMPTS, "decompose_restricted_v1.txt")
FOLDS, FOLD_SEED_TEXT = 5, "HRL_notes 5.6 folds"


def folds(probs):
    """{pid: fold}: 5 folds over the training problems, stratified by family (4.4), by a fixed seed. Within each
    family, problems are sorted, shuffled, and dealt out in turn."""
    import random
    rng = random.Random(int.from_bytes(hashlib.sha256(FOLD_SEED_TEXT.encode()).digest()[:8], "big"))
    out, k = {}, 0
    for fam in sorted({p[2] for p in probs}):
        group = sorted((p[0], p[1]) for p in probs if p[2] == fam)
        rng.shuffle(group)
        for _, pid in group:
            out[pid] = k % FOLDS
            k += 1
    return out


def learned_vocabulary(s1, exclude_fold, fold_of):
    """[action] built from the stage-1 decompositions of the problems outside one fold."""
    pids = [p for p, r in s1.items() if r["kept"] and fold_of[p] != exclude_fold]
    merged, keep = vocabulary([s1[p]["kept"]["steps"] for p in pids])
    return [dict(e["action"], name=e["names"].most_common(1)[0][0]) for k, e in merged.items() if k in keep]


def hand_vocabulary():
    """[action]: stage 0's merge of the hand-written plans, the actions used by two or more (5.6, stage 3's
    baseline, fixed before any run)."""
    d = json.load(open(os.path.join(HERE, "runs", "vocab_stage0.json")))
    return [dict(v["action"], name=max(v["names"], key=v["names"].get)) for v in d["vocabulary"] if v["problems"] >= 2]


def vocabulary_text(actions):
    """The vocabulary as the restricted prompt lists it: one JSON object per kind of step, in a fixed order."""
    rows = sorted(actions, key=lambda a: (a["kind"], a["name"], key(a)))
    return "\n".join(json.dumps({"name": a["name"], "kind": a["kind"], "lines": a["template"], "needs": a["needs"],
                                 "adds": a["adds"]}, ensure_ascii=False) for a in rows)


def fits(steps, keys):
    """The steps (1-based) none of whose generalizations is an action of the vocabulary."""
    return [k + 1 for k, s in enumerate(steps) if not any(key(a) in keys for a, _ in generalizations(s))]


def cmd_stage3(args):
    import rtl_eval
    import subprocess
    probs, cfg, tools = training_problems()
    fold_of = folds(probs)
    s1 = json.load(open(os.path.join(STAGE1, "stage1.json")))
    hand = hand_vocabulary()
    vocabs = {("hand", f): hand for f in range(FOLDS)}
    for f in range(FOLDS):
        vocabs[("learned", f)] = learned_vocabulary(s1, f, fold_of)
    if args.only:
        probs = [p for p in probs if p[1] in args.only.split(",")]
    if args.action in ("build", "generate"):
        jobs = []
        for bench, pid, fam, problem, ad in probs:
            for cond in ("learned", "hand"):
                d = os.path.join(STAGE3, cond, bench, pid)
                os.makedirs(d, exist_ok=True)
                body = request_body(problem, STAGE3_PROMPT, vocabulary=vocabulary_text(vocabs[(cond, fold_of[pid])]))
                req, gen = os.path.join(d, "request.json"), os.path.join(d, "gen.json")
                if not os.path.exists(req) or open(req).read() != body:
                    if os.path.exists(gen):
                        sys.exit(f"error: {req} would change, and samples exist; move the run aside first")
                    with open(req, "w") as fh:
                        fh.write(body)
                if os.path.exists(gen):
                    g = json.load(open(gen))
                    if g.get("n") == SAMPLES and g.get("request_sha256") == rtl_eval.sha256_file(req):
                        continue
                jobs.append({"request": req, "out_dir": d})
        os.makedirs(STAGE3, exist_ok=True)
        meta = {"protocol": "HRL_notes.md 5.6, stage 3", "prompt": os.path.relpath(STAGE3_PROMPT, ROOT),
                "prompt_sha256": rtl_eval.sha256_file(STAGE3_PROMPT), "config": PROPOSER,
                "config_sha256": rtl_eval.sha256_file(os.path.join(ROOT, PROPOSER)), "samples": SAMPLES,
                "folds": fold_of, "vocabulary_sizes": {f"{c}/{f}": len(v) for (c, f), v in vocabs.items()}}
        json.dump(meta, open(os.path.join(STAGE3, "run.json"), "w"), indent=1)
        print(f"{len(jobs)} requests to generate, {SAMPLES} samples each; vocabulary sizes "
              f"{meta['vocabulary_sizes']}", flush=True)
        if args.action == "generate" and jobs:
            batch = os.path.join(STAGE3, "batch.json")
            json.dump(jobs, open(batch, "w"), indent=1)
            cmd = [os.path.join(ROOT, cfg["executor"]["binary"]), "--batch", batch, "--config",
                   os.path.join(ROOT, PROPOSER), "--n", str(SAMPLES)]
            if subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode != 0:
                sys.exit("error: the executor failed; rerun to resume")
        return
    rows = {}                                  # check
    for bench, pid, fam, problem, ad in probs:
        rows[pid] = {"bench": bench, "family": fam, "fold": fold_of[pid]}
        for cond in ("learned", "hand"):
            keys = {key(a) for a in vocabs[(cond, fold_of[pid])]}
            d = os.path.join(STAGE3, cond, bench, pid)
            tried, kept = [], None
            for i in range(SAMPLES):
                path = os.path.join(d, f"sample_{i:02d}.response.txt")
                if not os.path.exists(path):
                    break
                reply = open(path, errors="replace").read()
                try:
                    steps = parse_steps(reply)
                except ValueError as e:
                    stage = "declined" if re.fullmatch(r"\s*(```(json)?\s*)?\[\s*\]\s*(```)?\s*", reply) else "parse"
                    tried.append({"sample": i, "stage": stage, "detail": str(e)})
                    continue
                off = fits(steps, keys)
                if off:
                    tried.append({"sample": i, "stage": "off_vocabulary", "detail": f"{len(off)} steps fit no kind, first {off[0]}"})
                    continue
                stage, detail, _ = check_sample(reply, problem, ad, tools, cfg)
                tried.append({"sample": i, "stage": stage, "detail": detail})
                if stage == "pass":
                    kept = {"sample": i, "steps": steps}
                    break
            rows[pid][cond] = {"tried": [t["stage"] for t in tried], "covered": kept is not None, "kept": kept}
        print(f"  {bench:16s} {pid:36s} fold {fold_of[pid]}  learned {'COVERED' if rows[pid]['learned']['covered'] else '-':8s}"
              f" {rows[pid]['learned']['tried']}  hand {'COVERED' if rows[pid]['hand']['covered'] else '-':8s}"
              f" {rows[pid]['hand']['tried']}", flush=True)
    cov = {c: sum(r[c]["covered"] for r in rows.values()) for c in ("learned", "hand")}
    out = os.path.join(STAGE3, "stage3.json")
    json.dump({"coverage": cov, "problems": len(rows), "gate_passed": cov["learned"] > cov["hand"], "rows": rows},
              open(out, "w"), indent=1, ensure_ascii=False)
    print(f"held-out coverage: learned {cov['learned']} of {len(rows)}, hand-written {cov['hand']} of {len(rows)}; "
          f"gate {'PASSED' if cov['learned'] > cov['hand'] else 'NOT passed'} -> {out}")


# ---------------------------------------------------------------------------
# §5.7 (§5.6 v2): stage 0 v2, and coverage by membership

HAND_EXPRESSES = 20      # 5.7: the training problems written for the hand-written domain; none of the other 21


def expressed(steps):
    """The module a prepared decomposition comes to through its own actions: each step generalized and
    instantiated again, lists filled in. Checks that canonical names and list slots keep behaviour."""
    return render([dict(s, template=instantiate(*generalizations(s)[0])["template"]) for s in steps])


def membership(s1, fold_of, names, lists, exprs=False):
    """{pid: covered} for 5.7's stage 3 v2: a held-out problem is covered when every step of its own stage-1
    decomposition (prepared alike) is an instance of an action in the vocabulary built from the other folds.
    A problem with no decomposition is not covered."""
    prepared = {p: prepare(r["kept"]["steps"], names, lists, exprs) for p, r in s1.items() if r["kept"]}
    out = {}
    for f in range(FOLDS):
        _, keep = vocabulary([steps for p, steps in prepared.items() if fold_of[p] != f])
        for p in fold_of:
            if fold_of[p] == f:
                out[p] = p in prepared and not fits(prepared[p], keep)
    return out


def cmd_stage0v2(args):
    import learn_family as lf
    import learn_ground as lg
    import tempfile
    probs, cfg, tools = training_problems()
    report = {}
    # 1. The 222 hand-written plans, with canonical names and list slots, must still render and pass.
    ctx = {"actions": lg.action_forms(open(lf.DOMAIN).read()),
           "gloss": json.load(open(os.path.join(ROOT, "rtl_designs", "rtl_domain_gloss.json")))["actions"]}
    ok = total = 0
    for family in ("wrap_counter", "table_fsm", "mealy_detector"):
        train, held = lf.split(family)
        for case in train + held:
            steps, _, _ = convert(family, case, ctx)
            total += 1
            ok += lf.simulate(expressed(prepare(steps, True, True)), case["tb"], tools) is None
    report["hand_plans_pass_with_names_and_lists"] = f"{ok} of {total}"
    print("hand-written plans, with canonical names and list slots:", report["hand_plans_pass_with_names_and_lists"], flush=True)
    # 2. The 25 stage-1 v1 decompositions, with canonical names and list slots, must still pass their checks.
    s1 = json.load(open(os.path.join(STAGE1, "stage1.json")))
    by = {p[1]: p for p in probs}
    ok, bad = 0, []
    for pid, r in s1.items():
        if not r["kept"]:
            continue
        bench, _, fam, problem, ad = by[pid]
        with tempfile.TemporaryDirectory() as w:
            v = os.path.join(w, "steps.v")
            with open(v, "w") as fh:
                fh.write(expressed(prepare(r["kept"]["steps"], True, True)))
            with tempfile.TemporaryDirectory() as w2:
                passed, code, _ = ad.functional(problem, v, w2, tools, cfg["timeouts_s"])
        ok += passed
        if not passed:
            bad.append((pid, code))
    report["v1_decompositions_pass_with_names_and_lists"] = f"{ok} of {sum(1 for r in s1.values() if r['kept'])}"
    report["v1_not_passing"] = bad
    print("v1 decompositions, with canonical names and list slots:", report["v1_decompositions_pass_with_names_and_lists"], bad, flush=True)
    # 3. The v1 decompositions merged four ways, and their coverage by membership (a measurement, 5.7).
    fold_of = folds(probs)
    new = {p[1] for p in probs if not any(q["pid"] == p[1] and q["used"] for q in
                                          json.load(open(os.path.join(HERE, "splits", "benchmark_split.json")))["train"])}
    report["variants"] = {}
    for names, lists in ((False, False), (True, False), (False, True), (True, True)):
        prepared = [prepare(r["kept"]["steps"], names, lists) for r in s1.values() if r["kept"]]
        merged, keep = vocabulary(prepared)
        covered = membership(s1, fold_of, names, lists)
        in_vocab = sum(1 for steps in prepared for s in steps if not fits([s], keep))
        row = {"merged_actions": len(merged), "vocabulary": len(keep),
               "steps_in_vocabulary": f"{in_vocab} of {sum(len(x) for x in prepared)}",
               "wholly_in_vocabulary": sum(1 for steps in prepared if not fits(steps, keep)),
               "held_out_covered": sum(covered.values()),
               "held_out_covered_new": sum(v for p, v in covered.items() if p in new),
               "covered": sorted(p for p, v in covered.items() if v)}
        label = f"names={names}, lists={lists}"
        report["variants"][label] = row
        print(label, json.dumps(row), flush=True)
    out = os.path.join(HERE, "runs", "vocab_stage0v2.json")
    json.dump(report, open(out, "w"), indent=1)
    print(f"-> {out}")


def predicate_list(entries):
    """The prompt's list of predicates in use: one line each, name/arity and one fact as it was used."""
    if not entries:
        return "(none yet)"
    return "\n".join(f"- {e['name']}/{e['arity']}: {json.dumps(e['example'])}" for e in entries)


def grow(entries, steps):
    """The predicate list with the predicates of a kept decomposition added, in order of first use."""
    known = {(e["name"], e["arity"]) for e in entries}
    for s in steps:
        for f in s["needs"] + s["adds"]:
            k = (f[0], len(f) - 1)
            if k not in known:
                known.add(k)
                entries.append({"name": f[0], "arity": len(f) - 1, "example": f})
    return entries


def cmd_stage1seq(args):
    """5.7, Amendment 2: stage 1 v3, one problem at a time in a fixed order (family, benchmark, id), each prompt
    listing the predicates the earlier problems' kept decompositions used. Checked with facts completed
    (Amendment 1). Resumable: a problem already generated and checked is not done again."""
    import rtl_eval
    import subprocess
    global COMPLETE
    use_version(args.version)
    COMPLETE = True
    canonical = {}
    if args.version == "v4":                             # 5.9: the canonical modules of stage 1a, and their machines' facts
        canonical = json.load(open(os.path.join(HERE, "runs", "vocab_stage1a", "canonical.json")))
    probs, cfg, tools = training_problems()
    order = sorted(probs, key=lambda p: (p[2], p[0], p[1]))
    os.makedirs(STAGE1, exist_ok=True)
    out = os.path.join(STAGE1, "stage1_completed.json")
    rows = json.load(open(out)) if os.path.exists(out) else {}
    entries = []
    for bench, pid, fam, problem, ad in order:
        if pid in rows:                                   # done: rebuild the list as it stood after this problem
            if rows[pid]["kept"]:
                grow(entries, rows[pid]["kept"]["steps"])
            continue
        d = os.path.join(STAGE1, bench, pid)
        os.makedirs(d, exist_ok=True)
        if args.version == "v4":
            c = canonical.get(pid, {})
            if not c.get("module"):                       # no canonical module: not decomposed (5.9)
                rows[pid] = {"bench": bench, "family": fam, "tried": [], "kept": None, "predicates_listed": len(entries),
                             "skipped": "no canonical module"}
                json.dump(rows, open(out, "w"), indent=1, ensure_ascii=False)
                print(f"  {bench:16s} {pid:36s} skipped: no canonical module", flush=True)
                continue
            fsm = "\n".join(json.dumps(f) for f in c.get("facts", [])) or "(none: no state machine was read off this module)"
            body = json.dumps({"system": SYSTEM, "user": fill(open(STAGE1_PROMPT).read(),
                               description=problem.extra["spec"].strip(), reference=c["module"].strip(),
                               predicates=predicate_list(entries), fsm_facts=fsm)}, indent=1)
            problem = dict_problem(problem, c["module"])
        else:
            body = request_body(problem, STAGE1_PROMPT, predicates=predicate_list(entries))
        req, gen = os.path.join(d, "request.json"), os.path.join(d, "gen.json")
        if not os.path.exists(req) or open(req).read() != body:
            if os.path.exists(gen):
                sys.exit(f"error: {req} would change, and samples exist; move the run aside first")
            with open(req, "w") as fh:
                fh.write(body)
        if not (os.path.exists(gen) and json.load(open(gen)).get("request_sha256") == rtl_eval.sha256_file(req)):
            if args.dry_run:
                print(f"would generate {pid} with {len(entries)} predicates in the list")
                return
            batch = os.path.join(STAGE1, "batch.json")
            json.dump([{"request": req, "out_dir": d}], open(batch, "w"))
            cmd = [os.path.join(ROOT, cfg["executor"]["binary"]), "--batch", batch, "--config",
                   os.path.join(ROOT, PROPOSER), "--n", str(SAMPLES)]
            if subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode != 0:
                sys.exit("error: the executor failed; rerun to resume")
        tried, kept = [], None
        for i in range(SAMPLES):
            stage, detail, steps = check_sample(open(os.path.join(d, f"sample_{i:02d}.response.txt"), errors="replace").read(),
                                                problem, ad, tools, cfg)
            tried.append({"sample": i, "stage": stage, "detail": detail})
            if stage == "pass":
                kept = {"sample": i, "steps": steps, "facts": problem_facts(steps)}
                break
        rows[pid] = {"bench": bench, "family": fam, "tried": tried, "kept": kept, "predicates_listed": len(entries)}
        if kept:
            grow(entries, kept["steps"])
        json.dump(rows, open(out, "w"), indent=1, ensure_ascii=False)
        json.dump(entries, open(os.path.join(STAGE1, "predicates.json"), "w"), indent=1)
        print(f"  {bench:16s} {pid:36s} {'kept sample ' + str(kept['sample']) if kept else 'none passed':16s} "
              f"{[t['stage'] for t in tried]}  predicates now {len(entries)}", flush=True)
    print(f"{sum(1 for r in rows.values() if r['kept'])} of {len(rows)} decomposed; {len(entries)} predicates -> {out}")


STAGE1A = os.path.join(HERE, "runs", "vocab_stage1a")
CANONICAL_PROMPT = os.path.join(PROMPTS, "canonical_v2.txt")   # 5.9, Amendment 1 (v1 kept)
REPAIR_OUTPUTS = True                                            # 5.9, Amendment 2


def dict_problem(problem, module):
    """The problem with another module as its golden: what stage 1b checks a decomposition's module against is still
    the problem's own check; the golden is only what the model is shown."""
    import copy
    q = copy.copy(problem)
    q.golden = module
    return q


def repair_outputs(module):
    """5.9, Amendment 2: an output port the module assigns inside an always block, declared without reg or logic,
    is declared output logic. Changes no behaviour; it is the declaration the language needs. Handles ANSI ports
    (in the header) and port declarations in the body, one name or a list."""
    body_always = re.findall(r"\balways(?:_comb|_ff|_latch)?\b.*?(?=\balways(?:_comb|_ff|_latch)?\b|\bassign\b|\bendmodule\b)",
                             module, re.S)
    assigned = set()
    for blk in body_always:
        assigned |= set(re.findall(r"(?:^|[;\s(])([A-Za-z_][A-Za-z0-9_$]*)\s*(?:\[[^\]]*\]\s*)?(?:<=|=)(?!=)", blk))

    def fix(m):
        kind, rng, names = m.group(1), m.group(2) or "", m.group(3)
        if kind and kind.strip() in ("reg", "logic"):
            return m.group(0)
        listed = [n.strip() for n in names.split(",")]
        if not any(n in assigned for n in listed):
            return m.group(0)
        return f"output logic {rng}{names}"
    return re.sub(r"\boutput\s+(wire\s+|reg\s+|logic\s+)?(\[[^\]]*\]\s*)?([A-Za-z_][A-Za-z0-9_$]*(?:\s*,\s*(?!input\b|output\b|inout\b)[A-Za-z_][A-Za-z0-9_$]*)*)",
                  fix, module)


def check_rewrite(reply, problem, ad, tools, cfg, ref_machine):
    """(stage, detail, module, machine): a rewrite passes when it compiles, passes the problem's own check, and,
    where Yosys reads a state machine off the reference, Yosys reads the same machine off the rewrite (5.9)."""
    import benchmarks
    import checks
    import fsmfacts
    import tempfile
    module = benchmarks.RTLLM2.extract(reply, problem.top)
    if not module.strip():
        return "parse", "no module in the reply", None, None
    if REPAIR_OUTPUTS:
        module = repair_outputs(module)
    with tempfile.TemporaryDirectory() as w:
        v = os.path.join(w, "rewrite.v")
        open(v, "w").write(module)
        ok, log = checks.syntax(v, w, tools, cfg["timeouts_s"])
        if not ok:
            return "syntax", " ".join(log.strip().splitlines()[-2:])[:200], module, None
        with tempfile.TemporaryDirectory() as w2:
            passed, code, _ = ad.functional(problem, v, w2, tools, cfg["timeouts_s"])
    if not passed:
        return "functional", f"code {code}", module, None
    m = fsmfacts.machine(module, problem.top)
    if ref_machine is not None and not fsmfacts.same(ref_machine, m):
        return "machine", "Yosys does not read the same state machine off the rewrite", module, m
    return "pass", "", module, m


def cmd_stage1a(args):
    """5.9's stage 1a: each training reference rewritten in the style of canonical_v1.txt, 5 samples, the first
    that passes check_rewrite kept, with its machine's facts for stage 1b."""
    import rtl_eval
    import subprocess
    import fsmfacts
    probs, cfg, tools = training_problems()
    os.makedirs(STAGE1A, exist_ok=True)
    if args.action in ("build", "generate"):
        jobs = []
        for bench, pid, fam, problem, ad in probs:
            d = os.path.join(STAGE1A, bench, pid)
            os.makedirs(d, exist_ok=True)
            body = request_body(problem, CANONICAL_PROMPT)
            req, gen = os.path.join(d, "request.json"), os.path.join(d, "gen.json")
            if not os.path.exists(req) or open(req).read() != body:
                if os.path.exists(gen):
                    sys.exit(f"error: {req} would change, and samples exist; move the run aside first")
                open(req, "w").write(body)
            if os.path.exists(gen) and json.load(open(gen)).get("request_sha256") == rtl_eval.sha256_file(req):
                continue
            jobs.append({"request": req, "out_dir": d})
        json.dump({"protocol": "HRL_notes.md 5.9, stage 1a", "prompt": os.path.relpath(CANONICAL_PROMPT, ROOT),
                   "prompt_sha256": rtl_eval.sha256_file(CANONICAL_PROMPT), "config": PROPOSER, "samples": SAMPLES},
                  open(os.path.join(STAGE1A, "run.json"), "w"), indent=1)
        print(f"{len(jobs)} requests to generate, {SAMPLES} samples each", flush=True)
        if args.action == "generate" and jobs:
            batch = os.path.join(STAGE1A, "batch.json")
            json.dump(jobs, open(batch, "w"), indent=1)
            cmd = [os.path.join(ROOT, cfg["executor"]["binary"]), "--batch", batch, "--config",
                   os.path.join(ROOT, PROPOSER), "--n", str(SAMPLES)]
            if subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode != 0:
                sys.exit("error: the executor failed; rerun to resume")
        return
    rows = {}
    for bench, pid, fam, problem, ad in probs:
        ref_m = fsmfacts.machine(problem.golden, problem.top)
        ref_m = ref_m if ref_m and ref_m["clean"] else None
        tried, kept = [], None
        for i in range(SAMPLES):
            path = os.path.join(STAGE1A, bench, pid, f"sample_{i:02d}.response.txt")
            if not os.path.exists(path):
                break
            stage, detail, module, m = check_rewrite(open(path, errors="replace").read(), problem, ad, tools, cfg, ref_m)
            tried.append({"sample": i, "stage": stage, "detail": detail})
            if stage == "pass":
                kept = {"sample": i, "module": module, "facts": fsmfacts.facts(m), "machine": bool(m and m["clean"])}
                break
        rows[pid] = {"bench": bench, "family": fam, "tried": tried, "reference_machine": ref_m is not None,
                     "module": kept and kept["module"], "facts": kept["facts"] if kept else [],
                     "machine": bool(kept and kept["machine"]), "sample": kept and kept["sample"]}
        print(f"  {bench:16s} {pid:36s} {'kept sample ' + str(kept['sample']) if kept else 'none passed':16s} "
              f"{[t['stage'] for t in tried]}  ref machine {ref_m is not None}  rewrite machine {rows[pid]['machine']}",
              flush=True)
    json.dump(rows, open(os.path.join(STAGE1A, "canonical.json"), "w"), indent=1, ensure_ascii=False)
    n = sum(1 for r in rows.values() if r["module"])
    print(f"{n} of {len(rows)} rewritten; machines read off: reference {sum(r['reference_machine'] for r in rows.values())}, "
          f"rewrite {sum(r['machine'] for r in rows.values())}")


def cmd_eqmerge(args):
    """5.10: equivalence-aware merging, no model. For each set of completed decompositions and each layer of the
    merge key's normal form (0 as before; 1 lexical; 2 and slots; 3 and the theory), the vocabulary, held-out
    coverage by membership, the gate v2, and for each covered problem the written-out check: its module, written
    in the normal forms and filled with its own values, must pass the problem's own check."""
    global NORM
    import tempfile
    probs, cfg, tools = training_problems()
    by = {p[1]: p for p in probs}
    fold_of = folds(probs)
    split = json.load(open(os.path.join(HERE, "splits", "benchmark_split.json")))
    new = {p["pid"] for p in split["train"] if not p["used"]}
    third = -(-len(fold_of) // 3)
    sets = {"v3": "vocab_stage1_v3", "v1": "vocab_stage1", "v2": "vocab_stage1_v2", "v4 (5.9)": "vocab_stage1_v4",
            "v3 + feedback": "vocab_stage1_v3fb",                  # 5.7, Amendment 5
            "v5 + feedback": "vocab_stage1_v5fb"}                  # 5.7, Amendment 6
    report = {}
    for name, d in sets.items():
        s1 = json.load(open(os.path.join(HERE, "runs", d, "stage1_completed.json")))
        for layer in (0, 1, 2, 3):
            NORM = layer
            prepared = {p: prepare(r["kept"]["steps"], True, True, True) for p, r in s1.items() if r["kept"]}
            merged, keep = vocabulary(list(prepared.values()))
            covered = membership(s1, fold_of, True, True, True)
            cov = sorted(p for p, v in covered.items() if v)
            written = {}
            for p in cov:
                bench, _, fam, problem, ad = by[p]
                lines = []
                for st in prepared[p]:
                    a, b = generalizations(st)[0]
                    text = detok(normal_tokens(a["template"], layer)) if layer >= 1 else None
                    lines += instantiate(dict(a, template=[text]), b)["template"] if text is not None else instantiate(a, b)["template"]
                with tempfile.TemporaryDirectory() as w:
                    v = os.path.join(w, "m.v")
                    open(v, "w").write("\n".join(lines) + "\n")
                    with tempfile.TemporaryDirectory() as w2:
                        written[p] = ad.functional(problem, v, w2, tools, cfg["timeouts_s"])[0]
            passed = [p for p in cov if written[p]]
            row = {"decomposed": len(prepared), "merged_actions": len(merged), "vocabulary": len(keep),
                   "steps_in_vocabulary": f"{sum(1 for x in prepared.values() for st in x if not fits([st], keep))} of "
                                          f"{sum(len(x) for x in prepared.values())}",
                   "covered": cov, "covered_and_written_out_passes": passed,
                   "covered_new": sum(p in new for p in passed),
                   "gate_passed": sum(p in new for p in passed) >= 1 and len(passed) >= third}
            report[f"{name}, layer {layer}"] = row
            print(f"{name:9s} layer {layer}: vocabulary {row['vocabulary']:3d}, steps in it {row['steps_in_vocabulary']:>12s}, "
                  f"covered {len(cov)} (written out passes {len(passed)}, new {row['covered_new']}): {cov}  gate {row['gate_passed']}",
                  flush=True)
    NORM = 0
    out = os.path.join(HERE, "runs", "vocab_eqmerge.json")
    json.dump(report, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"-> {out}")


# ---------------------------------------------------------------------------
# 5.11: statement units, a whole-module normal form. The module a decomposition writes is split into statements by
# fixed rules; the units, not the model's steps, are merged.

UNIT_OPEN, UNIT_CLOSE = {"begin", "case", "casez", "casex", "fork"}, {"end", "endcase", "join"}
UNIT_ENDS = {";", "begin", "end", "endcase", "endmodule", "else", "join", "endgenerate", "endfunction", "endtask"}
UNIT_HEADS = {"always", "always_ff", "always_latch", "if", "case", "casez", "casex", "for", "while"}
GROUPS = False     # 5.11, addition (a): repeated-group list slots


def statement_units(toks):
    """[[token]]: a unit ends after ; begin end endcase endmodule else; after the closing parenthesis of an
    always @(...), if (...), case (...) header; and after a case label (A :)."""
    out, cur, depth, paren = [], [], 0, 0
    for i, t in enumerate(toks):
        cur.append(t)
        if t in ("(", "[", "{"):
            paren += 1
        elif t in (")", "]", "}"):
            paren -= 1
        depth += (t in UNIT_OPEN) - (t in UNIT_CLOSE)
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        cut = paren == 0 and t in UNIT_ENDS
        if paren == 0 and t == ")" and cur[0] in UNIT_HEADS and cur.count("(") == cur.count(")") and nxt != ";":
            cut = True
        if paren == 0 and t == ":" and depth > 0 and "?" not in cur and len(cur) <= 4:
            cut = True
        if cut:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def _item_pattern(item, names):
    """An item's shape: names that are fact arguments as N, numbers as #, the rest as written."""
    out = []
    for t in item:
        if t in names:
            out.append("N")
        elif re.fullmatch(r"\d+", t):
            out.append("#")
        elif re.fullmatch(r"\d+'[sS]?[bBdDhHoO][0-9a-fA-F_xXzZ?]+", t):
            out.append(re.sub(r"\d", "#", t))
        else:
            out.append(t)
    return out


DECL_WORDS = {"parameter", "localparam", "input", "output", "inout", "reg", "wire", "logic", "integer", "genvar",
              "signed", "unsigned"}


def group_lists(toks, names):
    """(tokens, {marker: (item texts, separator)}, {marker: pattern}): each comma-separated run of two or more items
    of one shape, at one bracket level, is replaced by a list marker (5.11, addition (a)). A first item's leading
    declaration words stay outside the run. An item must hold a name or a number."""
    toks, lists, pats = list(toks), {}, {}
    while True:
        found = None
        # regions: (start, end) token spans at one level: the whole unit, and the inside of each bracket pair
        regions = [(0, len(toks))]
        for i, t in enumerate(toks):
            if t in ("(", "{"):
                j = _match(toks, i)
                if j is not None:
                    regions.append((i + 1, j))
        for a, b in regions:
            items, start, d = [], a, 0
            for i in range(a, b):
                t = toks[i]
                d += (t in ("(", "[", "{")) - (t in (")", "]", "}"))
                if d == 0 and t == ",":
                    items.append((start, i))
                    start = i + 1
                elif d < 0:
                    break
            items.append((start, b))
            if len(items) < 2:
                continue
            # trim the first item's leading declaration words and the last item's trailing ; or )
            spans = []
            for k, (x, y) in enumerate(items):
                if k == 0:
                    while x < y and toks[x] in DECL_WORDS | {"module"} and y - x > 1:
                        if toks[x] == "module":
                            break
                        x += 1
                if k == len(items) - 1:
                    while y > x and toks[y - 1] in (";",):
                        y -= 1
                spans.append((x, y))
            shapes = [_item_pattern(toks[x:y], names) for x, y in spans]
            k = 0
            while k < len(spans):
                m = k
                while m + 1 < len(spans) and shapes[m + 1] == shapes[k]:
                    m += 1
                if m > k and ("N" in shapes[k] or any("#" in x for x in shapes[k])) \
                        and not any(L in t for x, y in spans[k:m + 1] for t in toks[x:y]):
                    found = (spans[k][0], spans[m][1], [detok(toks[x:y]) for x, y in spans[k:m + 1]], shapes[k])
                    break
                k = m + 1
            if found:
                break
        if not found:
            return toks, lists, pats
        x, y, values, shape = found
        marker = f"{L}GROUP{len(lists)}{R}"
        lists[marker] = (values, " , ")
        pats[marker] = " ".join(shape)
        toks = toks[:x] + [marker] + toks[y:]


def _norm_arg(a):
    """A fact argument as the unit text writes it: an expression re-spaced as tokens."""
    return detok(ntokens([a])) if isinstance(a, str) and EXPR.search(a) and L not in a else a


def units_of(steps):
    """5.11: a decomposition as statement units. Its write steps (internal names canonical) are rendered and split
    into statements; decide steps are kept. Each unit needs the decomposition's facts all of whose arguments
    appear in it (numbers matched as before), at least one of them a name; with GROUPS, a repeated group is a list
    slot, needed as one fact items:<shape>. Each unit then gets expression slots (5.7, Amendment 3)."""
    steps, _ = canonical(steps)
    facts = []
    for st in steps:
        for f in st["needs"] + st["adds"]:
            g = [f[0]] + [_norm_arg(a) for a in f[1:]]
            if g not in facts:
                facts.append(g)
    names = {a for f in facts for a in f[1:] if isinstance(a, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", a)}
    toks = ntokens([line for st in steps if st["kind"] == "write" for line in st["template"]])
    origin = [j for j, st in enumerate(steps) if st["kind"] == "write" for _ in ntokens(st["template"])]
    if len(origin) != len(toks):
        origin = [None] * len(toks)                     # a comment across steps: no origins (5.12's names)
    out = [st for st in steps if st["kind"] != "write"]
    at = 0
    for u in statement_units(toks):
        wrote = collections.Counter(origin[at:at + len(u)])
        at += len(u)
        by = [(steps[j]["name"], steps[j].get("says", ""), n) for j, n in wrote.items() if j is not None]
        lists, pats = {}, {}
        if GROUPS:
            u, lists, pats = group_lists(u, names)
        text = " " + detok(u) + " "
        here = set(u)

        def appears(a):
            if not isinstance(a, str):
                return False
            return a in here or (EXPR.search(a) is not None and f" {a} " in text)
        need = [f for f in facts if any(appears(a) for a in f[1:] if numeric(a) is None)
                and all(appears(a) or numeric(a) is not None for a in f[1:])]
        need += [["items:" + pats[m], m] for m in lists]
        st = {"kind": "write", "name": "unit", "template": [detok(u)], "needs": need, "adds": [], "says": ""}
        if lists:
            st["lists"] = lists
        st = exprify(st)
        st["by"] = by
        out.append(st)
    return out


# ---------------------------------------------------------------------------
# 5.12: methods over statement units. Units are parsed into blocks by Verilog's structure; each block's shape is a
# method; the module's top level is left free; repeats collapse into recursive methods; names from the model.

def block_tree(texts):
    """[unit text] -> [node]; a node is a unit index (a leaf) or (header index, [child nodes], closer index or None).
    A block is begin...end, case...endcase, module...endmodule, or a header (always @(...), if (...), else, for (...),
    a case label) with the one statement or block after it."""
    pos = 0

    def stmt():
        nonlocal pos
        i = pos
        t = texts[i]
        pos += 1
        w = t.split()
        closer = "end" if t.endswith("begin") else "endcase" if w and w[0] in ("case", "casez", "casex") \
            else "endmodule" if w and w[0] == "module" else None
        if closer:
            kids = []
            while pos < len(texts) and texts[pos] != closer:
                kids.append(stmt())
            c = pos if pos < len(texts) else None
            pos += 1
            return (i, kids, c)
        if w and (w[0] in ("always", "always_ff", "always_latch", "if", "for", "while", "else") or t.endswith(":")) \
                and not t.endswith(";") and pos < len(texts):
            return (i, [stmt()], None)
        return i
    out = []
    while pos < len(texts):
        out.append(stmt())
    return out


def expand(nodes):
    """The unit indices a tree comes to, in order: each block's header, its children, its closer."""
    out = []
    for n in nodes:
        if isinstance(n, int):
            out.append(n)
        else:
            out.append(n[0])
            out += expand(n[1])
            if n[2] is not None:
                out.append(n[2])
    return out


def block_shapes(nodes, keys, texts):
    """[(shape key, block's unit indices)] for each block below the module's top level: the header's action and its
    children's (a primitive's action, or a sub-block's task, its header's action), consecutive repeats as one
    repeated subtask (+)."""
    out = []

    def walk(n):
        if isinstance(n, int):
            return
        i, kids, _ = n
        syms = []
        for k in kids:
            sym = keys[k] if isinstance(k, int) else "task:" + keys[k[0]]
            if syms and syms[-1] in (sym, sym + "+"):
                syms[-1] = sym + "+"
            else:
                syms.append(sym)
        if not texts[i].startswith("module"):
            out.append((json.dumps([keys[i], syms], ensure_ascii=False), expand([n])))
        for k in kids:
            walk(k)
    for n in nodes:
        walk(n)
    return out


def unit_keys(units, keep):
    """Each unit's action key: a generalization in the vocabulary if any, else the merge's first."""
    out = []
    for u in units:
        ks = [key(a) for a, _ in generalizations(u)]
        out.append(next((k for k in ks if k in keep), ks[0]))
    return out


WORDS = "/usr/share/dict/words"     # 5.12, Amendment 1: macOS web2 (SHA-256 be41ad97963b...), English words left alone


def value_kinds(steps):
    """{design value: kind} (5.12, Amendment 1): the predicate of the first one-argument fact about it among the
    design's facts; else of the first fact with it as the first argument; else "value". A lowercase value that is an
    English word of two or more letters (in, out, state, reset) is not a value here, so that the sentence's own
    English is kept; a single letter (w, q) is."""
    global _ENGLISH
    if "_ENGLISH" not in globals():
        _ENGLISH = {w.strip() for w in open(WORDS) if w.strip().islower()}
    facts = problem_facts(canonical(steps)[0])
    out = {}
    for f in facts:
        if len(f) == 2 and isinstance(f[1], str):
            out.setdefault(f[1], f[0])
    for f in facts:
        if len(f) > 2 and isinstance(f[1], str):
            out.setdefault(f[1], f[0])
    for f in facts:
        for a in f[1:]:
            if isinstance(a, str) and a.strip() and numeric(a) is None:
                out.setdefault(a, "value")
    return {v: k for v, k in out.items() if not (v.islower() and len(v) > 1 and v in _ENGLISH) and numeric(v) is None}


def general_sentence(says, kinds):
    """A step's sentence with each design value replaced by ⟨its kind⟩, longer values first, whole words only."""
    for v in sorted(kinds, key=len, reverse=True):
        says = re.sub(r"(?<![A-Za-z0-9_$])" + re.escape(v) + r"(?![A-Za-z0-9_$])", f"{L}{kinds[v]}{R}", says)
    return says


def cmd_methods(args):
    """5.12: methods over statement units (stage 2b), no model. For each set (with 5.11's addition (a)), by the
    same 5 folds: the primitive vocabulary and the method vocabulary (block shapes used by two or more training
    problems) from four folds; for the held-out fold, the share of blocks whose shape is a method, the problems
    covered by primitives and methods, the gate v2, the written-out check (the module expanded from its block
    tree must pass the problem's own check), and the share of methods named from a model step. Reported too, not
    a gate: problems covered by primitives with up to k units outside the vocabulary."""
    global NORM, GROUPS, LITERALS
    import tempfile
    probs, cfg, tools = training_problems()
    by = {p[1]: p for p in probs}
    fold_of = folds(probs)
    split = json.load(open(os.path.join(HERE, "splits", "benchmark_split.json")))
    new = {p["pid"] for p in split["train"] if not p["used"]}
    third = -(-len(fold_of) // 3)
    sets = {"v3": "vocab_stage1_v3", "v1": "vocab_stage1", "v2": "vocab_stage1_v2", "v4 (5.9)": "vocab_stage1_v4",
            "v3 + feedback": "vocab_stage1_v3fb",                  # 5.7, Amendment 5
            "v5 + feedback": "vocab_stage1_v5fb"}                  # 5.7, Amendment 6
    NORM, GROUPS, LITERALS = 2, True, False
    _GEN_CACHE.clear()
    report = {}
    for name, d in sets.items():
        s1 = json.load(open(os.path.join(HERE, "runs", d, "stage1_completed.json")))
        writes = {p: [u for u in units_of(r["kept"]["steps"]) if u["kind"] == "write"] for p, r in s1.items() if r["kept"]}
        decides = {p: [u for u in units_of(r["kept"]["steps"]) if u["kind"] != "write"] for p, r in s1.items() if r["kept"]}
        rows, blocks_in, blocks_all, n_methods, n_named, examples = {}, 0, 0, [], [], []
        kinds = {p: value_kinds(r["kept"]["steps"]) for p, r in s1.items() if r["kept"]}
        name_spread, clean, leftover = [], [], {}
        for f in range(FOLDS):
            train = [p for p in writes if fold_of[p] != f]
            _, keep = vocabulary([writes[p] + decides[p] for p in train])
            used, names = collections.defaultdict(set), collections.defaultdict(collections.Counter)
            says = {}
            for p in train:
                texts = [u["template"][0] for u in writes[p]]
                ks = unit_keys(writes[p], keep)
                for sh, idx in block_shapes(block_tree(texts), ks, texts):
                    used[sh].add(p)
                    head = writes[p][idx[0]]["by"]          # 5.12, Amendment 1: the step that wrote the header
                    if head:
                        nm, sy, _ = max(head, key=lambda x: (x[2], x[0]))
                        names[sh][nm] += 1
                        says.setdefault((sh, nm), collections.Counter())[general_sentence(sy, kinds[p])] += 1
                        leftover[(sh, nm, general_sentence(sy, kinds[p]))] = any(
                            re.search(r"(?<![A-Za-z0-9_$])" + re.escape(v) + r"(?![A-Za-z0-9_$])",
                                      general_sentence(sy, kinds[p])) for v in kinds[p])
            methods = {sh for sh, ps in used.items() if len(ps) >= 2}
            n_methods.append(len(methods))
            n_named.append(sum(1 for sh in methods if names[sh]))
            for sh in methods:
                if names[sh]:
                    nm = names[sh].most_common(1)[0][0]
                    sent = says[(sh, nm)].most_common(1)[0][0]
                    name_spread.append(len(names[sh]))
                    clean.append(not leftover[(sh, nm, sent)])
                    if f == 0:
                        examples.append({"method": json.loads(sh), "problems": len(used[sh]), "name": nm,
                                         "names_seen": dict(names[sh]), "says": sent})
            for p in writes:
                if fold_of[p] != f:
                    continue
                texts = [u["template"][0] for u in writes[p]]
                ks = unit_keys(writes[p], keep)
                tree = block_tree(texts)
                assert expand(tree) == list(range(len(texts))), p
                shapes = block_shapes(tree, ks, texts)
                prim_off = len(fits(writes[p] + decides[p], keep))
                meth_off = sum(sh not in methods for sh, _ in shapes)
                blocks_in += len(shapes) - meth_off
                blocks_all += len(shapes)
                rows[p] = {"units_outside": prim_off, "blocks_outside": meth_off, "blocks": len(shapes)}
        prim = sorted(p for p, r in rows.items() if r["units_outside"] == 0)
        both = sorted(p for p, r in rows.items() if r["units_outside"] == 0 and r["blocks_outside"] == 0)
        written = {}
        for p in both:
            bench, _, fam, problem, ad = by[p]
            texts = [u["template"][0] for u in writes[p]]
            order = expand(block_tree(texts))
            lines = [instantiate(*generalizations(writes[p][j])[0])["template"][0] for j in order]
            with tempfile.TemporaryDirectory() as w:
                v = os.path.join(w, "m.v")
                open(v, "w").write("\n".join(lines) + "\n")
                with tempfile.TemporaryDirectory() as w2:
                    written[p] = ad.functional(problem, v, w2, tools, cfg["timeouts_s"])[0]
        passed = [p for p in both if written[p]]
        within = {k: sorted(p for p, r in rows.items() if r["units_outside"] <= k) for k in (1, 2, 3, 5)}
        row = {"decomposed": len(writes), "methods_per_fold": n_methods, "named_per_fold": n_named,
               "held_out_blocks_that_are_methods": f"{blocks_in} of {blocks_all}",
               "covered_by_primitives": prim, "covered_by_primitives_and_methods": both,
               "written_out_passes": passed, "covered_new": sorted(p for p in passed if p in new),
               "gate_passed": any(p in new for p in passed) and len(passed) >= third,
               "report_only_units_outside_at_most_k": {k: {"covered": len(v), "new": sum(p in new for p in v)}
                                                       for k, v in within.items()},
               "names": {"methods_named": len(name_spread),
                         "with_one_name_across_instances": sum(n == 1 for n in name_spread),
                         "mean_names_per_method": round(sum(name_spread) / max(1, len(name_spread)), 2),
                         "sentences_with_no_design_value_left": f"{sum(clean)} of {len(clean)}"},
               "methods_fold0": sorted(examples, key=lambda e: -e["problems"]), "per_problem": rows}
        report[name] = row
        print(f"{name:9s}: methods/fold {n_methods} (named {n_named}); held-out blocks that are methods {blocks_in} of "
              f"{blocks_all}; covered by primitives {len(prim)}, by primitives and methods {len(both)} "
              f"(written out passes {len(passed)}, new {len(row['covered_new'])}): {both}; gate {row['gate_passed']}; "
              f"k-table {row['report_only_units_outside_at_most_k']}; names {row['names']}", flush=True)
    NORM, GROUPS, LITERALS = 0, False, False
    out = os.path.join(HERE, "runs", "vocab_methods.json")
    json.dump(report, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"-> {out}")


def cmd_units(args):
    """5.11: statement units over the completed decompositions, no model. For each set and each configuration
    (units alone; with (a); with (a) and (b)), the vocabulary over units, held-out coverage by membership, the
    gate v2, and the written-out check: a covered problem's module, rebuilt from its units' actions, must pass the
    problem's own check."""
    global NORM, GROUPS, LITERALS
    import tempfile
    probs, cfg, tools = training_problems()
    by = {p[1]: p for p in probs}
    fold_of = folds(probs)
    split = json.load(open(os.path.join(HERE, "splits", "benchmark_split.json")))
    new = {p["pid"] for p in split["train"] if not p["used"]}
    third = -(-len(fold_of) // 3)
    sets = {"v3": "vocab_stage1_v3", "v1": "vocab_stage1", "v2": "vocab_stage1_v2", "v4 (5.9)": "vocab_stage1_v4",
            "v3 + feedback": "vocab_stage1_v3fb",                  # 5.7, Amendment 5
            "v5 + feedback": "vocab_stage1_v5fb"}                  # 5.7, Amendment 6
    configs = [("units alone", False, False), ("with (a)", True, False), ("with (a) and (b)", True, True)]
    NORM = 2
    report = {}
    for name, d in sets.items():
        s1 = json.load(open(os.path.join(HERE, "runs", d, "stage1_completed.json")))
        for cname, groups, literals in configs:
            GROUPS, LITERALS = groups, literals
            _GEN_CACHE.clear()
            prepared = {p: units_of(r["kept"]["steps"]) for p, r in s1.items() if r["kept"]}
            covered, near, inv, tot = [], {}, 0, 0
            for f in range(FOLDS):
                _, keep = vocabulary([u for p, u in prepared.items() if fold_of[p] != f])
                for p, u in prepared.items():
                    if fold_of[p] == f:
                        off = fits(u, keep)
                        tot += len(u)
                        inv += len(u) - len(off)
                        if off:
                            near[p] = len(off)
                        else:
                            covered.append(p)
            covered.sort()
            written = {}
            for p in covered:
                bench, _, fam, problem, ad = by[p]
                lines = [instantiate(*generalizations(u)[0])["template"][0] for u in prepared[p] if u["kind"] == "write"]
                with tempfile.TemporaryDirectory() as w:
                    v = os.path.join(w, "m.v")
                    open(v, "w").write("\n".join(lines) + "\n")
                    with tempfile.TemporaryDirectory() as w2:
                        written[p] = ad.functional(problem, v, w2, tools, cfg["timeouts_s"])[0]
            passed = [p for p in covered if written[p]]
            row = {"decomposed": len(prepared), "units_in_vocabulary": f"{inv} of {tot}", "covered": covered,
                   "covered_and_written_out_passes": passed, "covered_new": sorted(p for p in passed if p in new),
                   "within_2_units": sorted(p for p, n in near.items() if n <= 2),
                   "gate_passed": any(p in new for p in passed) and len(passed) >= third}
            report[f"{name}, {cname}"] = row
            print(f"{name:9s} {cname:17s}: units in vocabulary {row['units_in_vocabulary']:>12s}, covered {len(covered)} "
                  f"(written out passes {len(passed)}, new {len(row['covered_new'])}): {covered}; "
                  f"within 2: {len(row['within_2_units'])}; gate {row['gate_passed']}", flush=True)
    NORM, GROUPS, LITERALS = 0, False, False
    out = os.path.join(HERE, "runs", "vocab_units.json")
    json.dump(report, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"-> {out}")


# ---------------------------------------------------------------------------
# 5.7, Amendment 5: a feedback round for stage 1 (repair in training, 9.2 rule 12)

FEEDBACK_PROMPT = os.path.join(PROMPTS, "feedback_v1.txt")
OPENERS = ("begin", "case", "casez", "casex", "fork")
CLOSERS = ("end", "endcase", "join")


def block_trace(steps):
    """The block depth after each writing step, and what is wrong with it: [(step index, name, depth)], message
    or None. Depth counts begin/case/fork against end/endcase/join."""
    depth, trace, msg = 0, [], None
    for i, st in enumerate(steps):
        if st["kind"] != "write":
            continue
        toks = ntokens(st["template"])
        for t in toks:
            depth += (t in OPENERS) - (t in CLOSERS)
            if depth < 0 and msg is None:
                msg = (f"Step {i + 1} ({st['name']}) closes a block when no block is open: "
                       "it has one `end` or `endcase` too many, or an earlier step that should open a block does not.")
        trace.append((i + 1, st["name"], depth))
    if msg is None and depth > 0:
        msg = f"After the last step, {depth} block(s) are still open: a step that should close one is missing."
    return trace, msg


def findings(reply, problem, ad, tools, cfg):
    """(stage, the findings as text for the feedback prompt): what the check found, worked out by machinery: the
    stage, the checker's message without file paths, the step that wrote each line a compiler error names, the
    block depth step by step when blocks do not balance, and for a functional failure the first lines of the
    problem's own check's report (a training reference's check, read in training only)."""
    import tempfile
    import checks
    try:
        steps = parse_steps(reply)
    except ValueError as e:
        return "parse", f"The answer could not be read as a list of steps: {e}"
    if COMPLETE:
        steps = complete(steps)
    bad = unlisted(steps)
    if bad:
        return "unlisted", ("A step's lines use a design value that is not among that step's needs: "
                            + "; ".join(str(b) for b in bad[:5]))
    try:
        verilog = render(steps)
    except ValueError as e:
        return "render", f"The steps could not be rendered: {e}"
    owner = [i + 1 for i, st in enumerate(steps) for _ in st["template"]]
    out = []
    with tempfile.TemporaryDirectory() as w:
        v = os.path.join(w, "steps.v")
        open(v, "w").write(verilog)
        ok, log = checks.syntax(v, w, tools, cfg["timeouts_s"])
        if not ok:
            stage = "syntax"
            lines = [re.sub(r"\S*steps\.v:", "line ", x).strip() for x in log.strip().splitlines() if x.strip()][:12]
            out.append("The module does not compile. The compiler says:\n" + "\n".join("  " + x for x in lines))
            named = sorted({int(n) for n in re.findall(r"steps\.v:(\d+)", log)})
            for n in named[:6]:
                if 1 <= n <= len(owner):
                    k = owner[n - 1]
                    out.append(f"Line {n} (`{verilog.splitlines()[n - 1].strip()}`) is written by step {k} "
                               f"({steps[k - 1]['name']}).")
        else:
            with tempfile.TemporaryDirectory() as w2:
                passed, code, flog = ad.functional(problem, v, w2, tools, cfg["timeouts_s"])
            if passed:
                return "pass", ""
            stage = "functional"
            head = [x for x in (flog or "").strip().splitlines() if x.strip()][:15]
            out.append(f"The module compiles but fails the design's own check (code {code}). Its report begins:\n"
                       + "\n".join("  " + x[:160] for x in head))
    trace, msg = block_trace(steps)
    if msg:
        out.append("The blocks do not balance. " + msg + " The block depth after each writing step:\n"
                   + "\n".join(f"  step {i} {n}: depth {d}" for i, n, d in trace))
    return stage, "\n\n".join(out)


def convention_breaks(steps):
    """5.7, Amendment 6: the lines of a decomposition that break prompt v5's block conventions: a header (always,
    if, else, a case label) that does not end in begin, or an end that shares its line or its step with anything
    else. Measured, not enforced."""
    out = []
    for st in steps:
        if st["kind"] != "write":
            continue
        lines = [re.sub(r"\s+", " ", x).strip() for x in st["template"]]
        for t in lines:
            header = re.match(r"(always\b|always_ff\b|always_comb\b|if\s*\(|else\b|[A-Za-z0-9_'\[\]: ]+?:\s*$|[A-Za-z0-9_']+\s*:\s*begin)", t)
            if header and not t.endswith("begin") and not t.endswith(";") and not re.match(r"(default\s*)?:", t):
                out.append(t)
            elif re.match(r"(if\s*\(|else\b)", t) and t.endswith(";"):
                out.append(t)                             # a branch without begin and end
            elif re.match(r"end\b", t) and (t != "end" and not t.startswith("endcase") and not t.startswith("endmodule")):
                out.append(t)                             # end shares its line (end else begin)
            elif t == "end" and len(lines) > 1:
                out.append(t)                             # end shares its step
    return out


def cmd_stage1fb(args):
    """5.7, Amendment 5: a second pass after stage 1 v3 over the problems with no passing sample, in the same
    order. For each failing sample, in order, one feedback request (the original request with the current
    predicate list, the failing reply, the check's findings); one seeded sample each, with the proposer's
    configuration; each reply checked as a stage-1 sample, facts completed; the first that passes is kept and its
    predicates join the list. One round. Writes eval/runs/vocab_stage1_v3fb/ (pass 1's rows, and pass 2's)."""
    import rtl_eval
    import shutil
    import subprocess
    global COMPLETE
    use_version(args.version)
    COMPLETE = True
    probs, cfg, tools = training_problems()
    order = sorted(probs, key=lambda p: (p[2], p[0], p[1]))
    pass1 = json.load(open(os.path.join(STAGE1, "stage1_completed.json")))
    out_dir = os.path.join(HERE, "runs", f"vocab_stage1_{args.version}fb")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "stage1_completed.json")
    rows = json.load(open(out)) if os.path.exists(out) else {p: dict(r, **{"pass": 1}) for p, r in pass1.items()}
    entries = []
    for bench, pid, fam, problem, ad in order:            # pass 1's predicate list, as it ended
        if pass1[pid]["kept"]:
            grow(entries, pass1[pid]["kept"]["steps"])
    for bench, pid, fam, problem, ad in order:            # pass 2: the failed problems, in order
        if pass1[pid]["kept"]:
            continue
        if rows[pid].get("pass2_done"):
            if rows[pid]["kept"]:
                grow(entries, rows[pid]["kept"]["steps"])
            continue
        d1 = os.path.join(STAGE1, bench, pid)
        original = json.loads(request_body(problem, STAGE1_PROMPT, predicates=predicate_list(entries)))["user"]
        jobs, fb = [], []
        for t in pass1[pid]["tried"]:
            i = t["sample"]
            reply = open(os.path.join(d1, f"sample_{i:02d}.response.txt"), errors="replace").read()
            stage, text = findings(reply, problem, ad, tools, cfg)
            d = os.path.join(out_dir, bench, pid, f"feedback_{i:02d}")
            os.makedirs(d, exist_ok=True)
            body = json.dumps({"system": SYSTEM, "user": fill(open(FEEDBACK_PROMPT).read(), original=original,
                                                              reply=reply.strip(), findings=text)}, indent=1)
            req = os.path.join(d, "request.json")
            if os.path.exists(req) and open(req).read() != body and os.path.exists(os.path.join(d, "gen.json")):
                sys.exit(f"error: {req} would change, and its sample exists; move the run aside first")
            open(req, "w").write(body)
            fb.append({"sample": i, "found_at": stage, "dir": d})
            g = os.path.join(d, "gen.json")
            if not (os.path.exists(g) and json.load(open(g)).get("request_sha256") == rtl_eval.sha256_file(req)):
                jobs.append({"request": req, "out_dir": d})
        if args.dry_run:
            print(f"--- {pid}: {len(fb)} feedback requests; the first one's findings:\n"
                  + json.loads(open(os.path.join(fb[0]['dir'], 'request.json')).read())["user"].split("WHAT THE CHECK FOUND", 1)[1][:2500])
            return
        if jobs:
            batch = os.path.join(out_dir, "batch.json")
            json.dump(jobs, open(batch, "w"))
            cmd = [os.path.join(ROOT, cfg["executor"]["binary"]), "--batch", batch, "--config",
                   os.path.join(ROOT, PROPOSER), "--n", "1"]
            if subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode != 0:
                sys.exit("error: the executor failed; rerun to resume")
        tried, kept = [], None
        for f in fb:
            stage, detail, steps = check_sample(open(os.path.join(f["dir"], "sample_00.response.txt"),
                                                     errors="replace").read(), problem, ad, tools, cfg)
            tried.append({"feedback_on": f["sample"], "found_at": f["found_at"], "stage": stage, "detail": detail})
            if stage == "pass":
                kept = {"sample": f"feedback_{f['sample']:02d}", "steps": steps, "facts": problem_facts(steps)}
                break
        rows[pid] = dict(rows[pid], **{"pass2": tried, "pass2_done": True, "kept": kept, "pass": 2 if kept else None,
                                       "predicates_listed_pass2": len(entries)})
        if kept:
            grow(entries, kept["steps"])
        json.dump(rows, open(out, "w"), indent=1, ensure_ascii=False)
        json.dump(entries, open(os.path.join(out_dir, "predicates.json"), "w"), indent=1)
        print(f"  {bench:16s} {pid:36s} {'kept ' + kept['sample'] if kept else 'none passed':16s} "
              f"{[t['stage'] for t in tried]}  predicates now {len(entries)}", flush=True)
    n1 = sum(1 for p in pass1 if pass1[p]["kept"])
    n2 = sum(1 for r in rows.values() if r["kept"])
    print(f"pass 1 decomposed {n1} of {len(rows)}; with pass 2, {n2} -> {out}")


def cmd_stage23v2(args):
    """5.7's stages 2 and 3 v2, no model: the v2 decompositions merged with canonical names and list slots, and
    held-out coverage by membership, with the gate v2: at least one of the 21 training problems the hand-written
    domain cannot express, and at least a third of all 41."""
    use_version(args.version)
    probs, cfg, tools = training_problems()
    name = "stage1_completed.json" if args.complete else "stage1.json"
    s1 = json.load(open(os.path.join(STAGE1, name)))
    split = json.load(open(os.path.join(HERE, "splits", "benchmark_split.json")))
    new = {p["pid"] for p in split["train"] if not p["used"]}
    fold_of = folds(probs)
    prepared = {p: prepare(r["kept"]["steps"], True, True, args.exprs) for p, r in s1.items() if r["kept"]}
    round_trip = sum(1 for x in prepared.values() for st in x for a, b in generalizations(st)[:1]
                     if instantiate(a, b)["template"] != [line for line in
                                                          expressed_lines(st)])
    merged, keep = vocabulary(list(prepared.values()))
    covered = membership(s1, fold_of, True, True, args.exprs)
    n_cov, n_new = sum(covered.values()), sum(v for p, v in covered.items() if p in new)
    third = -(-len(fold_of) // 3)                  # at least a third of 41, rounded up: 14
    preds = collections.Counter(f[0] for steps in prepared.values() for s in steps for f in s["needs"])
    report = {"decomposed": len(prepared), "of": len(s1), "steps_not_round_tripping": round_trip,
              "stage2": {"steps": sum(len(x) for x in prepared.values()), "merged_actions": len(merged),
                         "vocabulary": len(keep),
                         "vocabulary_by_kind": dict(collections.Counter(merged[k]["action"]["kind"] for k in keep)),
                         "used_once": sum(1 for e in merged.values() if len(e["problems"]) == 1),
                         "steps_in_vocabulary": sum(1 for x in prepared.values() for s in x if not fits([s], keep)),
                         "wholly_in_vocabulary": sorted(p for p, x in prepared.items() if not fits(x, keep)),
                         "top_predicates": preds.most_common(15)},
              "stage3": {"held_out_covered": n_cov, "held_out_covered_new": n_new,
                         "covered": sorted(p for p, v in covered.items() if v),
                         "hand_written_expresses": HAND_EXPRESSES, "third_of_all": third,
                         "gate_passed": n_new >= 1 and n_cov >= third}}
    out = os.path.join(HERE, "runs", f"vocab_stage23v2_{args.version}{'_completed' if args.complete else ''}"
                                     f"{'_exprs' if args.exprs else ''}.json")
    json.dump(report, open(out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage0")
    s.add_argument("--out")
    s = sub.add_parser("stage1", help="the training references rewritten as steps")
    s.add_argument("action", choices=("build", "generate", "check"))
    s.add_argument("--only", help="comma-separated problem ids")
    s.add_argument("--version", choices=("v1", "v2"), default="v1", help="the prompt: v1 (5.6) or v2 (5.7)")
    s.add_argument("--complete", action="store_true", help="check with facts completed (5.7, Amendment 1)")
    sub.add_parser("stage2", help="the decomposed steps merged into a vocabulary")
    s = sub.add_parser("stage3", help="held-out coverage by cross-validation, learned against hand-written")
    s.add_argument("action", choices=("build", "generate", "check"))
    s.add_argument("--only", help="comma-separated problem ids")
    sub.add_parser("stage0v2", help="5.7's canonical names and list slots, checked, and the v1 steps re-merged")
    s = sub.add_parser("stage23v2", help="5.7's stages 2 and 3 v2 on stage-1 decompositions, and the gate v2")
    s.add_argument("--version", choices=("v1", "v2", "v3", "v4"), default="v2")
    s.add_argument("--complete", action="store_true", help="the decompositions checked with facts completed")
    s.add_argument("--exprs", action="store_true", help="expression slots in the merge (5.7, Amendment 3)")
    s = sub.add_parser("stage1seq", help="5.7, Amendment 2: stage 1 v3 (or 5.9's v4), in order, with a shared list of predicates")
    s.add_argument("--dry-run", action="store_true", help="build the first request to generate, and stop")
    s.add_argument("--version", choices=("v3", "v4", "v5"), default="v3", help="v5: 5.7 Amendment 6's conventions")
    fb = sub.add_parser("stage1fb", help="5.7 Amendment 5: a feedback round over stage 1's failed problems")
    fb.add_argument("--dry-run", action="store_true", help="write the first problem's requests and show its findings")
    fb.add_argument("--version", choices=("v3", "v5"), default="v3", help="the stage-1 run it follows")
    sub.add_parser("methods", help="5.12: methods over statement units (stage 2b), no model")
    sub.add_parser("units", help="5.11: statement units over the completed decompositions, no model")
    sub.add_parser("eqmerge", help="5.10: equivalence-aware merging over the completed decompositions, no model")
    s = sub.add_parser("stage1a", help="5.9: each training reference rewritten in one style, verified")
    s.add_argument("action", choices=("build", "generate", "check"))
    args = ap.parse_args()
    {"stage0": cmd_stage0, "stage1": cmd_stage1, "stage2": cmd_stage2, "stage3": cmd_stage3,
     "stage0v2": cmd_stage0v2, "stage23v2": cmd_stage23v2, "stage1seq": cmd_stage1seq,
     "stage1a": cmd_stage1a, "eqmerge": cmd_eqmerge, "units": cmd_units, "methods": cmd_methods, "stage1fb": cmd_stage1fb}[args.cmd](args)


if __name__ == "__main__":
    main()

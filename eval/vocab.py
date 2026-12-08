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


def generalizations(step, limit=64):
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


def key(action):
    """What two actions must share to be one: their kind, needs, adds, and template compared with each line's
    indentation stripped and runs of spaces collapsed, which behaviour does not depend on (5.6, Amendment 2).
    The action kept is the first step's, with its own spacing."""
    lines = [re.sub(r"\s+", " ", line).strip() for line in action["template"]]
    return json.dumps([action["kind"], lines, action["needs"], action["adds"]])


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


def prepare(steps, names=False, lists=False):
    """A decomposition made ready for the merge, with 5.7's canonical names and list slots as asked."""
    if names:
        steps, _ = canonical(steps)
    if lists:
        steps = [listify(s) for s in steps]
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


def check_sample(reply, problem, ad, tools, cfg):
    """(stage reached, detail, steps): the stage is "pass" when every check holds."""
    import tempfile
    import checks
    try:
        steps = parse_steps(reply)
    except ValueError as e:
        return "parse", str(e), None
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
    out = os.path.join(STAGE1, "stage1.json")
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


def membership(s1, fold_of, names, lists):
    """{pid: covered} for 5.7's stage 3 v2: a held-out problem is covered when every step of its own stage-1
    decomposition (prepared alike) is an instance of an action in the vocabulary built from the other folds.
    A problem with no decomposition is not covered."""
    prepared = {p: prepare(r["kept"]["steps"], names, lists) for p, r in s1.items() if r["kept"]}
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage0")
    s.add_argument("--out")
    s = sub.add_parser("stage1", help="the training references rewritten as steps")
    s.add_argument("action", choices=("build", "generate", "check"))
    s.add_argument("--only", help="comma-separated problem ids")
    s.add_argument("--version", choices=("v1", "v2"), default="v1", help="the prompt: v1 (5.6) or v2 (5.7)")
    sub.add_parser("stage2", help="the decomposed steps merged into a vocabulary")
    s = sub.add_parser("stage3", help="held-out coverage by cross-validation, learned against hand-written")
    s.add_argument("action", choices=("build", "generate", "check"))
    s.add_argument("--only", help="comma-separated problem ids")
    sub.add_parser("stage0v2", help="5.7's canonical names and list slots, checked, and the v1 steps re-merged")
    args = ap.parse_args()
    {"stage0": cmd_stage0, "stage1": cmd_stage1, "stage2": cmd_stage2, "stage3": cmd_stage3,
     "stage0v2": cmd_stage0v2}[args.cmd](args)


if __name__ == "__main__":
    main()

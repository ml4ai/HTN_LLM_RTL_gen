"""Stage 5's machinery (HRL_notes.md 5.14): the learned vocabulary's domain in HDDL, problems from facts, a
renderer, and menus over it. (Not learned_domain.py, which builds a domain from lifted methods, 8.6.16.)

The learned domain is the vocabulary of statement units (5.11, without group lists) built from the stage-1
decompositions (v3, completed) of a set of training problems, with 5.10's layer-2 key:

  - each vocabulary action is an HDDL action: its slots ?s0, ?s1, ... are its parameters (one type, obj), the facts
    that bind them its precondition, a decision's adds its effects; a writing action has no effect, and the menu
    rules order the code;
  - its name and sentence come from the model step that wrote its units (5.12, Amendment 1), numbered where two
    actions share a name; its Verilog is its own template, filled in (vocab.instantiate): no template is written
    by hand;
  - a predicate with more than one arity in the data is split by arity (state_1, state_2);
  - write_own_statement ?k is Amendment 4's statement of the model's own, with five objects own1 ... own5 for the
    cap; its text is kept beside the plan.

A problem is built from a set of facts: each value becomes an object. A name stays itself; a number written plainly
becomes dN, and anything else (an expression, a sized literal) eN, with a table from object to text for the
renderer.

    python eval/vocab_domain.py roundtrip     # checks 1 and 2 of 5.14
    python eval/vocab_domain.py walk          # check 3
"""

import argparse
import collections
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "rtl_designs"))

import vocab  # noqa: E402
import learn_steps  # noqa: E402

SOURCE = "vocab_stage1_v3"
OWN = 5                                          # Amendment 4: the cap on statements of the model's own
RUN = os.path.join(HERE, "runs", "vocab_domain")
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*$")
TYPE = "obj"


def setup():
    """The merge key and units as 5.14 uses them: layer 2, no group lists, no literal choice."""
    vocab.NORM, vocab.GROUPS, vocab.LITERALS = 2, False, False
    vocab._GEN_CACHE.clear()
    vocab.use_version("v3")


def load():
    setup()
    probs, cfg, tools = vocab.training_problems()
    fold_of = vocab.folds(probs)
    s1 = json.load(open(os.path.join(HERE, "runs", SOURCE, "stage1_completed.json")))
    units = {p: vocab.units_of(r["kept"]["steps"]) for p, r in s1.items() if r["kept"]}
    return probs, cfg, tools, fold_of, s1, units


def sanitize(name, prefix):
    n = re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_") or "step"
    if not n.startswith(prefix):
        n = prefix + re.sub(r"^(write|analyze|decide)_", "", n)
    return n


def canon(action, binding=None):
    """An action in the canonical form of 5.10's layer-2 key: (template with slots renumbered by first appearance,
    precondition facts, effect facts, values in parameter order). The parameters are the template's slots in order,
    then the other slot arguments of the binding facts, in the key's order of those facts. Every action with the
    same key comes to the same form, so one HDDL action serves all its instances."""
    ren = {}
    for line in action["template"]:
        for m in re.finditer(r"⟨s(\d+)", line):
            ren.setdefault(m.group(1), len(ren))
    if action["kind"] != "write":
        for f in action["needs"] + action["adds"]:
            for a in f[1:]:
                m = re.fullmatch(r"⟨s(\d+)⟩", str(a))
                if m:
                    ren.setdefault(m.group(1), len(ren))
    slot = lambda a: (re.fullmatch(r"⟨s(\d+)⟩", a).group(1) if isinstance(a, str) and re.fullmatch(r"⟨s(\d+)⟩", a)
                      else None)
    pat = lambda f: [f[0]] + [f"⟨s{ren[slot(a)]}⟩" if slot(a) in ren else ("_" if slot(a) else a) for a in f[1:]]
    bind = [f for f in action["needs"] if any(slot(a) in ren for a in f[1:])]
    bind.sort(key=lambda f: json.dumps(pat(f)))
    order = dict(ren)
    for f in bind:
        for a in f[1:]:
            if slot(a) is not None and slot(a) not in order:
                order[slot(a)] = len(order)
    rn = lambda f: [f[0]] + [f"⟨s{order[slot(a)]}⟩" if slot(a) is not None and slot(a) in order else a for a in f[1:]]
    template = [re.sub(r"⟨s(\d+)", lambda m: f"⟨s{order[m.group(1)]}", line) for line in action["template"]]
    adds = [rn(f) for f in action["adds"] if all(slot(a) is None or slot(a) in order for a in f[1:])]
    values = None
    if binding is not None:
        inv = {v: k for k, v in order.items()}
        values = [binding[int(inv[i])] for i in range(len(order))]
    return template, [rn(f) for f in bind], adds, values


class Domain:
    """The learned domain built from some problems' units: HDDL text, and for each action its template, kind,
    sentence and parameter count."""

    def __init__(self, units_by_pid, s1, min_problems=vocab.MIN_PROBLEMS):
        merged, keep = vocab.vocabulary(list(units_by_pid.values()), min_problems)
        pids = list(units_by_pid)
        kinds = {p: vocab.value_kinds(s1[p]["kept"]["steps"]) for p in pids}
        # Predicates and their arities, over the actions and every training fact, to split clashes by arity.
        arities = collections.defaultdict(set)
        for p in pids:
            for u in units_by_pid[p]:
                for f in u["needs"] + u["adds"]:
                    arities[f[0]].add(len(f) - 1)
        self.split = {pr for pr, ar in arities.items() if len(ar) > 1}
        self.actions, self.skipped, used_names = {}, [], collections.Counter()
        for k in sorted(keep):
            e = merged[k]
            a = e["action"]
            if any(re.search(r"⟨s\d+\*", line) for line in a["template"]) or any(f[0].startswith("items:") for f in a["needs"]):
                self.skipped.append(k)                          # a list slot: not an HDDL object (5.14, choice 1)
                continue
            names, sents = collections.Counter(), collections.Counter()
            for i, j in e["uses"]:
                u = units_by_pid[pids[i]][j]
                for nm, sy, n in u.get("by", []):
                    names[nm] += n
                    sents[vocab.general_sentence(sy, kinds[pids[i]])] += n
                if u["kind"] != "write" and u.get("name"):
                    names[u["name"]] += 1
                    sents[vocab.general_sentence(u.get("says", ""), kinds[pids[i]])] += 1
            prefix = "write_" if a["kind"] == "write" else "analyze_"
            base = sanitize(names.most_common(1)[0][0] if names else a["kind"], prefix)
            used_names[base] += 1
            name = base if used_names[base] == 1 else f"{base}_{used_names[base]}"
            template, needs, adds, _ = canon(a)
            n_params = len({m for f in needs + adds for x in f[1:] for m in re.findall(r"⟨s(\d+)⟩", str(x))}
                           | {m for line in template for m in re.findall(r"⟨s(\d+)", line)})
            t_slots = len({m for line in template for m in re.findall(r"⟨s(\d+)", line)})
            self.actions[name] = {"key": k, "kind": a["kind"], "template": template, "needs": needs, "t_slots": t_slots,
                                  "adds": adds, "params": n_params, "problems": len(e["problems"]),
                                  "sentence": sents.most_common(1)[0][0] if sents else ""}
        self.by_key = {v["key"]: n for n, v in self.actions.items()}
        self.text = self._hddl()

    def pred(self, name, arity):
        n = re.sub(r"[^A-Za-z0-9_]", "_", name)
        return f"{n}_{arity}" if name in self.split else n

    def _atom(self, f):
        args = []
        for x in f[1:]:
            m = re.fullmatch(r"⟨s(\d+)⟩", str(x))
            args.append(f"?s{m.group(1)}" if m else f"c_{x}")
        return "(" + " ".join([self.pred(f[0], len(f) - 1)] + args) + ")"

    def _hddl(self):
        preds = {}
        for a in self.actions.values():
            for f in a["needs"] + a["adds"]:
                preds[self.pred(f[0], len(f) - 1)] = len(f) - 1
        preds["own_slot"] = preds["own_used"] = 1
        for name, a in self.actions.items():
            if a["kind"] != "write" and not a["adds"]:
                preds[f"noted_{name}"] = a["params"]
        consts = sorted({x for a in self.actions.values() for f in a["adds"] for x in f[1:]
                         if not re.fullmatch(r"⟨s\d+⟩", str(x))})
        out = ["(define (domain learned_rtl)", "  (:requirements :negative-preconditions :hierarchy :typing)",
               f"  (:types {TYPE})"]
        if consts:
            out.append("  (:constants " + " ".join(f"c_{c}" for c in consts) + f" - {TYPE})")
        out.append("  (:predicates")
        for p_, n in sorted(preds.items()):
            out.append(f"    ({p_} " + " ".join(f"?x{i} - {TYPE}" for i in range(n)) + ")")
        out.append("  )")
        for name, a in self.actions.items():
            if a["kind"] != "write" and not a["adds"]:
                preds[f"noted_{name}"] = a["params"]
        for name, a in self.actions.items():
            params = " ".join(f"?s{i} - {TYPE}" for i in range(a["params"]))
            pre = " ".join(self._atom(f) for f in a["needs"])
            eff = " ".join(self._atom(f) for f in a["adds"])
            if a["kind"] != "write" and not a["adds"]:
                # a decision that adds nothing notes that it was taken: on a menu it changes something, and the
                # design facts it reads count as used (5.14, check 3)
                eff = f"(noted_{name} " + " ".join(f"?s{i}" for i in range(a["params"])) + ")"
            out += [f"  (:action {name}", f"    :parameters ({params})",
                    f"    :precondition (and {pre})" if pre else "    :precondition (and )",
                    f"    :effect (and {eff})" if eff else "    :effect (and )", "  )"]
        out += ["  (:action write_own_statement", f"    :parameters (?k - {TYPE})",
                "    :precondition (and (own_slot ?k) (not (own_used ?k)))", "    :effect (and (own_used ?k))", "  )",
                ")"]
        return "\n".join(out) + "\n"

    def problem(self, facts, name="p"):
        """(the HDDL problem for these facts, {object: text}). Facts whose predicate the domain does not have, at
        that arity, are left out: no action could read them."""
        table, objs = {}, {}

        def obj(v):
            v = str(v)
            if v in objs:
                return objs[v]
            if NAME.fullmatch(v) and not re.fullmatch(r"[de]\d+|own\d+|c_.*", v):
                o = v
            elif re.fullmatch(r"\d+", v):
                o = f"d{v}"
            else:
                o = f"e{sum(1 for x in objs.values() if x.startswith('e') and re.fullmatch(r'e\d+', x)) + 1}"
            objs[v], table[o] = o, v
            return o
        known = {p_ for p_ in re.findall(r"^\s+\((\S+) ", self.text.split("(:predicates", 1)[1].split("\n  )", 1)[0], re.M)}
        init = []
        for f in facts:
            pr = self.pred(f[0], len(f) - 1)
            if pr in known:
                init.append("(" + " ".join([pr] + [obj(x) for x in f[1:]]) + ")")
        for i in range(1, OWN + 1):
            table[f"own{i}"] = f"own{i}"
            init.append(f"(own_slot own{i})")
        objects = sorted(table)
        text = (f"(define (problem {name})\n  (:domain learned_rtl)\n  (:objects\n    "
                + " ".join(objects) + f" - {TYPE}\n  )\n  (:htn\n    :parameters ()\n    :ordered-subtasks (and)\n  )\n"
                "  (:init\n    " + "\n    ".join(dict.fromkeys(init)) + "\n  )\n)\n")
        return text, table

    def render(self, plan, table, own_text=None):
        """The Verilog lines a plan comes to: each writing action's template filled with its arguments' text, and
        each statement of the model's own as its text."""
        lines = []
        for name, args in plan:
            if name == "write_own_statement":
                lines.append((own_text or {}).get(args[0], ""))
                continue
            a = self.actions[name]
            if a["kind"] != "write":
                continue
            binding = [table.get(x, x) for x in args]
            lines += vocab.instantiate({"kind": a["kind"], "template": a["template"], "needs": a["needs"],
                                        "adds": a["adds"]}, binding)["template"]
        return lines


def unit_steps(units, dom):
    """A decomposition's units as a list of the domain's steps (name, [values]), or (None, the first unit with no
    action)."""
    out = []
    for u in units:
        for a, b in vocab.generalizations(u):
            k = vocab.key(a)
            if k in dom.by_key:
                n = dom.by_key[k]
                out.append((n, [str(x) for x in canon(a, b)[3]]))
                break
        else:
            return None, u["template"]
    return out, None


def cmd_roundtrip(args):
    """5.14, checks 1 and 2: each decomposition as a list of its own units, with its reference facts as the
    problem, must plan, render to its module token for token, and pass its own check: with a domain of every action
    (used by one problem or more), which checks the export itself, for all 28; and with its fold's domain (the
    vocabulary, used by two or more), where only problems whose units are all in it can."""
    import learn_family as lf
    import learn_ground as lg
    import stage4
    probs, cfg, tools, fold_of, s1, units = load()
    by = {p[1]: p for p in probs}
    os.makedirs(RUN, exist_ok=True)
    report = {}
    doms = {"every action": Domain(units, s1, min_problems=1)}       # check 1: the export itself
    for f in range(vocab.FOLDS):
        doms[f"fold {f}"] = Domain({p: u for p, u in units.items() if fold_of[p] != f}, s1)
    for dname, dom in doms.items():
        print(f"{dname}: {len(dom.actions)} actions ({len(dom.skipped)} with list slots left out)", flush=True)
    dpath = {}
    for dname, dom in doms.items():
        dpath[dname] = os.path.join(RUN, re.sub(r"\W", "_", dname) + ".hddl")
        open(dpath[dname], "w").write(dom.text)
    for p in sorted(units):
        bench, _, fam, problem, ad = by[p]
        for dname in ("every action", f"fold {fold_of[p]}"):
            dom = doms[dname]
            steps = s1[p]["kept"]["steps"]
            # Amendment 1: the problem gives the design facts and those the decomposition's own steps add
            facts = stage4.design_facts(steps) if args.design_only else stage4.wide_facts(steps)
            # the decomposition's own added facts (its decisions) are the plan's to make; the problem gives the design's
            ptext, table = dom.problem(facts, name=re.sub(r"\W", "_", p))
            lst, missing = unit_steps(units[p], dom)
            row = {"domain": dname}
            if lst is None:
                row["status"] = "a unit has no action"
                row["unit"] = missing
            else:
                inv = {v: k for k, v in table.items()}
                ground = [(n, [inv.get(x, x) for x in a]) for n, a in lst]
                plan = lf.plan_fast(dpath[dname], lg.with_steps(ptext, ground))
                if plan is None:
                    row["status"] = "does not plan"
                else:
                    lines = dom.render(plan, table)
                    # token for token up to 5.10's lexical normal form, which the merge already treats as one
                    want = vocab.normal_tokens([x for u in units[p] if u["kind"] == "write" for x in vocab.expressed_lines(u)], 1)
                    same = vocab.normal_tokens(lines, 1) == want
                    with tempfile.TemporaryDirectory() as w:
                        v = os.path.join(w, "m.v")
                        open(v, "w").write("\n".join(lines) + "\n")
                        with tempfile.TemporaryDirectory() as w2:
                            ok = ad.functional(problem, v, w2, tools, cfg["timeouts_s"])[0]
                    row["status"] = "pass" if same and ok else ("renders differently" if not same else "fails its check")
            report.setdefault(p, []).append(row)
            print(f"  {p:36s} {dname:9s} {row['status']}", flush=True)
    summ = {}
    for dname in ("every action", "held out"):
        rows = [r for p in report for r in report[p] if (r["domain"] == "every action") == (dname == "every action")]
        summ[dname] = dict(collections.Counter(r["status"] for r in rows))
    print(json.dumps(summ))
    json.dump({"summary": summ, "per_problem": report}, open(os.path.join(RUN, "roundtrip.json"), "w"), indent=1,
              ensure_ascii=False)


# ---------------------------------------------------------------------------
# The menus over the learned domain (5.14, items 5 and 8; checks 3 and 4)

MAX_BINDINGS = 4000      # bindings tried per action, as learn_steps' type pools cap groundings
DECL_START = re.compile(r"\s*(input|output|inout|reg|wire|logic|integer|genvar|parameter|localparam|typedef)\b")
OPENS_BLOCK = re.compile(r"(\bbegin|\bcase[zx]?\s*\(.*\)|^\s*module\b.*)\s*$")


def learned_methods(units_by_pid, dom, min_problems=vocab.MIN_PROBLEMS):
    """{header action key: [children symbols]}: 5.12's methods (block shapes used by min_problems or more problems,
    the module's top level left free), over these units' keys."""
    used = collections.defaultdict(set)
    for p, us in units_by_pid.items():
        w = [u for u in us if u["kind"] == "write"]
        keys = [vocab.key(next((a for a, _ in vocab.generalizations(u) if vocab.key(a) in dom.by_key),
                               vocab.generalizations(u)[0][0])) for u in w]
        texts = [u["template"][0] for u in w]
        for sh, _ in vocab.block_shapes(vocab.block_tree(texts), keys, texts):
            used[sh].add(p)
    out = collections.defaultdict(list)
    for sh, ps in used.items():
        if len(ps) >= min_problems:
            head, syms = json.loads(sh)
            out[head].append(syms)
    return dict(out)


def fits_method(children, syms):
    """(could `children` be the start of the method's children, could they be all of them): each symbol in syms is
    one child, or with + one or more."""
    def walk(i, j):
        if i == len(children):
            return True, j == len(syms) or all(False for _ in syms[j:])
        if j == len(syms):
            return False, False
        s_ = syms[j]
        rep, base = s_.endswith("+"), s_.rstrip("+")
        if children[i] != base:
            return False, False
        if rep:
            a = walk(i + 1, j)                       # another of the same
            b = walk(i + 1, j + 1)                   # the last of them
            return a[0] or b[0], a[1] or b[1]
        return walk(i + 1, j + 1)
    pre, full = walk(0, 0)
    return pre, full


HEADER = re.compile(r"(always(_ff|_latch)?\b.*|always_comb|if\s*\(.*\)|else(\s+if\s*\(.*\))?|for\s*\(.*\)|while\s*\(.*\)|[^;:?]+\s*:)$")
MODULE_ITEM_START = re.compile(r"(input|output|inout|reg|wire|logic|integer|genvar|parameter|localparam|typedef|assign|"
                               r"always(_ff|_comb|_latch)?|initial|function|task)\b")


def well_formed_units(lines):
    """Could these statement units be the start of a module, as far as its structure goes? learn_steps.well_formed
    for a domain whose steps write a header and its body apart (5.14, check 3): a header that governs one
    statement (always @(...), if (...), else, else if (...), for (...), a case label) waits for it. Blocks nest;
    a module has one header; module items stand only at module level, statements only under an always or initial;
    a case label stands only directly inside a case, and nothing else does; an else follows an if-branch just
    completed at the same level; endmodule comes with everything closed."""
    stack = []                  # frames: (kind: begin | case | single, is it an if-branch)
    may_else = [False]          # per level (len(stack)): may the next statement there be an else?
    seen_module = False

    deferred = [False]          # an if-branch just completed: is the next line its else?
    prev = [""]

    def completed():
        """A statement or block has just completed at the current level: each one-statement header above it is
        complete too, except that an if-branch waits to see whether an else follows."""
        while stack and stack[-1][0] == "single":
            _, is_if = stack.pop()
            may_else.pop()
            may_else[-1] = is_if
            if is_if:
                deferred[0] = True
                return

    def settle():
        """The line after an if-branch is not its else: the if statement is complete, and so are the headers
        above it."""
        if deferred[0]:
            deferred[0] = False
            may_else[-1] = False
            completed()
            deferred[0] = False if not deferred[0] else deferred[0]
    for line in lines:
        t = re.sub(r"\s+", " ", line).strip()
        if not t:
            continue
        if t.startswith(":") and prev[0].endswith("begin"):
            prev[0] = t
            if t == ":":
                continue                                  # a named block, begin : name, as statement units cut it:
            t = ":"                                       # "begin", ":", then the name glued to the next line
            continue
        if prev[0] == ":" and re.match(r"[A-Za-z_]\w*\s+\S", t):
            t = t.split(None, 1)[1]                       # the block's name, glued to the next line
        prev[0] = t
        if deferred[0] and not re.match(r"(\S+\s*:\s*)?else\b", t):
            while deferred[0]:
                settle()
        elif deferred[0]:
            deferred[0] = False
        if t == "endmodule":
            if stack or not seen_module:
                return False
            continue
        if t in ("end", "endcase"):
            if not stack or stack[-1][0] != ("begin" if t == "end" else "case"):
                return False
            _, is_if = stack.pop()
            may_else.pop()
            may_else[-1] = is_if
            if is_if:
                deferred[0] = True                        # an if-branch's block: an else may follow
            else:
                completed()
            continue
        if t.startswith("module "):
            if stack or seen_module:
                return False
            seen_module = True
            continue
        if not seen_module:
            return False
        item = bool(MODULE_ITEM_START.match(t)) or (not stack and re.match(
            r"[A-Za-z_]\w*(\s*\[[^\]]*\])?\s+[A-Za-z_]\w*(\s*,\s*[A-Za-z_]\w*)*\s*;$", t) is not None
            and not re.match(r"(if|else|case|for|while|begin|end)\b", t))   # a declaration of a user type
        label = None if item else re.match(r"(default|[A-Za-z0-9_'⟨⟩ ,]+?)\s*:(?!=)\s*", t)
        if label and re.match(r"(if|else|always|for|while)\b", t):
            label = None
        top = stack[-1][0] if stack else None
        if top == "case" and not label:
            return False                                  # inside a case, only case items
        if label and top != "case":
            return False
        body = t[label.end():] if label else t
        if item and stack:
            return False                                  # a module item inside a block
        if not item and not stack:
            return False                                  # a statement outside any always or initial
        is_else = re.match(r"else\b", body) is not None
        is_if = re.match(r"(else\s+)?if\b", body) is not None
        if is_else and not may_else[-1]:
            return False
        may_else[-1] = False
        if label and not body:                            # a bare case label: a one-statement header
            stack.append(("single", False))
            may_else.append(False)
            continue
        if body == "begin" or body.endswith(" begin"):
            stack.append(("begin", is_if))
            may_else.append(False)
            continue
        if re.match(r"(unique\s+|priority\s+)?case[zx]?\s*\(", body):
            stack.append(("case", False))
            may_else.append(False)
            continue
        if not body.endswith(";"):
            if re.match(r"(always(_ff|_latch)?\b|always_comb$|initial$|if\s*\(|else\b|for\s*\(|while\s*\()", body):
                stack.append(("single", is_if))
                may_else.append(False)
                continue
            return False
        if body.startswith(("always", "initial")):
            pass                                          # an always with its statement on one line
        completed()
    return True

def no_repeat_units(lines):
    """learn_steps.no_repeat for statement units: no statement repeats an earlier one of the same scope word for
    word. A one-statement header (if (...), else, a case label, always @(...)) is not a statement, and opens a
    scope of its own that its statement closes, so the same assignment under two branches is not a repeat."""
    scopes = [set()]
    singles = []                       # how many single-header scopes are open above each block scope
    for line in lines:
        t = re.sub(r"\s+", " ", line).strip()
        if not t or t == "endmodule":
            continue
        if t in ("end", "endcase"):
            if len(scopes) > 1:
                scopes.pop()
            while singles and singles[-1] == "single" and len(scopes) > 1:
                singles.pop()
                scopes.pop()
            if singles:
                singles.pop()
            continue
        body = re.sub(r"^(default|[A-Za-z0-9_'⟨⟩ ,]+?)\s*:(?!=)\s*", "", t) if not learn_steps.MODULE_ITEM.match(t) else t
        if body == "begin" or body.endswith(" begin") or re.match(r"(unique\s+|priority\s+)?case[zx]?\s*\(", body):
            scopes.append(set())
            singles.append("block")
            continue
        if not t.endswith(";"):
            if not learn_steps.MODULE_ITEM.match(t) or t.startswith("always"):
                scopes.append(set())
                singles.append("single")
            continue
        if len(scopes) > 1 and not learn_steps.MODULE_ITEM.match(t):
            if t in scopes[-1]:
                return False
            scopes[-1].add(t)
        while singles and singles[-1] == "single":
            singles.pop()
            scopes.pop()
    return True


def verilog2001(line):
    """A line with SystemVerilog's block and type words as Verilog-2001 spells them, for learn_steps' rules."""
    line = re.sub(r"\balways_comb\b", "always @(*)", line)
    line = re.sub(r"\balways_(ff|latch)\b", "always", line)
    line = re.sub(r"\b(unique|priority)\s+(?=case)", "", line)
    return re.sub(r"\blogic\b", "reg", line)


class LearnedProblem(learn_steps.Problem):
    """A training problem on the learned domain, for learn_steps' menus: the same interface as learn_steps.Problem,
    with the domain, the renderer and the sentences of 5.14, arguments found by matching preconditions, and the
    methods of 5.12 as a constraint on the menus."""

    def __init__(self, dom, domain_path, facts, pid, description, methods=None, own=False):
        import learn_ground as lg
        self.dom, self.domain_path, self.pid = dom, domain_path, pid
        self.family, self.case = "learned", {"what": description, "tag": pid}
        self.domain_text = dom.text
        self.compiled, self.table = dom.problem(facts, name=re.sub(r"\W", "_", pid))
        init = self.compiled.split("(:init", 1)[1]
        self.facts = [m.split() for m in re.findall(r"\(([^()]+)\)", init)]
        self.known = lg.signatures(dom.text)
        self.names = {o: TYPE for o in self.table}
        self.actions = lg.action_forms(dom.text)
        self.sentences = {n: a["sentence"] for n, a in dom.actions.items()}
        self.sentences["write_own_statement"] = "Write a statement of your own."
        self.legend = ""
        self._plans, self._menus = {(): []}, {}
        self.recorded = {e[0] for _, _, effects in self.actions.values() for e in effects}
        self.wanted = {a[0] for n, (_, pre, _) in self.actions.items() if n.startswith("write_")
                       for a in (pre[1:] if pre[:1] == ["and"] else ([pre] if pre else []))
                       if a and all(isinstance(x, str) for x in a)}
        self.free = set()
        self.methods = {}
        self.declares = tuple(n for n, a in dom.actions.items() if a["kind"] == "write"
                              and DECL_START.match(a["template"][0] if a["template"] else ""))
        self.block_methods = methods or {}
        self.own, self.own_text = own, {}

    def says(self, name, args):
        return self.sentences.get(name, name)

    def plan(self, steps):
        """The plan a list comes to, or None: in the learned domain every precondition is plain facts and their
        plain negations, and there are no methods, so a list is its own plan when each step's precondition holds
        in turn. What the planner gives (checked in the round trip, cmd_roundtrip), without a planner call."""
        key = tuple((n, tuple(a)) for n, a in steps)
        if key not in self._plans:
            state, ok = {tuple(f) for f in self.facts}, True
            for name, args in steps:
                if name not in self.actions or not self.holds(state, name, list(args)):
                    ok = False
                    break
                params, _, effects = self.actions[name]
                bind = dict(zip(params, args))
                state |= {tuple(bind.get(x, x) for x in e) for e in effects}
            self._plans[key] = [(n, list(a)) for n, a in steps] if ok else None
        return self._plans[key]

    def candidates(self, state):
        """Each action with every binding of its parameters that matches its plain precondition to facts of
        `state` (one type; 5.14, choice 3). An action with no precondition is offered with no arguments, and the
        statement of the model's own only when the chooser can write one."""
        out = []
        for name, (params, pre, _) in sorted(self.actions.items()):
            if name == "write_own_statement":
                if self.own:
                    free = sorted(o for o in self.table if o.startswith("own") and ("own_used", o) not in state)
                    if free:
                        out.append((name, [free[0]]))
                continue
            parts = pre[1:] if pre[:1] == ["and"] else ([pre] if pre else [])
            atoms = [q for q in parts if q and all(isinstance(x, str) for x in q)]
            seen = set()
            for i, bind in enumerate(self._ordered_match(atoms, state, self.dom.actions.get(name, {}).get("t_slots", 0))):
                if i >= MAX_BINDINGS:
                    break
                if not all(x in bind for x in params):
                    continue
                args = tuple(bind[x] for x in params)
                if args not in seen and self.holds(state, name, list(args)):
                    seen.add(args)
                    out.append((name, list(args)))
        return out

    def _ordered_match(self, atoms, state, t_slots=0):
        """Bindings matching every atom to a fact of `state`, as learn_steps' _match, except that atoms of one
        pattern (the same predicate and constants, each with its own variables, such as one (port TopModule ?p)
        per port a header lists) match facts in the order the problem lists them, each a later fact than the
        one before: a list is written in the facts' order, once (5.14, check 3)."""
        rank = {tuple(f): i for i, f in enumerate(self.facts)}
        extra = sorted(f for f in state if f not in rank)
        rank.update({f: len(self.facts) + i for i, f in enumerate(extra)})
        first = lambda a: next((int(x[2:]) for x in a[1:] if re.fullmatch(r"\?s\d+", x)), 10 ** 6)
        written = lambda a: any(int(x[2:]) < t_slots for x in a[1:] if re.fullmatch(r"\?s\d+", x))   # a list item
        pattern = lambda a: (a[0],) + tuple("?" if x.startswith("?") else x for x in a[1:]) if written(a) else None
        groups = collections.Counter(pattern(a) for a in atoms if written(a))
        by_pred = collections.defaultdict(list)
        for f in state:
            by_pred[(f[0], len(f))].append(f)
        for v in by_pred.values():
            v.sort(key=lambda f: rank[f])

        places = lambda a: tuple(sorted(int(x[2:]) for x in a[1:] if re.fullmatch(r"\?s\d+", x) and int(x[2:]) < t_slots)) \
            or (10 ** 6,)
        atoms = sorted(atoms, key=places)           # a list in the order its items are written in the line

        def go(k, bind, last):
            if k == len(atoms):
                yield bind
                return
            a = atoms[k]
            pat = pattern(a)
            for f in by_pred.get((a[0], len(a)), []):
                if pat is not None and groups[pat] > 1 and rank[f] <= last.get(pat, -1):
                    continue
                b = dict(bind)
                if all(b.setdefault(x, v) == v if x.startswith("?") else x == v for x, v in zip(a[1:], f[1:])):
                    yield from go(k + 1, b, {**last, pat: rank[f]} if pat is not None and groups[pat] > 1 else last)
        yield from go(0, {}, {})

    def code(self, plan):
        import learn_steps as ls
        if plan is None:
            return None
        try:
            lines = self.dom.render(plan, self.table, self.own_text)
        except Exception:
            return None
        if lines and not lines[0].startswith("module "):
            return None
        v = [verilog2001(x) for x in lines]               # the rules below know Verilog-2001's words
        return lines if well_formed_units(lines) and ls.declared_before_use(v) and ls.one_driver(v) \
            and no_repeat_units(lines) and ls.no_dead_assignment(v) and ls.no_settled_branch(v) else None

    def unused_facts(self, done):
        """Facts of the design no step has used (learn_steps' rule for closing the module). A fact counts as used
        by a step as the learned units' needs were made (5.11): its precondition matched it, or every argument of
        the fact that is not a number appears in a line the list has written. The statement of the model's own's
        slots are not facts of the design."""
        plan = self.plan(done) or []
        used = set()
        for name, args in plan:
            params, pre, _ = self.actions[name]
            bind = dict(zip(params, args))
            for a in (pre[1:] if pre[:1] == ["and"] else ([pre] if pre else [])):
                if a and all(isinstance(x, str) for x in a):
                    used.add(tuple(bind.get(x, x) for x in a))
        written = [set(vocab.ntokens([x])) for x in (self.code(plan) or [])]
        text = {o: self.table.get(o, o) for o in self.table}
        def appears(f):
            names = [text.get(a, a) for a in f[1:] if vocab.numeric(text.get(a, a)) is None]
            return names and any(all(n in toks or n.replace(" ", "") in "".join(toks) for n in names) for toks in written)
        return [f for f in map(tuple, self.facts) if f[0] not in ("own_slot", "own_used")
                and f not in used and not appears(f)]

    def menu(self, done, look_ahead=True):
        entries = learn_steps.Problem.menu(self, done, look_ahead)
        if not self.block_methods:
            return entries
        return [e for e in entries if self.method_allows(done, e)]

    def _open_blocks(self, done):
        """The open blocks after `done`, innermost last: [header key, [children symbols]], from the write steps'
        lines. A header that governs one statement is closed by it."""
        plan = self.plan(done) or []
        stack, keys = [], []
        for name, args in plan:
            a = self.dom.actions.get(name)
            if a is None or a["kind"] != "write":
                continue
            line = a["template"][0] if a["template"] else ""
            k = a["key"]
            self._add_child(stack, k, line)
        return stack

    def _add_child(self, stack, k, line):
        t = re.sub(r"⟨[^⟩]*⟩", "x", line).strip()
        w = t.split()
        closer = t in ("end", "endcase", "endmodule")
        if closer:
            if stack:
                stack.pop()
            self._close_singles(stack)
            return
        opens = t.endswith("begin") or (w and w[0] in ("case", "casez", "casex")) or (w and w[0] == "module")
        single = (w and (w[0] in ("always", "always_ff", "always_latch", "if", "for", "while", "else")
                         or t.endswith(":")) and not t.endswith(";") and not opens)
        if stack:
            stack[-1][1].append(("task:" + k) if (opens or single) else k)
        if opens or single:
            stack.append([k, [], single, w and w[0] == "module"])
        else:
            self._close_singles(stack)

    @staticmethod
    def _close_singles(stack):
        while stack and stack[-1][2] and stack[-1][1]:
            stack.pop()

    def method_allows(self, done, entry):
        """5.12's item 6: inside an open block whose header has learned methods, only an entry that continues one
        of them (or closes the block where one is complete). The module's top level is free."""
        stack = self._open_blocks(done)
        if not stack or stack[-1][3]:
            return True
        head, children = stack[-1][0], stack[-1][1]
        ms = self.block_methods.get(head)
        if not ms:
            return True
        name = entry["step"][0]
        a = self.dom.actions.get(name)
        if a is None or a["kind"] != "write":
            return True                                  # a decision, or a statement of the model's own
        line = re.sub(r"⟨[^⟩]*⟩", "x", a["template"][0]).strip() if a["template"] else ""
        if line in ("end", "endcase"):
            return any(fits_method(children, m)[1] for m in ms)
        w = line.split()
        opens = line.endswith("begin") or (w and w[0] in ("case", "casez", "casex"))
        single = (w and (w[0] in ("always", "always_ff", "always_latch", "if", "for", "while", "else")
                         or line.endswith(":")) and not line.endswith(";") and not opens)
        sym = ("task:" + a["key"]) if (opens or single) else a["key"]
        return any(fits_method(children + [sym], m)[0] for m in ms)


def problem_for(dom, dpath, pid, s1, by, methods=None, own=False):
    import stage4
    return LearnedProblem(dom, dpath, stage4.wide_facts(s1[pid]["kept"]["steps"]), pid,
                          by[pid][3].extra["spec"].strip(), methods, own)


def cmd_walk(args):
    """5.14, check 3: each decomposition's list of its own units, walked through the menus of a domain of every
    action, with and without the methods constraint: is every step on offer at its turn?"""
    import learn_steps as ls
    probs, cfg, tools, fold_of, s1, units = load()
    by = {p[1]: p for p in probs}
    dom = Domain(units, s1, min_problems=1)
    os.makedirs(RUN, exist_ok=True)
    dpath = os.path.join(RUN, "every_action.hddl")
    open(dpath, "w").write(dom.text)
    methods = learned_methods(units, dom, min_problems=1)
    report = {}
    for p in sorted(units):
        lst, _ = unit_steps(units[p], dom)
        for label, ms in (("no methods", None), ("methods", methods)):
            prob = problem_for(dom, dpath, p, s1, by, ms)
            inv = {v: k for k, v in prob.table.items()}
            ground = [(n, [inv.get(x, x) for x in a]) for n, a in lst]
            step, where = ls.walk(prob, ground)
            row = {"walks": step is None}
            if step is None:
                row["menu_sizes"] = {"max": max(where or [0]), "mean": round(sum(where) / max(1, len(where)), 1)}
            else:
                row["stops_at"] = where
                row["step"] = step
                row["line"] = dom.render([step], prob.table) if dom.actions.get(step[0], {}).get("kind") == "write" else []
            report.setdefault(p, {})[label] = row
            print(f"  {p:36s} {label:10s} {'walks' if step is None else 'stops at step ' + str(where) + ': ' + ' '.join(row['line'])}"
                  f"{'  menus ' + str(row['menu_sizes']) if step is None else ''}", flush=True)
    summ = {label: sum(r[label]["walks"] for r in report.values()) for label in ("no methods", "methods")}
    print(json.dumps(summ))
    json.dump({"summary": summ, "per_problem": report}, open(os.path.join(RUN, "walk.json"), "w"), indent=1,
              ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("roundtrip", help="5.14 checks 1 and 2")
    r.add_argument("--design-only", action="store_true", help="diagnosis: the design facts alone, as first agreed")
    sub.add_parser("walk", help="5.14 check 3")
    args = ap.parse_args()
    {"roundtrip": cmd_roundtrip, "walk": cmd_walk}[args.cmd](args)


if __name__ == "__main__":
    main()

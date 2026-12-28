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

SOURCE = os.environ.get("VOCAB_SOURCE", "vocab_stage1_v3")   # vocab_stage1_v5fb: 5.7, Amendment 6
OWN = 5                                          # Amendment 4: the cap on statements of the model's own
RUN = os.path.join(HERE, "runs", "vocab_domain" + ("" if SOURCE == "vocab_stage1_v3" else "_" + SOURCE.replace("vocab_stage1_", "")))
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
        # values that recur across designs and are never what a fact is about (active_low, registered): 5.13's rule
        seen, subject = collections.defaultdict(set), set()
        for p in pids:
            for f in vocab.problem_facts(s1[p]["kept"]["steps"]):
                subject.add(str(f[1]) if len(f) > 1 else "")
                for a in f[1:]:
                    if isinstance(a, str) and NAME.fullmatch(a):
                        seen[a].add(p)
        self.constants = {a for a, ps in seen.items() if len(ps) >= 3 and a not in subject}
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
                text = (own_text or {}).get(args[0])
                if text:                                  # one not yet written (a menu's entry) renders nothing
                    lines.append(text)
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
MAX_NODES = 200000       # search nodes per action and state
WALK_SECONDS = 1800      # check 3: the time one problem's walk may take (doubled for the look-ahead)
MAX_CACHED = 3000        # menus kept in a problem's cache before it is cleared
MAX_TIED_LEARNED = 400   # entries per action on a menu (learn_steps' MAX_TIED is 40): a learned transition is
                         # tied to no transition fact, so an FSM's states and inputs give it hundreds (5.14, check 3)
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
        if children[i] not in (base, "own", "task:own"):   # a statement of the model's own stands for any child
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


def guarded_contexts(lines):
    """For each statement, the tokens of the statement and of every header guarding it (an always, a case and its
    label, an if or else and its condition, a begin's header): a fact is written when one statement and its guards
    mention all its names together, as a transition does across its case label, its condition and its assignment
    (5.14, check 3)."""
    texts = explicit_blocks([re.sub(r"\s+", " ", x).strip() for x in lines if x.strip()])
    stack, out = [], []                      # stack: the open headers' lines (begin blocks and singles)
    for t in texts:
        if t in ("end", "endcase", "endmodule"):
            if stack:
                stack.pop()
            continue
        if t.endswith("begin") or re.match(r"(unique\s+|priority\s+)?case[zx]?\s*\(", t):
            stack.append(t)
            continue
        if not stack and not t.startswith("assign"):
            continue                         # the module header and the declarations write no behaviour: a fact
                                             # counts as written by them only through a precondition (check 4)
        out.append(GuardedText(stack + [t]))
    return out


class GuardedText:
    """A statement with its guards' lines: `name in it` asks whether a name (a token, or an expression's text) is
    written in any of them."""

    def __init__(self, lines):
        self.toks = set(vocab.ntokens(lines))
        self.text = " ".join("".join(x.split()) for x in lines)

    def __contains__(self, name):
        return name in self.toks or "".join(name.split()) in self.text


def based_value(m):
    """A based literal (4'b0001, 'd9, 8'hff) as its decimal value, for learn_steps' rules; one with x, z or ? as 0."""
    base = {"b": 2, "o": 8, "d": 10, "h": 16}[m.group(1).lower()]
    digits = m.group(2).replace("_", "")
    if re.search(r"[xXzZ?]", digits):
        return "0"
    try:
        return str(int(digits, base))
    except ValueError:
        return "0"


def one_driver_lines(v):
    """The lines for learn_steps.one_driver, with assignments to distinct bits of one vector (assign g [ 0 ] = ...;
    assign g [ 1 ] = ...;) read as one driver of it: different bits are different drivers."""
    out, seen = [], set()
    for t in v:
        m = re.match(r"\s*assign\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\]\s*=", t)
        if m:
            if m.group(1) in seen and (m.group(1), m.group(2).strip()) not in seen:
                seen.add((m.group(1), m.group(2).strip()))
                continue
            seen |= {m.group(1), (m.group(1), m.group(2).strip())}
        out.append(t)
    return out


def verilog2001_lines(lines):
    """The lines as learn_steps' rules can read them (they predate SystemVerilog and unsized literals): each line
    by verilog2001, literals as plain numbers, an enum's type declared as localparams and its variables as regs,
    and a cast to the type dropped."""
    types, out, ports = set(), [], set()
    prev = ""
    for line in lines:
        t = verilog2001(line)
        if t.strip() == ":" and prev.rstrip().endswith("begin"):
            prev = ":"
            out.append("")                                 # a named block, begin : name, cut by statement units
            continue
        if prev == ":" and re.match(r"\s*[A-Za-z_]\w*\s+\S", t):
            t = t.strip().split(None, 1)[1]
        prev = t
        t = re.sub(r"\d*\s*'[sS]?([bBdDhHoO])\s*([0-9a-fA-FxXzZ_?]+)", based_value, t)   # based literals, by value
        t = re.sub(r"'[01xXzZ]\b", "0", t)                                    # fill literals: 'x, '0
        m = re.match(r"\s*typedef\s+enum\b[^{]*\{([^}]*)\}\s*([A-Za-z_]\w*)\s*;", t)
        if m:
            names = [n.split("=")[0].strip() for n in m.group(1).split(",") if n.strip()]
            types.add(m.group(2))
            t = "localparam " + " , ".join(f"{n} = 0" for n in names) + " ;"
        for ty in types:
            t = re.sub(rf"^\s*{re.escape(ty)}\b", "reg", t)
            t = re.sub(rf"\b{re.escape(ty)}\s*'\s*\(", "(", t)
        # a register declared with an initial value: only the register is declared (reg [3:0] r0 = s1;)
        t = re.sub(r"^(\s*(?:reg|integer|logic)\b[^=;]*?)\s*=[^;]*;", r"\1 ;", t)
        # a loop variable declared in its for header (for (int i = 0; ...)) is declared there
        fm = re.match(r"\s*for\s*\(\s*(?:int|integer|genvar)\s+([A-Za-z_]\w*)", t)
        if fm:
            out.append(f"reg {fm.group(1)} ;")
            t = re.sub(r"\(\s*(?:int|integer|genvar)\s+", "( ", t, count=1)
        lm = re.match(r"(\s*)for\s*\(([^;]*);([^;]*);([^)]*)\)(.*)$", t)
        if lm:
            t = f"{lm.group(1)}if ({lm.group(3)} ){lm.group(5)}"      # the rules read a for header as a guard
        pm = re.match(r"\s*(input|output|inout)\b(.*);", t)
        if pm:
            ports.update(n for n in re.findall(r"[A-Za-z_]\w*", re.sub(r"\[[^\]]*\]", " ", pm.group(2)))
                         if n not in learn_steps.KEYWORDS)
        wm = re.match(r"\s*wire\b(\s*\[[^\]]*\])?\s*([A-Za-z_][\w\s,]*);\s*$", t)
        if wm and {n.strip() for n in wm.group(2).split(",")} <= ports:
            t = ""                                        # output x; wire x;  (Verilog-2001 allows the net type)
        wa = re.match(r"\s*wire\b(\s*\[[^\]]*\])?\s*([A-Za-z_]\w*)\s*=(.*)$", t)
        if wa and wa.group(2) in ports:
            t = f"assign {wa.group(2)} ={wa.group(3)}"    # output x; wire x = e;  is x's driver
        out.append(t)
    return explicit_blocks(out)


def explicit_blocks(lines):
    """The lines with each one-statement header (if, else, a case label, always, for) written out with begin ... end
    around its statement, an else bound to the nearest if: learn_steps' rules read blocks by begin and end, and
    would take a guarded statement for an unguarded one. A header still waiting for its statement is left as it
    is, and "always @(...)" followed by "begin" is joined into one line, as the rules expect."""
    texts = [re.sub(r"\s+", " ", x).strip() for x in lines if x.strip()]
    pos = 0
    out = []
    opener = lambda t: t.endswith("begin") or re.match(r"(unique\s+|priority\s+)?case[zx]?\s*\(", t)

    def header(t):
        return not t.endswith(";") and not opener(t) and not t.startswith("module ") and t not in ("end", "endcase",
                                                                                                    "endmodule") and (
            re.match(r"(always|always_ff|always_latch|always_comb|initial|if|else|for|while)\b", t) or t.endswith(":"))

    def stmt():
        """Emit one statement starting at pos: a leaf, a block to its closer, or a header and its statement
        (and, for an if, a following else)."""
        nonlocal pos
        t = texts[pos]
        pos += 1
        if opener(t):
            out.append(t)
            closer = "endcase" if not t.endswith("begin") else "end"
            while pos < len(texts) and texts[pos] != closer:
                if texts[pos] in ("end", "endcase"):
                    break
                stmt()
            if pos < len(texts) and texts[pos] == closer:
                out.append(closer)
                pos += 1
            return
        if header(t):
            if pos >= len(texts):
                out.append(t)                         # waiting for its statement
                return
            if opener(texts[pos]):
                out.append(t)
                stmt()                                # its statement is a block: no wrapper
            else:
                out.append(t + " begin")
                stmt()
                out.append("end")
            if re.match(r"(else\s+)?if\b", t) and pos < len(texts) and re.match(r"else\b", texts[pos]):
                stmt()                                # the else of this if
            return
        out.append(t)
    while pos < len(texts):
        stmt()
    merged = []                                       # "always @(*)" then "begin" as one line
    for x in out:
        if x == "begin" and merged and not merged[-1].endswith((";", "begin")) and merged[-1] not in ("end", "endcase"):
            merged[-1] += " begin"
        else:
            merged.append(x)
    return merged


def verilog2001(line):
    """A line with SystemVerilog's block and type words as Verilog-2001 spells them, for learn_steps' rules."""
    line = re.sub(r"\balways_comb\b", "always @(*)", line)
    line = re.sub(r"\balways_(ff|latch)\b", "always", line)
    line = re.sub(r"\b(unique|priority)\s+(?=case)", "", line)
    return re.sub(r"\blogic\b", "reg", line)


DECL_WORDS = {"input", "output", "inout", "wire", "reg", "logic", "signed", "unsigned", "integer", "var"}
CASE_OPENER = re.compile(r"(unique\s+|priority\s+)?case[zx]?\s*\((.*)\)$")


def declared(line, current=None):
    """[(name, its width or None)] for a declaration (input/output/inout/reg/wire/logic ... ;) or an ANSI port
    segment: the width from the range [a : b] with integer bounds, 1 with no range, None with any other range."""
    t = re.sub(r"\s+", " ", line).strip().rstrip(";").strip()
    if not re.match(r"(input|output|inout|reg|wire|logic)\b", t):
        return [], current
    m = re.search(r"\[\s*([^\]:]+?)\s*:\s*([^\]]+?)\s*\]", t.split("=")[0])
    width = 1
    if m:
        try:
            width = abs(int(m.group(1)) - int(m.group(2))) + 1
        except ValueError:
            width = None
    body = re.sub(r"\[[^\]]*\]", " ", t.split("=")[0])
    names = [n for n in re.findall(r"[A-Za-z_]\w*", body) if n not in DECL_WORDS]
    return [(n, width) for n in names], width


def no_redundant_nesting(lines):
    """No if inside an open if on the same condition, and no case inside an open case on the same expression
    (5.17, part 2b: lists nested case (state) in an arm of case (state) until the length limit)."""
    stack, pending = [], None
    for t in explicit_blocks(lines):
        if t in ("end", "endcase", "endmodule"):
            if stack:
                stack.pop()
            pending = None
            continue
        key = None
        m = re.match(r"(?:else\s+)?if\s*\((.*)\)\s*(?:begin)?$", t)
        if m:
            key = ("if", re.sub(r"\s+", "", m.group(1)))
        m = CASE_OPENER.match(t)
        if m:
            key = ("case", re.sub(r"\s+", "", m.group(2)))
        if key and key in stack:
            return False
        if t.endswith("begin") or CASE_OPENER.match(t):
            stack.append(key or pending)
            pending = None
        elif not t.endswith(";"):
            pending = key
        else:
            pending = None
    return True


def unique_case_labels(lines):
    """No case label twice in one case (5.17, part 2b: a list wrote A : and its arm again and again)."""
    stack = []
    for t in explicit_blocks(lines):
        if t in ("end", "endcase", "endmodule"):
            if stack:
                stack.pop()
            continue
        if CASE_OPENER.match(t):
            stack.append(set())
            continue
        m = re.match(r"(.+?)\s*:(?!=)\s*(begin)?$", t)
        if m and stack and isinstance(stack[-1], set) and not MODULE_ITEM_START.match(t):
            for label in (re.sub(r"\s+", "", x) for x in m.group(1).split(",")):
                if label in stack[-1]:
                    return False
                stack[-1].add(label)
        if t.endswith("begin"):
            stack.append("begin")
    return True


def no_empty_blocks(lines):
    """No begin closed by end, and no case closed by endcase, with nothing between (5.17, part 2b: lists opened if
    after if and closed each empty)."""
    texts = [re.sub(r"\s+", " ", x).strip() for x in lines if x.strip()]
    for a, b in zip(texts, texts[1:]):
        if (b == "end" and a.endswith("begin")) or (b == "endcase" and CASE_OPENER.match(a)):
            return False
    return True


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
        self.max_tied = MAX_TIED_LEARNED
        # a learned assign is complete when written, so only always blocks wait for pending declarations
        # (learn_steps holds an assign back too, since the hand-written domain adds terms to it later)
        self.held_while_declaring = ("always",)
        self.own, self.own_text = own, {}

    def says(self, name, args):
        return self.sentences.get(name, name)

    def plan(self, steps):
        """The plan a list comes to, or None: in the learned domain every precondition is plain facts and their
        plain negations, and there are no methods, so a list is its own plan when each step's precondition holds
        in turn. What the planner gives (checked in the round trip, cmd_roundtrip), without a planner call."""
        key = tuple((n, tuple(a)) for n, a in steps)
        if key not in self._plans:
            state, ok, kept = {tuple(f) for f in self.facts}, True, []
            for name, args in steps:
                if name not in self.actions or not self.holds(state, name, list(args)):
                    ok = False
                    break
                params, _, effects = self.actions[name]
                bind = dict(zip(params, args))
                new = {tuple(bind.get(x, x) for x in e) for e in effects} - state
                if self.dom.actions.get(name, {}).get("kind", "write") != "write" and not new:
                    continue                          # a decision whose facts hold already does nothing
                state |= new
                kept.append((name, list(args)))
            self._plans[key] = kept if ok else None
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
            for i, bind in enumerate(self._ordered_match(atoms, state, self.dom.actions.get(name, {}).get("t_slots", 0), name)):
                if i >= MAX_BINDINGS:
                    break
                if not all(x in bind for x in params):
                    continue
                args = tuple(bind[x] for x in params)
                if args not in seen and self.holds(state, name, list(args)):
                    seen.add(args)
                    out.append((name, list(args)))
        return out

    def declaration_pending(self, done, state):
        """learn_steps' rule (no always block or assign while a declaration could still use a design fact no step
        has used), from the menu's own bounded candidates rather than every completion of every declaring action,
        which explodes on a list of identical atoms (5.14, check 3): is there a declaring action, ready now, whose
        precondition uses an unused fact and none of whose arguments is declared yet?"""
        unused = set(self.unused_facts(list(done)))
        if not unused:
            return False
        declared = learn_steps.declared_names(self.code(self.plan(list(done))) or [])
        for name, args in self.candidates(state):
            if name not in self.declares:
                continue
            params, pre, _ = self.actions[name]
            bind = dict(zip(params, args))
            atoms = [tuple(bind.get(x, x) for x in a) for a in (pre[1:] if pre[:1] == ["and"] else ([pre] if pre else []))
                     if a and all(isinstance(x, str) for x in a)]
            if any(a in unused for a in atoms) and not ({self.table.get(v, v) for v in args} & declared):
                return True
        return False

    def _comma_slots(self, name):
        """{slot: (list, item)} for the slots of an action's line that stand in a comma-separated list (a port list,
        a parameter list), and {list: number of items}. A list is a run of items separated by commas at one
        bracket depth, each item holding at least one slot."""
        if not hasattr(self, "_commas"):
            self._commas = {}
        if name not in self._commas:
            a = self.dom.actions.get(name)
            where, sizes = {}, {}
            if a and a["template"]:
                toks = vocab.ntokens(a["template"])
                depth, info = 0, []
                for t in toks:
                    if t in ")]}":
                        depth -= 1
                    m = re.fullmatch(r"⟨s(\d+)⟩", t)
                    info.append((t, depth, int(m.group(1)) if m else None))
                    if t in "([{":
                        depth += 1
                for d in sorted({x[1] for x in info}):
                    # split the tokens at depth >= d into maximal runs at depth d, items separated by commas
                    run, item, runs = [], [], []
                    for t, e, k in info + [(";", -1, None)]:
                        if e < d or (e == d and t not in "," and k is None and t in ";=?:" and False):
                            if run or item:
                                runs.append(run + [item])
                            run, item = [], []
                            continue
                        if e == d and t == ",":
                            run.append(item)
                            item = []
                        elif k is not None:
                            item.append(k)
                    for r in runs:
                        items = [i for i in r if i]
                        if len(r) >= 2 and len(items) == len(r):
                            lid = len(sizes)
                            sizes[lid] = len(items)
                            for n_, i in enumerate(items):
                                for k in i:
                                    where.setdefault(k, (lid, n_))
            self._commas[name] = (where, sizes)
        return self._commas[name]

    def _ordered_match(self, atoms, state, t_slots=0, name=None):
        """Bindings matching every atom to a fact of `state`, as learn_steps' _match, except that atoms of one
        pattern (the same predicate and constants, each with its own variables, such as one (port TopModule ?p)
        per port a header lists) match facts in the order the problem lists them, each a later fact than the
        one before: a list is written in the facts' order, once (5.14, check 3)."""
        rank = {tuple(f): i for i, f in enumerate(self.facts)}
        extra = sorted(f for f in state if f not in rank)
        rank.update({f: len(self.facts) + i for i, f in enumerate(extra)})
        where, sizes = self._comma_slots(name) if name else ({}, {})
        item = lambda a: next((where[int(x[2:])] for x in a[1:] if re.fullmatch(r"\?s\d+", x) and int(x[2:]) in where), None)
        plain = lambda a: (a[0],) + tuple("?" if x.startswith("?") else x for x in a[1:])
        # a group of atoms of one pattern is a list when its atoms stand for distinct items of one comma-separated
        # list, and for most of them (a header's ports; not facts that merely name some of a list's states)
        members = collections.defaultdict(list)
        for a in atoms:
            members[plain(a)].append(a)
        lists = {pat for pat, aa in members.items() if len(aa) > 1 and all(item(a) for a in aa)
                 and len({item(a)[0] for a in aa}) == 1 and len({item(a) for a in aa}) == len(aa)
                 and 2 * len(aa) > sizes[item(aa[0])[0]]}
        pattern = lambda a: plain(a) if plain(a) in lists else None
        groups = collections.Counter(pattern(a) for a in atoms if pattern(a) is not None)
        by_pred = collections.defaultdict(list)
        for f in state:
            by_pred[(f[0], len(f))].append(f)
        for v in by_pred.values():
            v.sort(key=lambda f: rank[f])

        atoms = sorted(atoms, key=lambda a: item(a)[1] if pattern(a) is not None else 10 ** 6)   # a list in its items' order

        nodes = [0]

        def go(k, bind, last):
            nodes[0] += 1
            if nodes[0] > MAX_NODES:
                return                                  # a budget, as the bindings have one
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
        v = verilog2001_lines(lines)                      # the rules below know Verilog-2001's words
        if not self.directions_agree(lines) or not self.facts_agree(lines):
            return None
        if not (no_redundant_nesting(lines) and unique_case_labels(lines) and no_empty_blocks(lines)):
            return None
        return lines if well_formed_units(lines) and ls.declared_before_use(v) and ls.one_driver(one_driver_lines(v)) \
            and no_repeat_units(lines) and ls.no_dead_assignment(v) and ls.no_settled_branch(v) else None

    def undriven_regs(self, lines):
        """learn_steps.undriven, with a bit- or part-select target (q [ i * 4 +: 4 ] <= 0;) read as an assignment
        to its register: the hand-written templates never write one."""
        return learn_steps.undriven([re.sub(r"^(\s*(?:assign\s+)?)([A-Za-z_]\w*)\s*\[[^\]]*\]\s*(<?=)(?!=)", r"\1\2 \3", x)
                                     for x in (lines or [])])

    def facts_agree(self, lines):
        """Does the module header name every port of the design's facts, and does every declaration agree with the
        width facts? A port or signal with (width x bitsN) is declared N bits wide (a range with integer bounds, or
        none for 1). 5.17, part 2b: a header without the port k; output reg q ; for a 4-bit q."""
        if not hasattr(self, "_ports"):
            name = lambda o: self.table.get(o, o)
            self._ports = {name(f[2]) for f in self.facts if f[0] == "port" and len(f) == 3}
            self._widths = {}
            for f in self.facts:
                if f[0] == "width" and len(f) == 3:
                    m = re.fullmatch(r"bits(\d+)", name(f[2]))
                    if m:
                        self._widths[name(f[1])] = int(m.group(1))
        if not lines:
            return True
        head = re.sub(r"#\s*\(.*?\)\s*(?=\()", " ", lines[0])
        segs = []
        if "(" in head and head.rstrip().endswith(";"):
            inner = head[head.index("(") + 1:head.rindex(")")]
            names = {n for n in re.findall(r"[A-Za-z_]\w*", re.sub(r"\[[^\]]*\]", " ", inner)) if n not in DECL_WORDS}
            if self._ports and names != self._ports:
                return False
            segs = [x.strip() for x in inner.split(",")]
        width = None
        for seg in segs:                                 # ANSI ports: a segment without a direction keeps the last
            if re.match(r"(input|output|inout)\b", seg):
                got, width = declared(seg)
            elif width is not None and re.fullmatch(r"[A-Za-z_]\w*", seg):
                got = [(seg, width)]
            else:
                got = []
            for n, w in got:
                if n in self._widths and w is not None and w != self._widths[n]:
                    return False
        for line in lines[1:]:
            for n, w in declared(line)[0]:
                if n in self._widths and w is not None and w != self._widths[n]:
                    return False
        return True

    def directions_agree(self, lines):
        """Does no line declare a port with a direction the design's facts deny? A port the facts call an output
        (output q) may not be declared input, and the other way round (check 4: a random list declared the output q
        as input [3:0] q). The facts' predicates input, output and inout are the design's directions."""
        if not hasattr(self, "_dirs"):
            self._dirs = collections.defaultdict(set)
            for f in self.facts:
                if len(f) == 2 and f[0] in ("input", "output", "inout"):
                    self._dirs[self.table.get(f[1], f[1])].add(f[0])
        for line in lines:
            m = re.match(r"\s*(input|output|inout)\b(.*?);?\s*$", line)
            if not m:
                continue
            body = re.sub(r"\[[^\]]*\]", " ", m.group(2))
            for n in re.findall(r"[A-Za-z_]\w*", body):
                if n in learn_steps.KEYWORDS or n in ("wire", "reg", "logic", "signed"):
                    continue
                if self._dirs.get(n) and m.group(1) not in self._dirs[n]:
                    return False
        return True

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
        written = guarded_contexts(self.code(plan) or [])
        text = {o: self.table.get(o, o) for o in self.table}
        def appears(f):
            names = [text.get(a, a) for a in f[1:] if vocab.numeric(text.get(a, a)) is None
                     and text.get(a, a) not in self.dom.constants]
            return names and any(all(n in ctx for n in names) for ctx in written)
        return [f for f in map(tuple, self.facts) if f[0] not in ("own_slot", "own_used")
                and f not in used and not appears(f)]

    def menu(self, done, look_ahead=True):
        if len(self._menus) > MAX_CACHED or len(self._plans) > 20 * MAX_CACHED:
            self._menus.clear()                           # the look-ahead's menus would otherwise fill memory
            self._plans = {(): []}
        entries = learn_steps.Problem.menu(self, done, look_ahead)
        if self.block_methods:
            # Methods narrow the menu where a learned method can continue the open block; where none can, the menu
            # is as without methods, so that a list never stops on methods alone (check 4: random lists stalled in
            # blocks no learned method continued).
            narrowed = [e for e in entries if self.method_allows(done, e)]
            entries = narrowed or entries
        if look_ahead:
            # A header or a block's opening (a line that ends in no ';' and closes nothing) is offered only if some
            # entry can follow it, under the same rules and methods: otherwise the list could only stop there
            # (check 4: random lists stalled after an if header no learned method continued).
            def opens(e):
                last = re.sub(r"\s+", " ", e["adds"][-1]).strip() if e["adds"] else ""
                return last and not last.endswith(";") and last not in ("end", "endcase", "endmodule") \
                    and not last.startswith("module ")
            entries = [e for e in entries if not opens(e) or self.menu(list(done) + [e["step"]], look_ahead=False)]
        return entries

    def _open_blocks(self, done):
        """The open blocks after `done`, innermost last: [header key, [children symbols]], from the write steps'
        lines. A header that governs one statement is closed by it."""
        plan = self.plan(done) or []
        stack, keys = [], []
        for name, args in plan:
            if name == "write_own_statement":         # a statement of the model's own: a child of any kind
                line = (self.own_text or {}).get(args[0], "")
                if line:
                    self._add_child(stack, "own", line)
                continue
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


def unordered_lists(line):
    """A line with the items of each parenthesized comma list sorted: a sensitivity list or a port list in another
    order says the same (the menus offer a list in the facts' order; a reference may write another)."""
    def sort(m):
        items = [x.strip() for x in m.group(1).split(",")]
        return "( " + " , ".join(sorted(items)) + " )" if len(items) > 1 else m.group(0)
    return re.sub(r"\(\s*([^()]*?,[^()]*?)\s*\)", sort, re.sub(r"\s+", " ", line).strip())


def walk_equivalent(problem, steps):
    """learn_steps.walk, except that a reference step counts as offered when the menu has an entry that writes the
    same lines (a comma list's items in any order) and adds the same facts: the menus keep one of several such entries (learn_steps.menu, "does
    exactly what another does"), and two actions of the learned domain can write the same line. The walk goes on
    with the reference's own step. Returns (None, menu sizes) or (the first step that is not, its index)."""
    done, sizes = [], []
    for k, step in enumerate(steps):
        target = problem.plan(done + [step])
        if target is not None and target == problem.plan(done):
            done.append(step)                     # does nothing here, as menus leave out
            continue
        menu = problem.menu(done)
        if target is None:
            return step, k
        before = problem.code(problem.plan(done)) or []
        after = problem.code(target)
        if after is None:
            return step, k
        state0 = problem.state(problem.plan(done))
        want = (tuple(map(unordered_lists, after[len(before):])), frozenset(problem.state(target) - state0))
        if not any(e["plan"] == target or (tuple(map(unordered_lists, e["adds"])), frozenset(map(tuple, e["facts"]))) == want
                   for e in menu):
            return step, k
        sizes.append(len(menu))
        done.append(step)
    return None, sizes


def problem_for(dom, dpath, pid, s1, by, methods=None, own=False):
    """The problem of a reference decomposition, for check 3's walk: its wide facts (Amendment 1) that some
    statement of the reference needs. A fact the decomposition lists but no line writes (the prompt asks for none,
    and no check refuses one) would bar endmodule for good."""
    import stage4
    steps = s1[pid]["kept"]["steps"]
    need = {json.dumps(f) for f in stage4.needed_facts(steps, wide=True)}
    facts = [f for f in stage4.wide_facts(steps) if json.dumps(f) in need]
    return LearnedProblem(dom, dpath, facts, pid, by[pid][3].extra["spec"].strip(), methods, own)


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
            import signal

            class TimedOut(BaseException):    # not Exception: the menu code catches Exception, and would swallow it
                pass

            def alarm(*_):
                raise TimedOut()
            signal.signal(signal.SIGALRM, alarm)
            signal.alarm(WALK_SECONDS)
            try:
                step, where = walk_equivalent(prob, ground)
                signal.alarm(0)
            except TimedOut:
                report.setdefault(p, {})[label] = {"walks": False, "timed_out": True}
                print(f"  {p:36s} {label:10s} timed out after {WALK_SECONDS} s", flush=True)
                continue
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


RANDOM_LISTS = 20        # check 4: lists per problem
RANDOM_SECONDS = 3600    # check 4: the time one problem's lists may take (doubled for the look-ahead)


def cmd_random(args):
    """5.14, check 4: the random-policy floor. For each problem whose reference list walks through the menus
    (check 3), RANDOM_LISTS lists built by choosing uniformly from each menu (seeded by problem and list), with and
    without the methods constraint, until a step writes endmodule, the menu is empty, or the list is three times
    as long as the reference. A finished list is judged by the problem's own check. No model."""
    import hashlib
    import random
    import signal
    probs, cfg, tools, fold_of, s1, units = load()
    by = {p[1]: p for p in probs}
    walked = json.load(open(os.path.join(RUN, "walk.json")))["per_problem"]
    dom = Domain(units, s1, min_problems=1)
    dpath = os.path.join(RUN, "every_action.hddl")
    open(dpath, "w").write(dom.text)
    methods = learned_methods(units, dom, min_problems=1)
    out_path = os.path.join(RUN, "random.json")
    report = json.load(open(out_path)) if os.path.exists(out_path) else {}

    class TimedOut(BaseException):    # not Exception: the menu code catches Exception, and would swallow it
        pass

    def alarm(*_):
        raise TimedOut()
    signal.signal(signal.SIGALRM, alarm)
    for p in sorted(walked):
        for label, ms in (("no methods", None), ("methods", methods)):
            if not walked[p].get(label, {}).get("walks") or label in report.get(p, {}):
                continue
            bench, _, fam, problem, ad = by[p]
            prob = problem_for(dom, dpath, p, s1, by, ms)
            limit = 3 * len(units[p])
            rows = []
            signal.alarm(RANDOM_SECONDS)
            try:
                for r in range(RANDOM_LISTS):
                    rng = random.Random(int(hashlib.sha256(f"{p}/{r}".encode()).hexdigest()[:12], 16))
                    done, verdict = [], None
                    while len(done) < limit:
                        menu = prob.menu(done)
                        if not menu:
                            verdict = "nothing can be done"
                            break
                        e = menu[rng.randrange(len(menu))]
                        done = done + [e["step"]]
                        if e["closes"]:
                            lines = prob.code(prob.plan(done))
                            with tempfile.TemporaryDirectory() as w:
                                v = os.path.join(w, "m.v")
                                open(v, "w").write("\n".join(lines) + "\n")
                                with tempfile.TemporaryDirectory() as w2:
                                    ok = ad.functional(problem, v, w2, tools, cfg["timeouts_s"])[0]
                            verdict = "pass" if ok else "fails its check"
                            break
                    rows.append({"list": r, "steps": len(done), "verdict": verdict or "too long"})
                    prob._menus.clear()                   # a list's menus are not reused by the next: free them
                    prob._plans = {(): []}
                signal.alarm(0)
            except TimedOut:
                rows.append({"timed_out_after": len(rows)})
            finally:
                signal.alarm(0)
            report.setdefault(p, {})[label] = rows
            json.dump(report, open(out_path, "w"), indent=1)
            c = collections.Counter(x.get("verdict", "timed out") for x in rows)
            print(f"  {p:36s} {label:10s} {dict(c)}", flush=True)
    summ = {}
    for label in ("no methods", "methods"):
        c = collections.Counter(x.get("verdict", "timed out") for p in report for x in report[p].get(label, []))
        summ[label] = {"problems": sum(1 for p in report if label in report[p]), "lists": dict(c),
                       "problems_with_a_passing_list": sorted(p for p in report if any(x.get("verdict") == "pass"
                                                                                      for x in report[p].get(label, [])))}
    print(json.dumps(summ))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("roundtrip", help="5.14 checks 1 and 2")
    r.add_argument("--design-only", action="store_true", help="diagnosis: the design facts alone, as first agreed")
    sub.add_parser("walk", help="5.14 check 3")
    sub.add_parser("random", help="5.14 check 4: the random-policy floor")
    args = ap.parse_args()
    {"roundtrip": cmd_roundtrip, "walk": cmd_walk, "random": cmd_random}[args.cmd](args)


if __name__ == "__main__":
    main()

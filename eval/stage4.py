"""Stage 4 of the learned domain (HRL_notes.md 5.13): facts from descriptions, with a model-written guide.

By the same 5 folds as stages 2 and 3 (vocab.folds), for each fold:

  guide      the model writes a translation guide for the shared predicates the other folds' decompositions use
             (prompt eval/prompts/guide_v1.txt; one greedy reply per fold, with the proposer's configuration)
  translate  each held-out problem's description is translated into facts, 20 seeded samples, with the
             executor's sampled configuration as in 4.3 (prompt eval/prompts/translate_v1.txt), in two conditions:
               guide      the fold's guide, and two worked examples
               examples   the predicates' names and arities only, and the same two examples
  score      the 20-vote agreement rule, up to a renaming of free names, and the agreed translation scored
             against the reference decomposition's design facts (v3, completed): sufficient (every fact the
             reference's statement units need is in it), exact, and recall by kind of fact; and against the wide
             target of 5.14's Amendment 1 (the design facts and those the decomposition's own steps add)

    python eval/stage4.py build        # the guide requests
    python eval/stage4.py guides       # generate them (one executor process) and parse
    python eval/stage4.py translate    # the translation requests, then generate (one executor process); resumes
    python eval/stage4.py score        # no model; writes eval/runs/stage4/summary.json

Runs are in eval/runs/stage4/. Every request is written to a file and kept; a request that would change after
its samples exist stops the run.
"""

import argparse
import collections
import itertools
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import vocab  # noqa: E402

RUN = os.path.join(HERE, "runs", "stage4")
GUIDE_PROMPT = os.path.join(vocab.PROMPTS, "guide_v1.txt")
TRANSLATE_PROMPT = os.path.join(vocab.PROMPTS, "translate_v1.txt")
SYSTEM = "You are a careful hardware designer. You answer with JSON only."
VOTES = 20
CONDITIONS = ("guide", "examples")
SOURCE = "vocab_stage1_v3"                   # 5.13, choice 1: v3's decompositions and shared predicates
MAX_MAPPINGS = 50000                         # the renaming search is exact up to this many mappings, greedy above


# ---------------------------------------------------------------------------
# The data: the training problems, their folds, and the reference decompositions' facts

def load():
    global SOURCE, RUN
    SOURCE = os.environ.get("STAGE4_SOURCE", SOURCE)       # vocab_stage1_v3fb: 5.7, Amendment 5
    # A run of its own when the guides and translations are made from another set's predicates (5.13 on v5):
    # STAGE4_RUN names it; scoring another set against v3's translations keeps eval/runs/stage4.
    if os.environ.get("STAGE4_RUN"):
        RUN = os.path.join(HERE, "runs", os.environ["STAGE4_RUN"])
    probs, cfg, tools = vocab.training_problems()
    fold_of = vocab.folds(probs)
    vocab.use_version("v3")
    s1 = json.load(open(os.path.join(HERE, "runs", SOURCE, "stage1_completed.json")))
    return probs, cfg, fold_of, s1


def norm_fact(f):
    """A fact with every argument a string, expressions re-spaced as tokens (vocab._norm_arg)."""
    return [str(f[0])] + [vocab._norm_arg(str(a)) for a in f[1:]]


def design_facts(steps):
    """The reference decomposition's design facts (internal names canonical), normalized."""
    st, _ = vocab.canonical(steps)
    out = []
    for f in vocab.problem_facts(st):
        g = norm_fact(f)
        if g not in out:
            out.append(g)
    return out


def wide_facts(steps):
    """5.14, Amendment 1: the design facts and the facts the decomposition's own steps add (an FSM's transitions,
    its current state, ...), normalized: what a problem of the learned domain gives."""
    out = design_facts(steps)
    st, _ = vocab.canonical(steps)
    for s_ in st:
        for f in s_["adds"]:
            g = norm_fact(f)
            if g not in out:
                out.append(g)
    return out


def needed_facts(steps, wide=False):
    """The design facts the reference's statement units need (5.11, without group lists), normalized. Facts the
    decomposition's own decision steps add (an encoding it chose) are not the description's to give."""
    old = vocab.GROUPS
    vocab.GROUPS = False
    try:
        units = vocab.units_of(steps)
    finally:
        vocab.GROUPS = old
    out = []
    for u in units:
        for f in u["needs"]:
            g = norm_fact(f)
            if not g[0].startswith("items:") and g not in out:
                out.append(g)
    design = {json.dumps(f) for f in (wide_facts(steps) if wide else design_facts(steps))}
    return [f for f in out if json.dumps(f) in design]


# ---------------------------------------------------------------------------
# The guide

def predicate_block(pids, s1):
    """The shared predicates the given problems' decompositions use, in order of first use (problems sorted),
    each with its arity, up to 3 facts and up to 3 sentences of steps that needed it."""
    entries = collections.OrderedDict()
    for pid in sorted(pids):
        steps = s1[pid]["kept"]["steps"]
        for f in design_facts(steps):
            e = entries.setdefault(f[0], {"name": f[0], "arity": len(f) - 1, "facts": [], "sentences": []})
            if len(e["facts"]) < 3 and f not in e["facts"]:
                e["facts"].append(f)
        for st in steps:
            for f in st["needs"]:
                e = entries.get(f[0])
                if e is not None and len(e["sentences"]) < 3 and st.get("says") and st["says"] not in e["sentences"]:
                    e["sentences"].append(st["says"])
    return list(entries.values())


def guide_dir(fold):
    return os.path.join(RUN, "guides", f"fold{fold}")


def train_pids(fold, fold_of, s1):
    return sorted(p for p in s1 if s1[p]["kept"] and fold_of[p] != fold)


def guide_request(fold, fold_of, s1):
    preds = predicate_block(train_pids(fold, fold_of, s1), s1)
    text = "\n\n".join(json.dumps({"name": e["name"], "arity": e["arity"], "facts": e["facts"],
                                   "sentences": e["sentences"]}, ensure_ascii=False) for e in preds)
    return json.dumps({"system": SYSTEM, "user": vocab.fill(open(GUIDE_PROMPT).read(), predicates=text)}, indent=1), preds


def parse_json_list(reply):
    """The reply's JSON list (the last ```json block, else the outermost [ ... ]), or raises ValueError."""
    blocks = re.findall(r"```(?:json)?\s*(.*?)```", reply, re.S)
    text = blocks[-1] if blocks else reply[reply.find("["):reply.rfind("]") + 1]
    v = json.loads(text)
    if not isinstance(v, list):
        raise ValueError("not a list")
    return v


def parse_guide(reply, preds):
    """[entry] with one entry per predicate, in order; raises ValueError if any is missing."""
    v = parse_json_list(reply)
    by = {e.get("name"): e for e in v if isinstance(e, dict)}
    missing = [e["name"] for e in preds if e["name"] not in by]
    if missing:
        raise ValueError(f"no entry for {missing}")
    return [{"name": e["name"], "arity": e["arity"], "meaning": by[e["name"]].get("meaning", ""),
             "stated_by": by[e["name"]].get("stated_by", ""), "arguments": by[e["name"]].get("arguments", "")}
            for e in preds]


# ---------------------------------------------------------------------------
# Translation

def examples_for(fold, fold_of, s1, by):
    """One worked example per family from the other folds: the decomposed problem with the fewest design facts,
    ties by id."""
    out = []
    for fam in sorted({by[p][2] for p in s1 if s1[p]["kept"]}):
        cands = [p for p in train_pids(fold, fold_of, s1) if by[p][2] == fam]
        if cands:
            pid = min(cands, key=lambda p: (len(design_facts(s1[p]["kept"]["steps"])), p))
            out.append(pid)
    return out


def translate_request(pid, cond, fold, fold_of, s1, by):
    preds = predicate_block(train_pids(fold, fold_of, s1), s1)
    if cond == "guide":
        guide = json.load(open(os.path.join(guide_dir(fold), "guide.json")))
        ptext = "\n".join(json.dumps(e, ensure_ascii=False) for e in guide)
    else:
        ptext = "\n".join(json.dumps({"name": e["name"], "arity": e["arity"]}) for e in preds)
    ex = []
    for i, q in enumerate(examples_for(fold, fold_of, s1, by), 1):
        facts = design_facts(s1[q]["kept"]["steps"])
        ex.append(f"Example {i}. Description:\n{by[q][3].extra['spec'].strip()}\n\nIts facts:\n```json\n"
                  + "[\n" + ",\n".join(json.dumps(f, ensure_ascii=False) for f in facts) + "\n]\n```")
    user = vocab.fill(open(TRANSLATE_PROMPT).read(), predicates=ptext, examples="\n\n".join(ex),
                      description=by[pid][3].extra["spec"].strip())
    return json.dumps({"system": SYSTEM, "user": user}, indent=1)


def parse_facts(reply):
    """The reply's facts, normalized, duplicates dropped; raises ValueError if it is not a list of lists."""
    v = parse_json_list(reply)
    out = []
    for f in v:
        if not isinstance(f, list) or not f:
            raise ValueError("an element is not a fact")
        g = norm_fact(f)
        if g not in out:
            out.append(g)
    return out


# ---------------------------------------------------------------------------
# Agreement and scoring, up to a renaming of free names

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")


def constants(s1):
    """Words that recur as values across designs (active_high, registered, ...): identifiers that appear in the
    design facts of three or more decomposed problems, never as a fact's first argument (the thing a fact is
    about, such as a register or a state, whose name is free) and never as the module or a port."""
    seen, subject = collections.defaultdict(set), set()
    for p, r in s1.items():
        if not r["kept"]:
            continue
        fs = design_facts(r["kept"]["steps"])
        subject |= {f[1] for f in fs if len(f) > 1}
        for a in {a for f in fs for a in f[1:] if IDENT.fullmatch(a)} - fixed_names(fs):
            seen[a].add(p)
    return {a for a, ps in seen.items() if len(ps) >= 3 and a not in subject}


def fixed_names(facts):
    """The module and port names a set of facts gives."""
    out = set()
    for f in facts:
        if f[0] == "module" and len(f) == 2:
            out.add(f[1])
        if f[0] == "port" and len(f) == 3:
            out |= {f[1], f[2]}
        if f[0] in ("input", "output") and len(f) == 2:
            out.add(f[1])
    return out


def free_names(facts, consts):
    fixed = fixed_names(facts)
    return sorted({a for f in facts for a in f[1:] if IDENT.fullmatch(a) and a not in fixed and a not in consts
                   and vocab.numeric(a) is None})


def rename(facts, m):
    return [[f[0]] + [m.get(a, a) for a in f[1:]] for f in facts]


def best_mapping(a, b, consts):
    """(mapping of a's free names to b's, facts of a matched in b): the injective renaming that matches the most
    facts. Branch and bound over a's free names, each tried against b's names with the most roles in common
    (predicate and argument position) and against none; exact unless it visits more than MAX_MAPPINGS nodes,
    when the best found is kept."""
    fa, fb = free_names(a, consts), free_names(b, consts)
    bset = {tuple(f) for f in b}
    fa_set = set(fa)
    roles = lambda x, fs: collections.Counter((f[0], i) for f in fs for i, y in enumerate(f[1:]) if y == x)
    ra, rb = {x: roles(x, a) for x in fa}, {y: roles(y, b) for y in fb}
    cands = {x: sorted((y for y in fb if ra[x] & rb[y]), key=lambda y: (-sum((ra[x] & rb[y]).values()), y)) + [None]
             for x in fa}
    order = sorted(fa, key=lambda x: (len(cands[x]), x))
    pos = {x: i for i, x in enumerate(order)}
    decided = collections.defaultdict(list)          # depth -> facts whose free names are all assigned there
    base = 0
    for f in a:
        names = [y for y in f[1:] if y in fa_set]
        if not names:
            base += tuple(f) in bset
        else:
            decided[max(pos[y] for y in names)].append(f)
    remaining = [sum(len(decided[k]) for k in range(d, len(order))) for d in range(len(order) + 1)]
    best = [{}, -1]
    nodes = [0]

    def dfs(d, m, used, cur):
        nodes[0] += 1
        if cur + remaining[d] <= best[1] or nodes[0] > MAX_MAPPINGS:
            return
        if d == len(order):
            best[0], best[1] = dict(m), cur
            return
        x = order[d]
        for y in cands[x]:
            if y is not None and y in used:
                continue
            if y is not None:
                m[x] = y
                used.add(y)
            gain = sum(tuple([f[0]] + [m.get(z, z) if z in fa_set else z for z in f[1:]]) in bset
                       for f in decided[d]) if y is not None or decided[d] else 0
            dfs(d + 1, m, used, cur + gain)
            if y is not None:
                del m[x]
                used.discard(y)
    dfs(0, {}, set(), base)
    return best[0], best[1]


def shape(facts, consts):
    """The facts with free names blanked: two sets that agree up to renaming have the same shape."""
    fr = set(free_names(facts, consts))
    return sorted(json.dumps([f[0]] + ["_" if a in fr else a for a in f[1:]]) for f in facts)


def agree(a, b, consts):
    if len(a) != len(b) or shape(a, consts) != shape(b, consts):
        return False
    return best_mapping(a, b, consts)[1] == len(a)


def vote(translations, consts):
    """(the agreed translation or None, the largest group's size, the number parsed): groups by agreement, each
    translation joining the first group whose first member it agrees with; agreed if more than half of VOTES."""
    groups = []
    for t in translations:
        if t is None:
            continue
        for g in groups:
            if agree(t, g[0], consts):
                g.append(t)
                break
        else:
            groups.append([t])
    groups.sort(key=len, reverse=True)
    top = len(groups[0]) if groups else 0
    return (groups[0][0] if top > VOTES // 2 else None), top, sum(t is not None for t in translations)


def kind(f, fixed, consts):
    args = f[1:]
    if any(vocab.EXPR.search(a) for a in args if vocab.numeric(a) is None):
        return "expression"
    if all(a in fixed or a in consts or vocab.numeric(a) is not None for a in args):
        return "interface"
    return "internal or state names"


def score_translation(t, ref, need, consts):
    m, matched = best_mapping(t, ref, consts)
    tr = {json.dumps(f) for f in rename(t, m)}
    fixed = fixed_names(ref)
    by_kind = collections.defaultdict(lambda: [0, 0])
    for f in ref:
        k = kind(f, fixed, consts)
        by_kind[k][1] += 1
        by_kind[k][0] += json.dumps(f) in tr
    return {"sufficient": all(json.dumps(f) in tr for f in need),
            "needed_present": f"{sum(json.dumps(f) in tr for f in need)} of {len(need)}",
            "exact": matched == len(ref) == len(t),
            "recall": f"{matched} of {len(ref)}", "precision": f"{matched} of {len(t)}",
            "by_kind": {k: f"{v[0]} of {v[1]}" for k, v in by_kind.items()}, "mapping": m}


# ---------------------------------------------------------------------------
# Generation

def done(d, n, mode, rtl_eval):
    req, gen = os.path.join(d, "request.json"), os.path.join(d, "gen.json")
    if not os.path.exists(gen):
        return False
    g = json.load(open(gen))
    return g.get("n") == n and g.get("mode") == mode and g.get("request_sha256") == rtl_eval.sha256_file(req)


def write_request(d, body):
    os.makedirs(d, exist_ok=True)
    req = os.path.join(d, "request.json")
    if os.path.exists(req) and open(req).read() != body:
        if os.path.exists(os.path.join(d, "gen.json")):
            sys.exit(f"error: {req} would change, and samples exist; move the run aside first")
    if not os.path.exists(req) or open(req).read() != body:
        with open(req, "w") as fh:
            fh.write(body)
    return req


def run_executor(cfg, jobs, config, greedy, n, batch):
    if not jobs:
        print("nothing to generate")
        return
    json.dump(jobs, open(batch, "w"), indent=1)
    cmd = [os.path.join(ROOT, cfg["executor"]["binary"]), "--batch", batch, "--config", os.path.join(ROOT, config)]
    cmd += ["--greedy"] if greedy else ["--n", str(n)]
    print(f"{len(jobs)} requests to generate", flush=True)
    if subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode != 0:
        sys.exit("error: the executor failed; rerun to resume")


def cmd_build(args):
    probs, cfg, fold_of, s1 = load()
    for f in range(vocab.FOLDS):
        body, preds = guide_request(f, fold_of, s1)
        write_request(guide_dir(f), body)
        print(f"fold {f}: guide request for {len(preds)} predicates")


def cmd_guides(args):
    import rtl_eval
    probs, cfg, fold_of, s1 = load()
    jobs = []
    for f in range(vocab.FOLDS):
        body, _ = guide_request(f, fold_of, s1)
        req = write_request(guide_dir(f), body)
        if not done(guide_dir(f), 1, "greedy", rtl_eval):
            jobs.append({"request": req, "out_dir": guide_dir(f)})
    run_executor(cfg, jobs, vocab.PROPOSER, True, 1, os.path.join(RUN, "guides", "batch.json"))
    for f in range(vocab.FOLDS):
        _, preds = guide_request(f, fold_of, s1)
        reply = open(os.path.join(guide_dir(f), "sample_00.response.txt"), errors="replace").read()
        try:
            g = parse_guide(reply, preds)
            json.dump(g, open(os.path.join(guide_dir(f), "guide.json"), "w"), indent=1, ensure_ascii=False)
            print(f"fold {f}: guide of {len(g)} entries")
        except (ValueError, json.JSONDecodeError) as e:
            print(f"fold {f}: the guide failed: {e}")


def cmd_translate(args):
    import rtl_eval
    probs, cfg, fold_of, s1 = load()
    by = {p[1]: p for p in probs}
    jobs = []
    for cond in CONDITIONS:
        for bench, pid, fam, problem, ad in sorted(probs, key=lambda p: (p[2], p[0], p[1])):
            f = fold_of[pid]
            if cond == "guide" and not os.path.exists(os.path.join(guide_dir(f), "guide.json")):
                continue                                   # the fold's guide failed: reported at scoring
            d = os.path.join(RUN, cond, bench, pid)
            req = write_request(d, translate_request(pid, cond, f, fold_of, s1, by))
            if not done(d, VOTES, "sampled", rtl_eval):
                jobs.append({"request": req, "out_dir": d})
    if args.dry_run:
        print(f"would generate {len(jobs)} requests")
        return
    run_executor(cfg, jobs, cfg["executor"]["config"], False, VOTES, os.path.join(RUN, "batch.json"))


def cmd_score(args):
    probs, cfg, fold_of, s1 = load()
    consts = constants(s1)
    split = json.load(open(os.path.join(HERE, "splits", "benchmark_split.json")))
    new = {p["pid"] for p in split["train"] if not p["used"]}
    report = {"constants": sorted(consts), "conditions": {}}
    for cond in CONDITIONS:
        rows = {}
        for bench, pid, fam, problem, ad in sorted(probs, key=lambda p: (p[2], p[0], p[1])):
            d = os.path.join(RUN, cond, bench, pid)
            paths = [os.path.join(d, f"sample_{i:02d}.response.txt") for i in range(VOTES)]
            if not all(os.path.exists(x) for x in paths):
                rows[pid] = {"status": "not translated"}
                continue
            ts = []
            for x in paths:
                try:
                    ts.append(parse_facts(open(x, errors="replace").read()))
                except (ValueError, json.JSONDecodeError):
                    ts.append(None)
            agreed, top, parsed = vote(ts, consts)
            row = {"family": fam, "new": pid in new, "parsed": parsed, "largest_group": top,
                   "agreed": agreed is not None}
            if agreed is not None and s1.get(pid, {}).get("kept"):
                steps = s1[pid]["kept"]["steps"]
                row.update(score_translation(agreed, design_facts(steps), needed_facts(steps), consts))
                # 5.14, Amendment 1: the wide target, the design facts and those the steps add
                row["wide"] = score_translation(agreed, wide_facts(steps), needed_facts(steps, wide=True), consts)
            rows[pid] = row
        dec = [p for p in rows if s1.get(p, {}).get("kept")]
        summ = {"translated": sum(r.get("status") != "not translated" for r in rows.values()),
                "agreed": sum(r.get("agreed", False) for r in rows.values()),
                "agreed_new": sum(r.get("agreed", False) and r["new"] for r in rows.values()),
                "decomposed": len(dec),
                "agreed_among_decomposed": sum(rows[p].get("agreed", False) for p in dec),
                "sufficient": sorted(p for p in dec if rows[p].get("sufficient")),
                "exact": sorted(p for p in dec if rows[p].get("exact"))}
        kinds = collections.defaultdict(lambda: [0, 0])
        for p in dec:
            for k, v in rows[p].get("by_kind", {}).items():
                a, b = map(int, v.split(" of "))
                kinds[k][0] += a
                kinds[k][1] += b
        summ["recall_by_kind_over_agreed"] = {k: f"{a} of {b}" for k, (a, b) in kinds.items()}
        summ["wide_sufficient"] = sorted(p for p in dec if rows[p].get("wide", {}).get("sufficient"))
        summ["wide_exact"] = sorted(p for p in dec if rows[p].get("wide", {}).get("exact"))
        wk = collections.defaultdict(lambda: [0, 0])
        for p in dec:
            if "wide" in rows[p]:
                a, b = map(int, rows[p]["wide"]["needed_present"].split(" of "))
                wk["needed"][0] += a
                wk["needed"][1] += b
        summ["wide_needed_present_over_agreed"] = {k: f"{a} of {b}" for k, (a, b) in wk.items()}
        report["conditions"][cond] = {"summary": summ, "per_problem": rows}
        print(f"{cond:9s}: translated {summ['translated']}, agreed {summ['agreed']} (new {summ['agreed_new']}); "
              f"of the {summ['decomposed']} decomposed: agreed {summ['agreed_among_decomposed']}, "
              f"sufficient {len(summ['sufficient'])}, exact {len(summ['exact'])}; recall {summ['recall_by_kind_over_agreed']}; "
              f"wide target: sufficient {len(summ['wide_sufficient'])}, exact {len(summ['wide_exact'])}, "
              f"needed present {summ['wide_needed_present_over_agreed']}",
              flush=True)
    out = os.path.join(RUN, "summary.json")
    json.dump(report, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"-> {out}")


# ---------------------------------------------------------------------------
# 5.13, Amendment 1: agreement by fact

def vote_by_fact(translations, consts):
    """(the voted fact set, the pivot's sample index), or (None, None) if nothing parsed. The pivot is the parsed
    translation with the most facts matched across all the others, each under its best renaming onto it (ties by
    sample number); every translation is renamed onto it (a free name with no counterpart keeps its own name); a
    fact is kept if more than half of VOTES samples hold it, a sample that did not parse holding nothing."""
    parsed = [(i, t) for i, t in enumerate(translations) if t is not None]
    if not parsed:
        return None, None
    best, pivot = -1, None
    maps = {}
    for i, t in parsed:
        total = 0
        for j, u in parsed:
            if j == i:
                continue
            m, sc = best_mapping(u, t, consts)
            maps[(j, i)] = m
            total += sc
        if total > best:
            best, pivot = total, i
    t0 = translations[pivot]
    count, order = collections.Counter(), []
    for j, u in parsed:
        renamed = u if j == pivot else rename(u, maps[(j, pivot)])
        for f in {json.dumps(f) for f in renamed}:
            count[f] += 1
        for f in renamed:
            k = json.dumps(f)
            if k not in order:
                order.append(k)
    return [json.loads(k) for k in order if count[k] > VOTES // 2], pivot


def cmd_vote(args):
    """5.13, Amendment 1: the voted translation of each problem, in both conditions, scored as an agreed one;
    with the per-sample means beside it. No model; writes eval/runs/stage4/summary_by_fact.json."""
    import statistics
    probs, cfg, fold_of, s1 = load()
    consts = constants(s1)
    report = {"conditions": {}}
    for cond in CONDITIONS:
        rows = {}
        for bench, pid, fam, problem, ad in sorted(probs, key=lambda p: (p[2], p[0], p[1])):
            d = os.path.join(RUN, cond, bench, pid)
            ts = []
            for i in range(VOTES):
                try:
                    ts.append(parse_facts(open(os.path.join(d, f"sample_{i:02d}.response.txt"), errors="replace").read()))
                except (ValueError, json.JSONDecodeError, FileNotFoundError):
                    ts.append(None)
            voted, pivot = vote_by_fact(ts, consts)
            row = {"family": fam, "parsed": sum(t is not None for t in ts), "pivot": pivot,
                   "voted_size": len(voted or []), "voted": voted}
            if voted is not None and s1.get(pid, {}).get("kept"):
                steps = s1[pid]["kept"]["steps"]
                row["design"] = score_translation(voted, design_facts(steps), needed_facts(steps), consts)
                row["wide"] = score_translation(voted, wide_facts(steps), needed_facts(steps, wide=True), consts)
                per = [score_translation(t, design_facts(steps), needed_facts(steps), consts) for t in ts if t is not None]
                frac = lambda sc: (lambda a, b: a / max(1, b))(*map(int, sc["needed_present"].split(" of ")))
                row["per_sample_needed_present_mean"] = round(statistics.mean(frac(x) for x in per), 3)
                row["voted_needed_present"] = round(frac(row["design"]), 3)
                row["voted_wide_needed_present"] = round(frac(row["wide"]), 3)
            rows[pid] = row
        dec = [p for p in rows if "design" in rows[p]]
        tot = lambda key, sub: [tuple(map(int, rows[p][sub][key].split(" of "))) for p in dec]
        agg = lambda pairs: f"{sum(a for a, _ in pairs)} of {sum(b for _, b in pairs)}"
        kinds = collections.defaultdict(lambda: [0, 0])
        for p in dec:
            for k, v in rows[p]["design"]["by_kind"].items():
                a, b = map(int, v.split(" of "))
                kinds[k][0] += a
                kinds[k][1] += b
        summ = {"problems": len(rows), "empty_voted_sets": sum(r["voted_size"] == 0 for r in rows.values()),
                "voted_size_median": statistics.median(r["voted_size"] for r in rows.values()),
                "decomposed": len(dec),
                "design_sufficient": sorted(p for p in dec if rows[p]["design"]["sufficient"]),
                "design_exact": sorted(p for p in dec if rows[p]["design"]["exact"]),
                "design_needed_present": agg(tot("needed_present", "design")),
                "design_recall_by_kind": {k: f"{a} of {b}" for k, (a, b) in kinds.items()},
                "design_precision": agg(tot("precision", "design")),
                "wide_sufficient": sorted(p for p in dec if rows[p]["wide"]["sufficient"]),
                "wide_exact": sorted(p for p in dec if rows[p]["wide"]["exact"]),
                "wide_needed_present": agg(tot("needed_present", "wide")),
                "per_sample_needed_present_mean_over_problems": round(statistics.mean(
                    rows[p]["per_sample_needed_present_mean"] for p in dec), 3),
                "voted_needed_present_mean_over_problems": round(statistics.mean(
                    rows[p]["voted_needed_present"] for p in dec), 3)}
        report["conditions"][cond] = {"summary": summ, "per_problem": rows}
        print(f"{cond:9s}: {json.dumps(summ)}", flush=True)
    out = os.path.join(RUN, "summary_by_fact.json" if SOURCE == "vocab_stage1_v3" else f"summary_by_fact_{SOURCE}.json")
    json.dump(report, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="the guide requests")
    sub.add_parser("guides", help="generate and parse the guides")
    t = sub.add_parser("translate", help="the translation requests, then generate")
    t.add_argument("--dry-run", action="store_true")
    sub.add_parser("score", help="agreement and scoring, no model")
    sub.add_parser("vote", help="5.13 Amendment 1: agreement by fact, no model")
    args = ap.parse_args()
    {"build": cmd_build, "guides": cmd_guides, "translate": cmd_translate, "score": cmd_score, "vote": cmd_vote}[args.cmd](args)


if __name__ == "__main__":
    main()

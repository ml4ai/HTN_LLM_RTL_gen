"""Stage 5, part 2a (HRL_notes.md 5.17): replaying the references through their menus.

Each decomposed problem's reference list (v5 with its feedback round, as statement units) is forced through the menus
of its leave-one-out domain: the vocabulary (actions of two or more problems) and methods built from all the other
problems. At each turn the reference's step, or an entry that writes the same lines and adds the same facts, is the
turn's label; where none is offered the turn is a gap, and the reference's line is taken as a statement of the
model's own, so that the replay goes on. The facts are the reference's (5.16's reference condition); a statement of
its own is on every menu.

    python eval/replay.py symbolic [--only PID,...]   # the replays, no model: menus, labels, gaps, features
    python eval/replay.py score    [--only PID,...]   # the model's log-probability of every entry (executor_score)
    python eval/replay.py analyze  [--only PID,...]   # agreement, gaps, G1, the scorer and the combined chooser

Runs are in eval/runs/replay/.
"""

import argparse
import collections
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault("VOCAB_SOURCE", "vocab_stage1_v5fb")

import vocab  # noqa: E402
import vocab_domain as vd  # noqa: E402
import stage4  # noqa: E402
import stage5  # noqa: E402

RUN = os.path.join(HERE, "runs", "replay")
PILOT = ["Prob037_review2015_count1k", "Prob068_countbcd", "Prob035_count1to10", "Prob067_countslow",
         "Prob110_fsm2", "Prob119_fsm3", "Prob107_fsm1s", "Prob096_review2015_fsmseq"]
SECONDS = 3600            # one problem's symbolic replay may take this long


class TimedOut(BaseException):
    pass


def loo(units, s1, pid):
    """The leave-one-out domain of a problem, its file and its methods."""
    train = {p: u for p, u in units.items() if p != pid}
    dom = vd.Domain(train, s1)
    os.makedirs(os.path.join(RUN, "domains"), exist_ok=True)
    dpath = os.path.join(RUN, "domains", f"{pid}.hddl")
    open(dpath, "w").write(dom.text)
    return dom, dpath, vd.learned_methods(train, dom)


def reference_step(u, dom, inv):
    """The unit as a step of the domain, or None if no action of the domain is it."""
    for a, b in vocab.generalizations(u):
        k = vocab.key(a)
        if k in dom.by_key:
            return (dom.by_key[k], [inv.get(str(x), str(x)) for x in vd.canon(a, b)[3]])
    return None


def entry_line(e):
    return re.sub(r"\s+", " ", e["adds"][-1]).strip() if e["adds"] else ""


def describe(prob, dom, done, menu):
    """The features of each menu entry, for the scorer, and the last two action keys of the list."""
    unused = set(prob.unused_facts(done))
    stack = prob._open_blocks(done)
    governed = bool(stack and not stack[-1][3] and prob.block_methods.get(stack[-1][0]))
    entries = []
    for e in menu:
        name = e["step"][0]
        a = dom.actions.get(name)
        line = entry_line(e)
        params, pre, _ = prob.actions[name]
        bind = dict(zip(params, e["step"][1]))
        atoms = {tuple(bind.get(x, x) for x in q) for q in (pre[1:] if pre[:1] == ["and"] else ([pre] if pre else []))
                 if q and all(isinstance(x, str) for x in q)}
        entries.append({"name": name, "key": a["key"] if a else "own", "line": line,
                        "opens": bool(line) and not line.endswith(";") and line not in ("end", "endcase", "endmodule"),
                        "closes": line in ("end", "endcase", "endmodule"), "statement": line.endswith(";"),
                        "uses_unused": bool(atoms & unused),
                        "continues_method": governed and name != "write_own_statement" and prob.method_allows(done, e),
                        "own": name == "write_own_statement"})
    prev = [prob.dom.actions[n]["key"] if n in prob.dom.actions else ("own" if n == "write_own_statement" else None)
            for n, _ in prob.plan(done) or []]
    prev = [k for k in prev if k is not None][-2:]
    return entries, prev


def replay(pid, units, s1, by):
    """[turn]: the reference forced through its leave-one-out menus."""
    vd.OWN = 200                                       # a replay takes the reference's line at every gap
    dom, dpath, methods = loo(units, s1, pid)
    prob = stage5.problem_for(pid, "reference", dom, dpath, methods, s1, by, None)
    prob.show_own_count = False
    inv = {v: k for k, v in prob.table.items()}
    done, turns = [], []
    for j, u in enumerate(units[pid]):
        step = reference_step(u, dom, inv)
        if u["kind"] != "write":
            if step and prob.plan(done + [step]) is not None:
                done = done + [step]                   # a decision: on the plan, a no-op if its facts hold
            continue
        before = prob.plan(done)
        target = prob.plan(done + [step]) if step else None
        menu = prob.menu(done)
        label = None
        if target is not None and target != before:
            want = (tuple(map(vd.unordered_lists, (prob.code(target) or [])[len(prob.code(before) or []):])),
                    frozenset(prob.state(target) - prob.state(before)))
            for i, e in enumerate(menu):
                if e["plan"] == target or (tuple(map(vd.unordered_lists, e["adds"])),
                                           frozenset(map(tuple, e["facts"]))) == want:
                    label = i
                    break
        gap = label is None
        own = next((i for i, e in enumerate(menu) if e["step"][0] == "write_own_statement"), None)
        entries, prev = describe(prob, dom, done, menu)
        turn = {"unit": j, "menu": len(menu), "label": label if not gap else own, "gap": gap, "prev": prev,
                "entries": entries, "ref_line": " ".join(vocab.expressed_lines(u))}
        if pid in PILOT:
            turn["prompt"] = prob.prompt(done)
        turns.append(turn)
        if gap:
            if own is None:
                turn["stopped"] = "no entry for a statement of its own"
                break
            obj = menu[own]["step"][1][0]
            prob.own_text[obj] = turn["ref_line"]
            prob._menus.clear()
            done = done + [menu[own]["step"]]
            if prob.code(prob.plan(done)) is None:
                turn["stopped"] = "the reference's own line refused by the rules"
                break
        else:
            done = done + [step]
    return turns


def cmd_symbolic(args):
    probs, cfg, tools, fold_of, s1, units = vd.load()
    by = {p[1]: p for p in probs}
    os.makedirs(RUN, exist_ok=True)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimedOut()))
    for pid in sorted(units, key=lambda p: (p not in PILOT, p)):
        if args.only and pid not in args.only.split(","):
            continue
        out = os.path.join(RUN, f"{pid}.json")
        if os.path.exists(out):
            continue
        signal.alarm(SECONDS)
        try:
            turns = replay(pid, units, s1, by)
            signal.alarm(0)
            res = {"pid": pid, "turns": turns}
        except TimedOut:
            res = {"pid": pid, "timed_out": True}
        finally:
            signal.alarm(0)
        json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
        t = res.get("turns", [])
        print(f"  {pid:36s} turns {len(t)}, gaps {sum(x['gap'] for x in t)}"
              + (f", stopped: {t[-1]['stopped']}" if t and "stopped" in t[-1] else "")
              + (" TIMED OUT" if res.get("timed_out") else ""), flush=True)


def score_dir(pid, k, text):
    return os.path.join(RUN, "scores", pid, f"turn_{k:03d}", hashlib.sha256(text.encode()).hexdigest()[:12])


def cmd_score(args):
    import learn_family as lf
    probs, cfg, tools, fold_of, s1, units = vd.load()
    jobs = []
    for pid in PILOT:
        if args.only and pid not in args.only.split(","):
            continue
        r = json.load(open(os.path.join(RUN, f"{pid}.json")))
        for k, t in enumerate(r.get("turns", [])):
            d = score_dir(pid, k, t["prompt"])
            os.makedirs(d, exist_ok=True)
            req = os.path.join(d, "request.json")
            body = json.dumps({"system": stage5.SYSTEM, "user": t["prompt"],
                               "candidates": [str(i) for i in range(1, t["menu"] + 1)]}, indent=1)
            if not os.path.exists(req) or open(req).read() != body:
                open(req, "w").write(body)
            if not lf.scored(d):
                jobs.append({"request": req, "out_dir": d})
    print(f"{len(jobs)} turns to score", flush=True)
    if jobs:
        batch = os.path.join(RUN, "score_batch.json")
        json.dump(jobs, open(batch, "w"), indent=1)
        binary = os.path.join(ROOT, os.path.dirname(cfg["executor"]["binary"]), "executor_score")
        if subprocess.run([binary, "--batch", batch, "--config", os.path.join(ROOT, stage5.CONFIG)],
                          stdout=subprocess.DEVNULL).returncode != 0:
            sys.exit("error: executor_score failed; rerun to resume")


# ---------------------------------------------------------------------------
# Analysis

FEATURES = ("ngram", "continues_method", "uses_unused", "opens", "closes", "statement", "own")


def ngram_model(sequences):
    """P(key | the previous key), add-one smoothed, backing off to the unigram: from the reference key sequences."""
    uni, bi = collections.Counter(), collections.Counter()
    for seq in sequences:
        for i, k in enumerate(seq):
            uni[k] += 1
            bi[(seq[i - 1] if i else "<s>", k)] += 1
    total, vocab_n = sum(uni.values()), len(uni) + 1
    ctx = collections.Counter()
    for (a, _), n in bi.items():
        ctx[a] += n

    def logp(prev, k):
        a = prev[-1] if prev else "<s>"
        p_uni = (uni[k] + 1) / (total + vocab_n)
        return math.log((bi[(a, k)] + p_uni * 5) / (ctx[a] + 5))
    return logp


def chosen_keys(turns):
    return [t["entries"][t["label"]]["key"] for t in turns if t["label"] is not None]


def features(t, logp):
    return [[logp(t["prev"], e["key"])] + [float(e[f]) for f in FEATURES[1:]] for e in t["entries"]]


def fit_scorer(turns_by_problem, logp, l2=0.1, steps=300, lr=0.1):
    """A conditional-logit scorer over menu entries: weights on FEATURES, by gradient ascent on the labels'
    log-likelihood, L2-regularized."""
    w = [0.0] * len(FEATURES)
    data = [(features(t, logp), t["label"]) for ts in turns_by_problem for t in ts if t["label"] is not None and t["menu"] > 1]
    for _ in range(steps):
        g = [-l2 * x for x in w]
        for X, y in data:
            s = [sum(a * b for a, b in zip(x, w)) for x in X]
            m = max(s)
            e = [math.exp(v - m) for v in s]
            z = sum(e)
            for j in range(len(w)):
                g[j] += X[y][j] - sum(e[i] * X[i][j] for i in range(len(X))) / z
        w = [a + lr * b / max(1, len(data)) for a, b in zip(w, g)]
    return w


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    z = sum(e)
    return [x / z for x in e]


def auroc(pos, neg):
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def cmd_analyze(args):
    reps = {}
    for f in sorted(os.listdir(RUN)):
        if f.endswith(".json") and f.startswith(("Prob", "JC", "counter", "freq", "fsm", "pulse", "push", "signal",
                                                  "up_", "vga", "avalon", "clocked", "programmable", "input",
                                                  "trigger", "sequence")):
            r = json.load(open(os.path.join(RUN, f)))
            if r.get("turns"):
                reps[r["pid"]] = r["turns"]
    report = {"problems_replayed": len(reps),
              "gaps": {p: f"{sum(t['gap'] for t in ts)} of {len(ts)}" for p, ts in reps.items()}}
    # the model's log-probabilities, for the pilot
    lp = {}
    for pid in PILOT:
        if pid not in reps:
            continue
        rows = []
        for k, t in enumerate(reps[pid]):
            sf = os.path.join(score_dir(pid, k, t["prompt"]), "scores.json")
            if not os.path.exists(sf):
                rows = None
                break
            rows.append([x["logprob"] for x in json.load(open(sf))])
        if rows:
            lp[pid] = rows
    print(f"replayed {len(reps)} problems; scored {len(lp)} of the pilot's", flush=True)
    out = collections.defaultdict(dict)
    for pid in lp:
        others = [p for p in lp if p != pid]
        # a prior over entry numbers, from the other problems' turns (label and position bias)
        prior = collections.defaultdict(list)
        for q in others:
            for t, l in zip(reps[q], lp[q]):
                for i, p in enumerate(softmax(l)):
                    prior[i].append(p * len(l))
        pri = {i: sum(v) / len(v) for i, v in prior.items()}
        logp = ngram_model([chosen_keys(reps[q]) for q in reps if q != pid])
        w = fit_scorer([reps[q] for q in reps if q != pid], logp)
        # the combination's weight, chosen on the other pilot problems' turns (their labels' log-likelihood)
        def loglik(wc):
            tot = 0.0
            for q in others:
                for t, l in zip(reps[q], lp[q]):
                    if t["label"] is not None:
                        sc = [sum(a * b for a, b in zip(x, w)) for x in features(t, logp)]
                        tot += math.log(max(1e-12, softmax([a + wc * b for a, b in zip(l, sc)])[t["label"]]))
            return tot
        wc = max((0.0, 0.25, 0.5, 1.0, 2.0, 4.0), key=loglik) if others else 1.0
        stats = collections.Counter()
        g1_gap, g1_non = [], []
        for t, l in zip(reps[pid], lp[pid]):
            if t["label"] is None:
                continue
            p_model = softmax(l)
            deb = [p / max(1e-6, pri.get(i, 1.0)) for i, p in enumerate(p_model)]
            zz = sum(deb)
            deb = [x / zz for x in deb]
            groups = collections.defaultdict(float)
            for e, x in zip(t["entries"], deb):
                groups[e["name"]] += x
            g1 = max(groups.values())
            (g1_gap if t["gap"] else g1_non).append(1 - g1)
            score = [sum(a * b for a, b in zip(x, w)) for x in features(t, logp)]
            comb = softmax([a + wc * b for a, b in zip(l, score)])
            y = t["label"]
            kind = "gap" if t["gap"] else "on the menu"
            stats[(kind, "turns")] += 1
            stats[(kind, "model top-1")] += max(range(len(p_model)), key=lambda i: p_model[i]) == y
            stats[(kind, "debiased top-1")] += max(range(len(deb)), key=lambda i: deb[i]) == y
            stats[(kind, "scorer top-1")] += max(range(len(score)), key=lambda i: score[i]) == y
            stats[(kind, "combined top-1")] += max(range(len(comb)), key=lambda i: comb[i]) == y
            stats[(kind, "model rank sum")] += 1 + sorted(range(len(p_model)), key=lambda i: -p_model[i]).index(y)
            stats[(kind, "menu sum")] += t["menu"]
        out[pid] = {f"{a}: {b}": v for (a, b), v in stats.items()}
        out[pid]["G1 AUROC (gap vs not)"] = auroc(g1_gap, g1_non)
        out[pid]["scorer weights"] = dict(zip(FEATURES, [round(x, 2) for x in w]))
        out[pid]["combination weight"] = wc
        print(f"  {pid:30s} " + "; ".join(f"{k} {v}" for k, v in out[pid].items() if k not in ("scorer weights",)), flush=True)
    tot = collections.Counter()
    for pid, st in out.items():
        for k, v in st.items():
            if isinstance(v, (int, float)) and not k.startswith(("G1", "combination")):
                tot[k] += v
    report["pilot"] = dict(out)
    report["pilot_total"] = dict(tot)
    print(json.dumps(dict(tot)), flush=True)
    json.dump(report, open(os.path.join(RUN, "analysis.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("symbolic", "score", "analyze"))
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    {"symbolic": cmd_symbolic, "score": cmd_score, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()

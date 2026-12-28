"""Stage 5, part 2b (HRL_notes.md 5.17): the pilot again, end to end, with the combined chooser.

The 8 problems of 5.16's pilot, both fact conditions, 2 lists each, on each problem's leave-one-out domain and
methods (as in part 2a). At each turn the chooser takes the model's log-probability of every entry's number
(executor_score) and the scorer's score (part 2a's conditional logit, the problem's own replay left out), and draws
from softmax((log p + w*score)/T), T = 0.2, seeded by the list. Arms:

  a       the combined chooser; no statement of the model's own
  a0      the model alone (w = 0); no statement of its own
  c       an oracle gate (a diagnostic; Amendment 1): where no entry writes the reference's next line, the
          model writes one line of its own (part 1's prompt, the menu shown); elsewhere the combined chooser

A list ends at endmodule (then judged by the problem's own check), an empty menu, an answer that is no entry, a
statement of its own that the rules refuse, or three times the reference's length.

    python eval/stage5b.py run          # all arms, resumable (requests are cached by their prompt)
    python eval/stage5b.py run --dry    # no model: the first turn's menus, the oracle's gates, the weights
"""

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault("VOCAB_SOURCE", "vocab_stage1_v5fb")

import vocab  # noqa: E402
import vocab_domain as vd  # noqa: E402
import stage5  # noqa: E402
import replay as rp  # noqa: E402

RUN = os.path.join(HERE, "runs", "stage5b")
ARMS = ("a", "a0", "c")
CONDS = ("reference", "translated")
LISTS = stage5.LISTS
T = 0.2                                   # the proposer's temperature
SEED = 20260929                           # the proposer's base seed; list i draws with SEED + i
GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
SYSTEM_MENU = "You are a careful digital designer. You answer with one number and nothing else."


def norm(line):
    return re.sub(r"\s+", " ", vd.unordered_lists(line)).strip()


class Chooser(stage5.Chooser):
    """Part 1's chooser problem; a statement of its own is offered only while the gate is open."""
    gate_open = False

    def menu(self, done, look_ahead=True):
        entries = vd.LearnedProblem.menu(self, done, look_ahead)
        if not self.gate_open:
            entries = [e for e in entries if e["step"][0] != "write_own_statement"]
        return entries

    def prompt(self, done):
        text = stage5.Chooser.prompt(self, done)
        if self.gate_open:
            i = next(i for i, e in enumerate(self.menu(done), 1) if e["step"][0] == "write_own_statement")
            text = text.replace(f" If no entry writes the line the module needs next, choose entry {i} and write "
                                f"the line yourself.",
                                f" No entry above writes the line the module needs next: answer {i}: followed by "
                                f"that line.")
        return text


# ---------------------------------------------------------------------------
# The scorer and its weight, out of fold

def load_replays():
    reps = {}
    for f in os.listdir(rp.RUN):
        if f.endswith(".json") and f not in ("analysis.json", "score_batch.json"):
            r = json.load(open(os.path.join(rp.RUN, f)))
            if r.get("turns"):
                reps[r["pid"]] = r["turns"]
    return reps


def replay_logprobs(reps):
    lp = {}
    for pid in rp.PILOT:
        rows = []
        for k, t in enumerate(reps[pid]):
            rows.append([x["logprob"] for x in json.load(open(os.path.join(rp.score_dir(pid, k, t["prompt"]),
                                                                           "scores.json")))])
        lp[pid] = rows
    return lp


def scorer_without(reps, leave):
    logp = rp.ngram_model([rp.chosen_keys(reps[q]) for q in reps if q not in leave])
    return logp, rp.fit_scorer([reps[q] for q in reps if q not in leave], logp)


def weights(reps, lp):
    """For each pilot problem: its scorer (its own replay left out) and w, chosen on the other pilot problems' turns
    with scorers that leave out both problems."""
    out = {}
    for pid in rp.PILOT:
        ll = collections.Counter()
        for j in rp.PILOT:
            if j == pid:
                continue
            logp, w = scorer_without(reps, {pid, j})
            for t, l in zip(reps[j], lp[j]):
                if t["label"] is None:
                    continue
                sc = [sum(a * b for a, b in zip(x, w)) for x in rp.features(t, logp)]
                for wc in GRID:
                    ll[wc] += math.log(max(1e-12, rp.softmax([a + wc * b for a, b in zip(l, sc)])[t["label"]]))
        wc = max(GRID, key=lambda g: (ll[g], -g))
        logp, w = scorer_without(reps, {pid})
        out[pid] = {"w": wc, "logp": logp, "scorer": w, "loglik": {str(g): round(ll[g], 1) for g in GRID}}
        print(f"  {pid:30s} w = {wc}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Requests

def request(kind, text, n_or_entries, system):
    h = hashlib.sha256((kind + system + text).encode()).hexdigest()[:16]
    d = os.path.join(RUN, "requests", h[:2], h)
    os.makedirs(d, exist_ok=True)
    req = os.path.join(d, "request.json")
    body = {"system": system, "user": text}
    if kind == "score":
        body["candidates"] = [str(i) for i in range(1, n_or_entries + 1)]
    body = json.dumps(body, indent=1)
    if not os.path.exists(req) or open(req).read() != body:
        open(req, "w").write(body)
    import learn_family as lf
    done = lf.scored(d) if kind == "score" else stage5.generated(d, LISTS)
    return d, (None if done else {"request": req, "out_dir": d})


def run_score(cfg, jobs):
    if not jobs:
        return
    batch = os.path.join(RUN, "score_batch.json")
    json.dump(jobs, open(batch, "w"), indent=1)
    print(f"    {len(jobs)} menu(s) to score", flush=True)
    binary = os.path.join(ROOT, os.path.dirname(cfg["executor"]["binary"]), "executor_score")
    if subprocess.run([binary, "--batch", batch, "--config", os.path.join(ROOT, stage5.CONFIG)],
                      stdout=subprocess.DEVNULL).returncode != 0:
        sys.exit("error: executor_score failed; rerun to resume")


# ---------------------------------------------------------------------------

def next_line(prob, done, ref_lines):
    """The reference's next line: the first of its lines, in its order, not accounted for by the lines the list has
    written (each written line accounting for one occurrence)."""
    have = collections.Counter(norm(x) for x in (prob.code(prob.plan(done)) or []))
    for line in ref_lines:
        if have[line]:
            have[line] -= 1
        else:
            return line
    return None


def gate(prob, done, ref_lines):
    """The oracle (Amendment 1): open where no entry (but one's own) writes the reference's next line."""
    nl = next_line(prob, done, ref_lines)
    prob.gate_open = False
    return nl is not None and not any(norm(x) == nl for e in prob.menu(done) for x in e["adds"])


def draw(probs, seed):
    r = random.Random(seed).random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if r < acc:
            return i
    return len(probs) - 1


def cmd_run(args):
    probs, cfg, tools, fold_of, s1, units = vd.load()
    by = {p[1]: p for p in probs}
    translated = json.load(open(stage5.TRANSLATED))
    reps = load_replays()
    lp = replay_logprobs(reps)
    os.makedirs(RUN, exist_ok=True)
    print("weights, out of fold:", flush=True)
    W = weights(reps, lp)
    json.dump({p: {"w": v["w"], "scorer": dict(zip(rp.FEATURES, v["scorer"])), "loglik": v["loglik"]}
               for p, v in W.items()}, open(os.path.join(RUN, "weights.json"), "w"), indent=1)
    vd.OWN = 200                                        # the oracle's statements of its own are not capped
    lists = []
    for pid in rp.PILOT:
        dom, dpath, methods = rp.loo(units, s1, pid)
        ref_lines = [norm(" ".join(vocab.expressed_lines(u))) for u in units[pid] if u["kind"] == "write"]
        for cond in CONDS:
            for arm in ARMS:
                for r in range(LISTS):
                    prob = stage5.problem_for(pid, cond, dom, dpath, methods, s1, by, translated)
                    prob.__class__ = Chooser
                    prob.own = arm == "c"
                    prob.show_own_count = False
                    lists.append({"arm": arm, "cond": cond, "pid": pid, "list": r, "prob": prob, "dom": dom,
                                  "ref": ref_lines, "done": [], "own": [], "verdict": None, "menus": [],
                                  "gates": 0, "on_reference": 0, "limit": stage5.LIMIT * len(units[pid])})
    turn = 0
    while any(x["verdict"] is None for x in lists):
        turn += 1
        pending = []
        for x in lists:
            if x["verdict"] is not None:
                continue
            prob = x["prob"]
            if len(x["done"]) >= x["limit"]:
                x["verdict"] = "too long"
                continue
            opened = x["arm"] == "c" and gate(prob, x["done"], x["ref"])
            prob.gate_open = opened                     # the filter is applied after the cached menu
            menu = prob.menu(x["done"])
            if not menu:
                x["verdict"] = "nothing can be done"
                continue
            text = prob.prompt(x["done"])
            x["menu"], x["opened"] = menu, opened
            if opened:
                d, job = request("generate", text, LISTS, stage5.SYSTEM)
            else:
                d, job = request("score", text, len(menu), SYSTEM_MENU)
            x["req"] = d
            pending.append((x, job))
        if args.dry:
            for x, _ in pending:
                print(f"  {x['arm']:2s} {x['cond']:10s} {x['pid']:30s} list {x['list']}: menu {len(x['menu'])}, "
                      f"gate {'open' if x['opened'] else 'closed'}", flush=True)
            return
        print(f"turn {turn}: {len(pending)} lists building", flush=True)
        scores = {j["out_dir"]: j for x, j in pending if j and not x["opened"]}
        gens = {j["out_dir"]: j for x, j in pending if j and x["opened"]}
        run_score(cfg, list(scores.values()))
        stage5.run_model(cfg, list(gens.values()), os.path.join(RUN, "gen_batch.json"))
        for x, _ in pending:
            prob, menu = x["prob"], x["menu"]
            x["menus"].append(len(menu))
            nl = next_line(prob, x["done"], x["ref"])
            extra = None
            if x["opened"]:
                x["gates"] += 1
                reply = open(os.path.join(x["req"], f"sample_{x['list']:02d}.response.txt"), errors="replace").read()
                i, extra = stage5.parse(reply, menu)
                if i is None:
                    x["verdict"], x["reply"] = extra, reply[:200]
                    continue
            else:
                l = [s["logprob"] for s in json.load(open(os.path.join(x["req"], "scores.json")))]
                w = 0.0 if x["arm"] == "a0" else W[x["pid"]]["w"]
                if w:
                    entries, prev = rp.describe(prob, x["dom"], x["done"], menu)
                    feats = rp.features({"entries": entries, "prev": prev}, W[x["pid"]]["logp"])
                    sc = [sum(a * b for a, b in zip(f, W[x["pid"]]["scorer"])) for f in feats]
                else:
                    sc = [0.0] * len(l)
                p = rp.softmax([(a + w * b) / T for a, b in zip(l, sc)])
                i = draw(p, f"{SEED + x['list']}:{x['arm']}:{x['cond']}:{x['pid']}:{turn}")
            e = menu[i]
            done = x["done"] + [e["step"]]
            if extra is not None:
                prob.own_text[e["step"][1][0]] = extra
                prob._menus.clear()
                ok = prob.code(prob.plan(done)) is not None
                x["own"].append({"line": extra, "refused": not ok, "the reference's next line": norm(extra) == nl})
                if not ok:
                    x["verdict"] = "a statement of its own refused"
                    continue
            elif any(norm(y) == nl for y in e["adds"]):
                x["on_reference"] += 1
            x["done"] = done
            if e["closes"] or (extra is not None and extra.strip() == "endmodule"):
                bench, _, fam, problem, ad = by[x["pid"]]
                ok, lines = stage5.judge(prob, done, ad, problem, cfg, tools)
                x["verdict"] = "pass" if ok else "fails its check"
                x["module"] = lines
        save(lists)
    save(lists, final=True)


def save(lists, final=False):
    keep = ("arm", "cond", "pid", "list", "own", "verdict", "menus", "gates", "on_reference", "limit", "module", "reply")
    rows = [{k: x[k] for k in keep if k in x} | {"steps": len(x["done"]),
                                                  "done": [[n, list(a)] for n, a in x["done"]]} for x in lists]
    json.dump(rows, open(os.path.join(RUN, "lists.json"), "w"), indent=1, ensure_ascii=False)
    if final:
        summ = {}
        for arm in ARMS:
            for cond in CONDS:
                xs = [r for r in rows if r["arm"] == arm and r["cond"] == cond]
                summ[f"{arm} {cond}"] = {
                    "lists": dict(collections.Counter(r["verdict"] for r in xs)),
                    "problems_with_a_passing_list": sorted({r["pid"] for r in xs if r["verdict"] == "pass"}),
                    "mean_steps": round(sum(r["steps"] for r in xs) / max(1, len(xs)), 1),
                    "mean_turns_writing_the_references_next_line": round(sum(r["on_reference"] for r in xs) / max(1, len(xs)), 1),
                    "gates": sum(r["gates"] for r in xs),
                    "own": sum(len(r["own"]) for r in xs),
                    "own_refused": sum(o["refused"] for r in xs for o in r["own"]),
                    "own_the_references_next_line": sum(o["the reference's next line"] for r in xs for o in r["own"])}
        json.dump(summ, open(os.path.join(RUN, "summary.json"), "w"), indent=1)
        for k, v in summ.items():
            print(f"  {k:14s} {json.dumps(v)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run",))
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()

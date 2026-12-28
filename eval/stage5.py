"""Stage 5, part 1 (HRL_notes.md 5.16): the frozen model chooses on the learned domain.

For a problem of one fold, the domain is the vocabulary (actions of two or more problems) built from the other four
folds' decompositions (v5 with its feedback round, as statement units without group lists), with methods narrowing
the menu where one can continue (5.12, 5.14). The facts come in two conditions:

  reference    the reference decomposition's wide facts that some statement needs (5.14, Amendment 1)
  translated   stage 4's vote by fact on v5's predicates, with the guide (5.13, Amendment 1)

The chooser is the frozen model with the menus' prompt (learn_steps.Problem.prompt), and one entry more: a statement
of its own, at most OWN per list (5.7, Amendment 4), answered as the entry's number, a colon and one line of Verilog.
LISTS lists per problem; lists at the same point share one request, sampled LISTS times, list r taking sample r. A list
ends at endmodule (then judged by the problem's own check), an empty menu, an answer that is no entry, a statement of
its own that the rules refuse, or three times the reference's length.

    python eval/stage5.py pilot        # the 8 problems of the pilot, both conditions; resumable
    python eval/stage5.py baseline     # the direct baseline: the existing direct samples 0..3, judged
"""

import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "rtl_designs"))
os.environ.setdefault("VOCAB_SOURCE", "vocab_stage1_v5fb")

import vocab  # noqa: E402
import vocab_domain as vd  # noqa: E402
import stage4  # noqa: E402

RUN = os.path.join(HERE, "runs", "stage5_pilot")
OWN_WHEN_EMPTY = False    # 5.16, Amendment 1: a statement of the model's own only when the menu is otherwise empty
LISTS = 2                 # the pilot's lists per problem and condition (5.16)
OWN = vd.OWN              # statements of the model's own per list (Amendment 4)
LIMIT = 3                 # a list ends at LIMIT times the reference's length
CONFIG = os.path.join("executor", "proposer_config.json")   # the proposer's sampled configuration
TRANSLATED = os.path.join(HERE, "runs", "stage4_v5fb", "summary_by_fact_vocab_stage1_v5fb.json")
SYSTEM = ("You are a careful digital designer. You answer with one number and nothing else; or, to write a statement "
          "of your own, with that entry's number, a colon, and one line of Verilog.")


class Chooser(vd.LearnedProblem):
    """A learned-domain problem for the model chooser: its own statements, its facts shown by name."""

    def facts_text(self):
        out = []
        for f in self.facts:
            if f[0] in ("own_slot", "own_used"):
                continue
            out.append("(" + " ".join([f[0]] + [self.table.get(a, a) for a in f[1:]]) + ")")
        return "\n".join(out)

    def menu(self, done, look_ahead=True):
        entries = vd.LearnedProblem.menu(self, done, look_ahead)
        if OWN_WHEN_EMPTY:
            others = [e for e in entries if e["step"][0] != "write_own_statement"]
            return others or entries                  # 5.16, Amendment 1: one's own only when nothing else is
        return entries

    def prompt(self, done):
        text = vd.learn_steps.Problem.prompt(self, done)
        menu = self.menu(done)
        own = [i for i, e in enumerate(menu, 1) if e["step"][0] == "write_own_statement"]
        if own:
            i = own[0]
            left = sum(1 for o in self.table if o.startswith("own")) - sum(1 for n, _ in done if n == "write_own_statement")
            count = f" ({left} of {OWN} left)" if getattr(self, "show_own_count", True) else ""
            text = re.sub(rf"(?ms)^{i}\. \(write_own_statement [^)]*\)\n.*?(?=^\d+\. \(|\n\nChoose the one step)",
                          f"{i}. A statement of your own{count}: one line of Verilog that no entry "
                          f"above writes. To choose it, answer {i}: followed by the line.\n", text)
            text = text.rstrip() + (f" If no entry writes the line the module needs next, choose entry {i} and write "
                                    f"the line yourself.")
        return text


def problem_for(pid, cond, dom, dpath, methods, s1, by, translated):
    steps = s1[pid]["kept"]["steps"]
    if cond == "reference":
        need = {json.dumps(f) for f in stage4.needed_facts(steps, wide=True)}
        facts = [f for f in stage4.wide_facts(steps) if json.dumps(f) in need]
    else:
        facts = translated["conditions"]["guide"]["per_problem"][pid]["voted"]
    return Chooser(dom, dpath, facts, pid, by[pid][3].extra["spec"].strip(), methods, own=True)


def pilot_problems(probs, fold_of, walked):
    """4 counters and 4 FSMs whose reference walks with methods (5.14, check 3), one per fold in fold order, the
    first by id within a fold."""
    fam = {p[1]: p[2] for p in probs}
    out = []
    for family in ("counter", "fsm"):
        chosen = []
        for f in range(vocab.FOLDS):
            c = sorted(p for p in walked if fam[p] == family and fold_of[p] == f)
            if c and len(chosen) < 4:
                chosen.append(c[0])
        out += chosen
    return out


def parse(reply, menu):
    """(index into the menu, the statement of its own or None), or (None, why)."""
    text = reply.strip()
    m = re.match(r"\s*(\d+)\s*(?:[:.)\-]\s*(.*))?", text, re.S)
    if not m:
        return None, "no entry"
    i = int(m.group(1)) - 1
    if not 0 <= i < len(menu):
        return None, "no entry"
    if menu[i]["step"][0] != "write_own_statement":
        return i, None
    rest = (m.group(2) or "").strip()
    rest = re.sub(r"^```\w*\s*|\s*```$", "", rest).strip()
    line = rest.splitlines()[0].strip() if rest else ""
    return (i, line) if line else (None, "a statement of its own, with no line")


def judge(prob, done, ad, problem, cfg, tools):
    lines = prob.code(prob.plan(done)) or []
    with tempfile.TemporaryDirectory() as w:
        v = os.path.join(w, "m.v")
        open(v, "w").write("\n".join(lines) + "\n")
        with tempfile.TemporaryDirectory() as w2:
            return ad.functional(problem, v, w2, tools, cfg["timeouts_s"])[0], lines


def generated(d, n):
    import rtl_eval
    g = os.path.join(d, "gen.json")
    return os.path.exists(g) and json.load(open(g)).get("n") == n and \
        json.load(open(g)).get("request_sha256") == rtl_eval.sha256_file(os.path.join(d, "request.json"))


def run_model(cfg, jobs, batch):
    if not jobs:
        return
    json.dump(jobs, open(batch, "w"), indent=1)
    cmd = [os.path.join(ROOT, cfg["executor"]["binary"]), "--batch", batch, "--config", os.path.join(ROOT, CONFIG),
           "--n", str(LISTS)]
    print(f"    {len(jobs)} request(s) to the model", flush=True)
    if subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode != 0:
        sys.exit("error: the executor failed; rerun to resume")


def cmd_pilot(args):
    probs, cfg, tools, fold_of, s1, units = vd.load()
    by = {p[1]: p for p in probs}
    walked = json.load(open(os.path.join(vd.RUN, "walk.json")))["per_problem"]
    walked = [p for p in walked if walked[p]["methods"].get("walks")]
    pids = pilot_problems(probs, fold_of, walked)
    translated = json.load(open(TRANSLATED))
    os.makedirs(RUN, exist_ok=True)
    print("pilot problems:", pids, flush=True)
    doms = {}
    for f in sorted({fold_of[p] for p in pids}):
        train = {p: u for p, u in units.items() if fold_of[p] != f}
        dom = vd.Domain(train, s1)
        dpath = os.path.join(RUN, f"domain_fold{f}.hddl")
        open(dpath, "w").write(dom.text)
        doms[f] = (dom, dpath, vd.learned_methods(train, dom))
        print(f"  fold {f}: {len(dom.actions)} actions, methods for {len(doms[f][2])} headers", flush=True)
    lists = []
    for cond in ("reference", "translated"):
        for p in pids:
            dom, dpath, methods = doms[fold_of[p]]
            for r in range(LISTS):
                lists.append({"cond": cond, "pid": p, "list": r, "prob": problem_for(p, cond, dom, dpath, methods, s1, by,
                                                                                    translated),
                              "done": [], "own": [], "verdict": None, "menus": [], "prompt_chars": [],
                              "limit": LIMIT * len(units[p])})
    turn = 0
    while any(x["verdict"] is None for x in lists):
        turn += 1
        groups = collections.defaultdict(list)
        for x in lists:
            if x["verdict"] is not None:
                continue
            prob = x["prob"]
            if len(x["done"]) >= x["limit"]:
                x["verdict"] = "too long"
                continue
            menu = prob.menu(x["done"])
            if not menu:
                x["verdict"] = "nothing can be done"
                continue
            text = prob.prompt(x["done"])
            x["menu"] = menu
            key = (x["cond"], x["pid"], hashlib.sha256(text.encode()).hexdigest()[:12])
            groups[key].append((x, text))
        jobs, where = [], {}
        for key, xs in groups.items():
            cond, pid, h = key
            d = os.path.join(RUN, cond, pid, f"turn_{turn:03d}", h)
            os.makedirs(d, exist_ok=True)
            req = os.path.join(d, "request.json")
            body = json.dumps({"system": SYSTEM, "user": xs[0][1]}, indent=1)
            if not os.path.exists(req) or open(req).read() != body:
                open(req, "w").write(body)
            if not generated(d, LISTS):
                jobs.append({"request": req, "out_dir": d})
            where[key] = d
        active = sum(len(v) for v in groups.values())
        print(f"turn {turn}: {active} lists building", flush=True)
        run_model(cfg, jobs, os.path.join(RUN, "batch.json"))
        for key, xs in groups.items():
            for x, text in xs:
                prob, menu = x["prob"], x["menu"]
                x["menus"].append(len(menu))
                x["prompt_chars"].append(len(text))
                reply = open(os.path.join(where[key], f"sample_{x['list']:02d}.response.txt"), errors="replace").read()
                i, extra = parse(reply, menu)
                if i is None:
                    x["verdict"] = extra
                    x["reply"] = reply[:200]
                    continue
                e = menu[i]
                done = x["done"] + [e["step"]]
                if extra is not None:                      # a statement of its own
                    prob.own_text[e["step"][1][0]] = extra
                    prob._menus.clear()
                    if prob.code(prob.plan(done)) is None:
                        x["verdict"] = "a statement of its own refused"
                        x["own"].append({"line": extra, "refused": True})
                        continue
                    x["own"].append({"line": extra})
                x["done"] = done
                closes = e["closes"] or (extra is not None and extra.strip() == "endmodule")
                if closes:
                    bench, _, fam, problem, ad = by[x["pid"]]
                    ok, lines = judge(prob, done, ad, problem, cfg, tools)
                    x["verdict"] = "pass" if ok else "fails its check"
                    x["module"] = lines
        save(lists)
    save(lists, final=True)


def save(lists, final=False):
    rows = [{k: v for k, v in x.items() if k not in ("prob", "menu")} | {"steps": len(x["done"])} for x in lists]
    for r in rows:
        r["done"] = [[n, list(a)] for n, a in r["done"]]
    json.dump(rows, open(os.path.join(RUN, "lists.json"), "w"), indent=1, ensure_ascii=False)
    if final:
        summ = {}
        for cond in ("reference", "translated"):
            xs = [r for r in rows if r["cond"] == cond]
            summ[cond] = {"lists": dict(collections.Counter(r["verdict"] for r in xs)),
                          "problems_with_a_passing_list": sorted({r["pid"] for r in xs if r["verdict"] == "pass"}),
                          "own_statements": sum(len(r["own"]) for r in xs),
                          "own_share_in_passing": [round(len(r["own"]) / max(1, r["steps"]), 3) for r in xs
                                                   if r["verdict"] == "pass"],
                          "mean_menu": round(sum(sum(r["menus"]) for r in xs) / max(1, sum(len(r["menus"]) for r in xs)), 1),
                          "mean_prompt_chars": round(sum(sum(r["prompt_chars"]) for r in xs)
                                                     / max(1, sum(len(r["prompt_chars"]) for r in xs)))}
        json.dump(summ, open(os.path.join(RUN, "summary.json"), "w"), indent=1)
        print(json.dumps(summ), flush=True)


def cmd_baseline(args):
    """The direct baseline: the existing direct run's samples 0..3 (the executor's settings) for the pilot's
    problems, judged by their own check. No model."""
    import benchmarks
    probs, cfg, tools, fold_of, s1, units = vd.load()
    by = {p[1]: p for p in probs}
    walked = json.load(open(os.path.join(vd.RUN, "walk.json")))["per_problem"]
    walked = [p for p in walked if walked[p]["methods"].get("walks")]
    out = {}
    for p in pilot_problems(probs, fold_of, walked):
        bench, _, fam, problem, ad = by[p]
        d = os.path.join(HERE, "runs", "direct_scalebench" if bench == "scalebench" else "direct", bench, p)
        verdicts = []
        for i in range(4):
            resp = os.path.join(d, f"sample_{i:02d}.response.txt")
            saved = os.path.join(d, f"sample_{i:02d}.v")          # the module the harness extracted, when kept
            if os.path.exists(saved):
                module = open(saved, errors="replace").read()
            elif os.path.exists(resp):
                module = benchmarks.RTLLM2.extract(open(resp, errors="replace").read(), problem.top)
            else:
                verdicts.append("no sample")
                continue
            with tempfile.TemporaryDirectory() as w:
                v = os.path.join(w, "m.v")
                open(v, "w").write(module)
                with tempfile.TemporaryDirectory() as w2:
                    verdicts.append("pass" if ad.functional(problem, v, w2, tools, cfg["timeouts_s"])[0] else "fails")
        out[p] = verdicts
        print(f"  {p:36s} {verdicts}", flush=True)
    json.dump(out, open(os.path.join(RUN, "baseline.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pilot")
    sub.add_parser("baseline")
    ap.add_argument("--own-when-empty", action="store_true",
                    help="5.16, Amendment 1: a statement of its own only when no other entry is offered")
    args = ap.parse_args()
    global RUN, OWN_WHEN_EMPTY
    if args.own_when_empty:
        OWN_WHEN_EMPTY = True
        RUN = RUN + "_own_when_empty"
    os.makedirs(RUN, exist_ok=True)
    {"pilot": cmd_pilot, "baseline": cmd_baseline}[args.cmd](args)


if __name__ == "__main__":
    main()

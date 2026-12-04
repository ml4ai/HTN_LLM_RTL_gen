#!/usr/bin/env python3
"""The HRL system on actual benchmark problems (HRL_notes.md 9.6, "The pivot"):
the H-T arm of HRL_notes.md 4.1 on the VerilogEval v2 and RTLLM 2.0 problems the
three families of these notes can express.

    python eval/hrl_bench.py route          # the agreement rule on the saved translations; no model
    python eval/hrl_bench.py check          # the hand-written lists through the menus, on the benchmarks' testbenches; no model
    python eval/hrl_bench.py lists --tag T --runs 20 [--scorer S --weight W]    # the chooser's lists; the model
    python eval/hrl_bench.py convert --tag T --out eval/runs/hrl_bench_T_ht    # H-T samples for rtl_eval.py

A problem's facts come from translating its description (eval/translate.py),
20 times, with the agreement rule of eval/pipeline.py: a plan is used only if
more than half of the 20 translations agree on it (LLM_RTL_code_generation.md
8.6.10). The translations are those saved by the earlier pipeline's runs. The
chooser sees the benchmark's own description and the agreed facts (HRL_notes.md
4.1), on the reduced domain of the family the facts name (family_of), as in
training (researcher decision, 2026-11-27). Its lists are built with
nothing simulated (learn_steps.build_lists, judge=False); rtl_eval.py judges
the modules afterwards.

The fall-back (HRL_notes.md 4.1): a problem with no agreed plan, or a list that
does not finish, takes the direct prompt's sample of the same index, with
VerilogEval's rules on for VerilogEval (eval/runs/direct_rules) and the plain
direct prompt for RTLLM (eval/runs/direct), as the earlier pipeline's
fall-back did.
"""

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import checks  # noqa: E402
import learn_ground as lg  # noqa: E402
import learn_steps as ls  # noqa: E402
import pipeline  # noqa: E402
import rtl_eval  # noqa: E402
import translate  # noqa: E402

OUT = os.path.join(HERE, "runs", "hrl_bench")
MANIFESTS = {"g2_vote": "rtl_designs/pilot/pilot.json", "g2_heldout_vote": "rtl_designs/pilot/heldout.json",
             "g2_nearmiss_vote": "rtl_designs/pilot/nearmiss.json"}
# The problems the three families express (LLM_RTL_code_generation.md 8.6.8 and 8.6.11), with the run whose
# saved translations each has.
PROBLEMS = {
    "counter_12": ("rtllm-2", "wrap_counter", "g2_vote"),
    "Prob067_countslow": ("verilog-eval-v2", "wrap_counter", "g2_heldout_vote"),
    "Prob035_count1to10": ("verilog-eval-v2", "wrap_counter", "g2_nearmiss_vote"),
    "Prob037_review2015_count1k": ("verilog-eval-v2", "wrap_counter", "g2_nearmiss_vote"),
    "Prob038_count15": ("verilog-eval-v2", "wrap_counter", "g2_nearmiss_vote"),
    "Prob040_count10": ("verilog-eval-v2", "wrap_counter", "g2_nearmiss_vote"),
    "Prob109_fsm1": ("verilog-eval-v2", "table_fsm", "g2_vote"),
    "Prob119_fsm3": ("verilog-eval-v2", "table_fsm", "g2_vote"),
    "Prob107_fsm1s": ("verilog-eval-v2", "table_fsm", "g2_heldout_vote"),
    "Prob120_fsm3s": ("verilog-eval-v2", "table_fsm", "g2_heldout_vote"),
    "Prob121_2014_q3bfsm": ("verilog-eval-v2", "table_fsm", "g2_nearmiss_vote"),
    "Prob136_m2014_q6": ("verilog-eval-v2", "table_fsm", "g2_nearmiss_vote"),
    "Prob138_2012_q2fsm": ("verilog-eval-v2", "table_fsm", "g2_nearmiss_vote"),
    "fsm": ("rtllm-2", "mealy_detector", "g2_vote"),
    "pulse_detect": ("rtllm-2", "mealy_detector", "g2_heldout_vote"),
    "Prob129_ece241_2013_q8": ("verilog-eval-v2", "mealy_detector", "g2_vote"),
}
FALLBACK = {"verilog-eval-v2": os.path.join(HERE, "runs", "direct_rules"),
            "rtllm-2": os.path.join(HERE, "runs", "direct")}
VOTES = 20


def routes():
    path = os.path.join(OUT, "routes.json")
    if not os.path.exists(path):
        sys.exit(f"error: {path} missing; run `route` first")
    return json.load(open(path))


def family_of(problem_text):
    """The family, read off the translated facts by a fixed rule, as the system may at evaluation: nothing but
    the problem itself. None if the facts name none of the three."""
    import problem_compiler
    _, facts, _ = problem_compiler.compile_text(problem_text)
    kinds = {f[0] for f in facts}
    if "wrap_counter" in kinds:
        return "wrap_counter"
    if "table_fsm" in kinds:
        return "table_fsm"
    if "sequence_detector" in kinds and "mealy" in kinds:
        return "mealy_detector"
    return None


def case_of(pid, r, cfg):
    """The chooser's problem: the agreed facts, and the benchmark's own description. The family that picks the
    reduced domain is read off the facts (family_of); PROBLEMS only says which problems are in scope."""
    bench, listed, _ = PROBLEMS[pid]
    family = family_of(r["problem"])
    if family != listed:
        sys.exit(f"error: {pid}: the facts give family {family}, the problem list {listed}")
    spec = rtl_eval.bench_adapter(cfg, bench).load(pid).extra["spec"]
    return family, {"tag": pid, "problem": r["problem"], "what": spec.strip(), "tb": ""}


def cmd_route(args, cfg, tools):
    os.makedirs(OUT, exist_ok=True)
    base, out = pipeline.TRANSLATION, {}
    for pid, (bench, family, tag) in PROBLEMS.items():
        pipeline.TRANSLATION = base + "_" + tag
        ctx = translate.setup(os.path.abspath(args.config), os.path.join(rtl_eval.ROOT, MANIFESTS[tag]))
        r = pipeline.route(bench, pid, ctx, votes=VOTES)
        out[pid] = {"bench": bench, "family": family, "translations": pipeline.TRANSLATION,
                    "route": r["route"], "status": r.get("status"), "reason": r.get("reason"),
                    "groups": r.get("ballot", {}).get("groups"), "problem": r.get("problem")}
        print(f"  {pid:28s} {family:15s} {r['route']:6s} {r.get('reason', '')}", flush=True)
    pipeline.TRANSLATION = base
    with open(os.path.join(OUT, "routes.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"{sum(r['route'] == 'plan' for r in out.values())} of {len(out)} problems have an agreed plan; "
          f"written to {OUT}/routes.json")


def cmd_check(args, cfg, tools):
    """No model: on each problem with an agreed plan, the hand-written methods' list must be reachable through the
    HRL menus, and its templates' module must pass the benchmark's own testbench."""
    to, rows = cfg["timeouts_s"], []
    for pid, r in routes().items():
        if r["route"] != "plan":
            continue
        family, case = case_of(pid, r, cfg)
        p = ls.Problem(family, case, os.path.join(OUT, "work", pid))
        steps = lg.frontier(family, case)
        missing, at = ls.walk(p, steps)
        row = {"pid": pid, "family": family, "reachable": missing is None}
        if missing is not None:
            row["off_menu"] = f"step {at + 1}: ({' '.join([missing[0]] + list(missing[1]))})"
        lines = p.code(p.plan(steps))
        ad = rtl_eval.bench_adapter(cfg, r["bench"])
        prob = ad.load(pid)
        with tempfile.TemporaryDirectory() as w:
            v = os.path.join(w, "module.v")
            with open(v, "w") as f:
                f.write("\n".join(lines or []) + "\n")
            row["syntax"], _ = checks.syntax(v, w, tools, to)
            row["functional"], row["bench_code"], log = ad.functional(prob, v, w, tools, to)
            if not row["functional"]:
                row["log_tail"] = log[-400:]
        rows.append(row)
        print(f"  {pid:28s} {family:15s} reachable={row['reachable']} syntax={row['syntax']} "
              f"functional={row['functional']} {row.get('off_menu', '')}", flush=True)
    with open(os.path.join(OUT, "check.json"), "w") as f:
        json.dump(rows, f, indent=1)
    ok = sum(r["reachable"] and r["functional"] for r in rows)
    print(f"{ok} of {len(rows)} agreed problems: the hand-written list is reachable through the menus and passes "
          f"the benchmark's testbench")


def cmd_lists(args, cfg, tools):
    """The chooser's lists on every problem with an agreed plan, by family, with nothing simulated."""
    rs = routes()
    chooser = None
    if args.policy == "scorer" or (args.policy == "combined" and args.weight):
        import scorer as scorer_module
        chooser = scorer_module.Scorer(args.scorer)
    for family in ("wrap_counter", "mealy_detector", "table_fsm"):
        pids = [pid for pid, r in rs.items() if r["route"] == "plan" and r["family"] == family]
        if not pids:
            continue
        base = os.path.join(rtl_eval.HERE, "runs", f"hrl_bench_{args.tag}", family)
        if os.path.exists(os.path.join(base, "verdicts.json")):
            print(f"{family}: already done")
            continue
        os.makedirs(base, exist_ok=True)
        cases = [case_of(pid, rs[pid], cfg)[1] for pid in pids]
        problems = [ls.Problem(family, c, os.path.join(base, c["tag"])) for c in cases]
        meta = {"created": rtl_eval.now(), "family": family, "problems": pids, "runs": args.runs,
                "policy": args.policy, "weight": args.weight, "judge": False,
                "scorer": args.scorer and {"path": os.path.abspath(args.scorer),
                                           "sha256": rtl_eval.sha256_file(args.scorer)},
                "sha256": {"domain": rtl_eval.sha256_file(ls.lf.DOMAIN),
                           "learn_steps": rtl_eval.sha256_file(ls.__file__)}}
        with open(os.path.join(base, "run.json"), "w") as f:
            json.dump(meta, f, indent=1)
        keys = [(p, r) for p in range(len(cases)) for r in range(args.runs)]
        done, verdicts, trail, _, _ = ls.build_lists(problems, cases, keys, base, cfg, tools, args.policy, args.runs,
                                                     scorer=chooser, weight=args.weight, judge=False)
        for k in keys:
            if k not in verdicts:
                verdicts[k] = {"steps": len(done[k]), "stage": "not finished"}
        with open(os.path.join(base, "verdicts.json"), "w") as f:
            json.dump({f"{cases[p]['tag']}/{r}": dict(v, list=lg.show(done[(p, r)]).splitlines(), trail=trail[(p, r)])
                       for (p, r), v in verdicts.items()}, f, indent=1)
        print(f"{family}: {sum(v['stage'] == 'finished' for v in verdicts.values())} of {len(keys)} lists finished")


def cmd_convert(args, cfg, tools):
    """H-T in rtl_eval.py's format: sample i of a problem is list i's module, or the fall-back's sample i."""
    rs, n = routes(), cfg["ladder"]["n"]
    summary = {}
    for pid, r in rs.items():
        bench, family = r["bench"], r["family"]
        d = os.path.join(args.out, bench, pid)
        os.makedirs(d, exist_ok=True)
        fb = os.path.join(FALLBACK[bench], bench, pid)
        vd = {}
        if r["route"] == "plan":
            vd = json.load(open(os.path.join(rtl_eval.HERE, "runs", f"hrl_bench_{args.tag}", family, "verdicts.json")))
            family_, case = case_of(pid, r, cfg)
            p = ls.Problem(family_, case, os.path.join(OUT, "work", pid))
        samples, ends = [], {}
        for i in range(n):
            v = vd.get(f"{pid}/{i}")
            stage = v["stage"] if v else "no agreed plan"
            ends[stage] = ends.get(stage, 0) + 1
            target = os.path.join(d, f"sample_{i:02d}.response.txt")
            if v and v["stage"] == "finished":
                steps = [(s, list(a)) for s, a in lg.answer_steps("```\n" + "\n".join(v["list"]) + "\n```")[0]]
                code = "\n".join(p.code(p.plan(steps)))
                text = f"[BEGIN]\n{code}\n[DONE]\n" if bench == "verilog-eval-v2" else f"```verilog\n{code}\n```\n"
                with open(target, "w") as f:
                    f.write(text)
                samples.append({"finish_reason": "list", "generated_tokens": 0, "source": "list"})
            else:
                shutil.copy(os.path.join(fb, f"sample_{i:02d}.response.txt"), target)
                g = json.load(open(os.path.join(fb, "gen.json")))["samples"][i]
                samples.append(dict(g, source="fallback", stage=stage))
        with open(os.path.join(d, "gen.json"), "w") as f:
            json.dump({"n": n, "mode": "sampled", "samples": samples}, f, indent=1)
        summary[pid] = ends
    meta = {"created": rtl_eval.now(), "arm": "H-T", "mode": "sampled", "n": n,
            "lists": f"eval/runs/hrl_bench_{args.tag}", "fallback": FALLBACK,
            "benchmarks": {b: json.load(open(os.path.join(FALLBACK[b], "run.json")))["benchmarks"][b]
                           for b in sorted({r["bench"] for r in rs.values()})},
            "how_lists_end": summary}
    with open(os.path.join(args.out, "run.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=os.path.join(HERE, "eval_config.json"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("route")
    sub.add_parser("check")
    s = sub.add_parser("lists")
    s.add_argument("--tag", required=True)
    s.add_argument("--runs", type=int, default=20)
    s.add_argument("--policy", choices=["model", "combined", "random"], default="combined",
                   help="random: a uniform draw, no model; for testing the arm's plumbing only")
    s.add_argument("--scorer")
    s.add_argument("--weight", type=float, default=0.0)
    s = sub.add_parser("convert")
    s.add_argument("--tag", required=True)
    s.add_argument("--out", required=True)
    args = ap.parse_args()
    if getattr(args, "out", None):
        args.out = os.path.abspath(args.out)
    cfg, tools = rtl_eval.load_config(os.path.abspath(args.config))
    {"route": cmd_route, "check": cmd_check, "lists": cmd_lists, "convert": cmd_convert}[args.cmd](args, cfg, tools)


if __name__ == "__main__":
    main()

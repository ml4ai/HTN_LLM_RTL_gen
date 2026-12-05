#!/usr/bin/env python3
"""ScaleBench (hkust-zhiyao/CorrectRTL, ScaleBench/) for the harness and for
training (HRL_notes.md 4.4, Amendment 1).

ScaleBench has no testbenches. A case passes when it is proven equivalent to
its reference. So:

  - the test verdict is the benchmark's own open-source route,
    scripts/verify_yosys.py, with Yosys 0.65 or newer: `equivalent` passes,
    `non_equivalent` fails, and `hold` (inconclusive) is its own code, "H",
    counted as a failure in the headline and reported apart;
  - the training reward is a testbench made from a training problem's
    interface: clock and reset from its port names, reset held for the first
    cycles, then random inputs from a seed fixed per problem, and every output
    compared with the reference's, cycle by cycle. It reads the reference,
    which training may do for training problems (4.4); it is never run on a
    test problem.

The prompt is VerilogEval v2's spec-to-RTL template with the case's spec.txt
as the question, as for the generated problems (HRL_notes.md 4.2): rules off
for the direct arm, on for the rules-on arm. The spec names the module and its
interface.

    python eval/scalebench.py selftest-harness [--cases a,b,...]   # the reference against itself passes, the stub fails
"""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import benchmarks  # noqa: E402
from checks import compile_run, iverilog_cmd  # noqa: E402

COMMIT = "83667827dd84b8b08a603dbc53d94ac2953b4779"
PATH = os.path.expanduser("~/benchmarks/CorrectRTL/ScaleBench")
YOSYS = "/opt/anaconda3/envs/yosys/bin/yosys"     # 0.71, built for ScaleBench's verifier
READER = "/usr/local/bin/yosys"                   # the pinned 0.60, for synthesis and for reading interfaces
VERIFY_SECONDS = 1200                             # the whole verifier, all its stages; past it, a hold
# Problems the training testbench cannot grade (eval/runs/scalebench_harness_selftest.json, 2026-12-04): no reset,
# so the state is unknown in simulation and a dead stub matches. Equivalence alone for these (4.4, Amendment 2).
UNGRADED = {"input_sequence_detector_fsm"}


def config():
    """The benchmark's settings, fixed here rather than in the frozen eval_config.json."""
    return {"path": PATH, "commit": COMMIT, "in_context_examples": 0, "rules": False, "yosys": YOSYS}


class ScaleBench(benchmarks.VerilogEvalV2):
    name = "scalebench"

    def __init__(self, cfg, path):
        self.cfg, self.path = cfg, path
        self.scripts = None
        self.shots = 0
        self.rules = bool(cfg.get("rules", False))
        self.yosys = cfg.get("yosys", YOSYS)
        with open(os.path.join(path, "data", "manifest.json")) as f:
            self.cases = {c["task_id"]: c for c in json.load(f)}

    def problem_ids(self):
        return sorted(self.cases)

    def load(self, pid):
        c = self.cases[pid]
        with open(os.path.join(self.path, c["spec_path"])) as f:
            spec = f.read()
        ref = os.path.join(self.path, c["reference_path"])
        with open(ref) as f:
            golden = f.read()
        return benchmarks.Problem(bench=self.name, pid=pid, top=c["top_module"], system=self.SYSTEM,
                                  user=self.user_prompt(spec), golden=golden,
                                  extra={"ref": ref, "spec": spec, "sequential": c["is_sequential"]})

    def category(self, problem):
        return {"class": "sequential" if problem.extra["sequential"] else "combinational", "spec": "prose",
                "group": "sequential" if problem.extra["sequential"] else "combinational"}

    @staticmethod
    def extract(content, top="TopModule"):
        """The code between [BEGIN] and [DONE], as the template asks; else
        RTLLM's rule: the last fenced block that defines `top`, and so on."""
        m = re.search(r"\[BEGIN\](.*?)\[DONE\]", content, re.S)
        if m and benchmarks.has_module(m.group(1)):
            return m.group(1).strip("\n") + "\n"
        return benchmarks.RTLLM2.extract(content, top)

    def equivalent(self, problem, sample_path, workdir):
        """verify_yosys.py on the sample: ("equivalent" | "non_equivalent" | "hold", log)."""
        out = os.path.join(workdir, "sec")
        cmd = [sys.executable, os.path.join(self.path, "scripts", "verify_yosys.py"), "--case", problem.pid,
               "--candidate", sample_path, "--output", out, "--yosys", self.yosys]
        try:
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=VERIFY_SECONDS)
        except subprocess.TimeoutExpired:
            return "hold", "the verifier did not finish"
        return {0: "equivalent", 1: "non_equivalent"}.get(run.returncode, "hold"), run.stdout + run.stderr

    def functional(self, problem, sample_path, workdir, tools, timeouts):
        """(passed, code, log). The verdict is the verifier's: "." equivalent,
        "F" non_equivalent. A hold fails, as agreed; its code is the second
        verdict of Amendment 2, the training testbench against the reference:
        "h" if the sample matches the reference on every check, "H" if not, or
        if the testbench cannot grade the problem (UNGRADED)."""
        status, log = self.equivalent(problem, sample_path, workdir)
        if status != "hold":
            return status == "equivalent", "." if status == "equivalent" else "F", log
        if problem.pid in UNGRADED:
            return False, "H", log + "\nsecond verdict: none (the testbench cannot grade this problem)"
        reward, checks_ = graded(problem, sample_path, tools)
        log += f"\nsecond verdict: the training testbench scores {reward:.4f} over {checks_} checks"
        return False, ("h" if reward == 1.0 else "H"), log

    def train_reward(self, problem, sample_path, workdir, tools):
        """For a training problem only (4.4): (reward, passed). Passed means
        proven equivalent. The reward is the training testbench's graded
        score, or, for a problem it cannot grade, 1 if proven equivalent and 0
        otherwise (Amendment 2)."""
        status, _ = self.equivalent(problem, sample_path, workdir)
        passed = status == "equivalent"
        if problem.pid in UNGRADED:
            return float(passed), passed
        return (1.0 if passed else graded(problem, sample_path, tools)[0]), passed


# ---------------------------------------------------------------------------
# The training reward: a testbench made from the interface

CLOCK = re.compile(r"^(clk|clock|clk_i|i_clk|clk_in|sys_clk|clock_i)$", re.I)
RESET = re.compile(r"^(a?rst|a?reset|rst_?n|reset_?n|a?resetn|n_?rst|n_?reset|rst_i|rst_ni|reset_i|i_rst|i_rst_n|aresetn)$", re.I)


def interface(reference, top, yosys=READER):
    """[(name, direction, width)] of the module's ports, from Yosys's JSON of
    the reference read as an interface."""
    with tempfile.TemporaryDirectory() as w:
        js = os.path.join(w, "ports.json")
        run = subprocess.run([yosys, "-q", "-p", f"read_verilog -sv -lib {reference}; write_json {js}"],
                             capture_output=True, text=True, timeout=120)
        if run.returncode or not os.path.exists(js):
            raise ValueError(f"yosys could not read {reference}: {run.stderr[-400:]}")
        mods = json.load(open(js))["modules"]
    mod = mods.get(top) or next(m for n, m in mods.items() if n.endswith(top))
    return [(n, p["direction"], len(p["bits"])) for n, p in mod["ports"].items()]


def roles(ports):
    """The clock, the reset and whether it is active low, read off the port
    names. Raises if there is no single clock."""
    ins = [(n, w) for n, d, w in ports if d == "input"]
    clocks = [n for n, w in ins if w == 1 and CLOCK.match(n)]
    if len(clocks) != 1:
        raise ValueError(f"cannot tell the clock among {[n for n, _ in ins]}")
    resets = [n for n, w in ins if w == 1 and RESET.match(n)]
    reset = resets[0] if len(resets) == 1 else None
    low = bool(reset and (re.search(r"(n|_ni)$", reset, re.I) or re.match(r"^n_?(rst|reset)", reset, re.I))
               and not re.match(r"^(a?rst|a?reset)$", reset, re.I))
    return clocks[0], reset, low


def literals(reference):
    """{width: sorted values} of the sized constants in the reference, such
    as 4'b0001. Training may read a training problem's reference (4.4)."""
    out = {}
    for w, base, digits in re.findall(r"(\d+)\s*'\s*[sS]?([bBhHdDoO])\s*([0-9a-fA-F_]+)", reference):
        try:
            v = int(digits.replace("_", ""), {"b": 2, "h": 16, "d": 10, "o": 8}[base.lower()])
        except ValueError:
            continue
        out.setdefault(int(w), set()).add(v % (1 << int(w)))
    return {w: sorted(vs) for w, vs in out.items()}


def draw(rng, mode, w, pool):
    """One input value under a segment's mode."""
    if w == 1 and mode in ("rare", "often"):
        return int(rng.random() < (0.1 if mode == "rare" else 0.9))
    if mode == "literals" and pool:
        return rng.choice(pool)
    if mode == "small":
        return rng.randrange(min(4, 1 << w))
    return rng.getrandbits(w)


MODES = ("uniform", "literals", "small", "rare", "often")


def stimulus_tb(ref_top, dut_top, ports, seed, cycles=8000, reset_cycles=4, pools=None, segment=200):
    """A testbench that drives the reference and the sample with the same
    inputs and prints, after each rising edge, `CHK <output> <got> <want>`.
    The inputs come in segments of `segment` cycles, each with its own mode,
    in turn: uniform; drawn from the reference's constants of the input's
    width, with 0 and all ones (a sequence detector compares its input with
    them, and uniform inputs would almost never reach its later states);
    small values; and, for one-bit inputs, mostly 0 or mostly 1."""
    clk, rst, low = roles(ports)
    rng = random.Random(seed)
    pools = pools or {}
    ins = [(n, w) for n, d, w in ports if d == "input" and n not in (clk, rst)]
    outs = [(n, w) for n, d, w in ports if d == "output"]
    decl = lambda n, w: (f"[{w - 1}:0] " if w > 1 else "") + n
    lines = ["`timescale 1ns/1ns", "module stim_tb;", f"  reg {clk} = 0;"]
    if rst:
        lines.append(f"  reg {rst};")
    lines += [f"  reg {decl(n, w)};" for n, w in ins]
    lines += [f"  wire {decl('r_' + n, w)}; wire {decl('d_' + n, w)};" for n, w in outs]
    conn = lambda pre: ", ".join([f".{n}({n})" for n, _, _ in [(clk, 0, 0)] + ([(rst, 0, 0)] if rst else [])] +
                                 [f".{n}({n})" for n, _ in ins] + [f".{n}({pre}{n})" for n, _ in outs])
    lines += [f"  {ref_top} ref_i ({conn('r_')});", f"  {dut_top} dut_i ({conn('d_')});",
              "  always #5 " + clk + " = ~" + clk + ";", "  initial begin"]
    on, off = ("0", "1") if low else ("1", "0")
    if rst:
        lines.append(f"    {rst} = {on};")
    for n, w in ins:
        lines.append(f"    {n} = 0;")
    lines.append(f"    repeat ({reset_cycles}) @(negedge {clk});")
    if rst:
        lines.append(f"    {rst} = {off};")
    pool = {n: sorted(set(pools.get(w, [])) | {0, (1 << w) - 1}) for n, w in ins}
    for i in range(cycles):
        mode = MODES[(i // segment) % len(MODES)]
        for n, w in ins:
            lines.append(f"    {n} = {w}'h{draw(rng, mode, w, pool[n]):x};")
        lines.append(f"    @(posedge {clk}); #1;")
        for n, w in outs:
            lines.append(f'    $display("CHK {n} %h %h", d_{n}, r_{n});')
        lines.append(f"    @(negedge {clk});")
    lines += ['    $display("DONE");', "    $finish;", "  end", "endmodule", ""]
    return "\n".join(lines)


def seed_of(pid):
    return int.from_bytes(hashlib.sha256(f"scalebench stimulus {pid}".encode()).digest()[:8], "big")


def graded(problem, sample_path, tools, cycles=8000, yosys=READER):
    """The training reward of a sample: per output, the balanced accuracy
    over the values the reference takes, corrected for chance as
    learn_family.graded is ((BA - 1/N) / (1 - 1/N), floored at 0; BA if N = 1),
    averaged over the outputs. A check where the reference's value has an x
    or z is skipped. A sample that does not compile, or a simulation that
    does not finish, scores 0. Returns (reward, how many checks)."""
    ports = interface(problem.extra["ref"], problem.top, yosys)
    with tempfile.TemporaryDirectory() as w:
        ref = os.path.join(w, "ref.v")
        with open(ref, "w") as f:
            f.write(benchmarks.rename_top(problem.golden, problem.top, "scalebench_ref"))
        tb = os.path.join(w, "tb.v")
        with open(tb, "w") as f:
            f.write(stimulus_tb("scalebench_ref", problem.top, ports, seed_of(problem.pid), cycles,
                                pools=literals(problem.golden)))
        sim = os.path.join(w, "sim")
        cmd = iverilog_cmd(tools, tools["standard"]) + ["-s", "stim_tb", "-o", sim, tb, ref, sample_path]
        rc, log, timed_out = compile_run(cmd, [tools["vvp"], "-n", sim], w, {"compile": 120, "simulate": 120})
    if rc == "compile" or timed_out or "\nDONE" not in log:
        return 0.0, 0
    by = {}
    for out, got, want in re.findall(r"^CHK (\S+) (\S+) (\S+)$", log, re.M):
        if re.search(r"[xzXZ]", want):
            continue
        by.setdefault(out, {}).setdefault(want, []).append(got == want)
    if not by:
        return 0.0, 0
    rewards = []
    for values in by.values():
        n = len(values)
        ba = sum(sum(v) / len(v) for v in values.values()) / n
        rewards.append(max(0.0, (ba - 1 / n) / (1 - 1 / n)) if n > 1 else ba)
    return sum(rewards) / len(rewards), sum(len(v) for vs in by.values() for v in vs.values())


def cmd_selftest_harness(args):
    """The generated testbench must pass each reference against itself and
    fail the stuck-at-0 stub (4.4, Amendment 1). Only meaningful for cases
    with one clock; the others are reported as not supported."""
    import checks
    import rtl_eval
    _, tools = rtl_eval.load_config(os.path.join(HERE, "eval_config.json"))
    sb = ScaleBench(config(), PATH)
    ids = args.cases.split(",") if args.cases else [p for p in sb.problem_ids() if sb.cases[p]["is_sequential"]]
    rows = {}
    for pid in ids:
        p = sb.load(pid)
        try:
            roles(interface(p.extra["ref"], p.top))
        except (ValueError, StopIteration) as e:
            rows[pid] = {"status": "not supported", "why": str(e)[:200]}
            print(pid, rows[pid], flush=True)
            continue
        with tempfile.TemporaryDirectory() as w:
            same, n = graded(p, p.extra["ref"], tools)
            stub = os.path.join(w, "stub.v")
            ok, _ = checks.stub(p.extra["ref"], p.top, stub, w, tools, {"synth": 120})
            dead = graded(p, stub, tools)[0] if ok else None
        rows[pid] = {"status": "ok" if same == 1.0 and (dead is not None and dead < 1.0) else "fails",
                     "reference_vs_itself": same, "stub": dead, "checks": n}
        print(pid, rows[pid], flush=True)
    out = args.out or os.path.join(HERE, "runs", "scalebench_harness_selftest.json")
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    from collections import Counter
    print(Counter(r["status"] for r in rows.values()), "->", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest-harness")
    s.add_argument("--cases")
    s.add_argument("--out")
    args = ap.parse_args()
    {"selftest-harness": cmd_selftest_harness}[args.cmd](args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""State machines read off Verilog by Yosys (HRL_notes.md 5.9), with no model.

Yosys's FSM passes (fsm_detect, fsm_extract) find a state register and its
transition table, whatever form the code is written in: if/else, a ternary or
a case. This file runs them, reads the table from Yosys's log, and gives

  - the machine: its states (named from the module's parameters, localparams or
    enum where a code has one name), reset state, design inputs and outputs, and
    its transition function expanded over every assignment of the design inputs;
  - facts for the decomposition prompt, in fixed predicates generated here:
        (fsm_state S) (reset_state S) (transition S COND T) (output_in S COND O V)
    where COND is the design inputs' values joined by "&", or "always";
  - a comparison of two machines up to the names of their states.

A machine whose table still has an internal Yosys signal among its inputs is
reported as unclean and gets no facts.

    python eval/fsmfacts.py FILE.v TOP        # print the facts
"""

import itertools
import json
import os
import re
import subprocess
import sys
import tempfile

YOSYS = "/opt/anaconda3/envs/yosys/bin/yosys"
RESETS = re.compile(r"^(a?rst|a?reset|rst_?n|reset_?n|a?resetn|n_?rst|n_?reset|rst_i|rst_ni|reset_i|i_rst|i_rst_n|aresetn|clr|clear)$", re.I)


def _log(verilog, top):
    with tempfile.TemporaryDirectory() as w:
        src, log = os.path.join(w, "m.v"), os.path.join(w, "y.log")
        open(src, "w").write(verilog)
        script = f"read_verilog -sv {src}; hierarchy -top {top}; proc; opt -nosdff -nodffe; fsm_detect; fsm_extract; fsm_opt; fsm_info"
        r = subprocess.run([YOSYS, "-q", "-l", log, "-p", script], capture_output=True, text=True, timeout=300)
        return (open(log).read() if os.path.exists(log) else "") , r.returncode


def _names(verilog):
    """{code: name} from parameters, localparams and enums: a code with more than one name is left out."""
    seen = {}
    for m in re.finditer(r"\b(?:parameter|localparam)\b([^;]*);", verilog):
        for part in m.group(1).split(","):
            a = re.match(r"\s*(?:\[[^\]]*\]\s*)?(?:\w+\s+)?([A-Za-z_]\w*)\s*=\s*(\d+'[sS]?[bBdDhHoO][0-9a-fA-F_]+|\d+)\s*$", part)
            if a:
                seen.setdefault(_value(a.group(2)), set()).add(a.group(1))
    for m in re.finditer(r"\benum\b[^{]*\{([^}]*)\}", verilog):
        k = 0
        for item in m.group(1).split(","):
            a = re.match(r"\s*([A-Za-z_]\w*)\s*(?:=\s*(\d+'[sS]?[bBdDhHoO][0-9a-fA-F_]+|\d+))?\s*$", item)
            if a:
                k = _value(a.group(2)) if a.group(2) else k
                seen.setdefault(k, set()).add(a.group(1))
                k += 1
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def _value(lit):
    m = re.match(r"\d+'[sS]?([bBdDhHoO])([0-9a-fA-F_]+)", lit)
    if m:
        return int(m.group(2).replace("_", ""), {"b": 2, "d": 10, "h": 16, "o": 8}[m.group(1).lower()])
    return int(lit)


def machine(verilog, top):
    """The first state machine Yosys extracts, or None. A dict with states, reset, inputs, outputs, clean, and
    next/out: {(state, assignment): ...} over every assignment of the design inputs (reset held inactive)."""
    log, rc = _log(verilog, top)
    if rc != 0 or "Information on FSM" not in log:
        return None
    blk = log[log.index("Information on FSM"):]
    blk = blk[:blk.find("-------------------------------------", blk.find("Transition Table"))]
    sec = lambda title: re.findall(r"^\s+(\d+):\s+(.+?)\s*$", blk.split(title, 1)[1].split("\n\n", 1)[0], re.M)
    inputs = [s for _, s in sec("Input signals:")]
    outputs = [s for _, s in sec("Output signals:")]
    enc = {}
    reset_index = None
    for i, rest in sec("State encoding:"):
        code = re.match(r"(\d+'[01xz-]+)", rest).group(1)
        enc[int(i)] = code
        if "RESET STATE" in rest:
            reset_index = int(i)
    rows = re.findall(r"^\s+\d+:\s+(\d+)\s+\d+'([01-]*)\s+->\s+(\d+)\s+\d+'([01-]*)\s*$", blk.split("Transition Table", 1)[1], re.M)
    names = _names(verilog)

    def sname(i):
        code = enc[i]
        try:
            v = int(code.split("'")[1], 2)
        except ValueError:
            return f"S{i}"
        return names.get(v, f"S{i}")
    design_in = [s for s in inputs if s.startswith("\\")]
    clean = len(design_in) == len(inputs)
    rst = [s for s in design_in if RESETS.match(s[1:])]
    data_in = [s for s in design_in if s not in rst]
    design_out = [k for k, s in enumerate(outputs) if s.startswith("\\")]
    nxt, out = {}, {}
    for si, pat, so, opat in rows:
        bits = dict(zip(reversed(inputs), pat))                 # pattern is MSB first: the last input is its first bit
        if any(bits.get(r) == "1" for r in rst) and not any(r[1:].lower().endswith("n") for r in rst):
            continue                                              # an active-high reset row
        if any(bits.get(r) == "0" for r in rst if r[1:].lower().endswith("n")):
            continue                                              # an active-low reset row
        free = [s for s in data_in if bits.get(s, "-") == "-"]
        for combo in itertools.product("01", repeat=len(free)):
            a = dict(zip(free, combo))
            key = tuple((s[1:], a.get(s, bits.get(s))) for s in data_in)
            st = sname(int(si))
            nxt[(st, key)] = sname(int(so))
            obits = opat[::-1]                                     # LSB first: output k is bit k
            out[(st, key)] = tuple((outputs[k][1:], obits[k]) for k in design_out)
    return {"states": [sname(i) for i in sorted(enc)], "reset": sname(reset_index) if reset_index is not None else None,
            "inputs": [s[1:] for s in data_in], "outputs": [outputs[k][1:] for k in design_out],
            "clean": clean, "next": nxt, "out": out}


def facts(m):
    """The machine as facts, in fixed predicates, in a fixed order."""
    if not m or not m["clean"]:
        return []
    cond = lambda key: "&".join(f"{n}={v}" for n, v in key) or "always"
    fs = [["fsm_state", s] for s in m["states"]]
    if m["reset"]:
        fs.append(["reset_state", m["reset"]])
    for (s, key), t in sorted(m["next"].items()):
        fs.append(["transition", s, cond(key), t])
    for (s, key), vals in sorted(m["out"].items()):
        for o, v in vals:
            fs.append(["output_in", s, cond(key), o, v])
    return fs


def same(a, b):
    """Are two machines the same up to the names of their states? Relabels each by a walk from its reset state."""
    if not a or not b or a["inputs"] != b["inputs"] or a["outputs"] != b["outputs"]:
        return False

    def canon(m):
        keys = sorted({k for _, k in m["next"]})
        label, order = {}, [m["reset"]]
        while order:
            s = order.pop(0)
            if s in label or s is None:
                continue
            label[s] = len(label)
            order += [m["next"].get((s, k)) for k in keys]
        return {(label.get(s), k): (label.get(t), m["out"].get((s, k))) for (s, k), t in m["next"].items() if s in label}
    return canon(a) == canon(b)


if __name__ == "__main__":
    m = machine(open(sys.argv[1]).read(), sys.argv[2])
    print(json.dumps(facts(m), indent=0) if m else "no state machine extracted")

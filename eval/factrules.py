"""Computed facts for the learned domain (HRL_notes.md 5.15): rules of three fixed shapes, learned from the training
decompositions, that add facts a description does not state, as the hand-written problem compiler does for the
hand-written domain.

The shapes (written once; what they say about designs is learned):

  enumeration   (P x i) for each x of a set in order, i counting from 0; the set and its order are the first
                arguments of another predicate Q's facts, in the order the facts are listed
  width         (W r bitsK) for each r with (R r), K the fewest bits that hold the count of Q's facts
  implication   (Q args) whenever (P args), for predicates P and Q of the same arity

A candidate rule is every instance of a shape over the predicates of the training facts. It is kept if its
premise holds in at least two training problems and, in every training problem where it holds, the reference
decomposition's wide facts (5.14, Amendment 1) contain everything it computes. By the same 5 folds as stages 2 to 4;
applied with no model to stage 4's voted translations (5.13, Amendment 1) of the held-out problems, adding facts
only.

    STAGE4_SOURCE=vocab_stage1_v3fb python eval/factrules.py      # writes eval/runs/stage4/factrules_<source>.json
"""

import collections
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import stage4  # noqa: E402
import vocab  # noqa: E402

MIN_SUPPORT = 2


def number(v):
    n = vocab.numeric(v)
    return n


def first_args(facts, q):
    """The first arguments of q's facts, in order, without repeats."""
    return list(dict.fromkeys(f[1] for f in facts if f[0] == q and len(f) >= 2))


def apply(rule, facts):
    """The facts the rule computes from these facts ([] if its premise does not hold)."""
    kind = rule[0]
    if kind == "enum":
        _, p, q = rule
        xs = first_args(facts, q)
        return [[p, x, str(i)] for i, x in enumerate(xs)] if len(xs) >= 2 else []
    if kind == "width":
        _, w, r, q = rule
        xs = first_args(facts, q)
        rs = [f[1] for f in facts if f[0] == r and len(f) == 2]
        if len(xs) < 2 or not rs:
            return []
        k = max(1, math.ceil(math.log2(len(xs))))
        return [[w, x, f"bits{k}"] for x in rs]
    if kind == "imply":
        _, p, q = rule
        return [[q] + f[1:] for f in facts if f[0] == p]
    return []


def key(f):
    """A fact compared with numbers as numbers (0 and n0 alike; bits4 as 4)."""
    return json.dumps([f[0]] + [str(number(a)) if number(a) is not None else a for a in f[1:]])


def holds(computed, facts):
    """Are all the computed facts among these facts?"""
    have = {key(f) for f in facts}
    return all(key(c) in have for c in computed)


def candidates(problems):
    """Every instance of the three shapes over the predicates of these problems' facts."""
    arity = collections.defaultdict(set)
    for facts in problems:
        for f in facts:
            arity[f[0]].add(len(f) - 1)
    preds = sorted(arity)
    two = [p for p in preds if 2 in arity[p]]
    one = [p for p in preds if 1 in arity[p]]
    out = [("enum", p, q) for p in two for q in preds if q != p]
    out += [("width", w, r, q) for w in two for r in one for q in preds if q not in (w, r)]
    out += [("imply", p, q) for p in preds for q in preds if p != q and arity[p] & arity[q]]
    return out


def learn(train):
    """The rules kept: premise in at least MIN_SUPPORT training problems, and never failing where it holds."""
    kept = []
    for rule in candidates(train):
        support, ok = 0, True
        for facts in train:
            computed = apply(rule, facts)
            if not computed:
                continue
            support += 1
            if not holds(computed, facts):
                ok = False
                break
        if ok and support >= MIN_SUPPORT:
            kept.append((rule, support))
    return kept


def with_rules(facts, rules):
    """The facts with every computed fact added (once), in order."""
    out = [list(f) for f in facts]
    have = {json.dumps(f) for f in out}
    for rule, _ in rules:
        for c in apply(rule, facts):
            if json.dumps(c) not in have:
                out.append(c)
                have.add(json.dumps(c))
    return out


def main():
    probs, cfg, fold_of, s1 = stage4.load()
    consts = stage4.constants(s1)
    decomposed = [p for p in s1 if s1[p].get("kept")]
    wide = {p: stage4.wide_facts(s1[p]["kept"]["steps"]) for p in decomposed}
    voted_file = os.path.join(stage4.RUN, "summary_by_fact.json" if stage4.SOURCE == "vocab_stage1_v3"
                              else f"summary_by_fact_{stage4.SOURCE}.json")
    votes = json.load(open(voted_file))["conditions"]
    report = {"folds": {}, "conditions": {}, "references": {}}
    rules_of = {}
    for f in range(vocab.FOLDS):
        train = [wide[p] for p in decomposed if fold_of[p] != f]
        rules_of[f] = learn(train)
        report["folds"][f] = [{"rule": list(r), "support": n} for r, n in rules_of[f]]
        print(f"fold {f}: {len(rules_of[f])} rules: " + "; ".join(f"{r} ({n})" for r, n in rules_of[f][:12])
              + (" ..." if len(rules_of[f]) > 12 else ""), flush=True)
    # on the references: what the rules recompute
    tot = 0
    rec_tp = rec_fp = 0
    for p in decomposed:
        ref = wide[p]
        have = {key(x) for x in ref}
        comp = {key(c) for r, _ in rules_of[fold_of[p]] for c in apply(r, ref)}
        rec_tp += len(comp & have)
        rec_fp += len(comp - have)
        tot += len(ref)
    report["references"] = {"wide_facts": tot, "recomputed": rec_tp, "computed_wrongly": rec_fp}
    print(f"on the references: the rules recompute {rec_tp} of {tot} wide facts; compute {rec_fp} that are not the "
          f"reference's", flush=True)
    for cond, data in votes.items():
        rows = {}
        for p in decomposed:
            v = data["per_problem"].get(p, {}).get("voted")
            if v is None:
                continue
            steps = s1[p]["kept"]["steps"]
            plus = with_rules(v, rules_of[fold_of[p]])
            row = {"added": len(plus) - len(v)}
            for name, facts in (("vote", v), ("vote_and_rules", plus)):
                d = stage4.score_translation(facts, stage4.design_facts(steps), stage4.needed_facts(steps), consts)
                w = stage4.score_translation(facts, wide[p], stage4.needed_facts(steps, wide=True), consts)
                row[name] = {"design_sufficient": d["sufficient"], "design_needed": d["needed_present"],
                             "wide_sufficient": w["sufficient"], "wide_needed": w["needed_present"],
                             "wide_precision": w["precision"]}
            rows[p] = row
        summ = {}
        for name in ("vote", "vote_and_rules"):
            add = lambda key: tuple(sum(int(r[name][key].split(" of ")[i]) for r in rows.values()) for i in (0, 1))
            summ[name] = {"design_sufficient": sorted(p for p, r in rows.items() if r[name]["design_sufficient"]),
                          "wide_sufficient": sorted(p for p, r in rows.items() if r[name]["wide_sufficient"]),
                          "design_needed": "%d of %d" % add("design_needed"),
                          "wide_needed": "%d of %d" % add("wide_needed"),
                          "wide_precision": "%d of %d" % add("wide_precision")}
        summ["facts_added"] = sum(r["added"] for r in rows.values())
        report["conditions"][cond] = {"summary": summ, "per_problem": rows}
        print(f"{cond}: {json.dumps(summ)}", flush=True)
    out = os.path.join(stage4.RUN, f"factrules_{stage4.SOURCE}.json")
    json.dump(report, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

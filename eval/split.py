#!/usr/bin/env python3
"""The training/test split of actual benchmark problems (HRL_notes.md 4.4).

    python eval/split.py                     # writes eval/splits/benchmark_split.json
    python eval/split.py --collection C --out O

The collection (eval/splits/collection.json) places every problem by hand,
from its description only: its family (counter or fsm, or none), a one-line
reason, and whether development has used it. The split follows 4.4 as agreed:

  - every used problem in the collection goes to training;
  - the rest are split in half within each stratum (family, benchmark), by a
    fixed seed, the extra one of an odd stratum going to test. What is split
    is units: a problem, or a near-identical pair marked by a shared "group"
    (Amendment 2), which goes to one side whole;
  - the seed is the first 8 bytes of SHA-256("HRL_notes 4.4 split").

The split is a function of the collection alone: the same collection gives the
same split. It refuses a collection not marked final, so that it cannot be
split before every benchmark of 4.4 is placed.
"""

import argparse
import hashlib
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
SEED_TEXT = "HRL_notes 4.4 split"


def seed():
    return int.from_bytes(hashlib.sha256(SEED_TEXT.encode()).digest()[:8], "big")


def split(problems):
    """{"train": [...], "test": [...]}, each a sorted list of (bench, pid, family, used)."""
    placed = [p for p in problems if p["family"]]
    train = [p for p in placed if p["used"]]
    test = []
    strata = {}                                        # stratum -> {unit: [problems]}
    for p in placed:
        if not p["used"]:
            unit = p.get("group") or p["pid"]          # a near-identical pair is one unit (4.4, Amendment 2)
            strata.setdefault((p["family"], p["bench"]), {}).setdefault(unit, []).append(p)
    rng = random.Random(seed())
    for key in sorted(strata):
        units = sorted(strata[key])
        rng.shuffle(units)
        k = (len(units) + 1) // 2                      # the extra unit of an odd stratum to test
        test += [p for u in units[:k] for p in strata[key][u]]
        train += [p for u in units[k:] for p in strata[key][u]]
    order = lambda p: (p["bench"], p["family"], p["pid"])
    return {"train": sorted(train, key=order), "test": sorted(test, key=order)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collection", default=os.path.join(HERE, "splits", "collection.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "splits", "benchmark_split.json"))
    args = ap.parse_args()
    col = json.load(open(args.collection))
    if not col.get("final"):
        raise SystemExit(f"error: {args.collection} is not final: {col.get('final_note', '')}")
    keys = [(p["bench"], p["pid"]) for p in col["problems"]]
    if len(keys) != len(set(keys)):
        raise SystemExit("error: a problem is placed twice")
    s = split(col["problems"])
    collection_sha = hashlib.sha256(open(args.collection, "rb").read()).hexdigest()
    out = {"protocol": "HRL_notes.md 4.4", "collection_sha256": collection_sha, "seed_text": SEED_TEXT, "seed": seed(),
           **{part: [{k: p[k] for k in ("bench", "pid", "family", "used")} for p in rows] for part, rows in s.items()}}
    if os.path.exists(args.out):
        raise SystemExit(f"error: {args.out} exists; the split is made once (HRL_notes.md 4.4)")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{len(s['train'])} training problems ({sum(p['used'] for p in s['train'])} used), "
          f"{len(s['test'])} test problems -> {args.out}")


if __name__ == "__main__":
    main()

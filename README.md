# HTN-guided RTL generation with a local LLM

This repository extends the MCTS HTN planner developed for ToMCAT
(documented from [Build Requirements](#build-requirements) on) into a system
that writes Verilog. The planner is the environment and the option library of
a hierarchical reinforcement-learning loop: it offers the legal next design
steps, a frozen local LLM (Qwen2.5-Coder-32B, run with llama.cpp) chooses among
them with the help of a small learned scorer, and fixed templates turn the
chosen steps into a module. Everything is measured on actual benchmark
problems (VerilogEval v2, RTLLM 2.0 and ScaleBench), with a training/test split
fixed before any run.

- [How to navigate the repository](#how-to-navigate-the-repository)
- [Training, at a glance](#training-at-a-glance)
- [Evaluation, at a glance](#evaluation-at-a-glance)
- [Where to start reading](#where-to-start-reading)

## How to navigate the repository

| Where | What it holds |
|---|---|
| `apps/planners/MCTS_planner.cpp` | The HTN planner. It plans one problem, or with `--serve` stays running and plans request after request |
| `lib/` | The planner's library: HDDL parsing, the knowledge base, the MCTS search |
| `rtl_designs/` | The RTL design domain: `rtl_domain.hddl` (actions, tasks and methods), `plan_to_verilog.py` (one Verilog template per action), `rtl_domain_gloss.json` (one sentence per action), `problem_compiler.py` and `state_encoding.py` (facts computed before planning), `problem_guide.txt` and `exemplars/` (the translation prompt). See [rtl_designs/README.md](rtl_designs/README.md) |
| `executor/` | The local LLM: frozen configurations (`executor_config.json`, `proposer_config.json`, `decompose_config.json`), and C++ wrappers over llama.cpp that sample replies and score menu entries. See [executor/README.md](executor/README.md) |
| `eval/` | Everything that trains and measures the system, in Python. See [eval/README.md](eval/README.md) and the table below |
| `eval/splits/` | The benchmark collection (`collection.json`, every problem placed by hand), the training/test split (`benchmark_split.json`, made once), and the manifests |
| `eval/prompts/` | Versioned prompts for learning a vocabulary from reference modules |
| `domains/`, `test/`, `apps/bench/` | The original planner's test domains, unit tests and benchmarks |

The main files in `eval/`:

| Stage | Files |
|---|---|
| The step-by-step loop | `learn_steps.py` (menus of legal steps, their rules, building step lists), `learn_ground.py`, `learn_family.py` (the planner's interface, the reward) |
| The scorer | `menu_data.py` (features of menu entries), `rollouts.py` (value labels), `scorer.py` (training, and scoring at run time) |
| Options | `lift.py`, `lift_loops.py`, `learned_domain.py` (passing step lists turned into new methods) |
| A vocabulary from references | `vocab.py` (the step format, the merge into actions, coverage), with `prompts/` |
| Translation | `translate.py`, `pipeline.py` (a description into facts, twenty times, with an agreement rule) |
| Benchmarks and the harness | `rtl_eval.py` (generate, evaluate, report, compare), `benchmarks.py`, `scalebench.py`, `checks.py`, `passk.py`, `eval_config.json` (every setting pinned) |
| The system on benchmark problems | `hrl_bench.py` (route, build lists, convert to the harness's format), `split.py` |

Run outputs go to `eval/runs/`, which git ignores.

## Training, at a glance

Training uses only the training split of the benchmark problems. Each
training problem brings its description, its reference module and its check
(a testbench, or for ScaleBench a proof of equivalence). Steps marked **LLM**
call the local model; every other step is deterministic.

```mermaid
flowchart TB
  A["Training split: 41 benchmark problems<br/>description · reference module · check"]

  subgraph V["1 · Learn a vocabulary from the reference modules"]
    B["LLM rewrites each reference as small steps:<br/>its Verilog lines, the design facts they use, one sentence"]
    C{"Do the steps re-render a module<br/>that passes the problem's check?"}
    D["Merge: generalize the steps into actions with slots,<br/>keep the actions two or more problems share"]
  end

  E[("HTN domain<br/>facts · actions · templates · methods")]

  subgraph L["2 · Learn to choose steps"]
    F["LLM translates the description into facts,<br/>20 times; a plan is used only if most agree"]
    G["HTN planner: the menu of legal next steps"]
    H["Chooser: the frozen LLM's preference<br/>plus the learned scorer picks one step"]
    I["Templates render the module;<br/>the problem's check gives the reward"]
    J["Rollouts label the menu states;<br/>the scorer is trained on them"]
    K["Lifter: passing step lists<br/>become new methods (options)"]
  end

  A --> B --> C
  C -- "no: next sample, up to 5" --> B
  C -- yes --> D --> E
  A --> F --> G
  E --> G
  G --> H
  H -- "until the module is closed" --> G
  H --> I --> J --> H
  I --> K --> E
```

Today the domain in use is still the hand-written one in `rtl_designs/`.
Learning it from the training references (part 1) is in progress. The
chooser combines the model's log-probability of each entry with the scorer's
score, as softmax((log p + w · score) / T). The weight w and every other
setting are chosen by cross-validation on the training split.

## Evaluation, at a glance

A test problem gives the system nothing but its description. The test split
is sealed until a milestone named in advance, and each milestone runs once.

```mermaid
flowchart TB
  T["Test problem: its description only"]
  U["LLM translates it into facts, 20 times"]
  V{"Do most translations agree on a plan,<br/>in a family the domain knows?"}
  W["Planner menus and the frozen chooser<br/>build 20 step lists"]
  X["Templates render 20 modules"]
  Y["Fall-back: the direct prompt, 20 samples<br/>(plain or with VerilogEval's rules, chosen on the training split)"]
  Z["Harness: syntax (Icarus Verilog), function (the benchmark's testbench,<br/>or for ScaleBench proven equivalence), synthesis (Yosys)"]
  P["pass@1, @5 and @10, paired by problem against<br/>the direct and rules-on prompts, with bootstrap intervals"]

  T --> U --> V
  V -- yes --> W --> X --> Z
  V -- no --> Y --> Z
  W -. "a list that dead-ends takes that sample's fall-back" .-> Y
  Z --> P
```

Every sample is single-pass: nothing checks a module and retries before it is
returned. The direct and rules-on prompts use the same model, settings and
harness, so the comparison isolates what the planner adds.

## Where to start reading

1. The two diagrams above.
2. [eval/README.md](eval/README.md): the harness and each stage, in order.
3. [rtl_designs/README.md](rtl_designs/README.md): the domain, and how a plan becomes Verilog.
4. `eval/learn_steps.py`, class `Problem`: how a menu of legal steps is built and checked.
5. [executor/README.md](executor/README.md): how the local model is run and pinned.

The research notes that record each experiment's protocol and results are kept
outside the repository.

---

# tomcat-planrec
Code for the MCTS Hierarchical Task Network (HTN) planner developed for ToMCAT.

# Table of Contents
1. [Build Requirements](#build-requirements) 
2. [Installation](#installation) 
3. [HDDL Domain and Problem Definition
   Loaders](#hddl-domain-and-problem-definition-loaders)
4. [MCTS HTN Planner](#mcts-htn-planner) 
5. [Using the planner from your own code](#using-the-planner-from-your-own-code)
6. [Benchmarking](#benchmarking) 

# Build Requirements
- cmake (Minimum requirement is version 3.16, https://cmake.org/)
- Boost (Minimum requirement is version 1.79, https://www.boost.org/)
  - Only program\_options needs to be compiled; everything else used here
    (Spirit, Fusion, Variant, Optional, Boost.Test's included variant) is
    header-only
- Z3 (c++ Library) (Minimum requirement is version 4.8.17, https://github.com/Z3Prover/z3)
- Graphviz (c Library) (Tested on version 8.0.5, https://graphviz.org/)
- Tested on Apple clang version 15.0.0.15000309 (It may also work using GNU 11.4.0)

# Installation
To build, do the following:

    mkdir -p build
    cd build
    cmake ..
    make -j

After building, you can run tests with the following command from the build
directory:

    ctest

The build directory does not have to be `build` inside the source tree: the
tests, and the planner's default domain and problem, find `domains/` through an
absolute path fixed when you run `cmake`.

The local LLM executor in [executor/](executor/README.md) is built too when
CMake can find libllama. The planner does not depend on it. libllama lives in
its own conda env, so add that env to the prefix path to get it:

    cmake .. -DCMAKE_PREFIX_PATH="/opt/anaconda3/envs/htnplan;/opt/anaconda3/envs/llama"

Without it, or with `-DHTN_WITH_LLAMA=OFF`, the build is the planner alone.
The executor's smoke test loads a 35 GB model, so `ctest` runs it only when
configured with `-DHTN_LLAMA_TESTS=ON`; then `ctest -L llm` runs just that test
and `ctest -LE llm` everything else.

If you want more verbose output (e.g. if you want to show the outputs from your
`cout << ... << endl` statements), run:

    ctest -V

# HDDL Domain and Problem Definition Loaders
[Hierarchical Domain Definition Language
(HDDL)](https://staff.fnwi.uva.nl/g.behnke/papers/Hoeller2020HDDL.pdf) 
is a hierarchical extension to [Planning Domain Definition Language (PDDL)](https://en.wikipedia.org/wiki/Planning_Domain_Definition_Language). 
It allows for a hierarchical planning problems to be defined in a 
standardized human-readable syntax. 

This code-base features a loading function for parsing HDDL and loading the
parsed elements into c++ data structures. These data structures can then be
used by our planner. See our [test\_loader](test/test_loader.cpp)
script for example usage.

## Current Capabilities
- Can fully parse and load all features of HDDL aside from the
  unsupported features listed below
- Validates a domain and problem before building anything from them: every
  task, action, predicate, type, object, constant and variable used must be
  declared and in scope, with the declared number of arguments and a compatible
  type, and orderings must name the method's own subtasks without a cycle. Every
  problem found is reported at once, each with its file and line, as an
  `HDDLError`; text the grammar rejects is a `ParseError` carrying the same
  report the parser prints. `load_hddl` loads a domain and problem from strings
  rather than files. See [docs/planner\_doc.md](docs/planner_doc.md) §8.17
- `(either ...)` types are supported where a variable is typed; an object,
  constant or type has exactly one type
- `:requirements` keys are checked: an unknown key is an error, and so is a
  real PDDL requirement this planner does not implement (numeric fluents,
  durative actions, ...). What a domain uses is not compared with what it
  declares
- Some things HDDL fixes are accepted more loosely: `:requirements` and an empty
  `:parameters ()` may be left out, `:order` is accepted for `:ordering`, and
  tasks, methods and actions may come in any order
- Case-insensitive, as PDDL is: keywords match in any case, and a name used in
  a different case from its declaration is the same name, printed as declared
- What is legal but probably unintended is reported as a warning without
  stopping the load: a task no method decomposes, a task or action the
  problem never reaches, a predicate that is never used or can never be true,
  an unused parameter, a feature used without its `:requirements` key
- Syntax and logic for the handling of external function calls are not
  currently supported

# MCTS HTN Planner
This [Monte Carlo Tree Search (MCTS)](https://en.wikipedia.org/wiki/Monte_Carlo_tree_search) 
Hierarchical Planner uses planning elements loaded from our HDDL domain and
problem definition loaders. The planner itself is implemented in
[cppMCTShop.h](lib/cpphop/cppMCTShop.h), and we also supply a script for
running it. Its usage is detailed below.

It uses a task decomposition method similar to
[SHOP2](https://arxiv.org/pdf/1106.4869) to generate grounded plans. However,
instead of using Depth-First Search, it runs a time-limited MCTS per each
planning decision in order to estimate the single best grounded plan according
to a user-defined score function. See
[docs/planner\_doc.md](docs/planner_doc.md) for a detailed
account of which algorithms the code implements and where each piece comes from
in the planning and MCTS literature.

## Current Capabilities
- Can run domain and problem elements loaded from our HDDL domain and problem
  definition loaders
- Can handle ordering constraints on tasks, unconstrained tasks, and performs
  task interleaving
- Method preconditions are **stricter than HDDL by default**. HDDL compiles
  each one into an effect-free primitive action ordered ahead of the method's
  subtasks, so it is checked when that action is scheduled. In a partially
  ordered domain other tasks can run in between, and the condition may no
  longer hold when the method actually starts. The planner does that
  compilation too, but by default it *also* re-checks the precondition
  immediately before the first real action arising from the method. That is the
  tighter reading the HDDL authors leave to future extensions. Choose with
  `--precondition_mode`:
  - `at_start` (default): the condition must also hold at the method's first
    real action
  - `protected`: it must hold throughout, from the check to that action; no
    other task's action may break it in between. It gives the same plans on
    every shipped domain and is cheaper where the readings differ, but is
    stricter on a condition that is broken and then restored before the method
    starts
  - `compiled`: HDDL's semantics exactly, for conformance. On a partially
    ordered domain it can return plans that break a method's precondition
    before the method starts

  The synthesised check actions are search steps, not plan steps, and are left
  out of the reported plan. See [docs/planner\_doc.md](docs/planner_doc.md)
  §8.16 for what each reading does and costs.
- Method preconditions are also used to steer the search (`--lookahead`, on
  by default). Because of the compilation above, a method parameter the task
  does not bind is enumerated over every object of its type. The planner now
  evaluates each binding's precondition in the current state before building
  its network. Rollouts try the bindings that hold first, and bindings that
  provably cannot hold are never built. This changes which plan is found, not
  whether one is: nothing that could lead to a plan is dropped. See
  [docs/planner\_doc.md](docs/planner_doc.md) §8.26
- We also developed a graphing function that can take the results of the
  planner and output a visual representation of the task hierarchy used to
  generate the grounded plan
- The problem definition requires a top-level task or set of partially-ordered top-level tasks
  from which to start the task decomposition process
- The task decomposition process is NOT goal directed and therefore it will
  ignore goal statements defined in problem definitions. This follows standard
  HTN semantics, where a solution is defined by decomposition alone; HDDL
  itself says a goal, when given, must also be satisfied
- The search space is not systematic: the same task network can be reached by
  decomposing tasks in different orders, so the search tree contains duplicate
  subtrees. `--algorithm 3` (in `planner_bench`) selects the systematic variant,
  which helps on some domains and hurts on others; see
  [docs/planner\_doc.md](docs/planner_doc.md) §5 and §8.10
- A domain whose decomposition can recurse without bound — a `get_to` over a
  two-way road graph, say — no longer hangs or crashes the planner: rollouts
  are depth-bounded (`--max_depth`) and the whole run is capped
  (`--max_decisions`), and the planner reports when either bound is hit. It
  still cannot *solve* such a domain, because every rollout stops at the bound
  and the search has nothing to steer by

## Running the Planner
After building, you can run: 
    
    ./apps/planners/MCTS_planner

This will run the planner on default settings, which are the same as
[test\_MCTS\_planner](test/test_MCTS_planner.cpp) 
ran by the ctest command. 

The default domain and problem definitions are the [transport
domain](domains/transport_domain.hddl) 
and a sample [transport problem](domains/transport_problem.hddl). 
The default score function is "delivery\_one" as defined in [score\_functions.h](domains/score_functions.h). 

Run with the help flag,

    ./apps/planners/MCTS_planner -h

To see what options are available including how to run the planner with
different domain and problem definitions and score functions. Score functions
must be predefined in a similar way to the "delivery\_one" function mentioned above. 
A score function runs on every finished rollout, so it should ask the
`KnowledgeBase` only for what it needs: `holds(head, args)`,
`count_facts(head)` and `facts_of(head)` answer from the fact index, and
`ask("(ground expression)")` evaluates a ground query. `get_facts()` rebuilds
the whole state as strings and is too slow to call per rollout. 

### A note on `--time_limit`

`--time_limit` (or `-T`) is the budget for **each planning decision**. A
decision with a real choice spends all of it. A forced decision, where every
option but one has been refuted, commits as soon as that is known, because
more search could not change it (`--early_commit`, on by default). Most
decisions are forced: half or more on every shipped domain, and all of them in
the RTL domain of [rtl\_designs](rtl_designs/README.md). So the budget is closer
to a cap than to a cost. With the time-limited benchmark settings, the shipped
domains plan 3.4–13× faster than when every decision spent its whole budget,
with plans of the same length and quality. See
[docs/planner\_doc.md](docs/planner_doc.md) §8.26.

The budget still has to be large enough to try every option once. Across five
seeds every shipped domain solved reliably at 25 ms per decision, except
`transport` (50 ms) and the chain instances (about 1000 ms, because a single
rollout there can take hundreds of milliseconds). See
[docs/planner\_doc.md](docs/planner_doc.md) §8.19.

Preconditions are evaluated directly against an index of the ground facts
rather than by a solver, which is what makes those numbers what they are — the
same run needed `-T 20000` and about 17 minutes before that change. See
[docs/planner\_doc.md](docs/planner_doc.md) §6 for the measurements.

If the budget is too small to evaluate even one option, the planner says so and
exits non-zero rather than reporting an empty plan.

A time-limited run is not repeatable. A decision with a real choice takes
whichever option is ahead when the clock runs out, and a busier machine gets
through fewer iterations by then, so the same seed can give different plans.
For the same plan every time, bound each decision by a count instead:

    ./apps/planners/MCTS_planner --iterations 100 -s 1 ...

With `--iterations` (or `-i`) the time limit is not used, and the plan is a
function of the seed alone. A forced decision still commits early, so the
count is a cap as well. See [docs/planner\_doc.md](docs/planner_doc.md) §8.31.

## Using the planner from your own code

The planner is a header-only library: include `cpphop/loader.h` and
`cpphop/cppMCTShop.h` from any number of source files and link against
`tomcat`, as `test/test_linkage.cpp` does across two files.

    auto [domain,problem] = load_hddl(domain_text, problem_text);  // or load(file, file)
    domain.narration = nullptr;   // no printing; the default is standard output
    auto results = cppMCTShop(domain, problem, scorers["simple"], 100);
    auto const& plan = results.t[results.end].plan;

`load_hddl` and `load` throw `HDDLError`, listing every problem found, for
HDDL that does not validate, and `ParseError` for HDDL that does not parse.
Pass a `std::vector<std::string>*` as their last argument to receive warnings
about HDDL that is legal but probably unintended. Score functions name objects
in the spelling their declaration uses.
Separate planners may run on separate threads.

## Benchmarking

`scripts/benchmark` runs every shipped domain and reports rollout timing plus a
reproducible fingerprint of what the planner did. Use it around any change that
is meant to preserve behaviour:

    scripts/benchmark --save before.json
    # ... make the change, rebuild ...
    scripts/benchmark --compare before.json

It exits non-zero if the plans, scores or final states moved, and prints timing
deltas above its measured run-to-run noise (15%) without failing on them. The
default run takes about 4 seconds; `--full` swaps the fixed-iteration runs for
the real time-limited planner and takes about 45 seconds. A baseline must come
from the same harness version, seed and mode, and `--compare` says so up front
if it does not. See [docs/planner\_doc.md](docs/planner_doc.md) §6.5 and §8.19.

Passing the `--graph` (or `-g`) flag draws the task hierarchy behind the
returned plan. Compound tasks are rounded boxes, each showing the method that
decomposed it; actions are square boxes along the bottom, numbered in plan
order and joined by red arrows; dashed blue arrows are the ordering
constraints the plan had to respect; and a caption names the run and explains each mark. The
method-precondition checks the planner adds internally are not drawn. By default
it is written to the current working directory and named after the problem;
`--graph_file` (or `-f`) chooses the path, and its extension the format:
`.png`, `.svg` (with a tooltip on each node), `.pdf`, or `.dot`.
`--graph_colour` colours nodes by the top-level task they serve (the default),
by the object of a given type they involve (`--graph_colour player`), or not at
all (`none`).

![The task hierarchy of a transport plan](docs/images/transport_graph.png)

# RTL evaluation harness

Measures how often the local executor (`executor/`) writes Verilog that is
syntactically valid and functionally correct, on **VerilogEval v2**
(spec-to-RTL, 156 problems) and **RTLLM 2.0** (50 designs).

- **Two pass@k ladders from the same samples:** syntax and functional, at
  k ∈ {1, 5, 10}, computed with Chen et al.'s unbiased estimator averaged over
  problems, from n = 20 samples per problem.
- **A greedy line:** one greedy reply per problem.
- **Single-pass only.** No check's result ever reaches the model.

| File | What it is |
|---|---|
| `eval_config.json` | Every evaluation setting, pinned: tool paths and versions, flags, timeouts, benchmark commits, ladder |
| `rtl_eval.py` | The command-line driver: `selftest`, `generate`, `evaluate`, `report`, `breakdown`, `compare` |
| `pseries.py` | The P-series: the 32 ways of presenting a planner's plan to the executor, on the pilot problems (below) |
| `translate.py` | The translation test: the model writes the planner's problem file from a design description (below) |
| `pipeline.py` | The pipeline end to end, with a fall-back to the direct prompt when the translation gives no usable plan (below) |
| `learn_family.py` | Leave one design family out: the model writes its methods back, and they are tested on generated designs (below) |
| `learn_ground.py` | The same, asking for less: the model lists the steps for one problem at a time (below) |
| `learn_steps.py` | The model builds a step list one step at a time, choosing among the steps that can be taken (below) |
| `lift.py` | Turns checked step lists into methods, with no model involved (below) |
| `lift_loops.py` | The same for lists that grow with the problem: recursive methods (below) |
| `learned_domain.py` | One domain with several learned families in place of their hand-written methods, and its checks (below) |
| `menu_data.py` | Menu states from every logged step-list run, with each entry's outcomes and features: a scorer's training data (below) |
| `scorer.py` | A Bradley–Terry scorer over menu entries, after the MR reward model of `gp_reward-priors` (below) |
| `rollouts.py` | Values of competing menu entries by rollouts from them: cleaner labels for the scorer (below) |
| `hrl_bench.py` | The system on actual benchmark problems: route each problem by its translations, build the chooser's step lists, convert them (with the fall-back) into this harness's format |
| `split.py`, `splits/` | The benchmark collection placed by hand, and the training/test split made once from it |
| `scalebench.py` | ScaleBench for the harness: the verdict is proven equivalence; a testbench made from the interface gives training rewards |
| `vocab.py`, `prompts/` | A vocabulary of facts, actions and templates learned from the training split's reference modules |
| `benchmarks.py` | Per benchmark: problems, prompt template, code extraction, golden reference, functional test |
| `checks.py` | Icarus Verilog and Yosys: syntax, compile-and-simulate, synthesis, the stuck-at-0 stub |
| `passk.py` | The estimator, ladders, the syntax/conditional split, bootstrap, McNemar |
| `test_eval.py` | Unit tests (`python eval/test_eval.py`) |

Run outputs go to `eval/runs/`, which git ignores.

## Setup

- **The executor**, built with the `llama` env on the prefix path
  (`executor/README.md`); the harness calls `build/executor/executor_sample`.
- **Icarus Verilog 12.0** in the conda env `iverilog12`, the version VerilogEval
  v2 requires. It was built from source (`v12-branch`, commit `4fd52916`), since
  there is no conda package for Apple Silicon. The harness calls it by absolute
  path, because a Homebrew Icarus 13 may be first on `PATH`.
- **Yosys 0.60** at `/usr/local/bin/yosys`.
- **The benchmarks**, cloned outside the repo at the commits `eval_config.json`
  pins; the harness refuses any other commit:

      git clone https://github.com/NVlabs/verilog-eval ~/benchmarks/verilog-eval   # c498220d
      git clone https://github.com/hkust-zhiyao/RTLLM ~/benchmarks/RTLLM            # 51ed553d

The Python is standard library only; any Python 3.9+ works.

## Running it

    PY=/opt/anaconda3/envs/irl/bin/python
    $PY eval/rtl_eval.py selftest --bench verilog-eval-v2      # ~20 s; once per benchmark
    $PY eval/rtl_eval.py selftest --bench rtllm-2              # ~35 s
    $PY eval/rtl_eval.py generate --bench verilog-eval-v2 --run-dir eval/runs/direct   # n = 20
    $PY eval/rtl_eval.py generate --bench rtllm-2         --run-dir eval/runs/direct
    $PY eval/rtl_eval.py evaluate --run-dir eval/runs/direct
    $PY eval/rtl_eval.py report   --run-dir eval/runs/direct  # writes report.md and report.json

- **The greedy line** is a separate run directory: `generate --greedy`.
- **A subset** is `--problems P1 P2 …` or `--limit K`.
- **Interrupting is safe.** `generate` resumes, skipping every problem whose
  `gen.json` is complete for the same request.
- **Comparing two arms** (say planner vs direct) on one benchmark, paired by
  problem:

      $PY eval/rtl_eval.py compare --a eval/runs/planner --b eval/runs/direct --bench rtllm-2

  It reports the functional pass@1 difference split exactly into a syntax term
  and a conditional term, the difference at every rung of both ladders with
  bootstrap confidence intervals, and, for greedy runs, McNemar's test.
- **Breaking a run down by problem type** (about 10 s):

      $PY eval/rtl_eval.py breakdown --run-dir eval/runs/direct --greedy-run eval/runs/direct_greedy

  It writes `breakdown.md` and `breakdown.json` into the run directory. The
  ladders are split by design class (FSM, sequential or combinational, read off
  the reference), by spec form on VerilogEval (prose, waveform, Karnaugh map),
  and by RTLLM's own folders, and the never-solved problems are listed.

  It also runs a **reset audit**. For each spec that names a reset style, it
  counts the samples using the other style. For synchronous-reset specs, it
  re-simulates each failing sample with the asynchronous reset made synchronous,
  and reports the pass@1 that the reset style alone costs. This is a diagnostic
  only; scores never change. `--no-resim` skips the re-simulation.

**Time.** With the 32B executor, 20 samples of a problem are decoded as one
batch of 20 sequences, at about 37 tokens/s in aggregate, against 9.7 for a
single sequence. A problem takes about 10 s to 4 minutes, depending on its
longest reply. A full sampled run of both benchmarks is roughly 6–8 hours, so
run it overnight *(estimate, from the smoke runs)*. The greedy line takes about
an hour per benchmark.

## The P-series: presenting a plan

`pseries.py` builds the arms that put an HTN plan in front of the executor,
for the eight pilot problems of `rtl_designs/pilot/` (four from each
benchmark). An arm is one level of each of four factors, named
`p-<format>-<delivery>-<tree>-<description>`:

| Factor | Levels |
|---|---|
| Format | `s0` the plan's s-expressions as emitted · `s1` with named arguments · `s2` s1 plus a schema saying what each action means · `nl` one sentence per step |
| Delivery | `single` one prompt · `micro` a conversation, one turn per top-level part of the plan and a last turn asking for the module |
| Tree | `notree` · `tree` the task tree behind the plan, as an outline |
| Description | `desc` the design description, then the plan · `nodesc` the plan alone |

That is 32 arms. Each run directory is an ordinary one, `eval/runs/pseries/<arm>`
(and `eval/runs/pseries_greedy/<arm>`), so `evaluate`, `report` and `compare`
work on it.

    $PY eval/pseries.py show p-s2-single-tree-desc rtllm-2 fsm   # print one prompt
    $PY eval/pseries.py build      # write every arm's requests and run.json
    $PY eval/pseries.py generate   # run the executor on what is not done; resumes
    $PY eval/pseries.py evaluate   # evaluate and report, per arm
    $PY eval/pseries.py summary    # all arms beside the direct and rules-on baselines

- **`--greedy`** on any of them does the greedy line.
- **`--arms A B …` or `--delivery single|micro`** does part of the factorial.
- **The frame is the benchmark's own,** so its code extraction applies:
  VerilogEval's template with the plan where its optional rules go, and RTLLM's
  description followed by the plan.
- **The plans are saved ones** (`rtl_designs/check_pilot.py` writes and checks
  them); nothing here runs the planner. `run.json` records the hash of every
  file a prompt is built from.
- **Micro-prompting** follows the single-pass policy: each reply is fed back
  as generated, nothing checks one, and only the last reply is evaluated.
- **Time** (32B executor): about 7 minutes for a single-prompt request of 20
  samples on an FSM problem, and 17 for a micro-prompt one. The whole
  factorial, sampled and greedy, is about two days.

## The translation test: from a description to a problem file

`translate.py` asks the model to write the HDDL problem for each pilot problem,
given the design description and a guide to the domain's facts
(`rtl_designs/problem_guide.txt`). There are two conditions: `guide`, the guide
alone, and `exemplars`, the guide followed by one worked example per design
family (`rtl_designs/exemplars/`).

    $PY eval/translate.py show exemplars rtllm-2 fsm   # print one prompt
    $PY eval/translate.py build      # requests, for both conditions
    $PY eval/translate.py generate   # one executor process; resumes
    $PY eval/translate.py score      # plan, render, test; writes summary.md

Each takes `--greedy`. Runs are in `eval/runs/translate/` and
`eval/runs/translate_greedy/`.

A translation is scored with no judgement involved:

1. It goes through the problem compiler (`rtl_designs/problem_compiler.py`),
   which adds what can be computed: declarations of numbers and widths, a state
   machine's data input when only one port can be it, and the state encoding.
2. The planner plans it.
3. The plan is rendered with `plan_to_verilog.py`'s fixed templates.
4. The benchmark's own testbench runs on the result.

It ends as `no_problem` (nothing readable), `invalid` (the loader rejects it),
`no_plan`, `wrong` (it plans, and the module fails) or `pass`. The first three
can be detected without a testbench; `wrong` cannot.

This measures the translation alone. The executor is not asked to write Verilog
from these plans; that is the P-series.

## The pipeline end to end

`pipeline.py` runs the whole chain on the pilot problems: a greedy translation
of the description, the problem compiler, the planner, and then the executor's
measured call.

    $PY eval/pipeline.py translate   # the greedy translations
    $PY eval/pipeline.py build       # route each problem; write its request
    $PY eval/pipeline.py generate    # the executor: n = 20, or --greedy
    $PY eval/pipeline.py evaluate
    $PY eval/pipeline.py summary     # beside the direct baseline

- **The route.** A problem whose translation yields a usable plan gets the plan
  prompt (NL, one prompt, with the description). Otherwise it gets the direct
  prompt, the description alone.
- **Which direct prompt.** For a VerilogEval problem, the one with the
  benchmark's rules suffix on (`generate --rules`), since that is the stronger
  baseline there. RTLLM has no rules option, so its problems get the plain
  direct prompt. `route.json` records which, as `prompt`.
- **When it falls back.** The reply holds no readable problem file; the
  compiler or the planner's loader rejects it; the planner finds no plan; the
  templates cannot render the plan; or the module they render does not compile.
- **What it cannot catch.** A translation that plans to a wrong design. Nothing
  short of a testbench can tell, and the routing never uses one.
- **Each problem's route** and the reason are in its `route.json` and in
  `run.json`.

The run directories, `eval/runs/pipeline` and `eval/runs/pipeline_greedy`, are
ordinary ones, so `report` and `compare` work on them.

Options go before the command:

    $PY eval/pipeline.py --manifest rtl_designs/pilot/heldout.json --tag heldout build

- **`--manifest`** runs other problems than the pilot's.
- **`--tag`** keeps a run apart, in `eval/runs/pipeline_<tag>`.
- **`--votes K`** is the agreement rule, a partial answer to the wrong
  translation that plans. The description is translated K times, sampled, and
  a plan is used only if more than half of the K translations give it.
  Otherwise the problem gets the direct prompt. Two translations agree if
  their plans are the same once each state is renamed by its code; a
  translation with no usable plan agrees with nothing. Each problem's
  `route.json` holds the ballot. It still uses no testbench, and it does not
  catch a wrong translation that most of the samples share.
- **`--reuse DIR`** (with `generate`) copies the samples of any problem whose
  request is byte for byte the one in `DIR`, in place of generating them again.
  The seeds are fixed, so they are the samples this run would produce. The
  direct baselines, rules off and on, are always looked in. Give it once per directory.

## Leave one family out: can the model write the methods?

`learn_family.py` is a first test of producing the domain instead of writing
it. It removes one design family's methods from `rtl_designs/rtl_domain.hddl`,
asks the model for them, and tests what comes back.

    $PY eval/learn_family.py slice wrap_counter    # what is removed; --show prints the prompt
    $PY eval/learn_family.py run wrap_counter      # 8 runs, up to 3 answers each
    $PY eval/learn_family.py summary

- **What is removed.** The methods only that family's plans use, and any task
  left with no method. The actions stay: this is the "methods only" rung.
- **What the model sees.** The rest of the domain, what a problem of that kind
  states (from `problem_guide.txt`), and two example problems. Every comment
  is stripped except the one above each action, so nothing written about the
  removed methods is left in.
- **How an answer is tested,** stopping at the first failure: it holds only
  tasks and methods; the planner loads it; every training problem plans; the
  plan is the same under two seeds; the templates can write it out; the module
  simulates correctly; and the other families' plans are unchanged.
- **Repairs.** A failed answer goes back with the diagnostic, up to
  `--rounds` answers in all.
- **Held-out problems.** A run that passes is then tried on the family's other
  generated problems, which it was never shown or tested on.

The problems are generated by `rtl_designs/check_*.py` and judged against a
Python model. No benchmark testbench is read. The three families with such a
generator are `wrap_counter`, `table_fsm` and `mealy_detector`. Runs are in
`eval/runs/learn/`.

Two options go before the command. `--tag NAME` keeps a run apart, in
`eval/runs/learn_NAME`. `--proposer-config FILE` runs the model under another
configuration than the executor's: `executor/proposer_config.json` is the
same model sampled at temperature 0.2, with a context long enough to decode
this prompt greedily (`run --greedy`, one run).

### Step lists, and lifting them

Asked for methods, the model produces nothing that loads. `learn_ground.py`
asks for a ground decomposition instead: for one training problem, the steps
that carry out `(implement_module m)`, each an action or a task that still has
methods, with the problem's own names as arguments.

    $PY eval/learn_ground.py show wrap_counter     # the prompt for its first problem
    $PY eval/learn_ground.py run wrap_counter      # 4 lists a problem, up to 3 answers each
    $PY eval/learn_ground.py summary

- **How a list is tested.** Each step must be a known action or task with the
  right number of arguments. The planner then carries the steps out in order,
  as the problem's task network; if it cannot, the first step it cannot do is
  found and named, with an action's precondition. The resulting plan is
  rendered and simulated as before.
- **Steps may be written without parentheses.** The model leaves them off.

`learn_steps.py` asks for less again. The model never writes a step. At each
turn the planner works out every step that can be taken next, the templates
work out what each would add to the module, and the model sees the module so
far and that menu and answers with a number. It sees no HDDL.

    $PY eval/learn_steps.py show wrap_counter                    # the first turn's prompt
    $PY eval/learn_steps.py run wrap_counter                     # 4 lists a training problem
    $PY eval/learn_steps.py --tag random run wrap_counter --policy random --runs 25
    $PY eval/learn_steps.py summary

- **A menu entry** is a step with the problem's names, the sentence of each
  action it comes to, and the lines of Verilog it adds. A step that records a
  decision adds no code and is shown with the code it makes possible.
- **What is left off the menu:** a step that changes nothing; one that does
  exactly what another does (the task is kept over the action); an action with
  an argument nothing ties down, when there are more than two ways to fill it
  in; and a step whose code cannot stand where it would go, because a port is
  not declared yet, the module header is not written, or blocks would not nest.
- **A list ends** at the step that writes `endmodule`, and is then simulated.
  There is no repair.
- **`--policy random`** chooses uniformly from the same menus, with no model.
  It measures what the model's choices add.
- Lists that pass are written where `lift.py` looks:
  `--from runs --runs-dir eval/runs/steps`.

`lift.py` generalises checked lists into methods symbolically:

    $PY eval/lift.py wrap_counter --from hand     # from the hand-written methods' own lists
    $PY eval/lift.py wrap_counter --from runs     # from the lists the model got right

- Lists with the same sequence of step names become one method.
- An argument becomes a variable unless it is a domain constant, and each
  variable is tied to the module by a fact that picks out its value in every
  example.
- Two methods are told apart by a kind of fact one's problems have and the
  other's lack.
- The methods are tested as `learn_family.py` tests a model's, and then on
  the family's problems from outside the generator.
- A list whose length depends on the problem, one block of steps a state,
  needs a recursive method. `lift.py` refuses such a family; it does not
  guess. `lift_loops.py` lifts it.

`lift_loops.py` lifts lists that grow with the problem into recursive methods:

    $PY eval/lift_loops.py table_fsm --from hand     # from the hand-written methods' own lists
    $PY eval/lift_loops.py table_fsm --from runs     # from the lists the model got right

- **Chains** are the orders the problem's facts define: the states by
  `first_listed`, `listed_after` and `last_listed`, the ports by
  `first_port`, `next_port` and `last_port`.
- **A loop** is a run of steps grouped by elements of a chain. It may hold
  another loop: for each output port, for each state. A run of decisions is
  first put in the chain's order, if that leaves the module and the facts
  unchanged.
- **Variants** are the groups that do the same thing, such as an output's
  first state, a later one, and a state it is not 1 in. Each is told apart
  from the others by facts that hold before all its groups and before none of
  the others'. First choice is what the group's own actions need; next, for a
  group of no steps, the element's kind (`input_port`); next, the absence of
  what the others' actions need. Where an element stands in a chain comes
  last of all. A fact may name "some" object, read as an `exists`.
- **Each loop becomes a task** with two methods a variant: one that does the
  group and recurses on the next element, and one for the last.
- **A passing list is normalized first.** A task that comes only to
  declarations becomes those declarations, and decisions and declarations
  are sorted into the chains' order: each state's two transitions, then its
  declaration. Each swap must leave the same lines of code, and the result
  must still pass. The model declares states one at a time, in its own
  order, and a lone declaration would tie to nothing.
- **A passing list is cleaned first** of any block it opens and closes with
  nothing in it, if what is left still passes. The model's state-table lists
  open a clocked block before reading the table and close it at once. The
  menus do not refuse this: refused there, it sent the lists into a dead end.
- Methods are learned from one list. Every distinct passing list is tried,
  longest first, and the first whose methods pass every training problem is
  kept. They are then
  tested on the held-out problems. Each attempt's methods and diagnostic are
  kept in the run directory.

`learned_domain.py` puts learned families together:

    $PY eval/learned_domain.py wrap_counter=eval/runs/steps_lift/wrap_counter_v3/answer.hddl \
        table_fsm=eval/runs/steps_lift/table_fsm/answer.hddl --out eval/runs/steps_lift/combined

- **The domain** is the full hand-written one less the methods only those
  families use, with each family's learned methods (an `answer.hddl` from
  `lift.py` or `lift_loops.py`) added.
- **Checks:** every training and held-out problem of each learned family
  passes; its problems from outside the generator plan; and every problem of
  the other families keeps the plan the hand-written domain gives it.
- Each family was learned with only its own methods removed. This checks
  that learned methods leave each other's problems alone.

`menu_data.py` and `scorer.py` are the first pieces of a learned chooser
(`docs/HRL_notes.md` §5, not in the repo):

    $PY eval/menu_data.py table_fsm                 # eval/runs/menu_data/table_fsm.json
    $PY eval/scorer.py evaluate wrap_counter table_fsm
    $PY eval/scorer.py train wrap_counter table_fsm --out eval/runs/scorer/model.pt

- **The data:** every distinct list of every run of a family's training
  problems, pooled into menu states. For each entry taken at a state, how
  many lists through it passed and failed, and 15 features that name no
  family. Two entries at a state with different pass rates make a preference
  pair. An entry the current menu rules would not offer is left out.
- **The model:** a reward per entry from its features, an MLP or (the
  default) linear, trained by Bradley–Terry cross-entropy over pairs. CPU,
  seeded.
- **`evaluate`** reports pairwise accuracy on pairs never trained on, leaving
  out one problem and one family at a time, beside a coin and a one-feature
  heuristic.

`rollouts.py` labels by value instead of by whole lists:

    $PY eval/rollouts.py mealy_detector --runs-dir eval/runs/steps_r60_t085 --dry-run
    $PY eval/rollouts.py mealy_detector --runs-dir eval/runs/steps_r60_t085
    $PY eval/scorer.py evaluate mealy_detector --data eval/runs/rollouts --with-llm

- At every state a run's lists passed through, the model's probability of
  each entry (`executor_score`). Where its likeliest entry is under 0.9, the
  list is finished several times from each of the likeliest entries, by the
  model at the evaluation temperature, under the current menus.
- An entry's pass rate over its rollouts estimates its value. The data has
  `menu_data.py`'s form, with the model's log-probability of each entry,
  which `scorer.py --with-llm` uses as a feature.

`learn_steps.py run` can choose with a scorer:

    $PY eval/learn_steps.py run mealy_detector --policy combined --scorer M.pt --weight 1.0
    $PY eval/learn_steps.py run mealy_detector --policy combined            # weight 0: the model alone, on the menu
    $PY eval/learn_steps.py run mealy_detector --policy scorer --scorer M.pt

- **`combined`** draws from softmax((log p + weight × score) / T), with log p
  the model's probability of each entry's number and T the configuration's
  temperature. **`scorer`** takes the entry the scorer rates highest. Every
  draw is seeded by the list.

## What each check means

For every sample, in order, stopping at the first failure:

1. **Extraction**, per benchmark (below). No module means an **abstention**.
2. **Syntax:** the extracted code alone compiles in Icarus 12 with
   `-Wall -Winfloop -Wno-timescale -g2012`, the flags VerilogEval uses. There is
   no `-s`, so a wrong module name is not a syntax failure.
3. **Functional:** the benchmark's own test (below). A compile failure *here*
   happens after the module compiled alone, so it is an **interface error**, a
   module that does not bind to the testbench.

**Reported beside the ladders, never part of pass/fail:**
- synthesizability in Yosys (`read_verilog -sv; synth -top`), with Yosys front-end
  errors kept apart from synthesis errors;
- a strict Verilog-2005 check (`-g2005`), to show how often "Verilog" comes
  back as SystemVerilog;
- how many replies were cut off at `max_new_tokens`.

**Failure breakdown categories:** abstention, syntax error, interface error,
simulation fail, timeout.

### VerilogEval v2

Everything follows its own scripts, ported line for line:

- **Prompt:** `sv-generate`'s spec-to-RTL template, with its system message,
  the `Question:` / `Answer:` frame and "Enclose your code with [BEGIN] and
  [DONE]". In-context examples are 0 and the rules are off, `sv-generate`'s
  defaults.
- **Extraction:** the code between `[BEGIN]` and `[DONE]`, else its backtick
  fallback.
- **Test:** sample, test and reference compiled together with `-s tb`,
  simulated for up to 30 s, and classified exactly as `sv-iv-analyze` does. A
  pass is its `.`: no error in the log, no `TIMEOUT`, and `Mismatches: 0`.

### RTLLM 2.0

- **Prompt:** the design description as given, under the executor's default
  system message ("You are a helpful assistant.").
- **Extraction:** the last fenced code block that defines the design's module,
  else the last block defining any module. Preferring the design's own module
  keeps a testbench the model appends from being taken for the design.
- **Test:** RTLLM's Makefile, ported from the proprietary VCS to Icarus. The
  testbench is compiled with the sample and simulated, with the design's data
  files alongside. A pass means the output contains `Pass` or `pass`
  (`auto_run.py`'s rule).
- **Time unit:** the Makefiles give VCS `-timescale=1ns/1ns`. Icarus has no such
  flag, so a file holding only `` `timescale 1ns/1ns `` is compiled first, which
  gives files without their own timescale the same default.

## The self-test, and what it found

`selftest` checks the harness against each benchmark before any run counts:

- **Every golden reference must pass** the syntax and functional checks.
  Problems whose golden fails are excluded from every report, and listed.
- **A stuck-at-0 stub must fail.** The stub is a module with the golden's ports
  and every output tied to 0. A testbench it passes cannot tell a working
  design from a dead one. Such problems are flagged, and the report adds a
  functional ladder without them. The stub is built from the golden's
  interface alone, so there is one for every problem, the eight whose golden
  Yosys cannot synthesise included.

On the pinned tools and commits:

| | VerilogEval v2 | RTLLM 2.0 |
|---|---|---|
| Golden fails (excluded) | 4: `Prob082_lfsr32`, `Prob141_count_clock`, `Prob156_review2015_fancytimer` (the testbench's own watchdog prints `TIMEOUT` even for the golden, which VerilogEval's classifier scores as a failure; the simulations report zero mismatches); `Prob099_m2014_q6c` (the testbench connects ports `Y2` and `Y4`, which the reference does not have) | 5: `asyn_fifo` and `ring_counter` (Icarus 12 does not support the testbench's `break` / whole-array assignment); `freq_divbyeven` (the testbench names an instance `checker`, a SystemVerilog keyword); `clkgenerator` and `radix2_div` (testbench races: the testbench samples on the same time step the design changes, which VCS and Icarus order differently) |
| Stub passes (flagged) | `Prob001_zero`, `Prob002_m2014_q4i` (the correct output *is* constant 0); `Prob053_m2014_q4d` | `edge_detect` (its checks combine with `&&` where `\|\|` was meant); `square_wave` (it checks only that the output is never high for more than 8 cycles) |
| Golden does not synthesize in Yosys | 6 (e.g. `Prob095`: a latch inferred in an `always_comb`) | 2 (`float_multi`, `synchronizer`) |

So the ladders cover **152 VerilogEval problems and 45 RTLLM designs**.

## Checked

- **Unit tests pass:** the estimator against the binomial definition, the
  ladder never decreasing with k, the split's identity, McNemar, and extraction
  on each benchmark's reply shapes.
- **Smoke runs** (5 problems, n = 4, and greedy) gave the expected outcomes,
  checked sample by sample. Mismatches, compile errors and passes were each
  confirmed from the logs.
- **Comparing a run with itself** gives exactly zero on every difference.
- **Resume** skips every finished problem.
- **The harness's greedy reply** to RTLLM's fsm is byte-identical to
  `executor_run`'s.

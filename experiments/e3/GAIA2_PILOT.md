# Gaia2 feasibility pilot

This pilot checks whether an existing fixed-tool benchmark can naturally occupy
the state/LLM-time gap in the three-workload experiment. It does not modify task
prompts, inputs, oracle actions, domain tools or add artificial delays/state.

## Frozen inputs

- ARE source: `facebookresearch/meta-agents-research-environments`, commit
  `a9fd2edccb4bc7e22fbf45c8482a5fef30a2a5a4`.
- Dataset: `meta-agents-research-environments/gaia2`, revision
  `78ea3bdbdeec2bdcd6afa5420915d8a22f23ed99`, `execution/validation`.
- Original Parquet SHA-256:
  `d6ded47be84b740866ca7617e45d4409f7ecf36f9b94b7beb3f1af6da99d0198`.
- Selection: the first two rows, in published dataset order, sharing the first
  row's universe. No model or cost results were used for selection.
- Selected scenarios: `scenario_universe_25_vetd7u` (row 0) and
  `scenario_universe_25_8nhsrv` (row 19). Their published initial app states are
  identical. They respectively coordinate apartment selection/relative emails
  and contact/calendar/email cleanup plus messaging.
- Each complete scenario is retained; its subtasks are not separate new tasks.
- This is an existing simulated consumer environment, not production traffic.

Artifacts are under `results/e3-gaia2-pilot/`: `dataset-source.json`, sealed
`plan.json`/`seal.json`, original `tasks/`, `preflight.json`, per-cell `runs/` and
`logs/`. Dependencies are isolated in that directory and recorded in the plan.

## Execution and validation

The feasibility run uses the official ARE default ReAct JSON agent, not Codex.
It retains the native scheduler, app tools, event graph, original oracle and
GraphPerEventJudge. Candidate models are Qwen3.5-27B and DeepSeek V4.1 Flash;
each scenario/model cell has one attempt. This is not an official leaderboard
configuration: collection used a Qwen3.5-27B judge; final offline validation uses
the official default Llama3.3-70B model via OpenRouter rather than the official
Hugging Face endpoint, with the Qwen diagnostics retained separately.
The per-scenario pilot budget is 900 seconds and at most 80 tool calls. This is
an exploratory sample, not an estimate of full-benchmark performance.

The two published tasks both pass their official oracle execution preflight.
Failed candidate tasks remain in the pilot artifacts and are never eligible
for cloud replay. No FC or Session deployment is part of this local pilot.

## Measurement boundary

`S` is **backend app snapshot demand**, following the snapshot-boundary approach
of the existing SDK experiment. For each backend tool, count all backend app
objects before the call as a read. Count the post-call snapshot as a write when
the tool declares a write or the observer detects a backend change. Repeated
accesses count again. A stateless final answer, System call or user-interface
call contributes no backend transfer demand.

This is not field-level data access, peak memory, dirty-byte deltas, or measured
object-storage traffic. Backend objects come from `env.get_apps_state()`;
controller-only AUI/System/InternalContacts state is excluded by that upstream
API. File tree metadata is included; a Files tool call makes byte coverage
incomplete because this pilot does not measure lazy file payload reads. Such
captures are not successful measured cases.

`D` is the sum of candidate streaming HTTP durations through response EOF,
including transport attempts. Judge calls, tools, scheduling and initialization
are recorded separately. No endpoint/token substitutions or fake responses are
used. The text API adapter follows upstream ARE role conversion, preserves
candidate reasoning in a separate artifact, drains SSE past `[DONE]` to EOF,
and stops the experiment on transport/configuration errors.

## Restoration audit and current limits

Native JSON state roundtrip is tested on fresh app instances. Never deepcopy
filesystem resource owners: a copied destructor can delete the original path.
Preflight initially caught this integration issue; original tasks were reloaded
before any candidate calls and the failed preflight log was retained.

The native Files snapshot differs after restoration only in the fresh physical
scratch-directory name. Its JSON describes a tree with lazy file placeholders,
not a bundle of mutable file contents. AUI loading normalizes message timestamps.
Neither a JSON equality check nor this pilot certifies full FaaS restoration of
the environment clock, event queue, pending notifications and lazy file bytes.
Every local result is therefore explicitly marked `cloud_eligible=false`.

An additional detached-instance audit found that `CityApp.get_state()` omits
the mutable API call counter/rate-limit state, and app JSON does not preserve
the RNG state used to allocate new email/message/event IDs. Native restoration
reset the City call counter from 1 to 0 and reused an earlier generated email
ID. Evidence is in `native-state-coverage-audit.json`. Snapshot byte coverage in
this pilot means coverage of the published backend snapshot interface only;
it does not certify all semantic runtime state. A complete future state bundle
must preserve these fields without changing the domain tools.

The first live adapter integration failed after the first successful tool call
because ARE's internal `tool-call`/`tool-response` roles were not converted. The
official recoverable-error loop continued issuing rejected requests. This
attempt was stopped, retained under `integration-attempts/v0/`, and excluded
from successful measurements. The adapter and transport failure gate were fixed;
prior plans and the integration receipt remain available. This was not a
business-score retry or a change to benchmark tasks/tools.

The first completed candidate task reached official validation but event-log
export failed on a nested `Contact` object. Its existing API/tool records,
official validation and serialized environment state were sufficient to recover
the receipt and event log without rerunning any model or tool calls. The export
conversion was fixed for later cells and the previous producer plan retained.
The recovered cell has no reconstructed total wall time; candidate `D` and
snapshot `S` come directly from its complete per-call receipts.

An upstream LiteLLM response normalization copied into the initial adapter
replaced every `True`/`False` substring with lowercase text. This corrupts
case-sensitive grader verdict tokens: the unmodified upstream signature checker
accepts `[[True]]` but returns no verdict for `[[true]]`. The detached regression
is recorded in `grading-protocol-audit.json`. All initial online verdicts are
therefore retained as invalid-protocol evidence, not used as final success labels.
The adapter now passes model text verbatim. `gaia2_regrade.py` reconstructs saved
completed events and uses the unchanged official offline graph evaluator, with
the same Qwen judge and verbatim responses, for **all four cells**. It never
reruns candidate models/tools or modifies their answers. Corrected verdicts and
grader receipts live under each cell's `regrade-verbatim-judge/` directory.

The verbatim Qwen sanity judge additionally rejected the upstream-generated
`content:` argument label as if it were a technical artifact emitted by the
candidate. The saved candidate content itself did not start with that label.
Consequently all four event logs were also evaluated uniformly with the
official default Llama3.3-70B model (OpenRouter route, temperature 0), without
changing the graph checker or candidate outputs. These fixed-profile results
under `regrade-default-judge/` are the report's primary labels; the report also
retains the Qwen labels, rather than selecting whichever judge passes a case.

## Reproduction

Run from the repository root, using the isolated environment:

```sh
export PYTHONPATH=results/e3-gaia2-pilot/sources/are:.
results/e3-gaia2-pilot/.venv/bin/python -m experiments.e3.gaia2_pilot check
results/e3-gaia2-pilot/.venv/bin/python -m experiments.e3.gaia2_pilot run
results/e3-gaia2-pilot/.venv/bin/python -m experiments.e3.gaia2_regrade \
  --model qwen3.5-27b --identity scenario_universe_25_vetd7u --judge-profile official
.venv/bin/python -m experiments.e3.gaia2_pilot_report
```

The run command skips cells with receipts, rejects interrupted cell directories,
and verifies sealed inputs and producers. Do not rerun preparation over the
existing plan or overwrite failed/interrupted attempts.
The regrade command above illustrates one cell; reproduce the declared grading
protocol for both original scenarios, both models and both judge profiles before
running the report.
It rejects an existing regrade directory rather than overwriting earlier grades.

Regression checks:

```sh
uv run --no-project --with pytest --python .venv/bin/python \
  python -m pytest -q tests/test_e3_gaia2_pilot.py
```

## Results

All four candidate executions completed with complete per-call API and published
backend-snapshot receipts. The default Llama judge passed all four. The verbatim
Qwen judge rejected all four: both A cases over the dollar/euro discrepancy in
email wording, and both B cases over the upstream-added `content:` argument
label. Both sets of judgments remain available. These disagreements prevent
treating the pilot as an unambiguous formal success set or cloud-ready cohort.

| Original scenario | Candidate model | D (seconds) | Snapshot S (MiB) |
| --- | --- | ---: | ---: |
| A: `scenario_universe_25_vetd7u` | Qwen3.5-27B | 177.94 | 86.15 |
| A | DeepSeek V4.1 Flash | 106.45 | 88.36 |
| B: `scenario_universe_25_8nhsrv` | Qwen3.5-27B | 118.03 | 64.01 |
| B | DeepSeek V4.1 Flash | 69.17 | 72.84 |

The widest state gap in the existing 420 successful Codex references is
8.6038–1788.0361 MiB. All four pilot snapshot measurements fall within it.
For original scenario A, cumulative snapshot S differs by 2.56% while D differs
by a factor of 1.67; for B the corresponding figures are 13.80% and 1.71.
These are observed natural execution differences, not a controlled intervention.
The harness differs from the Codex reference captures, and this metric omits
semantic runtime state not exported by the upstream app snapshot interfaces.

Machine-readable measurements, the comparison figure (PNG/PDF/SVG/HTML), and
receipt/artifact hashes are in `results/e3-gaia2-pilot/report/`. The report
recomputes S and D from raw evidence and checks the grading/candidate call split.
The original candidate results retain their initial protocol-broken grades;
`report/summary.json` explicitly adds corrected default/Qwen labels without
overwriting those historical receipts.

No platform winner or cost boundary is inferred from local traces alone. Equal
initial state does not imply equal cumulative S: tool count and writes matter.
No Gaia2 task has been sent to either cloud platform.

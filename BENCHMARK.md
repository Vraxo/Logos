# Symbolic-sequence capability benchmark

## Purpose

The benchmark is the practical measure of progress for the symbolic-sequence experiment. Its question is not whether the architecture has become larger or whether more unit tests pass. Its question is:

**What can a person actually say to the system, and what does the system return?**

The benchmark runs the experiment's existing user-facing language/dialogue path, explicit prefix-continuation operation, structured goal interpretation, and declarative tool selection. It records generated responses, desired effects, and candidate operation plans. It is not a training set, a corpus, a source of runtime language knowledge, or a mechanism for teaching the system.

## Development rule

Do not expand the architecture merely because another construction or abstraction can be added. First identify a visible benchmark failure or a missing practical capability. Work on the smallest general mechanism that addresses it, then rerun the same suite.

The benchmark does not prescribe a numerical reward or automatically judge natural-language quality. Human approval is the quality decision.

## Initial suite

The current suite contains 78 cases across:

- raw prefix continuation and ambiguity;
- grounded declarative language;
- yes/no and wh-questions;
- compound logical statements;
- multi-turn reference resolution;
- unsupported or currently out-of-scope requests;
- imperative action requests represented as desired-state goals;
- selecting a described operation from its declared effects and identifying missing required arguments.

Some cases deliberately exceed current language coverage. Their purpose is to expose the actual boundary, not to imply that the system should already pass them. The case list is curated and should grow only when a new case represents a distinct capability, a meaningful composition, or a newly discovered failure mode. Avoid near-duplicate prompt inflation.

Each dialogue case starts with a fresh dialogue context. Turns inside that case share context. Continuation cases use the explicit continuation API, corresponding to `:continue` in the REPL. Goal cases run the same `SymbolicConversationModel` user-facing response path as the REPL. Internal goal/tool-planning diagnostics are tested separately and are not substituted for what the user actually sees.

## Human-reviewed regression baseline

The baseline lives in `benchmark/baseline.json`. Each case stores its latest observed response separately from explicit human decisions. Observations are refreshed on every benchmark run; they are not approvals. The decision fields are:

- **Approved:** the exact response sequence is acceptable.
- **Rejected:** the exact response sequence is unacceptable.
- **Unreviewed:** no decision has been made.

Every run compares the current response sequence with the baseline:

| Result | Meaning | Human action |
|---|---|---|
| Approved | Exact match to the approved response | Skip |
| Changed | An approved case now produces a different response | Review old and new |
| New | No approved response exists yet | Review |
| Rejected | This exact response was previously rejected | Skip |

A changed response is not automatically a regression. It may be an improvement or an acceptable alternative. The reviewer decides. Approving a changed response replaces the previous approved response. Rejecting it records that exact output so it is not repeatedly presented for review. Skipping never changes the baseline.

Comparisons are exact and conservative. This intentionally catches wording changes; it does not attempt semantic similarity or automatic quality scoring. A future explicit review can approve an acceptable alternative.

## Running

From `experiments/symbolic-sequence`:

```sh
python benchmark.py
```

Run with interactive human review:

```sh
python benchmark.py --review
```

The runner writes:

- `benchmark/results/latest.json`: machine-readable outputs and statuses;
- `benchmark/results/report.md`: a readable comparison table;
- `benchmark/baseline.json`: latest observed response for each case, plus separately preserved human approvals and rejections.

The generated results directory is local output and should not be committed. The curated cases and reviewed baseline are version-controlled.

## Review and development cycle

1. Run the benchmark and inspect the capability table.
2. Skip exact approved matches and previously rejected exact outputs.
3. Review new and changed outputs. Compare full multi-turn transcripts, not isolated final sentences.
4. Approve, reject, or skip each result.
5. Identify the most important practical capability gap shown by the failures.
6. Implement a reusable mechanism that addresses that gap.
7. Run the full benchmark and ordinary unit tests again.
8. Review every changed response before updating the approved baseline.

A successful architectural change is not sufficient by itself. It must improve a real capability without silently damaging previously approved behavior.

## Interpretation

The report is an evidence ledger, not a single score. Counts are useful for seeing review workload and coverage, but they must not be presented as a measure of intelligence. A case may be approved because a conservative, honest response is correct for an unsupported request. Conversely, a fluent answer is not necessarily good if it is ungrounded.

The tool catalog describes operations and their input schemas separately from the language model. The action planner matches desired effects against those descriptions, fills arguments only from grounded goal values or declared defaults, and reports missing required inputs. Multiple matching tools remain ambiguous rather than being selected arbitrarily.

The long-term objective is increasingly useful, compositional conversation and agency: the system should understand requests as goals, preserve context, reason about the operations needed, verify outcomes, and generate appropriate language using general symbolic mechanisms. The benchmark exists to keep that objective concrete and to prevent development from becoming architecture-building without demonstrated capability.

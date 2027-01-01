# Canonical execution IR — schema (Phase 1)

This document describes `symbolic_sequence/ir.py`, the canonical,
backend-independent representation defined by Phase 1 of
[GPU_EXECUTION_ROADMAP.md](GPU_EXECUTION_ROADMAP.md). The module is CPU-only.
It makes no CUDA, Triton, or device assumptions, and it does not change the
behavior of the existing Python engine.

## Principles

- **Integer identity.** Predicates, terms, atoms, rules, and proof nodes are
  referenced by integer index into append-only tables.
- **Canonical interning.** Each atom and each rule appears at most once. Each
  fact set is strictly increasing. Equal states produce identical JSON.
- **Flat buffers.** Variable-length data uses CSR-style offsets, not nested
  objects.
- **Validated on construction.** Invalid states raise `IRValidationError`
  (a `ValueError`). Nothing is repaired silently.

## Program (`IRProgram`)

| Field | Meaning |
|---|---|
| `predicates`, `predicate_arity` | Predicate names and fixed arities (arity ≥ 1). |
| `terms`, `term_kinds` | Constants and variables. Kind `0` = constant, `1` = variable. Variables are exactly the names matching `?identifier`. |
| `atom_predicate`, `atom_offsets`, `atom_args` | Unique atom rows `(predicate, argument terms)` in CSR form. |
| `facts` | Strictly increasing atom IDs. All facts are ground. |
| `rule_head`, `rule_body_offsets`, `rule_body` | Unique rules. Each body has at least one atom. Every head variable occurs in the body. |

Set semantics match `InferenceEngine`. Constants may be any non-empty string,
including punctuation. `IRBuilder.build(facts, rules)` interns the input in
first-seen order, and `IRProgram.decode_facts()` and `decode_rules()` return
the same values as `InferenceEngine.facts()` and `rules()`.

## Execution state (`ExecutionState`)

| Field | Meaning |
|---|---|
| `frontier` | Branches. Each has `goals` (pending atom IDs), `bindings` (sorted, unique `(variable, term)` pairs), and `proof` (proof index or `-1`). |
| `proofs` | Append-only proof DAG. A node is either a stored fact (`rule = -1`, no premises) or a rule application with one premise per body atom. Premises must refer to earlier nodes. |
| `tokens` | Emitted tokens, all constant terms. |

The frontier and proof layouts are provisional. The roadmap requires that they
be measured before they are fixed.

## Serialization

`dumps(state)` writes canonical JSON:

```json
{"format":"logos-ir","version":1,"state":{"program":{...},"frontier":[...],"proofs":[...],"tokens":[...]}}
```

`loads(text)` checks the format name, the version, and all invariants. Any
other version is rejected. A version bump is required for any incompatible
layout change.

## CPU reference executor (Phase 2, partial)

`symbolic_sequence/ir_executor.py` provides `IRExecutor(program).query(atom)`.
It operates on integer term and predicate IDs and mirrors
`InferenceEngine`'s solver: fact and rule order, unification order, the
variant-based cycle check, the depth limit of 64, and answer deduplication.
`tests/test_ir_executor.py` checks that its answers equal
`InferenceEngine.query_atom` exactly, including order. The checks cover
recursive and cyclic rules, repeated variables, unknown constants, and 150
randomized programs.

Each answer can also carry a derivation (`query_with_proofs`). A `ProofTree`
records, for each node, its ground conclusion, the rule used (or a stored
fact), and its premises. `verify_proof` checks a tree against the program on
its own, without the solver. It confirms each leaf is a stored fact, each rule
instance matches with consistent variable bindings, and each conclusion is
ground. The randomized tests check that every answer has a verified derivation
consistent with the answer, and that tampered trees are rejected.

**Schema gap found:** the Phase 1 `ProofNode` can only reference atoms already
in the program's atom table. A derived conclusion is usually not in that table,
so the executor keeps proofs as nested `ProofTree` values instead of the flat
`ExecutionState.proofs` table. Closing this gap requires either interning
derived atoms in an extended table or defining a separate proof-atom table. That
decision belongs with Phase 4's proof storage, and it is not made here.

Phase 2 is only partly complete. Only atomic queries are covered. The
continuation, grammar, and dialogue layers are not yet on the IR.

## Nested term encoding (`ir_terms.py`)

The continuation kernel works on nested terms: string constants, `Variable`
values, and `Expression` trees. `TermTable` stores them as flat records. Each
node is a constant, a variable, or an expression with argument node IDs. The
table is append-only and interned, so identical subterms share a node. Every
argument refers to an earlier node, so the structure is acyclic by construction.
Validation rejects forward references, arguments on leaves, unknown kinds, bad
offsets, and variable or expression names containing whitespace. Decoding
returns values equal to the originals.

This is an encoding only. Unification and rewriting remain in
`symbolic_continuation.py`. The encoding is a prerequisite for moving the
rewrite kernel onto the IR. It is not yet part of `ExecutionState`, and its
version number is separate from the program format.

## Rewrite-rule encoding (`ir_rules.py`)

`RuleTable` encodes `SequenceRewriteRule` values over one shared `TermTable`.
The pattern and each replacement symbol are term nodes. Replacements carry a
kind: a literal terminal, a variable terminal, or an expression. Each premise
atom is stored as an expression node, with `?x` mapped to `Variable("x")`.
Decoding goes through the rule's normal constructor, so the rule's own checks,
including that every replacement variable is bound, apply again. Round-trips
are exact on the continuation test rules.

Encoding only. Matching and rewriting remain in `symbolic_continuation.py`.
Structural checks in `RuleTable` cover kinds, node references, offsets, and
blank names. Rule-level invariants are enforced by `SequenceRewriteRule` on
decode and at construction. Interned nodes mean that a corrupted table cannot
be built by renaming a single variable, so there is no separate test for that
path.

## Continuation premises on the IR (first slice)

`SymbolicContinuation(..., premise_backend="ir")` evaluates rule premises with
`IRExecutor` instead of `InferenceEngine.query`. The default remains
`"engine"`, so existing behaviour is unchanged. `tests/test_ir_premises.py`
runs identical continuations on both backends and requires identical
decisions, tokens, alternatives, derivation counts, and proof text. Those
cases cover single answers, ambiguity, blocking, empty knowledge, repeated
variables, and premise-free rules.

Limits of this slice:

- This option is narrower than `continuation_backend` (below). It changes only
  premise evaluation, and it snapshots knowledge at construction. Prefer
  `continuation_backend="ir"`. It is kept unchanged so that its tests remain
  valid.
- Under this option, a predicate used with several arities still fails loudly
  (`IRValidationError`). `continuation_backend="ir"` does not have this
  limitation, because it keys each name and arity separately (see below).

## IR-native continuation kernel (`ir_continuation.py`)

`IRSymbolicContinuation` runs the same algorithm as `SymbolicContinuation` over
IR term nodes. Rules come from `encode_rules`, and provider rules are encoded
the same way at each expansion. Premises are answered by `IRExecutor`.

It is opt-in and separate. `SymbolicContinuation` is unchanged. Its interface
matches the one the conversation model uses: `inspect_next`, `predict_next_token`,
`advance`, `generated`, `is_complete`, and `stream`.

The IR kernel reads premise knowledge through a cached IR program. The program is
built from the engine and reused while the engine object and its revision are
unchanged. The revision is checked at every premise query, and every change to
facts or rules advances it. So the IR kernel answers from the same knowledge the
engine holds at each query. The tests check facts added between calls and a rule
provider that adds a fact in the middle of a call.

Parity evidence:

- `tests/test_ir_continuation.py`: scenario tests, plus 150 seeded random
  programs with premises and knowledge bases. Both kernels must produce identical
  decisions, tokens, alternatives, derivation counts, proof text, and exception
  types.
- `benchmark/ir_capability_parity.py` swaps the IR kernel into the conversation
  model and the static language prefix model, then runs all 81 capability cases
  through both kernels. Responses and traces must match exactly. The full run
  is recorded in `benchmark/ir_capability_parity_report.json` (81 of 81 identical:
  8 continuation, 69 dialogue, 4 goal). `tests/test_ir_capability_parity.py` runs
  the four fast continuation cases.

Speed: on the continuation cases the IR kernel runs at about the same speed as
the Python kernel. This is a CPU Python implementation, with no acceleration.
The IR kernel is not faster yet.

## Selecting the continuation backend

`continuation_backend.py` is the only place that chooses a kernel:

- `"python"` (default): `SymbolicContinuation`, the semantic reference.
- `"ir"` (explicit opt-in): `IRSymbolicContinuation`.

It is exposed through the application APIs. `SymbolicConversationModel(continuation_backend=...)`
drives every continuation the model creates: dialogue, goals, tool sequences,
and prefix continuation. `SymbolicLanguageContinuation(continuation_backend=...)`
does the same for prefix continuation on its own. `chat.py` takes
`--continuation-backend {python,ir}`. `benchmark.run_case_with_trace` takes the
same keyword. The conversation model's `start_continuation` accepts either
kernel type. Nothing is selected by patching module globals.

Mixed arities: the IR program allows one arity per predicate name. The engine
allows several, and the default conversation knowledge uses `tool_effect` with
arities 2 and 3. `knowledge_to_ir` therefore gives each (name, arity) pair its
own generated predicate name, chosen to avoid every existing name. This is
exact, because the engine already matches a query only against facts and rule
heads with the same name and arity. It needs no change to the IR schema or to
its version. `tests/test_ir_continuation.py` checks this against the engine on
randomized mixed-arity knowledge, and `tests/test_continuation_backend.py`
checks a premise rule over the real conversation knowledge.

Parity evidence: `benchmark/ir_capability_parity.py` runs all 81 capability
cases through `continuation_backend="python"` and `"ir"`. Responses and traces
must match exactly. `benchmark/ir_capability_parity_report.json` stores the
result. This is parity evidence only. It is not approval. Approval is a separate
human review step, described in `BENCHMARK.md`.

## Continuation overhead (`benchmark/ir_continuation_benchmark.py`)

The benchmark times both backends on the same inputs. Each workload first
passes an exact parity gate: decisions, tokens, proofs, and end-to-end responses
must match, or nothing is timed. Raw samples and environment metadata are stored
in `benchmark/ir_continuation_benchmark_results.json`.

Metrics: `construct_s` (kernel construction), `conversion_s` (building the IR
program and executor from knowledge, measured alone), `conversion_in_run_s`
(the conversion time inside one full run, summed over every rebuild),
`inspect_s` and `advance_s` (totals over a full run; `advance` includes its own
inspection), `kernel_full_s` (construction plus the advance loop), and
`e2e_s` (prefix workloads, through `continue_prefix`).

Results on this sandbox at commit `01899e1`, before the premise-program cache
(Intel Xeon 2.60 GHz, CPU Python, medians of 3 after 1 warmup). The raw run is
in `benchmark/ir_continuation_benchmark_results_before_premise_cache.json`:

| Workload | Backend | Steps | Kernel, full (ms) | Inspect (ms) | Conversion inside run (ms) | Premise builds |
|---|---|---|---|---|---|---|
| prefix ss-001 | python | 4 | 5 996 | 2 868 | 0 (no premises) | 0 |
| prefix ss-001 | ir | 4 | 5 197 | 2 387 | 0 (no premises) | 0 |
| prefix ss-005 | python | 4 | 4 664 | 2 163 | 0 (no premises) | 0 |
| prefix ss-005 | ir | 4 | 4 061 | 2 167 | 0 (no premises) | 0 |
| chain-16 | python | 18 | 3.1 | 1.6 | – | – |
| chain-16 | ir | 18 | 5.0 | 3.6 | 3.8 | 34 |
| chain-64 | python | 66 | 30.6 | 15.5 | – | – |
| chain-64 | ir | 66 | 39.9 | 30.1 | 38.9 | 130 |
| chain-256 | python | 258 | 322.9 | 160.1 | – | – |
| chain-256 | ir | 258 | 435.1 | 340.8 | 481.2 | 514 |
| chain-256 + provider | python | 258 | 257.8 | 128.3 | – | – |
| chain-256 + provider | ir | 258 | 495.8 | 375.8 | 502.0 | 514 |

Results after the premise-program cache (commit `414bcec`, same machine and
protocol; raw run in `benchmark/ir_continuation_benchmark_results.json`). Every
workload passed the parity gate:

| Workload | Backend | Steps | Kernel, full (ms) | Inspect (ms) | Conversion inside run (ms) | Premise builds |
|---|---|---|---|---|---|---|
| prefix:ss-001 | python | 4 | 81.9 | 78.0 | – | – |
| prefix:ss-001 | ir | 4 | 81.1 | 77.6 | 0.00 | 0 |
| prefix:ss-005 | python | 4 | 76.3 | 72.8 | – | – |
| prefix:ss-005 | ir | 4 | 75.3 | 74.2 | 0.00 | 0 |
| chain-16 | python | 18 | 3.8 | 1.8 | – | – |
| chain-16 | ir | 18 | 3.4 | 1.8 | 0.17 | 1 |
| chain-16-provider | python | 18 | 3.7 | 2.0 | – | – |
| chain-16-provider | ir | 18 | 8.5 | 4.5 | 0.16 | 1 |
| chain-64 | python | 66 | 30.1 | 14.6 | – | – |
| chain-64 | ir | 66 | 25.6 | 13.1 | 0.69 | 1 |
| chain-64-provider | python | 66 | 29.9 | 14.9 | – | – |
| chain-64-provider | ir | 66 | 39.4 | 19.9 | 0.42 | 1 |
| chain-256 | python | 258 | 359.1 | 179.6 | – | – |
| chain-256 | ir | 258 | 320.7 | 161.7 | 1.71 | 1 |
| chain-256-provider | python | 258 | 347.7 | 171.6 | – | – |
| chain-256-provider | ir | 258 | 369.4 | 184.9 | 1.62 | 1 |

Timings on this host vary between runs by roughly 15%. Compare backends inside
one run, not across runs.

Reading the results:

- Prefix workloads show no IR overhead beyond noise. Their rules have no
  premises, so no IR program is built. Most of their time is spent in the
  language model's rule provider, which both backends share.
- Premise-heavy workloads paid for knowledge conversion, because the IR kernel
  rebuilt its program on every call. On chain-256 that was about 480 ms of the IR
  run. It is now cached on the knowledge revision (commit `414bcec`), so each run
  builds the program once. Conversion falls to about 2 ms on chain-256.
- Dynamic providers: in the earlier run (before the cache), the IR provider variant
  cost about 50 ms more over 771 provider calls and 1,542 encoded provider rules. On the Python side,
  the provider variant measured slightly faster than static, which is below this
  run's noise. The raw samples show a spread of about ±15%.
- None of this is a GPU result. These are CPU Python numbers, measured as a
  baseline for the representation.

## Overhead measurement

`benchmark/ir_executor_benchmark.py` reports conversion (`IRBuilder`), executor
construction, IR query time, and engine query time as separate columns. Every
row must pass an exact answer-parity check before timings are printed. These
numbers describe the machine that ran them. They are not a GPU comparison, and
they are not a capability approval.

## Scope and limits

Phase 1 covers the data model, validation, and serialization. The executor
above covers only atomic queries, and its proofs are not yet part of the
serialized state. The existing Python implementation remains the semantic
reference, and it is the default backend.

Phase 2 status: the IR continuation backend is selectable through the
application APIs and is verified against the Python reference. Parity is not
approval. Human approval of expected behavior is separate, and the proof-atom
table decision is deferred to Phase 4.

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

- The continuation kernel is IR-native only when `IRSymbolicContinuation` is
  constructed directly. Production code still uses `SymbolicContinuation`.
  The capability parity script swaps the IR kernel in at test time.
- The `premise_backend="ir"` option on `SymbolicContinuation` still snapshots
  the knowledge base at construction. Only `IRSymbolicContinuation` reads
  knowledge lazily.
- The IR requires each predicate to have one arity. The engine accepts mixed
  arities, so a knowledge base with `owns/2` and `owns/1` fails loudly under
  the IR backend.

## IR-native continuation kernel (`ir_continuation.py`)

`IRSymbolicContinuation` runs the same algorithm as `SymbolicContinuation` over
IR term nodes. Rules come from `encode_rules`, and provider rules are encoded
the same way at each expansion. Premises are answered by `IRExecutor`.

It is opt-in and separate. `SymbolicContinuation` is unchanged. Its interface
matches the one the conversation model uses: `inspect_next`, `predict_next_token`,
`advance`, `generated`, `is_complete`, and `stream`.

The one intended difference from the engine path is when knowledge is read.
Premise knowledge is snapshotted lazily, on the first premise query of each
`inspect_next` or `advance` call. The engine reads live knowledge on every
query. The two agree because the knowledge base does not change within one call.
The tests check facts added between calls.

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
reference.

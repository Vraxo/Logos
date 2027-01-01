# IR Semantic Contract

This document states, for each execution operation, what the Python reference does and what the IR backend must do to match it. It is the written contract that Phase 2 of `GPU_EXECUTION_ROADMAP.md` requires. Each rule names the code that defines it, so it can be checked.

The Python implementation is the reference. Where this document and the code disagree, the code is the reference and this document is wrong. A mismatch is a bug in whichever backend deviates, and it must be fixed before any behavior change is considered.

Parity is evidence, not approval. Matching outputs show the backends agree. They do not show the behavior is right. Approval stays with the project owner through the capability review.

## Scope

Two kernels implement the same operations:

| Operation | Python reference | IR backend |
|---|---|---|
| Knowledge conversion | `InferenceEngine` facts and rules | `knowledge_to_ir` in `symbolic_sequence/ir_continuation.py` |
| Query with answers | `InferenceEngine.query_atom` | `IRExecutor.query` in `symbolic_sequence/ir_executor.py` |
| Query with derivations | (no Python equivalent; proof text comes from the continuation kernel) | `IRExecutor.query_with_proofs` |
| Proof check | (none) | `IRExecutor.verify_proof` |
| Continuation decision | `SymbolicContinuation.inspect_next` | `IRSymbolicContinuation.inspect_next` |
| Continuation step | `SymbolicContinuation.advance` | `IRSymbolicContinuation.advance` |
| Full continuation | repeated `advance` until complete, limit, or blocked | the same, on the IR kernel |
| Dynamic rules | `rule_provider` called once per expanded expression | same call pattern, rules encoded with `encode_rules` |

Backend selection happens in `symbolic_sequence/continuation_backend.py` (`python` is the default). Both kernels are constructed through `create_continuation` and never through module globals.

## Knowledge conversion

- Facts and rules are converted once per query context. Each predicate is keyed by `(name, arity)`, and its IR name is generated from that key. A name used with several arities therefore stays distinct. (`knowledge_to_ir`.)
- The conversion does not reorder facts or rules. Answer order depends on this order, so it must be preserved. (`IRExecutor._sorted_facts` reproduces the order of `InferenceEngine.facts()`, which is by predicate name, then argument names. Answers follow from that order.)
- A conversion failure is an error, not a silent skip. `IRBuilder` raises `IRValidationError` on invalid state.

## `query` and `query_with_proofs`

Required behavior:

1. Unknown predicate, or an argument count that differs from the predicate's arity, gives no answers. It does not raise. (`_answers`.)
2. Answers are returned in the same order as `InferenceEngine.query_atom`. This is an exact-order requirement.
3. Variables are reported by name. An answer that still contains an unbound variable is dropped. (`_answers`, `_is_var` check.)
4. Answers are de-duplicated on the tuple of variable values, keeping the first occurrence. (`seen` set.)
5. `query_with_proofs` returns the same answers as `query`, each with one derivation. The derivation is one witness and is not a list of all derivations.

## `verify_proof`

A derivation is valid when:

- A node with no rule is a stored fact. It has no premises, and its atom is in the stored fact set. (`verify_proof`, fact branch.)
- A node with a rule references a known rule index, has exactly one premise per body atom, and its head and body atoms match the node's atom and premise atoms under one consistent set of bindings.
- Every premise is itself valid, recursively.

Any violation raises `ProofVerificationError`. A verifier must never accept an invalid tree. It may reject a valid tree only if that is a bug, and that bug must be fixed.

## Continuation: `inspect_next`

This decides what happens next without changing state.

Outcomes, checked in this order:

1. `complete`: the kernel is already complete.
2. Derive the first step from every branch, sharing one expansion budget across branches. If the budget runs out, the result is `limit`, and it carries the number of derivations found.
3. No derivations: `blocked`.
4. Group derivations by their next token, where `None` means "the sentence can end here". If there is more than one group, the result is `ambiguous`, with the alternatives in first-seen order and the proofs of every derivation.
5. One group with a token: `ready`, with that token.
6. One group with `None`: `complete`.

The decision includes derivation counts and proof text. Both are part of the observable output.

## Continuation: `advance`

`advance` calls `inspect_next` and changes state only on a decision that names a next step:

- `ready`: the selected token is appended to the generated sequence and the stream. Only branches that derive that token survive. If none do, the kernel raises `RuntimeError`, because that state means the decision and derivation disagreed.
- `complete`: the kernel is marked complete and its branches are cleared.
- `limit`, `blocked`, `ambiguous`: returned unchanged. The state is not modified, so the caller can inspect, widen the limit, or choose among alternatives before advancing.

`advance` never chooses between alternatives. The caller chooses.

## Full continuation

Full continuation is repeated `advance` until a decision is `complete`, `limit`, `blocked`, or `ambiguous`. It performs no selection. Any result other than `complete` is reported as-is. The generated tokens and the stream must be identical on both backends after each call.

## Knowledge updates and rule providers

- The Python kernel reads the live engine. The IR kernel answers premise queries from an IR program built from the engine. The program is reused while the engine object and its revision are unchanged. The revision is checked at every premise query, so a change made at any point, between calls or inside a call (for example by a rule provider), is seen by the next premise query on both backends. `test_knowledge_changed_by_a_provider_mid_call_is_seen_like_the_engine` checks the mid-call case.
- A `rule_provider` is called once per expanded expression, on both backends. Each returned rule is encoded with `encode_rules`. Both kernels call the provider for the same expressions, in the same order. `test_provider_is_called_for_every_expansion` checks the exact call sequence. The IR kernel also reports its call count in `diagnostics`.
- Premises that mix arities are supported for the continuation kernel. The `premise_backend="ir"` option of `SymbolicContinuation` still raises `IRValidationError` on mixed arities. That limit is intentional and is tested.

## Not part of the contract

- Timing and memory. These are measured, not promised. See `benchmark/ir_continuation_benchmark.py`.
- Internal IDs and term arenas. They may differ between backends and are not observable output.
- The storage layout of proofs. The proof-atom table is deferred to Phase 4, and no layout is locked in here.

## How parity is checked

- `benchmark/ir_capability_parity.py`: all 81 capability cases through the public API, comparing responses and traces exactly.
- `benchmark/trace_compare.py`: for any case, reports the first differing response or trace element, with its path and a window of context from each side. Use it to diagnose a mismatch. It does not approve anything.
- `tests/test_ir_continuation.py`, `tests/test_continuation_backend.py`, `tests/test_ir_executor.py`, `tests/test_ir_premises.py`: differential and targeted tests for the operations above.

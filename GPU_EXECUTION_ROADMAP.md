# GPU-First Execution Architecture and Migration Roadmap

## Executive decision

Logos should become a **GPU-first symbolic reasoning system** while remaining backend-independent at the semantic level.

This is not a decision to turn Logos into a neural network, nor a promise that every instruction will execute on a GPU. It is a decision that the expensive, parallelizable reasoning workload must be expressible in a form that can be kept resident on GPU memory and executed in large batches. The CPU remains responsible for orchestration, operating-system interaction, external tools, and work that is inherently sequential or too small to justify a device launch.

The target is not “CUDA calls added to the current Python implementation.” The target is a portable symbolic execution model with:
- one canonical, compact execution representation;
- a CPU reference executor for correctness and debugging;
- a GPU executor as the primary high-throughput backend;
- persistent device-side working state, with batched host/device boundaries;
- the option to distribute independent work across multiple GPUs later.

The semantic contract remains unchanged: the same facts, rules, expressions, goals, evidence, and execution results must produce the same justified outputs regardless of backend.

## Why make this foundational now?

The current implementation is a useful semantic prototype, but its hot path is CPU- and Python-shaped:

- The inference engine stores facts in Python sets and rules in Python lists, and performs recursive rule solving through Python generators.
- The continuation engine represents pending work as Python expression objects, tuples, dictionaries, and recursive branch objects. It recursively expands one branch while finding the next supported symbol.
- Language parsing uses Python parse nodes and recursive semantic evaluation.
- The conversation owner and tool registry coordinate this work through Python objects and callbacks.

These structures make semantics visible and easy to test. They are not an efficient long-term representation for large GPU workloads. Transferring Python objects or individual branches to a GPU would create serialization, allocation, launch, and synchronization overhead that could consume the expected acceleration.

**Treat the current Python implementation as the semantic reference, not as the future execution substrate.** Do not discard it until a new backend has demonstrated equivalence.

## Goals and non-goals

### Goals

1. Make GPU acceleration a first-class architectural constraint before the symbolic workload becomes large.
2. Keep the CPU out of the inner reasoning loop wherever work can be batched or performed on the device.
3. Preserve exact symbolic semantics, proof provenance, ambiguity handling, and the unified conversation/tool stream.
4. Support a CPU-only installation and deterministic reference execution.
5. Support a single NVIDIA GPU first, while keeping the IR and backend boundary portable enough for other accelerators and multi-GPU execution.
6. Measure capability correctness separately from performance.
7. Measure end-to-end latency and primitive throughput, including memory and transfer costs.

### Non-goals

- Do not use neural weights, embeddings, learned next-token probabilities, or a corpus as runtime state as a shortcut to GPU utilization.
- Do not force file I/O, network I/O, UI code, or every tiny control decision onto the GPU.
- Do not promise linear speedup for inherently sequential work or irregular, memory-bound workloads.
- Do not replace proof-directed generation with approximate sampling or silently weaken the current correctness contract.
- Do not write a complete CUDA runtime before the data model and operation semantics have stabilized.

## Target architecture

The runtime is split into five logical parts.

### 1. Host interface and orchestration

Responsibilities:
- Accept input, expose the API/REPL, and render user-visible output.
- Compile or load language, rule, and world data into the canonical representation.
- Schedule sizeable work batches and manage device lifetime.
- Perform filesystem, network, process, and other external tool operations.
- Transfer structured tool results back to the execution runtime in batches.
- Select CPU or GPU execution according to the requested backend and workload size.

This layer must not perform per-branch reasoning in Python.

### 2. Canonical symbolic execution representation (IR)

All hot-path state must have an explicit, compact, serializable layout independent of Python object identity.

The IR should cover:
- Symbols and stable symbol IDs.
- Predicates, arity, typed terms, entities, and values.
- Facts and indexes.
- Rule heads, rule bodies, and premise references.
- Expressions and pending sequence symbols.
- Active derivation branches / frontiers.
- Substitution environments and variable bindings.
- Proof nodes and provenance links.
- Token buffers and stream boundaries.
- Goal, tool-call, and tool-result records.

Initial layout candidates:
- Integer IDs for interned symbols, predicates, variables, and entity references.
- Contiguous numeric buffers instead of one heap object per fact or expression.
- Structure-of-arrays layouts for fields accessed independently by GPU threads.
- Offset-based variable-length storage (CSR-style layouts) for rule bodies, argument lists, and branch contents.
- Explicit type/tag arrays instead of repeatedly inspecting Python classes or string prefixes.
- 32-bit IDs where proven safe, with 64-bit offsets/counts where dataset size requires them.
- Append-only or versioned symbol tables so IDs remain stable during a compiled model's lifetime.

The exact schema is a Phase 1 deliverable. Do not hard-code the first proposed layout into every subsystem before measuring its access patterns.

### 3. Execution interface

Define operations at the semantic level, not as GPU-specific calls. Initial operations should include:
- Load/append/retract facts.
- Query and index candidate facts.
- Match a rule against an expression.
- Unify terms and merge substitutions.
- Evaluate rule premises / relational joins.
- Expand a frontier by one reasoning step.
- Filter, deduplicate, and compact surviving branches.
- Maintain proof/provenance records.
- Determine next-symbol consensus.
- Commit a symbol or produce a structured external-action request.

Each operation must define inputs, outputs, ordering guarantees, error behavior, and determinism requirements. Both executors implement this contract.

### 4. Execution backends

**CPU reference backend**
- Executes the canonical IR.
- Prioritizes clarity, determinism, traceability, and semantic parity.
- Serves as the oracle for differential tests and debugging.
- Remains useful for CPU-only systems and small workloads.

**GPU backend**
- Runs parallel matching, unification, joins, rule application, frontier expansion, filtering, compaction, and consensus reduction.
- Keeps facts, compiled rules, indexes, substitutions, active branches, and intermediate results in device memory across operations.
- Batches work so host scheduling and kernel launches do not occur once per branch or token.
- Uses explicit synchronization only when a host-visible result or external action is required.
- Reports kernel time, transfer time, device memory use, and end-to-end time separately.

### 5. External environment boundary

Tool calls remain part of the unified generated stream. The device can construct a structured tool request from the current symbolic state. The host validates and executes the request against the real environment, appends the structured result, and makes that result available to the next device-side reasoning step.

The GPU must not pretend that external effects happened before the host executor confirms them. Tool errors and results remain evidence in the shared stream.

## GPU execution model

### Frontier-based reasoning

The GPU should process the active derivation frontier as a batch:

1. Read the current frontier from device memory.
2. Identify applicable rules and candidate facts using indexes.
3. Perform unification and premise matching across candidates in parallel.
4. Generate successor branches into bounded output buffers.
5. Remove invalid branches and deduplicate equivalent states.
6. Compact survivors into the next frontier.
7. Maintain proof links for each surviving derivation.
8. Reduce the possible next symbols. Emit only when the existing semantic consensus rule is satisfied.

This preserves the current proof-directed continuation idea. It changes how independent derivations are evaluated, not what counts as a justified output.

### Keep the device busy

The design must avoid this anti-pattern:

- CPU expands one branch.
- CPU copies that branch to the GPU.
- GPU returns one result.
- CPU chooses the next branch.
- Repeat.

Instead, submit large frontiers and let the device complete as much of the reasoning cycle as possible before returning a result. Intermediate data should remain device-resident. Small transfers should be combined into larger transfers. Host/device synchronization should happen at meaningful boundaries, not in an inner loop.

Dynamic branching still needs careful handling. Use bounded buffers, overflow reporting, compaction, and resumable frontiers rather than silently dropping candidates or repeatedly copying the whole search state to the host.

### Memory and indexing

Symbolic workloads may be memory-bound rather than arithmetic-bound. The GPU design must prioritize:
- Coalesced access to contiguous fields.
- Compact IDs and offsets.
- Predicate- and argument-aware indexes.
- Reuse of loaded facts and compiled rules.
- Avoiding duplicate copies of the knowledge base.
- Device-side allocation pools / reusable buffers.
- Explicit capacity and overflow handling.
- Incremental updates that do not require rebuilding all state.

Do not use a naive all-pairs comparison as the default inference strategy. Candidate generation should use indexes and compact joins wherever possible.

### Determinism and proof preservation

The GPU may evaluate derivations in a different order from the CPU. That must not change the result.

The executor must preserve:
- Set-like fact semantics.
- Correct variable binding and substitution composition.
- The open-world / explicit-evidence behavior already defined by the model.
- Ambiguity when multiple valid outcomes remain.
- The exact conditions under which a token can be emitted.
- Proof provenance sufficient to explain why an output was supported.
- Structured errors instead of silent truncation.

Parallel execution order must never become an accidental precedence rule.

## Proposed implementation stack

Start with the existing Python API and add a compiled execution core behind it.

For the first NVIDIA implementation:
- Use CUDA-compatible device buffers and explicit device-side ownership.
- Prototype regular, data-parallel primitives in Triton where that accelerates iteration.
- Use CUDA C++ for operations that need complex dynamic control, specialized indexing, memory management, or deeper integration with the runtime.
- Keep the IR and operation contract independent of Triton and CUDA.
- Avoid making a heavyweight tensor framework the semantic runtime. A library may be used for buffer management or experiments, but Logos owns the symbolic semantics and execution contract.

Do not choose a kernel language for the entire project based on one microbenchmark. Select per operation using correctness, throughput, launch overhead, memory behavior, portability, and maintainability.

The first hardware target is one NVIDIA GPU. Multi-GPU execution is a later phase, after single-GPU residency and scaling have been demonstrated.

## Migration roadmap

Phases are ordered gates. A phase is not complete because code exists; it is complete when its exit criteria are met.

### Phase 0 — Freeze and measure the CPU reference

Deliverables:
- A repeatable performance runner independent of the capability approval ledger.
- A versioned CPU baseline with raw measurements, environment metadata, workload IDs, and exact code revision.
- A fixed set of end-to-end workloads: short continuation, multi-turn dialogue, single tool use, and dependent multi-step tool use.
- Baseline test results and a documented semantic contract.

Exit criteria:
- Measurements can be repeated on the same machine with warmups and multiple samples.
- Reports include median, P95, min/max, CPU time, generated symbols/tokens, throughput, and Python peak traced memory.
- Capability correctness remains separately tested and approved.
- A baseline is stored as data, not only in a chat message or a transient CI log.

### Phase 1 — Define the canonical IR

Deliverables:
- Typed symbol, predicate, term, fact, rule, expression, frontier, substitution, proof, and token records.
- Stable symbol interning and versioning rules.
- Flat-buffer / offset-based storage formats for variable-length structures.
- A serialization format and validation rules.
- A written semantic contract for each execution operation.

Exit criteria:
- Every hot-path Python object can be represented without losing meaning or provenance.
- Round-trip serialization preserves exact symbolic state.
- IR schemas have explicit bounds, types, and invalid-state handling.
- No CUDA-specific assumptions leak into the canonical IR.

### Phase 2 — Build the CPU IR executor

Deliverables:
- CPU implementation of the operation interface over the canonical IR.
- Differential tests comparing the current Python reference with the new CPU executor.
- Trace/proof comparison tools.
- Benchmarks showing conversion and execution overhead separately.

Exit criteria:
- All existing capability cases retain identical approved behavior and required trace semantics.
- Randomized and adversarial tests cover unification, variable aliasing, repeated variables, empty/missing facts, conflicting evidence, recursion, and ambiguity.
- The IR executor is a trustworthy reference before GPU implementation begins.
- The old Python-object hot path can be retired only after parity is demonstrated.

### Phase 3 — GPU primitive kernels

Deliverables:
- Device-resident symbol/fact/rule buffers.
- GPU kernels for candidate lookup, term unification, substitution merge, indexed joins, and branch filtering/compaction.
- CPU/GPU differential tests for each primitive.
- Kernel microbenchmarks at increasing problem sizes.

Exit criteria:
- GPU results are identical to the CPU IR executor.
- Kernel timings exclude compilation/warmup and are also reported end-to-end.
- Host-to-device transfer is measured separately.
- At least one representative primitive demonstrates throughput that increases with batch size and is not dominated by launch or transfer overhead.
- Device memory growth is bounded and reported.

### Phase 4 — GPU-resident inference and frontier execution

Deliverables:
- Batched rule application and premise evaluation.
- Device-side frontier expansion, filtering, deduplication, and compaction.
- Proof/provenance storage that remains on device.
- Overflow and resumable-frontier behavior.
- Device-side next-symbol consensus.

Exit criteria:
- Representative inference tasks run without copying each branch or each intermediate result to the host.
- CPU/GPU differential tests preserve all derivations, ambiguity, and proof results.
- GPU-resident execution beats the CPU IR executor on sufficiently large workloads on the same machine.
- Small-workload crossover points are measured, and the scheduler can use the CPU where it is genuinely faster.

### Phase 5 — GPU-native sequence continuation and semantic execution

Deliverables:
- Compiled grammar and lexical structures in the IR.
- GPU-compatible expansion and semantic operations where their parallelism justifies it.
- Shared stream buffering with explicit host-visible boundaries.
- End-to-end continuation, dialogue, and multi-step reasoning on the GPU backend.

Exit criteria:
- The public model API and unified stream behavior remain unchanged.
- Complete proof/trace behavior is equivalent to the CPU reference.
- The device stays resident across multiple reasoning steps.
- End-to-end latency and throughput are measured, not inferred from kernel speed alone.

### Phase 6 — Agentic runtime and external actions

Deliverables:
- GPU-side goal progression and sequential tool-request generation.
- Host-side tool validation/execution.
- Structured tool results returned to device working memory.
- Recovery planning over actual error/result data, without fixed task-specific retry scripts.
- Concurrent independent agent sessions sharing batched GPU execution.

Exit criteria:
- Tool calls and results remain visible in the unified stream.
- A dependent action is generated only after its preceding result is available.
- Failure stops unsafe dependent actions and can inform a newly generated recovery plan.
- Host I/O does not force the entire reasoning state to round-trip through host memory.

### Phase 7 — Scaling and multi-GPU execution

Deliverables:
- Work partitioning for independent conversations and independent frontier regions.
- Device-to-device exchange of compact state and proof references.
- Scheduling that accounts for workload size, VRAM capacity, and transfer cost.
- Multi-GPU correctness and scaling benchmarks.

Exit criteria:
- Scaling efficiency is reported at multiple GPU counts and batch sizes.
- Communication, synchronization, and duplicated state are measured.
- Multi-GPU execution preserves deterministic semantics.
- A multi-GPU backend is retained only if it improves useful end-to-end throughput for realistic workloads.

## Performance measurement contract

Capability correctness and performance must remain separate.

### Existing end-to-end workloads

The baseline runner uses the same public conversation model and tools as the capability harness. It does not update or read the human-approved capability ledger.

For each workload, collect:
- Median and P95 wall-clock latency.
- Minimum and maximum wall-clock latency.
- Process CPU time.
- Generated model tokens/symbols and throughput.
- Number of trace events.
- Peak Python traced allocation (not total process RSS).
- Python version, OS, CPU model, commit SHA, backend, and accelerator metadata.

For the GPU backend, add:
- GPU model and compute capability.
- VRAM capacity and peak allocated/reserved memory.
- Kernel execution time.
- Host-to-device and device-to-host bytes/time.
- Synchronization time.
- GPU utilization and memory-bandwidth/compute utilization where available.
- End-to-end time including host scheduling and transfers.

Never report kernel-only speedup as end-to-end speedup.

### Primitive scaling workloads

Add dedicated synthetic workloads as each operation becomes available:
- Fact lookup and indexed join at increasing fact/rule counts.
- Unification with controlled term width and variable density.
- Rule application with controlled match cardinality.
- Frontier expansion at increasing active-branch counts and branching factors.
- Proof construction and compaction at increasing survivor ratios.
- Multiple independent conversations at increasing batch sizes.

Each report must show workload size, throughput, latency, memory, and correctness status. Include at least small, medium, and large sizes. Avoid timing only a tiny batch that cannot amortize GPU launch cost.

### Scaling definitions

For a fixed workload and fixed hardware, define throughput speedup as:

S = throughput(new backend) / throughput(reference backend)

For a batch-size or GPU-count increase, define scaling efficiency relative to the measured one-unit baseline:

E(n) = throughput(n) / (n × throughput(1))

Use this as a diagnostic, not as a promised target. Report latency separately: aggregate throughput can improve while single-request latency gets worse.

CPU/GPU comparisons must use the same machine, same input, same capability semantics, same warmup policy, and equivalent synchronization boundaries. CI CPU measurements are useful for regression tracking, but they must not be directly compared with measurements from a developer's different desktop.

## Current baseline status

The latest verified performance artifact available when this roadmap was prepared is from **2026-12-18**, workflow run **50243799328**, on benchmark code revision **2c570903fbef69612c54d6ac94d16c8f13acd0b2** in the unmerged performance-benchmark branch. It ran seven measured repetitions after two warmups on GitHub's Ubuntu 26.04 hosted runner with Python 3.12.16.

That historical CPU reference is preserved as [raw per-run JSON](benchmark/performance/baselines/cpu-historical-2026-12-18.json) and a [CSV summary](benchmark/performance/baselines/cpu-historical-2026-12-18.csv). It predates the subsequent workspace-inspection and multi-step agentic changes and must not be presented as the current-code baseline.

The current pre-GPU baseline was captured on **2026-12-26** in [workflow run 51966314778](https://github.com/Vraxo/Logos/actions/runs/51966314778). It uses three measured repetitions after one warmup for each workload. The benchmark revision is `45d87276bba2724310a2bf4d84455e180a508d2e`; the application implementation is based on PR #20 revision `9962ace8939b639e6fe765bdcb23f5da8e800e95`.

- [Current raw per-run JSON](benchmark/performance/baselines/cpu-pre-gpu-2026-12-26.json)
- [Current CSV summary](benchmark/performance/baselines/cpu-pre-gpu-2026-12-26.csv)

**Environment:** GitHub-hosted Azure Linux runner, Python 3.12.16, AMD EPYC 9V45 96-Core Processor, 4 logical CPUs allocated. Backend: `cpu-python`. No NVIDIA device was visible. These figures characterize this hosted CPU reference, not the user's desktop and not a GPU backend.

| Workload | Capability case | Median wall ms | P95 wall ms | Median CPU ms | Generated tokens | Tokens/s | Peak traced Python bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short continuation | ss-001 | 105.068 | 106.767 | 105.053 | 3 | 28.55 | 357,756 |
| Multi-turn dialogue | ss-025 | 37.945 | 38.991 | 37.939 | 9 | 237.19 | 310,646 |
| Tool file creation | ss-078 | 20.319 | 21.436 | 20.307 | 19 | 935.08 | 318,390 |

### Current pre-GPU baseline — 2026-12-26

| Workload | Capability case | Median wall ms | P95 wall ms | Median CPU ms | Generated tokens | Tokens/s | Peak traced Python bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short continuation | ss-001 | 5,377.604 | 5,580.426 | 5,376.785 | 3 | 0.56 | 1,147,246 |
| Multi-turn dialogue | ss-025 | 76.015 | 76.369 | 76.008 | 9 | 118.40 | 411,825 |
| Single-step file creation | ss-079 | 30.348 | 30.738 | 30.345 | 20 | 659.01 | 351,811 |
| Three-step agentic workflow | ss-081 | 44.055 | 45.323 | 44.034 | 40 | 907.97 | 354,227 |

Interpretation:
- CPU time is approximately equal to wall time in this hosted-runner snapshot, consistent with a mostly single-process CPU workload.
- Python traced memory is not process RSS and does not include native allocations or GPU memory.
- The three workloads have very different costs; do not combine them into one average.
- These historical and current snapshots are not a controlled CPU-vs-CPU regression comparison: the code revision and runner environment differ. The `ss-001` prefix is the same in both revisions, but its median changed from about 105 ms to about 5.38 s. Treat that as a substantial profiling signal, not proof of a 51× code regression; CPU allocation/model metadata was not captured in the older run.
- The old `ss-078` file-creation case is no longer equivalent to current `ss-079`; current `ss-079` is a fully parameterized file creation, while the old case was the underspecified `Create a file.` goal.
- The current snapshot is the pre-GPU baseline for the newer inspection/tool workflow. It includes the three-step agentic case `ss-081`, so future backends can be compared on the same application behavior.
- The hosted CI CPU numbers must not be compared directly with a GPU measurement from different hardware. Run both CPU and GPU backends on the same machine for speedup claims.

## Engineering rules

1. **No backend-specific semantics.** CUDA/Triton code implements the IR contract; it does not define the meaning of reasoning.
2. **No Python in the hot path.** Python may configure and schedule batches, but should not visit each candidate, branch, substitution, or proof node.
3. **No per-branch transfers.** Keep working state on the device and transfer only batched results or external-action requests.
4. **No silent truncation.** Buffer overflow, search limits, and capacity limits must be explicit, observable, and resumable where possible.
5. **No unproven parallel precedence.** Execution order must not affect truth, ambiguity, or token consensus.
6. **No GPU-only lock-in.** The CPU backend remains available and serves as a semantic oracle.
7. **No premature multi-GPU work.** Prove single-GPU residency and scaling first.
8. **No benchmark theater.** Include setup, transfer, synchronization, and end-to-end costs. Keep performance results separate from capability approvals.
9. **No weakening capability to improve throughput.** Every backend optimization must pass the same correctness suite and trace checks.

## References

- [NVIDIA CUDA C++ Best Practices Guide — host/device transfers and memory optimization](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- [NVIDIA CUDA C++ Best Practices Guide — coalesced global-memory access](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)
- [NVIDIA CUDA Programming Guide — asynchronous execution](https://docs.nvidia.com/cuda/archive/13.3.1/cuda-programming-guide/02-basics/asynchronous-execution.html)
- [NVIDIA Nsight Compute — Roofline analysis](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts)
- [Triton documentation](https://triton-lang.org/main/index.html)

# Logos performance benchmarks

## Purpose

This benchmark measures runtime cost independently from capability correctness. It does not read or modify the human-approved capability baseline. A faster incorrect response remains incorrect; a correct but slow response is a performance concern.

## Run locally

From the repository root:

~~~sh
python performance_benchmark.py
~~~

For a longer measurement:

~~~sh
python performance_benchmark.py --repeats 10 --warmups 3
~~~

The default runner performs five measured repetitions after one warmup. The GPU migration CI workflow uses seven measured repetitions after two warmups for the short continuation, dialogue, and single-step tool scenarios. The expensive three-step agentic scenario declares a smaller three-run, one-warmup sample so that its cost does not dominate the baseline job; its sample count is recorded in the raw results.

## Workloads

The performance scenario file references curated capability cases rather than duplicating their prompts:

| Scenario | Case | What it exercises |
|---|---|---|
| continuation-short | ss-001 | Short proof-directed continuation |
| dialogue-multi-turn | ss-025 | Multi-turn dialogue and reference resolution |
| tool-single-step | ss-079 | Single natural-language goal and tool planning |
| tool-three-step | ss-081 | Three dependent workspace actions grounded in actual results |

The benchmark is intentionally end-to-end. It includes model setup, reasoning, generated tool calls, workspace execution, and follow-up generation where applicable. Primitive microbenchmarks will be added as the canonical IR and GPU kernels are implemented.

## Metrics

- **Wall time:** end-to-end elapsed time.
- **P95 wall time:** nearest-rank 95th percentile of measured elapsed times.
- **CPU time:** process CPU time consumed by the run.
- **Generated tokens:** model-produced trace events; user-input and executor events are excluded.
- **Tokens/second:** generated model tokens divided by end-to-end wall time. This is supplementary; symbolic primitive throughput is more meaningful once the IR backend exists.
- **Peak traced memory:** peak Python allocation tracked by tracemalloc. It is not total process RSS.
- **Tracing overhead:** measured in a separate instrumented pass, not included in primary latency.
- **Trace events:** total events in the complete trace.

The report also records the source revision, Python version, operating system, CPU model/count, backend label, and any visible NVIDIA device metadata. The current reference run is CPU Python; the presence of a GPU in the host metadata does not mean this implementation uses it.

## Output

- benchmark/performance/results/report.csv — compact summary.
- benchmark/performance/results/latest.json — raw per-run measurements and environment metadata.

Generated results are not committed by default. CI uploads both files as an artifact. The frozen pre-GPU baseline is stored separately under benchmark/performance/baselines and must include the exact workflow run and source revision.

## Comparison rules

Compare CPU and GPU backends on the same physical machine whenever possible. Use identical prompts, workspaces, warmups, repetition counts, correctness checks, and synchronization boundaries. Report transfers, synchronization, and host scheduling as part of end-to-end latency; do not present kernel-only speedup as application speedup.

Capability tests and performance measurements are separate release gates. Performance improvements never justify weakening correctness, ambiguity preservation, proof provenance, or the shared tool stream.

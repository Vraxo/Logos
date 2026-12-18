# Logos performance benchmarks

## Purpose

Performance benchmarks measure the runtime cost of representative Logos workloads. They are deliberately independent from the capability evaluation ledger.

They do **not** decide whether an answer is correct, whether a tool call is appropriate, or whether behavior should be approved. A faster incorrect response is still incorrect; a correct but slow response is a performance concern.

## Run locally

From the repository root:

~~~sh
python performance_benchmark.py
~~~

Choose the number of measured repetitions and warmups:

~~~sh
python performance_benchmark.py --repeats 10 --warmups 2
~~~

The runner uses the same conversation model and workspace executor as the capability evaluation, but it does not read or modify `benchmark/baseline.json`, request human approval, or classify outputs as new/changed/approved/rejected.

## Workloads

`benchmark/performance/scenarios.json` defines runtime workloads by referencing representative prompts in `benchmark/cases.json`. This avoids duplicating prompt definitions while keeping the two benchmark purposes separate.

Each measured run starts with a fresh model and isolated temporary workspace. Warmup runs are discarded. The report uses repeated measurements rather than a single timing.

## Metrics

- **Wall time:** end-to-end elapsed time, including model setup and any tool execution.
- **P95 wall time:** nearest-rank 95th percentile of measured elapsed times.
- **CPU time:** process CPU time consumed by the run.
- **Generated tokens:** model-produced trace events; user input and executor events are excluded.
- **Tokens/second:** generated model tokens divided by end-to-end wall time.
- **Peak traced memory:** peak Python allocation tracked by `tracemalloc`; this is not total process RSS.
- **Tracing overhead:** the runner performs a second, instrumented pass and reports its wall-time difference from the uninstrumented timing pass.

Runtime and CPU timings are measured with `tracemalloc` disabled. Memory is measured in a separate, otherwise identical run so allocation tracing does not distort the primary latency figures.

Wall-clock and memory results depend on the machine and runtime environment. Compare runs on the same hardware/software environment where possible. CI performance runs are informational and do not gate capability correctness.

## Output

- `benchmark/performance/results/report.csv`: compact metrics table.
- `benchmark/performance/results/latest.json`: raw per-run measurements and environment metadata.

The results directory is generated output and should not be committed. A separate GitHub Actions workflow runs weekly and on demand, then uploads both files as an artifact.

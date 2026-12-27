# Performance baseline snapshots

Each frozen baseline is an immutable measurement record, not a rolling output file.

A baseline identifies:
- Measurement date and workflow run.
- Exact source commit.
- Host and backend metadata where available.
- Workload IDs, repetitions, warmups, and raw per-run results.
- The paired CSV summary.

## Current pre-GPU snapshot — December 26, 2026

The current CPU-Python reference for the workspace-inspection / agentic application is frozen here:

- [Raw JSON with all per-run samples](cpu-pre-gpu-2026-12-26.json)
- [CSV summary](cpu-pre-gpu-2026-12-26.csv)

Workflow run: [51966314778](https://github.com/Vraxo/Logos/actions/runs/51966314778)

Benchmark code revision: `45d87276bba2724310a2bf4d84455e180a508d2e`.

Application implementation base: `9962ace8939b639e6fe765bdcb23f5da8e800e95` (PR #20).

Environment: Python 3.12.16; Linux Azure hosted runner; AMD EPYC 9V45 96-Core Processor; 4 logical CPUs allocated; `cpu-python` backend; no NVIDIA device visible.

Workloads: `ss-001`, `ss-025`, `ss-079`, and `ss-081). Three measured repetitions after one warmup for each scenario.

This is the immutable **pre-GPU baseline** for future comparisons. It is a hosted-runner reference, not a measurement of the developer desktop. A fair CPU-vs-GPU speedup comparison must run both backends on the same host.

## Historical snapshot — December 18, 2026

The earlier performance experiment is preserved separately:

- [Raw JSON](cpu-historical-2026-12-18.json)
- [CSV summary](cpu-historical-2026-12-18.csv)

Workflow run: [50243799328](https://github.com/Vraxo/Logos/actions/runs/50243799328)

Benchmark code revision: `2c570903fbef69612c54d6ac94d16c8f13acd0b2`.

This snapshot predates workspace inspection and the current multi-step agentic workloads. Its `ss-078` prompt differs from the later case definition; case IDs must always be interpreted against the recorded source revision.

## Rules

- Never overwrite a frozen baseline.
- Create a new dated snapshot when source code, workload definitions, or measurement methodology changes materially.
- Compare CPU and GPU backends on the same host for speedup claims. Hosted CI snapshots are reproducible regression references, not same-machine CPU/GPU comparisons.

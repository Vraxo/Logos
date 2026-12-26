# Performance baseline snapshots

Each frozen baseline is an immutable measurement record, not a rolling output file.

A baseline identifies:
- Measurement date and workflow run.
- Exact source commit.
- Host and backend metadata where available.
- Workload IDs, repetitions, warmups, and raw per-run results.
- The paired CSV summary.

## Historical snapshot — December 18, 2026

The original performance workflow artifact has been preserved in the repository:

- [Raw JSON](cpu-historical-2026-12-18.json)
- [CSV summary](cpu-historical-2026-12-18.csv)

Workflow run: [50243799328](https://github.com/Vraxo/Logos/actions/runs/50243799328)

Benchmark code revision: `2c570903fbef69612c54d6ac94d16c8f13acd0b2`.

This snapshot is historical only. It predates the workspace inspection and current multi-step agentic workloads. In particular, its `ss-078` prompt differs from the later case definition, so case IDs must always be interpreted against the recorded source revision.

## Current pre-GPU snapshot

The current-code baseline is being measured by [workflow run 51966314778](https://github.com/Vraxo/Logos/actions/runs/51966314778). The benchmark revision is `45d87276bba2724310a2bf4d84455e180a508d2e`; the application implementation is based on PR #20 revision `9962ace8939b639e6fe765bdcb23f5da8e800e95`.

The initial run uses three measured repetitions after one warmup, across continuation, dialogue, single-step file creation (`ss-079`), and the three-step agentic workflow (`ss-081`). The current-code raw JSON and CSV will be frozen here only after the workflow has successfully uploaded its artifact. Do not copy the historical numbers into this snapshot.

## Rules

- Never overwrite a frozen baseline.
- Create a new dated snapshot when source code, workload definitions, or measurement methodology changes materially.
- Compare CPU and GPU backends on the same host for speedup claims. Hosted CI snapshots are reproducible regression references, not same-machine CPU/GPU comparisons.

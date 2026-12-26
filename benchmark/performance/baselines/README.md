# Performance baseline snapshots

Each frozen baseline is an immutable measurement record, not a rolling output file.

A baseline must identify:
- Measurement date and workflow run.
- Exact source commit.
- CPU/GPU model and memory metadata where available.
- Backend used by the measured implementation.
- Workload IDs, repetitions, warmups, and raw per-run results.
- The paired CSV report for quick comparison.

The pre-GPU snapshot for the current workspace-inspection / agentic code is named:

- cpu-pre-gpu-2026-12-26.json
- cpu-pre-gpu-2026-12-26.csv

Do not overwrite a frozen baseline. Add a new dated snapshot when the source code, workload definitions, or benchmark method changes materially. Compare CPU and GPU backends on the same host when measuring backend speedup; hosted CI snapshots are regression references, not substitutes for same-machine comparisons.

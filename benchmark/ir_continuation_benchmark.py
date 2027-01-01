"""Overhead benchmark: Python ``SymbolicContinuation`` vs IR ``IRSymbolicContinuation``.

Phase 2 requires conversion and execution overhead to be reported separately.
Each workload is run through both backends, and every reported timing is
preceded by an exact parity check: decisions, tokens, proofs, and end-to-end
responses must match, or the run stops before timing. The machine is the only
thing these numbers describe. They are not a GPU result and not an approval.

Reported per backend and workload (median, p95, min, max, and raw samples):

* ``construct_s``: building the kernel (rule encoding and term arena for IR).
* ``inspect_s``: total time in ``inspect_next()`` over a full run.
* ``advance_s``: total time in ``advance()`` over a full run. This includes the
  inspection that ``advance`` performs internally, so it is not commit-only.
* ``kernel_full_s``: construction plus the advance loop, i.e. one complete
  continuation from a fresh kernel.
* ``e2e_s``: prefix workloads only. ``SymbolicConversationModel.continue_prefix``
  end to end, including the shared stream and response formatting.
* ``conversion_s``: IR only. Time to build the IR program and executor from the
  engine's facts and rules, measured as a standalone cost.
* ``conversion_in_run_s``: IR only. Conversion time spent inside one full run,
  summed over every premise-program rebuild. It is part of ``inspect_s`` and
  ``advance_s``, so subtracting it gives the execution cost.
* Counters: premise executor builds, provider calls, provider rules encoded.

Workloads:

* ``prefix:<case id>``: real capability prefix cases through the conversation
  model. Their rule provider is the production one.
* ``chain-<N>``: synthetic chain of N steps. Each step needs one premise query
  over N facts, so this measures how cost grows with knowledge size.
* ``chain-<N>-provider``: the same chain, with the rules supplied through
  ``rule_provider`` instead of the kernel's static rule list. The difference
  isolates the dynamic provider overhead.

Usage (from the repository root):

    python benchmark/ir_continuation_benchmark.py
    python benchmark/ir_continuation_benchmark.py --repeat 3 --warmup 1 --output benchmark/ir_continuation_benchmark_results.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from performance_benchmark import _environment, _git_revision, percentile  # noqa: E402
from symbolic_sequence import (  # noqa: E402
    Expression,
    InferenceEngine,
    SequenceRewriteRule,
    SymbolicConversationModel,
    Terminal,
    Token,
    Variable,
)
from symbolic_sequence.continuation_backend import BACKENDS, create_continuation  # noqa: E402
from symbolic_sequence.inference import Atom  # noqa: E402
from symbolic_sequence.ir_continuation import knowledge_to_ir  # noqa: E402
from symbolic_sequence.ir_executor import IRExecutor  # noqa: E402
from symbolic_sequence.stream import TokenStream  # noqa: E402
from symbolic_sequence.tokens import tokenize_text  # noqa: E402

CAPABILITY_CASES = ROOT / "benchmark" / "cases.json"
PREFIX_CASE_IDS = ("ss-001", "ss-005")  # Fast prefix cases; ss-004 and ss-007 take minutes.
CHAIN_SIZES = (16, 64, 256)
perf = time.perf_counter


# ----- transcripts ---------------------------------------------------------------

def _record(decision) -> tuple:
    token = decision.token.value if decision.token is not None else None
    return (decision.status, token, decision.alternatives, decision.derivations, decision.proofs)


# ----- workload builders -----------------------------------------------------------

def chain_workload(length: int):
    """Engine facts, goal, and the two rules of the synthetic chain."""
    engine = InferenceEngine()
    for index in range(length):
        engine.add_fact(f"next(w{index}, w{index + 1})")
    engine.add_fact(f"last(w{length})")
    rules = (
        SequenceRewriteRule(
            "chain-step",
            Expression("Chain", (Variable("x"),)),
            (Terminal(Variable("x")), Expression("Chain", (Variable("y"),))),
            (Atom("next", ("?x", "?y")),),
        ),
        SequenceRewriteRule(
            "chain-end",
            Expression("Chain", (Variable("x"),)),
            (Terminal(Variable("x")),),
            (Atom("last", ("?x",)),),
        ),
    )
    return engine, Expression("Chain", ("w0",)), rules


def _chain_provider(rules):
    def provider(expression):
        return rules if expression.name == "Chain" else ()
    return provider


def chain_kernel(backend: str, length: int, *, provider: bool):
    engine, goal, rules = chain_workload(length)
    if provider:
        return create_continuation(
            backend, goal, (), knowledge=engine, stream=TokenStream(),
            rule_provider=_chain_provider(rules),
        )
    return create_continuation(backend, goal, rules, knowledge=engine, stream=TokenStream())


def prefix_model(backend: str, prefix: str) -> SymbolicConversationModel:
    """Model with the prefix already on the stream, exactly as ``continue_prefix`` prepares it."""
    model = SymbolicConversationModel(continuation_backend=backend)
    model.append_user_turn(f":continue {prefix}")
    model.stream.append(Token("<assistant>"))
    model.stream.append_many(tokenize_text(prefix))
    return model


def capability_prefix(case_id: str) -> str:
    for case in json.loads(CAPABILITY_CASES.read_text(encoding="utf-8"))["cases"]:
        if case["id"] == case_id:
            return case["prefix"]
    raise KeyError(case_id)


# ----- measured runs ---------------------------------------------------------------

def instrumented_run(kernel, make_kernel, limit: int) -> dict:
    """Drive a kernel to completion, timing inspect and advance calls separately."""
    decisions, inspect_times, advance_times = [], [], []
    while True:
        start = perf(); inspected = kernel.inspect_next(); inspect_times.append(perf() - start)
        start = perf(); advanced = kernel.advance(); advance_times.append(perf() - start)
        decisions.extend((inspected, advanced))
        if advanced.status != "ready":
            break
        if len(advance_times) > limit:
            raise RuntimeError("Continuation exceeded the step limit.")
    diagnostics = dict(kernel.diagnostics) if hasattr(kernel, "diagnostics") else None
    return {
        "records": [_record(decision) for decision in decisions],
        "tokens": tuple(token.value for token in kernel.generated),
        "steps": len(advance_times),
        "inspect_s": sum(inspect_times),
        "advance_s": sum(advance_times),
        "conversion_in_run_s": diagnostics["conversion_seconds"] if diagnostics else None,
        "diagnostics": diagnostics,
    }


def timed_construction(make_kernel):
    """Build one kernel and return it with the construction time."""
    start = perf()
    kernel = make_kernel()
    return kernel, perf() - start


def conversion_seconds(knowledge) -> float:
    """Time the same knowledge-to-IR conversion the continuation kernel performs."""
    start = perf()
    IRExecutor(knowledge_to_ir(knowledge)[0])
    return perf() - start


# ----- per-workload measurement -------------------------------------------------------

def measure_chain(backend: str, length: int, *, provider: bool, warmup: int, repeat: int) -> dict:
    make = lambda: chain_kernel(backend, length, provider=provider)  # noqa: E731
    engine, _, _ = chain_workload(length)
    limit = length + 4

    # The parity probe always runs, even with no warmup, because the gate needs its transcript.
    transcript = instrumented_run(make(), make, limit)
    for _ in range(warmup):
        instrumented_run(make(), make, limit)
    samples = {"construct_s": [], "inspect_s": [], "advance_s": [], "kernel_full_s": []}
    if backend == "ir":
        samples["conversion_s"] = []
        samples["conversion_in_run_s"] = []
    for _ in range(repeat):
        kernel, construct = timed_construction(make)
        run = instrumented_run(kernel, make, limit)
        samples["construct_s"].append(construct)
        samples["inspect_s"].append(run["inspect_s"])
        samples["advance_s"].append(run["advance_s"])
        samples["kernel_full_s"].append(construct + run["advance_s"])
        if backend == "ir":
            samples["conversion_in_run_s"].append(run["conversion_in_run_s"])
            samples["conversion_s"].append(conversion_seconds(engine))
    return {"transcript": transcript, "samples": samples}


def measure_prefix(backend: str, prefix: str, *, warmup: int, repeat: int) -> dict:
    def kernel_once():
        model = prefix_model(backend, prefix)
        make = lambda: model.language.continuation_for_prefix(model.stream)  # noqa: E731
        return model, make

    def e2e_once():
        model = SymbolicConversationModel(continuation_backend=backend)
        start = perf()
        result = model.continue_prefix(prefix)
        elapsed = perf() - start
        return elapsed, (result.text, tuple(token.value for token in model.stream))

    # Parity probe: the kernel transcript and the end-to-end response. Always runs.
    model, make = kernel_once()
    transcript = instrumented_run(make(), make, 400)
    _, responses = e2e_once()
    transcript["responses"] = responses
    for _ in range(warmup):
        model, make = kernel_once()
        instrumented_run(make(), make, 400)
        e2e_once()

    samples = {"construct_s": [], "inspect_s": [], "advance_s": [], "kernel_full_s": [], "e2e_s": []}
    if backend == "ir":
        samples["conversion_s"] = []
        samples["conversion_in_run_s"] = []
    for _ in range(repeat):
        model, make = kernel_once()
        kernel, construct = timed_construction(make)
        run = instrumented_run(kernel, make, 400)
        samples["construct_s"].append(construct)
        samples["inspect_s"].append(run["inspect_s"])
        samples["advance_s"].append(run["advance_s"])
        samples["kernel_full_s"].append(construct + run["advance_s"])
        elapsed, _ = e2e_once()
        samples["e2e_s"].append(elapsed)
        if backend == "ir":
            samples["conversion_in_run_s"].append(run["conversion_in_run_s"])
            samples["conversion_s"].append(conversion_seconds(model.knowledge))
    return {"transcript": transcript, "samples": samples}


def summarize(samples: dict) -> dict:
    summary = {}
    for name, values in samples.items():
        summary[name] = {
            "median": statistics.median(values),
            "p95": percentile(values, 95),
            "min": min(values),
            "max": max(values),
            "raw": values,
        }
    return summary


def parity_check(name: str, python_run: dict, ir_run: dict) -> None:
    if python_run["records"] != ir_run["records"] or python_run["tokens"] != ir_run["tokens"]:
        raise SystemExit(f"Parity failure in {name}: IR transcript differs from the Python reference.")
    if python_run.get("responses") != ir_run.get("responses"):
        raise SystemExit(f"Parity failure in {name}: IR end-to-end response differs from the Python reference.")


def run_benchmark(warmup: int, repeat: int, log=print) -> dict:
    workloads = []
    for case_id in PREFIX_CASE_IDS:
        prefix = capability_prefix(case_id)
        per_backend = {}
        for backend in BACKENDS:
            log(f"prefix {case_id} [{backend}] ...")
            per_backend[backend] = measure_prefix(backend, prefix, warmup=warmup, repeat=repeat)
        parity_check(f"prefix:{case_id}", per_backend["python"]["transcript"], per_backend["ir"]["transcript"])
        workloads.append(_workload_entry(f"prefix:{case_id}", "prefix", None, per_backend))

    for length in CHAIN_SIZES:
        for provider in (False, True):
            label = f"chain-{length}" + ("-provider" if provider else "")
            per_backend = {}
            for backend in BACKENDS:
                log(f"{label} [{backend}] ...")
                per_backend[backend] = measure_chain(backend, length, provider=provider, warmup=warmup, repeat=repeat)
            parity_check(label, per_backend["python"]["transcript"], per_backend["ir"]["transcript"])
            workloads.append(_workload_entry(label, "chain", length, per_backend, provider=provider))

    return {
        "environment": _environment(),
        "git_revision": _git_revision(),
        "protocol": {"warmup": warmup, "repeat": repeat, "timer": "time.perf_counter"},
        "parity": {"checked": [w["name"] for w in workloads], "all_identical": True},
        "workloads": workloads,
    }


def _workload_entry(name, kind, size, per_backend, provider=False) -> dict:
    entry = {"name": name, "kind": kind, "size": size, "provider": provider}
    python_transcript = per_backend["python"]["transcript"]
    entry["steps"] = python_transcript["steps"]
    entry["tokens"] = len(python_transcript["tokens"])
    entry["backends"] = {}
    for backend, data in per_backend.items():
        transcript = data["transcript"]
        entry["backends"][backend] = {
            "summary": summarize(data["samples"]),
            "diagnostics": transcript.get("diagnostics"),
        }
    return entry


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    if args.repeat < 1 or args.warmup < 0:
        parser.error("--repeat must be at least 1 and --warmup must be non-negative.")

    report = run_benchmark(args.warmup, args.repeat, log=lambda text: print(text, file=sys.stderr))
    print(json.dumps({"parity": report["parity"], "workloads": [w["name"] for w in report["workloads"]]}, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Shared bounded execution cycle for model-generated tool calls."""

from __future__ import annotations

from collections.abc import Callable


def finish_tool_sequence(
    model,
    result,
    *,
    after_dispatch: Callable[[int], None] | None = None,
    after_generation: Callable[[int, object], None] | None = None,
    maximum_tool_calls: int = 16,
):
    """Execute complete generated calls and resume the same model until it finishes."""
    if isinstance(maximum_tool_calls, bool) or not isinstance(maximum_tool_calls, int) or maximum_tool_calls < 1:
        raise ValueError("Maximum tool calls must be a positive integer.")

    executed = 0
    while result.response_type == "tool_call" and result.status == "complete":
        generated_count = len(result.generated_tokens)
        generated_values = model.stream.values()[-generated_count:] if generated_count else ()
        if "<tool_call>" not in generated_values:
            break
        if executed >= maximum_tool_calls:
            raise RuntimeError("The tool sequence exceeded its execution limit.")

        execution_start = len(model.stream)
        tool_results = model.dispatch_tools()
        if not tool_results:
            raise RuntimeError("The generated tool call produced no execution result.")
        executed += len(tool_results)
        if after_dispatch is not None:
            after_dispatch(execution_start)

        generation_start = len(model.stream)
        next_result = model.continue_tool_sequence()
        if next_result is None:
            next_result = model.respond_to_tool_results()
        if after_generation is not None:
            after_generation(generation_start, next_result)
        result = next_result

    return result

"""Summaries contain provider counters only, never prompts or model reasoning."""


def model_summary(llm):
    calls = getattr(llm, "calls", None)
    if calls is None or not getattr(llm, "telemetry_available", True):
        return {"available": False, "calls": []}
    calls = [dict(call) for call in calls]
    return {
        "available": True,
        "calls": calls,
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "model_ms": round(sum(c["elapsed_ms"] for c in calls), 2),
        "load_ms": round(sum(c["load_ms"] for c in calls), 2),
        "definition": "Ollama-reported evaluated tokens and client wall times, not a billing estimate",
    }

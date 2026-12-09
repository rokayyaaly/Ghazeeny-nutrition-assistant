"""Hand-rolled tool registry (No LangChain/LlamaIndex). 

Validates parameters and tracks per-run limits. 
`RetrieverAgent` registers `search_knowledge_base` here for the Supervisor.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

class ToolError(ValueError):
    pass

@dataclass
class ToolSpec:
    name: str
    description: str
    schema: dict[str, Any] = field(default_factory=dict)
    fn: Callable[..., Any] = None
    max_calls: int | None = None

@dataclass
class ToolResult:
    ok: bool
    tool: str = ""
    value: Any = None
    error: str | None = None
    duration_ms: float = 0.0

class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._call_counts: dict[str, int] = {}

    def register(self, spec: ToolSpec) -> None:
        if not spec.name or spec.fn is None:
            raise ValueError("Tool must have a name and a callable.")
        self._tools[spec.name] = spec
        self._call_counts.setdefault(spec.name, 0)

    def reset_counters(self) -> None:
        for name in self._call_counts:
            self._call_counts[name] = 0

    def call(self, name: str, **params: Any) -> ToolResult:
        start = time.perf_counter()
        spec = self._tools.get(name)
        if not spec:
            return ToolResult(ok=False, tool=name, error=f"Unknown tool {name!r}")

        count = self._call_counts.get(name, 0)
        if spec.max_calls is not None and count >= spec.max_calls:
            return ToolResult(ok=False, tool=name, error=f"Tool {name!r} reached limit")

        # Simple schema validation
        required = spec.schema.get("required", [])
        for req in required:
            if req not in params:
                return ToolResult(ok=False, tool=name, error=f"Missing parameter {req!r}")

        try:
            value = spec.fn(**params)
        except Exception as e:
            return ToolResult(ok=False, tool=name, error=f"{type(e).__name__}: {e}")

        self._call_counts[name] = count + 1
        return ToolResult(ok=True, tool=name, value=value,
                          duration_ms=(time.perf_counter() - start) * 1000.0)
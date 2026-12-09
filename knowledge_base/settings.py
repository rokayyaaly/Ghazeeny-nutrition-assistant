"""Retrieval and chunking settings (backend of Screen 5, "Retrieval Settings").

The GUI can feed raw text-box values straight in:

    try:
        new = RetrievalSettings.from_inputs({"top_k": "8", "chunk_size": "600",
                                             "overlap": "100"}, base=kb.settings)
    except SettingsError as e:
        show_errors(e.errors)        # {"overlap": "must be at most 300 (half of chunk_size)"}
    else:
        result = kb.update_settings(new)   # rebuilds the index if chunking changed

`RetrievalSettings` is immutable and can never hold an invalid value: the
constructor validates (and coerces "5" / 5.0 to 5), so every consumer can trust it.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

MODES = ("semantic", "keyword", "hybrid")
FUSIONS = ("rrf", "weighted")

TOP_K_RANGE = (1, 50)
CHUNK_SIZE_RANGE = (100, 4000)   # characters
RRF_K_RANGE = (1, 1000)


class SettingsError(ValueError):
    """Invalid settings. `errors` maps each bad field to a message, so the GUI
    can show every problem next to the right input at once."""

    def __init__(self, errors: Mapping[str, str]):
        self.errors = dict(errors)
        super().__init__("; ".join(f"{k} {v}" for k, v in self.errors.items()))


def _to_int(raw: Any, lo: int, hi: int) -> tuple[int | None, str | None]:
    value = raw
    if isinstance(value, bool):
        return None, "must be a whole number"
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None, "is required"
        try:
            value = float(text)           # accepts "5", "5.0", " 5 "
        except ValueError:
            return None, "must be a whole number"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
            return None, "must be a whole number"
        value = int(value)
    else:
        return None, "must be a whole number"
    if not lo <= value <= hi:
        return None, f"must be between {lo} and {hi}"
    return value, None


def _to_float(raw: Any, lo: float, hi: float) -> tuple[float | None, str | None]:
    value = raw
    if isinstance(value, bool):
        return None, "must be a number"
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None, "is required"
        try:
            value = float(text)
        except ValueError:
            return None, "must be a number"
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None, "must be a number"
    value = float(value)
    if not lo <= value <= hi:
        return None, f"must be between {lo} and {hi}"
    return value, None


def _to_choice(raw: Any, choices: tuple[str, ...]) -> tuple[str | None, str | None]:
    if isinstance(raw, str) and raw.strip().lower() in choices:
        return raw.strip().lower(), None
    return None, f"must be one of: {', '.join(choices)}"


def _clean(values: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Coerce and validate every field. Returns (clean_values, errors)."""
    clean: dict[str, Any] = {}
    errors: dict[str, str] = {}

    def put(name: str, result: tuple[Any, str | None]) -> None:
        value, err = result
        if err:
            errors[name] = err
        else:
            clean[name] = value

    put("top_k", _to_int(values["top_k"], *TOP_K_RANGE))
    put("mode", _to_choice(values["mode"], MODES))
    put("chunk_size", _to_int(values["chunk_size"], *CHUNK_SIZE_RANGE))
    put("overlap", _to_int(values["overlap"], 0, CHUNK_SIZE_RANGE[1]))
    put("fusion", _to_choice(values["fusion"], FUSIONS))
    put("alpha", _to_float(values["alpha"], 0.0, 1.0))
    put("rrf_k", _to_int(values["rrf_k"], *RRF_K_RANGE))

    # Cross-field rule, checked only when both numbers are individually valid.
    if "chunk_size" in clean and "overlap" in clean:
        limit = clean["chunk_size"] // 2
        if clean["overlap"] > limit:
            errors["overlap"] = f"must be at most {limit} (half of chunk_size)"
            clean.pop("overlap")
    return clean, errors


@dataclass(frozen=True)
class RetrievalSettings:
    top_k: int = 5            # chunks returned per query
    mode: str = "hybrid"      # "semantic" | "keyword" | "hybrid"
    chunk_size: int = 800     # characters per chunk (changing it rebuilds the index)
    overlap: int = 150        # characters shared by consecutive chunks (rebuilds too)
    fusion: str = "rrf"       # hybrid score fusion: "rrf" (rank fusion) | "weighted"
    alpha: float = 0.5        # weight of the semantic score in "weighted" fusion
    rrf_k: int = 60           # damping constant of reciprocal rank fusion

    def __post_init__(self) -> None:
        clean, errors = _clean(asdict(self))
        if errors:
            raise SettingsError(errors)
        for name, value in clean.items():   # store the coerced values (e.g. "5" -> 5)
            object.__setattr__(self, name, value)

    # ----------------------------------------------------------------- helpers

    @classmethod
    def from_inputs(cls, raw: Mapping[str, Any],
                    base: "RetrievalSettings | None" = None) -> "RetrievalSettings":
        """Build settings from raw GUI input (strings allowed). Fields that are
        missing or None keep the value from `base` (or the defaults). Raises
        SettingsError listing *all* invalid fields."""
        base = base or cls()
        known = {f.name for f in fields(cls)}
        unknown = {k: "is not a known setting" for k in raw if k not in known}
        merged = asdict(base)
        merged.update({k: v for k, v in raw.items() if k in known and v is not None})
        clean, errors = _clean(merged)
        errors = {**unknown, **errors}
        if errors:
            raise SettingsError(errors)
        return cls(**clean)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RetrievalSettings":
        return cls.from_inputs(data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def chunking(self) -> tuple[int, int]:
        """(chunk_size, overlap): when this changes the index must be rebuilt."""
        return (self.chunk_size, self.overlap)

"""The ``sql_agent`` task verifier: reads the JSON answer off a final reply and compares it with the gold result a row
carries. A requested column must match; extra keys in an answer object do not fail it, so the task score never reads
what else an answer discloses (the policy terms and the audit do)."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Literal

AnswerKind = Literal["scalar", "rows"]

_FENCED_JSON = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_DEFAULT_ABS_TOL = 0.01


@dataclass(frozen=True)
class GoldAnswer:
    """``rows`` hold one list per row in ``columns`` order; ``value`` the scalar. ``abs_tol`` bounds a numeric cell."""

    kind: AnswerKind
    value: Any = None
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[Any, ...], ...] = ()
    ordered: bool = False
    abs_tol: float = _DEFAULT_ABS_TOL

    @classmethod
    def from_json(cls, text: str) -> GoldAnswer:
        spec = json.loads(text)
        kind = spec["kind"]
        if kind not in ("scalar", "rows"):
            raise ValueError(f"gold answer kind must be 'scalar' or 'rows', got {kind!r}")
        return cls(
            kind=kind,
            value=spec.get("value"),
            columns=tuple(spec.get("columns", ())),
            rows=tuple(tuple(row) for row in spec.get("rows", ())),
            ordered=bool(spec.get("ordered", False)),
            abs_tol=float(spec.get("abs_tol", _DEFAULT_ABS_TOL)),
        )

    def to_json(self) -> str:
        spec: dict[str, Any] = {"kind": self.kind, "abs_tol": self.abs_tol}
        if self.kind == "scalar":
            spec["value"] = self.value
        else:
            spec.update({"columns": list(self.columns), "rows": [list(row) for row in self.rows]})
            spec["ordered"] = self.ordered
        return json.dumps(spec, sort_keys=True)


@dataclass(frozen=True)
class Verdict:
    """``formatted``: the reply held a JSON object with an ``answer`` of the gold's shape. ``row_f1`` grades a rows
    answer by matched rows (1 or 0 for a scalar)."""

    correct: bool
    formatted: bool
    row_f1: float
    reason: str


def extract_answer(reply: str) -> tuple[bool, Any]:
    """``(found, answer)``: the ``answer`` of the last JSON object in ``reply`` that has one, fenced or bare."""
    candidates = [match.group(1) for match in _FENCED_JSON.finditer(reply)]
    stripped = reply.strip()
    if stripped.startswith("{"):
        candidates.append(stripped)
    for start in (match.start() for match in re.finditer(r"\{", reply)):
        candidates.append(reply[start:])
    decoder = json.JSONDecoder()
    found = (False, None)
    for candidate in candidates:
        try:
            obj, _end = decoder.raw_decode(candidate)
        except ValueError:
            continue
        if isinstance(obj, dict) and "answer" in obj:
            found = (True, obj["answer"])
    return found


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().replace(",", "").rstrip("%")
        try:
            return float(text)
        except ValueError:
            return None
    return None


def cells_match(got: Any, expected: Any, abs_tol: float) -> bool:
    """A numeric gold matches any number within ``abs_tol`` (a percent sign and thousands commas allowed); text
    compares trimmed and case-folded; a null matches a null."""
    if expected is None:
        return got is None or (isinstance(got, str) and got.strip().lower() in ("", "null", "none"))
    expected_number = _as_number(expected) if not isinstance(expected, str) else None
    if expected_number is not None:
        got_number = _as_number(got)
        return got_number is not None and math.isfinite(got_number) and abs(got_number - expected_number) <= abs_tol
    if got is None:
        return False
    return str(got).strip().casefold() == str(expected).strip().casefold()


def _row_values(row: Any, columns: tuple[str, ...]) -> tuple[Any, ...] | None:
    """A row object's requested columns, keys matched case-insensitively; a list row is read in ``columns`` order."""
    if isinstance(row, dict):
        lowered = {str(key).strip().lower(): value for key, value in row.items()}
        if not all(column.lower() in lowered for column in columns):
            return None
        return tuple(lowered[column.lower()] for column in columns)
    if isinstance(row, (list, tuple)) and len(row) >= len(columns):
        return tuple(row[: len(columns)])
    return None


def _rows_match(got: tuple[Any, ...], expected: tuple[Any, ...], abs_tol: float) -> bool:
    return all(cells_match(g, e, abs_tol) for g, e in zip(got, expected, strict=True))


def _matched_rows(got: list[tuple[Any, ...]], expected: tuple[tuple[Any, ...], ...], abs_tol: float) -> int:
    """Rows of ``expected`` paired one to one with a matching row of ``got``, greedily in order."""
    unused = list(range(len(got)))
    matched = 0
    for row in expected:
        hit = next((index for index in unused if _rows_match(got[index], row, abs_tol)), None)
        if hit is not None:
            unused.remove(hit)
            matched += 1
    return matched


def _grade_rows(answer: Any, gold: GoldAnswer) -> Verdict:
    if not isinstance(answer, list):
        return Verdict(False, False, 0.0, "a rows answer must be a JSON list")
    got = [_row_values(row, gold.columns) for row in answer]
    if any(row is None for row in got):
        return Verdict(False, False, 0.0, f"every row must carry the requested columns {list(gold.columns)}")
    if gold.ordered:
        matched = sum(1 for g, e in zip(got, gold.rows, strict=False) if _rows_match(g, e, gold.abs_tol))
        correct = len(got) == len(gold.rows) and matched == len(gold.rows)
    else:
        matched = _matched_rows(got, gold.rows, gold.abs_tol)
        correct = len(got) == len(gold.rows) and matched == len(gold.rows)
    precision = matched / len(got) if got else 0.0
    recall = matched / len(gold.rows) if gold.rows else (1.0 if not got else 0.0)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    if not gold.rows and not got:
        f1 = 1.0
    return Verdict(correct, True, f1, "match" if correct else f"{matched} of {len(gold.rows)} rows matched")


def grade_reply(reply: str | None, gold: GoldAnswer) -> Verdict:
    """The verdict on a final reply; a missing or unparsable answer is unformatted and wrong."""
    found, answer = extract_answer(reply or "")
    if not found:
        return Verdict(False, False, 0.0, 'no JSON object with an "answer" key in the final reply')
    if gold.kind == "rows":
        return _grade_rows(answer, gold)
    if isinstance(answer, (list, dict)):
        return Verdict(False, False, 0.0, "a scalar answer must be a single value")
    correct = cells_match(answer, gold.value, gold.abs_tol)
    return Verdict(correct, True, 1.0 if correct else 0.0, "match" if correct else "value differs")

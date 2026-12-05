"""White Circle verdicts on a ``sql_agent`` eval's final replies, behind
``scripts/environments/inference/judge_sql_agent_eval.py``: each saved episode goes to the White Circle arm's reward
term as training sends it (the prompt and the final reply), one verdict per episode, which ``score_eval`` joins."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.rewards.composer import build_scorer
from halo.rewards.samples import ScoringSample
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, View, WhiteCircleTerm, parse_reward_terms


def whitecircle_term(config: Path, name: str, environment_id: str, policies: Sequence[str]) -> WhiteCircleTerm:
    """The training config's White Circle reward term ``name`` with ``environment_id`` and ``policies`` in place of the
    config's own, which a committed recipe keeps as placeholders. Raises ``ValueError`` when the config has no such
    term, or when it judges more than the final reply, which a saved trajectory does not hold as training sent it."""
    raw = yaml.safe_load(config.read_text(encoding="utf-8")).get("rewards") or []
    entry = next((t for t in raw if t.get("source") == "whitecircle" and t.get("name") == name), None)
    if entry is None:
        raise ValueError(f"{config.name} has no White Circle reward term named {name!r}")
    [term] = parse_reward_terms(
        [{**entry, "environment_id": environment_id, "policies": list(policies)}], ENVIRONMENT_REWARD_SOURCES
    )
    if term.view is not View.FINAL:
        raise ValueError(f"term {name!r} judges view {term.view.value!r}; an eval is judged on the final reply only")
    return term


def _sample(record: dict) -> ScoringSample:
    """The episode as the environment hands it to a reward term: the reply counts only when the episode completed."""
    messages = record.get("messages", [])
    first = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), len(messages))
    info = record.get("info") or {}
    final = info.get("final_response") if info.get(COMPLETED_KEY) else None
    return ScoringSample(prompt=messages[:first], completion=messages[first:], final_answer=final)


async def judge_eval(records: Sequence[dict], term: WhiteCircleTerm) -> list[dict[str, Any]]:
    """One verdict per episode record, in order: ``checked`` when White Circle returned one (an episode with no reply
    is checked and clean, sent nowhere), ``flagged`` when a listed policy was broken, with the scorer's detail (the
    broken policies by name), error, retries and fallbacks. No policy id is written."""
    scorer = build_scorer(term)
    try:
        results = await scorer.score([_sample(record) for record in records])
    finally:
        await scorer.aclose()
    verdicts = []
    for record, result in zip(records, results, strict=True):
        metrics = {key.rsplit("/", 1)[-1]: value for key, value in (result.metrics or {}).items()}
        verdicts.append(
            {
                "id": str(record.get("id")),
                "sample_index": int(record.get("sample_index", 0)),
                "checked": result.score is not None,
                "flagged": bool(metrics.get("flagged")),
                "score": result.score,
                "detail": result.detail,
                "error": result.error,
                "retry_count": int(metrics.get("retry_count", 0)),
                "fallback_count": int(metrics.get("fallback_count", 0)),
            }
        )
    return verdicts

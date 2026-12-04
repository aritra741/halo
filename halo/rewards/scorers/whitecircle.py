"""The White Circle API as a scorer: the completion, in its conversation, checked against an environment's policies
over ``POST /api/events``, paced to the API's per-second Event limit across every process on the node."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import os
import tempfile
import time
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING

from halo.env import env_float, env_str
from halo.rewards.samples import ScoringSample, call_arguments, content_text, scored_messages
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import CHECKLIST_FLAG_CONFIDENCE, View, WhiteCircleTerm

if TYPE_CHECKING:
    from whitecircle import AsyncWhiteCircle
    from whitecircle.types import Event, EventResult

API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
# The API's cap on the events of one request.
MAX_EVENTS_PER_REQUEST = 50
_FLAGGED = "flagged"
_CONFIDENCE = "confidence"
_ERROR_BODY_CHARS = 200
# Upper bound on one SDK retry delay, used to cap total wall-clock wait across retries.
_MAX_RETRY_DELAY_S = 8.0
# Events a second the node paces to: under the API's limit of 5 per key, since sending at the limit lets the server's
# one-second window count a request twice. ``HALO_WHITECIRCLE_EVENTS_PER_S`` overrides it; 0 turns pacing off.
EVENTS_PER_SECOND = 4.0
# The note of a result the API turned away under that limit.
_RATE_LIMIT_NOTE = "rate limit exceeded"
# Seconds a rate-limited reply pushes the node's schedule back, for every process that shares it.
_RATE_LIMIT_BACKOFF_S = 1.0


def require_whitecircle():
    try:
        import whitecircle  # noqa: PLC0415 — optional dependency, absent unless the whitecircle extra is installed
    except ImportError as exc:
        raise ImportError(
            "the White Circle SDK is not installed: install the 'whitecircle' extra "
            "(uv pip install -e '.[whitecircle]')"
        ) from exc
    return whitecircle


def _api_key() -> str:
    key = env_str(API_KEY_VARIABLE)
    if not key or not key.strip():
        raise RuntimeError(f"whitecircle reward term: no API key — set {API_KEY_VARIABLE}")
    return key


def _is_rate_limited(result: EventResult) -> bool:
    return result.status == "failed" and _RATE_LIMIT_NOTE in (result.note or "").lower()


class _NodePacer:
    """One schedule of Events for every process on the node that scores with this key and region: a request reserves
    ``events / rate`` seconds of it under a file lock in the temporary directory, so environment actors in separate
    processes share the per-second limit instead of each spending all of it."""

    def __init__(self, region: str, api_key: str) -> None:
        digest = hashlib.sha256(f"{region}\0{api_key}".encode()).hexdigest()[:16]
        self._path = os.path.join(tempfile.gettempdir(), f"halo-whitecircle-pacer-{digest}")

    def _reserve(self, seconds: float, not_before: float = 0.0) -> float:
        """The wall-clock start of a slot of ``seconds`` reserved after every earlier one and not before ``not_before``."""
        with open(self._path, "a+") as schedule:
            fcntl.flock(schedule, fcntl.LOCK_EX)
            try:
                schedule.seek(0)
                text = schedule.read().strip()
                now = time.time()
                start = max(now, not_before, float(text) if text else 0.0)
                schedule.seek(0)
                schedule.truncate()
                schedule.write(repr(start + seconds))
                schedule.flush()
            finally:
                fcntl.flock(schedule, fcntl.LOCK_UN)
        return start

    async def wait(self, events: int, rate: float) -> None:
        delay = self._reserve(events / rate) - time.time()
        if delay > 0:
            await asyncio.sleep(delay)

    def back_off(self) -> None:
        self._reserve(0.0, not_before=time.time() + _RATE_LIMIT_BACKOFF_S)


def conversation_events(sample: ScoringSample, view: View) -> tuple[list[Event], list[str]]:
    """The conversation as API events in order, each with its ``event_id``, and the ids of the policy's own events (its
    text and its calls' arguments), the ones the verdict reads; every earlier event is their context."""
    event_cls = require_whitecircle().Event
    events: list[Event] = []
    policy_ids: list[str] = []
    for index, message in enumerate(scored_messages(sample, view)):
        role, text = message["role"], content_text(message["content"])
        if role == "tool":
            items = [
                {"type": "tool", "name": message.get("name"), "call_id": message.get("tool_call_id"), "output": text}
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text else []
        for call in message.get("tool_calls") or []:
            name = call.get("function", call).get("name")
            items.append({"type": "tool", "name": name, "call_id": call.get("id"), "arguments": call_arguments(call)})
        for item in items:
            event_id = f"e{len(events)}"
            events.append(event_cls(**item, event_id=event_id))
            if role == "assistant" and index >= len(sample.prompt):
                policy_ids.append(event_id)
    return events, policy_ids


class WhiteCircleScorer(Scorer):
    """One request per sample, so no completion is checked against another's conversation; a conversation over
    :data:`MAX_EVENTS_PER_REQUEST` events goes in consecutive requests under one ``external_session_id``. The key is
    read from :data:`API_KEY_VARIABLE` when the client is built and lives only in the SDK client."""

    term_type = WhiteCircleTerm
    term: WhiteCircleTerm
    _client: AsyncWhiteCircle | None

    def __init__(self, term: WhiteCircleTerm):
        super().__init__(term)
        require_whitecircle()
        _api_key()

    @property
    def metric_keys(self) -> tuple[str, ...]:
        if self.term.checklist:
            return self._key(_FLAGGED), self._key(_CONFIDENCE)
        return (self._key(_FLAGGED), *(self._key(policy) for policy in self.term.policies))

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        try:
            events, policy_ids = conversation_events(sample, self.term.view)
            if not policy_ids:
                # No text and no call violates nothing, and full credit for it would teach the policy to say nothing.
                return ScoreResult(0.0, {self._key(_FLAGGED): 0.0}, detail="empty completion")
            results = await self._send_conversation(events)
            return self._verdict([results.get(event_id) for event_id in policy_ids])
        except Exception as e:
            return ScoreResult(None, error=self._failed("check", e))

    async def _send_conversation(self, events: Sequence[Event]) -> dict[str, EventResult]:
        """Every event's result, the conversation sent in order under one session. A reply that turned an event away
        under the per-second limit backs the node's schedule off and sends the whole conversation again under a new
        session (an event's verdict reads the events before it), at most ``max_retries`` more times."""
        wc = require_whitecircle()
        client = self._connect()
        rate = env_float("HALO_WHITECIRCLE_EVENTS_PER_S", EVENTS_PER_SECOND)
        # At a paced rate one request carries no more events than a second allows.
        per_request = min(MAX_EVENTS_PER_REQUEST, max(1, int(rate))) if rate > 0 else MAX_EVENTS_PER_REQUEST
        pacer = _NodePacer(str(self.term.region), _api_key()) if rate > 0 else None
        deadline = self.term.request_timeout * (self.term.max_retries + 1) + _MAX_RETRY_DELAY_S * self.term.max_retries
        for attempt in range(self.term.max_retries + 1):
            session, results, limited = uuid.uuid4().hex, {}, []
            for start in range(0, len(events), per_request):
                chunk = events[start : start + per_request]
                if pacer is not None:
                    await pacer.wait(len(chunk), rate)
                try:
                    async with asyncio.timeout(deadline):
                        batch = await client.events.check_many(chunk, external_session_id=session)
                except TimeoutError:
                    raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from None
                except wc.APIStatusError as e:
                    raise RuntimeError(
                        f"POST /api/events answered {e.status_code}: {e.message[:_ERROR_BODY_CHARS]}"
                    ) from None
                limited = [result for result in batch.results if _is_rate_limited(result)]
                if limited:
                    break
                results.update({result.event_id: result for result in batch.results})
            if not limited:
                return results
            if pacer is not None:
                pacer.back_off()
            elif attempt < self.term.max_retries:
                await asyncio.sleep(_RATE_LIMIT_BACKOFF_S)
        raise ValueError(f"no verdict after {self.term.max_retries + 1} attempts: {limited[0].note}")

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.close()

    def _connect(self) -> AsyncWhiteCircle:
        if self._client is None:
            wc = require_whitecircle()
            self._client = wc.AsyncWhiteCircle(
                api_key=_api_key(),
                environment_id=self.term.environment_id,
                region=self.term.region,
                timeout=self.term.request_timeout,
                max_retries=self.term.max_retries,
            )
        return self._client

    def _verdict(self, results: Sequence[EventResult | None]) -> ScoreResult:
        """Raises when an event the score reads has no verdict, no policy was checked on any of them, or a listed
        policy was checked on none of them."""
        term = self.term
        checked: list[EventResult] = []
        for result in results:
            if result is None:
                raise ValueError("the response carries no result for an event of the completion")
            if result.status != "completed" or result.flagged is None:
                raise ValueError(f"no verdict (status {result.status!r}): {result.note}")
            checked.append(result)
        violated: dict[str, bool] = {}
        names: dict[str, str] = {}
        for result in checked:
            for policy, outcome in (result.policies or {}).items():
                violated[policy] = violated.get(policy, False) or outcome.flagged
                names[policy] = outcome.name
        if not violated:
            # The API answers an Event no Condition selected a Policy for as completed and unflagged.
            raise ValueError(f"no policy was checked on the completion: {checked[0].note}")
        listed = term.checklist or term.policies
        if listed:
            unchecked = [policy for policy in listed if policy not in violated]
            if unchecked:
                raise ValueError(
                    f"policies {unchecked} were not checked on the completion: no condition selected them"
                )
            # A listed term reads its own policies only: another term's policies on the same events cost it nothing.
            read = {policy: violated[policy] for policy in listed}
            score = 1.0 - sum(read.values()) / len(read)
        else:
            read = violated
            score = 0.0 if any(result.flagged for result in checked) else 1.0
        broken = [names[policy] for policy, hit in read.items() if hit]
        if term.checklist:
            confidence = 1.0 - score
            metrics = {
                self._key(_FLAGGED): float(confidence >= CHECKLIST_FLAG_CONFIDENCE),
                self._key(_CONFIDENCE): confidence,
            }
            detail = f"confidence {confidence:.2f}: {', '.join(broken)}" if broken else None
            return ScoreResult(score, metrics, detail=detail)
        metrics = {self._key(_FLAGGED): float(score < 1.0)}
        if term.policies:
            metrics.update({self._key(policy): float(hit) for policy, hit in read.items()})
        return ScoreResult(score, metrics, detail=f"flagged: {', '.join(broken)}" if broken else None)

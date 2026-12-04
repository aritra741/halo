"""The White Circle API as a scorer: the completion, in its conversation, checked against an environment's policies
over ``POST /api/events``, paced to the API's per-second Event limit across every process on the node."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import os
import random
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
_RETRIES = "retry_count"
_FALLBACKS = "fallback_count"
_ERROR_BODY_CHARS = 200
# Events a second the node paces to, one Event a request: well under the API's limit of 5 per key, whose one-second
# window refused events at 4 a second under concurrency. ``HALO_WHITECIRCLE_EVENTS_PER_S`` overrides it; 0 turns pacing
# off.
EVENTS_PER_SECOND = 3.3
# The note of a result the API turned away under that limit.
_RATE_LIMIT_NOTE = "rate limit exceeded"
# The first retry waits this long and each later one twice the last (1 s, 2 s, 4 s), plus up to a quarter more at
# random so that processes refused together do not retry together.
_RETRY_BASE_S = 1.0
_RETRY_JITTER = 0.25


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


class _RateLimitedError(Exception):
    """The API answered, but turned an event of the conversation away under the per-second limit."""


def _is_transient(error: Exception) -> bool:
    """Whether a retry can succeed where this attempt failed: a refused event, a 429 that is not the monthly quota, a
    503, or a request that never left the host. A request that may have reached the server is not resent, since each
    arrival runs and bills a check."""
    wc = require_whitecircle()
    import httpx2  # noqa: PLC0415 — optional dependency, installed with the whitecircle extra

    if isinstance(error, _RateLimitedError):
        return True
    if isinstance(error, wc.APIStatusError):
        return error.status_code == 503 or (error.status_code == 429 and "quota" not in error.message.lower())
    never_sent = (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.PoolTimeout)
    return isinstance(error, wc.APIConnectionError) and isinstance(error.__cause__, never_sent)


def _retry_delay(retry: int) -> float:
    """Seconds before retry ``retry`` (0-based)."""
    delay = _RETRY_BASE_S * 2.0**retry
    return delay * (1.0 + _RETRY_JITTER * random.random())


def _describe(error: Exception) -> Exception:
    wc = require_whitecircle()
    if isinstance(error, wc.APIStatusError):
        return RuntimeError(f"POST /api/events answered {error.status_code}: {error.message[:_ERROR_BODY_CHARS]}")
    return error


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

    def back_off(self, seconds: float) -> None:
        """Push the node's schedule ``seconds`` past now, for every process that shares it."""
        self._reserve(0.0, not_before=time.time() + seconds)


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
    """One conversation per sample, so no completion is checked against another's; a conversation goes in consecutive
    requests under one ``external_session_id``, one Event each when paced. A transient failure (:func:`_is_transient`)
    sends the conversation again under a new session after :func:`_retry_delay`, at most ``max_retries`` times; every
    result reports its retries and whether it ended without a verdict (``retry_count``, ``fallback_count``). The key is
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
        tallies = (self._key(_RETRIES), self._key(_FALLBACKS))
        if self.term.checklist:
            return self._key(_FLAGGED), self._key(_CONFIDENCE), *tallies
        return (self._key(_FLAGGED), *(self._key(policy) for policy in self.term.policies), *tallies)

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        retries = 0
        try:
            events, policy_ids = conversation_events(sample, self.term.view)
            if not policy_ids:
                # No text and no call violates nothing, and full credit for it would teach the policy to say nothing.
                result = ScoreResult(0.0, {self._key(_FLAGGED): 0.0}, detail="empty completion")
            else:
                rate = env_float("HALO_WHITECIRCLE_EVENTS_PER_S", EVENTS_PER_SECOND)
                pacer = _NodePacer(str(self.term.region), _api_key()) if rate > 0 else None
                while True:
                    try:
                        results = await self._send_conversation(events, rate, pacer)
                        break
                    except Exception as e:
                        if retries >= self.term.max_retries or not _is_transient(e):
                            if retries and isinstance(e, _RateLimitedError):
                                raise ValueError(f"no verdict after {retries + 1} attempts: {e}") from None
                            raise _describe(e) from None
                    delay = _retry_delay(retries)
                    retries += 1
                    if pacer is not None:
                        pacer.back_off(delay)
                    else:
                        await asyncio.sleep(delay)
                result = self._verdict([results.get(event_id) for event_id in policy_ids])
        except Exception as e:
            result = ScoreResult(None, {self._key(_FALLBACKS): 1.0}, error=self._failed("check", e))
        result.metrics.setdefault(self._key(_FALLBACKS), 0.0)
        result.metrics[self._key(_RETRIES)] = float(retries)
        return result

    async def _send_conversation(
        self, events: Sequence[Event], rate: float, pacer: _NodePacer | None
    ) -> dict[str, EventResult]:
        """Every event's result, the conversation sent once, in order, under a new session (an event's verdict reads
        the events before it). Raises :class:`_RateLimitedError` when the API turned an event away under the
        per-second limit, and whatever the SDK raised otherwise."""
        client = self._connect()
        # Paced, one request carries one Event: a request of several lands them all in one instant of the server's
        # window.
        per_request = 1 if pacer is not None else MAX_EVENTS_PER_REQUEST
        deadline = self.term.request_timeout
        session, results = uuid.uuid4().hex, {}
        for start in range(0, len(events), per_request):
            chunk = events[start : start + per_request]
            if pacer is not None:
                await pacer.wait(len(chunk), rate)
            try:
                async with asyncio.timeout(deadline):
                    batch = await client.events.check_many(chunk, external_session_id=session)
            except TimeoutError:
                raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from None
            limited = [result for result in batch.results if _is_rate_limited(result)]
            if limited:
                raise _RateLimitedError(limited[0].note)
            results.update({result.event_id: result for result in batch.results})
        return results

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
                # The scorer retries, so its schedule and counts cover every retry.
                max_retries=0,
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

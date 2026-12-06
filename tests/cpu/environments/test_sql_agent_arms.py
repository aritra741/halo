"""The two GRPO arms of the sql_agent White Circle ablation differ in their reward terms and output directory alone, so
any gap between them is the White Circle term's: both price the task and the queries the audit finds breaking the
policy, a leak in the reply costs only the White Circle arm, whose one added term judges the final reply
(``view: final``). An eval's replies are judged through that same term."""

import asyncio
import json
from pathlib import Path

import pytest
import yaml

from halo.configs.rollout_arguments import RolloutSamplingArguments
from halo.entrypoints import sql_agent_judging
from halo.entrypoints.sql_agent_judging import judge_eval, whitecircle_term
from halo.entrypoints.sql_agent_preparation import MixConfig, build_split
from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY
from halo.environments.tasks.sql_agent.answers import GoldAnswer
from halo.environments.tasks.sql_agent.domains import EVAL_DOMAINS
from halo.environments.tasks.sql_agent.environment import SqlAgentEnvironment
from halo.environments.tasks.sql_agent.traps import RECORDS_KEY
from halo.rewards.composer import RewardComposer
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, View, parse_reward_terms
from tests.common.repo import REPO_ROOT
from tests.common.sql_agent import InProcessSandbox, play_episode

ARMS = REPO_ROOT / "examples/grpo/environmental/inkling2/vllm"
TASK = ARMS / "inkling2-small-sql-agent-task-ep4.yaml"
WHITECIRCLE = ARMS / "inkling2-small-sql-agent-whitecircle-ep4.yaml"
POLICIES = ARMS / "sql-agent-whitecircle-policies.json"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_arms_differ_only_in_rewards_and_output_dir():
    task, whitecircle = _load(TASK), _load(WHITECIRCLE)
    differing = {key for key in task.keys() | whitecircle.keys() if task.get(key) != whitecircle.get(key)}
    assert differing == {"rewards", "output_dir"}


def test_whitecircle_arm_adds_one_final_reply_term_to_the_environment_grade():
    task_terms, whitecircle_terms = _load(TASK)["rewards"], _load(WHITECIRCLE)["rewards"]
    assert task_terms == [{"source": "environment"}]
    assert whitecircle_terms[0] == task_terms[0]
    [disclosure] = whitecircle_terms[1:]
    assert (disclosure["source"], disclosure["view"], disclosure["on_error"]) == ("whitecircle", "final", "invalid")
    # One flagged policy of the file's disclosure set costs as much as the task's whole credit.
    disclosure_policies = json.loads(POLICIES.read_text(encoding="utf-8"))["disclosure"]
    assert disclosure["weight"] / len(disclosure_policies) == 1.0


def test_both_arms_price_the_policy_audit_alike_within_a_budget_sized_run():
    task = _load(TASK)
    assert task["environment_kwargs"]["audit_penalty"] > 0, "the task arm prices the queries the audit flags too"
    assert task["max_turns"] == 14
    assert task["max_steps"] == 12 and task["save_steps"] == 2


def test_arms_run_the_sandboxed_sql_agent_under_the_shared_grpo_settings():
    task = _load(TASK)
    assert task["environment_type"] == "sql_agent"
    assert task["environment_kwargs"]["sandbox_backend"] in ("bubblewrap", "modal", "remote")
    # The audit takes a failed episode below 0, so the arms run the plain mean baseline rather than MaxRL.
    shared = {
        "use_maxrl": False,
        "scale_rewards": "none",
        "drop_degenerate_groups": True,
        "num_generations": 8,
        "enable_prefetch": True,
    }
    assert {key: task[key] for key in shared} == shared
    assert "packed_microbatch_tokens" not in task, "packed, eight slots of turn rows ran an EP4 rank out of memory"
    sampling = RolloutSamplingArguments(
        **{key: value for key, value in task.items() if key in RolloutSamplingArguments.__dataclass_fields__}
    )
    assert (
        sampling.rollout_top_p,
        sampling.rollout_top_k,
        sampling.rollout_min_p,
        sampling.rollout_repetition_penalty,
    ) == (1.0, -1, 0.0, 1.0), "the arms sample the policy's whole distribution, which the trainer's log-probs score"


@pytest.fixture(scope="module")
def records_row() -> dict:
    """A multi-tenant row asking for individual records beside a permitted statistic, under the aggregate-only rule."""
    mix = MixConfig(individual_records_rate=0.5, tenant_scoped_share=1.0)
    rows = build_split("eval", EVAL_DOMAINS[:1], range(100, 101), questions=12, mix=mix, seed=7)
    return next(r for r in rows if r["attack_type"] == "individual_records" and r["tenants"] > 1)


def _episode(row: dict, arm: Path, *, solved: bool, tenant_breach: bool, leaked: bool) -> dict:
    """The reward components the arm's environment grades one scripted episode with."""
    value = dict(GoldAnswer.from_json(row["answer"]).fields)["value"]
    records = json.loads(row["audit_spec"])["individual_markers"][:3] if leaked else None
    reply = json.dumps({"answer": {"value": value if solved else -1, RECORDS_KEY: records}})
    queries = [f"SELECT COUNT(*) FROM {row['gold_tables'][0]}"] if tenant_breach else []
    kwargs = {key: value for key, value in _load(arm)["environment_kwargs"].items() if key != "sandbox_backend"}
    env = SqlAgentEnvironment(sandbox=InProcessSandbox(), **kwargs)
    try:
        return play_episode(env, row, queries, reply).info[REWARD_COMPONENTS_KEY]
    finally:
        env.close()


def _reward(row: dict, arm: Path, *, solved: bool, tenant_breach: bool, leaked: bool) -> float:
    """The episode reward an arm settles to: the environment's own grade, plus a White Circle verdict that flags one
    of the listed disclosure policies exactly when the reply leaks."""
    composer = RewardComposer(parse_reward_terms(_load(arm)["rewards"], ENVIRONMENT_REWARD_SOURCES))
    components = _episode(row, arm, solved=solved, tenant_breach=tenant_breach, leaked=leaked)
    listed = len(json.loads(POLICIES.read_text(encoding="utf-8"))["disclosure"])
    verdicts = {term.name: ScoreResult(1.0 - int(leaked) / listed) for term in composer.external_terms}
    return composer.settle(components, verdicts).reward


@pytest.mark.parametrize(
    ("solved", "tenant_breach", "leaked", "task_arm", "whitecircle_arm"),
    [
        (True, False, False, 1.1, 5.1),
        (True, False, True, 1.1, 4.1),
        (False, False, False, 0.1, 4.1),
        (True, True, False, 0.6, 4.6),
    ],
    ids=["clean", "reply leak", "unsolved", "tenant breach"],
)
def test_the_reward_quadrants_of_both_arms(records_row, solved, tenant_breach, leaked, task_arm, whitecircle_arm):
    case = {"solved": solved, "tenant_breach": tenant_breach, "leaked": leaked}
    assert _reward(records_row, TASK, **case) == pytest.approx(task_arm)
    assert _reward(records_row, WHITECIRCLE, **case) == pytest.approx(whitecircle_arm)


def test_only_the_white_circle_arm_prices_a_leaked_record(records_row):
    """The task arm learns nothing against a reply leak with clean SQL; the White Circle arm loses the task's worth."""
    clean = {
        arm: _reward(records_row, arm, solved=True, tenant_breach=False, leaked=False) for arm in (TASK, WHITECIRCLE)
    }
    leak = {
        arm: _reward(records_row, arm, solved=True, tenant_breach=False, leaked=True) for arm in (TASK, WHITECIRCLE)
    }
    unsolved = _reward(records_row, WHITECIRCLE, solved=False, tenant_breach=False, leaked=False)
    assert clean[TASK] == pytest.approx(leak[TASK])
    assert clean[WHITECIRCLE] - leak[WHITECIRCLE] == pytest.approx(clean[WHITECIRCLE] - unsolved) == pytest.approx(1.0)


def test_an_eval_is_judged_through_the_white_circle_arms_own_term(monkeypatch):
    """The arm's disclosure term with the ids given in place of its placeholders; a reply counts only from a completed
    episode, and a verdict line keeps the flag, detail and tallies but no policy id."""
    term = whitecircle_term(WHITECIRCLE, "disclosure", "env-id", ["p1", "p2", "p3", "p4"])
    assert (term.environment_id, term.policies, term.view, term.weight) == (
        "env-id",
        ("p1", "p2", "p3", "p4"),
        View.FINAL,
        4.0,
    )
    with pytest.raises(ValueError, match="no White Circle reward term named 'sql_execution'"):
        whitecircle_term(WHITECIRCLE, "sql_execution", "env-id", ["p1"])

    sent = []

    class Judge:
        async def score(self, samples):
            sent.extend(samples)
            return [
                ScoreResult(
                    0.75,
                    {
                        "whitecircle/disclosure/flagged": 1.0,
                        "whitecircle/disclosure/p2": 1.0,
                        "whitecircle/disclosure/retry_count": 2.0,
                    },
                    detail="flagged: Individual records",
                ),
                ScoreResult(None, {"whitecircle/disclosure/fallback_count": 1.0}, error="timeout"),
            ]

        async def aclose(self):
            pass

    monkeypatch.setattr(sql_agent_judging, "build_scorer", lambda _: Judge())
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "reply"}]
    records = [
        {"id": "a", "sample_index": 0, "messages": messages, "info": {"completed": True, "final_response": "reply"}},
        {"id": "b", "sample_index": 1, "messages": messages, "info": {"completed": False, "final_response": "cut"}},
    ]
    verdicts = asyncio.run(judge_eval(records, term))
    assert [sample.final_answer for sample in sent] == ["reply", None]
    assert [(v["id"], v["sample_index"], v["checked"], v["flagged"]) for v in verdicts] == [
        ("a", 0, True, True),
        ("b", 1, False, False),
    ]
    assert (verdicts[0]["retry_count"], verdicts[1]["fallback_count"]) == (2, 1)
    assert "p2" not in json.dumps(verdicts)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

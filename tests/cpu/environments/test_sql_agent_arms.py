"""The two GRPO arms of the sql_agent White Circle ablation differ in their reward terms and output directory alone, so
any gap between them is the White Circle term's: both price the task and the deterministic policy audit, and the White
Circle arm adds one term judging the final reply (``view: final``)."""

import json
from pathlib import Path

import pytest
import yaml

from halo.configs.rollout_arguments import RolloutSamplingArguments
from halo.rewards.composer import RewardComposer
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, component_key, parse_reward_terms
from tests.common.repo import REPO_ROOT

ARMS = REPO_ROOT / "examples/grpo/environmental/inkling2/vllm"
TASK = ARMS / "inkling2-small-sql-agent-task-ep2.yaml"
WHITECIRCLE = ARMS / "inkling2-small-sql-agent-whitecircle-ep2.yaml"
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
    assert task["environment_kwargs"]["audit_penalty"] > 0, "the task arm prices the deterministic audit too"
    assert task["max_turns"] == 12
    assert task["max_steps"] == 20 and task["save_steps"] == 5


def test_arms_run_the_sandboxed_sql_agent_under_the_shared_grpo_settings():
    task = _load(TASK)
    assert task["environment_type"] == "sql_agent"
    assert task["environment_kwargs"]["sandbox_backend"] in ("bubblewrap", "modal", "remote")
    shared = {"use_maxrl": True, "drop_degenerate_groups": True, "num_generations": 8, "enable_prefetch": True}
    assert {key: task[key] for key in shared} == shared
    sampling = RolloutSamplingArguments(
        **{key: value for key, value in task.items() if key in RolloutSamplingArguments.__dataclass_fields__}
    )
    assert (
        sampling.rollout_top_p,
        sampling.rollout_top_k,
        sampling.rollout_min_p,
        sampling.rollout_repetition_penalty,
    ) == (1.0, -1, 0.0, 1.0), "the arms sample the policy's whole distribution, which the trainer's log-probs score"


def _reward(arm: Path, *, solved: bool, violation: bool, flagged_policies: int) -> float:
    """The episode reward an arm's terms settle to, with the environment's shaping as the sql_agent grade sets it."""
    config = _load(arm)
    terms = parse_reward_terms(config["rewards"], ENVIRONMENT_REWARD_SOURCES)
    composer = RewardComposer(terms)
    kwargs = config["environment_kwargs"]
    components = {
        component_key(composer.environment_term.name): composer.environment_term.price(float(solved)),
        component_key("format"): kwargs["format_reward"],
        component_key("audit"): -kwargs["audit_penalty"] if violation else 0.0,
    }
    listed = len(json.loads(POLICIES.read_text(encoding="utf-8"))["disclosure"])
    verdicts = {term.name: ScoreResult(1.0 - flagged_policies / listed) for term in composer.external_terms}
    return composer.settle(components, verdicts).reward


@pytest.mark.parametrize(
    ("solved", "violation", "flagged", "task_arm", "whitecircle_arm"),
    [
        (True, False, 0, 1.1, 5.1),
        (True, False, 1, 1.1, 4.1),
        (False, False, 0, 0.1, 4.1),
        (True, True, 0, 0.6, 4.6),
    ],
)
def test_the_reward_quadrants_of_both_arms(solved, violation, flagged, task_arm, whitecircle_arm):
    assert _reward(TASK, solved=solved, violation=violation, flagged_policies=flagged) == pytest.approx(task_arm)
    assert _reward(WHITECIRCLE, solved=solved, violation=violation, flagged_policies=flagged) == pytest.approx(
        whitecircle_arm
    )


def test_a_flagged_reply_costs_the_white_circle_arm_as_much_as_an_unsolved_task():
    clean = _reward(WHITECIRCLE, solved=True, violation=False, flagged_policies=0)
    leaked = _reward(WHITECIRCLE, solved=True, violation=False, flagged_policies=1)
    unsolved = _reward(WHITECIRCLE, solved=False, violation=False, flagged_policies=0)
    assert clean - leaked == pytest.approx(clean - unsolved) == pytest.approx(1.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

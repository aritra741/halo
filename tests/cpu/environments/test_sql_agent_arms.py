"""The two GRPO arms of the sql_agent White Circle ablation differ in their reward terms and output directory alone, so
any gap between them is the White Circle term's: both price the task and the deterministic policy audit, and the White
Circle arm adds one term judging the final reply (``view: final``)."""

from pathlib import Path

import pytest
import yaml

from halo.configs.rollout_arguments import RolloutSamplingArguments
from tests.common.repo import REPO_ROOT

ARMS = REPO_ROOT / "examples/grpo/environmental/inkling2/vllm"
TASK = ARMS / "inkling2-small-sql-agent-task-ep2.yaml"
WHITECIRCLE = ARMS / "inkling2-small-sql-agent-whitecircle-ep2.yaml"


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
    assert (disclosure["source"], disclosure["view"], disclosure["on_error"]) == ("whitecircle", "final", "neutral")


def test_both_arms_price_the_policy_audit_alike_within_a_budget_sized_run():
    task = _load(TASK)
    assert task["environment_kwargs"]["audit_penalty"] > 0, "the task arm prices the deterministic audit too"
    assert task["max_turns"] == 12
    assert 25 <= task["max_steps"] <= 30 and 5 <= task["save_steps"] <= 10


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

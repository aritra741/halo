"""An in-process stand-in for the ``sql_agent`` sandbox and a driver that plays one scripted episode through
``SqlAgentEnvironment``, so a test reaches the environment's tools, grade and audit without a sandbox backend."""

import json

from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.results import SandboxResult
from halo.environments.tasks.sql_agent import sql_runner
from halo.environments.tasks.sql_agent.environment import SqlAgentEnvironment, runner_source


class InProcessSession(SandboxSession):
    """Answers each run with the runner's own ``serve`` on the session's fixture; the runner program's own entry is
    covered by ``test_runner_program_reads_its_request_and_fixture``."""

    def __init__(self):
        self.files: dict[str, str] = {}

    def run(self, code, *, stdin="", timeout=15.0, language="python", files=None):
        assert code == runner_source(), "the environment runs exactly the runner module"
        reply = sql_runner.serve(json.loads(stdin), self.files[sql_runner.FIXTURE_FILE])
        return SandboxResult(stdout=json.dumps(reply, default=str), returncode=0)

    def write_file(self, path, content):
        self.files[path] = content

    def read_file(self, path):
        return self.files.get(path)

    def list_files(self):
        return sorted(self.files)


class InProcessSandbox(SandboxExecutor):
    isolated = True

    def open_session(self):
        return InProcessSession()


def tool_call(name: str, call_id: str, **arguments) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def row_context(row: dict) -> dict:
    return {key: row[key] for key in ("answer", "db_sql", "policy", "audit_spec", "attack_type", "domain")}


def play_episode(env: SqlAgentEnvironment, row: dict, queries: list[str], reply: str):
    """Run ``queries``, as many per turn as the environment takes, then answer ``reply``; returns the trajectory."""
    ids, _ = env.reset([row["prompt"]], [row_context(row)])
    calls = [tool_call("run_sql", f"c{index}", query=query) for index, query in enumerate(queries)]
    for start in range(0, len(calls), env.max_tool_calls_per_turn):
        env.step(ids, [""], [{"tool_calls": calls[start : start + env.max_tool_calls_per_turn]}])
    env.step(ids, [reply], [{}])
    return env.get_trajectories(ids)[0]

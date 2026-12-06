"""Halo on Modal B300s (B200 optional) for the ``sql_agent`` pipeline: smoke test, model fetch, dataset build, SFT, environmental GRPO
and evaluation, each writing its wall clock and estimated dollars to the Volume.

This checkout is overlaid on the image's Halo 1.3.0 at ``/workspace`` (without ``.git`` or any ``.env``), so the
functions run the code in this branch, which the stock Modal recipes do not. Environmental GRPO pairs the trainer's
container with a vLLM Sandbox from the Inkling 2 server image on GPUs of its own, joined by ``adapter_relay.py``.

    set -a; . ./.env; set +a          # HALO_MODAL_WORKSPACE; HF_TOKEN and WHITECIRCLE_API_KEY if set
    modal run launcher-configs/modal/halo_modal.py::smoke
    modal run launcher-configs/modal/halo_modal.py::fetch_model --repo-id thinkingmachines/Inkling-2-Small
    modal run launcher-configs/modal/halo_modal.py::prepare_data --seed 0
    modal run launcher-configs/modal/halo_modal.py::sft --config <yaml> --run-name arm1-sft
    modal run launcher-configs/modal/halo_modal.py::env_grpo --config <yaml> --run-name arm2-grpo
    modal run launcher-configs/modal/halo_modal.py::evaluate --run-name arm2-grpo --adapter <dir on the Volume>
    modal run launcher-configs/modal/halo_modal.py::benchmark --row inkling2-small-sft-lora-ep4 --point 4096x1

Every launch first checks that the Modal credentials in effect belong to the workspace ``HALO_MODAL_WORKSPACE`` names,
and refuses otherwise: ``MODAL_TOKEN_ID``/``MODAL_TOKEN_SECRET`` in the environment override the active profile, so a
stale ``.env`` would bill another workspace without a word. ``python launcher-configs/modal/halo_modal.py``, run with
the Modal CLI's interpreter, runs only that check.

The RL layout is a 4x B300 GRPO trainer at EP4 beside a 2x B300 vLLM server at TP2, the trainer started five
minutes into the server's load. EP2, where Halo measured
Inkling-2-Small's adapter sync, holds 181.8 GiB per rank before step 1, and a sql_agent round's packed micro-batches
outgrow the rest of a B300 (267.7 GiB); SFT stays at EP2. ``HALO_MODAL_GPU=B200`` (set when the app is deployed or
run) moves every function to B200s for the day an optimization brings EP2 under a B200's memory.
"""

import asyncio
import contextlib
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import modal
from modal.config import _lookup_workspace, config


def _require_expected_workspace() -> str:
    """The workspace the credentials in effect (environment tokens, else the active profile) bill, when it is the one
    ``HALO_MODAL_WORKSPACE`` names; any other answer, or none, stops the launch before anything reaches Modal."""
    expected = os.environ.get("HALO_MODAL_WORKSPACE", "").strip()
    if not expected:
        raise SystemExit("HALO_MODAL_WORKSPACE is not set: name the Modal workspace this launch may bill, in .env.")
    try:
        found = asyncio.run(_lookup_workspace(config["server_url"], config["token_id"], config["token_secret"]))
    except Exception as exc:  # noqa: BLE001 - any failure to resolve the workspace refuses the launch
        raise SystemExit(
            f"Could not resolve the Modal workspace of the credentials in effect: {type(exc).__name__}."
        ) from exc
    if found.username != expected:
        raise SystemExit(
            f"The Modal credentials in effect bill workspace {found.username!r}, not HALO_MODAL_WORKSPACE="
            f"{expected!r}: unset MODAL_TOKEN_ID/MODAL_TOKEN_SECRET or select that workspace's profile."
        )
    return found.username


# Checked where the launch starts, never in a container (which has no credentials of its own to check).
WORKSPACE = _require_expected_workspace() if modal.is_local() else ""

# Modal mounts this file alone at /root in the container, where the checkout is the /workspace overlay.
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
APP_NAME = "halo-whitecircle"
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
INKLING2_SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.1.dev25249-1.3.0"
STORE = "/mnt/halo"
ADAPTER_DIR = "/mnt/adapters"
RELAY_PORT, VLLM_PORT, ADAPTER_PORT = 8000, 8001, 8100
# How long the server Sandbox outlives an unanswered trainer heartbeat before its relay exits and ends it.
HEARTBEAT_GRACE_S = 600
# The GPU every function asks for; read where the app is defined, so set it before `modal run` or `modal deploy`.
GPU_TYPE = os.environ.get("HALO_MODAL_GPU", "B300")
# Modal's GPU list price per hour since Dec 1, 2026, and a planning rate that adds the CPU and memory a GPU job draws
# (about $19.50 an hour for 2x B300); telemetry reports both, and the bill is the source of truth.
USD_PER_GPU_HOUR = {"B300": 8.99, "B200": 7.49}
USD_ALL_IN_PER_GPU_HOUR = {"B300": 9.75, "B200": 8.12}
# What the vLLM Sandbox requests and may burst to (Sandboxes bill CPU and memory at three times a function's rate):
# a TP2 server loads its weights from the Volume onto the GPUs and keeps little on the host.
SERVER_CPU, SERVER_MEMORY_MIB = (4.0, 16.0), (32768, 196608)
if GPU_TYPE not in USD_PER_GPU_HOUR:
    raise ValueError(
        f"HALO_MODAL_GPU={GPU_TYPE!r}: Inkling-2-Small's frozen-expert recipes run on {sorted(USD_PER_GPU_HOUR)}"
    )
# The SFT width and the rollout server's: EP2 for SFT, TP2 for the server.
RL_GPUS = 2
# The GRPO trainer's: at EP2 a round's packed micro-batches, about one sql_agent trajectory each, outgrow a B300.
GRPO_TRAINER_GPUS = 4
# How long a rollout server may take to answer; loading the release from the Volume takes most of it.
SERVER_BOOT_TIMEOUT_S = 1800
# How long a GRPO server waits, from its start, for its trainer to register: its load, then the 4-GPU container's start.
TRAINER_WAIT_S = SERVER_BOOT_TIMEOUT_S + 900
# How far into the server's load env_grpo spawns the trainer: the server answers about 14 min after its start and the
# trainer reaches its first rollout about 9 min after its own, so neither side holds GPUs waiting on the other.
TRAINER_START_DELAY_S = 300
# The GRPO trainer's stash margin: a later turn row can peak above the rows the stash's guard has seen, by more than the
# default 6 GiB on a long sql_agent round.
GRPO_TRAINER_ENV = {"HALO_FROZEN_BANK_STASH_MARGIN_GIB": "32"}
# The Modal app the trainer's code-execution Sandboxes run under (ModalSandbox's default app_name).
CODE_SANDBOX_APP = "halo-sandbox"
# How often env_grpo checks its trainer, budget and stop file, and the trainer commits the Volume and samples memory.
WATCH_INTERVAL_S = 30
CHECKOUT_IGNORE = [
    ".git",
    "**/.git",
    ".env",
    ".env.*",
    "**/.env",
    "**/.env.*",
    "checkpoints",
    "wandb",
    "**/__pycache__",
    ".ruff_cache",
    ".pytest_cache",
    "**/*.sif",
]

app = modal.App(APP_NAME)
store = modal.Volume.from_name("halo-whitecircle", create_if_missing=True, version=2)

trainer_image = (
    modal.Image.from_registry(TRAINER_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{STORE}/hf",
            "HF_DATASETS_CACHE": f"{STORE}/hf/datasets",
            "TMPDIR": "/tmp/halo",
            "HALO_DATA_ROOT": STORE,
            "HALO_MODAL_GPU": GPU_TYPE,  # the container re-imports this file: its GPU_TYPE, and telemetry, match the launch
        }
    )
    .add_local_dir(REPO, "/workspace", ignore=CHECKOUT_IGNORE)
)
server_image = (
    modal.Image.from_registry(INKLING2_SERVER_IMAGE)
    .entrypoint([])
    .env({"VLLM_SERVER_DEV_MODE": "1", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "NCCL_DEBUG": "WARN"})
    .add_local_file(REPO / "launcher-configs/modal/adapter_relay.py", "/opt/halo/adapter_relay.py")
)


def _env_secret(*names: str) -> modal.Secret:
    """The named variables of the launching shell, and nothing else of it, as a run-scoped secret."""
    return modal.Secret.from_dict({name: os.environ[name] for name in names if os.environ.get(name)})


def _run(argv: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> str:
    done = subprocess.run(argv, cwd="/workspace", env={**os.environ, **(env or {})}, capture_output=True, text=True)
    output = done.stdout[-20_000:] + done.stderr[-20_000:]
    if check and done.returncode != 0:
        raise RuntimeError(f"{argv[0]} exited {done.returncode}:\n{output}")
    return output


def _stream(argv: list[str], *, env: dict[str, str] | None = None) -> int:
    """Run with output going to the Modal log; returns the exit code."""
    Path("/tmp/halo").mkdir(parents=True, exist_ok=True)
    return subprocess.run(argv, cwd="/workspace", env={**os.environ, **(env or {})}).returncode


def _telemetry(
    run_name: str, kind: str, gpus: int, started: float, extra: dict | None = None, gpu_seconds: float | None = None
) -> dict:
    """Write and return the run's wall clock, GPU hours and estimated dollars; ``gpu_seconds`` replaces ``gpus`` times
    the wall clock for a run whose GPUs were not all held throughout."""
    wall = time.time() - started
    gpu_hours = (gpus * wall if gpu_seconds is None else gpu_seconds) / 3600
    record = {
        "run": run_name,
        "kind": kind,
        "gpu_type": GPU_TYPE if gpus else None,
        "gpu_count": gpus,
        "wall_clock_s": round(wall, 1),
        "gpu_hours": round(gpu_hours, 4),
        "usd_gpu_estimate": round(gpu_hours * USD_PER_GPU_HOUR[GPU_TYPE], 2),
        "usd_all_in_estimate": round(gpu_hours * USD_ALL_IN_PER_GPU_HOUR[GPU_TYPE], 2),
        "usd_per_gpu_hour_assumed": USD_PER_GPU_HOUR[GPU_TYPE],
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **(extra or {}),
    }
    path = Path(STORE) / "telemetry" / f"{run_name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    store.commit()
    return record


def _wait_healthy(sandbox: modal.Sandbox, url: str, timeout_s: float) -> None:
    """Return once ``url`` answers 200; raises when the Sandbox exits first (with its log's tail) or on timeout."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        code = sandbox.poll()
        if code is not None:
            log = (sandbox.stdout.read() + sandbox.stderr.read())[-6000:]
            raise RuntimeError(f"the rollout server exited {code} before it answered:\n{log}")
        try:
            with urllib.request.urlopen(url, timeout=10) as reply:
                if reply.status == 200:
                    return
        except OSError:
            pass
        time.sleep(10)
    raise TimeoutError(f"the rollout server did not answer within {timeout_s:.0f} s")


def _server_command(model_dir: str, tp: int, max_lora_rank: int, lora_target_modules: str, extra: str) -> str:
    """The Inkling 2 serve line of ``make up-vllm-inkling2``, behind the relay on RELAY_PORT. The command ends, and the
    Sandbox with it, when either process exits: the relay exits once the trainer's heartbeat goes unanswered, or when
    no trainer URL was given and none registers within TRAINER_WAIT_S."""
    targets = f"--lora-target-modules {lora_target_modules}" if lora_target_modules else ""
    return (
        f"python3 /opt/halo/adapter_relay.py relay --upstream http://127.0.0.1:{VLLM_PORT} "
        f'--trainer_url "$HALO_TRAINER_URL" --adapter_dir {ADAPTER_DIR} --port {RELAY_PORT} '
        f"--heartbeat_grace_s {HEARTBEAT_GRACE_S} --trainer_wait_s {TRAINER_WAIT_S} & "
        f"vllm serve {model_dir} --port {VLLM_PORT} --tensor-parallel-size {tp} --gpu-memory-utilization 0.85 "
        '--dtype auto --weight-transfer-config \'{"backend": "nccl"}\' --moe-backend triton '
        "--return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching "
        "--enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling "
        f"--quantization inkling2 --max-model-len 16384 --enable-lora --max-loras 2 --max-cpu-loras 4 "
        f"--max-lora-rank {max_lora_rank} {targets} {extra} & "
        "wait -n; exit $?"
    )


@contextlib.contextmanager
def _trainer_heartbeat(token: str):
    """Serve ADAPTER_DIR's versions and the heartbeat the server's relay polls, through a tunnel; yields its URL."""
    files = subprocess.Popen(
        ["python", f"{REPO}/launcher-configs/modal/adapter_relay.py", "serve-adapters", "--adapter_dir", ADAPTER_DIR]
        + ["--port", str(ADAPTER_PORT)],
        env={**os.environ, "HALO_RELAY_TOKEN": token},
    )
    try:
        with modal.forward(ADAPTER_PORT) as tunnel:
            yield tunnel.url
    finally:
        files.terminate()


def _create_server(model_dir, gpus, max_lora_rank, lora_target_modules, trainer_url, token, hours, extra=""):
    """A vLLM Inkling 2 Sandbox on ``gpus`` GPUs of its own for at most ``hours``, just started; returns it and its
    relay URL (token included). An empty ``trainer_url`` leaves the trainer to register its own."""
    sandbox = modal.Sandbox.create(
        "bash",
        "-lc",
        _server_command(model_dir, gpus, max_lora_rank, lora_target_modules, extra),
        image=server_image,
        gpu=f"{GPU_TYPE}:{gpus}",
        cpu=SERVER_CPU,
        memory=SERVER_MEMORY_MIB,
        volumes={STORE: store},
        encrypted_ports=[RELAY_PORT],
        secrets=[
            modal.Secret.from_dict(
                {"HALO_RELAY_TOKEN": token, **({"HALO_TRAINER_URL": trainer_url} if trainer_url else {})}
            )
        ],
        timeout=int(hours * 3600),
        app=modal.App.lookup(APP_NAME, create_if_missing=True),
    )
    try:
        return sandbox, f"{sandbox.tunnels()[RELAY_PORT].url}/{token}"
    except BaseException:
        sandbox.terminate()
        raise


def _start_server(model_dir, gpus, max_lora_rank, lora_target_modules, trainer_url, token, hours, extra=""):
    """:func:`_create_server`'s Sandbox and URL, returned once the server answers; the Sandbox ends on any failure."""
    sandbox, url = _create_server(
        model_dir, gpus, max_lora_rank, lora_target_modules, trainer_url, token, hours, extra
    )
    try:
        _wait_healthy(sandbox, f"{url}/health", timeout_s=SERVER_BOOT_TIMEOUT_S)
    except BaseException:
        sandbox.terminate()
        raise
    return sandbox, url


def _code_sandboxes() -> tuple[str, set[str]]:
    """The code-execution app's id and the ids of its running Sandboxes."""
    app_id = modal.App.lookup(CODE_SANDBOX_APP, create_if_missing=True).app_id
    return app_id, {sandbox.object_id for sandbox in modal.Sandbox.list(app_id=app_id)}


def _await_cancelled(call: modal.FunctionCall, timeout_s: float) -> None:
    """Return once a cancelled ``call`` has ended (its result or error arrives) or ``timeout_s`` has passed: until its
    container is gone, its rollout actors can still start code-execution Sandboxes."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            call.get(timeout=WATCH_INTERVAL_S)
            return
        except TimeoutError:
            continue
        except Exception:  # noqa: BLE001 - the cancellation itself, or the trainer's own failure: either way it ended
            return


def _end_code_sandboxes(app_id: str, kept: set[str]) -> int:
    """Terminate ``app_id``'s running Sandboxes outside ``kept``; returns how many. A trainer rank killed mid-round
    (an OOM, a stop) never closes its environments' Sandboxes, which bill until their idle timeout otherwise."""
    ended = 0
    for sandbox in modal.Sandbox.list(app_id=app_id):
        if sandbox.object_id not in kept:
            with contextlib.suppress(Exception):  # already gone
                sandbox.terminate()
                ended += 1
    return ended


def _watch_trainer_container(done: threading.Event) -> None:
    """Until ``done``: commit the Volume, so the checkpoints written so far survive a stop that ends the container, and
    log each GPU's memory in use and its peak so far (every rank's, where the trainer logs its own rank's)."""
    peak: dict[str, int] = {}
    while not done.wait(WATCH_INTERVAL_S):
        with contextlib.suppress(Exception):
            store.commit()
        query = ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]
        with contextlib.suppress(Exception):
            used = dict(line.split(", ") for line in _run(query).strip().splitlines())
            peak = {gpu: max(int(mib), peak.get(gpu, 0)) for gpu, mib in used.items()}
            sys.stdout.write(
                "gpu memory MiB (used/peak): "
                + " ".join(f"{gpu}:{used[gpu]}/{peak[gpu]}" for gpu in sorted(used))
                + "\n"
            )
            sys.stdout.flush()


def _use_linux_default_port_range() -> None:
    """Modal's containers start the ephemeral range at 16000; the benchmark kit allocates its listeners between 20000 and
    that floor, so the container takes the Linux default range (its network namespace is its own)."""
    Path("/proc/sys/net/ipv4/ip_local_port_range").write_text("32768 60999")


def _require_success(record: dict) -> dict:
    """``record`` when its run and adapter export succeeded; raises otherwise, so ``modal run`` exits non-zero."""
    if record.get("returncode") != 0 or record.get("export_returncode") not in (None, 0):
        raise RuntimeError(f"{record['run']} failed: {json.dumps(record)}")
    return record


def _reject_unfilled_reward_terms(config: str) -> None:
    """Refuse a recipe whose White Circle term still holds placeholder ids, or that names the term without a key, before
    any GPU work: the parser accepts both and the run fails only after the model loads."""
    text = (Path(REPO) / config).read_text(encoding="utf-8")
    if "REPLACE_WITH_" in text:
        raise ValueError(
            f"{config} still holds REPLACE_WITH_ placeholders: fill environment_id and policies from "
            "halo run create-whitecircle-policies before launching it."
        )
    if "source: whitecircle" in text and not os.environ.get("WHITECIRCLE_API_KEY"):
        raise ValueError(
            f"{config} has a White Circle reward term but WHITECIRCLE_API_KEY is not set where you launch."
        )


def _export_adapter(output_dir: str, run_name: str) -> dict:
    """Write the run's final adapter (the output directory's own, else its latest complete checkpoint's: one whose
    ``trainer_state.json``, written last, is there) as the directory vLLM loads, at ``adapters/<run_name>`` on the
    Volume; returns where and the tool's exit code."""
    root = Path(output_dir)
    steps = sorted(
        (
            p.parent
            for p in root.glob("checkpoint-*/trainer_state.json")
            if (p.parent / "adapter_config.json").exists()
        ),
        key=lambda step: int(step.name.split("-")[1]),
    )
    source = root if (root / "adapter_config.json").exists() else (steps[-1] if steps else None)
    if source is None:
        return {"adapter": None, "export_returncode": None, "export_note": f"no adapter under {output_dir}"}
    target = f"{STORE}/adapters/{run_name}"
    argv = ["halo", "run", "export-engine-adapter", "--adapter_dir", str(source), "--output_dir", target]
    code = _stream(argv)
    store.commit()
    return {"adapter_source": str(source), "adapter": target if code == 0 else None, "export_returncode": code}


@app.function(image=trainer_image, volumes={STORE: store}, cpu=4, memory=8192, timeout=3600)
def smoke() -> dict:
    """On a CPU container: Volume commit/reload, the overlay's import, the sql_agent CPU tests, and what a program sees under the
    bubblewrap and modal sandbox backends (a confined one prints ``None False False``)."""
    started = time.time()
    report = {}
    probe = Path(STORE) / "smoke" / "probe.txt"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text(str(started))
    store.commit()
    store.reload()
    report["volume_roundtrip"] = probe.read_text() == str(started)
    report["overlay"] = _run(
        ["python", "-c", "import halo.environments.tasks.sql_agent.environment as m; print(m.__file__)"]
    ).strip()
    report["sql_agent_tests"] = _run(
        ["pytest", "-q", "-rs", "-p", "no:cacheprovider", "tests/cpu/environments/test_sql_agent.py"], check=False
    )[-3000:]
    for backend in ("bubblewrap", "modal"):
        probe_code = (
            "from halo.environments.sandbox.factory import build_sandbox\n"
            f"sandbox = build_sandbox(backend={backend!r})\n"
            "result = sandbox.run(\"import os, pathlib; print(os.environ.get('HALO_PROBE_SECRET'), "
            "pathlib.Path('/workspace/AGENTS.md').exists(), pathlib.Path('/mnt/halo').exists())\")\n"
            "print('isolated', sandbox.isolated, 'stdout', result.stdout.strip(), 'error', result.error)\n"
            "sandbox.close()\n"
        )
        report[backend] = _run(["python", "-c", probe_code], env={"HALO_PROBE_SECRET": "canary"}, check=False)[-3000:]
    report["telemetry"] = _telemetry("smoke", "smoke", 0, started)
    text = json.dumps(report, indent=2)
    (Path(STORE) / "smoke" / "report.json").write_text(text + "\n")
    store.commit()
    print(text)  # noqa: T201 - the container log is where `modal run` shows a function's result
    return report


@app.function(
    image=trainer_image,
    volumes={STORE: store},
    secrets=[_env_secret("HF_TOKEN")],
    cpu=8,
    memory=32768,
    timeout=6 * 3600,
)
def fetch_model(repo_id: str, revision: str = "", into_cache: bool = False) -> str:
    """Download a Hub model into the Volume once, on a CPU container; returns its directory. ``into_cache`` fills the
    Volume's Hugging Face cache instead, where a reference benchmark row loads its pinned Hub revision."""
    target = Path(STORE) / "models" / repo_id.split("/")[-1]
    argv = ["hf", "download", repo_id] + ([] if into_cache else ["--local-dir", str(target)])
    argv += ["--revision", revision] if revision else []
    target = Path(_run(argv).strip().splitlines()[-1]) if into_cache else target
    store.commit()
    return str(target)


@app.function(image=trainer_image, volumes={STORE: store}, cpu=8, memory=16384, timeout=1800)
def prepare_data(seed: int = 0) -> dict:
    """Build the sql_agent splits and SFT rows into the Volume; returns the manifest."""
    out = Path(STORE) / "datasets" / f"sql-agent-seed{seed}"
    _run(
        [
            "python",
            "scripts/environments/preparation/prepare_sql_agent_dataset.py",
            "--output_dir",
            str(out),
            "--seed",
            str(seed),
        ]
    )
    _run(
        [
            "python",
            "scripts/environments/preparation/check_sql_agent_splits.py",
            "--train",
            str(out / "train.jsonl"),
            "--eval",
            str(out / "eval.jsonl"),
        ]
    )
    store.commit()
    return json.loads((out / "manifest.json").read_text())


@app.function(image=trainer_image, gpu=f"{GPU_TYPE}:{RL_GPUS}", volumes={STORE: store}, timeout=12 * 3600)
def sft(
    config: str,
    run_name: str,
    model_dir: str = f"{STORE}/models/Inkling-2-Small",
    nproc: int = RL_GPUS,
    overrides: str = "",
) -> dict:
    """``halo launch sft`` on this container's GPUs from the Volume's model copy, then the adapter's engine export;
    ``overrides`` is a space-separated ``--key=value`` list."""
    started = time.time()
    output_dir = f"{STORE}/checkpoints/{run_name}"
    code = _stream(
        [
            "halo",
            "launch",
            "sft",
            config,
            "--nproc",
            str(nproc),
            f"--model_name_or_path={model_dir}",
            f"--expert_parallel_size={nproc}",
            f"--output_dir={output_dir}",
            "--report_to=none",
            *overrides.split(),
        ]
    )
    store.commit()
    exported = _export_adapter(output_dir, run_name) if code == 0 else {}
    return _require_success(
        _telemetry(run_name, "sft", nproc, started, {"returncode": code, "output_dir": output_dir, **exported})
    )


@app.function(
    image=trainer_image,
    gpu=f"{GPU_TYPE}:{GRPO_TRAINER_GPUS}",
    volumes={STORE: store},
    secrets=[_env_secret("WHITECIRCLE_API_KEY")],
    timeout=24 * 3600,
    retries=0,  # a failed trainer ends the run; env_grpo's poll loop never sees a silent second attempt
)
def grpo_trainer(config: str, model_dir: str, server_url: str, token: str, output_dir: str, overrides: str) -> int:
    """``env_grpo``'s trainer, started while its rollout server loads: registers this container's adapter tunnel with
    the server's relay (retried until the relay answers), then runs ``halo launch grpo/environmental``, whose preflight
    waits up to SERVER_BOOT_TIMEOUT_S for the server; returns its exit code."""
    done = threading.Event()
    threading.Thread(target=_watch_trainer_container, args=(done,), daemon=True).start()
    try:
        with _trainer_heartbeat(token) as trainer_url:
            registration = urllib.request.Request(
                f"{server_url}/relay/trainer",
                data=json.dumps({"url": trainer_url}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            deadline = time.time() + SERVER_BOOT_TIMEOUT_S
            while True:
                try:
                    urllib.request.urlopen(registration, timeout=60).close()
                    break
                except OSError:
                    if time.time() > deadline:
                        raise
                    time.sleep(10)
            code = _stream(
                [
                    "halo",
                    "launch",
                    "grpo/environmental",
                    config,
                    "--nproc",
                    str(GRPO_TRAINER_GPUS),
                    f"--model_name_or_path={model_dir}",
                    f"--expert_parallel_size={GRPO_TRAINER_GPUS}",
                    f"--rollout_adapter_dir={ADAPTER_DIR}",
                    f"--rollout_server_url={server_url}",
                    f"--rollout_connection_timeout={SERVER_BOOT_TIMEOUT_S}",
                    f"--output_dir={output_dir}",
                    "--report_to=none",
                    *overrides.split(),
                ],
                env=GRPO_TRAINER_ENV,
            )
    finally:
        done.set()
        store.commit()
    return code


@app.function(
    image=trainer_image,
    volumes={STORE: store},
    secrets=[_env_secret("WHITECIRCLE_API_KEY")],
    cpu=4,
    memory=16384,
    timeout=24 * 3600,
    nonpreemptible=True,  # a preempted orchestrator restarts the run from step 0 under a fresh budget
    retries=0,  # Modal's default, stated: a failed orchestrator is never re-run with the same input
)
def env_grpo(
    config: str,
    run_name: str,
    model_dir: str = f"{STORE}/models/Inkling-2-Small",
    server_gpus: int = RL_GPUS,
    max_lora_rank: int = 16,
    lora_target_modules: str = "qkvr wo_ud",
    overrides: str = "",
    server_hours: float = 12.0,
    max_usd: float = 0.0,
) -> dict:
    """Environmental GRPO: the rollout server in a Sandbox on GPUs of its own for at most ``server_hours``, and
    ``grpo_trainer`` on GRPO_TRAINER_GPUS more, spawned TRAINER_START_DELAY_S into the server's load (or once it
    answers, if sooner), the policy's adapters handed over by ``adapter_relay.py``. This CPU container holds no GPU.
    The trainer is stopped once the run's all-in estimate would pass ``max_usd`` (0: no cap) or a file appears at
    ``control/<run_name>.stop`` on the Volume. The adapter export takes the run's final adapter, else the latest complete
    checkpoint the Volume holds, and runs here after the trainer's GPUs are released. However the run ends, the code-execution Sandboxes that started
    during it are terminated, so one GRPO run at a time may run per workspace."""
    _reject_unfilled_reward_terms(config)
    started = time.time()
    token = secrets.token_urlsafe(24)
    sandbox, call = None, None
    output_dir = f"{STORE}/checkpoints/{run_name}"
    stop_file = Path(STORE) / "control" / f"{run_name}.stop"
    usd_per_gpu_s = USD_ALL_IN_PER_GPU_HOUR[GPU_TYPE] / 3600
    code, stopped = None, None
    code_app, earlier_code_sandboxes = _code_sandboxes()
    try:
        sandbox, server_url = _create_server(
            model_dir, server_gpus, max_lora_rank, lora_target_modules, "", token, server_hours
        )
        sys.stdout.write(f"rollout server Sandbox {sandbox.object_id}\n")
        health = f"{server_url}/health"
        with contextlib.suppress(TimeoutError):
            _wait_healthy(sandbox, health, timeout_s=TRAINER_START_DELAY_S)
        call = grpo_trainer.spawn(config, model_dir, server_url, token, output_dir, overrides)
        # Timed from here, so the trainer's container start, which bills, counts against its GPUs.
        spawned = time.time() - started
        sys.stdout.write(f"trainer call {call.object_id} at {spawned:.0f} s\n")
        sys.stdout.flush()
        _wait_healthy(sandbox, health, timeout_s=max(SERVER_BOOT_TIMEOUT_S - spawned, 0))
        server_ready = time.time() - started
        sys.stdout.write(f"rollout server answered at {server_ready:.0f} s\n")
        sys.stdout.flush()
        while code is None and stopped is None:
            try:
                code = call.get(timeout=WATCH_INTERVAL_S)
            except TimeoutError:
                # Priced a poll and a teardown ahead, so the stop lands before the cap rather than after it.
                ahead = time.time() + 3 * WATCH_INTERVAL_S
                spent = usd_per_gpu_s * (
                    server_gpus * (ahead - started) + GRPO_TRAINER_GPUS * (ahead - started - spawned)
                )
                store.reload()
                if max_usd > 0 and spent >= max_usd:
                    stopped = f"budget: ${spent:.2f} of ${max_usd:.2f}"
                elif stop_file.exists():
                    stopped = "stop file"
        if stopped is not None:
            sys.stdout.write(f"stopping the trainer ({stopped})\n")
    finally:
        try:
            if call is not None and code is None:
                call.cancel(terminate_containers=True)
                _await_cancelled(call, timeout_s=4 * WATCH_INTERVAL_S)
        finally:
            trainer_wall = time.time() - started - spawned if call is not None else 0.0
            if sandbox is not None:
                sandbox.terminate()
        try:
            ended = _end_code_sandboxes(code_app, earlier_code_sandboxes)
        except Exception as exc:  # noqa: BLE001 - the run's own outcome, or its error, is what this call returns
            ended = f"listing failed: {type(exc).__name__}"
        sys.stdout.write(f"code-execution Sandboxes ended: {ended}\n")
    server_wall = time.time() - started
    store.reload()
    # A trainer that crashed after a checkpoint still leaves an adapter to export.
    exported = _export_adapter(output_dir, run_name)
    record = _telemetry(
        run_name,
        "env_grpo",
        GRPO_TRAINER_GPUS + server_gpus,
        started,
        {
            "returncode": code,
            "stopped": stopped,
            "output_dir": output_dir,
            "trainer_spawned_s": round(spawned, 1),
            "server_ready_s": round(server_ready, 1),
            "trainer_wall_s": round(trainer_wall, 1),
            "code_sandboxes_ended": ended,
            "checkpoints": sorted(p.parent.name for p in Path(output_dir).glob("checkpoint-*/trainer_state.json")),
            **exported,
        },
        gpu_seconds=server_gpus * server_wall + GRPO_TRAINER_GPUS * trainer_wall,
    )
    return record if stopped is not None else _require_success(record)


# Not preemptible: a restart reruns the whole split against a new server, and the trajectories are written at the end.
@app.function(
    image=trainer_image,
    volumes={STORE: store},
    cpu=8,
    memory=16384,
    timeout=8 * 3600,
    nonpreemptible=True,
    retries=0,
)
def evaluate(
    run_name: str,
    dataset: str = f"{STORE}/datasets/sql-agent-seed0/eval.jsonl",
    adapter: str = "",
    model_dir: str = f"{STORE}/models/Inkling-2-Small",
    server_gpus: int = RL_GPUS,
    max_lora_rank: int = 16,
    lora_target_modules: str = "qkvr wo_ud",
    num_samples: int = 1,
    temperature: float = 1.0,
    max_tokens: int = 2048,
    env_kwargs: str = '{"sandbox_backend": "modal"}',
    server_hours: float = 4.0,
    max_turns: int = 0,
    skip_ids_from: str = "",
) -> dict:
    """Run the held-out split through ``eval_env.py`` against the base, or the base plus one exported engine adapter
    (``adapter``: a directory on the Volume), served in a Sandbox for at most ``server_hours``; writes results and
    trajectories to the Volume. ``max_turns`` 0 keeps the environment's own cap; ``skip_ids_from`` (trajectory files
    on the Volume, space-separated) leaves out the rows an earlier shard of this eval ran, so
    ``score_sql_agent_eval.py`` merges the shards into one report."""
    started = time.time()
    token = secrets.token_urlsafe(24)
    served = f"--lora-modules {run_name}={adapter}" if adapter else ""
    out = Path(STORE) / "evals" / run_name
    out.mkdir(parents=True, exist_ok=True)
    sandbox = None
    with _trainer_heartbeat(token) as heartbeat:
        try:
            sandbox, server_url = _start_server(
                model_dir,
                server_gpus,
                max_lora_rank,
                lora_target_modules,
                heartbeat,
                token,
                server_hours,
                extra=served,
            )
            code = _stream(
                [
                    "python",
                    "scripts/environments/inference/eval_env.py",
                    "--env_type",
                    "sql_agent",
                    "--dataset",
                    dataset,
                    "--split",
                    "train",
                    "--context_fields",
                    "db_sql",
                    "policy",
                    "audit_spec",
                    "attack_type",
                    "domain",
                    "--id_field",
                    "task_id",
                    "--group_by",
                    "attack_type",
                    "--env_kwargs",
                    env_kwargs,
                    "--num_examples",
                    "0",
                    "--base_url",
                    f"{server_url}/v1",
                    "--model",
                    run_name if adapter else model_dir,
                    "--num_samples",
                    str(num_samples),
                    "--temperature",
                    str(temperature),
                    "--max_tokens",
                    str(max_tokens),
                    "--output_path",
                    str(out / "results.json"),
                    "--save_trajectories",
                    str(out / "trajectories.jsonl"),
                    *(["--max_turns", str(max_turns)] if max_turns else []),
                    *(["--skip_ids_from", *skip_ids_from.split()] if skip_ids_from else []),
                ]
            )
        finally:
            if sandbox is not None:
                sandbox.terminate()
            store.commit()
    return _require_success(
        _telemetry(f"eval-{run_name}", "evaluate", server_gpus, started, {"returncode": code, "output": str(out)})
    )


@app.function(image=trainer_image, gpu=f"{GPU_TYPE}:{RL_GPUS}", volumes={STORE: store}, timeout=4 * 3600)
def benchmark(
    row: str = "inkling2-small-sft-lora-ep4", point: str = "4096x1", nproc: int = RL_GPUS, tag: str = "head"
) -> dict:
    """One ``compare.py measure`` launch of this tree at one point of a reference row; its result line is returned.
    The container has ``RL_GPUS`` GPUs unless ``bench --gpus`` resized it; a row runs only at its own ``nproc``
    (inkling2-small-sft-lora-ep4 is a 4-GPU row). ``tag`` keeps each tree's data and result under its own root, as two
    trees measured one after another need."""
    started = time.time()
    _use_linux_default_port_range()
    root = f"{STORE}/reference/{tag}"
    out = f"{root}/measure/{row}/{point}"
    output = _run(
        [
            "python",
            "scripts/benchmarks/reference/compare.py",
            "measure",
            row,
            "--point",
            point,
            "--root",
            root,
            "--out",
            out,
        ],
        check=False,
    )
    store.commit()
    result = output.strip().splitlines()[-1] if output.strip() else ""
    return _telemetry(f"benchmark-{tag}-{row}-{point}", "benchmark", nproc, started, {"result": result, "output": out})


@app.function(image=trainer_image, gpu=f"{GPU_TYPE}:{RL_GPUS}", volumes={STORE: store}, timeout=2 * 3600)
def profile(
    config: str,
    run_name: str,
    model_dir: str = f"{STORE}/models/Inkling-2-Small",
    nproc: int = RL_GPUS,
    steps: int = 10,
    overrides: str = "",
) -> dict:
    """A short SFT run of ``config`` at EP ``nproc`` under the torch profiler (steps 6-8 traced, a CUDA memory snapshot
    over them, every rank), writing traces under ``profiles/<run_name>`` on the Volume for ``benchmarks/baseline.json``;
    nothing is saved but the traces and the run's log."""
    started = time.time()
    trace_dir = f"{STORE}/profiles/{run_name}"
    code = _stream(
        [
            "halo",
            "launch",
            "sft",
            config,
            "--nproc",
            str(nproc),
            f"--model_name_or_path={model_dir}",
            f"--expert_parallel_size={nproc}",
            f"--output_dir={trace_dir}/run",
            f"--max_steps={steps}",
            "--save_strategy=no",
            "--eval_strategy=no",
            "--logging_steps=1",
            "--report_to=none",
            "--enable_torch_profiler=true",
            f"--profiler_output_dir={trace_dir}",
            "--profiler_ranks=all",
            "--profiler_record_memory_snapshot=true",
            *overrides.split(),
        ]
    )
    store.commit()
    return _require_success(
        _telemetry(f"profile-{run_name}", "profile", nproc, started, {"returncode": code, "output": trace_dir})
    )


@app.function(image=trainer_image, gpu=f"{GPU_TYPE}:{RL_GPUS}", volumes={STORE: store}, timeout=2 * 3600)
def timing(
    config: str,
    run_name: str,
    model_dir: str = f"{STORE}/models/Inkling-2-Small",
    nproc: int = RL_GPUS,
    steps: int = 50,
    overrides: str = "",
) -> dict:
    """A short SFT run of ``config`` at EP ``nproc`` with no profiler and nothing saved: one micro-batch per step, and
    every step's loss, grad norm, step time, tokens/s/GPU and peak memory in the log (``enable_efficiency_metrics``),
    for an A/B of a systems change against the same steps."""
    started = time.time()
    code = _stream(
        [
            "halo",
            "launch",
            "sft",
            config,
            "--nproc",
            str(nproc),
            f"--model_name_or_path={model_dir}",
            f"--expert_parallel_size={nproc}",
            f"--output_dir={STORE}/timing/{run_name}",
            f"--max_steps={steps}",
            "--gradient_accumulation_steps=1",
            "--save_strategy=no",
            "--eval_strategy=no",
            "--logging_steps=1",
            "--report_to=none",
            "--enable_efficiency_metrics=true",
            *overrides.split(),
        ]
    )
    return _require_success(_telemetry(f"timing-{run_name}", "timing", nproc, started, {"returncode": code}))


@app.function(image=trainer_image, gpu=f"{GPU_TYPE}:1", volumes={STORE: store}, timeout=1800)
def gpu_script(script: str, args: str = "") -> dict:
    """``python <script> <args>`` from the checkout on one GPU, for a kernel microbenchmark."""
    started = time.time()
    code = _stream(["python", script, *args.split()])
    return _require_success(
        _telemetry(f"gpu-script-{Path(script).stem}", "gpu_script", 1, started, {"returncode": code})
    )


@app.local_entrypoint()
def bench(
    row: str = "inkling2-small-sft-lora-ep4", point: str = "4096x1", gpus: int = RL_GPUS, tag: str = "head"
) -> None:
    """``modal run halo_modal.py::bench --gpus 4`` resizes ``benchmark``'s container; the default is ``RL_GPUS``."""
    sys.stdout.write(
        json.dumps(benchmark.with_options(gpu=f"{GPU_TYPE}:{gpus}").remote(row, point, gpus, tag), indent=2) + "\n"
    )


if __name__ == "__main__":
    sys.stdout.write(f"Modal workspace {WORKSPACE} matches HALO_MODAL_WORKSPACE\n")

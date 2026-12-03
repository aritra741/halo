"""A SandboxFusion-compatible ``/run_code`` service for Halo's ``remote`` sandbox backend, deployed as its own Modal app.

The ``sql_agent`` environment runs model-written SQL through a runner program, and that program must never run where
the trainer's secrets live. This service runs it in a separate CPU container that holds no secret, no checkout and no
Volume: each request gets a fresh working directory, an unprivileged uid, a scrubbed environment, CPU, memory, file
and process limits, and its wall-clock limit. Python only, the one language the runner needs.

    modal deploy launcher-configs/modal/sandbox_service.py      # prints the endpoint URL
    sandbox_url: https://<endpoint>/<HALO_SANDBOX_TOKEN>         # environment_kwargs, with sandbox_backend: remote

The URL path carries a random token, read from the ``halo-sandbox-token`` Modal secret, since the endpoint is public.
"""

import asyncio
import os
import resource
import subprocess
import tempfile
from pathlib import Path

import modal

APP_NAME = "halo-sql-sandbox"
NOBODY = 65534
MEMORY_LIMIT_BYTES = 1 << 30
OUTPUT_LIMIT_BYTES = 1 << 20
MAX_RUN_TIMEOUT_S = 60

app = modal.App(APP_NAME)
image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]>=0.115")


def _limit_child() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.setsid()
    os.setgid(NOBODY)
    os.setuid(NOBODY)


def run_python(code: str, stdin: str, files: dict[str, str], timeout: float) -> dict:
    """One SandboxFusion ``/run_code`` reply for ``code`` run with ``files`` in a fresh directory."""
    with tempfile.TemporaryDirectory() as workdir:
        root = Path(workdir)
        for name, content in {**files, "main.py": code}.items():
            path = (root / name).resolve()
            if root.resolve() not in path.parents:
                return {"status": "SandboxError", "message": f"unsafe file path {name!r}", "run_result": {}}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        os.chown(workdir, NOBODY, NOBODY)
        try:
            done = subprocess.run(
                ["python3", "-I", "main.py"],
                input=stdin.encode(),
                capture_output=True,
                cwd=workdir,
                env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": workdir, "LANG": "C.UTF-8"},
                timeout=timeout,
                preexec_fn=_limit_child,
            )
        except subprocess.TimeoutExpired as expired:
            return {
                "status": "Failed",
                "message": "",
                "run_result": {
                    "status": "TimeLimitExceeded",
                    "return_code": None,
                    "stdout": (expired.stdout or b"")[:OUTPUT_LIMIT_BYTES].decode(errors="replace"),
                    "stderr": (expired.stderr or b"")[:OUTPUT_LIMIT_BYTES].decode(errors="replace"),
                },
            }
    return {
        "status": "Success" if done.returncode == 0 else "Failed",
        "message": "",
        "run_result": {
            "status": "Finished",
            "return_code": done.returncode,
            "stdout": done.stdout[:OUTPUT_LIMIT_BYTES].decode(errors="replace"),
            "stderr": done.stderr[:OUTPUT_LIMIT_BYTES].decode(errors="replace"),
        },
    }


@app.function(image=image, secrets=[modal.Secret.from_name("halo-sandbox-token")], cpu=4, memory=8192, timeout=3600)
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def service():
    from fastapi import FastAPI, HTTPException, Request  # noqa: PLC0415 — exists only in the service image

    token = os.environ["HALO_SANDBOX_TOKEN"]
    api = FastAPI()

    @api.post("/{path_token}/run_code")
    async def run_code(path_token: str, request: Request) -> dict:
        if path_token != token:
            raise HTTPException(status_code=404)
        payload = await request.json()
        if payload.get("language", "python") != "python":
            return {"status": "SandboxError", "message": "this service runs python only", "run_result": {}}
        timeout = min(float(payload.get("run_timeout", 15)), MAX_RUN_TIMEOUT_S)
        files = payload.get("files") or {}
        return await asyncio.to_thread(run_python, payload["code"], payload.get("stdin", ""), files, timeout)

    return api

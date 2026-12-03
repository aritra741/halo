"""Adapter sync between two Modal containers that share no directory.

Halo's vLLM adapter sync writes each policy version as a PEFT directory under ``rollout_adapter_dir`` and asks the
server to load it from that path, so the trainer and the server must see one directory. Modal Volumes are not a live
shared filesystem, so two processes stand in for the mount:

    serve-adapters   in the trainer container: streams one version directory as a tar to a caller holding the token.
    relay            in the vLLM container: a reverse proxy in front of vLLM; on POST /v1/load_lora_adapter it pulls
                     the named version from the trainer into the same absolute path, then forwards the request, and
                     once vLLM accepts POST /v1/unload_lora_adapter it removes that version's copy, as the trainer
                     removes its own.

Every other request passes through unchanged. Both ends sit behind a per-run random token in the URL path, since
Modal tunnels are reachable from the internet. Standard library plus aiohttp, which both Halo images ship.
"""

import argparse
import asyncio
import contextlib
import json
import os
import shutil
import tarfile
import tempfile
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, web

VERSION_PREFIX = "halo-adapter-"
SESSION = web.AppKey("session", ClientSession)
HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


def _version_dir(root: Path, version: str) -> Path:
    """The version's directory directly under ``root``; raises ``ValueError`` on anything else."""
    if not version.startswith(VERSION_PREFIX) or "/" in version or version in (".", ".."):
        raise ValueError(f"not an adapter version name: {version!r}")
    return root / version


# --- trainer side ----------------------------------------------------------------------------------------------------


def serve_adapters(root: Path, token: str, port: int) -> ThreadingHTTPServer:
    """Serve ``GET /<token>/adapter/<version>.tar`` from ``root`` on a daemon thread; returns the server."""
    prefix = f"/{token}/adapter/"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 — http.server's handler name
            if not (self.path.startswith(prefix) and self.path.endswith(".tar")):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                directory = _version_dir(root, self.path[len(prefix) : -len(".tar")])
            except ValueError:
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            if not directory.is_dir():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-tar")
            self.end_headers()
            with tarfile.open(fileobj=self.wfile, mode="w|") as archive:
                archive.add(directory, arcname=directory.name)

        def log_message(self, *_args):
            return

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# --- vLLM side -------------------------------------------------------------------------------------------------------


async def _pull_version(session, trainer_url: str, token: str, root: Path, lora_path: str) -> None:
    target = Path(lora_path)
    if target.parent != root:
        raise ValueError(f"lora_path {lora_path!r} is not directly under the adapter directory {root}")
    _version_dir(root, target.name)
    if target.is_dir():
        return
    stage = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=root))
    try:
        archive_path = stage / "version.tar"
        async with session.get(f"{trainer_url}/{token}/adapter/{target.name}.tar") as response:
            response.raise_for_status()
            with archive_path.open("wb") as handle:
                async for chunk in response.content.iter_chunked(1 << 20):
                    handle.write(chunk)
        with tarfile.open(archive_path) as archive:
            archive.extractall(stage, filter="data")
        os.chmod(stage / target.name, 0o755)
        os.replace(stage / target.name, target)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def build_relay(upstream: str, trainer_url: str, token: str, root: Path):
    """The aiohttp application: everything under ``/<token>/`` is proxied to ``upstream``."""
    prefix = f"/{token}/"

    async def on_startup(app):
        app[SESSION] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=30))

    async def on_cleanup(app):
        await app[SESSION].close()

    async def proxy(request: web.Request) -> web.StreamResponse:
        if not request.path.startswith(prefix):
            raise web.HTTPNotFound()
        rest = request.path_qs[len(prefix) :]
        body = await request.read()
        session = request.app[SESSION]
        route = rest.split("?")[0] if request.method == "POST" else None
        if route == "v1/load_lora_adapter":
            try:
                await _pull_version(session, trainer_url, token, root, json.loads(body)["lora_path"])
            except Exception as exc:  # the trainer reads the refusal as a failed load and names the mount
                return web.json_response({"error": f"adapter relay could not fetch the version: {exc}"}, status=400)
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
        async with session.request(request.method, f"{upstream}/{rest}", data=body, headers=headers) as upstream_reply:
            reply = web.StreamResponse(
                status=upstream_reply.status,
                headers={k: v for k, v in upstream_reply.headers.items() if k.lower() not in HOP_BY_HOP},
            )
            await reply.prepare(request)
            async for chunk in upstream_reply.content.iter_any():
                await reply.write(chunk)
            await reply.write_eof()
        if route == "v1/unload_lora_adapter" and upstream_reply.status < 300:
            # Each version is 4.8 GB on Inkling-2-Small's expert recipe, so a run must not keep every one it loaded.
            with contextlib.suppress(ValueError, KeyError, json.JSONDecodeError):
                shutil.rmtree(_version_dir(root, json.loads(body)["lora_name"]), ignore_errors=True)
        return reply

    app = web.Application(client_max_size=1 << 30)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", proxy)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    relay = sub.add_parser("relay")
    relay.add_argument("--upstream", required=True, help="vLLM's own URL, e.g. http://127.0.0.1:8001")
    relay.add_argument("--trainer_url", required=True, help="the trainer's serve-adapters URL")
    relay.add_argument("--adapter_dir", type=Path, required=True)
    relay.add_argument("--port", type=int, default=8000)
    serve = sub.add_parser("serve-adapters")
    serve.add_argument("--adapter_dir", type=Path, required=True)
    serve.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()
    token = os.environ["HALO_RELAY_TOKEN"]
    args.adapter_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "serve-adapters":
        serve_adapters(args.adapter_dir, token, args.port)
        threading.Event().wait()
    else:
        app = build_relay(args.upstream.rstrip("/"), args.trainer_url.rstrip("/"), token, args.adapter_dir)
        web.run_app(app, host="0.0.0.0", port=args.port, print=None, loop=asyncio.new_event_loop())


if __name__ == "__main__":
    main()

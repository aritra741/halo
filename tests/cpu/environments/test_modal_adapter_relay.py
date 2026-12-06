"""The Modal adapter relay stands in for the directory a vLLM adapter sync shares: a load request through the relay
finds the version's files at the requested path, byte for byte, before vLLM sees it, and an accepted unload removes
them; its watchdog returns once the trainer stops answering, and exits when no trainer registers in time; a relay started
without the trainer's URL refuses loads until the trainer registers; a wrong token, a path outside the adapter directory and a name that is no adapter version are refused before
anything is fetched."""

import asyncio
import json

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from tests.common.ports import free_port
from tests.common.repo import load_script_module

relay = load_script_module("launcher-configs/modal/adapter_relay.py", "modal_adapter_relay")
TOKEN = "t0ken"


async def _exercise(trainer_root, server_root, requests):
    seen = []

    async def load(request):
        body = await request.json()
        path = server_root / body["lora_name"]
        seen.append({p.name: p.read_bytes() for p in path.iterdir()} if path.is_dir() else None)
        return web.json_response({"loaded": body["lora_name"]})

    async def unload(request):
        body = await request.json()
        refused = body["lora_name"] == "halo-adapter-2"  # vLLM refuses an unload of a version a request still holds
        return web.json_response({"unloaded": body["lora_name"]}, status=409 if refused else 200)

    upstream = web.Application()
    upstream.router.add_post("/v1/load_lora_adapter", load)
    upstream.router.add_post("/v1/unload_lora_adapter", unload)
    files = relay.serve_adapters(trainer_root, TOKEN, free_port())
    trainer_url = f"http://127.0.0.1:{files.server_address[1]}"
    replies = []
    try:
        async with TestServer(upstream) as vllm:
            app = relay.build_relay(str(vllm.make_url("")).rstrip("/"), trainer_url, TOKEN, server_root)
            async with TestServer(app) as front, ClientSession() as client:
                for path, body in requests:
                    async with client.post(front.make_url(path), json=body) as reply:
                        replies.append((reply.status, await reply.text()))
    finally:
        files.shutdown()
    return replies, seen


def test_a_load_through_the_relay_finds_the_version_where_it_asked(tmp_path):
    trainer_root, server_root = tmp_path / "trainer", tmp_path / "server"
    version = trainer_root / "halo-adapter-3"
    version.mkdir(parents=True)
    server_root.mkdir()
    files = {"adapter_config.json": b'{"r": 8}', "adapter_model.safetensors": bytes(range(256)) * 64}
    for name, content in files.items():
        (version / name).write_bytes(content)

    body = {"lora_name": "halo-adapter-3", "lora_path": str(server_root / "halo-adapter-3")}
    replies, seen = asyncio.run(_exercise(trainer_root, server_root, [(f"/{TOKEN}/v1/load_lora_adapter", body)]))

    assert replies[0][0] == 200 and json.loads(replies[0][1]) == {"loaded": "halo-adapter-3"}
    assert seen == [files], "vLLM must find the version's exact files at the path the trainer named"


def test_an_accepted_unload_removes_the_version_and_a_refused_one_keeps_it(tmp_path):
    trainer_root, server_root = tmp_path / "trainer", tmp_path / "server"
    for name in ("halo-adapter-1", "halo-adapter-2"):
        (trainer_root / name).mkdir(parents=True)
        (trainer_root / name / "adapter_config.json").write_text("{}")
    server_root.mkdir()
    load = f"/{TOKEN}/v1/load_lora_adapter"
    requests = [
        (load, {"lora_name": name, "lora_path": str(server_root / name)})
        for name in ("halo-adapter-1", "halo-adapter-2")
    ]
    requests += [
        (f"/{TOKEN}/v1/unload_lora_adapter", {"lora_name": name}) for name in ("halo-adapter-1", "halo-adapter-2")
    ]
    replies, _ = asyncio.run(_exercise(trainer_root, server_root, requests))

    assert [status for status, _ in replies] == [200, 200, 200, 409]
    assert sorted(p.name for p in server_root.iterdir()) == ["halo-adapter-2"], "only the unloaded version leaves"


def test_the_watchdog_waits_while_the_trainer_answers_and_returns_once_it_stops(tmp_path):
    """The server Sandbox's command waits on the relay, so this return is what ends a Sandbox an exited trainer left."""
    files = relay.serve_adapters(tmp_path, TOKEN, free_port())
    trainer_url = f"http://127.0.0.1:{files.server_address[1]}"

    async def watch():
        async with ClientSession() as session:
            watcher = asyncio.create_task(
                relay.watch_trainer(session, trainer_url, TOKEN, grace_s=0.6, interval_s=0.1)
            )
            await asyncio.sleep(1.5)
            alive_while_answered = not watcher.done()
            files.shutdown()
            files.server_close()
            await asyncio.wait_for(watcher, timeout=5)
            return alive_while_answered

    assert asyncio.run(watch()), "the watchdog must not fire while the trainer answers"


def test_a_relay_started_without_a_trainer_refuses_loads_until_one_registers(tmp_path):
    """The GRPO server loads before its trainer's GPUs are held, so the trainer's URL arrives by registration."""
    trainer_root, server_root = tmp_path / "trainer", tmp_path / "server"
    (trainer_root / "halo-adapter-1").mkdir(parents=True)
    (trainer_root / "halo-adapter-1" / "adapter_config.json").write_text('{"r": 16}')
    server_root.mkdir()
    files = relay.serve_adapters(trainer_root, TOKEN, free_port())
    trainer_url = f"http://127.0.0.1:{files.server_address[1]}"
    load = {"lora_name": "halo-adapter-1", "lora_path": str(server_root / "halo-adapter-1")}

    async def run():
        upstream = web.Application()
        upstream.router.add_post("/v1/load_lora_adapter", lambda request: web.json_response({}))
        replies = []
        async with TestServer(upstream) as vllm:
            app = relay.build_relay(str(vllm.make_url("")).rstrip("/"), "", TOKEN, server_root)
            async with TestServer(app) as front, ClientSession() as client:
                for path, body in [
                    (f"/{TOKEN}/v1/load_lora_adapter", load),
                    (f"/{TOKEN}/relay/trainer", {"url": "not-a-url"}),
                    (f"/{TOKEN}/relay/trainer", {"url": trainer_url}),
                    (f"/{TOKEN}/v1/load_lora_adapter", load),
                ]:
                    async with client.post(front.make_url(path), json=body) as reply:
                        replies.append((reply.status, await reply.text()))
        return replies

    try:
        replies = asyncio.run(run())
    finally:
        files.shutdown()
    assert [status for status, _ in replies] == [400, 400, 200, 200]
    assert "no trainer has registered" in replies[0][1]
    assert (server_root / "halo-adapter-1" / "adapter_config.json").read_text() == '{"r": 16}'


def test_the_watchdog_exits_when_no_trainer_registers_in_time(tmp_path, monkeypatch):
    """A server whose launcher died before starting the trainer must not hold its GPUs until its own timeout."""
    reasons = []

    class _Exited(Exception):
        pass

    def fake_exit(reason):
        reasons.append(reason)
        raise _Exited

    monkeypatch.setattr(relay, "_exit", fake_exit)

    async def run():
        app = relay.build_relay("http://127.0.0.1:1", "", TOKEN, tmp_path, heartbeat_grace_s=60, trainer_wait_s=0.3)
        async with TestServer(app):
            await asyncio.sleep(1.0)

    asyncio.run(run())
    assert reasons == ["no trainer registered within 0 s"]


@pytest.mark.parametrize(
    ("path", "lora_path", "status"),
    [
        ("/wrong/v1/load_lora_adapter", "{server}/halo-adapter-1", 404),
        (f"/{TOKEN}/v1/load_lora_adapter", "{tmp}/elsewhere/halo-adapter-1", 400),
        (f"/{TOKEN}/v1/load_lora_adapter", "{server}/not-an-adapter", 400),
    ],
)
def test_refused_requests_fetch_nothing(tmp_path, path, lora_path, status):
    trainer_root, server_root = tmp_path / "trainer", tmp_path / "server"
    (trainer_root / "halo-adapter-1").mkdir(parents=True)
    server_root.mkdir()
    body = {"lora_name": "halo-adapter-1", "lora_path": lora_path.format(server=server_root, tmp=tmp_path)}
    replies, seen = asyncio.run(_exercise(trainer_root, server_root, [(path, body)]))
    assert replies[0][0] == status
    assert seen == [] and not any(server_root.iterdir())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

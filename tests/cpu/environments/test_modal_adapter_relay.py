"""The Modal adapter relay stands in for the directory a vLLM adapter sync shares: a load request through the relay
finds the version's files at the requested path, byte for byte, before vLLM sees it; a wrong token, a path outside
the adapter directory and a name that is no adapter version are refused before anything is fetched."""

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

    upstream = web.Application()
    upstream.router.add_post("/v1/load_lora_adapter", load)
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

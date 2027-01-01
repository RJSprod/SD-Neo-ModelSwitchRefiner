"""A large answer written out and compressed off the server's loop (docs/28 §135)."""

from __future__ import annotations

import asyncio
import gzip
import json

import pytest

import mc_packed_answer as packed

LONG = {"ok": True, "jobs": [{"id": f"j{n}", "prompt": "a caf\u00e9 in the rain"} for n in range(400)]}


def test_a_large_answer_is_compressed_and_says_so():
    body, headers = packed.pack(LONG, "gzip, deflate, br")
    assert json.loads(gzip.decompress(body)) == LONG
    # Named, so that Forge's own compression leaves it alone.
    assert headers == {"Content-Encoding": "gzip", "Vary": "Accept-Encoding"}
    assert len(body) < len(json.dumps(LONG)) / 4


@pytest.mark.parametrize("payload, accepts", [(LONG, ""), (LONG, "br"), ({"ok": True}, "gzip")])
def test_a_small_one_or_one_the_page_cannot_read_compressed_goes_as_it_is(payload, accepts):
    body, headers = packed.pack(payload, accepts)
    assert json.loads(body) == payload and headers == {}


def test_it_is_written_off_the_loop_and_reaches_a_page_behind_forge_s_middleware():
    pytest.importorskip("starlette")
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.middleware.gzip import GZipMiddleware
    from starlette.routing import Route

    offloaded = []

    async def offload(call, *args):
        offloaded.append(call)
        return call(*args)

    async def route(request):
        return await packed.answer(request, offload, LONG, 200, {"Cache-Control": "no-store"})

    app = Starlette(routes=[Route("/", route)], middleware=[Middleware(GZipMiddleware, minimum_size=1000)])
    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {"type": "http", "method": "GET", "path": "/", "query_string": b"", "http_version": "1.1",
             "headers": [(b"accept-encoding", b"gzip")], "scheme": "http", "server": ("x", 80), "root_path": ""}
    asyncio.run(app(scope, receive, send))
    headers = {name.decode().lower(): value.decode() for name, value in sent[0]["headers"]}
    body = b"".join(message.get("body", b"") for message in sent[1:])
    # Compressed once, not again over that.
    assert json.loads(gzip.decompress(body)) == LONG
    assert headers["content-encoding"] == "gzip" and headers["cache-control"] == "no-store"
    assert headers["content-length"] == str(len(body)) and offloaded == [packed.pack]

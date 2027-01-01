"""A large JSON answer written and compressed off the server's one loop (docs/28 §135).

Forge puts Starlette's ``GZipMiddleware`` on every answer: at level 9, on the event loop,
after the answer itself was written out as JSON there. A long thread's snapshot is over a
megabyte, read again twice for every picture that is made, and its jobs are asked after
every two seconds while one is: for as long as each took, the server answered nothing else
-- no picture, no progress, no press. Written and compressed here on a worker thread, at a
level that gives the same size to a percent in a quarter of the time, and named as
compressed, which that middleware leaves alone (``mc_screen_copy.AS_IT_IS`` is its other
half).
"""

from __future__ import annotations

import gzip
import json

LEVEL = 5
LEAST = 4096
"""Under this many bytes an answer goes as it is: the middleware's own work is nothing."""


def pack(payload, accepts: str = "") -> tuple:
    """``(body, headers)`` for ``payload``, compressed where the page ``accepts`` it."""
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(body) < LEAST or "gzip" not in str(accepts or "").lower():
        return body, {}
    return gzip.compress(body, LEVEL, mtime=0), {"Content-Encoding": "gzip", "Vary": "Accept-Encoding"}


async def answer(request, offload, payload, status: int = 200, headers: dict | None = None):
    """A response of ``payload``; ``offload(call, *args)`` runs a call off the loop."""
    from starlette.responses import Response

    body, packed = await offload(pack, payload, request.headers.get("accept-encoding") or "")
    return Response(content=body, status_code=status, media_type="application/json",
                    headers={**(headers or {}), **packed})

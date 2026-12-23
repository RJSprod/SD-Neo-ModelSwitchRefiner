"""Runtime components this extension pins beyond the vendored release manifest.

``prompt_master/release-manifest.json`` is part of a byte-identical vendored
tree -- ``prompt_master/VENDORED_FROM.txt`` says so, and says where changes
belong instead: in the ``mc_llm_*`` modules layered on top. This is that
module for runtime archives. It pins the llama.cpp builds this extension
starts, in the same shape the manifest uses (``Component``, with an HTTPS URL,
a SHA-256 and a version), so the same verified downloader and the same atomic
extractor install them and nothing downstream can tell the two sources apart.

Every family is pinned here: CUDA 12.4 and CUDA 13 for the NVIDIA cards, each
with the cudart archive llama.cpp publishes beside it, the processor's build,
and the SYCL build for Intel graphics, which the vendored manifest has never
pinned at all. All of them come from one release, :data:`LLAMA_RELEASE`.
Keeping every family on one release is deliberate -- the flags this extension
probes for, the log lines it reads back and the verbosity scale it asks for are
all facts about a build, and a machine running two releases side by side would
be two sets of facts to keep straight.

The release is b13608 since 2026-12-23, for Muse Glimmer 1.5. b13007 loads that
model and never ends its thinking when asked not to think: it has no parser for
the template's own end of a thought (``<|eom|>``). b13586 does, and b13608 is the
first release after it whose own projection counts a separate draft model beside
the conversation, which ``mc_llm_runtime._ProjectionGuard`` reads. What the
extension uses was compared between the two (docs/07): every option it passes is
still there, and so are the saved cache's versions and the log lines it reads.

It was b13007 from 2026-12-06. Qwen4's architecture (``qwen4exp``)
first loads at b12971, and b13007 is the first release that also runs its
built-in draft model correctly and keeps a picture's place in a chat. The
vendored manifest still names b10621 for the CUDA and CPU families; the pins
here replace those (:func:`components`), and the four things that changed for
this extension between the two releases are each handled where they are read:
the CUDA 13 build is CUDA 13.5 rather than 13.3, ``--no-mmap`` became
``--load-mode none`` (``mc_llm_runtime.NO_MAPPING_FLAGS``), a saved prompt cache
is ``LLAMA_STATE_SEQ_VERSION`` 4 (``mc_llm_slot_cache``), and a continued
reply's opening is no longer repeated unless a request asks for it
(``mc_llm_thinking.request_fields``).

The other thing this module owns is *which* archives a device needs. The
vendored rule is "every non-CPU device wants a runtime archive and a cudart
archive beside it", which is true of every CUDA family and false of SYCL: the
SYCL zip carries its oneAPI runtime libraries inside it and has no companion.
So the choice is made by backend here, and the vendored rule is consulted only
for the devices it was written for.
"""

from __future__ import annotations

import logging

from prompt_master.provisioning.manifest import Component

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

LLAMA_RELEASE = "b13608"
"""The llama.cpp release every runtime family is pinned to. See the module docstring."""

SYCL_RUNTIME = "llama-runtime-sycl"
"""The component id, runtime-family marker and ``runtime_id`` of the SYCL build."""

_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE}/"


def _pinned(component_id: str, archive: str, size: int, sha256: str, version: str) -> Component:
    return Component(component_id=component_id, url=_BASE + archive,
                     destination=f"cache/downloads/{archive}", size=size, sha256=sha256,
                     version=f"{LLAMA_RELEASE}-{version}")


# Each figure below is the official release's archive, streamed through
# SHA-256 when it was pinned (2026-12-23): the size is the byte count that
# arrived, the hash what those bytes hashed to. The cudart 12.4 archive is the
# same file b10621 published -- its hash did not change -- and the CUDA 13
# build moved from 13.3 to 13.5 between the releases, so its archive names did.
COMPONENTS: dict[str, Component] = {
    component.component_id: component for component in (
        _pinned("llama-runtime-cuda12", f"llama-{LLAMA_RELEASE}-bin-win-cuda-12.4-x64.zip",
                407_655_127, "1dd9f4310613ed1cf2e8e0adfcb6b7ba1a03311b100015d898fd1406a6b6db7a",
                "cuda-12.4"),
        _pinned("llama-runtime-cuda12-cudart", "cudart-llama-bin-win-cuda-12.4-x64.zip",
                391_443_627, "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
                "cuda-12.4"),
        _pinned("llama-runtime-cuda13", f"llama-{LLAMA_RELEASE}-bin-win-cuda-13.5-x64.zip",
                239_891_611, "a0be591e0bc7f6b47152d774b7084eed8790313396606ea3c55b59b0490d76c1",
                "cuda-13.5"),
        _pinned("llama-runtime-cuda13-cudart", "cudart-llama-bin-win-cuda-13.5-x64.zip",
                426_314_199, "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
                "cuda-13.5"),
        _pinned("llama-runtime-cpu", f"llama-{LLAMA_RELEASE}-bin-win-cpu-x64.zip",
                27_750_890, "0ebd2c0d37b17218c520282cb0365f98d64b43ced0feee1c2ed56839f347a244",
                "cpu"),
        # The Intel build: llama-server.exe beside ggml-sycl.dll and the oneAPI
        # 2026.2 runtime it was built against (sycl9.dll where b10621 carried
        # sycl8.dll), and no cudart anything.
        _pinned(SYCL_RUNTIME, f"llama-{LLAMA_RELEASE}-bin-win-sycl-x64.zip",
                179_516_723, "895d74e5fbcc365d37f13ba1830bea8f9273f1b6a5e932a5acecc89660c5f3d4",
                "sycl"),
    )
}
"""Every runtime archive this extension installs, by component id."""


def archive_bytes(component_ids) -> int:
    """What downloading ``component_ids`` costs, from the sizes pinned above.

    Zero for an id this module does not pin, so a total is never inflated by a
    guess; what the Setup page says a device's build will cost is this sum.
    """
    return sum(int(COMPONENTS[key].size or 0) for key in component_ids if key in COMPONENTS)


def components() -> dict[str, Component]:
    """Every pinned component: the vendored manifest's, with this module's on top.

    This module wins a collision, deliberately, and only for what it pins: the
    llama.cpp archives. The vendored manifest still names b10621 for its CUDA
    and CPU families, and installing that beside a newer SYCL build is the
    two-sets-of-facts machine the module docstring rules out -- and a b10621
    build cannot load Qwen4 at all. The vendored manifest's other components
    (its own model and projector pins) are passed through untouched.
    """
    from prompt_master.provisioning.installer import load_components

    found = dict(load_components())
    for key, component in COMPONENTS.items():
        component.validate()
        found[key] = component
    return found


def runtime_component_id(device) -> str:
    """The runtime family ``device`` needs.

    SYCL for an Intel device, and the vendored rule -- pinned card, compute
    capability, model number -- for everything it was written for. Asked here
    rather than of the vendored function directly, because the vendored
    function has never heard of Intel and answers "cuda12" for anything it
    cannot place, which would record a CUDA build beside an Intel device and
    refuse ``--device SYCL0`` at every start.
    """
    import mc_llm_sycl

    if mc_llm_sycl.is_sycl_device(device):
        return SYCL_RUNTIME
    from prompt_master.inference.device_detection import runtime_component_id as vendored

    return vendored(device)


def runtime_component_ids(device) -> tuple[str, ...]:
    """The archives ``device`` needs, in download order.

    One for SYCL: the archive is self-contained. The vendored pairing of a
    runtime archive with its cudart companion holds for every CUDA family and
    for nothing else, so it is consulted only for those.
    """
    import mc_llm_sycl

    if mc_llm_sycl.is_sycl_device(device):
        return (SYCL_RUNTIME,)
    from prompt_master.provisioning.installer import runtime_component_ids as vendored

    return vendored(device)


def is_sycl_family(component_id: str) -> bool:
    """Whether a runtime-family marker names the SYCL build."""
    return str(component_id or "").strip().casefold() == SYCL_RUNTIME

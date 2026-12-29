"""MOSS Ref Fast on Forge Neo's own MOSS-Image, against what the ComfyUI node makes.

Run by ``tests/test_moss_ref_model_live.py`` with a Python that has PyTorch and Forge's
backend packages (``MC_TORCH_PYTHON``) and a Forge Neo checkout (``MC_FORGE_ROOT``).
``tests/fixtures/moss_ref_node.npz`` is a MOSS-Image of two small layers and an adapter,
both of random numbers, some inputs, and what ComfyUI-MOSS-Ref-Fast at ``bf355fc`` made of
them on ComfyUI's MOSS-Image, on 2026-12-22: numbers alone, nothing of its code.

Prints a line a check and exits 1 when one fails.
"""

import json
import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
FORGE = Path(os.environ["MC_FORGE_ROOT"])
sys.argv = [sys.argv[0], "--cpu"]
sys.path[:0] = [str(FORGE), str(FORGE / "modules_forge" / "packages"), str(ROOT)]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import backend.args  # noqa: E402
import backend.stream  # noqa: E402,F401
import modules  # noqa: E402

shared = types.ModuleType("modules.shared")
shared.batch_cond_uncond = True
modules.shared = sys.modules["modules.shared"] = shared
backend.args.dynamic_args.ops = "x"

from backend.modules.k_prediction import PredictionDiscreteFlow  # noqa: E402
from backend.nn import moss_image  # noqa: E402
from backend.operations import using_forge_operations  # noqa: E402
from backend.patcher.unet import UnetPatcher  # noqa: E402
from backend.sampling import sampling_function  # noqa: E402
from backend.sampling.condition import compile_conditions  # noqa: E402
from huggingface_guess import model_list  # noqa: E402

import mc_moss_ref as ref  # noqa: E402

failed = []


def check(name, good, said=""):
    print(("ok   " if good else "FAIL ") + name + (f" ({said})" if said else ""), flush=True)
    if not good:
        failed.append(name)


def near(a, b):
    return float((a - b).abs().max())


held = np.load(ROOT / "tests" / "fixtures" / "moss_ref_node.npz")


def part(name):
    return {key.split("/", 1)[1]: torch.from_numpy(held[key].astype(np.float32))
            for key in held.files if key.startswith(name + "/")}


weights, given, wanted = part("model"), part("in"), part("out")
where = Path(tempfile.mkdtemp()) / "moss_ref.safetensors"
from safetensors.torch import save_file  # noqa: E402

save_file({key: value.clone() for key, value in part("adapter").items()}, str(where), metadata={
    ref.META_KEY: json.dumps({"format": ref.FORMAT, "layers": 2, "rank": 4, "alpha": 8.0, "h_gap": 4.0})})
adapter = ref.Adapter(str(where))


def build(fused=False, dtype=torch.float32):
    state = dict(weights)
    if fused:
        for layer in range(2):
            state[f"layers.{layer}.proj.qkv.weight"] = torch.cat(
                [state.pop(f"layers.{layer}.proj.{name}.weight") for name in "qkv"])
    with using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        model = moss_image.MOSSImage(dim=64, ffn_dim=48, num_heads=2, num_layers=2, text_dim=12,
                                     fused_qkv=fused)
    model.load_state_dict(state)
    model.eval()
    model.computation_dtype = model.storage_dtype = dtype
    model.load_device = model.offload_device = model.initial_device = torch.device("cpu")
    config = types.SimpleNamespace(sampling_settings=model_list.MOSSImage.sampling_settings,
                                   memory_usage_factor=1.0)
    return UnetPatcher.from_model(model, None, config, k_predictor=PredictionDiscreteFlow(config))


def ran(unet, x, marks, **how):
    session = ref.Session(adapter, given["ref"], **how)
    model, dtype = unet.model.diffusion_model, unet.model.computation_dtype

    def apply_model(x, t, c_crossattn=None, transformer_options=None):
        return model(x.to(dtype), t, c_crossattn.to(dtype), transformer_options or {}).float()

    call = {"input": x.clone(), "timestep": torch.full((x.shape[0],), 0.7), "cond_or_uncond": marks,
            "c": {"c_crossattn": given["ctx"], "transformer_options": {}}}
    return session.attach(unet).model_options["model_function_wrapper"](apply_model, call)


with torch.inference_mode():
    ref._moss()
    check("Forge's MOSS-Image is one it can work with", True)
    unet = build()
    model = unet.model.diffusion_model
    plain = model(given["x"].clone(), torch.full((2,), 0.7), given["ctx"], {})
    check("the small model is the node's", near(plain, wanted["plain"]) < 1e-4)
    for fused in (False, True):
        unet = build(fused)
        for name, x, marks, how in (("positive", "x", [0], {}), ("both", "x", [0, 1], {}),
                                    ("weaker", "x", [0], {"strength": 0.6}), ("larger", "x2", [0], {})):
            away = near(ran(unet, given[x], marks, **how), wanted[name])
            check(f"{name}, {'one' if fused else 'three'} QKV: as the node makes it", away < 1e-4, f"{away:.1e}")
    unet = build()
    check("the reference changes the picture", near(wanted["positive"], plain) > 0.5)
    unsteered = ran(unet, given["x"], [0], strength=0.0)
    check("0 still reads the reference", near(unsteered, plain) > 0.01, f"{near(unsteered, plain):.2g}")
    check("0 is where a little steering leads", near(unsteered, ran(unet, given["x"], [0], strength=0.001))
          < 0.05 * near(unsteered, wanted["positive"]))
    check("the negative prompt alone does not read it", near(ran(unet, given["x"], [1]), plain) == 0)
    check("past the end it is the model alone", near(ran(unet, given["x"], [0], end=0.1), plain) == 0)
    both = ran(unet, given["x"], [0, 1])
    check("the negative half of one call is untouched", near(both[1], plain[1]) < 1e-5)
    every = ran(unet, given["x"], [0, 1], negative=True)
    check("the negative prompt reads it when asked", near(every, wanted["positive"]) < 1e-4)
    half = build(dtype=torch.bfloat16)
    check("bfloat16 is near", near(ran(half, given["x"], [0]), wanted["positive"]) < 0.5)

    # The keys turned to a place are the keys read at that place.
    session = ref.Session(adapter, given["ref"])
    model = build().model.diffusion_model
    session._ready(moss_image, model, torch.device("cpu"))
    turned = ref._Shift(model, torch.device("cpu"), 5.0, 7.5).keys(session._kept[:, 1, 0], 2, None)
    rope = model.rope

    def moved(h, w, text, device, ref_shapes=(), f_offset=0):
        (rows, across), = ref_shapes
        ids = torch.zeros(rows * across, 4)
        ids[:, 0], ids[:, 1] = 1, 5.0
        ids[:, 2] = (torch.arange(rows) - (rows - 1) / 2 + 7.5).repeat_interleave(across)
        ids[:, 3] = (torch.arange(across) - (across - 1) / 2).repeat(rows)
        return model.pe_embedder(ids.unsqueeze(0)).transpose(1, 2).contiguous()

    model.rope = moved
    there = session._read(moss_image, model, torch.device("cpu"), torch.float32)[:, 1, 0]
    model.rope = rope
    check("turning the kept keys is reading them there", near(turned, there) < 1e-4)

    # Forge's own sampler round it: its batching, its clone, its memory question.
    unet = build()
    engine = types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=unet))
    check("the engine is known for MOSS-Image", ref.is_moss(engine))
    p = types.SimpleNamespace(sd_model=engine)
    setattr(p, ref.ACTIVE, ref.Session(adapter, given["ref"], end=0.5))
    ref.before_sampling(p)
    now = engine.forge_objects.unet
    check("it asks for room for the reference and the adapter",
          now.extra_preserved_memory_during_sampling == 2 * 2 * 12 * 64 * 4 + adapter.nbytes)
    check("Forge's own UNet is left as it was", "model_function_wrapper" not in unet.model_options
          and unet.extra_preserved_memory_during_sampling == 0)
    for sigma, reads in ((0.95, True), (0.2, False)):
        for length in (5, 3):
            when = torch.full((2,), sigma)
            conds = (compile_conditions(given["ctx"]), compile_conditions(given["ctx"][:, :length] * 0.5))
            before = sampling_function.calc_cond_uncond_batch(unet.model, *conds, given["x"], when, unet.model_options)
            after = sampling_function.calc_cond_uncond_batch(now.model, *conds, given["x"], when, now.model_options)
            check(f"Forge's sampler at {sigma}, a negative of {length} tokens",
                  (near(before[0], after[0]) > 0.1) == reads and near(before[1], after[1]) < 1e-5)
    sampling_function.sampling_prepare(now, given["x"])
    getattr(p, ref.ACTIVE).close()
    check("nothing is held after it", getattr(p, ref.ACTIVE)._kept is None)

sys.exit(1 if failed else 0)

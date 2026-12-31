"""MOSS Ref Fast around the model (:mod:`mc_moss_ref`): its files, ImageStitch's picture,
the script's hooks, its download on the Settings page, and Conversation+'s MOSS Ref macro.

The model's half is ``tests/live/moss_ref_model_live.py``, on Forge's own MOSS-Image.
"""

from __future__ import annotations

import json
import logging
import os
import struct
import sys
import threading
import types

import pytest
from PIL import Image

import mc_moss_ref as ref
import mc_moss_ref_pictures as kept
import mc_moss_ref_setup as setup
import mc_moss_ref_upscale as upscale
import mc_sam2
import mc_plus
import mc_plus_api as api
import mc_plus_forge as forge
import mc_plus_guides
import mc_plus_jobs as jobs
import mc_plus_layout
import mc_plus_macros as macros
import mc_references
from test_plus_forge import Control, Script, txt2img_inputs, wire_tab  # noqa: F401
from test_plus_jobs import SETTINGS, Forge, call, data, job, key, made  # noqa: F401
from test_plus_pictures_in_order import handed, pictures


def written(folder, name, *, fmt=ref.FORMAT, tensors=("ref.layers.0.q.A", "tgt.layers.0.q.A"), **said):
    """A safetensors file whose header says what an adapter's does."""
    folder.mkdir(parents=True, exist_ok=True)
    meta = {ref.META_KEY: json.dumps({"format": fmt, "layers": 42, "rank": 64, "alpha": 64.0, **said})}
    header = {"__metadata__": meta}
    for at, tensor in enumerate(tensors):
        header[tensor] = {"dtype": "BF16", "shape": [64, 1], "data_offsets": [at * 128, at * 128 + 128]}
    raw = json.dumps(header).encode()
    (folder / name).write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 256)


@pytest.fixture
def folders(tmp_path, monkeypatch):
    own, lora = tmp_path / "models" / "moss_ref", tmp_path / "Lora"
    monkeypatch.setattr(ref, "own_folder", lambda: str(own))
    monkeypatch.setattr(upscale, "folder", lambda: str(own.parent / "seedvr2"))
    monkeypatch.setattr(mc_sam2, "folder", lambda: str(own.parent / "sam2"))
    import mc_lora_common

    monkeypatch.setattr(mc_lora_common, "lora_directories", lambda: [str(lora)])
    return types.SimpleNamespace(own=own, lora=lora)


class TestTheAdapters:
    def test_one_in_its_own_folder_or_the_lora_folder_is_found_by_what_it_says(self, folders):
        written(folders.own, "anything.safetensors")
        written(folders.lora / "moss", "moss_ref_fast_v2.safetensors")
        written(folders.lora, "moss_ref_other.safetensors", fmt="something-else/1")
        written(folders.lora, "moss_ref_half.safetensors", tensors=("ref.layers.0.q.A",))
        (folders.lora / "moss_ref_broken.safetensors").write_bytes(b"nothing")
        assert list(ref.adapters()) == ["moss_ref_fast_v2.safetensors", "anything.safetensors"]

    def test_the_lora_folder_is_read_by_name_first(self, folders, monkeypatch):
        written(folders.lora, "style.safetensors")
        opened = []
        monkeypatch.setattr(ref, "describe", lambda path: opened.append(path))
        assert ref.adapters() == {} and opened == []

    def test_none_chosen_is_the_newest_and_a_missing_one_is_said(self, folders):
        assert "Download it once under Settings" in ref.adapter_refusal("")
        written(folders.own, "moss_ref_v1.safetensors")
        written(folders.own, "moss_ref_v2.safetensors")
        assert ref._adapter_path("").endswith("moss_ref_v2.safetensors")
        assert ref.adapter_refusal("moss_ref_v1.safetensors") == ""
        assert "Choose another" in ref.adapter_refusal("gone.safetensors")

    def test_a_gap_of_zero_is_kept_and_none_is_four(self, folders):
        written(folders.own, "a.safetensors", h_gap=0.0)
        written(folders.own, "b.safetensors")
        assert ref.describe(str(folders.own / "a.safetensors"))["h_gap"] == 0.0
        assert ref.describe(str(folders.own / "b.safetensors"))["h_gap"] == 4.0


class TestThePicture:
    @pytest.mark.parametrize("size, most, wanted", [
        ((1024, 1024), 0.5, (720, 720)), ((2000, 1000), 0.5, (1024, 512)),
        ((400, 400), 1.0, (1024, 1024)), ((300, 200), 0.5, (880, 576)), ((768, 1024), 1.0, (880, 1168))])
    def test_it_is_read_in_its_own_shape_a_small_one_enlarged(self, size, most, wanted):
        assert ref.reference_size(*size, most) == wanted
        assert ref.fitted(Image.new("RGB", size, "red"), most)[0].size == wanted

    def test_every_one_is_sharpened_at_the_size_it_is_read_at(self, monkeypatch):
        given = []

        def sharpened(picture, size, tick=None, say=None):
            given.append(picture.size)
            return picture.resize(size)

        monkeypatch.setattr(upscale, "sharpened", sharpened)
        # A larger one is brought down to the size it is read at first.
        for size, handed_ in (((400, 300), (400, 300)), ((1024, 1024), (1024, 1024)), ((4000, 3000), (1174, 880))):
            made, sharpened = ref.fitted(Image.new("RGB", size), 1.0, True)
            assert (made.size, sharpened) == (ref.reference_size(*size, 1.0), True)
            assert given.pop() == handed_
        assert ref.fitted(Image.new("RGB", (400, 300)), 1.0, False)[1] is False
        assert given == []

    def test_without_its_files_or_when_it_fails_there_is_none(self, tmp_path, monkeypatch, caplog):
        import mc_seedvr2_queue
        import mc_seedvr2_runtime

        picture = Image.new("RGB", (40, 30))
        monkeypatch.setattr(upscale, "folder", lambda: str(tmp_path))
        assert upscale.ready() is False and upscale.sharpened(picture, (80, 60)) is None
        for each in upscale.WEIGHTS:
            assert upscale.ready() is False
            with open(tmp_path / each.file, "wb") as held:
                held.truncate(each.size)
        assert upscale.ready() is True
        (tmp_path / upscale.AUTOENCODER.file).write_bytes(b"cut short")
        assert upscale.ready() is False
        monkeypatch.setattr(upscale, "ready", lambda: True)
        for error, words in ((OSError("/home/somebody/face.png"), "OSError"),
                             (mc_seedvr2_runtime.Failed("No card."), "No card."),
                             (mc_seedvr2_runtime.Stopped(), "was stopped")):
            def broken(*_, error=error, **__):
                raise error

            monkeypatch.setattr(mc_seedvr2_queue, "run", broken)
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="model_chain"):
                assert upscale.sharpened(picture, (80, 60)) is None
            assert words in caplog.text and "/home" not in caplog.text
        assert ref.fitted(picture, 0.5, True) == (ref.fitted(picture, 0.5)[0], False)

    def test_it_is_on_forges_progress_bar_and_gives_it_back(self, monkeypatch):
        """"make sure winky progress is captured in progress bar for image generation, its a step
        that is not shown now" (2026-12-29)."""
        from modules import shared

        state = types.SimpleNamespace(job_count=-1, sampling_steps=20, sampling_step=0, textinfo=None,
                                      time_start=0.0, interrupted=False, skipped=False)
        before = dict(vars(state))
        monkeypatch.setattr(shared, "state", state)
        monkeypatch.setattr(kept, "read", lambda *_: None)
        monkeypatch.setattr(kept, "keep", lambda *_, **__: None)
        seen, stopped = [], []

        def run(picture, size, tick=None, say=None):
            for done in range(3):
                if done == 1:
                    say("Upscaling on the card")
                stopped.append(tick(done, 2))
                seen.append((state.textinfo, state.job_count, state.sampling_step / state.sampling_steps))
            return picture.resize(size)

        monkeypatch.setattr(upscale, "sharpened", run)
        ref.prepared(Image.new("RGB", (64, 64)), "a", 0.5, True)
        words = "Sharpening the reference picture"
        assert seen == [(words, 1, 0), (f"{words}: upscaling on the card", 1, 0.5),
                        (f"{words}: upscaling on the card", 1, 1)]
        assert state.time_start > 0  # the time left is the pictures' own from here
        assert {**vars(state), "time_start": 0.0} == before and stopped == [False] * 3
        for how in ("interrupted", "skipped"):
            setattr(state, how, True)
            stopped.clear()
            ref.prepared(Image.new("RGB", (64, 64)), "a", 0.5, True)
            assert stopped == [True] * 3
            setattr(state, how, False)
        # One read back from disk, or not sharpened, never touches the bar.
        state.time_start = 0.0
        ref.prepared(Image.new("RGB", (64, 64)), "a", 0.5, False)
        assert vars(state) == before

    def test_what_is_see_through_is_white(self):
        found, _ = ref.fitted(Image.new("RGBA", (64, 64), (255, 0, 0, 0)), 0.5)
        assert found.mode == "RGB" and found.getpixel((30, 30)) == (255, 255, 255)


class TestThePicturesKept:
    """"I want to have any images that have been resized stored so that they can be recalled
    later, so that they don't have to get resized the same way again" (2026-12-29)."""

    @pytest.fixture(autouse=True)
    def folder(self, tmp_path, monkeypatch):
        monkeypatch.setattr(kept, "FOLDER", tmp_path / "kept")
        self.made = []

        def sharpened(picture, size, tick=None, say=None):
            self.made.append(picture.size)
            return picture.resize(size)

        monkeypatch.setattr(upscale, "sharpened", sharpened)
        return tmp_path / "kept"

    def files(self, folder):
        return sorted(each.name for each in folder.iterdir())

    def test_the_same_result_is_read_back_and_another_size_is_made(self, folder):
        picture = Image.effect_noise((200, 300), 60).convert("RGB")
        first, name = ref.prepared(picture, "a", 1.0, True)
        again, same = ref.prepared(picture, "a", 1.0, True)
        assert (first.tobytes(), first.size, name) == (again.tobytes(), again.size, same)
        assert len(self.made) == 1 and self.files(folder) == [f"{name}.png"]
        names = {name}
        for source, size, sharpen in (("a", 0.5, True), ("b", 1.0, True), ("a", 1.0, False)):
            names.add(ref.prepared(picture, source, size, sharpen)[1])
        assert len(names) == 4 and len(self.made) == 3 and len(self.files(folder)) == 4

    def test_the_last_one_is_the_one_last_used_even_from_the_store(self, folder):
        assert kept.last() is None
        first = ref.prepared(Image.new("RGB", (64, 64)), "a", 0.5, True)[1]
        second = ref.prepared(Image.new("RGB", (64, 32)), "b", 0.5, False)[1]
        for at, name in enumerate((first, second)):
            os.utime(folder / f"{name}.png", (1000 + at, 1000 + at))
        (folder / "holiday.png").write_bytes(b"somebody's own")
        across, down = ref.reference_size(64, 32, 0.5)
        assert kept.last() == {"name": second, "width": across, "height": down, "sharpened": False}
        ref.prepared(Image.new("RGB", (64, 64)), "a", 0.5, True)
        assert kept.last() == {"name": first, "width": 720, "height": 720, "sharpened": True}

    def test_one_that_could_not_be_sharpened_is_not_kept_as_if_it_were(self, monkeypatch):
        monkeypatch.setattr(upscale, "sharpened", lambda *_: None)
        name = ref.prepared(Image.new("RGB", (64, 64)), "a", 0.5, True)[1]
        assert name == ref.prepared(Image.new("RGB", (64, 64)), "a", 0.5, False)[1]
        assert kept.last()["sharpened"] is False

    def test_a_broken_file_is_made_again(self, folder):
        name = ref.prepared(Image.new("RGB", (64, 64)), "a", 0.5, True)[1]
        (folder / f"{name}.png").write_bytes(b"cut short")
        assert ref.prepared(Image.new("RGB", (64, 64)), "a", 0.5, True)[0].size == (720, 720)
        assert len(self.made) == 2 and kept.read(name, (720, 720)) is not None

    def test_a_folder_that_cannot_be_written_costs_only_the_keeping(self, tmp_path, monkeypatch, caplog):
        (tmp_path / "file").write_text("")
        monkeypatch.setattr(kept, "FOLDER", tmp_path / "file" / "under")
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            assert ref.prepared(Image.new("RGB", (64, 64)), "a", 0.5, True)[0].size == (720, 720)
        assert "could not keep" in caplog.text and str(tmp_path) not in caplog.text

    def test_what_is_held_in_memory_is_kept_again_once_its_file_is_deleted(self, folder, monkeypatch):
        torch = pytest.importorskip("torch")
        monkeypatch.setattr(upscale, "ready", lambda: True)
        stage = types.SimpleNamespace(process_in=lambda x: x)
        encoded = []
        vae = types.SimpleNamespace(first_stage_model=stage, encode=lambda x: encoded.append(1) or torch.zeros(1, 4, 2, 2))
        engine = types.SimpleNamespace(forge_objects=types.SimpleNamespace(vae=vae))
        try:
            ref._latent(engine, Image.new("RGB", (64, 64)), 0.5, True)
            held = self.files(folder)
            (folder / held[0]).unlink()
            ref._latent(engine, Image.new("RGB", (64, 64)), 0.5, True)
        finally:
            ref.forget()
        assert self.files(folder) == held and len(self.made) == len(encoded) == 1


class Stitch:
    cached_parameters = None
    args_from, args_to = 1, 3

    def title(self):
        return mc_references.STITCH_TITLE


class Engine:
    def __init__(self, held=()):
        self.ref_latents, self.cleared = list(held), 0
        inner = type("MOSSImage", (), {"layers": [], "rope": None})()
        unet = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=inner))
        self.forge_objects = types.SimpleNamespace(unet=unet)

    def clear_references(self):
        self.ref_latents.clear()
        self.cleared += 1


def generation(on=True, images=1, held=(), args=tuple):
    stitch = type("Stitch", (Stitch,), {})()
    gallery = [(Image.new("RGB", (64 * (at + 1), 64), "red"), None) for at in range(images)]
    p = types.SimpleNamespace(
        scripts=types.SimpleNamespace(alwayson_scripts=[stitch]), sd_model=Engine(held),
        script_args=args(["before", on, gallery, "after"]), extra_generation_params={}, comments=[],
        cleared=0)
    p.comment = p.comments.append

    def clear():
        p.cleared += 1

    p.clear_prompt_cache = clear
    p.stitch = stitch
    return p


class TestImageStitchsPicture:
    @pytest.mark.parametrize("args", [tuple, list])
    def test_its_first_picture_is_taken_and_it_is_off_for_this_generation(self, args):
        p = generation(images=2, args=args)
        picture, count = ref.take_picture(p)
        assert (picture.size, count) == ((64, 64), 2)
        assert isinstance(p.script_args, args) and p.script_args[1] is False
        assert (p.script_args[0], p.script_args[3]) == ("before", "after")
        # A Stage 2 that passes ImageStitch's pictures through still has them.
        assert mc_references.stitch_arguments(p)[0] is True

    def test_what_forge_read_before_is_forgotten(self):
        p = generation(held=["latent"])
        type(p.stitch).cached_parameters = ("before",)
        ref.take_picture(p)
        assert (p.sd_model.ref_latents, p.cleared) == ([], 1)
        assert type(p.stitch).cached_parameters is None

    def test_with_nothing_read_before_the_prompt_is_not_read_again(self):
        p = generation()
        ref.take_picture(p)
        assert (p.cleared, p.sd_model.cleared) == (0, 0)

    @pytest.mark.parametrize("how", [{"on": False}, {"images": 0}])
    def test_off_or_empty_it_is_left_as_it_was(self, how):
        p = generation(**how)
        before = p.script_args
        assert ref.take_picture(p) == (None, 0) and p.script_args is before


@pytest.fixture
def ready(monkeypatch, folders):
    """An adapter here, and the model's half stood in for."""
    written(folders.own, "moss_ref_v2.safetensors")
    monkeypatch.setattr(ref, "_moss", lambda: None)
    monkeypatch.setattr(ref, "load", lambda name: "adapter")
    seen = []
    monkeypatch.setattr(ref, "_latent", lambda engine, picture, size, sharpen: seen.append((picture.size, size, sharpen)) or "latent")
    monkeypatch.setattr(upscale, "ready", lambda: True)
    yield seen
    ref.end()


class TestAGeneration:
    def begin(self, p, adapter="moss_ref_v2.safetensors", enabled=True):
        return ref.begin(p, enabled, adapter, 0.8, 0.6, 0.9, False)

    def test_it_is_set_up_and_written_into_the_picture(self, ready):
        p = generation()
        session = self.begin(p, adapter="")
        assert (session.adapter, session.latent, session.strength, session.end) == ("adapter", "latent", 0.8, 0.9)
        assert ready == [((64, 64), 0.6, True)] and session.refusal == ""
        assert p.extra_generation_params == {
            "MOSS Ref adapter": "moss_ref_v2.safetensors", "MOSS Ref strength": 0.8,
            "MOSS Ref size": 0.6, "MOSS Ref end": 0.9, "MOSS Ref negative": False, "MOSS Ref sharpen": True}

    def test_forges_own_reference_settings_are_not_recorded_for_it(self, ready):
        p = generation()
        assert forge._with_references(p) is True
        self.begin(p)
        assert forge._with_references(p) is False

    def test_of_several_pictures_the_first_is_read_and_the_page_says_so(self, ready):
        p = generation(images=3)
        self.begin(p)
        assert p.comments == ["MOSS Ref Fast reads one picture: the first of ImageStitch's 3 was used."]

    def test_with_nothing_to_sharpen_it_the_page_says_where_that_is(self, ready, monkeypatch):
        monkeypatch.setattr(upscale, "ready", lambda: False)
        p = generation()
        self.begin(p)
        assert p.comments == [ref.UNSHARPENED]
        unasked = generation()
        ref.begin(unasked, True, "moss_ref_v2.safetensors", 1.0, 1.0, 1.0, False, False)
        assert unasked.comments == [] and unasked.extra_generation_params["MOSS Ref sharpen"] is False

    def test_off_nothing_is_touched(self, ready):
        p = generation()
        assert self.begin(p, enabled=False) is None
        assert p.script_args[1] is True and p.extra_generation_params == {}

    def test_with_another_model_it_does_nothing(self, ready):
        p = generation()
        p.sd_model.forge_objects.unet.model.diffusion_model = object()
        assert self.begin(p) is None and p.script_args[1] is True

    def test_without_a_picture_the_generation_is_stopped_with_a_sentence(self, ready, caplog):
        p = generation(images=0)
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            session = self.begin(p)
        assert session.refusal == ref.NO_PICTURE and p.extra_generation_params == {}
        assert "ImageStitch has no picture" in caplog.text

    def test_a_failure_while_it_starts_stops_the_generation_too(self, ready, monkeypatch):
        def broken(*_):
            raise OSError("/home/somebody/face.png")

        monkeypatch.setattr(ref, "_latent", broken)
        assert self.begin(generation()).refusal == (
            "MOSS Ref Fast could not read the reference picture (OSError). model_chain.log has the details.")

    def test_an_influence_of_zero_still_reads_the_picture(self, monkeypatch):
        """"at 0 I get an anime result": 0 was the switch turned off, 0.05 the whole picture."""
        read = []

        def ready(self, *a):
            read.append(self.strength)
            raise ref.Refused("read")

        monkeypatch.setattr(ref, "_moss", lambda: None)
        monkeypatch.setattr(ref.Session, "_ready", ready)
        call = {"input": types.SimpleNamespace(device="cpu"), "timestep": Number(0.7), "c": {}}
        for strength in (0.0, 0.05):
            with pytest.raises(ref.Refused):
                ref.Session(strength=strength)._call(None, call, 0.0)
        assert read == [0.0, 0.05]
        assert ref.Session(strength=0.0)._call(None, {**call, "cond_or_uncond": [1]}, 0.0)["c"] == {}

    def test_a_refusal_is_raised_by_the_first_model_call(self):
        class Unet:
            model_options: dict = {}
            model = types.SimpleNamespace(diffusion_model=None)

            def clone(self):
                return Unet()

            def set_model_unet_function_wrapper(self, wrapper):
                self.model_options = {"model_function_wrapper": wrapper}

        wrapper = ref.Session(refusal="Why.").attach(Unet()).model_options["model_function_wrapper"]
        with pytest.raises(ref.Refused, match="Why."):
            wrapper(None, {})

    def test_the_next_generation_lets_go_of_the_last_ones(self, ready):
        first = self.begin(generation())
        first._kept = "on the card"
        self.begin(generation(), enabled=False)
        assert first._kept is None


class Number(float):
    def flatten(self):
        return [float(self)]


class TestTheScript:
    def test_it_is_txt2imgs_and_its_controls_are_pasted_from_a_picture(self, folders, host):
        import model_chain_moss_ref as script

        made_ = script.ScriptModelChainMossRef()
        assert made_.show(True) is False and made_.show(False) == sys.modules["modules.scripts"].AlwaysVisible
        controls = made_.ui(False)
        assert [control.elem_id for control in controls][:2] == [ref.ACCORDION_ID, ref.ADAPTER_ID]
        assert (controls[0].value, controls[2].value, controls[3].value, controls[4].value) == (False, 1.0, 1.0, 1.0)
        # Forge keeps no first value of these, so a better one reaches an older install.
        assert all(controls[at].do_not_save_to_config is True for at in (1, 2, 3))
        assert controls[2].label == "Adapter influence"
        fields = dict((id(control), name) for control, name in made_.infotext_fields)
        switch = fields[id(controls[0])]
        assert switch({"MOSS Ref adapter": "a"}) is True and switch({}) is False
        assert [fields[id(control)] for control in controls[1:]] == list(ref.INFOTEXT.values())


SEEDVR2 = 2_411_661_664 + 501_324_814


class TestTheDownload:
    @pytest.fixture(autouse=True)
    def idle(self, monkeypatch):
        monkeypatch.setattr(setup, "_now", {"state": "idle", "done": 0, "message": "", "cancel": None})

    def fetched(self, monkeypatch, work):
        import prompt_master.provisioning.downloader as downloader

        monkeypatch.setattr(downloader, "download", work)
        setup.start()
        for thread in threading.enumerate():
            if thread.name == "moss-ref-download":
                thread.join(10)
        return setup.status()

    def test_it_is_pinned_to_one_file_of_the_authors_page(self):
        setup.component().validate()
        for each in setup.sharpener():
            each.validate()
        (outlines,) = setup.outliner()
        outlines.validate()
        assert outlines.url == ("https://huggingface.co/facebook/sam2.1-hiera-large/resolve/"
                                "665f8e2ad61cf5f53d65644ff27c8ee525124610/model.safetensors")
        assert [each.url for each in setup.sharpener()] == [
            "https://huggingface.co/cmeka/SeedVR2-GGUF/resolve/de058a1261f2fc4bb41f39e9ddf313877e4ebf0d/"
            "seedvr2_ema_3b-Q5_K_M.gguf",
            "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/09ced71023636e9bc8cdf9cdecfb2625d1e691e8/"
            "ema_vae_fp16.safetensors"]
        assert setup.component().url == (
            f"https://huggingface.co/dawn6666/ComfyUI-MOSS-Ref-Fast/resolve/{setup.REVISION}/lora/{setup.FILE}")

    def test_it_lands_where_the_accordion_looks(self, folders, monkeypatch):
        fetched = []

        def work(component, destination, tick):
            before = sum(each.size for each in fetched)
            tick(5, 10)
            assert setup.status()["state"] == "running" and setup.status()["done"] == before + 5
            assert setup.status()["total"] == setup.SIZE + SEEDVR2 + mc_sam2.SIZE
            assert setup.start() == (200, None)  # a second press changes nothing
            fetched.append(component)
            if destination.name == setup.FILE:
                written(folders.own, destination.name)
            else:
                assert destination.parent == folders.own.parent / (
                    "sam2" if component.component_id == "sam2" else "seedvr2")
                with open(destination, "wb") as held:
                    held.truncate(component.size)

        assert setup.status()["installed"] is False
        assert setup.status()["total"] == setup.SIZE + SEEDVR2 + mc_sam2.SIZE
        found = self.fetched(monkeypatch, work)
        assert (found["state"], found["installed"], found["adapters"]) == ("idle", True, [setup.FILE])
        assert found["newest"] is True and found["sharpener"] is found["masks"] is True and found["total"] == 0
        assert [each.component_id for each in fetched] == [
            "moss-ref-fast", "seedvr2-transformer", "seedvr2-autoencoder", "sam2"]
        # With all of them here a press fetches nothing.
        self.fetched(monkeypatch, work)
        assert len(fetched) == 4

    def test_with_the_adapter_here_only_the_rest_is_fetched(self, folders):
        written(folders.own, setup.FILE)
        found = setup.status()
        assert (found["installed"], found["sharpener"], found["masks"], found["total"]) == (
            True, False, False, SEEDVR2 + mc_sam2.SIZE)
        assert [each.destination for each in setup.missing()] == [
            *(each.file for each in upscale.WEIGHTS), mc_sam2.FILE]

    def test_an_older_adapter_does_not_pass_for_the_one_it_downloads(self, folders):
        older = "moss_ref_fast_v2_r64_ep02_best_step006500_loss43969.safetensors"
        written(folders.own, older)
        found = setup.status()
        assert (found["installed"], found["newest"]) == (True, False)
        # And the newer one, once here, is the accordion's own choice.
        written(folders.own, setup.FILE)
        assert list(ref.adapters()) == [setup.FILE, older]

    def test_cancel_stops_it_and_says_it_goes_on_later(self, folders, monkeypatch):
        def work(component, destination, tick):
            setup.cancel()
            tick(5, 10)

        found = self.fetched(monkeypatch, work)
        assert found["state"] == "idle" and found["message"].startswith("Stopped.")

    @pytest.mark.parametrize("error, said", [(ValueError("/x/y"), "not the one expected"),
                                             (OSError("/x/y"), "did not finish")])
    def test_a_failure_is_a_sentence_and_the_log_has_no_path(self, folders, monkeypatch, caplog, error, said):
        def work(*_):
            raise error

        with caplog.at_level(logging.INFO, logger="model_chain"):
            found = self.fetched(monkeypatch, work)
        assert found["state"] == "failed" and said in found["message"]
        assert type(error).__name__ in caplog.text and "/x/y" not in caplog.text

    def test_too_little_room_is_said_before_anything_is_fetched(self, folders, monkeypatch):
        monkeypatch.setattr(setup.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=1000))
        code, said = setup.start()
        assert code == 507 and "not enough room" in said and setup.status()["state"] == "idle"

    def test_the_section_is_registered_with_its_row(self, host):
        import model_chain  # noqa: F401

        row = host.shared.options_templates[setup.OPT_SETUP]
        assert row.section == setup.SECTION and row.section[1] == "Model Chain: MOSS Ref Fast"

    def test_the_routes_answer_this_page_alone(self, folders):
        pytest.importorskip("fastapi")
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        app = FastAPI()
        assert setup.install(None, app) and setup.install(None, app)
        client = TestClient(app)
        assert client.get(setup.PREFIX).json()["installed"] is False
        assert client.post(setup.PREFIX + "/cancel").status_code == 403
        answer = client.post(setup.PREFIX + "/cancel", headers={"origin": "http://testserver"})
        assert answer.status_code == 200 and answer.json()["state"] == "idle"


    def test_the_last_image_is_served_to_whoever_is_signed_in(self, tmp_path, monkeypatch):
        pytest.importorskip("fastapi")
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        monkeypatch.setattr(kept, "FOLDER", tmp_path)
        app = FastAPI()
        setup.install(None, app)
        client = TestClient(app)
        assert client.get(setup.PREFIX + "/last").json() == {"ok": True, "last": None}
        name = kept.name_of("a", (1, 1), (32, 16), "x")
        kept.keep(name, Image.new("RGB", (32, 16)))
        (tmp_path / "holiday.png").write_bytes(b"somebody's own")
        assert client.get(setup.PREFIX + "/last").json()["last"]["name"] == name
        picture = client.get(f"{setup.PREFIX}/picture/{name}")
        assert (picture.status_code, picture.headers["content-type"]) == (200, "image/png")
        assert client.get(setup.PREFIX + "/picture/holiday").status_code == 404
        # With the WebUI's own login on, a page that has not signed in is given nothing.
        app.auth, app.cookie_id, app.tokens = {"ada": "x"}, "c", {"t": "ada"}
        paths = [setup.PREFIX + "/last", f"{setup.PREFIX}/picture/{name}"]
        assert [client.get(path).status_code for path in paths] == [401, 401]
        client.cookies.set("access-token-unsecure-c", "t")
        assert [client.get(path).status_code for path in paths] == [200, 200]
        app.auth_dependency = lambda request: None
        assert client.get(paths[0]).status_code == 401


def snapshot(monkeypatch, *, on=True, stitch=False, arch="moss", tab="txt2img", references=None):
    import test_plus_api

    test_plus_api.TestASnapshotOfForge().captured(monkeypatch, family=arch, stitch=stitch, tab=tab)
    held = forge.read
    monkeypatch.setattr(forge, "read", lambda *given: dict(held(*given), ref=on))
    monkeypatch.setattr(forge, "references_now", lambda family: dict(references or {}))
    return api.snapshot({"source": tab, "token": "t" * 32})


OFF = {"moss_do_reference": {"value": "Disable", "default": "Disable", "name": "Reference Method"}}


class TestASnapshot:
    def test_with_it_on_is_a_moss_ref(self, monkeypatch):
        status, found = snapshot(monkeypatch, references=OFF)
        assert status == 200
        assert found["kinds"] == [{"value": "ref", "label": "MOSS Ref"}]
        assert (found["kind"], found["name"], found["stitch"], found["via"]) == (
            "ref", "moss.ref", True, "ImageStitch")
        assert found["guides"]["ref"] == mc_plus_guides.SYSTEM_GUIDES[("moss", "ref")]
        held, _ = api._previews[found["preview"]]
        # Forge's edit setting is none of its, so none is kept or handed over.
        assert held["settings"]["references"] == {} and held["ref"] is True

    def test_imagestitch_on_with_it_is_not_refused_for_forges_edit_setting(self, monkeypatch):
        assert snapshot(monkeypatch, stitch=True, references=OFF)[0] == 200
        assert snapshot(monkeypatch, on=False, stitch=True, references=OFF)[0] == 409

    @pytest.mark.parametrize("how", [{"on": False}, {"arch": "krea2"}])
    def test_off_or_another_model_it_is_what_it_was(self, monkeypatch, how):
        assert snapshot(monkeypatch, **how)[1]["kind"] == "image"

    def test_it_is_saved_read_again_and_taken_again_only_with_it_on(self, monkeypatch, data):
        found = snapshot(monkeypatch)[1]
        status, saved = api.macro_save({"preview": found["preview"], "kind": "ref", "name": "ada",
                                        "guide": "g", "prompt": {"mode": "model"}})
        assert status == 200, saved
        record = macros.get("ada")
        assert (record["kind"], record["stitch"], macros.public(record)["kind_label"]) == ("ref", True, "MOSS Ref")
        assert snapshot(monkeypatch)[0] == 200
        assert api.snapshot({"source": "txt2img", "token": "t" * 32, "macro": record["id"]})[0] == 200
        snapshot(monkeypatch, on=False)
        status, said = api.snapshot({"source": "txt2img", "token": "t" * 32, "macro": record["id"]})
        assert status == 409 and "with MOSS Ref Fast off" in said["error"]["message"]

    def test_only_moss_image_on_txt2img_makes_one(self):
        for how in ({"family": "krea2"}, {"target": "img2img"}):
            with pytest.raises(macros.Refused):
                macros.create(**{"target": "txt2img", "family": "moss", "kind": "ref", "name": "x",
                                 "settings": {"a": 1}, "stitch": True, **how})

    def test_the_switch_and_the_adapter_are_read_off_generates_values(self, host, monkeypatch):
        inputs, runner = txt2img_inputs()
        own = [Control(ref.SWITCH_ID, False, kind="InputAccordionImpl"), Control(ref.ADAPTER_ID, "", kind="Dropdown")]
        runner.scripts.append(Script("MOSS Ref Fast", len(runner.inputs), len(runner.inputs) + 2))
        runner.inputs += own
        inputs += own
        wire_tab(monkeypatch, "txt2img", inputs, runner)
        values = [None] * (len(inputs) - 2) + [True, "a.safetensors"]
        assert forge.read("txt2img", values, forge.describe("txt2img"))["ref"] is True
        assert forge.ref_adapter("txt2img", values) == "a.safetensors"
        values[-2] = forge.SKIP
        assert forge.read("txt2img", values, forge.describe("txt2img"))["ref"] is False


def ada():
    return macros.create(target="txt2img", family="moss", kind="ref", name="ada", stitch=True,
                         settings=dict(SETTINGS, tab="txt2img"))


class TestItsRuns:
    @pytest.fixture(autouse=True)
    def here(self, monkeypatch):
        monkeypatch.setattr(ref, "adapter_refusal", lambda name: "")

    def test_the_model_is_told_it_needs_the_picture_and_how_to_name_it(self, key):
        record = ada()
        assert mc_plus.macro_note(record) == (
            '@ada: new image of the character in a reference picture, MOSS-Image, needs that '
            'picture, as picture="@image.N"')
        assert '<macro name="ada" picture="@image.N">the prompt</macro>' in mc_plus.guide_block(record)

    def test_its_guide_asks_for_tags_and_never_for_an_edit(self, key):
        # Sentences lost the outfit on the real model, and "change her pose, keep the rest"
        # made the reference again (docs/31 §8).
        guide = ada()["guide"]
        assert "comma-separated tags, no sentences" in guide
        assert "Never write change, edit, keep, same or reference" in guide
        assert "Do not describe the face, hair, body or clothes" in guide
        assert "Example: solo, full body, sitting on a skateboard" in guide

    def test_with_bbox_its_layout_never_says_how_the_person_looks(self, key):
        record = ada()
        assert mc_plus_layout.takes_layout(record) is True
        block = mc_plus.guide_block(record, bbox=True)
        assert mc_plus_layout.LAYOUT_REMINDER + " " + mc_plus_layout.REF_RULE in block
        assert "never the face, hair, body or clothes" in mc_plus_layout.REF_RULE
        # The refine pass: after the rules it amends, and the answer's form last.
        asked = mc_plus.refine_instruction(record, "she waves", layout=True)
        assert asked.index(mc_plus_layout.BOXES) < asked.index(mc_plus_layout.REF_RULE)
        assert asked.endswith(mc_plus_layout.REF_RULE + "\nReply with the JSON alone.")
        for said in (mc_plus.guide_block(record), mc_plus.refine_instruction(record, "she waves")):
            assert mc_plus_layout.REF_RULE not in said and mc_plus_layout.LAYOUT_REMINDER not in said

    def test_the_rule_is_a_moss_ref_macros_alone(self, key):
        plain = macros.create(target="txt2img", family="moss", kind="image", name="plain",
                              settings=dict(SETTINGS, tab="txt2img"))
        assert mc_plus_layout.takes_layout(plain) is True
        assert mc_plus_layout.rule_for(plain) == "" == mc_plus_layout.rule_for(None)
        assert mc_plus_layout.refine(plain) == mc_plus_layout.REFINE
        assert mc_plus_layout.REF_RULE not in mc_plus.guide_block(plain, bbox=True)

    def test_a_bbox_run_hands_forge_the_layout_and_the_reference(self, key, monkeypatch):
        forge_ = Forge(monkeypatch)
        refs = pictures(key, 1)
        ada()
        draft = {"caption": "solo, full body, waving", "background": "a beach", "items": [
            {"label": "character", "person": 1, "caption": "waving", "box": [100, 100, 400, 950]},
            {"label": "character", "person": 1, "part": "head", "caption": "laughing",
             "box": [200, 100, 300, 250]}]}
        (found,) = jobs.create(key, [call("ada", json.dumps(draft))], [jobs.new_id()],
                               named=["ada"], pictures=refs, bbox=True)
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["state"] == jobs.DONE
        (run,) = forge_.prepared
        written = json.loads(run["prompt"])
        assert written["bbox_coord_space"] == "abs_centralized"
        assert [item["caption"] for item in written["items"]] == [
            "person 1: waving", "person 1's head: laughing"]
        assert run["layout"] is True and handed(forge_) == [10]

    def test_it_is_handed_one_picture_and_says_which_it_left_out(self, key, monkeypatch):
        forge_ = Forge(monkeypatch)
        refs = pictures(key, 2)
        ada()
        (found,) = made(key, [call("ada", "on a beach")], named=["ada"], pictures=refs)
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["state"] == "done", job(found["id"])["error"]
        assert handed(forge_) == [10] and forge_.settings == [{}]
        assert "@image.2 was left out" in job(found["id"])["note"]

    def test_with_none_named_it_takes_your_newest_picture(self, key, monkeypatch):
        forge_ = Forge(monkeypatch)
        refs = pictures(key, 2)
        ada()
        made(key, [call("ada", "on a beach")], named=["ada"], given=refs[1])
        jobs._work(jobs._next("forge"))
        assert handed(forge_) == [20]

    def test_with_none_at_all_it_is_refused_before_forge(self, key, monkeypatch):
        forge_ = Forge(monkeypatch)
        ada()
        (found,) = made(key, [call("ada", "on a beach")], named=["ada"])
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["error"] == "@ada needs a reference picture, and none was given or named."
        assert forge_.runs == []

    def test_an_adapter_gone_since_is_said_on_the_card(self, key, monkeypatch):
        forge_ = Forge(monkeypatch)
        monkeypatch.setattr(ref, "adapter_refusal", lambda name: "No adapter.")
        refs = pictures(key, 1)
        ada()
        (found,) = made(key, [call("ada", "on a beach")], named=["ada"], pictures=refs)
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["error"] == "No adapter." and forge_.runs == []

    def test_a_named_one_the_reply_did_not_call_is_given_your_picture(self, key):
        ada()
        _, found, _ = mc_plus.settle("Sure.", mentioned=["ada"], words="a beach", picture="@image.4")
        assert found[0]["inputs"] == {"picture": "@image.4"}


class TestAPicturesSettings:
    def read(self, plus, monkeypatch, tmp_path, on):  # noqa: F811
        import mc_plus_objects as objects
        import test_plus_objects as those

        those.Checkpoints(monkeypatch, tmp_path, family="moss")
        those.Generate(monkeypatch)
        those.infotext_of(monkeypatch)
        read = forge.read
        monkeypatch.setattr(forge, "read", lambda *given: dict(read(*given), ref=on))
        monkeypatch.setattr(forge, "references_now", lambda family: OFF)
        (item,) = objects.plan(plus, "@object.info.cary.png", context=100000).items
        return item

    @pytest.fixture
    def plus(self, key, tmp_path, monkeypatch):
        import mc_plus_objects as objects

        folder = tmp_path / "objects"
        folder.mkdir()
        Image.new("RGB", (64, 64), "red").save(folder / "cary.png")
        monkeypatch.setattr(objects, "folder", lambda: folder)
        return key

    def test_one_made_with_it_is_a_moss_ref_macro(self, plus, monkeypatch, tmp_path):
        item = self.read(plus, monkeypatch, tmp_path, on=True)
        assert (item.macro["kind"], item.macro["stitch"], item.macro["optional_picture"]) == ("ref", True, False)
        assert item.macro["settings"]["references"] == {}
        assert 'picture="@image.N">the prompt</macro>, naming the reference.' in item.about
        assert "With no picture named it makes one from the words alone" not in item.about

    def test_one_made_without_it_is_a_new_image_as_before(self, plus, monkeypatch, tmp_path):
        item = self.read(plus, monkeypatch, tmp_path, on=False)
        assert (item.macro["kind"], item.macro["stitch"]) == ("image", False)
        assert item.macro["settings"]["references"] == {"moss_do_reference": "Disable"}

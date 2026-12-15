"""How much of a picture the model is shown, and the picture you are shown.

"lets make teh 640 vs max 1mp (same aspect ratio!) image cap a setting in the menu";
"is it possible to have the original attachements stored so i can see them in teh gallery
at full size? ... LLM does work with resized, but user always sees the original"
(2026-12-15).

These hold Setup's Picture detail (``mc_llm_vision``): Standard at 640 pixels on the longer
side, High at a megapixel with the picture's shape kept and never enlarged, Automatic High
on an NVIDIA card; the price of a still at each; and the picture as it was attached kept
beside its record (``mc_llm_attachments``), what you are shown, while the model is sent its
copy at the chosen detail.
"""

from __future__ import annotations

import base64
import io

import pytest

import mc_llm_attachments
import mc_llm_media_api
import mc_llm_paths
import mc_llm_picture_notes as notes
import mc_llm_vision

pytestmark = pytest.mark.pictures_as_shipped


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    mc_llm_attachments.forget() if hasattr(mc_llm_attachments, "forget") else None
    return tmp_path


def png(size=(3000, 2000), colour=(30, 90, 200)) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="PNG")
    return buffer.getvalue()


def size_of(raw: bytes):
    from PIL import Image

    return Image.open(io.BytesIO(raw)).size


class TestTheSizes:
    @pytest.mark.parametrize("size, wanted", [((3000, 2000), (640, 426)),
                                              ((2000, 3000), (426, 640)),
                                              ((500, 300), (500, 300))])
    def test_standard_is_640_on_the_longer_side(self, size, wanted):
        assert mc_llm_vision.fitted_size(*size, mc_llm_vision.DETAIL_STANDARD) == wanted

    @pytest.mark.parametrize("size", [(3000, 2000), (4000, 1000), (1200, 1200)])
    def test_high_is_a_megapixel_its_shape_kept(self, size):
        width, height = mc_llm_vision.fitted_size(*size, mc_llm_vision.DETAIL_HIGH)

        assert width * height <= mc_llm_vision.HIGH_PIXELS
        assert width * height > 0.97 * mc_llm_vision.HIGH_PIXELS
        assert abs(width / height - size[0] / size[1]) < 0.01

    def test_neither_ever_enlarges(self):
        assert mc_llm_vision.fitted_size(300, 200, mc_llm_vision.DETAIL_HIGH) == (300, 200)


class TestTheSetting:
    def test_automatic_is_high_on_an_nvidia_card(self, monkeypatch):
        import mc_llm_setup_panel

        monkeypatch.setattr(mc_llm_vision, "detail_setting", lambda: mc_llm_vision.DETAIL_AUTO)
        for place, detail in (("card:0", "high"), ("sycl:0", "standard"), ("cpu", "standard")):
            monkeypatch.setattr(mc_llm_setup_panel, "current_place", lambda place=place: place)
            assert mc_llm_vision.picture_detail() == detail, place

    def test_a_chosen_detail_is_kept(self, monkeypatch):
        monkeypatch.setattr(mc_llm_vision, "detail_setting",
                            lambda: mc_llm_vision.DETAIL_STANDARD)
        import mc_llm_setup_panel

        monkeypatch.setattr(mc_llm_setup_panel, "current_place", lambda: "card:0")
        assert mc_llm_vision.picture_detail() == "standard"

    def test_a_still_s_price_follows_it(self):
        assert mc_llm_vision.still_tokens("standard") == 300
        assert mc_llm_vision.still_tokens("high") == 1000


class TestWhatIsSent:
    def test_for_model_sends_the_chosen_detail(self):
        high = size_of(mc_llm_vision.for_model(png(), mc_llm_vision.DETAIL_HIGH))
        standard = size_of(mc_llm_vision.for_model(png(), mc_llm_vision.DETAIL_STANDARD))

        assert max(standard) == 640
        assert high[0] * high[1] <= mc_llm_vision.HIGH_PIXELS and max(high) > 640

    def test_a_small_jpeg_goes_as_it_is(self):
        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGB", (100, 80)).save(buffer, format="JPEG")
        raw = buffer.getvalue()

        assert mc_llm_vision.for_model(raw, mc_llm_vision.DETAIL_HIGH) == raw

    def test_what_is_not_a_picture_goes_as_it_is(self):
        assert mc_llm_vision.for_model(b"not a picture") == b"not a picture"


class TestTheOriginal:
    def test_a_picture_is_kept_as_it_was_attached(self):
        from PIL import Image

        record = mc_llm_attachments.store(Image.open(io.BytesIO(png())), "Ada")

        kept = mc_llm_attachments.original(record)
        assert kept is not None and size_of(kept.read_bytes()) == (3000, 2000)
        assert max(size_of(mc_llm_attachments.locate(record).read_bytes())) == 640

    def test_you_are_shown_the_original_and_tiles_the_small_copy(self):
        from PIL import Image

        record = mc_llm_attachments.store(Image.open(io.BytesIO(png())), "Ada")

        assert mc_llm_attachments.shown_file(record) == mc_llm_attachments.original(record)

    def test_the_model_is_sent_the_original_at_the_chosen_detail(self, monkeypatch):
        from PIL import Image

        record = mc_llm_attachments.store(Image.open(io.BytesIO(png())), "Ada")
        monkeypatch.setattr(mc_llm_vision, "picture_detail", lambda: mc_llm_vision.DETAIL_HIGH)
        sent = mc_llm_attachments.data_url(record)
        width, height = size_of(base64.b64decode(sent.split(",", 1)[1]))

        assert width * height <= mc_llm_vision.HIGH_PIXELS and width > 640

    def test_a_record_whose_file_is_gone_shows_nothing(self):
        from PIL import Image

        record = mc_llm_attachments.store(Image.open(io.BytesIO(png())), "Ada")
        mc_llm_attachments.locate(record).unlink()

        assert mc_llm_attachments.shown_file(record) is None


class TestTheNotesRoutes:
    def test_a_note_is_listed_changed_and_deleted(self):
        made = notes.save_note("Ada/a.jpg", "Ada", "a man")
        notes.add_finding("Ada/a.jpg", "Ada", "a gold band", reply="r")

        status, payload = mc_llm_media_api.picture_notes("Ada")
        assert status == 200 and payload["entries"][0]["id"] == made["id"]
        status, payload = mc_llm_media_api.edit_note(made["id"], {"drop_finding": 0})
        assert status == 200 and payload["entry"]["findings"] == []
        status, payload = mc_llm_media_api.edit_note(made["id"], {"text": "a woman"})
        assert status == 200 and payload["entry"]["note"] == "a woman"
        assert mc_llm_media_api.delete_note(made["id"])[0] == 200
        assert mc_llm_media_api.delete_note(made["id"])[0] == 404
        assert mc_llm_media_api.picture_note(made["id"])[0] == 404

    def test_an_edit_says_what_is_wrong(self):
        made = notes.save_note("Ada/a.jpg", "Ada", "a man")

        assert mc_llm_media_api.edit_note(made["id"], {})[0] == 400
        assert mc_llm_media_api.edit_note(made["id"], {"drop_finding": 3})[0] == 404
        assert mc_llm_media_api.edit_note("0" * 24, {"text": "x"})[0] == 404

    def test_its_routes_are_registered(self):
        assert mc_llm_media_api.NOTES_ROUTE in mc_llm_media_api.ROUTES
        assert mc_llm_media_api.NOTE_ROUTE in mc_llm_media_api.ROUTES

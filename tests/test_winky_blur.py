"""A picture too soft for WinkyUpscaler 2 is brought down first (docs/31 §14)."""

from __future__ import annotations

import pytest

numpy = pytest.importorskip("numpy")

from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

import mc_moss_ref_upscale as winky  # noqa: E402
import mc_plus_upscale as upscale  # noqa: E402
import mc_winky_blur as blur  # noqa: E402


def scene(size=(640, 480)):
    """Sharp shapes of every size and shade, as a photo has."""
    held = numpy.random.default_rng(3)
    picture = Image.new("RGB", size, (120, 110, 100))
    draw = ImageDraw.Draw(picture)
    for _ in range(260):
        x, y = int(held.integers(0, size[0])), int(held.integers(0, size[1]))
        wide, tall = (int(each) for each in held.integers(10, 70, 2))
        shape = draw.ellipse if held.random() < 0.5 else draw.rectangle
        shape((x, y, x + wide, y + tall), fill=tuple(int(each) for each in held.integers(0, 256, 3)))
    return picture


def soft(picture, width):
    return picture.filter(ImageFilter.GaussianBlur(width))


@pytest.mark.parametrize("width", [1.5, 3, 5, 8])
def test_how_soft_a_picture_is_is_read_off_its_edges(width):
    assert blur.softness(soft(scene(), width)) == pytest.approx(width, rel=0.3)


@pytest.mark.parametrize("width", [0, 0.7, 1.2])
def test_what_the_model_can_mend_is_left_as_it_is(width):
    picture = soft(scene(), width) if width else scene()
    assert blur.mendable(picture) is picture


def test_a_softer_one_is_brought_down_until_it_can_and_never_comes_back_smaller():
    for width in (2.5, 4, 12):
        found = blur.mendable(soft(scene((641, 481)), width))
        assert 0.24 < found.width / 641 < 0.6
        assert found.width * winky.TIMES >= 641 and found.height * winky.TIMES >= 481
    assert blur.softness(blur.mendable(soft(scene(), 4))) < blur.MENDED


def test_the_same_photo_saved_larger_is_as_soft_as_it_is_large():
    small = soft(scene((240, 180)), 0.8)
    assert blur.mendable(small) is small
    large = small.resize((960, 720), Image.BICUBIC)
    assert blur.mendable(large).width < 960 * 0.6


def test_a_sharp_subject_before_a_blurred_background_is_sharp():
    picture = soft(scene(), 6)
    picture.paste(scene().crop((240, 150, 400, 330)), (240, 150))
    assert blur.mendable(picture) is picture


def test_a_wide_blur_is_read_under_grain():
    held = numpy.asarray(soft(scene(), 6)).astype(int)
    grain = numpy.random.default_rng(1).normal(0, 5, held.shape)
    grainy = Image.fromarray(numpy.clip(held + grain, 0, 255).astype(numpy.uint8))
    assert blur.softness(grainy) == pytest.approx(6, rel=0.35)


@pytest.mark.parametrize("picture", [Image.new("RGB", (1, 1)), Image.new("RGB", (5, 400)),
                                     Image.new("RGB", (300, 300), "red")])
def test_one_with_no_edges_is_left_alone(picture):
    assert blur.softness(picture) == 0 and blur.mendable(picture) is picture


class TestWhereItIsUsed:
    @pytest.fixture
    def given(self, monkeypatch):
        seen = []

        def enlarged(picture, tick=None, *, first=False, on=None):
            seen.append(picture.size)
            return picture.resize((picture.width * 4, picture.height * 4))

        monkeypatch.setattr(winky, "enlarged", enlarged)
        monkeypatch.setattr(winky, "ready", lambda: True)
        return seen

    def test_at_upscale_and_its_card_says_so(self, given):
        said = []
        picture = soft(scene(), 5)
        picture.info["parameters"] = "a cat\nSteps: 8"
        made = upscale.upscaled(picture, blurred=said.append)
        across, down = given.pop()
        assert across < 300 and made.size == (across * 4, down * 4)
        assert len(said) == 1 and f"made {across}x{down} first" in said[0]
        assert f"Postprocess upscale by: {made.width / 640:.4g}," in made.info["parameters"]
        upscale.upscaled(scene(), blurred=said.append)
        assert given == [(640, 480)] and len(said) == 1

    def test_a_moss_ref_reference(self, given):
        winky.sharpened(soft(scene(), 5))
        winky.sharpened(scene())
        assert given[0][0] < 300 and given[1] == (640, 480)

    def test_a_reference_kept_from_before_it_is_made_again(self, monkeypatch, tmp_path):
        import mc_moss_ref as ref
        import mc_moss_ref_pictures as kept

        monkeypatch.setattr(kept, "FOLDER", tmp_path)
        monkeypatch.setattr(winky, "sharpened", lambda picture, tick=None: picture.copy())
        picture = scene((64, 64))
        before = kept.name_of("a", (64, 64), ref.reference_size(64, 64, 0.5), winky.SHA256)
        assert ref.prepared(picture, "a", 0.5, True)[1] != before

"""A picture too soft for the size asked is made at a smaller one (docs/31 §15)."""

from __future__ import annotations

import pytest

numpy = pytest.importorskip("numpy")

from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

import mc_moss_ref_upscale as network  # noqa: E402
import mc_plus_upscale as upscale  # noqa: E402
import mc_upscale_blur as blur  # noqa: E402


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


def four(picture, least=1.0):
    """How many times as large ``picture`` is made when four times is asked."""
    return blur.made_at(picture, (picture.width * 4, picture.height * 4), least)[0] / picture.width


def soft(picture, width):
    return picture.filter(ImageFilter.GaussianBlur(width))


@pytest.mark.parametrize("width", [1.5, 3, 5, 8])
def test_how_soft_a_picture_is_is_read_off_its_edges(width):
    assert blur.softness(soft(scene(), width)) == pytest.approx(width, rel=0.3)


@pytest.mark.parametrize("width", [0, 0.7, 1.2])
def test_what_the_model_can_mend_is_made_as_large_as_asked(width):
    assert four(soft(scene(), width) if width else scene()) == 4


def test_a_softer_one_is_made_smaller_and_never_smaller_than_it_came():
    for width in (2.5, 4, 12):
        picture = soft(scene((641, 481)), width)
        across, down = blur.made_at(picture, (641 * 4, 481 * 4), 1.0)
        assert 641 <= across < 641 * 2.4 and down >= 481 and across / down == pytest.approx(641 / 481, rel=0.01)
    # A reference may be, for it is resized plainly after; and it is the blur there that counts.
    picture = soft(scene(), 5)
    assert blur.made_at(picture, (640, 480), 0.4)[0] == 640
    assert 0.4 * 640 <= blur.made_at(soft(scene(), 8), (640, 480), 0.4)[0] < 0.7 * 640


def test_the_same_photo_saved_larger_is_as_soft_as_it_is_large():
    small = soft(scene((240, 180)), 0.8)
    assert four(small) == 4 and four(small.resize((960, 720), Image.BICUBIC)) < 2.4


def test_a_sharp_subject_before_a_blurred_background_is_sharp():
    picture = soft(scene(), 6)
    picture.paste(scene().crop((240, 150, 400, 330)), (240, 150))
    assert four(picture) == 4


def test_a_wide_blur_is_read_under_grain():
    held = numpy.asarray(soft(scene(), 6)).astype(int)
    grain = numpy.random.default_rng(1).normal(0, 5, held.shape)
    grainy = Image.fromarray(numpy.clip(held + grain, 0, 255).astype(numpy.uint8))
    assert blur.softness(grainy) == pytest.approx(6, rel=0.35)


@pytest.mark.parametrize("picture", [Image.new("RGB", (1, 1)), Image.new("RGB", (5, 400)),
                                     Image.new("RGB", (300, 300), "red")])
def test_one_with_no_edges_is_left_alone(picture):
    assert blur.softness(picture) == 0 and four(picture) == 4


class TestWhereItIsUsed:
    @pytest.fixture
    def given(self, monkeypatch):
        seen = []

        def enlarged(picture, size, tick=None, *, first=False, say=None):
            seen.append((picture.size, size))
            return picture.resize(size)

        monkeypatch.setattr(network, "enlarged", enlarged)
        monkeypatch.setattr(network, "ready", lambda: True)
        return seen

    def test_at_upscale_and_its_card_says_so(self, given):
        said = []
        picture = soft(scene(), 2.5)
        picture.info["parameters"] = "a cat\nSteps: 8"
        made = upscale.upscaled(picture, blurred=said.append)
        times = made.width / 640
        assert given.pop() == ((640, 480), made.size) and 1 < times < 2.4
        assert len(said) == 1 and f"it was made {times:.2g} times" in said[0]
        assert f"Postprocess upscale by: {times:.4g}," in made.info["parameters"]
        assert upscale.upscaled(scene(), blurred=said.append).size == (2560, 1920) and len(said) == 1

    def test_a_moss_ref_reference_is_the_size_it_was_asked_at(self, given):
        assert network.sharpened(soft(scene(), 5), (960, 720)).size == (960, 720)
        assert network.sharpened(scene(), (960, 720)).size == (960, 720)
        assert given[0][1][0] < 700 and given[1][1] == (960, 720)

    def test_a_reference_winky_made_is_made_again(self, monkeypatch, tmp_path):
        import mc_moss_ref as ref
        import mc_moss_ref_pictures as kept

        monkeypatch.setattr(kept, "FOLDER", tmp_path)
        monkeypatch.setattr(network, "sharpened", lambda picture, size, tick=None, say=None: picture.resize(size))
        winkys = "fca51d75519d6b6650bdc26cc549805d29e6c6a1a63ad9909a53a052c814b231 after mc_winky_blur"
        before = kept.name_of("a", (64, 64), ref.reference_size(64, 64, 0.5), winkys)
        assert ref.prepared(scene((64, 64)), "a", 0.5, True)[1] != before

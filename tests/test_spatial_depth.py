"""The whole-image depth map, as vectors (docs/30-spatial.md §6).

"Whole-image depth vectorization is required ... every visible region ... in one vector
map that covers the frame ... Smooth depth inside a region is a linear gradient fitted to
the depth values ... The raw depth array is preserved" (the design intent's third
version, 2026-12-18).
"""

from __future__ import annotations

import re
import time

import numpy
import pytest

import mc_spatial_depth as depth


def scene(height=518, width=700, invalid_rows=8):
    """A wall far back, a floor rising toward the camera, a person in front."""
    y, x = numpy.mgrid[0:height, 0:width].astype(numpy.float32)
    array = 0.2 + 0.5 * (y / height) ** 1.5
    wall = int(height * 0.55)
    array[:wall] = 0.18 + 0.02 * x[:wall] / width
    body = ((x - 250) ** 2 / 80 ** 2 + (y - 300) ** 2 / 180 ** 2) < 1
    array[body] = 0.7 - 0.1 * (y[body] / height)
    if invalid_rows:
        array[:invalid_rows] = numpy.nan
    return array


@pytest.fixture(scope="module")
def made():
    return {quality: depth.vectorize(scene(), quality=quality)
            for quality in depth.QUALITIES}


def test_the_map_starts_with_a_base_region_over_the_whole_frame(made):
    base = made["compact"]["regions"][0]
    assert base.get("base") and base["subpaths"] == [[[0, 0], [1000, 0], [1000, 1000],
                                                       [0, 1000]]]
    assert depth.region_line(base).endswith('path="M0 0H1000V1000H0Z"')


def test_regions_are_listed_back_to_front_and_invalid_depth_is_its_own(made):
    regions = made["standard"]["regions"]
    depths = [region["depth"] for region in regions[1:] if not region["invalid"]]
    assert depths == sorted(depths)
    invalid = [region for region in regions if region["invalid"]]
    assert len(invalid) == 1 and invalid[0]["depth"] is None
    assert "d=null invalid" in depth.region_line(invalid[0])


def test_painting_the_regions_in_order_covers_every_pixel(made):
    for found in made.values():
        painted, owner = depth.rasterize(found, 140, 100)
        assert (owner >= 0).all()


def test_a_sloping_floor_is_a_gradient_and_a_flat_wall_one_region(made):
    regions = made["standard"]["regions"]
    floor = [region for region in regions if region.get("gradient")]
    assert floor, "the rising floor is written as a linear gradient"
    x1, y1, x2, y2, d1, d2 = floor[0]["gradient"]
    assert abs(y2 - y1) > abs(x2 - x1) and d2 > d1  # nearer toward the bottom
    wall = [region for region in regions[1:] if not region["invalid"]
            and region["depth"] < 0.21]
    assert len(wall) == 1, "a gently sloping wall is not cut into strips"


def test_the_error_is_measured_against_the_raw_array(made):
    for quality, found in made.items():
        assert found["error"]["rmse"] is not None
    assert made["standard"]["error"]["rmse"] < 0.03  # §14's target
    worst = made["standard"]["error"]["worst"]
    assert worst[0] != made["standard"]["regions"][0]["id"]


def test_finer_quality_is_more_regions_and_less_error(made):
    assert len(made["compact"]["regions"]) <= len(made["detailed"]["regions"])
    assert made["detailed"]["error"]["rmse"] <= made["compact"]["error"]["rmse"]


def test_the_compact_form_says_its_conventions(made):
    text = depth.compact(made["compact"], "@image.3", "d1")
    assert "Coordinates: 0–1000 across and down, origin top-left" in text
    assert "1 = nearest; this picture only, not metres" in text
    assert "Paint order: as listed, back to front" in text
    for line in text.splitlines()[6:]:
        assert re.match(r'^m1\.\d+ d=', line)


def test_a_holed_region_keeps_its_hole_as_a_subpath():
    array = numpy.full((200, 200), 0.2, dtype=numpy.float32)
    array[40:160, 40:160] = 0.8
    array[80:120, 80:120] = 0.2
    found = depth.vectorize(array, quality="standard", keep_base=False)
    near = [region for region in found["regions"] if region["depth"] > 0.7][0]
    assert len(near["subpaths"]) == 2
    assert depth.path_text(near["subpaths"]).count("M") == 2


def test_people_link_the_regions_on_their_body():
    import mc_spatial_pose as pose

    from test_spatial_formats import standing

    person = standing()
    array = numpy.full((500, 500), 0.2, dtype=numpy.float32)
    array[80:450, 125:175] = 0.75  # under the person: grid x 250-350, y 160-900
    found = depth.vectorize(array, quality="standard", people=[person])
    assert any(region.get("person") == 1 for region in found["regions"])
    assert "person=1" in depth.compact(found)
    assert pose.ordered([person])


def test_the_svg_is_deterministic_with_its_meaning_in_data_attributes(made):
    first = depth.svg(made["standard"])
    assert first == depth.svg(made["standard"])
    assert 'gradientUnits="userSpaceOnUse"' in first
    assert 'fill-rule="evenodd"' in first and 'data-depth="null"' in first
    assert first.count("<path ") == len(made["standard"]["regions"])


def test_a_path_reads_back_as_written(made):
    for region in made["detailed"]["regions"]:
        text = depth.path_text(region["subpaths"])
        assert depth.path_text(depth.parse_path(text)) == text
        line = depth.region_line(region)
        assert depth.region_line(dict(depth.read_line(line), id=region["id"],
                                      base=region.get("base"))) == line


@pytest.mark.parametrize("bad", ["M0 0L10 10", "m0 0l1 1z", "M0 0 C1 1 2 2 3 3Z", "L0 0Z"])
def test_a_path_that_is_not_closed_or_not_plain_is_refused(bad):
    with pytest.raises(depth.MapError):
        depth.parse_path(bad)


def test_an_edit_is_a_new_version_validated_and_measured(made):
    original = made["compact"]
    region = original["regions"][1]
    changed = depth.apply_changes(original, [
        f'{region["id"]} d=.4 path="M0 0H500V500H0Z"',
        'm1.90 d=.9 path="M600 600H700V700H600Z"'], "m1.e1")
    assert changed["id"] == "m1.e1" and changed["parent"] == "m1"
    assert depth.region_of(changed, region["id"])["depth"] == 0.4
    assert changed["regions"][-1]["id"] == "m1.90" or depth.region_of(changed, "m1.90")
    # The original map is untouched; the raw depth never changes.
    assert depth.region_of(original, region["id"])["depth"] != 0.4
    assert "Edited from m1" in depth.compact(changed)


@pytest.mark.parametrize("change, said", [
    ('m1.3 d=1.4 path="M0 0H10V10H0Z"', "from 0 to 1"),
    ('m1.3 d=.4 path="M0 0H1200V10H0Z"', "inside 0–1000"),
    ('m1.3 d=.4 path="M0 0L100 100H0L100 0Z"', "crosses itself"),
    ("remove m1.0", "base region"),
    ('m2.3 d=.4 path="M0 0H10V10H0Z"', "start with m1"),
])
def test_an_edit_that_breaks_the_map_is_refused(made, change, said):
    with pytest.raises(depth.MapError, match=said):
        depth.apply_changes(made["compact"], [change], "m1.e1")


def test_exact_values_come_from_the_raw_array():
    array = scene()
    box = depth.depth_at(array, box=[0, 0, 500, 500])
    assert box["min"] <= box["median"] <= box["max"]
    line = depth.depth_at(array, line=[[500, 600], [500, 990]], samples=5)["line"]
    assert len(line) == 5 and line[-1][2] > line[0][2]  # the floor nears the camera
    assert depth.depth_at(array, points=[[500, 0]])["points"][0][2] is None  # invalid


def test_detail_is_finer_beside_the_whole_map(made):
    array = scene()
    target = [region for region in made["compact"]["regions"] if region.get("gradient")][0]
    found = depth.detail(array, made["compact"], region=target["id"])
    assert found["regions"] and all(region["id"].startswith(target["id"] + ".")
                                    for region in found["regions"])
    x1, y1, x2, y2 = found["box"]
    for region in found["regions"]:
        for path in region["subpaths"]:
            assert all(x1 - 1 <= x <= x2 + 1 and y1 - 1 <= y <= y2 + 1 for x, y in path)
    assert "the whole map, which is unchanged" in depth.detail_text(found)


def test_a_budget_coarsens_and_never_drops_coverage():
    array = scene()
    tight = depth.within_budget(array, 220, identifier="m1", source="d1")
    assert tight["regions"][0].get("base")
    painted, owner = depth.rasterize(tight, 100, 80)
    assert (owner >= 0).all()


def test_standard_vectorization_is_quick():
    array = scene()
    depth.vectorize(array, quality="standard")
    started = time.perf_counter()
    depth.vectorize(array, quality="standard")
    assert time.perf_counter() - started < 1.5  # §14's 150 ms, with room for a busy CI


def test_the_note_line_says_what_the_map_shows(made):
    text = depth.note_text(made["compact"], "d1", "@image.3")
    first = text.splitlines()[0]
    assert first.startswith("Depth d1 (current) of @image.3, estimated:")
    assert "Map m1, compact" in first
    assert depth.short_line("d1", "@image.3", "m1", "m2").endswith("superseded by m2.")


def test_the_person_is_called_nearest_only_when_nothing_is_nearer():
    """On a real photo the ground at the foot of the frame is nearer than the person:
    the line once said "nearest the person ..., nearest at [...]" there."""
    def region(depth_value, box, person=None):
        x1, y1, x2, y2 = box
        found = {"depth": depth_value, "subpaths": [[[x1, y1], [x2, y1], [x2, y2],
                                                     [x1, y2]]]}
        if person:
            found["person"] = person
        return found

    wall = region(0.05, (0, 0, 1000, 300))
    person = region(0.6, (400, 100, 600, 900), person=1)
    behind = depth.summary({"regions": [wall, person, region(0.86, (0, 700, 1000, 1000))]})
    assert behind.startswith("the person (centre, .6–.6), nearest at [0,700,1000,1000] (.86)")
    assert "nearest the person" not in behind
    front = depth.summary({"regions": [wall, person, region(0.3, (0, 700, 1000, 1000))]})
    assert front.startswith("nearest the person (centre, .6–.6), farthest at")

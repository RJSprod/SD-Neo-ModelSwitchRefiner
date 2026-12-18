"""Enhanced deep vision: the spatial tools ``@deepvision`` operates (docs/30-spatial.md).

The switch, the depth map's default detail, and one message's spatial work: pose and
depth made (or read from the sidecar) for its pictures before its first look, the
operations of §7 the model may choose inside its rounds, and the findings that reach
the pictures' notes. The geometry is :mod:`mc_spatial_geometry`'s, the depth map
:mod:`mc_spatial_depth`'s, the pose words :mod:`mc_spatial_pose`'s and the models
:mod:`mc_spatial_runtime`'s; nothing here computes what they do.

Off is off (§9.1): nothing in this module runs while the switch is off, and the
callers leave their requests exactly as they were.

Nothing here logs a picture, a path or a word anybody wrote: ids, devices, counts.
"""

from __future__ import annotations

import json
import logging
import math

logger = logging.getLogger("model_chain")

SWITCH = "spatial_enhanced"
QUALITY = "spatial_depth_quality"
POSE, DEPTH, SPATIAL = "pose", "depth", "spatial"
RECIPES = (POSE, DEPTH, SPATIAL)
"""The dedicated calls: ``@deepvision.pose``, ``.depth`` and ``.spatial`` (§7)."""
FINDING_TOOLS = (POSE, DEPTH)
"""The tools of the findings that carry spatial data: these are left out of prompts
while the switch is off, and a newer one supersedes an older one of its picture."""
OPS = ("pose", "pose_detail", "depth", "depth_detail", "depth_at", "depth_check",
       "depth_map_set", "depth_svg", "lift", "turn", "limb", "preset", "camera", "view",
       "use")
MAX_OPS = 16
"""Spatial operations a message may take, apart from its picture looks (§7)."""
OFF_STATUS = "Enhanced deep vision is off"
PREPARING = "Deep vision: reading pose and depth…"
OPERATING = "Deep vision: working out the geometry…"

LIMBS = ("r_arm", "l_arm", "r_leg", "l_leg", "head")
ACTIONS = ("raise", "lower", "bend", "straighten", "forward", "back", "out", "in")
PRESETS = ("standing", "sitting", "walking", "arms_crossed", "hands_on_hips", "t_pose",
           "kneeling")


class SpatialError(ValueError):
    """An operation that cannot be done, in a sentence for the model."""


# ------------------------------------------------------------- the switch --

def enabled() -> bool:
    """Whether Enhanced deep vision is on, for every Conversation+ thread. Off when the
    preference cannot be read."""
    try:
        import mc_llm_state

        return bool(mc_llm_state.preferences().get(SWITCH))
    except Exception:
        logger.debug("Model Chain: the Enhanced deep vision switch could not be read",
                     exc_info=True)
        return False


def set_enabled(on: bool) -> bool:
    """Turn it on or off. Off stops the worker, so it holds no RAM (§9.1)."""
    import mc_llm_state

    mc_llm_state.remember(**{SWITCH: bool(on)})
    if not on:
        try:
            import mc_spatial_runtime

            mc_spatial_runtime.stop("Enhanced deep vision was turned off")
        except Exception:
            logger.debug("Model Chain: the spatial worker could not be stopped",
                         exc_info=True)
    logger.info("Model Chain: Enhanced deep vision is %s", "on" if on else "off")
    return bool(on)


def default_quality() -> str:
    import mc_spatial_depth

    try:
        import mc_llm_state

        chosen = str(mc_llm_state.preferences().get(QUALITY) or "")
    except Exception:
        chosen = ""
    return chosen if chosen in mc_spatial_depth.QUALITIES else mc_spatial_depth.DEFAULT


def set_quality(quality: str) -> str:
    import mc_llm_state
    import mc_spatial_depth

    if quality not in mc_spatial_depth.QUALITIES:
        raise SpatialError("Depth map detail is compact, standard or detailed.")
    mc_llm_state.remember(**{QUALITY: quality})
    return quality


# ---------------------------------------------------------- the schema --

def args_schema() -> dict:
    """What a ``spatial`` look's ``args`` may hold, for every op at once (llama-server
    makes a grammar of it with the rest of the plan)."""
    number = {"type": "number"}
    point = {"type": "array", "items": number, "minItems": 2, "maxItems": 2}
    box = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1000},
           "minItems": 4, "maxItems": 4}
    return {"type": "object", "additionalProperties": False, "properties": {
        "picture": {"type": "integer", "minimum": 1},
        "id": {"type": "string"}, "person": {"type": "integer", "minimum": 1},
        "retry": {"type": "boolean"},
        "quality": {"type": "string", "enum": ["compact", "standard", "detailed"]},
        "budget": {"type": "integer", "minimum": 100},
        "map": {"type": "string"}, "region": {"type": "string"}, "box": box,
        "depth": {"type": "string"},
        "points": {"type": "array", "items": point, "maxItems": 64},
        "line": {"type": "array", "items": point, "minItems": 2, "maxItems": 2},
        "samples": {"type": "integer", "minimum": 2, "maximum": 64},
        "changes": {"type": "array", "items": {"type": "string"}, "maxItems": 64},
        "pose": {"type": "string"},
        "of": {"type": "string", "enum": ["body", "head", "torso"]},
        "degrees": number, "axis": {"type": "string", "enum": ["x", "y", "z"]},
        "limb": {"type": "string", "enum": list(LIMBS)},
        "action": {"type": "string", "enum": list(ACTIONS)},
        "name": {"type": "string", "enum": list(PRESETS)},
        "orbit": point, "distance": number,
        "height": {"type": ["string", "number"]}, "target": {"type": "string"},
        "roll": number, "fov": number, "focal_mm": number,
        "projection": {"type": "string", "enum": ["perspective", "fisheye"]},
        "fisheye_k": {"type": "array", "items": number, "maxItems": 4},
        "relative": {"type": "boolean"}}}


TOOL_WORDS = (
    "spatial -- pose, depth and 3D geometry, worked out for you (no picture is shown): "
    "give op and args. Every op takes picture (its number above, default 1). Ops: "
    "pose (retry: true for a fresh try); pose_detail (id, person: all 17 points); "
    "depth (quality compact, standard or detailed, or budget in tokens); depth_detail "
    "(map, and region or box: that part finer); depth_at (points, or line with samples, "
    "or box: exact values); depth_check (map: its error); depth_map_set (map, changes: "
    "whole region lines, or \"remove m1.4\"); depth_svg (map); lift (pose, depth, person: "
    "a 3D skeleton); turn (of body, head or torso, degrees, axis: turns the subject, the "
    "camera stays; positive turns toward their own left); limb (limb, action, degrees); "
    "preset (name); camera (orbit [yaw, pitch], distance, height, target, roll, fov or "
    "focal_mm, projection, fisheye_k: moves the camera, the subject stays); view (id); "
    "use (id: makes a version the one the next layout and prompt use). Turn, limb, "
    "preset and camera work on id (a skeleton or version; default the last one), "
    "relative unless relative is false.")


# ------------------------------------------------------- one message's work --

class Session:
    """The spatial work of one ``@deepvision`` message, over its pictures.

    ``choices``: :class:`mc_llm_deep_vision.Candidate` each. ``character``: whose notes
    the findings grow. ``quality``: the depth map's detail when nothing asks for one.
    ``replies``: the digests of the thread's replies, where a finding already carried
    is not written again.
    """

    def __init__(self, choices, character: str = "", quality: str = "",
                 runtime=None, replies=()):
        self.choices = [choice for choice in choices if not getattr(choice, "video", False)]
        self.character = str(character or "")
        self.quality = quality or default_quality()
        self.replies = set(replies or ())
        self.left = MAX_OPS
        self.findings: list = []
        """``(record, word, tool, text, mark)`` each, for :func:`mc_llm_deep_vision.keep`."""
        self.last: dict = {}
        """The skeleton or version each picture's geometry last made, by record."""
        self.used = 0
        self._runtime = runtime
        self._broken = ""
        """The worker's failure, once it failed to start or answer: said again for
        every later picture rather than waited for again."""

    # -- the pieces --------------------------------------------------------- #

    def runtime(self):
        if self._runtime is None:
            import mc_spatial_runtime

            self._runtime = mc_spatial_runtime
        return self._runtime

    def _model(self, job: str, *args):
        """The worker's ``pose`` or ``depth``. A failure of the worker itself -- not
        installed, not started, ended -- is remembered for the rest of the message."""
        if self._broken:
            raise SpatialError(self._broken)
        try:
            return getattr(self.runtime(), job)(*args)
        except Exception as error:
            if type(error).__name__ == "SpatialRuntimeError":
                self._broken = _sentence(error)
            raise

    def picture(self, args) -> object:
        number = int((args or {}).get("picture") or 1)
        if not 1 <= number <= len(self.choices):
            raise SpatialError(f"There is no picture {number} here; there "
                               f"{'is' if len(self.choices) == 1 else 'are'} "
                               f"{len(self.choices)}.")
        return self.choices[number - 1]

    def _file(self, choice):
        found = choice.file()
        if found is None:
            raise SpatialError(f"{choice.word or 'That picture'} could not be opened.")
        return found

    def _pose_settings(self, record: str) -> dict:
        return _chosen_settings(record, POSE)

    def pose(self, choice, fresh: bool = False) -> tuple:
        """The picture's active pose: ``(id, people)``, made when there is none (or when
        ``fresh``). ``("", [])`` for a picture known to have nobody in it."""
        import mc_spatial_pose as pose
        import mc_spatial_store as store

        record = choice.record
        if not fresh:
            current = store.active_item(record, "pose")
            if current is not None:
                return current["id"], list(current["data"].get("people") or [])
            if store.flag(record, "no_person"):
                return "", []
        settings = self._pose_settings(record)
        found = self._model("pose", self._file(choice), settings)
        people = [pose.person(person["points"], person.get("box"), person.get("score", 1.0))
                  for person in found["people"]]
        provenance = {"model": "rtmpose-m", "detector": "yolox-m-humanart",
                      "settings": settings, "device": found.get("device"),
                      "ms": found.get("elapsed_ms"), "width": found.get("width"),
                      "height": found.get("height")}
        if not people:
            store.set_flag(record, no_person=True)
            identifier = store.add(record, store.POSE, {"people": []}, provenance=provenance)
            return "", []
        store.set_flag(record, no_person=False)
        identifier = store.add(record, store.POSE, {"people": people,
                                                    "aspect": _aspect(found)},
                               provenance=provenance, active=True)
        return identifier, people

    def depth(self, choice, fresh: bool = False) -> tuple:
        """The picture's active depth: ``(id, array)``, made when there is none."""
        import mc_spatial_store as store

        record = choice.record
        if not fresh:
            current = store.active_item(record, "depth")
            if current is not None:
                array = store.load_depth(record, current["id"])
                if array is not None:
                    return current["id"], array
        settings = _chosen_settings(record, DEPTH)
        array, info = self._model("depth", self._file(choice), settings)
        identifier = store.add(record, store.DEPTH,
                               {"shape": list(array.shape)},
                               provenance={"model": "depth-anything-v2-small",
                                           "input": int(settings.get("input") or 518),
                                           "settings": settings,
                                           "device": info.get("device"),
                                           "ms": info.get("elapsed_ms")},
                               active=True)
        store.save_depth(record, identifier, array)
        return identifier, array

    def map(self, choice, depth_id: str, array, people, quality: str = "",
            budget: int = 0, fresh: bool = False) -> dict:
        """The active map of that depth at ``quality`` (or within ``budget`` tokens),
        made when there is none."""
        import mc_spatial_depth as depth
        import mc_spatial_store as store

        record = choice.record
        quality = quality if quality in depth.QUALITIES else self.quality
        if not fresh and not budget:
            current = store.active_item(record, "map")
            if (current is not None and current["made_from"].get("depth") == depth_id
                    and current["data"].get("quality") == quality):
                found = store.load_map(record, current["id"])
                if found is not None:
                    return found
        identifier = store.next_id(record, store.MAP)
        if budget:
            made = depth.within_budget(array, int(budget), identifier=identifier,
                                       source=depth_id, people=people, word=choice.word)
        else:
            made = depth.vectorize(array, quality=quality, identifier=identifier,
                                   source=depth_id, people=people)
        kept = store.add(record, store.MAP, {"quality": made.get("quality"),
                                             "regions": len(made.get("regions") or [])},
                         provenance={"quality": made.get("quality"),
                                     "error": (made.get("error") or {}).get("rmse")},
                         made_from={"depth": depth_id}, active=True)
        made["id"] = kept
        store.save_map(record, kept, made)
        return made

    def _people_of(self, record: str) -> list:
        import mc_spatial_store as store

        current = store.active_item(record, "pose")
        return list(current["data"].get("people") or []) if current else []

    # -- the findings ------------------------------------------------------- #

    def _noted(self, record: str, tool: str, identifier: str) -> bool:
        """Whether this thread carries that finding already, or this message found it."""
        import mc_llm_picture_notes as notes

        if any(found[0] == record and found[2] == tool and found[4]["id"] == identifier
               for found in self.findings):
            return True
        return notes.has_spatial(record, self.character, tool, identifier,
                                 thread=self.replies)

    def _find(self, choice, tool: str, identifier: str, text: str, short: str,
              force: bool = False) -> None:
        """A finding for the note, unless the thread carries this one already
        (``force``: a dedicated call writes it again, §7 -- once a message)."""
        if not identifier:
            return
        if force:
            if any(found[0] == choice.record and found[2] == tool
                   and found[4]["id"] == identifier for found in self.findings):
                return
        elif self._noted(choice.record, tool, identifier):
            return
        self.findings.append((choice.record, choice.word, tool, text,
                              {"id": identifier, "short": short}))

    def pose_finding(self, choice, identifier: str, people: list, array=None,
                     force: bool = False, view: str = "") -> str:
        import mc_spatial_depth as depth
        import mc_spatial_pose as pose

        sampler = depth.sampler(array) if array is not None else None
        text = pose.note_text(identifier, choice.word, people, depth_at=sampler, view=view)
        count = len(people)
        short = (f"Pose {identifier} of {choice.word or 'the picture'}, estimated: {count} "
                 f"{'person' if count == 1 else 'people'}.")
        self._find(choice, POSE, identifier, text, short, force)
        return text

    def depth_finding(self, choice, depth_id: str, made: dict, force: bool = False) -> str:
        import mc_spatial_depth as depth

        text = depth.note_text(made, depth_id, choice.word)
        short = (f"Depth {depth_id} of {choice.word or 'the picture'}, estimated: map "
                 f"{made['id']}.")
        self._find(choice, DEPTH, made["id"], text, short, force)
        return text

    # -- before the first look --------------------------------------------- #

    def prepare(self, recipe: str = "", stopped=None) -> str:
        """Pose and depth for every picture (§7: with every look), fresh for a dedicated
        call; the text that goes on the wire before the first round. Never raises: a
        picture that cannot be read says so. ``stopped()``: true once the message's
        time is up, when the pictures not yet read are left."""
        if not self.choices:
            return ""
        wants_pose = recipe != DEPTH
        wants_depth = recipe != POSE
        fresh_pose = recipe in (POSE, SPATIAL)
        fresh_depth = recipe in (DEPTH, SPATIAL)
        lines = ["[Deep vision: spatial] Worked out from the pictures, estimated. "
                 "Coordinates are 0-1000 across and down, origin top-left; left and right "
                 "are each person's own; depth is 0-1, 1 nearest, for that picture only."]
        for number, choice in enumerate(self.choices, 1):
            if stopped is not None and stopped():
                lines.append(f"Picture {number}: not read, the time for looking ran out.")
                continue
            try:
                said = self._prepare_one(choice, wants_pose, wants_depth, fresh_pose,
                                         fresh_depth, recipe == SPATIAL)
            except Exception as error:
                logger.info("Model Chain: deep vision — pose and depth could not be read "
                            "for a picture (%s)", type(error).__name__)
                said = (f"{choice.word or f'Picture {number}'}: pose and depth could not be "
                        f"read ({_sentence(error)}).")
            lines.append(f"Picture {number}: {said}")
        return "\n\n".join(lines)

    def _prepare_one(self, choice, wants_pose, wants_depth, fresh_pose, fresh_depth,
                     lift) -> str:
        parts = []
        depth_id, array, made = "", None, None
        if wants_depth:
            depth_id, array = self.depth(choice, fresh=fresh_depth)
        pose_id, people = ("", [])
        if wants_pose:
            pose_id, people = self.pose(choice, fresh=fresh_pose)
        elif array is not None:
            people = self._people_of(choice.record)
        if wants_depth:
            made = self.map(choice, depth_id, array, people, fresh=fresh_depth)
        if wants_pose:
            if pose_id:
                if array is None:
                    import mc_spatial_store as store

                    current = store.active(choice.record, "depth")
                    array = store.load_depth(choice.record, current) if current else None
                parts.append(self.pose_finding(choice, pose_id, people, array,
                                               force=fresh_pose))
            else:
                parts.append(f"No person was found in {choice.word or 'the picture'}.")
        if made is not None:
            parts.append(self.depth_finding(choice, depth_id, made, force=fresh_depth))
        if lift and pose_id and array is not None:
            parts.append(self._lift(choice, pose_id, depth_id, people, array, 1))
        return "\n".join(parts)

    # -- the operations ------------------------------------------------------ #

    def run(self, op: str, args: dict | None = None) -> str:
        """One operation (§7), answered in words for the wire. A refusal is answered too,
        in a sentence: the model is told why, and may try again."""
        args = dict(args or {})
        if self.left <= 0:
            return f"[Deep vision: spatial] No spatial operations are left ({MAX_OPS} a message)."
        self.left -= 1
        self.used += 1
        handler = getattr(self, f"_op_{op}", None) if op in OPS else None
        if handler is None:
            return f"[Deep vision: spatial] There is no operation called {op!r}."
        try:
            said = handler(args)
        except Exception as error:
            logger.info("Model Chain: deep vision — spatial %s could not be done (%s)", op,
                        type(error).__name__)
            said = f"That could not be done: {_sentence(error)}"
        return f"[Deep vision: spatial {op}] {said}"

    def _op_pose(self, args):
        choice = self.picture(args)
        identifier, people = self.pose(choice, fresh=bool(args.get("retry")))
        if not identifier:
            return f"No person was found in {choice.word or 'the picture'}."
        array = self._array(choice)
        return self.pose_finding(choice, identifier, people, array,
                                 force=bool(args.get("retry")))

    def _op_pose_detail(self, args):
        import mc_spatial_pose as pose
        import mc_spatial_store as store

        choice = self.picture(args)
        identifier = str(args.get("id") or store.active(choice.record, "pose"))
        found = store.item(choice.record, identifier)
        if found is None or found["kind"] != store.POSE:
            raise SpatialError(f"There is no pose {identifier or ''} for that picture.")
        people = pose.ordered(found["data"].get("people") or [])
        number = int(args.get("person") or 1)
        if not 1 <= number <= len(people):
            raise SpatialError(f"Pose {identifier} has {len(people)} people.")
        return pose.detail(people[number - 1], number)

    def _array(self, choice):
        import mc_spatial_store as store

        current = store.active(choice.record, "depth")
        return store.load_depth(choice.record, current) if current else None

    def _op_depth(self, args):
        choice = self.picture(args)
        depth_id, array = self.depth(choice)
        people = self._people_of(choice.record)
        made = self.map(choice, depth_id, array, people, quality=str(args.get("quality") or ""),
                        budget=int(args.get("budget") or 0))
        text = self.depth_finding(choice, depth_id, made)
        joints = _joint_depths(people, array)
        return text + (("\n" + joints) if joints else "")

    def _map_of(self, choice, args) -> tuple:
        import mc_spatial_store as store

        identifier = str(args.get("map") or store.active(choice.record, "map"))
        found = store.load_map(choice.record, identifier) if identifier else None
        if found is None:
            raise SpatialError(f"There is no map {identifier or ''} for that picture; ask "
                               "for depth first.")
        depth_id = str(found.get("source") or "")
        array = store.load_depth(choice.record, depth_id) if depth_id else None
        if array is None:
            raise SpatialError(f"The depth {depth_id} that map was made from is not kept.")
        return identifier, found, array

    def _op_depth_detail(self, args):
        import mc_spatial_depth as depth

        choice = self.picture(args)
        _identifier, found, array = self._map_of(choice, args)
        made = depth.detail(array, found, region=str(args.get("region") or ""),
                            box=args.get("box"), quality=str(args.get("quality") or ""))
        return depth.detail_text(made)

    def _op_depth_at(self, args):
        import mc_spatial_depth as depth
        import mc_spatial_store as store

        choice = self.picture(args)
        identifier = str(args.get("depth") or store.active(choice.record, "depth"))
        array = store.load_depth(choice.record, identifier) if identifier else None
        if array is None:
            raise SpatialError("There is no depth for that picture yet; ask for depth first.")
        found = depth.depth_at(array, points=args.get("points"), line=args.get("line"),
                               samples=int(args.get("samples") or 9), box=args.get("box"))
        return f"Depth {identifier}, from the raw values (1 nearest): " + json.dumps(found)

    def _op_depth_check(self, args):
        import mc_spatial_depth as depth

        choice = self.picture(args)
        identifier, found, array = self._map_of(choice, args)
        error = depth.measure(found, array)
        regions = error.get("regions") or {}
        worst = sorted(regions.items(), key=lambda pair: -(pair[1] or 0))[:12]
        listed = ", ".join(f"{name} {value:.3f}" for name, value in worst if value is not None)
        if error.get("rmse") is None:
            return f"Map {identifier} could not be measured: its depth has no valid values."
        top = error.get("worst")
        named = f"{top[0]} ({top[1]:.3f})" if top else "none"
        return (f"Map {identifier} against its raw depth: RMSE {error['rmse']:.3f}, worst "
                f"region {named}. By region, worst first: {listed or 'nothing measured'}.")

    def _op_depth_map_set(self, args):
        import mc_spatial_depth as depth
        import mc_spatial_store as store

        choice = self.picture(args)
        identifier, found, array = self._map_of(choice, args)
        changes = args.get("changes") or []
        new_id = store.next_id(choice.record, store.MAP, parent=identifier)
        made = depth.apply_changes(found, changes, new_id)
        made["error"] = depth.measure(made, array)
        kept = store.add(choice.record, store.MAP, {"quality": made.get("quality"),
                                                    "regions": len(made["regions"])},
                         provenance={"changes": list(changes)[:64]},
                         made_from={"depth": str(found.get("source") or "")},
                         parent=identifier, active=True)
        made["id"] = kept
        store.save_map(choice.record, kept, made)
        return depth.compact(made, choice.word, str(found.get("source") or ""))

    def _op_depth_svg(self, args):
        import mc_spatial_depth as depth
        import mc_spatial_store as store

        choice = self.picture(args)
        identifier, found, _array = self._map_of(choice, args)
        store.write_file(choice.record, f"{identifier}.svg", depth.svg(found))
        return (f"The full SVG of map {identifier} was written to the picture's spatial data, "
                "where the library's Spatial view shows it and can export it.")

    def _lift(self, choice, pose_id, depth_id, people, array, person: int) -> str:
        import mc_spatial_depth as depth
        import mc_spatial_geometry as geometry
        import mc_spatial_pose as pose
        import mc_spatial_store as store

        ordered = pose.ordered(people)
        if not 1 <= person <= len(ordered):
            raise SpatialError(f"Pose {pose_id} has {len(ordered)} people.")
        found = store.item(choice.record, pose_id) or {}
        aspect = float((found.get("data") or {}).get("aspect") or 1.0)
        skeleton = geometry.lift(ordered[person - 1],
                                 depth_at=depth.sampler(array) if array is not None else None,
                                 aspect=aspect)
        skeleton["person"] = person
        identifier = store.add(choice.record, store.SKELETON, skeleton,
                               provenance={"method": "geometric"},
                               made_from={"pose": pose_id, "depth": depth_id})
        self.last[choice.record] = identifier
        return geometry.skeleton_words(identifier, skeleton)

    def _op_lift(self, args):
        import mc_spatial_store as store

        choice = self.picture(args)
        pose_id = str(args.get("pose") or "")
        if pose_id:
            found = store.item(choice.record, pose_id)
            if found is None or found["kind"] != store.POSE:
                raise SpatialError(f"There is no pose {pose_id} for that picture.")
            people = list(found["data"].get("people") or [])
        else:
            pose_id, people = self.pose(choice)
        if not pose_id:
            raise SpatialError("There is nobody in that picture to lift.")
        depth_id = str(args.get("depth") or "")
        array = store.load_depth(choice.record, depth_id) if depth_id else None
        if array is None:
            depth_id, array = self.depth(choice)
        return self._lift(choice, pose_id, depth_id, people, array,
                          int(args.get("person") or 1))

    def _skeleton(self, choice, args) -> tuple:
        """The skeleton or version an edit works on: ``id``, else the last this message
        made for the picture, else the newest kept, else a lift of the active pose."""
        import mc_spatial_store as store

        identifier = str(args.get("id") or self.last.get(choice.record) or "")
        if not identifier:
            kept = [entry for entry in store.items(choice.record)
                    if entry["kind"] in (store.SKELETON, store.VIEW)
                    and entry.get("state") != store.OUTDATED]
            identifier = kept[-1]["id"] if kept else ""
        if not identifier:
            self._op_lift({"picture": args.get("picture") or 1})
            identifier = self.last.get(choice.record, "")
        found = store.item(choice.record, identifier)
        if found is None or found["kind"] not in (store.SKELETON, store.VIEW):
            raise SpatialError(f"There is no skeleton or version {identifier} for that "
                               "picture.")
        return identifier, found

    def _version(self, choice, parent: str, found: dict, made: dict, notes, changed: str,
                 operation: dict) -> str:
        import mc_spatial_geometry as geometry
        import mc_spatial_store as store

        made_from = dict(found.get("made_from") or {})
        identifier = store.add(choice.record, store.VIEW, made,
                               provenance={"operations": [operation]},
                               made_from=made_from, parent=parent)
        self.last[choice.record] = identifier
        return geometry.answer(identifier, parent, changed, made, notes)

    def _op_turn(self, args):
        import mc_spatial_geometry as geometry

        choice = self.picture(args)
        parent, found = self._skeleton(choice, args)
        of = str(args.get("of") or "body")
        degrees = float(args.get("degrees") or 0.0)
        made, notes = geometry.turn(found["data"], of=of, degrees=degrees,
                                    axis=str(args.get("axis") or "y"),
                                    relative=args.get("relative", True) is not False)
        return self._version(choice, parent, found, made, notes,
                             f"turned the {of} {degrees:g}°", {"op": "turn", **args})

    def _op_limb(self, args):
        import mc_spatial_geometry as geometry

        choice = self.picture(args)
        parent, found = self._skeleton(choice, args)
        which = str(args.get("limb") or "")
        action = str(args.get("action") or "")
        if which not in LIMBS or action not in ACTIONS:
            raise SpatialError("limb is r_arm, l_arm, r_leg, l_leg or head; action is "
                               + ", ".join(ACTIONS) + ".")
        degrees = float(args.get("degrees") if args.get("degrees") is not None else 45.0)
        made, notes = geometry.limb(found["data"], which, action, degrees)
        return self._version(choice, parent, found, made, notes,
                             f"{action} the {which.replace('_', ' ')} {degrees:g}°",
                             {"op": "limb", **args})

    def _op_preset(self, args):
        import mc_spatial_geometry as geometry

        choice = self.picture(args)
        parent, found = self._skeleton(choice, args)
        name = str(args.get("name") or "")
        made, notes = geometry.preset(found["data"], name)
        return self._version(choice, parent, found, made, notes,
                             f"the {name.replace('_', ' ')} preset", {"op": "preset", **args})

    def _op_camera(self, args):
        import mc_spatial_geometry as geometry

        choice = self.picture(args)
        parent, found = self._skeleton(choice, args)
        changes = {key: args[key] for key in ("orbit", "distance", "height", "target", "roll",
                                              "fov", "focal_mm", "projection", "fisheye_k",
                                              "relative") if key in args}
        if not changes:
            raise SpatialError("Say what the camera does: orbit, distance, height, target, "
                               "roll, fov or focal_mm, projection or fisheye_k.")
        made, notes = geometry.camera(found["data"], changes)
        moved = ", ".join(key for key in changes if key != "relative")
        return self._version(choice, parent, found, made, notes, f"moved the camera ({moved})",
                             {"op": "camera", **args})

    def _op_view(self, args):
        import mc_spatial_geometry as geometry
        import mc_spatial_store as store

        choice = self.picture(args)
        identifier = str(args.get("id") or "")
        found = store.item(choice.record, identifier)
        if found is None or found["kind"] not in (store.SKELETON, store.VIEW):
            raise SpatialError(f"There is no skeleton or version {identifier} for that "
                               "picture.")
        state = " It is outdated: the pose it was made from is no longer the active one." \
            if found.get("state") == store.OUTDATED else ""
        return geometry.answer(identifier, found.get("parent") or identifier,
                               "as it was kept", found["data"]) + state

    def _op_use(self, args):
        import mc_spatial_geometry as geometry
        import mc_spatial_pose as pose
        import mc_spatial_store as store

        choice = self.picture(args)
        identifier = str(args.get("id") or self.last.get(choice.record) or "")
        found = store.item(choice.record, identifier)
        if found is None or found["kind"] != store.VIEW:
            raise SpatialError(f"There is no version {identifier} for that picture to use.")
        store.make_active(choice.record, identifier)
        person = geometry.as_person(found["data"])
        text = pose.note_text(identifier, choice.word, [person], view=identifier)
        self.findings.append((choice.record, choice.word, POSE, text,
                              {"id": identifier, "short": f"Pose view {identifier} of "
                               f"{choice.word or 'the picture'}, estimated.", "view": True}))
        return (f"Version {identifier} is now the one the next layout and prompt of "
                f"{choice.word or 'the picture'} use.\n{text}")

    # -- for .layout -------------------------------------------------------- #

    def people_boxes(self, choice) -> list:
        """The boxes of the people a ``.layout`` of ``choice`` puts in as its characters,
        left to right: the active view's projected person when one is in use, else the
        active pose's people (§9)."""
        return [entry["box"] for entry in self._laid_out(choice.record)]

    def people_parts(self, choice) -> list:
        """The people of ``choice`` a ``.layout`` puts in, left to right, as
        :meth:`people_boxes` finds them, each ``{"box", "parts"}``: the person's box and a
        box for each part the pose could see (:func:`mc_spatial_pose.part_boxes`)."""
        return self._laid_out(choice.record)

    def _laid_out(self, record: str) -> list:
        import mc_spatial_geometry as geometry
        import mc_spatial_pose as pose
        import mc_spatial_store as store

        view = store.active_item(record, "view")
        if view is not None and view.get("state") != store.OUTDATED:
            found = geometry.as_person(view["data"])
            aspect = float(view["data"].get("aspect") or 1.0)
            return [{"box": list(found["box"]), "parts": pose.part_boxes(found, aspect)}]
        current = store.active_item(record, "pose")
        aspect = float(((current or {}).get("data") or {}).get("aspect") or 1.0)
        return [{"box": list(found["box"]), "parts": pose.part_boxes(found, aspect)}
                for found in pose.ordered(self._people_of(record))]


# ------------------------------------------------------------ the inspector --

POSE_RETRIES = (
    {"flip": True},
    {"threshold": 0.2},
    {"threshold": 0.45},
    {"padding": 1.1},
    {"padding": 1.4},
    {"flip": True, "threshold": 0.2},
    {"flip": True, "padding": 1.4},
    {"threshold": 0.15, "padding": 1.3},
    {"flip": True, "threshold": 0.45, "padding": 1.1},
    {"flip": True, "threshold": 0.25, "padding": 1.2})
"""A pose retry's settings, one a try (§11): each changes a real setting -- the flip
test, the detector's threshold, the crop's padding -- rather than repeating one. The
model's size stays -m: the only pose model installed."""
DEPTH_RETRIES = ({"input": 770}, {"input": 518})
"""A depth retry's: the model's working size, 770 or 518 on the short side."""
RETRIES = {POSE: POSE_RETRIES, DEPTH: DEPTH_RETRIES}


def _chosen_settings(record: str, kind: str) -> dict:
    """The settings of the last retry of ``kind`` chosen in the inspector, which a fresh
    try takes (§7)."""
    import mc_spatial_store as store

    chosen = store.flag(record, "settings") or {}
    return dict(chosen.get(kind) or {}) if isinstance(chosen, dict) else {}


def retry(record: str, source, kind: str, attempt: int, runtime=None) -> dict:
    """One of the inspector's retries (§11): a new candidate at ``attempt``'s settings,
    kept and never made active. ``{id, settings, people}`` or ``{id, settings, shape}``.
    Raises :class:`SpatialError` past the last setting, and the runtime's error for a
    worker that cannot answer."""
    import mc_spatial_pose as pose
    import mc_spatial_store as store

    variants = RETRIES.get(kind)
    if variants is None:
        raise SpatialError("A retry is of a pose or a depth.")
    if not 0 <= int(attempt) < len(variants):
        raise SpatialError(f"There are {len(variants)} different tries of a {kind}.")
    settings = dict(variants[int(attempt)])
    if runtime is None:
        import mc_spatial_runtime as runtime
    if kind == POSE:
        found = runtime.pose(source, settings)
        people = [pose.person(person["points"], person.get("box"), person.get("score", 1.0))
                  for person in found["people"]]
        identifier = store.add(record, store.POSE, {"people": people,
                                                    "aspect": _aspect(found)},
                               provenance={"model": "rtmpose-m", "detector": "yolox-m-humanart",
                                           "settings": settings, "retry": int(attempt) + 1,
                                           "device": found.get("device"),
                                           "ms": found.get("elapsed_ms"),
                                           "width": found.get("width"),
                                           "height": found.get("height")})
        return {"id": identifier, "settings": settings, "people": len(people)}
    array, info = runtime.depth(source, settings)
    identifier = store.add(record, store.DEPTH, {"shape": list(array.shape)},
                           provenance={"model": "depth-anything-v2-small",
                                       "input": int(settings["input"]), "settings": settings,
                                       "retry": int(attempt) + 1,
                                       "device": info.get("device"),
                                       "ms": info.get("elapsed_ms")})
    store.save_depth(record, identifier, array)
    return {"id": identifier, "settings": settings, "shape": list(array.shape)}


def next_attempt(record: str, kind: str) -> int:
    """The retry a press of the inspector's ×1 asks for next: the one after the last
    kept of ``kind``, so repeated presses go through the settings in turn. Raises
    :class:`SpatialError` once every setting has been tried."""
    import mc_spatial_store as store

    variants = RETRIES.get(kind)
    if variants is None:
        raise SpatialError("A retry is of a pose or a depth.")
    wanted = store.POSE if kind == POSE else store.DEPTH
    tried = [int((entry.get("provenance") or {}).get("retry") or 0)
             for entry in store.items(record) if entry["kind"] == wanted]
    attempt = max(tried, default=0)
    if attempt >= len(variants):
        raise SpatialError(f"Every one of the {len(variants)} different tries of a {kind} "
                           "has been made.")
    return attempt


def choose(record: str, identifier: str, character: str, quality: str = "") -> dict:
    """Make a candidate or version active from the inspector (§11): what depends on the
    one before is marked outdated, the settings it was made at are those a fresh try
    takes, and ``character``'s note of the picture gets a *pending* finding, which
    reaches the next reply saved in a thread that shows the picture (§4).
    ``{outdated, noted}``."""
    import mc_llm_picture_notes as notes
    import mc_spatial_depth as depth
    import mc_spatial_geometry as geometry
    import mc_spatial_pose as pose
    import mc_spatial_store as store

    found = store.item(record, identifier)
    if found is None:
        raise SpatialError(f"{identifier or 'That'} is not kept for this picture.")
    kind = found["kind"]
    if kind == store.SKELETON:
        raise SpatialError("A skeleton is used through a version of it: turn it, or use it "
                           "as it is from @deepvision.")
    outdated = store.make_active(record, identifier)
    settings = (found.get("provenance") or {}).get("settings")
    if kind in (store.POSE, store.DEPTH) and isinstance(settings, dict):
        chosen = store.flag(record, "settings") or {}
        chosen = dict(chosen) if isinstance(chosen, dict) else {}
        chosen[POSE if kind == store.POSE else DEPTH] = dict(settings)
        store.set_flag(record, settings=chosen)
    text, short, tool, mark = "", "", POSE, {}
    if kind == store.POSE:
        people = list(found["data"].get("people") or [])
        store.set_flag(record, no_person=not people)
        if people:
            current = store.active(record, "depth")
            array = store.load_depth(record, current) if current else None
            text = pose.note_text(identifier, "", people,
                                  depth_at=depth.sampler(array) if array is not None else None)
            count = len(people)
            short = (f"Pose {identifier} of the picture, estimated: {count} "
                     f"{'person' if count == 1 else 'people'}.")
    elif kind in (store.DEPTH, store.MAP):
        tool = DEPTH
        made = _map_for(record, identifier, found, quality or default_quality())
        depth_id = str(made.get("source") or identifier)
        text = depth.note_text(made, depth_id, "")
        short = f"Depth {depth_id} of the picture, estimated: map {made['id']}."
        identifier = made["id"]
    elif kind == store.VIEW:
        person = geometry.as_person(found["data"])
        text = pose.note_text(identifier, "", [person], view=identifier)
        short = f"Pose view {identifier} of the picture, estimated."
        mark = {"view": True}
    noted = False
    if text:
        noted = notes.add_finding(record, character, text, tool=tool, pending=True,
                                  spatial=dict(mark, id=identifier, short=short)) is not None
    return {"outdated": outdated, "noted": noted}


def _map_for(record: str, identifier: str, found: dict, quality: str) -> dict:
    """The map a depth made active is noted by: its active map when made from it, else
    one made now at ``quality``; a map made active is its own."""
    import mc_spatial_depth as depth
    import mc_spatial_store as store

    if found["kind"] == store.MAP:
        made = store.load_map(record, identifier)
        if made is None:
            raise SpatialError(f"Map {identifier} is not kept any more.")
        return made
    current = store.active_item(record, "map")
    if current is not None and current["made_from"].get("depth") == identifier:
        made = store.load_map(record, current["id"])
        if made is not None:
            return made
    array = store.load_depth(record, identifier)
    if array is None:
        raise SpatialError(f"The depth {identifier} is not kept any more.")
    pose_item = store.active_item(record, "pose")
    people = list(pose_item["data"].get("people") or []) if pose_item else []
    new_id = store.next_id(record, store.MAP)
    made = depth.vectorize(array, quality=quality, identifier=new_id, source=identifier,
                           people=people)
    kept = store.add(record, store.MAP, {"quality": made.get("quality"),
                                         "regions": len(made.get("regions") or [])},
                     provenance={"quality": made.get("quality"),
                                 "error": (made.get("error") or {}).get("rmse")},
                     made_from={"depth": identifier}, active=True)
    made["id"] = kept
    store.save_map(record, kept, made)
    return made


def lift_active(record: str, person: int = 1) -> str:
    """*Refresh from the active pose* (§5): a new skeleton of the active pose and depth.
    Answers its id."""
    import mc_spatial_depth as depth
    import mc_spatial_geometry as geometry
    import mc_spatial_pose as pose
    import mc_spatial_store as store

    found = store.active_item(record, "pose")
    if found is None or not found["data"].get("people"):
        raise SpatialError("There is no active pose with a person in it to lift.")
    people = pose.ordered(found["data"]["people"])
    if not 1 <= int(person) <= len(people):
        raise SpatialError(f"The active pose has {len(people)} people.")
    depth_id = store.active(record, "depth")
    array = store.load_depth(record, depth_id) if depth_id else None
    skeleton = geometry.lift(people[int(person) - 1],
                             depth_at=depth.sampler(array) if array is not None else None,
                             aspect=float(found["data"].get("aspect") or 1.0))
    skeleton["person"] = int(person)
    return store.add(record, store.SKELETON, skeleton, provenance={"method": "geometric"},
                     made_from={"pose": found["id"], "depth": depth_id})


def inspect(record: str) -> dict:
    """What the inspector shows of a picture's spatial data (§11): every candidate and
    version, the active ones, the people of each pose, each map's lines and each
    skeleton's joints in 3D and as projected. Reads; never runs a model."""
    import mc_spatial_depth as depth
    import mc_spatial_geometry as geometry
    import mc_spatial_pose as pose
    import mc_spatial_store as store

    active = {name: store.active(record, name) for name in ("pose", "depth", "map", "view")}
    shown = {"active": active, "no_person": bool(store.flag(record, "no_person")),
             "poses": [], "depths": [], "maps": [], "skeletons": [],
             "retries": {POSE: len(POSE_RETRIES), DEPTH: len(DEPTH_RETRIES)}}
    for entry in store.items(record):
        kind, identifier = entry["kind"], entry["id"]
        base = {"id": identifier, "at": entry.get("at"), "state": entry.get("state") or "",
                "parent": entry.get("parent") or "", "made_from": entry.get("made_from") or {},
                "provenance": _shown_provenance(entry.get("provenance") or {})}
        if kind == store.POSE:
            people = pose.ordered(entry["data"].get("people") or [])
            shown["poses"].append(dict(base, active=active["pose"] == identifier,
                                       people=people,
                                       words=[pose.person_block(found, number)
                                              for number, found in enumerate(people, 1)]))
        elif kind == store.DEPTH:
            shown["depths"].append(dict(base, active=active["depth"] == identifier,
                                        shape=entry["data"].get("shape")))
        elif kind == store.MAP:
            made = store.load_map(record, identifier) or {}
            shown["maps"].append(dict(base, active=active["map"] == identifier,
                                      quality=made.get("quality") or entry["data"].get("quality"),
                                      regions=len(made.get("regions") or []),
                                      error=(made.get("error") or {}).get("rmse"),
                                      text=depth.compact(made, "", str(made.get("source") or ""))
                                      if made else ""))
        elif kind in (store.SKELETON, store.VIEW):
            data = entry["data"]
            person = geometry.as_person(data)
            shown["skeletons"].append(dict(
                base, kind="view" if kind == store.VIEW else "skeleton",
                active=active["view"] == identifier,
                joints={name: [round(v, 3) for v in xyz]
                        for name, xyz in (data.get("joints") or {}).items()},
                inferred=list(data.get("inferred") or []),
                projected=person, words=geometry.description(data),
                camera=geometry.camera_words(data["camera"]) if data.get("camera") else ""))
    shown["bones"] = [list(bone) for bone in geometry.ORDER]
    shown["points"] = list(pose.COCO)
    shown["next"] = {kind: _tried(record, kind) for kind in (POSE, DEPTH)}
    return shown


def _tried(record: str, kind: str):
    """The next retry's number, or ``None`` once all are tried."""
    try:
        return next_attempt(record, kind)
    except SpatialError:
        return None


def _shown_provenance(provenance: dict) -> dict:
    """Provenance as the page shows it: what was used and where, never a path."""
    keep = ("model", "detector", "settings", "retry", "device", "ms", "input", "quality",
            "error", "method", "changes", "operations")
    return {key: provenance[key] for key in keep if key in provenance}


# --------------------------------------------------------------- helpers --

def _aspect(found: dict) -> float:
    try:
        return float(found.get("width") or 1) / float(found.get("height") or 1)
    except (TypeError, ValueError, ZeroDivisionError):
        return 1.0


def _joint_depths(people: list, array) -> str:
    """Depth at each person's joints (``depth``'s answer, §7)."""
    import mc_spatial_depth as depth
    import mc_spatial_pose as pose

    if array is None or not people:
        return ""
    read = depth.sampler(array)
    lines = []
    for number, found in pose.in_note(people)[0]:
        values = []
        for name in pose.NOTE_JOINTS:
            x, y, score = pose.point(found, name)
            if score < pose.SEEN:
                continue
            value = read(x, y)
            if math.isfinite(value):
                values.append(f"{name} {value:.2f}")
        if values:
            lines.append(f"Person {number}'s joints' depth: " + ", ".join(values) + ".")
    return "\n".join(lines)


def _sentence(error) -> str:
    """An error as the model is told it: its own words when it has some, else its kind."""
    said = str(error or "").strip()
    if not said or len(said) > 300:
        return type(error).__name__
    return said if said.endswith(".") else said + "."


def fit_layout(layout: dict, people: list) -> dict:
    """``.layout``'s layout with each detected person as a ``character`` item (§9), left
    to right: ``people`` each a box, or ``{"box", "parts"}``. The model's person of the
    same number takes the detected box, or else the nearest of its people; a person it
    did not write gets an item of its own. Each takes the number it was found as, and the
    model's parts of that person follow it. Then each part found takes its box, the
    model's item for it or one of its own (2026-12-18: "a box for the head, body, and
    limbs"), the largest people's first, while the layout has room
    (:data:`mc_plus_layout.MAX_ITEMS`). Its other items are left as they are."""
    import copy

    import mc_plus_layout

    if not people or not isinstance(layout, dict):
        return layout
    made = copy.deepcopy(layout)
    items = list(made.get("items") or [])
    found = [dict(entry, box=[int(round(value)) for value in entry["box"][:4]])
             if isinstance(entry, dict) else
             {"box": [int(round(value)) for value in list(entry)[:4]], "parts": {}}
             for entry in people]
    wholes = [index for index, item in enumerate(items)
              if str(item.get("label") or "") == "character" and not item.get("part")]

    def centre(box):
        return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

    def distance(a, b):
        (ax, ay), (bx, by) = centre(a), centre(b)
        return math.hypot(ax - bx, ay - by)

    taken, renumbered = set(), {}
    for number, person in enumerate(found, 1):
        box = person["box"]
        free = [index for index in wholes if index not in taken]
        same = [index for index in free if items[index].get("person") == number]
        if same or free:
            chosen = same[0] if same else min(
                free, key=lambda index: distance(items[index].get("box") or box, box))
            if items[chosen].get("person"):
                renumbered[items[chosen]["person"]] = number
            items[chosen] = dict(items[chosen], box=box, person=number)
            taken.add(chosen)
        else:
            items.append({"label": "character", "caption": "a person", "box": box,
                          "person": number})
    # The model's people that were not found keep their items, numbered after the found.
    later = len(found)
    for index in wholes:
        number = items[index].get("person")
        if index not in taken and number and number not in renumbered:
            later += 1
            renumbered[number] = later
            items[index] = dict(items[index], person=later)
    for index, item in enumerate(items):
        if item.get("part") and item.get("person") in renumbered:
            items[index] = dict(item, person=renumbered[item["person"]])

    def area(entry):
        x1, y1, x2, y2 = entry[1]["box"]
        return max(x2 - x1, 0) * max(y2 - y1, 0)

    for number, person in sorted(enumerate(found, 1), key=lambda entry: -area(entry)):
        for part in mc_plus_layout.PARTS:
            box = (person.get("parts") or {}).get(part)
            if not box:
                continue
            box = [int(round(value)) for value in box[:4]]
            mine = [index for index, item in enumerate(items)
                    if item.get("person") == number and item.get("part") == part]
            if mine:
                items[mine[0]] = dict(items[mine[0]], box=box)
            elif len(items) < mc_plus_layout.MAX_ITEMS:
                items.append({"label": "character", "caption": part, "box": box,
                              "person": number, "part": part})
    made["items"] = items
    return made


__all__ = ["DEPTH", "DEPTH_RETRIES", "FINDING_TOOLS", "MAX_OPS", "OFF_STATUS", "OPS", "POSE",
           "POSE_RETRIES", "RECIPES", "RETRIES", "SPATIAL", "Session", "SpatialError",
           "TOOL_WORDS", "args_schema", "choose", "default_quality", "enabled", "fit_layout",
           "inspect", "lift_active", "next_attempt", "retry", "set_enabled", "set_quality"]

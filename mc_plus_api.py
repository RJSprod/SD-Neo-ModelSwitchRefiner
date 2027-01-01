"""Conversation+ over HTTP: macros, snapshots, a thread's switches and its jobs.

Routes beside the conversation's own, behind the same gate
(:func:`mc_llm_conversation_api.checked`: the page's own origin and the key Python
wrote into it), each a request and its answer -- nothing is held open
(docs/28-conversation-plus.md):

    GET    {PREFIX}/macros                  every macro, without its settings, and
                                            where a snapshot can be taken now
    POST   {PREFIX}/macros                  save a snapshot as a macro: ``{preview,
                                            name, label, kind, guide, prompt, size,
                                            loras}``
    POST   {PREFIX}/macros/{id}             change a macro's editable fields
    DELETE {PREFIX}/macros/{id}             forget a macro
    POST   {PREFIX}/snapshot                take a snapshot to save: ``{source}`` --
                                            ``txt2img`` or ``img2img`` with the
                                            ``token`` the page's capture button
                                            carried, or ``wangp`` with the ``model``
                                            WanGP's page says it is on. Answers what
                                            it shows and a ``preview`` to save it by
    GET    {PREFIX}/thread?character&thread a thread's switches
    POST   {PREFIX}/thread                  ``{character, thread, on, ask_first, pin,
                                             batch_size, batch_count, reroll, bbox}``
    GET    {PREFIX}/wildcards               the wildcards a message can name, for the
                                            ``@wildcard.`` list: ``{ok, names}``
    GET    {PREFIX}/threads?character       a character's Conversation+ threads: ids, and
                                            ``listed`` with their titles, when each last
                                            changed, its star and its ``revision``
    GET    {PREFIX}/jobs?character&thread   a thread's jobs
    POST   {PREFIX}/jobs/{id}/{action}      ``run`` (with ``{prompt}``), ``dismiss``,
                                            ``cancel``, ``again``, or ``reroll`` (again,
                                            its prompt written afresh)
    GET    {PREFIX}/output/{id}/{n}         what a job made, for its card; ``?small=1``
                                             a small copy, for a tile; ``?view=1`` the
                                             lighter copy full screen opens with
    POST   {PREFIX}/output/{id}/{n}/save    ``{to}``: ``folder`` (the Gallery Quadrant's)
                                            or ``forge`` (Forge's Save folder)
    GET    {PREFIX}/guide                   Learn's guide, ``guides/conversation-plus.md``,
                                            as written: ``{ok, text}``
    GET    {PREFIX}/tree?character&thread   the Branches view: the thread's family as a tree
                                            (``mc_plus_tree.tree``)
    GET    {PREFIX}/strip?character&thread  the strip over the composer: every picture and
                                            video of the thread's family, by your message
                                            (``mc_llm_media.strip``)
    GET    {PREFIX}/gallery?character       the Gallery: every picture and video of the
                                            character's Conversation+ threads, a group a
                                            conversation; with ``thread`` that one alone and
                                            ``rest``, the others to ask for with ``family``
                                            (``mc_llm_media.gallery_opened``)
    GET    {PREFIX}/objects                 the files a message can name, ``@object.NAME``:
                                            ``{name, kind}`` each (``mc_plus_objects``)
    GET    {PREFIX}/objects/picture?name    a small picture of one of them, for its row
    POST   {PREFIX}/loras                   ``{character, thread, text, tokens}``: Forge's
                                            LoRAs the macros the message being written goes
                                            to can load, for the ``@forge.lora.`` list --
                                            ``{name, folder, weight, family, url}`` each --
                                            with ``for``, those macros, and ``note`` where
                                            there is none (``mc_plus_loras.offered``); GET
                                            with the thread alone
    GET    {PREFIX}/loras/picture?name      a small picture of one of them, for its row
    POST   {PREFIX}/loras/save              ``{character, thread, name}``: ``@NAME.update``,
                                            the LoRAs of the macro's last run in the thread
                                            saved into it; answers the status line's ``said``
    POST   {PREFIX}/save                    ``{character, thread, text, tokens}``: a message of
                                            ``.new``, ``@NAME.update`` and ``@forge.lora``
                                            alone, saved and sent nowhere -- a new macro of
                                            what a macro runs now, the LoRAs put in
                                            (``mc_plus_new``); ``{said, saved, used}``
    POST   {PREFIX}/loras/compare           ``{character, thread, text, tokens, held}``: what
                                            can go beside what a message with ``@lora.compare``
                                            names already, for its list
                                            (``mc_plus_compare.offered``)
    POST   {PREFIX}/loras/macro             ``{character, thread, macro}``: the LoRAs a Forge
                                            macro runs with in the thread, for the Lora Viewer
                                            (``mc_plus_compare.viewer``), and ``fits``, those
                                            its model can load, for its add box
    POST   {PREFIX}/loras/use               ``{character, thread, macro, do, loras, compare,
                                            run, job, name}``: what a LoRA compare or the
                                            viewer chose -- ``apply`` it in the thread (and
                                            ``run`` it), put the macro's ``own`` back,
                                            ``save`` it into the macro or as a ``new`` one;
                                            ``{said, macro, job, ran, compare}``, the last
                                            the compare as its reply draws it now
    POST   {PREFIX}/boxes                   ``{character, thread, do, id, edit, ...}``: the
                                            boxes a picture was made from (``mc_plus_boxes``)
                                            -- ``list`` what can go after ``@bbox``, ``write``
                                            the description of the boxes you drew (``token``),
                                            ``written`` what has come of it, ``stop`` it,
                                            ``apply``, ``reset`` or ``run`` them; the last
                                            three answer ``{said, job, boxes}``
    GET    {PREFIX}/attached?character&thread  the thread's pictures and videos of yours,
                                            for the ``@object.info.attach.`` list
                                            (``mc_plus_attached``)
    POST   {PREFIX}/learn                   ``{character}``: the character's Learn
                                            conversation, made when it has none:
                                            ``{ok, character, thread_id, title, created}``
                                            (``mc_plus_learn``)
    POST   {PREFIX}/learn/close             Learn's conversation was left: the model's start
                                            of its own for it is stopped -- now, or when the
                                            answer being written ends -- and nothing of it is
                                            kept; its thread stays: ``{ok, stopped, when}``
                                            (``mc_plus_learn.close``)
    GET    {PREFIX}/settings?character      the character's Conversation+ settings, for
                                            the room's Settings: ``{ok, character, model, controls}``
                                            (``mc_llm_generation.character_in_force``)
    POST   {PREFIX}/settings                ``{character, key, value}`` keeps one (a
                                            ``null`` value forgets it), ``{character,
                                            reset: true}`` forgets them all; the same answer
    GET    {PREFIX}/card                    how the language model and pictures use the card
                                            they share, for the room's Settings: ``{ok, mode,
                                            choices, shared, where}`` (``mc_card_queue``)
    POST   {PREFIX}/card                    ``{mode}`` chooses it, for every conversation
    GET    {PREFIX}/tokens?character&thread what the thread's next prompt is made of, for
                                            Settings' token bar: ``{ok, used, limit, exact,
                                            total, media, kinds, items}``
                                            (``mc_llm_conversation_ops.prompt_parts``)
    POST   {PREFIX}/lanes/{lane}/stop       ``image``'s or ``video``'s queue stopped: every
                                            Conversation+ job in it waiting or running,
                                            from every thread (``mc_plus_jobs.stop_lane``)
    POST   {PREFIX}/ready                   ``{character, thread}``: the room opened it --
                                            its held work goes on and it is read ahead
                                            (``mc_llm_conversation_ops.get_ready``)
    POST   {PREFIX}/resume                  ``{character, thread}``: the panel or the
                                            studio opened it while its work was held --
                                            that work goes on, nothing read ahead
                                            (``mc_llm_conversation_ops.resume``)

What blocks -- a file read, a snapshot that waits for its values -- runs off the event
loop. Nothing here logs a prompt, a value or a path.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import time
from pathlib import Path

import mc_packed_answer
from prompt_master.chat.history import FileMemo

logger = logging.getLogger("model_chain")

# Module globals, not imported inside :func:`install` (the Gallery Quadrant's HTTP 422).
try:                                                 # pragma: no cover - host only
    from fastapi import Request  # type: ignore
    from fastapi.responses import FileResponse, JSONResponse, Response  # type: ignore
except Exception:                                    # pragma: no cover - tests
    Request = None  # type: ignore
    FileResponse = None  # type: ignore
    JSONResponse = None  # type: ignore
    Response = None  # type: ignore

PREFIX = "/model-chain/conversation/v2/plus"
MACROS_ROUTE = f"{PREFIX}/macros"
MACRO_ROUTE = f"{PREFIX}/macros/{{macro}}"
SNAPSHOT_ROUTE = f"{PREFIX}/snapshot"
THREAD_ROUTE = f"{PREFIX}/thread"
THREADS_ROUTE = f"{PREFIX}/threads"
JOBS_ROUTE = f"{PREFIX}/jobs"
JOB_ROUTE = f"{PREFIX}/jobs/{{job}}/{{action}}"
OUTPUT_ROUTE = f"{PREFIX}/output/{{job}}/{{index}}"
SAVE_ROUTE = f"{PREFIX}/output/{{job}}/{{index}}/save"
GUIDE_ROUTE = f"{PREFIX}/guide"
GALLERY_ROUTE = f"{PREFIX}/gallery"
STRIP_ROUTE = f"{PREFIX}/strip"
TREE_ROUTE = f"{PREFIX}/tree"
WILDCARDS_ROUTE = f"{PREFIX}/wildcards"
OBJECTS_ROUTE = f"{PREFIX}/objects"
OBJECT_PICTURE_ROUTE = f"{PREFIX}/objects/picture"
LORAS_ROUTE = f"{PREFIX}/loras"
LORA_PICTURE_ROUTE = f"{PREFIX}/loras/picture"
LORA_SAVE_ROUTE = f"{PREFIX}/loras/save"
LORA_COMPARE_ROUTE = f"{PREFIX}/loras/compare"
LORA_MACRO_ROUTE = f"{PREFIX}/loras/macro"
LORA_USE_ROUTE = f"{PREFIX}/loras/use"
BOXES_ROUTE = f"{PREFIX}/boxes"
INSPECT_ROUTE = f"{PREFIX}/inspect"
SAVE_MESSAGE_ROUTE = f"{PREFIX}/save"
ATTACHED_ROUTE = f"{PREFIX}/attached"
LEARN_ROUTE = f"{PREFIX}/learn"
LEARN_CLOSE_ROUTE = f"{PREFIX}/learn/close"
SETTINGS_ROUTE = f"{PREFIX}/settings"
LANE_ROUTE = f"{PREFIX}/lanes/{{lane}}/stop"
GUIDE_DEFAULTS_ROUTE = f"{PREFIX}/guide-defaults"
HISTORY_ROUTE = f"{PREFIX}/history"
TOKENS_ROUTE = f"{PREFIX}/tokens"
MADE_NOTES_ROUTE = f"{PREFIX}/made-notes"
CARD_ROUTE = f"{PREFIX}/card"
READY_ROUTE = f"{PREFIX}/ready"
RESUME_ROUTE = f"{PREFIX}/resume"
ROUTES = (MACROS_ROUTE, MACRO_ROUTE, SNAPSHOT_ROUTE, THREAD_ROUTE, THREADS_ROUTE, JOBS_ROUTE,
          JOB_ROUTE, OUTPUT_ROUTE, SAVE_ROUTE, GUIDE_ROUTE, GALLERY_ROUTE, WILDCARDS_ROUTE,
          OBJECTS_ROUTE, OBJECT_PICTURE_ROUTE, LORAS_ROUTE, LORA_PICTURE_ROUTE, LORA_SAVE_ROUTE,
          LORA_COMPARE_ROUTE, LORA_MACRO_ROUTE, LORA_USE_ROUTE, BOXES_ROUTE, INSPECT_ROUTE, SAVE_MESSAGE_ROUTE,
          ATTACHED_ROUTE,
          LEARN_ROUTE, LEARN_CLOSE_ROUTE, SETTINGS_ROUTE,
          LANE_ROUTE, GUIDE_DEFAULTS_ROUTE, HISTORY_ROUTE, STRIP_ROUTE, TOKENS_ROUTE,
          MADE_NOTES_ROUTE, CARD_ROUTE, READY_ROUTE, RESUME_ROUTE)

GUIDE_FILE = Path(__file__).resolve().parent / "guides" / "conversation-plus.md"
"""Learn's guide: Conversation+ in plain words, what Learn in the room shows
(2026-12-10: "create a FAQ/tutorial/wiki type section for Conversation Plus. All these
new features and functions, I don't want any of it to get lost")."""

MAX_JSON = 64 * 1024
CAPTURE_WAIT = 12.0
"""How long a snapshot waits for the values its page's capture button sends."""
PREVIEW_TTL = 1800.0
MAX_PREVIEWS = 8
JOB_ACTIONS = ("run", "dismiss", "cancel", "again", "reroll")

_previews: dict = {}
_lock = threading.Lock()


class Refused(ValueError):
    def __init__(self, message: str, status: int = 400, code: str = "invalid_input"):
        super().__init__(message)
        self.status = status
        self.code = code


def _error(message: str, status: int = 400, code: str = "invalid_input") -> tuple:
    return status, {"ok": False, "error": {"code": code, "message": message,
                                           "retryable": status >= 500}}


def _key(character, thread):
    from mc_llm_conversation_store import Key

    key = Key(character=str(character or ""), thread_id=str(thread or ""))
    if not key.valid:
        raise Refused("Which conversation?")
    return key


# ------------------------------------------------------------------- macros --


def where_now() -> dict:
    """Where a snapshot can be taken now."""
    import mc_plus_forge as forge
    import mc_wangp

    return {"txt2img": forge.wired("txt2img"), "img2img": forge.wired("img2img"),
            "wangp": mc_wangp.macros_module() is not None}


def macros_list() -> tuple:
    import mc_plus_macros as macros

    return 200, {"ok": True, "macros": [macros.public(record) for record in macros.catalog()],
                 "kinds": macros.KIND_LABELS, "families": macros.FAMILIES,
                 "targets": macros.TARGET_LABELS, "can": where_now()}


def macro_update(macro_id: str, body: dict) -> tuple:
    import mc_plus_macros as macros

    changes = {key: body[key] for key in ("name", "label", "guide", "kind", "prompt", "size", "loras",
                                          "editable", "literals", "sizes_off") if key in body}
    try:
        record = macros.update(str(macro_id or ""), changes, replace=body.get("replace") is True)
    except macros.Taken as said:
        return _error(str(said), 409, "taken")
    except macros.Refused as said:
        return _error(str(said), 409 if "gone" in str(said) else 400)
    return 200, {"ok": True, "macro": macros.public(record)}


def macro_delete(macro_id: str) -> tuple:
    import mc_plus_macros as macros

    try:
        gone = macros.delete(str(macro_id or ""))
    except macros.Refused as said:
        return _error(str(said), 409)
    if not gone:
        return _error("That macro is gone.", 409)
    return 200, {"ok": True}


# ----------------------------------------------------------------- snapshots --


FORGE_FAMILY = {"krea2": "krea2", "moss": "moss", "sdxl": "sdxl", "flux2_9b": "klein",
               "qwen21": "qwen21"}
"""``mc_arch``'s key for a Forge architecture, as a macro's family."""


def _hold(found: dict) -> str:
    preview = secrets.token_hex(12)
    now = time.monotonic()
    with _lock:
        for stale in [name for name, (_, at) in _previews.items() if now - at > PREVIEW_TTL]:
            _previews.pop(stale, None)
        _previews[preview] = (found, now)
        for stale in sorted(_previews, key=lambda name: _previews[name][1])[:-MAX_PREVIEWS]:
            _previews.pop(stale, None)
    return preview


def _guides_for(family: str, kinds, stitch: bool) -> dict:
    import mc_plus_guides

    held = mc_plus_guides.defaults_for(family, kinds, stitch)
    return {"guides": held["start"], "default_guides": held["system"], "your_guides": held["yours"]}


def guide_default_set(body: dict) -> tuple:
    """Your how-to-prompt default for a model and variant (``family``, ``kind``,
    ``stitch``): ``text`` sets it, an empty or missing ``text`` puts the system's back.
    No macro made before is changed (2026-12-15)."""
    import mc_plus_guides
    import mc_plus_macros as macros

    body = body if isinstance(body, dict) else {}
    family, kind = str(body.get("family") or ""), str(body.get("kind") or "")
    stitch = bool(body.get("stitch"))
    if family not in macros.FAMILIES or kind not in macros.KINDS:
        return _error("That is not a kind of macro.", 400)
    try:
        kept = mc_plus_guides.set_your_guide(family, kind, stitch, body.get("text"))
    except ValueError as said:
        return _error(str(said), 400)
    except OSError:
        logger.warning("Model Chain: your how-to-prompt default could not be written")
        return _error("Your default could not be saved.", 500, "failed")
    return 200, {"ok": True, "family": family, "kind": kind, "stitch": stitch, "yours": kept,
                 "system": mc_plus_guides.system_guide(family, kind, stitch)}


def _shown(hold: dict, preview: str, shown: dict) -> dict:
    import mc_plus_macros as macros

    family, target, stitch = hold["family"], hold["target"], hold["stitch"]
    kinds = list(macros.kinds_for(target, stitch, bool(hold.get("ref")),
                                  macros.reads_reference(target, hold.get("settings"))))
    kind = shown.pop("kind", None) or kinds[0]
    answer = {"ok": True, "preview": preview, "target": target,
              "target_label": macros.TARGET_LABELS[target], "family": family,
              "family_label": macros.FAMILIES[family], "stitch": stitch,
              "kinds": [{"value": value, "label": macros.kind_label(value, stitch)} for value in kinds],
              "via": "ImageStitch" if stitch else "",
              "reference": macros.reference_of({"sheet": hold.get("sheet") or [], "stitch": stitch,
                                                "target": target}),
              "kind": kind, "name": macros.suggest_name(family, kind),
              # What the form starts with for each kind (your default, else the system's),
              # and the two its buttons put in its box (mc_plus_guides).
              **_guides_for(family, kinds, stitch),
              "size_modes": kind in macros.NEEDS_PICTURE,
              "sheet": hold.get("sheet") or [],
              # Size and seed ticked (2026-12-12); every other setting runs as the
              # snapshot has it until you tick it.
              "editable": macros.default_ticks(hold.get("sheet") or []),
              # What the form builds the macro's note from as you change it.
              "note_words": macros.note_words({"target": target, "family": family, "kind": kind})}
    # Its sizes as a saved macro's form shows them (mc_plus_size): what the generator
    # allows, and the recommended ones the model picks from.
    as_macro = {"target": target, "family": family, "sheet": hold.get("sheet") or [], "sizes_off": [],
                "resolutions": hold.get("resolutions"), "name": ""}
    import mc_plus_size

    answer["size_table"] = mc_plus_size.table(as_macro)
    answer["allowed_sizes"] = mc_plus_size.allowed_words(as_macro)
    answer["size_limits"] = mc_plus_size.limits(as_macro) if target != macros.WANGP else None
    answer["lora_run"] = macros.lora_run({"target": target, "family": family, "settings": hold.get("settings")})
    # The prompt the snapshot was taken with, as the saved macro's editor will show it.
    answer["made_with"] = macros.made_with({"target": target, "settings": hold.get("settings") or {}})
    answer.update(shown)
    return answer


def _forge_hold(tab: str, token: str) -> tuple:
    """``(hold, shown)``: a Forge tab's settings as its capture handed them over, or
    :class:`Refused` with a sentence."""
    import mc_plus_forge as forge
    import mc_plus_macros as macros

    if tab not in forge.TABS:
        raise Refused("A snapshot is taken of Txt2Img, Img2Img or WanGP.")
    named = macros.TARGET_LABELS[tab]
    if not forge.wired(tab):
        raise Refused(f"Generate on {named} was not found when LLM Studio was built, "
                      "so it cannot be snapshotted. Restart Forge; if it still says so, another "
                      "extension has changed Generate, and the log says which.", 409, "unavailable")
    deadline = time.monotonic() + CAPTURE_WAIT
    found = None
    while time.monotonic() < deadline:
        found = forge.captured(token)
        if found is not None:
            break
        time.sleep(0.2)
    if found is None or found.get("tab") != tab:
        raise Refused("Forge did not hand over the tab's settings. Try again.", 408, "timeout")
    if not forge.covers(tab, found):
        logger.warning("Model Chain: Conversation+'s capture of %s held %d values, not Generate's own",
                       tab, len(found.get("values") or []))
        raise Refused(f"Forge handed over another event's values, not {named} Generate's own. "
                      "Restart Forge and take it again; the log says what else Generate runs.",
                      409, "unavailable")
    model = forge.model_now()
    family = FORGE_FAMILY.get(model["family"])
    if family is None:
        loaded = model["label"] or "the loaded checkpoint"
        raise Refused(f"Macros are made of MOSS-Image, Krea 2, SDXL, Flux.2 Klein 9B or Qwen-Image 2.1, "
                      f"and {loaded} "
                      "is none of them. Load one of them and take the snapshot again.", 409,
                      "unsupported")
    read = forge.read(tab, found["values"], found["descriptors"])
    # MOSS Ref Fast on, with MOSS-Image: a macro of its own kind, whose picture goes in
    # through ImageStitch at every run whether or not one is there now. It reads the
    # picture its own way, so Forge's edit settings are none of its.
    ref = family == macros.MOSS and tab == macros.TXT2IMG and bool(read.get("ref"))
    stitch = bool(read["stitch"]) or ref
    # The model's own reference setting: an ImageStitch snapshot whose model would not
    # read its picture is refused here, where the Settings page can still be changed.
    references = {} if ref else forge.references_now(family)
    refusal = forge.reference_refusal(family, stitch, references)
    if refusal:
        logger.info("Model Chain: Conversation+ snapshot of %s refused: ImageStitch is on and %s "
                    "leaves its picture unread", tab, forge.REFERENCE_NAMES.get(family, "the model"))
        raise Refused(refusal, 409, "reference")
    options = forge.options_now()
    sheet = forge.sheet_of(tab, found["values"], checkpoint=model["checkpoint"], modules=model["modules"],
                           options=options)
    sheet.extend(forge.reference_rows(references))
    hold = {"target": tab, "family": family, "stitch": stitch, "ref": ref, "sheet": sheet,
            "settings": {"tab": tab, "checkpoint": model["checkpoint"], "modules": model["modules"],
                         "frozen": {"values": found["values"], "descriptors": found["descriptors"]},
                         "options": {name: held["value"] for name, held in options.items()},
                         "references": {key: held["value"] for key, held in references.items()}}}
    # The macro's literals start from Txt2Img's Literal boxes, and a __wildcard__ standing
    # on its own in the prompt goes to the Negative Literal: the model never writes it, and
    # the wildcard extension expands it at every run.
    prompt, wildcards = forge.take_wildcards(read["prompt"])
    literals = forge.snapshot_literals(hold["settings"]["frozen"], wildcards)
    logger.info("Model Chain: Conversation+ snapshot of %s (%s%s, %d settings)", tab, family,
                ", MOSS Ref" if ref else ", ImageStitch" if stitch else "", len(sheet))
    if wildcards:
        logger.info("Model Chain: %d wildcard%s in the snapshot's prompt went to its Negative Literal",
                    len(wildcards), "" if len(wildcards) == 1 else "s")
    return hold, {"prompt": prompt, "size": read["size"], "loras": read["loras"],
                  "model_label": model["checkpoint"], "literals": literals}


#: The four short strings a page says WanGP's model in, as Mini Paint's tab hears it.
MODEL_KEYS = ("type", "label", "family", "architecture")


def page_model(raw) -> dict | None:
    """The model WanGP's page says it is on, as the page sent it: Mini Paint's four
    strings (``minipaintWanGP.capabilities().model``), or None for no model named."""
    if not isinstance(raw, dict) or not isinstance(raw.get("type"), str) or not raw["type"].strip():
        return None
    return {key: str(raw.get(key) or "").strip()[:120] for key in MODEL_KEYS}


def _wangp_hold(model: dict | None = None) -> tuple:
    """``(hold, shown)``: WanGP's settings for the model its page is on, through Mini
    Paint, or :class:`Refused` with a sentence.

    ``model`` is what WanGP's page says it is on (:func:`page_model`), handed to Mini
    Paint's ``snapshot(model)`` as its Clipboard hands its own: the model on the screen
    the snapshot was pressed from. Without one Mini Paint asks WanGP itself. Until
    2026-12-09 none was ever handed over, and an idle WanGP's model went unread: every
    WanGP snapshot was refused as "WanGP has not said which model it is on yet".
    """
    import mc_plus_macros as macros
    import mc_wangp

    mini = mc_wangp.macros_module()
    if mini is None:
        raise Refused("WanGP's macros need Mini Paint NEO with WanGP, updated to its Conversation+ "
                      "half.", 409, "unavailable")
    try:
        found = mini.snapshot(model)
    except Exception:
        logger.warning("Model Chain: Mini Paint could not take a WanGP snapshot", exc_info=True)
        raise Refused("WanGP's settings could not be read.", 500, "failed")
    if not isinstance(found, dict) or not found.get("ok"):
        said = found.get("message") if isinstance(found, dict) else ""
        logger.info("Model Chain: Conversation+'s snapshot of WanGP was refused (%s, the page %s)",
                    str(found.get("code") or "no code")[:40] if isinstance(found, dict) else "no answer",
                    f"on {model['type']}" if model else "named no model")
        raise Refused(said or "WanGP's settings could not be read.", 409, "unavailable")
    family = found.get("family")
    if family not in macros.WANGP_FAMILIES:
        raise Refused("Macros are made of MiniMax H3, LTX 2.3 or LTX 2.5 in WanGP.", 409, "unsupported")
    frozen = found.get("snapshot") if isinstance(found.get("snapshot"), dict) else {}
    sheet = macros.wangp_sheet(frozen.get("settings"))
    hold = {"target": macros.WANGP, "family": family, "stitch": False, "sheet": sheet,
            "settings": {"target": found.get("target"), "model": found.get("model"),
                         "snapshot": found.get("snapshot")},
            # WanGP's list of the sizes the model takes (Mini Paint NEO's bridge 1.24.0):
            # None from an older bridge, whose macro runs at its own size.
            "resolutions": macros._clean_resolutions(found.get("resolutions"))}
    # MiniMax H3's Ref2VA is offered as a video from a reference picture first; another
    # model the page sends a first frame to (Mini Paint's readiness ``fields``) as a video
    # from a frame; the form can change either.
    fields = [str(item) for item in found.get("fields") or []]
    kind = (macros.REF_VIDEO if macros.reads_reference(macros.WANGP, hold["settings"])
            else macros.FRAME_VIDEO if "start" in fields else macros.VIDEO)
    logger.info("Model Chain: Conversation+ snapshot of WanGP (%s, %s, %d settings)", macros.FAMILIES[family],
                str((found.get("model") or {}).get("type") or "its model")[:120], len(sheet))
    return hold, {"prompt": str(found.get("prompt") or ""), "size": found.get("size"),
                  "loras": found.get("loras") or [], "model_label": str(found.get("label") or ""),
                  "kind": kind}


def snapshot_forge(tab: str, token: str) -> tuple:
    try:
        hold, shown = _forge_hold(tab, token)
    except Refused as said:
        return _error(str(said), said.status, said.code)
    return 200, _shown(hold, _hold(hold), shown)


def snapshot_wangp(model: dict | None = None) -> tuple:
    try:
        hold, shown = _wangp_hold(model)
    except Refused as said:
        return _error(str(said), said.status, said.code)
    return 200, _shown(hold, _hold(hold), shown)


def retake(macro_id: str, source: str, token: str = "", model: dict | None = None) -> tuple:
    """Take a macro's snapshot again, from its own tab, and put the settings in it."""
    import mc_plus_macros as macros

    record = macros.get(macro_id)
    if record is None:
        return _error("That macro is gone.", 409)
    try:
        hold, _ = _wangp_hold(model) if source == "wangp" else _forge_hold(source, token)
        changed = macros.retake(record["id"], target=hold["target"], family=hold["family"],
                                settings=hold["settings"], sheet=hold["sheet"], stitch=hold["stitch"],
                                resolutions=hold.get("resolutions"), ref=bool(hold.get("ref")))
    except Refused as said:
        return _error(str(said), said.status, said.code)
    except macros.Refused as said:
        return _error(str(said), 409)
    return 200, {"ok": True, "macro": macros.public(changed)}


def snapshot(body: dict) -> tuple:
    source = str((body or {}).get("source") or "")
    macro = str((body or {}).get("macro") or "")
    token = str((body or {}).get("token") or "")
    if source != "wangp" and not token:
        return _error("The tab's settings were not asked for.")
    model = page_model((body or {}).get("model")) if source == "wangp" else None
    if macro:
        return retake(macro, source, token, model)
    if source == "wangp":
        return snapshot_wangp(model)
    return snapshot_forge(source, token)


def macro_save(body: dict) -> tuple:
    import mc_plus_macros as macros

    preview = str((body or {}).get("preview") or "")
    with _lock:
        held = _previews.get(preview)
    if held is None:
        return _error("That snapshot is no longer held. Take it again.", 410, "expired")
    hold = held[0]
    size = body.get("size")
    try:
        record = macros.create(
            target=hold["target"], family=hold["family"], kind=str(body.get("kind") or ""),
            name=str(body.get("name") or ""), settings=hold["settings"],
            label=str(body.get("label") or ""),
            guide=body.get("guide") if isinstance(body.get("guide"), str) else None,
            prompt=body.get("prompt") if isinstance(body.get("prompt"), dict) else None,
            size=size if isinstance(size, dict) else None,
            loras=body.get("loras") if isinstance(body.get("loras"), list) else None,
            stitch=hold["stitch"], sheet=hold.get("sheet") or [],
            editable=body.get("editable") if isinstance(body.get("editable"), list) else None,
            literals=body.get("literals") if isinstance(body.get("literals"), dict) else None,
            resolutions=hold.get("resolutions"),
            sizes_off=body.get("sizes_off") if isinstance(body.get("sizes_off"), list) else None,
            replace=body.get("replace") is True)
    except macros.Taken as said:
        # The snapshot is still held: the page asks, and saves again with ``replace``.
        return _error(str(said), 409, "taken")
    except macros.Refused as said:
        return _error(str(said))
    with _lock:
        _previews.pop(preview, None)
    return 200, {"ok": True, "macro": macros.public(record)}


# -------------------------------------------------------------- the threads --


def thread_state(query: dict) -> tuple:
    import mc_plus

    try:
        key = _key(query.get("character"), query.get("thread"))
    except Refused as said:
        return _error(str(said))
    found = mc_plus.state(key)
    return 200, _thread_answer(found)


def _thread_answer(found: dict) -> dict:
    return {"ok": True, "on": found["on"], "ask_first": found["ask_first"], "pin": found["pin"],
            "batch_size": found["batch_size"], "batch_count": found["batch_count"],
            "reroll": found["reroll"], "bbox": found["bbox"]}


def thread_set(body: dict) -> tuple:
    import mc_llm_conversation_service as service
    import mc_plus

    try:
        key = _key(body.get("character"), body.get("thread"))
    except Refused as said:
        return _error(str(said))
    changes = {}
    for name in ("on", "ask_first", "bbox"):
        if name in body:
            changes[name] = bool(body.get(name))
    if "pin" in body:
        changes["pin"] = str(body.get("pin") or "")
    for name in ("batch_size", "batch_count", "reroll"):
        if name in body:
            changes[name] = body.get(name)
    try:
        before = mc_plus.state(key)
        found = mc_plus.set_state(key, **changes)
    except ValueError as said:
        return _error(str(said))
    service.publish(service.CONVERSATION_CHANGED, key)
    if bool(before.get("on")) != bool(found["on"]):
        # Its system prompt ends otherwise now: read it again in the background, so the
        # next message does not (mc_llm_conversation_ops.system_changed). BBox is not in
        # the system prompt (2026-12-22): its rules go with the message, and a change of
        # it reads nothing again.
        import mc_llm_conversation_ops as ops

        ops.system_changed(key, "Conversation+ was turned " + ("on" if found["on"] else "off"))
    batch = found["batch_size"] * found["batch_count"] * found["reroll"]
    logger.info("Model Chain: Conversation+ %s for a thread%s%s%s%s",
                "on" if found["on"] else "off", ", asking first" if found["ask_first"] else "",
                f", @{found['pin']} pinned" if found["pin"] else "",
                f", batch {found['batch_size']}, reroll {found['reroll']}, count "
                f"{found['batch_count']}" if batch > 1 else "",
                ", BBox on" if found["bbox"] else "")
    return 200, _thread_answer(found)


def wildcards(query: dict) -> tuple:
    """The wildcards a message can name, ``@wildcard.NAME``: every one in the Wildcards
    folder, as ``__NAME__`` names it (:mod:`mc_wildcards`)."""
    try:
        import mc_wildcards

        names = mc_wildcards.names()
    except Exception:
        logger.warning("Model Chain: the Wildcards folder could not be read for the @wildcard list")
        return _error("The Wildcards folder could not be read.")
    return 200, {"ok": True, "names": list(names)[:2000]}


THUMB_SIDE = 128


def objects(query: dict) -> tuple:
    """The files a message can name, ``@object.NAME``: every file of the objects folder
    of a kind switched on, ``{name, kind}`` each, in the folder's order
    (:mod:`mc_plus_objects`), a picture and a video with the ``url`` of its small copy
    (:func:`object_picture`)."""
    from urllib.parse import quote

    import mc_plus_objects

    try:
        names = mc_plus_objects.listing(fresh=True)
    except Exception:
        logger.warning("Model Chain: the objects folder could not be read for the @object list")
        return _error("The objects folder could not be read.")
    found = []
    for name in names:
        kind = mc_plus_objects.kind_of(name)
        if kind and mc_plus_objects.switched_on(kind):
            entry = {"name": name, "kind": kind}
            if kind in (mc_plus_objects.IMAGE, mc_plus_objects.VIDEO):
                entry["url"] = f"{OBJECT_PICTURE_ROUTE}?name={quote(name, safe='')}"
            found.append(entry)
    return 200, {"ok": True, "objects": found[:2000]}


def object_picture(name: str):
    """A small copy of an object's picture, or a video's first frame: ``(path, type)`` of
    a file kept for it, or None. Only a file the folder's listing holds is ever read."""
    import hashlib

    import mc_plus_objects

    path = mc_plus_objects.path_of(str(name or ""))
    kind = mc_plus_objects.kind_of(str(name or "")) if path is not None else ""
    if kind not in (mc_plus_objects.IMAGE, mc_plus_objects.VIDEO):
        return None
    try:
        stamp = path.stat()
    except OSError:
        return None
    key = hashlib.sha256(f"{path}|{stamp.st_size}|{stamp.st_mtime_ns}".encode("utf-8")).hexdigest()[:32]
    target = mc_plus_objects.store_root() / "pictures" / f"{key}.jpg"
    if target.is_file():
        return target, "image/jpeg"
    try:
        from PIL import Image

        if kind == mc_plus_objects.IMAGE:
            with Image.open(path) as opened:
                picture = opened.convert("RGB")
        else:
            import mc_llm_video

            picture = mc_llm_video.first_picture(path)
            if picture is None:
                return None
        picture = picture.convert("RGB")
        picture.thumbnail((THUMB_SIDE, THUMB_SIDE))
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        picture.save(partial, "JPEG", quality=85)
        partial.replace(target)
    except Exception:
        logger.debug("Model Chain: an object's small picture could not be made", exc_info=True)
        return None
    return target, "image/jpeg"


def loras(query: dict) -> tuple:
    """Forge's LoRAs the macros the message being written goes to can load, for the
    ``@forge.lora.`` list (:func:`mc_plus_loras.offered`; 2026-12-12: "The list should only
    populate compatible lora!"), each with the ``url`` of its small picture
    (:func:`lora_picture`), with ``for``, those macros, and ``note``, why there are none
    to go to. ``query``: ``character`` and ``thread``, the message's ``text`` so far and
    ``tokens``, its uploads -- a macro of an attachment of its own it names is read from
    them --, ``model``, the one named before the LoRA being typed (``moss``), and ``editing``, the place in the thread of the message whose edit it is, which
    reads nothing after itself."""
    from urllib.parse import quote

    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store_module
    import mc_plus_loras

    query = query or {}
    try:
        key = _key(query.get("character"), query.get("thread"))
    except Refused as said:
        return _error(str(said))
    try:
        conversation, _raw = store_module.read(service.chats(), key)
        history = _up_to(conversation.messages, query)
    except Exception:
        logger.debug("Model Chain: a thread could not be read for its @forge.lora list",
                     exc_info=True)
        history = []
    try:
        found = mc_plus_loras.offered(key, str(query.get("text") or ""), history,
                                      _staged_uploads(query.get("tokens")),
                                      model=str(query.get("model") or ""))
    except Exception:
        logger.warning("Model Chain: Forge's LoRAs could not be listed for the @forge.lora list",
                       exc_info=True)
        return _error("Forge's LoRAs could not be listed.")
    for row in found["loras"]:
        row["url"] = f"{LORA_PICTURE_ROUTE}?name={quote(row['name'], safe='')}"
    return 200, {"ok": True, "loras": found["loras"], "for": found["for"],
                 "note": found["note"], "default": mc_plus_loras.DEFAULT_WEIGHT}


def _up_to(messages, query) -> list:
    """The thread's messages, or, while one of yours is being edited (``editing``, its
    place), those up to it: what its new words can name (2026-12-25)."""
    messages = list(messages)
    try:
        return messages[:int(query["editing"]) + 1]
    except (KeyError, TypeError, ValueError):
        return messages


def _staged_uploads(tokens) -> list:
    """The message's own uploads, as staged, by their tokens: what an
    ``@object.info.attach`` of one of them reads its settings from. Kept where they are."""
    if isinstance(tokens, str):
        tokens = [tokens]
    found = []
    try:
        import mc_llm_attachment_staging as staging

        for token in list(tokens or ())[:16]:
            staged = staging.resolve(str(token or ""))
            if staged is not None and staged.ready:
                found.append(staged)
    except Exception:
        logger.debug("Model Chain: a message's uploads could not be read for its LoRAs",
                     exc_info=True)
    return found


def lora_picture(name: str):
    """A small copy of a LoRA's picture: ``(path, type)``, or None."""
    import mc_plus_loras

    try:
        return mc_plus_loras.thumbnail(str(name or ""))
    except Exception:
        logger.debug("Model Chain: a LoRA's small picture could not be made", exc_info=True)
        return None


def lora_save(body: dict) -> tuple:
    """``@NAME.update``: what the macro's last run in the thread used saved into it -- its
    size, its LoRAs, the settings the call changed and a seed it fixed
    (:func:`mc_plus_loras.save_last_run`). Answers ``said``, the status line's words."""
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store_module
    import mc_plus_jobs
    import mc_plus_loras

    body = body if isinstance(body, dict) else {}
    try:
        key = _key(body.get("character"), body.get("thread"))
    except Refused as said:
        return _error(str(said))
    name = str(body.get("name") or "").strip().lstrip("@").lower()
    if name.endswith(".update"):
        name = name[:-len(".update")]
    if not name:
        return _error("Which macro?")
    try:
        conversation, _raw = store_module.read(service.chats(), key)
        history = list(conversation.messages)
    except Exception:
        logger.warning("Model Chain: a thread could not be read to save a macro's LoRAs",
                       exc_info=True)
        return _error("This conversation could not be read.")
    try:
        found = mc_plus_loras.save_last_run(
            key, name, history, last_run=lambda macro_id: mc_plus_jobs.last_run(key, macro_id))
    except mc_plus_loras.LoraRefused as said:
        if said.code == mc_plus_loras.UNKNOWN_MACRO:
            return _error(str(said), 404, said.code)
        return _error(str(said), 409)
    return 200, {"ok": True, **found}


def _thread_read(body) -> tuple:
    """``(key, conversation)`` of the Conversation+ thread a page names; raises
    :class:`Refused`."""
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store_module
    import mc_plus

    key = _key(body.get("character"), body.get("thread"))
    if not mc_plus.is_plus(key):
        raise Refused("That is not a Conversation+ thread.")
    try:
        conversation, _raw = store_module.read(service.chats(), key)
    except Exception:
        logger.warning("Model Chain: a thread could not be read for its LoRAs", exc_info=True)
        raise Refused("This conversation could not be read.")
    return key, conversation


def lora_compare(body: dict) -> tuple:
    """The page's list after ``@lora.compare`` (:func:`mc_plus_compare.offered`)."""
    import mc_plus_compare

    body = body if isinstance(body, dict) else {}
    try:
        key, conversation = _thread_read(body)
    except Refused as said:
        return _error(str(said))
    held = [one for one in body.get("held") or () if isinstance(one, dict)][:16]
    try:
        found = mc_plus_compare.offered(key, str(body.get("text") or "")[:20000],
                                        list(conversation.messages),
                                        _staged_uploads(body.get("tokens")), held)
    except Exception:
        logger.warning("Model Chain: what a LoRA compare can name could not be listed",
                       exc_info=True)
        return _error("What can be compared could not be listed; the log says why.")
    return 200, {"ok": True, **found}


def lora_macro(body: dict) -> tuple:
    """The Lora Viewer of a macro in a conversation (:func:`mc_plus_compare.viewer`), with
    ``fits``: every LoRA its model can load, for the viewer's add box."""
    import mc_plus_compare

    body = body if isinstance(body, dict) else {}
    try:
        key, conversation = _thread_read(body)
        found = mc_plus_compare.viewer(key, body.get("macro"), list(conversation.messages))
        fits = mc_plus_compare.fits(found["family"])
    except (Refused, mc_plus_compare.CompareRefused) as said:
        return _error(str(said), 409)
    except Exception:
        logger.warning("Model Chain: a macro's LoRAs could not be read for the Lora Viewer",
                       exc_info=True)
        return _error("This macro's LoRAs could not be read; the log says why.")
    return 200, {"ok": True, **found, "fits": fits, "default": _default_weight()}


def _default_weight() -> float:
    import mc_plus_loras

    return mc_plus_loras.DEFAULT_WEIGHT


LORA_USES = ("apply", "own", "save", "new")


def lora_use(body: dict) -> tuple:
    """What was chosen on a LoRA compare or in the Lora Viewer, done: ``said`` is the status
    line's sentence; with ``run``, the job it started, or why it did not (``ran`` false)."""
    import mc_plus_compare as compare

    body = body if isinstance(body, dict) else {}
    do = str(body.get("do") or "")
    if do not in LORA_USES:
        return _error("Say what to do with those LoRAs.")
    asked = str(body.get("compare") or "")[:40]
    macro, loras = body.get("macro"), body.get("loras")
    answer = {"ok": True, "ran": False}
    try:
        key, conversation = _thread_read(body)
        history = list(conversation.messages)
        if do == "own":
            found = compare.put_back(key, macro, history, compare=asked)
        elif do == "save":
            found = compare.save(key, macro, loras, history, compare=asked)
        elif do == "new":
            found = compare.save_new(key, macro, loras, history, name=str(body.get("name") or ""),
                                     compare=asked, replace=body.get("replace") is True)
        else:
            found = compare.apply(key, macro, loras, history, compare=asked)
    except (Refused, compare.CompareRefused) as said:
        return _error(str(said), 409, getattr(said, "code", "") or "invalid_input")
    except Exception:
        logger.warning("Model Chain: chosen LoRAs could not be kept", exc_info=True)
        return _error("Those LoRAs could not be kept; the log says why.")
    answer.update(said=found["said"], macro=found["record"]["name"])
    if do == "apply" and body.get("run") is True:
        try:
            answer["job"] = compare.run(key, found["record"], conversation, index=found["index"],
                                        compared=found["compared"], job=str(body.get("job") or "")[:40])
            answer["ran"] = True
        except compare.CompareRefused as said:
            answer["said"] = str(said)
        except Exception:
            logger.warning("Model Chain: a run with chosen LoRAs could not be started", exc_info=True)
            answer["said"] = "Applied, and not run: it could not be started; the log says why."
    if asked:
        answer["compare"] = compare.view_of(key, history, asked)
    return 200, answer


def boxes(body: dict) -> tuple:
    """A picture's boxes in a conversation (:mod:`mc_plus_boxes`): ``do`` says what of."""
    import mc_plus_boxes

    body = body if isinstance(body, dict) else {}
    do = str(body.get("do") or "")
    if do == "written":
        return 200, {"ok": True, **mc_plus_boxes.written(body.get("token"))}
    if do == "stop":
        mc_plus_boxes.stop_writing(body.get("token"))
        return 200, {"ok": True}
    asked = str(body.get("id") or "")[:40]
    try:
        key, conversation = _thread_read(body)
        history = list(conversation.messages)
        if do == "list":
            held = [one for one in body.get("held") or () if isinstance(one, dict)][:16]
            return 200, {"ok": True, **mc_plus_boxes.offered(
                key, str(body.get("text") or "")[:20000], history, _staged_uploads(body.get("tokens")), held)}
        if do == "write":
            _index, _opened, macro = mc_plus_boxes.opened_in(history, asked)
            return 200, {"ok": True, "token": mc_plus_boxes.start_writing(key, macro, body.get("edit"))}
        answer = {"ok": True}
        if do == "apply":
            answer["said"] = mc_plus_boxes.apply(key, history, asked, body.get("edit"))
        elif do == "reset":
            answer["said"] = mc_plus_boxes.reset(key, history, asked)
        elif do == "run":
            answer["job"] = mc_plus_boxes.run(key, conversation, asked, body.get("edit"))
            answer["said"] = "Making it with your boxes."
        else:
            return _error("Say what to do with those boxes.")
    except (Refused, mc_plus_boxes.BoxesRefused) as said:
        return _error(str(said), 409)
    except Exception:
        logger.warning("Model Chain: a picture's boxes could not be changed", exc_info=True)
        return _error("Those boxes could not be changed; the log says why.")
    answer["boxes"] = mc_plus_boxes.view_of(key, history, asked)
    return 200, answer


def inspect_notes(body: dict) -> tuple:
    """What ``@inspect`` shows of a picture or a video (:func:`mc_plus_inspect.detail`):
    ``of``, ``[[kind, number]]``. ``items``, each with ``error`` in its place when it is not
    here any more."""
    import mc_plus_inspect

    body = body if isinstance(body, dict) else {}
    try:
        key = _key(body.get("character"), body.get("thread"))
    except Refused as said:
        return _error(str(said))
    items = []
    for one in (body.get("of") if isinstance(body.get("of"), list) else [])[:mc_plus_inspect.MOST]:
        try:
            kind, number = str(one[0]), int(one[1])
            if kind not in ("image", "video"):
                raise TypeError
        except (TypeError, ValueError, IndexError, KeyError):
            return _error("Which picture?")
        try:
            items.append(mc_plus_inspect.detail(key, kind, number))
        except ValueError as said:
            items.append({"word": f"@{kind}.{number}", "kind": kind, "number": number, "error": str(said)})
    return 200, {"ok": True, "items": items}


def save_message(body: dict) -> tuple:
    """A message of ``.new``, ``@NAME.update`` and ``@forge.lora`` alone, saved and sent
    nowhere (:func:`mc_plus_new.save_message`): ``text``, and ``tokens`` -- its uploads, a
    picture of which ``@object.info.attach.NAME.new`` may name. Answers ``said``, the status
    line's words, ``saved``, the macros' names, and ``used``, the uploads it read; 404
    ``unknown_macro`` for a message that saves nothing, which the page sends as words; 409
    ``taken`` for a name a macro of yours has, which the same message sent again replaces
    (``replace``)."""
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store_module
    import mc_plus_jobs
    import mc_plus_new

    body = body if isinstance(body, dict) else {}
    try:
        key = _key(body.get("character"), body.get("thread"))
    except Refused as said:
        return _error(str(said))
    text = str(body.get("text") or "")[:MAX_JSON]
    if not text.strip():
        return _error("Nothing to save.")
    try:
        conversation, _raw = store_module.read(service.chats(), key)
        history = list(conversation.messages)
    except Exception:
        logger.warning("Model Chain: a thread could not be read to save a macro", exc_info=True)
        return _error("This conversation could not be read.")
    try:
        found = mc_plus_new.save_message(
            key, text, history, uploads=_staged_uploads(body.get("tokens")),
            last_run=lambda macro_id: mc_plus_jobs.last_run(key, macro_id),
            replace=body.get("replace") is True)
    except mc_plus_new.NewRefused as said:
        return _error(str(said), 404 if said.code == "unknown_macro" else 409, said.code)
    try:
        import mc_plus_history

        mc_plus_history.record(key, text)
    except Exception:
        logger.debug("Model Chain: a message of saves' @ names could not be kept", exc_info=True)
    return 200, {"ok": True, **found}


def history(query: dict) -> tuple:
    """What the @ list offers first (:mod:`mc_plus_history`): ``tools``, across every
    conversation, and ``media``, the pictures and videos of the thread named, each
    ``{name: rank}``."""
    import mc_plus_history

    query = query if isinstance(query, dict) else {}
    key = None
    if query.get("character") and query.get("thread"):
        try:
            key = _key(query.get("character"), query.get("thread"))
        except Refused:
            key = None
    return 200, {"ok": True, "window": mc_plus_history.WINDOW, **mc_plus_history.ranks(key)}


def history_clear(body: dict) -> tuple:
    """Settings' Clear @ history: every list erased."""
    import mc_plus_history

    if not (isinstance(body, dict) and body.get("clear") is True):
        return _error("Say what to do with the @ history.")
    mc_plus_history.clear()
    return 200, {"ok": True, "said": CLEARED}


CLEARED = "The @ history is cleared."


def attached(query: dict) -> tuple:
    """The thread's pictures and videos of yours, for the ``@object.info.attach.`` list
    (:func:`mc_plus_attached.listing`), up to the message being edited (:func:`_up_to`)."""
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store_module
    import mc_plus_attached

    try:
        key = _key(query.get("character"), query.get("thread"))
    except Refused as said:
        return _error(str(said))
    try:
        conversation, _raw = store_module.read(service.chats(), key)
        rows = mc_plus_attached.listing(key, _up_to(conversation.messages, query or {}))
    except Exception:
        logger.warning("Model Chain: a thread's attachments could not be listed",
                       exc_info=True)
        return _error("This conversation's attachments could not be listed.")
    return 200, {"ok": True, "attached": rows}


def threads(query: dict) -> tuple:
    """A character's Conversation+ threads: their ids, and ``listed`` -- each with its
    title, when it last changed, its star and its ``revision``, the starred first and
    then the newest -- for the room, which lists its own bank and no other. The
    revision is what the room's Threads sheet renames or deletes a thread against, and
    ``pictures`` the two its row shows of what the thread's replies made
    (:func:`mc_plus_jobs.samples`)."""
    import mc_llm_conversation_service as service
    import mc_plus

    character = query.get("character")
    ids = mc_plus.threads_of(character)
    mine = set(ids)
    listed = []
    numbered = {}
    for thread in service.threads(character):
        if thread.get("thread_id") not in mine:
            continue
        revision, replies = _about(character, thread["thread_id"])
        listed.append({"thread_id": thread["thread_id"], "title": thread.get("title") or "",
                       "updated": thread.get("updated") or 0, "pinned": bool(thread.get("pinned")),
                       "revision": revision, "family": thread.get("family") or thread["thread_id"],
                       "pictures": _samples(replies, lambda thread_id=thread["thread_id"]: mc_plus.made_in(
                           _key(character, thread_id), numbered))})
    return 200, {"ok": True, "threads": ids, "listed": listed}


_abouts = FileMemo()
"""What :func:`_about` read of each thread, until its file changes."""


def _about(character, thread) -> tuple:
    """``(revision, replies)`` of a thread: what it compares as now -- its revision, or an
    older file's fingerprint -- and the job ids of each reply that has any, as it is shown,
    the newest first. ``(None, [])`` when it cannot be read: the sheet then sends it no
    rename or delete, and says why."""
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store_module
    import mc_plus

    def read():
        conversation, raw = store_module.read(service.chats(), key)
        if conversation.damaged:
            raise store_module.MetadataDamaged()
        kept = mc_plus.reply_jobs(conversation)
        replies = [kept.get(mc_plus.digest(message.text)) for message in conversation.messages
                   if message.role == "assistant"] if kept else []
        return store_module.token_of(conversation, raw), [ids for ids in reversed(replies) if ids]

    try:
        key = _key(character, thread)
        return _abouts.get(store_module.canonical(service.chats(), key), read)
    except Exception:
        return None, []


def _samples(replies, made_here) -> list:
    import mc_plus_jobs

    try:
        return mc_plus_jobs.samples(replies, made_here=made_here)
    except Exception:
        logger.debug("Model Chain: a thread's pictures could not be read for its row", exc_info=True)
        return []


def gallery(query: dict) -> tuple:
    """The room's Gallery (:mod:`mc_llm_media`), a conversation at a time: with ``thread``,
    the one on screen, whole, and ``rest``, the others to ask for one after another with
    ``family``. With neither, every one of them in one answer."""
    import mc_llm_media

    character = str(query.get("character") or "").strip()
    if not character:
        return _error("Whose gallery?")
    if "family" in query:
        found = mc_llm_media.gallery_of(character, query.get("family"))
        return 200, {"ok": True, "groups": [found] if found else []}
    if "thread" in query:
        found, rest = mc_llm_media.gallery_opened(character, str(query.get("thread") or ""))
        return 200, {"ok": True, "groups": [found] if found else [], "rest": rest}
    return 200, {"ok": True, "groups": mc_llm_media.gallery(character)}


def strip(query: dict) -> tuple:
    """Every picture and video of a thread's family, a group a message of yours
    (:func:`mc_llm_media.strip`), and how many it is still making: the strip over the
    room's composer."""
    import mc_llm_media

    try:
        key = _key(query.get("character"), query.get("thread"))
    except Refused as said:
        return _error(str(said))
    # Counted first: one that ends between the two is then asked for once more.
    pending = mc_llm_media.pending(key)
    return 200, {"ok": True, "groups": mc_llm_media.strip(key), "pending": pending}


def tree(query: dict) -> tuple:
    """The branches of a thread's family as a tree (:func:`mc_plus_tree.tree`): the
    room's Branches view."""
    import mc_plus_tree

    try:
        key = _key(query.get("character"), query.get("thread"))
    except Refused as said:
        return _error(str(said))
    try:
        found = mc_plus_tree.tree(key)
    except Exception:
        logger.warning("Model Chain: a thread's branches could not be read", exc_info=True)
        return _error("This conversation's branches could not be read.")
    return 200, {"ok": True, **found}


# ------------------------------------------------------------------ the jobs --


def jobs(query: dict) -> tuple:
    import mc_plus_jobs

    try:
        key = _key(query.get("character"), query.get("thread"))
    except Refused as said:
        return _error(str(said))
    # Where the changes stood before the jobs are read: what the page sends back as
    # ``since``, to be told next time only what has changed after it.
    at = mc_plus_jobs.changes_at()
    since = mc_plus_jobs.changes_since(query.get("since"))
    return 200, {"ok": True, "at": at, "busy": mc_plus_jobs.busy(key),
                 "jobs": mc_plus_jobs.for_thread(key, since=since)}


def _thread_of(body) -> str:
    """The thread whose card was pressed, as a page names it, or ``""``."""
    thread = (body or {}).get("thread") if isinstance(body, dict) else ""
    return thread.strip()[:120] if isinstance(thread, str) else ""


def job_action(job_id: str, action: str, body: dict) -> tuple:
    import mc_plus_jobs

    if action not in JOB_ACTIONS:
        return _error("A job is run, dismissed, cancelled, run again or re-rolled.", 404, "not_found")
    try:
        if action == "run":
            prompt = body.get("prompt") if isinstance(body.get("prompt"), str) else None
            found = mc_plus_jobs.run(job_id, prompt)
        elif action == "dismiss":
            found = mc_plus_jobs.dismiss(job_id)
        elif action == "cancel":
            found = mc_plus_jobs.cancel(job_id)
        elif action == "reroll":
            found = mc_plus_jobs.again(job_id, reroll=True, thread=_thread_of(body))
        else:
            found = mc_plus_jobs.again(job_id, thread=_thread_of(body))
    except mc_plus_jobs.Refused as said:
        return _error(str(said), 409, "refused")
    return 200, {"ok": True, "job": found}


def output(job_id: str, index, small: bool = False) -> tuple | None:
    """``(path, media type)`` a card asks for: what a job made, or its small copy for a
    tile (``?small=1``: mc_plus_jobs.small)."""
    import mc_plus_jobs

    try:
        if small:
            return mc_plus_jobs.small(str(job_id or ""), int(index))
        return mc_plus_jobs.served(str(job_id or ""), int(index))
    except (TypeError, ValueError):
        return None


def output_save(job_id: str, index, body: dict) -> tuple:
    """A card's picture saved where the gallery's save zones save one: ``(status, body)``."""
    import mc_plus_jobs

    try:
        return 200, mc_plus_jobs.save_output(str(job_id or ""), index, str((body or {}).get("to") or ""))
    except mc_plus_jobs.Refused as refusal:
        return _error(str(refusal), 409, "refused")
    except Exception:
        logger.warning("Model Chain: a Conversation+ picture could not be saved", exc_info=True)
        return _error("It could not be saved; the log says why.", 500, "failed")


def learn(body: dict) -> tuple:
    """Learn's **Ask about this**: the character's Learn conversation, made when it has
    none (:func:`mc_plus_learn.open_for`), ``(status, body)``; with ``context``, the tokens
    its questions run the model at, and ``model_context``, the model's own, which the
    user's threads keep -- 0 for either that cannot be worked out."""
    try:
        import mc_plus_learn

        found = mc_plus_learn.open_for((body or {}).get("character"))
        found.update(_learn_contexts(found.get("character")))
        return 200, found
    except Exception as exc:
        try:
            import mc_plus_learn

            if isinstance(exc, mc_plus_learn.Refused):
                return _error(str(exc), 409, "refused")
        except Exception:
            pass
        logger.warning("Model Chain: Conversation+ — Learn's conversation could not be opened",
                       exc_info=True)
        return _error("Learn's conversation could not be opened; the log says why.", 500, "failed")


def _learn_contexts(character) -> dict:
    """``{context, model_context}`` for the character's Learn conversation: the tokens
    its questions run the model at, and the model's own; 0 for what cannot be said."""
    try:
        import mc_llm_conversation_ops as ops
        import mc_plus_learn

        return {"context": int(ops._learn_context(mc_plus_learn.key_for(character)) or 0),
                "model_context": int(ops._context_size() or 0)}
    except Exception:
        logger.debug("Model Chain: could not say Learn's context", exc_info=True)
        return {"context": 0, "model_context": 0}


def learn_close(_body: dict | None = None) -> tuple:
    """Learn's conversation was left -- Back, another thread or character, the page put
    away: the model's start of its own for it stopped, and nothing of it kept; its thread
    stays (:func:`mc_plus_learn.close`), ``(status, body)``. Asked again, it stops nothing."""
    try:
        import mc_plus_learn

        return 200, mc_plus_learn.close()
    except Exception:
        logger.warning("Model Chain: Conversation+ — Learn could not be closed", exc_info=True)
        return _error("Learn could not be closed; the log says why.", 500, "failed")


LANES = {"image": "forge", "video": "wangp"}
"""A queue by its word on the page, and its lane in mc_plus_jobs."""


def settings_answer(character: str) -> dict:
    """What the room's Settings draws for ``character``: each of its simple controls
    (:data:`mc_llm_generation.PLUS_KEYS`) with its value in force, its range or its
    choices, and whether the character chose it (``own``) -- Thinking only for a model
    that thinks, Reply length never longer than the context."""
    import mc_llm_generation as generation

    state = generation.character_in_force(character)
    model = state.model
    controls = []
    for key in generation.PLUS_KEYS:
        own = key in state.own
        if key == generation.THINKING_KEY:
            if model is None or not model.thinks:
                continue
            import mc_llm_thinking as thinking

            controls.append({"key": key, "label": "Thinking", "kind": "choice", "own": own,
                             "value": state.level,
                             "choices": [{"value": level, "label": thinking.LEVEL_NAMES[level]}
                                         for level in thinking.LEVELS]})
            continue
        setting = generation.BY_KEY[key]
        value = state.values.get(key)
        if key == "reply_tokens":
            lengths = generation.choices_below(generation.REPLY_LENGTHS, _context_now())
            value = int(value or generation.REPLY_DEFAULT)
            if value not in lengths:
                lengths = sorted(set(lengths) | {value})
            controls.append({"key": key, "label": setting.label, "kind": "choice", "own": own,
                             "value": value,
                             "choices": [{"value": length, "label": f"{length:,} tokens"}
                                         for length in lengths]})
            continue
        controls.append({"key": key, "label": setting.label, "kind": "number", "own": own,
                         "value": value, "min": setting.minimum, "max": setting.maximum,
                         "step": setting.step, "info": setting.info})
    return {"ok": True, "character": character, "model": model.name if model is not None else "",
            "controls": controls,
            "own": sum(1 for key in generation.PLUS_KEYS if key in state.own)}


def _context_now() -> int:
    """The context the model runs at, for Reply length's choices; 0 when unknown."""
    try:
        import mc_llm_conversation_ops as ops

        return int(ops._context_size())  # noqa: SLF001 - the one reading of it
    except Exception:
        return 0


def settings(query: dict) -> tuple:
    """Settings' controls for a character: ``(status, body)``."""
    character = str(query.get("character") or "").strip()
    if not character:
        return _error("Choose who you are talking to first.")
    try:
        return 200, settings_answer(character)
    except Exception:
        logger.warning("Model Chain: Conversation+'s settings could not be read", exc_info=True)
        return _error("The settings could not be read; the log says why.", 500, "failed")


def settings_set(body: dict) -> tuple:
    """Keep one of a character's Conversation+ settings, forget it, or forget them all."""
    import mc_llm_generation as generation

    body = body or {}
    character = str(body.get("character") or "").strip()
    if not character:
        return _error("Choose who you are talking to first.")
    try:
        if body.get("reset"):
            generation.reset_character(character)
            logger.info("Model Chain: Conversation+ — a character's settings went back to the "
                        "model's defaults")
        else:
            key = str(body.get("key") or "")
            generation.choose_character_value(character, key, body.get("value"))
            logger.info("Model Chain: Conversation+ — a character's %s was changed", key)
        return 200, settings_answer(character)
    except generation.Refused as said:
        return _error(str(said), 409, "refused")
    except Exception:
        logger.warning("Model Chain: Conversation+'s settings could not be changed", exc_info=True)
        return _error("The setting could not be kept; the log says why.", 500, "failed")


def ready(body: dict) -> tuple:
    """A Conversation+ thread was opened or came back into view: load the model if it is
    not up and read the thread ahead in the background (``ops.get_ready``; 2026-12-19:
    "It should always be ready for me to hit the button"). ``(status, body)``, with
    whether it started and, when not, a word for why."""
    try:
        key = _key(str(body.get("character") or "").strip(), str(body.get("thread") or "").strip())
    except Refused as said:
        return _error(str(said))
    try:
        import mc_llm_conversation_ops as ops

        found = ops.get_ready(key)
    except Exception:
        logger.debug("Model Chain: Conversation+ — an opened thread could not be got ready",
                     exc_info=True)
        return 200, {"ok": True, "started": False, "why": "failed"}
    return 200, {"ok": True, "started": bool(found.get("started")),
                 "why": str(found.get("why") or "")}


def resume(body: dict) -> tuple:
    """A Conversation+ thread was opened in the Forge Assistant's panel or the WanGP
    studio while what it was doing waited for another conversation's message (2026-12-21:
    "switching back to that thread should continue what was queued for generation, or
    text that being written"): its reply goes on from its words, its pictures are taken
    again, first, and its Count goes on (``ops.resume``). Nothing is read ahead: the room
    asks that of ``/ready``. ``(status, body)`` with whether anything was waiting."""
    try:
        key = _key(str(body.get("character") or "").strip(), str(body.get("thread") or "").strip())
    except Refused as said:
        return _error(str(said))
    try:
        import mc_llm_conversation_ops as ops

        went_on = ops.resume(key)
    except Exception:
        logger.debug("Model Chain: Conversation+ — an opened thread's work could not go on",
                     exc_info=True)
        return 200, {"ok": True, "resumed": False}
    return 200, {"ok": True, "resumed": bool(went_on)}


def tokens(query: dict) -> tuple:
    """What a thread's next prompt is made of, for the token bar in Settings:
    ``(status, body)``. Counts and the numbers of pictures and videos alone."""
    try:
        key = _key(str(query.get("character") or "").strip(), str(query.get("thread") or "").strip())
    except Refused as said:
        return _error(str(said))
    try:
        import mc_llm_conversation_ops as ops

        found = ops.prompt_parts(key)
    except Exception:
        logger.warning("Model Chain: Conversation+ — the prompt's parts could not be counted",
                       exc_info=True)
        return _error("The prompt could not be counted; the log says why.", 500, "failed")
    if not found:
        return _error("This conversation has nothing to count yet.", 404, "missing")
    return 200, dict(found, ok=True)


def card() -> tuple:
    """Settings' *The LLM and pictures on one card* (:mod:`mc_card_queue`): ``{mode,
    choices, shared, where}``. ``shared`` is whether the two are on one card now, and
    ``where`` what the language model runs on when they are not."""
    import mc_card_queue

    shared = mc_card_queue.shares() or mc_card_queue.beside()
    where = ""
    if not shared:
        try:
            import mc_llm_runtime

            found = mc_llm_runtime.config()
            where = str((getattr(found, "card_name", "") or getattr(found, "device_name", ""))
                        if found.configured else "")
        except Exception:
            logger.debug("Model Chain: could not read where the language model runs",
                         exc_info=True)
    return 200, {"ok": True, "mode": mc_card_queue.mode() or mc_card_queue.TURNS,
                 "choices": [{"value": value, "label": label.split(" — ")[0]}
                             for value, label in mc_card_queue.MODES],
                 "shared": shared, "where": where}


def card_set(body: dict) -> tuple:
    """Choose *Switch* or *Side by side*, kept with Forge's settings. The next message or
    picture goes by it."""
    import mc_card_queue
    import mc_llm_setup_panel

    wanted = (body or {}).get("mode")
    if wanted not in dict(mc_card_queue.MODES):
        return _error("Choose Switch or Side by side.")
    if mc_llm_setup_panel.write_option(mc_card_queue.OPT_MODE, wanted):
        return _error("That choice could not be saved; the log says why.", 500, "failed")
    logger.info("Model Chain: the LLM and pictures on one card — %s was chosen",
                dict(mc_card_queue.MODES)[wanted].split(" — ")[0])
    return card()


def made_notes() -> tuple:
    """Settings' *Note what macros make* (:mod:`mc_plus_made_notes`): ``{on}``."""
    import mc_plus_made_notes

    return 200, {"ok": True, "on": mc_plus_made_notes.enabled(),
                 "most": mc_plus_made_notes.MAX_PICTURES}


def made_notes_set(body: dict) -> tuple:
    """Turn *Note what macros make* on or off: ``{"on": true}``."""
    import mc_plus_made_notes

    if not (isinstance(body, dict) and isinstance(body.get("on"), bool)):
        return _error("Say whether to note what macros make.")
    mc_plus_made_notes.set_enabled(body["on"])
    return made_notes()


def lane_stop(lane: str) -> tuple:
    """Stop Conversation+'s image or video queue: ``(status, body)``."""
    import mc_plus_jobs

    found = LANES.get(str(lane or ""))
    if found is None:
        return _error("A queue is images or videos.", 404, "not_found")
    try:
        return 200, mc_plus_jobs.stop_lane(found)
    except mc_plus_jobs.Refused as said:
        return _error(str(said), 409, "refused")


def guide() -> tuple:
    """Learn's guide as written, for the page to draw: ``(status, body)``. Read at
    every ask, so an edit of the file shows at the next Learn without a restart."""
    try:
        raw = GUIDE_FILE.read_bytes()
    except OSError:
        logger.warning("Model Chain: Conversation+'s guide could not be read")
        return _error("The guide could not be read; the log says so.", 500, "unreadable")
    # Whether Ask about this can start Learn's conversation where LLM Studio's model is
    # set to run (mc_plus_learn.offered): its button is greyed with the reason when not.
    try:
        import mc_plus_learn

        learn = mc_plus_learn.offered()
    except Exception:
        logger.debug("Model Chain: could not read whether Learn can run", exc_info=True)
        learn = {"offered": True, "reason": ""}
    return 200, {"ok": True, "text": raw.decode("utf-8", "replace"), "learn": learn}


# ---------------------------------------------------------------- the routes --


def _offload(call, *args):
    try:
        from starlette.concurrency import run_in_threadpool

        return run_in_threadpool(call, *args)
    except ImportError:                              # pragma: no cover - tests
        async def here():
            return call(*args)

        return here()


async def _json_body(request) -> dict:
    raw = await request.body()
    if len(raw) > MAX_JSON:
        return {}
    try:
        found = json.loads(raw.decode("utf-8") or "{}")
    except (ValueError, UnicodeDecodeError):
        return {}
    return found if isinstance(found, dict) else {}


def _answer(payload: dict, status: int = 200):
    return JSONResponse(payload, status_code=status, headers={"Cache-Control": "no-store"})


def install(_demo=None, app=None) -> bool:
    """Register :data:`ROUTES` on the WebUI's FastAPI app, and start the job lanes.
    Idempotent, never fatal."""
    try:
        import mc_plus_jobs

        mc_plus_jobs.start()
    except Exception:
        logger.warning("Model Chain: Conversation+'s jobs could not start", exc_info=True)
    import mc_screen_copy

    mc_screen_copy.start()
    if app is None or not hasattr(app, "add_api_route"):
        return False
    existing = {getattr(route, "path", None) for route in getattr(app, "routes", [])}
    if all(path in existing for path in ROUTES):
        return True
    if Request is None or JSONResponse is None:
        logger.debug("Model Chain: no FastAPI to register Conversation+'s routes on")
        return False

    import mc_llm_conversation_api as conversation

    def gate(request):
        try:
            conversation.checked(request)
        except conversation.Refused as refusal:
            return _answer({"ok": False, "error": {
                "code": "forbidden" if refusal.status == 403 else "auth_required",
                "message": refusal.reason, "retryable": False}}, refusal.status)
        return None

    def answered(found):
        status, payload = found
        return _answer(payload, status)

    async def macros_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        if request.method == "POST":
            body = await _json_body(request)
            return answered(await _offload(macro_save, body))
        return answered(await _offload(macros_list))

    async def macro_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        macro_id = request.path_params.get("macro", "")
        if request.method == "DELETE":
            return answered(await _offload(macro_delete, macro_id))
        body = await _json_body(request)
        return answered(await _offload(macro_update, macro_id, body))

    async def snapshot_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        body = await _json_body(request)
        try:
            return answered(await _offload(snapshot, body))
        except Exception:
            logger.warning("Model Chain: a Conversation+ snapshot failed", exc_info=True)
            return answered(_error("The snapshot could not be taken.", 500, "failed"))

    async def thread_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        if request.method == "POST":
            body = await _json_body(request)
            return answered(await _offload(thread_set, body))
        return answered(await _offload(thread_state, dict(request.query_params)))

    async def threads_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        return answered(await _offload(threads, dict(request.query_params)))

    async def jobs_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        status, found = await _offload(jobs, dict(request.query_params))
        # Written out and compressed off the loop: it is asked for every two seconds.
        return await mc_packed_answer.answer(request, _offload, found, status, {"Cache-Control": "no-store"})

    async def job_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        body = await _json_body(request)
        return answered(await _offload(job_action, request.path_params.get("job", ""),
                                       request.path_params.get("action", ""), body))

    async def output_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        found = await _offload(output, request.path_params.get("job", ""),
                               request.path_params.get("index", ""),
                               request.query_params.get("small") == "1")
        if found is None or FileResponse is None:
            return answered(_error("That is no longer here.", 404, "not_found"))
        import mc_screen_copy

        path, media = found
        # ``?view=1``: the picture as full screen first shows it (mc_screen_copy).
        if request.query_params.get("view") == "1" and Response is not None:
            copy, took = await _offload(mc_screen_copy.copy_in, path)
            if copy:
                return Response(content=copy, media_type=mc_screen_copy.media_of(copy),
                                headers=mc_screen_copy.headers_for(took))
        return FileResponse(str(path), media_type=media, headers=mc_screen_copy.AS_IT_IS)

    async def save_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        body = await _json_body(request)
        return answered(await _offload(output_save, request.path_params.get("job", ""),
                                       request.path_params.get("index", ""), body))

    async def guide_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        return answered(await _offload(guide))

    async def strip_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        return answered(await _offload(strip, dict(request.query_params)))

    async def tree_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        return answered(await _offload(tree, dict(request.query_params)))

    async def gallery_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        return answered(await _offload(gallery, dict(request.query_params)))

    async def wildcards_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        return answered(await _offload(wildcards, dict(request.query_params)))

    async def objects_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        return answered(await _offload(objects, dict(request.query_params)))

    async def object_picture_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        found = await _offload(object_picture, request.query_params.get("name", ""))
        if found is None or FileResponse is None:
            return answered(_error("That is no longer here.", 404, "not_found"))
        path, media = found
        return FileResponse(str(path), media_type=media,
                            headers={"Cache-Control": "private, max-age=600"})

    async def loras_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        if request.method == "POST":
            body = await _json_body(request)
            return answered(await _offload(loras, body))
        return answered(await _offload(loras, dict(request.query_params)))

    async def lora_picture_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        found = await _offload(lora_picture, request.query_params.get("name", ""))
        if found is None or FileResponse is None:
            return answered(_error("That LoRA has no picture.", 404, "not_found"))
        path, media = found
        return FileResponse(str(path), media_type=media,
                            headers={"Cache-Control": "private, max-age=600"})

    async def lora_save_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        body = await _json_body(request)
        return answered(await _offload(lora_save, body))

    def lora_route(answer):
        async def route(request: Request):  # type: ignore[valid-type]
            refused = gate(request)
            if refused is not None:
                return refused
            body = await _json_body(request)
            return answered(await _offload(answer, body))

        return route

    async def save_message_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        body = await _json_body(request)
        return answered(await _offload(save_message, body))

    async def attached_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        return answered(await _offload(attached, dict(request.query_params)))

    async def learn_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        body = await _json_body(request)
        return answered(await _offload(learn, body))

    async def learn_close_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        return answered(await _offload(learn_close, {}))

    async def settings_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        if request.method == "POST":
            body = await _json_body(request)
            return answered(await _offload(settings_set, body))
        return answered(await _offload(settings, dict(request.query_params)))

    async def guide_defaults_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        body = await _json_body(request)
        return answered(await _offload(guide_default_set, body))

    async def history_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        if request.method == "POST":
            body = await _json_body(request)
            return answered(await _offload(history_clear, body))
        return answered(await _offload(history, dict(request.query_params)))

    async def tokens_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        return answered(await _offload(tokens, dict(request.query_params)))

    async def card_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        if request.method == "POST":
            body = await _json_body(request)
            return answered(await _offload(card_set, body))
        return answered(await _offload(card))

    async def made_notes_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        if request.method == "POST":
            body = await _json_body(request)
            return answered(await _offload(made_notes_set, body))
        return answered(await _offload(made_notes))

    async def ready_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        body = await _json_body(request)
        return answered(await _offload(ready, body))

    async def resume_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        body = await _json_body(request)
        return answered(await _offload(resume, body))

    async def lane_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        return answered(await _offload(lane_stop, request.path_params.get("lane", "")))

    try:
        for path, handler, methods in ((MACROS_ROUTE, macros_route, ["GET", "POST"]),
                                       (MACRO_ROUTE, macro_route, ["POST", "DELETE"]),
                                       (SNAPSHOT_ROUTE, snapshot_route, ["POST"]),
                                       (THREAD_ROUTE, thread_route, ["GET", "POST"]),
                                       (THREADS_ROUTE, threads_route, ["GET"]),
                                       (JOBS_ROUTE, jobs_route, ["GET"]),
                                       (JOB_ROUTE, job_route, ["POST"]),
                                       (OUTPUT_ROUTE, output_route, ["GET"]),
                                       (SAVE_ROUTE, save_route, ["POST"]),
                                       (GUIDE_ROUTE, guide_route, ["GET"]),
                                       (GALLERY_ROUTE, gallery_route, ["GET"]),
                                       (STRIP_ROUTE, strip_route, ["GET"]),
                                       (TREE_ROUTE, tree_route, ["GET"]),
                                       (WILDCARDS_ROUTE, wildcards_route, ["GET"]),
                                       (OBJECTS_ROUTE, objects_route, ["GET"]),
                                       (OBJECT_PICTURE_ROUTE, object_picture_route, ["GET"]),
                                       (LORAS_ROUTE, loras_route, ["GET", "POST"]),
                                       (LORA_PICTURE_ROUTE, lora_picture_route, ["GET"]),
                                       (LORA_SAVE_ROUTE, lora_save_route, ["POST"]),
                                       (LORA_COMPARE_ROUTE, lora_route(lora_compare), ["POST"]),
                                       (LORA_MACRO_ROUTE, lora_route(lora_macro), ["POST"]),
                                       (LORA_USE_ROUTE, lora_route(lora_use), ["POST"]),
                                       (BOXES_ROUTE, lora_route(boxes), ["POST"]),
                                       (INSPECT_ROUTE, lora_route(inspect_notes), ["POST"]),
                                       (SAVE_MESSAGE_ROUTE, save_message_route, ["POST"]),
                                       (ATTACHED_ROUTE, attached_route, ["GET"]),
                                       (LEARN_ROUTE, learn_route, ["POST"]),
                                       (LEARN_CLOSE_ROUTE, learn_close_route, ["POST"]),
                                       (SETTINGS_ROUTE, settings_route, ["GET", "POST"]),
                                       (LANE_ROUTE, lane_route, ["POST"]),
                                       (GUIDE_DEFAULTS_ROUTE, guide_defaults_route, ["POST"]),
                                       (HISTORY_ROUTE, history_route, ["GET", "POST"]),
                                       (TOKENS_ROUTE, tokens_route, ["GET"]),
                                       (MADE_NOTES_ROUTE, made_notes_route, ["GET", "POST"]),
                                       (CARD_ROUTE, card_route, ["GET", "POST"]),
                                       (READY_ROUTE, ready_route, ["POST"]),
                                       (RESUME_ROUTE, resume_route, ["POST"])):
            if path not in existing:
                app.add_api_route(path, handler, methods=methods)
    except Exception:
        logger.debug("Model Chain: could not register Conversation+'s routes", exc_info=True)
        return False
    return True


__all__ = ["ATTACHED_ROUTE", "BOXES_ROUTE", "INSPECT_ROUTE", "boxes", "inspect_notes", "CLEARED", "GUIDE_DEFAULTS_ROUTE", "HISTORY_ROUTE", "GUIDE_FILE", "GUIDE_ROUTE", "JOBS_ROUTE", "JOB_ROUTE",
           "LANES", "LANE_ROUTE", "LEARN_CLOSE_ROUTE", "LEARN_ROUTE", "LORAS_ROUTE",
           "LORA_COMPARE_ROUTE", "LORA_MACRO_ROUTE", "LORA_PICTURE_ROUTE", "LORA_USE_ROUTE",
           "LORA_SAVE_ROUTE", "MACROS_ROUTE", "MACRO_ROUTE", "MADE_NOTES_ROUTE", "CARD_ROUTE",
           "OUTPUT_ROUTE", "PREFIX", "READY_ROUTE", "RESUME_ROUTE", "ROUTES", "SAVE_MESSAGE_ROUTE", "SAVE_ROUTE",
           "SETTINGS_ROUTE", "SNAPSHOT_ROUTE",
           "THREADS_ROUTE",
           "THREAD_ROUTE", "attached", "guide", "guide_default_set", "history", "history_clear", "install", "lane_stop", "learn", "learn_close",
           "lora_save", "card", "card_set", "made_notes", "made_notes_set",
           "lora_compare", "lora_macro", "lora_use", "loras", "save_message", "settings", "settings_answer", "settings_set",
           "job_action", "jobs", "macro_delete", "macro_save", "macro_update", "macros_list",
           "output_save", "ready", "retake", "snapshot", "thread_set", "thread_state", "threads",
           "where_now"]

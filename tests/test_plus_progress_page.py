"""Re-roll, how far a job has got and a WanGP LoRA's schedule, on Conversation+'s page
(docs/28 §23 to §25), in Chromium -- the room's harness of ``tests/test_plus_page.py``.

2026-12-10: "I want for the exact same message to generate a brand new prompt"; "progress
dialog for the images, progress dialog for the videos, and progress dialog for switching
cache, and these are in the places that they belong"; "need my macro to support step wise
scheduling".
"""

from __future__ import annotations

from test_plus_page import browser, job, page, pick_run, reply_with, settle, show_details  # noqa: F401

READING = ("Re-rolling its prompt: setting the conversation aside, reading it up to this "
           "call… 40% of 2,000 tokens")


def acts(page):
    return page.evaluate("$$('.job').map((c) => [c.dataset.job || c.getAttribute('data-job'), "
                         "[...c.querySelectorAll('.job-act')].map((b) => b.textContent)])")


def draw(page, jobs, text=None):
    ids = list(jobs)
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": jobs, "busy": any(not found.get("over") for found in jobs.values())},
        reply_with(text or " ".join('<macro name="krea.cat">x</macro>' for _ in ids), ids)])
    settle(page, 120)


def card(page):
    return page.evaluate("""() => { const meter = $(".job-meter");
        return {state: $(".job-state").textContent, shown: !meter.hidden,
                waiting: meter.classList.contains("waiting"), width: $(".job-fill").style.width}; }""")


def test_a_card_whose_prompt_the_model_wrote_offers_reroll_and_a_fixed_one_does_not(page):
    page.evaluate("openPlus()")
    draw(page, {"j1": job(id="j1", wrote="reply"),
                "j2": job(id="j2", fixed=True, wrote="fixed", prompt="a cat, always"),
                "j3": job(id="j3", state="failed", state_text="Failed", wrote="refine",
                          error="Forge stopped.")})
    # One card a reply, showing the run tapped in its gallery (docs/28 §91.4).
    found = []
    for run in ("j1", "j2", "j3"):
        pick_run(page, run)
        found.extend(page.evaluate("$$('.job').map((c) => [...c.querySelectorAll('.job-act')]"
                                   ".map((b) => [b.textContent, b.dataset.jobAct]))"))
    assert found == [[["Again", "again"], ["Re-roll prompt", "reroll"]],
                     [["Again", "again"]],
                     [["Again", "again"], ["Re-roll prompt", "reroll"]]]
    pick_run(page, "j1")
    show_details(page)
    page.locator("#mc-plus-room [data-job=j1][data-job-act=reroll]").click()
    settle(page, 150)
    assert page.evaluate("requests('POST', '/plus/jobs/').map((c) => c[2])") == [
        "/plus/jobs/j1/reroll"]


def test_a_running_card_offers_no_reroll(page):
    page.evaluate("openPlus()")
    draw(page, {"j1": job(id="j1", state="running", state_text="Running…", over=False,
                          wrote="reply")})
    assert page.evaluate("$$('.job-act').map((b) => b.textContent)") == ["Cancel", "Stop all images"]


def test_a_wangp_cards_steps_line_share_and_time_are_painted_into_the_card_it_has(page):
    page.evaluate("openPlus()")
    running = dict(id="j9", macro="ltx.move", family="ltx23", kind="video", lane="wangp",
                   state="running", state_text="Running…", status="Step 3 / 8", over=False)
    draw(page, {"j9": job(**running, progress={"fraction": 0.375, "step": 3, "steps": 8,
                                               "text": "Denoising", "elapsed": 6, "left": 10})},
         '<macro name="ltx.move">x</macro>')
    assert card(page) == {"state": "Step 3 of 8 · Denoising · 38% · 0:06, about 0:10 left",
                          "shown": True, "waiting": False, "width": "37.5%"}
    page.evaluate("() => { $('.job').dataset.kept = 'yes'; }")
    draw(page, {"j9": job(**running, progress={"fraction": 0.5, "step": 4, "steps": 8,
                                               "text": "Denoising", "elapsed": 8, "left": 8})},
         '<macro name="ltx.move">x</macro>')
    assert page.evaluate("$('.job').dataset.kept") == "yes", "the same card, painted"
    assert card(page)["state"] == "Step 4 of 8 · Denoising · 50% · 0:08, about 0:08 left"
    assert card(page)["width"] == "50%"


def test_a_share_wangp_has_not_said_draws_a_bar_that_moves(page):
    page.evaluate("openPlus()")
    draw(page, {"j9": job(id="j9", macro="ltx.move", family="ltx23", kind="video", lane="wangp",
                          state="running", state_text="Running…", status="Loading the model",
                          over=False, progress={"fraction": None, "step": None, "steps": None,
                                                "text": "Loading the model", "elapsed": 75,
                                                "left": None})},
         '<macro name="ltx.move">x</macro>')
    assert card(page) == {"state": "Loading the model · 1:15", "shown": True, "waiting": True,
                          "width": ""}
    moving = page.evaluate("getComputedStyle($('.job-meter.waiting .job-fill')).animationName")
    assert moving == "mc-plus-meter"
    page.emulate_media(reduced_motion="reduce")
    settle(page, 50)
    assert page.evaluate("getComputedStyle($('.job-meter.waiting .job-fill')).animationName") == "none"


def test_a_job_in_wangps_queue_draws_no_bar(page):
    page.evaluate("openPlus()")
    draw(page, {"j9": job(id="j9", macro="ltx.move", family="ltx23", kind="video", lane="wangp",
                          state="running", state_text="Running…", status="In WanGP's queue",
                          over=False, progress=None)},
         '<macro name="ltx.move">x</macro>')
    found = card(page)
    assert found["state"] == "In WanGP's queue" and found["shown"] is False


def test_a_rerolled_prompts_card_says_what_it_does_and_how_far(page):
    page.evaluate("openPlus()")
    writing = dict(id="j4", state="writing", state_text="Writing its prompt…", prompt="",
                   over=False, wrote="reply", reroll={"how": "reply", "of": "j1"})
    draw(page, {"j4": job(**writing, status=READING,
                          progress={"fraction": 0.4, "step": None, "steps": None, "text": "",
                                    "elapsed": None, "left": 3})})
    assert card(page) == {"state": READING, "shown": True, "waiting": False, "width": "40%"}
    # Its line moves on twice a second with the job's seq as it was: painted, not drawn again.
    page.evaluate("() => { $('.job').dataset.kept = 'yes'; }")
    further = READING.replace("40%", "60%")
    draw(page, {"j4": job(**writing, status=further,
                          progress={"fraction": 0.6, "step": None, "steps": None, "text": "",
                                    "elapsed": None, "left": 2})})
    assert page.evaluate("$('.job').dataset.kept") == "yes"
    assert card(page) == {"state": further, "shown": True, "waiting": False, "width": "60%"}


def test_a_wangp_macros_loras_are_edited_as_wangps_tokens(page):
    page.evaluate("""() => { MACROS[1].loras = [
        {name: "high.safetensors", weight: 1, multiplier: "1,0.8;0"},
        {name: "low.safetensors", weight: 0.5}]; }""")
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    extras = page.evaluate("[...document.querySelectorAll('.mc-sheet-plus .mc-plus-macro-extras')]"
                           ".map((n) => n.textContent)")
    assert any("2 LoRAs, 1 scheduled" in text for text in extras), extras
    page.locator(".mc-sheet-plus .mc-plus-edit").nth(1).click()
    settle(page, 150)
    editor = page.locator(".mc-sheet-plus").last
    fields = editor.locator(".mc-plus-lora-weight")
    assert [fields.nth(at).input_value() for at in range(2)] == ["1,0.8;0", "0.5"]
    assert editor.locator(".mc-plus-lora-schedule").count() == 2
    assert fields.nth(0).get_attribute("type") == "text"
    fields.nth(0).fill(" 1, 0.9 ; 0 ")
    fields.nth(1).fill("0.75")
    editor.locator(".mc-sheet-save").click()
    settle(page, 200)
    saved = page.evaluate("requests('POST', '/plus/macros/').map((c) => c[3].loras)")
    assert saved == [[{"name": "high.safetensors", "weight": 1, "multiplier": "1,0.9;0"},
                      {"name": "low.safetensors", "weight": 0.75, "multiplier": "0.75"}]]


def test_a_forge_macros_lora_keeps_one_weight(page):
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").first.click()
    settle(page, 150)
    editor = page.locator(".mc-sheet-plus").last
    assert editor.locator(".mc-plus-lora-schedule").count() == 0
    assert editor.locator(".mc-plus-lora-weight").get_attribute("type") == "number"
    editor.locator(".mc-sheet-save").click()
    settle(page, 200)
    saved = page.evaluate("requests('POST', '/plus/macros/').map((c) => c[3].loras)")
    assert saved == [[{"name": "fluffy", "weight": 0.8}]]

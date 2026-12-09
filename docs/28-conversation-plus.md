# Conversation+: a conversation that makes pictures and videos with your macros (2026-12-09)

> "I really like them all. You think they can all be built? I would definitely
> need a very short tutorial description written for me as a user"

> "I supposed, the hidded appended system prompt needs to instruct our model
> about context of me asking for an image or a video, and knowing whether or
> not a macro is available that can fulfil what im asking for. New image, image
> edit, new video, or first frame to video."

> "Start development now. First review the current PR and latest branches for
> any diff. Let's go. Develope it all in one big update. Do all the phases in
> one go"

Conversation+ is a mode of LLM Studio, beside Conversation. It runs on the same
local model, and Conversation, the Forge Assistant's panel and the WanGP studio
work as they did. In a
Conversation+ thread the model can make pictures in Forge and videos in WanGP
"by calling macros I make". A macro is a tab's settings, kept under a name by
**Snapshot as macro**. The pictures and videos come back into the conversation.

`mc_plus.py` (the thread, what the model is told, the calls), `mc_plus_macros.py`
(the macros), `mc_plus_jobs.py` (the runs), `mc_plus_forge.py` (Forge's half),
`mc_plus_api.py` (the routes), `mc_plus_panel.py` (the workspace in LLM Studio),
`javascript/forge_assistant_plus.js` (the page) and a section of `style.css`.
WanGP's half is Mini Paint NEO's `minipaint_neo.wangp.macros` (§8).

## A very short tutorial

1. **Make a macro.** Load Krea 2 or MOSS-Image on **Txt2Img** and set the tab
   up the way you like it. Then open the Forge Assistant's **⋯** menu and
   choose **Snapshot as macro**. Give it a short name, like `krea.portrait`,
   look over its guide, and press **Save macro**.
   - Img2Img, or Txt2Img with ImageStitch on, makes an **edit** macro.
   - WanGP on MiniMax H3, LTX 2.3 or LTX 2.5 makes a **video** macro.
2. **Open Conversation+.** In LLM Studio, press **☰** and choose **Conversation+**.
   Then press **Turn on Conversation+**, or **New Conversation+ thread**.
3. **Ask for what you want.** For example, "a fox asleep in the snow, then make
   it wake up". The model picks your macros and runs them in order.
   - To pick the macro yourself, type `@` and choose one:
     `@krea.portrait a fox asleep in the snow`.
   - For an edit, or a video from a picture, attach the picture with the
     paperclip, or name one the conversation already has (`@image.3`).
4. **Watch the cards.** Each macro the reply runs is a card under it, with
   Forge's progress and live preview, then the picture or the video. **Cancel**
   stops a run and **Again** runs it once more.
5. **Two switches over the conversation.**
   - **Ask first:** a macro the model picks waits for **Run**, and you can
     change its prompt first.
   - **Pin:** one macro, used for every message in the thread.

**Macros…** lists every macro. Edit one there (its name, what it is for, its
prompt, size, LoRAs and guide) or delete it.

## 1. Where it is

**One workspace in LLM Studio.** Conversation+ is the mode `plus` in
`mc_llm_studio.MODES`, between Conversation and MiniMax H3. Its Gradio part is
a single element, `#mc-plus-room` (`mc_plus_panel.build`).
`forge_assistant_plus.js` draws a conversation into a shadow root of that
room, the same way the WanGP studio draws one (docs/22 §3.68). It is the
conversation the Forge Assistant's panel is on, through the same store, so a
thread chosen in one is the thread in the other. Gradio redraws nothing of it.
`llm_studio.js` fits the room to the window as it fits Conversation (`FITTED`),
and the panel stands down over it as it does over Conversation
(`applySuppression`).

**A thread is Conversation+ by its switch.** The switch belongs to the thread
and is kept in `plus-threads.json` beside the threads (`mc_plus.state`,
`set_state`). Each thread also keeps **Ask first** and a **pin** there. A branch
carries all three with it (`carry`), and a deleted thread forgets them
(`forget`).

- A plain thread opened in Conversation+ says so in a banner, with **Turn on
  Conversation+** and **New Conversation+ thread**.
- In the thread list, a Conversation+ thread's name starts with **＋**.

The switch belongs to the thread, not to the view. A Conversation+ thread's
message sent from Conversation or from the panel is a Conversation+ message
too, and its calls run. Only Conversation+ draws their cards, though. The other
views show the reply as the model wrote it.

## 2. Macros

**Snapshot as macro** is in the Forge Assistant's ⋯ menu on Txt2Img, Img2Img and
WanGP. **Macros… → New from** takes a snapshot the same way. Either one opens a
form on the pop-over (`mcSheet`, docs/22 §3.58).

| Taken of | Families | Kinds it can be |
|---|---|---|
| Txt2Img | Krea 2, MOSS-Image | a **new image**; an **image edit** when ImageStitch is on |
| Img2Img | Krea 2, MOSS-Image | an **image edit** |
| WanGP | MiniMax H3 (FL2VA, Ref2VA), LTX 2.3 Distilled, LTX 2.5 Distilled | a **new video**, or **first frame to video** (offered first when the model takes a first frame) |

These are the four kinds of request the model is told about
(`mc_plus_macros.KINDS`). A snapshot of any other checkpoint or WanGP model is
refused in a sentence that names the families a macro can be made of.

**What a macro keeps.**
- Forge: every value Generate is bound to on that tab (§7), with the
  checkpoint and the VAE/TE modules the snapshot was taken with. So a macro
  runs on its own model, whatever is loaded.
- WanGP: the settings WanGP records for the page's model (§8).
- Never kept: a picture held in a control. A macro's pictures come from the
  conversation.

All of this is `settings` in the record. It is never shown and never logged.

**What can be changed** (the form, and Macros… → Edit):

- the **name**: lower-case letters, digits, dots, dashes and underscores, up to
  48 characters. A name may not start with `image`, `video`, `output` or `step`,
  because those words name the conversation's pictures.
- **About**: a few words the model reads.
- **Makes**: the kind, where there is a choice.
- **Prompt**: written by the model, by the guide; or **Always this prompt**,
  fixed.
- **Size**: unset (the snapshot's own size), a size, or for an edit or a first
  frame **the picture's shape at this area**.
- the **LoRAs**: Forge's `<lora:…>` tags, or WanGP's activated LoRAs, with
  weights.
- **How to prompt it**: the guide (§3).

A new macro's guide starts as its family's (`DEFAULT_GUIDES`), plus a line for
its kind. The guide follows the kind until it is changed by hand.

Macros live in `plus-macros.json` beside the threads, up to 100 of them.

A snapshot waits on the server for 30 minutes to be saved, and at most eight
wait at once (`mc_plus_api.PREVIEW_TTL`, `MAX_PREVIEWS`). A refused save keeps
it, so the form can be corrected and saved again.

## 3. What the model is told

**The system prompt carries the list, never a guide.** A Conversation+
thread's system prompt ends with `mc_plus.plus_note`. It holds:

- how a call is written;
- how pictures are named;
- the four kinds of request, with the macros for each (name, about, fixed or
  not);
- what to do when nothing fits: say so in a sentence and suggest Snapshot as
  macro; never invent a macro; when a macro needs a picture and none was given
  or named, ask for one.

It goes after the thread's summary and before its injected words and its
emotion (`_window_extra`). It is built from the list alone, so editing a guide
or a size changes nothing in it. Every prompt the thread builds ends the same
way, and llama-server keeps the conversation cached from one message to the
next. Compaction's frame carries it too.

**A guide travels only with its use.** When your message names a macro, or the
thread pins one, that macro's guide goes after your message's text for that
request alone (`with_guides`). When the model picks a macro itself, it gets the
guide in the refine pass (§5). No guide is saved in the thread.

**Pictures are numbered.** Every picture that enters the thread gets a number
in arrival order: yours and those the macros make, `@image.N`. Videos are
numbered apart, `@video.N`. Each of your messages that carries a picture is sent
with `[@image.N]` before its text (`labelled`, on a copy of the message: the
thread itself is unchanged). `@output.last` is the newest picture a macro made.
`@step.K` is the picture of the K-th call in the same reply.

A Conversation+ thread keeps each picture you send whole
(`plus-originals`, by its digest), so a macro is given the picture itself and
not the conversation's smaller copy.

## 4. The five ways, all at once

- **A. Name it.** `@krea.portrait a woman by a window`. The macro's guide goes
  with your message, so the model writes the prompt its model wants, once, and
  the call runs at once.
- **B. Ask first.** With the switch on, a macro the model chose itself waits on
  its card for **Run**. A fixed prompt waits too. The prompt can be changed
  first; changed, it runs as you typed it. **Not now** leaves it unrun, and the
  model reads that it was not run.
- **C. Plain words.** The model picks from your macros, up to four calls a reply,
  and chains them ("make a picture, then animate it"). The refine pass writes
  each final prompt with its guide.
- **D. A fixed prompt, named.** A message that names only fixed-prompt macros is
  answered without the model: the reply is the calls, and the picture you sent
  with it is given to any of them that needs one.
- **E. Pin.** The pinned macro is named in every message that names none, and
  its guide goes with each one.

The @ list in the composer lists your macros. A name that starts with what you
typed comes before one that only contains it. After the macros come the
conversation's pictures and videos, newest first, with `@output.last`. ↑, ↓,
Enter or Tab and Escape work the list, and Enter chooses without sending.

## 5. The calls and the jobs

**The protocol is text.** A call is written
`<macro name="NAME" picture="@image.3">the prompt</macro>`. A fixed prompt is
written `<macro name="NAME"/>`. `first=` and `last=` give a video its frames.
The call stays in the reply as the model wrote it, so the model reads its own
earlier calls back and keeps to the form.

When a job ends, its reply is written once more: the call's prompt as it ran,
and a line after the call that the model reads from then on. The line is one of:

- `[@image.7 made by @krea.portrait]`
- `[@video.2 made by @ltx.move]`
- `[@krea.portrait did not run: …]`
- `[@krea.portrait was cancelled]`
- `[@krea.portrait was not run]`
- `[@ltx.move was not started: …]`

Each job's result is written once, and only while no reply is being written into
the thread. It is retried every two seconds, and given up after an hour.

Neither the calls nor the lines are read aloud (`QuietCalls`). The page shows
each call as `` `@name` `` and leaves the lines to the cards.

**A job a call.** Each call in a saved reply becomes a job (`mc_plus_jobs.create`).
The job's id is kept with the reply in the conversation's `extra` (`plus_jobs`,
keyed by the digest of the reply's text). Its record is kept in
`plus-jobs.json`, up to 2,000 of them. The states:

| State | What it means |
|---|---|
| `proposed` | Ask first: waiting for Run |
| `queued` | waiting for its lane, or for an earlier call of the same reply |
| `writing` | the refine pass |
| `running` | in Forge, or in WanGP's queue |
| `done`, `failed`, `cancelled`, `dismissed`, `not_started` | over (`not_started`: it needed another call's picture, and that picture was never made) |

**Two lanes.** Forge's jobs run one at a time, and so do WanGP's, so a picture
never waits behind a four-minute video. The calls of one reply run in the order
they were written: "make a picture, then animate it" animates the picture that
was made.

A call that needs a picture and names none is given the newest picture of
yours. A restart ends every job that was not over, in a sentence
(`Forge was restarted before it finished.`).

**The refine pass.** For a macro the model chose, the model is asked once more,
with the thread as it stands and one question: the macro's guide, its first
draft, and "Write the final prompt for @name, following that guide". This is
`mc_llm_conversation_ops.plus_request`, built like the thread's next prompt, so
llama-server reads only the question. It is sent as a prefilled request, so its
slot is never saved over the conversation's. It may take five minutes. If it
fails or times out, the draft runs as it was written, and the card says why
(`note`).

**Again** runs a job once more, with the prompt it ran. It makes a new card in
the same reply, after the others.

**Cancel** works at every stage:
- a queued job is never run;
- a job being refined stops its question;
- a running Forge job is interrupted with Forge's own Interrupt;
- a WanGP job is taken out of WanGP's queue if WanGP has not begun it. If WanGP
  has begun it, it runs on, because WanGP's queue is yours too.

**What a job made.** A picture is kept whole in `plus-outputs`, with its
infotext, and is numbered in its thread. Forge also saves it where your
settings have Generate save. A video stays where WanGP put it. Its card reads the file back through
Mini Paint NEO, which answers only with files in WanGP's outputs folder.

## 6. The page

- **Each reply's cards**: the macro, its family and kind, its state, its prompt,
  what it made, and the one or two presses that apply now (Run and Not now,
  Cancel, or Again).
- **A running Forge job** shows Forge's own progress and live preview. They come
  from `/internal/progress`, the route Generate's progress bar asks, with the
  job's own task id.
- **The page asks after a thread's jobs** every two seconds, but only while one
  is active or the thread is busy, and only while Conversation+ is on screen. It
  reads the reply again when a job ends. A job the reply names that the server
  has not made yet reads *Starting…* for three asks. Nothing is held open.
- **The paperclip** hands the file to the panel's own attachment.
- **A picture of yours** shows its number on your message (`@image.2`).
- **Copy** copies the reply's words without the markup.
- **Macros…** opens the manager on the pop-over: every macro with Edit and
  Delete, and **New from** Txt2Img, Img2Img or WanGP. A source that cannot be
  snapshotted now is greyed, with the reason in its title. Closing an edited
  form without saving asks first.

## 7. Forge's half

**The snapshot is what Generate would be handed.** Forge binds Generate to one
Gradio dependency whose inputs are every control of the tab, in Forge's own
order. That covers the prompt, the size, the sampler and every script's
controls, ImageStitch's among them.

When LLM Studio is built (after Txt2Img and Img2Img), `mc_plus_forge.wire`
finds that dependency through the Generate button it saw being made
(`on_after_component`). It binds a hidden button of LLM Studio's to the same
inputs, with a token box in front. The button has `outputs=[]`: no other tab's
component is in any outputs list (Mini Paint NEO's trap: a silent, total
failure).

Snapshot as macro writes a token and presses the button. The server waits up to
12 seconds for the values under that token. They are handed over once and kept
for at most ten minutes, eight at most (`captured`). Nothing of the tab is
moved or pressed.

The button is out of Gradio's queue and hands over every press
(`trigger_mode="multiple"`). Gradio 4.40's default drops a press made while the
last is still on its way, and that snapshot would wait for a token that never
comes. The button and the box are drawn with LLM Studio's tab, so a page
without that tab has no capture. The snapshot then says so on its sheet and
asks the server nothing.

**Each value is kept beside what it was the value of**: its control's element
id, a script's title and its place among that script's controls, or its place
among Forge's own. So a macro still runs after Forge or an extension has added
or removed a control.

`rebuild` lays the values out for the inputs Generate has now:
- by element id, where one id names a single control on both sides;
- otherwise by script and place, unless the element id there has changed;
- a control the snapshot did not know takes its default.

**The run is Forge's own.**
- It calls `modules.txt2img.txt2img` or `modules.img2img.img2img` on Forge's
  main thread, under its queue lock.
- It uses a task id of the form the browser gives Generate, so Forge's pending
  list and progress route know the job.
- The checkpoint and modules are passed through Forge's own override settings
  (`Model:` and `VAE/TE:`).
- The prompt, the size and the LoRAs (`<lora:name:weight>` tags, one a line at
  the prompt's end) are put in, with the picture: ImageStitch's reference for a
  Txt2Img edit, or the input for an Img2Img one. It makes one picture a run,
  with a new seed each time.
- Everything this extension does for a Generate (the chain's scripts, the
  memory residency, whose turn it is on the card) happens for a macro too,
  because it is a generation.
- A job stopped before its run begins still starts and finishes its task, so
  Forge's pending list is left empty.

## 8. WanGP's half, in Mini Paint NEO

`mc_wangp.macros_module()` reads `minipaint_neo.wangp.macros` by name, as it
reads the presence report. It uses the module only if `VERSION` is 1 and all
five functions are there:

- `snapshot()`: the model the WanGP page is on, and the settings WanGP records
  for it now. The model must pass the Clipboard's readiness: WanGP running, the
  bridge answering, one of the four targets, defined and downloaded. Before it
  asks, the page has WanGP save its form (`saveForSend`).
- `submit(macro, prompt, images, size, loras)`: one server job at the macro's
  frozen settings. WanGP's own check of the job is asked before the job is
  stored. `images` takes `start` and `end`.
- `status(job_id)`: a closed `phase`, and WanGP's stage for the card.
- `output_files(job_id)`: the job's files, in WanGP's outputs folder only.
- `cancel(job_id)`: the queue's own cancel.

A job is followed every two seconds for up to four hours. A size is laid on
WanGP's grid of 32 (Forge's is 16).

Mini Paint NEO's `docs/wangp/CONTRACTS.md` (*Conversation+'s macros*) is the
other half, and its `tests/test_wangp_macros.py` holds it.

## 9. The routes

All routes are under `/model-chain/conversation/v2/plus`, behind the
conversation's own gate (the page's origin and its key). Each one is a single
request and answer, and its blocking work runs off the event loop
(`mc_plus_api`):

`GET|POST /macros`, `POST|DELETE /macros/{id}`, `POST /snapshot`,
`GET|POST /thread`, `GET /threads`, `GET /jobs`, `POST /jobs/{id}/{action}`
(`run`, `dismiss`, `cancel`, `again`), and `GET /output/{id}/{n}`.

## 10. The log

Every line names macros, states and counts. For example:

- `Conversation+ reply called @krea.portrait (queued)`
- `Conversation+ snapshot of txt2img (krea2, ImageStitch)`
- `N Conversation+ jobs cut short by a restart`

No line holds a prompt, a guide, a value or a path. Every refusal the page
shows goes through `mcShown` or the sheet into `model_chain.log` (the standing
convention).

## 11. Checks

`tests/test_plus.py`, `test_plus_macros.py`, `test_plus_jobs.py`,
`test_plus_forge.py`, `test_plus_api.py`, `test_plus_conversation.py`,
`test_plus_mini_paint.py`, `test_plus_panel_js.py` (node), `test_plus_page.py`
(Chromium) and `test_plus_capture_live.py` (opt-in, real Gradio 4.40).

- `test_plus_conversation.py` runs the real conversation service end to end.
- `test_plus_forge.py`'s fakes carry Forge Neo's real `txt2img_create_processing`
  and `img2img_function` signatures.
- `test_plus_page.py` runs the real page scripts (the renderer, the shell, the
  studio, the pop-over and Conversation+'s own) against a stand-in of the store
  and of the routes.
- `test_plus_panel_js.py` runs the Forge Assistant's real shell and store in node
  for what Conversation+ changed in them (docs/22 §3.72).
- `test_plus_capture_live.py` runs `tests/live/plus_capture_live.py` on a real
  Gradio 4.40 page, on the stock bundle and on Forge's patched one. It skips
  without `MC_GRADIO_PYTHON`, as the other live checks do.

The live check builds the page as Forge Neo builds it. Txt2Img is a Blocks of
its own, and every component is announced to `on_after_component` as Forge's
patched `Component.__init__` announces it. Generate is bound with a script of
its own, as Forge's `submit` is. Img2Img's Generate is bound to nothing. LLM
Studio's Blocks is built after both, and each Blocks is rendered in a tab. In
Chromium the check then:
- types a prompt with a LoRA tag, moves a slider, ticks a box and puts a picture
  in, and calls `snapshot('txt2img')`;
- finds the values in this process under the token the page wrote, the picture
  left out and every value beside its control's id;
- presses twice, the second while the first is still being answered, and finds
  both handed over;
- presses Generate and finds it runs with its own script and the page's values;
- finds Img2Img's snapshot refused on its sheet without asking the server.

All 20 of its checks hold on both bundles.

Every mutation of these failed a test, with one shown equivalent (`positions`'
`break` against `continue` in `mc_plus_forge`):
- `mc_plus.py`, `mc_plus_macros.py`, `mc_plus_jobs.py`, `mc_plus_forge.py` and
  `mc_plus_api.py`;
- the conversation's wiring in `mc_llm_conversation_ops.py` and
  `mc_llm_conversation_service.py`;
- `mc_wangp.macros_module()`;
- the page script: 46 of 46, three of them once their tests were sharpened;
- the Forge Assistant's shell and store: 7 of 7.

Mini Paint NEO's half failed its suite at every one of 28 mutations, nine of them
once their checks were added.

The live check failed at seven of eight mutations of the capture. The one left
is the page pressing the button at once, without its 30 ms wait, and it is
equivalent on both bundles: Gradio 4.40 reads a press's values after an
`await`, when the token is already in the box. The wait is kept for a Gradio
build that binds a value later.

## 12. Not run here, and what to look at first

Nothing here has run on the user's machine, with a real checkpoint, or against a
real WanGP.

- **The capture binding** has been checked on a real Gradio 4.40 page built in
  Forge's shape, on both bundles, but never in Forge itself. Forge's Txt2Img has
  about a hundred inputs, and every extension's scripts add their own. If
  Snapshot as macro says *Forge did not hand over the tab's settings*, look first
  at whether the hidden capture button is in the page
  (`#mc-plus-capture-txt2img`), then at the log line saying Generate was not
  found when LLM Studio was built.
- **The WanGP snapshot and submit** have been checked against stand-ins of
  WanGP's queue. If a video macro is refused, Mini Paint's journal says why, in
  WanGP's own words.

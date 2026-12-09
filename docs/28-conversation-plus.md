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
   Your first message there turns Conversation+ on for the thread. In any other
   view, naming one of your macros does the same, and the ⋯ menu's
   **Conversation+** turns it on or off.
3. **Ask for what you want.** For example, "a fox asleep in the snow, then make
   it wake up". The model picks your macros and runs them in order.
   - To pick the macro yourself, type `@` and choose one:
     `@krea.portrait a fox asleep in the snow`.
   - For an edit, or a video from a picture, attach the picture with the
     paperclip, or name one the conversation already has (`@image.3`).
4. **Watch the cards.** Each macro the reply runs is a card under it, with
   Forge's progress and live preview, then the picture or the video. **Cancel**
   stops a run and **Again** runs it once more. The cards are in the Forge
   Assistant's panel and the WanGP studio too. A reply that made nothing,
   though you asked for something, says why where its cards would be.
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

The switch turns itself on (`mc_plus.adopt`, §13):

- by a message that names one of your macros, sent from anywhere;
- by a message sent from Conversation+'s own room, unless the switch was last
  turned off by hand (`kept_off`).

Where it is set:

- A plain thread opened in Conversation+ says so in a banner, with **Turn on
  Conversation+** and **New Conversation+ thread**.
- The Forge Assistant's ⋯ menu has **Conversation+** in its Chat group: on or
  off for the thread the panel is on (`threadItem`).
- In the thread list, a Conversation+ thread's name starts with **＋**.

The switch belongs to the thread, not to the view. A Conversation+ thread's
message sent from Conversation, the panel or the WanGP studio is a Conversation+
message too, and its calls run. Conversation+, the panel and the WanGP studio
draw their cards. Conversation (LLM Studio's own Chatbot) shows the reply as the
model wrote it.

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
  each final prompt with its guide. A reply that calls none is followed by the
  check: the model is asked whether your message wanted something made, and the
  macro it names then runs (§5).
- **D. A fixed prompt, named.** A message that names only fixed-prompt macros is
  answered without the model: the reply is the calls, and the picture you sent
  with it is given to any of them that needs one.
- **E. Pin.** The pinned macro is named in every message that names none, and
  its guide goes with each one. A reply that does not call it calls it with your
  words, as A does.

The @ list in the composer lists your macros. A name that starts with what you
typed comes before one that only contains it. After the macros come the
conversation's pictures and videos, newest first, with `@output.last`. ↑, ↓,
Enter or Tab and Escape work the list, and Enter chooses without sending.

## 5. The calls and the jobs

**The protocol is text.** A call is written
`<macro name="NAME" picture="@image.3">the prompt</macro>`. A fixed prompt is
written `<macro name="NAME"/>`. `first=` and `last=` give a video its frames.
The call stays in the reply, so the model reads its own earlier calls back and
keeps to the form.

A call is read the ways models write one (`mc_plus.calls`, `settle`), and saved
in the form above, so the model reads back the form it was asked for:
- a name in other quotes, or none: `name='x'`, `name=x`, `name=“x”`;
- the prompt in an attribute: `<macro name="x" prompt="…"/>`;
- a call left open: it ends at its paragraph's end or at the next call;
- a name cut short to its first parts, when only one macro starts so (`resolve`);
- a tool call, Hermes's JSON or Qwen's XML, that names a macro.

A tool call that names no macro is left as written. A reply that does not call
a macro your message named, or that the thread pins, calls it with your words as
its draft, refined by its guide (§13). A reply that calls nothing where the choice
was the model's is followed by the check (below, and §14).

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

**The check.** A reply to a message of yours that calls nothing, where the
message named no macro and the thread pins none, is followed by one question
(`mc_llm_conversation_ops._plus_check`, `mc_plus.check_question`): *Your reply
called no macro, so nothing was made. Read again the message you just answered.
Does it ask for a picture or a video to be made now?* It goes after the reply, on
the wire the reply was written from, so llama-server reads only the question. It
is sent as a prefilled request, so its slot is never saved over the
conversation's, and it is never part of the thread. Its answer is held to a JSON
schema (`check_schema`), sent as llama-server's own `response_format`:

- `{"make": false}`: nothing was asked;
- `{"make": true, "macro": NAME, "prompt": …}`, NAME one of your macros' names,
  with `"picture": "@image.N"` for a macro that takes a picture;
- `{"make": true, "fits": false}`: something was asked that no macro makes.

A macro named is called at the end of the reply, as a reply's own call is
written, with what to make as its draft (your words when the answer gives none).
It is the model's choice: its prompt is written again with its guide, and under
Ask first it waits for Run. Its card says *The reply called no macro, so the
model was asked again and chose it.* While the question is asked, the status
line says *Checking whether to make something…*. Stop ends it, and it gives up
after 90 seconds. A server that refuses the schema is asked once more without
it, and an answer is read wherever its object is in what came back, or as a call
written as a reply writes one (`read_check`).

**Why a reply made nothing.** When something was asked of a reply and nothing
could be made, the reply keeps one sentence where its cards would be
(`plus_note`, kept by the digest of the reply's text in the conversation's
`extra`, as its jobs are; `keep_note`):
- none of your macros makes what was asked, and where Snapshot as macro is;
- a macro your message named, or that the thread pins, needs a picture and your
  message carries none;
- the check took too long, the model failed, or its answer could not be read.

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

The cards are `Cards`, one for each view that draws the conversation: the room,
the Forge Assistant's panel and the WanGP studio. The view says where a bubble's
cards go (`holder`). The room and the studio draw them in the shadow root they
draw everything in. The panel draws them in a shadow root of each bubble's own,
so neither the page's rules nor the panel's reach them. Each view knows the
thread's jobs from the snapshots it is drawn from, and asks after them only
while it is on screen.

- **Each reply's cards**: the macro, its family and kind, its state, its prompt,
  what it made, and the one or two presses that apply now (Run and Not now,
  Cancel, or Again). Ctrl+Enter in a prompt waiting for Run is Run, and never
  Forge's Generate behind the conversation.
- **A card is made again only when its job changed**, so a picture already shown
  stays as it is when the thread moves on. What a macro is (its family and kind)
  comes with the macros' list and is written into the card in place.
- **A running Forge job** shows Forge's own progress and live preview. They come
  from `/internal/progress`, the route Generate's progress bar asks, with the
  job's own task id.
- **The page asks after a thread's jobs** every two seconds, but only while one
  is active or the thread is busy, and only while the view is on screen (the
  room in the window, the panel open on its conversation, the studio shown). It
  asks once as a view comes back. It reads the reply again when a job ends. A
  job the reply names that the server has not made yet reads *Starting…* for
  three asks. Nothing is held open.
- **Why nothing was made**: a reply that made nothing, though something was
  asked of it, says why in one line where its cards would be, after any cards
  it has (`madeNothing`). It is drawn again only when it says something else.
- **The paperclip** hands the file to the panel's own attachment.
- **A picture of yours** shows its number on your message (`@image.2`).
- **Copy** copies the reply's words without the markup. The panel's Send to
  prompt and Send to Generate, and the studio's Use, hand over the reply's words
  without its calls or its result lines.
- **A call shows by name** in a Conversation+ thread, and in any reply that ran
  a macro. Anywhere else a call is only words the model wrote, and is shown as
  written.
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
- `Conversation+ reply called no macro`
- `Conversation+: the model is asked whether your message asked for something to
  be made`
- `Conversation+: asked again, the model chose @moss.image; its call was added to
  the reply`
- `Conversation+: asked again, the model said your message asks for nothing to be
  made`
- `Conversation+: asked again, the model said none of your macros makes what your
  message asks for`
- `Conversation+ could not ask the model whether your message asked for something
  to be made (…); nothing was made`, a warning with llama-server's words
- `Conversation+ on for a thread: its message names @moss.image`
- `Conversation+ on for a thread: its message was sent from Conversation+`
- `Conversation+: a tool call of @moss.image was written as a macro call`
- `Conversation+: the reply did not call @moss.image, which your message named; it
  was called with your words as its draft` (or `which the thread pins`)
- `Conversation+: the reply wrote a call that could not be read`
- `Conversation+ snapshot of txt2img (krea2, ImageStitch)`
- `N Conversation+ jobs cut short by a restart`

Every Conversation+ reply has one of the first two lines after `LLM run finished`.
Where the choice was the model's, `called no macro` is followed by what it said
when asked again (§14).

No line holds a prompt, a guide, a value or a path. Every refusal the page
shows goes through `mcShown` or the sheet into `model_chain.log` (the standing
convention).

## 11. Checks

`tests/test_plus.py`, `test_plus_macros.py`, `test_plus_jobs.py`,
`test_plus_forge.py`, `test_plus_api.py`, `test_plus_conversation.py`,
`test_plus_mini_paint.py`, `test_plus_panel_js.py` (node), `test_plus_page.py`
and `test_plus_cards_page.py` (Chromium), and `test_plus_capture_live.py`
(opt-in, real Gradio 4.40).

- `test_plus_conversation.py` runs the real conversation service end to end.
- `test_plus_forge.py`'s fakes carry Forge Neo's real `txt2img_create_processing`
  and `img2img_function` signatures.
- `test_plus_page.py` runs the real page scripts (the renderer, the shell, the
  studio, the pop-over and Conversation+'s own) against a stand-in of the store
  and of the routes.
- `test_plus_cards_page.py` runs the cards where the room is not: in the Forge
  Assistant's panel, on the Forge-shaped page `tests/test_assistant_layout.py`
  builds with every `forge_assistant*.js` script and the stylesheet, and in the
  WanGP studio, on `tests/test_assistant_studio_layout.py`'s frame. Each view's
  store answers its requests in the test (§13).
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

The round of §13 was checked the same way:
- **The server's half**, 48 mutations: `mc_plus`'s `adopt`, `resolve`, `calls`,
  `settle` and note, the conversation's `_plus_adopt` and `_plus_calls`, the
  service's `plus` word and `kept_off`, and the jobs' `added`. 47 failed a test,
  one of them once its test was added. The 48th took out a guard that a
  continuation does not turn its thread on. A continuation's history ends on
  the reply it carries on, so it never does anyway, and the guard was removed.
- **The page's half**, 34 mutations: the cards' controller, the words and the
  room in `forge_assistant_plus.js`, and what the panel and the studio give it.
  Every one failed a test, two of them only once a test hid the cards while the
  server was still answering: the panel put away, and the page hidden with the
  panel open
  (`test_an_answer_on_its_way_when_the_cards_leave_the_screen_is_the_last_asked`).
  The panel's own check of whether it is open is caught by the hidden page alone.
  A put-away panel is laid out nowhere, so the layout already says no.

The round of §14 was checked the same way, with 55 mutations:
- `mc_plus`'s `decide`, `settle`, the question, the schema, `read_check` and
  the notes;
- the conversation's `_plus_calls`, `_plus_check`, `_check_request`,
  `_ask_check` and `_commit`;
- the jobs' note and a request's own fields in `mc_llm_sessions`;
- the line on the page that says why.

53 failed a test. The other two each took out one of two guards doing the same
thing: a fixed macro's call carries no words, both in the prompt handed to the
call and in how the call is written (`written(..., fixed)`). The first guard was
removed. The mutation of the second, whichever way it is written, now fails a
test.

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
- **The check** (§5) has been run against a stand-in of the model, never against
  llama-server b13007. Its schema is sent as llama-server's own
  `response_format`, which the server makes a grammar of. If the check fails,
  the log's warning carries llama-server's words; a schema refused is asked once
  more without it, and the log says *the check was refused with its schema*.

## 13. A macro that made nothing (2026-12-09)

> "I just created a macro and tried to create an image with moss, the model but it
> did not generate an image or return one inline"

> "Where would this failure have been seen in logs? I tried restarting forge neo
> completely and it still fails."

**What the log said.** In `model_chain.log`, the macro was saved
(`Conversation+ macro @moss.image saved (MOSS-Image, new image)`) and the thread
was a Conversation+ thread. Four replies were written in it
(`LLM run finished — a conversation reply`), and none of them was followed by
`Conversation+ reply called @…`. No job was made, so nothing ran in Forge and no
card had anything to show. Nothing in the log said why. `llama-server.log` holds
no reply's words, and WanGP's and the send log had nothing to do with it.

**Why.** The model never wrote a call this extension could read, and three
things let that pass in silence:

- **The note was easy to misread.** "Call it with a plain description" read as
  "describe the picture in words". A model that did that, or that wrote the call
  as a tool call, in other quotes or left it open, made nothing.
- **A named macro ran only if the model called it.** Naming `@moss.image` gave
  the model its guide, and nothing else made the call.
- **The panel and the studio drew no cards.** They drew a call as markup. The
  cards, and a picture made, showed only in Conversation+'s own room.

A macro named in a thread whose switch was off also made nothing: that message
was answered as an ordinary one.

**What was built.**

- **The note says it plainly**: nothing is made unless the reply calls a macro,
  with an example call to the first image macro that takes a prompt (§3).
- **Calls are read as models write them**, and saved in the form asked for (§5).
- **A named macro the reply did not call runs anyway**, with your words as its
  draft, refined by its guide (`settle`, the job's `added`). Its card says so: *The
  reply did not call it, so it ran from your message: your words were its draft.*
  A macro that needs a picture gets one only when your message carries one.
  Otherwise nothing runs, and the log says why.
- **Naming a macro turns its thread on**, and so does a message sent from the
  room, unless the switch was turned off by hand (§1).
- **The cards are in the panel and the WanGP studio too** (§6), and the panel's ⋯
  menu has the thread's Conversation+ switch.
- **The log says what happened to every Conversation+ reply** (§10): the calls it
  made, a call written for it, or that it called nothing.

**If it happens again**, look in `model_chain.log` after `LLM run finished`:

- `Conversation+ reply called no macro`: the model wrote no call. Name the macro
  in your message, and it runs with your words. Since §14, the lines after it say
  what the model answered when asked again.
- `Conversation+: the reply wrote a call that could not be read`: send the
  reply's words, and they say what form to read next.
- `Conversation+ reply called @x (queued)` with no picture: look at the card, and
  at Forge's console for the run.

## 14. A reply that called nothing, again (2026-12-09)

> "I just tried again, and no image appeared. The LLM things its doing the task,
> but i see no image in line, no failures."

**What the log said.** §13's code was running: both replies were followed by
its line, `Conversation+ reply called no macro`. No line said the message named
a macro the reply did not call, which §13 would have called with your words. So
the message named no macro with `@`, and the model, asked in plain words, said
it was making the picture and wrote no call.

**Why.** Under C the call was the model's alone to write. A model that says it is
doing something and writes no call is common when the call is a form described
in a system prompt, not one it was trained on, and §13's plainer note did not
change that. A reply that called nothing showed nothing: the log line was the
only sign.

**What was built.**

- **The check** (§5): a reply that calls nothing, where the choice was the
  model's, is followed by one question, answered in a JSON schema. The macro it
  names is called at the end of the reply, as the model's choice.
- **A pinned macro the reply does not call runs with your words** (E; `settle`'s
  `pinned`), as a named one does.
- **A reply that made nothing says why** where its cards would be (§5, §6).

**If it happens again**, look in `model_chain.log` after
`Conversation+ reply called no macro`:

- `asked again, the model said your message asks for nothing to be made`: the
  model did not take the message as a request. Name the macro (`@moss.image …`),
  and it runs with your words.
- `asked again, the model said none of your macros makes what your message asks
  for`: no macro's kind fits what was asked -- a video, say, when every macro
  makes pictures. The reply says so.
- `Conversation+ could not ask the model whether …`: the warning says why, in
  llama-server's words, and the reply says so.

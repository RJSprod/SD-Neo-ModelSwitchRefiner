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
WanGP's half is Mini Paint NEO's `minipaint_neo.wangp.macros` (§8). The user's own
guide to all of it, which **Learn** shows, is `guides/conversation-plus.md` (§26).

## A very short tutorial

**Learn**, beside **New thread** in Conversation+, has all of it in plain words: a
short guide with a box to find a topic, and answers to common questions.

1. **Make a macro.** Load Krea 2 or MOSS-Image on **Txt2Img** and set the tab
   up the way you like it. Then open the Forge Assistant's **⋯** menu and
   choose **Snapshot as macro**. Give it a short name, like `krea.portrait`,
   look over its guide, and press **Save macro**.
   - Txt2Img with ImageStitch on makes a **reference to image** macro: the
     picture you give it goes in as ImageStitch's. Set the model's reference
     setting on the Settings page first (MOSS-Image's Reference Method, Krea 2's
     Enable Reference); the snapshot says so when it would not read the picture.
   - Img2Img makes an **edit** macro.
   - WanGP on MiniMax H3, LTX 2.3 or LTX 2.5 makes a **video** macro.
   - A Krea 2 or MOSS-Image macro's **Positive Literal** and **Negative Literal**
     go in front of and after whatever prompt the model writes, exactly as
     written: a LoRA's trigger words, a `__wildcard__`. A `__wildcard__` in the
     tab's prompt starts in the Negative Literal.
2. **Open Conversation+.** In LLM Studio, press **☰** and choose **Conversation+**.
   Its threads are its own, kept apart from Conversation's: **New thread** starts
   one, and **Threads…** lists them to find, open, star, rename or delete. In any
   other view, naming one of your macros makes that thread a Conversation+ thread,
   and the ⋯ menu's **Conversation+** turns it on or off.
3. **Ask for what you want.** For example, "a fox asleep in the snow, then make
   it wake up". The model picks your macros and runs them in order.
   - To pick the macro yourself, type `@` and choose one:
     `@krea.portrait a fox asleep in the snow`.
   - For an edit, or a video from a picture, attach the picture with the
     paperclip, or name one the conversation already has (`@image.3`).
   - Name one of your wildcards: `@wildcard.kangles` gives the model a line of
     it, and `.before` or `.after` puts one round the prompt (§34).
4. **Watch the cards.** Each macro the reply runs is a card under it, with
   Forge's progress, then the picture or the video (no live preview: §96). **Cancel**
   stops a run and **Again** runs it once more on the same card: swipe it left
   and right, or press **‹ ›**, to see every run. **⬇** and **💾** on a picture
   save it as the gallery's two buttons do. No names are written under them:
   point at one to see its number. Double tap a picture or a video to
   see it full screen, and double tap again to leave. The cards are in the Forge
   Assistant's panel and the WanGP studio too. A reply that made nothing,
   though you asked for something, says why where its cards would be.
5. **Switches over the conversation.**
   - **Ask first:** a macro the model picks waits for **Run**, and you can
     change its prompt first.
   - **Pin:** one macro, used for every message in the thread.
   - **BBox:** Krea 2 and MOSS-Image macros are called with a layout, a box for
     each person, thing or text in the picture (§33).
6. **Tap a message** for Continue, Branch, New thread, Copy, Delete and Delete
   from here.

**Macros…** lists every macro. Edit one there (its name, what it is for, its
prompt, its literals, size, LoRAs and guide) or delete it.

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

- A thread started in Conversation+'s room is one of its threads from the start
  (§19): the room lists its own threads alone and never stays on another.
- The Forge Assistant's ⋯ menu has **Conversation+** in its Chat group: on or
  off for the thread the panel is on (`threadItem`).

Since 2026-12-10 Conversation+'s threads are **a bank of their own** (§19): LLM
Studio's lists, the panel's and the WanGP studio's leave them out, and a thread
whose switch comes on moves to the room's list with it.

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
| WanGP | MiniMax H3 (FL2VA, Ref2VA), LTX 2.3 Distilled, LTX 2.5 Distilled | a **new video**, or **first frame to video** (offered first when the model takes a first frame); on Ref2VA a **reference to video** first of all (§106) |

These are the four kinds of request the model is told about
(`mc_plus_macros.KINDS`). A snapshot of any other checkpoint or WanGP model is
refused in a sentence that names the families a macro can be made of.

**What a macro keeps.** At least what PNG Info would show of a picture it makes
(asked for on 2026-12-09: "these macro need to have at minimum what infotext would
have ... Like pnginfo for forge neo and the same content that a video would have
embedded in it that lets wan2gp extract its settigns"):
- Forge: every value Generate is bound to on that tab (§7), with the
  checkpoint and the VAE/TE modules the snapshot was taken with, and every
  setting the Settings page writes into infotext (Clip skip, RNG, MOSS-Image's
  Skip Layer Guidance and the rest) as it was then. So a macro runs on its own
  model, at its own settings, whatever is loaded and whatever the Settings page
  says later.
- WanGP: the settings WanGP records for the page's model (§8): the dict WanGP
  writes into a video, and reads back with Load Settings.
- Never kept: a picture held in a control. A macro's pictures come from the
  conversation.

All of this is `settings` in the record. It is never shown and never logged.
What it holds is shown as the macro's `sheet`: one row a setting, named as PNG
Info names it -- Forge's paste fields: `Steps`, `CFG scale`, `Sampler`, `Clip
skip` -- or as WanGP's settings name it (`num_inference_steps`), with its value
and, for a control, its range or its choices.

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
- **Positive Literal** and **Negative Literal**, a Forge macro's alone: put in
  front of its prompt and after it, exactly as written, whatever the model
  writes. A snapshot starts them from Txt2Img's Literal boxes and the prompt's
  `__wildcards__` (§20).
- **How to prompt it**: the guide (§3).
- **Settings**: the sheet, each setting with a tick for *the model may change
  it*, only when you ask in a message ("use 40 steps"; `editable`, §5). Nothing
  is ticked until you tick it: a macro runs at its own settings, the model
  writing its prompt and giving it a picture (§16). The macro's model and its
  VAE/TE are its own and can never be ticked. The Settings page's settings still
  at their defaults are folded away.
- **Retake snapshot** (the editor alone): the tab's settings taken again, as the
  tab is set now, and saved at once. Everything else of the macro is kept, and so
  are its ticks the new sheet still has. A snapshot of another tab, of a
  checkpoint of another family, or with ImageStitch set otherwise than the
  macro's kind needs, is refused in a sentence.

A new macro's guide starts as its family's (`DEFAULT_GUIDES`), plus a line for
its kind. The guide follows the kind until it is changed by hand.

Macros live in `plus-macros.json` beside the threads, up to 100 of them.

A snapshot waits on the server for 30 minutes to be saved, and at most eight
wait at once (`mc_plus_api.PREVIEW_TTL`, `MAX_PREVIEWS`). A refused save keeps
it, so the form can be corrected and saved again.

## 3. What the model is told

**The system prompt carries the list, never a guide.** (Since 2026-12-22 it holds a note a
macro, with each macro's settings and sizes and BBox's rules taken out of it: §101.) A Conversation+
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

**The settings the model may change.** Each macro's entry in the list says what
it lets the model set (`@krea.portrait (Krea 2; you may set steps, sampler)`), and
the note says that a macro runs at the settings it was saved with and that the
model changes one only when the user asks, with an example call that sets a
setting some macro has ticked: an example of one that is not would only teach the
model to write it. While no macro has a setting ticked, the note says instead
that a macro runs at the settings it was saved with, and that a call carries its
name, its prompt and its pictures, and nothing else (§16). The list is drawn from the macros' `editable` as well (`fingerprint`), so a tick
changed reads the conversation again. A guide that goes with a message carries
those settings with their values now (`settings_lines`), so the model can answer
"use 40 steps" or "which sampler is it on?". A Forge macro's seed is said as *a
new one each run* (§7), as is a WanGP one at -1. The refine pass writes a prompt
alone, and is told none of it.

**Pictures are numbered.** Every picture that enters the thread gets a number
in arrival order: yours and those the macros make, `@image.N`. Videos are
numbered apart, `@video.N`. Each of your messages that carries a picture is sent
with `[@image.N]` before its text, and one that carries a video with `[@video.N]`
since §18 (`labelled`, on a copy of the message: the thread itself is unchanged). `@output.last` is the newest picture a macro made.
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
- **C. Plain words.** The model picks from your macros, as many calls a reply as you ask
  for (four at most until 2026-12-11, §36),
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

**A call may change a setting** the macro lets the model change, by its key:
`<macro name="NAME" steps="40" seed="1234">the prompt</macro>`. Every attribute
but `name`, `prompt`, `picture`, `first` and `last` is one, twelve at most, and
so is every other argument of a tool call. When the job is made, each is read
against the macro's sheet (`mc_plus_macros.changes`): as its kind of value,
within its range, one of its choices, a size of two numbers from 64 to 4096. A
value that is not one runs as the macro has it, and the card says so in a
sentence (three at most). A setting the macro does not let the model change is
left out of the reply as it is saved (`settle`, `_settings_kept`), so the model
never reads back a change that did not run, and is handed to the job as
`refused`: it runs as the macro has it, and the card says so in the same way. A
word that names no setting of the macro's is left out too, and passed over. A
size asked for is put on the model's grid (16 for Forge, 32 for WanGP), over the
macro's own. What a call changed is on its card (*Changed: steps 40 · sampler
DPM++ 2M*), in the line the model reads after the call, and kept by Again for as
long as the setting stays ticked: Again, and a run as it starts, keep only what
its macro lets the model change then (`mc_plus_jobs._allowed`).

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
- `[@image.8 made by @krea.portrait with steps=40]`: a call that changed a setting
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
`plus-jobs.json`, the newest 2,000 of them, an older one in a file of its own (§111). The states:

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

**Again** runs a job once more, with the prompt it ran. Since 2026-12-10 the new
run is another run of the same card, which shows the newest and turns to the
others by a swipe or **‹ ›** (§19).

**Cancel** works at every stage:
- a queued job is never run;
- a job being refined stops its question;
- a running Forge job is interrupted with Forge's own Interrupt;
- a WanGP job is taken out of WanGP's queue if WanGP has not begun it, and stopped
  if WanGP is making it: Mini Paint NEO asks WanGP to stop that one task, never
  another of WanGP's queue, which is yours too. (Until 2026-12-12 this record said
  a begun WanGP job ran on. Read against Mini Paint's code that day, its cancel
  aborts the task it started, §46.4.)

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
- **A running Forge job** shows Forge's own progress. It comes from
  `/internal/progress`, the route Generate's progress bar asks, with the job's own
  task id -- and since §96 with `live_preview: false`: no live preview is drawn.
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
(`on_after_component`: the first a Blocks makes with Generate's id). It binds a
hidden button of LLM Studio's to the same inputs, with a token box in front. The
button has `outputs=[]`: no other tab's component is in any outputs list (Mini
Paint NEO's trap: a silent, total failure).

**Which of Generate's events is Forge's.** A button's click can run several
events: Forge's own, and any an extension binds to the same button. So `choose`
takes the one whose function, unwrapped, is `modules.txt2img.txt2img`
(`modules.img2img.img2img`), as Forge's `wrap_gradio_gpu_call` keeps it; else the
one laid out as Forge's function reads its inputs (`shaped`: every parameter it
takes by place, the tab's prompt where it reads the prompt), the most inputs
first; else none, and the tab has no capture. Forge's start says in the log what
else Generate runs, and which one a snapshot reads (§10). And `covers` refuses a
snapshot that does not hold Generate's own values: one taken before this could
hold another extension's handful (§15). At the snapshot it is refused in a
sentence; at a run it is never laid out, and the job asks for the snapshot to be
taken again (`Stale`).

**What PNG Info would show** (`sheet_of`). Generate's values are named through
Forge's own paste fields -- what Send to txt2img writes into each control: a
field's key, or the infotext name a reader of Forge's reads (`Sampler`,
`Schedule type`) -- with Hires. fix's switch by its place, and the prompt, the
batch size and the styles left out. The size is one row, the model and its
VAE/TE two fixed rows. The Settings page's settings with an infotext name are
read as they are now (`options_now`: plain values, up to 120), what Generate's
own override box held over them. They are kept in the macro (`options`) and, at
a run, handed to Forge as override settings beneath what the override box held:
a pasted infotext's way, so they are put back after the run.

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
- an id made up as the page is drawn is no id (`_lasting_id`): Forge numbers its switches
  (`input-accordion-1-checkbox`), and Forge Neo 2.34 draws Sparse Attention's ahead of
  ImageStitch's, so until 2026-12-22 a macro of 2.29 with ImageStitch on turned Sparse
  Attention on and ImageStitch off;
- a control the snapshot did not know takes its default.

ImageStitch's own *Maximum Side Length*, a control until Forge Neo made it the Settings
page's `reference_max_side`, is handed to the run as that setting (`stitch_side`). And a
macro whose snapshot holds no reference setting for its model, because the Forge it was
taken on had none, runs under the Settings page's, refused in a sentence where that is off.
Checked with macros taken on a running Forge Neo 2.29 and run on 2.34 (2026-12-22): every
value back in its place on both tabs, and a picture made from each.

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
  with a new seed each time unless the call names one.
- The Settings page's settings the snapshot kept go in as override settings, and
  a call's changes where their controls are now (`laid_out`'s `where`: a
  control Forge or an extension has moved since is still found), or among the
  override settings for one of the Settings page's.
- Everything this extension does for a Generate (the chain's scripts, the
  memory residency, whose turn it is on the card) happens for a macro too,
  because it is a generation.
- A job stopped before its run begins still starts and finishes its task, so
  Forge's pending list is left empty.

## 8. WanGP's half, in Mini Paint NEO

`mc_wangp.macros_module()` reads `minipaint_neo.wangp.macros` by name, as it
reads the presence report. It uses the module only if `VERSION` is 1 and all
five functions are there:

- `snapshot(model)`: the model the WanGP page is on, and the settings WanGP
  records for it now. The model must pass the Clipboard's readiness: WanGP
  running, the bridge answering, one of the four targets, defined and downloaded.
  Before it asks, the page has WanGP save its form (`saveForSend`) and then asks
  WanGP's page which model it is on (`minipaintWanGP.capabilities()`, within four
  seconds, else the model Mini Paint's tab last heard), and sends that model
  (§17).
- `submit(macro, prompt, images, size, loras)`: one server job at the macro's
  frozen settings. WanGP's own check of the job is asked before the job is
  stored. `images` takes `start` and `end`.
- `status(job_id)`: a closed `phase`, and WanGP's stage for the card.
- `output_files(job_id)`: the job's files, in WanGP's outputs folder only.
- `cancel(job_id)`: the queue's own cancel.

A job is followed every two seconds for up to four hours. A size is laid on
WanGP's grid of 32 (Forge's is 16).

A call's changes go into WanGP's settings, by WanGP's own keys, on a copy of the
snapshot handed to `submit` (`mc_plus_jobs.changed_snapshot`); the macro's own is
never changed, and WanGP's own check of the job judges them as it judges any.
Nothing in Mini Paint NEO changed for it: `submit` has always taken the snapshot
as it is given.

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
- `Conversation+: the call of @moss.image set steps, which the macro does not let
  the model change: left out, it runs as the macro has it`
- `Conversation+: the call of @moss.image had 1 word(s) that name no setting of
  its, left out`
- `Conversation+: the settings ticked for the model by default were cleared from 1
  macro; a macro runs at its own settings until you tick one`, once, the first
  time this build reads the macros (§16); and if their file cannot be written
  again, the warning `Conversation+'s macros could not be written again in their
  new form; they are read that way until they are saved`
- `Conversation+ snapshot of txt2img (krea2, ImageStitch, 54 settings)`, and
  `Conversation+ snapshot of WanGP (LTX 2.3, 61 settings)`
- `Conversation+: txt2img's Generate runs 1 other event(s) too (…); a snapshot
  reads Forge's own, 97 values`, at Forge's start, naming each other event's
  function by its module and name
- `Conversation+ found 2 event(s) on txt2img's Generate and none is Forge's own
  (…); it cannot be snapshotted as a macro`
- `Conversation+'s capture of txt2img held 6 values, not Generate's own`, a
  warning
- `Conversation+ macro @moss.image's snapshot does not hold Generate's own
  settings; it is to be taken again`
- `Conversation+ macro @moss.image's snapshot taken again`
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

The round of §15 was checked the same way, with 117 mutations of the server's
half -- which event is Generate's, `covers`, the paste names, the sheet, the
Settings page's settings, a run's changes, the jobs, the macros' `sheet`,
`editable`, `changes` and `retake`, the calls' settings, what the model is told,
the routes and WanGP's changed snapshot -- and 22 of the page's: the settings
list, its ticks and what is folded, Retake snapshot and the card's line. Every one
failed a test. Two guards turned out to change nothing and were removed:
`prepared` skipping a fixed or an option row before writing a control (neither is
a control, so neither has a place), and `changes` refusing a fixed row (a fixed
row is never in `editable`). The live check binds another extension's event to
Generate before Forge's own, with more inputs than Generate's and the prompt
among them, so only the function tells them apart: with the first event chosen,
or Forge's function never recognised, it fails, on both bundles.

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
- **The sheet and the Settings page's settings** (§7) have been read against
  Forge Neo's own paste fields and `create_override_settings_dict`, never run in
  Forge. If a macro's Settings list misses a setting PNG Info shows, the
  setting's control is not in Forge's paste fields for the tab, or the setting
  is not a plain value; if a run differs from the picture it was snapshotted
  from, compare the two pictures' PNG Info, line by line.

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

## 15. A snapshot of another extension's event (2026-12-09)

> "Getting closer. Almost tried to generate but something failed. Did the snapshot
> not get taken right? I basically did an into text to load an image in moss, ran a
> generation, and my expectation is that the LLM is just going to send a new prompt
> with exact same settings. Essentially, these macro need to have at minimum what
> infotext would have, send that in to generate unless overwritten by user request
> (like prompt or input image). Maybe our snapshot did not do its job? Let's confirm
> and fix."

> "I should have made that clear, the macro needs that info. Like pnginfo for forge
> neo and the same content that a video would have embedded in it that lets wan2gp
> extract its settigns. Our macro should indicate what fields can be edited, if so
> the user ask the LLM to do so. Are we covered?"

**What the log said.** The reply called `@moss.image` and its job failed at once:
*Its settings could not be laid out for Generate (IndexError).* §14's check and
§13's reading had done their part; the snapshot was the fault.

**Why.** `generate_inputs` took the first event bound to Generate's click. On the
user's Forge an extension binds one of its own to the same button before Forge
binds Generate, with a handful of inputs. So the capture was bound to that
handful, the snapshot held a few values, and a run laid out Forge's hundred-odd
parameters from them and indexed past their end. No snapshot taken on that Forge
could have worked, however the tab was set.

And even with Generate's own values, a macro kept less than PNG Info shows: the
settings Forge's Settings page writes into infotext (Clip skip, RNG, MOSS-Image's
Skip Layer Guidance) are not Generate's inputs, so a run read them as the Settings
page said that day. Nothing said what a macro held, and the model could change
nothing of it but the prompt.

**What was built.**

- **Generate's own event, by its function** (`choose`, §7), and a snapshot that
  does not hold Generate's own values refused (`covers`): at the snapshot in a
  sentence, at a run with *Take it again: Macros…, Edit, Retake snapshot*.
  Forge's start names in the log every other event Generate runs.
- **What PNG Info would show** (`sheet_of`, `options_now`): Generate's values by
  their infotext names, and the Settings page's infotext settings kept and handed
  to Forge as override settings at every run. WanGP's snapshot was already the
  settings WanGP writes into a video; its sheet names them by WanGP's keys.
- **Settings the model may change** (`editable`, §2, §3, §5): ticked on the
  macro (this build also ticked some by itself, undone in §16), told to the model
  with their values, changed by a call's attributes,
  checked, put where their controls are, and said on the card and in the line the
  model reads.
- **Retake snapshot** in a macro's editor (§2), which is what a macro taken before
  this needs.

**A file instead of a snapshot.** The user offered a picture or a video made with
the right settings, to start a macro from. It is not needed for this: a snapshot
now holds what that file's infotext or metadata holds. Making a macro from a PNG
(Forge's infotext, through its paste fields) or from a WanGP video (its metadata,
through WanGP's Load Settings) would be a second way in, and was offered, not
built.

**If it happens again**, look in `model_chain.log` at Forge's start for
`Generate runs N other event(s) too`, which names them, and at the snapshot for
`Conversation+ snapshot of txt2img (moss, N settings)`: a handful of settings is a
capture of the wrong event, and `capture of txt2img held N values, not Generate's
own` says it was refused.

## 16. A setting nobody ticked (2026-12-09)

After §15 the user's MOSS-Image macro made its picture, and its card said
*Changed: steps 20* where the snapshot said 12: "it should not be changing these
values. Only the prompt or the LoRa. If I set different LoRa or an input image
for editing, but I don't know why I changed the step count. I didn't enable that
yet."

**Why.** §15's build ticked some settings on every new macro by itself: a Forge
macro's size, steps, CFG scale, distilled CFG, sampler, schedule type, seed,
denoising strength and negative prompt; a WanGP one's size, seed, steps,
guidance, frames and negative prompt. The snapshot's form drew them ticked, so a
macro saved without opening its Settings list let the model change all of them,
and the note's example call set `steps="40"`. The model wrote `steps="20"` into
a call nobody had asked to change, and it ran.

**What was built.**

- **Nothing is ticked until the user ticks it.** A new macro, the snapshot's form
  and a save that names no ticks all start with none (`create`, the snapshot's
  answer). A macro runs at its own settings: the model writes its prompt and
  gives it a picture, its LoRAs are the ones in its editor, and nothing else
  changes. The user's next wish -- steps up to the Settings page's maximum, a
  size in Forge's steps -- is for later ("I don't want to do that stuff now").
- **The ticks the first build gave are cleared, once.** The macros file is of
  schema 2 now. A file of schema 1 is read with every macro whose ticks are still
  exactly what that build ticked for its sheet (`FIRST_TICKS`) left with none,
  ticks someone chose kept, and is written again at once, so this happens once
  and a tick made later stays (`_untick`). A file that cannot be written is read
  that way all the same, and the write is tried once a run. The log says how many
  macros were cleared.
- **What the model is told** (§3): while nothing is ticked, that a call carries
  its name, its prompt and its pictures, and nothing else; when something is, an
  example call that names a ticked setting, never one it may not change.
- **A setting the model writes anyway** is left out of the reply as it is saved,
  so the model does not read it back and write it again, and its job's card says
  *@moss.image does not let the model change steps: it ran as the macro has it*
  (§5). The log names the setting.
- **Again and a run keep only what its macro lets the model change now**
  (`_allowed`): Again on a job from before is queued without what is no longer
  ticked, its card saying no change from the start, and a tick taken off while a
  job waited runs as the macro has it.

**The seed** is the one value a Forge macro does not take from its snapshot: it
makes a new seed every run, as Forge does at -1, unless seed is ticked and a call
names one (§7). A snapshot taken with a fixed seed would otherwise make the same
picture from the same prompt every time, and Again would repeat it. This was said
to the user, with the snapshot's own seed offered instead.

**Checked** with 28 mutations of the change: 27 failed a test, and the 28th took
out a lowering of a call's setting names that `calls` had already done, so it was
removed.

**If it happens again**, the card's *Changed:* line says what a run changed,
`model_chain.log` names every setting a call set that was left out, and the
macro's editor shows its ticks.

## 17. A WanGP snapshot that did not see the model (2026-12-09)

The user's WanGP page was on LTX 2.3 Distilled, a video had just been made, and
Snapshot as macro on the WanGP tab was refused: "our extension failed to detect
it for the snapshot".

**Why.** Mini Paint's `snapshot(model=None)` takes the model the page is on, as
its Clipboard hands the page's model to every readiness check, and this side
never handed one over. With none, Mini Paint's readiness gate falls back to the
last hello WanGP gave its queue's thread, and only while that hello is less than
fifteen seconds old: an idle WanGP has none. So every WanGP snapshot was refused
in the gate's words, "WanGP has not said which model it is on yet. Open the
WanGP tab and choose ...", with WanGP's page on the user's model
(`ltx2_22B_gguf`, a GGUF build of LTX 2.3 Distilled). The checks on both sides
stood in for that gate and so never met it.

**What was built.**

- **The page sends the model WanGP's page is on.** After WanGP saves its form,
  the page asks WanGP's page through Mini Paint's tab
  (`minipaintWanGP.capabilities()`, the question the Clipboard asks before every
  press) and sends its model's four strings -- `type`, `label`, `family`,
  `architecture` -- with the snapshot and with Retake snapshot (`wangpModel`,
  `wangpAsked`). A page that does not answer within four seconds, refuses or is
  not there leaves the model Mini Paint's tab last heard (`state().model`), and a
  tab that has heard none sends no model.
- **The server hands it to Mini Paint** (`page_model`, `_wangp_hold(model)`):
  the four strings held short, anything else in it dropped, nothing for a Forge
  tab.
- **Mini Paint asks WanGP itself when no model is named** (its
  `_model_to_snapshot`): WanGP's own record of the model chosen last, fresh, never
  the queue's fifteen-second hello. A model the page names wins.
- **The log says which model.** A snapshot names WanGP's model type
  (`Conversation+ snapshot of WanGP (LTX 2.3, ltx2_22B_gguf, 23 settings)`), and a
  refusal names Mini Paint's code and what the page said it was on
  (`Conversation+'s snapshot of WanGP was refused (TARGET_UNKNOWN, the page on
  ltx2_22B_gguf)`, or `the page named no model`). Mini Paint's journal has
  `macros: snapshot refused: <code> (<model type>)`.

**Checked** with Mini Paint's real readiness decision in front of a stand-in
WanGP whose model is known only to WanGP (the user's GGUF build, LTX 2.3
Distilled by its architecture and pipeline): before the change, exactly the
user's sentence. 24 mutations here and 9 in Mini Paint each fail a check; one
survived a first pass, because the stand-in's form saved at once, and its save
now takes a moment.

**If it happens again**, `model_chain.log`'s refusal line says what the page sent
and Mini Paint's code; Mini Paint's journal says what it asked WanGP and why
WanGP could not say. A WanGP whose bridge is older than 1.17.0 cannot say which
model it chose last; the page's model still reaches it.

## 18. A video is a video, and @media is the conversation's (2026-12-09)

> "I need a new tool, something like @media ... Once a video is generated, the only
> way for the model to see it should be with the @media tool"; "I don't plan to have
> any macro by the title of image. So I really wanted to reserve that for this use
> case."

The list, the names that attach, a video seen once and what the character saw are
every conversation's (docs/07 §68, docs/22 §3.74). What changed in Conversation+:

- **Videos are counted on their own.** `labelled` numbered every attachment of
  yours as a picture, so a video went to the model as `[@image.N]` and could be
  handed to a macro as a picture. It reads a video as `[@video.N]` now, numbered
  with the videos (`VIDEO_LABEL`, `number_videos`), and neither `decide` nor the
  jobs' fallback picture (`_plus_jobs`) ever gives a macro a video. The snapshot's
  view says `plus_video` beside `plus_picture`, and the badge on your message says
  `@video.N` for a video (`paintBadge`), as it says `@image.N` for a picture.
- **A number a macro's output had is kept** when a message names it and it is kept
  with your pictures (`alias`): a picture a macro made stays `@image.N`, and a video
  a macro made, cut when it is first named, stays `@video.N`.
- **`media` is reserved** beside `image`, `video`, `output` and `step`: no macro may
  be called `media` or `media.anything`, and one saved under it before is never what
  `@media` names (`mc_plus.RESERVED`).
- **The room's @ list** offers the macros and `@output.last`, and stands aside for
  `@media`, `@image` and `@video`, which open the conversation's own list with its
  pictures.

A macro-made video reaches the model only when a message names it: its job's line
tells the model what was made, and its card shows it, but nothing is shown to the
model unasked.

## 19. Again's runs on one card, the gallery's saves, full screen, the room's own threads and ImageStitch macros (2026-12-10)

> "if I keep pressing again over and over, right now it creates new messages in a
> reply, but I actually want to be able to swipe left and right so I can see that
> content of the again and again ... I need some sort of save buttons that match the
> gallery buttons that I have now for the 2 save buttons. Also, I need the quick
> ability to start a new thread or branch a current thread. as well as delete a
> message or messages or every message after. I like the continue option that we
> have. We can make those pop up the same way that we do, where you have to tap the
> message first ... The Conversation+ threads should be a separate bank. Finally, I
> want to make sure we support [MOSS] edit ... I should be able to set up macros for
> [Krea] and Moss text to image and [Krea] and Moss reference to image via image
> stitch input."

> "i would also like a simple quick double tap an image or video for full screen. and
> double tap to exit that view. videos would need a tap to pause in full screen and
> standard controls and scrubber that have a show hide button so overlap them on the
> video or not."

### 19.1 Again's runs, one card

Every run of one call answers the same call: the id of the job its reply made for it
(`mc_plus_jobs.call_of`, `call` in a job's view). Again copies the job it runs once
more with its place among the reply's calls, so Again of an Again is still that call.
The page draws one card a call (`groupsOf`), showing the newest run until the reader
turns to another and the newest again when a new run comes (`versionOf`). While a call
has run more than once, **‹ Run 2 of 3 ›** stands under the card's head
(`paintPager`), its arrows stopping at either end. A swipe along what the card made
turns it (`wireSwipe`): to the left the next run, to the right the one before, once it
has gone 48 px. A swipe that goes more up or down than along is the page's scroll, and
a press on a button or a video's own controls is theirs. A mouse's press on a picture
is the browser's drag of it, which takes the pointer before a swipe is known: on a card
with runs to turn, that drag is prevented; a card of one run keeps it. Again's new run
is on its card at once (`added`), before the reply is read again with it. The panel and
the studio draw the same cards (one `Cards`), so they do the same.

### 19.2 The gallery's two saves

Over a picture a card made, as over the gallery's preview:

- **top left**, the Gallery Quadrant's top-left zone: **⬇ Download** to the browser's
  downloads, or **⬇ Folder** into its folder when Settings → Model Chain: Gallery
  Quadrant says *A folder on this machine*. The page reads that setting when the card is
  drawn and again at the press, from Forge's own settings, which `script.js` declares as
  `let opts` and so are never `window.opts` (the trap below);
- **top right**, **💾 Save**: Forge's Save, into the folder of Settings → Paths for
  saving (`outdir_save`), resolved as Forge resolves it: absolute as given, else beside
  the WebUI's data.

A video has the first alone: Forge's Save keeps pictures. Download takes the address the
card shows, named `<macro>-<job>-<n>.<ext>`. The folder and Forge's Save are the
server's (`POST …/plus/output/{job}/{n}/save` with `{to}`, `mc_plus_jobs.save_output`):
a picture is named by its macro, `krea.cat-j…-1.png`, a video keeps WanGP's name, and
nothing is written over another file (`mc_gallery_quadrant.save_copy`'s `name`: the same
file already there is the one answered, another numbered `-1`, `-2`). The button says
*✓ Saved* or *✓ Downloading* for a moment. A refusal is said in amber and in the log, and
the button can be pressed again. The log line names neither the file nor the folder:
`a Conversation+ picture saved into Forge's Save folder`.

**The trap: Forge's settings are not `window.opts`.** The first build asked
`window.opts`, which is always undefined on Forge, so the top-left button would have
said Download whatever the setting was. The page reads `opts` by its name, as the
Gallery Quadrant's script does, and the page check declares it with `let`.

### 19.3 Full screen by a double tap

A double tap on a picture or a video, a card's or a message's picture in the WanGP
studio, shows it alone and whole (`NS.plus.fullScreen`, the `Viewer`): on the
browser's full screen where it allows one (stacked on focus mode's), over the window
where it does not. A double tap, ✕ or Escape leaves it, and the page's own full screen
is kept: the view is taken out only once the browser has let it go.

A video there starts where the card's video was, and hands its place back when it
closes:

- a tap pauses or plays it;
- a bar of Play/Pause, a scrubber, the time, sound, and **Hide controls** / **Show
  controls**, which this browser keeps;
- the scrubber seeks near while it is held (`fastSeek` where the browser has it) and
  exactly where it is let go;
- ← and → are five seconds, Space or K plays and pauses, M is the sound.

On a card a tap plays or pauses its video and a double tap opens the view. The video's
own controls along its foot (48 px) stay its own, and the browser's double click, its
own full screen, never reaches it. A single tap waits 300 ms to know it is not the first
of two.

### 19.4 The room's own threads

Conversation+'s threads are a bank of their own:

- LLM Studio's Threads list, its Favourites and the thread its tab opens on leave
  them out (`mc_llm_chat_panel._threads`, `_favourites_of_everyone`, `build`,
  `_select_character`), and so do the Forge Assistant's ⋯ → Threads and the WanGP
  studio's list (docs/22 §3.75). The one a view is on stays listed.
- The room lists its own alone: `GET …/plus/threads` answers `listed`, with titles,
  newest first. Its store is its own (`NS.plusStore()`), with its own selection and
  drafts (`plus-drafts:v5`). It follows LLM Studio's tab to another character, but
  never to one of the tab's threads.
- A thread started in the room is Conversation+'s from the start (`create_thread`
  with `payload.plus`, `mc_llm_conversation_service._create_thread`). Every listing
  says which are (`plus`).
- The room never stays on an ordinary thread. It goes to the one this browser last
  had open there for the character (`plus-room-thread:`), else to the newest of its
  own, else it offers **New thread**.

A thread becomes Conversation+'s, and moves to the room's list, when a message in any
view names one of your macros (§13's `adopt`, unchanged) or when the panel's ⋯ menu
turns its switch on.

### 19.5 A message's actions in the room

A tap on a message shows its row, as the studio's replies do:

- **Continue**, on a reply: an earlier reply is carried on in a branch of its own;
- **Branch**: a new thread of everything up to that message;
- **New thread**, **Copy**;
- **Delete** and **Delete from here**, each asking for a second press within three
  seconds (*Delete 2? Press again*); the count goes to the server, which checks it
  against the thread.

Every action is sent against the revision the thread was drawn from. Branch, and
Continue on an earlier reply, go to the new thread, which is the room's own. A refusal
is said in amber and in the log.

### 19.6 ImageStitch macros: text to image and reference to image

For Krea 2 and MOSS-Image, a Txt2Img snapshot with ImageStitch off is a **new image**
macro, and one with it on is a **reference to image** macro (`kind_label`). The second
is said with *ImageStitch* wherever macros are listed and on its cards (`via`), with the
model's reference setting it keeps (*Reference: Moss-Image-Edit*, *Reference on*;
`reference_of`, for an ImageStitch macro or an Img2Img one, never a new image's).

Forge Neo reads ImageStitch's picture only while the model's own setting says so:

- MOSS-Image's *[Moss-Image] Reference Method* (`moss_do_reference`): Disable,
  ai-toolkit or Moss-Image-Edit. Forge loads MOSS's vision tower only while it is not
  Disable.
- Krea 2's *[Krea2] Enable Reference* (`krea2_do_reference`).
- Forge's *Maximum Side Length for Reference Images* (`reference_max_side`) sizes the
  picture.

The Settings page says of the first two that each needs a specific Edit LoRA, and that
each turns Img2Img from img2img into an edit ("enable Edit ; disable img2img"), so an
Img2Img macro says its reference setting too.

None of the three has an infotext name, so no snapshot kept them. A MOSS-Image edit
through ImageStitch ran without its picture whenever the Settings page said Disable.
Since then:

- **A snapshot keeps the ones the host registers** (`mc_plus_forge.references_now`) and
  lists them in its Settings by their labels (`reference_rows`). A run hands them to
  Forge by key, so ticking one lets the model change it like any other setting.
- **An ImageStitch snapshot whose model would not read its picture is refused**, in a
  sentence naming the setting to change (`reference_refusal`, code `reference`).
- **A run hands them to Forge as that run's own override settings** from the card turns
  script's `before_process` (`mc_plus_forge.before_process`), only for the task the run
  named and only settings the host registers. Forge applies them before it loads the
  model, so a MOSS engine without its vision tower is loaded again with it. It puts them
  back after the run, as it does every override, and never writes them to the Settings
  page. A Txt2Img macro without ImageStitch keeps and hands them too, as it keeps
  everything, but does not say them beside its kind.
- **An ImageStitch macro taken before this** has none kept. It runs under the Settings
  page's, and is refused, in a sentence, when that would leave its picture unread:
  Macros…, Edit, **Retake snapshot** once.

### 19.7 The log

- `Conversation+ snapshot of txt2img refused: ImageStitch is on and MOSS-Image's
  Reference Method leaves its picture unread`;
- `a Conversation+ picture saved into the Gallery Quadrant's folder` (or `… video …`,
  or `… into Forge's Save folder`);
- `a Conversation+ macro's reference settings could not be handed to Forge`, with its
  traceback, from the turns script (the generation goes on);
- `a thread started in Conversation+ could not be made one of its threads`, with its
  traceback (the thread is made).

### 19.8 Checks

- `tests/test_plus_saves.py`: Again's call, the two saves, the save route, a copy under
  a name, an older ImageStitch macro and a call's change to a reference setting.
- `tests/test_plus_references.py`: what a snapshot keeps, the sheet and the refusal, the
  run and the turns script.
- `tests/test_plus_banks.py`: the two banks of threads, and an ImageStitch macro said
  as one.
- `tests/test_plus_versions_page.py` (Chromium): the runs on one card, the swipe, the
  saves with Forge's `let opts`, and the full-screen view of a picture and a video
  (stacked on the page's own full screen, the bar kept, the scrubber's near and exact
  seeks).
- `tests/test_assistant_plus_bank_js.py` (node): the room's store, and its paperclip
  and ✕ on the room's own draft.
- The room's own checks in `tests/test_plus_page.py`, translated to the bank and the tap
  row, and the studio's in `tests/test_plus_cards_page.py`. In the WanGP studio a tap on
  a message of yours still changes nothing (`tests/test_assistant_studio_layout.py`):
  only the room opens any message's row.
- `tests/test_plus_api.py`: the snapshot's reference rows and refusal, and the save
  route on a real FastAPI app.

174 mutations: 85 of the server's half and 89 of the page's. Every one fails a test,
13 of them once a test was written for each, except three. Each of those three took out
a guard that changed nothing, and the guards were removed:

- an action pressed while disabled: no message's action is ever disabled;
- a tap on a video or a text box in a message: both are only ever in a figure or a
  card, which a tap already passes over;
- the room remembering a thread chosen from its list as it asks for it: it remembers
  the thread when it draws it.

### 19.9 Not run here, and what to look at first

Forge applying a run's `moss_do_reference` and reloading MOSS's vision tower was read
from Forge Neo's `processing.py` and `initialize_util.py` (e783080), never run on a GPU.
If a reference-to-image macro makes a picture that ignores its picture:

- the job's Settings list says whether the snapshot kept the reference setting;
- the log's `could not be handed to Forge` line, if there is one;
- Forge's console line for a model reload.

The full-screen view has run in Chromium only, never in LibreWolf or Via. If a double tap
opens nothing there, the page journal's amber lines are the first thing to look at.

## 20. A macro's literals (2026-12-10)

> "i want the ability to add a postive or negative literal by editing the macro. so the
> macro should take positive prompt from the LLM, and before hitting forge neo to
> generate, the positive literal from the macro is placed upfront, or negative literal
> added to end. this will allow me to force in lora triggers or wild cards without being
> over written. i use __wildcard__ as the format. if there is already a wildcard in the
> promot being snap shot, it should automatically be treated as a negative literal, so
> the __wildcard__ is default in the macro."

### 20.1 What they are

A Forge macro, of Txt2Img or Img2Img, has a **Positive Literal** and a **Negative
Literal** of its own (`literals`, `{"positive", "negative"}`). They are what Txt2Img's
two Literal Prompt boxes are (docs/11), kept on the macro:

- the Positive Literal goes in front of the prompt the model wrote, or the macro's fixed
  prompt;
- the Negative Literal goes after it;
- both exactly as written, joined by a space, never seen or changed by any model.

The Negative Literal is no negative prompt: it is the end of the positive one, as the
box of that name is. A WanGP macro has none, and one sent is refused in a sentence: its
prompt goes to WanGP as it is.

The model is never told them. The list of macros in a thread's system prompt does not
change with them (`fingerprint`), so neither does its cache.

### 20.2 At a snapshot

A snapshot of Txt2Img starts them from what its two Literal boxes hold
(`mc_plus_forge.literals_held`, by the boxes' element ids). Then every `__wildcard__`
standing on its own in the tab's prompt goes to the Negative Literal, after the box's
own words, each once, and is taken out of the prompt the form shows
(`take_wildcards`, `snapshot_literals`):

- a wildcard is `__name__`, its name letters, digits and `_ - . / *`, not starting or
  ending with `_`: `__hair__`, `__people/women__`, `__animals/*__`;
- the shortest that closes, so `__a__.__b__` is two;
- one glued to a word on either side is no wildcard (`snake__case__`, `__animal__s`);
- one inside any bracket keeps its place: `{red|__colors__}`, `(__mood__:1.2)`,
  `[[__grain__]]`, `<lora:__x__:1>`. Taken out, it would leave `{red|}` or `(:1.2)`
  behind. A bracket that closes nothing opens nothing (`:)`);
- the gap each leaves is closed by the rules the literal parser closes a lifted
  command's by (`prompt_master.krea.literals`): repeated commas, runs of spaces,
  trailing spaces and blank lines, and a comma a line was left starting with.

A prompt with no wildcard is left exactly as it was. The prompt only matters to a
macro whose prompt is fixed: one the model writes never runs the tab's words.

### 20.3 At a run

`mc_plus_forge.prepared(..., literals=)` puts them in:

- **On Txt2Img**, in the places of the two Literal boxes among Generate's values
  (`literal_places`), so this extension's Krea Creative hook puts them round the
  prompt as it puts the page's: for any model, with Creative Mode on or off, out of the
  Creative writer's reach. The image's infotext records them as *Model Chain Literal
  Positive* and *Negative*, as for the page's own. A `__wildcard__` in one is expanded
  by the wildcard extension, a pick an image.
- **On Img2Img**, which has no such boxes (the Creative script is Txt2Img's), round the
  prompt itself, before its LoRA tags (`around`). So is a Txt2Img run on a Forge where
  the boxes are not among Generate's inputs.

A job carries the literals it ran with (`literals` in its view): set from its macro
when the reply makes it, and read from the macro again when it runs, so an edit made
while it waited is the one it runs with. Again reads them again too.

**A macro saved before this** has no literals of its own (`None`). Its runs hand the
boxes what they held in its snapshot, as they always did, and its editor shows that
(`mc_plus_macros.literals_of`; none on Img2Img). Edited and saved, it has its own. A
snapshot taken again keeps the macro's own.

### 20.4 The page

- The macro form has **Positive Literal** and **Negative Literal** after **Prompt**, for
  a Forge macro alone. A snapshot fills them from the server's answer; Save and the
  editor send them trimmed (`literals`).
- A card's **Its prompt, with its literals** shows the prompt Forge was given: the
  literals set apart in an outline of their own around the model's words. A job waiting
  for **Run** says *In front: … · After: …* under its prompt.
- **Macros…** says *Literal in front*, *Literal after* or *Literal in front and after*
  beside a macro that has them.

### 20.5 The log

- `2 wildcards in the snapshot's prompt went to its Negative Literal`;
- `Conversation+ macro @krea.cat puts its literals in front of and after its prompt`
  (or `in front of`, or `after`), at each run.

Neither says the words.

### 20.6 Checks

- `tests/test_plus_forge.py`: `TestWildcards`, and `TestTheLiterals` on a Txt2Img page
  carrying the Krea Creative script's two boxes by their ids, one without them, and
  Img2Img. That the boxes' text reaches the prompt is `tests/test_krea_literals.py`'s
  (`TestTheFieldsReachTheGeneration`), on the real hook.
- `tests/test_plus_macros.py`: the field, an older macro's, edited a side at a time,
  WanGP's refusal, the limits, a retake, the file.
- `tests/test_plus_api.py`: a snapshot's defaults and its log line, save, edit and
  retake.
- `tests/test_plus_jobs.py`: a job's literals, read again when it runs, and the log.
- `tests/test_plus_page.py` (Chromium): the form for Txt2Img, Img2Img and WanGP, the
  cards and their redraw, and the list.

68 mutations, 51 of the server's half and 17 of the page's. Every one fails a test.
Two did only once a test was written for each:

- the shortest match, which shows only with one-letter names (`__a__.__b__`);
- the guard against a word glued after a wildcard (`__animal__s`).

Two branches were removed before the run, each giving what the code around it already
gave:

- an Img2Img guard in `literals_of`: `literals_held` finds no boxes there;
- a trim on the page: the server trims every literal.

### 20.7 Not run here, and what to look at first

Checked against a stand-in of Forge's Generate inputs and the real Creative hook
apart, never in the user's Forge. If a macro's picture lacks a literal:

- the job card's prompt says what the run put round it;
- the log's `puts its literals` line says the run had them;
- the image's PNG Info: *Model Chain Literal Positive* and *Negative* on Txt2Img say the
  boxes were handed them, and on Img2Img the prompt line holds them.

If a wildcard is not expanded, the wildcard extension's own handling of the Literal
boxes is the next thing to look at: the page's own boxes behave the same way.

## 21. A hold attaches, Again's runs in one row, and the prompt goes with the picture (2026-12-10)

> "long press, or right click animage or video should attach it to my reply, make it
> highlighted. also , for alll the "again", i want the ability to see it as a gallery
> all in one view, with the scrubber that we have on clipboard, let me see the row and
> be able to size it for number of images but transposed for left right scroll instead
> of up down"
>
> "also, when an image is attached, so should be its prompt llm used to create it (not
> the literals)"

### 21.1 A hold attaches it

A picture or video a macro made, held still for half a second (`HOLD_MS`) or
right-clicked, is attached to your next message (`pressHolds`, `Cards.attach`):

- wherever Conversation+'s cards are drawn: the room, the Forge Assistant's panel and
  the WanGP studio; in full screen; in Again's row (§21.2); and on a picture of yours on
  one of your own messages;
- a press that moves more than `TAP_SLOP_PX` first is a swipe or a scroll, and one on a
  button, a field or a link is the control's;
- a double tap is still full screen, and a hold is never a tap as well: the click a
  mouse's release makes after it, and the context menu a touch screen sends for the
  same long press, are the hold's (`HOLD_TAIL_MS`). The browser's own menu never shows;
  *(in full screen a right click attaches nothing since §98.2: a hold does)*
- the one attached is marked wherever the place draws it (`markAttached`): an outline
  in the accent on a card's picture, and on a picture of yours;
- the composer says what is attached by its name: *@image.3* in the panel's chip,
  *Attached: @image.3* in the studio's and the room's row, its picture beside it;
- a second hold on it, or the composer's ✕, takes it off;
- several a message (since the same day's later round, docs/07 §70): another held
  goes beside what is attached, uploads included, up to eight pictures. A video goes
  alone, so holding one asks before it replaces what is attached, and a picture held
  while a video is attached asks before it replaces the video.

It goes by reference (`media: {kind, number}` in the command, `_attached_media`): the
server sends its own copy of the thread's `@image.N` or `@video.N`, as a named one goes
(§18), and nothing is typed into your message. Several held go as a list, in the order
they were held, after any you uploaded (docs/07 §70.2). Until that round a message
carried one picture or video, and an upload and a hold together were refused.

### 21.2 Again's runs in one row

A call that has run more than once has **▦** beside *‹ Run N of M ›* on its card
(`paintGallery`, `strip`). Pressed, the card's picture gives way to one sideways row of
every run's outputs, the oldest on the left -- from the first since §32, where ▦ turns a
card to one run at a time instead:

- **In view**, a slider over the row, sizes it: 1 to as many as fit at 72 px
  each (`GALLERY_MIN_TILE`), 3 until changed, kept by this browser
  (`plus-gallery-in-view`) *(since §97.3 a height slider in its place, `plus-gallery-height`)*;
- the row is moved by the Clipboard's scrubber laid on its side (`drawScrubber`): a
  rail, a handle that is dragged or pressed along, *Run N of M* in a bubble above it
  while it is held, and a mark where the card's own run is. It is hidden while the
  whole row shows;
- a mouse's wheel moves the row along, and a finger on it holds the browser's back
  swipe and gives it back (`holdHistorySwipe`);
- a tap on a picture makes its run the card's, and the row stays where it was; a double
  tap is full screen; a hold attaches it (§21.1);
- a run that finishes while the row is open is shown at its end;
- the row's pictures are small copies (`?small=1`, `mc_plus_jobs.small`, 384 px JPEGs
  kept beside the pictures), asked for only as they come near (`whenNear`).

### 21.3 The prompt goes with the picture

A picture or video a macro made, attached to your message by a hold or named in it
(`@image.N`), carries the prompt the model wrote for it -- the prompt the job ran with,
never the macro's literals (§20), which are the macro's and not the model's
(`mc_llm_media.made_by`). It is kept with your message (`Message.made_from`, up to 6,000
characters) and goes with it in every prompt the thread builds, after your words
(`made_line`):

> [@image.3 was made by @krea.cat from this prompt: A grey cat asleep on a windowsill]

- Under your picture, every view shows it folded: *Made by @krea.cat*, the prompt
  inside (`paintMade`); the composer shows it before you send.
- An edit that takes the picture off, or puts another on, takes the prompt with it; a
  branch carries it.
- A picture of yours, and one whose job is no longer kept, carries none.
- The log names the macro, never the prompt.

### 21.4 Checks

- `tests/test_plus_attach.py`: the command's `media`, what the service hands on, a
  token and a hold together refused, `made_by` and the line in a prompt.
- `tests/test_plus_attach_js.py`: the store sends a held one by its number.
- `tests/test_plus_attach_page.py` (Chromium, the room): the hold, the right click, a
  hold let go early or moved, a hold that is no tap, the long press's menu, another
  replacing it, an upload replaced only when you say so, full screen, a picture of yours
  (and only it marked), and the row: none for one run, its sizes and this browser's,
  the scrubber, the rail, the mark, a tap, a new run, the wheel and the back swipe.
- `tests/test_plus_attach_views_page.py` (Chromium): the panel and the studio, a video
  by its name, and a picture of yours in the panel held without opening its actions.

## 22. A Forge macro's batch (2026-12-10)

> "add batch size and count to this menu as well, i want to be able to get lots more
> results to choose from quickly"
>
> "batch size and count for forge image only, up to a 10 x 10"

The room's bar has **Batch size** and **Batch count** beside Ask first and the pin, each
1 to 10 (`mc_plus.MAX_BATCH`), for the thread open. They are the thread's
(`plus-threads.json`'s `batch_size` and `batch_count`, carried by a branch) and set
against no revision; without a thread both are greyed.

- Every Forge macro's run in the thread makes size × count pictures: Generate's
  `batch_size` and `n_iter` among its values (`mc_plus_forge.prepared`). A WanGP macro
  makes one video a job, whatever they say.
- A job keeps the batch it was made with (`batch`), and its card says *4 × 2*. Again,
  and Run under Ask first, run at the bar as it is when they are pressed. A job made
  before a thread had a batch makes one picture.
- Its pictures are the batch's alone: the grid Forge puts in front of them
  (*Show grid in gallery*) is left out by the `index_of_first_image` Forge's own
  generation info gives, and so is anything a script adds after them
  (`made_pictures`).
- They are numbered in a row, and the line the model reads says so in one range:
  *[@image.5 to @image.12 made by @krea.cat]* (`made_words`).
- The log says a thread's batch when it is more than one:
  *Conversation+ on for a thread, 4 x 2 pictures a Forge macro*.

Checks: `tests/test_plus_batch.py` (the thread's state, the route and its refusals, a
job's batch, Again and Run, Forge's values, the grid, the numbers in a row, the line, and
the row's small copies) and `tests/test_plus_batch_page.py` (Chromium: the bar, greyed
without a thread, a choice sent and kept, the card's words).

## 23. A WanGP macro's LoRA schedules (2026-12-10)

> "I also recently noticed that the macro are not supporting phases that have different
> values for each step. I need that. I currently have it supported for my wan2gp plugin,
> and need my macro to support step wise scheduling."

A WanGP macro kept each LoRA's first strength alone, and every run handed WanGP its
LoRAs as those flat weights: Mini Paint NEO wrote them into WanGP's
`loras_multipliers`, so `1,0.8;0.7,0.5` ran as `1` at every step of both phases. Its
snapshot said what WanGP would have run; the run did not.

### 23.1 WanGP's own token, kept as written (`mc_plus_macros`)

- A WanGP macro's LoRA is `{name, weight, multiplier}`. `multiplier` is WanGP's token as
  written (`clean_multiplier`): one strength (`0.8`), one a guidance phase (`1;0.5`),
  one a step (`1,0.8,0.6`), one a step in each phase (`1,0.8;0.7,0.5`), or `:`
  branches -- every number from -10 to 10, at most 400 characters. `weight` is its
  first number. An edit with a token WanGP could not read is refused: *Each LoRA needs
  a name and a strength from -10 to 10, at most 12 -- one number, or a schedule: 1;0.5 a
  strength per phase, 1,0.8,0.6 per step.*
- A snapshot's LoRAs are read as WanGP reads its `loras_multipliers` (`wangp_loras`):
  lines starting `#` skipped, `|` a space, the tokens in order, a LoRA with none at 1 --
  as the user's Wan2GP plugin reads the same string (its `multiplier_codec`).
- A macro saved before kept its first numbers. Where a LoRA's weight is still the first
  number of its snapshot's token -- a schedule, or one strength with more places than a
  weight keeps (`0.8125` kept as `0.812`) -- the token is its own again, when it is read
  and when it is edited (`_adopt_schedules`). A weight changed since is yours and stays.
- Forge's LoRAs keep one weight each: Forge has no strength a step.

### 23.2 At a run (`wangp_loras_to_send`)

- While a macro's LoRAs are its snapshot's own -- the same names in the same order, each
  saying the same strengths (`same_multiplier`: `1` and `1.0` are one, `1;0.5` and
  `1,0.5` are not) -- a run hands Mini Paint NEO no LoRAs (`loras=None`), and WanGP runs
  the settings it recorded, its `loras_multipliers` byte for byte, comment lines and
  `|` included. A macro saved before is the snapshot's own too, once its tokens are back.
- Otherwise every LoRA goes with its token (`[{name, weight, multiplier}]`), a plain
  weight as its own token (`0.75`), and Mini Paint NEO writes WanGP's string from them
  (its `macros.submit`, Mini Paint NEO's `docs/wangp/CONTRACTS.md`). An empty list is no
  LoRAs at all, which is not the same as none handed over.

### 23.3 The page

- The macro form's WanGP LoRA row has a text field for the token, where Forge's has a
  number (`mc-plus-lora-schedule`, 11 em, tabular figures). What is typed goes as
  written, with its first number as the weight.
- **Macros…** says how many are scheduled: *2 LoRAs, 1 scheduled*.

### 23.4 Checks

`tests/test_plus_schedules.py`: the tokens WanGP reads and the ones it does not, a
schedule against one strength, two tokens the same; the snapshot read as WanGP reads
it; a WanGP LoRA's token kept and Forge's dropped, an edit refused in its sentence, a
macro kept before -- by `create` and from the file -- given its schedule back, and one
strength with more places; a run: the snapshot's own left to WanGP, a changed schedule,
one taken off or moved, one put in another's place at its strength, and a plain weight.
`tests/test_plus_jobs.py`'s WanGP run hands its LoRAs with their tokens.

## 24. Re-roll a call's prompt (2026-12-10)

> "I want the ability to re-roll the prompt that is being used. So right now, I'm able
> to generate an image or a video, and then in the gallery, I can try again. But I want
> for the exact same message to generate a brand new prompt. I believe this would have
> to switch out a cache. So the cache up to the point of creating the prompt, so it can
> generate another prompt with the same information that would have been used to
> generate the prompt in the first place, and then just a different seed. And after I do
> a re-roll, I imagine that if I want to start typing to the last message in the
> conversation, I have to get the cache back. I'm okay with this reload. I just want it
> to be very explicitly shown within the progress dialog."

A finished card whose prompt the model wrote has **Re-roll prompt** beside Again
(`canReroll`: not a fixed prompt). It makes a new run of the call, as Again does
(§19.1), whose prompt is written again first (`again(job_id, reroll=True)`, the job
action `reroll`).

### 24.1 Where it was written, written again (`mc_plus_jobs._reroll`)

- **Every job says where its prompt was written** (`wrote`): the reply's own call
  (`reply`), the refine pass (`refine`: a macro the model chose, one your message named
  that the reply did not call, a call with no prompt) or a fixed prompt (`fixed`). A job
  kept from before is read by its draft (`wrote()`).
- **A prompt the reply's call carried** is written on from the reply's own words up to
  that call's opening tag, as the model wrote them, the result lines written after
  earlier calls taken out because it had not seen them (`mc_plus.before_call`). The
  request ends with them as the start of its answer (`plus_request(..., prefill=)`), so
  the model is in the middle of its reply and writes the call's prompt where it first
  wrote it, without thinking first; it is stopped where it closes the call.
- **A prompt the refine pass wrote** is asked of the refine pass again, with its guide,
  thinking as the thread does.
- **Either reads the thread as it was then**: up to the reply that made the call, the
  version of it that did showing, never what was said after it (`upto`, `_cut_at`).
  Each is asked with a seed of its own (`draw_seed`), whatever the thread's seed is, and
  as a prefilled request, so llama-server never saves its slot over the
  conversation's.
- **A fixed prompt has nothing to re-roll**, and says so: *@krea.cat always runs the
  prompt it was given: there is no prompt to re-roll.*
- **It runs** as Again does, at the thread's batch, and its note says *Its prompt was
  re-rolled: written again with a new seed.* A model that fails, writes nothing, or has
  not closed the call after `REFINE_LIMIT_SECONDS` fails the job: *Its prompt could not
  be re-rolled: …*. A call the model closed with nothing in it is no prompt, and markup
  is never one (`clean_prompt`).

### 24.2 The cache set aside, and brought back

llama-server keeps the conversation read in its slot. Reading the thread as it was sets
that aside, and the conversation is read again afterwards:

- **On the card**, while it reads: *Re-rolling its prompt: setting the conversation
  aside, reading it up to this call… 40% of 2,000 tokens*, the bar filling from how far
  llama-server has read; then *Re-rolling its prompt: writing it again…*
  (`REROLL_READING`, `REROLL_WRITING`).
- **On every page's status line**, after it -- succeeded, failed or stopped -- while the
  conversation is read again in the background (`ops.rewarm(key, said=RESTORE)`):
  *Bringing the conversation back after the re-roll…*, then how far (docs/07 §71). A
  message sent meanwhile waits for it, saying *Waiting for the conversation to come
  back after the re-roll…*.
- **In the log**: *Conversation+ job for @krea.cat run again with its prompt
  re-rolled*, *… its prompt is re-rolled from its reply's call* (or *the refine pass*),
  and the cache update's own lines. Never the prompt.

### 24.3 Checks

`tests/test_plus_reroll.py`: where it is written again -- the reply's call, the refine
pass, a call added for a macro your message named -- the request (its last message, no
thinking for the reply's words and the thread's for the refine pass, the version that
made the call, nothing said after it, a seed each), the card's lines and progress, the
stop at the call's close, the conversation read again after success and failure, a
model that fails, writes nothing or never closes the call, a reply gone, Again after a
re-roll, the reply's words up to a call, and the action and its refusal.

## 25. How far it has got, where each belongs (2026-12-10)

> "So now we should have progress dialog for the images, progress dialog for the
> videos, and progress dialog for switching cache, and these are in the places that
> they belong."

- **A Forge macro's card**: Forge's own progress, as before (§6); its live preview is
  drawn no more (§96).
- **A WanGP macro's card**: while WanGP makes it, its steps, WanGP's own line, the share
  and the time -- *Step 12 of 30 · Denoising · 40% · 0:42, about 1:03 left* -- over a bar
  that fills (`paintProgress`). A share WanGP has not said draws a bar that sweeps, and
  stands still under reduced motion; a job in WanGP's queue draws none. They come from
  Mini Paint NEO's `status()`'s `progress`, which its bridge 1.22.0 reads off WanGP's
  own progress, so the bridge is reinstalled from the WanGP tab once; an older bridge
  says no progress, and the card says WanGP's stage alone, as before. `progress_of`
  holds what it is given to what can be: a step past its steps is dropped, a share held
  to 0–1, the line one line of at most 160 characters, and the time left worked out
  from the time so far once a twentieth is done.
- **Painted into the card the page has.** Progress changes twice a second; it changes
  the job without writing the file or the card's `seq` (`_live`), and the page paints it
  into the card it drew (`cardKey` leaves the line out while there is progress).
- **A re-rolled prompt**: its card, while it reads and writes (§24.2).
- **The conversation read again after a re-roll**: the status line (docs/07 §71).

Checks: `tests/test_plus_progress.py` (what a card draws from a lane's word, a WanGP
job's card through its run, none while queued, and the cache's lines: what the update
after a re-roll says from its start and with how far, a plain one, the wait for it, one
asked while another reads either way round, the reading asked for saying so, LLM
Studio's quiet line, and the snapshot before and after llama-server says).

## 26. Learn: Conversation+ in plain words (2026-12-10)

> "Just create a FAQ/tutorial/wiki type section for Conversation Plus. All these new
> features and functions, I don't want any of it to get lost. And the writing should
> be very simplistic and summarize how to use these features. I'm thinking about just
> having a button somewhere that says learn or something like that, and it can be
> exactly where we have the same section as that new thread button"

- **Where.** **Learn** is in the room's head beside **New thread** and **Macros…**, and
  in the banner a room with no threads or no macros shows, where nothing waiting keeps
  it from opening. On a narrow room the head wraps rather than squeeze the thread list
  to a letter: the list keeps 140 px beside New thread, and Macros… and Learn go under
  them, at the end of their line (the room's `.head`, `.extras`).
- **The guide** is `guides/conversation-plus.md`, Markdown in plain words: a `# ` title
  and a few words, then a `## ` section a topic -- the first picture, what a macro is,
  making and changing one, literals, LoRA schedules, the settings the model may change,
  asking, the bar's switches, the cards, full screen, attaching, videos, threads, the
  waiting lines -- and *Questions*, a `### ` heading each.
- **Served** at every ask by `GET {PREFIX}/guide` (`mc_plus_api.guide`): `{ok, text}`,
  behind the conversation's key, read off the event loop and never kept, so an edit of
  the file shows at the next Learn without a restart. A file that cannot be read is
  `unreadable`, in a sentence on the sheet, and a warning in the log with no path.
- **Drawn** on the pop-over (`openLearn`): the guide's own title, a box to find a topic
  that stays at the top of the sheet's scroll, the words before the first section, and
  a fold a section with a chevron that turns, the first open. Each is drawn by the
  panel's Markdown renderer, as a reply's words are, after the guide's soft line breaks
  are read as spaces (`unwrapped`): that renderer, made for chat, keeps every line
  break, and the guide is written in lines of a readable length. A heading, a list
  item, a table row, a quote, a rule, a fence and a line ending in two spaces keep
  their breaks, as Markdown keeps them.
- **Finding.** Words typed in the box keep the sections holding every one of them, in
  the title or the words, each open; the rest and the opening words hide, and nothing
  found says so. Emptied, every section shows again, open or shut as it was before this
  finding began.
- **One at a time.** Learn while the guide shows brings nothing new; shut and opened
  again, it is read afresh.
- **Kept true.** `tests/test_plus_guide.py` holds every label the guide tells you to
  press against the file that draws it -- a button renamed there fails until the guide
  says the new word -- and every waiting line it explains against the words the pages
  show, and keeps it plain: no sentence over 25 words, nothing of the code named.
  Whoever changes what Conversation+ does changes the guide in the same commit
  (CLAUDE.md's conventions).

Checks: `tests/test_plus_guide.py` (the route on its own and through FastAPI; what the
guide says), `tests/test_plus_learn_page.py` (Learn beside New thread, the sheet and its
sections, finding, the line breaks, the parts, a guide that cannot be read and one
refused after it shut, the banner, a phone's head, the pinned box and the chevrons).

## 27. A Forge macro's Count re-rolls its prompt (2026-12-11)

> "Count re-rolls the prompt. Forge image macros only. With Count above 1, the first run
> uses the model's prompt; each further run re-rolls it. All runs land on the same card,
> to swipe through. Size stays as is." (the round's approved list)

- **Which macros.** A Forge macro whose prompt the model writes
  (`mc_plus_jobs.rerolls_its_count`). A fixed prompt has nothing to re-roll and runs the
  bar's Count as Forge's own Batch count, as before; WanGP has no batch.
- **With the reply.** A reply's calls are given their count's runs when it is saved
  (`count_runs`, from `mc_llm_conversation_ops._plus_calls`), kept with the reply in
  the same write as the calls' own ids, so no second write can meet a reply being
  written. Each run is a job of its own at one batch of the bar's Size
  (`_count_run`): the first runs the prompt the reply gave, each after it
  `refine` with `reroll` `{how, of}` -- written again where it was first written, with
  a seed of its own (§24) -- marked `count_of` (the first's id) and `run` (2, 3, …).
  They are runs of one call (`call_of`), so the page draws them on one card, ‹ › and a
  swipe between them, as Again's (§19.1).
- **In turn.** The lane takes a reply's jobs by `(created, step, run)`: every run of a
  call before the next call.
- **Ask first.** The runs wait with their call; **Run** runs them with it, at the Size
  the bar says then, and at its Count: runs past it are not run, and runs it lacks are
  kept with the reply in a write of their own (`_keep_with_reply`). A conversation
  being written then runs what is lacking as Forge's own Batch count on the first
  run's prompt, and the log says so. **Not now** ends them all.
- **Cancel** on a run ends the runs after it that have not started; those before it
  are kept.
- **Again** makes as many runs as the bar's Count, each after the first re-rolled,
  kept with the reply in Again's one write; Re-roll prompt re-rolls the first too. Again
  on a run of a count is a count of its own.
- **The log** says how many runs a call makes: *Conversation+ reply called @x (queued,
  4 runs, each after the first with its prompt re-rolled)*.
- **The card.** The one shown is the newest run that has started; a run still waiting
  its turn in a count is turned to by ‹ ›, not shown by itself (`versionOf`).

Checks: `tests/test_plus_count.py` (a reply's count, its runs in turn, a fixed prompt,
WanGP, two calls, the log, Ask first's Run and Not now, Run with the count raised or
lowered or its reply gone, Cancel, Again and Re-roll prompt), and the card in
`tests/test_plus_versions_page.py`.

## 28. Full screen moves through the conversation (2026-12-11)

> "Full screen moves between pictures and videos" (the round's approved list): by a
> swipe, the ← → keys or a remote's D-pad, and ‹ › on the screen, through every picture
> and video the conversation holds, in its order.

- **What it moves through** (`Cards.mediaList`): the conversation's messages in order --
  a picture of yours (each of a message's), then each card's pictures and videos, every
  run of a call in the order it ran. Where it is among them is said in the corner,
  *3 of 17*; ‹ › stop at either end, and with one there are neither.
- **How.** ← and → (or *Left* and *Right*, as a remote sends them), ‹ and ›, and a swipe
  of 48 px or more along the view, more along than across. What it shows follows the
  finger while there is another to go to, and goes back when it is let go short.
- **On a video** Shift with an arrow seeks five seconds (the arrows alone used to); the
  scrubber keeps its own arrows while it has the keyboard. A video moved to plays from
  its start with the sound as the view's button left it.
- **A run that comes** while it shows is counted at once (`Viewer.refresh` from
  `Cards.paint`).
- **Where.** A card's picture or video, a picture of yours in the room, the panel and the
  WanGP studio (its message's picture opens with the studio's cards), and the Gallery's
  tiles (§31), whose full view moves through the whole Gallery.

Checks: `tests/test_plus_viewer_moves_page.py`, and the Gallery's in
`tests/test_plus_gallery_page.py`.

## 29. The room as wide as the conversation, with its text sizes (2026-12-11)

> "why is the conversation+ view so wide? Let's make it the same width as the normal
> conversation view"; and the development "to make the conversation view with a
> controllable value", in Conversation+ too.

- **The column.** The room is drawn in the Conversation tab's column (`--mc-llm-column`,
  Forge's Settings → *Model Chain: Forge Assistant*'s column width), centred. The tab's
  own stage no longer pins 820 px over the setting.
- **Its messages** take the setting's bubble width, text size and density. Density was
  stored and drawn by nothing until now: *Compact* writes about half the room between
  two messages and less inside a bubble (`DENSITY_SPACING`), in the tab, the panel and
  the room; *Comfortable* writes nothing. No touch target gets smaller.
- **Aa** in the room's composer opens two sliders, *Messages* and *Typing*, 12 to 40 px,
  the room's own (`mcTextSize`'s view `plus`), kept by this browser, drawn between the
  messages and the composer and put away by Aa again, a press anywhere else or Escape
  (the keyboard back on Aa). A size chosen wins over the Settings page's; Reset gives
  both back.

Checks: `tests/test_assistant_density.py` (what the Settings page writes, and the tab's
column and the tab's and the panel's density under the real stylesheet, in Chromium)
and `tests/test_plus_presentation_page.py` (the room's column, bubbles, text, density
and Aa).

## 30. Edit your message as a branch; Retry a reply (2026-12-11)

> "If I edit my message, then I should see a pop-up or something that instructs me that
> this could cause a branch. And if I agree, then a branch is created and I arrive at that
> new branch. The old thread stays as is. The new thread takes place in a new branch."

- **Edit** in a message of yours' row opens the message editor with the warning above its
  box -- *Editing makes a branch: a new thread with everything before this message, your
  message with these words, and a new reply. This thread stays as it is.* -- and **Branch
  and send**. Pressed, the server makes the branch with your new words as the message's
  only version (`resend_from_user` with `text`; `_branch_from(edit=)`) and writes the
  reply there; the room goes to the branch and says so. Words left as they were, no words
  and no picture, a thread no longer on screen, or a refusal of the server's keep the
  editor open with the reason.
- **Retry** in a reply's row writes it again: the newest in place, the one it replaced
  kept behind ‹ › under the reply (*1 / 2*), an earlier one in a branch from it. A retried
  reply's macros run again: a reply's jobs are kept by its words.
- **A reply's versions** are turned by its ‹ › (`select_version`) without leaving its row.

- **Send here** (2026-12-14: "I don't want to always branch ... If i perform an edit, it
  should give me option to start a new branch, or delete all the messages after and
  resend the edited message in the same thread"): the editor's second way to finish
  (`also` in `mc_message_editor.js`, drawn before Done; Enter stays Branch and send),
  its note counting the messages it deletes. Pressed, `resend_from_user` goes with `text`
  and `in_place`, and the server, in one write against the revision on screen, deletes
  every message after this one, gives it the new words as its one version and appends
  the reply (`_edited_in_place`); the thread's window is told what went
  (`mc_llm_window.removed`). The room stays on the thread.

Checks: `tests/test_conversation_ops.py`'s `TestEditingYourMessageBranches` and
`TestEditingYourMessageInItsThread`,
`tests/test_plus_conversation.py`, `tests/test_message_editor_js.py` and
`tests/test_plus_edit_retry_page.py`.

## 31. The Gallery (2026-12-11)

> "a media gallery view for all the media grouped by its thread. Gallery could be a
> button right next to new thread and macros ... a controller that lets me see the
> number of images or video thumbs per row, just as the clipboard view does ... stills
> with some sort of indicator that it's a video ... if I tap on one, I should see the
> video start playing. Otherwise, it's the first frame. And then I can go into full
> view from those. And the full view lets me swipe left and right and have the same
> playback controls ... And the ability to get out of that full view."

- **Where.** **Gallery** in the room's head, before Macros… and Learn.
- **What.** Every picture and video of the character's Conversation+ threads, a group a
  thread, newest thread first and each thread's oldest first; a thread with none is left
  out (`mc_llm_media.gallery`, from `listing`, every one of them since
  2026-12-29: §124). Served by `GET {PREFIX}/gallery?character` (`mc_plus_api.gallery`), read at
  each open, one request, nothing held open. A group's head says its title (*Untitled
  thread* without one), how many pictures and videos, and **Open thread**, which puts the
  Gallery away and opens the thread in the room.
- **Tiles.** A picture's small copy; a video's first frame marked ▶; a clip of yours --
  kept for the model as frames no browser plays -- its first frame marked *Clip*. Each
  item says what full view shows (`url`), its tile (`tile`) and whether it plays
  (`playable`); a tile asks for its copy once it is near the view.
- **Per row**, 1 to 10, the Clipboard's control, kept by this browser.
- **Tap** a video to play it in its tile, again to pause; a tap on a picture, and a
  double tap on either, shows it full screen, where it moves through the whole Gallery
  (§28) with the same controls as every video, and a double tap, ✕ or Escape leaves.
  Escape leaves full view alone: the Gallery stays under it (the pop-over leaves a key
  to a modal drawn over its sheets, `overSheets`).
- **A video asked for** is never played behind full view: a second tap while its file
  comes takes the first back, and full view takes it over.

Checks: `tests/test_plus_gallery_page.py` (the head, the groups and tiles, Per row, a
tap and a double tap, full view through the Gallery, Escape and a double tap out, Open
thread, nothing yet, a failure, a closed sheet's failure, no character, the muted
fallback, a tile whose file cannot be had, a modal under the sheets) and the server's in
`tests/test_llm_media.py` and `tests/test_plus_api.py`.

## 32. A card's runs in one row from the first (2026-12-11)

> "lets make the gallery of reponse media in conversation default to gallery view. right
> now it defaults to single and i dont like that."

The row of §21.2 is what a card shows once its call has run more than once -- Again's
runs, a count's (§27) -- with nothing pressed, in the room, the Forge Assistant's panel and
the WanGP studio alike (`ROW_FIRST`, `rowOpen`). **▦** turns that card to one run at a time
and back; the choice is the card's call's, for as long as the page lives (`galleries`),
and a new run of it keeps it. A call that ran once has no row and no ▦.

What one run at a time did by itself, the row does too:

- **It opens on the card's run.** A row drawn for the first time puts the run its card
  shows -- the newest that has started (§27), or one turned to -- in view, by as little as
  it must, every picture of the run's batch that fits (`revealRun`); the newest at the far
  end is the row scrolled to its end.
- **It follows the card's run.** When the card's run changes -- the next run of a count
  starts, ‹ › turns to another -- or the row is drawn again, the run is brought into view
  the same way.
- **Until the reader moves it.** A scroll that comes with the reader's hand on the row --
  a wheel turned over it, a finger on it, its scrubber held, or within `ROW_HAND_MS` of
  any of them -- moves it by hand (`moved`, `moving`), and a fling's scrolls stay the
  reader's as long as they go on. From then the row stays where it was put, drawn again or
  not, and its mark says where the card's run is; the mark, or a turn by ‹ ›, brings the
  run into view and has the row follow it again (`letGo`). A script's scroll is no hand.
- **The run being made** showed Forge's live preview in its own place in the row, as tall
  as a picture's, the words under it giving way (`runTile`, `paintLive`); turned to one run
  at a time, the preview was the card's picture again, and only ever in one place. **Taken
  out in §96**: a tile keeps its waiting frame until its own picture is there.
- **A run that ended with nothing made** says *Nothing made* as soon as it ends: the row is
  drawn again when a run's pictures change and when a run ends (`isOver` in its key).

**Found on the way.** The room draws a reply again for each new revision -- a message, a
reply saved, Again's runs written with their reply -- and puts its cards into the new
bubble: a row moved in the page loses its scroll without a scroll event, so the row went
back to its start on every revision since §21.2. Every scroll the page makes is kept at
once (`kept.scroll`), and after each paint a row that lost its place is put back where it
was, unless the reader's hand is on it (`settleStrips`).

Checks: `tests/test_plus_row_first_page.py` (Again lays a card out as its row; the row
opens on the card's run, or at its start; each run of a count that starts, by as little as
it takes; each of five hands -- a wheel, a press on the rail, the handle held, a flick, a
finger held -- keeps the row where it was put until the mark; a turn from the right and
from the left, and one made in the hand's moment and drawn again at once; the live preview
in its place, as tall as a picture's, and in one place only; *Nothing made*; one run at a
time kept for that card alone; a whole batch in view; out of sight and shown again; a new
revision, a redraw in the same moment, a redraw under the reader's hand, and a fling that
outlasts the hand's moment), and the checks of §19 and §21, which turn a card to one run
at a time first where they are about it (`one_at_a_time` in
`tests/test_plus_versions_page.py`).

## 33. BBox: a layout for Krea 2 and MOSS-Image (2026-12-11)

> "We have BBOX for krea 2 already, and need to recreate the moss bbox from the repo
> reference. ... I want to start both MOSS and KREA 2 for the same PR, so the PR should
> contain both."

**BBox** is the room's third switch, after Ask first: the thread's, kept with its other
choices in `plus-threads.json` (`mc_plus.state`'s `bbox`, `set_state(bbox=)`, the thread
route's `bbox`), off until turned on, carried by a branch and forgotten with the thread.
Turned on or off, the thread is read again in the background four seconds later, so the
next message does not read the whole conversation under the new system prompt (docs/07
§87, 2026-12-18); a change of the macros does the same for the thread last sent.
While it is on, a Krea 2 or MOSS-Image macro that takes a layout is called with one as its
prompt (`mc_plus_layout.py`).

**Which macros take one** (`LAYOUT_KINDS`, `takes_layout`): Krea 2's new image and edit
macros -- Img2Img, and Txt2Img with ImageStitch, as Txt2Img's Spatial Layout works beside
ImageStitch -- and MOSS-Image's new image macros alone: OpenMOSS's guide calls layouts
"experimental and text to image only", so a MOSS-Image edit macro is called with words.
(Since 2026-12-22 a MOSS Ref macro takes one too, by a rule of its own: docs/31 §6, §8.)
Every other macro is called as before.

**What the model writes.** One line of JSON, the same for both models, which is all the
model has to learn:

```
{"caption": "the whole picture: subject, setting, style, light and camera",
 "background": "what is behind",
 "items": [{"label": "character", "person": 1,
            "caption": "who they are, how they look and what they do",
            "box": [left, top, right, bottom]},
           {"label": "character", "person": 1, "part": "head",
            "caption": "how the head looks: face, hair, expression, where it turns",
            "box": [left, top, right, bottom]},
           {"label": "object", "caption": "a thing and how it looks",
            "box": [left, top, right, bottom]}]}
```

-- each box four whole numbers from 0 to 1000 across and down the picture; `label` one of
object, character and text, a text item with `text`, the exact words to show; at most
twenty-four items (Krea 2's Spatial Layout takes no more regions), which may overlap. The
shape was a character item alone until 2026-12-18; the parts are §33.1. (Since 2026-12-22
`NOTE` goes with the message being answered, never in the system prompt: §101.5.) While BBox is on the thread's note ends with `NOTE`
(`[Layouts]`, the shape and the rule for boxes), and each macro that takes one is marked
*layout* in the list of macros (`kind_line(..., layouts=True)`); the note is the same for
every message while the switch is, so the cache's front stays. A macro the model picks
itself has its prompt refined by its guide (§5): then the refine pass asks for the layout,
the JSON alone (`refine_instruction(..., layout=True)`, `REFINE`).

**What is read** (`read`): the first JSON object in what the call carried -- in a code
fence, or between its first `{` and the `}` that closes it, a trailing comma forgiven
once. A box is clamped to 0--1000, its edges put in order, and kept only with an area; a
label is read leniently (*person* is a character, *title* a text, an unknown word an
object), a text box without its words is an object, an item that says nothing is left
out. A caption alone is a layout without boxes, boxes alone describe the whole. A prompt
with no such object is no layout: the run goes on with its words, and the card says *Its
prompt was not a layout, so it ran as words.*

**What the image model is given** (`prompt_for`):

- **Krea 2:** the Spatial Layout Txt2Img's editor makes, written by that editor's own
  parser and composer (`prompt_master.krea.spatial`'s `parse` and `compose`, direct, its
  position hints on), so a layout from Conversation+ is the editor's JSON, regions and
  all.
- **MOSS-Image:** the model-facing layout OpenMOSS documents for MOSS-Image -- its guide's
  *Layout Prompts* and its `compile_prompt.py`, both Apache-2.0, read and written again
  here; nothing of eduardoabreu81's AGPL extension was read into this code. Each box in
  pixels of the run's own size, the canvas's centre as the origin, `yxyx`: a fractional
  edge enclosed -- top and left floored, bottom and right raised, each after rounding to
  nine places -- before half the canvas is taken off (`moss_box`; the guide's own example,
  [176,224,800,864] on 1536×1024, gives [-288,-592,352,32]). Written compactly, the keys
  in the guide's order: `{"summary": {"caption"}, "items": [{label, caption, text?,
  bbox}], "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}`; the background
  is said in the summary's caption (*… . Background: …*). The run's size is the call's,
  else the macro's own (`mc_plus_forge.run_size`, from its snapshot as Generate lays it
  out), else 1024 square.

Both text encoders read a prompt with its weights off (`disable_weights=True`, no
emphasis), so the JSON's brackets reach the model as written.

**The description.** A macro's Positive and Negative Literal (§20) and the roll's
`.before` and `.after` lines (§34) go into the layout's caption, word for word and in that
order -- the Positive Literal, the lines in front, the caption, the lines after, the
Negative Literal (`described`) -- never round the JSON, where they would make it no
layout.

**The run** (`mc_plus_jobs._for_forge`, `layout_for`): a layout's run hands Forge the
layout as the prompt with the Literal boxes empty, the Krea hook's three switches --
Creative Mode, Spatial Layout, Neutralize -- off for that run alone (`KREA_SWITCHES`,
`prepared(..., layout=True)`), since the layout is the prompt already, and Forge's *Remove
Comments from Prompts* off for it (`COMMENTS_OPTION` among the run's own settings), which
would read a `#` in a description as a comment and cut the JSON. The job records
`layout`, and the log says `Conversation+ macro @NAME runs a layout`. A job keeps the
switch it was made under (`bbox`): Again runs as its run ran, and Re-roll prompt -- and
every run of a count after the first -- writes in the shape the switch asks for now.

Checks: `tests/test_plus_layout.py` (MOSS-Image's boxes against the guide's own example
and the guide's rule for every edge, its layout as the guide writes it, Krea 2's as the
editor's own composer writes it, what the model wrote read leniently, the description's
order, which macros take one, what the model is asked), `tests/test_plus_layout_forge.py`
(the Krea hook's stages off for a layout alone, a run's size its snapshot's own, the ids
the hook's), `tests/test_plus_wildcards_conversation.py` (`TestARunWithBBoxOn`,
`TestTheRefinePass`) and `tests/test_plus_wildcards_page.py` (the switch, the thread it
follows, held while its answer is on its way).

### 33.1 A box for the head, body and each limb (2026-12-18)

> "Layout should store a bbox in the image notes, can you confirm? Also, for bbox prompts,
> i want the instruction given to the model to mandate a box for the head, body, and limbs
> for the bbox prompt, thats for both the notes and when i want to generate a bbox prompt."
>
> "The mandate should be conditional of course. If there are no legs in the image, there
> doesnt need to be a bbox for it"

**The rule** (`BOXES`, shown by `NOTE`, `REFINE` and `@deepvision.layout`'s question, so
one sentence reaches every place a layout is written): every person *must* have a
character item with `"person"`, numbered 1, 2 and on from the left, and one item for each
of their parts *that is in the picture*, with the same `"person"` and a `"part"` --
`PARTS`: head, body, left arm, right arm, left leg, right leg; the body is the torso, neck
to hips, and left and right are the person's own. Each part's box goes round that part
alone, inside the person's, and its caption says how that part looks and what it does. A
part that is not in the picture -- outside it, or hidden entirely -- has no box (*a
portrait cut at the chest has no leg boxes*), and nothing asks for it afterwards. With too
many people for `MAX_ITEMS` (24),
the people nearest the front get their parts first. `@deepvision.layout`'s schema has
`person` (an integer from 1) and `part` (one of `PARTS`).

**What is read** (`read`): `person` from `1`, `"1"` or `"person 1"`; `part` leniently
(*torso* the body, `left_arm` the left arm, `face` the head, an unknown word no part); a
part is a character whatever its label; a part that names no person is the only person's,
and with two or more people no part. A part missing is not a fault: it is not in the
picture. An item with neither is read as before.

**What the image model is given** (`item_words`, `drawn`): a part's box says whose part it
is in front of its caption -- *person 1's left arm: raised, holding a torch* -- and a
person's *person 1: ...*, in Krea 2's region description and MOSS-Image's item caption
alike; each person's parts are drawn right after the person, so they lie over it (Krea 2's
`z`), everything else in the order written.

**With Enhanced deep vision on** (docs/30 §9): `Session.people_parts` gives each detected
person's box and a box for each part the pose could see (`mc_spatial_pose.part_boxes`:
the head round the face's points, the body from the shoulders to the hips -- a torso's
length down when no hip was seen -- each arm and leg along its joints and on past the
wrist or ankle, half the forearm or a fifth of the shin, every box stood off its points
by a share of the torso's length, as far down as across in the picture's own proportion,
and kept inside the person's box). The question lists them (*person 1 [..] (head [..];
body [..]; left arm [..])*), and `fit_layout` puts them in: the model's person of the
same number takes the detected box, or else the nearest; each takes the number it was
found as and its parts follow it; each part found takes its box, the model's item for it
or one of its own, the largest people's first while the layout has room. A part the pose
could not see keeps the box the model gave it.

Changing `NOTE` changes a BBox thread's system prompt once, so its first reply after the
update reads the conversation again.

Checks: `tests/test_plus_layout.py` (`TestPeopleAndTheirParts`, and the rule in `NOTE` and
`REFINE`), `tests/test_deep_vision_layout.py` (the rule, the schema and the people listed
with their parts), `tests/test_spatial_formats.py` (`TestPartBoxes`: every part inside the
person, the hand and the foot past the wrist and the ankle, a part seen at fewer than two
points none, the same proportion in pixels whatever the picture's shape) and
`tests/test_spatial_tools.py` (`TestFitLayout`, and the parts a `.layout` round puts in).

## 34. @wildcard: a line of yours, drawn once a roll (2026-12-11)

> "I need the ability to specify the wildcard in my reply / prompt. I'm thinking, we need
> a new syntax, something like @wildcard ... When BBOX is off, i want the wildcard to be
> applied the saem way as now. So a batch size 3, create 3 images, with 3 different
> wildcard selections. But when BBOX is on, its just one wildcard selection as input ...
> a re-roll should mean new wildcard when bbox is on."

> "With bbox off, @wildcard.kangles than it should be treated as context for that single
> roll (regardless of batch size or seed). Just select one wildcard and insert it into
> context before the model generates its prompt. If i instead do
> @wildcard.kangles.before, or @wildcard.kangles.after, it is applied before or after the
> generated prompt."

**The names** (`mc_plus.wildcard_refs`): `@wildcard.NAME`, `@wildcard.NAME.before` and
`@wildcard.NAME.after` in a message of yours, `NAME` as `__NAME__` writes it -- the file's
place in the Wildcards folder without `.txt`, `/` between folders -- its case kept, a
sentence's full stop no part of it, up to eight a message (`MAX_WILDCARDS`). `wildcard` is
reserved, so no macro is called `wildcard` or `wildcard.anything` (`RESERVED` in both
modules). They are Conversation+'s: a thread that is not Conversation+, and that the
message does not make one (`becomes_plus`), sends `@wildcard` as typed and draws nothing.

**Drawn once, when the message is sent** (`drawn_for`, from a new seed; `draw_wildcards`
draws a line as the engine draws `__NAME__`, `mc_wildcards.Library.draw`, a line's own
wildcards included), and kept with the message (`Message.drawn`: `{name, place, line}`,
at most eight, a line at most 2,000 characters; written only when there is one). So every
prompt the thread builds reads the same line in the name's place, and the conversation
stays cached. A message kept before there were wildcards, or one whose names no longer
match the lines it kept, draws from its own words' seed (CRC-32 of its words, the numbers
a Conversation+ thread puts in front of them taken off), the same at every reading
(`_drawn_of`). A branch keeps a message's lines; an edited message draws new ones in its
branch (`_branch_from(edit=)`); Regenerate and Retry keep the message's.

**Refused at Send** when the Wildcards folder has no lines for a name, in a Conversation+
thread or one the message makes one, from Conversation+'s room as from anywhere else:
*The Wildcards folder has no lines for "@wildcard.kangle".* (`wildcard_refusal`) -- the
name quoted, so the log leaves it out.

**What the model reads** (`drawn_history`, `with_wildcards`, `wildcard_words`): each name
in its place in every prompt the thread builds, a copy only -- the thread's own messages
are never changed, and only your messages are read for names:

| In your message | The model reads |
|---|---|
| `@wildcard.kangles` | `[wildcard kangles: from a low angle]` |
| `.before` / `.after`, BBox off | `[wildcard kangles: a line of it is put in front of your prompt for you, a new one for each picture, such as: from a low angle]` |
| `.before` / `.after`, BBox on | `[wildcard kangles, put in front of your caption for you: from a low angle]` |
| a name with no lines | `[wildcard kangles: it has no lines]` |

The thread's note says what such a line is and that the model does not write it again or
contradict it (`plus_note`); it is in every Conversation+ thread's note, so it never moves
the cache's front. A macro that runs with your words as its draft -- named, pinned, fixed
-- has each bare name's line where the name stood and the placed names taken out
(`spoken`).

**At the run** (`mc_plus_jobs._for_forge`), the job's own lines (`wildcards`, given by the
reply's plan):

- **a bare name** goes nowhere of itself: the model wrote its prompt with the line;
- **`.before` / `.after`, BBox off:** a `__NAME__` in front of or after the model's prompt
  (`_tokens`), which the Wildcards engine draws for every picture -- a batch of three,
  three picks, each picture's from its own seed as Dynamic Prompts draws them. With the
  engine off (Settings → Model Chain: Wildcards, `_engine_draws`) the roll's lines go in;
- **`.before` / `.after`, BBox on:** the roll's one line, in the layout's description for a
  layout (§33), joined by commas round the words for any other macro (`_joined`);
- **a WanGP macro:** the roll's lines round its prompt, since WanGP has no wildcard engine.

**A roll draws new lines** (`redrawn`, from a new seed): Re-roll prompt (§24) and every run
of a count after the first (§27) -- each writes its prompt from the conversation with the
new lines in your message's place (`plus_request(..., draws=)`, `_sent`'s `draws`), puts
the new line in a draft where the old one stood (`redraft`), and keeps them on the job.
Again keeps its job's lines.

**The @ list** (`forge_assistant_plus.js`): `@wildcard.` offers the Wildcards folder's
names (`GET …/plus/wildcards`, at most 2,000), those that start with what follows the dot
before those that hold it, and an exact name its `.before` and `.after`; the word
`wildcard.` is offered with the macros, after them, for a query it begins. The names are
asked for again once fifteen seconds have passed (`CATALOG_FRESH_MS`), so a file added
since is offered. While the Wildcards manager is on the page (`window.mcWildcards`,
docs/29), the names end with **Wildcards…** (`wildcardManageRow`), which opens it over the
room: what is typed stays as it was, and the names are asked for again at the next
`@wildcard.`, so a file added there is offered at once. With no files yet it is the one
row, and says so.

Checks: `tests/test_plus_wildcards.py` (what a message names, a draw, what the model reads,
a macro's draft, a refused Send, the plan's lines, the switch, the note, the message's own
lines, the routes), `tests/test_plus_wildcards_conversation.py` (a message's lines through
the conversation, a run with BBox off and on, a roll, the refine pass) and
`tests/test_plus_wildcards_page.py` (the @ list's names, their order and their freshness,
and the manager's row).

## 35. Pictures with no names under them, and Threads… (2026-12-11)

> "I noticed that image in the response have their titles in beneath them, like @image.22
> for example, lets remove that. I need my view to be compact, so i cannot waste space on
> titles / name spamming."
>
> "I also need the ability to manage conversation+ threads in the conversation+ view."

### 35.1 No words under what a card made

- What a reply's card made has nothing under it, in the room, the Forge Assistant's panel
  and the WanGP studio alike (one `Cards`, one `CARD_STYLE`): the `figcaption` that said
  `@image.22` is gone (`Cards.output`). Its number, which a message names it by, is kept
  where it takes no room: the figure's `title` (what a pointer resting on it is told), the
  picture's `alt` and the video's `aria-label`.
- The row of a card's runs (§21.2, §32) had a line under each tile, *Run 2 · @image.5*. It
  is gone too: the tile's `title` and its item's `aria-label` say it (`strip`). A run that
  made nothing still says so in its own tile (*Not yet made*, *Nothing made*), and
  *Run 3 · Not yet made* is its `title` and its `aria-label`. Its place is as tall as a
  picture's: the picture and the five pixels under it, where it was the picture and a
  line of words, which made every tile of its row that much taller.
- The card's own run in the row was marked by that line's accent. It is marked by a short
  bar in the accent under its tiles now (`.strip-item.current::after`), in the five pixels
  each tile keeps under its picture for it.
- A picture attached by a hold keeps its outline in the accent and its *Attached* pill: the
  caption's accent was a third sign, and nothing relied on it alone.
- Left as they were: the badge on a message of yours (`@image.2`: what that message carries,
  and its name to the model), the @ list's names (a list to choose from), the Gallery's
  tiles (no words under them already, only ▶ and *Clip*), and every control.

### 35.2 Threads…

- **Where.** **Threads…** in the room's head, after New thread. On a narrow room Threads…,
  Gallery, Macros… and Learn go under the thread list, a little tighter than New thread so
  the four keep one line at 320 px; narrower still, their line wraps at its end rather
  than run out of the room (`.head .extras`). The thread list keeps its 140 px either way
  (§26).
- **What it lists.** The character's Conversation+ threads -- the room's bank (§19.4), and
  no other thread -- on the pop-over (`openThreads`, the sheet `plus-threads`), the starred
  first and then the newest, as the head's list has them. `GET {PREFIX}/threads` says each
  thread's `revision` now (`mc_plus_api._about`: what it compares as, or
  `None` when it cannot be read).
- **A row.** A star, drawn and never typed (the host's theme swaps an emoji in a button for
  an icon, and the button's words with it); the title, a tap on which opens the thread in
  the room and puts the list away; when the thread last changed, in LLM Studio's words
  (*today 14:05*, *yesterday*, *3 Dec*, *3 Dec 2025*), and *Open now* on the room's own;
  **Rename** and **Delete**. The room's own row has an edge of the accent too.
- **Finding.** A box over the list keeps the rows whose title holds every word typed, in
  any order and case, and stays at the top of the sheet's scroll. What is found stays found
  when the list is read again.
- **The star** is a new command of the conversation's, `set_favourite` (`{favourite}`,
  true or false). It is kept beside the chats, where LLM Studio's star is
  (`ChatStore.set_pinned`), so it asks for no revision and changes none, and a reply being
  written refuses nothing. One star is written at a time (`_FAVOURITES`): the stars are one
  file a character, and two presses close together keep both. The star is drawn as pressed
  at once, drawn back at once if refused, and the list is read again: the starred come
  first.
- **Rename** puts a box in the title's place, its words chosen to be typed over. Enter,
  Ctrl+Enter or **Save** saves it as `rename_thread`; Escape or **Cancel** puts it away and
  leaves the list open, and so does Rename on another row, whose box starts from its own
  title. An empty title cannot be saved, an unchanged one sends nothing, and an Enter that
  ends an input method's composition is the composition's. Enter's key press is taken from
  the browser: a save answered at once has put the keyboard on Rename by the time it lands,
  and it would press it.
- **Delete** asks a second press within three seconds (*Delete? Press again*), as a
  message's Delete does, and each press starts the three seconds again. It is sent as
  `delete_thread` with the title the list shows (`confirm_title`), and the row leaves the
  list at once. Deleting the thread the room is on moves the room to the thread after it in
  the list, or the one before it when it was the last, which the room then remembers as it
  remembers any of its threads it is on (`keepToBank`); with none left, the room starts a
  new thread, and the list is read again once it has. A room LLM Studio's tab moved to
  another character meanwhile is left where it is.
- **The head follows by itself.** The room's own list of threads asks nothing more: the
  store reads the room's thread again after every command it accepts (its `after`), that
  reading holds the character's threads, and the head draws them (`bankOf`) -- a new title,
  a star's new order, a thread gone.
- **Against what was read.** A rename or a delete is sent against the revision the list
  read; for the room's own thread, against the newer of that and the room's reading, since
  a reply may be written under the sheet. A thread that changed meanwhile is refused
  (*This conversation changed in another window. Your draft is safe.*, *This thread was renamed. Look again
  before deleting it.*), said in amber and so in the log, and the list is read again.
  Nothing is sent again by itself, and a refused rename keeps what was typed for another
  press. A thread whose revision could not be read is neither renamed nor deleted, in a
  sentence. An answer lost on its way says so and reads the list again; one that fails on
  its way is said, and its row let go.
- **One change a row.** While a row's change is on its way its other presses do nothing,
  said with `aria-disabled` rather than `disabled`, which would take the keyboard off the
  control it was on; its title box is read-only. The keyboard goes to the control of the row
  just pressed, back to the one it was on when the list is drawn again (a box's caret
  kept), and to the row now in its place when its own has gone, else to the find box.
- **Nothing held open.** One request with a deadline when the list opens and after each
  change, nothing on a clock. An answer to an earlier reading that lands after a later one,
  or after the list is put away, is not drawn and says nothing. **Threads…** while the list
  is up brings nothing new; put away and opened again, it is read afresh. With no character
  chosen it says so on the room's line and opens nothing.

### 35.3 Checks

- `tests/test_plus_threads_page.py` (Chromium, 38): the list, its order, stars and lines,
  the room's own; no time, no threads; a time today to the minute; finding, and found again
  after a reading; a tap; Threads… again; *Loading…*; no character; an earlier reading
  landing late; another character; the star on and off, while on its way, refused (drawn
  back while the list's reading is held); Rename in place, the keyboard and the caret,
  Rename on another row, the room's newer reading and the list's, Escape and Cancel, empty
  and unchanged titles, Ctrl+Enter and a composing Enter, a title on its way, a thread
  renamed that leaves the list, an older file's fingerprint, a stale rename; Delete's second
  press and its lapse, a title renamed since, the room's thread and the last one (the new
  thread listed once it is made), a room moved meanwhile, the row gone at once; the head
  following a rename, a star and a delete with no listing of its own; no revision; lost,
  failed and late answers; the find box's place and the accent's marks. Its stand-in of
  the store reads the room's thread again after a command it accepts, as the store does.
- `tests/test_conversation_service.py`'s `TestFavourites` (6): a star on and off against
  no revision and changing none, while a reply is claimed, true or false, a thread that is
  gone, two presses together, and a save that fails with no path in the log.
- `tests/test_plus_banks.py` (2): the listing's revision, and a rename and a delete against
  it; a thread that cannot be read lists none.
- The caption's tests translated, not deleted: `tests/test_plus_page.py`,
  `tests/test_plus_cards_page.py`, `tests/test_plus_versions_page.py` (a video's
  `aria-label` too), `tests/test_plus_attach_page.py` (the row's labels and titles, the room
  under each tile and the bar), `tests/test_plus_batch_page.py` and
  `tests/test_plus_row_first_page.py` (an empty tile's title, `aria-label` and height); the
  head in `tests/test_plus_learn_page.py`, at 320, 270 and 760 px; the guide's new labels
  in `tests/test_plus_guide.py`.

Mutations: 14 of the server's half, each failing a test. 119 of the page's in a first run,
105 failing a test; of the other 14, six failed one once a check was written or tightened
for each -- an empty tile's `aria-label` and its height, the head's line wrapping at
270 px, Rename on another row, a refused star drawn back while the list's reading is
held, minutes in two figures -- and eight took out code that changed nothing, which was
taken out: two fallbacks for the keyboard no path reaches, the typed words kept a second
time, the room's own reading of its list after each change (three), the room's bank told
of a delete, and the deleted thread's successor remembered by the sheet. Four more each
fail a test: the list not read again after a delete, or read before the room has its new
thread (once the stand-in made the thread when the command's answer came), and the head's
own `bankOf` and `renderHead` keyed as if the snapshot's list were not its source.

### 35.4 Not run here, and what to look at first

Run in Chromium against stand-ins of the conversation's commands, never on the user's
machine or in LibreWolf. If a star, a rename or a delete does nothing there, the sheet's
amber line says why, and the same words are in `model_chain.log`. A star that is kept
but does not move its thread up is LLM Studio's own file beside the chats
(`.pins.json`), which LLM Studio's Favourites read too.

## 36. Every call a reply writes runs (2026-12-11)

> "I noticed that i cannot get the image LLM to create more than 4 image request in one
> response? ... I told the LLM to create me 5 images of a dog in different environments,
> but it ran the image creation only for 4? I need it to run however many i told it to!"

Since §4 a reply's calls were read four at most (`mc_plus.MAX_CALLS`): the parser stopped
at the fourth, so a fifth call was saved in the reply as written and never ran, and a
macro your message named was not called at all once the reply had four. Nothing said so:
not the card, not the log. The cap is gone. `calls` reads every call in the order it was
written, `settle` calls a named or pinned macro whatever the reply already calls, and each
call is a job of its own as before. What bounds a reply's calls now is the reply itself --
its tokens (Generation → Reply tokens) -- and **Cancel** on a card.

Checks: `tests/test_plus.py` (twelve calls read in order, each where it was written; a
named macro called after four the reply wrote) and `tests/test_plus_conversation.py` (a
reply asked for six dogs leaves six jobs). Put back, the cap fails all three.

## 37. @object: a file of yours, read once (2026-12-11)

> "let's create a new @object ... to a folder directory on my computer ... I'm actually
> referencing something. So its placement within my prompt matters"; "We need the real
> name and extension for objects"; "just text, picture, and videos"; "objects should
> always require the extra time when i put them in my prompt. Following messages should
> not waste round with my previous prompts objects"; "the model should not search!";
> "it should fail gracefully with messaging"; "If a macro from an object tries to recall
> a LoRa or a model checkpoint that doesn't exist, I should get an error."

### 37.1 The folder and its names

`mc_plus_objects`. The folder is Settings → *Model Chain: Objects*'s *Objects folder*
(`model_chain_objects_folder`): empty, the `objects` folder in this extension's own
folder, which the repository holds with its README alone (`.gitignore` keeps the rest
out, and `listing` leaves that README out of the default folder's files); a relative
path is taken inside the extension's folder. Three switches, *Text files*, *Pictures*
and *Videos* (on), and a slider, *Most of the context window one message's objects may
take (%)* (`model_chain_objects_share`, 25, held to its range).

`listing` walks the folder for every file -- hidden files and folders left out, eight
folders deep, 5,000 at most, a name with `/` between folders -- and is kept two seconds
(`fresh` asks again). `path_of` answers only a name the listing holds whose file
resolves inside the folder, so neither `../x` nor a link to a file outside is ever read.

A message names a file by its whole name after `@object.` (`references`): the longest
name of the folder's that the words begin with, case ignored, that ends where a name can
end -- a space, a mark, Markdown's `` ` `` and `*`, or a full stop that ends a sentence
-- so `@object.manual.txtx` is unknown rather than `manual.txt` and an `x`. `@object.`
or `@object.info` with nothing after it is unfinished; `@object.wildcard.` is left to
the wildcards (§37.5); a word the folder does not hold is unknown. Kinds by extension
(`kind_of`): text (`.txt`, `.md`, `.json`, `.csv`, code and the like, never `.pdf`),
pictures (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`), videos (`.mp4`, `.webm`, `.mkv`,
`.mov`, `.avi`, `.m4v`, `.gif`).

### 37.2 Read at Send, once

`mc_llm_conversation_ops._objects_planned`, before anything is stored, only in a thread
that is Conversation+ or that this message makes one (elsewhere a message goes as
typed): `plan` reads every object the message names -- a text file's words (UTF-8 with
its mark or without, UTF-16 with its mark as Windows' Notepad saves "Unicode", else
Windows' code page; 8 MB at most; a NUL in its first 8 KiB is no text), counted by the
running server's tokenizer, a picture's bytes, a video probed and its first 20 seconds
cut as a clip -- and refuses, in a sentence, the message that cannot go (§37.6). A text
object's words are kept under their digest (`keep_text`) as they were sent; the
message keeps, beside its words, what each object was (`Message.objects`: kind, name,
as written, its digest and tokens, the record its picture or video is kept under, its
macro and what the model was told of it). A picture or a video is the message's own,
numbered as one (`found_of`).

Every prompt the thread builds reads the history through `as_sent`: your last message
with each object in its place -- *[object 1: manual.txt, a text file: its words follow
this message]* -- and, after its words, each text object's words and each macro's
account, for the reply to that message alone; every earlier message with a line in each
object's place (*[object manual.txt: a text file the user showed you earlier, read once;
to read it again the user names it again]*) and its objects' pictures left out. The
thread's own messages are never changed; a copy is marked so a second reading changes
nothing. The read ahead after a reply reads the last message as an earlier one
(`spent`), so the next prompt begins with what will be sent. Named again, a file is read
again, as it is then.

### 37.3 What the model is told

`mc_plus_objects.NOTE`, in every Conversation+ prompt after the macros (`plus_note`),
the same in each so llama-server's cache of one serves the next: what `@object.FILE`
hands it and for how long, that it cannot list, search or open objects or read one
again, what `@object.info.FILE` and `@object.wildcard.FILE.txt` are, and that a bare
`@object` is a reference the user did not finish. Nothing lists the folder to the model;
the room's @ list is the user's.

### 37.4 @object.info: the settings as a macro

`info_macro` makes a macro for the thread (`macros.temporary`: never in the user's
list, the model writing its prompt, nothing ticked, an id beginning `o`), named
`object.info.` and the file's name in lower case with a `-` for anything a macro's name
does not take (`macro_name`), and kept in `plus-object-macros.json` by thread: named
again it keeps its id, so a card's Again runs the settings read last; a branch carries
them, a deleted thread forgets them (`carry`, `forget`, from `mc_plus`'s). A reply calls
it by name though no list names it (`mc_plus.settle`'s `extra`); a job finds it by name
(`mc_plus_jobs._object_macro`) and by its id (`mc_plus_macros.get`).

**A Forge picture**: its infotext read as Send to txt2img reads it -- Forge's
`parse_generation_parameters`, then every extension's paste hook, this one's last, which
puts the prompt back as typed (docs/29 §8) -- and its last line read as written
(`raw_pairs`), because Forge's reading drops a VAE/TE module it does not have. The
checkpoint by its name, else its hash (`_checkpoint`); every `Module N` against Forge's
module list by its name with or without its extension (`_modules`); the family by the
checkpoint file's header, else, for a header that says nothing (a GGUF), the loaded
model's when it is that checkpoint, else a word in its name -- MOSS-Image or Krea 2
alone (`family_of`). Txt2Img's, unless the picture was an Img2Img edit (a *Denoising
strength* with no Hires. fix keys), the tab's Generate found as for a snapshot
(`mc_plus_forge.wired`); Generate's values from the infotext (`frozen_from`), its LoRAs
looked up in Forge's LoRA folders after one rescan (`missing_loras`), the Settings
page's infotext settings at the picture's values (`options_now`, each read as its own
kind), the reference settings, and the prompt's wildcards moved to the Negative Literal
to be drawn again (`take_wildcards`). A Txt2Img one may be given a picture, which
ImageStitch takes as a reference. The model is told where it was made, its prompt as
typed, its wildcards, its literal, its LoRAs and how to call it. (Since §55 it is told
where it was made, its prompt as typed and how to call it, and any other setting only
with a message that asks about it; called with no prompt, it runs its own.)

**A WanGP video** (or a picture with no Forge infotext): Mini Paint NEO's
`snapshot_of_file(path)` (bridge 1.23.0) reads it with WanGP's own reader over the
file's model's defaults and answers a snapshot's keys; a family other than MiniMax H3,
LTX 2.3 or LTX 2.5 is refused, and a refusal of Mini Paint's is said in its own words.

**Missing things are errors.** At Send a checkpoint, VAE/TE module or LoRA the picture
names that this Forge does not have refuses the message, naming it (four LoRAs named,
then *and N more*); a WanGP LoRA its folder lacks is Mini Paint's
`SETTINGS_LORA_MISSING`. At a run, before Forge is asked anything, `run_refusal` asks
again of a Forge macro of an object: a checkpoint, module or LoRA gone since fails the
job with the same sentence, *now* at its end.

**Asked for, as a saved macro is.** A message naming `@object.info.FILE` asks for that
macro: `mc_plus.decide` reads the thread's macros of the objects the message names
(`_object_macros_named`) and treats them as the saved macros it names -- *mentioned*,
so a reply that did not call one is given its call with your words as its draft and the
refine pass writes its prompt; *named*, so its call runs at once whatever Ask first
says, the model is told how to prompt it, and no check question follows a reply that
called nothing; and ahead of the thread's pin. Every run has a new seed: the user's
word was "My goal is not to recreate the exact image or video, but to get something
like it if i want."

### 37.5 @object.wildcard

`@object.wildcard.FILE.txt` is a line of the Wildcards folder's `FILE.txt`, read by
`mc_plus.wildcard_refs` as a bare `@wildcard.FILE` is (§34): drawn once a roll where it
stands, given to the model in its place.

### 37.6 Refused at Send

Each in a sentence, in amber on the page and in the log, the message left in its box:
a name the folder does not hold (or no folder), a file of no kind, a kind switched off,
`@object.info` of a text file, a picture or video for a model that sees none, more than
eight pictures in one message, a text file too large or not text, a picture this machine cannot open, a video it
cannot read or cut, and objects that together take more than their share of the context
window, each one's size said. A clip cut for a message refused after it is let go of.
A video goes alone, as any message's does.

### 37.7 The page

The room's @ list (`objectMatches`): for `@`, `@o` and `@obj` the word `@object.`; after
it the folder's files of a kind switched on, by their whole names -- those that start
with what is typed, then those that hold it, eight at most -- a picture and a video with
a small copy of itself (`GET …/plus/objects/picture?name=`, from `mc_plus_api.object_picture`:
a JPEG kept by the file's size and time, only for a file the listing holds), and the
words `@object.info.` (only with a picture or video in the folder) and
`@object.wildcard.`, which go on without a space. After `@object.info.` the pictures and
videos; after `@object.wildcard.` the Wildcards folder's files by their file names. The
folder is asked for when the list needs it and not again for a while (one request at a
time, a failure marked so it is not asked again at once), and `@object.wildcard.` asks
nothing of it. A Send refused over an object keeps the message and says why.

### 37.8 The log

A message's objects are counted by kind (*sent with 2 object(s): text, image and its
settings*), never named. A macro of an object is named by the user's file, so wherever a
log line would name a macro it says `@object.info` for one (`mc_plus.logged`): a reply's
calls and their notes, a job's lines, a named macro that turned a thread on, the check's
choice, the prompt a picture brings. The sentences of the refusals quote the file's name
between double quotation marks, which the page's log line leaves out (docs/07 §55).

### 37.9 Checks

`tests/test_plus_objects.py` (122): the settings, the folder and its listing, names as
written, reading and its refusals, the share, reading once, the note, `@object.info`
for Forge and WanGP, its refusals at Send and at a run, the thread's macros, `decide`,
the list's route, and a log that names no file. `tests/test_plus_objects_conversation.py`
(15): the real conversation service, store and job runner -- the words with their
message and a line after, a picture as the message's own, refusals kept in the box, a
clip let go of, a macro of a picture's settings called, run and failed with its reason,
and run with your words when the reply did not call it. `tests/test_plus_objects_page.py`
(16): the room in Chromium. `tests/test_plus_guide.py`: Learn's *Objects in your
message* and its question, in the words the code uses.

Every check was put to the mutation that must break it: 103 on the server's side
(`mc_plus_objects`, where it joins `mc_plus`, `mc_plus_jobs`, `mc_plus_macros`,
`mc_plus_api` and the conversation, and the log), 25 on the page's, and 5 on the guide's,
each failing a test -- 20, 6 and 2 only once a test was written or made exact for each.
Three of them found defects: a text file saved by Notepad as "Unicode" refused as not
text (the NUL check ran before the UTF-16 reading); a named `@object.info` macro the
reply did not call never ran, the model asked the check question instead (it was
*named* in `decide` but neither *mentioned* nor among its records); and a macro of an
object put the user's file name in a dozen log lines.

### 37.10 Not run here, and what to look at first

Not run on the user's machine, against a real Forge or WanGP, or with llama-server
reading an object. If `@object.info` of a picture is refused as holding no settings, the
picture's PNG Info is the first thing to look at: a Forge infotext with *Steps* in it is
what is read. If a named file is unknown, Settings → *Model Chain: Objects* names the
folder, and the @ list shows what it holds. If the model seems not to see a file, the
log's *Conversation+ message sent with N object(s)* line says whether it went.


## 38. @forge.lora: a Forge LoRA added to a macro for the thread (2026-12-11)

> "So lets say i have a macro @krea.realism I should be to specify lora for it by
> @forge.lora. That should render a list of lora just like the othe drop down. As i begin
> to type, it should work the same as the extra networks search, render the results list
> in real time. Once i select a lora, it should be applied at default weight, or i can
> extra the model to apply a weight of my choice"; "create an image with @krea.photo with
> @forge.lora.realism.safetensor @-0.5 strength"; "This should remain applied just that
> same way to the macro, until i decide to name the macro again by name in the
> conversation"; and, asked, "Lets go with lora preferred" and "Yes but only if last was
> compatible. I cannot load a krea lora for moss for instance."

### 38.1 How a message names one

`mc_plus_loras.references`: `@forge.lora.` and a LoRA's name -- its file name with or
without its extension, Forge's alias for it, or the beginning only one file has
(`resolve`, "realism.safetensor" naming `realism.safetensors`) -- or the name in quotes
before its extension where it holds a space (`@forge.lora."photo real".safetensors`; the
quotes are no part of the name). A folder before the name is the file's own, which Forge
does not tell LoRAs apart by. A mark that ends a sentence after the name is no part of it,
and no strength follows it. The strength is `@` and a number right after the name, a space
or none between (`@-0.5`, `@0.8`); without one the LoRA gets its card's *Preferred weight*
(Forge's user metadata, `preferred weight`, where it is not 0), else `DEFAULT_WEIGHT`, 0.5.
`@forge.lora` with no name is unfinished.

### 38.2 Read at Send

`mc_llm_conversation_ops._loras_planned`, only in a thread that is Conversation+ or that
this message makes one (elsewhere a message goes as typed), after its objects are read:
`mc_plus_loras.plan` resolves every LoRA against Forge's registry (`networks.available_networks`,
through `mc_lora_viewer.forge_networks`) and goes to the macros it names (`targets_for`):
the message's own (`mc_plus.mentions` of its words without the LoRAs, and the macro of
every object it names: `@object.info` and `@object.info.attach`); else the thread's pin
when that is a Forge macro; else the Forge macro the thread ran last (`last_forge`, the
thread's newest job of one). Refused, in a sentence, with the message kept in its box: a
LoRA Forge does not have, one with no name, a strength outside -10 to 10, more than 12 in
one message (`MAX_PER_MESSAGE`), only WanGP macros named, no Forge macro to go to, and a
LoRA whose model is not the macro's: *"realism.safetensors" is a Krea 2 LoRA, and
@moss.cat makes its pictures with MOSS-Image, which cannot load it.* The LoRA's model is
read (`family_of`) from its card's *SD version*, yours to set; then the UI Preset whose
LoRA folders alone hold it (LoRA Details' presets, docs/26); then the base model its file's
metadata names; and, for one a message names, LoRA Details' library and the names of the
tensors in its file. A LoRA nothing names is let through (`compatible`; since §57 `misfit`,
which reads the folders the macro's UI Preset shows too).

The message keeps what it added (`Message.loras`: `{name, file, weight, macro, macro_id}`
each, read back only with a name, a macro's id and a strength from -10 to 10, 24 at most;
a branch keeps them with the message).

### 38.3 For the thread, until the macro is named again

`layer(key, history)`: the LoRAs the thread's messages add to each Forge macro, in the
order first added, a LoRA added again taking its new strength where it stands (`same`:
the same file as Forge resolves each name, else the same name). A message that names the
macro -- a saved macro by its name, a macro of an object by `@object.info` or
`@object.info.attach` -- starts that macro's list again before adding its own ("lets try
again with @krea.photo"). `@NAME.update` spends everything before it (§39).

A Forge job keeps the thread's layer for its macro as it was when the job was made
(`thread_loras`), and its run uses the macro's own LoRAs with it put in (`merged`: a LoRA
the macro has takes the added strength where it stands; one it has not goes at the end),
kept with the job as it runs (`ran_loras`). Again, a re-roll and a count's runs keep the
job's layer and write their own `ran_loras`. A card says *LoRAs from this conversation: realism.safetensors -0.5
· detail.safetensors 0.8*.

### 38.4 What the model reads

Every prompt the thread builds reads each `@forge.lora` of your messages in its place as
what it did (`as_sent`): *[LoRA realism.safetensors at -0.5, added to @krea.photo for this
conversation]*. The thread's system prompt says once what such a line is, and never to
write a LoRA or a `<lora:...>` tag in a call (`NOTE`, after the objects' note, the same in
every prompt so llama-server's cache of one serves the next). A macro's draft from your
words leaves the LoRA references out (`mc_plus.your_words`).

### 38.5 The page

The room's @ list (`loraMatches`): for `@`, `@f` and `@forge.l` the word `@forge.lora.`,
which goes on without a space; after it Forge's LoRAs -- since §57 only those the macros
the message goes to can load, asked for with the message (`POST …/plus/loras`) -- from
`mc_plus_loras.listing`: each file's name, the folder it is in under the LoRA folder
holding it -- never a path on the machine -- its *Preferred weight* and its model), the
names that start with what was typed, then those that hold it, then those whose folder
does, 24 at most, a typed quote left out of the search. Each row has its picture (`GET
…/plus/loras/picture?name=`: a JPEG at most 128 pixels a side made of the picture Forge's
card shows, else LoRA Details' first image, kept by the source's size and time; fetched
with the conversation's key, kept by the page while it lives, drawn at once at the next
key) or its initials, its folder, its model and the strength it would get. A choice goes
in by its whole file name, in quotes before its extension where the name has a space
(`written`). An `@` typed after a LoRA offers that strength first (`strengthRow`), only
while nothing is typed after the `@` and not after a name that ended a sentence. The list
is asked for when it is needed and not again for 15 seconds; one that cannot be had says
so (*Forge's LoRAs could not be listed.*), as do a Forge with none and a search with no
match, and a note offers nothing to choose: Enter sends.

## 39. @NAME.update: a macro saved from the conversation (2026-12-11)

> "this should also allow me to update the macro from the conversation ... If i type
> "@krea.photo.update" that should update the macro to the last run. In this scenario, 4
> lora values added to or overwriting existing lora values"; and, asked, "Yes, just the
> lora. The confirmation message should just show up as a quick status where other LLM
> status are in our chat at the bottom status area".

`@krea.photo.update` alone in a message -- commas, semicolons and full stops between two
of them aside -- is no message: the page saves each macro it names and sends nothing to
the model. The store reads it as the server does (`NS.onlyUpdates` and `NS.updateNames`
in `forge_assistant_store.js`, held to `mc_plus_loras.update_names` and `only_updates` by
`tests/test_plus_loras_js.py`), saves the macros one after another (`saveUpdates`, `POST
…/plus/loras/save`, `mc_plus_api.lora_save`) and empties the draft when every one saved,
unless something newer was typed meanwhile (`submitUpdates`). What each answered is the
status line's (*@krea.photo keeps 3 LoRAs now: base 1, realism -0.5, detail 0.8.*), in
amber and in the log where one was refused. The panel's Send, the WanGP studio's and the
room's all go through it; a second press while it saves does nothing.

`mc_plus_loras.save_last_run`: the LoRAs the macro's newest run in this thread used
(`mc_plus_jobs.last_run`'s `loras`, from `ran_loras`; since §51 the whole run); for a macro that has not run here, its
own with what the thread adds to it put in; refused when it has neither (*@krea.photo has
not run in this conversation and has no LoRAs from it, so there is nothing to save.*), for
a WanGP macro, for a macro of an object (the thread's alone). Saved, the
thread's additions to it are spent (`mc_plus.clear_loras`: how many messages of yours there
were and the newest one's digest, kept with the thread's switches), so the next run is the
macro as saved.

A name that is no macro's is words: the route answers 404 `unknown_macro`, the page sends
the message as typed, and "the @weather.update is sunny" reaches the model. A message with
`@NAME.update` among other words is refused at Send (`_update_refusal`, a Send or an edit of
a message, in a Conversation+ thread and for names that are macros only), because a message
cannot both save a macro and be answered.

## 40. @object.info.attach: a picture or video attached in the thread (2026-12-11)

> "If i attach an image that has png info, or content for wan2gp, it should be treated like
> an object. @object.info.attach should be a way reference my attachments which have info.
> This should not cause any of the information to be attached twice! the
> @object.info.attach becomes the only copy. So i should be able to say "show me the prompt
> from @object.info.attach.someimage.png""; and, asked, "This is only for attachments from
> the conversation. SO anything i attached in that message thread shows up."

**Read as it arrives.** The copy of a picture the thread keeps is made again without its
metadata, so its settings are read from the bytes as they arrive
(`mc_llm_attachment_staging`: `info`, `info_text`, from `mc_plus_attached.settings_of_picture`):
Forge's infotext from a PNG's `parameters`, a JPEG's or WebP's EXIF UserComment (`UNICODE`
in either byte order, or `ASCII`) or a JPEG's comment -- a parameter line with its *Steps*
-- and WanGP's settings, a JSON object whose `type` names WanGP, from a PNG's `comment`;
WanGP's is looked for first, since its prompt may read like Forge's. A clip's are read from
the whole video's container before it is let go of (`mc_llm_video_api.cut`,
`settings_of_video`). The page is told only which (`info`: `forge`, `wangp` or none).

**Kept once.** Sent, a message keeps, beside each picture, which settings it carried and
the file they are kept in (`Message.infos`: `{record, name, kind, settings, file}`, 8 at
most): `mc_plus_attached.keep` writes Forge's infotext as text and WanGP's settings in a
picture of one pixel, in the comment WanGP writes, so WanGP's own reader reads it --
each by its digest, once, in `plus-attached` beside Conversation+'s state. Only a name of
that shape is ever read back (`path_of`).

**Named.** `@object.info.attach.NAME` (`mc_plus_attached.references`): the longest name of
the thread's attachments the words begin with, case ignored, ending where a name can end,
or a name in quotes before its extension -- among this message's uploads first, then the
earlier messages of yours, newest first (`candidates`; a reply's pictures are not yours).
It is `@object.info` for that attachment (§37.4), its macro `object.info.attach.NAME`, and
the attachment's picture is not sent again: one on this message is the message's own
picture, once; an earlier one stays where the thread's picture rules have it, and the model
is told which (*[object 1: photo.png, the picture @image.1 the user attached earlier; its
settings are the macro object.info.attach.photo.png, below]*). Named twice, it is read
once. Refused at Send, in the page's words: no name, a name the thread has not, and one
with no settings (*"photo.png" holds no settings it was made with, so @object.info.attach
cannot read any.*), with `@object.info`'s refusals for a checkpoint, module or LoRA this
Forge or WanGP lacks.

**The page.** After `@object.info.`, the room offers `@object.info.attach.` when the thread
has attachments, then what you attached (`GET …/plus/attached`, `mc_plus_attached.listing`,
and the draft's own first, a name once; a picture held from the thread is the thread's,
not an attachment), each with a small copy -- a video's first frame -- and what it holds
(*Its Forge settings*, *Its WanGP settings*, *Holds no settings*, *Still uploading*). The
thread's list is asked for again a while after, and for each thread.

## 41. A picture or a video pasted into the box (2026-12-11)

> "Also, i need the ability to copy and paste files into the reply box if they have
> accepted file types."

`NS.pastedFiles` (`forge_assistant.js`) reads a paste for every send box: the files of
its items, else its `files`; the pictures the server takes (PNG, JPEG, WebP) and, where
the box takes videos, a video; nothing else is taken, and a paste of words alone is the
box's own. When there are files, the paste is cancelled and its words put back at the
caret -- unless they are only the files' own names or paths, which a file manager pastes
beside a copied file (a `file:` address read as its path) -- with an input event, so the
draft keeps them. A picture with the name every pasted picture has (`image.png`) or none
is named by the time it came (`pasted-143502.png`, `-2` and on for more in one paste), so
`@object.info.attach` can tell one from the next. The panel hands what it took to its
paperclip (`pickFiles`), the WanGP studio and the room to theirs, into their own draft;
LLM Studio's send box hands a picture to its chip's Gradio input (a `DataTransfer` set on
the input and its `change` sent, which Gradio's upload hears) and a video to the trimmer,
the edit row a picture only, and says when more than one picture came that the first went,
and when a video came with pictures that the video alone was taken, as the panel says it. A
video keeps the name it came with, none included: the trimmer names a nameless one.

## 42. Checks, mutations, and what to look at first

`tests/test_plus_loras.py` (80), `tests/test_plus_loras_conversation.py` (23),
`tests/test_plus_attached.py` (52), `tests/test_plus_loras_js.py` (62, node),
`tests/test_plus_loras_page.py` (36, Chromium), `tests/test_llm_studio_paste_js.py` (13,
node), the live paste on a real Gradio 4.40 page on both bundles
(`tests/test_llm_studio_paste_live.py`, which skips without `MC_GRADIO_PYTHON`: a picture
pasted through headless Chromium's own clipboard arrives as a trusted paste named
`image.png`), one more in `tests/test_llm_video_api.py`, and four in
`tests/test_plus_guide.py` for Learn's sections *LoRAs in your message*, *Saving LoRAs into a
macro*, *Pasting into the box* and *Settings of a picture you attached*, and its question
*@krea.photo.update saved nothing* (2026-12-12: "make sure you have sections in the learn
guides for all this"; the guide may run to 3,300 words for them). Twelve mutations of the
guide and of the sentences it quotes from the code each fail one.

Every check was put to the mutation that must break it: 120 on the server's side, each
failing a test -- 34 only once a test was written for each, and two that changed nothing
had their code taken out (a flag that marked a name cut at a sentence's end, which the mark
left in place already stops a strength after, and a second reading that kept LoRA
references out of the macros a message names, which `MENTION` never matches) -- and 123
on the page's, each failing a test but three, which took out code that changed nothing and
was removed: a trailing slash cut off a pasted path (no file manager writes one), the
settings an attachment carried withheld until it was uploaded (an attachment uploading is
said to be uploading first), and LLM Studio's paste read only in a text area (Gradio draws
a one-line box as an input, which the box's own test already holds). Eleven failed one only
once a test was written for each -- among them an update put in the box by a script, an
update whose save failed on its way and the press after it, a paste before the
conversation is drawn, and another thread's attachments while this one's are asked for --
and one found a fault: a video pasted with no name was named `pasted-….png`, now left to
the trimmer, which names it.

Not run on the user's machine, against a real Forge's LoRAs or with llama-server reading
the lines. If a LoRA is refused as another model's, its card's *SD version* (Forge's
Edit Metadata) is the first thing to look at; if `@object.info.attach` says a picture holds
no settings, the picture's PNG Info (a picture saved by another tool may carry none); if a
paste does nothing, whether the box took the focus.

## 43. Learn's conversation: the character, asked about Conversation+ (2026-12-12)

> "the learn guide should have a special mode where its content is loaded by the LLM soi can
> talk with the LLM about it ... I expect for the Learn guides to be very detailed"
> (2026-12-11); then "I do not want @learn to be an option. Also, rather than writing to
> disk, can we just go to system RAM? If I understand correctly, Qwen4 cache is less than 1
> GB, and I have plenty on my system RAM"; "I liked your proposal about having a highly
> detailed guide that the LLM can read and a simple one for me, the human"; and "The learn
> chat should be in the character from the conversation that is currently set."

### 43.1 Ask about this

Learn's sheet, opened from the room (the head's **Learn**, or the banner's), has **Ask about
this** at its foot (`openLearn(room)`, the sheet's `start` row, `mc-plus-learn-ask`). It puts
the sheet away and the room on the character's Learn conversation (`Plus.enterLearn`, `POST
…/plus/learn` with `{character}`, `mc_plus_api.learn`, `mc_plus_learn.open_for`), made empty
the first time. Until LLM Studio's Conversation has a character it is disabled, its title
saying so, and it is not drawn while the room is on Learn's conversation already. Nothing
else reaches it: there is no `@learn`, at the user's word, and a character LLM Studio does
not have is refused (409, *Choose who you are talking to in LLM Studio's Conversation
first.*).

### 43.2 One a character, in no list

It is the thread `.learn` in the character's own chats folder (`.learn.json`,
`mc_plus_learn.LEARN_ID`). A file whose name starts with a dot is the folder's own record to
every list of threads (`ChatStore.listing`), so no list shows it: LLM Studio's, the Forge
Assistant panel's, the WanGP studio's, Conversation+'s bank and Threads…, and the Gallery.
It is never deleted (`_delete_thread` refuses: *Learn's conversation is emptied with Start
over, not deleted.*), because a deleted thread's id is never made again, and it never
branches (`_branch_from` refuses: *Learn's conversation does not branch. Ask again here
instead.*). The room offers what keeps it whole: **Retry** and **Continue** on its newest
reply, written again or carried on in place, and **Copy**, **Delete** and **Delete from
here** on every message.

### 43.3 What the character is told

The character's system prompt as in any of its threads -- its own or its override, in its
own voice -- and after it `mc_plus_learn.note`, in the place a Conversation+ thread's list of
macros takes (`_plus_note`, through `_window_extra`):

- **What this conversation is for** (`INTRO`): answer as yourself, from the guide below; keep
  every label, syntax, number and limit as the guide gives it, and say so when it does not;
  nothing written here makes anything, and an @ name here is a word to talk about.
- **The detailed reference** (`guides/conversation-plus-reference.md`, `REFERENCE_FILE`),
  read at every question, so an edit shows at the next (§43.8).
- **The user's macros**, last, one line each by name (`macros_block`, `_macro_line`): the
  model, the kind, how it reads a picture, where it runs, what it is for, whether the model
  writes its prompt or it runs its own, its size, its LoRAs and their strengths, a Forge
  macro's literals cut at 160 characters (`LITERAL_WORDS`), its reference setting, and the
  settings the model may change. Never a macro's guide, which only that macro's own runs
  need.

The macros go last so a macro made, changed or deleted reads again only their lines and
what follows them: the guide's tokens stay in the cache from one question to the next. Its
emotion, Injection, Start reply with and generation settings are a thread's own, at their
defaults: the room sets none of them, and the views that could never show the thread.

### 43.4 Nothing acts in it

It is never a Conversation+ thread: `mc_plus.is_plus`, `adopt` and `becomes_plus` answer no
for it, and `set_state` refuses (*Learn's conversation runs no macros: go back to your thread
to make something.*). So no reply's call is read, no macro runs, and the check after a reply
that called nothing (§14) is never asked. A message is words:

- an upload or a held picture is refused at Send (`_plan_send`: *Learn's conversation takes
  words only. Ask in words, or go back to your thread to send a picture or a video.*);
- `@image.N`, `@video.N`, `@object.…`, `@wildcard.…` and `@forge.lora.…` read and attach
  nothing (`_named_all` is not asked), and `@NAME.update` is a question about it, never a
  save (the room sends it as words, `Plus.send`).

In the room, Learn's conversation opens no @ list (`updateAt`; the media list's `quiet`
option, `Plus.quietMedia`); a picture or a video pasted into its box is not taken, and the
status line says so in the same words (`Plus.paste`); and the paperclip, the bar's switches,
the banner, the thread list and New thread are put away (`renderLearn`). Its placeholder is
*Ask Ada about Conversation+…*.

### 43.5 Back, and Start over

The Learn bar stands where the bar's switches were: **Learn**, *Ada answers from
Conversation+'s detailed guide. Nothing is made here.*, **‹ Back to <the thread's title>**
and **Start over**.

- **Back** puts the room on the thread **Ask about this** was pressed on (`learnBack`, kept
  while the page lives). After a reload, or for another character, it is the thread the room
  keeps for the character (`keepToBank`), and the label reads *‹ Back to your thread*.
- **Start over** deletes every message on a second press within three seconds (*Start over?
  Press again*), against the revision on screen (`delete_from` on the first message, with
  `confirm_count`), and says *Started over.* It is disabled while a reply is written and
  while there is nothing to delete.

The room stays on Learn's conversation through every redraw until Back, another thread or
another character (`keepToBank` leaves it alone). A reload starts the room on the bank again.

### 43.6 Never on disk; the thread comes back from RAM

A Learn reply's slot is never written to disk (`ChatRequest.saved` is false for it, from
`_capture`, `_thread_request` and `_cache_request`, and `mc_llm_sessions` then asks llama-server
`save: False`; the cache update does too). What brings the user's own thread back after a
question is llama-server's own copy of it in system RAM, which b13007 makes when a request
takes the slot a conversation was on (docs/07 §74, at the user's word). After every reply
the log says how much of its prompt came from llama-server's cache, so a return to the
thread can be read off the log. Since §56 Learn runs on a start of its own, which the
model's own server makes way for: the thread comes back from its own saved cache when the
model's own starts again, and Learn's start keeps nothing once Learn closes.

### 43.7 The fit

Every question is weighed before it is sent (`_learn_refusal`): the character's system
prompt with the note -- the guide and the macros -- the question, and the room the thread
keeps for its reply, against the context the model runs with. When they need more, the
question is refused at Send and stays in the box (`refusal_for_fit`): *Learn's guide and
your question need about 26,000 tokens, and the model is running with 16,384. Give it a
larger context in Setup, then ask again.* The earlier messages are the window's, as in any
thread: it keeps what fits. Counted by the running server's own tokenizer where it can be,
else estimated, which the log says.

**Not built: a context raised for Learn alone** (2026-12-11: "If we had to change the
context window size just to enter this mode, I'm totally fine with that. Just making it
temporary until I exit the mode."). A raise is a restart of llama-server at another size,
and another back: the user's thread is read again whole after it, and on a card WanGP
shares the placement is weighed again. The refusal says what to do instead, and the fit
already knows the size Learn needs, which a raise would start from.

Built in §56, as a start of its own at Learn's size rather than a raise of the model's own,
and only a model that reads fewer tokens than Learn needs at all is refused now.

### 43.8 The detailed reference

`guides/conversation-plus-reference.md` is Conversation+ in full, for the model: every label
in bold as the screen draws it, every sentence the app says as a quotation with what varies
in angle brackets, every syntax in backticks, every number and limit as the code holds it,
and no name from the code. `guides/conversation-plus.md` stays the user's: short, plain, and
what Learn's sheet shows. `tests/test_plus_reference.py` holds the reference to the code
(§43.10), and it is kept with Conversation+ as the guide is (CLAUDE.md's conventions): what
changes what Conversation+ does, or what a label says, changes both in the same commit.

### 43.9 The log

- `Conversation+ — Learn's conversation was made for a character`, the first time.
- `Conversation+ — a Learn question: the guide and the macros take N tokens, M with the
  question and its answer's room, of C`, at every question, with *(estimated)* when the
  server could not count them; since §56 it ends *Learn runs the model at S of its own
  (its own context: C)*.
- `Conversation+ — Learn's detailed guide could not be read; Learn answers from the macros
  alone`, once a start, when the file cannot be read.
- `the reply's prompt was N tokens, M of them (P%) from llama-server's cache; it keeps X GB
  of conversations in system RAM`, after every reply in any thread (docs/07 §74).

None of them holds a question, an answer, the guide or a macro's words.

### 43.10 Checks

`tests/test_plus_learn.py` (43): one conversation a character and its route; what the
character is told, in that order; the macros' lines; nothing acting in it, an update, a
LoRA and an object named in it included; never saved to disk -- the reply, the thread read
again and the cache update's request after a reply; and the fit, weighed as the prompt,
the question and the answer's room together. `tests/test_plus_learn_chat_page.py` (16,
Chromium): Ask about this, the Learn bar, Back, Start over, words only, a tapped message's
row, no banner over it, and an update typed there sent as words. `tests/test_plus_reference.py`
(263): the reference held to the code -- its 131 bold labels drawn or said by the
extension, its 222 quotations said by it, piece by piece and in order, its *Limits* table
and 26 numbers in its words the code's constants, its calls, names, wildcards, LoRAs,
pictures and schedules read as the parsers read them, and nothing of the code named. One
more in `tests/test_media_in_the_views_page.py` (Learn's room asks for no list of
pictures) and in `tests/test_media_list_page.py` (a quiet box opens none), and in
`tests/test_plus_guide.py` the guide's new section, its three labels and its question.
docs/07 §74 has the RAM copies' checks.

Every check was put to the mutation that must break it: 57 on the server's side, each
failing a test -- 7 only once a test was written or tightened for each, among them the
fit counting the question and the answer's room apart, the cache update's request after
a Learn reply, and a Learn question naming `@krea.cat.update` or `@forge.lora.…` refused
as a Conversation+ message would be -- and three guards that changed nothing were
removed (`is_plus`'s own, which nothing can turn on for Learn; a RAM size's unknown total,
which the share already holds at llama.cpp's own; and the Setup's running check, which
the reader makes). 35 on the page's side, each failing a test -- the banner over Learn's
conversation and an update typed there only once a test was written for each -- and two
that changed nothing were removed: the room's `choosing` flag while Learn is selected
(the store's selection is Learn's as select is asked) and Back's character check (another
character takes the room off Learn by itself). 16 of the reference and of the code it is
held to, and 8 of the guide's new section and of the refusal's advice it repeats. A
helper nothing called (`is_learn_name`) went on review. Writing the reference found two
sentences of this record wrong, both corrected: §23.1's WanGP LoRA refusal said
*at most 8*, where the limit has been 12 since the macros were made, and §35.2 quoted a
refusal the server has never said, *This conversation changed in another window. Your
draft is safe.* being what it says.

### 43.11 Not run here, and what to look at first

Not run on the user's machine or with a real llama-server reading the reference. The
reference is about 14,800 words, some 20,000 tokens: read whole the first time a
character's Learn conversation is asked something -- seconds on the RTX 5090, minutes on
the Intel GPU, with *Reading the conversation…* and how far -- and from the cache after.
If an answer gets a label or a number wrong, the reference's section on it is the first
thing to look at, then whether the log says the guide could not be read; if a question is
refused for its size, the log's *a Learn question* line has the counts; if the thread is
read again whole after a question, the log's cache line for that reply, and
llama-server.log's *cache state* lines (docs/07 §74).

## 44. Settings: how the character writes, and how big pictures are (2026-12-12)

> "There's no setting available to set the generation settings in Conversation+ mode right
> now ... I want this to be a very lightweight version of the conversation button we
> currently have in the conversation mode. Less options, just the important ones ... Just
> the simple stuff like top K and temperature and response token length. in conversation+
> mode, I want these settings to be separate from the Regular conversation mode. I want my
> characters to be consistent across all the conversation+ conversations." And: "when
> there's a single media response, that media size needs to be configurable. It's too big
> right now. I want that size to be in sync with the size of media that appears in the
> gallery view. Height-wise, with fixed aspect ratio, just scale it. Remember, this is
> supposed to be compact."

### 44.1 One set a character

A Conversation+ thread has no generation settings of its own: its character's are its, one
set for every Conversation+ thread with that character (`mc_llm_generation.for_character`,
`plus-generation.json` in the LLM data folder, `{"version": 1, "characters": {name: {key:
value}}}`), over the model's defaults as a thread's own are over them (`character_in_force`).
The character's Learn conversation (§43) reads the same set. LLM Studio's threads keep
theirs in `generation.json` as before, and neither reaches the other: `for_thread`,
`choose` and `reset` turn to the character's set for a thread `is_plus_thread` names (a
Conversation+ thread, or `.learn`), so a Conversation+ thread shown in LLM Studio's
Generation changes its character's set too, and its **Back to defaults** puts the
character's back. Deleting a Conversation+ thread forgets nothing of its character's
(`forget` drops the thread's own record alone, `_forget_thread`); a branch of one is
Conversation+'s too and reads the same set. A value put back to what the model's defaults
give is the character's no longer (`choose_character_value`). A file that cannot be read
is read as none, and the log says so once a read (*Conversation+'s generation settings
could not be read; every character follows the model's defaults until one is changed
again*). A future mood of the day, which the user mentioned, would be a layer of its own:
nothing here is per thread.

### 44.2 The gear and its sheet

The room's head has a gear, **⚙**, beside **New thread** at the end of the first line
(`plus-settings`, *Settings*), which opens **Settings** on the pop-over (`openSettings`;
the one open already when it is), named for the character (*Ada’s Conversation+
threads*):

- **How Ada writes**, with *The same in every Conversation+ thread with Ada. LLM Studio's
  Conversation keeps its own.*: **Temperature**, **Top-k** and **Top-p** as sliders, and
  **Reply length** as a choice (512 to 131,072 tokens, never longer than the context the
  model runs at, a length chosen for a longer context still listed), and **Thinking** first
  for a model that thinks (Qwen4: **Off**, **Low**, **High**, **Extra high**). The penalties,
  DRY, XTC and the seed are LLM Studio's Generation's alone, at the user's word. Each row
  is drawn from the server's answer (`GET …/plus/settings?character=`, `settings_answer`),
  marked in the accent while it is the character's own, with *Unchanged ones are
  <model>'s own.* above them. A change is kept as it is let go (`POST …/plus/settings`
  `{character, key, value}`, a number as a number), and a refused one put back with its
  reason on the sheet (*That is not one of Conversation+'s settings.*, *This model does not
  think.*), drawn as a failure and written in the log.
- **Back to the model's defaults** forgets them all (`{character, reset: true}`,
  `reset_character`), offered only while one is chosen: *Ada writes with the model's
  defaults again.*
- **Pictures**: **In view**, the slider of the row of runs (§32), here too. *(Since §97.3
  **Picture height**, the gallery's height slider.)*
- **Done**.

The routes log *Conversation+ — a character's temperature was changed* and *Conversation+ —
a character's settings went back to the model's defaults*: never the character, never a
value.

### 44.3 A lone picture or video at the row's size

A card's lone picture or video -- and the tile a stopped run leaves (§46.5); Forge's live
preview in its place until §96 -- is as tall as a picture of the card's row of runs would be at
the card's width, its own shape kept (`fitCardMedia`: `--job-tile` on the card, the
height of `.job-frame > img` and `> video`). Until now it was at most 22 em tall, as wide
as the card allowed: "too big". The row's own **In view** and Settings' **In view** are
one setting, kept by this browser (`forge-assistant:<base>:plus-gallery-in-view`, 3 until
moved) and capped at what fits across the card; moving either sizes every card's row and
every lone picture of every place that draws cards at once (`setInView`, `EVERY_CARDS`):
the room, the panel and the studio. A card drawn is drawn at its size, never at a
stand-in size first (`fitMedia` in `paint`), and a card whose width changes -- a window, a
panel, a bubble -- is sized again by a ResizeObserver of its place, the write waiting for
the next frame (`watchMedia`; CLAUDE.md, *Never observe the box you resize*). A lone
picture smaller than 240 pixels keeps its **⬇** and **💾** to their glyphs, as the row's
do (`compact-media`). Settings' slider ends at as many as fit across the widest card
drawn, 8 while none is. *(Since §97.3 every gallery and lone picture is one height, the
**Picture height** slider's, each at its own shape; `setGalleryHeight` replaces `setInView`.)*

## 45. Longer limits, and a call its limit cut off (2026-12-12)

> "512 tokens is, by default, is a very low number ... can you please update those token
> limits to be something that is a lot more useful for me, creating very long prompts and
> long conversations? I have the VRAM." -- after a BBox layout prompt "abruptly stopped".

### 45.1 The limits

A limit is a ceiling, not memory: llama-server reserves nothing for it, and a reply stops
where the model ends it.

| What | Was | Now |
|---|---|---|
| A reply, where nothing names a length (`REPLY_DEFAULT`) | 512 | 8,192 |
| The refine pass and a re-roll (`REFINE_TOKENS`) | 700 | 4,096 |
| The check after a reply that called nothing (`CHECK_TOKENS`) | 400 | 4,096 |
| What the character saw of a video (`DESCRIBE_TOKENS`) | 900 | 2,048 |
| A call's prompt, a fixed prompt (`MAX_PROMPT`, `MAX_FIXED`) | 6,000 characters | 24,000 |

The 8,192 is every model's default and LLM Studio's too (docs/07 §75), reversing the
user's own "1. per model 2. 512" of 2026-12-05 at their word; Qwen4's card still gives it
131,072, and a thread's or a character's own Reply length goes over either. On Qwen4 the
reply's limit was never the cut-off: the layout was cut by the refine pass's 700.

### 45.2 Why a reply ended

llama-server says why a streamed reply ended in its last chunk's `finish_reason`: `stop`,
or `length` where its limit ended it. The vendored client reads it
(`llama_client.finish_reason_of`, `finishing`) for a caller that asks (`stream_chat`'s and
`stream_conversation`'s `on_finish`; a client from before is called as it was,
`_finish_to`), and a reply's `DONE` says it (`data["finish"]`, `mc_llm_sessions.finish_of`,
`LENGTH_FINISH`). A reply its limit ended is logged with the limit (*a reply reached its
length limit (8,192 tokens) before it ended*).

### 45.3 What a limit cut off is never run

- **A call left open**: a reply whose limit ended it inside its last call (§13's open form:
  a layout cut off mid-box) has that call marked `cut` (`mc_plus.settle(cut=…)`, from
  `Operation.finish`), saved in the asked-for form like any other, and its job never run:
  **Not started**, *The reply reached its length limit before this call was finished, so it
  was not run. Raise Reply length in ⚙ Settings, then Retry the reply.* A count makes no
  runs of it (`count_runs`). The log says *the reply reached its length limit inside its
  call of @NAME, which was cut off and is not run*. A call that closed before the limit
  runs: the words after it are the reply's.
- **A prompt cut off**: the refine pass or a re-roll its limit ended (a re-roll written on
  from the reply's call before the call closed) fails its job with *The model reached its
  length limit (4,096 tokens) while writing this prompt, so it was not run.* -- never a
  half prompt run as the whole.

## 46. The breakers: Stop, Stop & send, Stop all images, Stop all videos (2026-12-12)

> "Sometimes it's possible to throw the LLM into an infinite loop, so I need the ability
> to pull the breaker. And if there's a bunch of image or video requests sitting in the
> pipeline, it's going to stop me from doing something that I might want to do
> immediately. So I can see the queue breaker being right on the media being generated,
> and then for LLM covering the send button. basically stop and send nothing, or stop and
> send something if there is text inside of the user input field." Then: "if i stop a
> queue so media is abandoned, those media placheholder should have a simple soft graphic
> for cancelled".

### 46.1 Send is the breaker

While the model writes for the room's thread -- its reply, with the check and the
description after it, or a card's prompt (the refine pass, a re-roll: a job `writing`) --
Send is **Stop**, and **Stop & send** while the box holds words or a picture
(`Plus.paintSend`, `modelBusy`, `carries`). Pressed (`pressSend`), it stops the reply as
the panel's Stop does and presses Cancel on every card whose prompt is being written, and says
**Stopping…**, pressed no more, until the model has stopped; then Stop & send sends what
the box holds, on the thread it was typed in (`afterStop`). A message that cannot go yet
-- a picture still uploading -- stays in the box: *The model stopped. Your message is still
in the box: press Send when it is ready.* A model that has not stopped in 20 seconds gives
the button back (`STOP_SEND_MS`): *The model has not stopped yet, so your message is still
in the box. Press Stop & send again.*, or *The model has not stopped yet. Press Stop
again.*, in amber and in the log. Enter never stops: it sends, as it always did, once the
model has stopped. The panel and the studio keep their own Stop.

### 46.2 A queue's breaker, on what is being made

Every card being made or waiting has, beside **Cancel**, its queue's breaker: **Stop all
images** on a Forge job's, **Stop all videos** on a WanGP job's (`Cards.stopLane`, `POST
…/plus/lanes/image/stop` or `…/video/stop`, `mc_plus_api.lane_stop`,
`mc_plus_jobs.stop_lane`). It cancels every Conversation+ job of that queue, in every
thread: those waiting first, under one lock, so none starts as the running one stops; then
the one writing its prompt or running, where it is, as its card's Cancel does. One waiting
for **Run** under Ask first is no part of the queue and is left. The other queue is not
touched. Every breaker of that queue is held while it is asked, and the room says *Stopped
2 images.*, *Stopped 1 image.* or *Nothing was waiting in the video queue.*, asks after the
jobs at once and reads the conversation again a moment later (`afterJob`); a refusal
says *The image queue could not be stopped.* in amber. The log says
*Conversation+ — the image queue was stopped: 2 job(s)*, nothing else. A word that is no
queue is refused: *A queue is images or videos.*

### 46.3 Forge's run

A running Forge job is stopped with Forge's own Interrupt, and only while Forge's run is
that job's task (`mc_plus_forge.interrupt`): a macro stopped while the user's own Generate
runs never stops theirs.

### 46.4 WanGP's job

A WanGP job is told to stop through Mini Paint NEO (`minipaint_neo.wangp.macros.cancel`):
taken out of WanGP's queue when WanGP has not begun it, and stopped where it is when WanGP
is making it -- Mini Paint asks WanGP to stop that one task, never another of WanGP's
queue. This was so before this round; the record (§8) and the reference said a begun job
ran on, and both are corrected. A cancel Mini Paint refuses is logged (*WanGP could not be
told to stop a Conversation+ job for @NAME (CODE)*).

### 46.5 What a stopped run leaves

A run stopped before it made anything -- its Cancel, its queue's breaker, a count's runs
after one cancelled -- leaves a soft tile where its picture would have been: the shape it
would have had (its size, else its macro's, else square, `ratioOf`), as tall as a picture
of the row (§44.3), a dashed edge on the secondary surface and a quiet stop mark in the
middle, a rounded square in a ring in the quiet text colour at half strength
(`cancelledTile`, `stopMark`). It says *Cancelled* to a pointer resting on it and to a screen reader alone:
the view is kept compact. In a row of runs the run is the same mark (*Run 2 · Cancelled*);
a run that failed or ended with nothing still says *Nothing made*.

## 47. Learn on the fastest NVIDIA card (2026-12-12)

> "this new Learn chat takes a lot of RAM, and if I need to keep it fast, it has to live on
> a 5090. Let's make that option only available in the 5090. So yeah, a GPU dependent
> feature. Do not allow me to have that chat and waste time loading it on any other
> processor."

Learn's prompt is the whole reference (§43.8), read again whenever its cache is gone, so
Learn's conversation runs only while LLM Studio's model is set to run (Setup → **Run on**)
on the NVIDIA card with the most memory -- the RTX 5090 on the user's machine, found by
its memory, never its name (`mc_plus_learn.fastest_card`, over `mc_llm_setup_panel.places`)
-- and is refused before anything loads anywhere else (`device_refusal`):

- **Ask about this** is greyed with the sentence, which the sheet says too, as a note
  (`GET …/plus/guide`'s `learn: {offered, reason}`, `offered`): *Learn runs only on the RTX
  5090, so it never loads anywhere slower. LLM Studio's model is set to run on RTX 3090:
  move it there in Setup → Run on, then ask again.* (*… on the processor …* for the
  processor, a name for the Intel GPU.)
- **Ask about this** pressed anyway, or the route asked, answers 409 with it (`open_for`).
- A question sent in Learn's conversation while the model is set anywhere else is refused
  at Send with it, before the fit is weighed (`_learn_refusal`).
- A machine with no NVIDIA card cannot run it: *Learn runs only on an NVIDIA card, so it
  never loads anywhere slower, and LLM Studio has none to run on here.*
- A device list that cannot be read refuses nothing, and the log says so (*Conversation+ —
  the devices could not be read, so Learn was not held to the fastest card*).

## 48. Checks, mutations, and what to look at first

`tests/test_plus_settings.py` (27): one set a character, shared by its Conversation+
threads and Learn and never an LLM Studio thread's; forgetting, Back to defaults and a
value put back; the file's shape and an unreadable one; every request of the character's
threads made from it; Settings' answer, its order, its lengths and Thinking; the routes,
their refusals and their log lines. `tests/test_plus_limits.py` (27): `finish_reason`
read by both clients and said by a reply's `DONE`; a call its limit cut off never run, a
closed one run, a count of a cut call; a refine pass and a re-roll cut off refused; the
limits. `tests/test_plus_lanes.py` (13): each queue's breaker, Ask first's jobs left, the
running one stopped, the other queue untouched, the log and the route.
`tests/test_plus_learn_card.py` (16): the fastest card by memory, every device it may run
on or not, the sentences, an unreadable list, and Ask about this, the route, the guide and
a question refused. `tests/test_plus_breakers_page.py` (18, Chromium): Stop, Stop & send,
Stopping…, a second press, the time-out on the page's own clock held still, Enter, a
card's prompt stopped, both queues' breakers, the cancelled tile in a card and in the
row. `tests/test_plus_settings_page.py` (17, Chromium): the gear, the sheet, a change, a
refusal, Back to the model's defaults, Thinking, In view from Settings and from a row, a
lone picture at the row's height at once, from its first frame and after its card
narrows with no ResizeObserver loop, its saves as glyphs, and Learn greyed. Translated,
none loosened: an active card's buttons gain its queue's breaker; the video checks of three
files set In view to 1, so a lone video is as wide as the test page's narrow card leaves it
and a tap lands on it rather than its saves; the
head's order gains the gear; a card's first class is checked, as it may carry
`compact-media`; Learn's tests keep the 512-token room they were written with; the limits'
tests read the new constants.

Every check was put to the mutation that must break it: 65 on the server's side, each
failing a test (one anchor written again once, matching two places); 55 on the page's, 52
at first. The three that survived were the tests' own blind spots, each tightened: a
reply that goes on after Stop & send was pressed, which no test drew; a row's In view
sizing a lone picture only after a later resize, which the end state hid; and a card drawn
at its size from its first frame, which the ResizeObserver's later pass hid.

Not run on the user's machine, with llama-server ending a reply at its limit, or with
WanGP stopping a task. If a call is said to be cut off when it was not, the log's *a reply
reached its length limit* line for that reply is the first thing to look at; if a queue's
breaker leaves a WanGP video running, WanGP's console's cancel line and the log's *WanGP
could not be told to stop* line; if Learn is greyed on the 5090, Setup → Run on says where
LLM Studio's model is set to run.

## 49. Sizes: what the generator allows, and the recommended ones the model picks from (2026-12-12)

> "lets unlock the ability to set resolution ... the user ask for a new size or aspect
> ratio in word, that gets translated based on predecided fixed math, size increments and
> resolutions"; and, before that was built, "the resolution needs to be based on what the
> generator deeme acceptable / i mean, for an image, the allowed settings are only those i
> could have set myself in forge neo, and same with video, has to be one of wan2gp
> allowable resolution / the macro should have a "allowable resolutions table" ... from
> that list of allowable, our LLM should be left to decide from whast is recommmended...
> which is a subset table".

The fixed math of the first message became two tables a macro (`mc_plus_size`), at the
user's second word; the model does the translating from words, choosing among the
recommended rows, and nothing it writes can leave the allowed table.

### 49.1 Allowed

- **A Forge macro**: what Generate's Width and Height sliders take -- each side the
  slider's minimum and a whole number of its steps, within its range. They are read off
  the sliders themselves at each run (`mc_plus_forge.size_limits`, by `txt2img_width` and
  the like among Generate's inputs; the two sliders' common ground where they differ),
  else off the size row the snapshot recorded them on (`sheet_of` keeps `min`, `max` and
  `step` there), else Forge Neo's own (`FORGE_LIMITS`: 64 to 4096 a side on Txt2Img, 64
  to 2048 on Img2Img, step 64, Settings → Resolution Step's default). The user asked
  whether all are multiples of 8: at every step Forge offers (8 to 256) and the minimum 64,
  yes.
- **A WanGP macro**: the sizes WanGP's Resolution list offers for its model, which Mini
  Paint NEO's bridge 1.24.0 reads with WanGP's own `get_resolution_choices` and hands over
  as `resolutions` (`{block, locked, max_width, max_height, min_pixels, budget,
  presets[{value, label, recommended}]}`, its `capabilities.resolutions`), kept on the
  macro (`_clean_resolutions`) and taken again by **Retake snapshot**. A macro taken
  before has none: it offers the model no size, and a size written anyway runs at its own
  with `mc_plus_size.UNKNOWN` on its card.

`fit` moves any size to the allowed one: Forge's to the sliders' grid (`snap`, each side
on its own), WanGP's to the nearest of its list as WanGP's own `closest_resolution` does
-- the nearest group of its list by pixels (`VIDEO_GROUPS`), then the nearest shape, then
the nearest area -- each with a sentence for the card when the run is not at the size
asked. A size set by hand in the editor that is not allowed is refused with the nearest
(`_allowed_size`), except the snapshot's own and one the macro has already, kept as they
are even off today's grid.

### 49.2 Recommended

- **Forge**: the nine shapes of `SHAPES` (1:1, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16, 21:9, 9:21)
  at the three areas of `AREAS` (1, 1.5 and 2 megapixels, a megapixel 1024²), each side
  snapped to the grid; a size two shapes land on is one row. MOSS-Image's own guidance
  ("We recommend outputs with 1M, 1.5M, or 2M total pixels"), and Krea 2's until it says
  otherwise, which the user approved. At Forge's default step: 27 sizes, 1024×1024 and
  1344×768 among them.
- **WanGP**: the presets WanGP itself marks recommended (within its pixel budget), with
  WanGP's own shape for each and grouped as WanGP groups them (480p, 720p...).

The macro keeps the rows unticked (`sizes_off`, at most 200, in its editor's **Sizes it
may choose**: all ticked at first). The model is told the ticked rows by area in the list
of macros (`kind_line`'s "its sizes") and with a macro's guide (`settings_lines`' "Its
sizes, by area: ..."), and how a size is written (`plus_note`). Size is a setting the
model may change only while one row is ticked (`settable_keys`, `allowed_keys`): with every
row unticked the size is the macro's, as with Size unticked. A WanGP macro whose sizes are
not known keeps a call's size, so its card can say why it ran at its own.

### 49.3 What a run records

`_size_for` answers `{width, height, shape, asked, note}`: the call's size fitted, else
the macro's own, else the snapshot's (`_snapshot_size`: Forge's Width and Height among
Generate's values, WanGP's `resolution`), the picture's shape at the macro's area for one
sized by its picture. Generate and WanGP are handed `{width, height}` alone (`_sides`).
The result line the model reads says ` at 1344x768 (16:9)` and, where the run is not at
the size asked, `not the 1000x777 asked` (`run_words`), so the next "bigger" starts from
what was made. (Since §55 the result line says no size: a message that asks about a size
is told it for that request alone, and `run_words` is gone.)

## 50. Seeds: chosen, recorded, kept when asked (2026-12-12)

> "also, let the model choose to fix the seed"

Until now a Forge macro's run handed Forge -1 and kept no seed, and a WanGP macro ran its
snapshot's. Now every run's seed is chosen by Conversation+ (`_seed_for`) and recorded:

- A new one each run, drawn from 0 to 999999999 (`DRAWN_SEED_TOP`, which both lanes
  take; `secrets.randbelow`).
- The call's `seed` (`read_seed`): a number up to the lane's top (`SEED_TOP`: Forge's own
  draw, 4294967294; WanGP's Seed slider, 999999999), `same` -- the seed this macro's
  newest run in the thread used (`_last_seed`) --, `@image.N` -- the seed that picture was
  made with, where a macro here made it (`picture_seed`) --, or `new` (`-1`, `random`); a
  seed asked for that cannot be had is a new one, said on the card.
- Else the seed the macro keeps (`seed_of`): one `@NAME.update` saved, or a WanGP
  macro's snapshot seed when it is not -1, as every WanGP run of it always used. A Forge
  macro's snapshot seed is never used: no run of one ever did.
- **Again** draws a new one whatever was fixed (`seed_new`): another take. **Re-roll
  prompt** keeps the seed the call asked for or the macro keeps.

Each picture keeps its own seed: the one its infotext says (`seed_in`), else the run's
and one more for each picture after the first, as Forge counts a batch's; every file of a
WanGP run says the run's. The card's size-and-seed line says the seed, "(kept)" after one
that was not drawn and why on pointing at it, and a batch's as a range; the result line
says `, seed 2210483` or `, seeds 2210483 to 2210486`. (Since §54 a call's seed stays
fixed for the thread, and the word is "(fixed)". Since §55 the result line says no seed:
a message that asks about a seed is told the seeds, for that request alone.) Size and seed are no longer in
*Changed:* or in the result line's `with ...`, being said there already.

**Ticked on every macro.** Size and seed are ticked for the model on every new macro
(`DEFAULT_TICKS`, `default_ticks`) and, once, on every macro of a file of schema 2 or
before (`_tick_size_and_seed`; the file is written again as schema 3, so a tick taken off
later stays off). The user approved both: ticked by default, old and new, each lockable on
the macro.

## 51. @NAME.update saves the whole run (2026-12-12)

> "all of the settings should be capable of being recorded as default by .update"

`save_last_run` reads the macro's newest run in the thread (`mc_plus_jobs.last_run`: the
`ran` record a run writes as it starts -- its size and whether the call asked for it, its
seed, whether it was fixed and the call's word for it, the settings the call changed --
and its LoRAs). It saves the size the call asked for as the macro's own, a Forge macro's
LoRAs, the call's other changes into the macro's `saved` (at most 40, read as their kinds,
never a fixed row or the size: `_clean_saved`), and the seed only when the call asked for
one -- the user's approval: "save it only when that run's seed was fixed on purpose" --
the number it ran with, or -1 after `seed="new"`, which a run reads as a new one again. A
WanGP macro is saved the same way; its LoRAs are its own, and the thread adds none. A run
at the macro's own settings has nothing to save, and is refused in a sentence. Every run
takes the saved settings under what a call changes; the editor shows them in its rows
marked *(saved)*, and **Retake snapshot** clears them. The `.update` row of the room's @
list is offered for every macro, WanGP's too. `last_run_loras`, which read the LoRAs
alone, is gone.

## 52. The Last line (2026-12-12)

> "lets find a way to just have a last media resolution printed in the learn menu, like an
> extra row in the top bar. ill keep it there for now"

Under the room's bar, `.lastrow`: *Last: 1344×768 · 16:9 · seed 2210483 · @krea.photo*,
the newest job of the open thread's cards that is done and made something, by when it
ended (`lastJob`, never another view's), drawn as its card's line is (`specsWords`),
followed whenever the cards are painted (`renderLast`, from the cards' `painted`: their own
asking every two seconds hears a job end before the conversation is read again). Hidden
until a macro has made something in the thread: so in Learn's conversation, which makes
nothing. One line, cut with an ellipsis, in the room's subdued colour.

## 53. Checks, mutations, and what to look at first

`tests/test_plus_sizes.py` (33): the sliders read, their common ground, a snapshot's
row, Forge Neo's own; the grid; the recommended table at every area, on a finer and a
coarser grid; WanGP's list, its recommended rows, its nearest by group, shape and area
and a shape before an area in one group; a macro taken before; the table's ticks, a
size named by its table, the form's words; a size set by hand refused with the nearest,
the snapshot's own kept off the grid; a Forge macro keeping no list; every size unticked
locking the size, and a WanGP macro whose sizes are not known keeping a call's to say
why; what the model is told and the result line. `tests/test_plus_seeds.py` (29): a seed
drawn, recorded and handed to Forge; a picture's infotext seed; a batch's counted; `same`,
`@image.N`, `new`, a number past a lane's top, the newest run, a batch's third picture; a
WanGP snapshot's seed and -1; Again and Re-roll; the ticks on schema 2 once; an object's
macro; nothing changed unticked; an update's size, settings, LoRAs, seed and a WanGP
macro, nothing to save, a retake, a saved setting under a call's, what cannot be saved,
the last run. `tests/test_plus_sizes_page.py` (19, Chromium): the card's line, a seed
kept and why, a batch's range, a picture of another size, nothing before a run, a redraw
when its seed arrives; the Last line under the bar, following each picture and one the
cards heard of before the conversation was read again, never a run that made nothing nor
another thread's, and none in Learn's conversation; the form's sizes ticked, one unticked
saved, a size off its table kept, none known, a retake; a seed kept, saved or drawn each
run. Translated, none loosened: a
run's call to Forge gains its seed and its size as `{width, height}`; outputs gain their
seeds; a WanGP macro's sizes are WanGP's list's; result lines end with their seeds; two
default-ticks tests name size and seed; the schema migration names schema 3; the
`.update` row's words, and its offer to a WanGP macro; the snapshot's saved body gains
`sizes_off`; a BBox macro's hand-set size is on the grid; the reference's word cap is
17,500.

Every check was put to the mutation that must break it: 116 on the server's side, 99 at
first, the seventeen survivors caught once a test was written or made exact for each, but
two whose code changed nothing and was removed (a seed filter in a reader of the saved
settings that the run's own filter repeated, and a flag that gave every WanGP file the
run's seed, which a single file always had); 38 on the page's, 32 at first, two caught
once a test was written for each (the Last line following the cards' own asking, and
another thread's), and four whose code changed nothing removed: the card's key held the
line, which its count of changes already moves with, and the Last line was drawn from the
room's render and hidden twice for Learn, where the cards' paint alone draws it and Learn's
conversation has nothing to show. Mini Paint NEO's bridge 1.24.0 had 70, the one survivor
caught by a height over 8192 in the protocol's checks.

Not run on the user's machine, against a real Forge's sliders, or with WanGP's real
resolution list. If a WanGP macro offers no sizes, whether the hello said `resolutions`
(a bridge to reinstall from the WanGP tab) and then **Retake snapshot** on the macro are
the first things to look at, then WanGP's console's `resolutions:` line; if a Forge size
lands off the size asked, the card's sentence names the grid it was put on, which is
Settings → Resolution Step's.

## 54. A fixed seed stays fixed (2026-12-12)

> "also, lets give llm the ability to fix or set a seed instead if random."

§50 let a call keep a seed for that one run: the next call that gave none drew a new one,
so the model had to write `seed="same"` on every call to hold a picture's look, and a model
that forgot did not. A fixed seed now stays, as a seed typed into Forge's own Seed box does:

- **The call fixes it for the thread.** A seed a call gives -- a number, `same` (the seed
  this macro's newest run in the thread used) or `@image.N` -- is kept for every later run
  of that macro in the thread (`mc_plus.fix_seed`, a thread's `fixed_seeds`, by the macro's
  id), and a call that gives none runs at it (`_seed_for`'s `here`). `same` where the macro
  has not run in the thread draws a new seed and fixes it, and says so: *seed="same":
  @krea.cat has not run in this conversation yet, so a new seed was drawn and fixed.*
- **`new` goes back.** `seed="new"` (`random`, `-1`) keeps -1 for the macro in the thread:
  a new seed each run there, over a seed the macro keeps (`seed_of`), which every other
  thread still runs at. A seed asked for that cannot be had -- a picture no macro here
  made, a number past the lane's top -- is a new one for that run, said on the card, and
  the seed fixed before stays.
- **The thread's, the macro's, then a new one.** A call's seed, else the thread's, else
  the seed `@NAME.update` saved, else a WanGP snapshot's own, else a new one each run.
  Kept with the thread's switches in `plus-threads.json`: a branch carries them
  (`carry`), a deleted thread takes them away (`forget`). Read only while the macro's
  Seed is ticked (`mc_plus._fixed_here`, through `allowed_keys`): unticked, the macro's
  own way; ticked again, the thread's fixed seed is back.
- **Again and Re-roll.** Again still draws a new seed, another take, and leaves the fixed
  one as it was for the runs after it; Re-roll prompt runs at the fixed seed.
- **What the model reads.** The note says it in one sentence: *Each run draws a new seed
  until a call fixes one ... A fixed seed stays for every later run of that macro in this
  conversation, until a call gives seed="new" ... Fix one when the user wants to keep a
  picture's look or names a seed, and give seed="new" when they want something different
  again.* A run's result line says ` (fixed)` after a fixed seed, and the settings that go
  with a message naming the macro say the thread's seed: `seed=1234 (fixed in this
  conversation)` (`settings_lines(record, key)`, through `guide_block`'s `key` from
  `decide`). Nothing of it is in the system prompt's front, which the cache keeps. (Since
  §55 the result line says no seed, and a value goes only to a message that asks about
  it.)
- **What the page says.** "(fixed)" after a fixed seed on the card and the Last line,
  where "(kept)" was, and in the editor's Seed row; pointing at it says why: *Its seed was
  fixed: the call asked for seed="same"*, *Its seed was fixed: the macro keeps it*, or *Its
  seed is fixed in this conversation, until a call asks for seed="new"* (`seed_here`, a
  run's record, which Again and a count's runs start without: `RAN_KEYS`).
- **`@NAME.update`** saves a seed the thread fixed as it saves one a call fixed, and -1
  after the thread's `new` (`ran.seed_here`).

`tests/test_plus_seeds.py` (16 more): a number fixed for the later runs and the result
line's word; `same` on a drawn seed and before any run; a picture's seed; `new`, `random`
and `-1` over a seed the macro keeps, another thread at the macro's own; one macro and
one thread apart; a branch and a delete; Again and Re-roll; unticked and ticked again; a
seed that cannot be had; a thread that cannot keep it; `.update` of a thread's seed and of
its `new`; what the model is told; a garbled file. `tests/test_plus_sizes_page.py` (3
more, Chromium): the thread's fixed seed and why, the macro's, and a seed the thread
draws each run unmarked. Translated, none loosened: `same` before a run is fixed; the
run's seed record gains `here`; a count's run starts without `seed_here` too; the note's
words; "(kept)" is "(fixed)" in the model's settings, the card and the editor.

Every check was put to the mutation that must break it: 31, 29 at first. One was caught
once a test was written for it (a call fixing a seed over a thread's damaged entry), and
one was written again: its first form stored the seed under a second key nothing reads,
so it changed nothing; read for every macro instead, it fails a test. A guard on a missing
thread in `_fixed_here` was taken out before the run, since reading no thread already
answers none.

Not run on the user's machine, or with a real model deciding when to fix a seed: if a
model keeps writing `seed="same"` on every call, that is harmless; if pictures look alike
when they should not, the card's "(fixed)" and the thread's `fixed_seeds` in
`plus-threads.json` are the first things to look at.

## 55. What the model is told of a setting: its name always, its value only when asked (2026-12-12)

> "I need the LLM to be able to read the current seed of the macro if there's one set, or
> to read the current seed of a info of an image i attached applied via attach . So I want
> the model to know what it can and cannot edit, and the ability to read content from a
> particular image."

Then, of the first build, which told the model every value and kept a run's size and seed
in the line its reply keeps:

> "I don't want the model to store any of its settings or data in our cache if it's not
> requested to be changed or read. So simply attaching an image that has info should not
> cause its info to appear in our cache, only if I reference it ... make another one of
> these with a random seed. Then the seed should be set randomly, but none of the other
> data should be seen by the model. It should just be passed on to the temporary macro."

> "A prompt, text, raw, should be seen ... But that's the only thing that gets seen by
> default."

So the model always knows what it may change and what it may not, by name; it is told a
value only by a message that asks about that setting, for that request alone; and of a
picture's or a video's settings it sees, by default, the prompt as typed.

### 55.1 Names, always

A named (or pinned) macro's guide says what it may change and how, then the main settings
that are locked, by name, the rest counted (`mc_plus.settings_lines`):

- *You may change its size and seed, only when the user asks: put the change in the call,
  as <macro name="krea.cat" size="...">the prompt</macro>.*
- *Locked: steps, sampler, and 2 more.* -- the main ones by the generator's keys
  (`main_keys`, `FIRST_TICKS`: a Forge macro's size, steps, CFG, distilled CFG, sampler,
  schedule, seed, denoising strength and negative prompt; a WanGP macro's size, seed,
  steps, guidance, frames and negative prompt), else *Every other setting it has is locked
  (N).* A ticked setting the model still cannot set (a WanGP size whose sizes WanGP has not
  said) is in neither list.
- *Only the user can change a locked setting, by ticking it in the macro's Settings list:
  when they ask for one, say so and leave it out of the call.* (`LOCKED_WORDS`)

The system prompt keeps what it said: each macro's settable names and its sizes by area
(§49), and that a setting an entry does not list is locked.

### 55.2 A value, only when asked

`mc_plus.asked_in(text)` reads the message's words -- every name written with an `@`
taken out first, so `@object.info.cat.png` or `@image.3` asks nothing -- for a seed; a
size (*size*, *resolution*, *width*, *height*, *wider*, *bigger*, *portrait*, *square*,
*aspect*, *megapixels*, `1920x1080`, `16:9`, …); steps; a sampler; a schedule; CFG or
guidance; denoising; frames (*duration*, *longer*, *shorter*); the negative prompt; LoRAs;
the checkpoint or VAE; literals (`ASKED_WORDS`, `ASKED_KEYS`). *Settings*, *info*,
*infotext*, *parameters* or *metadata* ask about them all (`EVERY_SETTING`). Only then
does a named macro's guide add, after its names:

- *As the user asked, as they are now: seed=1234 (fixed in this conversation).* -- each
  setting asked about as a call would write it (`setting_value`), a choice the model may
  change with its choices, and for them all the main ones, the model and the VAE/TE, the
  rest counted (`_asked_rows`). A size says the size the macro's newest run in the thread
  was made at beside it when that is another (`_last_size`), and its sizes by area.
- *Its LoRAs: realism at 0.8; detail at 0.4.* -- a Forge macro's with those the thread
  added by `@forge.lora` put in (`data_lines`, `mc_plus_loras.layer`); *Its literals: in
  front of the prompt you write, …; after it, ….*

A guide goes with the request's copy of the message, as every guide always has
(`decide`'s `guides`), never into the thread: the next message that asks nothing is told
nothing more, and llama-server's cache of the conversation is left as it was -- a line put
into an earlier message would make it read everything after that message again.

### 55.3 Seeds and sizes the message asks about

A message whose words ask about a seed is told the seeds in use (`seeds_line`): *[Seeds
now: @krea.cat 1234, fixed in this conversation; @krea.dog 77, the macro's own; @krea.owl
55, the macro's own, locked. Every other macro draws a new seed each run.]*, a macro whose
guide goes with the message left to its guide. Then the seed each picture or video it
names or carries was made with (`media_asked`: named, then its own, then its objects';
`_seeds_made`, `mc_plus_jobs.media_seed`): *[Seeds they were made with: @image.3 2210483;
@image.4 says none.]*, or, with none, the newest a macro made here, as the Last line takes
it (`newest_made`): *[The newest, @image.7 by @krea.cat, was made with seed 11.]*

A message whose words ask about a size is told, likewise, the size each picture or video it
names or carries was made at, or, naming no macro, the newest's (`sizes_line`,
`mc_plus_jobs.media_size`): *[The newest, @image.7 by @krea.portrait, was made at 1344x768
(16:9).]* -- so "bigger" still has a size to start from, now that the line after a call
says none. A macro's run says the size it ran at; a picture of yours the size the settings
it carried say (`own_size`, `mc_plus_attached.size_of_kept`: Forge's `Size`, WanGP's
`resolution`), an `@object.info` one's its macro's, never its kept copy's pixels, which are
made smaller; one that says nothing *says none*.

### 55.4 The line a reply keeps

A run's result line says what it made and by which macro, and a change other than the size
and the seed: *[@image.7 made by @krea.portrait]*, *[@image.5 to @image.12 made by
@krea.portrait with steps=40]* (`result_line`; `run_words` is gone). Replies kept since
§49 said *at 1344x768 (16:9), seed 2210483 (fixed)* in theirs: every prompt the thread
builds reads them without (`without_specs`, `SPECS_SAID`, in `_as_sent` after
`drawn_history`; Conversation+ threads and replies alone), and the thread file keeps what
was saved. Round 99's line for a picture a macro made that goes with your message is as
it was: *[@image.3 was made by @krea.cat from this prompt: …]*.

### 55.5 A picture's settings as a macro: its prompt

`@object.info.FILE` and `@object.info.attach.NAME` (§37, §40) tell the model where the
picture was made, its prompt as typed -- a Forge picture's without its LoRA tags (Forge's
own reading takes them out), with the wildcards moved to the Negative Literal named apart --
and how to call it (`_forge_about`, and WanGP's lines in `_wangp_macro`):

> Made on Txt2Img with Krea 2.
> Its prompt: a red cat
> Its wildcards, drawn anew for every picture, are put after the prompt you write: \_\_pose\_\_
> Call it as <macro name="object.info.cat.png">the prompt</macro>. Given a picture as picture="@image.N", it uses it as a reference.
> Called with no prompt, as <macro name="object.info.cat.png"/>, it makes another from its own prompt.

No checkpoint, size, LoRAs, literals or seed: those go with a message that asks about them.
The macro keeps that prompt (`macros.temporary(own_prompt=)`, `prompt.own`), and a call
with no words runs it (`mc_plus_jobs.create`), unless the call was added from your own
words: so "make another one of these with a random seed" runs the picture's own prompt at a
new seed, and nothing else of its settings reaches the model. A WanGP video's macro draws a
new seed each run too, as a picture's does (`seed_of`); until now it ran at the video's own.
Attaching a picture with settings tells the model nothing of them (§40) until
`@object.info.attach.NAME` names it.

`seed="@video.N"` reads the seed a video was made with, as `@image.N` reads a picture's
(`read_seed`, `_resolve_seed`, `media_seed`); the seed a picture of yours says is read on
the server (`own_seed`, `seed_of_kept`, `seed_in`), never put into the conversation.

### 55.6 Checks

`tests/test_plus_read_settings.py` (112 tests, new): what a macro may and may not change,
by name, the main locked ones by WanGP's words too, the rest counted, and the system
prompt's one sentence on what is locked; what a message asks -- each setting by its words,
"settings" and "info" for them all, `@` names asking nothing, *seedy* and *reseed* not a
seed; the values asked for, each as it runs now, a size with its sizes by area and its
newest run's size where that is another, them all with the model and the VAE/TE by their
files' names, the LoRAs with the thread's and the literals; through `decide`: a message
about a seed, a size or neither, naming a macro or not, a fixed prompt answered without the
model; the seeds now, a macro's own and locked ones, a WanGP macro's and an object's macro
fixed here, a guided macro left to its guide; the seeds and the sizes they were made with
and at, those named or carried -- named, then its own, then its objects', once each -- or
the newest by when it ended, a run with no size saying none; the line a reply keeps and
old ones read without their size and seed, only in a Conversation+ thread and only in its
replies; the seed and the size a picture of yours says, by the settings it carried or its
macro's, never another picture's, a kept file gone or a key glued to another word saying
none; a video's seed; making another from its own prompt, a call with words running
those, one added from your words running yours. `tests/test_plus_read_settings_conversation.py`
(5, new): end to end, a seed and a size told once and never kept; a reply kept before
read without its size and seed, the thread keeping them; an attached picture's prompt
alone, its seed when asked; "another one of these" at a new seed.

Translated, none loosened: the note's tests read the system prompt without the objects
note; a macro's guide says no value unless asked; an object's macro's lines are its
prompt and how to call it, the fake reader taking LoRA tags out and the paste hook run as
Forge runs them; a result line says no size or seed, and two of a batch's expectations
lose their seeds; the seed refusal names `@video.N`; *was not made by a macro here* is
*does not say the seed it was made with*, a picture of yours now saying its own;
`newest_made` answers its size.

Every check was put to the mutation that must break it: 72, 68 at first.
Three were caught once a test was written or made real for each: a clip a message carries
is a video (`record_is_video`, which the first test stood in for); old lines are read
without their size and seed only where they say what was made; and a run made at the
macro's own size says the size once -- the test that said so ran a macro that keeps no
size, so its run recorded none and the check compared nothing. The fourth took out the
`all` in `data_lines`' LoRA check, and changed nothing: a message that asks about them all
asks about the LoRAs and the literals by name too (`asked_in`), so both checks went, and a
test now says asking about them all brings both.

### 55.7 Not run here, and what to look at first

Not run on the user's machine, or with a real model reading the lines. If the model says it
cannot see a seed or a size it was asked about, the message's own words are the first thing
to look at: only the words in `ASKED_WORDS` ask, and a name written with an `@` never does.
If an old reply's size and seed still reach the model, the thread is not a Conversation+
thread (`without_specs` reads those alone), or the line's form is not one `SPECS_SAID`
knows.

## 56. Learn on a start of its own, and nothing of it kept once it closes (2026-12-12)

> "Alright, I just tried the Learn Guide chat and it said I didn't have enough tokens to
> even start the chat. We mentioned about having a larger limit on my 5090. So what I want
> is to ensure that whenever I start that chat, the token limit for that chat is different
> than the token limit for my normal conversation and the conversation+ mode. And we can
> keep the history of the text (thread) that was put into the learn conversation, but
> let's not keep the cache around after it closes"; and "I want the token limit adjusted so
> that I can actually do the learn chat. but not adjusted for the normal chat. they should
> have different values."

The guide is about 20,000 tokens, and the user's model ran at 16,384: §43.7's refusal said
to give the model a larger context in Setup, which would have changed it for every thread.
§43.7's *Not built* is built, in this form.

### 56.1 Its own size

At Send (`_learn_refusal`) the character's system prompt with Learn's note -- the guide and
the macros -- the question and the answer's room are counted (`_learn_needed`), and Learn's
context is the smallest of the sizes the Setup offers a required context in
(`mc_plus_learn.CONTEXT_STEPS`, 8,192 to 1,048,576) that holds them and 16,384 tokens more
for the conversation itself (`ROOM_TOKENS`); past the largest, the need in whole 1,024s
(`context_for`). Never more than the model reads at all (`_native_context`: its file's own
length, `mc_llm_model_settings.native_context`): where that still holds what is needed it
is all Learn gets, and where it does not the question is refused at Send and stays in the
box (`refusal_for_fit`): *Learn's guide and your question need about 40,000 tokens, and
this model reads at most 32,768. Choose a model that reads more in Setup to ask Learn.* A
model whose own context is merely smaller is no refusal any more.

The size is kept for the conversation (`remember`, `context_of`: only Learn's) and sizes
all of it -- its requests, its window, its meter and its answer's length
(`ops._context_of`, which is the model's own context for every other thread, as it always
was). A long question moves it up a step for that question and after. After a restart the
meter's first reading works it out for an empty question (`_learn_context`).

### 56.2 A start of its own

`mc_llm_runtime.sized(configuration, context)`: the configuration at that many tokens,
required, with `asked_context` set. Learn's requests carry it (`ChatRequest.context`, from
`_capture` for Learn's conversation alone); `mc_llm_sessions` hands it to the runtime
(`_client(context=)`) and to the wait for WanGP (`_Gpu(context=)`, `wangp_waits(cancel,
context)`), and the status line names the size before a load (*Loading <MODEL> onto <CARD>
at <N> tokens…*, `_loading`; *Preparing…* while Learn's own start runs, `Runtime.serves`).

Its start is never the model's own, even at the same number of tokens: `_identity` and the
start's signature carry `asked_context`. So a request of the model's own after it starts
the model's own again, at the model's own context, and Learn's next question starts
Learn's. The model's own context is never changed for it: `Runtime.context_for(0)` reads
the model's own last start (`_own_report`), and LLM Studio's own reading of the context
(`mc_llm_chat_panel._context_size`) asks it, so a thread of the model's own built while
Learn's start runs is fitted to the model's own context. Learn's start neither runs at nor
spends a *Start once at N tokens* (`_once`), keeps no writers' room beside it, and is given
no `--cache-ram` (`mc_llm_prompt_ram.flags`: the room for copies is sized for the user's
own conversations alone, docs/07 §74). It runs only on the fastest NVIDIA card, as before
(§47). Learn's bar says both sizes: *Learn runs the model at 65,536 tokens; your threads
keep 32,768.* (the open route's `context` and `own_context`).

### 56.3 When it closes

`mc_plus_learn.close` (`POST …/plus/learn/close`, `Plus.closeLearn`): on **‹ Back to**, when
the room leaves Learn for another thread or character, when the page is put away
(`pagehide`, sent with `keepalive`), and 15 minutes after an answer with no question since
(`IDLE_SECONDS`; a timer every question cancels, guarded by a count of questions). It stops
Learn's start (`Runtime.stop_asked`, which stops only a start of its own and never the
model's own), and with it everything that start held of the conversation: its slots and
llama-server's copies in system RAM, nothing of it ever having been written to disk
(§43.6). An answer being written is finished first: the close waits for it, and for every
answer still being written (`asking`, `answered`, from `ops.begin` and the end of `_run`,
however the answer ended). The thread itself, `.learn.json`, stays: **Ask about this** opens
it again, and its next question starts Learn's start again and reads it whole.

The log: *Conversation+ — Learn's conversation was closed: the model's start of its own for
Learn was stopped, and nothing of the conversation is kept in memory; its thread stays*,
with *: no question for 15 minutes* for the idle close; *a Learn question: … Learn runs the
model at 32,768 of its own (its own context: 8,192)* at every question.

### 56.4 Moved to system RAM, it is still Learn's

With Setup's *When the image side takes the VRAM back* on *Keep it running in system RAM*
(not the default), a server the image side needs the card back from is started again in
system RAM and keeps answering (`Runtime._restart_in_system_ram`). Learn's start is moved
as itself: at its own size and still its own (`_asked` and the sized identity kept through
the move), so the model's own next request starts the model's own and Learn's close stops
it. Moved as the model's own, it would have answered the model's own threads at Learn's
size and outlived Learn's close.

Found on the way: the move read the server's placement after the stop had cleared it, so
every server moved there came back at a placement's default of 8,192 tokens, whatever it
had run at -- the model's own threads then sent prompts sized for their own context to a
server that could not read them. It reads the placement first now, as it always read the
projector. The one test of the move stubbed the stop out, which hid it (docs/07 §76). Found
and left for the user's word the same day, and changed in the next round at it ("For the
next round, I want the RAM fix"): the next request after a move never reused the moved
server, Learn's or the model's own, but stopped it and started again. A moved server is
the server it was now, and the next question reuses it (docs/07 §77).

## 57. @forge.lora lists only what the macro can load (2026-12-12)

> "the forge.lora command is not respecting my model preset. I should only see lora for the
> model i am using via last macro, or last temp macro, or temp macro being planned. The list
> should only populate compatible lora! forge neo has this with presets, and wan2gp lora
> should work through our lora plugin if needed, but overall, just what ever is compatible.
> Maybe we dont need to touch hat lora plugin repo. You decide, just make sure the list is
> only a list of compatible, not every lora in my library."

Decided: Wan2GP_lora is not touched. `@forge.lora` adds a LoRA to a Forge macro (§38), and
a WanGP macro's LoRAs, schedules and all, are set in its editor (§23).

### 57.1 Which LoRAs fit a macro

`mc_plus_loras.misfit(entry, family)` judges a LoRA as Forge's extra networks panel shows
LoRAs under the macro's model's UI Preset (`PRESET_OF`: Forge Neo's `krea` for Krea 2,
`moss` for MOSS-Image), and says why one does not fit, in a few words:

- its card's **Preset** (Forge's *SD version*, yours to set), either way: *its card's Preset
  is moss*;
- else the LoRA folders the panel shows under that preset (LoRA Details' folders for each
  UI Preset, docs/26, read by `mc_extra_networks_filter.rules_for`, which the panel's own
  `active_rules` now reads too): a LoRA outside them does not fit (*it is not in the LoRA
  folders the krea preset shows*), and a preset that shows none fits none; where the preset
  shows every folder, a LoRA in folders only another preset of another model shows is that
  preset's (`_held_by_another_preset`: *it is in the LoRA folders the moss preset shows*);
  a preset of the same model -- `krea2` beside `krea` -- is not another's;
- else the model its file's metadata names, and for one a message names LoRA Details'
  library and its tensors' names too (`deep`).

A LoRA none of these speaks about fits, as the panel shows a card whose Preset is Unknown.
Send refuses what does not, in a sentence that says why and keeps the message in its box:
*"anime.safetensors" cannot go to @krea.photo, which makes its pictures with Krea 2: its
card's Preset is moss.* (`plan`, which replaced `compatible`).

### 57.2 The list, for the macros the message goes to

`mc_plus_loras.offered(key, text, history, uploads)`: the macros Send would give the LoRA
to (`targets_for`) -- those the message names, a macro of an object it names among them
(`mc_plus_objects.planned_macros`: the one the thread keeps under that name, else the one
`@object.info` or `@object.info.attach` would make of it, read and kept nowhere, an
attachment of the message itself read from its upload) -- else the thread's pin, else the
Forge macro the thread ran last. It answers `{loras, for, note}`: the LoRAs those macros'
models can load (`listing(families=)`), the macros by name, model and label, and, where
there is no Forge macro to go to, Send's own sentence for it with no LoRAs -- a WanGP macro
named alone among them: *@forge.lora adds a LoRA to a Forge macro, and @ltx.move makes its
videos in WanGP: name a Krea 2 or MOSS-Image macro for it.*

The route is `POST …/plus/loras` with `{character, thread, text, tokens}` (`mc_plus_api.loras`):
the thread's history read from its file, the message's uploads by their tokens where they
are staged and ready, sixteen at most (`_staged_uploads`), kept where they are.

### 57.3 The page

The room asks with the message as it is (`loadLoras`): its thread, its words, its uploads'
tokens. It asks again only when what decides the list changes (`loraKeyOf`: the thread,
the macros and objects the message names, its uploads) -- never for the LoRA being typed or
a strength -- or after 15 seconds; one request at a time for a message, and a list that
arrives for an earlier message is dropped. While the list for the message is on its way the
list says *Listing Forge's LoRAs…* and offers nothing, never another macro's list. With no
Forge macro to go to it says Send's sentence; where the macros can load none, *Forge has no
LoRA @moss.cat or @krea.cat can load*. An `@` typed after a LoRA asks for the list too, so
the strength offered first is its card's.

## 58. A picture's settings run as Generate's button sends them, and a failed card is in the log (2026-12-12)

> "I got this error, and i dont understand it! it just happened"; "and this error, what?"

Two cards of `@object.info.attach` macros failed at once: a Krea 2 picture's with
*TypeError: 'float' object cannot be interpreted as an integer*, a MOSS-Image picture's with
*TypeError: linspace() received an invalid combination of arguments - got (Tensor, Tensor,
float), but expected one of: …*. Every saved macro in the same log ran.

### 58.1 Why

Forge Neo's paste (`modules/infotext_utils._parse_info`) turns every value an int control
takes into a float (`elif valtype == int: val = float(v)`), and Gradio 4.40's slider hands
the value it is given on unchanged (`Slider.preprocess`). A press of Generate never meets
that: the browser sends the value as JSON, in which `8.0` is written `8`, so Forge's
function is handed an int. A macro of a picture's settings (§37, `mc_plus_forge.frozen_from`)
is laid out from the paste itself, so it kept `8.0`, and Forge's samplers count their steps
with it: `simple_scheduler` in `range(n)`, `beta_scheduler` in `np.linspace(0, 1, n)`,
MOSS-Image's in `torch.linspace(start, end, steps)`. A macro snapshotted from the tab takes
Generate's values as the page sent them, and never had a float.

### 58.2 The fix

`mc_plus_forge.as_sent`: a whole number held as a float comes as an int, as the browser
sends it; anything else, a fraction among them, is left as it is, in lists, tuples and
dicts to a depth of eight. A macro of a picture's settings keeps its values that way --
those its paste gave and a control's default (`frozen_from`) -- and every run hands Forge
every value that way (`run`), so a macro kept before the fix runs too: **Again** on the
failed card works once Forge has restarted with the update.

### 58.3 The failure in the log

Forge's main thread catches what Forge's function raises, prints the traceback on Forge's
console, keeps *TypeError: …*, and the function returns nothing
(`modules_forge/main_thread.Task.work`). That ended the job with the words on its card, in
amber, and one line in `model_chain.log` without them -- against the standing rule that
every red or amber line the page shows has one there. Now:

- Forge's own failure (`mc_plus_forge.Failed`): *Conversation+ macro @krea.cat: Forge's
  Generate failed: TypeError: 'float' object cannot be interpreted as an integer -- Forge's
  console has its traceback* (`_say_forge_failed`, a warning, its traceback where it is
  this extension's own);
- every card that ends failed or never started writes its words once, in the shared
  manner (`mc_log_shown.shown`: once in five minutes, quoted text left out): *Conversation+'s
  card for @krea.cat showed: The macro @krea.cat is gone.*; a failure already written with
  its cause is not written again (`mc_log_shown.explained`);
- an object's macro is named *object.info* in every line, never by the user's file
  (`mc_plus.logged_words`).

## 59. Checks, mutations, and what to look at first

`tests/test_plus_learn_start.py` (36, new): `sized`; Learn's own start beside the model's
own, either after the other, at its own number, a second question on the same start, a
warm client never Learn's; what a request is told it runs at, before, during and after
Learn's start, what llama.cpp granted; closing stops Learn's start alone; a one-time start
and the writers' room left to the model's own; the reply asks for it -- the turn, the start,
the status line, the client and the wait for WanGP; the status line's size; a start moved to
system RAM at its own size and still Learn's, the model's own moved at its own size; and the
WanGP wait asked at Learn's size, where the model's own would not wait.
`tests/test_plus_learn_close.py` (26, new): closing now or when the answer ends, every
answer still being written included, a question after closing, a plain thread's answers not
counted, the idle close, the routes. `tests/test_plus_learn.py` gained 10: a model whose
own context is smaller asked at Learn's, Learn's window, meter and answer length at its own
size, a long question at the step it needs, what llama.cpp granted, the model's own length,
and `context_for`'s steps. `tests/test_plus_learn_chat_page.py` gained 8 (Chromium): Back
and another thread close it on the server once, a page put away on it closes it and one put
away anywhere else closes nothing, opened and left again it closes again, and the bar's two
sizes, or what it knows of them. `tests/test_llm_prompt_ram.py` gained 1: Learn's own start
is given no `--cache-ram`, and a long context's room is for one conversation (translated).
`tests/test_plus_loras.py` gained 1: a LoRA whose card names its model goes to that model's
macros alone (`compatible`'s test translated to `misfit`).
`tests/test_plus_loras_offered.py` (31, new): the preset's folders, the card's Preset first,
a preset of the same model, the panel's folders off, what a file names, the list for the
macros named, the pin, the last run, an object's macro, the route with an upload's token,
the uploads read sixteen at most and never one that failed. `tests/test_plus_loras_page.py`
gained 14 (Chromium): the room asks with the message and its uploads, only the macro's
LoRAs, never another's while this one's comes, Send's sentence, the LoRA and its strength
typed asking nothing, one request at a time, an earlier answer dropped, an `@` after a LoRA
asking, an upload not there yet asked with nothing. `tests/test_plus_objects.py` gained 10:
the macro a message would make, the thread's first. `tests/test_plus_forge.py` gained 10 and
`tests/test_plus_jobs.py` 11: a picture's settings laid out as the page sends them, through
copies of Forge Neo's paste (`_parse_info`) and Gradio 4.40's `preprocess`, a macro of one
running where Forge counts its steps (`range` and `linspace`), one kept with float steps
running too, Forge's words as `Failed`; and every failure in the log once, with its cause,
an object's macro by no file name. The guide's and the reference's checks were translated to
the new words, the reference's with one case more; the guide's cap is 4,400 words.

Every check was put to the mutation that must break it: 175. Of the first 167, 35
survived. 28 were caught once a test was written or tightened for each: the WanGP wait
asked at Learn's size (three), the reply built at its size, its window and its meter, a long
question kept at its step (two), what llama.cpp granted, the model's own length,
`context_for`'s two edges, `remember` and `context_of` for Learn alone (two), two answers
being written, the route's uploads read, ready and sixteen at most (three), a preset of the
same model, an attachment's kept macro (two), and on the page one request at a time and an
earlier answer arriving (two), a late answer dropped, a strength typed, an `@` after a LoRA,
an upload not there yet, and a failure's words written once whatever they hold. One is
equivalent: `_thread_request` builds its prompt untrimmed, and `build` reads the context
only to trim. The code of six changed nothing and was taken out: the conversation's own
check that a question is Learn's before telling `mc_plus_learn`, which checks it (two);
`close`'s clearing of a closing that cannot be pending; `_stop_locked`'s clearing of
Learn's size, which every start and every move now sets with the process;
`_held_by_another_preset`'s check for rules, which match nothing when there are none; and
`offered`'s dedupe of an object's macro against yours, which cannot share its name. The
eight more of what that led to -- the move's placement, its size and its identity, the
start's size, `mc_plus_learn`'s own two guards and two halves of the log's
de-duplication -- each fail a test, the identity's once its test asked that a moved Learn
start is never the client a background reading is given (`warm_client`). The first
survivor of the move found the defect in §56.4.

Not run on the user's machine, with a real llama-server starting at Learn's size, or
against Forge's samplers. If Learn still says it needs more tokens, the log's *a Learn
question* line says the counts and the size chosen, and the model's own length is the
limit; if Learn's start stays after Back, the log's *Learn's conversation was closed* line
(or its absence) says whether the page asked. If a LoRA is missing from the list, its card's
Preset and the folders its macro's preset shows (Forge's extra networks panel under that
preset shows the same) are the first things to look at. If a macro of a picture still fails
in Forge, `model_chain.log` now has Forge's words, and Forge's console its traceback.

## 60. `.new`: what a macro runs now, saved as a new macro of yours (2026-12-12)

The user, after round 113's RAM fix: "I also need a way to create a macro from an attached
image. I think we have a good notation, so please suggest a way to expand it for a create
brand new." The notation was proposed -- `.new` after the name `@object.info.attach` or
`@object.info` already gives a picture, and after a macro's -- and then: "That's good. Now,
what if I want to take a macro from an uploaded attached image and add a lora all in the
same prompt? Or I load a macro from an image, and in another prompt, I add a LoRa, and I
want to save that save the current setup that's running as a brand new macro." Both cases
are one message: the first a picture uploaded with `.new` and `@forge.lora`, the second
`.new` after the LoRA was added in an earlier message, saving what runs now.

### 60.1 How it is written

`mc_plus_new` reads three forms, a `.new` and the new macro's name after it, or none:

- `@object.info.attach.cat.png.new.krea.cats`: a picture or a video attached in the thread
  (§40), this message's upload included, by its name -- in quotes where it has a space,
  `.new` after the quotes and the extension (`mc_plus_attached.references`, `Ref.new`);
- `@object.info.cars/cary.png.new`: a picture or a video of the objects folder (§37,
  `mc_plus_objects.references`), only with `info`: `@object.cars/cary.png.new` is no `.new`;
- `@krea.photo.new.krea.photo2`: a macro of yours, by `mc_plus.resolve`'s rule -- the
  longest name before a `.new` that means one, so `@moss.new` is `moss.image`'s and
  `@krea.new.new` is `krea.new`'s where both `krea` and `krea.new` are macros. A
  `@forge.lora.` word is never a macro's, whatever a macro is called.

The new name is a macro's name ending in no dot (`_NAME`), lower-cased, so a full stop that
ends a sentence is no part of it (`_ENDS`, as every name in a message). A name the thread
has not attached, or the folder does not hold, is read as one, `unknown`, and refused with
its name. A message that holds `.new` saves; among other words it is refused at Send and at
an edit, in a sentence (`refusal`, `_new_refusal` in `mc_llm_conversation_ops`), only in a
thread that is, or becomes, Conversation+'s: in a thread turned off by hand it is words.

### 60.2 What it saves

What the macro runs now in the thread, by `@NAME.update`'s rule (§39, §51), which round 106
pinned ("update the macro to the last run"): `mc_plus_loras.current_setup`, split out of
`save_last_run` -- the last run here as it ran (the size the call asked for, its LoRAs, the
settings the call changed, a seed fixed on purpose), or, if it has not run here, the macro
with the LoRAs this thread added to it. The message's own `@forge.lora` LoRAs are put in
last (`extra`), whether or not it ran. `mc_plus_macros.copy_as` makes the new macro of the
one it is saved from -- `COPIED`, a new id, the name given or one chosen as Snapshot as
macro chooses one (`suggest_name`) -- with those changes put in as an edit puts them. The
macro it came from stays as it was, and the thread's additions to it are not spent: it was
not saved into.

A picture's or a video's own prompt goes with it (`prompt.own`, kept by `_normalized` and
through an edit by `_edited`), so a call with no prompt makes another as it was made (§55);
a Txt2Img one keeps `optional_picture`, the ImageStitch reference its picture's macro took.

Where the macro of a picture or a file comes from (`mc_plus_objects.macro_of`): an upload of
this message by that name is read as it arrives, and its token answered, so the page takes
it out of the draft; else the thread's own macro of it (`temporary`), which has run and been
given LoRAs there -- the second case; else one made of its settings now and kept nowhere
(`info_macro(keep=False)`). The refusals are `@object.info`'s and `@object.info.attach`'s
own, in their words, and a file that is no picture or video, a folder that is not there, or
pictures or videos switched off.

### 60.3 A message that saves

`.new`, `@NAME.update` and `@forge.lora`, with only spaces, commas, semicolons and full
stops between them (`alone`), saves and sends nothing: `mc_plus_new.save_message`, the
route `POST {PREFIX}/save` (`mc_plus_api.save_message`, with the thread's history, the
message's staged uploads and `mc_plus_jobs.last_run`). Everything is read and checked first
-- each source, the LoRA plan (`mc_plus_loras.plan`: a LoRA goes to every macro the message
saves that can load it), the room for the new macros, each name (one of the
conversation's words, one taken, the same twice), each update's plan -- so one refusal
saves nothing; then the updates are written (`update_plan`, `write_update`) and the new
macros made. The answer is `{saved, said, used}`; a message that saves nothing is 404
`unknown_macro`, which the page sends as words, and every other refusal 409, said on the
status line. The log names what was saved and of which macro, never a file of yours
(`mc_plus.logged`).

`@NAME.update` takes `@forge.lora` the same way (2026-12-12's "add a lora" for a macro of
yours): what it saves gets the message's LoRAs last, even before it has run here. Alone it
goes the way it always went (`/plus/loras/save`). A macro of a file's settings cannot be
saved into, and both sentences now say `.new` saves it as a new macro.

### 60.4 The page

The store reads a message loosely (`NS.onlySaves`, `newWords`): whatever the server would
save alone reaches it, a message of `@NAME.update` alone still goes to `saveUpdates`, and
one with `.new` or `@forge.lora` goes whole to `saveMessage` with the tokens of its ready
uploads; on success the words leave the draft with the uploads the server read. The
panel's, the studio's and the room's Send ask it first. The room's @ list offers a `.new`
row beside `.update` after `@macro.` ("Save what it runs here as a new macro of yours, and
send nothing"), and after a picture you attached that holds settings, or a picture or video
of your folder ("Save its settings as a new macro of yours, and send nothing"); its query
now follows a quoted name past its closing quote (`ATTACH_QUERY`).

### 60.5 Checks and mutations

`tests/test_plus_new.py` (75, new): the three forms read, a full stop, capitals, a quoted
name, the longest macro, a LoRA's word; alone; a copy and its name chosen; what the last run
used, and without a run the thread's LoRAs; the message's LoRAs, only to the macros they
fit; two at once; every refusal, and one saving nothing of the rest; a picture of this
message, one the thread ran, one by its cards' name, a fresh upload over the thread's; a
file of the folder and its refusals; its prompt kept through an edit and run; `.update` with
a LoRA; `current_setup`; the log. `tests/test_plus_new_conversation.py` (14, new): the
user's two cases through Send, Forge's runs and the route; what the route answers; the last
run's fixed seed saved; an attachment of an earlier message; Send, an edit and a thread
turned off by hand. `tests/test_plus_new_js.py` (34, new, node): what the store reads,
against `mc_plus_new`'s own reading of the same messages; the routes it saves by, the
uploads it sends and takes off, words typed meanwhile, refusals; the panel's Send.
`tests/test_plus_new_page.py` (13, new, Chromium): the room's @ list rows and its Send.
`tests/test_plus_reference.py`'s cap is 18,500 words.

Every check was put to the mutation that must break it: 121 -- 85 of the server's half and
36 of the page's. Of the server's, 78 were caught at first; 6 once a test was written for
each -- a new name in capitals after a picture the thread has not, more LoRAs than a macro
keeps after a run, the page's own `.update` of a picture's macro, a thread turned off by
hand, and through the route the last run's fixed seed and an attachment of an earlier
message -- and the last, the thread's LoRAs merged over a run, once it was stated as the
change it meant: as first written it moved a line and changed nothing. Every one of the
page's was caught at first. Code that changed nothing was found while choosing them and
taken out: `.new`'s guard against every word of the conversation's, which `mc_plus.resolve`
refuses already -- narrowed to `@forge.lora.`, so a macro named `forge.portrait` is one --
and its two lookups of a macro's name, made one; the update loop's checks for a temporary
macro and a file's prefix, which `resolve` answers; the new name's format, which its reading
guarantees; the object reader's `info` guard before a `.new`, which its match holds;
`macro_of`'s rule for a token, which only an upload of this message has; `save_last_run`'s
unused `extra` and `current_setup`'s unused answer; `newWords`' dedupe; and the room's
filter for an upload on its way, which holds no settings yet.

Not run on the user's machine or against a real Forge. If a `.new` says nothing, the log's
*Conversation+ saved @NAME, a new macro of ...* line (or its absence) says whether the server
saved it, and the status line says why not.

## 61. Back to back, the model a run finds loaded stays loaded (2026-12-12)

The user, with `model_chain.log` after updating: "I asked the LLM to make 3 images, and it
seems that my ram / vram is being impacted even though the model does not change"; then "And
that does not explain why Forge Neo is reloading models", and "If the model that is
currently loaded is the same, and the lora are the same values and strength, there should
be no reload!" They had noticed that a Generate on the tab at the same settings had no
delay, and offered to have Conversation+ "artificially nudge" Forge with one first: "I hope
there is an easier way, but lets consider that if we have to." There was an easier way.

### 61.1 Why

Read against Forge Neo's own `process_images` (its head, `8ab9917`): the run's override
settings go in through `set_config`, and a change of `sd_model_checkpoint` or of
`forge_additional_modules` -- the VAE/TE list -- calls `main_entry`'s `checkpoint_change` or
`modules_change` and then `refresh_model_loading_parameters`, which raises
`processing.need_global_unload`. After the run, `set_config(stored_opts)` puts the page's own
selection back the same way, and raises it again. At the next run's start,
`manage_model_and_prompt_cache` asks `forge_model_reload`, which returns at once when the
loaded model's `forge_hash` is the parameters asked for, and then, with the flag raised and
nothing just reloaded, calls `unload_all_models`: every model is freed, every patched weight
unpatched -- a LoRA merge undone -- and the prompt cache cleared.

A macro made from a picture carries the picture's VAE/TE list (§37, §40); the user's tab had
another selected. So every run set the macro's list (flag raised, the model the last run's),
every restore set the tab's (raised again), and every next run unloaded the very model it
then asked for: in the log, Stage 1's 13.1 GB moved back from system RAM and the five LoRAs
merged again, run after run. A Generate on the tab changed nothing, so it unloaded nothing.

### 61.2 The fix

`mc_plus_forge.keep_loaded_model`, which a wrapper of Forge's `manage_model_and_prompt_cache`
asks before Forge's own function runs (`install`, from `on_app_started`; `uninstall`, from
the script's unload hook, puts Forge's back). It lowers the flag only during a Conversation+
run (`_this_run`: the run's task is Forge's current job), only while Forge's loader holds a
real model (`_real`, not Forge's placeholder) whose `forge_hash` is the parameters this run
asks for, and only when that model is the very one, at the same hash and the same online
LoRA mode, that the last Conversation+ run left (`_note_ran`, after Forge's function returns,
keeps a weak reference). Then `forge_model_reload` keeps the model, nothing is unloaded, and
Forge's own LoRA loader compares its own hash -- the files, their strengths, the online mode
-- and merges again only when one of them changed. `mc_memory`'s warm swaps lower the same
flag for the same reason (handoff 27). Everything else is Forge's to decide: another
checkpoint or VAE/TE, a model Forge has freed, a run of the tab's, the online-LoRA switch
changed, a flag that cannot be read. Nothing on the tab changes, and no nudge is needed.

The log says it once a model: *Model Chain: Conversation+ kept krea2 on the card with its
LoRAs — Forge would have unloaded it only because the run's checkpoint or VAE/TE is not the
one selected on the page, which Forge puts back after each run*. The model is named as Forge
names it; nothing of the user's is in it.

### 61.3 Checks and mutations

`tests/test_plus_keeps_the_model.py` (24, new) stands in for Forge Neo's own decisions --
`set_config`, `refresh_model_loading_parameters`, `forge_model_reload`, `unload_all_models`,
`manage_model_and_prompt_cache` and `process_images`, in the order the head runs them -- and
first shows Forge alone unloading the model in two runs of three for a macro whose VAE/TE is
not the tab's, and nothing for the tab's own settings. Then: the wrapper keeps it; what is
left to Forge (another checkpoint, another VAE/TE, a freed model, a placeholder, a run of the
tab's, the online-LoRA switch, an unreadable flag); the wrapper installed once and put back,
never stopping a generation, and Forge's failure forgetting the model; the registration at
app start and the unload hook; the log line once a model.

Every check was put to the mutation that must break it: 25. Of the first 24, 20 were caught
at first; three more once the tests put the macro's VAE/TE in place before asking -- the
hash check had refused first -- and ran a macro twice before the uninstall; and the fourth
took out a check in `_note_ran` that `keep_loaded_model` makes again, which was removed. The
25th, written after, is caught.

Not run on the user's machine or against a real Forge. If back-to-back runs still reload,
the log's *Conversation+ kept … on the card* line (or its absence) says whether the model was
kept, and Forge's own *Stage 1 has … GB of weights in system RAM* says it was not.

## 62. A picture keeps the reference settings it was made under (2026-12-13)

The user, of Krea 2 Edit V2 (eduardoabreu81's krea2-edit-forge-neo, read and never copied):
"I just need them to be set again when I load a macro ... Subject boost and subject
placement are really important for recreating an image again with the edit ... if those
aren't being set in the PNG info today, then I need it to be saved by our extension so it
can be reloaded or fetched again for Conversation+"; then, of the gap found, "Yeah, let's fix
that."

### 62.1 What was there and what was not

A snapshot macro replays all eight of V2's controls by their element ids, as it does every
script's (§15), and V2 writes its own keys into a picture it ran in (`Krea2 Edit V2: <fit>`
always, the boosts and placements when they are not the defaults), which Forge's paste --
and `frozen_from`, which reads a picture's infotext as Forge's paste does (§37) -- hands
back to V2's controls. What no picture carried was the two settings an edit is read under:
Krea 2's `[Krea2] Enable Reference` (`krea2_do_reference`) and MOSS-Image's Reference
Method (`moss_do_reference`), and the reference size (`reference_max_side`). They are
Settings-page options with no infotext name, so a macro made of a picture ran under
whatever the Settings page said when the macro was made (`references_now`, §20): a picture
made with Enable Reference on, made into a macro on a day it was off, edited nothing.

### 62.2 The fix

The card turns script's `process` -- after Forge has applied the run's override settings
and loaded its model -- calls `mc_plus_forge.record_references`: for a generation from
pictures (img2img's, or ImageStitch's gallery with ImageStitch on) on a Krea 2 or MOSS-Image
model, it writes the family's reference setting and the reference size into the picture's
infotext as `msr_<key>` (`msr_krea2_do_reference: True`, `msr_reference_max_side: 1024`),
never over a key already there, never a value that is not a plain one, and never raising.
Every generation that makes such a picture records it, Conversation+'s and the tab's alike.

`mc_plus_objects._forge_macro` reads them back through `picture_references`: each recorded
value is read as its setting's own kind (a switch from its words, a number as an int where
the setting is one, a choice only among the setting's choices) and taken over the Settings
page's; a Krea 2 picture with no record but V2's own key (`MADE_WITH_REFERENCE`) was made
with Enable Reference on, since V2 runs only then, and says so. What the picture does not
say is the Settings page's, as before. One log line says which settings a macro took from
its picture, by Forge's names; nothing of the user's is in it.

### 62.3 Checks and mutations

`tests/test_plus_picture_references.py` (29, new): what a picture records (img2img, the
three ImageStitch cases, no picture, MOSS-Image, another family, an unregistered size, a key
already there, a value that is not plain, a failure that is swallowed, the record read back
through a stand-in of Forge's parser); what a macro of it runs under (the record taken with
its kind, choices, words that cannot be read, V2's key, which only a switch takes, the
record winning, nothing said, nothing changed in place); a macro of a picture through
`@object.info`, with its log line; and the turns script's hook. Of 27 mutations, 25 were
caught at first; one more once a test gave a choiceless MOSS-Image setting, and the 27th
took out a guard `record_references` already makes, which was removed.

Not run on the user's machine or against a real Forge. If a macro of a picture still edits
nothing, the picture's PNG Info says whether it carries `msr_krea2_do_reference`, and the
log's *runs under the reference settings the picture was made with* line whether the macro
took it.

## 63. Send to Conversation+ from Mini Paint NEO's Clipboard (2026-12-13)

The user: "I want an option within clipboard to send to Conversation+, and in that mode it
should just attach whatever I wanted to send as a part of the sending message, as if I
attached it manually. So I could also delete it from the Conversation+ ui. Does that make
sense? It should be the same location as the other send to options. Just one more option."

### 63.1 The way in: `window.mcPlus`

`javascript/forge_assistant_plus.js` gives other page scripts one object, read by name:
`window.mcPlus = {version: 1, available, attach}`.

- `available()` says whether the room is on the page (LLM Studio built, Conversation+ in it),
  for a sender to offer it at all.
- `attach(files, {from})` takes Blobs (Files keep their names) and answers
  `{ok, code, message}`, the message a sentence the sender can show. It opens LLM Studio's
  tab through the Forge Assistant's own switch (`switchWorkspace`, which leaves and takes up
  focus mode as a press does), presses Conversation+ on LLM Studio's workspace radio as a hand
  presses it, waits for the room to be on screen with its store read, leaves Learn's
  conversation for the thread it came from, and waits for a thread of the room's own bank,
  read: the one it is on; on none, the one `keepToBank` would open, asked again even when the
  same move was asked before (`findThread`); a new one only when the character has no
  Conversation+ thread at all, started once. Then it hands the files to the Forge Assistant's
  `pickFiles` into the room's own draft -- the room's paperclip, exactly: a picture beside
  what the message carries, each a chip with its ✕, a video to the trimmer -- and says on the
  room's line where they came from.
- Every wait looks at the page alone every 100 ms, holds nothing open, and gives up after 20
  seconds. A refusal after the tab opened is also said where the sender now is -- the room's
  line, else the Forge Assistant's -- and so is in the log; a thread that could not be started
  has said why already. Codes: `nothing`, `no_assistant`, `no_tab`, `no_room`,
  `no_character`, `no_thread`, `failed`.

### 63.2 Mini Paint NEO's half

Its Clipboard offers **Conversation+** as the last entry of Send selection to
(`PAGE_DESTINATIONS`), listed only while `mcPlus.available()` says so. The send plan hands
over the file's own bytes, as PNG Info's does, so a picture's settings go with it and
`@object.info.attach` reads them; the page makes them a File and calls `attach` with
`{from: "the Clipboard"}`; a refusal is that sentence, toasted and in Mini Paint's journal,
and the server records the send as it records PNG Info's. Its `docs/clipboard/CONTRACTS.md`
is the other half.

### 63.3 Checks and mutations

`tests/test_plus_from_page_page.py` (27, new) runs the room of `test_plus_page` with the
Forge Assistant's tab switch and LLM Studio's radio stood in for: attached into the room's
draft as the paperclip attaches, several at once, the line, the radio pressed only when not
already on Conversation+, a room not on screen and a store still reading waited for, a thread
not read yet, an ordinary conversation's thread never taken, no thread started before the
bank is read, one started once (and a refusal said at once), a thread of the bank whatever
its switches, a room left on no thread, Learn left, every refusal and where it is said, a
failure an answer, a view unreadable at one look, and `available()`. Of 37 mutations of
the first build, 36 were caught; the 37th took out the tab switch's own guard, which the
shell's check makes too, so the guard was moved into that check and a test of a shell
without the switch catches it. Twelve more, of what followed -- where each refusal is said,
`available()` -- were all caught. Two rejection handlers nothing could reach had been
removed before.

The radio is the one thing those checks stand in for that Gradio decides: LLM Studio's
workspace list is one `gr.Radio` in a sheet it keeps hidden, so `attach` presses a control
nobody can see. `tests/test_plus_mode_radio_live.py` (opt-in through `MC_GRADIO_PYTHON`,
on both bundles with `MC_FORGE_ROOT`) builds that list as `mc_llm_studio` does -- its own
choices, read from its source, in the hidden sheet, Conversation+'s workspace holding the
room `mc_plus_panel` builds -- and runs `chooseRoomMode` as the page script has it: the
press is made, Gradio runs the list's change once with Conversation+, Conversation+'s
workspace shows and no other, the room is on screen as its own IntersectionObserver judges
it, and the sheet stays shut. Four mutations each fail it: the choice's label asked for in
place of its value, the choice checked without a press (Gradio hears nothing), another
list's id and another room's. Mini Paint NEO's checks are its own (its CLAUDE.md).

## 64. The prompt a macro was made with, told only when asked (2026-12-13)

The user: "Also, i would like the prompt that that macro was created with to be in the
macro. The LLM should be able to see it when i ask it to look at it or edit, but
otherwise, it should not."

### 64.1 What it is, and where it is read from

`mc_plus_macros.made_with(record)`. A macro saved with `.new` from a picture's or a video's
settings answers the prompt that picture was made with (`prompt.own`, §60). A WanGP macro
answers the prompt WanGP's form held, from its snapshot's settings. A Forge macro answers
what the tab's Prompt box held, found among Generate's frozen values by its element id
(`mc_plus_forge.prompt_held`: `txt2img_prompt` or `img2img_prompt`, as the literals are
found). Its LoRA tags are taken out, as the snapshot showed it, since the macro keeps its
LoRAs apart. A `__wildcard__` stays where it was typed: the snapshot moved it to the Negative
Literal, but the box held it.

It is read from the snapshot the macro keeps, so every macro saved before has it.
**Retake snapshot** brings the new one, and `@NAME.update`, which saves beside the
snapshot, leaves it. It is held to a fixed prompt's length, `""` for none or for a snapshot
it cannot read, and it never raises.

### 64.2 When the model is told it

`mc_plus.asked_in` gains `prompt`, for a message that:

- asks to look at something that is no picture or video (`LOOK_AT`: look at, over or into;
  inspect, examine, review). Each `@` name is read as a macro's (`MACROREF`) or not
  (`MEDIAREF`, `NOT_A_MACRO`: `@image`, `@video`, `@media`, `@object`, `@wildcard`,
  `@forge`), so "look at @image.3" asks nothing of a macro;
- asks to edit a macro (`EDIT_A_MACRO`: edit, rewrite, revise, modify, tweak, change,
  adjust, update, improve, rework or alter, followed by a macro's name, "the macro" or
  "its prompt"). A bare "edit" is no edit of a macro: "make an edit of @image.3" is an
  edit of a picture;
- says "prompt" with a word that reads or changes one (`ABOUT_A_PROMPT`): "what was its
  prompt", "change the prompt", "the original prompt", "the same prompt". The words
  "negative prompt" are taken out first (`NEGATIVE_PROMPT`): "what is in the negative
  prompt?" asks about Forge's Negative Prompt, a setting of its own (§55), and nothing of
  this;
- or asks about all the settings (`EVERY_SETTING`).

Then `data_lines` adds, after the macro's other values, *As the user asked, the prompt it
was made with:* with the prompt on the lines after it (or *It was made with no prompt.*).
It goes with the macro's guide for that request alone, as §55's values do: never saved
with the message, so llama-server's cache of the conversation is as it was.

It goes only for the macros a message names or the thread pins, since only theirs go with
guides. It never goes for a macro of an object (`temporary`), whose guide states its
prompt already (§55.5). A macro with a fixed prompt still runs when named, with no model
and no guide (§16, way D), so nothing carries it there; its editor shows it.

### 64.3 The editor

**Made with** follows **Prompt** and, on a Forge macro, its two literals, which go round
the prompt that runs and stay together; a WanGP macro has none, so there it sits under
**Prompt**. It is a `<details>`. Shut, it shows its first line
(`MADE_WITH_GLANCE`, 80 characters, then an ellipsis); open, it shows the whole as
written. It is read-only: the form's `read()` never sends it, and it is hidden for a macro
made with no prompt. **Retake snapshot** draws it again (`setMadeWith`). Its hint: *The
prompt its snapshot was taken with. The model sees it only when you ask it to look at this
macro or to edit it.*

A new snapshot's form shows it too: the snapshot's answer carries `made_with`
(`mc_plus_api._shown`), from the same function the saved macro answers with. The page gets
it through `public()`, never the settings it comes from, and Learn's list of macros does
not say it.

### 64.4 Checks and mutations

`tests/test_plus_made_with.py` (56, new) holds what a macro keeps -- WanGP's form's prompt,
the tab's box by its id on either tab without its LoRA tags, a wildcard as typed, a picture's
own for a macro saved of one, none from a snapshot it cannot read and nothing raised, a fixed
prompt's length, an update that leaves it, the page shown it and never the settings -- what
a message asks (fifteen that ask, thirteen that do not -- the negative prompt among them --
all the settings), what goes with a
guide and when (asked, not asked, no prompt, a macro of an object, a whole message's
decision named and pinned), and WanGP's form state off a Settings list.
`tests/test_plus_made_with_page.py` (8, new, Chromium, with the extension's own stylesheet)
holds the editor's fold: after the literals on a Forge macro and under Prompt on a WanGP one,
shut to a line, open to the whole as written, a short one whole, none for no prompt, nothing
of it saved, a retake and a new snapshot's form.
`tests/test_plus_api.py` gains three: the snapshot's answer, the saved macro and the list,
the Forge tab's box, a retake. Of 30 mutations -- the rule's four ways in, a picture's names
read as macros, an edit of anything, the temporaries and the always-told, the no-prompt
sentence, a picture's own, the cap, the strip, a raise, the public view, the Settings list,
the tab, the LoRA tags, the lines, the snapshot's answer, the retake, the hidden row, the
glance, the new form, the collapsed text, the open fold's glance, the negative prompt read as
a prompt and the fold put back between Prompt and the literals -- every one fails a check.

The first full run found the last two. The fold first stood between **Prompt** and the
literals, and the literals' own check (`tests/test_plus_page.py`, §20) holds the two right
after **Prompt**; and "what is in the negative prompt?" read as asking for the prompt, which
a check of §55 (`tests/test_plus_read_settings.py`) holds to the Negative Prompt alone. A
message that asks about all of a macro's settings is told the prompt it was made with too,
and that check was translated to say so.

## 65. A WanGP macro refused with "Unknown setting: lset_picks" (2026-12-13)

The user's `@ltx25.new` (LTX 2.5, first frame to video, with a LoRA schedule) was refused
at its press with *WanGP declined the queue request; check the WanGP page for details.
Unknown setting: lset_picks. Model-specific options belong in custom_settings.*. It was
refused the same way after a restart, a new video and a fresh snapshot ("I didnt get this
error in earlier repo commits").

The schedule was not the cause. Wan2GP v21.10 (`9dd430f`, 2026-12-10) checks every task's
setting names (`shared/utils/setting_names.py`), at the press (`validate_task`) as when its
queue loads the task. The form WanGP records for a model carries its LoRA-preset box's
memory beside the settings (`lset_name`, `lset_filter`, `lset_picks`). WanGP's own Generate
takes all three out (`process_prompt_and_add_tasks`); nothing of Mini Paint's did. So every
snapshot froze them, and every Clipboard press composed them too.

The fix is in Mini Paint NEO's control plane: no compose answer, and no task it checks or
submits, carries the three (`control.FORM_STATE_KEYS`), whatever the task was composed
from, a macro frozen before included. No bridge is reinstalled; Forge is restarted. Here, a
WanGP macro's Settings list leaves them out too (`WANGP_LEFT_OUT`), for macros
snapshotted before. Mini Paint's CLAUDE.md has the trap, and its
`tests/test_clipboard_executor.py` (`form_state_checks`) stands in for v21.10's check.

## 66. Again edits your picture; a branch shows its media; each picture once (2026-12-14)

The user: "when I retry a previously run generation ... I feel like the retry is not
using my input image, but the images that were created by the LLM"; "when I load a
thread on a different browser or start a new thread in the same session, not all of the
media loads ... When I look into Gallery, I see the same media over and over. Can you
confirm that it's only one file on my disk? ... it should be recallable by any thread
that needs that content."

- **Again and Re-roll prompt.** Round 122 gave an edit the picture your message carried
  when its jobs were made; Again copied the job, so a job made before that round kept
  `@output.last` and edited the newest picture a macro had made. `again` now finds the
  message the reply answers and gives every run it makes your message's first picture
  again (`_pictures_before`, `_only_your_pictures`). A message with no picture leaves
  the call's picture as before.
- **A branch's cards.** A branch copied its replies but not the jobs their conversation
  kept (`extra["plus_jobs"]`), so a branch -- Branch, Edit's Branch and send, Retry on an
  earlier reply -- drew no card and listed nothing a macro made. A branch now carries
  them (`mc_plus.carry_replies` in `_branch_from`); a branch made before finds them where
  they were kept, by the reply's digest, for a reply that calls a macro and keeps none
  (`mc_plus.reply_jobs`, read once every ten seconds a character), used by the snapshot,
  `for_thread`, the media list and `_locate`. Again on such a card runs in the thread
  pressed (the page sends `thread`; `adopt_jobs` keeps the branch's copy first).
- **A deleted thread.** Its jobs and their files went with it, a branch's copies
  included. The delete reads what its replies showed first (`_jobs_kept_by`), and a job
  another thread still shows is kept and is that thread's (`mc_plus.keepers`).
- **One file, listed once.** A picture of yours is kept once by its content hash in the
  character's folder; what a macro makes once in the outputs folder. The Gallery listed
  every thread's copies of a branch's messages: each item now has what it is on disk
  (`listing(..., identities=True)`: a macro's output, else the kept file) and is listed
  only in the oldest thread it is in.
- **From another thread.** A hold in the Gallery on another thread's picture or video
  uploaded its file again (a macro's picture as a new JPEG). It now sends its number and
  that thread (`media.thread`), the server reads it there and attaches the file it keeps,
  numbered in this thread with the macro's output sharing that number (`Found.source`).
- **Tickets.** A picture's address on the page (`mc_llm_attachments.serving_url`) was one
  of the newest 4,096; a Gallery of many threads passed that and older pictures stopped
  loading. It is 200,000 now, looked up by file.

Checks: `tests/test_plus_media_once.py`, the Gallery tests in `tests/test_llm_media.py`,
`TestAttachedFromAnotherThread` in `tests/test_plus_attach.py`, and the page's in
`tests/test_plus_gallery_hold_page.py`, `tests/test_several_pictures_js.py` and
`tests/test_plus_page.py`.

## 67. Several pictures for one edit; SDXL macros (2026-12-14)

The user: "i want krea2 image edit and moss image edit to support two input images ...
when i attach an image to a message, i need the LLM to know about them in the order they
were attached, so i can refer to them in my message, like "image 1", or "the second
image" ... if attach more than what the macro needs, than take the first in order ...
also, lets make support for SDXL macros!"; then "lets support up to 3 images for krea
image edit v2. also a macro should not require the number of images ... its only a
problem if we send more than the supported limit"; and "edit models allows input images
but should not require it, let forge handle".

### 67.1 What Forge reads

Forge Neo's Krea 2 and MOSS-Image engines put the Img2Img picture (`ini_latent`) first and
ImageStitch's (`ref_latents`) after it, one list of references, and set no limit of their
own. Krea 2 Edit V2's README describes the same order. So the limits are Conversation+'s:
`mc_plus_macros.PICTURE_LIMITS` -- Krea 2 3, MOSS-Image 4, SDXL 1 -- and
`picture_limit(record)`, 1 for anything else.

### 67.2 The order

`mc_plus.labelled` marks a message of several pictures `[picture 1: @image.N] ...`
(`ORDERED_LABEL`); a message of one keeps `[@image.N]`. `mc_llm_media.LABEL` and
`your_words` read both. A call's `picture` holds one reference or several
(`picture_refs`, `inputs_of`); `first` and `last` stay one. `decide` hands `settle` every
picture the message carries, and a named or pinned edit the reply did not call is called
with all of them; the check's answer may name several. `_only_your_pictures` gives an edit
every picture your message carried, in order, unless its call names only yours, whose order
it keeps.

### 67.3 The run

`mc_plus_jobs._inputs` loads at most the limit, first to last, and says on the card what
was left out ("It reads 3 pictures, so ... were left out."). `mc_plus_forge.prepared` takes
`references`: on Txt2Img the gallery holds the picture and then them; on Img2Img the picture
is the input and ImageStitch is switched on with the rest -- left as the snapshot had it
when there are none. An edit with no picture runs with none (`needs_picture` is a first
frame to video's alone); the old fallback to the newest picture of an earlier message
(`given`) is a video's alone now.

### 67.4 SDXL

`SDXL` is a Forge family: recognised by `mc_arch`'s `sdxl` key at a snapshot and in a
picture's settings (`mc_plus_objects.family_of`, its file's name too), its LoRAs by Forge's
`xl` UI Preset and "SDXL" in a base model. A snapshot with ImageStitch on is refused
(`reference_refusal`); a Txt2Img macro of an SDXL picture's settings takes no picture. Its
sizes are the shapes at 1 megapixel (`mc_plus_size.FAMILY_AREAS`), its guide asks for short
phrases. A macro of any family but Krea 2 runs with Creative Mode and Spatial Layout off
(`mc_plus_forge.CREATIVE_SWITCHES`), which the Krea 2 checkpoint guard would refuse it for.

### 67.5 Checks

`tests/test_plus_pictures_in_order.py` (21), `TestSeveralPictures` in
`tests/test_plus_forge.py` (5) and one in `tests/test_plus_objects.py`; tests that used SDXL
as "another model" use Flux now, and those of an edit refused for want of a picture use a
first frame to video. Twenty mutations, each failing a test, two once a test was written
for each.

## 68. Flux.2 Klein 9B macros (2026-12-15)

Asked: "lets add support for flux klien 9b macro. That model is able to support both text
to image and reference to image (edit)."

`klein` is a fifth Forge family (`mc_plus_macros.KLEIN`, *Flux.2 Klein 9B*), taken from
`mc_arch`'s `flux2_9b` key at a snapshot (`mc_plus_api.FORGE_FAMILY`) and in a picture's
settings (`mc_plus_objects.ARCH_FAMILY`; a GGUF by "klein" and "9b" both in its name,
`FAMILY_WORDS` now asking every word of an entry). Its kinds are Krea 2's: New image on
Txt2Img, Reference to image with ImageStitch, Image edit on Img2Img. It reads up to 4
pictures (`PICTURE_LIMITS`), Black Forest Labs' published limit for Klein. Its reference
setting is Forge Neo's `klein_do_reference` (`mc_plus_forge.REFERENCE_OPTIONS`), on by
default, kept with the snapshot and handed to every run like the others'; an ImageStitch
snapshot with it off is refused (`reference_refusal`). Its LoRAs are known by Forge's
`klein` UI Preset and "Flux.2 Klein 9B" as a base model (`mc_plus_loras`); that preset holds
4B's LoRAs too, which only a base model naming 4B tells apart. Klein 4B (`flux2_4b`) is not
a family: none of 9B's LoRAs run on it. Sizes are the three areas MOSS-Image and Krea 2 have,
on Forge's grid; its guide asks for full sentences, the subject first. Creative Mode and
Spatial Layout are off for it, as for every family but Krea 2.

Checks: `tests/test_plus_klein.py` (14) and Klein's row in the Creative Mode check of
`tests/test_plus_forge.py`. Nine mutations, each failing a test.

## 69. How to prompt it: system defaults, yours, and a macro's own (2026-12-15)

Asked: "there should be a system default "how to prompt" for each macro variant. Krea 2
edit should be different than Krea 2 text to image, for example. But on top of that, i
should be able to set a default that overrides that. It is separate, and if i dont like
the default override, i should be able to set it to the system default ... i just the
ability for new macro to inherit my customized one. From there, should still be able to
make a custom "how to prompt" specifically for a macro that is not seen or inheritted by
other macro." Two choices put to the user and answered: a macro does not follow a default
changed after it was made ("After a macro is created, its content should only be
explicitly updated ... Once the macro is built, dont change that"), and a reference to
image and an image edit are separate variants.

### 69.1 Three layers

`mc_plus_guides` holds them. **The system's** (`SYSTEM_GUIDES`): one text for each model
and variant, `(family, variant)`, where a variant is a kind with an edit made through
Txt2Img's ImageStitch its own, `reference` (`variant`): Krea 2, MOSS-Image and Flux.2
Klein 9B each have image, edit and reference; SDXL image and edit; MiniMax H3, LTX 2.3
and LTX 2.5 video and frame_video, LTX 2.5's LTX 2.3's. They replace the one text a model
had with a sentence a kind (`DEFAULT_GUIDES`, `_GUIDE_TAIL`, gone), so Krea 2's edit says
how to word a change, not how to describe a picture. **Yours**: one text per model and
variant in `plus-guide-defaults.json` in the LLM data folder (`set_your_guide`,
`your_guide`), an empty one taken away; a damaged entry or file leaves the system's. **The
macro's own**: its `guide`, as before.

### 69.2 A copy, once

`mc_plus_macros.create` and `temporary` (an object's macro) take `starting_guide` -- yours,
else the system's -- into the new macro; nothing writes a macro's guide after that but an
edit of it, so a default set, changed or cleared later reaches no macro made before.
`default_guide` answers the system's alone. A macro the page sees carries both texts for
each kind it may be (`default_guides`, `your_guides`); a snapshot's answer carries them and
the text its form starts with (`guides`, `mc_plus_api._guides_for`).

### 69.3 The form

Under **How to prompt it**: **Use system default** and **Use my default** (shown only when
you have one) put that text in the box, saved with the macro; **Save as my default** posts
the box to `POST …/plus/guide-defaults` (`guide_default_set`) for the macro's model and
variant, refusing an empty box; **Clear my default** asks once more and posts no text. A
line under them says whether your default is set for that model and kind. A new
snapshot's box follows **Makes** with your default, else the system's, until it is edited.
**Default guide**, which put back the one text a model had, is gone.

### 69.4 Checks

`tests/test_plus_guide_defaults.py` (37) and `tests/test_plus_guide_defaults_page.py` (8,
Chromium); one setup in `tests/test_plus_macros.py` translated from `DEFAULT_GUIDES` to the
text's opening words, and the guide's labels and word cap in `tests/test_plus_guide.py`.
Seventeen mutations: thirteen failed a test at first, three once a test was written for each
(a cleared default left in the file, an entry that is no text, a reference macro's Save
sending its variant), and one took out a rule the pop-over's own `[hidden]` rule already
makes, which was removed.


## 70. The room's top bar, a floating Jump to latest, fading edges (2026-12-15)

Asked: "We dont really need the conversation+ controls to always be there, ive seen other UI in
apps where there is a top bar that only shows up when you drag / scroll down on the view ...
Scrolling to see the most recent content would make it hide again"; "we should be able to
combine the header in general, with the LLM studio settings ... I want the conversation thread
and the reply area to be the full view, just below the forge UI tab bar to the bottom of the
display"; "Don't forget, i still need the status bar for the conversation"; of Jump to latest,
"It shouldn't take a whole row, i expected it to be a floating button on the conversation
canvas"; "it would be nice if the chat bubbles did not abruptly cut off"; and "I get some weird
wasted blank spacing after i submit a retry sometimes". Conversation+ only, at the user's word.

### 70.1 The stage

The studio (`forge_assistant_studio.js`, the WanGP studio and the room alike) puts the
transcript in a `.stage`, `position: relative`, with **Jump to latest** absolutely placed over
its foot: it takes no row, and the transcript's height is the same whether it shows or not.
The transcript fades at its top and bottom edges by its own `mask-image`, its padding as deep
as the fade (`--fade`, 18 px), so its ends read clear.

### 70.2 The top bar

`Plus.build` moves the head and the bar (Ask first, BBox, Pin, Batch) into a `.topbar` laid
over the top of the stage, marked `data-mc-llm-bar`, with LLM Studio's **☰** at the head's
start and its model chip at its end (`pressLlm` presses `#mc-llm-menu` and `#mc-llm-runtime`;
`copyChip` copies the chip's words when the bar shows; under 440 px of room the character's
name is left out, a container query on the bar, so the thread list keeps its 140 px). `wireBar`: shown (`data-open="1"`) on
any scroll up -- it is hidden only at the end, where the layout never scrolls the conversation
up, so any scroll up from there is the reader's -- hidden on coming to the end
(`barScrolled`), kept while the conversation has nothing to scroll or a control of the bar has
the keyboard (`barNeeded`, `syncBar` on its `focusout`). Hidden, it is translated up out of the
stage and `visibility: hidden`, so it takes no keys. The transcript keeps the bar's height
(`--topbar-h`, from a ResizeObserver on the bar) above its first message.

The Last line goes before the status line, over the composer; the banner and Learn's bar stay
in flow above the stage.

`markFull`: while the room is drawn (a ResizeObserver on it), `#mc-llm-studio` carries
`data-mc-plus-full`, and `style.css` hides `#mc-llm-shellbar`; the room then asks LLM Studio to
fit it again (`window.mcLlmFit`, which `llm_studio.js` publishes), since it moved without a
click or a resize. `close` takes the attribute off. LLM Studio's sheet tap-outside reads a
press in the room's top bar as not outside (`inRoomBar`, by the event's composed path).

### 70.3 A card's height

`keepCardShape` sets a card's `min-height` to the card before it only while a run of its call
is still being made or the reader chose one of its runs in the row (`this.chosen`); once
neither, it is cleared, so a finished count leaves no empty room under its buttons.

### 70.4 Checks

`tests/test_plus_top_bar_page.py` (Chromium, 12): the bar at the end and after a wheel, a key
and Jump to latest; nothing to scroll; the first message clear of it; LLM Studio's bar hidden
and its buttons pressed from the room; the attribute taken off; the status and Last lines;
Jump to latest floating; the fade; a card's height once nothing is made; focus; the chip.
Twenty mutations, each failing a test but the standard `mask-image` taken out, which Chromium's
prefixed one still draws (kept for every engine). Not run in a Gecko build or on the user's
machine.


## 71. A layout made into a picture, the @ list's history, @ names in Conversation+ alone (2026-12-15)

Asked the same evening, after round 134: "When I use layout, I'm often intending to make an
image right away, so I would like the context to be passed to the model to look for the
request to create an image"; "everything from the @ symbol, I would like there to be some
sort of history where it pulls up the most likely result. I should be able to erase that
history in the settings menu ... if I type @d and I've been using layout over and over, it
should be the first result closest to the input field in order. This goes for images as
well ... The images should be per thread, whereas the tools should be across all
conversations"; and to the questions put back: "layout should always document in the
hidden files a bbox. The toggle in the UI for Bbox is just to tell the model to create an
image using Bbox or to not create an image using Bbox. Only when it's turned on should it
use that format"; macros ranked with the tools; videos as pictures; "a rolling window of
the last 50 tools used"; "at the server level"; and "I actually don't want any of these
tools to be available to the normal conversation mode. That @ symbol to open up a tool is
intended to only be used in the conversation+ mode."

### 71.1 The layout and BBox

`@deepvision.layout` writes its layout into the picture's note whatever BBox says. BBox on:
a macro named (or pinned) that takes a layout runs it, as in §70's round; with none, the
rounds ask one question more before the layout (`mc_llm_deep_vision.choice_question`,
held to a schema whose `make` is an enum of `""` and the names
`ops._layout_macros` offers -- your macros that take a layout), status *Deep vision:
choosing a macro…*, asked once more with the length alone when the schema is refused, a
late or unreadable answer choosing none. The layout is then written for the chosen macro,
the reply told it runs, and `mc_plus.settle(chosen=)` calls it with the layout as its
draft (*deep vision chose for its layout*). BBox off: `ops._reply_layout` answers `""`, so
a named macro runs from your words, and nothing is chosen.

### 71.2 The @ list's history

`mc_plus_history`: `used(text)` reads a message's @ names as the list names them, lowered
-- tools (a macro's only when it is one of yours) and `image.N`/`video.N`; `record` keeps
them after a Conversation+ message is committed (`ops._history_used`) and after a message
of saves alone (`mc_plus_api.save_message`), each list its last 50 (`WINDOW`);
`ranks(key)` answers `{name: count × 51 + last index + 1}`. `GET …/plus/history` answers
the tools and the thread's pictures; `POST {clear: true}` erases every list
(`CLEARED`); the media route puts `rank` on each item. A thread's list is forgotten with
it and carried by a branch (`mc_plus.forget`, `carry`).

The room (`forge_assistant_plus.js`) asks for the ranks with its list, again after 15 s,
for another thread and after a Send; `likeliest` sorts rows by rank, the rest in their
order; the list is cut to 8 and drawn reversed, the likeliest last, and a new list starts
on the last row. The words that go on to a name keep their rows. `mcMedia` keeps an old
picture named lately past its forty (`matching`) and draws those named lately under the
rest, the most named last (`nearest`). Settings has **The @ list** with **Clear @
history**, armed by the first press.

### 71.3 @ names in Conversation+ alone

`mc_plus.adopt` and `becomes_plus` no longer turn a thread on for a macro's name. `_plan_send`
attaches `@image.N`/`@video.N` only when `ops._plus_thread` (`becomes_plus` with the room's
word), and `_deep_vision` looks only in a plan that is Conversation+'s. LLM Studio's send box
has no @ list; the panel's and the studio's open only on a Conversation+ thread
(`NS.plusThread`, `quiet`).

### 71.4 Checks

`tests/test_plus_history.py` (16), `tests/test_plus_history_page.py` (6),
`TestAMacroChosenForTheLayout` in `tests/test_deep_vision_layout.py` (8), the plain-thread
tests in `test_llm_media_video.py`, `test_several_pictures.py`, `test_llm_deep_vision.py`
and `test_media_in_the_views_page.py`, and a ranking test in `test_media_list_page.py`.
Translated: the room's @ list tests read their rows from the box up and start their keys on
the likeliest; the tests of a macro's name turning a thread on now hold that it does not;
the tests of @ names in plain threads make their threads Conversation+'s. Thirty mutations
each fail a test, three once a test was tightened for each.


## 72. Qwen-Image 2.1 macros (2026-12-16)

Asked: "Let's add macro support for qwen 2.1 image and edit. also flux klien 9b image and
edit." Klein 9B's were already there (§68).

`qwen21` is a sixth Forge family (`mc_plus_macros.QWEN21`, *Qwen-Image 2.1*). Forge Neo has
had the model since 2026-10-07 (`backend/diffusion_engine/qwen21.py`, read at `48805ea`):
its guess class and its engine are both `QwenImage21`, now in `mc_arch`'s two maps under a
`qwen21` row of its own -- 16 px (a 16x VAE, no patching), CFG 1 as Forge's built-in preset
samples it, its edit through `qwen21_do_reference`. That setting is on by default and is a
deliberate mode, not Klein's always-on one: with it on the engine moves the img2img picture
into the references and drops its init latent ("enable Edit ; disable img2img"), so
`edit_is_default` is false and a low denoise is warned about in a chain. Reference support
is `REF_EXPERIMENTAL`: not checked on a GPU. `MODEL_FLAGS` already carried `qwen21`.

Recognising it arms the Krea 2 checkpoint guard against it, as the trap in CLAUDE.md says:
Creative Mode and Spatial Layout refuse a Qwen-Image 2.1 checkpoint by name now, where they
let an unknown one through.

As a macro: Klein's three kinds; up to 10 pictures (`PICTURE_LIMITS`), the Qwen team's
published limit; its reference setting kept and handed to every run, an ImageStitch
snapshot with it off refused (`reference_refusal`); LoRAs by Forge's `qwen21` UI Preset and
a base model that says 2.1 (`mc_plus_loras._says_two_one`, since the loose match takes
"Qwen-Image" alone for it); a picture's settings by `mc_arch`'s key, else a file name with
"qwen" and "21" once every mark is taken out (`FAMILY_WORDS` now read on the compacted
name, so "Qwen-Image-2.1" says "21" and "2512" does not); the three areas on Forge's grid;
guides of its own, an edit's asking for the change as an instruction, a new angle or pose
included. The 20B Qwen-Image before it (`qwen`) is not a family.

Checks: `tests/test_plus_qwen21.py` (21). Nine mutations, each failing a test.

## 73. Count is replies to your message (2026-12-17)

The user: "I'm actually trying to weigh out if i should change how reroll works ... tell the LLM
how many times to auto 'retry' its response. So if i tell it to make ten images with batch count
2, then i should get two replies, each with ten images"; "make sure they give the LLM the ability
to compose the most fresh prompt, so it does not get influenced by an effort to create the same
thing already due to reroll / retry"; and, of a reply that makes nothing, yes, it is answered
again too.

Until then (§27) a count above 1 re-rolled each call's prompt: the reply's words up to the call
were read again and written on, so the model read its own earlier prompt first.

- `mc_llm_conversation_ops._count_left`: a Send or a Send again in a Conversation+ thread whose
  Count is N starts a count of N - 1 more; a count's own reply carries what is left in its
  payload (`count_left`, accepted by the service's payload check for any generating action).
- `_next_of_count`, at the end of `_finish` for a completed reply: a REGENERATE of the last reply
  begun under the same scope, with no voice. Regenerate is the version path (`_plan_regenerate`),
  so every reply is built from the history before the reply -- the conversation as it stood at
  your message -- and never reads its siblings. Each request is its own (`ChatRequest.seed` -1,
  or the thread's fixed seed).
- `_counting` keeps `drain` waiting across the moment between one reply's end and the next's
  start.
- The window's look ahead (`_look_ahead`) waits until the last reply of a count: each reply
  would otherwise read the whole conversation again after a moved front.
- `mc_plus.batch_for` answers a count of 1 for every job; `mc_plus_jobs.count_runs` answers no
  runs. A WanGP card's sentence now says "Count writes more replies."
- The bar's Count list is unchanged in place and words but its titles say replies.

Tests: `tests/test_plus_count.py` (rewritten: the old file held §27's re-rolled runs),
`tests/test_plus_batch.py` and `tests/test_plus_limits.py` translated to one run a job.

## 74. A family of threads drawn as one, and the swipe (2026-12-17)

The user: "could you imagine this being a way to navigate branches? SO make it a swipe gesture,
that swipes the message and all message after it in the same branch ... set it to 3, and i get
back the three replies, and i respond to two of them. Like, those response could exist as
branches in the same conversation view. Even though they are really different threads, i am
navigating them in one page."

The storage is unchanged: branches are threads. What is added:

- **Where a branch came from**: `mc_plus.note_branch` keeps `branch_of = {thread, at}` in a
  Conversation+ thread's state, `at` the last message it copied -- one less for a branch that
  replaces the message it ends on (an edit, or one version kept alone), so both read as parting
  at that message. Called from `_branch_from` after `mc_plus.carry`, which copies the source's
  state first.
- **One version alone**: Branch takes `payload.version`; the copy's last message keeps that
  version only.
- **The family** (`mc_plus.family`, `roots`): every thread sharing the root of the branch tree.
  **Where they part** (`mc_plus.forks`): for each other thread, the number of leading messages
  the two share, by the copies on the way to their common ancestor (`_lineage`, `_shared`).
- **The snapshot** (`_plus_of`'s `forks`, `_forks_of`): `{index: {versions: {version: thread},
  others: [thread]}}` -- the thread that goes on from each version of this message (matched by
  the reply's digest), and those that part with words of their own.
- **The room** (`forge_assistant_plus.js`): `waysOf(row)` lists the ways, `paintVersions` draws
  ‹ n/m › (*Version* while all are versions here, else *Way*; beside the message since §76, at its foot since round 142), `turnVersion` selects a
  version, opens a thread, or makes a branch with `{version}` when later messages here follow
  another; `wireSwipe` turns it by a sideways swipe on the message's words (`touch-action:
  pan-y`, a third of the bubble or a flick, the click after it swallowed); `holdForkInPlace` and
  `putForkBack` keep the message where it was on the screen across the draw. The head's list
  shows a family once (`onePerFamily`, the listing's `family`).

Tests: `tests/test_plus_family.py`, `tests/test_plus_family_page.py` (Chromium).

## 75. The strip over the composer (2026-12-17)

The user: "make the gallery for the whole thread available, make it compact, make it hidden when
not needed, and make it able to show media in full screen like the current gallery, and make it
possible to go straight from gallery to the message it appeared in. Not to mention the right
click / long press to attach"; "above the composer below the 'jump to latest' lol. Near my
thumb, so i can flick scroll"; "The gallery in the strip should include it all".

- `GET …/plus/strip?character&thread` (`mc_plus_api.strip`, `mc_llm_media.strip`): the family's
  pictures and videos, a group a message of yours (shared messages one group), every version of
  every reply, each file once, `{thread, number, kind, url, tile, playable, label, index,
  version}`, every one of them, in the order of §124.
- The room: **▦** in the composer's row (`stripToggle`, kept as `plus-strip`), the strip before
  the Last line and after the stage (`drawStrip`), a numbered mark for each message with its
  words as its title, Gallery tiles (`galleryItem`), a hold through `galleryAttacher`, and the
  full view's **Go to message** (`goToMessage`: the thread, that version, the message centred).
  The full view draws Go to message for an item that carries `goTo`. The strip is asked again
  only when the thread, its revision or its jobs' outputs change, and never while hidden; it
  scrolls sideways with `overscroll-behavior-x: contain`.

Tests: `tests/test_plus_family.py`'s strip tests, `tests/test_plus_family_page.py`.

## 76. Always-shown ways, the strip's button, the top bar held, Settings' width (2026-12-17)

After #393 merged, with two screenshots: "The UI for switching between replies is not what i
expected ... I need something that is always present, that does not require me to tap
anything to see it. I was thinking of something to the left or right of the reply message
that has more than one reply"; "See the grid icon as well. Its no good, I need the look and
feel to match the other UI"; "i want it to hide anytime i scroll up! Drag down makes it
appear, drag up make is hide ... only appear when i drag down and hold for 1 second"; and
"Did you change the UI of the of the conversations+ settings? I thought it was wider."

- **The ways beside the message** (`paintVersions`): a `.ways` column placed absolutely beside
  the bubble -- right of a reply, left of yours -- holding a sticky `.versions` rail of two round
  buttons with drawn chevrons (`turnIcon`) and the count, *1/3*. The bubble gives up 46 px for
  it (`.bubble.has-ways`). A swipe now needs a third of the words or 60 px, since a short reply
  is a narrow bubble once its ways are beside it.
- **The strip's toggle** is a round 38 px button with four drawn tiles (`stripIcon`, the
  paperclip's `strokeIcon`), lit as **Aa** is while the strip shows.
- **The top bar** (`wireBar`): shown by a finger dragged down `BAR_DRAG_PX` and still on the
  glass `BAR_HOLD_MS` later (`barTouch`, measured on the finger, so a pull at the very top
  counts), by a wheel or the scroll bar kept going back for `BAR_HOLD_MS` with no gap over
  `BAR_WHEEL_GAP_MS` (`barWheel`, `barBack`), or at once by Page Up, Home or ↑ (`barKey`); put
  away by a finger dragged up, the wheel turned forward, any forward scroll of the reader's
  (`readerScrolling`, never the layout keeping the place) and the newest message. *(Since
  §97.4 a scroll kept going either way for `BAR_HOLD_MS` -- the wheel, the scroll bar, a key
  held -- shows it too (`barHeld` in `barBack`'s place); a new one forward still puts it away.
Since 2026-12-24 `BAR_HOLD_MS` is half a second: "require only 0.5s, 1s is too long!")*
- **Settings' width**: nothing had changed it. The macro editor's settings list and Settings'
  box share `.mc-plus-settings`, and the list's `align-items: flex-start` shrank every row of
  Settings to its content -- sliders a few centimetres long in a sheet a thousand pixels wide.
  Settings' box is `.mc-plus-writes` too, stretched.

Tests: `tests/test_plus_top_bar_page.py`, `tests/test_plus_edit_retry_page.py`,
`tests/test_plus_family_page.py`, `tests/test_plus_settings_page.py` (Chromium).

## 77. MOSS-Image's guides as instructions, and @token (2026-12-17)

The user, with OpenMOSS's USERGUIDE: "i have been getting burnt images with moss, is there a
problem we can adress with giving the macro proper instruction by default? ... I'm wondering if
something like token or word count plays a factor for moss and leads to burnt images. can you
update the default for Moss and make it so that it's not too long? It just needs to be very
precise. Remember, it's a machine that's reading this. Also ... introduce a tool that does
token count @token ... I would also like the LLM to be capable of using this tool without me
telling it directly."

### 77.1 The guides

The USERGUIDE says nothing of a prompt's length or of burnt pictures; its own long prompts run
at CFG 3 ("generally sufficient for long prompts"), and it asks for 50 steps or more, SLG on,
shift 5. The user's MOSS macro of round 96 ran at 12 steps. So the burn is the snapshot's
settings first, and the words a model adds when nothing forbids them second. The three MOSS
texts in `mc_plus_guides.SYSTEM_GUIDES` are terse instructions now: English, literal sentences
in a fixed order (subject and action, place in the frame, background, light, camera or medium,
style), no tag lists, weights, brackets, or quality and intensity words (a list of them), text
to show in double quotes with a line break between its lines, 60 to 150 words; an edit under
60, the change first, then what must not change; a reference, what each picture gives first.
A system guide reaches a macro made after it, as §69 holds; a macro made before keeps its own
until **Use system default**.

### 77.2 @token

`asked_in` gains `tokens`: `@token` (`TOKEN_TOOL`, the tool's own name alone) or words that ask
about tokens, a word count or a prompt's length (`TOKENS_ASKED`). A count is no setting, so a
message about the settings as a whole is not counted unless it asks. `decide` gives such a
message `tokens_line` for that request alone, as §55's seeds and sizes:

- the prompt each picture or video the message names or carries was made from
  (`mc_plus_jobs.media_prompt`: `mc_llm_media.made_by`'s for what a macro made, else
  `own_prompt` from the settings it carried, `mc_plus_attached.prompt_of_kept`, Forge's
  infotext split as Forge splits it, `prompt_in`; or the macro an `@object.info` of it made);
- else each macro it names: its fixed prompt, or `made_with`;
- else the newest picture a macro made in the thread.

Counted by `mc_llm_tokens.for_server()` -- the running server's `/tokenize`, else an estimate --
and the line says which, and that the image or video model's own text encoder may count
differently. "Without me telling it directly" is the words: the model is handed the counts
whenever the message asks about them; it does not decide by itself to count in the middle of a
reply. `token` is reserved (`RESERVED` in both modules), a tool in the @ history
(`TOOL_WORDS`), and a row of the room's @ list (`tokenMatches`).

Tests: `tests/test_plus_tokens.py`, `tests/test_plus_tokens_page.py` (Chromium).


## 78. Again and Re-roll prompt run the bar's Count; a re-roll keeps the conversation (2026-12-17)

*Again and Re-roll prompt's runs replaced the same day by §79: Again is one run, Re-roll
prompt runs the bar's Reroll. What a re-roll keeps of the conversation stands.*

"Please consider I can set reroll at a batch level ... if I have reroll set to a number
at the batch count level and I choose to press again, then that should reroll the number
of rerolls. So I should be able to get, like, if I have it set to 3, I get 3 rerolled
images. All of these need to be considered for how the cache is saved so that I can get
maximum speed and less latency."

- A press of **Again** or **Re-roll prompt** on a card runs the bar's Count of the thread
  pressed in: that many runs on the card, Again's first keeping its prompt and the rest
  re-rolled, every run of Re-roll prompt re-rolled (`mc_plus_jobs.again`,
  `_thread_count`). A reply's Count stays replies (§73).
- Every re-roll is sent to the conversation's own slot once its state is kept, and the
  slot is given back after it rather than read again; a Count of re-rolls keeps it once
  (docs/07 §81, `mc_llm_reroll_backup`). Since round 141 it is kept as a file on the RAM
  disk the conversation caches are kept on, and only with one (docs/07 §82): with
  Conversation caches off, a re-roll reads the conversation again after it.

Tests: `tests/test_plus_reroll_count.py`, `tests/test_llm_reroll_backup.py`.


## 79. Reroll on the bar, in passes after a reply; Again at the Batch size (2026-12-17)

"I noticed that even when I have replies set to a high number, I only see up to 2 replies
that I can arrow through"; "I like to bring back the original reroll in addition to our
retry ... let's say I have a retry reply set to 3 and reroll set to 2. I expect to get 3
replies that have 2 rows in them each for each image"; "if I have a request to create 3
images and I currently have reroll set to 4 ... it creates 3 images, then rerolls, then
creates 3 more, then rerolls. The LLM reply should stay the same"; "those roles should start
after the reply, before the prompt is in cache ... The 4 rows should mean that we have to
interact with refreshing cache 3 times, after the first takes place"; "Again, should use my
batch size from the settings bar". Of Run under Ask first the user asked for the
recommendation, and took it: Run starts every pass.

### 79.1 The bar and the passes

- A thread keeps `reroll`, 1 to 10 (`mc_plus.state`, `set_state(reroll=)`, the route's
  `reroll`, the snapshot's), drawn between Batch size and Count (`batchReroll`); the bar is
  *many* when size × reroll × count is above 1.
- `mc_plus_jobs.count_runs` gives every call of a reply that re-rolls (not a fixed prompt,
  not one its limit cut) `reroll - 1` runs more, kept with the reply in the write that saves
  it (`_plus_calls`), each `reroll.how` `wrote` and `pass_wait`.
- The lanes take a reply's jobs by `(created, run, step)`: a pass whole before the next.
- A pass's prompts are written by a roller thread per reply (`_roll`) once the
  conversation is not being written, ahead of the lane, or by the lane itself when no
  roller is on (`_work`): one continuation of the reply from its first call's opening tag
  (`_reroll_pass`: the prefill `before_call(text, low)`, set aside, stopped once every call
  of the pass has closed, a new seed, the wildcards drawn again once), mapped back to its
  calls by their place, the conversation given back once after (`ops.rewarm(restore=True)`).
  A call the pass did not write is written on its own as Re-roll prompt writes one; a pass
  of one call is written that way too.

### 79.2 The card's presses

- **Again** (`again`): one run, the prompt it ran, a new seed, the bar's Batch size.
- **Re-roll prompt** (`again(reroll=True)`): the bar's Reroll of runs, every one written
  again, each its own pass.
- **Run** under Ask first (`run`): every pass of the call, at the bar's Reroll as it is.
- A fixed prompt runs once; with Reroll above 1 its card says so (`FIXED_ONCE`).

### 79.3 The Count's next reply

A result line written into the conversation the moment a reply ends made the Count's next
reply stale as it was begun, and the count stopped there -- the likeliest cause of a Count
that showed two replies. `ops._next_of_count` begins it again on the conversation as it is
then, up to `COUNT_TRIES` times, when it was refused as stale or busy; any other refusal ends
the count, said in the log.

Tests: `tests/test_plus_reroll_passes.py`, `tests/test_plus_reroll_count.py`,
`tests/test_plus_batch_page.py`.


## 80. No limit on a macro's LoRAs (2026-12-18)

"i noticed that there is 12 lora limit on macro? Please remove the limit, macro should
support whatever i set. No limit!" A macro keeps every LoRA it is given -- in its editor,
from a snapshot (a WanGP form's `activated_loras` whole), from `.update` and `.new` -- and
a message adds every `@forge.lora` it names: `mc_plus_macros.MAX_LORAS`,
`mc_plus_loras.MAX_PER_MESSAGE` and a turn's `prompt_master.chat.history.MAX_LORAS` are
gone, with their refusals. Each LoRA is still checked: a name, a strength from -10 to 10,
a schedule WanGP reads. Tests: `tests/test_plus_lora_limit.py`.

## 81. The token bar in ⚙ Settings (2026-12-18)

"i want you to build a token visuallizer that i can access in conversation+ settings. I
just want a bar that shows how much of the conversation is taken up in text, or media.
Right now, i have a long conversation with lots of images. Each media should be
represented uniquely on the bar."

### 81.1 What is counted

The prompt the next message is added to: the thread built as a reply's request builds it
(`ops.prompt_parts`) -- the window's front (`context_reading`), the messages after it read
by `_as_sent` with the thread's picture mode, the pictures `stills` would carry -- and the
whole of it is the context meter's `used`, so the bar and the meter agree. 100% of the bar
is that prompt; the lead line also says it against the model's context.

`as_sent` tags what it puts into a message it copies: `mc_llm_picture_notes.as_sent` a
note line (`("note", "@image.N", line)`) and each finding (`("finding", word, line)`),
`mc_llm_media.as_sent` a macro-made picture's line (`note`) and a video's description,
header or forgotten line (`video`), as `prompt_parts` on the copy (`mc_llm_media.noted`; a
copy of a copy keeps the parts before it). Nothing reads the attribute but the count, and
the request is built from the text as before.

`mc_llm_prompt_parts.breakdown` counts each message as the counter counts it for the
window, without pictures, takes each tagged line out of it at its own count, and calls
the rest the message's words (`text`); a picture the message carries is `picture` at the
detail's tokens (`still_tokens`), a video `video` at the counter's tokens for it, each with
its `@image.N` or `@video.N`. **Instructions** is what is left of `used` once every
message is counted: the system prompt, the macros' note, the template's own tokens.
`summary` gives each kind's tokens and share and each picture or video by kind, an
unnamed one *a picture in message N*.

### 81.2 The route

`GET /model-chain/conversation/v2/plus/tokens?character=&thread=` (`mc_plus_api.tokens`):
`ok`, `used`, `limit`, `exact`, `sent`, `messages`, `pictures` (the thread's mode), `total`,
`media`, `kinds` (`kind`, `label`, `tokens`, `share`, in the order above) and `items`
(`word`, `at`, `tokens`, `by_kind`). 400 without a thread, 404 for one with nothing to
count. A reading is kept for the thread while its messages, window, store, count and
picture detail are what they were (`_parts_readings`).

### 81.3 The bar

The first section of Settings while a thread is open (`tokenSettings`), counted once as
Settings opens. A segment a kind, 2 px of the surface between kinds, the order fixed
whatever is there; inside **Pictures it sees**, **Picture notes**, **Deep vision
findings** and **Videos** a piece for each picture or video in the conversation's order,
every other one shaded, no gap. Colours are the reference palette's slots, gray for
Instructions, then blue, orange, aqua, yellow and magenta, each with its dark mode's own
step (`.dark` on the body), each behind a theme hook -- `--mc-chart-neutral` and
`--mc-chart-1` to `5` -- as every colour of this stylesheet is one a theme can set; the
validator passes them on the dark surface and warns on contrast on the light one, which
the legend's numbers and the list answer. Text stays in
the text colours.

Pointing at a piece (a tap is a pointer too) says *@image.2: its note, 800 tokens (4%)* on
the line under the bar and lights every piece with that picture's word, fading the rest;
leaving the bar lets go. The legend is a swatch, the kind's name, its tokens and share.
**Each picture and video (N)**, folded, is the table view: every item largest first, what
it takes by kind, and its tokens and share; pointing at a row lights its pieces.

Tests: `tests/test_plus_token_bar.py` (the parts, the count through the service, the
route), `tests/test_plus_token_bar_page.py` (the section on the page, both modes).


## 82. Notes only while their picture is in play, and the lookup (2026-12-19)

"Notes for every image in my thread is not needed! Just the notes for images i attach or
reference. Like if i attach an image that has notes, or if i say "that last result was
missing something, please try to recreate my image again" which should make the LLM look
at the image notes im referring to." Then: "i want the LLM last reply and its image notes
to be in cache, but no earlier. that way, i should be able to talk to the LLM about the
images it created, with those full notes in memory, but notes before that need to be
pulled in by reference."

This replaces, in Conversation+ threads, docs/07 §79's "every later prompt" for a note and
for a finding: until now each earlier picture went as its note's first words in its place
(`note_line`, up to `PROMPT_CHARS`), and each finding went into the message that asked for
it in every later prompt (`findings_for_reply`). LLM Studio's own threads keep both.

### 82.1 An earlier picture

Under *Only with its message* an earlier picture of yours is one line in its place,
`reference_line`: `[@image.7 was shown here]` -- about ten tokens, whatever was noted of it.
The thread's number at the front of the message (`mc_plus.labelled`) is unchanged.

### 82.2 In play

`mc_llm_picture_notes.in_play(key, history, going)` is the pictures whose notes go with the
message being answered (`going`, the last of yours unless `spent`), each once, as
`(word, records)`:

1. the last exchange: the pictures of the message the last reply answered, then every
   picture that reply says it made -- its result lines, `[@image.5 made by @NAME]`, a range
   `@image.5 to @image.9` read as one (`_made_numbers`, the newest 48 at most);
2. the message's own pictures: attached, or named with `@image.N`, which attaches them
   (`_named_all`).

At most `MAX_IN_PLAY` (16), the message's own always among them and the last exchange's
newest kept. A picture made by a macro and later kept again as yours is one picture: its
note is looked for under every record of its number (`entry_of`), and since §84 every
copy's note and findings are read as one.

For each, `lines_for` gives its whole note (`full_note_line`, the note as kept, up to
`MAX_NOTE`) -- *[What you noted of @image.3: …]* -- and `thread_findings`: what this thread's
replies (every version of each, `_replies_of`) found in it, in the order found, never a
pending one, never a spatial one a newer one superseded, and no spatial one while the switch
is off. A picture with neither adds nothing: a picture a macro made has a note only once the
model has seen it, or once §83's pass has looked at it, and the call and its prompt are in
its reply already.

They go into the message being answered after its number and before its words
(`_with_in_play`, `_joined_words`), tagged `note` and `finding` for the token bar
(`mc_llm_media.noted`), on a copy marked `in_play_shown`. Nothing else in the history
carries a note's words or a finding, in every way of showing pictures (`as_sent` returns
before `findings_for_reply` in a Conversation+ thread), so the prompt before the message is
the prompt the last reply was read ahead as (`spent`), and llama-server reads only the
message and its notes. The next message drops them from this one -- the prompt diverges
there, where it diverged already as the message's pictures went -- and carries the next
exchange's. A re-roll of the reply, a regenerate or a continue answers the same message and
has the same notes.

### 82.3 The lookup

The Conversation+ system note says how (`mc_plus.LOOKUP_LINE`): a picture not in play is
only its number; to read its notes the model writes `<notes of="@image.N"/>` where it needs
them. `mc_llm_conversation_ops._reply_events` hands a Conversation+ reply (not Learn's, which
asks a context of its own) to `_with_lookups`:

- every piece of the reply is added to the part being written; the page is given
  `shown_so_far` of all of it -- the reply without its lookups (`LOOKUP`, and a stray
  `</notes>`), less the start of one it may still be writing (`LOOKUP_STARTED`), so the text
  the page is given only grows and never shows a tag; speech and checkpoints read the same;
- at a complete tag the part is cut after it, its stop is set (`_Linked`: a stop of the
  reply's own that the user's Stop also sets) and the stream read to its end, since it holds
  the card until it ends; the status says *Reading its notes of @image.7…*;
- `looked_up` answers the picture's whole note and this thread's findings, *[You kept no
  note of @image.7.]*, or *[There is no @image.40 in this conversation.]*;
- the next part is the reply's request ending on the reply so far with the notes after each
  tag (`_continued`: prefilled, the request's own prefill kept at its front, thinking off --
  it is in the middle of its answer -- a seed of its own and the budget less what was
  written); its first piece puts the status back;
- at most `MAX_LOOKUPS` (4) a reply; a tag after that is taken out and answered by nothing;
- a reply that looked something up ends with the text the page was given (its `DONE`
  carries none), so the thread keeps it without tags or notes; one that did not, as before,
  less any tag. A WanGP restart in a part writes that part again and gives the page what
  came before it again.

A part after a lookup is a prefilled request: its slot is not saved and is marked as
stirred (`mc_llm_sessions._leaves`), as every prefilled request's is. The next message's
prompt diverges at the message this reply answered anyway.

Tests: `tests/test_plus_notes_in_play.py` (references, what is in play, findings, the
prompt before the message as the read-ahead left it, the lookup's answers and tag, and
through the service a reply that looks a picture up, the limit, and a plain thread).

## 83. Note what macros make (2026-12-19)

After §82 a note was written only of a picture the model saw, attached or named
(`ops._write_picture_notes`), so a picture a macro made went into the next message's
pictures in play with nothing but its number, and the model knew of it only the call and the
prompt its reply wrote. Asked what "the note writing for pictures the model makes" would be,
then: "yes build it behind the switch, default off".

`mc_plus_made_notes.py`. Nothing is replaced: off, nothing here runs and every request is as
it was.

### 83.1 The switch

`SWITCH` (`plus_note_made`) in LLM Studio's preferences (`mc_llm_state.DEFAULTS`, False), one
for every Conversation+ thread: `enabled`, `set_enabled` (off stops a pass under way). The
route `GET`/`POST {PREFIX}/plus/made-notes` (`mc_plus_api.made_notes`, `made_notes_set`,
`{"on": bool}`) answers `{ok, on, most}`. ⚙ Settings draws it after Enhanced deep vision
(`madeNotesSettings`): a heading, a sentence of what it does, and a switch, *Off* until
pressed; a route that cannot be read says so in its own part.

### 83.2 When

`mc_plus_jobs.write_pending` calls `_after_results(key)` where it called `_read_ahead(key)`:
once the thread's results are all written (`_results_to_come` false). With the switch on,
`start(key, then=read_ahead)` runs a pass on a thread of its own and reads ahead at its
end; off, it reads ahead at once, as before. One pass a thread: results that come while it
runs set `again`, and the same pass looks again before it reads ahead.

It **gives way**: `ops.begin`, once a reply is accepted -- sent, regenerated, continued, a
Count's next reply -- calls `give_way`, which stops every pass (the card is one card, and
the reply is what you are waiting for). A pass that gave way does not read ahead: the reply
reads the thread itself. A pass does nothing while a reply is being written in its thread
(`ops.for_conversation`), and is ended at `LIMIT_SECONDS` (180), its wait for the card
included. The stream is always drained, since it holds the card until it ends.

### 83.3 Which pictures

`to_note(key)`: only when the thread ends on a reply. Its calls are
`mc_plus.reply_jobs(conversation)[digest(reply)]`; for each, `mc_plus_jobs.newest_pictures`
gives the pictures of its newest finished run in this thread (`call_of`, the latest
`finished`): an earlier run of Again, Re-roll prompt or a Reroll pass is not looked at, a
video never (§18: a made video is seen only with `@video.N`), a run of another thread not.
A picture with a note already (`entry_of` over every record of its number; findings alone
are no note) or whose file is gone is left out. `in_turn` takes the first of every call,
then the second, up to `MAX_PICTURES` (8), and sends them in the thread's order.

### 83.4 The question

`request_for`: `ops.plus_request(key, parts, …)` -- the thread as it stands, built as its
own next prompt is, and one more message whose parts are the pictures and the question
(`plus_request` takes a message's parts as well as words). Each picture is read from its
output file at Setup's **Picture detail the model sees** (`picture_url`). Prefilled, so its
slot is not saved and the question is never part of the thread; the thread's thinking, so
its prompt's first line is the one in the cache; temperature `NOTE_TEMPERATURE` (0.4), top-p
`DESCRIBE_TOP_P` (0.9), and `max(NOTE_TOKENS, 400 × pictures)` tokens. `question` names the
pictures in order, `@image.12`, and asks for what is in each, in the note's words, and where
it differs from what its prompt asked for; the answer is held to one note a picture by
`note_schema`, and asked once more without the schema when the server refuses it, as the
notes of your pictures are. Each note is kept under the output's record
(`plus:<job>:<n>`, `save_note`), so §82's `entry_of` finds it by its number and the next
message carries it. The log says counts and seconds, never a picture's number or words.

Tests: `tests/test_plus_made_notes.py` (the switch and its route, which pictures, the
question, the request and the notes kept, the next message carrying them, the retry without
the schema, giving way, the read-ahead after it) and `tests/test_plus_made_notes_page.py`
(the switch on the page).

## 84. A note's 5,000 tokens, a layout kept whole, one picture's copies (2026-12-19)

Asked with the summary of what each kind of picture note holds, which found two faults:
"Let's move the token limit for notes to 5,000. Fix both then PR and merge."

### 84.1 The limit

`mc_llm_picture_notes.NOTE_TOKENS_MOST` (5,000) at `CHARS_PER_TOKEN` (3.5, the depth map's
count) is `MAX_NOTE`, `MAX_FINDING` and `MAX_SPATIAL_FINDING` alike: 17,500 characters for a
first note, an edit of one, and every finding of every tool -- 6,000, 2,000 and 16,000
before. `NOTE_TOKENS`, what the note question (`ops._note_request`) and §83's pass may
write, is the same 5,000 (2,048 before; still held to the context by `_reply_budget`). Plain
LLM Studio threads still carry an earlier picture's note cut to `PROMPT_CHARS` (1,600) in its
place (docs/07 §79.3); a Conversation+ thread carries the whole note while its picture is in
play (§82.2). Raising a limit takes no memory: a note is as long as what was written.

### 84.2 A layout kept whole

A layout's finding was `"Layout: " + json.dumps(layout)` cut at 2,000 characters: two people
with their six parts each came to about 2,300, three to about 3,350, so the note held JSON no
one could read. Now `mc_llm_deep_vision.layout_finding` makes it within the finding's limit
(`LAYOUT_LEAD`, `layout_words(layout, most)`), and `add_finding` does the same for any
finding of the `layout` tool that is too long (`finding_text`): `mc_plus_layout.fitted_words`
holds every description -- the whole's caption, its background and each box's caption,
never a box's `text` -- to the longest length that fits (a binary search; each cut after a
whole word and marked `…`, `_shortened`), and only when even empty descriptions do not fit
leaves out the last boxes; `""`, nothing kept, when not even a layout with no boxes fits. A
layout that fits is kept as it was written. The layout the reply's wire is given and a macro
runs (`Record.layout`) is never shortened. A `layout` finding that is not JSON is cut as any
finding.

### 84.3 One picture's copies

A picture a macro made (`plus:<job>:<n>`) that a message names is kept again as yours
(`mc_llm_media.keep`, a record of its own, `mc_plus.alias` giving it the same number). With
§83 on, the made one had a note; `entry_of` read the first record that had one, and the
lists put the made record first (`records_of`, oldest first), so the prompt carried the made
note and nothing kept under your copy -- its note, and every `@deepvision` finding, which are
never kept under a `plus:` record (`deep.keep`). And `ops._pictures_to_note` asked
`find(record)` of your copy alone, so a second note was written.

- `entry_of(records, character)` reads every copy (`merged`): the note an edited copy's (the
  last edited), else the first written's (`created`), else the first copy's; the findings
  every copy's, in the order found. One copy is read as it is. It is what `_with_in_play`,
  `looked_up` and §83's `to_note` read already.
- `mc_llm_media.copies(key, record)`: the record and every other record of its number,
  oldest first, `[record]` with none -- read off the thread's numbers, numbering nothing, so
  a plain thread is left as it is.
- `_pictures_to_note` skips a picture when a copy has a note with words
  (`entry_of(copies(...))`); an entry with no words is no note. That also mends a fault of
  its own: `_keep_findings` keeps a deep look's findings before the notes are asked for,
  which made an entry with no note, so a picture attached with `@deepvision` in the same
  message was never noted.
- `@deepvision`'s candidates are given the note of any copy (`deep.candidates`).

Notes already written twice stay; they read as one. The picture notes library still lists
each copy's entry.

Tests: `tests/test_picture_notes_limits.py` (the limit, the note question's budget, a layout
kept whole and fitted, the copies read as one in play, by a lookup and by a deep look, no
second note, a first note after a deep look through the service);
`tests/test_spatial_tools.py`'s whole-map test holds the one limit.

## 85. Words for the pictures, and what a message that names none works from (2026-12-19)

"when I refer to something as the last image, I am talking about the chronological order
of the last thing added to the conversation, whether it was generated or if it was added
by me as an attachment. Now, if I use the word my, I might be referring to something I
attach specifically ... If I say your, that is definitely the LLM's work from generating."
Then "I would like it to be by a message as well. So I can say 2 messages ago, my last
image. Or I should be able to say the first and the last"; "If I don't specify anything at
all, I would like my last attachments to be automatically the reference"; "Satisfaction
means use what the model returned. Or try again means my attachments"; "If I'm satisfied,
that means all the media in the last row that the reply came from. And if I'm not
satisfied, it means all the media that I had attached to the last message that I provided
with attachments"; "redo from the accepted message"; and "this is about the image or media
notes. We should not be attaching back the raw images ... the prompt should be in the notes
for media the model generated".

`mc_plus_refer` reads a message's words; Conversation+ threads only (§71.3).

### 85.1 The words

`read(key, history, going)` reads the message at `going` (the last of yours). The media of a
message are `_words_of`: a message of yours its pictures and video, by the thread's numbers
(`mc_llm_media.number_of`); a reply what its result lines say its macros made
(`made_media`, a range read as one, its newest 48). A message of yours is *mine*, a reply
*yours* -- so a made picture you attach is yours in that message, and *your last image*
still finds the reply that made it.

- `PHRASE`: an owner (*my*, *your*, *the*), positions and a kind, and after it *I sent*,
  *you made*, *of mine*, *of yours*. Kinds: `image|picture|photo|pic` pictures,
  `video|clip` videos, `media` either; `attachment|upload` yours, `result|output|
  generation|render` the model's. Positions (`_positions`): *last*, *latest*, *newest*,
  *most recent*, *previous* (`("last", 1)`), *second to last* (`("last", 2)`), *last 3*
  (`("last_n", 3)`), *first* and the ordinals (`("first", k)`), *first 2*, joined by *and*,
  `,`, *or*.
- `_resolve`: *last* and *last N* count back through every message before this one of the
  owner; *first*, an ordinal and a plural with no number (`("set", 0)`) read inside the
  newest message that has that kind. *The first and the last image* is the newest such
  message's first and the conversation's last, which are its first and last.
- `SCOPE`: *2 messages ago* (`_scope_index` counts yours and the replies: 1 is the last
  reply), *my last message*, *your last reply*, *the previous message*, *my first message*.
  A phrase within `SCOPE_GAP` (40) characters of one, in the same sentence, reads inside
  that message, and its owner must be that message's; `BARE` (*the images*, *both
  pictures*, *your last reply's images*) reads every one of its kind there, only beside a
  scope.
- `EACH`: *each of them*, *each image*, *each of my last 3 images*, *one by one*,
  *separately*, *individually* -- not *each other* nor *each person*.

`read` answers `named` (`[{said, words}]`), `pictures` and `media` (what they name, each
once, at most 48), `own` (the message's pictures), `each` and `default` (§85.3). Never raises;
the log says counts alone (`counts`, from `mc_plus._referred` in `decide`).

### 85.2 What the model reads, and what a macro is given

`lines(found)` is said with the message being answered, before the notes: *[In this message
“my last image” is @image.9; “your last 2 images” are @image.14 and @image.15.]*, *“your
last video” names nothing in this conversation*, and with *each* *[One call for each of
@image.3 and @image.6, each naming its picture.]* `_with_in_play` puts them first, tagged
`note` for the token bar, on the copy that carries the in-play notes -- the end of the
prompt, as §82.2: the prompt the next message begins with (`spent`) has none of it.

`in_play` (§82.2) is now `_playing`: the message's own, then the pictures its words name
(`mc_plus_refer.in_play`: `pictures`, then §85.3's two sets), then the last exchange's,
each once and at most `MAX_IN_PLAY`; a named picture of the last exchange keeps that
source. A named picture that is not the last reply's (whose call and prompt are in the
prompt already) and not the message's own (whose `made_from` line is in place) brings the
prompt a macro made it from (`_made_line`, `mc_llm_media.made_line`), and a named video
its made line too. Nothing re-attaches a picture: its note goes, never its pixels, so no
note is written again. `@image.N` is unchanged: naming one attaches it.

`mc_plus.decide` keeps `refer` and adds the named pictures after the message's own to
`picture`, which a named macro the reply did not call is called with (`settle`) and a
fixed prompt's canned call names. `ops._your_pictures` -- what every edit of the reply is
handed (`_only_your_pictures`), Again's too (`_pictures_before`) -- is the message's
pictures then those its words name (`_words_name`).

### 85.3 A message that names nothing

When the message carries nothing, names no `@image.N` or `@video.N` and no phrase,
`read` offers `default`: `{results, base, apart}`.

- `results`: the pictures the reply just before it made -- every result line of it, every
  card and run: "all the media in the last row".
- `base`: what the last request worked from (`_base`), walking back: a message of yours
  that carried or named pictures (`_forced`: its own, then its words'); for a reply, the
  message it answered, if that carried or named any -- every edit of the reply was handed
  those -- else what its calls named (`_worked_from`: `@image.N` of a macro that takes
  pictures); a reply that called only macros that take none ends it with none; a reply
  whose picture calls named nothing was given what the request before it worked from, so
  the walk goes on. So *try again* three times goes back to your attachments; *that's
  perfect, now add snow* has the reply name the results, and the next *try again* goes
  back to them -- "redo from the accepted message". `MAX_TALK` (2): the second reply that
  called nothing ends the walk with none, since the conversation has moved on.
- `apart`: `base` is two or more pictures the model's macros made -- results taken
  further, alternatives still.

The line: *[No picture is named. If the user is pleased with your last result, work from
what it made: @image.14 and @image.15, one call for each, naming it. If not, work again from
@image.4, @image.5 and @image.6, together, as the last request did. A call that names no
picture is given @image.4, @image.5 and @image.6.]* -- or only the half there is. Both sets'
notes are in play. The model judges whether you were pleased, in its reply, and names the
pictures in its call; the job says which it used (`mc_plus_jobs._from_offered`: *It worked
from your last result: @image.14.*, *It worked again from @image.4.*, and Again keeps it,
`worked_from`), and an edit whose call names none is given `base` (*Its call named no
picture, so it worked again from …*). A macro of an object's settings called with none
still makes one of words.

### 85.4 One call a picture

`each_of(found)`: with *each*, the pictures every edit is handed (`forced`), when two or
more; else the offered results and, when `apart`, the base. `mc_plus.settle(each=)` writes
a call of a macro that takes pictures naming two or more of them, and nothing else, as one
call a picture (`_one_each`), before the settings are kept; a call naming none as one call
for each of `unnamed` (the base when `apart`, your *each*'s pictures); and a named macro the
reply did not call as one call each (`_apart`). The calls are in the reply's text, so each
is a card, a step and a job of its own. Your attachments are not split: they go together,
up to the macro's limit (§67).

Tests: `tests/test_plus_refer.py` (the words, by message, each; the two sets, tries,
acceptance, a new picture's reply, talk; the line and the notes and a made picture's prompt,
none in the read-ahead or a plain thread; the calls one each; the jobs' fallback and card;
`_your_pictures`; `decide`; the log). `tests/test_plus_notes_in_play.py` and
`tests/test_plus_made_notes.py` now read the offered line before the notes of a message that
names nothing.

## 86. A capital AND or OR, in lower case before the generator reads it (2026-12-19)

"the word AND appears ... we need to explicitly ensure that the model does not use
capital AND or capital OR, because they mean different things that will break the image.
And that's for every image and media we create"; "I think this can be done
deterministically, not by the LLM. like a simple filter on the prompt before it gets sent
to the generator."

Four runs of one layout macro, the same Hires fix (448x576 to 832x1024) on every one: the
two that came out off colour and burnt, at 32 and 52 s against 17, were the two whose
prompt Forge read as several -- 72 and 1,532 tokens, then five of 35 to 705 -- at a batch
of one. Forge splits a positive prompt on a capital `AND` (`prompt_parser.re_AND`),
encodes each piece as a prompt and blends their predictions; the batch padding
(`mc_prompt_padding`) filled each short piece with copies of its last token. The
padding is not changed, at the user's word: with no `AND`, a batch of one has one prompt.

`mc_prompt_capitals.lowered_count(text)` writes `AND` and `OR` in lower case where each is
a word of its own in capitals, as `re_AND` finds `AND` (`WORDS`), leaving what is inside
`<...>` and a `__wildcard__`'s name as written (`KEPT`), and counts them. It runs where a
prompt is handed to a generator, on all of it: `mc_plus_forge.prepared` (the words, both
Literal boxes, or the literals round the words where there are no boxes, and the boxes as
the snapshot held them), `mc_plus_jobs._run_wangp` (the words and the roll's lines), and
Creative Mode's written prompt (`_lowered` in `scripts/model_chain_krea_creative.py`: the
first batch's, what Stage 2 inherits, and each later batch's, matched against the first
in its lowered form). The log says the count alone. A prompt typed in Forge and generated
there is not touched. The model is told nothing: the filter is the rule.

Tests: `tests/test_prompt_capitals.py`; `test_plus_forge.py`'s
`test_capital_and_and_or_go_to_forge_in_lower_case_in_the_prompt_and_both_boxes`,
`test_plus_jobs.py`'s `test_wangp_is_handed_capital_and_and_or_in_lower_case`,
`test_krea_creative.py`'s `test_the_expansions_capital_and_and_or_reach_forge_in_lower_case`.

## 87. Hires fix in the first pass's shape at the macro's own size (2026-12-19)

The same four runs (§86): every run of that layout macro, good or burnt, made a first pass
at 448x576 and Hires fix to 832x1024 -- *another shape, which Forge squeezes the picture
into*, the log said 34 times. Hires fix's *Resize width to* and *height to*, both set, are
Forge Neo's exact hires size, with no crop (CLAUDE.md, *Forge Neo upscales to both Resize
sides with no crop*), and 832x1024 is 1.86 times 448 across and 1.78 times 576 down: every
picture was drawn at 448x576's shape and made 4.5% wider. "only increase the scale of the
image proportionally".

`mc_plus_forge.hires_for` carried a set pair to the run's shape only at another size
(§49, round 126). Now also at the snapshot's own size -- `prepared` asks with the run's
size, or the snapshot's when the run is given none -- a pair of another shape is moved to
the first pass's shape at the area it reached: 816x1048 for that macro, on the grid of 8
the other carry uses. Left as they are: one side set alone (Forge follows it in the first
pass's shape), a pair already in that shape as near as the grid lets it be, Hires fix by
its scale, and Hires fix off. The log says it: *Hires fix's resize moved from 832x1024 to
816x1048, the shape of the first pass at 448x576, so Forge does not stretch the picture*,
and the run's line then says *first pass 448x576, Hires fix to 816x1048*. The macro's
snapshot is not changed: the move is made for every run. Hires fix's CFG is the snapshot's
*Hires CFG Scale*, as before; this changes only its size.

Tests: `test_plus_forge.py`'s
`test_at_the_snapshots_size_a_resize_of_another_shape_is_put_in_the_first_passs` and
`test_at_the_snapshots_size_a_resize_in_its_shape_or_one_side_alone_is_left`; the test
that held such a pair as it was at the snapshot's size became the first.

## 88. The cache holds references; your last attachments always whole (2026-12-19)

"I don't want every note from the conversation to be in the cache. I want the reference to
the note, and only bring the note into the cache when I ask to look at a particular image or
a last message or a last media ... We just have the references so that the LLM can fetch
them when it needs it. This does not apply to my last message ... the last attachments that
I gave are always there in full. But messages before that should just be the reference to
its note."

A sample thread printed as `ops._as_sent` builds it, for a reply and for the prompt the next
message begins with (`spent`, what the read-ahead leaves in llama-server's cache), showed
pictures as §82 left them -- a number each -- and three things still in the cache:

1. **An earlier video** went as what the character wrote down about it, in its place, in
   every later prompt (`mc_llm_media.as_sent`, docs/07 §68): up to `DESCRIBE_TOKENS` (2,048)
   each, for every video of the thread.
2. **The prompt a macro made a picture from**, which a message that named the picture keeps
   (`Message.made_from`, §21), went with that message in every later
   prompt: up to `MAX_PROMPT` (24,000 characters) each.
3. **Your last attachments** left play once a message named something else (the default
   is read only when nothing is named) or after `MAX_TALK` (2) replies that made nothing:
   *nice, thanks* and one more exchange, and a video's or a picture's notes were gone from
   the next message.

### 88.1 What changed

In a Conversation+ thread:

- `mc_llm_media.as_sent` puts an earlier video in its place as its number alone,
  `reference`: `[@video.2 was shown here]`. The video your last message carries is still
  sent as itself, and one sent as its description (*watched before*) keeps it there.
- Only the message being answered (`last_user`, none when `spent`) keeps its made prompts
  in its place; an earlier message is its pictures' numbers.
- `mc_llm_picture_notes.last_given` is **your last attachments**: the newest message of
  yours, up to the one being answered, that carried a picture or a video. When it is not
  the message being answered, its pictures are in play as `"last"` (`_playing`): after the
  message's own, before what its words name and the last exchange's, within `MAX_IN_PLAY`.
- `_videos_in_play` is the videos whose description goes with the message being answered:
  those its words name, your last attachments' video, and the one in the message the last
  reply answered -- never the message's own. Each goes as `mc_llm_media.video_note`:
  `[What you saw of @video.2 (20 s, 0:00–0:20):` and the whole description, or *You kept no
  description of @video.2*.
- A picture in play brings the prompt a macro made it from (`_made_line`, from its job, or
  `mc_llm_media.made_kept`, what the message that carried it kept when the job is gone),
  but for the message's own, which has it in place, and the last reply's results, whose
  call is in the prompt.
- `<notes of="@video.N"/>` looks a video up as `@image.N` looks a picture up (`LOOKUP`,
  `looked_up`), and `mc_plus.LOOKUP_LINE` tells the model so, and that your last
  attachments, the made prompt and a video's description come while in play.

So the prompt the next message begins with -- the cache -- holds a number for each picture
and video and no note, description or made prompt; the prompt for a reply is that prompt
up to the message being answered, which carries what is in play. (Under *Every one* or *The
last one* the pictures themselves still went, as the thread chose; §88.5 ends that.)

### 88.2 What a copy keeps

A copy as sent that loses its media -- an earlier video's message here, an earlier picture's
in §82 -- no longer said what it had carried, and both `_playing` and `mc_plus_refer.read`
are given the copies: a video was never in play past its own message, and *my last video*
missed it in the reply's prompt (since §85). Such a copy now keeps the records
(`mc_llm_media.keep_given`, `GIVEN`), and `records_given` -- a message's records, or what
its copy kept -- is what `_pictures_of`, `last_given`, `_videos_in_play` and the resolver's
`_words_of` read. `records_in`, what is sent and counted, is unchanged.

### 88.3 A picture named again

The same thread showed *the second to last image* naming `@image.2` when the thread had
`@image.1` and `@image.2`: `@image.2` was made by a reply and then named in your next
message, and the resolver counted it twice. `_resolve` now reads each picture once, at its
newest place (`_once`), so *the last* is the one most lately seen and a picture shown again
is not one more.

### 88.4 What is left as it was

LLM Studio's own threads: an earlier video is still its description in place, a made
prompt goes with its message in every prompt, and a picture under *Only with its message*
its note's first words (docs/07 §79). Changing a Conversation+ thread's system note
(`LOOKUP_LINE`) and the form of its earlier messages reads each thread again once, at its
next message.

### 88.5 No *Every one* or *The last one* in Conversation+

"yes PR and merge. but earlier videos should just be a reference. I need to override the
everything or last setting. Does that suddenly even make sense anymore? knowing what I
need..."

It does not. Videos were already references in every way of showing pictures (§88.1;
docs/07 §68 took them out of the choice). But under *Every one* each earlier picture still
went again as itself in every prompt, and under *The last one* the newest did, beside its
number and the notes in play: pictures the model had notes of, in the cache, at a still's
price each. And under either the notes were never written (`_pictures_to_note` asked only
under *Only with its message*), so a picture out of play had nothing for a lookup to find.

`mc_llm_conversation_ops._picture_mode(key)` is the one reading of a thread's way of
showing pictures: `ONCE` for a Conversation+ thread (`mc_plus.is_plus`), else the thread's
choice or Setup's default (`mc_llm_window.mode`). `_every_picture`, the note writing
(`_pictures_to_note`), `_as_sent`'s `once`, the token parts' `pictures` and the reading's
`pictures` (`_pictures_view`) read it; the send reads `every` again after `_plus_adopt`, so
a message that turns its thread on is sent as Conversation+. `mc_llm_picture_notes.as_sent`
takes `once` as on in a Conversation+ thread whatever a caller passes. The thread's stored
choice is kept and read again if Conversation+ is turned off.

On the page: the reading's `pictures` has `plus`, its `choice` is `message` and its
`in_view` empty -- under *Only with its message* in any thread, since no earlier picture
goes again, where it had said the newest did. LLM Studio's Conversation pop-up draws the
choice not interactive with `mc_llm_chat_panel.PLUS_PICTURES` under it; the panel's ⋯ →
Pictures draws the three choices disabled, the one in force ticked, and the same sentence
(`PLUS_PICTURES` in `forge_assistant.js`); the composer's line is not drawn. `SET_PICTURES`
refuses `last` or `every` for a Conversation+ thread in a sentence; `message` and the
out-of-view `sight` are taken.

LLM Studio's own threads keep the three choices: they have no `<notes of=...>` lookup and
no notes in play, so *Every one* is still the way a plain thread keeps every picture before
the model.

Tests: `tests/test_plus_pictures_choice.py` (*Every one*, *The last one* and Setup's switch
sending no earlier picture in a Conversation+ thread, its notes written, the reading and the
pop-up's card fixed, the service refusing; a plain thread keeping *Every one*);
`test_assistant_pictures_js.py`'s
`test_in_a_conversation_plus_thread_the_choice_is_shown_fixed_and_says_why`. Translated:
`test_plus_notes_in_play.py`'s *under every picture* test (an earlier picture is its number
there too); `test_plus_attached.py`'s *the next reply reads a line in its place* (the attached
picture is its number in the next reply, not sent again); `test_plus_conversation.Model` keeps the note question apart, in `notes`, as it
keeps the check, so `requests` are still the replies.

### 88.6 Tests of §88.1--88.4

Tests: `tests/test_plus_last_attachments.py` (the cache holding references, your last
attachments after any talk and beside named pictures, an earlier video as its number and
whole when in play, its lookup, a made prompt once, copies keeping their records, a plain
thread as it was); `test_plus_refer.py`'s
`test_a_picture_named_again_is_one_picture_at_its_newest_place`; three translated:
`test_plus_attach.py`'s *every later prompt says the same of it* became
`test_a_later_prompt_has_it_by_its_number_and_in_play_whole`;
`test_plus_notes_in_play.py`'s lookup test attaches a second picture, so that `@image.1` is
out of play; `test_plus_refer.py`'s in-play order puts your last attachments first.

## 89. Always ready, and room kept under the reader (2026-12-20)

"It should always be ready for me to hit the button ... I would be okay with that going into
some sort of queue"; then "we definitely need more statuses as well, because now [I] often
have to wait and it's not clear what is happening. Also the card redraw a lot and I get
scrolled to different locations when [I] am waiting on reply to finish, or media, or
requesting re roll or again ... reduce unwanted jumping while also respecting our sticky to
bottom rules"; "make sure you set logs so we know if this is effective ... ensure no PII in
logs. No prompts or names". The reply side is docs/07 §90; this section is the room's.

### 89.1 The read-ahead of the next message's start

§88 put the in-play notes before the words of the message being answered
(`mc_llm_picture_notes._with_in_play`), so the prompt up to those words is the one the
*next* message will begin with -- known as soon as a reply is out. `ops._ahead_request(key)`
builds it: the thread as the next message will see it, with a user message of the sentinel
`NEXT_MARK` (`MCNEXTMESSAGE7Q`) as its words, through the same `_windowed`, `_sent` and
`_video_wire` a send uses (`persist=False`). None for a Learn thread, a thread whose history
does not end on a reply, a prompt that needs vision or carries a video, or one in which the
mark is not found where the words go (`_carries_before`). `rewarm` hands it to the cache
update (`schedule(..., ahead=)`), which reads it after its own reading
(`mc_llm_cache_update._read_ahead`, docs/07 §90.3).

### 89.2 Ready

The cache update publishes `ready` with its end when `mc_llm_next_turn.ready(conversation)`
holds tokens for it; the store keeps `conversation.ready_ahead`
(`!payload.updating && !!payload.ready`), the snapshot's conversation carries it
(`service._ready_ahead`), and the room's, the studio's and the panel's idle status reads
**Ready: your next message starts at once.** (`NS.READY_AHEAD`) for a thread whose start
was read, *Ready.* otherwise. A message taken (`next_turn.taken`) puts it out.

### 89.3 Ready on open

The room and the studio post `POST …/plus/ready` (`mc_plus_api.ready`, `READY_ROUTE`) once a
thread while shown (`getReady`, `readied`, reset by `setShown(true)`); `ops.get_ready` loads
the model if it is not up (`sessions.preload`, *Getting this conversation ready: loading the
model…*) and reads the thread ahead (`rewarm(said=OPENING_TEXT)`), on a thread of its own.
Not for a Learn thread or a plain one, not while a reply or what follows one runs or a cache
update is pending, and once in `OPEN_AGAIN_SECONDS` (20 s) a thread (`_opened_at`). The route
answers `{"ok", "started", "why"}`; a bad key is a 400. A Conversation+ job does not start
while the thread is getting ready (`mc_plus_jobs._conversation_busy`), as it does not while a
reply is written.

Since 2026-12-21 (docs/07 §91) the thread opened is the one on screen. Every other
conversation's cache update stops first, waiting or reading. A thread opened while the
model still loaded for another is not read. A thread whose reading stopped is read again
when it is opened again, even inside the 20 s. A new thread's system prompt is read ahead
for its first message (*Reading ahead how this conversation begins…*). A message sent in
any view stops the other conversations' updates the same way.

### 89.4 Room kept under the reader

In the room and the studio (`javascript/forge_assistant_studio.js`) a reader away from the
end keeps their place by `keepPlace` (rows 120, 121). When the conversation got *shorter*
under them -- a reply cleared for Again or a re-roll, a card that lost its line -- the place
wanted could lie past the scroller's new end, the browser clamped the scroll, and the reader
was pulled up; the clamp's scroll event, arriving before the size watcher, also read as
theirs while a finger was down and docked them. Now:

- `keepPlace` adds padding under the conversation (`holdRoom(px)`: `padding-bottom:
  calc(var(--fade, 18px) + Npx)`, `roomBelow`) when the place wanted is past the end, and
  writes the scroll itself (`writeScroll`, which records `wrote`).
- `scrolled()` takes a scroll at a place it wrote as its own, and a scroll that came with
  the conversation shorter than last seen and at its end (`seenHeight`, kept by the size
  watcher) as the layout's: `keepPlace`, never a dock or a new place.
- The room goes as it stops being needed (`trimRoom`, after every place noted and every
  `keepPlace`); `pin` and Jump to latest drop it; an epoch change and `letPlaceGo` too.
- Docking measures the conversation's own end (`contentToEnd() <= FOLLOW_END_PX`), not the
  scroller's. At the room's end, a wheel turned down, a finger moved up more than 4 px, or
  ↓, Page Down, End or Space docks (`onward`), since the scroller can go no further.
- The top bar's put-away and the fork's put-back read `contentToEnd()` too.

Docked, nothing changed: the room pins to the end as before. No scroll is logged (CLAUDE.md,
the drag account's row).

### 89.5 Tests

`tests/test_plus_always_ready.py` (release before the notes, the line and a message built
again, Stop in line, `_ahead_request`, `rewarm` passing it, `next_turn.read`, `verdict` and
`ready`, the reply's log line with the verdict, the cache update's read-ahead and its waiting
line, the ready route and `get_ready`, Ready in the snapshot, the pages' sources);
`tests/test_plus_room_held_page.py` (Playwright: a reply cleared under the reader keeps them
in place with room that then goes; a press during the shrink does not dock; wheeling to the
end docks with no room left).

## 90. Guides and layouts whoever chose the macro, and pictures that start early (2026-12-20)

The user's last reply of four pictures, BBox on and the macro the model's own choice: the
reply wrote four calls in plain words, as the system note told it to, and each was then
written again as a layout by a refine pass in the Forge lane right before its picture --
20 to 22 s between pictures, 171 s for the four, about 90 of them drawing. "Can we just have
it write BBOX right away with no intermediate step when BBOX is turned on?"; "I don't want
macro to to determine if I want a BBOX prompt or not ... When BBOX is turned, thats when the
model should be instructed to build BBOX prompts"; "If the model chooses the macro, i want it
to use the how to prompt from that macro as well"; "Build it". Five parts.

### 90.1 Layouts in the reply, whoever chose

(Since 2026-12-22 with the message, the macros that take one listed after it: §101.5.)
`mc_plus_layout.NOTE` asks a layout of **every** call of a macro marked layout, one the user
names or one the model chooses, written in the reply. "Marked layout" is the macro's line in
the list (`; layout`), from its model's family and kind (`LAYOUT_KINDS`), never from the
macro's snapshot. `plus_note` no longer says a chosen macro is called with a plain
description and asked for its prompt after: the prompt in a call is the final one.

### 90.2 The guide as the call opens

`ops._with_lookups` watches each part of a Conversation+ reply for a call's opening up to
its name (`mc_plus.OPENING`). For a macro no guide came with -- not named by the message, not
given one already this reply -- it stops the part there, as a lookup does, puts
`mc_plus.chosen_guide` on the wire before the call (`done_wire`: the words before it, the
guide, a blank line, the opening), and goes on from that prefill (`_continued`). The guide is
`guide_block` as a message naming the macro brings it, the values the message asks about
included, and `LAYOUT_REMINDER` after it for a layout macro while BBox is on. Nothing for a
name that is no macro or a fixed prompt. Once a macro, at most `CHOSEN_GUIDES_MOST` (8)
macros a reply; a lookup and a guide in the same part go in the order they were written. The
status says `CHOSEN_GUIDE_TEXT`; the page is given a call's start only once its name is
written (`opening_held`), so it never shows what came after the stop; the thread keeps the
reply's own words. The log line names the macro by its tag (`logged`). *(Since §97.5 the
guide is on the wire in a tag of its own that says it is not the reply's, without its *Call
it in your reply as* line, and a guide the model writes is taken out of what the page shows
and the thread keeps.)*

### 90.3 Early start

`ops._EarlyCalls`, made for each Conversation+ reply in `_with_lookups`, is handed the reply
so far (lookups taken out) after each chunk. On a chunk with a `>` it reads the calls that are
finished -- closed, in order up to the first open one -- through `mc_plus.settle` as the saved
reply will (written as asked, settings kept or refused, the message's *each*), and starts each
new one with `mc_plus_jobs.start_early`: the job `create` would make (`_job_for_call`, the same
context, `_jobs_context`), registered at once and marked `early`, when it runs as written --
queued, a Forge macro, its prompt final, no `@step.N` or `@output` picture. The first call
that cannot start halts it for the reply; so does a `<tool_call>` (settle rewrites it in
place). Allowed only where `mc_llm_sessions.apart_from_images()` -- the image plan does not
apply to the language model's runtime: another card, the Intel GPU, the processor; False when
it cannot be told -- with no `@deepvision.layout` before the reply (any deep look, until
2026-12-24) and no call in its opening.

When the reply is saved, `_plus_calls` matches each started call to the settled call at its
place by `_call_signature` (name, prompt, inputs, fixed, settings, refused) and keeps its id
(`adopt`); the rest are stopped (`drop_early`: cancelled, marked written). `create` reuses a
job already made: its step, steps and siblings set, and the reply's other jobs made at the
time the first was (`created`), so the lanes run them in order and the passes after them. A
reply that saves nothing, fails to commit, or whose calls or jobs cannot be read stops every
one it started. A finished picture of an unsaved reply waits for its writer like any other:
"busy" while the reply holds the thread, "gone" after.

### 90.4 Write-ahead

`create` marks every queued job that needs the refine pass (`ahead`); `_ensure_threads` starts
one thread a reply (`_ensure_ahead_locked`, `_ahead`) that writes them in step order
(`_write_ahead`): the job `writing` while its pass is asked (`_refine`, unchanged), then
queued again with its prompt and `refine` false, so its lane runs it at once. A job its lane
takes first is written there; Cancel while it is written ends it cancelled; a thread that
stumbles leaves the job queued for its lane. Ask first's calls are written when Run is
pressed, as before.

### 90.5 Re-rolls

A re-roll that goes on from the reply's words (`_reroll`'s prefill, `_reroll_pass`) is asked
through `ops.plus_request(..., calling=)`, which now adds what the reply was written with
(`_with_reply_guides`): the guides of the macros the message named after the message
(`mc_plus.decide`, `with_guides`), and each chosen macro's guide before its first call in the
prefill, or before the last call for a macro first called after it (`mc_plus.guided_prefill`).

### 90.6 Logs

Counts and tags only: *the reply chose @macro-3f2a; its guide went on its wire before the
call (1 this reply)*; *reply called @macro-3f2a (started as the reply was still being
written)*; *2 of the reply's 4 call(s) were started as it was written*; *N call(s) started
as the reply was written were stopped: why*; *wrote N call prompt(s) of a reply ahead of
their lane*.

### 90.7 Tests

`tests/test_plus_chosen_guides.py`; the shared fake model of `tests/test_plus_conversation.py`
goes on from a prefill as llama-server does (`rest_of`), reading a guide on the wire as
words the model never wrote.

## 91. One gallery a reply, the thread on screen first, and a picture set up as its call opens (2026-12-21)

The user, after §90: "the images are now generating faster than UI loads ... Sometimes they
show up and disappear as marcos load ... if i submit a prompt, as soon as the structure of the
reply is known, the UI should be painted on display and filled with waiting state for missing
content ... an always keep rule"; "If i switch conversations, I expect only the conversation in
view to take up memory ... switching back to that thread should continue what was queued for
generation, or text that being written"; "I have only one sub component "in reply card"
gallery. Just stack them all left to right, tapping one loads its prompt ... The content should
reflect the selected card"; "when I'm in full screen media view of images and video from
gallery, I want the gallery buttons there ... Basically the same transparent button overlay as
text to image tab!". Then: "Let's develop all that in one pr but skip #3. And also, don't apply
the gallery tap areas to videos. Ohh, and swipe should still work ... I would like that gesture
to not trigger the buttons." Five parts; #3 of the recommendations (the next picture set up
while one draws) is not built.

### 91.1 A picture set up as its call opens

§90.3 started a call's job once the call was closed. Now the job is made as soon as the call's
opening is written up to its name (`ops._EarlyCalls._opened`): the reply so far, the opening
and a stand-in prompt (`OPENING_STAND_IN`, one ellipsis) closed are settled as the saved reply
will be, and when the stand-in is the last call's prompt and nothing before it is unstarted,
the job starts with `awaiting=True` (`mc_plus_jobs.start_early`): queued, `refine` off, its
words empty, marked `AWAITING`. A job that would not run as written -- a refine pass, a fixed
prompt, `@step.N` or `@output` -- is refused, as §90.3's are, and the reply goes on as before.

The lane takes it as any job: its macro, its pictures and its size are read and the size shown
on its card (*Its prompt is being written…*, `WAITING_FOR_WORDS`), and it waits for its words
(`_await_words`: `Refused` after `AWAIT_SECONDS`, 600, a stop or an ended job ending the wait).
When the call closes, `_EarlyCalls._saw` finds the call at that place with the same opening
(`_opening`) and gives it its words (`fill_early`: the job `_job_for_call` makes of the real
call, refused when that one would need a pass, has a fixed prompt or another macro); the lane
goes on at once. A call that closed otherwise is dropped and started as §90.3 starts one. A
reply paused (§91.3) drops its waiting call (`drop_awaiting`), so the lane is not held for it.

### 91.2 The jobs file off the lane

Every change of a job wrote the whole jobs file, with an fsync, on the thread that made it --
the lane's own, about five times a job: on Windows the seconds between one picture and the
next. Now `_save_locked` asks and a writer thread (`_store_writer`) writes: 50 ms after the
first ask (`STORE_SETTLE_SECONDS`), every ask since then in one write, compact JSON, a temporary
file, fsync and a rename as before. `flush` waits for it (10 s, `FLUSH_SECONDS`), as does
`reset` and the end of the process (`atexit`); a writer thread that is gone is written for at
once. A change of file with a write pending writes the old one first.

### 91.3 The thread on screen first

A message sent in one thread holds every other Conversation+ thread's work
(`ops.hold_others`, from `begin`): its reply stops where it is and keeps its words (docs/07
§92), and its pictures wait (`mc_plus_jobs.hold_except`: the threads with work not over are
held, `_held`). A picture being drawn finishes; one waiting is not taken (`_next` leaves a held
thread's jobs), and says *Waiting: a message in another conversation goes first*
(`HELD_STATUS`, `held` in `describe`). Its write-ahead (§90.4) and its Count's next reply wait
too (`_wait_unheld`; `_conversation_busy`; `ops._held_counts`). Of the threads not held, the
picture queue takes the thread on screen first (`_screen`, set by `on_screen`), then the oldest
job, as before.

Opening the thread again lets it all go (`ops.resume`: `on_screen`, `release`, the held replies
woken, the Count begun). The room's opening is POST `/ready` (`get_ready` resumes first); the
panel and the WanGP studio post `/resume` when they open a thread whose reply says it is paused
or whose jobs are held (`Cards.resumeHeld`), once at the opening: a thread left on screen while
a message is sent in another stays held until it is opened again. Only looking at a thread
holds nothing.

### 91.4 One gallery a reply

Each reply has one card (`groupsOf`: one group of every run of every call, in the order its
calls were written, then Again's, Re-roll prompt's and the Reroll's runs at the right end). Its
gallery is the row at the card's top: a frame for each picture each run is to make, at the
picture's shape -- *Waiting for image…* or *Waiting for video…* with dots (`waitingFrame`) --
filled in place with the picture or *Cancelled* (`fillStrip`, `fillTile`; Forge's live
preview too, until §96). Frames are only added and filled, never made again or taken out (a reply still
being written keeps even a frame its saved card does not use until it is saved), so nothing
under it moves as pictures come. Tiles are keyed by their call's place for a call's first run
(`c<n>:<i>`), so the frame a call being written was given is the one its picture fills, and by
run otherwise.

The card under the gallery -- its heading, status, *Its prompt*, the specs line, its buttons --
is the selected run's (`versionOf`): the run the reader tapped, kept until they press Again or
Re-roll prompt; else the one being made, the one that started last of two; else a run the
reader's Again or Re-roll prompt made, queued, at once; else the newest. A tap selects, a double
tap is full screen. **Stop all images** and **Stop all videos** stay on the card while a run of
the reply is still to be made in that queue, whichever is selected, both for a reply with
pictures and videos still to come (`paintStopAll`). The reply's calls are not written in its
words any more: no "`@name`" lines (`shownText`).

A frame is at its picture's shape from the first -- the job's size, else its macro's
(`plannedSize`) -- and a run that ends with nothing keeps that frame, its stop mark or *Nothing
made* in it (`shapedFrame`). Each tile says its place in the gallery, *Picture 3 · @image.7*, a
batch's pictures each their own (`relabel` when one is put in before it), and the scrubber
*Picture 3 of 9*. A reply's lone picture is shown whole, a gallery's tiles as small copies. The
gallery is as wide as the bubble may be (`.job-strip`), so the tiles' size never follows the
card's buttons as another run is selected. The card's own place for what a run made is empty and
hidden: nothing is drawn or fetched twice. A card held at its height while a run is made keeps
its height unrounded (`cardShape`), so nothing under it moves by a pixel.

A reply being written is drawn from its words as they come (`Cards.provisional`): a frame for
each call whose name is written -- the job started for it where there is one, else a stand-in
(`slot:N`, *Its call is being written…*) -- and the saved reply's card takes it over in place
(`takeOver`). The panel and the WanGP studio draw the same card.

Gone: a card a call, a call's row of runs and its ▦, the pager ‹ ›, and the swipe on a card
(`paintPager`, `turn`, `toggleGallery`, the card's `wireSwipe`). The row's **In view** slider and
its scrubber stay, shown once the gallery has more than one picture. *(Since §97.3 a height
slider, on every gallery, in In view's place; since §97.1 the card under the gallery shows its
details only once the space around the pictures is tapped.)*

### 91.5 Full screen: the gallery's zones over a picture

Over a picture the full-screen view has the Gallery Quadrant's five zones (`ZONES`, the view's
`.zones`): ⬇ Download or ⬇ Folder at the top left, as its setting says (§19); ✕ Back in the top
middle; 💾 Save, Forge's Save, at the top right; ◀ Previous and Next ▶ along the bottom. They
are clear but for their words when the first picture shows (500 ms, `ZONE_HINT_MS`). *(As
first built a zone was also lit for 250 ms when it was tapped or the mouse came into it, and
red for 600 ms when it could not do it; neither is drawn since §92.1.)* Forge's Save of a
picture of yours is said in words (a picture of yours goes to the downloads). *(As first built a tap was the zone's at
once, never the first of a double tap -- `onTaps`' `now` -- so two quick taps on Next moved
twice; since §93 a tap is the zone's once no second tap has come, and a double tap leaves.)* A press that moves is a swipe or
nothing, never a tap, so a swipe moves and presses no zone. A hold still attaches. Over a
picture ‹ › and the ✕ give way to the zones; the count stays, and the keys stay the view's
(`keepFocus`: the hidden ✕ had them, and Escape went on to the Gallery under the view too).

*(As first built, on a window at least 900 pixels wide and 1.5 times as wide as tall, with a
mouse, and the quadrant's own pad setting on, the zones were its pad at one side
(`.zones.pad`), its grip dragged or clicked to the other side, the side kept where the quadrant
kept its own (`mc-gallery-quadrant:pad-side`). Since §95 the zones are always the whole view.)*

A video has no zones: a tap plays or pauses it, a double tap leaves, ‹ › and the ✕ stay.
Full screen also moves through the pictures of a reply still being written (`mediaList`).

### 91.6 Logs

Counts, tags and seconds: *reply opened a call of @macro-3f2a: its picture is got ready while
its words are written*; *macro @macro-3f2a was ready 2.4 s before its words were written*;
*a message goes first -- 1 reply(ies) and the work of 2 other thread(s) wait until each is
opened*; *a reply waits, its words kept, while another conversation's message goes first*;
*a held reply goes on after 41.0 s*; *a thread was opened -- 1 reply(ies) go on, its Count goes
on*; *Conversation+'s Count waits until its thread is opened*.

### 91.7 A size written as the model was shown it

The user, the same day, with a card saying *size is two numbers, as 1024x768, not "1920x1088
(16:9)". It ran as the macro has it.*: "the macro are not able to properly grab what the LLM
wants for resolution. Is LLM doing it wrong?" The model was shown each macro's sizes with their
shape after them (`mc_plus_size.model_line`: *1080p: 1920x1088 (16:9)*; WanGP's
*1920x1088 (1080p (16:9))*) and wrote one back as it read it; the call's size was refused and
it ran at the macro's own. Now a size is two numbers with what came after them passed over: a
shape in brackets, one bracket inside it at most, a bare *16:9*, or *px* after a number
(`mc_plus_size.SIZE`, read by `parse` and by `mc_plus_macros`' check of a call's settings);
anything else after the numbers is still refused, in the same sentence. The line that tells
the model how to write a size says *the two numbers alone*. The size is then held to what the
generator takes as before (§49).

### 91.8 Tests

`tests/test_plus_sizes.py` (a size written with its shape), `tests/test_plus_opening_start.py` (the set-up at the call's opening and the jobs file's
writer), `tests/test_plus_on_screen_first.py` (holding and going on, the queue's order),
`tests/test_plus_reply_gallery_page.py` (the gallery) and
`tests/test_plus_viewer_zones_page.py` (the zones).

## 92. Full screen: no overlay on a tap, and the wheel's zoom (2026-12-21)

The user, the same day, after §91.5 was in: "give the conversation + full screen gallery some
scroll wheel zoom support when in full screen. And also, do not render those semi transparent
overlay when I tap a tap area in full screen gallery."

### 92.1 Nothing drawn over a zone

A tap on a zone acts and draws nothing (`Viewer.zoneTap`): no darkening, and no red where it
cannot act -- at either end nothing happens, and Forge's Save of a picture of yours is still
said in words over the view (`refuse`). The mouse coming into a zone draws nothing either: a
remote desktop's tap is the mouse coming into the zone and then pressing, so the lighting on
the mouse was the same overlay at the same moment, and both are gone (`light`, `hover`,
`ZONE_LIT_MS`, `ZONE_REFUSED_MS`, `.zone.lit`, `.zone.refused`). The zones' words still show
for half a second when the first picture shows. *(The pad on a wide window with a mouse was
still drawn faintly so it could be found, until §95 took it out.)*

### 92.2 The wheel's zoom

The wheel over the full-screen view zooms what it shows, a picture or a video, around the
pointer (`wheelZoom`, `zoomTo`): a notch (100 px) about 16% (`ZOOM_PER_PX`), a trackpad's
pinch -- the wheel with Ctrl, as the browser sends it -- `PINCH_PER_PX` a pixel, from its own
size up to eight times it (`ZOOM_MOST`). The point under the pointer stays under it while
the picture is larger than the view along that side; where it is smaller it is centred on
that side, and it is never pulled in past the view's edge (`placeZoom`, by the picture's own
box inside the element, `object-fit: contain`). Zoomed in, a drag moves it (`panTo`, a grab
cursor) and is neither a swipe nor a tap; a tap that does not move is still its zone's. The
wheel over a video's bar or the corner's buttons zooms nothing. Moving to another picture or
video (a zone, a key, a swipe at its own size, ‹ ›) shows it whole (`show`). A window resized
keeps the zoom inside the view. The page behind never scrolls while the view shows, as before.
*(Since §98.3 the wheel zooms a gesture at a time, around where the gesture began, and a flick
glides on: §98.4.)*

### 92.3 The attached ring: only as it is attached, and gone by itself

The user, the same day, with full screen of the last picture framed in a light line along the
screen's edges: "I dont want it to show like it is now ... I just opened the last image and
there was the white border. And it wasn't temporary ... If it's going to show up, it needs to
go away on its own, or only show up when I perform an action that attaches that image." The
view was marked while what it showed was attached to your next message, for as long as it
was (`data-attached`, painted on every `paint`), as an outline of the media element -- which
fills the screen and shows the picture `object-fit: contain`, so the outline was the screen's
edges, not the picture's, and in the theme's accent. A picture held on its card, or by a
remote's long press (a right click), was framed every time it was opened.

Now nothing lasting says so in full screen: the chip over Send and its card's outline do. A
hold or a right click that attaches it rings the picture itself -- its box inside the element,
zoomed or not, as much of it as is in view (`fittedBox`, `shownBox`) -- for 1.2 s
(`ATTACHED_RING_MS`), the ring then fading over 0.3 s (`RING_FADE_MS`) and gone
(`ringAttached`, `unring`, `.ring`); moving to another and leaving end it at once. Opening
one that is attached already draws nothing around it. *(A right click there attaches nothing
since §98.2.)*

A hold on one that is attached takes it off, and that has a ring of its own (the user, next:
"how about a different color border for removing it by the same action? Make it subtle"):
the same box and the same 1.2 s and fade, thinner -- 2 px, not 4 -- and a soft red at 55%
(`ringAttached(true)`, `.ring.off`), whatever the theme's accent.

### 92.4 Tests

`tests/test_plus_viewer_zones_page.py`: no zone's classes or style change on the mouse coming
in or a tap; the wheel around the pointer, its limit and back out; a drag zoomed in, held at
the edges, moving to no other; the next one whole; a video's zoom, not from its bar.
`tests/test_plus_attach_page.py`: the ring around the picture's own box as it is attached,
gone by itself, the part in view when zoomed, never on opening one attached already; the
removal's thinner soft red ring as a second hold takes it off, gone by itself too;
`tests/test_plus_gallery_hold_page.py` reads the ring for the Gallery's holds.

## 93. Full screen: a double tap leaves, and a zone waits for the pause (2026-12-21)

The user, the same day, after §92: "Let's add back the double tap to exit full screen gallery,
we can keep the gallery buttons by making them delayed, wait for pause. So like, double tap
action should be short enough that if I tap once and wait, than a single tap goes through to
gallery buttons, but a double tap exits back to Conversation view."

### 93.1 Two taps leave; one tap and a pause is the zone's

Over a picture a tap is no longer its zone's at once (§91.5's `onTaps`' `now`, gone with its
one caller). The tap layer counts taps as it does everywhere else (`onTaps`): a second tap
within `DOUBLE_TAP_MS` (300 ms) and `DOUBLE_TAP_PX` (32 px) of the first leaves full screen
for the conversation (`close`), wherever the two landed -- on any zone or over a video -- and
nothing else happens: no move, no save, no download. One tap with no
second in that time is its zone's then (`Viewer.tapped`, `zoneTap`): ⬇, ✕ Back, 💾, ◀ or ▶,
as before, 300 ms after the tap. A video is as
it was: a lone tap plays or pauses it, a double tap leaves. A hold attaches, a press that moves
is a swipe or a zoomed picture's drag and never a tap, and the keys are unchanged.

So two quick taps on Next no longer move twice: they leave. To move twice, tap, wait, and tap
again, or swipe, or press →.

### 93.2 Tests

`tests/test_plus_viewer_zones_page.py`: a tap on Next does nothing at 120 ms and moves once
the window has passed; two quick taps on Next leave without moving; two quick taps on 💾 leave
and save nothing; every zone tap there and in `tests/test_plus_viewer_moves_page.py` waits past
the window (`PAST_DOUBLE_MS`, 400 ms). `tests/test_plus_versions_page.py`: ✕ Back leaves after
the pause, and a double tap in the middle of a picture leaves.

## 94. Opened while the model loads, and a message elsewhere stops its load (2026-12-21)

The user: "when. open conversation +, it should show me the conversation as soon as possible.
right now, its waiting for load. the load should only possibly block or delay a response, not
the viewing on a thread!"; then "make it show asap while load is in background. Load get
interrupted if I send a prompt from a different thread than what's loading".

### 94.1 It shows at once

The thread's snapshot waited for the model's start, through its token counts (docs/07 §93.1).
It no longer does (docs/07 §93.2): the thread, its cards and its status line show at once, the
meter and the token bar estimated until the model is up. The opening's getting ready (§89, the
room's `/ready`) goes on in the background as before -- *Getting this conversation ready:
loading the model…*, then *Getting this conversation ready…* -- and only a message sent meanwhile
waits for the model.

### 94.2 A message in another thread stops it

The thread being got ready keeps a stop (`ops._opened_now`, by thread); your message in another
thread sets it (`_stop_openings`, from `begin`, before the other conversations' readings give
way, §90; a Count's next reply does not). Then:

- waiting for the card's turn, nothing is started (`preload`'s `waiting`): the message's own
  reply takes the turn and starts the model;
- with the model starting, the start goes on, since the message needs the same model;
- it is not read ahead once the model is up (`_stood_down`), and a reading scheduled just as
  the message came is stopped (`mc_llm_cache_update.drop`); a reading already under way is
  stopped by the message as before (§90);
- its line is put away at once, unless it was opened again since, and it is got ready again
  as soon as it is opened again (its `OPEN_AGAIN_SECONDS` mark forgotten).

A message in the thread itself stops nothing: its reply waits for the model, as before. The log
says it in counts: *a message was sent: 1 other conversation(s) being got ready as opened
stopped -- a model's start under way goes on for the message*, and *Conversation+ — a thread
was opened: the model was loaded in 23.2 s; a message was sent in another conversation, so
this one is not read*.

### 94.3 Tests

`tests/test_plus_open_while_loading.py`.

## 95. Full screen: the zones are always the whole view (2026-12-21)

The user: "Some time ago, we introduced gallery buttons behavior where if the screen's so big,
it would only render the 5 buttons on one side of the screen. On the other side, and I can drag
it. I want to remove that behavior. So every time I'm in full screen, the button should be in
full screen. There should be no ability to drag a smaller touch area."

### 95.1 No pad

Over a picture the five zones are the whole view, whatever the window's size and whatever the
pointer (`Viewer.zoneAt` reads the view's box alone): the top half in thirds, the bottom in
halves, as on a phone. There is no pad at one side, no grip and nothing to drag: §91.5's
`.zones.pad`, `wireGrip`, `QUADRANT_PAD`, `PAD_FROM_PX`, `PAD_ASPECT`, `PAD_SIDE_KEY`,
`PAD_DRAG_PX` and `FINE_POINTER` are gone, and `layoutZones` only writes the top-left zone's
words (⬇ Download or ⬇ Folder). A tap acts on its zone once no second tap has come, a double
tap leaves (§93), and a video keeps its own tap (§91.5).

### 95.2 The Gallery Quadrant too

Forge's own gallery preview had the pad first (2026-12-01; README, *Gallery Quadrant*), and the
full-screen view only followed it. It goes there too, with its switch: the zones are the whole
preview however wide it is (`javascript/model_chain_gallery_quadrant.js` loses "The pad", its
ResizeObserver and the `gqaPads` marker; the stylesheet loses `.gqa-pad` and `.gqa-grip`;
`mc_gallery_quadrant.OPT_PAD` and its Settings row are gone). A value Forge kept for
`model_chain_gallery_quadrant_pad`, and the side kept in `mc-gallery-quadrant:pad-side`, are
read by nothing.

### 95.3 Tests

`tests/test_plus_viewer_zones_page.py` (a wide window with a mouse, an old pad setting and side:
the whole view, no grip; the source holds no pad), `tests/test_gallery_quadrant_js.py`
(`TestNoPad`), `tests/test_gallery_quadrant.py` (the section's three settings).

## 96. A reply's gallery: its own pictures alone, empty until they come, never gone (2026-12-21)

The user: "I'm still noticing some redraw when I request images to be created. In fact,
sometimes I see an image that is not being created being populated. I think it's the image
that's being referenced by the notes maybe. I'm not sure. Can you take a look and ensure that
only the images that I want to be created get put into the placeholder card? Just as well,
the media should all be empty until real content arrives. It should draw as soon as possible,
and it should be accurate, and it should never disappear."

### 96.1 What filled a frame with another picture

Two things.

- **Another reply's early calls.** A reply still being written filled its frames (§91.4) with
  every early call of the thread (§90.3, §91.1) that no saved reply listed, by its place among
  the calls (`Cards.provisional`). A saved reply lists only the jobs of the version it shows
  (`mc_plus.with_jobs`), so an earlier version's -- Regenerate's, an earlier reply of a Count
  -- and a stopped reply's early call that had already finished (`drop_early` cannot cancel a
  done job) were all candidates, the oldest first: an older run's picture filled the new
  reply's first frame and was swapped for the right one when the reply was saved. That was the
  redraw, and the picture "not being created".
- **Forge's live preview.** The run being made showed Forge's live preview in its tile (§32).
  For an edit, the early steps' preview is close to the picture it starts from -- the one the
  message attached or named -- so the tile looked like a picture that was not being made.

### 96.2 A reply's own early calls alone

An early call records the reply that started it, the operation's id (`mc_plus_jobs.FOR_REPLY`,
`start_early(..., reply=)`, from `_EarlyCalls._start`), and one its reply does not keep is
marked `dropped` when it is stopped, done or not (`drop_early`, its `seq` moved so a page sees
it). Again and a run of a count copy a job without either mark, or `early`
(`_EARLY_MARKS`). The views put the operation's id on the row being written (`operation`: the
panel's and the room's `render`, the studio's, the store's `drawnConversation` for a reply that
ended written), and `Cards.provisional` takes only the early calls whose `for_reply` is that
id and that are not dropped -- a cancelled one of its own stays, said so.

The row being written is keyed by the reply too (`p:<thread>:<index>:<operation>`,
`writingAt`): a reply at the same place after one that was not saved -- stopped, failed --
starts a row of its own, the other's frames dropped with it, and the reply saved takes its own
row over (`takeOver`) or, when it has one already, the row it was written in goes.

### 96.3 Empty until it comes

No live preview is asked for or drawn: the progress route is asked with `live_preview: false`
and `id_live_preview: -1`, and `paintLive` paints the bar and the state line alone (`runTile`
and the `.job-preview` styles are gone). A tile is its waiting frame -- *Waiting for image* or
*Waiting for video* -- until its own picture is there; since §99 the frame says how far its
run has got.

### 96.4 Drawn as soon as it can be, and never gone

- **Every frame from the first.** A call still being written has a frame for each picture its
  run will make: the thread's Batch size for a picture macro, one for a video macro
  (`provisional`'s slots carry `batch`), so no frame is added when its job comes.
- **A frame changes in place.** A frame still waiting takes its picture's shape -- the macro's
  size until the run says its own -- or another kind, without being made again (`fillTile`,
  `shapeFrame`).
- **A stand-in becomes its job.** The row's key holds which run each tile is, so a frame given
  to a call still being written (`slot:N`) becomes its job's when the job comes, though nothing
  else about it changed; and a tap reads the tile's run and the row's reply as they are then
  (`choose`). Until now the tile kept the stand-in's run, and a tap on it chose nothing.
- **The frame stays until the picture can be seen.** A picture that came is put in behind its
  frame (`.strip-item.arriving`, the picture at no opacity over it), and the frame is taken
  out once the picture has loaded, or could not be and says *Picture unavailable* in its place
  (`output`'s `arrived`; a video once its first picture is there, or 1.5 s after its length is
  known, `ARRIVE_VIDEO_MS`). The tile is never empty between them, and its size does not
  change. A small copy is asked for once the tile is near the view (`whenNear`), and the frame
  stays until then.

### 96.5 Tests

`tests/test_plus_reply_gallery_page.py` (another reply's and a dropped early picture never in
the frame, its own in the same frame; a frame each for the thread's Batch size, kept as the job
comes, and the next reply at that place with a row of its own; a frame's shape changed in
place; the frame kept until the picture has loaded, the tile's height unchanged; a picture that
cannot be loaded taking the frame's place), `tests/test_plus_cards_page.py` (the studio: another
reply's early picture out of the frames; the panel and the studio wait for the picture to
arrive), `tests/test_plus_page.py` and `tests/test_plus_row_first_page.py` (the progress asked
without a preview, none drawn, the frame kept), `tests/test_plus_opening_start.py`
(`TestAnEarlyJobIsItsRepliesAlone`), `tests/test_plus_jobs.py` (Again of an early call carries
no mark), `tests/test_assistant_sticks_js.py` (a reply that ended written names its reply).

## 97. A reply's details on a tap, its row sideways only, a height slider, the bar on a held scroll, and its guides kept out (2026-12-21)

With a screenshot of a card (*In view*, the tiles, `@moss.image MOSS-Image · New image`,
*83% · about 2 s left*, *Its prompt*, the specs line, Cancel and Stop all images):

1. "The content under the image gallery (macro name, status, prompt, etc), i would like it to
   be hidden by default, and only see it when reveal it by tapping on blank space in that
   black gallery background area. Design it nice and compact."
2. "I want the scroll to only accept left right scroll or drag actions. right now, it is
   scrolling left and right with up and down scroll events!"
3. "The scrubber that changes the size is no good for this page. Lets just put a smooth size
   scrubber. It should keep the aspect ratios and grow / shrink the height of that gallery
   row. The images would grow / shrink in real time to fill the row as it does now, just now
   to a smooth scrubber. There needs to be a reasonable minimum and max."
4. "Right now, the show trigger for conversation+ settings top bar is to drag down for one
   second, lets also add scrolling down for one second. Any scroll down that continues input
   for 1 second."

And, with the logs of a run: "it seems after recent changes, i am seeing my "how to prompt"
system prompt show up in replies more often! ... i don't want my system prompts literally or
other PII in logs."

### 97.1 The details on a tap

A card shows its gallery alone until a tap on the space around its pictures
(`.job:not([data-details])` hides every child but `.job-strip`). The space is the card's own
background, the gallery's, the row's between and after its tiles, the line under the row and
the head's between its words (`BLANK_PARTS`, `blankSpace`); never a tile, which picks its run
(§91.4), the scrubber, the slider, a word or a button, and never a tap that ends a selection
of text. The same tap puts them away. A second tap within the double-tap window does nothing
(`toggleDetails`, `DOUBLE_TAP_MS`), so a double tap is not two.

Whether a reply shows its details is kept with its gallery (`kept.details` on the strip), so
it holds through every redraw, a run tapped and the saved reply taking over a reply being
written (`takeOver`), and is forgotten with the page. A card waiting for **Run** (`proposed`)
shows them always: Run and Not now are there to be pressed. A card's height kept while a run
is made (§91.4) is kept only for the same state of its details (`cardShape`'s `details`).

Compact: the card's gap is 4 px, the head 0.92 em, the buttons 26 px tall at 0.84 em, the
meter 2 px; shown, the details sit under a hairline under the gallery. The gallery's title
says *Tap the space around the pictures to show or hide the details*.

*(Replaced by §98.1 the same day: the details show exactly while the message shows its
actions, opened by a tap on the message or on the card but for its controls and pictures.)*

### 97.2 The row sideways only

The row no longer turns an upright wheel into a sideways scroll: it scrolls by the browser's
own sideways scroll alone -- a sideways wheel, a trackpad, a finger, Shift with the wheel --
and an upright wheel over it scrolls the conversation (`wireStrip`'s wheel listener only
notes the reader's hand, and only for a sideways one). Its scrubber and a drag on it are as
they were.

### 97.3 The height slider

*(Each picture's tile at its own shape is replaced by §105: every cell is a square. The slider
is as it was.)*

**In view** -- how many pictures across -- is gone. Every gallery is as tall as one height,
each picture at its own shape: a tile is the height times its picture's width over its height
(`tileRatio`, `--ratio` on the tile, `shapeTile`), never wider than the row (`min(..., 100%)`,
its height following its shape then). A frame still waiting has the shape its run is to make,
from the first, and changes it in place (§96.4); a run stopped before it made anything keeps
that shape. The tiles sit on the row's foot (`align-items: flex-end`).

Under the row, on its line with the scrubber: a slider between a small and a large picture
glyph (`.strip-size`, `sizeGlyph`), *Picture height*, on every gallery, one picture or many.
It moves in pixels, step 1, and every gallery and lone picture of every place that draws cards
follows as it moves (`setGalleryHeight`, `EVERY_CARDS`, `fitAll`): the room, the panel and the
studio. The height is kept by this browser (`plus-gallery-height`), 240 until moved, at least
64 (`GALLERY_HEIGHT_MIN`) and at most 720 (`GALLERY_HEIGHT_MAX`); shown, it is also held under
four fifths of the window's height (`galleryHighest`, `GALLERY_HEIGHT_WINDOW`), the slider's
end. A row moved along keeps the same pictures in view as it grows or shrinks
(`fitStrip` scaling its `scrollLeft`). A count kept by an earlier build becomes the height its
row's pictures had, once, from the first row drawn (`galleryHeight`'s width).

Settings' **Pictures** row is **Picture height**, the same slider, saying *240 px*.
`forgeAssistant.plus.setGalleryHeight` and `galleryHeight` replace `setInView` and `inView`.

### 97.4 The bar on a held scroll

The room's top bar (§76) shows too when the reader keeps scrolling for a second, back or
forward: the wheel turned with no gap over `BAR_WHEEL_GAP_MS`, the scroll bar dragged, or
↓, Page Down, End or Space held (a key's repeats are one run however long its first repeat
waits) -- `barHeld`, one run a way. A new run forward puts the bar away as it starts, so a
short scroll down still hides it; held, it comes back a second later. At the conversation's
end, where a scroll down moves nothing, the wheel kept turning shows it all the same, and the
end keeps it -- through the layout keeping the reader docked as a reply is written -- until
their next scroll forward or a finger dragged up (`barAtEnd`, `askBar`). A sideways wheel
never counts. While a run goes on its own scrolls neither show nor hide the bar any other way
(`barHolding`). A finger is as it was: dragged down and held.

### 97.5 A chosen macro's guide kept out of the reply

Since §90.2 a chosen macro's guide went into the reply's own words on its wire, before its
call, as a message brings it: *[How to prompt @NAME ...]*, the guide, *Call it in your reply
as ...*. It was a thing the reply had written, and the model, choosing its next macro, wrote
one of its own before that call -- the guide as it remembered it -- which the page showed and
the thread kept, and whose example call, `<macro name="NAME">the prompt</macro>`, was a call.

- **On the wire** the guide is in a tag of its own whose first line says it is not the
  reply's (`wire_guide`, `GUIDE_SAID`: `<guide of="@NAME">` ... `</guide>`), without the line
  that says how to call it, since the call follows. A re-roll's prefill has it the same way
  (`guided_prefill`).
- **One the model writes** -- in that tag, or as a message's *[How to prompt @NAME ...]* to
  its *Call it in your reply as ...* line, a call that starts a line, or the end -- is taken
  out of what the page is given, the start of one held back until it is one or is not
  (`guides_held`), and out of the reply kept, the early calls read and a pass of re-rolls'
  calls (`without_guides`). A call opened inside one is given no guide (`in_guide`).

The logs were read for it: they hold no prompt, guide or name. llama-server's own log has its
template's built-in example and the sampling numbers of each request, no text of the
conversation; ours names macros by their tags (`logged`). The guide's text was never in a log;
the page showed it because the model wrote it.

### 97.6 Tests

`tests/test_plus_top_bar_page.py` (the wheel kept turning forward at the end shows the bar and
one quick turn does not; a bar asked for at the end stays as the reply grows and goes with the
next turn; far from the end a held turn forward hides and then shows it; a sideways wheel never
counts; a key held down), `tests/test_plus_attach_page.py` (the slider sizes the row and is
kept, held between 64 and the window's most; the row keeps its place as it grows; a sideways
wheel moves the row and an upright one never does; one picture has the slider and no
scrubber), `tests/test_plus_settings_page.py` (*Picture height*; a lone picture as tall as a
row's at its own shape; Settings' slider and the row's sizing every gallery at once; the least
and the most; an old count migrated; a row narrower than a picture showing it whole),
`tests/test_plus_reply_gallery_page.py` (details hidden until a tap on the space around the
pictures, put away by the next, kept through a redraw and a run tapped; a double tap one tap; a
tap on a tile or the slider never toggles; a proposed card's always shown),
`tests/test_plus_guide.py` (*Picture height* a word the page draws), `tests/test_plus_chosen_guides.py` (the guide's tag on the wire and in a re-roll; a
guide the model writes, bracketed or tagged, never shown or kept and its example never called
nor given a guide; what is held back while it may still become one; a pass of re-rolls reads
no call out of one). Translated: tests that tap a tile or need every tile in view set a
shorter height; tests that press a card's buttons show its details first (`show_details`);
the waiting frame's shape is read off the tile's `--ratio`.

## 98. A reply's details with its actions, no right click in full screen, the wheel's zoom by the gesture, a flick, and a model's file alone in the log (2026-12-21)

The user, the next round: "remove the checkpoint folder from that log line, but also, let's
remove the ability to add as attachment from full screen gallery via right click mouse. This
gesture collides with two finger drag to scroll, when remote! Also, I want to make that show
hide of image generation have a new trigger. It should be tapping anybody of the message
causes the options to appear. Just like now where the message options for return and continue
etc, those buttons show up when I tap on message body. So lets make the gallery details and
buttons in message tied to this same action. The reply and the message media gallery options
should show / hide at the same time." Then: "the scroll to zoom in full screen gallery is
weird. It should simply zoom into the area of the screen I'm scrolling. When release it should
stay there. Right now it jumps and resets alot ... Do we need some debounce here? Again, on
touch screen remote desktop, scrolling is two fingers on the screen dragging. Maybe that's
causing the jumps?" And: "would like some momentum so I can flick drag the full screen image
when zoomed in."

### 98.1 The details with the message's actions

A reply's cards show their details exactly while its message shows its actions, in every
place that draws them -- the room, the Forge Assistant's panel and the WanGP studio. Cards no
longer keep a state of their own (`kept.details`, `detailsShown`, `toggleDetails`,
`BLANK_PARTS` and `blankSpace` are gone): each card asks its place whether its message is open
(the owner's `messageOpen`, Cards' `messageOpen`) as it is drawn, and `setDetails` sets
`data-details`, letting go of any height or room kept for another run's lines when it changes.

- **A tap on the message** -- its words, as before -- opens its actions and its cards'
  details, and the next puts both away. A tap on another message moves both there; in the
  panel a press anywhere else puts both away (`dismissActions`).
- **A tap on a card** is a tap on its message, but for what is the card's own to tap
  (`CARD_OWN`, `tapsMessage`): a button, a field, a link, a fold's summary, the slider, the
  scrubber, a tile, a picture or a video. So its words and the space round its pictures open
  and close the message too (the owner's `tapMessage`, through Cards' `tapCard`); a tap that
  ends a selection of text does nothing, and a double tap is one tap (`DOUBLE_TAP_MS`).
- **The room** asks for the actions bar on the bubble (`Studio.messageOpen`), so its rule is
  the actions' rule: the message tapped (`opened`), never a reply being written. A tap
  toggles `opened` and draws the room again (`Studio.tapMessage`, which `tapTranscript` now
  calls too).
- **The studio** follows the same rule, and since its newest finished reply always shows Use,
  Use & Generate and Copy (`showsActions`), that reply's cards show their details too; an
  older one's once tapped.
- **The panel** opens a message by its key (`reveal`); its cards are in a shadow root the
  panel's own tap never sees, so a card tells the panel (`tapMessage` calls `reveal`) and
  `reveal` -- after a tap, a press elsewhere and every redraw -- brings the cards' details to
  the actions' state (`Cards.syncDetails`).
- A card waiting for **Run** shows its details always, as before; a tap on it still opens or
  closes its message's actions.
- The gallery's title says *Tap the message or the space around the pictures to show or hide
  its actions and details*.

### 98.2 Full screen: a right click attaches nothing

In full screen a right click no longer attaches or takes off what is shown (`pressHolds`'s
`menu: false`, `onTaps`' `menu`, the viewer's): on a remote desktop it is what a touch screen
sends as two fingers land to scroll. The browser's own menu still never shows there. A hold
still attaches -- a finger, a pen or the mouse's left button held still for `HOLD_MS` -- and
rings the picture as §92.3 says. On a card, in the row of runs, on your own pictures and in
the Gallery a right click attaches as before (§21.1).

### 98.3 The wheel's zoom, a gesture at a time

Why it jumped: a remote desktop sends two fingers scrolling as the wheel, with the pointer
moving under them, and often a press as they land or lift. Each turn zoomed around where the
pointer was then, so the picture slid; the press, read as a swipe, set the media's transform
back to a swipe's (`follow`), the picture's own size under the reader; and read as a tap it
pressed a zone, whose ‹ or › showed the next one whole (`show`). A small turn back as the
fingers lifted zoomed out again.

- **One gesture.** Turns of the wheel with no gap over `ZOOM_GESTURE_MS` (250 ms) are one
  gesture, on one picture. It zooms around the point under the pointer where it began
  (`wheelZoom`'s anchor, `zoomAround`), wherever the pointer drifts while it goes on, and
  what it leaves stays: nothing settles or springs back after it. The next gesture anchors
  where it begins.
- **A turn back is a turn back** only once `ZOOM_TURN_PX` (40 px) of it have come within the
  gesture; a pinch (Ctrl) turns at once.
- **The quiet after it.** For `ZOOM_QUIET_MS` (600 ms) after the wheel, a tap presses no
  zone and a double tap does not leave (`justWheeled`). A press the wheel turns under is no
  swipe, tap, drag or hold: it moves nothing when let go (`wheels`, counted by `wheelZoom`),
  and the wheel ends a hold and a tap under way (`pressHolds`, `onTaps`).
- **A swipe never draws over a zoom** (`follow` does nothing while zoomed), and zoomed, a
  press is a drag alone, as before.

Moving to another picture or video, and leaving, still shows the next one whole.

### 98.4 A flick

Zoomed in, a drag let go of while still moving glides on (`flick`, `stopGlide`): at the speed
of its last `PAN_SAMPLE_MS` (100 ms), at most `PAN_MOST_SPEED` (5 px a millisecond), losing
`PAN_FRICTION` of it a millisecond, until under `PAN_STOP_SPEED` -- about a second from a fast
flick. None when it was held still for `PAN_STALE_MS` (80 ms) before being let go, or moved
slower than `PAN_FLICK_SPEED`. An edge stops it that way and it slides on along the other.
A press, the wheel, moving to another picture and leaving stop it at once.

### 98.5 A model's file alone in the log

A checkpoint is named by its file in the log, never with the folder it is in under the models
folder (`Krea\kroma....safetensors` was a folder of the user's): `mc_log_privacy.model_file`
at each line of `mc_memory` that names one -- the RAM cache's holds, restores, releases and
refusals, the cold LoRA lines, the preload's two lines -- and, as a backstop for any line
from anywhere, the logger's filter takes the folders off a name that ends in a model's file
type (`unfolder`, `MODEL_FILES`: safetensors, ckpt, gguf, sft, pt, pth, bin, onnx). A web
address, a route and a fraction are left alone.

### 98.6 Tests

`tests/test_plus_reply_gallery_page.py` (the room: a tap on the card opens the reply's actions
and its details and the next closes both, kept through a redraw and a run tapped; the reply's
words do the same; a card's words are its message's; another message tapped puts the details
away; a tile and the slider are theirs alone; a double tap is one tap; a proposed card's
details stay as its message opens and closes), `tests/test_plus_cards_page.py` (the panel: a
card's words open the reply's actions and its card's details, a card's button opens nothing,
the reply's words close and open both, a press on another message puts both away; the studio:
an older reply's card once tapped, the newest reply's always),
`tests/test_plus_attach_page.py` (a right click in full screen attaches nothing and shows no
menu, a hold still does), `tests/test_plus_viewer_zones_page.py` (a gesture zooms where it
began wherever the pointer drifts and holds when it ends; a small turn back within it is none;
a press the wheel turns under is no swipe, tap or hold; a tap just after the wheel presses no
zone; a flick glides on, slows and stops), `tests/test_log_privacy.py` (a model's folders
taken off in any line, its file and hash kept; an address, a route and a fraction left alone;
the preload's line names the file alone). Translated: `show_details` taps the card's edge, the
message's tap now.

## 99. How far a waiting frame has got (2026-12-21)

The user, the next round: "I want the media content placeholder to properly contain
progress. A progress bar right on that media would be good. started at 0% up to 100% when
the media is done being generated. 100% technically shouldnt be seen, but maybe makes sense
as we wait for the media to arrive on the page."

### 99.1 The bar and the number

A waiting frame (`waitingFrame`) has, under its words, the percent (`.strip-percent`) and,
along its foot, a bar (`.strip-progress`, a `progressbar` with `aria-valuenow`, named *How far
the image has got* or *How far the video has got*): 4 px tall, 8 px inside the frame's foot,
from 12% to 88% of its width, the track the border's colour and the fill the accent's. The
words and the number are centred in the room over the bar (the frame's `with-bar`, 16 px of
padding at its foot). A frame whose room inside its padding is under 48 px tall or 72 px wide
-- too small for the words on two lines and the number -- shows the number without the words
while it has one (a container query on the frame); one with no number keeps its words.

### 99.2 What it says

Each tile is its own run's, whichever run the card shows (`tileShare`, `paintTile`):

- **0%** while the run is queued, waits for Run, has its prompt written (`writing`, a
  re-roll's reading included -- that progress is the prompt's, not the picture's), or is a
  frame a call being written was given before its job came. Forge running but still queued
  behind another of its jobs (its progress has `textinfo`) is 0% too.
- **The run's share** while it runs: WanGP's `progress.fraction`, else Forge's share
  (`Cards.progress`, every `PROGRESS_EVERY_MS`), shown as whole percent rounded down, so 99%
  until it is made. Every tile of a Forge batch shows the run's one share. The share never goes
  back while the run goes on (`tileShares`, the most seen): Forge's starts again for a Hires
  fix pass and WanGP's for a phase.
- **A moving bar** with no number for a WanGP run that reports only its time, or its status.
- **100%** once the run is made and its picture is on its way: the tile that is `arriving`
  keeps its face, at 100%, until the picture has loaded (`reveal`), then the face goes.

The fill moves to each reading over 1.2 s, so the 1.5 s readings read as one movement; with
reduced motion it jumps and the moving bar stands still. The tiles are painted where the
gallery is placed (`fillStrip`) and with every reading (`paintLive` calls `paintTiles`).

### 99.3 Tests

`tests/test_plus_tile_progress_page.py` (a queued frame says 0%, the number under the words
and the bar inside the frame's foot; a stand-in frame says 0%; a Forge batch's tiles and the
card's meter say the one share; the bar never goes back; 99.6% says 99%; Forge still queueing
says 0%; WanGP with a status alone 0%, with time alone a moving bar, with a fraction its
share and the video's name; a prompt being re-rolled 0%; a made picture loading 100% and the
bar gone once it is there; every run's frame its own run's whichever the card shows).
Translated: `tests/test_plus_versions_page.py` reads the frame's words and its 0%, not its
whole text.

## 100. Tap, then drag, to zoom full screen (2026-12-21)

The user, the next round: "Let's also add the tap and drag to zoom in and out to the full
screen media gallery. So single tap and follow by a drag up or down. the length of drag is the
zoom amount. Down is zoom in, up is zoom out."

### 100.1 The gesture

As a map zooms under one finger: a tap, and then a press within `DOUBLE_TAP_MS` (300 ms) of it
and `DOUBLE_TAP_PX` (32 px) from where it landed (`tapFollowed`, the tap `onTaps` keeps), over a
picture or a video.

- **Nothing yet** while the press is within `TAP_SLOP_PX` (10 px): not a pan, not a swipe
  following the finger (`dragZoom` answers false).
- **Down or up** -- more down or up than across once past it -- the press is the zoom's for the
  rest of the drag: the zoom when it began times e to the pixels gone down since times
  `ZOOM_DRAG_PER_PX` (0.01), so 100 px down is about 2.7 times and 100 px up about a third;
  from its own size up to `ZOOM_MOST` (8) and never under its own size; around the point it was
  pressed at, kept there as far as the edges allow (`zoomAround`, worked out from that point
  each time, as the wheel's gesture is, §98.3). Let go of, it holds; it never glides.
- **Along** instead, it is the drag it would have been: a swipe to another, or zoomed in, a
  drag that moves it (from where it was pressed).

### 100.2 The tap before it, and the release

- The tap's own answer is given up as the second press goes down (`tapFollowed` clears its
  timer): no zone is pressed and no video paused or played by it, whatever the press turns
  out to be. A quick release is still the double tap that leaves; a press held still
  `HOLD_MS` still attaches; a release after the double tap's time with no drag is a tap of its
  own, which acts once the window has gone.
- The zoom's release is no tap (`heldPresses`, as a hold's): a drag brought back to where it
  began inside the double tap's time does not leave.
- While it zooms the tap layer says `data-zooming`, and the pointer is `ns-resize`.

### 100.3 Tests

`tests/test_plus_viewer_zones_page.py`: a tap then a drag down zooms in around the press, by
the drag's length (80 px more is e^0.8 times), up zooms back out to its own size, and let go
it holds with no zone pressed and the view open; zoomed in by the wheel, a tap then a drag up
zooms out around the press and a drag alone still pans; a drag down that follows no tap
zooms nothing; a tap then a drag along is one swipe; a drag after a tap brought back to where
it began does not leave, and a double tap still does; a video zooms the same way and the tap
does not pause it.

## 101. Macro notes, references in use, and BBox with the message (2026-12-22)

The user, of a token bar whose Instructions were most of a 16,384-token context: "Wow! The
instructions for macro work much different than i expected. 7,000 tokens? Here's the thing,
we dont need all that sitting in the cache! Just like how images have notes, i expected
macro to have notes ... having every width and height possible for a macro in the cache is a
waste! The how to prompt doesnt even need to be there"; then "The macro notes should not be
written by the LLM, it just needs to be extracted content from the full macro"; "if i mention
macro(s) or attach an image(s) created by a macro, I'd like its full content handed to the
LLM before it replies"; "if the model is looking at any of the images that I attached, or
I'm telling it to look at images that it created within the thread, that it can grab those
macro without having to look at its notes. The notes are only so that the model can evaluate
macros that are not in use"; and of BBox, "I often tell the model to try more specific
prompts with BBOX, like saying, 'make sure there is a BBOX for the basketball' ... can we
make the model aware before a reply but not at the top of the cache?"

Measured before: each macro with its size and seed ticked was about 150 tokens of the system
prompt, most of it its size table, and the rules around the list about 1,500.

### 101.1 A macro's note

`mc_plus.macro_note(record)` is one line, taken from the macro as it is saved every time the
system prompt is built -- never written by the model, never stored, so every macro has one
from the first message after the update and it cannot go out of date:

```
- @krea.portrait: new image, Krea 2, "soft studio portraits"
- @moss.fix: image edit, MOSS-Image, up to 4 pictures
- @ltx.dance: first frame to video, LTX 2.3, needs a picture, fixed prompt
```

Its name; what it makes (`mc_plus_macros.KIND_WORDS`); its model (`FAMILIES`); its About in
quotes, its spaces folded, when it has one; how many pictures an edit reads
(`picture_limit`, *1 picture* for one); *needs a picture* for a first frame to video; *fixed
prompt*. Never its guide, settings, sizes, seed, LoRAs, literals or checkpoint. The list is
by kind in `KINDS`' order, *- none yet* with no macros (`macros_lines`).

### 101.2 What the system prompt keeps

`plus_note`: how a call is written, with an example; a fixed prompt's call; that a call
carries a setting only where the macro's reference says it may and the user asks; that each
macro's reference comes with the message when it is named or a picture or video it made is
in play, and as a call of it opens when the model chooses it; how pictures are marked and
handed over; `LOOKUP_LINE`; the notes; what to do when nothing fits; `OBJECTS_LINE` (a line
naming `@object`, `@object.info`, `@object.info.attach`, `@image.N.info` and `@video.N.info`,
the whole of `mc_plus_objects.NOTE` going with the message that uses one); and the LoRA
rule (`mc_plus_loras.NOTE`). Nothing in it depends on a macro's guide, ticks or sizes, or on
the thread's BBox: only adding, removing or renaming a macro, or a change of its About, kind,
picture limit or fixed prompt, changes it, and only those read the thread again (§87 of
docs/07, `ops.system_changed`).

### 101.3 A macro's reference

`guide_block` is the guide, then what it lets the model change and what is locked
(`settings_lines`), then, while the model may set them, how a size is written and its sizes
by area, and how a seed is (`setting_rules`, `SIZE_RULE`, `SEED_RULE`: the rules the system
prompt carried until now), the values and LoRAs the message asks about (`data_lines`), with
BBox on and a model that reads a layout `LAYOUT_REMINDER`, and how to call it. Its sizes are
said once: a message that asks about a size has them where `settings_lines` says them. The
refine pass's question keeps the guide alone.

### 101.4 In use: named, or its pictures in play

`mc_plus.in_use(key, history, referred, skip)`: the macros that made a picture or video in
play for the message being answered -- every picture `mc_llm_picture_notes.in_play` gives
(the message's own and those its words name, your last attachments, the message the last
reply answered and what that reply made), and the videos the message carries or names and
the last reply named -- each looked up by the run that made it (`mc_llm_media.made_by`) and
found as a macro of yours or of an object (`macro_record`). First seen first, once, a fixed
prompt's left out (it takes none), and those the message names skipped.

`decide` sends their references with the message, after the named ones'; `found["guided"]`
lists them. They are not `named`: a macro in use is the model's to call or not, never one
`settle` calls for you. `ops._guided` (named and guided) is what `_with_lookups` and
`guided_prefill` count as given, so a call of a macro in use goes on without a pause and a
re-roll's prefill does not put its guide in again. A setting's value still goes only with a
message that asks about it (§55).

### 101.5 The rules for this message alone

`message_rules(key, message, bbox, drawn, history)`, first in what goes with the message:

- **BBox on**: `mc_plus_layout.bbox_note` -- `NOTE` and *The macros that take a layout:
  @a, @b.* (a fixed prompt takes none). From the reply's first word, so "a box for the
  basketball" is read with the rules.
- **BBox off**, in a thread one of whose replies wrote a call as a layout (`wrote_layouts`,
  `LAYOUT_CALL`): `OFF_NOTE`, *write every call's prompt in plain words, never a layout,
  even where an earlier reply wrote one*. A thread that never wrote one is told nothing.
- Either only while a macro takes a layout.
- **A wildcard** drawn by the message, or `@wildcard`/`@object.wildcard` in it:
  `WILDCARD_RULE`.
- **An object** the message names (`mc_plus_objects.names_in`): `mc_plus_objects.NOTE`.

A reply carried on (Continue) has them with the message it answers. A guide of a named macro
with BBox on ends with `LAYOUT_REMINDER` too, as a chosen one's always did. BBox turned on or
off changes no system prompt and reads nothing again (`mc_plus_api.thread_set` calls
`system_changed` for the Conversation+ switch alone; `BBOX_ON` and `BBOX_OFF` are gone).

What goes with the message is never kept with it: the next message's prompt has the message
as typed, and llama-server reads again from it, as with the notes in play (§82).

### 101.6 The editor

Under **About**, **Its note**: the line the model reads, read-only, drawn again as the name,
About, kind or prompt mode change (`noteOf` in `javascript/forge_assistant_plus.js`, from
`note_words` in the macro's and the snapshot's answer: the model's name, the kinds' words and
an edit's picture limit), with *No About yet: the model tells this macro from the others by
its name alone* while About is empty. `mc_plus_macros.public` gives `note` too.

### 101.7 Tests

`tests/test_plus_macro_notes.py`: a note is the macro's name, kind, model, About and limits,
never its guide or LoRAs; the editor is given it and what it is built from, and draws it in a
line of no box; a picture the message carries, or one the last reply made, brings its
macro's reference, once with the macro named, both when another is named, the named one
alone `named`; none for a fixed prompt, a macro gone or a picture of yours; a setting's
value only when asked; a reply that calls a macro in use is not paused for its guide; BBox's
rules with the message, its macros listed, a named guide's reminder, nothing with BBox off
and no layout macro, a Continue's, the system prompt the same on or off; ten macros a line
each. The older tests now hold the same: `test_plus.py`'s note and settings,
`test_plus_wildcards.py`'s rules with the message, `test_plus_system_rewarm.py`'s BBox and
ticks reading nothing again, `test_plus_sizes.py` and `test_plus_seeds.py`'s rules in the
reference, `test_plus_objects*.py`'s line and note.

## 102. A Reroll run of a call started early waits its turn (2026-12-22)

The user, with the thread's Reroll at 3: "something broke in re roll logic, now re roll does
not produce images, just waiting". From their log: a reply of one call, started as it was
written (§90.3), ran once, and its two re-rolled runs never ran; llama-server was asked
nothing after the reply. Earlier that evening a reply of three calls at Reroll 5 re-rolled
two calls a pass, and a restart later cut short four runs: the first call's.

Each run after the first is a copy of its call made when the reply is saved
(`mc_plus_jobs._count_run`, from `create` with `count_runs`). It kept its call's state. A
call started early is usually being drawn by then, or done, so its runs were born
*running* or *done*: the lanes take a queued job alone (`_next`), and the roller writes a
queued run's prompt alone (`_pending`), so they stood on the card, waiting, until a restart
cut them short. Since this round a run is queued whatever its call is doing, waits for Run
where its call does (Ask first), and only a call that could not run (failed, not started,
cancelled, dismissed) makes runs that cannot either. Its prompt is then written by the
roller, pass by pass, as §79 says.

`tests/test_plus_reroll_passes.py`'s `TestACallStartedAsItsReplyWasWritten`: a call taken by
the lane while its reply is written leaves its runs queued for the roller; one done before
the reply ends leaves the next run for the lane; each state of a call gives its runs the
state they should have.

## 103. `@lora.compare`, and the Lora Viewer in a conversation (2026-12-22)

> "I want you to create a new tool for like LoRa compare. When I use this macro, it should
> make the LLM reply with a brand new subcomponent. So just like how gallery has a black
> subcomponent within the reply ... I need to attach two different macros that have the exact
> same base model. Maybe I do it by having 2 different images, or I call the macro out
> exactly. And that's either, for example, Moss image, ref, or edit. They all share the same
> base model ... I should see a component that comes back in the sub component of the reply
> that lets me choose which to keep and apply to my current run. So I might want to keep all
> the LoRa of the first macro and 2 of the LoRa from a image that contains a macro ... it
> would be a shortcut path for me to basically update the current run or apply a macro run
> that has updated LoRa. I was also thinking about a way in which we need to bring over the
> Laura viewer from the text to image page. so I can directly edit or add LoRa while still
> in the conversation+ mode. Please think this all through and submit to me mock UI."

A mock came first (artifact *LoRA compare*), then "Yes, build it like the mock, PR and
merge", with three choices put to the user and kept as they were:

| Question | Decision |
|---|---|
| How long do the chosen LoRAs last? | Until the macro's own are put back, or saved. Naming the macro again does not end them, as it ends `@forge.lora`'s: they were chosen on purpose, one by one |
| Which macro gets them? | The first one named, with a switch to the other |
| WanGP's macros? | Not in this version: a WanGP LoRA can have a strength a step or a phase (§23), which one chip a side cannot show |

### 103.1 What is compared

`mc_plus_compare.py`. `plan` reads a message at Send, with the thread's history: what it
names in the order it names them (`_named`: a macro, `@image.N`, an `@object.info` file, an
attachment's settings, `@image.N.info`), then what is attached to it, uploads first, then
holds; an edited message's own pictures only where its new words name fewer than two. The
same thing named twice is one. A side is one of three:

- **a macro** (`_macro_side`): what it runs with here now (`mc_plus_loras.running`);
- **a picture a Forge macro made** (`_made_side`): that run's `ran_loras`, and that macro;
- **a picture's own settings** (`_settings_side`): a temporary macro of them, as
  `@object.info` makes one, whether its two names differ or not.

Two families are refused, as are one side, three, a WanGP macro, a video, a picture with no
settings, a picture held in another thread, and `@forge.lora` beside it. The plan --
`{id, family, a, b, rows}` -- is kept on the message (`Message.compare`), so it shows what
was so when it was asked, whatever the macros become. `rows_of` puts the LoRAs of both in
one list, those in both first, one LoRA by any of its names being one row.

### 103.2 The reply

`mc_plus.decide` gives the reply `block`: each side with its LoRAs, their strengths and
their cards' trigger words, and that the panel below the reply is where the choosing
happens. It is for that request alone. A compare never runs anything: no call is read from
its reply (`words_alone` takes one out), none is started early (§90.3), no chosen guide is
put on its wire (§90.2), the check after a reply that called nothing is not asked, and the
Count does not repeat it. In every later prompt the word reads *[LoRA compare]*, and the
macros it names are not named again for `@forge.lora`'s layer. The pictures it names are
shown to a model that sees pictures, as in any message, and left out for one that does not,
which would otherwise be refused.

### 103.3 The LoRAs chosen for a macro in a thread

`mc_plus.choose_loras` keeps them in the thread's state (`lora_sets`, by the macro's id) and
spends what `@forge.lora` had added until then, so one sent later goes on top and one from
before does not come back. `mc_plus_loras.chosen_for` and `running`
are the one place that says what a macro runs with; a run, the guide's values, `.update`,
`.new` and the compare ask it. A chosen set **replaces** the macro's LoRAs, an empty one
included, where the layer adds to them. `.update` and `.new` save the chosen set when it is
newer than the last run. A job keeps it as `thread_set`, and its card says *LoRAs chosen in
this conversation: …*, or *none* after it. A branch carries the
set with the rest of the thread's state; a deleted thread forgets it.

### 103.4 Apply & run

`run` makes the picture again with the prompt and **the seed as they were**, so that what
differs is the LoRAs; **Again** on the card draws a new seed, as it always has. On a compare
the run goes under the compare's own reply (`mc_plus_jobs.add_run`), a second one on the
same card; from a card's **LoRAs** it goes on that card (`again(keep_seed=)`). What is run
is the first of: the compared picture this macro made, its newest run in the thread, the
other compared picture's prompt, the prompt a picture's settings hold, the one the macro was
made with. A layout prompt goes to a macro that takes none in words. With none of them, or
no reference picture for a MOSS Ref macro, the LoRAs are applied and the sentence says that
nothing was run.

### 103.5 The routes

| Route | What |
|---|---|
| `POST …/plus/loras/compare` | what can be compared, for the @ list: macros and pictures of the model of what the message holds already |
| `POST …/plus/loras/macro` | a macro's LoRAs here, for the viewer, and the LoRAs its model can load |
| `POST …/plus/loras/use` | `apply`, `own`, `save` or `new`, with `run` |

Every LoRA is checked as `@forge.lora` checks one: Forge has it, this model can load it (one
the macro or the compare has already is taken at their word), -10 to 10.

### 103.6 The page

`javascript/forge_assistant_compare.js` draws the compare inside the cards' shadow root
(`Cards.compares`), so the room, the panel and the studio have it at once, before the
reply's own card. It is made once and moved with its bubble, so a choice, a slider and a
typed name outlive a redraw. Its bubble takes the view's whole width (`data-compare`), and
from 640 px of its own the rows have a column a side. A press inside it is never a tap on
the message.

The viewer is Txt2Img's own (docs/26 §11): `mcLoraViewer.openFor`. The bar's **LoRAs** says
how many the macro in use runs with; the card's is on every finished Forge card.

The @ list has a `@lora.compare` row, and once the word is in the box it goes on to what can
be compared with what is named already, its picture beside each.

### 103.7 Tests

`tests/test_plus_compare.py` (what it reads, each side, the refusals, the reply, applying,
saving, the run, the viewer, the list, what a message, an edit and a branch keep, the log)
and `tests/test_plus_compare_page.py` (Chromium: the panel, its choices, what it posts, the
fold, the viewer, the card's and the bar's buttons, the list, a phone, the Forge
Assistant's panel). Not run on the user's machine, against a real Forge or with a real chat
model.

## 104. Threads…: two pictures a thread, and the list at once (2026-12-23)

> "in the conversation+ threads list, I would like each thread on the list to contain at
> least 2 sample images in that row. Well, 2 sample images if they exist. That way I should
> be able to preview what's in that thread directly from that view ... as soon as I open the
> thread list, it needs to immediately have all its content populated, or at least as fast
> as possible ... maybe the last 2 messages, first image on each of the replies. Don't do any
> of my attached images, just the replies"

### 104.1 Which two

`mc_plus_jobs.samples`: the first of what each of the two newest replies that made anything
made, in the version each reply shows. Where only one reply made any, its next one is the
second. A video counts, by its first frame (the small copy its card keeps), marked ▶. A
picture whose file is gone is passed over. `GET {PREFIX}/threads` answers them as each
thread's `pictures`, `[{kind, number, url}]`, `url` the small copy (`?small=1`).

Nothing is saved for it: the conversation's file says which jobs each reply has, and the
jobs, which are in memory, say what they made. A saved pair would have to be put right at
every Again, Retry, delete, branch and version; this cannot be behind.

**An old thread's** (2026-12-24: "my very old threads don't have an image, can we initialize
it?"). The newest 2,000 jobs keep a record (`MAX_KEPT`); past that a job's pictures are still on
disk, under its id, and its reply still names it. `samples` read the records alone, so an old
thread had none. A job with no record is now looked for by name (`_left_of`, `_left`): its
pictures, or the first frame kept of its video, and `small` serves either. Where the replies
shown have nothing left at all, the thread's own numbers say what else was made in it
(`mc_plus.made_in`). The records themselves are made again since §111. A video that never had a first frame kept has none to show.

### 104.2 At once

- **The server.** The list parsed every conversation of the character whole, twice, at each
  reading. `FileMemo` (`prompt_master/chat/history.py`) keeps what was read of a file until
  its time, size or number on disk changes; one written in the last three seconds is read
  again rather than kept, since two writes can share a time on a coarse clock. It serves
  `ChatStore.listing` and `mc_plus_api._about`. 120 threads of 180 KB: 155 ms a reading
  before, 10 ms after, in the build container. The first reading after a start is a full one
  (about 300 ms there), and the room makes it when it is opened, before the list is.
- **The list.** `openThreads` draws the room's last reading (`plusListed`) in the press that
  opens it, and reads the list afresh behind it. A reading that brings nothing new draws
  nothing, so a press on its way is not lost; and a change sent before that reading lands
  voids it, or an older answer would draw the star back.
- **The pictures.** Kept by the page for as long as it is open (`threadStills`), apart from the
  store's 48, which a list of threads would push the conversation's own out of
  (`Store.fetchPicture`). The first 24 threads' are asked for once the room has read its
  bank, three at a time; the rest as they come near. A row drawn again moves its pictures
  rather than making them again.

### 104.3 The row

Two 64-pixel squares between the title and Rename; on a phone they stand in the row's second
line, beside Rename and Delete. A tap on them opens the thread, as its title does. They are
hidden from a screen reader, the title beside them saying and doing the same, and left out
while the title is being changed. One that cannot be shown leaves no gap.

### 104.4 Tests

`tests/test_plus_banks.py` (which two, the file memo) and `tests/test_plus_threads_page.py`
(Chromium: at once, nothing drawn or asked for twice, the star's race, a picture that
fails, the tap, what is asked for ahead). Not run on the user's machine or against a real
Forge.

## 105. A reply's gallery in square cells (2026-12-23)

> "The gallery in the reply started showing images in the aspect ratio they are, but, i
> actually want the images to be fit in a cell that is square! The media should all live in
> square cells and fit into them. So, an image that is 21:9 should be a very wide image in a
> square cell, leaving bars on the top and bottom."

- Every tile of a reply's gallery is a square as tall as **Picture height** says, never wider
  than the row (`.strip-item`, `min(var(--strip-tile), 100%)`). Its picture or video is whole
  inside it, never cropped (`object-fit: contain`), and what it leaves is the cell's own quiet
  ground: bars over and under a wide one, at the sides of a tall one.
- A lone picture, a frame waiting, one a run was stopped in and one that could not be loaded
  are the same square, so nothing in the row moves as a picture comes.
- The tile's shape is gone with it (§97.3): `tileRatio`, `shapeTile`, `plannedSize`, `--ratio`,
  and the size in a waiting tile's `data-state`.
- The composer's strip, the Gallery and Threads… crop a picture to fill a square, as they did.

Tests: `tests/test_plus_reply_gallery_page.py` (21:9, 9:21 and square, each whole in its
square; a waiting frame the same square whatever size its run says). Translated: the tests
that held each tile at its picture's shape (`test_plus_settings_page.py`,
`test_plus_attach_page.py`, `test_plus_breakers_page.py`), and `test_plus_row_first_page.py`'s
three across, at 160 pixels now that a cell is narrower.

## 106. Reference to video: MiniMax H3's Ref2VA (2026-12-23)

> "I want to support minimax h3 input image as reference (not first or last image) ... it
> should support only one image input, and it should be the reference image. ... i should be
> able to attach a first and / or last image, but i would need to tell the LLM explicitly. So
> if i just pass one image and don't declare ... the model should know to choose the most
> relevant single image as a reference. BUT ... "create a new video with the reference image
> 1, and make image 2 the last image"."

### 106.1 The kind

`ref_video` (`mc_plus_macros.REF_VIDEO`), of WanGP's Ref2VA alone: a snapshot's `target` is
Mini Paint NEO's word for the model, `ref2va` (`reads_reference`). `family` cannot tell: FL2VA
has the same one, and its pictures are frames. A Ref2VA snapshot starts on it; a macro of
Ref2VA made before stays a first frame to video and can be changed in its editor. `retake`
refuses a snapshot of FL2VA. `@object.info` of a video Ref2VA made is one too.

### 106.2 Which picture is which

- **Told.** `reference_rules` goes with the macro's guide, whatever the guide says: one
  reference; no word about a picture means the reference; `first` and `last` only when you
  say so, with your own example; and how H3 numbers them in the prompt (frames first). The
  system prompt says a line of it, only while there is such a macro, so nobody else's
  changes.
- **Held.** `frames_asked` looks for a word of a frame, a start or an end in your last four
  messages (four, so "the same, but slower" keeps what you asked before). With none, `settle`
  writes the call's opening again with the picture as its reference (`_roles_kept`); its
  prompt is untouched. With one, the model's reading stands.
- **Given.** `_your_reference`: the reference is one of the message's pictures; a picture that
  is neither named nor a frame is it when the call names none.
- **The check** (§14) may answer `first` and `last` too, and a **fixed prompt** goes through
  the model when which is which has to be read.

### 106.3 What WanGP is handed

Mini Paint NEO needed no change: its `submit` has taken `references` since it was written,
and `narrow` leaves them for MiniMax. The flags did. Mini Paint's bridge turns on what a
job's pictures need and leaves what is on already, which here was wrong three ways, each
found by running its own `apply_media_to_settings` on WanGP's Ref2VA definition:

- a last frame with no first came out `ES`, and WanGP refuses an `S` with no start image
  ("You must provide a Start Image") -- the example above;
- a reference came out `KI`, whose `K` takes the video's size from the picture over the
  run's (put back for a reference alone on 2026-12-26, §118);
- an `F` in the snapshot stayed, which puts the picture in the video as a frame.

So `with_picture_places` writes `image_prompt_type` and `video_prompt_type` for exactly the
run's pictures before the snapshot is handed over, and the bridge finds nothing to change.
WanGP's Ref2VA takes both frames beside a reference (`image_prompt_types_allowed` `TSEVL`,
`end_frames_always_enabled`).

`_safe_prompt` keeps H3's labels (`<Subject 1>`, `<Picture 1>`, `<d>`) in a call written
again, where every `<` had become `‹`.

### 106.4 No reference, or no picture at all

> "the LLM should be able to change the values in these images for the macro at run time. ... I
> can choose text only input image, and toggle the reference separately. ... the reference macro
> for the LLM should still want a reference image by default, but i should also be able to tell
> the model there is no image, or prompt only so it knows to not input an image."

A call's `picture="none"` (`mc_plus.NO_PICTURE`) is WanGP's *Generate without Reference Images*
(`video_prompt_type` without `K`, `F` or `I`); `first` and `last` are its other control, and with
neither it is *Text Only* (`image_prompt_type` empty, a continued video's `V` or `L` out too).
Both are WanGP's own choices for Ref2VA (its `image_ref_choices` and `TSEVL`).

The reply's `none` stands: your message's pictures (`_your_reference`), those offered
(`_from_offered`), an older one of yours and the frame rule (`_roles_kept`) leave it alone, and
Again and a run added keep it. Words are read (`no_picture_asked`) only where no reply chose: a
macro the reply did not call runs with none when the message carries no picture, and a fixed
prompt goes through the model. With no word of it the macro wants its reference as before, and
the refusal says how to go without one. The check (§14) may answer `none` too.

### 106.5 Tests

`tests/test_plus_reference_video.py`, with the conversation's own path in
`tests/test_plus_conversation.py` and the editor in `tests/test_plus_page.py`. 38 mutations,
each failing a test, one once a test was tightened for it. Not run against a real WanGP, with
a real chat model choosing among pictures, or on the user's machine.

## 107. A video in a reply is its first frame until it is played (2026-12-24)

> "When there are video media in replies, I would rather them actually use a cached thumbnail
> instead of trying to load the whole video into the reply thread conversation. Can we make it
> so that there's thumbnails for all those videos so that it's very fast and performant?"

What it did: `Cards.output` made a `<video>` for each and handed it the whole file at once. The
page's requests carry the capability in a header, so a file is fetched whole as a blob; the
`preload="metadata"` on it saved nothing. Every video of a thread was fetched as the thread was
drawn, near the view or not, where pictures have been small copies asked for near it since §27.

- **The tile** is the video's first frame, the small copy `?small=1` already gave the @video list
  and the Gallery (at most 384 pixels, `mc_plus_jobs._first_frame`), asked for once the tile is
  near the view, and marked ▶. No `<video>` is made until it is played.
- **The file** is fetched by a tap, which plays it in its tile with its own controls; by full
  screen; or by a save. Once here it is kept as pictures are.
- **A tap** selects its run, as it did, and plays or pauses. It had only selected, the video's
  own controls playing it, and a first frame has none. Enter and Space do the same.
- **Kept as it is made.** `_run_wangp` keeps the first frame before the job is said to be done.
  An older video's is made the first time it is asked for, then kept, and it goes with its thread.
- **One that cannot be read** is no thumbnail: `small` had answered with the whole video. Its
  tile is ▶ alone, which still plays; a video that is gone says *Video unavailable* once tapped.
- One player for both (`playsInPlace`): the Gallery's tile had it already.

Tests: `tests/test_plus_versions_page.py` (what is asked for and when, a second tap while it
comes, full screen, a save, the keyboard, one with no first frame, one gone),
`tests/test_plus_jobs.py` (kept as it is made, read once, never the video in its place). Not
run against a real WanGP or on the user's machine.

## 108. A message's guides counted by the window, and a full context said as one (2026-12-24)

The user, with a card that said *The reply reached its length limit before this call was
finished ... Raise Reply length*: "what happened here?" Their logs: a 16,384-token context (the
full-speed length on the 3090, chosen that evening), prompts of 16,309 and 16,102 tokens, so 75
and 282 tokens left to write in. Raising Reply length changed nothing, and the check after two
of the replies was refused by llama-server as longer than the context.

- **What was not counted.** `ops._capture` worked the window out, then put the guides after the
  message (`mc_plus.with_guides`): about 2,700 tokens. After a reply, `_look_ahead` counted
  neither them nor the notes in play, so it left the window where it was.
- **The window's `carried`** (`mc_llm_window.plan`, `lookahead`; texts, through
  `ops._windowed`): the guides at Send, read before the window now; `_next_carries` after a
  reply -- the notes in play, and the longer of the guides the last message had and those of the
  pinned macro and the macros in use (`mc_plus.next_guides`, which logs nothing); and for the
  refine pass and a re-roll their question, or the reply's words with their guides
  (`_reply_guides`). The step is a quarter of what is left beside it: of the whole room, a small
  context would drop everything but the last exchange.
- **Which limit it was.** llama-server says `length` for both. What a run may write is the
  smaller of its `max_tokens` and what its prompt left of the context, so the context ended it
  when prompt and `max_tokens` together pass it (`mc_llm_sessions._filled`, the event's
  `filled`, `Operation.filled`). `FILLED_CALL`, `FILLED_PROMPT` and `FILLED_REPLY` say it, the
  last for a reply that called nothing, which the check is no longer asked about: its question
  would not fit. The log says the prompt's length and what it left.

Not counted still: the guide of a macro the model chooses in the middle of a reply (§90), which
nothing knows before it is chosen, and what `@deepvision`'s rounds add.

Tests: `tests/test_plus_context_room.py`. Not run with a real llama-server or on the user's
machine.

## 109. A WanGP LoRA's strengths by phase and step, and a macro saved over another (2026-12-24)

> "I should be able to save macro and overwrite an existing macro of the same name.
> Additionally, I want to be able to edit the schedule the same way I do in our lora plugin in
> wan2gp, directly editing strength, phase, schedule for LTX and minimax lora."

**The strengths** (`javascript/forge_assistant_strengths.js`, `NS.loraStrengths`). The form's
one text box (§23) is still what is saved, and `read()` reads it as it did. The editor under
each row draws what the box holds and writes in it only on a change made there, so opening one
is no change. Written here from what the plugin does (Wan2GP_lora's README, *Step schedules*):
one strength or per step for each phase, the bars, Tap and Drag, Others follow, Copy and Paste,
Fill from phase 1.

- **What they are spread over** is the server's to say (`mc_plus_macros.lora_run`, on a macro
  and on a snapshot's answer): LTX 2.3 and 2.5 Distilled run 8 steps and 3 whatever the counter
  says; MiniMax H3 its `num_inference_steps` and `num_inference_steps2`, and takes two `;` parts
  in either mode. A setting `.update` saved is read over the snapshot's.
- **A list is spread as WanGP spreads it** (`slist[i * len // n]`), so one of another length is
  shown as it plays, and written one value a step once it is changed. With no `;` it plays in
  both phases: changing one writes the other as it was.
- **Left to the box**: `:` branches, more phases than the run has (WanGP refuses those), and
  more than 120 steps.
- **Not taken over**: the plugin's groups and bakes, its on/off switch, picture and sound
  strengths, and full screen, the form being a sheet already.
- A schedule may be 1,000 characters, Mini Paint's own limit (400 until now: a value a step of a
  long H3 run passed it).

**Saving over a macro.** The server refuses a taken name with the code `taken` (`Taken`), and
does it when asked again with `replace`; nothing is overwritten unasked. `_put` keeps the old
one's id while model and tab are the same -- an overwrite is then an edit, to its cards, its
fixed seeds and the LoRAs chosen for it -- and gives it a new one otherwise, so that Again on an
old card is refused rather than run on another model. The form asks in its sheet; a message
(`.new`) and the compare have nowhere to ask, so the same thing sent again replaces.

Tests: `tests/test_plus_replace.py`, `tests/test_plus_strengths_page.py` (Chromium). Not run
against a real WanGP or on the user's machine.

## 110. The card's choice in ⚙ Settings (2026-12-24)

"build side by side as an option in the conversation+ settings. so when on 3090, we can set to
switch or side by side". **The LLM and pictures on one card**, *Switch* or *Side by side*, one
choice for every conversation and LLM Studio's Setup's too (`cardSettings`, `…/plus/card`,
`mc_card_queue`). With the language model on another card the part says where it runs and that the
choice changes nothing. docs/07 §96 is the record.

Tests: `tests/test_side_by_side_page.py` (Chromium).

## 111. Older jobs keep their records, and lost ones are made again (2026-12-24)

"my very old threads don't have an image, can we initialize it?" (§104.1), then "fix the old
picture cards first". Past `MAX_KEPT` (2,000) `_save_locked` dropped the oldest finished jobs for
good. Their pictures stayed in `plus-outputs`, but the reply's card, the Gallery's and the strip's
tile, `@image.N`'s prompt and seed, Again and `@NAME.update` all read the record.

**Kept from now on.** `plus-jobs.json` is written whole at every change, so it stays at the newest
2,000. The store's writer moves an older one to `plus-jobs-old/<job id>.json` (`_put_by`,
`mc_plus_old_jobs.keep`), out of memory only once that file is there; a job still to run, or whose
result is not in its reply yet, never moves. `_known` reads one back by its id, and everything
that asks for a job by id goes through it. Where the *newest* job of a thread is wanted, the old
ones are read only when none of the thread's is in memory (`_older`), since any in memory is
newer. Deleting a thread deletes their files too, but for what another thread shows.

**Made again** (`mc_plus_old_jobs.rebuild`, from `for_thread`, which the page asks for as it finds
a card without its job, and which the Gallery reads):

- **which call it was**: a kept job's own word, else the result line that names its pictures, else
  its place among the reply's first ids, else the prompt its picture was made from;
- **its prompt**: the call's words when the picture was made from them, or a layout; else the
  picture's own (`msr_prompt_positive`, else the infotext's prompt without its LoRA tags) -- a
  re-roll's is not the one in the reply;
- **its seed, size and pictures**: the infotext's, the files and the thread's numbers;
- **a run that made nothing**: the result line's state and words;
- **whose it is**: the oldest thread that numbered it, not the branch that copied the numbers.

LoRAs added in the conversation, the literals, notes and a WanGP job's id were in the record
alone: left out, and the card says so. A video can so be shown by its first frame and not played.
A job with no picture, no first frame and no line stays *No longer kept*, looked for once a start.

`start` does every thread's once, 20 seconds in, on a thread of its own; each is kept as it is
made, so the next start finds nothing to do. A thread opened before that does its own. Not in the
snapshot, which is answered on the server's event loop: the page asks for a missing card's job
through `…/plus/jobs`, which is not.

Tests: `tests/test_plus_old_jobs.py`. Not run against the user's own threads.

## 112. A reply's gallery dragged with the mouse (2026-12-24)

"I should be able to drag by using my left mouse click to press down and drag left and right.
Holding in one place should still have its current action of attaching to my reply, but dragging
will move the gallery left and right."

`wireStrip`: a mouse's left press on the row, moved more than `TAP_SLOP_PX` along, scrolls it by as
much. From then it is no tap and no hold (`holding.stop`), and the click its release makes is
swallowed, so no tile is selected and the message's actions stay as they were. A press held still
for `HOLD_MS` attaches as before, and moves nothing after. Up and down alone starts nothing. The
moves are heard on the window, and the place is worked out from where the press began: a reply
drawn again under the press moves the row in the page, which ends a pointer capture and loses its
scroll. Left alone: the buttons over a picture, a playing video's own controls, a row with nothing
to scroll (the browser may still drag its picture out), and a finger or a pen, which scroll the
row themselves.

Tests: `tests/test_plus_drag_row_page.py` (Chromium).

## 113. A reply written inside JSON, and your message as a prompt (2026-12-24)

"I just installed and tried to run bbox / thinking. It went very wrong! i only got one image back
and it seemed to be an image made of images." From the logs, on Qwen4 at 16,384 tokens:

1. `@deepvision` asked which looks to take, answered in JSON on the reply's own wire (docs/30 §16),
   and the model went on in JSON for the reply: its nine calls, a layout each, had their quotes
   escaped. `calls` read each as a call of a macro named `\`, so nine cards said *There is no macro
   called @\*.
2. Those nine layouts took 7,419 tokens, all the prompt's 8,965 had left, so the ninth was cut off.
3. The macro the message named counted as not called and was added with the message as its draft
   (§13). Its refine pass read the thread with that reply in it, 22,626 tokens, and llama-server
   refused it. A refused pass ran its draft: *give me ten images* became one picture of ten.

- **Read out of the JSON** (`mc_plus.unwrapped`, before `settle` in `_plus_calls`). Only a reply
  with a call whose quotes are escaped is touched. Its strings of more than a word, and those with
  calls, are the reply; a string cut off keeps what it has. Where that loses a call, or there is no
  JSON around it, the escapes alone come off.
- **Asked for plainly** (`mc_llm_deep_vision.AS_A_REPLY`), after the questions. The wire is not
  changed otherwise: that would have the pictures read again.
- **Your message is no prompt** (`yours` on a job, `NOT_YOUR_WORDS`): a refine pass that fails fails
  the card. A draft the model wrote still runs as written.
- **Too long for the context** (`llama_client.PromptRefused`, from llama-server's own answer; any
  other refusal is in its words, where the page showed httpx's). Such a question is not asked again
  the same way (`_ask_check`'s `"full"`), and the refine pass is asked once more of the thread before
  its reply (`plus_request`'s `before`). `_frames_if_refused` reads those words too: until now it
  was handed httpx's, which never say *video*.

**Left alone:** the context is yours to raise; the page shows the JSON while it is being written,
since only its end says it was one; and such a reply saved before this stays as it is (Retry).

`tests/test_plus_json_reply.py`. **Not run:** a real llama-server, or Qwen4.

## 114. Why a run made nothing, in its own frame (2026-12-24)

"the last image didnt even render!", with the frame: *Nothing made*. Its card said why -- the
context was full before the call was finished -- and the card was not open. `tilesOf` puts the job's
`error` in an ended tile's state, `fillTile` writes it under *Nothing made* (`.strip-why`) and in the
tile's title; a frame under 160 px has it in the title alone.
`tests/test_plus_row_first_page.py`.

## 115. The @ lists in an edit (2026-12-25)

> "Let's add the ability for me to call tools inside of the edit of a previous message. So if I
> type @f then that should start the drop down menu for @forge.lora"

Edit's dialog is modal: it is in the browser's top layer and everything outside it is inert, the
room's @ list and `mc_media.js`'s list on the body among it. And the server read an edit's macros,
wildcards, LoRAs and compare, but `@image.N`, `@video.N` and `@object` in it were words.

- **One list, two boxes.** The room's list is drawn for a *box* (`{input, list, at, rows, index,
  title, editing}`): the composer's (`atRoom`) or the editor's (`editTools`). Every method of it takes
  the box. The editor's list is in a shadow root inside the dialog, `position: fixed` over its text
  box (`box.place`, in the visual viewport); `mc_media.js`'s `attach` takes a `holder` with `fixed`, and
  `library: false` leaves out what would open a sheet under the dialog. `detach` lets the box be given a
  list again: the message editor is one box for every edit.
- **`mc_message_editor.js`** gains `tools(box, dialog)`, answering `{close}`, and `hint`. It knows
  nothing of what they are. The list's keys are taken on the dialog's capture phase, before its Enter
  and Escape.
- **What an edit is not offered:** `.update` and `.new`, which save and send nothing, and
  **Wildcards…**.
- **What the lists are asked with:** `editing`, the message's place, so `/plus/loras` and
  `/plus/attached` read the thread up to it (`mc_plus_api._up_to`), as Send does.
- **The server** (`mc_llm_conversation_ops._edit_planned`, `_Edit`): both ways of sending an edit read
  the new words through the functions Send uses, everything refused before anything is written, and one
  `fill` gives the message what they bring in the write that saves it. Its own pictures stay
  (`_own_pictures`), but one named by the old words and not the new goes, and an object's comes again
  with its name or not at all. What was added is numbered in the thread the message ended in.

The Forge Assistant's panel and LLM Studio edit words in place and send nothing: unchanged.

Checks: `tests/test_plus_edit_tools.py`, `tests/test_plus_edit_tools_page.py`.

## 116. Your message sent again, kept both ways; Branches (2026-12-25)

> "When I choose to send again by editing my message, I don't want the conversation that took place
> after to disapear, instead, treat it the same as if I told the LLM to "retry". So I should see that
> ability to switch between the different versions of the message I sent, with the same control to
> switch between them that the replies have, but instead for the message I sent."
>
> "Also need a way to navigate all of these internal to thread branches. I can think of there being a
> special tree / branch layout I can trigger to see all the branches and I can tap at once each node to
> see what message that branch spawned from"

**Send here is gone** (§30): it deleted every message after yours, which is what the user saw. Edit has
one way to finish, **Send again**, a branch as Branch and send was. A page loaded before the update may
still send `in_place`; the server takes it and makes a branch. `Delete from here` deletes on purpose.

**One tree** (`mc_plus_tree`). The storage is as it was -- a branch is a thread, `branch_of` says where
it came from (§74) -- but where the family parts is read from its messages now, not worked out from how
much each copied (`mc_plus.forks`, `_shared`, removed):

- `_line` reads a thread as its messages' versions, each known by a hash of its words and pictures; a
  thread's file is parsed again only once it has changed (`FileMemo`). `_grown` puts the family's
  threads into one tree, the oldest first. A reply's versions that nothing goes on from are nodes too.
- **What is not a difference.** A result line is written into a reply after a branch copied it, and is
  left out of the hash. A call can be written again too (the refine pass): in the part a branch copied,
  two replies that differ in their calls alone are the same message. Past it they are two, as a Retry
  that says the same words with another prompt is.
- `ways`, in the snapshot's `plus` as `ways` and `branches`: at each message with more than one, all of
  them, **in one order from every branch**, which `versions`/`others` was not (the branch on screen was
  always the first). A way is `{here}`, or where to go: `thread`, with `version` when that thread has it
  and shows another; `own` is its place among this message's own versions.
- `tree`, `GET …/plus/tree`: the Branches view's rows.

**The room.** `waysOf` reads `ways`; `turnThere` turns to a version of the branch gone to. A branch made
or deleted elsewhere in the family is no new revision of the thread on screen, and the studio draws a
bubble again only for one, so `paintWays` paints ‹ n/m › whenever `ways` changes: the first run on the
real service showed 2/2 where there were three. Beside yours the control is a row one line tall; in a
column it covered the foot of the reply above.

**Nothing leaves the screen on the way.** A branch the page had not read was drawn as nothing until its
snapshot came: 0.6 s with 0.3 s added each way. `Store.moveTo` reads such a thread before it is
selected, or draws a stand-in at once: an edit's is the messages before it and the new words
(`editedAhead`).

**Branches** (`openBranches`, the pop-over `plus-branches`). A row is a stretch of messages with no
parting in it. The lines and dots are drawn by CSS from each row's depth, a column 24 px wide or a third
of the row shared out where the tree is deep. A tap opens a row: `from`, the message it goes on from,
whose row is outlined. **Delete this branch** is there for a row one thread alone shows (`only`), and the
room goes to the one that read as it did furthest down (`instead`).

**A family is one thread wherever threads are listed.** A Conversation+ branch keeps its thread's title
(LLM Studio's own is still named *(branch)*). Threads… is a row a family, and its Rename, star and Delete
go through its members one at a time, its own last. The Gallery is a group a family, each item with its
own `thread`. A thread deleted from the middle hands its branches to the one it came from
(`mc_plus._closed_up`). And since every edit now goes to a branch, `last_run` and `newest_made` read the
runs of the replies it copied: `@NAME.update`, `seed="same"` and "what seed was that?" would otherwise
have found none.

Checks: `tests/test_plus_tree.py`, `tests/test_plus_branches_page.py`, and tests added to
`tests/test_plus_family_page.py`, `tests/test_plus_threads_page.py` and
`tests/test_assistant_sticks_js.py`. The whole of it was run on the real service behind the real room
with a stand-in model, every frame recorded, with and without lag.

## 117. The top bar cut down, an edit's pictures, thumbs alone, and the white block (2026-12-26)

"the settings for conversation+ is a mess ... its even worse on narrow windows": on a phone the bar was
four lines. What the user named is on it, one line from 760 px of the room and two under it (container
queries on `.topbar`): ☰, the threads, New thread, Batch, Reroll, Count, LoRAs, ⚙, ⋯. The rest is in
`.more-menu`, a group in the bar's own box (`toggleMore`, `wireMore`): its height is cut to the stage,
which clips it, and an open one keeps the bar (`barNeeded`). `BBox` and `Pin` change what a message does
from behind a button, so ⋯ says so (`.more.set`, its title). Ask first went to Settings at the user's
word (`askSettings`), and is still the thread's.

**The white block by the first message** while the strip showed: the strip's message numbers had the
class `strip-mark`, which is the mark on a reply gallery's scrubber, and `CARD_STYLE` is in the same
shadow root: `position: absolute; top: 0` and a white fill, every number stacked at the room's corner.
They are `strip-turn`, and stand between the thumbs as §75 meant. Two features sharing a shadow root
share its class names: look for a new class in `CARD_STYLE` before giving it one in `ROOM_STYLE`.

**An edit's pictures** (`editPictures`, the message editor's `pictures`). The envelope carries
`keep_pictures`, the places kept in `Message.records` (absent, all stay), and `attachment_tokens`, the
uploads, which go after them; the words' own names after those. `_Edit.fill` keeps the uploads in the
write that makes the branch, and `number` numbers them in the branch, never in the thread edited. A
picture taken off whose name is still in the words comes back with its name, as in Send. The editor
waits for an upload on its way, and gives up what was added and not sent.

**What is attached** is a row of 44 px thumbs with ✕ in the corner (`attachedTile`), in the room and the
WanGP studio; its words are its title, and why one could not be used is said once on the status line. The
panel keeps its chip.

**The fade** is 9 px in the room (`--fade`), 18 in the studio; at the room's foot alone since §120.

Checks: `tests/test_plus_top_bar_page.py`, `tests/test_plus_edit_retry_page.py` and
`tests/test_plus_edit_tools.py`.

## 118. A reference to video takes its reference's shape (2026-12-26)

> "I have a wide aspect ratio image. I asked for a video on wan2gp and the video came out as a perfect
> square!"; then "i want our reference macro to use first reference image as output dimensions".

§106.3 took the `K` out of `video_prompt_type`, so a run kept its own size, and a macro whose snapshot was
square made a square of any reference. `KI` is WanGP's own choice for it (*First Reference Image is the
Main Subject / Landscape, defines Output Dimensions*), and the resolution is then the pixels to spend.

**When** (`mc_plus_jobs._takes_reference_size`): a reference with no first and no last frame, of a snapshot
that continues no video. Beside any of those WanGP takes the size from them first, and its `K` would
stretch the reference to it (`resize_and_remove_background`, `any_background_ref`). Not for a macro whose
size was set by hand with *Take the picture's shape* unticked (`mc_plus.follows_reference`): that is how
one is kept at a size. The editor's box starts ticked for this kind.

**A size in a call.** The model writes one when it likes, which could make a square again, so it is run as
it is only when you asked for a shape in your last four messages (`shape_asked`, `SHAPE_WORDS`; "a wide
shot" and "a tall man" are none). Otherwise `settle` marks the call `size_area`, its job keeps that, and
the size is only the pixels. The macro's rules tell the model to leave it out (`SIZE_OF_REFERENCE`).

**What is said.** `mc_plus_size.in_shape_of` is WanGP's `calculate_new_dimensions` for a pixel budget,
its default (40,000 random sizes, none different from WanGP's own function), so the card has a size at
once. WanGP's configuration can make the resolution an outer box or a crop instead, which nothing here
can read, so the finished video's own size is read from its file (`_measured`). `@NAME.update` saves the
pixels and leaves the shape the reference's (`size_mode`).

Checks: `tests/test_plus_reference_video.py` (`TestItsShapeIsItsReferences`) and `tests/test_plus_page.py`.
Not run against a real WanGP.

## 119. How far the whole video is, not one phase of it (2026-12-26)

> "I don't find the conversation+ reporting of wan2gp video generation to be accurate. Wan2gp has
> multiple steps that go to 100% before the final video is done, this is for LTX 2.3, 2.5, and
> Minimax."

WanGP counts every phase from nothing to its full count: the text encoder's layers, each denoising
pass, the decoder's tiles. The card drew that count as the video's, and a tile, which never goes back
(§99), was at 100% from the first phase that ended -- the prompt's reading -- to the video.

`mc_plus_video_progress.Video`, one a job, reads the words beside the count and answers the share of
the whole: loading, the prompt, one pass or two, the sound refined, decoding, what WanGP does after,
saving (`SPANS`, estimates of the work). A job of several windows, samples or prompts is that many
parts. The share only grows and stops at 99%. The time left is worked out from the first pass on, so
a model's loading is no part of it. Two things in WanGP's words are allowed for: *VAE Decoding* is
said at the last step of every pass, the first included; and Mini Paint's bridge keeps a phase's last
count while the next one counts nothing. Nothing changed in Mini Paint NEO: the bridge stays.

Checks: `tests/test_plus_video_progress.py`, with WanGP's own lines in its pipelines' order. The words
are read from Wan2GP of 2026-12-26; a WanGP that words a phase otherwise leaves the share at the stage
before it. Not run against a real WanGP.

## 120. `@.`, a model named before a LoRA, and no fade at the top (2026-12-27)

> "typing "@." should be the same as @forge.lora, and start populating the lora for the macros
> checkpoint I'm currently activated in"; "@forge.lora.moss or @forge.lora.krea ... i want to support
> moss and krea only right now. This gives me the ability to override whatever I'm prompting in to
> build a new prompt by referencing a checkpoint that is not the current"; "If I don't include the
> checkpoint ... it should just work like it does today, and make an assumption."

**Read by the server** (`mc_plus_loras.references`), so words typed without the list count too. `@.`
is a LoRA only with a name right after it, and never a number: `@.5` is a strength (`AT`). A model's
word is a dot-ended `krea` or `moss` before the name (`MODEL_WORDS`, `Ref.model`). A file may be called
`krea.look.safetensors`, and was written unquoted until now, so `settled` asks Forge's files: the whole
name when it is a file and the rest is not. The list writes such a file in quotes, which never read as
a model. The history counts a LoRA as one whichever way it is written (`long_form`, a row's `used`).

**Whose macro** (`targets_of_model`): of that model, one named; the pin; the last the thread ran; the
only one; the one used most in the @ history. Several and none used is `WHICH_MACRO`: Send refuses, the
list still lists, because the macro may be named yet.

**What the reply makes** (`macros_asked_for`, `mc_plus.decide`). A plain `@forge.lora` with no macro
named leaves the choice to the model, which would go on with the macro the thread is on: the override
would add a LoRA to a macro nothing calls. So a model written with no macro named asks for its macro as
a name does -- guide, call, over the pin -- read from the message's text and its kept LoRAs, nothing
new stored. It is not a name for `layer`, so the LoRAs added before stay.

**The fade**: the room's mask is at its foot alone, and the bar has its border and no shadow. The WanGP
studio keeps both ends.

Checks: `tests/test_plus_loras_models.py`, `tests/test_plus_loras_page.py` (Chromium),
`tests/test_plus_new_js.py`, `tests/test_plus_top_bar_page.py`. Not run on the user's machine, against
a real Forge or with a real model.

## 121. `@bbox`: a picture's boxes, moved by hand (2026-12-28)

> "I want a new tool. Just like compare, but I should be able to provide the mode and image and run
> @bbox and if that image was made with a box prompt, I can visualize and directly move around the box
> ! It would them have an apply and generate button. The UI needs to also support our full view of up
> style the menus have, different colored our highlighted boxes, easy to move and option to lock or
> group in the editor (I don't think it needs to impact the prompt if I group ...). I can also image in
> this mode, I can drop a box prompt and the LLM has to come up with a box description that matches the
> detail and style of others and them create the new composite prompt when want to generate"; then "I
> would like to have to provide an input prompt for every new bbox I draw that the model will then
> create its own replacement in an attempt to match style of others".

`mc_plus_boxes.py`, `POST ...plus/boxes`, `javascript/forge_assistant_boxes.js`. It is laid out as
`@lora.compare` is (§103): read at Send, kept on the message (`Message.boxes`), a block for the reply
alone, the editor drawn by `Cards.paint` beside it.

**Where the boxes come from.** A job keeps the layout it ran (its prompt); a picture's own settings
hold the finished prompt its model read, so `mc_plus_layout.made` reads both models' finished prompts
back into the one layout this extension uses. Whenever `krea_prompt` or `moss_prompt` changes what it
writes, `made` changes with it (`TestALayoutReadBack`).

**What is kept.** The edit is the thread's (`mc_plus.box_edits`), in the page's shape: an item's
`locked`, `group`, `new` and `words` are the editor's and `layout_of` leaves them out, so nothing of a
group or a lock can reach a prompt. `rev` goes up with each edit the *server* made, and the page
takes a newer one into what the user is still changing: descriptions, never places.

**A new box has two texts**: `words`, the user's, required, and `caption`, the model's. A run never
puts `words` in a prompt: `compose` asks for what is unwritten (`question`, held to `answer_format`),
and an answer that cannot be used fails the run, saying why. The question carries every other box as
the style to match. The whole picture's description is written again only where it could now be wrong
(`whole_needed`) and the user did not change it.

**One seed.** The run is `again`'s or `add_run`'s with the seed and size the picture had, so what
differs is the boxes.

Checks: `tests/test_plus_boxes.py`, `tests/test_plus_boxes_page.py` (Chromium). Not run on the user's
machine, against a real Forge or with a real model.

## 122. The room while a reply is being written (2026-12-28)

> "when LLM is replying I can't navigate the threads branch or see actions by tapping the reply
> component. I know it's live, but I need it to still work in all scenario"

**Why no tap was heard.** `updateBubble` wrote every message's words again with every piece of the
reply. A browser sends no click for a press whose element has left the page, so a tap longer than the
time between two pieces was lost, on every message. Words are written only when they changed
(`wordsInto`, in the studio and the panel). The reply being written does change under a finger: its
tap is taken as the press ends, when the element pressed has gone (`build`), and the browser's own
click for it, where one comes, is that same tap.

**What stops the reply and what does not.** Looking never does: the thread list, New thread,
Branches, ‹ › to another branch. The server makes a plain branch while a reply is written
(`_branch_from(while_writing=True)`), since it only reads the thread. What writes the thread, or has a
reply written, stops the one under way first (`commandStopped`, `sendEdit`): asked of the message as
it is after it, and again for a moment while the stopped reply is put away.

**A version turned to** while its reply is written again is the page's alone (`turned`,
`rowsShown`): a write would make the reply being written stale. It becomes the thread's 2.5 s after
the reply ends (`keepTurned`), or stays as it is when a Count's next reply has begun by then. The
snapshot gives each version's jobs (`version_jobs`), so it shows its own pictures.

Checks: `tests/test_plus_while_writing_page.py` (Chromium, real presses while the words change).

## 123. `@upscale` (2026-12-29)

> "I should be able to tell the LLM to upscale an image winky with @upscale. I can just pass that
> call to have the LLM upscale an image based on context of conversation, or I can do something like
> @upscale.image2 and get a upscaled image returned"

**A call like a macro's, and no macro.** `mc_plus_upscale.record()` stands for it in
`mc_plus_macros.get`, with a fixed, empty prompt, so its picture gets a card, a number, the Gallery
and full screen with nothing new drawn. It is in no list of macros: the system prompt never names it,
and `ops._object_macros` hands it to what reads a reply's calls, as it does a thread's macros of
objects.

**Who chooses.** Nothing but names, with the picture among them, is a reply written here with no
model, a call a picture. Anything else goes to the model with `guide()`, which says the picture you
wrote or to choose. A reply that calls nothing is given the call, and one with no picture takes
the newest.

**The size.** "First scale the image to 1mp and then perform the upscale", to cap it. A smaller
picture is not enlarged first: that would soften it before it is sharpened. 1 megapixel comes back
as 16. One too soft for its size is brought down further, and its card says so (docs/31 §14, §15).

**A lane of its own.** On Forge's lane it would hold up pictures, and wait for a language model it
may not share a card with. Since later the same day the lane hands it to the one line every upscale
waits in, which chooses the device (docs/31 §13). *Stop all images* stops it
too. A done card has no Again: the same picture would come out.

**SeedVR2 since 2026-12-30** (docs/31 §15): an NVIDIA card alone, waited for as long as it takes, and
a picture too soft is made less than four times as large.

Checks: `tests/test_plus_upscale.py`, `tests/test_plus_upscale_page.py` (Chromium). The real network
was run on one 1600 x 1200 picture. Not run in a running Forge or with a real chat model.

## 124. Every picture in the strip and the Gallery, and this branch's in full screen (2026-12-29)

> "The gallery strip and gallery in conversation+ need to contain every image created in that
> thread, regardless if it was internally branched through retry / send again"; "the ability to
> jump to message should jump me straight to the thread it was created in even if sub branched";
> "in a long conversation, the last image in a reply is not in the gallery strip as the last
> image"; "When i open an image in a thread, going left and right should be a different list than
> gallery ... only what is visible in the thread current sub branch".

**What was missing.** The strip stopped at the first 600, so a long conversation's newest were the
ones left out; the Gallery at a branch's newest 400. What other branches made came after the
conversation on screen, so its last picture was not the strip's last. What a stopped reply had
already made was in no reply, so in no strip. A new reply did not make the strip ask again: it read
the thread's revision where it is not. And a picture that ended in another branch changed
nothing the strip asks after.

**The strip** (`mc_llm_media.strip`). No most. Groups by message, another branch's at a message
before this one's, one longer than the conversation on screen before its last; in a group what the
version on screen shows comes last. So the last picture of the last reply on screen is always the
last. One no reply keeps goes with the message its reply was to be (`at`, kept by `start_early`),
else with the job before it (`_places`). While the family makes anything (`pending`), the page asks
again every four seconds; drawn again only when it changed, left where it was scrolled unless at
its end.

**Go to message** goes to the conversation on screen where that has it, else to the oldest branch
that does, which is where it was made; the Gallery has it too. It waits up to eight seconds for a
thread slow to come, where it gave up after 120 ms.

**Full screen from the conversation** steps through `Cards.mediaList`, which was this branch's
already. It found its place by a picture's address, and one attached again has the same address in
both places: from the second, › went on from the first, round and round. Each has a place now
(`ownKey`).

A branch made before 2026-12-17 does not know where it came from, and is a thread of its own here
as in Threads….

Checks: `tests/test_plus_every_picture.py`, and in Chromium `test_plus_family_page.py`,
`test_plus_gallery_page.py`, `test_plus_viewer_moves_page.py`. Not run on the user's machine.

## 125. Branches switched, and full screen entered and left, quickly (2026-12-29)

> "I noticed that switching between sub threads ( from retries and send again ) is very slow. Can
> it be made faster? Maybe more advanced cache ing?"; "It's also very slow to enter and exit the
> full screen image of a gallery image or reply image."

Measured in Chromium with the processor slowed four times and 100 ms on every request, on a
thread of 90 exchanges with 7 branches.

**A switch did everything twice.** `Store.moveTo` read the whole snapshot, then `select` read it
again. The server made each on its event loop and waited for the model's own count of every
message, 10 ms a message of which nearly all was a TLS context made for a plain `http://` address.
Every bubble, picture and card was made again, those the two branches share too, and their
pictures were asked for before the snapshot. Now:

* `moveTo` reads once, ahead of pictures (`priority`); twenty threads are kept instead of ten.
* The branches one step away are read ahead, newest message first, one at a time, six at most and
  no sooner than two minutes after the last time (`Plus.readBranchesAhead`, `Store.readAhead`) --
  never while a reply is written, nor for a page nobody is looking at.
* `snapshot` runs off the event loop and waits `VIEW_WAIT` (0.15 s) for a count; the estimate is
  drawn meanwhile and the count goes on behind. One read ahead counts nothing. What a request is
  built on still waits for the real count.
* A bubble whose drawing would come out the same is kept, node and all (`drawnFrom`).

A branch seen before went from about 360 ms to 120--300; one never seen from about 700 to 144 when
it was read ahead, 460--620 when not. The language model's side needed nothing: llama-server goes
on from the longest beginning two branches share.

**Full screen made the browser lay out all of Forge twice**, as the window grew and as it came
back. While the view covers it the page's own parts skip it (`content-visibility: hidden`, each at
the size it had: `restPage`) and wake as the view goes. In: 158 to about 50 ms; out: 150 to 60. A
listener of Forge's on `resize` still runs; window listeners run in the order they were added, so
nothing here can stop one.

Checks: `tests/test_plus_fast_switch.py`, `tests/test_plus_fast_switch_page.py` (Chromium),
`tests/test_assistant_sticks_js.py`. Not run on the user's machine or in a Gecko build.

## 126. `@inspect`, and an upload's own notes (2026-12-29)

> "a note inspector ... if it has notes, then maybe I can use the syntax as a tool, and that will
> show me the full notes of that image. @inspect or @inspect.image2 for example"; "I would like to
> see things like the actual depth map and the actual pose frames and the actual B boxes, not just
> code ... So that can all go within the reply that I'm asking for."

**The word** (`mc_plus_inspect`). It is read from the message each time it is drawn (`with_inspects`,
a user message's `inspect: {id, of}`), so nothing is stored and a branch has it too. Alone, the
reply is a sentence written here (`canned`) and no model is asked; with words, the character has
the notes before it (`block`). Either way the reply calls no macro (`words_alone`): it answers a
question about a picture. Its own id is the message's place and the pictures' records, so a panel
is kept through every redraw.

**The panel** (`javascript/forge_assistant_inspect.js`) is drawn under the reply's words where
`@bbox`'s and `@lora.compare`'s are, by the same cards, so the Forge Assistant's panel and the
studio have it as well. `POST .../plus/inspect` is asked once, and again by Refresh. The pose and
the skeleton are drawn by the Picture notes' own hands (`mcMedia.drawPose`, `turntable`); a
layout's boxes come parsed from the server (`_layout_view`), never as JSON to read. The text
behind a drawing is folded under it.

**An upload's own notes.** "Anytime I attach an image via upload, it needs to get new notes ...
Only reuse the notes that they appear within the same thread"; "Images that we generate or
generated by Forge or LLM, those can keep their notes between threads." Notes are kept by the
picture's record, and one file was one record for a character. An upload now goes through
`mc_llm_media.keep_upload`: a picture the conversation or its branches hold already is that one,
and one another conversation holds gets a record of its own, named with the conversation it began
in. The file on disk is written again for it, a few megabytes. Pictures kept before this are as
they were.

Checks: `tests/test_plus_inspect.py`, `tests/test_plus_inspect_page.py` (Chromium),
`tests/test_plus_fast_switch.py`'s `TestAnUploadedPicturesNotes`. Not run on the user's machine or with
a real pose and depth.

## 127. The bar's thread switcher, and full screen opening fast (2026-12-29)

> "Right now, the drop down just shows me threads and nothing else. It's a list without any media
> and no options, just the ability to select ... I want to see maximum 2 images per thread if there
> are images in there, and I want the ability to delete a thread right away or favorite one so it
> shows up at the top always."

The list with pictures, the star and Delete (§35, §104) had been behind ⋯ since §117, and the bar
kept a `<select>`, which a browser draws as names alone. The switcher on the bar is a button now,
with the open thread's name; its press opens that list, and **Threads…** is gone from ⋯: one list,
one way in. The base class's `<select>` stays in the head, hidden: `renderHead` and `chooseThread`
still keep the thread in it. Delete keeps its second press.

> "opening an image into full screen still takes way too long. It looks like closing is faster now
> though."

Closing loads nothing. Opening showed the tile's 384-pixel copy and then waited for the whole PNG,
asked for at the second tap -- and since §125 at low priority, behind every other picture.

* `?view=1` on a card's and an attachment's address answers `mc_screen_copy.copy_of`: a JPEG at
  the picture's own size (2560 at most, quality 92, 4:4:4), made in memory and never written to
  disk. 2.5 MB came out 0.5 MB in 80 ms. A picture with something see-through, one that moves and
  one under 300 KB go as they are.
* `viewOf` keeps forty of them apart from the store's 48. It is asked for with priority as the
  first tap lands (`onTaps`' `ready`), for the ones either side of the one shown (`lookAhead`), and
  one at a time after 1.2 quiet seconds for the newest twelve on screen (`viewLater`). A reply's
  lone picture is shown from it too, where the whole PNG was fetched for a 240-pixel tile.
* One moved to that is not here yet shows its small copy meanwhile.
* The original replaces it at the first zoom (`sharpen`). Downloads, saves and what a macro is
  given are the original, as before.
* A Gallery's or the strip's picture opens on the first tap (`quick`): it had waited 300 ms for a
  second that would do the same. The pair's second tap then lands on the view, which leaves it.

Checks: `tests/test_screen_copy.py` (its routes on a real FastAPI app, which skip without one),
`tests/test_plus_full_screen_opens_page.py` and `tests/test_plus_threads_page.py` (Chromium). Not
run on the user's machine or over their connection.

## 128. What is loaded, and when (2026-12-29)

> "I just tried to open an image in a previous thread. It takes about 4 seconds!"

§127 made the picture light and asked for it with priority. It still waited, in a thread just
opened: `Studio.figure` fetched every picture attached in the thread, whole, the moment it was
drawn. A browser opens six connections to a server and a priority reorders what waits for one, not
what holds one. Measured on a 20 Mbit line with 60 ms of delay and twenty attached PNGs of 2.5 MB:
the tapped picture sharp after 6.2 to 7.4 s, against 0.3 s with none attached -- and its tile's own
small copy not there either. After this: 0.1 to 0.25 s, with twenty or with sixty.

> "Opening a single image would first load that image, and then one by one load the next, and the
> previous, and continue to do that up to ten. Only keep ten in memory ... we should load about the
> content the user is currently viewing up to a limit of 5 times what's on screen ... only one video
> can load at a time, all other videos are treated as thumbnails ... a spinning loading indicator
> animating on the left most upper part of the canvas ... As well as a percentage."

* **Small copies.** `?small=1` on an attachment answers `mc_screen_copy.copy_of(path, small=True)`,
  768 pixels at most. Both copies are WebP now (JPEG where Pillow has none), about a quarter of
  §127's bytes, and keep what shows through. A message's picture goes through `ownPicture`.
* **Near the view.** `whenNear`'s margin is two views either side, and a tile in a reply's row waits
  for the row as well: watched in its row alone, every row of a long thread asked at once. Each
  round of them is asked for the farthest first.
* **The line** (`forge_assistant_store.js`). Three pictures at a time for the whole page, the last
  asked for first, so what is in view leads. One the reader waits for (`soon`) goes at once and
  nothing else starts until it is here; `hurryPicture` moves one up; `later` goes behind.
* **Full screen.** `around`, `lookAhead` and `keepNear`: five each way, one by one, stopped while
  the one on screen is coming, and what is outside them let go.
* **One video.** `Store.video` stops the one coming and lets go of the one before; `playsInPlace`
  puts its first frame back (`filmNow`).
* **The ring.** `paintRing`: `NS.picturesComing()` for the conversation, `pictureShare` for the
  picture full screen is on, read off the body as it comes. After a quarter of a second only.
* **Not compressed again.** Forge puts Starlette's `GZipMiddleware` on every answer, at level 9 on
  the server's one loop, and it takes the length off a streamed one, so no percentage could be
  said. `AS_IT_IS` names the encoding `identity`, which that middleware lets through.

Checks: `tests/test_plus_pictures_near_page.py` (Chromium, the page's own store against a server
that answers when told) and `tests/test_screen_copy.py`. Not run on the user's machine or line.

## 129. Full screen's pictures had before they are opened (2026-12-29)

> "I just tried to open the image, and about 4 or 5 times it all took about 5 seconds each to
> open. Too slow." ... "Absolutely nothing was happening. All I did is restart Forge and go to a
> previous conversation and try to open up an image."

§128 was measured against a server that answered at once from memory. §127 and §128 had cut the bytes
to a tenth and emptied the queue, and the wait had not moved: neither was most of it. What was left
unmeasured was `mc_screen_copy.copy_of`, run as the reader waited, once a restart (its copies were in
memory alone). For a 7 MB PNG through a real server: 0.35 s with nothing else running, 2.1 s with one
Python thread busy, 3.8 s with two; the finished copy, 0.01 to 0.2 s in all three. Pillow reads a PNG
in about a hundred pieces and waits for the interpreter's lock before each. "Nothing" is not quite
nothing after a restart: opening a thread loads the model and reads the thread ahead (docs/07 §90).
That this is what took the user's five seconds is an inference: the line below will say.

> "I would be okay with ... 50 images ... being in RAM at any given time. It just should be the ones
> near the ones I'm looking at." Then: "Instead of capping at 50, let's cap it at 500 megabytes."
> "Whatever fits." "Something like a 5-second buffer so that ... if I scroll, then 5 seconds after,
> then only then does the 500 MB get updated with whatever's closest to what's in view." ("Make that 2 seconds actually.") "If I exit a
> thread, then it should warrant a reload."

* **Ahead, in the page.** `Cards.near` finds the messages on screen and hands `loadViews` the thread's
  pictures, the ones on screen first (the last leading) and then outward. One at a time, `later`, so
  behind every small copy the page needs; until what is held is `VIEWS.bytes`. `keepViews` lets the
  farthest go past that; the one that filled it stays, or it would come and go for ever. A quarter of
  a second after a thread opens or gains a picture; `VIEWS_SCROLLED_MS` after the last scroll. A
  thread drawn again with the same pictures asks nothing. Another thread's are let go
  (`viewsThread`). Three refusals in a row end a round. A video's is its first frame.
* **Full screen** uses the same loader from the picture it shows, the first ten ahead of anything the
  page under it waits for; the ring is those ten.
* **Small copies** are counted apart from whole pictures in the store: 800 against 48.
* **Kept beside the picture** (`kept_beside`: `.view.webp`, `.bubble.webp`), in this extension's data
  folder alone, never beside WanGP's or the user's files; an empty one says the picture itself is what
  to send; gone with the picture (`drop`, from the job's delete). Made ahead, one at a time, as a
  macro's picture is kept and as one is attached (`ahead`).
* **OpenCV makes them** where Forge has it: 0.9 s against 3.9 s with two threads busy (0.75 against
  0.25 with none, which is ahead of anybody). A picture with transparency, a colour profile or a
  camera's rotation stays Pillow's. `getexif()` on a PNG reads the whole picture: the first build
  asked it, and gained nothing.
* **The log says where the time went.** An opening of a second or more posts a `slow` entry to the
  journal, numbers alone, from the press's own timestamp until the picture is drawn: behind other
  pictures, the server (and its copy, `X-Model-Chain-Made`), the download, the page.

Checks: `tests/test_plus_pictures_near_page.py`, `tests/test_screen_copy.py`,
`tests/test_assistant_journal.py`. Not run on the user's machine or line, or on Windows.

## 130. Full screen shows the picture before it asks the browser for anything (2026-12-29)

> "not working, its still very slow"

With §129's line in their log: four openings of one picture, 3.1 to 3.6 s each, *0.0 s behind other
pictures, 0.0 s for the server to answer, 0.0 s to download 76 KB* and all the rest *in the page
itself*. The picture had been in the page's memory all along, as §129 meant it to be; the model was
loading for two of the four and idle for the others, which took as long. So §127 to §129 had each
shortened something that was not the wait.

The page's part was not reproduced. A copy of the user's page -- a captured Gradio 4.40 page made
50,000 elements large, Forge Neo's stylesheet and every script of its, this extension's whole
stylesheet and all its scripts, a thread of 120 messages -- opens in 30 ms in Chromium, 120 ms with its
processor slowed six times, and 13 to 21 ms in a Gecko build. Nothing in the view waits on a timer or a
request. What is left between the press and the picture that depends on the machine is the browser's
full screen, which `open` asked for *before* it put the picture in: a change of the window, of the
display's mode or of a remote session's, during which a browser may draw nothing. That it is what took
the three seconds is an inference, and the user then found the rest of it: **LibreWolf is fast on the
same machine, their own Neo Browser is slow** (Electron 45 on Windows, RJSprod/Neo-Browser). There a
page's full screen resizes the whole application window (`enter-full-screen` -> `layout`; Electron's
`disableHtmlFullscreenWindowResize` is off), on the card `force_high_performance_gpu` picks, which may
be the one a language model fills. The same app on Linux with software drawing opens the old view in
9 to 61 ms and this one in 7 to 34 ms, so the wait is Windows' or the card's. It is no longer in the
way either way:

* **The view covers the window and the picture is put in at once** (`Viewer.open`). Nothing is asked
  of the browser, and the page under it is not touched: `restPage` (§126) runs only as the browser's
  full screen is asked for, which is what it was for.
* **⛶** in the corner (`pressWhole`, `paintWhole`) asks for the browser's full screen and gives it
  back with the view still there (`staying`). The choice is this browser's (`plus-viewer-whole`); on,
  it is asked for two frames after the picture is in, so the picture is seen first however long it
  takes. Refused, the page is woken again (`wakeNow`).
* **Over focus mode's full screen** nothing is asked and ⛶ is not drawn (`canWhole`): the page has
  the screen already. The browser's Escape there ends the page's, and the view with it (`over`).
* **The log's line gives the page's part in its steps**: before it heard the press, making the view,
  and the longest the browser drew nothing (`watchFrames`). If an opening is still slow, one of the
  three says which.

Checks: `tests/test_plus_whole_screen_page.py`; `tests/test_plus_versions_page.py` and
`tests/test_plus_fast_switch_page.py` translated to a view in the window. Not run on the user's
machine, on Windows, over a remote session, or on a phone.

## 131. What comes while the reader is looking (2026-12-30)

> "if I'm in full screen while new images are being generated for a reply, I can't get to the newest
> image. I have to exit and then return for the new images to be next"
>
> "when new media finally gets generated, it causes an auto scroll to the first in the reply gallery,
> I want to see the content populated in place, I should not be scrolled when new content arrives.
> Stay in view."
>
> "I also keep getting signal is aborted without reason when I try to open gallery ... ensure it is
> able to get content from all the sub branches of current conversation?"
>
> "in the reply message media gallery, I would like a toggle to enable two row mode ... I'd like a
> "row" button that toggle two rows of gallery so I can see more content. The scale scrubber should
> work on both as one control."

### 131.1 Full screen

A run that came was already in the view's list, and two cases left the reader with no way on:

* **The reply gave way to a new version of itself** -- the Count's next reply, Retry. The picture
  shown was no longer in the conversation, and `readList` showed one that is not there alone. One
  that *was* there keeps its place now: after what was before it, before what came instead
  (`placeOf`, `found`). It goes from the list as the reader moves off it.
* **Opened from the strip**, the view moved through the strip as it was when the tile was tapped. It
  reads the strip as it is now (`stripItems`), and is told when that is drawn again (`place`).

What came since the view opened and has not been seen is counted in the corner, *1 new ›*, and a
press goes to the newest (`noteFresh`, `toFresh`); the Gallery's older conversations, which come as it
is read, are not news (`counts`). What came is loaded ahead as the rest is (`refresh`).

### 131.2 The row is the reader's

Since §32 the row brought the card's run into view as each started or came. It does so now only as it
opens -- on the selected run, a reply being written on its first -- and when the reader asks: a tap on
a tile its edge cuts, Again, Re-roll prompt (`pressed`), the scrubber's mark. The card under it still
follows the run being made until one is tapped. Do not put a scroll of the row's own back.

### 131.3 Two rows

**Two rows** / **One row** among a reply's buttons in the room, one choice for every gallery in every
place, kept by the browser (`setGalleryRows`, `plus-gallery-rows`). A grid filled down each column and
then along, so what comes is put in at the end and moves nothing before it; one scroller, so one
scrubber, and one cell size, so one slider, whose most is halved so that two rows together stay within
the window's four fifths (`galleryHighest`). The picture at the left edge stays there as it is turned.

### 131.4 The Gallery

*signal is aborted without reason* is Chromium's own text for a request the page gives up on:
`bounded` aborted before it said why, so the browser's error was the first of the two. It says *The
server did not answer in time.* now, everywhere.

It gave up because the Gallery asked for every branch of every conversation in one answer, within ten
seconds: each branch's whole list built, then the copies thrown away. In a stand-in library of 106
threads and 2,520 runs that is 1.9 s on this machine with nothing else running, and the user's has
more, a slower file system and Forge's own threads beside it. The page reads one conversation at a time
now (`readGallery`): `?thread=` answers the one on screen, whole -- every branch of its family -- and
names the others, and `?family=` one of those; 0.4 s for the largest there, thirty branches. Each is
drawn as it comes, one that fails is said and can be asked again, and a file is looked for once however
many branches carry it.

Each file is once in its conversation, in the oldest branch. Across conversations, what a macro made is
in the one it was made in (`maker_of`), and in the one on screen too when that shows it; a picture of
yours sent in two is known by a digest (`same`), never by its file's name, and shown once.

Checks: `tests/test_plus_stays_live_page.py`, `tests/test_plus_gallery_reads.py`,
`tests/test_assistant_recovery_js.py`; the tests of the row that followed its runs translated. The
user's own library was not read: that its size is what passed ten seconds is an inference from the
message and the measure. Not run on the user's machine, in a Gecko build or on a phone.

## 132. @edit, @mask, and a macro kept to a mask (2026-12-31)

> "@edit could be used to denote a couple tools that are like very basic functions, such as resize (by
> scale), add blur, add noise, flip horizontal or vertical, maybe more. So I could say @edit.scale by
> 50% to reduce the image but keep the aspect ratio. Or @edit.noise 20% to add noise. That edited image
> could be output or sent directly into an @upscale or even other macro! ... I was thinking about
> segment anything (SAM2), could you? I could use that as a mask?"
>
> "Build all three stages as one giant pr"

Every tool takes a picture and gives back a picture, so any of them can feed any other.

### 132.1 One call a run of steps

`<macro name="edit" picture="@image.3">scale 50%; noise 10%</macro>` and `<macro name="mask"
picture="@image.3">the jacket; grow 10</macro>`, as `@upscale` is called: nobody's macros, found by
`mc_plus_tools.record`, reserved names. `@edit` has a lane of its own (`QUICK`) that no graphics card's work
holds; `@mask` stands with the upscales (§132.5). A step has one written form (`mc_plus_edit.said`), which is what a card shows and what is read
back.

### 132.2 A message that says it all is not asked about

`mc_plus_chain.read` writes the calls of a message itself, each on the picture the one before made
(`@step.K`), and answers None for anything it has not read to the last word: a chain is never half of
what was asked. The model then answers with the tools' guides. A macro among them runs with your words
as its draft and its prompt is written in its turn (`yours`, as a macro the reply forgot is). A reply
that forgot `@edit` or `@mask` gets no call made of your words: they are not steps.

Three rules that were easy to get wrong:

* A mask is what comes before it keeps to, else what comes after. "... turn that square green. Use
  @mask" says what to look for in the macro's own words, so it is the model's.
* The one picture named anywhere in the message is the one it all begins with, `@upscale.image2` at
  the end too.
* `_only_your_pictures` gives a call the picture your message carried. A reply that edits or masks
  passes its pictures on from call to call, so there they stand (`passed_on`).

Noise on its way into `@upscale` goes after the picture is brought down to 1 megapixel
(`before_upscale`): added first it would be averaged away. Whether noise helps SeedVR2 was not tested.

### 132.3 A mask

SAM2 takes a box, not words, so the conversation's own model is shown the picture and asked for boxes
from 0 to 1000 in a fixed JSON form, and once more without the form where a server refuses it
(`boxes_of`). `crop to the face` is that box alone and needs no SAM2.

`vendor/sam2/still.py` is SAM 2.1 large for one still picture, as plain functions. Where
it runs is §132.5's. Against `transformers`' own
`Sam2Model`, with the published weights, in float32 on a 1800 by 1200 photograph and three boxes, no
number differs. Sources: the revision and SHA-256 in `mc_sam2.py`.

A mask is kept with its job (`job["mask"]`, `<job>-mask.png` and what its card shows,
`<job>-maskview.png`), served as output **0**, and never put among `outputs`: everything that reads
those takes them for the conversation's pictures, and the newest picture would be a mask.

### 132.4 A macro kept to it

`mask="@mask.1"` or `mask="@step.1"` on a macro of kind Edit on Forge. It runs as always; what it made is
brought to the first picture's size and laid over it through the mask, a little grown and softened
(`put_back`), so everything outside is the first picture's pixels. This is a composite and not
inpainting: a model that moves the picture shows at the edge. One that answers in another shape is
shown whole, and its card says so. MOSS Ref, new pictures and video refuse a mask.

### 132.5 SAM2 on a card, by SeedVR2's rules (2026-12-31)

"Can we run the same rules as seedvr2 where I can choose and have fall back? Follow the same rules". It
ran on the processor alone until then. The rules are docs/31 §15's and are not written twice:
`mc_seedvr2_queue.take` is the line, the choice of card, the wait, the turn and the room made, and a
`Work` is what one network has of its own: its setting, what it needs, its words.

* **One line and one process for both.** They would only take room from each other. The process has
  one network at a time (`seedvr2_worker/worker.py`, `ENGINES`) and is started again for the other.
* **A setting of its own**, `model_chain_mask_device`, *Run SAM2 on*. *Automatic* is the default, so a
  mask goes to an NVIDIA card with nothing set.
* **Processor is a choice and never a fall back**, as "no fall back to intel arc or cpu" was for
  SeedVR2. With no NVIDIA card a mask is refused, and its card says where to choose it. It is
  SeedVR2's own old choice too, and there it still reads as *Automatic*.
* **`NEED_OUTLINES` is 2.5 GB.** The weights are 0.8 GB and the work's live tensors 0.46 more at their
  peak, measured on the processor for any size (it always looks at 1024 by 1024), and the driver's
  share is taken as 0.5.
* **Full precision.** In half the outline of a photograph's three things agreed with full's to 0.992,
  0.999 and 0.9997 (shared area), for 0.4 GB.
* **The lane.** Waiting for a card in `QUICK` it would have held up every `@edit` behind it. It is in
  `UPSCALE`, whose line it waits in anyway, and in `QUICK` where it is set to the processor.

With the real weights the worker's own process, on the processor, answered the same numbers as inside
Forge to the last bit, and stopped half way when told. **Not run on an NVIDIA card.**

Checks: `tests/test_seedvr2_queue.py` (`TestSam2`), `tests/test_plus_edit.py`, `tests/test_plus_mask.py`, `tests/test_plus_edit_page.py`,
`tests/test_moss_ref.py`. The outline, cutout, dimmed view and `put_back` were also run with SAM2's real
weights on a photograph. Not run on the user's machine, in a running Forge, with a real language model
finding the boxes, or with a real macro's result put back.

## 133. The Gallery's filters (2026-12-31)

"we need a upscaled only filter for gallery. Maybe a few other filters as well, like a way to turn off
user submitted media, or only a particular model that was used". Four, in the bar under **Per row**:
the kind (pictures, videos), **Upscaled only**, **Hide my uploads** and the model.

**What a picture was made with** is `mc_plus_made_with.about`, asked for each item of `gallery_of`:

* `upscaled` is what `@upscale` itself made. Cropped or made smaller since, it is not one.
* `family` is the macro's (`FAMILIES`), kept with its job. `models` are the checkpoints its infotext
  names, `Model` and `Model Chain Target` both, without a folder, a hash or an ending. A video has no
  infotext, and so its family alone.
* `@upscale` and `@edit` have no model: theirs is the source's, followed back through
  `mc_plus_jobs.named_inputs`, because a call says `@step.1`, which is no picture's number.
* An item is `yours` when no job made it. One a macro made and you sent again is the macro's.

The infotext is read from the picture's own file once (0.25 ms here for one of 1 megapixel) and
remembered. Nothing is written into the jobs, so old threads have it too.

**The page** sifts what it has: a filter asks the server for nothing. What is left out is hidden, not
removed, and a thread with nothing left goes with it. The list of models grows as conversations come,
each name put in its place, so that a list held open is not made again. The filters are kept by the
browser as **Per row** is; that is why the bar says how many are shown while one is on, and why one
kept for a model nothing here has stays in the list.

The strip over the composer has no filters.

Checks: `tests/test_plus_gallery_filters.py`. Not run in a running Forge or on the user's library.

## 134. A sheet of cutouts: @mask.cutout.fit, @concatenate, and sizes in megapixels (2026-12-31)

> "Help me understand what this second image is in the reply ... if there was a 10mp image, and i said
> 'Cut out the lamp', and the lamp exist in a <1mp section of the image, i would love for the lamp to be cut
> out of that smaller area ... I also want a new @concatenate option ... Can we introduce a true crop to
> fit? ... maximum 10px white space to edge ... so how about @concatenate.upscale ... I need to be able to
> tell LLM pixel budget as a target ... My plan is to concatenate the cut out images to a sheet!"

**The second image** was the mask, drawn like a picture that was made. It says **Mask: @mask.1** on it now.

**What SAM2 is shown** (`mc_plus_mask.traced`). The language model has always been given the picture at 1
megapixel at most. SAM2 was given all of it and works at 1024 by 1024, so a car's mirror 66 pixels high in a
photo of 1800 by 1200 was traced from 27 by 56 of its pixels. It is shown the part round the box instead, a
quarter of the box more on each side and never less than 512 pixels, brought down to 1 megapixel where that
part has more. Measured on the real weights with that photo: from the whole of it the mirror kept a rim of
the car's white; from 256 pixels a side its edge was ragged; from 512 it was clean. Boxes whose parts
overlap are seen together, the others one after another. The mask, and a cutout, are still of the picture's
full size.

**`cutout fit`** is a cutout cropped to `bounds(mask)` and at most `MARGIN` (10) pixels round it, or as many as
is said. A piece under 0.2% of the largest does not count: a speck SAM2 left in a corner held the whole
picture open. At the picture's own edge there is less room, not white added.

**`@concatenate`** (`mc_plus_concatenate`). The first picture sets the height, or the width when stacked,
as the user put it; a target (`to 1024 tall`, `to 4mp`) is the whole sheet's. `upscale` sends only what grows
by more than 5% to SeedVR2, by `mc_plus_upscale.upscaled(wanted=...)`, and keeps what is see-through by
resizing that apart. With `upscale` it stands in the upscales' lane, without it in `QUICK`. It is one call for
all its pictures, so `mc_plus._one_each` leaves it alone.

**In a message** (`mc_plus_chain`) it takes everything made before it and not used since (`loose`), then
what is named beside it. For "@mask.cutout.fit the lamp, @mask.cutout.fit the chair" to be a sheet, cutouts one
after another are each made of the picture they began with: until now the second looked for a chair in a
picture of a lamp. A picture named between a tool and its words is read as after them.

**The way you name is the way they stand.** A message that says it all was always right. One with more in it
is the model's to call, a call that says no way is side by side, and nothing held it to your
`@concatenate.vertical`. `mc_plus_tools.joined_as_asked` does, in `mc_plus.settle`: the way and `upscale` of
the tool's own name, or of the words right after it, are written into the call over what the model wrote. Its
other words, and which picture is first, are still its.

**The name.** `@mask.cutout.fit` was `@mask.crop.fit` for its first hours, and the user wanted this one. The
first is still read, and so are the words `crop fit` in the cards it made.

**Megapixels.** `@edit.scale to 0.5mp` was there; "it to 0.5mp", "this image down to 0.5mp", ".5mp" and
"@edit.scale @image.3 to 0.5mp" were not read and went to the model. "up 50%" is still the model's: it says
how much more, not how much. An `@upscale` with a size is a call with words, and a size is the only thing its
words can be: anything else a model writes there is dropped.

Checks: `tests/test_plus_concatenate.py`, `test_plus_mask.py`, `test_plus_upscale.py`, `test_plus_edit.py`,
`test_plus_edit_page.py`; SAM2's real weights on the processor. Not run in a running Forge or on an NVIDIA
card.

## 135. The room keeps up in a long thread (2027-01-01)

> "I am still getting very bad performance when opening the edit for any particular image, or just
> scrolling around, or after I submit, the replies come in but the UI draws slowly or locks up, so I
> can't actually do other actions before the reply is complete."
>
> "while images are being generated the UI is slow, like hard to interact with, i ask for 10 images and
> while they draw, i get scrolled through the gallery to the first as they come in, and other UI elements
> are slow"

Measured in Chromium with its processor slowed four times: a thread of 80 turns, 160 messages and 426
pictures over a page of 45,000 elements, every picture already there. Milliseconds the page stood still:

| | before | after |
|---|---|---|
| a piece of a reply | 72 | 4 to 10, and no more often than the page keeps up with |
| a picture that came (a thread of 50 turns) | 325 | 22 |
| a message accepted; a reply saved | 644; 615 | 29; 33 |
| a job's change, asked every two seconds | 95 | 4 |
| a message's Edit opened; closed | 646; 424 | 125; 21 |
| the thread opened | 1,128 | 733 |
| times laid out, 30 replies: opened; a message come | 155; 122 | 6; 1 |

Scrolling with nothing else going on was not slow, and is as it was. What stopped it was the above.

### 135.1 What it was

* **Every message was made again for each revision of the thread**: your message accepted, a reply saved,
  and every picture that came, since its line is written into its reply.
* **Every card was gone over for each piece of a reply**, and each card looked through every gallery in
  the thread for its own tiles: 160 by 160.
* **Each gallery was read, written and read again in its turn**, and each read after another's write lays
  the whole conversation out.
* **The message editor was a modal dialog.** `showModal()` makes the rest of the page inert, and the
  browser works out every element's style again to do it, on opening and on closing.
* **Nothing held the drawing back.** Pieces that came faster than they were drawn queued, and a press
  waited behind them all.

### 135.2 What it is

* **A message keeps its bubble** while it is the same message (`sameMessage`: who, its words but for the
  lines that say what its macros made, its pictures). One whose actions show is drawn for its revision:
  they say what they would do to the thread as it is.
* **Only what changed is painted** (`Cards.paint(true)`, `paintedFrom`, `asPainted`). A row is compared as one string
  kept with it (`rowMark`): the store hands over the same objects until the thread is read again.
  `paint()` with nothing said still goes over everything; the macros' list coming is such a one.
* **Rows are read together and then written together** (`fitStrips`, `drawScrubbers`, `fitCards`), and one
  ResizeObserver watches them all. Never read a layout in a loop that writes one.
* **More words of a reply** are drawn 30 ms after the last, or twice as long as the last drawing took, up
  to 250 ms (`renderSoon`, `onlyMoreWords`). Anything else is drawn at once.
* **The editor is shown in a popover over the whole window** (`mc-message-editor-layer`), in the same top
  layer: it takes every press meant for the page, Tab stays in it, and the keyboard goes back where it
  was. Without popovers it is the modal dialog it was. Do not put `showModal()` back.

### 135.3 The gallery went to its first picture

With a run tapped, its card did not change as the others came, so the card and its row were moved whole
into the reply's new bubble. A scroller moved in the page is at its start; the row is put back, except
while the reader's hand is on it, and a hand that had just scrolled it counted. So each picture that came
took the row to its first (660 to 0, then 160 to 0, in the check). The bubble stays now, and a card that
turns to another run is given what the new one holds with its gallery left where it is (`becomeCard`). One
that must be moved all the same is put back whoever's hand is on it (`kept.laid = false`).

### 135.4 The server

`GET …/plus/jobs` answered every job of the thread every two seconds while one ran; it takes `since` now
(`changes_at`, `_touch`) and answers those not over and those changed after it. Asked whole again when a
reply names a job the page has not got, or after Forge starts again. That answer and the snapshot, over a
megabyte in a long thread and read twice for every picture, were written out and compressed at level 9 on
the server's one loop, where nothing else is answered meanwhile: `mc_packed_answer` does it on a worker
thread, at level 5 (12 ms against 53 for half a megabyte, 1% larger).

Checks: `tests/test_plus_long_thread_page.py` (what each costs, counted and not timed; the row's place),
`tests/test_packed_answer.py`, `tests/test_plus_jobs.py`. Not run on the user's machine, in their Neo
Browser, in a Gecko build or over their connection. The Forge Assistant's own panel still draws every
message again for each piece of a reply; only its cards gain from this.

## 136. A reply on screen from Send, and a call that cannot start passed over (2027-01-02)

After §135 was merged: "That seemed to remove one of my most desired features, when i submit a message, i
would like for the reply to be populated ahead of time with placeholder. I should see the text the LLM is
writing populate word by word, and the reply gallery should populate as soon as possible"; "i have image on
3090 and llm on 5090, the first image does not start until all ten image prompts are done being written".

**Checked first.** The real service, store and room behind a stand-in model that writes word by word, with
§135 and without it, every frame read: the two were the same, and each picture of a named, a chosen and a
layout macro started as its call closed. So §135 took nothing away; what was late had been late before it.
The user's own log was not seen, so which of the causes below was theirs is not known; the log says it now.

### 136.1 The first word, and a bubble before it

The page asked every two seconds whether a reply had begun (`POLL_WAITING`), then opened its feed after
another snapshot. The first word was on screen 1.2 s after it was written in the check, and could be 2 s and
a snapshot. Now `GET …/operations/{id}?seen=N` is held until the words begin, the reply ends, or 0.4 s of
other news has gathered, 2 s at most (`worth_saying`), and the page asks again at once (`POLL_HELD`) where
the server says it `waits`. It is a question with an end, never a connection left open (docs/22's reasons
stand). The feed is opened beside the snapshot, not after it. First word: 0.07 s. A new reply has its bubble
from the moment it is on its way (`coming` in `renderTranscript`), and it is the same one once words come.

### 136.2 A call that cannot start early

The first call that could not start early held every call after it until the reply was saved, and nothing
said so. With BBox on, one layout that did not read was enough. It is passed over now (an entry with no id in
`_EarlyCalls.started`), and the next start; `_next` takes what was started early before one still to be
written. One that takes another call's picture, or a tool that works on the newest, still holds the rest
(`mc_plus_jobs.not_early`), since a picture made before it would be the one it took. After a call was passed
over, the next are read whole before they are set up (`wary`), so no lane waits for one that would be too.

**The log** says, once each: *the reply's pictures start once it is written: why* (the model works on the
card that draws them, deep vision writes their layout, it wrote a call as a tool call, a call takes another's
picture), and *call N of the reply starts once it is written: why*.

Checks: `tests/test_plus_ready_at_send.py`. Its last test runs all of it on a server of its own where FastAPI
and uvicorn are installed. Not run on the user's machine.

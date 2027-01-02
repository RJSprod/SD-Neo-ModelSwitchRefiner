# Conversation+ in detail

This is the detailed reference to Conversation+, read by the character in Learn so it can answer questions about it. Every button is named as the screen draws it, every sentence the app shows is quoted as it is shown, and every number is the one the extension uses. When this reference does not say something, the answer is not known.

## What Conversation+ is

Conversation+ is a conversation with your character in which the character can make pictures in Forge and videos in WanGP. It does this by calling your macros. A macro is a saved snapshot of a tab's settings, kept under a name such as `@krea.portrait`.

- Pictures are made in Forge with Krea 2 or MOSS-Image.
- Videos are made in WanGP with MiniMax H3, LTX 2.3 or LTX 2.5. WanGP runs inside Mini Paint NEO, and WanGP macros need Mini Paint NEO's part of Conversation+.
- The language model that answers is the one LLM Studio runs. Conversation+ needs no special model, but a model that sees pictures is needed to be shown pictures and videos.

### Where it is

- In LLM Studio, press **☰** and choose **Conversation+**. This is "the room".
- The room talks with the character chosen in LLM Studio's **Conversation**. With no character chosen, it says:

> Choose who you are talking to in LLM Studio's Conversation first.

- The same conversation also shows in the Forge Assistant's panel and in the WanGP studio (the WanGP tab in Super Focused). The cards of what a macro made show in all three: the room, the panel and the WanGP studio.

### The top bar

The room's head and its bar are one top bar over the top of the conversation. The conversation takes the whole room, from Forge's tab bar to the bottom of the window; LLM Studio's own bar is not drawn while Conversation+ shows, and its **☰** is on the top bar and its model chip (such as "● Loaded") under **⋯** instead.

- The top bar is put away until you ask for it. Keep scrolling for half a second -- a finger pulled down and held, the wheel or the scroll bar either way, an arrow key held down -- and the bar slides down over the conversation; a quick flick shows nothing. A key that goes back (Page Up, Home, ↑) shows it at once.
- A new scroll forward -- a finger dragged up, the wheel, a key -- puts the bar away, and so does coming to the newest message; a bar asked for there stays until you scroll again. Pictures arriving never put it away.
- It stays while the conversation is too short to scroll, and while one of its controls has the keyboard.
- The status line and the **Last:** line are never in it: they stay over the box you write in.
- Messages fade out at the conversation's bottom edge. Its top has no fade.

### The room's head

From left to right: **☰** (LLM Studio's workspaces), the name of the thread you are on (press it for all your threads), **New thread**, **Batch**, **Reroll**, **Count**, **LoRAs**, **⚙** and **⋯**. On a narrow room **New thread** is a "+", and Batch to LoRAs are a second line.

**⋯** opens what is used less: the character's name, **BBox**, **Pin**, **Branches** while the conversation has any, **Gallery**, **Macros…**, **Learn** and the model chip. A dot on it says BBox is on or a macro is pinned. A press outside it puts it away.

- **New thread** starts a new Conversation+ thread with this character. The line under the conversation says:

> Starting a new Conversation+ thread with <CHARACTER>…

> New Conversation+ thread with <CHARACTER>.

- The thread's name on the bar lists, finds, stars, renames and deletes the room's threads (see *Threads and messages*).
- **Gallery** shows every picture and video of the character's Conversation+ threads (see *The Gallery*).
- **Macros…** lists your macros, edits them, deletes them and makes new ones (see *Macros*).
- **Learn** opens Learn.
- **⚙** opens **Settings**: **Ask first**, how the character writes, and how big pictures are on the cards (see *Settings*).

### The bar

Five controls are for the open thread: **Batch**, **Reroll** and **Count** on the top bar, then **LoRAs** once a Forge macro has run or is pinned; **BBox** and **Pin** under **⋯**; **Ask first** in **⚙**. They belong to the thread and are kept with it. They are greyed while no thread is open. Each is explained in *The bar in detail*.

Over the box you write in, with the status line, is the **Last:** line: the newest picture or video a macro made in the open thread, with its size, its shape, its seed and its macro, such as "Last: 1344×768 · 16:9 · seed 2210483 · @krea.photo". A fixed seed says "(fixed)" after it. The line is hidden until a macro has made something, and in Learn's conversation.

### The banner

A banner shows over the conversation in two cases:

> No Conversation+ threads with <CHARACTER> yet. They are kept apart from LLM Studio's Conversation: New thread starts the first.

The character has no Conversation+ thread. Press **New thread** in the banner.

> No macros yet. On Txt2Img, Img2Img or WanGP, open the Forge Assistant's ⋯ menu and choose Snapshot as macro, or make one from Macros…

You have no macros. The banner offers **Macros…**.

### The composer

- The paperclip attaches pictures, or one video to cut a part of.
- **Aa** sets the room's two text sizes (see *Reading size*).
- The box says "Message…  @ for a macro". Enter sends. Shift+Enter makes a new line. Enter never stops a reply: only **Stop** does.
- While the model writes -- its reply, or a card's prompt -- **Send** turns into **Stop**, or **Stop & send** while the box holds words or a picture (see *Stopping*).
- **Send again** shows when your last message has no reply, and sends it again.
- **Jump to latest** floats over the foot of the conversation when you have scrolled up, and goes back to the newest message. It takes no room of its own.

### Settings

**⚙** opens **Settings** for the character you are talking to. Its first part, How <character> writes, has **Temperature**, **Top-k**, **Top-p** and **Reply length**, and **Thinking** for a model that thinks (Qwen4: Off, Low, High, Extra high). No penalties: those are LLM Studio's. Thinking gets what the model's context has left once the reply has its room: in a small context, little or none.

- They are the character's: the same in every Conversation+ thread with them, and in their Learn conversation. LLM Studio's Conversation keeps its own, and neither changes the other. Deleting a thread forgets none of them.
- A setting not changed is the model's default, and the sheet says so:

> Unchanged ones are <MODEL>'s own.

- A change is kept as you let go of it. One that is refused is put back, and the sheet says why:

> That is not one of Conversation+'s settings.

> This model does not think.

- **Back to the model's defaults** forgets every setting chosen for the character, and says:

> <CHARACTER> writes with the model's defaults again.

- **Reply length** offers 512 to 131,072 tokens, never longer than the context the model runs at. Where nothing names a length, a reply is up to 8,192 tokens.
- **Picture height**, under **Pictures**, is the reply gallery's height slider (see *A reply's gallery*).
- **The LLM and pictures on one card** is one choice for every conversation, and the same one LLM Studio's Setup has. It matters only while the language model runs on the card Forge generates on; else the sheet says where the model runs and that this changes nothing. Your next message or picture goes by it.
  - **Switch**, to start: the language model has the whole card and writes at full speed, leaves the card for the pictures, and comes back when they are done. Every prompt of a reply is written before its first picture.
  - **Side by side**: both stay on the card and work at the same time. The language model gets what the largest of the last 10 pictures leaves, less 1 GB, and keeps the rest of itself in system RAM, so it reads and writes slowly: **Switch** is faster for long replies. Each picture of a reply starts as its call is written (not after `@deepvision.layout`), and nothing is loaded again. A picture that needs more room than that waits for the reply being written, then the model leaves for it and comes back smaller.
  - Which is quicker for a batch of pictures depends on how fast the model writes with most of its experts in system RAM: once it writes a prompt in less time than a picture takes, the pictures set the pace.
- **Done** closes it.

### Conversation+ threads are a bank of their own

- The room lists only Conversation+ threads. LLM Studio's Conversation, the Forge Assistant's panel and the WanGP studio leave them out of their lists, except the one that view is on now.
- A thread started in the room is a Conversation+ thread from the start.
- A message sent from the room turns its thread into a Conversation+ thread, unless its switch was last turned off by hand.
- A message that names one of your macros in an ordinary thread leaves it ordinary: the name is a word. `@` names are Conversation+'s alone.
- In the Forge Assistant's panel, **⋯** → **Conversation+** (in the **Chat** group) turns the open thread on or off. It says:

> Conversation+ is on: this thread is one of Conversation+'s now.

> Conversation+ is off: this thread is an ordinary conversation again.

- A thread turned off is an ordinary conversation again and is listed in LLM Studio's Conversation. In an ordinary thread nothing is made, no call in a reply is read, and every `@` name -- a macro's, `@deepvision`, `@token`, `@upscale`, `@image.N`, `@video.N`, `@wildcard`, `@object`, `@forge.lora` -- is sent as typed. LLM Studio's own send box offers no `@` list, and the Forge Assistant's panel and the WanGP studio offer one only on a Conversation+ thread.

## Macros

### What a macro is

- A macro is a snapshot of a tab: every value that tab's Generate uses, kept under a name.
- A Forge macro (Txt2Img or Img2Img) keeps Generate's values: the prompt boxes, the size, steps, CFG, sampler, schedule, seed, the scripts' settings and the rest. It also keeps the checkpoint and the VAE/TE modules, the Settings page's settings that Forge writes into a picture's infotext, and the edit model's reference setting.
- A WanGP macro keeps the settings WanGP records for the model WanGP's page is on.
- A macro always runs at the settings it was saved with, whatever the tab shows now. Changing the tab later changes no macro.
- The model only writes the prompt. It changes no other setting unless you tick that setting in the macro and then ask for a change.
- The checkpoint ("Model") and the VAE/TE are the macro's own and never change.

### Kinds and models

| Kind on screen | Made from | Models | Needs a picture |
|---|---|---|---|
| New image | Txt2Img | Krea 2, MOSS-Image, SDXL, Flux.2 Klein 9B, Qwen-Image 2.1 | no |
| Reference to image | Txt2Img with ImageStitch on | Krea 2, MOSS-Image, Flux.2 Klein 9B, Qwen-Image 2.1 | no: it takes the pictures it is given |
| Image edit | Img2Img | Krea 2, MOSS-Image, SDXL, Flux.2 Klein 9B, Qwen-Image 2.1 | no: it takes the pictures it is given |
| MOSS Ref | Txt2Img with **MOSS Ref Fast** on | MOSS-Image | yes: one reference picture |
| New video | WanGP | MiniMax H3, LTX 2.3, LTX 2.5 | no |
| First frame to video | WanGP | MiniMax H3, LTX 2.3, LTX 2.5 | yes: the first frame; a last frame is optional |
| Reference to video | WanGP | MiniMax H3, its Ref2VA model | one reference picture, unless you say to use none; a first and a last frame are optional |

- The model is told six kinds: New image, Image edit, MOSS Ref, New video, First frame to video and Reference to video. A Reference to image macro is told to it as an image edit.
- SDXL reads no ImageStitch pictures, so an SDXL macro is New image or Image edit. A snapshot of SDXL with ImageStitch on is refused:

> ImageStitch is on, but SDXL reads no ImageStitch pictures, so the picture would not be used. Turn ImageStitch off and take the snapshot again; an SDXL edit is made on Img2Img.

- Flux.2 Klein 9B makes new pictures and edits, with ImageStitch or on Img2Img. It reads its pictures while its reference setting on the Settings page is on, which it is unless you turned it off. A snapshot with ImageStitch on and that setting off is refused:

> ImageStitch is on, but Flux.2 Klein's reference setting is off on the Settings page, so the picture would not be used. Turn Klein's reference setting back on and take the snapshot again.

- Only Klein 9B is a macro's model: Klein 4B runs none of 9B's LoRAs, and a 4B checkpoint is refused at a snapshot.
- Qwen-Image 2.1 makes new pictures and edits, with ImageStitch or on Img2Img. It reads its pictures while **[Qwen 2.1] Enable Reference** on the Settings page is on, which it is unless you turned it off. With it on, an Img2Img edit changes the picture by your words rather than repainting it, so a new angle, a new pose or a new style is asked for in plain words. A snapshot with ImageStitch on and that setting off is refused:

> ImageStitch is on, but Qwen-Image 2.1's Enable Reference is off on the Settings page, so the picture would not be used. Turn on [Qwen 2.1] Enable Reference and take the snapshot again.

- The Qwen-Image before 2.1 is not a macro's model: it is another model, and a snapshot of it is refused. Qwen-Image 2.1's LoRAs are the ones Forge's Qwen 2.1 UI Preset shows.
- An SDXL macro is offered the shapes at 1 megapixel only. Creative Mode and Spatial Layout are Krea 2's: a macro of any other model runs with both off, whatever its snapshot held.

### Several pictures for one edit

- An edit takes every picture your message carries, in the order you attached them: uploads, then held pictures, then the `@image.N` your words name.
- The model reads them in that order. A message of several marks each with its place, `[picture 1: @image.12] [picture 2: @image.15]`, so "image 1" or "the second picture" is the one you meant.
- A call names several as `picture="@image.3 @image.5"`. When every picture it names is one of yours, its order is kept: "use the second as the base" works.
- How many a run is handed: Krea 2 up to 3, MOSS-Image and Flux.2 Klein 9B up to 4, Qwen-Image 2.1 up to 10, SDXL 1. Past that, the first ones in order go, and the card says so:

> It reads <COUNT> <WORD>, so <THESE> went to it and <THOSE> <WORD> left out.

- On Img2Img, the first picture is the one edited and the rest go to ImageStitch, in order. On Txt2Img with ImageStitch, all of them go to ImageStitch. Forge reads them as one list in that order.
- An edit with no picture still runs; Forge decides what that makes. It is not handed an older picture of yours it did not name.
- A WanGP macro is New video or First frame to video. A WanGP snapshot offers both in **Makes**, and starts on First frame to video when WanGP's model takes a first frame. On MiniMax H3's Ref2VA model it offers Reference to video too, and starts on it.
- WanGP's page has to be on MiniMax H3 (its FL2VA or Ref2VA model), LTX 2.3 Distilled or LTX 2.5 Distilled, with that model downloaded, and WanGP running.

### Reference to image: the settings it needs

A Reference to image macro is made on Txt2Img with ImageStitch turned on. The picture from your message goes to the model as its reference. The model reads it only when its reference setting on the Settings page is on:

- MOSS-Image: "[Moss-Image] Reference Method" must be Moss-Image-Edit or ai-toolkit, not Disable.
- Krea 2: "[Krea2] Enable Reference" must be on. It needs Krea 2's Edit LoRA.

A snapshot with ImageStitch on is refused when the model would not read the picture:

> ImageStitch is on, but MOSS-Image's Reference Method is Disable on the Settings page, so the picture would not be used. Set [Moss-Image] Reference Method to Moss-Image-Edit or ai-toolkit and take the snapshot again.

> ImageStitch is on, but Krea 2's Enable Reference is off on the Settings page, so the picture would not be used. Turn on [Krea2] Enable Reference (it needs Krea 2's Edit LoRA) and take the snapshot again.

Every Forge macro keeps the edit model's reference setting and runs with it. **Macros…** and the cards say it as "Reference on", "Reference off" or "Reference:" with MOSS-Image's method.

A Krea 2 or MOSS-Image picture made from pictures -- on Img2Img, or with ImageStitch -- keeps in its settings the reference setting and the reference size it was made with, because Forge itself writes neither into a picture. A macro made of that picture (`@object.info`, `@object.info.attach`, and `.new` from either) runs under them again, whatever the Settings page says now. A Krea 2 picture made with Krea 2 Edit V2 before this was kept counts as made with Enable Reference on. A picture that says neither runs under the Settings page's, as before.

### Reference to video: a video of who or what a picture shows

A Reference to video macro makes a new video of who or what one reference picture shows. It is made in WanGP on MiniMax H3's Ref2VA model. The FL2VA model takes frames alone, so its snapshot does not offer this kind.

- It takes one reference picture. The picture is never a frame of the video: the place, the pose and the framing are new.
- One picture attached with nothing said about it is the reference. With several attached and nothing said, the model chooses the one that shows best what the video is of, and says which.
- It takes a first frame, a last frame or both as well, only when you say so. "Create a new video with the reference image 1, and make image 2 the last image" is called with `picture="@image.1"` and `last="@image.2"`.
- When none of your last 4 messages speaks of a first or last frame, or of what the video starts or ends on, a call that gives a picture such a place is saved and run with it as the reference.
- A picture of yours the call leaves out is the reference when the call names none. When every picture of yours is a frame, the video is made from the frames with no reference.
- Named several references, it takes the first, and the card says so:

> It takes one reference picture, so <THIS> went to it and <THOSE> <WORD> left out.

- To make the video with no reference, say so: "prompt only", "text only" or "no reference". The model then calls it with `picture="none"`. That is WanGP's "Generate without Reference Images". The frames are chosen apart from it: with none it is WanGP's "Text Only", and "start on image 1, no reference" is `picture="none"` with `first="@image.1"`.
- With no picture in your message, and nothing said about that, it takes your newest earlier one. With none anywhere it does not run:

> @<NAME> works from a reference picture, and none was given or named. Say "prompt only" to make it without one.

- With a fixed prompt and one picture it runs at once. With several pictures, or a frame spoken of, the model writes the call, so it can tell which picture is which. The prompt is still the fixed one.
- The video takes the reference picture's shape, whatever WanGP's page was set to. The macro's size is only how many pixels it may spend: a wide picture makes a wide video even when the snapshot was square. That is WanGP's "First Reference Image" choice that "defines Output Dimensions".
- Ask for another shape and you get it: "make it 9:16", "a square one", "portrait". It counts when one of your last 4 messages says it. Then the size the model writes is run as it is. "Bigger" or "smaller" alone changes how many pixels, and keeps the picture's shape.
- With a first or a last frame, that frame gives the shape, not the reference.
- To run a macro always at one size, edit it: tick **Set a size** and untick **Take the picture's shape, at this area**. With that box ticked, or with no size set, the video takes the reference's shape.
- Its card says the size the finished video really has.
- In its prompt H3 numbers the pictures with the frames first: the reference alone is `<Picture 1>`, after one frame `<Picture 2>`, after both `<Picture 3>`. The model is told this.
- A macro of the Ref2VA model saved before 2026-12-23 is a First frame to video. Change it in its editor's **Makes**. Its guide stays as it is: press **Use system default** for this kind's.
- **Retake snapshot** needs WanGP on the Ref2VA model again:

> @<NAME> works from a reference picture, which only MiniMax H3's Ref2VA model takes. Load Ref2VA in WanGP and take it again, or save the snapshot as a new macro.

### MOSS Ref: a character from one picture

A MOSS Ref macro makes a new picture of the character in one reference picture. It is made on Txt2Img with a MOSS-Image checkpoint and the **MOSS Ref Fast** accordion turned on. ImageStitch need not be on when the snapshot is taken: the picture comes from the conversation.

- Its files are downloaded once: Settings → **Model Chain: MOSS Ref Fast** → **Download**. They are the adapter, SeedVR2, which sharpens the reference picture and runs `@upscale`, and SAM2, which `@mask` needs.
- It reads one picture: the one the call names, or the first your message carries, or your newest earlier one. With several attached, the first goes and the card says which were left out.
- With no picture anywhere it does not run:

> @<NAME> needs a reference picture, and none was given or named.

- For more pictures of the same character, the same reference is named again, not a picture the macro made: each copy of a copy drifts.
- It makes a new picture and edits nothing. "Change her pose, keep the rest" gives the reference back with little but the face changed.
- The prompt is one line of short tags for the finished picture: solo, the framing, pose and action, expression and gaze, place, light. The face, hair, body and clothes come from the reference, so they are left out unless you want them different. Example: `solo, full body, sitting on a skateboard, leaning forward, playful grin, looking at viewer, sunlit skatepark, bright daylight`
- With **BBox** on it is called with a layout. The boxes of the person and of their parts say only pose, expression and gaze. Every other thing is described fully. A large box for the person keeps the likeness better.
- A macro made before 2026-12-22 keeps its older prompt text. **Use system default** in its editor brings this one.
- MOSS-Image's Reference Method on the Settings page has no part in it.
- The macro keeps the accordion's settings: the adapter, its influence, the size and the rest.
- The picture is sharpened, a blurry one made smaller before it so that it comes out sharp, then resized up or down to the size chosen in the accordion, before it is read. A clear, bright picture facing the camera keeps the face best. If the face is not kept, take the snapshot again with **Adapter influence** at 0.4. The accordion's **Last image** shows the picture as the model last read it, and a press on it shows it full screen. Each one is kept, so the same picture at the same size is made ready only once.
- **Retake snapshot** needs the accordion on again:

> @<NAME> makes <KIND>, and with MOSS Ref Fast <STATE> the tab makes something else. Turn it <STATE>, or save the snapshot as a new macro.

- If the file is gone when it runs, the card says so before anything is loaded.

### Making a macro: Snapshot as macro

1. Set the tab up the way you want it: model, size, steps, LoRAs, and ImageStitch for a reference. For WanGP, load the model on WanGP's page and set its form.
2. Open the Forge Assistant's **⋯** menu on that tab. Under **Macros**, choose **Snapshot as macro**. Its second line reads "Conversation+ · Txt2Img as it is now" (or Img2Img, or WanGP). It is on Txt2Img, Img2Img and the WanGP tab only.
3. A sheet titled **Snapshot as macro** opens and says:

> Reading <TAB>'s settings…

4. The form opens. Its top line says what was taken: the WanGP model's name, the model family, the tab (with "with ImageStitch: a reference to image" when ImageStitch was on) and the reference setting.
5. Fill in the form (see *The form, field by field*) and press **Save macro**. The line says:

> @<NAME> is saved. Name it in a message and it runs; in a Conversation+ thread the model may choose it too.

The second way in is **Macros…** → **New from** → **Txt2Img**, **Img2Img** or **WanGP**. It takes that tab as it is now, and opens the same form.

- A **New from** button is greyed when that tab cannot be taken. Pointing at it says why: "Forge's Generate on this tab was not found when LLM Studio was built", or "WanGP's macros need Mini Paint NEO with WanGP, updated for Conversation+".
- For WanGP, WanGP's form is saved first, so the settings taken are the ones on screen. The model taken is the one WanGP's page says it is on.
- A new snapshot ticks no setting for the model to change.
- The snapshot waits 30 minutes for **Save macro**. At most 8 snapshots wait at once, the oldest dropped first.
- Closing the form without saving asks:

> Leave without saving this snapshot?

**Keep editing** goes back, **Leave** drops it, **Save** saves it.

### When a snapshot is refused

> Conversation+'s capture of <TAB> is not on this page. It comes with LLM Studio's tab, which has to be shown; if it is, restart Forge. If it still says so, the log says why.

The page part that reads Forge's tab is missing. Show LLM Studio's tab, or restart Forge.

> Generate on <TAB> was not found when LLM Studio was built, so it cannot be snapshotted. Restart Forge; if it still says so, another extension has changed Generate, and the log says which.

Restart Forge. If it stays, another extension changed the tab's Generate button.

> Forge did not hand over the tab's settings. Try again.

The tab's values did not arrive within 12 seconds. Try again.

> Forge handed over another event's values, not <TAB> Generate's own. Restart Forge and take it again; the log says what else Generate runs.

Another extension's event on the Generate button answered. Restart Forge and take it again.

> Macros are made of MOSS-Image, Krea 2, SDXL, Flux.2 Klein 9B or Qwen-Image 2.1, and <MODEL> is none of them. Load one of them and take the snapshot again.

The tab's checkpoint is not Krea 2 or MOSS-Image.

> WanGP's macros need Mini Paint NEO with WanGP, updated to its Conversation+ half.

Install or update Mini Paint NEO, and start WanGP.

> WanGP's settings could not be read.

> Macros are made of MiniMax H3, LTX 2.3 or LTX 2.5 in WanGP.

WanGP's page is on another model. Load one of those three and take it again. Mini Paint NEO may also refuse in its own words, for example while WanGP is not running or its model is not downloaded.

> That snapshot is no longer held. Take it again.

The 30 minutes passed, or newer snapshots pushed it out. Take a new one.

> A snapshot is taken of Txt2Img, Img2Img or WanGP.

### The form, field by field

The same form is used for a new snapshot and for **Edit**.

- **Name**: what you and the model call it, after an `@`. The hint says: "What the model and you call it with: lower-case letters, digits, dots, dashes." Up to 48 characters. A new snapshot suggests a name such as `krea.image`, `moss.edit`, `minimax.video` or `ltx23.animate`, with a number when the name is taken (`krea.image2`).
- **About**: what it is for, in a few words, up to 120 characters. The model reads it to choose a macro.
- **Makes**: the kind. Only a WanGP macro has a choice: New video or First frame to video, and Reference to video on MiniMax H3's Ref2VA model.
- **Prompt**: **The model writes it, by the guide**, or **Always this prompt** with a box for the words (up to 24,000 characters). A fixed prompt runs as written: nothing the model writes is used.
- **Positive Literal** and **Negative Literal** (Forge macros only): words put round the prompt (see *Literals*). Up to 2,000 characters each.
- **Made with**: after **Prompt** and its literals, the prompt the snapshot was taken with, to read and never to change: what WanGP's form held, or what the tab's Prompt box held without its LoRA tags, a wildcard in it as it was typed. A macro saved with `.new` from a picture's settings shows the picture's own prompt. It is folded to its first line; open it for the whole. **Retake snapshot** brings the new one, and `@NAME.update` leaves it. The hint says: "The prompt its snapshot was taken with. The model sees it only when you ask it to look at this macro or to edit it." A macro made with no prompt shows no **Made with**.
- **Size**: tick **Set a size** to give a width and a height. The boxes take what the macro's generator takes: a Forge macro's tab's Width and Height sliders, a WanGP macro's 64 to 4096 in steps of 16 and one of the sizes WanGP offers for its model (see *Sizes*). A size the generator would not take is refused, with the nearest one it would. Unset, the macro runs at the snapshot's size. For Image edit, Reference to image, First frame to video and Reference to video, **Take the picture's shape, at this area** runs at the given picture's shape, with the width × height you set as its area, moved each run to the nearest size the generator takes.
- **Sizes it may choose**: the macro's recommended sizes, each with a tick, a row an area (1 MP, 1.5 MP, 2 MP) or one of WanGP's groups (such as 720p). All are ticked at first. The line above them says how many are ticked, such as "27 of 27 recommended sizes ticked". A WanGP macro whose sizes WanGP has not said shows "None: a call cannot change its size." The hint ends with what the generator allows, such as "What Forge's sliders take: 64 to 4096 a side, in steps of 64."
- **LoRAs**: one row per LoRA: its name as its tag writes it, and its strength. **Add a LoRA** adds a row, **Remove** takes one out, as many as you like. A Forge LoRA's weight is from -10 to 10, in steps of 0.05. A WanGP LoRA takes one strength or a schedule, typed in its box or set phase by phase and step by step under it (see *LoRA schedules*).
- **Settings**: every setting the snapshot holds, as PNG Info (or WanGP's Load Settings) would show it, each with a tick. The line above says how many are kept and which the model may change, such as "12 settings kept · the model may change none of them". **Show them** opens the list. The Settings page's settings still at their defaults are folded under "N more at the Settings page's defaults". The model and the VAE/TE have no tick: "The macro's own: it never changes". The seed reads "a new one each run", or the seed the macro keeps, with "(fixed)" after it. A value `@NAME.update` saved is shown with "(saved)" after it. **Retake snapshot** is here, in **Edit**.
- **How to prompt it**: the guide, up to 6,000 characters. It is sent to the model only with a request that uses this macro. The guide is this macro's own: no other macro sees it.
- Every model and kind has a system guide, which never changes. New image, Image edit and Reference to image each have their own. You can also save your own default for a model and kind. A new macro copies your default when you have one, else the system's, once, when it is made. While you make it, its guide follows **Makes** until you edit the guide by hand.
- Under the guide: **Use system default** puts the system's guide for this model and kind in the box. **Use my default** puts yours there, and shows only when you have one. **Save as my default** makes what is in the box your default. **Clear my default** asks once more, then removes yours, so new macros start with the system's again.
- Your default reaches only macros made after it. A macro made before keeps its guide until you change it.

The default guides:

- Krea 2: plain descriptive English, two to four sentences, concrete words, no negative prompt, weights or brackets.
- MOSS-Image: short, exact instructions for a machine. English, literal sentences in a fixed order: the subject and what it does, its place in the frame, the background, the light, the camera or medium, the style. No tag lists, weights, brackets or quality and intensity words such as masterpiece, 8k, vivid or HDR. Text to show in double quotes. 60 to 150 words; an edit under 60, its change first, then what must not change.
- A burnt MOSS-Image picture comes from its settings more than from its prompt's length. OpenMOSS's guide asks for 50 steps or more and a CFG of 3 for a long prompt, higher only for a short one. A macro keeps the steps and CFG it was snapshotted with: set them on the tab and press **Retake snapshot**, or tick steps and the CFG scale in its **Settings** and ask for them.
- MiniMax H3: one continuous shot in the present tense with what is heard, speech in double quotes, one paragraph under about 150 words on one line.
- LTX 2.3 and LTX 2.5: one flowing present-tense paragraph in the order things happen, under about 200 words, on one line, because WanGP reads every line as a prompt of its own.
- Each guide ends with a line for its kind. For an edit, the change comes first. For a first frame to video, what happens from that frame on. For a reference to video, what to take from the picture first, then the new shot.

### Names

- A name is 1 to 48 characters: lower-case letters, digits, dots, dashes and underscores, starting with a letter or a digit. A typed name is made lower case, and a leading `@` is dropped.
- A name may not start with `image`, `video`, `output`, `step`, `media`, `wildcard`, `object`, `deepvision`, `token`, `lora`, `bbox`, `upscale`, `inspect`, `edit` or `mask` as its first part. These words name the conversation's own things.
- In a message, a name is read after an `@` that does not stand inside a word or after a dot. Case is ignored, and a full stop after it is not part of it.
- A name matches a macro of that exact name. It also matches when exactly one macro's name starts with it and a dot: `@moss` means `moss.image` when that is the only macro starting with `moss.`.
- Two macros may not share a name. Saving under a name you have replaces that macro, once you say so (see *Saving over a macro*).

### Saving over a macro

Save a snapshot, or rename a macro in **Edit**, under the name of another macro, and the sheet asks:

> There is already a macro called @<NAME>. Replace it?

**Keep editing** or **Replace**.

- A snapshot takes the old macro's place, with everything in the form. The old one's About stays if yours is empty. Its how-to-prompt stays if you changed nothing in yours and both make the same thing with the same model.
- When both are of the same model on the same tab, it is still the same macro: its earlier cards, the seed fixed for it in a thread and the LoRAs chosen for it there stay.
- A macro renamed onto another's name keeps everything of its own, and the other is deleted.
- With `.new`, send the same message again to replace the macro. **Save as a new macro…** in the Lora Viewer or a compare says so too: save it again.
- **Retake snapshot** is the way to change a macro's settings alone.

### A prompt the model writes, or a fixed prompt

- With **The model writes it, by the guide**, the model writes each run's prompt following **How to prompt it**.
- With **Always this prompt**, the macro runs its own words every time. When every macro a message names has a fixed prompt, no reply is written by the model at all: the reply is the calls, and they run at once.
- A fixed prompt has nothing to re-roll, so its card has no **Re-roll prompt**.

### Literals

A Forge macro has a **Positive Literal** and a **Negative Literal**.

- The Positive Literal is put in front of the model's prompt, and the Negative Literal after it, exactly as written. The Negative Literal is not Forge's Negative Prompt.
- Use them for a LoRA's trigger words, words the picture must have, or a `__wildcard__`.
- The model is told them only when you ask about them, and cannot leave them out.
- When a snapshot is taken, every `__wildcard__` standing on its own in the tab's prompt moves to the Negative Literal. A macro made before it had literals runs with what Txt2Img's Literal boxes held in its snapshot.
- On Txt2Img the literals go into the two Literal boxes' places, and Forge's prompt hook puts them round the prompt and records them in the picture's infotext. On Img2Img they are put round the prompt directly.
- A WanGP macro has no literals: WanGP is given its prompt as it is.
- With **BBox** on, the literals go into the layout's description, never round the layout.
- A card waiting for **Run** shows them under the prompt as "In front: …" and "After: …". After a run, its prompt fold is named "Its prompt, with its literals", and the literals are outlined.
- **Macros…** says "Literal in front", "Literal after", or "Literal in front and after".

### LoRA schedules (WanGP)

A WanGP macro's LoRA strength can change during a run. It is written the way WanGP writes it:

- `0.8`: one strength all the way;
- `1;0.5`: one strength for each guidance phase;
- `1,0.8,0.6`: one strength for each step;
- `1,0.8;0.7,0.5`: one for each step, in each phase;
- a `:` branch is kept as written.

Under each WanGP LoRA in the form is a button a phase, with its strength, or "∿ Per step". They write in the box, and the box typed in draws them again. Looking changes nothing.

- Press a phase to open it, and again to close it. One LoRA is open at a time.
- **One strength**: a slider from 0 to 1 in steps of 0.05, − and + by 0.01, and a number from -10 to 10.
- **Per step**: a bar for each step the phase runs. It starts with the strength the phase had. Going back to **One strength** puts the steps aside, and **Per step** brings them back while the form is open.
- **Tap**: tap a bar to choose that step, then set it below. **Drag**: pull a bar up or down, and **Others follow** says how much the other steps move with it: 0% none, 100% all by as much, and between them the nearer a step the more. The browser remembers both.
- With a keyboard, Left and Right choose the step beside, and Up and Down change it by 0.01, or 0.1 with Shift.
- **Fill from phase 1** is there while phase 1 runs per step. On LTX, phase 2 takes the strengths of steps 6, 7 and 8. On MiniMax H3 it holds the strength phase 1 ends at.
- **Copy** takes a LoRA's strengths, and **Paste** gives them to another.
- LTX 2.3 and LTX 2.5 run 8 steps in phase 1 and 3 in phase 2, whatever the step count says. MiniMax H3 runs its step count, then its phase 2 steps. A snapshot taken in one phase shows one button, named Strength.
- A list written for another number of steps is shown as WanGP spreads it. Changing it writes one value a step.
- A strength with branches, or with more phases than the macro runs, can be changed only in the box, and the form says so.

Each number is from -10 to 10. A schedule is up to 1,000 characters. While a WanGP macro's LoRAs are exactly the snapshot's own, WanGP runs its recorded multipliers untouched, schedules included. **Macros…** says how many LoRAs a macro has and how many are scheduled, such as "2 LoRAs, 1 scheduled". Forge LoRAs keep one weight.

### Settings the model may change

- At first the model may change the prompt, the size and the seed: size and seed are ticked on every macro. Untick either in **Settings** to keep it as the macro has it.
- Tick another setting to let the model change it too, and only when you ask for a change in words, such as "use 40 steps".
- The model then writes the setting into its call, such as `steps="40"`. A call carries at most 12 settings.
- The card says what changed: "Changed: steps 40" (up to six). The size and the seed are on a line of their own under it (see *Sizes* and *Seeds*).
- A setting the model writes that is not ticked is left out and said on the card. So is a value the setting cannot take. The macro's own value runs instead.
- **Macros…** says "The model may change" and the first four ticked settings.
- A message naming a macro tells the model, by name alone, the settings it may change and the main locked ones, the rest counted:

> Locked: <SETTINGS>, and <N> more.

- No value goes with that. A message that asks about a setting -- its seed, size, steps, sampler, guidance, LoRAs, literals, or "all its settings" -- is told its value as it is now, for that one reply. The conversation never keeps it:

> As the user asked, as they are now: <SETTINGS>.

- The prompt a macro was made with (**Made with**) goes only with a message that names or pins the macro and asks to look at it ("look at @ltx.walk", or inspect, examine, review), to edit it ("edit @ltx.walk so it is night", "change the macro"), about its prompt ("what was its prompt?", "the original prompt", "the same prompt, but at dawn"), or about all its settings. It goes for that one reply, and the conversation never keeps it:

> As the user asked, the prompt it was made with:

- A macro made with no prompt is said so: "It was made with no prompt." "Make an edit of @image.3" asks nothing of it, nor does "look at @image.3": a picture is no macro. Nor does "what is in the negative prompt?": that asks about the Negative Prompt alone. A macro of a file's settings (`@object.info`) gives its prompt with its guide already. A macro with a fixed prompt runs when named, as always, with no guide to carry it.
- Asked to change a locked one, the model says only you can, by ticking it.
- A WanGP macro's settings carry WanGP's own names, with a plainer word beside some: steps, frames, guidance, shift, negative prompt.

### Sizes

A macro has two tables of sizes: the sizes its generator allows, and the recommended sizes the model chooses from.

- **Allowed**: nothing else ever runs.
  - A Forge macro: what its tab's Width and Height sliders take. That is 64 to 4096 a side on Txt2Img and 64 to 2048 on Img2Img, each side 64 and a whole number of steps of Forge's Resolution Step (64 unless it was changed). The sliders are read at each run.
  - A WanGP macro: the sizes WanGP's Resolution list offers for its model, kept with its snapshot. Mini Paint NEO's bridge 1.24.0 or later says them.
- **Recommended**: what the model is told.
  - A Forge macro: nine shapes -- 1:1, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16, 21:9 and 9:21 -- at 1, 1.5 and 2 megapixels, a megapixel being 1024 × 1024, each side put on the sliders' steps. Two shapes that land on one size are one row. At Forge's own steps, 1 MP gives 1024×1024 for 1:1 and 1344×768 for 16:9: 27 sizes.
  - A WanGP macro: the sizes WanGP itself recommends for the model, grouped and named as WanGP does, such as 720p and 480p.
- A Forge macro snapshotted with Hires fix's Resize width to and Resize height to set upscales a run of another size to that run's shape, at the area the snapshot's hires pass reached. Forge upscales to exactly those two sides, so without this a widescreen run of a portrait macro was squeezed into the portrait.
- Untick a size in **Sizes it may choose** to keep the model off it. With none ticked, the size is the macro's, as with **Size** unticked under **Settings**.
- The model is told the ticked sizes by area, such as "1 MP: 1024x1024 (1:1), 1152x896 (4:3), …". It writes one in its call: `<macro name="krea.portrait" size="1344x768">a fox</macro>`. A shape written after the numbers, as in "1344x768 (16:9)", is passed over.
- It picks by what you ask -- bigger or smaller, wider or taller, a shape such as 16:9 or portrait -- from the size it is at now. A message that asks about a size is told it, for that reply alone: a macro it names gives its own and its newest run's; else the newest picture's or video's, or each one the message names:

> [The newest, <MEDIA> by @<MACRO>, was made at <SIZE>.]

> [Sizes they were made at: <LIST>.]

  A picture of yours says the size its own settings say, or "says none".
- When you give numbers, such as "1920x1080", the model may write them. A size the generator cannot make runs at the nearest one it can, and the card says so:

> <ASKED> is not a size Forge's sliders take (<MIN> to <MAX>, in steps of <STEP>): it ran at <SIZE>.

> <ASKED> is not a size WanGP offers for this model: it ran at <SIZE>, the nearest.

- WanGP's nearest is found as WanGP finds it: the nearest group first, then the nearest shape, then the nearest area.
- A WanGP macro taken before WanGP said its sizes offers the model none. A size written anyway runs at the macro's own, and the card says:

> WanGP has not said which sizes @<NAME> can make: reinstall the bridge from the WanGP tab, then Retake snapshot on the macro. It ran at its own size.

- The line the model reads after a call says no size or seed (see *What a call looks like*). Lines that replies kept before said them; every prompt reads those lines without.

### Seeds

- Every run gets a new seed, drawn by Conversation+ from 0 to 999999999 and recorded, until a seed is fixed. Each picture and video keeps the seed it was made with: a batch's pictures one more each.
- Seed is ticked on every macro at first, so the model may fix one when you ask, such as "same seed", "seed 1234" or "the seed of @image.3", or to keep a picture's look. It writes, in its call:
  - `seed="same"`: the seed this macro's last run in this thread used;
  - `seed="@image.3"` or `seed="@video.2"`: the seed that picture or video was made with, where a macro here made it, or the one a picture you attached says;
  - or a number, such as `seed="1234"`: 0 to 4294967294 for a Forge macro, 0 to 999999999 for a WanGP macro.
- A fixed seed stays for every later run of that macro in this thread, until a call gives `seed="new"`. Another macro, and another thread, keep their own. A branch keeps the thread's fixed seeds; a deleted thread takes them away.
- `seed="new"` (or "random", or -1) goes back to a new seed each run in this thread, even where the macro keeps a seed of its own.
- Where the macro has not run in this thread, `seed="same"` draws a new seed and fixes it. The card says:

> seed="same": @<NAME> has not run in this conversation yet, so a new seed was drawn and fixed.

- A seed asked for that cannot be had becomes a new one for that run, and the card says why. A seed fixed before stays fixed:

> @<KIND>.<N> does not say the seed it was made with, so a new seed was drawn.

> seed <WORD> is not one it takes, so a new seed was drawn.

- A value that is not a seed at all is left out, and the run uses the seed it would have had:

> seed is a number, "same", "new", @image.N or @video.N, not <VALUE>.

> seed <VALUE> is not a whole number from -1 to <TOP>.

  TOP is 4294967294. -1, like "new", is a new seed.
- A macro keeps a seed when `@NAME.update` saved one. A WanGP macro also keeps the seed its snapshot holds, unless that seed is -1. A Forge macro's snapshot seed is never used. A seed fixed in this thread comes first.
- Untick Seed in the macro's **Settings** and its runs use the macro's own way again, whatever was fixed. Tick it again and the thread's fixed seed is back.
- The card's size line says "(fixed)" after a fixed seed; pointing at it says why, such as:

> Its seed is fixed in this conversation, until a call asks for seed="new"

- Only a message with the word "seed" in it is told the seeds in use, for that reply alone; a macro it names says its own in its guide:

> [Seeds now: <LIST>. Every other macro draws a new seed each run.]

> [Seeds now: no macro runs at a fixed seed in this conversation; every run draws a new one.]

- It is also told the seed each picture or video it names or carries was made with, or else the newest's:

> [Seeds they were made with: <LIST>.]

> [The newest, <MEDIA> by @<MACRO>, was made with seeds <LOW> to <HIGH>.]

- **Again** always draws a new seed: another take of the same prompt. The fixed seed stays fixed for the runs after it. **Re-roll prompt** keeps the seed the call asked for, the thread fixed or the macro keeps.

### Retake snapshot

**Retake snapshot**, in a macro's **Edit** form, takes the macro's own tab again as it is set now. The settings are replaced. The name, guide, prompt, size, LoRAs, literals and the ticks the new settings still have are kept. It is saved at once, and the sheet says:

> @<NAME>'s settings were taken again from <TAB> as it is now.

It is refused when the tab no longer matches the macro:

> @<NAME> runs on <TAB>; take its snapshot there.

> @<NAME> is a <FAMILY> macro, and the snapshot is of <OTHER>. Load <FAMILY> and take it again.

> @<NAME> makes <KIND>, and with ImageStitch <STATE> the tab makes something else. Set ImageStitch as the macro had it, or save the snapshot as a new macro.

Press it once on a macro whose settings line says:

> Saved before a macro kept its settings: take its snapshot again to see them, and to choose which the model may change.

### Macros…

**Macros…** opens a sheet titled **Macros**.

- Each row shows `@name`; its model, kind, "ImageStitch" when it uses it, and tab; its About; and extras: the reference setting, "Fixed prompt", the size (or "Its picture's shape at W×H's area"), the LoRAs, the literals and the settings the model may change.
- **Edit** opens the form on a sheet titled with the macro's name. **Save** saves, and **Cancel** asks first when something changed:

> Save your changes to @<NAME>?

**Keep editing**, **Discard** or **Save**.

- **Delete** asks:

> Delete @<NAME>? Replies that called it keep what it made.

**Keep it** or **Delete**. Then:

> @<NAME> is deleted.

- **New from** with **Txt2Img**, **Img2Img** and **WanGP** takes a new snapshot. **Done** closes the sheet.
- With no macros, the sheet says:

> No macros yet. A macro is a tab's settings -- the model, sampler, steps, everything -- kept under a name the model calls with @name. Make one with New from, or with Snapshot as macro in the Forge Assistant's ⋯ menu on the tab.

### Limits

| What | Limit |
|---|---|
| Macros | 100 |
| Name | 1 to 48 characters |
| About | 120 characters |
| Fixed prompt | 24,000 characters |
| Guide | 6,000 characters |
| Each literal | 2,000 characters |
| LoRAs in a macro | No limit |
| A LoRA's name | 200 characters |
| A LoRA's strength | -10 to 10 |
| A WanGP schedule | 1,000 characters |
| Size, each side | 64 to 4096 |
| Recommended sizes unticked | 200 |
| Settings an update saves | 40 |
| Settings in one call | 12 |
| Snapshots waiting | 8, for 30 minutes each |

### When saving a macro is refused

> A macro's name is lower-case letters, digits, dots, dashes and underscores, up to 48, starting with a letter or a digit.

> @<WORD> names the conversation's pictures and videos; choose another name.

The name starts with a reserved word such as `image` or `media`.

> There is already a macro called @<NAME>.

It is replaced only when you say so (see *Saving over a macro*).

> This macro cannot make that kind of thing.

> A fixed prompt is at most <N> characters.

> A fixed prompt needs its words.

> A size is two whole numbers from <MIN> to <MAX>.

> <SIZE> is not a size <WHERE>: the nearest is <SIZE>.

WHERE is "Forge's sliders take" or "WanGP offers for this model". A size the macro already has is kept as it is, even one off the sliders' steps today.

> Only a macro given a picture can take its shape from it.

> Each LoRA needs a name and a strength from -10 to 10.

That one is for a Forge macro. A WanGP macro's says:

> Each LoRA needs a name and a strength from -10 to 10 -- one number, or a schedule: 1;0.5 a strength per phase, 1,0.8,0.6 per step.

> Literals are for Forge's macros: WanGP is given its prompt as it is.

> A literal is at most <N> characters.

> There are <N> macros already. Delete one first.

> The snapshot holds no settings. Take it again.

> That model does not run there.

> A snapshot of that tab cannot make that kind of thing.

> That macro is gone.

> The macros file could not be read, so nothing was saved over it.

> The macros file could not be read, so nothing was changed.

The macros file is unreadable. Until it reads again, no macro is offered and nothing is written over it.

## How a macro is called

### What the model is told

In a Conversation+ thread, the model's system prompt gains a part about pictures and videos. It tells the model:

- nothing is made unless its reply calls a macro, and describing a picture in words makes nothing;
- how a call is written, with an example;
- each macro's note, one line made from it: name, kind, model, About, and "fixed prompt", an edit's picture count, or "needs a picture". The editor shows it under **About**;
- that a call changes a setting only where the macro's reference allows and you ask;
- to never invent a macro or call one that is not listed;
- when no macro fits, to say so and suggest **Snapshot as macro**;
- to ask for a picture rather than call a macro that needs one when none was given;
- that objects and added LoRAs exist (see their sections).

A macro's reference -- its guide, what it may change, its sizes, its seed -- is never in it. It goes with your message when it names the macro or a picture or video the macro made is in play, and as a chosen macro's call starts. **BBox**'s, a wildcard's and an object's rules go with the message too.

### The five ways

1. Name it. Type `@` and its name in your message: `@krea.portrait a fox asleep in the snow`. The macro runs. Its guide goes with your message, so the reply's call is written that way. If the reply does not call it, it runs anyway, with your words as its draft. Its card says:

> The reply did not call it, so it ran from your message<ENDING>

ENDING is ": your words were its draft." for a macro whose prompt the model writes, and a full stop alone for a fixed prompt.

2. Ask first. With **Ask first** on, a macro the model chose itself waits on its card for **Run**. A macro you named, or the pinned one, runs at once.
3. Plain words. Name no macro: "a fox in the snow, then make it wake up". The model chooses from your macros and calls as many as it needs, in order. Each call runs the prompt the reply wrote for it, so the calls run back to back.
4. A fixed prompt, named. When every macro your message names has a fixed prompt, no reply is written. The calls run at once.
5. Pin. **Pin** a macro under **⋯**. Every message that names no macro goes to it as if you had named it.

### What a call looks like

The model writes a call in its reply like this:

`<macro name="krea.portrait">A red fox asleep in fresh snow at dawn, soft light.</macro>`

- A fixed prompt: `<macro name="krea.poster"/>`.
- A macro that changes a picture names it: `<macro name="krea.edit" picture="@image.3">Make it night.</macro>`.
- A video from a frame: `first="@image.3"`, and it may end on `last="@image.4"`.
- A later call can use the picture an earlier call of the same reply made: `picture="@step.1"`.
- `@output.last` is the newest picture a macro made in this conversation.
- When your message carried a picture, every edit the reply calls edits it, whatever else the call names. "Three variants of this" makes three variants of your picture.
- A ticked setting goes in the call: `<macro name="krea.portrait" steps="40">a fox</macro>`.
- Calls written in other forms (other quotes, a call left open, a tool call, a reply inside JSON) are read and saved in this form.
- Every call in a reply runs, in the order written. There is no limit on the number of calls. A reply is bounded only by its reply tokens and by **Cancel**.
- When a job ends, a line is added after its call that the model reads from then on, such as "[@image.7 made by @krea.portrait]", "[@image.5 to @image.12 made by @krea.portrait with steps=40]", "[@krea.portrait made nothing]", "[@krea.portrait did not run: …]", "[@krea.portrait was cancelled]" or "[@krea.portrait was not run]".
- Calls and these lines are not read aloud.
- LLM Studio's Conversation tab shows the reply as the model wrote it, with its calls. The cards show in the room, the Forge Assistant's panel and the WanGP studio.

### The refine pass

A call the reply wrote with words runs them as written. The model writes the final prompt again by the macro's guide only for a call with no words, one the reply did not make, one the check chose, or words BBox needs as a layout ("Writing its prompt…").

- It takes up to 300 seconds and 4,096 tokens.
- If it does not fit the model's context, it is asked once more without the reply.
- If it fails, a draft the model wrote runs as written, and the card says:

> Its draft ran as written: <REASON>.

- Your own message never runs as a prompt. The card fails:

> Its prompt could not be written, so it was not run: <REASON>. Again tries it once more.

Reasons: "the conversation could not be read", "the model failed", "the model took too long", "the model wrote nothing".

### When the reply calls nothing: the check

When the reply calls no macro, and the choice was the model's (you named none and the thread pins none), the model is asked once more whether your message asked for something to be made now. The status line says:

> Checking whether to make something…

- The answer is held to a fixed form, up to 4,096 tokens, within 90 seconds. **Stop** ends it.
- If the model says nothing was asked, nothing more happens.
- If it names a macro, that macro is called at the end of the reply. It is written by its guide and waits under **Ask first**, and its card says:

> The reply called no macro, so the model was asked again and chose it.

- If it says no macro fits, a note shows under the reply (below).

### Notes under a reply that made nothing

When something was asked and nothing was made, the reply says why where its cards would be:

> Nothing was made: none of your macros makes what was asked. Snapshot as macro, in the Forge Assistant's ⋯ menu on Txt2Img, Img2Img or WanGP, makes one.

Make a macro of the kind you asked for.

> Nothing was made: @<NAME> needs a picture, and your message carries none.

The macro you named, or the pinned one, is a first frame to video. Attach, hold or name a picture. An edit runs without one.

> Nothing was made: the reply called no macro, and asking the model whether it should have did not work (<REASON>).

The check failed: "it took too long" or "the model failed". Ask again, or name the macro.

> Nothing was made: the reply called no macro, and the model's answer to whether it should have could not be read.

Ask again, or name the macro.

## The bar in detail

### Ask first

- It is a switch at the top of **⚙** Settings, for the open thread. With **Ask first** on, a macro the model chose itself, a fixed prompt included, waits on its card with the state "Waiting for Run".
- The card shows the draft prompt in a box you can change. A draft says: "A draft: Run writes it out by the macro's guide first. Change it and Run runs your words as they are." A fixed prompt says "A fixed prompt: it runs as it is." and its box cannot change.
- **Run**, or Ctrl+Enter in the box, runs it.
- **Not now** leaves it unrun. The model reads "[@NAME was not run]".
- A macro you named, and the pinned one, never wait.

### Pin

- **Pin** is a list: **None**, then every macro as `@name`.
- The pinned macro takes every message that names no macro, as if you had named it: it runs at once, never waiting for **Run**.
- A message that names a macro, or an `@object.info` file, goes to that one instead.
- If the pinned macro is a first frame to video and your message carries no picture, nothing is made, and the reply says so. A pinned edit runs without one.

### BBox

- With **BBox** on, a Krea 2 macro that makes a new image or an image edit (Reference to image included), and a MOSS-Image macro that makes a new image or a MOSS Ref, is called with a layout instead of plain words. MOSS-Image reads no layout for an image edit.
- The model writes the layout as one line: a description of the whole picture, what is behind, and a box for each person, thing or word that matters.
- Each box has a label (object, character or text), what is in it, and four whole numbers from 0 to 1000: left and right across the picture, top and bottom down it. A text box also has the exact words to show. Boxes may overlap.
- Every person must have a box of their own, numbered from the left, and a box for each of their parts in the picture: the head, the body (the torso, neck to hips), and each arm and leg, their own left and right. A part outside the picture or hidden has no box: a portrait cut at the chest has no leg boxes. The image model reads each part's box as that part of that person ("person 1's left arm: ...").
- At most 24 boxes are kept. A description is kept up to 1,600 characters. A box with no area, or one that says nothing about what is in it, is left out. With too many people for 24 boxes, the people nearest the front get their parts first.
- Krea 2 is given its Spatial Layout, as Txt2Img's layout editor writes it. MOSS-Image is given its own layout prompt, the boxes in the picture's pixels.
- For that run, Creative Mode, Spatial Layout and Neutralize are off, and so is Forge's "Remove Comments from Prompts".
- The macro's literals and the `@wildcard` lines for `.before` and `.after` go into the layout's description, word for word.
- A prompt that is not a layout runs as words, and the card says:

> Its prompt was not a layout, so it ran as words.

- A WanGP macro, and a MOSS-Image edit, are called with words as before.

### Batch: size × Reroll × Count

- **Batch** has three lists from 1 to 10: Batch size, **Reroll** and **Count**. Batch size is the pictures each Forge run makes together (more VRAM). A WanGP run makes one video, whatever the size.
- **Reroll** is how many times each call of a reply runs. The reply's words stay as they were. The calls run in passes: every call once with the prompt the reply wrote, then every call once more with its prompt written again, and so on. With three pictures asked for and Reroll 4, that is three pictures, then three more, four times: twelve in the reply's gallery.
- Each pass after the first writes every call's prompt in one go, from the reply's words up to its first call, with a new seed. The conversation is set aside for it and brought back after it, once a pass (see *How a re-roll keeps the conversation*). The next pass is written while the one before it is made.
- A fixed prompt runs once, and its card says: "Its macro always runs the prompt it was given, so Reroll ran it once."
- The count is how many replies each message of yours gets. Each reply is written from the conversation as it stood at your message: it never reads the replies before it, and it has a seed of its own, so the prompts it writes are fresh. Each reply runs its own calls, with **Reroll**'s passes. Count 3 and Reroll 2 is three replies, each with two runs of every call.
- The replies are versions of one reply, written one after another. The next is written while the last one's pictures are made. The conversation's window is moved only after the last of them.
- A reply that makes nothing is written again too. A Retry you press is one reply.
- **Again** on a card is one run, at the bar's Batch size as it is when pressed, with the prompt it ran and a new seed. **Re-roll prompt** is the bar's **Reroll** of runs, each with its prompt written again. **Run** under **Ask first** starts every pass of its card.
- A batch's pictures are numbered in a row: `@image.5` to `@image.12`. A card with several pictures shows them as a grid of small copies.

### Swiping between replies and branches

- Beside a message with more than one way on -- to the right of a reply, to the left of yours -- **‹**, its number ("1/3") and **›** are always shown, with nothing to tap first. They stay in view while you read down a long message. A swipe sideways on the message's words does the same as **‹ ›**; up and down still scrolls.
- The ways are the reply's versions, and what the conversation's other branches have in the message's place, such as your message sent again. Every branch lists them in the same order.
- The number opens **Branches** on that message.
- A version that later messages do not follow is made a branch when you turn to it: everything before it, and that version alone. The room goes there, and your next message goes on from it.
- A version another branch already goes on from opens that branch.
- The message you turned stays where it is on the screen while the other line is drawn under it.
- The room's thread list and the Gallery show a thread and its branches once: the one you are on, else the newest.

### Branches

**Branches**, under **⋯** with how many there are, opens a sheet titled **Branches** with the conversation as a tree. It is there while the conversation has more than one branch.

> Tap a message to see where it branches from.

- Each row is a stretch of messages that nothing parts from: its first message, and how many there are. The rows that go on from it are under it, one step in. The branch you are on is in the accent color, and its end says "You are here".
- A tap on a row opens it: "Branches from" and the message it goes on from, which is marked in the tree too, then its own words in full. The first row says "The start of the conversation".
- **Go to this message** opens that branch at that message.
- **Delete this branch** deletes a branch that no other shares, with everything written in it alone. It asks a second press. If you were on it, the room goes to the branch beside it.
- A version of a reply that nothing goes on from says "nothing written after it". A branch just made says:

> Nothing written here yet

### The strip

- The round button with four squares, in the row of the box you write in, beside **Aa**, shows or hides the strip, over the box and under **Jump to latest**. This browser keeps whether it shows.
- It holds every picture and video of the conversation and its branches, each once, however many there are, with what a stopped reply had already made. They follow the conversation on screen: what other branches made at a message comes before what is shown here at it, so the last picture of the last reply on screen is the last in the strip. While any branch is still making something, the strip looks again every few seconds. A small number marks each of your messages before what came of it; pointing at the number shows the message's first words.
- A tap shows one full screen, moving through all of them. **Go to message** leaves full screen and goes to the reply that made it, that version shown: in the conversation on screen when it is there, else in the branch it was made in.
- A hold, or a right click, attaches it to your message, as on a card.

## The cards

Each macro a reply calls has a card under the reply, in the room, the Forge Assistant's panel and the WanGP studio.

### What a card shows

- The head: `@name`, its model and kind ("Krea 2 · New image", "MOSS-Image · Reference to image · ImageStitch"), the batch, and its state.
- The states: "Waiting for Run", "Queued", "Writing its prompt…", "Running…", "Done", "Failed", "Cancelled", "Not run", "Not started".
- What it made: pictures, or a video that plays in the card. No words are written under them. Point at one to see its number, such as `@image.3`.
- Notes: what changed, LoRAs added in this conversation, why it ran as it did, and its error.
- The buttons for its state.

The page asks for the cards every 2 seconds while they are on screen. A card for a job not found yet shows "Starting…" for three asks, then "No longer kept". The newest 2,000 jobs are in one file, each older one in its own.

### The buttons

- **Run**: runs a card waiting for it.
- **Not now**: leaves it unrun. The model is told so.
- **Cancel**: stops it. One waiting is not run. One writing its prompt or running is stopped where it is ("Stopping…"): Forge's run is interrupted, and WanGP is asked to stop that one task -- taken out of its queue if WanGP has not begun it, stopped where it is if WanGP is making it. Nothing else in WanGP's queue is touched.
- **Again**: runs it once more with the prompt it ran, on the same card. It keeps the wildcard lines it had, uses the bar's Batch size now, and keeps only the setting changes the macro still allows. It is one run, whatever **Reroll** says.
- When the message a reply answers carried pictures, **Again** and **Re-roll prompt** on an edit edit the first of them, as its first run did -- never the newest picture a macro made since. A card a branch copied runs again in the branch.
- **LoRAs**: on a finished Forge card, opens the Lora Viewer on what its macro runs with here (see *@lora.compare*).
- **Re-roll prompt**: writes the prompt again from the same place in the conversation, with a new seed, and runs it, as many times as the bar's **Reroll** says. It is not offered for a fixed prompt. It draws new wildcard lines and follows **BBox** as it is now. The conversation's memory is kept on the RAM disk for that moment and put back after it, in seconds; it is read again only when it could not be kept (see *Waiting lines* and *How a re-roll keeps the conversation*). The card says:

> Its prompt was re-rolled: written again with a new seed.

### Stopping

While the model writes for the open thread -- its reply, the check and the description after it, or a card's prompt -- **Send** is the breaker:

- **Stop** stops the reply, and presses **Cancel** on every card whose prompt is being written.
- **Stop & send**, while the box holds words or a picture, does the same, then sends your message on the thread you typed it in.
- **Stopping…** shows from the press until the model has stopped. If it has not stopped in 20 seconds, the button comes back:

> The model has not stopped yet, so your message is still in the box. Press Stop & send again.

> The model has not stopped yet. Press Stop again.

- A message that cannot go yet, such as a picture still uploading, stays in the box:

> The model stopped. Your message is still in the box: press Send when it is ready.

- Enter never stops the model. It sends once the model has stopped.

Every card being made or waiting has its queue's breaker beside **Cancel**: **Stop all images** on a Forge macro's card, **Stop all videos** on a WanGP macro's. It cancels every Conversation+ job of that queue, in every thread: the waiting ones first, so none starts as the running one stops, then the one writing its prompt or running. A card waiting for **Run** is left, and so is the other queue. Forge is interrupted only while it is making that job, never your own Generate; WanGP stops only that task. The line says how many were stopped, such as "Stopped 2 images.", or:

> Nothing was waiting in the <QUEUE> queue.

> The <QUEUE> queue could not be stopped.

A run stopped before it made anything leaves a soft square tile where its picture would have been, with a quiet stop mark. It says "Cancelled" only to a pointer resting on it; in the gallery, "Run 2 · Cancelled".

### Progress

- A Forge run shows a bar and its share, such as "40% · about 12 s left". There is no live preview.
- Each waiting frame shows its own run's share over a bar along its foot: 0% while the run waits or its prompt is written, 100% while its picture loads. The share never goes back. A WanGP run that reports no steps shows a moving bar.
- A WanGP run shows its status: "In WanGP's queue", "WanGP is making it…" or WanGP's own stage. While WanGP makes it, the card shows the step, the phase, the share of the whole video and the time: "Step 4 of 8 · First pass of 2 · 22% · 0:42, about 1:03 left". The share is an estimate. It only grows, and stays at 99% or less until the video is there. The steps need Mini Paint NEO's bridge 1.22.0 or newer. An older bridge shows the status words alone.
- While a re-roll writes its prompt, the card says "Re-rolling its prompt: setting the conversation aside, reading it up to this call…", then "Re-rolling its prompt: writing it again…".
- A Forge run says "Running in Forge…", then "Keeping N pictures…" while it saves them.

### Notes on a card

- "Changed:" and the settings changed, such as "Changed: steps 40". The size and the seed are not among them.
- The size and seed line: the size it made, its shape and its seed, such as "1344×768 · 16:9 · seed 2210483", or "seeds 2210483–2210486" for a batch. "(fixed)" follows a fixed seed.
- "LoRAs from this conversation:" and the LoRAs added by `@forge.lora`, such as "LoRAs from this conversation: realism.safetensors -0.5". "LoRAs chosen in this conversation:" and the LoRAs chosen with `@lora.compare` or the Lora Viewer.
- "Its prompt", or "Its fixed prompt", folded: the prompt as it ran.
- A setting the model may not change, or a wrong value, is said at most three times a card:

> @<NAME> does not let the model change <SETTING>: it ran as the macro has it.

> <SETTING> is on or off, not <VALUE>.

> <SETTING> is a number, not <VALUE>.

> <SETTING> is a whole number, not <VALUE>.

> <SETTING> <VALUE> is not <RANGE>.

> <SETTING> <VALUE> is not one of its choices.

> size is two numbers, as 1024x768, not <VALUE>.

> size <W>x<H> is not <MIN> to <MAX> a side.

> <SETTING> is the macro's own and does not change.

The value is shown in quotes. A wrong value is followed by:

> <SENTENCE> It ran as the macro has it.

### Errors on a card

A card that failed or did not start says why:

> The reply reached its length limit before this call was finished, so it was not run. Raise Reply length in ⚙ Settings, then Retry the reply.

The reply ran out of length inside its call, which never runs. The card says "Not started".

> The conversation filled the model's context (<TOKENS> tokens) before this call was finished, so it was not run. Raise the context in LLM Studio → Setup, then Retry the reply.

The conversation left the reply too little room. **Reply length** does not help.

> The conversation filled the model's context (<TOKENS> tokens) before the reply was finished. Raise the context in LLM Studio → Setup, then Retry the reply.

Said where the cards would be, when nothing was called yet.

> The model reached its length limit (<TOKENS> tokens) while writing this prompt, so it was not run.

The refine pass or **Re-roll prompt** ran out of length (4,096 tokens).

> The conversation filled the model's context (<TOKENS> tokens) while the model was writing this prompt, so it was not run. Raise the context in LLM Studio → Setup.

> @<NAME> needs a picture, and none was given or named.

A first frame to video with no picture. A call that names no picture is given the first picture of your latest message that carries one; if that message carried a video, it is given none. An edit never says this: it runs without a picture.

> There is no @image.<N> in this conversation.

> No macro has made a picture in this conversation yet.

The call named `@output.last` before any macro made a picture.

> <REFERENCE> names no earlier call of this reply.

> step <N> did not make its picture.

A call used an earlier call's picture, and that call made none.

> <REFERENCE> is no longer on disk.

> <REFERENCE> could not be read.

> The macro @<NAME> is gone.

> There is no macro called @<NAME>.

> No prompt was written for it.

> Generate on <TAB> was not found when LLM Studio was built, so a macro cannot run there. Restart Forge.

> Its settings could not be laid out for Generate (<ERROR>). Take its snapshot again: Macros…, Edit, Retake snapshot.

> Its snapshot does not hold Generate's own settings: it was taken before Conversation+ could tell Forge's Generate from another extension's event on the same button. Take it again with the tab set up as you want it: Macros…, Edit, Retake snapshot.

> On the Settings page, <SETTING> leaves ImageStitch's picture unread. Set it, then Macros…, Edit, Retake snapshot, so the macro keeps it.

> Forge did not finish the picture.

> Forge was restarted before it finished.

> Mini Paint NEO's WanGP is not here, or is older than Conversation+ needs. Update Mini Paint NEO and start WanGP.

> WanGP did not take the job.

WanGP's own check may refuse the job in its own words instead.

> WanGP did not make the video.

> WanGP's queue no longer has the job.

> WanGP had not finished after four hours.

> WanGP finished without a file.

### When a button is refused

> That job is not waiting for Run.

> That job has not finished.

> That job is gone.

> The reply that made it is gone.

> A reply is being written in this conversation. Press again when it is done.

> @<NAME> always runs the prompt it was given: there is no prompt to re-roll.

> Its prompt could not be re-rolled: the reply that made it is gone.

> Its prompt could not be re-rolled: the conversation could not be read.

> Its prompt could not be re-rolled: the model wrote nothing.

### A reply's gallery

A reply has one card, whatever its macros made. Along its top is its gallery: every picture and video of every call, in the order the reply wrote its calls, then the runs made after -- **Again**, **Re-roll prompt**, the Reroll's passes -- at the right end.

- The reply's bubble is there from Send, three dots until its first word. Retry leaves the version on screen until the new one's first word.
- As soon as the reply names a macro, the gallery has a frame for each picture that call will make (the bar's Batch size), at the picture's shape, saying "Waiting for image…" or "Waiting for video…". Only that reply's own picture fills the frame, never one from an earlier reply or version, and the frame stays until the picture has loaded. Frames are only added and filled, never drawn again or taken out.
- A video is a small copy of its first frame with ▶. A tap plays it there and again pauses it. It loads only when you play it, show it full screen or save it. With no first frame, ▶ alone still plays it.
- A tap on a picture or video selects it. The card under the gallery is the selected picture's run: its macro, its status, **Its prompt**, its size and seed line, and its buttons. Until you tap one, the selection follows the run being made. Again and Re-roll prompt hand it back to the run being made.
- **Stop all images** (or videos) stays on the card while any run of the reply is still to be made, whichever is selected.
- The card's macro, status, prompt and buttons show with the reply's own buttons: a tap on the reply, or its card but for a picture, button or slider, toggles both. The WanGP studio's newest reply shows them always, as does a card waiting for **Run**.
- The slider under the gallery sets its pictures' height, 64 to 720 pixels (at most 80% of the conversation), 240 to start; this browser keeps it. Each is whole in a square cell, with bars. A lone picture is that tall. A scrubber under the gallery moves along it, as do a swipe, a left-button mouse drag (held still, the press attaches) and a sideways wheel; an upright wheel scrolls the conversation.
- The selected picture has a short bar under it. A run that made nothing says "Nothing made" and why.
- Nothing that starts or comes scrolls the gallery: each picture fills its own place. It opens on the selected run, a reply being written on its first. A tap on a picture cut by its edge, Again and Re-roll prompt bring their run into view. A mark on the scrubber says where the selected run is while it is out of view; a press on it goes there.
- **Two rows**, among the reply's buttons, lays every reply's gallery out in two rows, down each column and then along; **One row** goes back. This browser keeps it. One slider and one scrubber move both rows, and together they are at most 80% of the window. A gallery of one picture stays one row.
- A call is set up as soon as its macro is named: its place in the queue taken, its pictures and size read. It says "Its prompt is being written…" until its call closes, then starts. This needs the language model on another card than Forge, or **Side by side**. A call that cannot start before the reply is saved is passed over, and the ones after it start: a video, a call waiting for **Run**, or plain words where BBox wants a layout. One that takes another call's picture, and `@edit`, `@mask`, `@upscale` and `@concatenate`, hold the ones after them.

### Another thread's work waits

- A message sent in one Conversation+ thread pauses every other one. A reply being written there stops where it is and keeps its words: "Paused: a message in another conversation goes first. It goes on when you open this one." Its pictures waiting in the queue wait: "Waiting: a message in another conversation goes first". The picture being drawn finishes. Its Count, its prompts written ahead and its Reroll's passes wait too.
- Opening that thread again, in the room, the Forge Assistant's panel or the WanGP studio, lets it all go on: the reply from the words it had ("Going on from where it stopped…"), the pictures where the queue left them.
- Of what is not paused, the queue makes the thread on screen's pictures first.
- Only looking at another thread pauses nothing.

### The two saves

Over each picture or video a card made:

- **⬇ Download** saves it to the browser's downloads, as `macro-job-1.png` (the macro's name, the job and the picture's number). The button says "✓ Downloading".
- It says **⬇ Folder** when Settings → **Model Chain: Gallery Quadrant** → **Where the top-left zone saves the picture** is **A folder on this machine**. It then saves into **That folder**, never over another file. The button says "✓ Saved".
- **💾 Save** saves a picture the way Forge's Save button does, into Forge's Save folder. Pictures only.
- On a tile of a batch, only the glyph shows.

> The gallery's top-left zone saves to the browser's downloads (Settings → Model Chain: Gallery Quadrant). Reload the page if you changed it.

> Forge's Save keeps pictures. Save a video with ⬇.

> Forge's Save has no folder: Settings → Paths for saving names it.

> It has not loaded yet, so there is nothing to download.

> That is no longer here.

Forge also saves every picture a Forge macro makes, as Generate does.

### Full screen

- It opens on a lighter copy of the picture, the same to the eye, up to 2560 pixels a side, so it opens fast from another device. Zoom in and the original replaces it. Downloads and saves are always the original.
- Those copies load before anything is opened: the pictures on screen first, then outward from where you are, one by one. The browser keeps up to 500 MB of them, the nearest. After a scroll it waits until you have been still for 2 seconds. Opening another conversation lets them go.
- The picture opened loads first. Then, one by one, the next, the one before, and so on outward. A turning ring at the top left says how much of the picture is here, and then, fainter, of the 5 on each side.
- An opening that takes a second or more writes one line in the log, with where the time went.
- One video loads at a time. Any other is its first frame until it is played or moved to.
- In the conversation, pictures load as small copies, the ones on screen first, no further than two screens above and below. The same ring and percentage show at its top left meanwhile.
- Double tap a picture or a video to see it full screen: two taps within 300 milliseconds and 32 pixels. A double tap anywhere in full screen, or Escape, leaves.
- Over a picture are the Gallery Quadrant's five tap zones, as over Txt2Img's gallery: the top half in thirds -- **⬇ Download** (or **⬇ Folder**, as its setting says), **✕ Back** to the conversation, **💾 Save** (Forge's Save) -- and the bottom in halves, **◀ Previous** and **Next ▶**. Their words show for half a second when the first picture shows. A tap acts once 300 milliseconds have passed with no second tap, and draws nothing over the picture, and neither does the mouse. Two quick taps leave instead, on any zone. At either end a tap does nothing. Forge's Save of a picture of yours says why not; **⬇** downloads it instead. ‹ › and ✕ are not shown over a picture.
- The zones always cover the whole view, however wide the window. There is nothing to drag.
- The ← and → keys (a remote's Left and Right), or a swipe of 48 pixels, move through every picture and video of the conversation on screen, in order, the reply being written included: this branch alone, with a picture you shared more than once in each of its places. Opened from the strip or the Gallery, full screen moves through all of theirs, other branches' too. A swipe never presses a zone. The corner says where you are, such as "3 of 17".
- What is made while full screen shows joins its end. The corner says how many you have not been to, such as "1 new ›": a press goes to the newest. When a new version of the reply takes its place, by Count or Retry, the picture you are on stays until you leave it, and the new ones come after it.
- A video has no zones: a tap plays or pauses it, a double tap or **✕** leaves, and **‹** and **›** on the screen move.
- The mouse wheel, a pinch or a remote desktop's two fingers zoom a picture or a video, up to eight times, around where they begin, and it holds where they stop. Zoomed in, drag or flick it around; a drag then never moves to another. The next one shows whole. The wheel over a video's bar zooms nothing.
- A tap, then straight away a drag down zooms in and a drag up zooms out, by the drag's length, around where it was pressed; it holds where it is let go. The tap before it presses no zone and pauses no video, and it is no double tap.
- On a video: a tap plays or pauses, Space or K plays or pauses, M mutes, and Shift with ← or → jumps five seconds. The bar has play, the time, a scrubber and the sound. The scrubber shows a near frame while held and lands exactly where let go.
- **Hide controls** puts the video's bar away, and **Show controls** brings it back. The choice is kept by this browser.
- Full screen fills the browser's window as it opens, and asks the browser for nothing. The corner's **⛶** takes the browser's own full screen too, over its tabs and address bar; pressed again, it gives that back and the picture stays. This browser keeps the choice: with it on, the picture shows first and the browser's full screen follows. Some browsers and screens take seconds over it.
- In focus mode the page has the whole screen already: full screen covers it, there is no ⛶, and leaving by a double tap keeps focus mode's. Escape there ends both.

### Hold to attach

- Hold a picture or a video for half a second, or right-click it (in full screen only a hold), to attach it to your next message. This works on a card, in the reply's gallery, in full screen and on a picture of yours. It gets an outline, and the line says. In full screen the outline is around the picture for a moment as you attach it, then goes by itself. Taking it off draws a thinner, soft red outline for a moment instead. Opening one that is attached already draws nothing around it.

> <REFERENCE> is attached to your next message.

- Hold it again to take it off:

> <REFERENCE> is no longer attached to your next message.

- It goes by its number, and the server sends its own copy.
- Holding a video while pictures are attached, or a picture while a video is attached, asks first:

> Replace what is already attached to this message?

> Replace the video already attached to this message?

- A ninth picture is refused:

> A message carries at most 8 pictures.

## Pictures and videos in your messages

### Numbers

- Every picture in a Conversation+ thread has a number, `@image.3`: yours and those a macro made, counted together. Videos are counted apart: `@video.2`.
- Numbers start at 1 in each thread, and a picture keeps its number for the life of the thread.
- A message of yours that carries pictures shows the model their numbers before its words, such as "[@image.3] [@image.4] your words".
- Every thread keeps each picture you send whole, as you attached it: that is the picture you see, in the chat, the Gallery and full screen. The model is shown a smaller copy, at **Picture detail the model sees** in Setup: **Standard (640)**, at most 640 pixels on its longest side; **High (1 MP)**, at most a megapixel with its shape kept, never enlarged; or **Automatic**, High on an NVIDIA card and Standard on the Intel GPU or the processor. A video's frames stay at 640.

### Attaching

A message carries up to 8 pictures, or one video alone.

- The paperclip picks one or several pictures, or one video. A video opens the trimmer.
- A hold on a picture or video in the chat attaches it (see *Hold to attach*).
- A name attaches: `@image.3` in your words sends that picture with the message. Several names send several. A picture already attached by a hold is not sent twice.
- A paste of pictures or a video attaches them (see *Pasting*), and so does Mini Paint NEO's Clipboard (see *From the Clipboard*).
- The order is: uploads first, then holds, then pictures your words name, then pictures of your objects.
- `@video.2` attaches that video only when the message carries nothing else and that is the first name in it. A video named after anything else is words alone.
- What is attached is one row of small pictures over the box, each with a **✕** that takes it off. Its title is its name and the prompt a macro made it from.
- `@image` and `@video` names work in every thread. In a Conversation+ thread, a picture a macro made brings its prompt along (below).

### The @ list of pictures and videos

Typing `@media`, `@image` or `@video` opens a list of this thread's pictures and videos (`@image` lists pictures, `@video` videos, `@media` both).

- The oldest is at the top and the newest at the bottom, under the ones this thread's last 50 messages named most: the most named is the very bottom, and the list opens on it (see *The @ list's history*). It shows up to 40, the newest, and any older one named lately.
- Typing digits after the dot, such as `@image.1`, narrows it to numbers that start with them.
- **List** shows a row each with what it is. **Grid** shows pictures, with a scrubber down the side.
- Each row shows its small copy (a video's first frame with ▶), its name, and "Your picture", "Your video" or "Made by @krea.cat". A video also shows its length and part, and "described" or "not shown yet".
- A press or Enter adds one and keeps the list open, ticked. A second press takes it back out. ↑ and ↓ move, and Escape closes.
- **Watch again** (**Again** in the grid) on a described video adds `.again` (see *Videos*).
- **Info** on any row adds `.info`: its settings instead of the picture or video (see *@image.N.info and @video.N.info*). A second press takes it back out.
- **Video descriptions…** at the list's foot opens the description library. It is not shown under `@image`.
- When there is nothing to list, it says "This conversation has no picture or video yet.", "This conversation has no picture yet.", "This conversation has no video yet." or "None with that number."

In the room, `@` alone first lists your macros and `@output.last`; the pictures and videos are listed under `@image`, `@video` and `@media`, as above. The room's list shows up to 8 rows at a time, drawn with the likeliest at the bottom, nearest the box, where ↑ and ↓ start.

### The @ list's history

- What the @ lists offer first is what your last 50 Conversation+ messages used, kept on the server, so every browser of yours sees the same.
- Tools count across every conversation: your macros and their `.update` and `.new`, `@deepvision` and its tools, `@token`, `@upscale`, `@edit`, `@mask`, `@concatenate`, `@wildcard.NAME`, `@forge.lora.NAME` and `@object.FILE`. Pictures and videos count in their own thread: `@image.N` and `@video.N` (with `.again` or `.info` too).
- A name's place is how often it is in those 50, the latest use breaking a tie. One not used lately keeps the list's own order above them.
- A thread's list goes with it when it is deleted, and a branch keeps a copy. An ordinary thread keeps nothing.
- **Clear @ history**, under **The @ list** in **⚙** Settings, erases every list. It asks "Clear it? Press again" first, then says:

> The @ history is cleared.

### Pictures only with their message, and their notes

How many of a thread's pictures go with each message is the thread's **Pictures the model sees**, in the Conversation menu (and the Forge Assistant's ⋯ → Pictures):

- **Only with its message** is the default. The reply to a message sees every picture that message carries, up to 8. After that reply, the model is asked to write a note of each, in its own words; from the next message on, each picture is its note in the picture's place. The status line says:

> Noting the pictures…

- A picture it already has a note of, attached again in the same conversation, is not noted again.
- **The last one** sends the thread's newest picture with every message. **Every one** sends every picture in view.
- Setup's *Show the model every picture* on makes **Every one** the default instead.

A note belongs to the picture and the character. A picture uploaded with the paperclip, pasted or dropped into another conversation starts with no note there and gets one of its own, even when the same file was noted in an earlier one. Uploaded again into the same conversation, or a branch of it, it keeps the note it has. A picture a macro made keeps its notes in every thread. In a prompt, a note goes in its picture's place, after "`@image.3` was shown here.":

> What you noted:

or, when there is none:

> You kept no note of it.

**Picture notes…** at the foot of the `@image` list, and **Picture notes** in the Conversation menu's More, opens every note: its first words, then each finding `@deepvision` added, dated. **Edit** changes the first words, **Take out** removes one finding, and **Delete** removes the note.

## @deepvision: looking closer

`@deepvision` anywhere in a message has the model look closer at a picture before it answers. It works only in a Conversation+ thread; anywhere else it is a word.

- The pictures it may look at: the pictures the message carries, then every `@image.N` or `@video.N` it names, else the thread's 6 newest, each with its note.
- The tools: `zoom` enlarges a box of one picture; `scan` cuts the whole picture into parts and shows each in full detail; `compare` shows two pictures, or the same box of each, side by side; `colors` measures the colours of a picture or a box and names them; `frame` takes one frame of a video at a time in it. A box is four whole numbers from 0 to 1000.
- How it chooses: once, in a fixed JSON form, it names every look it wants, or none. They are made together, from the picture as you attached it. Only you or a recipe can ask for a scan.
- Naming a tool: `@deepvision.zoom`, `@deepvision.scan`, `@deepvision.compare`, `@deepvision.colors` (or `@deepvision.colours`) and `@deepvision.frame` offer that tool alone.
- Recipes: `@deepvision.check` looks for what went wrong in a made picture: hands and fingers, faces and eyes, words and letters, edges. `@deepvision.layout` writes a BBox layout, asked on its own in a fixed JSON form: where each thing is, how big, and what is behind it. The layout is never in the reply: it is kept in the picture's note as a finding that starts "Layout:", and the reply describes the picture in plain words, as your character. The layout is always written into the note. The thread's **BBox** decides whether a picture is made from it. With **BBox** on: when your message names a macro that takes a layout (Krea 2's, MOSS-Image's new image), the layout keeps from each picture what your message asks for -- the arrangement of one, the character of another -- and that macro runs it as written; when it names none, the model is first asked, in a fixed JSON form, whether your message asks for a picture to be made, and with which of your macros that take a layout. It may choose none: then nothing is made. The reply says so in a few words. Its card says:

> The reply did not call it, so it ran from the layout deep vision wrote.

With **BBox** off, nothing is made from the layout: a macro your message names runs from your words, as without `@deepvision`.
- How many looks: 4 a message on an NVIDIA card, 2 on the Intel GPU, 1 on the processor. Four minutes at most, then it replies.
- What you see: nothing of what it looked at. The status line says:

> Deep vision: choosing where to look…

> Deep vision: zooming in…

> Deep vision: working out the new pose…

> Deep vision: choosing a macro…

> Deep vision: writing the layout…

> Deep vision: answering…

- What is kept: once the reply is shown, it writes what each look showed into that picture's note as a finding, and every later prompt has it in the message that asked: "Looking closer at `@image.3`, you found: …". A picture a macro made keeps no finding.
- A model that reads no pictures, or a message with no picture to look at, is answered without a closer look.
- `deepvision` is no macro's name.

### Enhanced deep vision: pose and depth

One switch in **⚙** Settings, **Enhanced deep vision**, for every Conversation+ thread, off until you turn it on. Off, `@deepvision` is exactly as above.

- **Set up** is one press. It downloads OpenVINO, NumPy and three models -- a person detector, RTMPose-m for the body, and Depth Anything V2 Small -- about 330 MB, once. Every file is checked, and a model is run on this machine before anything is replaced. Then the switch turns on. Settings can be closed while it installs; the switch pressed before then is the same press. A failure says why; pressed again, it fetches only what it lacked. Installed, **Install again** and **Remove** (pressed twice) are there too; removing turns it off and keeps what was found.
- Where it runs: the Intel GPU, or the processor while the language model is on the Intel GPU or a model will not run there. The NVIDIA cards are never used.
- On, every `@deepvision` and `@deepvision.layout` first works out each person's pose and the picture's depth, and keeps both in the picture's note as findings. The pose is head direction, body, arms and legs, people numbered left to right, left and right each person's own. The depth is a map of regions covering the whole frame, 0 to 1, 1 nearest. Coordinates are 0 to 1000 across and down.
- `@deepvision.pose`, `@deepvision.depth` and `@deepvision.spatial` work them out again and bring the note up to date; `spatial` adds each person in 3D.
- `@deepvision.rotate` gives a person of the picture a new pose in 3D: facing, lean, head, each arm and leg, or the camera. Nothing else does. Its answer or prompt keeps to the result, and so do later prompts and `@deepvision.layout`, until `@deepvision.pose` brings back the picture's own. The picture must have a person in it.
- While it is off these are plain `@deepvision`, and the status line says *Enhanced deep vision is off*. `@deepvision.layout`'s people boxes are the people found.
- **Depth map detail**: Compact (the default, about 400 tokens), Standard (about 1,100) or Detailed (about 3,400) -- how much of the map a note keeps.
- A newer pose or map replaces the older one in the note of that thread; the older says it was superseded.
- **Spatial**, on a row of **Picture notes…**, shows the pose drawn over the picture, the depth (nearer is lighter), the map as an SVG with **Export SVG**, the raw numbers, and the 3D skeleton: drag it or use the arrow keys to turn it, Home to face it. **Refresh from the active pose** lifts it again. Every pose, depth, map and version is listed; tick two of one kind to **Compare** them, and **Make active** the one you want. The note gets it with the next reply in a thread that shows the picture. **Try again at other settings** makes ×1, ×5 or ×10 more poses or ×1 or ×2 depths, each at a setting not yet tried, shown as they come; **Cancel** stops after the one being made. None is made active by itself.
- Off, the findings stay in the notes and the Spatial view, but no prompt carries them, and the Spatial view only shows.

### A picture a macro made brings its prompt

When a picture or video a macro made goes with your message (named, held or attached), the prompt the model wrote for it goes too: "[@image.3 was made by @krea.cat from this prompt: …]". It never includes the macro's literals. An edit that changes the picture takes that prompt with it, and a branch keeps it. Under your picture, a fold "Made by @krea.cat" holds that prompt.

### Pictures named in words

Your words name a thread's pictures and videos as `@image.N` does, in a Conversation+ thread:

- Whose: *my*, *mine*, *attachment*, *that I sent*, *of mine* -- what your messages carried (a made picture you attached is yours in that message). *Your*, *result*, *output*, *that you made*, *of yours* -- what the macros made. Neither: both, in the conversation's order.
- What: *image*, *picture*, *photo* are pictures; *video*, *clip* are videos; *media* is either.
- Which: *last* (*latest*, *newest*, *previous*), *second to last* and *last 3* count back through the conversation. *First*, *second* and a plural with no number (*my last images*) read inside the newest message that has them. They join: *the first and the last image*.
- By message: *2 messages ago* (yours and the replies both count: *1 message ago* is the last reply), *my last message*, *your last reply*, *the previous message*. The words beside it read inside that message; *the images from my last message* is every one there.
- Each: *each of them*, *each image*, *one by one*, *separately* -- one call for each picture.

What the message carries is its own: *last* never means it. The model is told what your words named, before the notes -- each phrase in quotation marks and the pictures it names, or that it names nothing in this conversation:

> [In this message <WHAT EACH PHRASE NAMES>.]

It gets each named picture's whole note and findings, and the prompt a macro made it from. The picture itself is not sent again and no note is written again. An edit is handed your message's pictures, then the named ones.

A message that names nothing -- no attachment, no `@image.N`, no such words -- is offered two sets: what the last reply made, if you are pleased with it, and what the last request worked from, if not:

> [No picture is named. If the user is pleased with your last result, work from what it made: <REFERENCE>, <HOW>. If not, work again from <REFERENCE>, <HOW>. A call that names no picture is <GIVEN>.]

The model judges which from your words and names its choice in its call. A call that names no picture is given the second set. What the last request worked from is your last attachments, however many tries since, until a result is taken further; then *try again* goes back to that result. Results are each a call of their own; your attachments go together, up to what the macro reads. After two replies that made nothing, a message offers nothing. The card says which set it used:

> It worked from your last result: <REFERENCE>.

> It worked again from <REFERENCE>.

> Its call named no picture, so it worked again from <REFERENCE>.

### When an attachment is refused

> A message carries at most 8 pictures.

> A video goes alone in its message: send the pictures in another one.

> There is no <REFERENCE> in this conversation. Type @<KIND> to choose one.

> <REFERENCE> is no longer on disk.

> The model running has no vision projector, so the attached image cannot be sent to it. Choose one in Setup, or remove the image.

> Attach this image again.

The upload expired. Attach it again.

> That picture is still being prepared.

Wait for the upload to finish.

> Write a message first.

## Videos

### From the Clipboard

Mini Paint NEO's Clipboard sends a picture here too: select it there, open its Send menu and choose **Conversation+**, its last choice. It is listed only while LLM Studio's Conversation+ is on the page.

- LLM Studio's tab opens on Conversation+, and the picture is attached to the message you are writing, as the paperclip attaches one: beside what the message already carries, with its own **✕**.
- It goes as the file it is, so the settings it was made with go too, and `@object.info.attach` can read them.
- With no Conversation+ thread for the character yet, a new one is started for it. From Learn's conversation, the room first goes back to the thread it came from.
- The room's line says where it came from. When it cannot be attached, the room's line and the Clipboard both say why:

> Choose who you are talking to in LLM Studio's Conversation, then send it again.

> Conversation+ is on no thread it can write in. Start one with New thread, then send it again.

> Conversation+ did not open in time. Open it, then send it again.

### Attaching a video and the trimmer

- Attach a video with the paperclip, or paste it. A sheet titled "The part of the video to show the model" opens: the trimmer.
- Choose the part the model sees: from 1 second to 1 minute. It starts on the first 20 seconds, or the whole of a shorter video.
- Drag the two handles, or use the arrow keys on them. **Play the part** plays it (**Pause** stops it).
- The cost line says what the part costs, such as "20 s · 40 frames · about 4,522 tokens of the conversation". For a model shown the frames as pictures, it says "frames as pictures".
- **Use** (shown as "Use 20 s") cuts the clip and attaches it. **Cancel** drops it.
- While it works, it says "Sending the video… 40%" and "Cutting the clip…".
- An upload is up to 1 gigabyte. Up to 3 videos wait to be cut at once, the oldest dropped first. A video not cut, or a clip not sent, is kept for a day.
- The clip is two frames a second, sized the way the model reads it.
- In the WanGP studio, **Video…** offers the video WanGP's gallery shows.

### Seen once, then described

- The model is shown a video once: with the reply to the message that carried it (written, retried, continued or sent again).
- Right after that reply, the model writes down what it saw, in your character's voice. The status line says:

> Describing the video…

It takes up to three minutes, and **Stop** ends it.
- Every later prompt carries that description in the video's place, not the video.
- A video is never part of a thread's "last picture" or "every picture".
- A description belongs to a part of a video and a character. The same file, attached again, named from WanGP's folder or attached in another thread, is the same video. Another part of it is another video.
- When you attach a video this character has already described, the description is sent in its place. The trimmer then says:

> Already described by <CHARACTER>: what was written down is sent in the video's place.

### Watching it again

- **Watch it again** in the trimmer has the model watch the part again and write over what was written. The trimmer then says:

> <CHARACTER> watches this part again, and writes down what it sees over what was written.

- `@video.2.again` in a message does the same for a video of the thread.

### What the character saw

- Under the reply, a fold titled "What", the character's name and "saw" holds the description, with the part of the video, and "edited" once you changed it.
- **Edit** opens it on the pop-over. **Delete** needs a second press within 4 seconds (**Delete? Press again**). A deleted description makes the model watch the video again the next time it is attached.
- **Video descriptions…** opens the library, titled **Video descriptions**: every description, by character (**All characters** shows them all), with **Edit** and **Delete**. A description is kept up to 12,000 characters.

### A video a macro made

Naming a video a macro made, `@video.3`, sends its first 20 seconds as a clip. It is cut the first time it is named.

### A model that cannot read video

- A model that reads pictures but not video is sent the clip's frames as pictures: every frame of a clip of 10 seconds or less (two a second), and 20 spread evenly over a longer one.
- On Windows, a clip goes as a video only once ffmpeg is installed: LLM Studio → **Setup** → **Advanced** → **Video** → **Install ffmpeg** (the button shows the download's size).
- If the language model's server once fails to read a video, clips go as frames until Forge starts again.
- A model shown no pictures at all is refused a video:

> The model running has no vision projector, so a video cannot be sent to it. Choose one in Setup.

The lines that say a clip goes as frames:

> The model running reads pictures but not video, so a clip goes as its frames.

> ffmpeg is not installed, so a clip goes as its frames. To send it as a video, install ffmpeg under LLM Studio → Setup → Advanced → Video.

> ffmpeg is not on the PATH, so a clip goes as its frames.

## Pasting into the box

- Paste pictures or a video into the box of the room, the Forge Assistant's panel, the WanGP studio or LLM Studio's Conversation, as if you had attached them.
- Pictures pasted must be PNG, JPEG or WebP.
- Words pasted with them stay in the box, at the caret. A file's own name or path, pasted beside the file, does not.
- A screenshot, or a picture copied from a page, is named by the time it was pasted, such as `pasted-143502.png`.
- A video goes on its own and opens the trimmer. Pasted with pictures, only the video is taken:

> A video goes alone in its message, so only the video was taken.

- LLM Studio's own box takes one picture:

> A message here takes one picture: the first one you pasted is attached.

- Past 8 pictures:

> A message carries at most 8 pictures.

## @wildcard: a line of your wildcard files

A wildcard is a `.txt` file in the Wildcards folder, `wildcards` in the extension's own folder, one choice a line. Its name is its place in the folder without `.txt`, such as `kangles` or `angles/kangles`.

### In a message

- `@wildcard.kangles` draws one line when the message is sent. The model reads it in its place, "[wildcard kangles: from a low angle]", and uses it in what it makes.
- `@wildcard.kangles.before` puts a line in front of the prompt, and `@wildcard.kangles.after` after it. The model does not write these.
- With **BBox** off, a Forge run is given the wildcard itself round the prompt, so Forge draws a new line for each picture. This needs **Fill __wildcards__ in prompts** on. With it off, the one line drawn at Send is used.
- With **BBox** on, one line is drawn for the whole run. For a layout macro it goes into the layout's description.
- A WanGP run is given the drawn line round its prompt.
- **Re-roll prompt**, each pass of **Reroll** after the first and each reply of a count draw new lines. **Again** keeps the lines it had.
- A message names up to 8 wildcards.
- `@object.wildcard.colors.txt` is the same as `@wildcard.colors`: a line of that file where it stands.
- Wildcards in a message work in Conversation+ threads only. Elsewhere the words are sent as typed.

### The @ list for wildcards

- `@wildcard.` lists your wildcard names. Typing more narrows the list. A name typed in full also offers its `.before` and `.after`.
- **Wildcards…** at its foot opens the Wildcards manager. With no files, its line says "Your Wildcards folder has no files yet: add one".

### When it is refused

> The Wildcards folder has no lines for "<WILDCARD>".

The file is missing or has no lines. With several missing, the sentence lists up to three. Check the name: it is the file's place in the folder, without `.txt`.

### The Wildcards folder and its manager

- Settings → **Model Chain: Wildcards** → **Fill __wildcards__ in prompts** (on to start) draws `__name__` in every prompt Forge makes, one line a picture from the picture's own seed, as Dynamic Prompts did. Lines starting with `#` and blank lines are skipped.
- A name is a pattern: `__colors*__` draws from every file it matches. A name no file matches is looked for in every folder. A wildcard with no lines stays as written. Only `__name__` is read; other Dynamic Prompts syntax is left as written.
- The manager opens from the Settings section and from **Wildcards…**. Its sheet is titled **Wildcards**.
- **New** makes an empty file (name it, then **Make it**). **Upload** adds `.txt` files from this device: up to 200 files and 16 megabytes. **Import from Dynamic Prompts** copies that extension's wildcard files, never over a file here. **Refresh** reads the folder again.
- Choose a file to see its lines. **Save** saves it (Ctrl+Enter). **Rename** renames it or moves it into a folder. **Delete** asks a second press within 4 seconds (**Press again to delete**).
- **Try** draws a prompt with a `__wildcard__` for up to 10 pictures, picture i from the **Seed** plus i (an empty seed is random). **Pictures** sets how many.
- A file over 2 megabytes is drawn from but not shown.

## @object: a file of your objects folder

An object is a file in your objects folder: words, a picture or a video. Naming it hands it to the model for that one message.

### The folder and the settings

Settings → **Model Chain: Objects**:

- **Objects folder**: empty is `objects` in the extension's own folder. A relative path is taken inside the extension's folder.
- **Text files**, **Pictures** and **Videos**: each kind can be switched off. All are on to start.
- **Most of the context window one message's objects may take (%)**: from 5 to 90, in steps of 5. It starts at 25.

The folder is read up to 8 folders deep and 5,000 files. Hidden files are left out.

- Text files: `.txt`, `.md`, `.json`, `.csv`, code and the like, up to 8 megabytes each.
- Pictures: `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`.
- Videos: `.mp4`, `.webm`, `.mkv`, `.mov`, `.avi`, `.m4v`, `.gif`.

### In a message

- Name a file by its whole name after `@object.`: `@object.manual.txt`, or `@object.cars/cary.png` in a folder. Case is ignored. A name ends at a space, at a mark such as a comma, or at a sentence's full stop.
- A name with spaces is matched as the longest file name your words begin with.
- Where the name stands in your message says what it is for. "Compare `@object.manual.txt` with this" reads differently from "Write a manual like `@object.manual.txt`".
- A text file is read as words. A picture is shown, numbered as one of the thread's pictures. A video is shown as its first 20 seconds.
- An object goes with that one message, for its reply. Later messages carry only a line saying it was shown. Name it again to show it again.
- A message names up to 8 objects.
- The model never sees a list of your objects and cannot search, open or read one again. It asks you to name it.
- `@object.` lists your files, each with a small copy for a picture. `@object.` alone, or `@object.info` with no file after it, is an unfinished name, and the model asks which file you meant.
- Objects work in Conversation+ threads.

### @object.info: a picture's or video's settings as a macro

- `@object.info.cars/cary.png` shows the model the picture and hands it the settings the picture was made with, as a macro for this thread. The model is told its prompt, as typed, and how to call it. Every other setting stays with the macro; the model is told one only when you ask about it.
- The model may call that macro with a new prompt, with the picture's own prompt (its wildcards drawn again), or with another picture you give it. Called with no prompt, it makes another from its own, so "make another one of these" is enough.
- It makes something like the original: each run has a new seed, unless a call fixes one. A WanGP video's does too. Ask for the original's seed, and the call writes `seed="@image.3"`.

- A Forge picture's settings are read from its infotext, as Send to txt2img reads them. It becomes a Txt2Img macro, or an Img2Img one when the settings have a denoising strength and no Hires fix. A Txt2Img one can take a picture you give it as an ImageStitch reference.
- A WanGP video or picture's settings are read by Mini Paint NEO with WanGP's own reader. That needs Mini Paint NEO's bridge 1.23.0 or newer.
- The checkpoint, VAE/TE modules and LoRAs it names must be here. A message naming one that is missing is refused. A macro of it that later finds one gone fails at its run.
- `@object.info.` lists the folder's pictures and videos.
- `@object.info.cars/cary.png.new` saves that macro as a macro of yours: see `.new`.

### When an object is refused

The message stays in its box.

> The objects folder is not there: choose it in Settings -> Model Chain: Objects.

> There is no object named <NAME> in the objects folder. Type @object. to choose one.

> <NAME> is not a text file, a picture or a video, which are what an object can be.

> <KIND> are switched off for objects, so <NAME> cannot be read. Settings -> Model Chain: Objects.

KIND is Text files, Pictures or Videos.

> The model running sees no pictures, so <NAME> cannot be shown to it. Choose one with a vision projector in Setup, or name a text object.

> A message names at most <N> objects.

> <NAME> is <SIZE> MB, more than the <LIMIT> MB a text object may be.

> <NAME> is not plain text, so it cannot be read as words.

> <NAME> is not a picture this machine can open.

> <NAME> is not a video this machine can read<WHY>.

> <NAME> could not be read.

> These objects come to about <TOTAL> tokens, more than the <SHARE>% of the context window (<ALLOWED> of <CONTEXT> tokens) one message's objects may take: <SIZES>. Raise the share in Settings -> Model Chain: Objects, or name fewer.

> The objects this message names could not be read; the log says why.

For `@object.info`:

> @object.info reads the settings a picture or a video was made with, and <NAME> is a text file.

> <NAME> holds no settings it was made with, so @object.info cannot make a macro of it.

> The settings of <NAME> could not be read.

> Macros are made of MOSS-Image, Krea 2, SDXL, Flux.2 Klein 9B or Qwen-Image 2.1, and <NAME> was made with none of them.

> Macros are made of MiniMax H3, LTX 2.3 or LTX 2.5 in WanGP, and <NAME> was made with another model.

> A video's settings are read by Mini Paint NEO with WanGP, updated to read them; it is not here, or it is older.

> <NAME> does not say which checkpoint made it, so its settings cannot be run.

> Forge's checkpoints could not be read.

> <NAME> was made with the checkpoint <CHECKPOINT>, which this Forge does not have.

> <NAME> was made with the VAE/TE module <MODULE>, which this Forge does not have.

> <NAME> was made with the LoRA <LORA>, which this Forge does not have<WHEN>.

> Generate on <TAB> was not found when LLM Studio was built, so a picture's settings cannot be run. Restart Forge.

In these sentences a file's name is shown in double quotes. With several LoRAs missing, the sentence names up to four, then "and N more". WHEN is empty at Send. At a run, for a file whose checkpoint, module or LoRA has gone since, these sentences end in "does not have now."

## @object.info.attach: settings of a picture you attached

A picture made in Forge keeps its settings inside it, and so does a WanGP picture or video. Attach one, and its settings are read as it arrives. They are kept once, and this is their only copy.

- `@object.info.attach.` lists what you attached in this thread, newest first, each with a small copy and "Its Forge settings, as a macro for this conversation", "Its WanGP settings, as a macro for this conversation", "Holds no settings" or "Still uploading".
- `@object.info.attach.photo.png` hands the model those settings as a macro for this thread, as `@object.info` does for a file of your folder.
- A name with a space goes in quotes before its extension: `@object.info.attach."my photo".png`.
- Ask about them in plain words: "show me the prompt from `@object.info.attach.photo.png`".
- Naming it never sends the picture again. One attached to this message goes with it once. One attached earlier is named by its number.
- The model is told its prompt alone, as for `@object.info`, and a setting only when you ask about it.
- Only what you attached in this thread is listed, never a reply's pictures.
- `@object.info.attach.photo.png.new` saves that macro as a macro of yours: see `.new`.

> Name the attachment after @object.info.attach. -- type @object.info.attach. to list this thread's.

> Nothing named <NAME> is attached in this thread. Type @object.info.attach. to choose one.

> <NAME> holds no settings it was made with, so @object.info.attach cannot read any.

The checkpoint, VAE/TE and LoRA sentences of `@object.info` apply too.

## @image.N.info and @video.N.info: settings of a picture or video of the conversation

`.info` after a picture's or video's number hands the model the settings it was made with, as `@object.info.attach` does, and never the picture or video itself: no frames are read and nothing is shown again.

- It works for what a macro made, read from its file, and for what you attached, read from what it carried when you attached it.
- The model is told its prompt and gets a macro of the rest for this thread: `object.info.image.3` or `object.info.video.2`. A setting goes only when you ask about it, as for `@object.info`.
- Ask for it again in new words: "create `@video.2.info` again but with a new camera angle". Each run draws a new seed unless you ask to keep one.
- A WanGP video made with *Embed Source Images* on keeps the pictures it was made from: its first frame, its last frame, its references. Each gets a number as a picture of this conversation, and the model is told which is which, so its first frame can start the new video. The model is not shown them unless you name them.
- Plain `@image.3` and `@video.2` still send the picture or the video.

> There is no <WORD> in this conversation. Type @<KIND> to choose one.

> <WORD> holds no settings it was made with, so <WORD>.info cannot read any: only a <THING> Forge or WanGP made says how it was made.

> <WORD> is no longer on disk.

WORD is the name as written, such as `@image.3`; KIND is image or video, and THING picture or video. The checkpoint, VAE/TE and LoRA sentences of `@object.info` apply too.

## @token: a prompt's tokens, counted

`@token` in a message hands the model how many tokens, words and characters a prompt has, for that request alone. It works only in a Conversation+ thread; anywhere else it is a word.

- It counts the prompt each picture or video the message names or carries was made from: for what a macro made, the prompt the model wrote for it; for what you attached, the prompt its settings say.
- With no picture or video in the message, it counts the prompt of each macro the message names: its fixed prompt, or the prompt it was made with. With none of either, the newest picture a macro made in this thread.
- A message does not need the word. One that asks about tokens, a word count, or how long a prompt is gets the same counts.
- A message about the settings as a whole is not counted unless it asks.
- The tokens are counted by the conversation's model while it runs, and estimated when it does not; the line the model reads says which. The picture or video model's own text encoder may count a little differently.
- A picture or video whose prompt is not kept is said as having none.
- `token` is no macro's name.

## @inspect: a picture's notes, shown

`@inspect` shows everything noted of a picture, inside the reply. It works only in a Conversation+ thread; anywhere else it is a word.

- `@inspect.image2`, `@inspect.image.2` and `@inspect.2` name a picture, `@inspect.video.1` a video. One message opens up to 4.
- `@inspect` alone is the picture the message carries or names, else the conversation's newest one.
- A message of nothing but such names is answered at once, with no reply from the model: "Here is everything I noted of @image.2." With other words in it, the character answers them from the notes. The picture itself is not sent again, and no macro runs in that reply.
- What is drawn: the pose over the picture, the depth with nearer lighter, the depth map, the 3D skeleton, which turns as it is dragged, and the boxes of every layout over the picture -- the ones a macro made it from, and the ones `@deepvision.layout` noted. Only what has been worked out is there: `@deepvision.pose`, `@deepvision.depth` and `@deepvision.spatial` make the first four, with Enhanced deep vision on.
- A drawing tapped takes the whole width; tapped again it goes back. In a layout's list, a box pointed at or tapped is the only one lit.
- Under the drawings: the macro and prompt it was made with, the note whole, and each finding with its date. What is drawn is folded there as text too.
- **Refresh** reads the notes again. **Picture notes…** opens them all, to change or delete one.
- Of a video it shows its first frame and what was written down about it.
- `inspect` is no macro's name.

A message is refused with one of these:

> @inspect shows a picture's notes, and this conversation has no picture yet.

A message that names more than 4 is refused too, in a sentence that says how many it named.

## @upscale: a picture made larger

`@upscale` makes a picture of the conversation four times as wide and as tall, and sharper, with SeedVR2. Nothing else in it changes. It works only in a Conversation+ thread; anywhere else it is a word.

- `@upscale` with words lets the model choose the picture: `@upscale the one with the cat`. When nothing says which, it is the newest one.
- `@upscale.image2`, `@upscale.image.2` and `@upscale.2` name the picture. So does a picture attached or named beside it. Several can be named: each is made on its own.
- A message of nothing but such names is done at once, with no reply from the model.
- It can follow a macro in one message: `@krea.cat a cat, then @upscale it`.
- A picture over 1 megapixel is brought down to 1 megapixel first, so the result is never over about 16 megapixels. A smaller one is not enlarged before.
- The upscaler only takes away a narrow blur. A picture too blurry for four times its size is made between one and four times as large, never smaller. Its card then says *It was too blurry to be sharp four times as large, so it was made 2.1 times*, with the number.
- With a size after it, it is made exactly that: `@upscale to 4mp`, `@upscale.image2 to 2048 wide`, `@upscale 2x`. No upscale is over 16 megapixels. A size smaller than the picture works too. Where SeedVR2 cannot be sharp that large, its card says from which size *it was scaled plainly*.
- The result is a new picture with a card, a number and the prompt and settings of the first. The first is kept.
- It runs on an NVIDIA card and nowhere else. Upscales run one at a time, in order, with the pictures MOSS Ref Fast sharpens and `@mask`'s outlines.
- If every card is working, it waits and finishes by itself when one is free. Its card says what it waits for, such as *Waiting for the NVIDIA GeForce RTX 3090 (Forge is making a picture)*, then *Making room on* or *Upscaling on* that card, and how far it is.
- A model that is loaded but idle is unloaded if the card has no room beside it. It needs about 7 GB free. The image model comes back by itself; the language model with your next message. What you ask of that card meanwhile waits until the upscale is done.
- Which card is chosen in Settings → **Model Chain: Upscale** → **Run SeedVR2 on**: *Automatic*, or one by name. *Automatic* takes the card with the most memory, or another that is free sooner. A card you choose is waited for; one with less memory may be used instead, never one above it.
- **Cancel** stops it, and so does **Stop all images**.
- Batch size, Reroll and LoRAs do nothing to it.
- `upscale` is no macro's name.

A message is refused with one of these:

> The upscaler is not downloaded yet. Download it once under Settings, Model Chain: MOSS Ref Fast.

> There is no @image.<N> in this conversation.

## @edit: exact changes to a picture

`@edit` changes a picture of the conversation exactly as you say, with no image model and no graphics card. It takes a moment. The result is a new picture with a card and a number; the first is kept. It works only in a Conversation+ thread.

| Step | Examples |
|---|---|
| `@edit.scale` | `50%` (half as wide and half as tall), `2x`, `to 1024 wide`, `to 800 high`, `to 0.5mp` (how many megapixels it has then, its shape kept), `to at most 1mp` |
| `@edit.crop` | `to the face` (anything you can name), `16:9`, `10%` (off each side), `left half`, `1024x768` |
| `@edit.rotate` | `90`, `90 left`, `5` |
| `@edit.flip.horizontal`, `@edit.flip.vertical` | none needed |
| `@edit.pad` | `10%`, `200 px`, `16:9`, then a colour: `white`, `black`, `gray` or `transparent` |
| `@edit.blur`, `@edit.sharpen`, `@edit.noise` | `20%` |
| `@edit.brightness`, `@edit.contrast`, `@edit.saturation`, `@edit.warmth` | `20%`, `-20%` |
| `@edit.grayscale` | none needed |

- Which picture: the one you name (`@image.2`), else the one you attached, else the newest. Several attached are each done.
- Steps run in order. One after another they are one card and one picture: `@edit.scale 50% @edit.noise 10%`.
- Into anything: `@edit.scale 50% @edit.noise 10% @upscale.image2`, or `@edit.crop to the face, then @krea.edit make her smile`. It can follow a macro too: `@krea.cat a cat, then @edit.grayscale`.
- A message like these is done with no reply from the model. A macro in it still has its prompt written by the model, from your words.
- In plain words, or with a question beside it, the model answers and writes the steps: `@edit make it a bit brighter`.
- Noise on its way into `@upscale` is added after the picture is brought down to 1 megapixel, so it is not lost.
- `crop to the face` asks the model where the face is, so it needs one that sees pictures.
- `blur`, `sharpen`, `noise` and the colours can keep to a mask: `inside` or `outside`, with `@mask` after it.
- **Again** does its steps once more. **Cancel** and **Stop all images** stop it.

A message is refused with one of these:

> There is no picture in this conversation to work on yet.

> There is no @edit.<NAME>. There are <STEPS>.

> Inside and outside need a mask, such as @edit.blur 30% outside @mask the jacket.

## @mask: a part of a picture

`@mask the jacket` outlines the jacket. The model finds it in the picture and SAM2 traces it. Its card shows the picture with everything else dark. It is `@mask.1` in this conversation, then `@mask.2`. A mask is not a picture: it has no `@image` number and is never the newest one.

- With a macro that edits a picture: `@krea.edit make it red leather @mask the jacket`. The macro runs as always; then only what the mask holds is kept, and the rest of the picture is the first one's, to the pixel. Its card says *Only what the mask holds was changed.* If the model moved things a little, the edge can show: `@mask.grow 10 @mask.1` gives it room.
- With @edit: `@edit.blur 30% outside @mask the jacket`. With neither word it is inside.
- A mask you have: `@edit.grayscale outside @mask.1`. It goes with the picture it was made from.
- `@mask.cutout.fit the dog` also makes a picture of the dog alone and no larger than it, with at most 10 pixels round it; `@mask.cutout.fit 20px the dog` or `0px` changes that. It is on white; say `on black`, `on gray` or `on transparent` for another. It can go on: `@mask.cutout.fit the dog, then @krea.edit put it on a beach`.
- `@mask.cutout the dog` is the same with the dog left where it was, in a picture of the first one's size.
- Its card then has two pictures: the cutout, and the mask, marked *Mask: @mask.1*. The mask is for later: `@mask.cutout.fit @mask.1` cuts the same thing out without looking for it again.
- Neither model is given more than 1 megapixel. The model that finds it sees the whole picture brought down to that. SAM2 sees the part of the picture round what was found, so a small thing in a large photo is traced from its own pixels. What is cut out keeps the size it has in your picture.
- `@mask.invert`, `@mask.grow 10`, `@mask.shrink 10` and `@mask.soften 10` make a new mask from one: `@mask.grow 10 @mask.1`. The numbers are pixels, or a share with `%`.
- `@mask the background` is all but the main subject. `@mask` with nothing after it is the main subject.
- Masks go with macros of **Edit** alone: not with new pictures, MOSS Ref or video.
- SAM2 runs on an NVIDIA card by the upscaler's rules, one at a time with the upscales: it waits while every card works, its card says for what, and an idle model is unloaded if there is no room. It needs about 3.5 GB free.
- Which card is chosen in Settings → **Model Chain: Upscale** → **Run SAM2 on**: *Automatic*, one by name (never one above it), or *Processor*, which waits for no card and takes some seconds. Nothing goes to the processor unless you choose it.
- It needs a model that sees pictures, and SAM2: Settings → **Model Chain: MOSS Ref Fast** → **Download**, once.

A message is refused, or a card says, one of these:

> SAM2, which @mask runs, is not downloaded yet. Download it once under Settings, Model Chain: MOSS Ref Fast.

> There is no @mask.<N> in this conversation.

> The model did not find that in the picture. Say it another way, or name something larger.

> The macro's picture came back in another shape than the one it was given, so it is shown whole and the mask was not used.

> @<NAME> makes new pictures or videos: a mask goes with a macro that edits a picture.

## @concatenate: pictures joined into one

`@concatenate` joins two or more pictures into one new picture, exactly, with no image model. It works only in a Conversation+ thread.

- `@concatenate.horizontal` puts them side by side, each at the first one's height. `@concatenate.vertical` stacks them, the second below the first, each at the first one's width. `@concatenate` alone is side by side.
- `@concatenate.upscale` (or `@concatenate.upscale.vertical`) has SeedVR2 make those that must grow larger and sharp; the others are resized. It then waits for a graphics card as `@upscale` does. Without it no card is needed.
- Which pictures: those attached, in order, then those you name: `@concatenate @image.3 @image.5`. With none, those the last reply made. It joins 24 at most.
- After it, in any order: `gap 10px` (or `gap 10px black`), `on transparent`, and the size of the whole, `to 1024 tall`, `to 1024 wide` or `to 4mp`. Cutouts on transparent stay see-through.
- A sheet in one message: `@mask.cutout.fit the girl, then @concatenate.upscale` with several pictures attached, or `@mask.cutout.fit the lamp, @mask.cutout.fit the chair, then @concatenate` for several things of one picture. It takes everything the message made before it.
- What it makes can go on: `then @edit.scale to 2mp`.
- In plain words, such as which goes left, the model answers and orders them. The way you name is kept.
- `concatenate` is no macro's name.

A card, or a message, can say:

> It needs two pictures or more: attach them, or name them, as in @concatenate.horizontal @image.1 @image.2.

> That would make a picture of <W> by <H>, more than 64 megapixels.

## @forge.lora: a Forge LoRA added to a macro

`@forge.lora.` adds one of Forge's LoRAs to a Krea 2 or MOSS-Image macro for this conversation.

### How to write it

- `@krea.photo @forge.lora.realism.safetensors @-0.5`: the macro, the LoRA, then its strength after an `@`.
- The name is the file's name with its extension. Its name without the extension, its alias, or the start of a name only one LoRA has also work. Case is ignored, and a folder in front is ignored.
- A name with a space goes in quotes before its extension: `@forge.lora."photo real".safetensors`.
- The strength is from -10 to 10: `@0.8`, `@-0.5`, or with spaces, `@forge.lora.detail.safetensors @ 0.8`. Without one, the LoRA's card's Preferred weight is used, else 0.5.
- A message adds as many LoRAs as it names.
- `@forge.lora.` lists the LoRAs the macro it goes to can load, with their pictures, folders, the model each is for, and the strength it is added at. The macro is the one Send gives the LoRA (below): one the message names -- a macro of an object it names among them, as Send would make it -- else the pinned Forge macro, else the last Forge macro this thread ran. The list is asked for again when the macros or objects the message names change, never while a LoRA's name or its strength is typed. Typing more narrows it, as the extra networks' search does. The list shows up to 24 at a time.
- `@.` is `@forge.lora.` for short: the same list, and `@.realism.safetensors @0.8` typed whole reads the same. A choice from the list goes in by the long form.
- `@forge.lora.moss.` and `@forge.lora.krea.` (or `@.moss.` and `@.krea.`) list the MOSS-Image or Krea 2 LoRAs, whatever macro you are on: `@forge.lora.moss.skin.safetensors @0.8`. No other model has a word. The list says which macro they go to.
- Where the LoRA has no Forge macro to go to, the list says so in the words Send refuses with, and offers nothing.

### Which macro it goes to

- The macros the message names. Else the pinned Forge macro. Else the last Forge macro this thread ran.
- With a model written, a macro of that model: one the message names; else the pinned macro, if it is of that model; else the last of them this thread ran; else your only one; else the one your messages used most lately. When the message names no macro, it is then made with that macro, as if you had named it, but LoRAs added before stay.
- It adds the LoRA, or changes the strength of one the macro already has.
- It stays for this thread until a message names the macro again. That message starts the macro's list again, with only its own LoRAs.
- Every run of the macro in this thread uses it. The card says "LoRAs from this conversation: …".
- The model reads a line in its place, such as "[LoRA realism.safetensors at -0.5, added to @krea.photo for this conversation]". It is told never to write a LoRA in a call or a prompt.
- A LoRA the macro cannot load is not listed, and is refused at Send. Whether it can is read as Forge's extra networks panel shows LoRAs under the macro's UI Preset -- krea for Krea 2, moss for MOSS-Image -- whichever preset Forge is on:
  - its card's Preset, which you set in Forge, decides it either way;
  - else the LoRA folders that preset shows (LoRA Details' folders for each UI Preset): a LoRA outside them is not this model's, and where the preset shows every folder, one kept only in another preset's folders is that preset's;
  - else the model its file names: its metadata, and at Send also LoRA Details' library and its tensors.
- A LoRA none of these speaks about is listed and goes, as the panel shows a card whose Preset is Unknown.

### When it is refused

> Choose a LoRA after @forge.lora. -- type @forge.lora. to list Forge's LoRAs.

> Forge has no LoRA named <NAME>. Type @forge.lora. to choose one.

> <FILE>: a LoRA's strength is from <MIN> to <MAX>.

MIN is -10 and MAX is 10.

> <FILE> cannot go to @<NAME>, which makes its pictures with <FAMILY>: <WHY>.

WHY says how it was told, such as "its card's Preset is krea", "it is not in the LoRA folders the moss preset shows" or "it is a MOSS-Image LoRA".

> @forge.lora adds a LoRA to a Forge macro, and @<NAME> makes its videos in WanGP: name a Krea 2, MOSS-Image, SDXL, Flux.2 Klein 9B or Qwen-Image 2.1 macro for it.

> Name the macro the LoRA is for, such as @krea.photo: this thread has run no Forge macro yet.

With a model written:

> <WORD> is for a <MODEL> macro, and this message names @<NAME>: name a <MODEL> macro, or no macro.

> <WORD> needs a <MODEL> macro, and you have none: press Macros… to make one.

> Name the <MODEL> macro the LoRA is for, such as @<NAME>: you have <COUNT>, and this thread has run none of them.

> Forge's LoRAs could not be read, so @forge.lora cannot add one.

> The LoRAs this message adds could not be read; the log says why.

## @lora.compare: two macros' LoRAs side by side

`@lora.compare` and two macros or pictures puts a **LoRA compare** under the reply, to choose which LoRAs a macro runs with. The reply is words about the two; it never runs a macro.

- `@lora.compare @moss.photo @image.7`: name two of a macro of yours, a picture of the conversation, or a picture's settings, as `@object.info.cat.png`, `@object.info.attach.cat.png` or `@image.7.info`. Or attach the pictures and name fewer. The first named is **A**, the other **B**.
- Both must be of one model. MOSS-Image's New image, Image edit, Reference to image and MOSS Ref macros are one model; so are Krea 2's kinds, and each other Forge model's.
- A macro is the LoRAs it runs with here now. A picture a macro made is the LoRAs that run had, and that macro. Any other picture is the LoRAs in its own settings.
- Typing `@lora.compare ` lists what can be compared with what is named already.
- Words beside it are a question to the model, such as "which suits a portrait?". It is told both sides' LoRAs, strengths and trigger words, for that reply alone.

In the compare:

- It opens with all of A kept. Press a strength under **A** or **B** to keep that LoRA at it; press it again to leave it out. A kept LoRA has a slider and a box, -10 to 10.
- **Keep all** on a side keeps all its LoRAs beside those kept already. **Add another LoRA…** opens the Lora Viewer on what is kept.
- **Use them in** says which macro gets them: A's, unless the other is pressed.
- **Apply & run** applies them and makes the picture again in this reply, with the same prompt and the same seed. **Apply** applies them and runs nothing.
- **⋯** has **Save into** the macro, for every conversation, and **Save as a new macro…**.
- What is applied is what every run of that macro in this thread uses, in place of its own LoRAs, a message that names it again included, until **Put its own back** or a save. An `@forge.lora` sent later is added to them. Its cards say "LoRAs chosen in this conversation:".
- Once applied it folds to a line. **Change** opens it again.

**LoRAs** on a finished Forge card, and the **LoRAs** button with a number on the top bar, open the Lora Viewer for that macro: strengths, trigger words, removing, and **Add a LoRA…** with the LoRAs its model can load. It has **Apply & run**, **Apply** and **⋯** too. The bar's button is for the pinned Forge macro, else the last one that ran here.

> @lora.compare compares two: name two macros or pictures after it, such as @lora.compare @moss.photo @image.7, or attach the pictures.

> @lora.compare compares two at a time: this message names <COUNT>.

> <NAME> makes its videos in WanGP, whose LoRAs can have a strength for each step: @lora.compare is for Forge's macros.

> <NAME> is a video: @lora.compare compares macros and pictures.

> <NAME> holds no settings it was made with, so its LoRAs cannot be read.

> Send @forge.lora in a message of its own: @lora.compare lets you add a LoRA in the reply.

> <NAME> is <MODEL> and <OTHER> is <MODEL>. Compare two of the same model.

> Applied, and not run: @<NAME> has nothing here to run again yet. Ask for a picture with it.

## @bbox: moving the boxes a picture was made from

`@bbox` and a picture opens the boxes that picture was made from, drawn over it, under the reply. They can be moved, sized, described again, removed, and added to, and the picture made again from them. The reply itself never runs a macro.

- `@bbox @image.7` opens a picture of the conversation. `@bbox` with an attached picture reads the settings in its file. `@image.7.info`, `@object.info.cat.png` and `@object.info.attach.cat.png` name one too. `@bbox` alone opens the newest picture here that was made from boxes.
- The picture must have been made from boxes: with **BBox** on, by a macro of Krea 2 or MOSS-Image. A picture made elsewhere works when its settings hold such a prompt.
- A macro named beside it, as in `@bbox @image.7 @moss.photo`, is the one that runs them. With none named, the picture's own macro does, or the picture's settings when they came in its file. Krea 2's New image and edit macros take boxes, and so do MOSS-Image's New image and MOSS Ref macros.
- With other words beside it, the model answers them. With names alone, the reply is written at once, without the model.
- Typing `@bbox ` lists the pictures that have boxes, and the macros that can run them.

In the editor:

- Each thing has a colour of its own. A person and their parts share one, and the parts are dashed.
- Press a box to choose it, then drag it, or drag a corner or a side to size it. The arrow keys move it, with Shift further. Delete removes it. Escape lets go of it.
- A person and their parts are a group from the start: they move and size together. A press on a group that is already chosen chooses the one box under the press. **Group** joins the chosen boxes, and **Ungroup** parts them. Shift with a press, or the list button beside it, chooses several.
- **Lock** keeps a box where it is, and presses go through it to the boxes under it. **Unlock** lets it move again. Groups and locks are for the editor alone: the prompt never holds them.
- The round arrows are undo and redo, and Ctrl+Z works too. The eye hides the boxes to show the picture.
- The list names every box. Press a name to choose that box alone, or its padlock to lock it.
- A chosen box shows its **Description**, which can be changed. **The whole picture** holds the picture's own **Description** and **Background**. When boxes were added, removed or moved to another part of the picture, the model writes the picture's description again so that it fits them, unless you changed it yourself.

A new box:

- **New box**, then drag on the picture where it goes. A tap puts one of a middling size there.
- Choose **Thing**, **Person** or **Text**, and answer "What goes here?". Every new box needs these words of yours, and **Apply** and **Apply & generate** wait for them. A text box also needs the words it shows.
- **Write it**, or Enter, has the model write the box's own description from your words, in the detail and style of the other boxes. That description takes the place of your words in the prompt. When the other people have boxes for their parts, a new person is given them too.
- **Change** has it written again from other words. **Stop** ends a description being written.
- A new box that has your words and no description yet is written as you press **Apply** or **Apply & generate**. If the model cannot write it, nothing is made, and your words stay.

Using them:

- **Apply & generate** makes the picture in this reply with these boxes, at the seed and size it was made at. The card says "The same seed, with the boxes you moved."
- **Apply** keeps the boxes, and your next message works from them: ask for a change in words, and the model writes the new layout from these boxes. They are used once.
- **Put them back** returns to the boxes the picture was made from. Undo brings yours back.
- Once a picture is made from them, it lies under the boxes. **Original** and **Newest** turn between it and the first one.
- **Full view** opens the editor over the page, with the same boxes and the same changes. Ctrl+Enter there is **Apply & generate**.
- What you change is kept while the page is open. What you apply or generate is kept with the thread.
- A picture takes at most 24 boxes.

> @bbox opens a picture's boxes: name one after it, such as @bbox @image.7, or attach it. No picture here was made from boxes yet.

> @bbox opens one picture at a time: this message names <COUNT>.

> @bbox runs one macro: this message names <COUNT>.

> Send @lora.compare and @forge.lora in a message of their own, without @bbox.

> A new box needs a prompt: say what goes in it, or remove it.

> There are no boxes left: keep one, or draw one.

> The macro that runs these boxes is gone: send @bbox again and name another.

## @NAME.update: saving a run into a macro

- Send `@krea.photo.update` alone to save that macro's last run in this thread into the macro. It saves:
  - the size the call asked for, as the macro's **Size**;
  - a Forge macro's LoRAs: the ones the run used, those this thread added included;
  - every other setting the call changed, shown in the macro's **Settings** with "(saved)" after it;
  - the seed, only when it was fixed or the call asked for a new one: the seed the run used, or, after `seed="new"`, a new seed each run.
- If a Forge macro has not run here, the LoRAs this thread added to it are saved instead.
- A WanGP macro is saved the same way. Its LoRAs stay as they are: `@forge.lora` adds Forge LoRAs.
- Every later run uses what was saved, under what a call changes. **Retake snapshot** clears it.
- Nothing goes to the model. The status line says what the macro keeps now, such as "@krea.photo keeps 1344x768, steps 40, seed 2210483 and 2 LoRAs now", its LoRAs listed with their strengths.
- The thread's additions to that macro are spent. The next run is the macro as saved.
- `@forge.lora` in the same message puts its LoRAs in last, whether or not the macro has run here: `@krea.photo.update @forge.lora.detail.safetensors @0.6`.
- Several can go together, and with `.new`: `@krea.photo.update, @moss.image.update`. Only spaces, commas, semicolons and full stops may stand between them.
- Typing `@krea.photo.` in the room offers its `.update` row, for every macro.
- A name that is no macro's, such as `@weather.update`, is words, sent to the model as typed.

> @<NAME>.update saves the macro's last run into it and sends nothing to the model: send it alone in its message.

> @<NAME>'s last run here used its own settings, so there is nothing to save.

> @<NAME> has not run in this conversation and has no LoRAs from it, so there is nothing to save.

The same for a WanGP macro ends "has not run in this conversation, so there is nothing to save."

> @<NAME> is a macro of a file's settings, for this conversation alone: it cannot be saved into. @<NAME>.new saves it as a new macro.

## .new: saving a new macro

`.new` after a macro of yours, a picture or video you attached, or a picture or video of your objects folder saves what that macro runs now in this thread as a new macro of yours.

- `@krea.photo.new.krea.photo2` saves `@krea.photo2`, a new macro of your `@krea.photo`. A name that means one macro works, as `@moss.new` for `moss.image`.
- `@object.info.attach.cat.png.new.krea.cats` saves the settings of a picture or video you attached in this thread. A name with a space goes in quotes: `@object.info.attach."my cat".png.new`.
- `@object.info.cars/cary.png.new.krea.car` saves those of a picture or video of your objects folder.
- The new name follows `.new` and a dot. With none, one is chosen as **Snapshot as macro** chooses one, such as `krea.image`, then `krea.image2`. A full stop ending a sentence is no part of it.
- It saves what `@NAME.update` would save: what the macro's last run here used, or, if it has not run here, the macro with this thread's LoRAs. The macro it came from stays as it was, and so do this thread's additions to it.
- A picture's or video's own prompt goes with it: called with no prompt, the new macro makes another as it was made.
- `@forge.lora` in the same message adds its LoRAs to every macro the message saves that can load them: `@object.info.attach.cat.png.new.krea.cats @forge.lora.detail.safetensors @0.6`.
- Send it alone, as `@NAME.update`. Nothing goes to the model. The status line says what was saved, such as "Saved @krea.cats, a new macro of cat.png." One refusal saves nothing.
- Typing `@krea.photo.` in the room offers a `.new` row, "Save what it runs here as a new macro of yours, and send nothing". So does a picture you attached that holds settings, or a picture or video of your folder: "Save its settings as a new macro of yours, and send nothing".
- Words naming no macro, such as `@weather.new.season`, are sent to the model as typed.

> <WRITTEN> saves a new macro and sends nothing to the model: send it alone in its message -- with @forge.lora, if the new macro is to have a LoRA.

> There is already a macro called @<NAME>: send this again to replace it, or give the new one another name.

Send the same message once more and the new macro takes that one's place: "Replaced @krea.cats with cat.png."

> This message saves @<NAME> twice: give the new one another name.

> There are <N> macros, and you can keep <MOST>: delete one first.

The sentences of `@object.info`, `@object.info.attach` and `@forge.lora` apply too.

## Threads and messages

### The thread list

The thread's name on the top bar opens a sheet titled **Threads** with the character's Conversation+ threads.

- Starred threads come first, then the newest. A box at the top, "Find a thread by its title", keeps the threads whose title holds every word typed.
- Each row: a star, the title, when it changed ("Changed today 14:05", "yesterday", "3 Dec", "3 Dec 2025"), **Open now** on the one the room is on, **Rename** and **Delete**.
- A thread and its branches are one row, saying how many ("3 branches"): the one the room is on, else the newest. **Rename** and **Delete** go to all of them, and Delete says so: "Delete all 3 branches? Press again". One branch alone is deleted in **Branches**.
- Up to 2 pictures: the first from each of the 2 newest replies that made any, else one's first 2. Videos: their first frame. Never the user's attachments. An old thread shows its own while their files are still there.
- Tap a title or the pictures to open that thread in the room.
- The star keeps a thread at the top. Tap it again to take the star off.
- **Rename** changes the title in place. Enter, Ctrl+Enter or **Save** saves it. Escape or **Cancel** keeps the old title. Then:

> Renamed to “<TITLE>”.

- **Delete** needs a second press within 3 seconds (**Delete? Press again**). Then:

> “<TITLE>” is deleted.

Deleting the thread the room is on goes to the next thread, else the one before, else a new thread.
- **Done** closes it. With no threads it says "No Conversation+ threads yet. New thread starts one.". With no match, "No thread's title holds those words."

> This thread was renamed. Look again before deleting it.

> That thread could not be read just now, so its title was not changed. Try again.

> That thread could not be read just now, so it was not deleted. Try again.

### A tapped message's buttons

Tap a message to show its buttons:

- On a reply: **Retry**, **Continue**, **Branch**, **New thread**, **Copy**, **Two rows** (when it has a gallery), **Delete**, **Delete from here**.
- On your message: **Edit**, **Branch**, **New thread**, **Copy**, **Delete**, **Delete from here**.

What each does:

- **Retry** writes the newest reply again in its place. The old version stays behind **‹** and **›** beside it ("1/2"). On an earlier reply, Retry writes it again in a branch, and everything that came after stays with the old one. A reply written again runs its macros again.
- **Continue** carries the reply on. An earlier reply is carried on in a branch.
- **Branch** makes a branch of everything up to and including this message, and the room goes there.
- **New thread** starts a new Conversation+ thread.
- **Copy** copies the reply or your message.
- **Delete** deletes this message. **Delete from here** deletes it and every message after it. Both need a second press within 3 seconds: "Delete? Press again", or with a count, such as "Delete 3? Press again".

All of it works while a reply is being written, on that reply too:

- Another thread, a new one, **Branches** and **Branch** on an earlier message stop nothing. The reply goes on in its own thread.
- **‹** and **›** turn between the versions of a reply that is being written again, the one being written last. The version you turned to stays on screen when the new one ends, and is the thread's from then on.
- **Retry**, **Continue**, **Send again** and the two deletes stop the reply being written first and keep what it wrote. Then they do what they do.
- A reply being written has no **Continue**.

The room says where it went:

> A branch of the thread, from that message.

> Carried on in a branch: ‹ › beside the reply goes back.

> Written again: ‹ › beside the reply goes back to the one before.

> Sent again: ‹ › beside your message goes back to the one before.

> Deleted.

> Stopped before anything was written.

### Edit: your message sent again

**Edit** on your message opens the editor titled **Edit your message**, with a note:

> Your message as it is now, and everything after it, is kept: ‹ › beside it switches between the two.

- **Send again** sends the new words, and a new reply is written to them. It is a branch: everything before the message, the message with its new words and pictures, and the reply. The room goes there. Enter is Send again.
- The message as it was, and every message after it, stays. **‹** and **›** beside your message switch between them, and so does a sideways swipe on its words. To delete what came after instead, use **Delete from here**.
- **Cancel** keeps everything as it was.
- Typing `@` in the editor opens the same lists as in the message box, over the editor's box. The hint under it says "Type @ for your tools."
- The new words are read as a new message's are: macros, `@forge.lora`, `@lora.compare`, `@object`, `@wildcard`, `@deepvision`, and `@image.N` and `@video.N`, which are attached after the message's own pictures. A name that cannot be used is refused in the editor, and nothing is sent.
- Every picture of the message is in a row over the words. **✕** takes one off, and **+** or a paste adds more, up to 8 with the others. **Send again** waits for one still uploading. A video is not added in an edit. A picture that was on it only because its old words named it goes when the new words do not.
- An edit does not offer `.update` or `.new`: those save a macro and send nothing, so they go in a message of their own.

> Your message needs words or a picture.

> Nothing is changed yet. Change its words or its pictures, or press Cancel.

> That thread is not on screen any more.

> The message editor is not loaded. Reload the page to edit.

### When an action is refused

> This conversation changed in another window. Your draft is safe.

> Reply in progress. Stop it before changing this conversation.

> That message is not there any more.

> There is no reply to regenerate.

> There is no reply to continue.

> There is nothing to carry on from.

## The Gallery

**Gallery** opens a sheet titled **Gallery** with every picture and video of the character's Conversation+ threads, a thread at a time.

- The conversation the room is on comes first, whole, with every branch of it; then the others, the newest first, each as it is read: "Loading your other conversations… 3 of 12". One that cannot be read is left out, "1 conversation could not be read.", and **Try again** asks again. Each group shows the thread's title ("Untitled thread" when it has none), how many pictures and videos it has, and **Open thread**, which goes to that thread in the room.
- **Per row** sets how many show in a row, from 1 to 10, 4 to start. It is kept by this browser.
- Under it are the filters. They work together, full screen moves through what is shown, and this browser keeps them until you change them:
  - **Pictures and videos**, **Pictures** or **Videos**.
  - **Upscaled only**: what `@upscale` made. A picture edited after its upscale is not one.
  - **Hide my uploads** leaves out what you sent yourself.
  - **Any model**, or one: under **Kind of model**, such as Krea 2, or under **Checkpoint**, by its name. The list has the models of what has loaded so far. An upscale or an `@edit` counts as the model of the picture it was made from. A picture Model Chain finished with a second checkpoint is found under either. A video has its kind alone.
  - While one is on, the bar says "12 of 340 shown" and has **Clear filters**. With nothing left it says so:

> Nothing here matches these filters.

- A tile is a small copy. A video a macro made shows its first frame and ▶: tap it to play it in its tile, and tap again to pause. A video you attached shows **Clip** and its first frame. It is kept as frames for the model and does not play.
- Tap a picture, or double tap anything, for full screen. It moves through the whole Gallery. Escape leaves full screen, and the Gallery stays.
- A thread shows every picture and video it has, its branches' too. In full screen, **Go to message** puts the Gallery away and goes to the reply that made it, in the branch it was made in.
- Each picture and video of a conversation is shown once, in the oldest branch it is in: a branch copies the messages and replies before it, and their pictures are the same files. What a macro made is in the conversation it was made in, and also in the one on screen when that shows it. A picture of yours sent in two is in the first of them the Gallery lists.
- In full screen, a hold attaches what it shows to your next message. One of another thread is attached by reference to that thread: the file kept on this machine goes, nothing is uploaded again, and in this thread it gets a number of its own. A second hold takes it off.
- **Done** closes it. With nothing to show:

> No pictures or videos yet. What your macros make, and the pictures you send, show here, a thread at a time.

## Reading size

- Settings → **Model Chain: Forge Assistant** sets the Conversation tab, Conversation+ and the panel alike:
  - **Conversation column width**: narrow (640 pixels), medium (820, to start), wide (1040) or full. The panel ignores it.
  - **Message bubble width (%)**: from 60 to 100, in steps of 5, 75 to start. Below 480 pixels wide, at least 90 is used.
  - **Conversation text size (px)**: 0 uses the theme's size, and 14 to 22 set it.
  - **Conversation density**: comfortable (to start) or compact, less room between and inside messages.
- **Aa**, beside the paperclip, opens two sliders for the room alone: **Messages** and **Typing**, each from 12 to 40 pixels, and **Reset**. They are kept by this browser.

## Waiting lines

The status line under the conversation:

> Starting…

The reply was accepted.

> Waiting for its turn…

Something else holds the language model or the card first.

Before a reply can also stand how many pictures are queued before it. The language model runs on the card Forge generates on, and the two take turns. The pictures that are ready are made first, then the reply is written with the whole card.

> Waiting for the language model to finish on this card

On a picture's card: the same, the other way. The replies and prompts under way are written first, then the language model leaves the card and every picture that is ready is made.

> The pictures are done: bringing the language model back…

The language model left the card for the pictures. It is started again and reads the conversation, so the next message does not wait for that. That is **Switch**; **Side by side** keeps both there (see *Settings*). Where both fit whole, neither leaves.

> Waiting for the language model to load beside this picture…

With **Side by side**, a picture starts only once the language model being loaded is up.

> WanGP needed the card: writing the reply again in shared mode…

WanGP was about to start a video while the reply was being written. The language model stopped at once, so that WanGP generates with the card's memory, and moved to its shared size. The reply is written again from its start, with the same request and the same seed, once. It often comes out the same; it can differ, because the model now runs partly from system RAM.

> Taking the whole card back from WanGP: reading the conversation into it…

WanGP has nothing left to do: no run, nothing in its queue, nothing being prepared for it, and none of the conversation's videos waiting. The language model is started for the whole card and reads the conversation again, after any reply being written ends.

> Preparing model…

The language model is being made ready for the reply.

> Preparing…

The model was already running, and the reply is about to start.

> Loading <MODEL> onto <CARD>…

The model is being started. This can take a minute. In Learn's conversation it says the size Learn runs the model at too:

> Loading <MODEL> onto <CARD> at <N> tokens…

> Restoring this conversation's saved cache…

The conversation's memory is read back from disk, so it does not have to be read again.

> Reading the conversation…

The model reads a long prompt. It shows how far, such as 45% of 26,000 tokens and the time left.

> Waiting for the cache update…

The conversation's memory is brought up to date first, such as after a change of emotion.

> Updating cache…

The quiet line while that update reads, with a thin bar. It also shows once every picture and video a reply asked for is made: each one's line written into the reply changed it, so the conversation is read again then and the next message reads only itself.

> Thinking…

A thinking model is thinking.

> Writing…

The model writes its reply.

> Saving…

> Checking whether to make something…

The reply called no macro, and the model is asked once more (see *The check*).

> Describing the video…

The model writes down what it saw in a video, after the reply is shown: Send is free at once.

> Noting @image.7 and @image.8 for later…

After a reply is shown, the notes of the pictures it made or was given are written.

> In line: <DOING> Your message goes next.

A message sent meanwhile waits for them, then goes with them. Stop takes it out of the line.

> Reading ahead the notes your next message carries…

The notes your next message carries are read ahead, so it reads only its own words. A message sent meanwhile says "Finishing the read-ahead of the notes this message carries…".

> Ready: your next message starts at once.

The read-ahead is done.

> Getting this conversation ready…

An opened thread is read ahead, the model loaded first if it was not running. The thread shows meanwhile; only a message waits for it. A message sent in another thread stops it, and the model loads for that message instead.

> Bringing the conversation back after the re-roll…

A re-roll read the conversation only up to the call it wrote again. The conversation's memory, kept on the RAM disk for the re-roll, is put back now; where it could not be kept, the rest is read again.

> Waiting for the conversation to come back after the re-roll…

A message sent meanwhile waits for that.

At the end of a reply, the line may say:

> Reply complete.

> Stopped.

> That did not work.

> Response not saved.

> Reply interrupted by server restart.

> The reply failed: <REASON>

The reply did not finish, and the reason follows. While your last message has no reply, **Send again** stands at the end of the line. After a reload the line says:

> Your last message has no reply.

On a card, the lines are "Writing its prompt…", "Re-rolling its prompt: setting the conversation aside, reading it up to this call…", "Re-rolling its prompt: writing it again…", "Running in Forge…", "In WanGP's queue", "WanGP is making it…" and "Stopping…".

## How the features combine

### Naming, pinning and Ask first

- A message that names a macro goes to that macro, not to the pin. Naming two macros runs both, in the order the reply calls them.
- A message that names an `@object.info` file goes to that file's macro, not to the pin.
- **Ask first** holds only what the model chose. A named macro and the pinned one run at once. A macro the check chose waits.

### LoRAs

- `@forge.lora` with no macro named goes to the pinned Forge macro, else to the last Forge macro the thread ran.
- With two Forge macros named, a LoRA goes to each one whose model can load it. A WanGP macro named beside them is left out. With only a WanGP macro named, it is refused.
- An `@object.info` macro named in the same message takes the LoRA too.
- After a run, `@krea.photo.update` sent alone keeps the LoRAs that ran in the macro. `@krea.photo.new.krea.mine` keeps them in a new one.
- LoRAs chosen with `@lora.compare` or the Lora Viewer take the place of the macro's own, and naming the macro again does not end them, as it ends `@forge.lora`'s. `.update` and `.new` save them too.

### BBox, wildcards and literals

- BBox on, `@wildcard.kangles.before`: one line a run goes into the front of the layout's description.
- BBox on, a bare `@wildcard.kangles`: the model reads the line and may write it into its layout.
- BBox off, `@wildcard.kangles.before`: Forge draws a new line for every picture of a batch.
- With BBox on, the macro's literals go into the layout's description, word for word.

### Batch, Reroll, Count, Again and Re-roll prompt

- Count above 1: that many replies to your message, each written fresh, each with its own calls, new wildcard lines and, with BBox on, a new layout.
- Reroll above 1: every call of each reply runs that many times, in passes, each pass after the first with every prompt written again. The reply's words stay.
- Batch size with a WanGP macro: always 1, as WanGP makes one video a run. Its card says, for example, "WanGP makes one video a run, so Batch size 4 ran as 1; Count writes more replies."
- **Again**: one run, the prompt it ran, the wildcard lines it had, the bar's Batch size now, and a new seed.
- **Re-roll prompt**: a new prompt, new wildcard lines, and **BBox** as it is now. The picture's seed is the one the call asked for, the thread fixed or the macro keeps, else a new one. The bar's Reroll of runs.

### How a re-roll keeps the conversation

- A re-roll writes into the chat's memory where the conversation is kept, and only the part before the call stays. Reading the rest again -- every message after it and every picture in them -- was the slow part.
- Before a re-roll, that memory is copied to the RAM disk. The re-roll runs, and the copy is put back after it. Putting it back is a copy, not a reading: seconds, whatever pictures are in it.
- A Count of re-rolls copies once and puts back after each.
- The copies share the space Setup gives the conversation caches, and the conversation used least recently goes first.
- A message or reply after the copy was made makes it stale; the next re-roll copies afresh.
- The copy needs **Conversation caches** set to *RAM disk* in LLM Studio's Setup, with a **RAM disk folder**. They are off by default, and then nothing is written to any drive. Without them, or without room, the conversation is read again after the re-roll as before.
- A folder on the drive Windows runs from is refused. Any other is taken as your RAM disk: never choose one on an SSD.

### Pictures, videos and objects

- One message carries up to 8 pictures from uploads, holds, names and picture objects together.
- A video goes alone, and a video object counts as a video.
- A picture object is numbered with the thread's pictures, so a call can name it.
- A call names its picture with `picture=`, or `first=` and `last=` for a video. A call that names none takes the first picture of your latest message that carries one.

### Threads

- **Edit** makes a branch, and the calls of its new reply run there.
- **Retry** runs the reply's macros again.
- A branch keeps the thread's bar settings, its picture numbers and its macros of objects.

## Learn's conversation

**Ask about this**, at the foot of **Learn**, opens a conversation with the character the room is talking to, about Conversation+ alone. The character answers from this reference.

- There is one for each character, and no list of threads shows it.
- It makes nothing. No macro runs in it, and an `@` name in it is a word to talk about: `@krea.portrait`, `@image.3` or `@object.manual.txt` there runs, attaches and reads nothing.
- Your macros are listed after this reference, by name, so a question about one of yours can be answered.
- It takes words only. A picture or a video, attached or pasted, is refused:

> Learn's conversation takes words only. Ask in words, or go back to your thread to send a picture or a video.

- **‹ Back to** and the thread's title returns to the thread **Ask about this** was pressed on.
- **Start over** deletes every message of it, after a second press within 3 seconds ("Start over? Press again"). It says "Started over.".
- A tapped message offers **Retry** and **Continue** on the newest reply, and **Copy**, **Delete** and **Delete from here** on every message. It is never deleted, and it never branches:

> Learn's conversation is emptied with Start over, not deleted.

> Learn's conversation does not branch. Ask again here instead.

- Learn runs the model at a size of its own, on a start of its own: the smallest of the Setup's sizes (8,192 to 1,048,576 tokens) that holds this reference, your macros, the question, room for the answer and 16,384 tokens more, and never more than the model reads at all. Your threads and Conversation+ keep the model's own size, which Learn never changes. The bar under Learn's title says both, such as "Learn runs the model at 65,536 tokens; your threads keep 32,768."
- When Learn is left -- **‹ Back to**, another thread or character, the page closed -- or after 15 minutes without a question, its start is stopped, and nothing of the conversation is kept in memory. Its messages stay. An answer still being written is finished first. The next question anywhere starts the model at the size it needs.
- A question is refused only when the model cannot read this reference, your macros, the question and room for the answer at all:

> Learn's guide and your question need about <N> tokens, and this model reads at most <MOST>. Choose a model that reads more in Setup to ask Learn.

- It runs only while LLM Studio's model is set to run on the NVIDIA card with the most memory, in Setup → **Run on**: on the user's machine the RTX 5090. Anywhere else **Ask about this** is greyed, and a question is refused at Send, before anything loads:

> Learn runs only on the <CARD>, so it never loads anywhere slower. LLM Studio's model is set to run on <HERE>: move it there in Setup → Run on, then ask again.

> Learn runs only on an NVIDIA card, so it never loads anywhere slower, and LLM Studio has none to run on here.

- It is never saved to disk, and nothing of it is kept once Learn is left. Your thread, when you go back to it, comes back from its own saved cache.

## Troubleshooting

### Nothing was made

- The thread must be a Conversation+ thread. Send from the room, name a macro, or turn it on with **⋯** → **Conversation+** in the Forge Assistant's panel.
- Look for a note under the reply, and for a card that says "Waiting for Run".
- A reply that only says it is making something wrote no call. Name the macro to be sure it runs: `@krea.portrait a fox`.

### A video from a frame did nothing

It needs a picture: attach, hold or name one, such as `@image.3`. An edit runs without one; Forge decides what that makes.

### The reference picture was ignored

Turn on the model's reference setting on the Settings page, then use **Macros…** → **Edit** → **Retake snapshot**.

### A Forge macro fails at once

For "Its settings could not be laid out for Generate" or "Its snapshot does not hold Generate's own settings", set the tab up as you want it, then use **Macros…** → **Edit** → **Retake snapshot**.

### A WanGP macro will not save or run

WanGP must be running, on MiniMax H3, LTX 2.3 or LTX 2.5, with that model downloaded, and Mini Paint NEO must be up to date. WanGP may refuse a job in its own words.

### A video card shows no steps, or a LoRA schedule ran as one strength

Both need Mini Paint NEO's newer bridge, 1.22.0 or later for the steps. Update Mini Paint NEO, reinstall its bridge, and restart WanGP.

### The model changed a setting, or the seed changes every run

The model changes only ticked settings -- size and seed at first -- and only when you ask. Untick one in the macro's **Settings** to keep it as the macro has it. Every run draws a new seed until one is fixed: ask, such as "same seed" or "seed 1234", or send `@NAME.update` after a run.

### Every picture looks the same

A seed is fixed: the card says "(fixed)" after it. Ask for a new seed, or a random one, and each run draws one again. **Again** always draws a new seed for one more take.

### Each picture waits for the model to load again

Pictures made one after another keep the model loaded, with its LoRAs, while the macro's checkpoint, VAE/TE and LoRAs stay the same, even when the tab has another VAE/TE selected. A run of another checkpoint, another VAE/TE or another LoRA strength loads what it needs, as Generate does.

### The picture is not the size I asked for

The model chooses among the macro's ticked sizes, and a size its generator cannot make runs at the nearest one it can: the card says so. Tick more sizes in **Sizes it may choose**, or give the size in numbers. A WanGP macro that offers no sizes needs Mini Paint NEO's bridge 1.24.0 and **Retake snapshot**.

### MOSS-Image pictures come out burnt

A burnt, oversaturated MOSS-Image picture comes from its steps and CFG more than from its prompt's length. OpenMOSS's guide asks for 50 steps or more, and a CFG of 3 for a long prompt. A macro runs at the steps and CFG it was snapshotted with. Its guide also tells the model to leave out words such as masterpiece, 8k or vivid. A macro made before keeps its own guide: press **Use system default** under it.

### The count gave me replies, not more runs on one card

Since this version the count is replies: each message of yours is answered that many times, each reply written fresh with its own calls. Swipe a reply to see the others. For more pictures from one call, raise Batch size.

### BBox did nothing

BBox applies to Krea 2 new image and image edit macros, and to MOSS-Image new image and MOSS Ref macros. A prompt that was not a layout ran as words, and its card says so.

### The model does not see my picture or video

Choose a model with a vision projector in LLM Studio → **Setup**. A video it cannot read as video goes as frames.

### The folder save goes to the downloads

Set **Where the top-left zone saves the picture** to **A folder on this machine**, fill in **That folder**, and reload the page.

### A thread is missing from LLM Studio's Conversation

It is a Conversation+ thread, listed in the room. Turn it off with **⋯** → **Conversation+** in the panel to list it there again.

### A card says "No longer kept"

Its record is gone and nothing is left to make it again from. Older versions dropped old records; those are made again from the pictures and the reply, and the card says some of what it ran with is not known. A lost video shows its first frame only: it is in WanGP's outputs folder.

## Questions and answers

### What do I need before my first picture?

A model loaded in LLM Studio, and one macro. Set Txt2Img up with Krea 2 or MOSS-Image, choose **Snapshot as macro** in the Forge Assistant's **⋯** menu, name it, and press **Save macro**. Then press **New thread** in the room and ask.

### How do I make sure a particular macro runs?

Name it, such as `@krea.portrait`, or **Pin** it.

### What is the difference between Again and Re-roll prompt?

**Again** runs the same prompt once more, with a new seed. **Re-roll prompt** writes a new prompt from the same place in the conversation, the model writing with a new seed of its own; the picture keeps the seed the call asked for, or the one this thread fixed. **Again** is one run at the bar's Batch size; **Re-roll prompt** makes as many runs as **Reroll** says.

### Can I change a prompt before it runs?

Yes, with **Ask first** on, for a macro the model chose. Change the box and press **Run**: your words run as they are.

### Does the model see the literals?

Only when you ask about them. They are put round the prompt after the model writes it.

### Can a macro change its checkpoint?

No. The model and the VAE/TE are the macro's own. Make another macro for another checkpoint.

### How do I make a video from a picture?

Make a WanGP macro of kind First frame to video, and the video starts on your picture. For a new video of who or what the picture shows, make one of kind Reference to video, on MiniMax H3's Ref2VA model. Then send the picture with a message that names the macro.

### Why is my video described rather than shown?

The model watches a video once, and then its description stands in for it. `@video.2.again` or **Watch it again** shows it again.

### How do I add a LoRA just for this chat, and keep it?

`@krea.photo @forge.lora.realism.safetensors @0.8` adds it until the macro is named again. To keep it in the macro, send `@krea.photo.update` alone after a run.

### Can the model look through my objects folder?

No. It sees only the files you name, for that one message.

### What happens to pictures when I delete a macro?

Replies that called it keep what it made.

### What happens when I edit a message?

A new reply is written to your new words. Your old message and everything after it are kept, a **‹** away beside your message.

### Where are my pictures?

In the conversation, numbered in the order they came, such as `@image.3`. Forge also saves a Forge macro's pictures, as Generate does. **⬇ Download** and **💾 Save** keep a copy somewhere else.

### Can I stop a running macro?

Yes, with **Cancel** on its card, or every one of its queue with **Stop all images** or **Stop all videos**. WanGP stops only that task, never another of its queue.

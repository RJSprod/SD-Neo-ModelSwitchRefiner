# Learn Conversation+

Conversation+ is a chat that makes pictures and videos. You save your favourite
Forge or WanGP settings as **macros**, then ask for what you want in plain words.
The model picks a macro, writes its prompt, and the picture or video shows up in
the chat.

Type in the box above to find a topic. Tap a heading to open or close it.

## Start here: your first picture

1. Open **Txt2Img** and set it up the way you like it: model, size, steps, LoRAs.
2. Open the Forge Assistant's **⋯** menu and choose **Snapshot as macro**.
3. Give it a short name, like `krea.portrait`, and press **Save macro**.
4. In LLM Studio, press **☰**, choose **Conversation+**, then **New thread**.
5. Ask for something: "a fox asleep in the snow". The picture shows up on a card
   under the reply.

## What a macro is

- A macro is a saved copy of a tab's settings: the model, size, steps, LoRAs and
  everything else Generate uses.
- It always runs with those saved settings, whatever the tab shows now.
- The model only writes the prompt. It changes nothing else unless you let it
  (see *Settings the model may change*).

A macro makes one of these:

| Kind | Made from |
|---|---|
| New image | Txt2Img |
| Image edit | Img2Img |
| Reference to image | Txt2Img with ImageStitch on |
| MOSS Ref | Txt2Img with MOSS Ref Fast on |
| New video | WanGP |
| First frame to video | WanGP |
| Reference to video | WanGP on MiniMax H3 Ref2VA |

## Making a macro

- Set the tab up first, then take its snapshot: **Snapshot as macro** in the
  Forge Assistant's **⋯** menu, or **Macros…** → **New from** in Conversation+.
- **Txt2Img** and **Img2Img** macros use Krea 2, MOSS-Image, SDXL,
  Flux.2 Klein 9B or Qwen-Image 2.1. SDXL reads no ImageStitch pictures: make its edits on Img2Img.
- For **reference to image**, turn ImageStitch on in Txt2Img before the
  snapshot. The picture comes from your message. Turn on the model's reference
  setting on the Settings page first (MOSS-Image's Reference Method, Krea 2's
  Enable Reference). Klein's and Qwen-Image 2.1's are on unless you turned
  them off.
- For a **MOSS Ref** macro, load MOSS-Image and turn **MOSS Ref Fast** on in
  Txt2Img before the snapshot. It draws the character from one picture of
  yours, so attach that picture. Download its file once: Settings → **Model Chain: MOSS Ref Fast**.
  Ask for a new picture, not an edit: "her on a skateboard", not "change her pose".
- **WanGP** macros use MiniMax H3, LTX 2.3 or LTX 2.5. WanGP must be running,
  with Mini Paint NEO up to date.
- For a **reference to video**, put WanGP on MiniMax H3 Ref2VA before the
  snapshot. See *A video of someone in a picture*.
- Use short, clear names. A macro is called by its name: `@krea.portrait`.

## A video of someone in a picture

A **Reference to video** macro makes a new video of who or what your picture
shows. The picture is a reference, not a frame of the video.

- Attach one picture and ask. That is enough.
- Attach several and say nothing: the model picks the one that fits best.
- To start or end the video on a picture, say so: "use image 1 as the
  reference, and make image 2 the last image".
- A picture you give no place is always the reference.
- The video takes your picture's shape: a wide picture makes a wide video. For
  another shape, ask: "make it 9:16".
- For no picture at all, say "prompt only".

## Changing a macro

Press **Macros…** to see every macro. **Edit** opens one:

- **Name**: what you and the model call it.
- **About**: what it is for, in a few words. **Its note** below is what the
  model chooses by.
- **Prompt**: the model writes it, or it always runs the same words.
- **Positive Literal** and **Negative Literal** (Forge macros): see *Literals*.
- **Made with**: the prompt the snapshot was taken with, to read. The model sees
  it only when you ask: "look at @ltx.walk", "edit @ltx.walk so it is night",
  or "what was its prompt?".
- **Size**: leave it unset to use the snapshot's size.
- **Sizes it may choose**: the sizes the model picks from when you ask for
  another size. Untick one to keep the model off it.
- **LoRAs**: each LoRA's name and strength.
- **Settings**: tick what the model may change.
- **How to prompt it**: tips the model follows when it writes this macro's
  prompt. They belong to this macro alone.
- Each model and kind has system tips. A new macro starts with them, or with
  yours if you saved your own. **Save as my default** makes the box yours.
- **Use system default** and **Use my default** put those tips in the box.
  **Clear my default** goes back to the system's for new macros.
- Your default never changes a macro already made.

**Retake snapshot** in the editor takes the tab's settings again and keeps
everything else. When an older macro asks for it, press it once.

**Delete** in **Macros…** removes a macro. What it made stays in the chat.

To save over a macro you have, give a snapshot its name and press **Save macro**.
It asks first, and **Replace** puts the new one in its place.

## Literals: words always added

A Forge macro has a **Positive Literal** and a **Negative Literal**.

- The Positive Literal goes **in front of** the model's prompt, and the Negative
  Literal goes **after** it, exactly as you typed them.
- Use them for a LoRA's trigger words, or a `__wildcard__`.
- The model sees them only when asked, and can't leave them out.
- A `__wildcard__` in the tab's prompt moves to the Negative Literal when you take
  the snapshot.

## LoRA schedules (WanGP)

A WanGP macro's LoRA strength can change during the run. Write it the way WanGP
does:

- `0.8`: the same strength all the way;
- `1;0.5`: one strength for each phase;
- `1,0.8,0.6`: one strength for each step;
- `1,0.8;0.7,0.5`: one for each step, in each phase.

You need not type it. When you edit the macro, each LoRA has a button for each
phase:

- Press a phase, then set **One strength** with the slider or the number.
- Press **∿ Per step** for a bar for each step. Tap a bar and set it below.
- Press **Drag** to pull the bars up and down. **Others follow** says how much the
  other steps move with it.
- **Fill from phase 1** makes phase 2 go on from the end of phase 1.
- **Copy** and **Paste** give another LoRA the same strengths.

Nothing changes until you press Save. **Macros…** says how many of its LoRAs are
scheduled.

## Settings the model may change

- At first the model may change only the prompt, the **size** and the **seed**.
- Tick a setting in the macro's **Settings** list to let the model change it.
  Untick Size or Seed to lock it.
- It changes a ticked setting only when you ask: "use 40 steps", "seed 1234".
- The card says what changed, like *Changed: steps 40*.
- Naming a macro tells the model what it may change. It sees a value only when you
  ask. Ask for a locked setting, and it tells you to tick it.
- The model and the VAE can never be changed.

## Sizes

Ask for a size in words: "bigger", "smaller", "wider", "portrait", "16:9".

- The model picks one of the sizes ticked in **Sizes it may choose**.
- A Forge macro's sizes are common shapes at 1, 1.5 and 2 megapixels. Forge's Width
  and Height sliders take each one.
- A WanGP macro's sizes are the ones WanGP's Resolution list recommends for its
  model.
- Untick a size to keep the model off it, or all of them to keep the macro's size.
- Give numbers, like "1920x1080", for a size of your own.
- A size its generator can't make runs at the nearest one it can. The card says so.
- The card shows the size it made, like *1344×768 · 16:9 · seed 2210483*.
- A macro whose Hires fix resizes to a set width and height upscales to the new shape.

## Seeds

- Every run gets a new seed until one is fixed.
- Say "same seed" to fix this macro's last seed in this thread.
- Or give one: "seed 1234", or "use the seed of @image.3".
- Ask "which seed is it using?" and the model is told the seeds, for that message only.
- A fixed seed stays for every later run of that macro in this thread.
- Say "new seed" or "random seed" to go back to a new one each run.
- The card says *(fixed)* after a fixed seed.
- **Again** always draws a new seed, and the fixed one stays. **Re-roll prompt** keeps
  the fixed seed.
- A WanGP macro keeps the seed its snapshot had, unless that seed was -1.

## Asking for pictures and videos

- **Just ask** in plain words: "a fox in the snow, then make it wake up". The
  model picks your macros and runs them in order, as many as you ask for.
  Each runs the prompt the reply wrote, one straight after another.
- **Pick the macro yourself:** type `@` and choose one: `@krea.portrait a fox`.
- **A macro with a fixed prompt** runs straight away when you name it.
- **An edit** takes the pictures your message carries, in the order you
  attached them. Krea 2 reads up to 3, MOSS-Image and Klein up to 4, Qwen-Image 2.1 up to
  10, SDXL 1.
  Attach more,
  and the first ones go; the card says which were left out. With no picture,
  an edit still runs, and Forge decides what that makes.
- **Say which picture:** in a message of several, "picture 1" or "the second
  picture" means the order you attached them in.
- **A video from a picture** needs one: attach one, hold one, or name one
  (`@image.3`). See *Pictures and videos in your message*.
- **Several edits of your pictures:** every edit edits the pictures your
  message carried, never one made just before. Ask for three, get three.

## The top bar

- The conversation fills the room. One slim top bar has **☰** (LLM Studio), the
  thread you are on, **New thread**, **Batch**, **Reroll**, **Count**, **LoRAs**, **⚙** and **⋯**.
- **⋯** holds the rest: **BBox**, **Pin**, **Branches**, **Gallery**,
  **Macros…**, **Learn** and the model. A dot on it means BBox or a pin is on.
- To show it, keep scrolling for half a second: a finger held after a pull down,
  the wheel either way, or an arrow key. A flick shows nothing.
- A new scroll forward hides it. Shown at the newest message, it stays until
  you scroll again.
- The status line always stays over the box you write in.

## The switches

- **Ask first**, in **⚙**: a macro the model picks waits for you. Change its prompt
  if you like, then press **Run**, or **Not now** to skip it.
- **Pin:** one macro used for every message in this thread.
- **BBox:** Krea 2 and MOSS-Image macros get a layout. The model gives each
  person, thing or word in the picture a box, and the picture follows it.
  MOSS-Image does this for new pictures and MOSS Ref only.
- **Batch** (size × Reroll × Count): the size is how many pictures each Forge
  run makes together, up to 10. WanGP makes one video a run, so its size is
  always 1 and its card says so.
- **Reroll** is how many times each call of a reply runs, up to 10. The first
  runs the prompts the reply wrote. Each pass after it writes every call's
  prompt again, with a new seed. The reply's words stay as they were.
- The count is how many replies you get to each message, up to 10. Each reply
  is written fresh from your message and never sees the others, so you get
  variety. Each runs its own calls.
- A reply with others shows **‹ ›** and its number, such as 1/3, beside it.
  Swipe a reply sideways, or press **‹ ›**, to see the others. Reply to any of
  them, and the conversation goes on from that one in a branch of its own. The
  swipe moves between the branches in the same view.
- The **Last:** line, over the box you write in, shows the newest picture or
  video's size, shape, seed and macro.

## The strip

- The round button with four squares, beside **Aa**, shows or hides the strip
  over the box you write in.
  It holds every picture and video of this conversation and its branches. The
  last one on your screen is the last in the strip.
- Flick it sideways. A small number marks each of your messages; point at it
  to read the message.
- Tap one to see it full screen, and move through all of them. **Go to
  message** takes you to the reply that made it.
- Hold one, or right click it, to attach it to your message.

## The @ list

- Type **@** for your macros, tools, pictures and videos.
- What your last 50 messages used most sits at the bottom, nearest the box.
  Tools count in every conversation, pictures and videos in their own thread.
- **Clear @ history**, in **⚙** Settings, forgets it. Press it twice.
- @ names work only in Conversation+. Elsewhere they are plain words.

## The cards

A reply has one card. Along its top is its gallery: every picture and video
its macros make, left to right.

- The reply is there as soon as you send, as three dots until its first word.
- As soon as the model names a macro, the gallery has a frame for each picture
  it will make. It says *Waiting for image…* or *Waiting for video…*.
  Only this reply's own picture fills that same frame, once it has loaded.
  Nothing is drawn again, so nothing jumps.
- **Tap** a picture to select it. The card under the gallery is the selected
  one's: its status, *Its prompt*, its size and seed, and its buttons. Until you
  tap one, it follows the picture being made.
- A card's name, status, prompt and buttons show and hide with the reply's
  buttons. **Tap the reply**, or its card away from pictures and buttons, for
  both.
- **Progress:** each frame fills a bar from 0% to 100%. WanGP also shows
  the step, what it is doing and the time.
- **Cancel** stops a run. New runs go at the gallery's right end.
- **Again** makes one more run at the bar's **Batch** size, with the same
  prompt and a new seed. **Re-roll prompt** makes as many runs as **Reroll**
  says, each with a new prompt.
- An edit's **Again** and **Re-roll prompt** edit the picture your message gave it,
  never a picture made since.
- Pictures and videos on a card have no names under them. Point at one to see
  its number, like `@image.3`, or open the **@image** list.
- Swipe the gallery, or drag it or its scrubber by mouse. A sideways
  wheel works too. A short bar marks the selected picture.
- **Picture height**, the slider under the gallery, sizes its square cells. Each
  picture is whole inside its cell.
- A video shows its first frame and **▶**. Tap it to play it there. Tap again to
  pause. The video itself loads only then.
- New pictures fill their places. The gallery never scrolls by itself.
- **Two rows**, in the reply's buttons, shows more at once. **One row** goes
  back. One slider and one scrubber work on both rows. Every reply follows.
- A single picture or video is that tall too. **Settings** has the same slider.
- **Stop all images** stays on the card while any picture of the reply is still
  to be made.
- The reply's words do not name its macros: the gallery shows what they make.
- **⬇ Download** saves the picture or video to your downloads. It says **⬇
  Folder** when the Gallery Quadrant setting saves to a folder instead.
- **💾 Save** saves a picture the way Forge's Save button does.
- Cards show in Conversation+, the Forge Assistant's panel and the WanGP studio.
- A picture is set up as soon as the model names its macro. It starts as the
  call closes.

## One card for the chat and the pictures

- Your language model and Forge can run on the same card. **⚙** Settings has two
  ways, under **The LLM and pictures on one card**. LLM Studio's Setup has the
  same choice. Pictures never spill into system RAM with either.
- **Switch** is what you start with. The model has the whole card and writes at
  full speed. It leaves for the pictures and comes back. If both fit, both stay.
- **Side by side** keeps both on the card at once. The model writes more slowly:
  long replies finish sooner on Switch. Each picture starts while the reply is still being written.
- Side by side, a picture that needs more room waits for the reply. Then the
  model leaves for it and comes back smaller.

With **Switch**:

- All the prompts are written first. Then all the pictures are made. Then
  messages you sent meanwhile are answered.
- A picture waiting says *Waiting for the language model to finish on this
  card*. A message waiting says how many pictures are queued before it.
- When the pictures are done, the model comes back by itself: *The pictures are
  done: bringing the language model back…*.

## Another thread waits for yours

- Sending a message in one thread pauses the others. A reply being written
  stops where it is and keeps its words. Pictures waiting in the queue wait;
  the one being drawn finishes.
- The paused thread says *Paused: a message in another conversation goes
  first*. Its pictures say *Waiting: a message in another conversation goes
  first*.
- Open that thread again and it all goes on: the reply from its words, the
  pictures where the queue left them.
- The thread on screen's pictures always go first. Only looking at another
  thread pauses nothing.
- A thread you open shows at once, even while the model is still loading.
  Only your message waits for the model.
- Sending a message in another thread stops the opened thread's getting
  ready. The model still loads, for your message.

## Stopping

- While the model writes a reply, or a card's prompt, **Send** turns into
  **Stop**.
- With words or a picture in the box, it says **Stop & send**: the model stops,
  then your message goes.
- Until the model has stopped, the button says **Stopping…**.
- If the model has not stopped after 20 seconds, the button comes back. Your
  message stays in the box.
- Enter never stops the model. It sends once the model is done.
- A card being made, or waiting its turn, has a second button beside **Cancel**.
- **Stop all images** stops every picture Conversation+ is making or waiting to
  make, in every thread. **Stop all videos** does the same for videos.
- Neither touches a card waiting for **Run**, your own Generate in Forge, or your
  own jobs in WanGP.
- A run stopped before it made anything leaves a soft tile with a stop mark.
  Point at it to read *Cancelled*.

## Full screen

- A turning ring at the top left, with a percentage, means pictures are still
  loading. What you are looking at loads first.
- The pictures near you load ahead, so they open at once. After you scroll,
  give it two seconds.
- **Double tap** a picture or a video to see it full screen. **Double tap**
  again, or press **Escape**, to leave.
- It fills the browser's window. Press **⛶** in the corner to cover the
  browser's own bars too. It stays that way until you press it again.
- A picture has the gallery's five tap zones, as on Txt2Img. Along the top:
  **⬇ Download** (or **⬇ Folder**), **✕ Back** and **💾 Save**. Along the
  bottom: **◀ Previous** and **Next ▶**. Their words show for a
  moment when it opens. Tap once and wait a moment for a zone to act. Two
  quick taps leave instead. A tap draws nothing over the picture. The zones
  always cover the whole screen.
- The **mouse wheel**, or two fingers on a remote desktop, zooms where you
  start, and holds. **Tap, then drag** down to zoom in, up to zoom out.
  Zoomed in, drag or flick to look around. **Hold** to attach; a right click
  does nothing.
- **Swipe**, or press **← →**, to move to the next or the one before. A swipe
  never presses a zone. It goes through every picture and video on your screen,
  in order. Other branches are in the strip and the Gallery. The corner says where you are, like *3 of 17*.
- Pictures made while you are in full screen join the end. The corner says
  *1 new ›*. Press it to go to the newest.
- A video has no zones. A tap plays or pauses it, a double tap or **✕** leaves,
  and **‹ ›** move. Its bar has a scrubber and the sound. **Hide controls**
  puts the bar away.
- Keys for a video: **Space** plays or pauses, **Shift + ← →** jump five
  seconds, **M** mutes.

## The Gallery

- **⋯** → **Gallery** shows every picture and
  video of your Conversation+ threads, a thread at a time. The one you are in
  comes first, all its branches with it. Then the others load, one by one.
- If some cannot be read, press **Try again** at the end.
- **Per row** sets how many show in a row.
- **Filters** are under it: pictures or videos, **Upscaled only**, **Hide my
  uploads**, and a model. **Clear filters** shows everything again.
- A video shows its first frame and **▶**. Tap it to play it right there. Tap
  again to pause.
- A video you attached shows **Clip**. It shows its first frame.
- Tap a picture, or double tap anything, to see it full screen. Swipe or press
  **← →** to move through the whole Gallery. **Escape** takes you back to it.
- **Open thread** takes you to that thread.
- In full screen, **Go to message** takes you to the reply that made it, in the
  branch it was made in.
- Each picture and video shows once, in the thread it first came in. A branch
  shows what it copied, but the Gallery does not repeat it.
- In full screen, **hold** to attach it to your next message.
  One from another thread is attached as it is kept: nothing is uploaded again.

## Pictures and videos in your message

- **Paperclip:** pick one or several pictures (up to 8 a message), or one video.
- **Hold** a picture or video in the chat for half a second, or right-click it,
  to attach it. It gets an outline. Hold it again to take it off.
- What you attach is a row of small pictures over the box. **✕** takes one off.
- Type **@image**, **@video** or **@media** for a list of this thread's pictures
  and videos. The newest is at the bottom, under the ones you use most. **List**
  or **Grid** changes how it looks. Tap one to add it, and tap it again to take
  it off.
- Every picture has a number, like `@image.3`. Type it to send that picture.
- A video goes on its own, never with pictures.
- A picture a macro made brings its prompt along.
- Add `.info` to send only how it was made: `@image.3.info` or `@video.2.info`. The
  model gets its prompt and a macro of its settings, never the picture or video.
  **Info** in the list adds it.
- Then ask in new words: "make `@video.2.info` again from a new camera angle".
- A WanGP video keeps the pictures it was made from. They get numbers of their own,
  so its first frame can start the new video.
- You always see a picture as you attached it, full size. The model is sent a
  smaller copy. **Picture detail the model sees**, in Setup, chooses how small.
- **Standard (640)** is 640 pixels on the longer side. **High (1 MP)** is up to a
  megapixel, same shape. **Automatic** is High on an NVIDIA card.

## Naming pictures in words

- Say *my last image*, *your last 2 images*, *the first and the last picture* or
  *my last video*. The model is told which pictures you mean.
- *My* is what you attached. *Your* is what the macros made. With neither, *last*
  is the newest of either.
- *2 messages ago*, *my last message* and *your last reply* point inside that message.
- *Each of them* or *one by one* makes one call for each picture.
- The model gets their notes and how they were made. The pictures are not sent again.
- Name nothing, and the model judges. Pleased with the last result? It works from
  what that made, one call each. *Try again*? It works again from your last attachments.
- The card says which it used.

## Pictures only with their message

- By default the model sees your pictures with the message you attach them to.
  That reply sees every one of them.
- After that reply, it writes a short note of each picture. From your next message
  on, it has the notes, not the pictures.
- The status line says *Noting the pictures…* while it writes them.
- **Pictures the model sees**, in the Conversation menu, changes this per thread.
  **Only with its message** is the default. **The last one** and **Every one** keep
  sending pictures.
- **Picture notes…** at the foot of the `@image` list shows every note. You can
  read, edit or delete one there.
- A note, and each thing found in a picture, holds up to 5,000 tokens.
- A picture you upload to a new thread gets new notes. In the same thread, and its branches,
  it keeps them.

## Notes of what your macros make

- The model sees a picture a macro made only if you attach it or name it.
- Turn on **Note what macros make** in **⚙** Settings to have it look anyway. It is off until you do.
- On, once a reply's pictures are all made, the model writes a note of each.
- A note says what is in the picture, and where it differs from what was asked.
- It looks at the newest run of each macro the reply called, up to 8 pictures. Videos are left out.
- Your next message carries those notes. It runs while you read, and stops when you send.

## Looking closer: @deepvision

- Write `@deepvision` anywhere in your message. Before it answers, the model looks
  closer at the picture.
- It chooses all its looks at once. It can enlarge a part, measure colours,
  compare two pictures, or take a frame of a video.
- Name one to choose it: `@deepvision.zoom`, `@deepvision.scan`,
  `@deepvision.compare`, `@deepvision.colors` or `@deepvision.frame`.
- `@deepvision.check` looks for what went wrong in a made picture: hands, faces,
  words.
- `@deepvision.layout` always writes a BBox layout of the picture into its note.
  The reply describes the picture in plain words, never the layout.
- With **BBox** on, it can make a picture from that layout. Name a macro, or just
  ask for a picture: the model picks one of your Krea 2 or MOSS-Image macros.
  `@deepvision.layout @krea.scene the layout of image 1 with the knight of image 2`.
- With **BBox** off, nothing is made from the layout.
- It looks at the picture you attached, the `@image.3` you name, or else the newest.
- You don't see what it looked at. After the reply, what it found joins that
  picture's note.
- An NVIDIA card allows 4 looks a message, the Intel GPU 2, the processor 1.
- The status line says what it is doing, such as *Deep vision: zooming in…*.

## Pose and depth: Enhanced deep vision

- Turn it on in **⚙** Settings, under **Enhanced deep vision**. It is off until you do.
- **Set up** installs what it needs, about 330 MB once. Then it turns itself on.
- On, `@deepvision` also works out each person's pose and the picture's depth. Both go into the picture's note.
- Your later prompts, normal or BBox, use them. `@deepvision.layout` boxes the people it found.
- `@deepvision.rotate` turns a person or gives them a new pose: `@deepvision.rotate her to the side, right arm up`. Only this does.
- `@deepvision.pose`, `@deepvision.depth` and `@deepvision.spatial` update a picture's note. `pose` also ends a new pose.
- **Depth map detail** in Settings is how much of the depth map a note keeps.
- **Spatial** on a row of **Picture notes…** shows the pose, the depth and the 3D skeleton. Drag the skeleton to turn it.
- There you can try other settings, then **Make active** one.
- Off, the notes keep what was found, but no prompt carries it.

## Counting a prompt: @token

- Write `@token` with a picture or video: `@token @image.3`. The model is told
  how many tokens, words and characters its prompt has.
- With none named, it counts the newest picture a macro made.
- With a macro named, it counts the prompt the macro was made with.
- You don't have to write it. Ask "how many tokens is that prompt?" or "how
  long was the prompt?" and the counts go with your message.
- The count uses your conversation model's tokenizer. The picture's own model
  may count a little differently.

## Seeing a picture's notes: @inspect

- `@inspect` shows all that is noted of your newest picture, in the reply.
- `@inspect.image2` shows picture 2. You can name up to 4.
- The pose, the boxes and the depth are drawn, not written. Tap one to make it larger.
- Drag the 3D skeleton to turn it. Tap a box in the list to light it alone.
- With nothing else in your message, the model is not used. Ask a question beside it and the
  character answers from the notes.
- **Picture notes…** there lets you change or delete a note.

## Making a picture larger: @upscale

- Write `@upscale` and say which picture: `@upscale the one with the cat`. With
  nothing said, the model picks the one you mean.
- Or name it: `@upscale.image2`. That alone is done at once, without the model.
- It comes back four times as wide and tall, sharp, as a new picture.
- A picture over 1 megapixel is brought down to that first.
- **Say a size** for another: `@upscale to 4mp`, or `@upscale.image2 to 2048 wide`.
- A blurry one comes out sharp but not as large. Its card says so.
- It needs one download: Settings → **Model Chain: MOSS Ref Fast**.
- It runs on an NVIDIA card. If the cards are working it waits, then finishes by itself.
- Settings → **Model Chain: Upscale** says which card.

## Quick changes: @edit

- `@edit.scale 50%` makes a picture half as wide and tall. `@edit.noise 10%` adds noise.
- Megapixels work too: `@edit.scale to 0.5mp`, or `to at most 1mp`.
- There are also `crop`, `rotate`, `flip.horizontal`, `flip.vertical`, `pad`, `blur`, `sharpen`,
  `brightness`, `contrast`, `saturation`, `warmth` and `grayscale`.
- It is done at once, on no graphics card. The first picture is kept.
- Name the picture with `@image.2`, or attach it. With neither it is the newest one.
- Steps run in order, into anything: `@edit.scale 50% @edit.noise 10% @upscale`, or
  `@edit.crop to the face, then @krea.edit make her smile`.
- In plain words it works too: `@edit make it a bit brighter`. The model writes the steps.

## A part of a picture: @mask

- `@mask the jacket` finds the jacket and shows its outline. It is `@mask.1` from then on.
- **Change that part alone:** `@krea.edit make it red leather @mask the jacket`. The rest of the
  picture stays exactly as it was.
- **Or all but that:** `@edit.blur 30% outside @mask the dog`.
- **Cut it out:** `@mask.cutout.fit the dog` gives you the dog alone, with 10 pixels round it at most.
  It is on white, or `on transparent`. `@mask.cutout the dog` leaves it where it was in the picture.
- The dark picture beside a cutout is the mask. It says *Mask: @mask.1*. Use it by that name.
- `@mask.invert`, `@mask.grow 10`, `@mask.shrink 10` and `@mask.soften 10` change one you have:
  `@mask.grow 10 @mask.1`.
- It waits for a free NVIDIA card. Settings → **Model Chain: Upscale** chooses which.
- It needs a model that sees pictures, and one download: Settings → **Model Chain: MOSS Ref Fast**.

## Joining pictures: @concatenate

- Attach two or more pictures and write `@concatenate.horizontal`. They stand side by side.
  `@concatenate.vertical` stacks them.
- The first picture sets the height, or the width when stacked. The others are made to fit it.
- `@concatenate.upscale` makes small ones larger with SeedVR2, so they stay sharp.
- Or name them: `@concatenate @image.3 @image.5`. With none named it joins what the last reply made.
- You can add `gap 10px`, `on transparent`, or a size for the whole: `to 4mp`.
- **A sheet of cutouts:** attach your pictures and write
  `@mask.cutout.fit the girl, then @concatenate.upscale`.
- **Several things from one picture:**
  `@mask.cutout.fit the lamp, @mask.cutout.fit the chair, then @concatenate`.

## Pasting into the box

- **Paste** pictures or a video into the box, as if you had attached them.
- It works here, in the Forge Assistant's panel, in the WanGP studio and in LLM
  Studio.
- Words you paste with them stay in the box. A file's own name pasted beside it
  doesn't.
- A screenshot, or a picture copied from a page, is named by the time you pasted it,
  like `pasted-143502.png`.
- A video goes on its own and opens the trimmer. Paste pictures with it, and only the
  video is taken.
- LLM Studio's box takes one picture. Paste more, and the first one goes.

## From the Clipboard

- In Mini Paint's Clipboard, select a picture and send it to **Conversation+**. It is
  the last choice in the Clipboard's Send menu.
- LLM Studio opens here, and the picture is attached to the message you are writing,
  as if you had attached it. Its ✕ takes it off again.
- With no thread yet, a new one is started for it.
- It goes as the file it is, so its settings go with it.

## Wildcards in your message

A wildcard is a text file of lines in the **Wildcards** folder. Type
`@wildcard.` for a list of yours. **Wildcards…** at its foot opens the folder's
manager, to add, see and change them.

- `@wildcard.kangles`: one line is picked when you send. The model reads it and
  uses it in the prompt it writes.
- `@wildcard.kangles.before` puts a line in front of the prompt, and
  `@wildcard.kangles.after` puts one at the end. The model doesn't write these.
- With **BBox** off, each picture gets a line of its own. With **BBox** on, one
  line goes into the layout's description for the whole run.
- **Re-roll prompt**, and each reply of a count, picks new lines.
  **Again** keeps the lines it had.
- A wildcard with no lines stops your message, and says which one.

## LoRAs in your message

Add a Forge LoRA to a Krea 2 or MOSS-Image macro:
`@krea.photo @forge.lora.realism.safetensors @-0.5`.

- Type `@forge.lora.`, or `@.` for short, for the LoRAs that macro can load, with
  their pictures. Type more to narrow it.
- `@.moss.` and `@.krea.` list that model's LoRAs, whatever macro you are on. Name
  no macro, and your message is made with that model's macro.
- A LoRA goes in by its whole name, in quotes where it has a space:
  `@forge.lora."photo real".safetensors`.
- Its strength follows, from -10 to 10. Without one, it gets its card's Preferred
  weight, else 0.5.
- It adds the LoRA, or changes the strength of one the macro has. It stays until
  you name the macro again.
- Name no macro, and it goes to your pinned macro, else the last Forge macro run.
- A LoRA's model is its card's **Preset**, else the folders that preset shows. One
  for another model is not listed, and is refused.

## Comparing LoRAs

Send `@lora.compare @moss.photo @image.7` to see two sets of LoRAs side by side.

- Name two: a macro, a picture's number, or a picture you attach. They must use the
  same model. MOSS-Image's image, edit and ref macros count as one.
- The reply holds a **LoRA compare**. Press a strength to keep that LoRA. Press it
  again to leave it out. A kept one has a slider.
- **Add another LoRA…** opens the Lora Viewer to find more.
- **Apply & run** makes the picture again, with the same prompt and seed. **Apply**
  only sets the LoRAs.
- They go to the first macro you named. **Use them in** switches to the other.
- They stay for this conversation until you press **Put its own back**. Press **⋯** to
  save them into the macro, or as a new one.
- **LoRAs** on a card or the top bar opens the Lora Viewer for that macro. Change,
  add or remove its LoRAs there.
- WanGP macros can't be compared yet.

## Moving the boxes a picture was made from

Send `@bbox @image.7` to see the boxes that picture was made from, drawn over it.

- It works for a picture made with **BBox** on. Name a macro too, and that macro runs
  them. Name neither, and your newest such picture opens.
- Press a box to choose it. Drag it to move it, or its corners to size it.
- A person moves with their parts. Press again to choose one part. **Ungroup** lets
  them move one by one.
- **Group** and **Lock** are for moving things here. They never change the prompt.
- **New box**, then drag where it goes. Say what goes in it, then press **Write it**.
  The model writes a description like the others.
- A new box needs your words. Nothing can be made until it has them.
- **Apply & generate** makes the picture again with these boxes, at the same seed.
- **Apply** keeps them, and your next message works from them.
- **Put them back** gives you the boxes the picture was made from.
- **Full view** opens it large. What you changed is the same in both.

## Saving a run into a macro

Send `@krea.photo.update` alone to save its last run here into it.

- It saves the size you asked for, its LoRAs, and every setting the call changed.
- It saves the seed only when one was fixed. "New seed" saves a new seed each run.
- WanGP macros can be updated too. Their LoRAs stay as they are.
- The status line says what was saved, and nothing goes to the model.
- The next run is the macro as saved. **Retake snapshot** clears what was saved.

## Objects in your message

An object is a file in your **objects** folder: words, a picture or a video. Choose
the folder in Settings → **Model Chain: Objects**. Type `@object.` for a list of yours.

- Name a file by its whole name: `@object.manual.txt` or `@object.cars/cary.png`.
  Where it stands in your message says what it is for.
- A text file is read as words. A picture is shown. A video is shown as its first 20
  seconds.
- An object goes with that one message only. Later messages just say it was shown.
  Name it again to show it again.
- `@object.info.cars/cary.png` also hands the model that picture's settings, as a
  macro for this thread. The model sees only its prompt. It makes something like it:
  each run has a new seed, unless you ask for the original's.
- "Make another one of these" runs that prompt again.
- A WanGP video's settings work the same way, read by Mini Paint NEO.
- `@object.wildcard.colors.txt` puts one line of that file from the **Wildcards**
  folder where it stands.
- The model never sees a list of your objects, and can't search them.
- **Text files**, **Pictures** and **Videos** can each be switched off in Settings.
- One message's objects may take a share of the context window. It starts at 25%.

## Settings of a picture you attached

A picture made in Forge keeps its settings inside it, and so does a WanGP picture or
video. Attach one, and its settings come along.

- Type `@object.info.attach.` for what you attached in this thread, each with a small
  copy. Each says whether it holds Forge's settings, WanGP's, or none.
- `@object.info.attach.photo.png` makes its settings a macro for this thread, as
  `@object.info` does for a file of your folder.
- Ask about them in plain words: "show me the prompt from
  `@object.info.attach.photo.png`".
- The model sees only its prompt, and a setting you ask about. "Use its seed" keeps
  that seed.
- Naming it never sends the picture again. Its settings are kept once, and this is
  their only copy.
- Only what you attached is listed, never a reply's pictures.
- A picture with no settings is refused, and the sentence says so.
- A Krea 2 or MOSS-Image picture made from other pictures keeps its reference
  settings too, and its macro runs with them again.

## Saving a new macro

Put `.new` after a macro, a picture you attached, or a file of your folder. Send it
alone: it saves a new macro of yours, and nothing goes to the model.

- `@object.info.attach.cat.png.new.krea.cats` saves that picture's settings as
  `@krea.cats`. `@object.info.cars/cary.png.new` saves a file's.
- `@krea.photo.new.krea.photo2` copies `@krea.photo`, which stays as it is.
- With no name after `.new`, one is chosen for it.
- If the name is taken, it says so. Send the same message again to replace that macro.
- It saves what that macro runs here now, as `.update` would.
- LoRAs in the same message go into it: add `@forge.lora.detail.safetensors @0.6`.
  `.update` takes them too.

## Videos

- Attach a video with the paperclip. A **trimmer** opens: choose the part the
  model sees, from 1 second to 1 minute. It starts with the first 20 seconds.
- The model watches a video once, with its message. Then it writes down what it
  saw, and that note stands in for the video afterwards.
- **What Ada saw** (your character's name) under the reply shows the note, with
  **Edit** and **Delete**.
- **Watch it again** in the trimmer, or `@video.2.again`, has it watched again.
- **Video descriptions…** at the foot of the @media list shows every note.
- On Windows, video needs ffmpeg: LLM Studio → **Setup** → **Advanced** →
  **Video** → **Install ffmpeg**.
- A model that can't watch video is shown the video's frames as pictures.

## Threads

- Conversation+ keeps its own list of threads. **New thread** starts one.
- Press the thread's name on the top bar to see them all: starred threads first,
  then the newest. Type in the box to find one by the words of its title.
- Each shows up to two pictures its newest replies made, never ones you attached.
- Tap a title or its pictures to open that thread. The one you are on says
  **Open now**.
- A thread and its branches are one row. Rename and Delete go to all of them.
- The **star** keeps a thread at the top. Tap it again to take the star off.
- **Rename** changes a title right there. **Enter** saves it, and **Escape**
  keeps the old one.
- **Delete** needs a second press. Delete the thread you are on, and you go to
  the next one, or to a new one when none is left.
- Naming one of your macros in any other chat turns that thread into a
  Conversation+ thread.
- In the Forge Assistant's panel, **⋯** → **Conversation+** turns the open thread
  on or off.
- **Tap a message** for its buttons. A reply has Retry, Continue, Branch, New
  thread, Copy, Two rows, Delete and Delete from here. Yours has Edit and the same, without
  Retry and Continue. The two deletes need a second press.
- **Retry** writes the newest reply again, in its place. **‹ ›** beside it turns
  between the old and the new. An earlier reply keeps what came after it too.
- A reply written again runs its macros again.
- **Edit** your message to change its words. All its pictures are there: **✕** takes
  one off, **+** adds more. Then **Send again**. You get a new
  reply. Your old message, and all that came after it, is kept: **‹ ›** beside
  your message switches between them.
- **Branches** shows every way this conversation went, as a tree. Tap a message
  to see where it branches from, then **Go to this message**. The number beside
  **‹ ›** opens it too.
- **Delete this branch** removes one way and leaves the others.
- All of this works while a reply is being written. You can look at another thread,
  and the reply goes on. Retry, Edit and Delete stop it first and keep its words.
- Typing **@** works in an edit too: your macros, LoRAs, files and pictures.

## How your character writes

- **⚙**, on the top bar, opens **Settings** for the character you are
  talking to.
- It has **Temperature**, **Top-k**, **Top-p** and **Reply length**, and
  **Thinking** when the model thinks.
- They belong to that character. Every Conversation+ thread with them uses the
  same ones, and so does the chat about Conversation+.
- LLM Studio's Conversation keeps its own settings, apart from these.
- A setting you never changed is the model's own. **Back to the model's
  defaults** forgets every one you changed.
- A reply can be 8,192 tokens long, unless you choose another **Reply length**.
- A change is kept as soon as you let go. **Done** closes it.

## Reading size

- Conversation+ is as wide as the Conversation tab. It follows the same
  settings: Settings → **Model Chain: Forge Assistant**: its width, text size and
  spacing.
- **Aa**, beside the paperclip, sets the size of the messages and of what you
  type, for Conversation+ alone.

## Asking about Conversation+

- **Ask about this**, at the foot of this guide, opens a chat about Conversation+
  with the character you are talking to.
- It answers in its own voice, from a longer guide, and knows your macros by
  name. Nothing is made there, and it takes words only.
- **‹ Back to** returns you to your thread, as you left it.
- **Start over** empties that chat, after a second press.
- It runs only on your fastest NVIDIA card. Set LLM Studio's model to run there in
  Setup → **Run on**; anywhere else **Ask about this** is greyed and says why.
- It loads the model with room of its own for the guide; your threads keep theirs.
  The bar says both.
- Leaving it frees that room: **‹ Back to**, another thread, closing the page, or 15
  minutes without a question. The chat itself is kept.

## What the waiting messages mean

- *Checking whether to make something…*: the model is asked once more whether you
  wanted a picture or a video.
- *WanGP needed the card: writing the reply again in shared mode…*: WanGP
  started a video while a reply was being written. The model makes room on the
  card at once and writes the reply again, from the start, with the same seed.
- *Taking the whole card back from WanGP: reading the conversation into it…*:
  WanGP is done. The model has the whole card again.
- *Re-rolling its prompt…*, on a card: a new prompt is being written.
- *Bringing the conversation back after the re-roll…*: the chat's memory is
  being put back. It was kept on your RAM disk through the re-roll, so this
  takes seconds. With Conversation caches off, or without room, the memory is
  read again instead. A message you send
  meanwhile waits: *Waiting for the conversation to come back after the
  re-roll…*.
- *Describing the video…*: the model is writing down what it saw.
- *Waiting for the cache update…*: the chat's memory is being brought up to date
  first.
- *Loading* a model *onto* your card: the model is being started. This can take
  a minute.
- *Restoring this conversation's saved cache…*: the chat's memory is being read
  back from disk, so the chat does not have to be read again.
- *Thinking…*, then *Writing…*: the model thinks, then writes.

## Questions

### Nothing was made. Why?

The reply says why, under it. Most often:

- no macro fits: make one with **Snapshot as macro**;
- the macro needs a picture you didn't attach;
- **Ask first** is on, and it is waiting for **Run**.

### It asks me to retake the snapshot.

The macro is from an older version. Open it from **Macros…** and press **Retake
snapshot** once.

### A video card shows no progress.

Update the bridge: Settings → **WanGP** → **Install or update it**, then restart
WanGP.

### My LoRA schedule ran as one strength.

Update both ModelSwitchRefiner and Mini Paint NEO, then restart Forge.

### The Learn chat says my question does not fit.

This model cannot read that much at all. Choose one that reads more in LLM Studio →
**Setup**, then ask again.

### A card says Not started.

The reply ran out of length in that card's call. It is never run. Raise **Reply length** in **Settings**, then **Retry** the reply.

A card may say the conversation is too long for the model's context. Then raise the context in LLM Studio → **Setup**, then **Retry** the reply.
**Thinking** uses the same context.

### The model changed a setting I didn't want changed.

It may change only ticked settings, and only when you ask. Untick it in the
macro's **Settings** list. Size and seed are ticked at first.

### My @wildcard was refused.

The **Wildcards** folder has no lines for that name. The name is the file's
place in the folder, without `.txt`: `@wildcard.angles/kangles`.

### My @object was refused.

The sentence says why. The folder may have no file of that name, or that kind is
switched off, or the objects take more than their share. An `@object.info` picture
needs the checkpoint, VAE/TE module and LoRAs it was made with. A macro of it stops
the same way if one of them goes later.

### My @forge.lora was refused.

The sentence says why: no LoRA of that name, one the macro cannot load, or no
Forge macro to add it to.

### My LoRA is not in the @forge.lora list.

It lists only LoRAs the macro can load. Set the LoRA's card **Preset**, or keep it
in a folder that preset shows.

### @krea.photo.update saved nothing.

Send it alone: with other words, it is refused. It saves once the macro has run in
this thread, or once you have added LoRAs to it here. A run at the macro's own
settings has nothing to save.

### The picture isn't the size I asked for.

The generator can't make that size, so it ran at the nearest one, and the card
says so. A WanGP macro taken before needs **Retake snapshot** once, with Mini Paint
NEO up to date.

### A WanGP macro won't save or run.

WanGP must be running, on MiniMax H3, LTX 2.3 or LTX 2.5, with that model
downloaded and Mini Paint NEO up to date.

### Where are my pictures?

In the chat, numbered `@image.N`. Forge also saves them as Generate does. Use **⬇
Download** or **💾 Save** to keep one somewhere else.

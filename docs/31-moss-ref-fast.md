# MOSS Ref Fast: a character reference for MOSS-Image

2026-12-22, of dawn66668888's [ComfyUI-MOSS-Ref-Fast](https://github.com/dawn66668888/ComfyUI-MOSS-Ref-Fast):
"okay build it. i want to still imagestitch to provide the reference, but i want this new set
of options in its own accordion on the text to image tab. also, this should safe a new macro
type for moss, so not image or edit, but ref"; and "please also make it so the lora can be
downloaded in a setup step in the settings menu."

## 1. What it is, and why it is not a LoRA

One file of 430 MB for MOSS-Image-Base that keeps a character from one reference picture. Its
format says `moss-asym-dual/1` and it holds three things a LoRA loader has no place for:

- `ref.layers.N.*`: low-rank weights on every linear of a block, for the reference alone.
- `tgt.layers.N.*`: low-rank weights on the attention, for the picture's own tokens alone.
- `role`, added to the time embedding while the reference is read, and `r_kbias`, a bias on
  part of the reference's keys.

Forge's LoRA loader knows none of those key names, so as `<lora:...>` it does nothing. Merged,
both sets would act on everything at once. Ordinary MOSS-Image LoRAs work beside it: they are
in the model it runs.

It is also not Forge's own edit mode, which reads a picture at every step with the
Moss-Image-Edit LoRA. This reads its picture **once**, and every step looks at what was kept.

## 2. What a generation does (`mc_moss_ref.py`)

1. `begin` (the script's `process`): the adapter, ImageStitch's first picture, its latent.
2. `before_sampling` (`process_before_every_sampling`, so Hires fix's pass too): a wrapper on a
   **clone** of the generation's UNet (`Session.attach`).
3. The first model call reads the reference at time zero with `ref` on and keeps each block's
   keys and values (`_read`).
4. Every call runs each block with those beside its own, and `tgt` on the picture's tokens
   (`_run_block`). The keys are turned to their place from the ones kept (`_Shift`): the
   prompt's length along the frame axis, and just under the picture along the height, so a
   batch of prompts and a hires pass read nothing again.
5. `end` (`postprocess`): what it put on the card goes. The next generation ends it too, when
   the last was stopped.

Nothing of Forge's is patched. Forge Neo's MOSS-Image asks
`transformer_options["patches_replace"]["dit"][("single_block", i)]` for each block, and its
sampler calls `model_options["model_function_wrapper"]` round each model call.

**The negative prompt** does not read the reference unless its box is ticked, the author's
default. With positive and negative in one call, only the positive's rows look.

**What stops a generation** -- no adapter, no picture, an adapter for another number of layers,
a Forge whose MOSS-Image is built another way -- is raised from the first model call, never
from a hook: Forge reports a script's error to its console and makes the picture anyway,
without the reference and with nothing on the page.

**With another model loaded** it does nothing and says so in the log.

## 3. ImageStitch

It gives the picture and is switched off for that generation (`take_picture`), or Forge would
read the picture too, for its own edit mode. What it encoded before is dropped, with its memo
(the ImageStitch trap in CLAUDE.md). Forge's own **[Moss-Image] Reference Method** is neither
read nor changed. Several pictures: the first is used and the result says so. A Stage 2 on
**Pass Through ImageStitch** still gets them (`mc_references.stitch_arguments`). Stage 2 runs
no scripts, so it does not look at the reference itself.

## 4. The adapter

Settings → **Model Chain: MOSS Ref Fast** → **Download** (`mc_moss_ref_setup.py`,
`javascript/mc_moss_ref.js`): the adapter, 430 MB, and §11's sharpener, 41 MB, whichever are
missing. The adapter is one file at one commit of the author's Hugging Face page, checked
by size and SHA-256, into `models/moss_ref`. Cancel keeps what came, and the next press goes
on. Nothing is downloaded unless pressed.

Any file of the format is listed, whatever its name, from `models/moss_ref`; from the LoRA
folders, where the author's own instructions put it, only a file named with "moss" and "ref"
is opened to look. No adapter chosen is the newest by name.

With only an older adapter there, the row says so and offers **Download the newer one**
(`status()`'s `newest`).

**Licence.** Neither the author's repository nor the Hugging Face page carries one. All code
here was written from the file's format and MOSS-Image's structure; nothing of the node is
copied, and its weights are not in this repository.

## 5. The controls (`scripts/model_chain_moss_ref.py`)

Txt2Img alone, beside ImageStitch: the switch, **Adapter**, **Adapter influence** (1, §10),
**Reference size (megapixels)** (1; the picture keeps its shape and is reduced or enlarged to it),
**Stop reading it after (share of the steps)** (1) and **Negative prompt reads it too (CFG
above 1)** (off). They are what the author's samples use (§9), and are written into the picture as
`MOSS Ref adapter`, `strength`, `size`, `end` and `negative`; a paste puts them back, and turns
it off for a picture made without it. The reference picture is not in the infotext.

## 6. The macro kind `ref`

A snapshot of Txt2Img with MOSS-Image and the switch on is a **MOSS Ref** macro, and nothing
else (`mc_plus_macros.kinds_for`, `mc_plus_api._forge_hold`). ImageStitch need not be on when
it is taken. Forge's edit setting is not asked for, kept or handed over.

- It reads **one** picture and needs it: the call's, your message's first, else your newest
  earlier one; with none at all its card says so. A plain edit runs with none, but this without
  its reference makes a stranger.
- The model is told so in its note, and in its reference to name the same picture again for
  more pictures of the character, not one the macro made.
- An adapter gone since is said on the card before Forge loads anything.
- Its how-to-prompt text is its own (`mc_plus_guides`, `("moss", "ref")`): one line of tags,
  the finished picture as if new, never an edit, never how the person looks (§8).
- With BBox on it is called with a layout, by a rule of its own (`mc_plus_layout.REF_RULE`,
  `rule_for`): the captions of the person and their parts say only pose, expression and gaze.
  The rule ends the macro's guide after `LAYOUT_REMINDER` (`reminder`), the refine pass's
  rules (`refine`) and `@deepvision.layout`'s question (`ops._layout_rules`); every other
  macro is asked as before.
- A picture made with it is a MOSS Ref macro from `@object.info` and `@object.info.attach`.
- Retake snapshot wants the switch on again, and refuses in a sentence.

## 7. What was checked, and what was not

`tests/live/moss_ref_model_live.py` (opt-in through `tests/test_moss_ref_model_live.py`,
`MC_TORCH_PYTHON` and `MC_FORGE_ROOT`) runs it on Forge Neo's own MOSS-Image, two small layers
of random numbers, against what the author's node made of the same numbers on ComfyUI
(`tests/fixtures/moss_ref_node.npz`): within 2e-6 for the positive alone, both prompts in one
call, a lower strength, a larger picture, and checkpoints with one or three QKV linears. It
also runs Forge's own sampler round it. Run it whenever Forge changes
`backend/nn/moss_image.py`.

The pinned file was downloaded, stopped, taken up again, checked and read. The accordion was
built with Forge's own components on Gradio 4.40.

The real model with the real adapter was run on a processor after the merge (§8).
**Not run:** a GPU, an INT8 or GGUF checkpoint. Speed and VRAM are for the user's card to say.

## 8. How to prompt it, and BBox, on the real model (2026-12-22)

After the merge: "only the face is changing, and i'm not able to create a new image of the
person in the reference in a new pose." Run through `mc_moss_ref` as it is, with MOSS-Image
Base, the adapter and an 8-step turbo LoRA at CFG 1, one seed a prompt, small pictures, one
reference (a woman in a white cyborg suit, in a café):

| Prompt | What came |
| --- | --- |
| "Change her pose ... Keep everything else the same" | The reference again, only the face changed: the report. |
| Sentences ("The woman stands on a windy beach ...") | New pose and place; the outfit and most of the likeness lost, at strength 1 and 0.7. |
| Tags, the person never described | New pose; face, hair and outfit kept. The same at CFG 4 without the turbo LoRA. |

The adapter makes a new picture while looking at the reference; it edits nothing. The prompts
its author keeps in their sample pictures are all such tags. The default guide had asked for
literal sentences and "the woman"; it asks for the tags since, at the user's word once the
same form had worked for them. A macro made before keeps its own text until **Use system
default** is pressed in its editor. Naming a new place did not always replace the reference's:
the café stayed once.

BBox had been left off as untried ("Do you think we can use BBOX with this mode?"). The same
scene, a person at the left with both arms up and a red bicycle at the right, written by
`mc_plus_layout.moss_prompt`:

| Layout | Placement | Likeness |
| --- | --- | --- |
| Boxes for the person, their parts and the bicycle; pose words only | In the boxes | Face, collar and chest lens kept |
| The same, hair and clothes described | In the boxes | The face near, the outfit gone |
| One box for the person | In the boxes, the head beside where the parts had put it | The outfit gone |
| No layout, the tags alone | "At the left" ignored | Most of the outfit kept |

So the layout is allowed (`LAYOUT_KINDS`) and its rule keeps how the person looks out of it.
Not checked: how well a chat model writes one by the rule, more than one seed a layout, a
second person, who the one reference does not hold.

## 9. The author's newest adapter and settings (2026-12-28)

"Our development of moss ref fast seems to not get me what i want ... Did we implement it per
spec?" The node's code had not changed, and §7's check passes on Forge Neo of that day. What
had changed was the adapter: Settings was pinned to the author's first (6,500 steps), whose
newest has 44,810, and the row hid Download once any adapter was there.

Read from the workflows inside the author's 20 newest sample pictures, all alike: MOSS-Image
Base, the 8-step DMD2 LoRA at 1, Euler, Simple, 8 steps, CFG 1, strength 1, end 1, the
reference at **1.0** megapixel, tags for a prompt. Their README still says 0.5, the size their
first adapter's samples used; the file says it was trained at 0.59. Forge's MOSS preset is
Heun, Linear Quadratic, 30 steps and CFG 5. The author asks for Base, not SFT.

So the size starts at 1, and neither it nor the adapter is kept in Forge's UI config, which
would have held an older install to its first values.

Both adapters were then run through `mc_moss_ref` on Forge's own MOSS-Image Base (bf16, on a
processor) with those settings, at 448 x 576 and one seed, from one 768 x 1024 picture of a
woman in a yellow raincoat, a striped sweater and green boots:

| Prompt | First adapter, size 0.5 | Newest, 0.5 | Newest, 1 |
| --- | --- | --- | --- |
| Tags, on a park bench with a mug | Person and outfit kept, a stripe lost, the mug not held | Kept, every stripe, the mug held | The same, the face a little nearer |
| "Change her pose so she is sitting on a park bench ... Keep everything else the same" | A bench in the reference's own studio, a stiff pose | not run | A natural pose, the place changed to a park |

So the newest follows a prompt better, an edit's wording too, and still edits nothing: what was
to stay the same did not. One seed each: a look, not a measurement.

## 10. A small reference, and what strength is (2026-12-29)

"all of my characters come out asian"; "it got her shirt collar but not her face"; "even 0.05,
it's better than 1"; "at 0 I get an anime result". The user's settings were the author's. Their
reference was a dim snapshot of a woman looking down.

Run as in §9 at 768 x 1024, one seed, from a made-up snapshot of that kind at 400 x 400:

| Adapter influence | Read at 400 x 400 | Enlarged to 1024 x 1024 |
| --- | --- | --- |
| 1 | Another woman, another coat | Skin tone, braids, hoops and jacket; the skin a little light |
| 0.4 | An Asian woman | The nearest: skin tone, face, braids and jacket |
| 0.05 | An anime girl | not run |

- **Size.** 400 x 400 is 625 tokens beside the picture's 3,072. It held at 448 x 576 (1,008
  tokens) and not at 768 x 1024, so a check at a small size proves nothing for the size used.
  `reference_size` had never enlarged, as the author's node does not. It reads every picture at
  the size chosen now ("it should resize up or down").
- **Who it falls back to.** With no reference the same prompt gave an Asian woman on SFT and an
  anime girl on Base. A stranger of that kind means the reference is not holding.
- **Strength** scales the adapter on the new picture's tokens and the bias on the reference's
  keys. The reference itself is always read in full. So it is **Adapter influence**, and 0 reads
  the reference with no steering, where it had been the switch turned off. 2 gave the user the
  adapter's own kind of face. It starts at 1 still: 0.4 was nearer from this one picture, and
  was not tried from a good one.
- **Base and SFT.** Both held a red-haired woman, a Black woman and a Black man from clear
  pictures at 448 x 576. SFT's faces drifted more and it swapped one coat for its own.

## 11. The reference sharpened first (2026-12-29)

"Can we implement this so that input images get scaled up and then resized after?", of zyromay's
WinkyUpscaler 2, and "I want it to always run a pass on the input image and size down if it has
to". `mc_moss_ref_upscale.py` runs its Detailed model, 10 million parameters and 41 MB, on every
reference: four times as large, then resized to the Reference size. One larger than that size is
brought down to it first. It is on the processor, once a picture (the latent is kept), so the
card is left to the image and language models. The code and weights are Apache-2.0, by Luca
Castelli; the network is in `vendor/winky_upscaler`, the weights downloaded at one commit.

The new picture takes the reference's softness as well as its person. §10's snapshot, at 0.4,
one seed:

| Reference | What came |
| --- | --- |
| Enlarged plainly | Her likeness, the whole picture as soft as the snapshot |
| Sharpened, then resized | Her likeness, sharp, skin and hair in detail |

At 0, enlarged plainly, her likeness held and it stayed a photo, soft too: §10's anime at 0.05
was the small picture's doing. The output is its author's own, number for number, on one picture.

## 12. Kept, and shown: Last image (2026-12-29)

"I want to have any images that have been resized stored so that they can be recalled later ...
if it's to give me the exact same result, we should just have that stored in our extensions
folders", and "I want to see the image that has been upscaled and be able to go full screen".

`mc_moss_ref_pictures.py` keeps one PNG a result in `moss_ref_pictures/`, in the extension's own
folder and ignored by git. Its name is a digest of the picture's pixels and size, the size it is
made and the sharpener's own digest, so a new sharpener makes new ones. One whose sharpening
failed is kept as a plain one, or it would never be tried again. On this machine a 256 x 320
picture took 6.7 s the first time and 0.03 s the second. Nothing removes old ones: they are
the user's.

**Last image** is the newest file there, each use touching its file, so it needs no record of its
own and is there after a restart. The page asks while the accordion shows, once seen and at most
every two seconds while the page changes. Its full screen is Conversation+'s viewer with `alone`: no
zones, a ✕. The two routes ask for the WebUI's login themselves, because Forge's own login does
not cover an extension's routes and this is the user's photo.

**On the progress bar** (the same day: "make sure winky progress is captured in progress bar for
image generation"). Forge's bar counts sampling steps, and the sharpening comes before the first
one, so nothing moved for as long as a minute. `_progress` lends it the tiles as steps, under
*Sharpening the reference picture*, then puts back what Forge had and starts its clock again, or
the time left would count the sharpening. Interrupt and Skip stop it at the next tile.

## 13. One line for every upscale, and a card with nothing to do (2026-12-29)

"I want model switch refiner to manage a queue of all winky upscale request, and send them to target
of my choosing ... Rather than mandating a processor, I would like there to be a fallback logic to
try to avoid running on a device that has activity. So prefer 5090, second 3090, [then] Intel Arc,
and then last CPU."

**Down the list, never up.** The first build put the chosen device first and kept the others in
order, so a busy 3090 went to the 5090. The user, the same day: "If I set 3090, and 3090 is busy, it
should fall back to arc or CPU, not 5090! 5090 is higher up the chain!" A choice is where the list
starts now, for a busy device and a failed one alike. A chosen card that is not there has no known
place in the list, so no other card is used for it.

`mc_winky_queue.py` is the line and the choice of device, `mc_winky_runtime.py` the worker's process
and `winky_worker/worker.py` what runs in it. `mc_moss_ref_upscale.enlarged` is still the only way in.

**A process of its own, on every card**, Forge's included. Forge can only see the cards it was
started with, a CUDA context made inside Forge stays until Forge ends, and an upscale fails there
without touching Forge's own work. It costs PyTorch's import for the first picture. The process
stays 30 s after the last one, and leaves at once when a generation is about to begin on that card.

**Memory.** The live tensors of the largest tile (448 x 448) are 529 MB at full precision and 265 MB
at half, which the cards use; the weights are 41 MB. With the driver's share that is about 1 GB, so a
card with less than 1.5 GB free is passed over. In one piece a 1024 x 1024 picture takes 2.8 GB.

**The Arc** runs the same network as an OpenVINO graph built here from the same weights
(`worker.graph`), so there is no second file to download, on the OpenVINO Enhanced deep vision
installs. It has one tile size, so it is compiled once.

**Checked** on the real weights and a real photograph: half precision differs from full by at most 1
level of 255; the OpenVINO graph at full precision by at most 1. A tile carried out to 448 differs
at the picture's own right and bottom edge, where the author's network pads with zeros (until §14). OpenVINO's
CPU chose a coarser precision by itself and was up to 6 levels off; the Arc's default is half.
Not run on an NVIDIA card, on an Arc or on Windows.

**WanGP's watch** reads its card's memory as WanGP's unless it is told otherwise (docs/07 §78), so
what the process holds is `_off_card`'s too, and the card is not read while a tile is being made.

Checks: `tests/test_winky_queue.py`. Its last test compares the two networks at random weights and
needs OpenVINO and PyTorch.

## 14. A soft picture brought down first (2026-12-29)

"I question the performance of Winky ... The upscale is really weak on my side", then "Build shrink
first". The user's 160 x 160 test picture came out of the author's script and of ours alike, to the
number, and sharp. The same picture saved at 640 came out as soft as it went in: the model was trained
on blurs of 0.5 to 2.2 pixels and leaves a wider one. The author's examples all start at 160.

`mc_winky_blur.py` measures the blur and brings the picture down until it is one the model can mend.
Both `@upscale` and the reference go through it; never by more than four times, so the result is
never smaller than what was given.

**The measure** is each strong edge blurred once more: a sharp one loses much of its slope, a soft one
little. The sharper quarter of the edges speaks for the picture; where the sharpest tenth disagree by
more than blurring all over explains, they do, or a portrait would be brought down with its face. A
wide blur under grain is read on the picture made smaller.

**Checked** on six photographs whose sharp originals are known, blurred by 0 to 6 pixels, saved as
JPEG at 40 and with grain, and on sixty pictures made by the image models: none that was sharp was
touched. Blurred by 3 pixels or more, the detail that came back was about double. How far down was
settled by eye on the user's picture: 0.9 is sharper than 1.2. Not caught: a blur under heavy grain
(left as it is), and a sharp subject that fills under about 3% of a blurred picture, once in six.

**A reference kept from before** is made again: `MADE_BY` is in its name.

**The Arc's edges** (§13) are the author's now. What a tile is carried out by is made zero before
each step that looks round itself (`worker.inside`): on the user's picture 163 levels off at the
right edge became 1.

**Noise added first does not help** ("random noise and then upscale", the same day). At 2, 4, 8 and 16
levels of 255, on the same six photographs, every one scored further from its original with each step,
and at 16 an eye fell apart. The model was trained to take noise away; it does not make detail of it,
as a diffusion upscaler does.

Checks: `tests/test_winky_blur.py`.

## 15. SeedVR2 in WinkyUpscaler 2's place (2026-12-30)

"I want to replace winky with SeedVR2 ... this is just a complete swap out", then "make seedVR2 nvidia
gpu only, no fall back to intel arc or cpu. Also, no fall back to winky ... if processors are busy, than
we wait! It should simply delay what ever we are doing and complete when a GPU frees up", and "Build
with unloading". §11, §13 and §14 are what it replaced; the line, the setting's rule (never one above
the one chosen) and the process of its own are kept.

**The network** is `vendor/seedvr2/still.py`: the 3B model for one still picture, rewritten from numz's
ComfyUI copy (its README there says what was changed), with cmeka's Q5_K_M transformer (2.4 GB) and
numz's half-precision autoencoder (0.5 GB), both pinned by revision and SHA-256. It is one step. The
transformer's windows are worked one after another in place, so the whole picture goes through it at once
and only the autoencoder is tiled, 1024 pixels at a time with 128 shared and blended.

**Memory.** 2.4 GB of weights, 2.6 more at most while it works, reached at 4096 x 4096, and the
driver's share: `NEED` is 6 GB for every size. Measured as the peak of the live tensors, on the processor.

**Which card, and the wait** (`mc_seedvr2_queue.py`). `busy_on` says what works on a card. An idle one
is asked for alone, one with room before one that must be cleared. When none is idle it takes a place
in line on every card it may use and the first to be given to it wins, the others withdrawn: looking
once a second instead would never find the gap between two pictures of a queue. A card another program
works on has no line, so that one is looked at.

**The turn** is `mc_turns`' own, SeedVR2 a guest there beside the Voice Box, with two things new:

- `gentle`: nothing is moved that it has room beside, and what is moved is looked at after each step:
  another idle guest, the idle language model, the image model, WanGP. WanGP on a Mini Paint that
  offers no lease is waited for, and left as it is where there is room.
- `inside_job`: a reference is asked for from inside Forge's own generation. A turn on that card would
  wait for the generation, and the generation for the turn. So it does not wait for that job, goes before
  a turn that does, keeps the image model in system RAM whatever the setting says (dropped, it would not
  come back for a generation already begun), warms nothing up after, and its process is gone before the
  generation goes on.

It is told to the broker as the other guests are, so WanGP's figures need nothing of their own.

**It stays loaded only for a picture that is waiting now.** Idle models come back the sooner.

**A soft picture** (`mc_upscale_blur.py`). SeedVR2 is given the picture already at the size it is to be,
so it is the blur there that counts: 5 pixels came out sharp, 10 did not, and the same picture made at
0.4 of the size did. A sharp picture of 64 pixels made ten times as large in one go was as good as made
smaller and resized, so a sharp one has no such limit.

**Never more than 1 megapixel goes in** (`mc_moss_ref_upscale.capped`, 2026-12-31: "if we try to pass in
a image greater that 1mp, then it would be down scaled before being fed into seedvr2"). `@upscale` had it;
a reference read at more than 1 megapixel, which the slider allows up to 1.5, went in at that size. The
cap is in `enlarged` now, the one way in, and the reference still comes out at the Reference size.

**Checked** with the real weights, on a processor. Against numz's own modules at full precision: the
autoencoder to 5e-7 and 2e-7, twelve of 32 blocks to 4e-7, the unpacking of the weights to the last bit.
Tiled against whole, no join to be seen. The worker's own process: started, stopped half way, asked again
at an odd size, ended. **Not run on an NVIDIA card, on Windows or in a running Forge**: the time a
picture takes there, and that the memory is what was measured here, are the user's first run's to say.

**SAM2 stands in the same line** since 2026-12-31, by the same rules (docs/28 §132.5).

Checks: `tests/test_seedvr2_queue.py`, with the cards' real drivers and a made-up process, and a real
process with a made-up worker; `tests/test_upscale_blur.py`.

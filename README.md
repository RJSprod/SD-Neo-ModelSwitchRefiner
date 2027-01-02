# Model Chain

Cross-architecture two-stage generation for
[Stable Diffusion WebUI Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic)
(the `neo` branch).

Stage 1 completes an ordinary txt2img generation on the loaded checkpoint.
Stage 2 re-encodes the finished **pixels** and runs an img2img refinement pass
on a second checkpoint.

Because the handoff happens in pixel space rather than latent space, each model
uses its own VAE and text encoder. That makes the pairing architecture-agnostic:
SDXL → Flux.2-Klein works, and so does any other A → B combination the WebUI can
load.

> This is **not** a latent-space handoff, and it does not replace or modify the
> built-in Refiner. The Refiner switches the diffusion model partway through a
> single denoising process while staying in one latent space, which restricts it
> to model pairs that share a latent space and conditioning format (SDXL base →
> SDXL refiner, Wan 2.2 high-noise → low-noise). Model Chain is additive and
> solves a different problem.

## Install

Clone into the WebUI's `extensions` directory and restart:

```
git clone https://github.com/RJSprod/SD-Neo-ModelSwitchRefiner extensions/sd-model-chain
```

The panel appears as a **Model Chain** accordion on the txt2img tab, and a
top-level **LLM Studio** tab appears beside txt2img and img2img. The LLM half is
inert until you open it — see [LLM Studio](#llm-studio) — and can be turned off
entirely in Settings.

## Using it

1. Set up your txt2img generation as usual — that is Stage 1.
2. Open **Image Pipeline** and switch **Stage 2** on, then open it and pick a
   **Stage 2 checkpoint**. The detected architecture is shown beside the
   residency status.
3. If the Stage 2 model needs its own VAE / text encoder files, select them in
   **Stage 2 VAE / Text Encoder**. Flux.2 Klein and Krea 2 do.
4. Set **Denoise strength**. This is the key control: it governs how much
   Model B may alter the Stage 1 image. It defaults to `1.0`, a full Stage 2
   pass; lower it to keep more of the Stage 1 composition.
5. Generate.

The gallery shows only the refined Stage 2 outputs, one per image your batch
settings would normally have produced.

### The Image Pipeline

Everything this extension adds to txt2img is in one panel: four rows, one per
stage this extension runs. Every drawer starts closed, so the whole thing costs
five lines until you open something.

```
▸ IMAGE PIPELINE

  ┌───────────────────────────────────────────────────────────┐
  │ Neutralize Prompt                             [ ] ON      │
  │ Bypassed — prompt as-is                                   │
  └───────────────────────────────────────────────────────────┘
  ┌───────────────────────────────────────────────────────────┐
  │ Creative                                      [✓] ON   ›  │
  │ Bypassed — prompt as-is                                   │
  └───────────────────────────────────────────────────────────┘
  ┌───────────────────────────────────────────────────────────┐
  │ Spatial                                       [✓] ON   ⌄  │
  │ Smart · 2 regions · Studio thirds                         │
  ├───────────────────────────────────────────────────────────┤
  │  ┌─ Composition   [ Smart Spatial ][ Direct BBOX ]        │
  │  │  ┌──────────────┐                                      │
  │  │  │  the canvas  │  [x] Auto Save [Undo] [Full Screen]  │
  │  │  └──────────────┘                                      │
  │  │  ▸ SAVED LAYOUTS                                       │
  │  └  ▸ SPATIAL OPTIONS                                     │
  └───────────────────────────────────────────────────────────┘
  ┌───────────────────────────────────────────────────────────┐
  │ Stage 2                                       [ ] ON   ›  │
  │ 1536 × 2304 in · Klein 9B · Portrait polish · denoise .35 │
  └───────────────────────────────────────────────────────────┘
```

A row is four things and nothing else: a **name**, a one-line **description**, a
**switch**, and a way to **open it**. Everything the panel grew that was not one
of those four — a title above the disclosure that restated it, a rail with a
node beside every card, a handoff line between two of them — read as structure
under one theme and as debris under another, and is gone.

**The name and the description are one label, on two lines.** Python writes them
as one string with one newline in it, in the accordion's own header — the only
place a Gradio disclosure can carry text that is guaranteed to be *inside* it.
The browser file then finds that text, wherever a theme has put it, and makes it
two elements of the extension's own: a name, larger and heavier and at full
contrast, and a description below it, smaller and muted, cut with an ellipsis if
the column is too narrow for it.

Two elements rather than a styled line break, because a line break has to be
styled on an element whose shape belongs to Gradio and whose appearance belongs
to the theme. If the text is never found the card falls back to a plain stack —
header, switch, body — with every control still present and reachable.

**The switch and the disclosure share a line and never each other's presses.**
The switch has a lane of its own on the right, the caret has a zone beyond it,
and the whole header outside those two opens the card.

**One row has nothing to open.** Neutralize Prompt is a switch and nothing
else — no strength, no mode, no model chooser; the language model it uses is
configured where the other two roles are, in LLM Studio → Setup — so its row
is the same two lines and the same switch lane with no caret and no drawer.
The two lines are written by Python and never split by the browser, which is
what lets the row stay legible when a theme or the browser file has done
nothing to it.

**The summary is derived, never typed.** `Smart · 2 regions · Studio thirds` is
computed from the saved settings on every render — the same settings Generate
reads — so a collapsed card cannot disagree with the controls behind it. A
bypassed stage says **Bypassed** first, because what is switched off is as much
a part of "what will happen when I press Generate" as what is switched on.

**Stage 2's description opens with the number that used to be nowhere.** Stage 2
refines **finished Stage 1 pixels**, so a Hires pass changes what it is handed:
`1536 × 2304 in` follows Hires rather than quoting the width and height sliders,
and it is shown even when Stage 2 is bypassed, because it is what Stage 2 *would*
receive and the number you need in order to decide whether to arm it. A bypassed
Stage 2 keeps the number and drops the sentence — `1536 × 2304 in · Bypassed` —
because a description has one line, and of the two the number is the one you
cannot read anywhere else on the page.

**Every stage comes up switched off.** Being armed lasts for a session and is
never inherited from one: whatever you left on last time, a fresh page has
Neutralize Prompt, Creative, Spatial and Stage 2 all bypassed, and pressing Generate does exactly
what Forge would do without this extension until you say otherwise. It is also
the only state the card can describe honestly — the switch and the description
are built at the same moment, and a remembered switch used to come back reading
**ON** above a line reading **Bypassed**.

**Everything starts closed, and what you open stays open.** Which drawers you
had open is remembered per browser, so the tab comes back the way you left it.
Nothing about a generation is stored there.

**Creative** opens onto its Profile and Creativity and four drawers at one
level — *Create a profile*, *Directions*, *Advanced settings*, *Recovery &
diagnostics* — rather than onto twenty axis rows. The Directions drawer says how
many are active in its own label.

**All four stages ship switched off.** A fresh install generates exactly as
Forge would without the extension until you say otherwise.

**It survives your theme,** because it has no palette of its own. The cards,
drawers and bodies paint nothing at all — they are outlines over whatever your
theme is already painting, and they inherit its text colour, so there is no pair
of colours that can come out light-on-light. What carries the hierarchy is
geometry: outlines, a separator under each header, an indent, and a one-pixel
rail and elbow down nested content.

**Deleting asks first.** A saved Creative profile, a Stage 2 preset and a named
Spatial layout are files, and nothing brings one back — so Delete arms on the
first press, says which one is about to go, and does it on the second.

While a generation runs, the card that is currently working is marked — its own
edge and its name pick up the accent, and nothing else. Nothing covers a label
or a control, and nothing replaces Forge's own progress bar. It follows the
extension's existing phase list rather than calculating anything of its own, so
it cannot disagree with the bar: skipped stages are never entered and so never
light.

### Presets

**Preset** saves and recalls a complete Stage 2 configuration — checkpoint, VAE
and text encoder, prompt mode and text, styles, seed handling, sampling, size and
edit mode, plus the enable toggle itself.

Type a name, hit **Save**, and it appears in the dropdown. Selecting a preset
applies it immediately; **Delete** removes it. The refresh button re-reads the
file, so presets saved in another tab show up without a restart.

Once a preset is loaded the panel says which one, and says when you have
changed something:

```
Loaded: Portrait polish · Modified · not saved
These edited settings are the ones the next Generate will use.
Saving only updates the stored copy under this name.
```

That second line is not decoration. **Modified-but-unsaved settings are the
active settings** — "not saved" describes the file, never the generation. Save
clears it by making the stored copy match the screen, not by changing anything
on it. The same wording is used for Creative profiles and Spatial layouts, so
the state means one thing everywhere.

Presets live in `model_chain_presets.json` in your WebUI data directory, not in
the extension folder, so updating or reinstalling the extension keeps them.
Writes go through a temporary file and an atomic replace: a crash mid-save
leaves the previous file intact rather than a truncated one. A preset saved
before a control existed falls back to that control's default rather than
blanking it.

### VAE / text encoder

Flux-family and Krea 2 checkpoints keep their VAE and text encoder in **separate
files**, selected in Forge Neo as "additional modules". The **Stage 2 VAE / Text
Encoder** dropdown selects those independently of Stage 1's:

| Selection | Effect |
| --- | --- |
| **Use same choices** (default) | keep Stage 1's VAE / text encoder |
| specific files | load those for the Stage 2 checkpoint |
| cleared (empty) | use the checkpoint's built-in VAE / text encoder |

This is what makes a genuinely cross-architecture chain work. An SDXL → Flux.2
Klein chain needs Klein's own VAE and Qwen3 text encoder for Stage 2 — inheriting
SDXL's encoder stack is not merely suboptimal, it is the wrong model. The
sentinel and the semantics mirror the host's own **Hires VAE / Text Encoder**
dropdown, so the control should read familiarly.

**Both models keep their own encoders resident.** The host folds the module list
into `forge_loading_parameters`, so a checkpoint paired with a particular VAE and
text encoder is a distinct cache key. Stage 1's pairing and Stage 2's pairing
each occupy their own cache slot, and switching between them is a warm pointer
swap that brings the matching encoders back with the model — no disk read, no
re-encode of the text encoder.

The refresh button next to the Stage 2 checkpoint rescans both lists and keeps
any selection that still exists.

Stage 1's selection is captured before the switch and restored afterwards along
with the checkpoint. Restoring only half of the pair would silently change what
Stage 1 loads on your next generation, and would leave the main VAE/TE dropdown
showing Stage 2's files.

### Hires. fix

Hires fix runs *inside* Stage 1: the first pass is generated, upscaled and
re-sampled, and only that upscaled result reaches Stage 2. Stage 2 then refines
it **once**.

Nothing from the hires pass carries into Stage 2 — not its steps, not its
denoise, not a second upscale. Stage 2 uses its own controls throughout, and the
size multiplier applies to the image it actually receives, so `1.0x` after a 2x
hires pass means "keep the 2x result", not "upscale again".

The panel's size readout follows the hires upscale, so it shows the size Stage 2
will produce rather than the first-pass size. `Model Chain Stage1 Size` in the
infotext records the upscaled size — the image Stage 2 was handed.

That key is *measured*, not predicted. The readout has to work from the width
and height sliders, because it runs while you are still setting up; the recorded
value is read off the finished image. If the two disagree, the infotext is the
one to believe, and the console says so.

### Prompt modes

| Mode | Stage 2 prompt |
| --- | --- |
| **Inherit** | the Stage 1 prompt, unchanged |
| **Append** | the Stage 1 prompt plus your added text |
| **Replace** | your text only |

Flux-family models respond better to natural-language phrasing than to
comma-separated tag soup, so a Stage 2 prompt often wants different wording than
Stage 1. That is what Replace mode is for.

### Styles

The **Stage 2 styles** dropdown lists your saved styles and applies them to the
Stage 2 prompt in Append and Replace modes. It reads the live style store, so a
style you create mid-session shows up as soon as you hit the refresh button next
to it — no restart. Styles are ignored in Inherit mode, and the dropdown is
greyed out there to make that obvious.

Style expansion uses the WebUI's own `apply_styles_to_prompt` /
`apply_negative_styles_to_prompt`, so `{prompt}` placeholders and multi-style
ordering behave exactly as they do for the main prompt box.

### LoRAs and extra networks

Write `<lora:name:weight>` into the Stage 2 prompt boxes and it applies against
**Model B**, after the switch. Tags inside a saved style work too — styles expand
first, then the expanded prompt goes through the host's extra-networks parser.

Tags you write in the Stage 2 boxes are never stripped, sanitised or pre-parsed.
The assembled prompt is handed to the standard processing pipeline, which parses
them, applies them, strips them before the text encoder, and deactivates them
afterwards — byte-for-byte the same path as typing the tag into the main prompt
box.

**Stage 1 LoRAs do not carry over**, and this is enforced rather than assumed.
Inherit and Append modes take their text from the Stage 1 prompt, and that prompt
still holds its extra-network tags — the host strips them from a *copy* on the
way to the text encoder, which is why they survive into infotext. Inherited
verbatim, they would be parsed again by the Stage 2 pass and applied against
Model B. So the inherited half of the prompt has its tags removed before it is
used, and the console says which ones:

```
Model Chain: <lora:sdxl_detail:0.8> in the Stage 1 prompt was not carried into
             Stage 2 — they are Stage-1-architecture-specific. Add a Stage 2 LoRA
             with <lora:name:weight> in Append or Replace mode.
```

This matters most in exactly the case the extension exists for. A LoRA trained
for Stage 1's architecture applied to a different Stage 2 architecture either
fails to load or lands on the wrong tensors, and neither produces an error you
would connect to the prompt. Embeddings and ControlNet units are
architecture-specific in the same way; when Model Chain detects that the two
stages differ it says so in the panel.

To use a LoRA during refinement, put it in the **Stage 2** prompt box, in Append
or Replace mode.

### Edit mode (Krea 2, Anima, Flux.2 Klein, FIBO 2.0)

Some architectures can take the Stage 1 image as an **edit reference** —
vision-conditioning the text encoder and concatenating reference latents — rather
than using it as an img2img starting point. That is how you refine with **Krea 2
Edit**.

The **Stage 2 edit mode** control has three settings:

| Setting | Effect |
| --- | --- |
| **Auto** (default) | follows the model's global Settings toggle |
| **Enable** | forces reference conditioning on, for the Stage 2 pass only |
| **Disable** | forces plain img2img, for the Stage 2 pass only |

To refine with Krea 2 Edit:

1. Pick your Krea 2 checkpoint as the Stage 2 model, and select Krea 2's VAE
   and text encoder in **Stage 2 VAE / Text Encoder**.
2. Set edit mode to **Enable**.
3. Use **Append** or **Replace** prompt mode and add the Krea 2 Edit LoRA:
   `<lora:your_krea2_edit_lora:1.0>`. Krea 2's edit behaviour comes from that
   LoRA — the base checkpoint alone will not do it, and the panel warns if no
   extra-network tag is present.
4. Leave denoise at **1.0** — the default. In edit mode the reference carries
   the content, so a lowered denoise is the wrong control; if you have lowered
   it, ticking Enable raises it back.

The underlying toggles (`krea2_do_reference`, `anima_do_reference`,
`klein_do_reference`, and the FIBO 2 extension's `fibo2_do_reference`) are
**global** settings. Enable and Disable are applied through the host's
per-generation `override_settings`, so they are scoped to the Stage 2 pass and
your global value is restored afterwards — the extension never leaves a global
toggle flipped behind your back. Auto touches nothing.

Three details worth knowing:

- **The polarity used to differ between architectures.** Krea 2 and Anima opt
  *in* (`*_do_reference = True` enables edit mode), and since Forge Neo renamed
  Klein's toggle on 1 September 2026 so does Klein: `klein_do_reference`, on by
  default. Before the rename Klein opted *out* through `klein_no_reference`
  (`True` disabled it). The control normalises either way — Enable means
  "references on" regardless of which way the underlying option runs — and it
  names the option the host actually registers, so a Forge Neo from before the
  rename is overridden through the old name and polarity. A stale name is not
  harmless: the host applies the override through its settings and raises a
  `KeyError` on one it does not know, which is how a Klein Stage 2 with Enable
  or Disable, or with reference images, failed on a renamed host until this was
  fixed.
- **Klein is reference-conditioned by default**, and still uses the image as an
  img2img init as well, so an ordinary low-denoise Klein refine is perfectly
  valid and is not warned about. Krea 2 and Anima edit mode is a deliberate mode
  switch away from img2img, so there the denoise and Edit-LoRA warnings do apply.
- **FIBO 2.0 edits by default.** The FIBO 2 extension's *[FIBO 2] Enable
  Reference* is on until you turn it off, so under Auto a FIBO Stage 2 is an
  edit: the Stage 1 picture is shown to its Qwen3-VL text encoder and becomes
  reference latents, and the Stage 2 prompt is read as the edit *instruction*.
  Replace with something like *Sharpen the fur and the leaves behind the fox* is
  the shape of it; Inherit hands it the whole Stage 1 prompt as the
  instruction. It is a deliberate mode like Krea 2's, so denoise 1 is what it
  wants and a lower one is warned about, but it needs no LoRA. For a plain
  img2img refine — with Dev, Bria's text-to-image model, the usual one —
  choose **Disable**. The engine crops a single picture to the result's size
  before it edits, a size its extension's script gives it at the start of each
  generation; Stage 2 runs without scripts, so the chain gives it each refine's
  size itself rather than leave it the last ordinary generation's. One thing
  the chain does not reach: the extension keeps img2img's inpaint mask until the
  next generation starts, so when Stage 1 is a FIBO inpaint and Stage 2 is FIBO
  too, Stage 2's edit sees Stage 1's masked area greyed out — choose Disable
  there.

**FIBO 2.0's Stage 2 CFG starts at Dev's 5.** Edit Turbo, and Dev with
Comfy-Org's turbo LoRA, want 4 steps at CFG 1, and nothing in the weights tells
the two apart from Dev: set **Stage 2 steps** and **Stage 2 CFG scale** yourself
for them. A JSON caption (Bria's VGL) reaches the model whole in Inherit and
Replace; Append joins your text after it with a comma, which leaves no JSON
object for the model to read, so the whole prompt is read as plain text.

FIBO 2.0's own edits, outside the chain, run as its extension describes, with
Model Chain on or off: in txt2img from ImageStitch's pictures (the first is
`<image_1>`), in img2img from the input picture (`<image_1>` there, ImageStitch's
from `<image_2>` on), and with a LoRA such as the turbo LoRA in either. Nothing here touches their pictures
before the model reads them. The literal-command parser that reads every prompt
keeps a JSON caption and the `<image_N>` names as typed, and moves a `<lora:…>`
tag only to the front, which Forge strips before the model sees the prompt.

Each image is refined on its own (batch size 1 per pass), which matters here:
Krea 2 captures only the *first* image of a batch as its reference, so a batched
refine would silently reuse image 1's reference for the whole set.

Stale references are cleared before Stage 2 runs. A cached model keeps its engine
object — and its reference list — across generations, and ImageStitch cannot
clear it because Stage 2 runs with scripts disabled.

The same holds the other way. A model the cache puts back — Stage 1 after a
Stage 2 on another checkpoint, or any warm swap — starts with no pictures on it,
as a freshly loaded one does, and ImageStitch is made to encode its gallery
again. Without that, ImageStitch, which empties an engine only when it was on
for the previous generation and is off for this one, left the old pictures in
place: a generation with ImageStitch off was still an edit of the pictures from
the generation before. A checkpoint dropped and reloaded from its own files —
by Cold LoRA after a change of LoRA, or for a Voice Box turn that keeps only the
recipe — also makes ImageStitch encode again, because its memo still matches the
reloaded model's loading parameters and it would otherwise skip the encode the
new engine needs.

### Stage 2 reference images

Edit mode above is about the **Stage 1 image**. This control is about
*supplemental* references — extra images every Stage 2 refinement sees, on top
of its own Stage 1 handoff.

Forge's **ImageStitch Integrated** does the same job for Stage 1. Despite the
name it does not stitch anything: it hands the model an ordered set of reference
images. Model Chain runs Stage 2 through its own processing object with scripts
disabled, so ImageStitch never runs for the refine pass — which is why Model
Chain routes Stage 2's references itself rather than trying to re-run
ImageStitch there.

| Mode | Effect |
| --- | --- |
| **Disabled** (default) | Stage 2 gets no supplemental references. Stage 1 ImageStitch is untouched. |
| **Pass Through ImageStitch** | The images in ImageStitch's gallery are reused for every Stage 2 image, in the order shown there. |
| **Decoupled** | Model Chain's own gallery is used instead, and Stage 1's ImageStitch references are not included. |

In both active modes the references are **shared across the batch** and each
Stage 2 image still keeps its own Stage 1 result as the primary reference:

```
Stage1-A + Ref1/Ref2/… -> Stage2-A
Stage1-B + Ref1/Ref2/… -> Stage2-B
```

Order matters and is never rearranged. The Decoupled gallery has the same
append / replace / delete / clear controls as ImageStitch's, so a set can be
built and reordered without leaving the panel.

Pass Through only ever *reads* ImageStitch's gallery, and leaves the sizing to
ImageStitch's own rule. On a Forge Neo from before 2026-11-12 that is
ImageStitch's **Maximum Side Length**. Since then ImageStitch has no size of its
own (Forge's `caaa2cca`): every engine sizes a reference itself, by **Maximum
Side Length for Reference Images** on the Settings page, and Pass Through hands
the pictures over as they are, so they are sized exactly as ImageStitch's own
are. Your Stage 1 selection is never cleared, reordered or replaced. Decoupled
has its own maximum-side-length slider, since Model Chain owns that set -- on a
Forge Neo from before 2026-11-12. Since then the slider is not shown: Forge
sizes every reference picture by its own **Maximum Side Length for Reference
Images**, by area rather than by the longest side (a smaller picture is scaled
up to it), so Decoupled hands its pictures over as they are too, and they are
sized once, by Forge's rule, as ImageStitch's and the img2img input's are. A
picture capped to the slider first was sized twice, the second time back up.
Change that setting on the Settings page to make every reference smaller.

**Which models can use them.** Reference conditioning is an engine feature, not
a universal one:

| Stage 2 architecture | Support |
| --- | --- |
| Flux.2 Klein (4B / 9B), Krea 2 | validated |
| Anima, Qwen-Image-Edit, Flux.1 Kontext, FIBO 2.0 | experimental — Forge (or, for FIBO 2.0, its extension) exposes the path, this pairing is not validated here |
| everything else | no reference path; references are ignored with a notice |

The mode stays selectable whatever you pick, and the panel says what will
happen. Nothing is decided on the checkpoint's name, and nothing is *refused* on
a guess made before the model loads:

- The panel's verdict comes from reading the checkpoint header, which is the
  best that can be done before anything is loaded. It is a prediction.
- Once Stage 2's model is in memory it is asked directly — Forge hands each
  engine the config class its own detector settled on, so this is the loader's
  own answer rather than a second opinion. A checkpoint the header could not
  identify (a quantised or repacked build, or a GGUF, which cannot be read at
  all) is settled here instead of being turned away.
- For Flux.1 and Qwen-Image even the architecture is not enough — only the
  Kontext and Edit variants have the path — so the loaded model's own flag is
  checked too.
- After encoding, the number the model actually accepted is compared against
  the number supplied. If they differ the whole set is dropped, because a
  partial set no longer carries the order you arranged.

A checkpoint that genuinely has no reference path has its references dropped
with a notice, never silently mis-fed.

**Interaction with edit mode.** Supplying references means asking for reference
conditioning, so choosing Pass Through or Decoupled implies **Enable** for the
Stage 2 pass. Setting edit mode explicitly to **Disable** overrules that — the
references are dropped and the panel and console say so, rather than one control
silently reversing another.

**Reference images are not stored in PNG info**, exactly as native ImageStitch
does not store them. The infotext records the mode (and the reference count, for
diagnostics). Pasting an image restores the mode; you re-add the images
yourself, and generating without them produces a notice rather than a failure.
Presets follow the same rule: they save the mode and the maximum side length,
never the pixels.

References are cleared at both ends of every job — before the references are
added and after the last pass, on success and on failure alike — so a cached
Stage 2 model can never carry a set into the next generation. Because clearing
them can outdate ImageStitch's own memo of what it last encoded, that memo is
reset too, so Stage 1 re-encodes its references next time instead of assuming
they are still there.

### MOSS Ref Fast: a character reference for MOSS-Image

An accordion on **Txt2Img** that keeps a character from one picture, with a MOSS-Image
checkpoint. It is dawn66668888's *ComfyUI-MOSS-Ref-Fast*, made to run on Forge's own
MOSS-Image. Its file is not an ordinary LoRA: as `<lora:...>` it does nothing. Your MOSS-Image
LoRAs work beside it.

1. **Settings → Model Chain: MOSS Ref Fast → Download (4240 MB)**, once: the adapter into
   `models/moss_ref`, SeedVR2, which sharpens the reference (below), into `models/seedvr2`, and SAM2,
   which [`@mask`](#a-part-of-a-picture) runs, into `models/sam2`. An adapter
   you put there, or in the LoRA folder with "moss" and "ref" in its name, is found too. Neither the author's repository nor their page carries a licence. With
   only an older adapter there, the row says so and offers **Download the newer one**; press ↻
   beside **Adapter** afterwards and choose it. A macro keeps the adapter it was snapped with:
   **Retake snapshot** gives it the new one.
2. On Txt2Img, turn **ImageStitch** on and add the reference picture.
3. Turn **MOSS Ref Fast** on and generate.

**The settings its author uses**, in every sample on their page. Forge's own MOSS preset is
another recipe (Heun, Linear Quadratic, 30 steps, CFG 5), so set these by hand:

| Setting | Value |
| --- | --- |
| Checkpoint | MOSS-Image **Base**. The author warns that SFT can change the face. |
| Turbo LoRA | The 8-step DMD2 LoRA for MOSS-Image Base, at 1 |
| Sampler, schedule type | Euler, Simple |
| Steps, CFG, Shift | 8, 1, 5 |
| Size | 768 x 1024 or 768 x 1152 |
| Prompt | Short tags of the finished picture (below); the negative prompt empty |

Without the turbo LoRA it needs more steps, and CFG 4 kept the person in our own test
([docs/31 §8](docs/31-moss-ref-fast.md)).

| Control | What it does |
| --- | --- |
| **Adapter** | The file. ↻ lists them again. |
| **Adapter influence** | How hard the adapter steers the new picture (the author's *strength*), not how much of the reference is read: that is always all of it. 1 is the author's. If the face is not kept, try 0.4; near 0 can lose the person. |
| **Reference size (megapixels)** | The size the picture is read at, its shape kept, a larger one reduced and a smaller one enlarged: 1, as in the author's newest samples. Smaller takes less VRAM: about 2 GB at 1, 1 GB at 0.5. |
| **Sharpen the reference picture first** | On. Every reference is made sharp by [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) 3B (Apache-2.0, by ByteDance Seed) at the Reference size; one larger than that is brought down to it first, and none goes in at over 1 megapixel, even with the Reference size above 1; one that is [blurry for its size](#a-blurry-picture-is-made-smaller) is sharpened smaller, then resized. It runs once a picture, on an NVIDIA card. The generation waits for it, and for a card to come free ([where SeedVR2 runs](#where-seedvr2-runs)); Forge's progress bar says what it waits for and how far it is, and Interrupt or Skip ends it. Without its files, or if it fails, the picture is resized plainly and the result says where to get it. |
| **Stop reading it after (share of the steps)** | 1 is every step. Lower leaves the last steps to the prompt. |
| **Negative prompt reads it too (CFG above 1)** | Off, as the author has it. |
| **Last image** | The reference as the model last read it: sharpened, then resized. Press it to see it full screen: the wheel zooms, a drag moves it, and ✕, Escape or a double click leaves. |

**Each reference is made ready once.** The sharpened, resized picture is kept in the extension's
own `moss_ref_pictures` folder, 2 to 3 MB each at 1 megapixel, and read back whenever the same
picture is wanted at the same size with the same sharpening, after a restart too. Another size,
or sharpening turned off, makes and keeps another. Nothing there is deleted for you: delete any
of them, or all, whenever you like. Updates never touch them, and where the WebUI asks for a
login they are shown only to whoever is signed in.

**To edit a picture instead** -- keep the shot and change one thing in it -- turn MOSS Ref Fast
**off**: while it is on, ImageStitch's picture is its own and Forge's edit mode never sees it.
Forge's edit is **[Moss-Image] Reference Method** set to `Moss-Image-Edit` in Settings, the
Moss-Image-Edit LoRA at 1 on MOSS-Image SFT or Base, ImageStitch on with the picture, Euler,
Normal, 30 steps and CFG 4, and a sentence saying what to change and what to keep.

**How to prompt it.** It makes a new picture while looking at the reference; it does not edit
the reference. "Change her pose, keep everything else" gives the reference back with little but
the face changed, or, with the newest adapter, a new pose somewhere else. Write the finished picture as short tags instead, and leave the person's
face, hair and clothes out: `solo, full body, sitting on a skateboard, leaning forward, playful
grin, looking at viewer, sunlit skatepark, bright daylight`
([docs/31 §8](docs/31-moss-ref-fast.md) shows what each kind of prompt gave).

**Use a clear picture of the face.** Bright, facing the camera and not a small part of the
frame holds a person best: from a dark one looking away the model has to guess the rest.

The reference is read once a generation and looked at in every step, Hires fix's included, not
by a Stage 2. ImageStitch is switched off for that generation, so Forge does not also read the
picture for its own edit mode; Forge's Reference Method setting is not used. With several
pictures in ImageStitch the first is read, and the result says so. With no picture or no
adapter the generation stops with a sentence. The controls are written into the picture and
pasted back; the reference picture is not ([docs/31](docs/31-moss-ref-fast.md)).

### A blurry picture is made smaller

SeedVR2 takes away about five pixels of blur at the size it makes and leaves half of a wider one. So
every picture's blur is measured before it is upscaled, by `@upscale` and by MOSS Ref Fast alike,
and one too soft for the size asked is made at a smaller one. With `@upscale` it comes back sharp and
between one and four times the size you gave, never smaller, and its card says how many times. A
reference is resized to the Reference size after. A picture that is sharp anywhere that counts, such
as a face before a blurred background, is upscaled as it is. Very grainy pictures may read as sharp
and are left alone too.

### Where SeedVR2 runs

`@upscale` and MOSS Ref Fast's sharpening run on an **NVIDIA card** and nowhere else. They wait in one
line and run one at a time, in the order they were asked for; a reference a generation is waiting for
goes first. **Settings → Model Chain: Upscale → Run SeedVR2 on** chooses the card: *Automatic* (the
default), or one by name. A change counts from the next picture, with no restart.

- *Automatic* takes the card with the most memory if it is free, or another that is.
- **When every card is working, it waits** and takes the first that comes free, however long that
  is. `@upscale`'s card and Forge's progress bar say what it waits for. Cancel, Interrupt and Skip
  end the wait.
- A card chosen by name is where the list starts. With an RTX 3090 chosen beside an RTX 5090 it waits
  for the 3090 and never goes to the 5090. With the 5090 chosen, a free 3090 may be used while the
  5090 works.
- Working means the language model writing there, Forge making a picture, WanGP or the Voice Box at
  work, or any other program that keeps the card at 40% or more. A model that is only loaded does not count.
- **Idle models are unloaded when there is no room beside them**, and only as many as it takes. It
  needs about 6 GB, plus 1 GB kept free, whatever the picture's size. The Voice Box's model goes first,
  then the language model, then the image model, then WanGP's if Mini Paint NEO can ask it. The image
  model comes back by itself when the upscale ends; the language model with its next message.
- Pictures, replies and voices asked for on that card meanwhile wait until it is done.

It runs in a process of its own, which leaves the card as soon as no picture is waiting. Loading its
2.9 GB is part of the first picture's time, so several asked for together are quicker.

**SAM2**, which traces for `@mask`, follows the same rules and waits in the same line, on a card of its
own choosing: **Run SAM2 on**, beside the other. It needs about 2.5 GB, plus 1 GB kept free, so it has
to move less. *Processor* is one more choice there: it waits for no card, takes some 7 to 11 seconds a
picture and about 3 GB of memory while it works. It is used only when you choose it; nothing falls to it.

If a card fails, or cannot be cleared, the picture goes to the next one it may use. When there is none,
or no NVIDIA card at all, `@upscale`'s or `@mask`'s card says why and MOSS Ref Fast resizes the reference plainly.
`model_chain.log` says where each picture ran, how long it took and what it waited for.

### Sampling

**Stage 2 sampling method** and **Stage 2 schedule type** are selected
independently of Stage 1. Both default to **Same as Stage 1**, and either can be
overridden without touching the other — a Flux Stage 2 often wants Euler + Beta
regardless of what an SDXL Stage 1 used.

Whatever you pick goes through the host's own
`fix_p_invalid_sampler_and_scheduler`, so an incompatible pairing is corrected
rather than failing the pass.

### Seeds

Each refine pass reuses the seed from its own Stage 1 image, so
`refined[i].seed == stage1[i].seed`. This is the default and needs no
configuration. **Offset** adds a constant to each inherited seed; **Fixed**
overrides the whole batch with one seed.

### Output size

The size multiplier scales both axes by the same factor, preserving aspect
ratio, then snaps each to the target architecture's required pixel grid — 8 for
SD 1.5 and SDXL, 16 for the Flux, Wan, Qwen, Lumina, MOSS-Image and FIBO 2.0
families. The panel shows the resulting resolution live as you move the slider.
Unrecognised architectures fall back to 16, which is a multiple of 8 and
therefore valid for an 8-aligned model too.

MOSS-Image and FIBO 2.0 are recognised although Forge Neo knew neither when its
row was added: the
[MOSS-Image extension](https://github.com/eduardoabreu81/moss-image-forge-neo)
and the [FIBO 2 extension](https://github.com/eduardoabreu81/fibo2-forge-neo)
each teach the host its model, and this extension knows each by the two class
names its extension registers with the host and by nothing else — nothing of
either is imported. Without its extension a checkpoint of either is unknown
here, as it is to the loader. MOSS-Image's row carries upstream's CFG of 3 for
the Stage 2 default, no edit toggle and no reference path; FIBO 2.0's carries
Dev's CFG of 5 and the extension's own edit toggle (see
[Edit mode](#edit-mode-krea-2-anima-flux2-klein-fibo-20)). The memory residency,
parking, turns and Warm / Cold LoRA machinery are architecture-agnostic and
apply to both unchanged.

Forge Neo learned MOSS-Image itself on 21 October 2026 (`be6fa5d`), under names
of its own — `MOSSImage` for its detector's class and for its engine — and both
spellings are known here, so a MOSS checkpoint is recognised whichever of the
two loads it. **Remove the MOSS-Image extension once your Forge Neo has its
own.** Read from the two sources rather than seen: the extension's startup check
still passes, its detector runs before Forge's and answers with a `freq_dim`
that Forge's own MOSS DiT does not take, and Forge's guess, which comes first in
the host's list, builds that DiT from the answer — so a MOSS checkpoint stops
loading at all.

The multiplier scales **the image Stage 2 was handed**, not the width and height
sliders. Those two are usually the same number, but not always: hires fix
changes it, and so does anything that adjusts the pass dimensions before
sampling. Every generation logs the whole chain of sizes at INFO, so when the
output is not the size you expected the console tells you where it changed:

```
Model Chain: Stage 2 refines 960x1280 at 1.00x — requesting 960x1280, aligned to 16px for Flux.2 Klein 9B
```

If Stage 1 produced something other than the sliders asked for, a line above
that one names both sizes. And if the refine pass returns a size other than the
one it was asked for, that is reported as a warning and added to the image's
comments rather than shipped silently — the extension chooses what to
*request*, but the pass decides what comes back.

### Settings

Six sections under **Settings**, one per area, each setting with a sentence or
two under it. Nothing here changes what a setting does; where it is drawn and
what it says of itself were rewritten for readability.

**Model Chain** — the image model and its memory:

- **Save Stage 1 intermediate images to disk** (default off) — the unrefined
  Stage 1 images, to a `model-chain-stage1/` subfolder of the output directory,
  never in the gallery.
- **Max system RAM for model cache (GB)** (default 0 = 60% of system RAM) — a
  ceiling on the cache of parked checkpoints, not a reservation.
- **Keep the image model in VRAM between generations** (experimental, default
  **off**) — see
  [Keeping the image model in VRAM](#keeping-the-image-model-in-vram-experimental-off-by-default).
- **Move the text encoder and VAE back to VRAM after a generation** (default
  **off**) — see [The text encoder after a generation](#the-text-encoder-after-a-generation).
- **Count each image once in Forge's VRAM request at CFG 1** (default **on**,
  pinned to the Forge build it was turned on with) — see
  [Counting each image once at CFG 1](#counting-each-image-once-at-cfg-1).
- **Pad a batch's prompts to the longest, so a batch with wildcards runs as one
  pass** (default **on**) — see
  [A batch's prompts of different lengths](#a-batchs-prompts-of-different-lengths).
- **Keep Stage 1's text encoder and VAE in VRAM during Stage 2** (default on) —
  see [Pinning Stage 1's encoders](#pinning-stage-1s-encoders).
- **Use leftover VRAM to keep Stage 2 warm between generations** (default on,
  only with a warm-up to run on) — see [Spending what is left](#spending-what-is-left).
- **Minimum VRAM reserve (GB)** (default 0 = automatic) — see [The reserve](#the-reserve).
- **Reuse a prepared LoRA state when a cached model comes back** (default on) —
  see [Prepared LoRA state](#prepared-lora-state).
- **LoRA originals in system RAM** (default Warm) — see
  [Warm LoRA, Cold LoRA](#warm-lora-cold-lora); also the switch in the Forge
  Assistant's ⋯ menu.
- **Warm up before generating** (default off) — see
  [its relationship with the warm-up](#its-relationship-with-warm-up-before-generating).

**Model Chain: Progress bar** — **Predict progress and ETA for the whole
chained job** (default on, [Progress and ETA](#progress-and-eta)), **Advance
the progress bar smoothly** ([Smooth advance](#smooth-advance)), and the
appearance settings ([Progress-bar appearance](#progress-bar-appearance)).

**Model Chain: Page** — **Hide the WebUI footer** (default on), **Settings in
accordions, with a Settings Manager** (default on, [Settings in accordions, and
the Settings Manager](#settings-in-accordions-and-the-settings-manager)),
**Double tap the divider to swap the two columns** (default on, [The two
columns, swapped by a double tap](#the-two-columns-swapped-by-a-double-tap)) and
**Quieter night mode** (default on, [A quieter night mode](#a-quieter-night-mode)).

**Model Chain: LLM Studio** — **Show the LLM Studio tab**, and a line saying where
the rest went: since 2026-12-06 every other LLM setting -- the vision projector,
the prompt caches, VRAM residency and the persistent LLM budget, WanGP's card,
the prompt writers, the data folder -- is drawn in LLM Studio's own
[Setup](#the-setup), stored under the key and with the default it always had, so
a value saved here before carries over. See also
[Generation Memory & Persistent LLM](#generation-memory--persistent-llm),
[Sharing the card](#sharing-the-card) and [WanGP on the other card](#wangp-on-the-other-card).

**Model Chain: Voice Box** — **Bring the image model back after a Voice Box
render** (default Automatic) and **Keep the Voice Box's engine warm between
requests** (default on every card): see
[Whose turn it is on each card](#whose-turn-it-is-on-each-card). Neither does
anything until one of the Voice Box's engines is installed.

**Model Chain: Forge Assistant** — whether the panel shows, its label, launcher
and position, and the conversation's bubble width, column width, text size,
density and avatars: see [The Forge Assistant](#the-forge-assistant). Turning
the panel off removes the panel and nothing else.

**Model Chain: Theme**, **Model Chain: Gallery Quadrant**, **Model Chain: LoRA
Details**, **Model Chain: Civitai fetch**, **Model Chain: Extra networks**,
**Model Chain: Wildcards** and **Voice Chat** are sections of their own,
described in their chapters.

### Progress and ETA

The WebUI's progress bar counts sampler jobs and steps. That describes one
sampling loop well and a chained job badly: the bar would reach 100% when
Stage 1 finished and then drop back when Stage 2's images were added to the
count. A batch of two, 20 steps then 8, went 100% → 33% → 66% → 100%. Time
spent moving several gigabytes of weights between the stages counted for
nothing at all.

With this on, the job is modelled as timed phases — waiting on a warm-up,
freeing VRAM, Stage 1 sampling, the checkpoint switch, Stage 2 sampling,
finalising — and the bar reports **how much of the predicted wall time has
passed**. It moves forwards only, at a roughly even rate through work of very
different kinds, and the ETA falls out of the same arithmetic. The bar's text
names the phase, so `Stage 2 1/2` appears beside the percentage without the
percentage jumping for it.

The predictions are **measured on your machine**. The first chained generation
on a fresh install works from a small built-in table, scaled by your card's
VRAM; from the second onwards it uses what it actually observed — seconds per
gigabyte for each kind of model switch, seconds per step per megapixel for each
architecture and batch size. Those measurements are written to
`model_chain_timing.json` in your WebUI data directory, so they survive a
restart. Interrupted and failed jobs are not learned from.

Batch size is part of the model, and asymmetrically so: Stage 1 samples a batch
in one pass, but Stage 2 refines each image separately, so it gets none of the
batching gain. Hires fix is accounted for too, including that its two passes
cost different amounts.

The bar never shows 100% — the WebUI removes it when the job genuinely ends. And
"the job" means your images are ready. If the optional
[image-model warm-up](#keeping-the-image-model-in-vram-experimental-off-by-default)
is on it runs
in the background *after* that, once the progress bar is already gone; the
panel's residency line is where its state is reported.

Nothing here is required. With it off, the bar falls back to the WebUI's own
calculation — still without the backwards jump, because the job counters are
sized for the whole chain before Stage 1 starts either way.

### Progress-bar appearance

Purely cosmetic, entirely independent of everything above, and applied to
**every** generation. It never changes the numbers on the bar; the calculation
above never changes how it looks. Either can be turned off without affecting
the other.

### Smooth advance

**On by default, and the one setting here that needs nothing switched on.**

The WebUI writes the bar's width once per progress poll — every *Progress bar
update period* milliseconds, half a second out of the box — so the bar arrives
in visible steps. This fills in the movement between those writes.

The numbers the WebUI reports are untouched, and so is the width it writes —
only what is drawn between two of its own values changes. It applies to every
generation on every tab, with or without Model Chain, with or without a theme
selected below.

The bar is redrawn **every frame**, with a speed of its own. It tracks how fast
progress is really moving, keeps advancing at that speed between polls, and
steers gently towards wherever the next value is predicted to land — so a change
in the real rate arrives as a change in *speed* rather than as a jump. It never
stops, never steps, and never snaps to a reported number.

A plain CSS transition cannot do this, which is worth knowing if you were
expecting one: each new value retargets the transition, so the bar's speed
changes abruptly at every poll. That is finer-grained stepping, not continuous
motion. A transition is still used as a fallback if the script cannot attach.

Measured over a simulated generation, sampling the rendered width every frame:

| | Off | On |
| --- | --- | --- |
| Frames in which the bar moved | 2% | **100%** |
| Frames in which it sat still | 175 of 179 | **0** |
| Fastest frame | 1912 px/s | 47 px/s |

### Themes

**Installing the extension is all it takes.** The theme applies whether or not
Model Chain is enabled, whether or not a Stage 2 checkpoint is selected, and
whether or not you have ever opened the accordion — and on **txt2img, img2img
and Extras alike**, even though Model Chain itself is txt2img-only. It restyles
the WebUI's own progress bar, so there is no version of the bar that belongs to
this extension and no state of the extension that can switch it off. The only
thing that turns it off is its own toggle, or uninstalling.

Tick **Custom progress-bar appearance**, then pick a **Progress-bar theme**:

| Theme | Look |
| --- | --- |
| **Flat** (default) | plain fill — what the WebUI does, in your colour |
| **Gradient** | the fill lightens towards its leading edge |
| **Sheen** | the above, plus a highlight band travelling along the bar |
| **Pulse** | flat fill with a breathing halo around it |
| **Neon** | gradient, sheen and a hard glow — the loud one |
| **Ooze** | glowing sludge that fills from the left, bubbling, with bubbles rising out of the surface and popping above the bar |
| **Custom** | build your own from the three toggles below |

**Progress-bar colour** applies to *whichever* theme you picked — every theme
derives its gradient stops and glow from one colour, so setting it recolours the
whole look rather than only the plain one. Any CSS colour works: `#38bdf8`,
`rgba(56, 189, 248, 0.85)`, `hsl(199 89% 60%)`. Leave it empty to follow your
WebUI theme's own accent colour, which is what keeps it looking right in light
and dark. Something the browser cannot parse is ignored, with a note in the
console, rather than blanking the bar.

Try `#39ff5e` with **Ooze** for toxic slime, `#b026ff` for something more
radioactive, `#ff6a00` for molten.

The three **Custom theme** toggles — fade, sheen, glow — do nothing unless the
theme above is set to `Custom`.

**Ooze is the one theme that takes the bar over completely**, and it is the only
one that overrides what a WebUI theme does there. Two things: it re-enables
overflow, because Lobe hides anything leaving the bar and the bubbles have to
leave it; and it switches off Lobe's animated diagonal stripes across the fill,
which over sludge read as candy rather than as a surface. Lobe's softer top
highlight is left alone. Every other theme here layers with whatever your WebUI
theme draws — Ooze is the exception, because half a takeover looks worse than
either whole.

The rising bubbles are real elements rather than a background pattern, so each
has its own size, speed and drift. They are parented to the bar's *track*,
which the WebUI builds once, rather than to the fill, whose contents it rewrites
twice a second, and they are added by a `MutationObserver` watching for the bar
to appear — which runs after the fact and so cannot interfere with the
generation itself.

If your system asks for reduced motion, most of these themes stop moving
entirely and the completion flash does not fire. **Ooze slows down instead of
stopping**, because motion is the whole content of that theme rather than
decoration on top of it — a still Ooze is a flat green bar under a field of
dots that never move, which looks broken rather than considerate. Everything
runs about three times slower, the sideways drift goes, and the bubbles fade out
rather than bursting.

**Flash the bar when a job finishes** works with every theme. It fires once, at
the end of the whole job; in a chained generation that is after Stage 2, and it
cannot fire at the end of Stage 1, because both stages run inside one
progress-bar lifecycle.

Everything animated respects your system's reduced-motion setting, and the glow
is drawn *outside* the bar so it can never make the percentage and ETA harder to
read.

#### Living with other WebUI themes

The appearance layer is built to share the bar rather than fight for it. It sets
no geometry — no height, offset or radius — so the bar stays wherever your theme
puts it, and it uses no `::before`/`::after`, so a theme that already decorates
the bar keeps its decoration.

[Lobe Theme](https://github.com/lobehub/sd-webui-lobe-theme) was the case
checked in detail. It restyles the WebUI's own bar rather than replacing it, it
never sets the fill colour, and it redefines the same `--primary-*` variables the
default here reads — so with **Flat** and no colour set, the bar picks up Lobe's
accent instead of the WebUI's hardcoded blue, which is an improvement on the
current appearance rather than a change to it.

Lobe also animates diagonal stripes over the bar. **Sheen** and **Neon** would
otherwise put a second moving pattern on the same small element, so the sheen
detects that and stands down by itself, leaving the colour and glow to carry the
look. That check measures the actual conflict rather than looking for a theme by
name, so it works for any theme that decorates the bar the same way.

### A quieter night mode

**On by default.** In the dark theme, Gradio paints a primary button as a solid
block of the theme's accent, and a theme is entitled to a light accent: the Lobe
theme's night mode has a white one out of the box, so **Generate** — 44 pixels
tall and the width of its column — was the brightest thing on a black page, with
**Send**, **Apply settings**, Mini Paint's **Add to Queue** and every other
primary button the same white.

**Quieter night mode** in Settings → Model Chain draws those buttons as a dim
surface instead: the accent let through at a low opacity over whatever is
behind the button, a somewhat stronger line of the same accent around it, and
the page's ordinary text on it. Hovering and pressing strengthen the tint rather
than filling the button in. The accent is still the theme's own, so a theme with
a blue accent gets a blue-tinted Generate and one with a white accent a grey
one; nothing here states a colour of its own. The same surface replaces the
yellow the Lobe theme puts on a dropdown's keyboard-highlighted row, and the
white on the primary buttons of Lobe's own dialogs.

What it does not do: it touches only the dark theme (Lobe's day mode has a
black accent, and a black Generate is no bright spot), only how those buttons
are painted and never their size — Lobe fixes Generate at 44 pixels and the
Forge Assistant measures that box, and both still hold — and nothing else that
the accent colours: slider thumbs, ticked checkboxes, the selected tab's
underline and Interrupt's red are as the theme draws them. It applies to every
tab, under any WebUI theme, because the buttons are Gradio's; and turning it
off puts the solid buttons straight back, no reload needed, because the rule is
a stylesheet keyed on one attribute the page reads live. A browser without
`color-mix()` gets the theme's secondary button surface in place of the tint,
which is the same idea with less finesse.

Checked for real, not on a stub: `tests/test_night_mode.py` renders a
Lobe-shaped night page in Chromium and measures what Generate is painted with
the setting on and off.

## How it behaves

### Exactly one checkpoint switch per Generate click

Stage 1 runs to completion for the whole request (batch size × batch count = N
images) with Model A resident throughout. The extension then performs a single
transition to Model B and refines all N images with Model B resident for the
entire loop. Switching per image would dominate the runtime, so it is never
done — the switch count is independent of your batch dimensions, and the console
logs the one transition.

Switching *back* to Model A is deferred rather than done eagerly, which would
cost a second switch. The selection is restored immediately; the model itself is
swapped back at the start of the next generation, as a warm pointer swap.

### Memory residency

The policy is **VRAM-first, demote only under pressure**, with a
VRAM → system RAM → disk cascade that is demand-driven rather than a fixed
evict-on-switch rule. The panel predicts what the next switch will cost before
you generate:

```
Both models fit in VRAM — no offload expected
Insufficient VRAM for both — Model A will offload to system RAM
Insufficient RAM for cache — Model A will reload from disk on switch
```

Roughly: SDXL fp16 is ~7 GB and Flux.2-Klein 9B fp16 is ~18–20 GB, so dual VRAM
residency of that pair realistically wants a 24 GB card. Quantised Flux builds
(GGUF, nf4, fp4, fp8) are substantially smaller and make dual residency workable
on less. The extension handles both cases and never assumes dual residency.

##### Reading the console

Every line this extension writes carries the time of day to the millisecond:

```
Model Chain [10:14:07.912]: active plan — Creative Writer -> Stage 1 (krea2);
                            image working peak 19.3 GB, set by Stage 1 (measured)
Model Chain [10:14:07.913]: memory budget — 22.7 GB obtainable of 24.0 GB on the card,
                            19.3 GB protected for the image plan, 2.8 GB for the LLM (auto)
```

The clock is inside the name rather than in front of it, so a log somebody
greps for `Model Chain` still finds every line it used to. Half of what is
logged here is a number that only means something against a clock — how long a
switch took, how long a prompt took to read, how long the card sat idle between
two phases — and the host's own handler prints no time at all.

### Generation Memory & Persistent LLM

Everything above is about one workload. A generation is often several — a
Prompt Neutralizer call, a Creative Writer call, a Spatial Composer call,
Stage 1, the handoff into Stage 2, Stage 2 itself, and the Stage 1 warm-up
afterwards — and the phases do not all happen at once.

Before anything runs, the extension works out which of those phases this
generation will actually contain and what each will cost at its peak. That is
the **active plan**, and the accordion of the same name on txt2img shows it:

```
Active plan: Creative Writer -> Spatial Composer -> Stage 1 (krea2) -> Handoff -> Stage 2 (klein9b)

Usable VRAM              24.0 GB
Creative Writer          —          no image residency
Spatial Composer         —          no image residency
Stage 1                  10.0 GB    krea2
Handoff                  17.0 GB    Stage 1 encoders kept; sets the protected peak
Stage 2                  15.0 GB    klein9b
Stage 1 warm-up          10.0 GB    restored for the next press
Image working peak       17.0 GB    the largest phase, not the sum of them
Image-protected budget   17.0 GB    kept clear whatever else asks for it
```

Two rules do the work.

**Mutually exclusive phases share VRAM rather than adding up.** Stage 1 and
Stage 2 take over one another's arena — they never sample at the same time —
so the reserve is the *largest* phase, not the sum. On a 24 GB card, summing a
10 GB Stage 1 and a 15 GB Stage 2 describes a machine that cannot run the
generation at all.

**Real overlaps are still counted.** The handoff deliberately keeps Stage 1's
VAE and text encoder resident while Stage 2 loads, so for that moment there
genuinely are two models' worth of weights on the card. That is a phase of its
own, and on a long chain it is frequently the largest one.

The language model is then placed in what the plan leaves over, and left there.
A phase transition inside a generation is not a reason to re-place it: the
moment Stage 1's weights are released looks like room to grow into, but taking
it means stopping the server the next request was going to reuse. The placement
is reconsidered only when the plan itself changes — a different checkpoint, a
different resolution class, Stage 2 switched on or off — or when the estimate is
demonstrably wrong.

Sizing a placement against instantaneous free VRAM instead is what the section
replaced, and it is worth naming what that looked like. In one user's
`llama-server.log` covering a single session:

- 71 server starts, 47 of which died loading the model;
- the negotiated context alternating 7168 / 8192 across consecutive generations,
  because free VRAM alternated with it, and every change of placement is a
  restart and a lost prompt cache — roughly thirteen seconds of prompt
  evaluation paid again on each one;
- five consecutive generations whose every start attempt failed with
  `cudaMalloc failed: out of memory` on a card that had reported 22.7 GB free
  moments earlier;
- 31 starts that never reached the model at all, dying at argument parsing with
  `invalid device: CUDA0` because no CUDA device could be enumerated on a card
  another process had filled.

Each phase peak is **measured** wherever it can be. The loaded model is asked
directly; a model that is not loaded uses what it weighed the last time it was,
which is how Stage 2 gets a real figure in a plan built while Stage 1 is on the
card. Only a checkpoint this session has never loaded falls back to its file
size plus a fixed overhead — and the panel labels every row so you can tell
which you are looking at.

That distinction is worth more than it sounds. On one Krea 2 setup the file
estimate read 21.4 GB where Forge actually loaded 17.8 GB, and on a 24 GB card
those 3.6 GB of phantom reserve were the entire difference between a language
model with layers on the GPU and one running from system RAM at a fifth of the
prompt speed.

**VRAM the LLM may keep**, in LLM Studio → Setup → *Sharing the cards* (it was
*Persistent LLM VRAM* on the Settings page), controls the ceiling:

| Choice | Effect |
| --- | --- |
| **Automatic** (default) | size llama-server from what the plan leaves over |
| **Custom**, with its amount in GB | a lower ceiling than the calculated allowance |
| **None** | no persistent residency; the whole arena is the image plan's |

A lower Custom cap means more image headroom, fewer GPU-resident expert layers,
lower tokens per second, and a greater chance the server survives every phase
without being touched. A Custom figure *above* the calculated allowance does not
raise it — the control is a way to be more conservative than the arithmetic,
never less.

If a phase overruns its estimate anyway, the image generation wins: optional
warm state is released first, then llama-server is evicted if that is what it
takes to finish the picture. That is recovery rather than scheduling, so it is
recorded and shown in the same section, with the amount of the miss and a
suggested safer cap — and the language model is not silently promoted back to
the placement that failed.

#### How this works on Forge Neo, and one honest limitation

Forge Neo keeps exactly one checkpoint in `sd_models.model_data.sd_model`, and
`forge_model_reload()` unconditionally calls `memory_management.unload_all_models()`
and drops its reference before loading a new checkpoint from disk. Rather than
reimplement offload logic — which the design explicitly rules out — this
extension cooperates with that path:

- `unload_all_models()` calls `ModelPatcher.detach()`, which **moves** weights to
  the patcher's offload device (system RAM). It does not free them. A checkpoint
  normally disappears from RAM only because `forge_model_reload()` drops the last
  Python reference and the garbage collector reclaims it.
- Keeping a checkpoint resident in system RAM is therefore exactly a matter of
  holding a reference to its `sd_model` across the switch. That is what the cache
  in `mc_memory.py` is.
- Restoring a cached checkpoint is a pointer swap: the object goes back into
  `model_data`, `forge_hash` is set to match `forge_loading_parameters`, and the
  next `forge_model_reload()` returns early instead of touching the disk. No
  `unload_all_models()` runs on that path, so VRAM is reclaimed only on demand by
  `memory_management.load_models_gpu()` — which is the demand-driven cascade,
  implemented entirely through host entry points.

The limitation worth stating plainly: **the very first load of a checkpoint must
go through `forge_model_reload()`, and that host function unloads everything
before it loads.** A cold first switch therefore demotes the outgoing model to
RAM even when both would have fit in VRAM together. Every subsequent switch
between two cached checkpoints is a warm pointer swap with demand-driven VRAM
eviction — that is where "both models stay hot in VRAM" and the speedup over a
cold disk load actually come from. Avoiding the first-switch unload would mean
replacing the host's loader, which is a bigger and more fragile change than this
extension should make.

#### Model flags travel with the cached model

`forge_loader` sets a group of `dynamic_args` flags on every load — `kontext`,
`edit`, `qwen21`, `nunchaku`, `klein`, `wan`, `pid`, `anima`, `krea2`, `moss` —
that describe *which model is loaded*. A warm pointer swap never runs the
loader, so the cache snapshots those flags alongside each model and re-applies
them (plus `dynamic_args.reset()`) on reinstatement.

This is not cosmetic. `nunchaku` selects a different LoRA application path,
`kontext` and `edit` decide whether Flux.1 and Qwen-Image use reference
conditioning, `qwen21` whether ImageStitch hands Qwen-Image 2.1 its pictures,
`klein` changes sampling, `pid` changes the latent shape, and `moss` whether
Skip Layer Guidance runs at all (Forge Neo runs it for MOSS-Image alone).
Leaving them describing the previously loaded checkpoint would corrupt
generation — and it would show up exactly when chaining two architecturally
different models, which is the whole point of the extension.

The list is the loader's own assignments, and Forge Neo grows it: `qwen21`
(7 October 2026) and `moss` (21 October 2026) came later than the rest and were
added here on 22 October. `dynamic_args.reset()` does not clear these flags, so
a flag missing here keeps whatever the last real load wrote.

#### So does the latent scale

`forge_model_reload()` ends by writing `modules.processing.opt_f` from the VAE
it has just loaded — 16 for Flux.2, 8 for everything else, including a Wan VAE
whose ratio is a tuple rather than an int. That single module-level number is
what `process_images_inner` divides the requested pixel size by to shape the
noise, so it has to describe the model that is about to sample.

A warm swap runs no loader, so the extension writes it too, on both directions
of the switch. Without that, a Krea 2 → Flux.2 Klein chain is correct on the
first Generate — both models are loaded from disk — and wrong on every one
after it: Krea 2 comes back from the RAM cache under Flux.2's 16, a 640×960
request becomes a 60×40 latent, and Krea 2's VAE decodes it to a 320×480 image.
Stage 2 then refines exactly what it was handed, at half size, which is where
the user sees it and where the extension gets the blame.

Because the value is a global that any code path can leave stale, it is also
checked at the top of every generation and corrected — loudly, since arriving
there means a swap happened that nothing accounted for — while correcting it is
still free. The geometry line in a wrong-size report names both the divisor in
force and the one the loaded model's VAE asks for; those disagreeing *is* the
wrong size.

The RAM budget check is fail-safe rather than best-effort: host RAM exhaustion
can hang or kill the whole process, so a model that would breach the budget is
released instead of cached, and if system RAM cannot be detected at all the cache
is disabled rather than guessed at.

The budget is not a fixed ceiling either. It is the lower of the configured
maximum and *what the cache already holds plus the RAM actually free*, so it
tracks the machine rather than a number chosen once — which is why the same
pairing can hold both models on one generation and only one on the next.

#### Which entry gets evicted

Recency alone picks the wrong victim at exactly the moment a switch happens.
Every switch stashes the outgoing model moments before restoring the incoming
one, and the incoming model has not been touched since the previous generation
— so it is the least recently used, so plain LRU throws out the very model that
is about to be installed. It then reloads from disk immediately.

Both switch points therefore name the entry they are about to fetch, and the
cache will not evict it. When the budget only fits one model, the model being
*put away* is refused instead: that costs a disk load on some later switch,
where evicting the one being *fetched* costs one now, and the deferred cost may
never be paid at all if free RAM recovers first. The refusal message says which
of the two happened, because "not enough system RAM" on its own reads as a
fault when the cache has in fact just made the right choice deliberately.

#### Pinning Stage 1's encoders

When two models cannot both fit, the switch is dominated by moving weights, and
the encoders are a disproportionate share of it. One measured Krea 2 → Flux.2
cycle spent 3.7s moving Stage 1's text encoder against 5.6s for its UNet — for a
component a fraction of the size.

So when making room for Stage 2, Stage 1's text encoder and VAE are spared and
only the UNets are swapped. Stage 2's own encoders stay evictable, which is the
asymmetry that makes it worthwhile: Stage 1 is the model you always come back to.

Two conditions have to hold, and both fail quietly and visibly in the log:

- **Stage 2 must still fit alongside them.** Pinning more than the card can
  spare is worse than not pinning at all — the eviction would fall short of its
  target and the host would then make up the difference by partially unloading
  *while* it loads, which is the slow path this is trying to avoid.
- **The switch must be a warm one.** A cold first load of Stage 2 goes through
  `forge_model_reload()`, which calls `unload_all_models()` and takes everything
  down regardless. From the second generation onward the switch is warm and the
  pin applies.

#### Prepared LoRA state

Forge's LoRA loader does not patch weights on every generation. It builds a
patched clone of `forge_objects` once and records what produced it in
`sd_model.current_lora_hash` — a string built from the network names, their
text-encoder and UNet multipliers and any dynamic dimensions. The next call
compares that string and returns early when it matches.

Because this extension caches whole `sd_model` objects rather than reloading
them, that hash travels with the cached model, and the early return keeps
working across a warm swap. **So there is nothing here that reapplies a LoRA, and
nothing that moves patched state around by hand.** Preserving the prepared state
is a matter of not breaking the host's own mechanism, and the work is entirely in
knowing when preserving it would be wrong:

- **The other stage never inherits it.** Each entry records which stage prepared
  it. Two different checkpoints are two different cache entries and the question
  never arises, but one checkpoint used by both stages carries a single prepared
  state belonging to whichever stage ran last — and handing that to the other one
  is the same cross-stage leak the prompt stripping prevents.
- **A state that changed while the model sat in the cache is not trusted.** The
  recorded hash and the live one are compared on the way back in.
- **Backends that rebuild rather than move are excluded.** Nunchaku folds LoRA
  weights into a quantised kernel instead of a patcher clone, so its prepared
  state is not the movable object the rest of this assumes. Those models fall
  back to the host's normal path and the console says so.
- **A failed refine invalidates it.** A pass that raised part way through LoRA
  application leaves the host believing a state is applied that partly is not.
  In a stock session that belief dies with the next checkpoint load; here the
  model object is kept, so the belief would outlive the job that created it.
  Throwing it away costs one reapplication.

Changing the LoRA name, its weight, the on-the-fly patching mode or the model
needs none of this: those all change the host's own hash, so the host reapplies
without being asked to. What is above is only about the cases where the hash
would *match* and should not be believed.

Invalidation is always the conservative direction — the worst it can do is make
the host redo work it could have skipped. Nothing here ever writes a hash, only
clears one.

#### Warm LoRA, Cold LoRA

Forge merges a LoRA *into* the weights, and keeps a way back: for every layer it
patches, the original weight is filed in the patcher's `backup`, on the offload
device — system RAM — and written back whenever the LoRA set changes or the
model is unloaded. That is what makes a LoRA change a round trip through RAM
(median twenty seconds in one user's log) rather than a read of the checkpoint.
It is also RAM the machine does not get back for as long as the LoRA is merged.
From that log, the same model on the same card:

| moment | free RAM |
| --- | --- |
| model on the card, no LoRA | 38.6 GB |
| the same model, first LoRA merged | 26.5 GB |
| after a restart, no LoRA | 32.3 GB |
| first LoRA merged again | 20.3 GB |

Twelve gigabytes: the whole 12.6 GB transformer, because the LoRA touched nearly
every layer. **Warm LoRA** is Forge's way and the default; nothing above changes.
**Cold LoRA** frees those originals — the moment it is chosen, if nothing is
generating, and after every generation otherwise — and the loaded model becomes
a *blob* the extension owns: the merged weights are the model now, with no
record of what they were.

The rule that makes a blob safe is **nothing is ever merged on top of one**. A
blob serves the LoRA set baked into it exactly as it is, and the host's own
early return makes an unchanged set cost nothing. Any other set — a weight
changed, a LoRA added, the set reordered, every LoRA removed — *evicts* the
blob: the extension drops it with Forge's own Unload at the start of the
generation, before the host parses the prompt's networks, so the host reads the
checkpoint from disk and merges the new set into fresh weights. That cold load is
the price, and the console says so:

```
Model Chain: Cold LoRA — the prompt asks for <lora:x:0.8> and the model carries
             <lora:x:1.0> baked in; the checkpoint reloads from disk for this
             generation rather than merging on top of a blob
```

The prompt is read the way the host reads it: the positive prompts, with styles
applied and Settings' *Add network to prompt* added, and with hires fix on, the
hires prompt as a second set when it differs — a generation that would change
sets half way through evicts the blob too. Under that there is a net at the last
hook before sampling: if the host has rebuilt its LoRA state over a blob
anyway, the new patches are taken off before any weight moves, the generation
is stopped rather than finished on the wrong weights, and the model is dropped
at the start of the next one. The cache plays by the same rule — a cached blob
that may not keep its state (the other stage, a state that changed while it was
cached, the preserve setting turned off) is read from disk rather than marked
for the rebuild an ordinary model gets, and so is a blob whose refine failed.

What is never baked: a model only partly on the card (the host applies the LoRA
to the offloaded layers at run time from the very patches a bake would clear), a
LoRA applied on the fly (nothing is merged), and a merge the host has not
finished (its stamp on the model does not match the patcher). Each is said on the
console; none is an error.

Turning **Warm** back on frees nothing and restores nothing: the originals are
gone. The blob stays a blob until its next LoRA change, and from that reload on
the originals are kept, because Warm is on. So the scenario this is built for
reads: RAM is getting low, flip to Cold, twelve gigabytes come back; flip to Warm
later and the *next* LoRA stays warm. The switch is in the Forge Assistant's ⋯
menu, under **Models**, and in Settings → Model Chain → **LoRA originals in
system RAM**; the header's free-memory tooltip says how much the originals hold.

#### Keeping the image model in VRAM (experimental, off by default)

Getting the image model onto the card is two costs. The pointer swap out of the
RAM cache is cheap; moving the weights into VRAM is not, and it happens lazily
the moment the sampler first asks for them. Left to the next Generate click, you
wait through the whole move before a single step runs — and so does every LoRA,
which is applied by walking the weights it patches and is therefore as slow as
the bus when they are not on the card. **A slow LoRA and a cold model are one
symptom, not two.**

The warm-up runs on a background thread as soon as a generation finishes, so it
overlaps the time you spend looking at the images you just got. Running it
inline would gain nothing — `postprocess` runs before the generation call
returns, so an inline warm-up would just move the same wait to before the
gallery appears.

There are three shapes of work, and it picks whichever applies:

| It finds | It does |
| --- | --- |
| a checkpoint Model Chain swapped out for Stage 2 | swaps it back in from the RAM cache, then moves its weights |
| the selected checkpoint loaded but only partly on the card | moves the rest of its diffusion model's weights — and of its text encoder and VAE only under [the setting that asks for them](#the-text-encoder-after-a-generation) |
| nothing usable loaded | asks the host's own loader for it — **only** when an explicit warm-up asked, never on the background pass, because reading a checkpoint off disk is expensive whether or not anybody is waiting |

The second row is the ordinary case and it is the one a single-stage plan lives
in. A plan with no Stage 2 never swaps anything out, so for a long time there
was nothing to trigger a warm-up at all: the model sat in system RAM between
generations, and the console said so twice per generation without either line
being able to do anything about it.

**"Warm" means ready to sample, not "a thread ran".** The worker gets Stage 1
loaded, budgets VRAM for it, moves its weights through the host's own
`load_models_gpu`, and then *measures* how much of the model the host reports
resident. A warm-up that ran out of room reports partial rather than success,
and every generation opens with a line saying which it got:

```
Model Chain: Stage 1 is warm — 12.4 GB already in VRAM (preloaded in 8.5s).
Model Chain: Stage 1 is partially warm — 7.2 GB of 12.4 GB in VRAM, the rest
             moves on demand (preloaded in 5.1s).
Model Chain: Stage 1 is cold — 12.4 GB still to move from system RAM
             (no warm-up is enabled).
```

That line is measured against the host's live view every time, not reported from
what the warm-up believed it achieved.

##### It declines to warm a model the prompt is about to re-merge

There is one case where placing weights on the card before a generation makes
that generation *slower*, and it is not a rare one — it is any prompt with a
LoRA in it on a freshly loaded model.

With **on-the-fly LoRA off** — Forge's default — a LoRA is not held beside the
weights, it is merged *into* them, and the host stamps each model with which
merge it is carrying. Its LoRA loader applies patches to a *clone* of the
patcher, so a composite the resident weights do not already carry produces a new
`patches_uuid`, and the host answers a mismatch by moving the whole model to
system RAM and loading all of it back with the new merge applied.

A warm-up running first is what *creates* that mismatch. Without one, the pass's
own first load happens after the LoRA has been added, the model carries no merge
yet, and there is no round trip at all. From a user's log — a 24 GB card, an
18.3 GB plan, a single LoRA in the prompt:

```
warm-up finished in 19.7s — armed — image model
[LORA] Loaded ... 264 keys at weight 1.0 (skipped 0 keys) with on_the_fly = False
Requested to load KModel
loaded completely; 15860.23 MB usable, 12866.82 MB loaded, full load: True
Moving model(s) has taken 106.95 seconds
  25%|████████▊       | 2/8 [06:34<19:43, 197.23s/it]
```

Twenty seconds of warming bought a hundred and seven seconds of undoing, and
left so little of the card free that sampling spilled into system memory at 197
seconds a step. The same session, with the prompt unchanged so the host took its
early return, ran eight steps in six.

So the warm-up now asks, before it moves anything, whether the pass behind it is
*certain* to re-merge these weights. Two cases need nothing inferred:

| The loaded model carries | The prompt asks for | Then |
| --- | --- | --- |
| no networks | an extra network | it will merge — **weights stay in system RAM** |
| a network | no networks | it will unmerge — **weights stay in system RAM** |
| a network | a network | not knowable here — warm as usual |
| no networks | no networks | nothing will change — warm as usual |

The third row is deliberately left alone. Telling two non-empty composites apart
means resolving names to filenames the way the host's own loader does, which is
the reimplementation this extension does not do — and it is also the cheap case,
because a model already carrying a merge has been through a generation and its
weights are already on the card. What happens to weights that *are* on the card
when the merge changes is the next section's.

**Only the placement is held back.** The load itself still happens: the host
builds the model, resolves its modules, consumes its unload flag, and the next
generation still re-budgets. What is deferred is the reading of the weight
bytes — and that is not a saving given up. Forge opens a safetensors file
through `safetensors.safe_open` (`backend/utils.py`), so the tensors are
memory-mapped and their pages fault in only when something first touches them,
which is the move to the card. It is why an 18.3 GB warm-up reports "moved at
1,028 MB/s": that is the checkpoint's drive, not the bus.

So the bytes are read exactly once either way. Held, they are read by the host's
own load at sampling, with the LoRA merged during the same pass. Unheld, they
were read by the warm-up **and then paid for again** by the 12.6 GB round trip
that followed. The console says which happened:

```
Model Chain: Stage 1 is loaded but its weights are staying off the card for
             this generation — the prompt asks for an extra network and nothing
             is applied yet, so the host will merge it into these weights.
             Moving them there first would cost the move twice, because the
             host takes them off again to merge
```

The background warm-up that runs *after* a generation passes no prompt and is
never held. It cannot know what will be typed next, and it is the cheap case
anyway — topping a resident model back up by a few hundred megabytes.

###### Where this came from, because the timeline is misleading

None of the host-side machinery above changed in the Forge Neo update the user
who reported this had just installed. `partially_load`, the `current_weight_patches_uuid`
stamp, `add_patches` regenerating `patches_uuid`, `unpatch_model`'s move to the
offload device — all byte-identical across that update. The round trip is old.

What changed is *ours*, and it is
[#191](https://github.com/RJSprod/SD-Neo-ModelSwitchRefiner/pull/191), "Let a
warm-up's disk load count as the reload Forge was waiting for". That fixed a
real double load: the warm-up ran `forge_model_reload`, consumed nothing, and
Forge's `manage_model_and_prompt_cache` then called `unload_all_models()`
because `need_global_unload` was still up — moving every weight the warm-up had
just placed back off the card.

But `unload_all_models()` was also, accidentally, the thing that made the first
generation of a session safe. It reaches
`model_unload` → `detach(unpatch_weights=True)` → `unpatch_model(offload_device,
unpatch_weights=True)`, and that clears `current_weight_patches_uuid` on its way
past. So before #191 the first pass always started from an unstamped model and
always took the single-pass branch, however many LoRAs the prompt carried.

After #191 the flag is consumed, the flush does not happen, and the weights stay
on the card *with the stamp set* — which is precisely the state that makes the
first LoRA of the session cost a full round trip on a card the plan has already
filled. It is why the catastrophic case in that log is always the first
generation after a restart, and why the mid-session LoRA changes only cost the
ordinary ten to sixteen seconds.

#191 is not reverted here and should not be: the double load it fixed is real,
and holding the placement keeps its benefit for every prompt that is not about
to re-merge. It is recorded because "we updated Forge and it broke" was the
wrong end of the telescope, and the next person to read this log will start from
the same wrong end.

**If you change LoRAs or their weights often, turn on-the-fly LoRA on.** Forge's
**Diffusion in Low Bits** dropdown offers each storage mode twice, once plain and
once as *(fp16 LoRA)*; the second sets `dynamic_args.online_lora`, which keeps
the LoRA beside the weights instead of merging it into them. No merge means no
round trip on any change, at the cost of some per-step sampling speed. `Automatic
(fp16 LoRA)` is the same storage dtype as `Automatic`.

##### A change of merge is a change of model

Holding the placement covers a model that is *not yet* on the card. The other
half of the same problem is a model that already is — a mid-session LoRA change
on weights that several generations have left resident, which is where a
prompt's first LoRA lands whenever the warm-up placed nothing because nothing
needed placing. From a user's log, one no-LoRA generation after another and
then a prompt with a LoRA in it:

```
Stage 1 is warm — 18.3 GB already in VRAM (preloaded in 0.9s).
[LORA] Loaded krea2_turbo_2step_rank_64_lora.safetensors for KModel-UNet with 228 keys at weight 0.8
Requested to load KModel
loaded completely; 15828.71 MB usable, 12866.82 MB loaded, full load: True
Moving model(s) has taken 101.95 seconds
  0%|          | 0/3 [00:00<?, ?it/s]
```

The first step never finished, the generation was abandoned, and the one that
followed ran at ten seconds a step before the card recovered. What the host did
in those 102 seconds is the round trip above — every weight to system RAM,
every weight back with the merge applied — made *inside the sampler's own
load*, with the allocator's cache holding the old copy's blocks the whole way
through, on a card the plan had already filled. Nothing in this extension had
moved anything, and nothing in it could have known what was coming: the
decision is the host's, and it takes it a few milliseconds before the first
step.

So the extension takes it first. A LoRA added, removed, reweighted or swapped is
treated as what it is — a change of model — and the weights the host is about
to take off the card to re-merge leave it before the sampler asks for them,
through the host's own `free_memory`, with everything else on the card named as
kept and the host's cache flushed behind them. The host then finds a model to
load and free VRAM to load it into, and does what it does for a cold model: one
load, merge included, which the same card measures at about twenty seconds. The
console line has this shape:

```
Model Chain: Stage 1's KModel left the card before this pass (12.6 GB in 9.8s,
             4.4 GB -> 17.0 GB free): the prompt changed what is merged into
             its weights, and the host re-merges a LoRA by moving every weight
             to system RAM and back. Moved out here first, the merge loads into
             free VRAM instead of over the old copy. A change of LoRA is a
             change of model, and costs one load
Requested to load KModel
loaded completely; 21689.52 MB usable, 12866.82 MB loaded, full load: True
Moving model(s) has taken 19.7 seconds
```

The test is the host's own — the merge stamp on the model against the
`patches_uuid` of the patcher the sampler was handed — read at the last hook
before `sampling_prepare`, for the first pass and the hires pass alike. Nothing
is inferred from prompt text, so it covers every case the table above cannot: a
weight changed from 0.8 to 1.0, a second LoRA added, the set reordered, every
LoRA removed. A model the host never stamped, a model already off the card, and
a host whose `free_memory` cannot be told what to keep are all left alone, and
the host makes its own move as it always did.

It is an eviction inside the image family and nothing more. The text encoder and
VAE stay where they are, no language model is asked for anything, and the broker
is not involved — the rule that an image generation may reclaim VRAM from an
idle LLM is unchanged, and this is not that rule.

Two things it does not do. It does not avoid the load: a merge is a rewrite of
the weights and the host makes it from system RAM, so the bytes cross the bus
once whatever else happens — what changes is that they no longer cross it twice
under a full card. And it does not decide the warm-up's third row above: a model
carrying one merge, warmed cold while the prompt asks for another, is still
placed and then evicted and reloaded. That costs the warm-up's placement, which
holding would have saved, and it stays that way until telling two merges apart
is worth reimplementing the host's name resolution.

###### The card being over-committed is measured

The state the task manager shows as "VRAM full" while everything crawls is
PyTorch holding more GPU memory than the card has given out. The Windows driver
does not refuse an allocation the card cannot hold; it places it in shared
system memory, and every step that touches it runs at bus speed. That is a
certain reading from inside the process — `memory_reserved` against
`mem_get_info` — and both the eviction line above and the sampler's demand line
carry it whenever it is not zero:

```
... The card was already over-committed: at least 1.5 GB of PyTorch's
allocations sat outside its own memory, in shared system memory, where every
step that touches them runs at bus speed
```

The demand line is printed for a pass that fits, too, when the card is in that
state: a pass that fits on paper and runs at bus speed is the one case where
"nothing leaves" would be the wrong thing to say.

##### Its relationship with "Warm up before generating"

Two settings, two questions. This one permits a background thread **after** a
generation. [**Warm up before generating**](#settings) asks for the pipeline to
be loaded **before** somebody waits on it, and it does the image model first,
because Generate is what you are sitting in front of. Turning that one on
therefore turns this work on for the moments it names, whichever way this one is
set — requiring both, with this one off by default and named after the other
half of the extension, only produced warm-ups that spent twenty seconds starting
llama-server and reported the image model cold.

The circuit breaker below is not lifted by either: a machine where this does not
work is a machine where it does not work however it was asked for.

##### When the host's sampler undoes it

A warm-up can leave the card exactly as the next generation wants it and still
be undone before the first step. Forge's sampler asks `load_models_gpu` for the
UNet with a memory requirement of its own — the pass's activations, plus
whatever other extensions have reserved on the model through
`add_extra_preserved_memory_during_sampling`, plus Forge's own reserve — and
`load_models_gpu` frees against that figure with nothing protected. A request
larger than what is free beside the resident weights evicts the text encoder,
and the VAE with it, and the warm-up after the generation moves them straight
back. From a user's log, one generation after another with nothing changed:

```
Stage 1 is warm — 18.3 GB already in VRAM (preloaded in 4.9s).
Moving model(s) has taken 4.55 seconds                       ← the text encoder leaving
100%|████████| 3/3
Stage 1 needs 19.7 GB, has 10.0 GB free and 12.6 GB already resident — no eviction needed
Requested to load JointTextEncoder
Moving model(s) has taken 4.92 seconds                       ← and coming back
```

The host says nothing about why, so this extension does, on the line before the
pass:

```
Model Chain: the host's sampler is about to ask for 10.4 GB of free VRAM beside
             Stage 1's weights and the card has 4.4 GB, so it will evict 5.7 GB
             before the first step, taken from the 0.1 GB Qwen2DVAE and the
             5.6 GB JointTextEncoder — and that is everything else on the card,
             so the pass still starts short. The request is made of 1.8 GB for
             this pass's activations (a 1x16x128x128 latent), 8.6 GB reserved
             during sampling on the model by another extension (Forge's
             extra_preserved_memory_during_sampling; this extension makes no
             such reservation)
```

Each figure names its owner. This extension makes no reservation of that kind,
and `extra_preserved_memory_during_sampling` is cumulative and copied onto every
clone of the patcher — the one the LoRA loader makes on each change of networks
included — so a reservation another extension made once outlives the generation
that made it. A fourth term appears when the host counts weights as still to
load although they are resident: a clone of a patcher that was never itself
loaded carries a stale device tag, and the host asks for room to load all of it.

The warm-up used to move the text encoder back afterwards on purpose, and the
next batch above one pushed it off again before its first step: the generation
paid the move twice, and the log said so. Three things answer that now, each
below: the warm-up leaves the encoder where the host put it unless a setting
asks otherwise; a pass at CFG 1 is charged for each image once rather than
twice; and every pass says what it really allocated beside what the host asked
for, so the request's size is a measurement rather than a mystery.

##### The text encoder after a generation

**Move the text encoder and VAE back to VRAM after a generation**, under
Settings → Model Chain, default **off**.

Off, a warm-up moves the diffusion model and nothing else. The text encoder and
the VAE stay wherever Forge put them — on the card after a pass that had room
for them, in system RAM after one that pushed them off — and Forge loads them
again when something needs them: the encoder when a new prompt has to be read,
the VAE at the decode. A repeated prompt never needs the encoder at all,
because Forge caches a prompt's conditioning across generations, so
back-to-back generations with nothing changed move nothing. A new prompt at a
batch above one pays the encoder's load once, at the press, and the sampler
pushes it off again before the first step; at batch 1 nothing is pushed off and
the encoder simply stays. With the encoder in system RAM the card has its room
free beside the diffusion model, which is what lets a batch of two or three
sample without any eviction on a 24 GB card holding an 18 GB checkpoint.

On, the warm-up moves everything back after every generation, which is what it
did before the setting existed: the next generation's prompt is encoded without
a wait, and a batch above one pushes the encoder off again before its first
step.

What the log says of it, off, after a pass that pushed the encoder off:

```
Model Chain: Stage 1 needs 12.6 GB for its diffusion model plus 1.5 GB of headroom,
             has 9.9 GB free and 12.6 GB of it already resident — no eviction needed
Model Chain: Stage 1 is warm — 12.6 GB already in VRAM (preloaded in 0.9s); its text
             encoder and VAE stay in system RAM (5.6 GB) until a prompt or a decode
             needs them.
```

The warm-up's own budget is for what it moves — the diffusion model's missing
part and the pass's headroom — never for weights it is leaving in system RAM,
so it evicts nothing to make room for an encoder it will not move, and never
reports the model short of warm over one. The headroom handed to the host is
still trimmed against the whole checkpoint, because a pass runs with the
encoder on the card whenever a prompt had to be read first.

##### Counting each image once at CFG 1

Forge sizes the room it asks for before a pass from a latent with the batch
**doubled**: `sampling_prepare` reads `(2 if shared.batch_cond_uncond else 1)
* batch`, because a pass at a CFG above one runs the positive and the negative
prompt through the model together. At CFG 1 it runs the positive alone — the
negative is dropped outright — so half of the request is for a pass that never
happens. On the user's card that half was the difference between a batch of two
fitting beside the weights (3.5 GB asked against 4.3 GB free) and not (6.3 GB).

`shared.batch_cond_uncond` is a module constant in Forge Neo, not the Settings
page's *Batch Cond/Uncond* (that is `opts.batch_cond_uncond`, which neither the
request nor the sampler reads), so no setting of Forge's own shrinks the
request. **Count each image once in Forge's VRAM request at CFG 1**, under
Settings → Model Chain, default **on**, sets the constant to False for the
moment the host reads it and puts it back at the first sampling step — only
when all of this holds:

- the pass runs at CFG 1 (the hires pass has a CFG of its own) and the host's
  CFG-1 optimisation is on, so no negative pass will run;
- every image's conditioning is one part (no `AND` composition), so the flag's
  other reading, whether two conditioning entries may share a forward pass,
  changes nothing;
- the host still reads the constant where this expects it — the source of its
  `sampling_prepare` names it; and
- **the Forge build is the one the setting was turned on with.** The first start
  with the setting on records the installed build (its version and commit) in a
  hidden option. After a Forge update the override stands down with a warning
  in the log, until the setting is turned off and on again on the new build,
  which records that one. An override of a host internal is tied to the host it
  was verified on, at the user's word.

The log says which:

```
Model Chain: Forge's VRAM request counts each image once at CFG 1 — pinned to Forge
             neo 2.30 @ 1a2b3c4d5e, the build it was turned on with
Model Chain: counting each image once in Forge's VRAM request for this CFG 1 pass
             (Forge neo 2.30 @ 1a2b3c4d5e); the request would otherwise count every
             image twice, for a negative pass that does not run at CFG 1
Model Chain: Forge is neo 2.31 @ ffffffffff now, not the neo 2.30 @ 1a2b3c4d5e the
             setting was turned on with — counting each image once is off until the
             setting is turned off and on again on this build
```

and the sampler's own line reads `(a 2x16x1x128x128 latent, each image counted
once)` while it is in force. The extension's reading of the request follows the
host's flag either way, so it always says what the host will actually ask.

##### A batch's prompts of different lengths

Before every sampling step Forge stacks the conditioning of every image in the
batch. When the images' prompts differ in length — a wildcard picked per image
does that — they cannot be stacked as they are, and what Forge Neo does with
them has changed twice:

| Forge Neo | Prompts of different lengths | A batch of two, 250 and 254 tokens, on Krea 2 |
|---|---|---|
| Until 2026-10-30 | Padded to the longest with copies of their last token | One model pass a step, 254 tokens each |
| 2026-10-30 (`49bc706`) | Repeated whole up to the least common multiple of the lengths | 31,750 tokens each, 7.3 GB: out of memory |
| Since 2026-10-31 (`2d79fc2f`) | Grouped by length, each group a model pass of its own | Two model passes a step, one image each |

Krea 2's text encoder gives every token 12 layers × 2560 float32 values
(120 KiB), unpadded, which is why the repeat ran a 24 GB card out of memory on
every wildcard batch above one. Forge's grouping since 2026-10-31 is bounded and
exact — each image is what its prompt gives alone — but a batch whose prompts
are all of different lengths is then one pass per image every step, the batch
in name only; above CFG 1 the negative prompts cannot join those passes either.

**Pad a batch's prompts to the longest, so a batch with wildcards runs as one
pass**, under Settings → Model Chain, default **on**, puts the old padding back
on every one of those builds: the shorter prompts are padded as Forge padded
them before 2026-10-30 and the batch is stacked into one tensor, so it is one
model pass, as a batch without wildcards is. Every other batch, including every
batch whose prompts are one length, is Forge's own. The cost is the old one: a
shorter prompt sees a few copies of its last token, so its image differs very
slightly from the same prompt made alone. Off leaves Forge's own way. The
switch is read on every call, so a change applies from the next sampling step.

The padding is **on after the update to the new Forge whatever the switch said
before**: a WebUI whose settings had it off — saved while it was on its way to
being retired, or turned off to compare — is switched on once at the first
start of this build, the log saying so, and the change written to the settings
file. That happens once (a hidden record, `model_chain_pad_batch_prompts_record`,
says when and what the switch had been); turned off afterwards, it stays off,
and no later update of Forge or of this extension turns it on again.

How much faster one pass is than a pass per length depends on how busy the card
already is with one image; it was not measured on a GPU. To see it on yours,
generate a batch of two at a fixed seed twice with the switch off — once with a
plain prompt, once with a wildcard whose picks differ in length — and compare
the seconds per step: the plain prompt's is what the padding gives the wildcard
batch.

Forge's function is wrapped where it stacks: `stack_conditioning` since
2026-10-31, `stack_conds` on the 2026-10-30 build. It is not pinned to a Forge
build the way counting each image once is; it is tied to the host by what the
host does. At every start the function is asked what it makes of a 3-token and
a 5-token tensor: the two handed back unstacked is the grouping, 15 tokens the
repeat, 5 the padding (a Forge that pads itself is padded exactly as before),
and any other answer leaves Forge's function alone, with a warning in the log
that the padding is off on that build — Forge changed the function again, and
its new code is to be read.

The log:

```
Model Chain: Forge runs a batch's prompts of different lengths as a model pass for
             each length; they are padded to the longest instead, so the batch is
             one pass, as Forge did before 2026-10-30
Model Chain: a batch's prompts were 250 and 254 tokens long and were padded to 254,
             as Forge did before 2026-10-30; Forge's own batching would have run 2
             model passes a step in place of one
```

The second line is said once a session for each set of lengths. On the
2026-10-30 build the first line says Forge *repeats* the prompts and the second
gives the size the repeat would have built.

##### A capital AND or OR in a prompt a model wrote

Forge reads **AND** in capitals, a word of its own, as the end of one prompt and
the start of another: each piece is a prompt of its own and every step blends
what each one makes (its composable prompts). A model writing a prompt does not
mean that. On 2026-12-19 a Conversation+ layout with an AND in it was read as two
prompts, and another as five, of very different lengths: the pictures came out
with wrong colours and burnt, and twice as slow, every piece run at the longest
one's length -- the padding above fills a short piece with copies of its last
token, a 72-token piece with 1,460 of them (`model_chain.log`'s *a batch's
prompts were 72 and 1,532 tokens long* at a batch of one is this; a batch of one
has nothing else to pad).

So every prompt this extension makes a picture or a video from has each capital
**AND** and **OR** written in lower case where it is handed to the generator
(2026-12-19: "a simple filter on the prompt before it gets sent to the
generator"; "that's for every image and media we create"): a Conversation+ run's
words and both Literal boxes on their way to Forge, its prompt on its way to
WanGP, and Creative Mode's written prompt, each later batch's and what Stage 2
inherits. Only a word in capitals alone: *ANDROID*, *ORANGE* and *And* stay, as
do a LoRA's tag and a `__wildcard__`'s name. The log says how many, never the
words. A prompt you type into Forge and generate yourself is never touched: there
AND is Forge's to read as you meant it.

##### What the pass really used

Whether Forge's allowance is a good bet is a question only a measurement
answers, so every Stage 1 pass is measured and said beside the request:

```
Model Chain: the Stage 1 pass used 3.2 GB of working VRAM at its peak — a batch of 4
             at 1024x1024 (0.80 GB per image); Forge's sampler had asked for 11.9 GB
             free beside the weights, 11.2 GB of it for activations (2.80 GB per
             image) — 3.5x what the pass used. Against the batch of 1 at this size:
             +0.80 GB used per extra image against 2.80 GB charged for each.
             PyTorch's own allocations only, so a floor on what the driver had to find
```

The window is the sampling itself: it opens at the first sampling step, after
the host has made its room and loaded what it loads, by resetting PyTorch's
peak counter and reading what is allocated then — the weights on the card, the
latents, the conditioning — and it closes when the sampler returns (or when the
hires pass is armed, which follows the first pass without a boundary of its
own). Peak less baseline is the working VRAM the pass needed beyond what was
already there: exactly what the host's allowance is meant to cover. The
increment is said whenever the same size has been measured at another batch
size this session, so a run of batch 1, 2, 3 and 4 at one size answers the
question per extra image. PyTorch's counter sees its own allocator and nothing
else — not cuBLAS workspaces, not the CUDA context, not fragmentation — so the
figure is a floor on what the driver had to find, and the line says so. Stage 2
runs without the host's per-pass hooks and is not measured.

The automatic reserve's own observation (see [The reserve](#the-reserve)) reads
the same counter, so for a Stage 1 pass its window now opens at the first
sampling step too: weights the sampler pushed off before sampling no longer
count as activations there; what the sampling and the decode allocate still
does, and the bounds on it are unchanged.

##### What happens when it goes wrong

Nothing downstream depends on it completing, and the failure behaviour is the
part worth trusting:

- **A Generate that arrives mid-warm-up waits, and the wait is never wasted.**
  The next generation joins the thread before touching any model and then takes
  the same lock, so the worst case is exactly the wait you would have had anyway.
  A wait long enough to notice is logged, so a slow first click has a visible
  explanation rather than looking like a hang.
- **A single failure costs one generation, not the session.** If the swap never
  happened, nothing moved. If it did, Stage 1 *is* the loaded model with its
  weights in RAM — which is precisely the state an ordinary generation starts
  from, so the host's synchronous path takes over with nothing to undo. The next
  generation still budgets VRAM for it, which is the difference between the
  normal load and the pathological one that squeezes a UNet into 900 MB of spare.
- **Nothing survives that might no longer be true.** A failure drops the pinned
  encoders and invalidates the prepared LoRA state rather than trusting either.
- **Repeated failure retires the feature.** Two consecutive failures take the
  warm-up out of service for the rest of the session, with a line in the console
  saying so. Enabling it can cost you a generation; it cannot cost you every
  generation. Toggling the setting off and on gives it another chance without a
  restart.
- **A checkpoint change supersedes it.** The warm-up records what it warmed, and
  a change of checkpoint, VAE, text encoder or storage dtype since then means the
  result is discarded and the current selection loads normally.

**It still ships off, and that is deliberate.** See the reasoning below — the
failure handling above changes what a bad outcome costs, not how likely it is.

##### Why it is still off by default

It is the only part of this extension
that touches models away from the generation thread, and that turns out to be
sharper than it looks. `torch.inference_mode()` is thread-local and the host
holds it for a whole generation, so every model the host loads yields *inference
tensors*. A thread starting with grad enabled produces the other kind, and
mixing them is not a slow path but a hard failure — the first sampling step
raises `RuntimeError: Inference tensors do not track version counter`. The
worker now enters the same context the host loads under, which should close
that, but "should" is doing real work in that sentence: the failure depends on
the host build, on other extensions wrapping the sampler, and especially on
**Patch LoRAs on-the-fly**, which makes every load rewrite weights rather than
just move them.

The asymmetry is what decides the default. Pinning and the VRAM sizing *remove*
work; the warm-up only moves the same work earlier. A machine where it
misbehaves loses far more than a machine where it is off gains, and the failure
handling above changes what a bad outcome costs without changing how likely one
is. Turn it on in **Settings → Model Chain** once you have confirmed it is safe
on yours — and if you are chasing a problem, turn off on-the-fly LoRA patching
first.

#### Sizing the VRAM budget

Two numbers matter, and they are not the same: what the pass **needs**, and how
much has to be **freed** to get there.

The requirement comes from the model's own patchers whenever it is the loaded
model — which, at both points where room is made, it is. That is its true
resident size. Only for a model that is not loaded does the budget fall back to
the file size plus a proportional overhead, because a file is a poor proxy in
both directions: quantised formats read larger than they land, mixed-precision
builds land larger than they read. Under-counting is what produces
`Unloaded partially` immediately before a UNet load — the eviction hit its
target and stopped, the target was short, and the host made up the difference
the expensive way.

What has to be freed is the requirement **minus whatever the target already
holds**, and the target is never itself offered up for eviction. Skipping that
subtraction is self-defeating: after a warm-up the target is the largest
evictable thing on the card, so asking to free the whole requirement evicts
exactly the weights the next pass is about to use, and the load happens twice.
That was a real bug — the warm-up's 8.5s of work was being discarded and redone
on every Generate click.

A checkpoint's measured resident size is written down (`model_chain_weights.json`)
so the *next* session's plan — built before anything is loaded — can reserve from
a measurement rather than from a file size. The key carries the checkpoint's
name, the total bytes of it and its modules, **and the host's own release**
(`modules_forge.forge_version`).

The byte count proves the files have not been replaced. It proves nothing about
the build that loads them, and what a checkpoint weighs on the card is a fact
about the two jointly: a Forge update that teaches the loader a quantisation
format it used to widen — or stops widening one it used to — changes the answer
without moving a byte on disk. The stale figure would then be served on the
first generation after an update, which is the run least able to absorb a wrong
reserve. Keying on the release retires every measurement when the host changes.
It costs one estimated plan per checkpoint per update.

Nothing branches on that release. It is a cache key and must not grow into a
compatibility layer; a host that will not report one keys as "a host that would
not say", which is stable and therefore still safe to cache under.

#### The reserve

Every eviction decision is a subtraction from free VRAM, and the thing being
subtracted is the reserve: what has to stay free for the pass to run without the
driver quietly spilling into system memory. Five figures answer that question,
and **the largest of them wins**:

| Floor | Where it comes from |
| --- | --- |
| Static estimate | 1 GB plus 0.75 GB per megapixel above the first |
| Observed peak | the largest activation peak measured this session, plus 15% |
| Manual reserve | your **Minimum VRAM reserve (GB)** setting, if you set one |
| Host reservation | whatever Forge itself reports set aside for inference |
| Host reclaim | what the host trimmed off a finished preload during the pass that followed |

Taking the maximum rather than a sum is the point: each is an answer to the same
question, so the strongest answer is the useful one and none of them may be
undercut by the others. In particular a manual reserve is a *floor*, not an
override — setting 2 GB does not permit a 4096×4096 pass to run on 2 GB — and
Forge's own reservation is never cancelled or reduced by this extension.

**Automatic mode learns, within bounds.** The static estimate cannot know your
sampler, your batch size, or what else is hooked into the UNet, so after each
pass the peak allocation is compared against the weights resident at the time
and the difference is folded in as bytes-per-megapixel. For a Stage 1 pass the
window opens at the first sampling step (see
[What the pass really used](#what-the-pass-really-used)), so what left the
card before sampling no longer counts; a Stage 2 pass's window opens before it,
as before. The figure only ever
moves upward: a pass that happened to be cheap is not evidence that the next one
will be, and an under-reserve is the failure with no error message attached.

The bounds matter as much as the learning, because the measurement is biased
high by construction — anything that left the card during the window is counted
as activations. So the learned rate is capped at **twice the a-priori 0.75 GB
per megapixel**, and the reserve it produces at **a quarter of the card**. Both
caps are deliberately expressed in units that do not depend on the pass that
produced the reading. An earlier version capped the rate at a multiple of the
static estimate instead, and because that estimate is mostly a flat 1 GB,
dividing it by a small pass's megapixels let a 512×512 observation authorise
15 GB per megapixel — which the session then applied to everything larger. One
log reached 7.4 GB/megapixel and reserved 10.4 GB for a 1280×960 pass: more
than the 13.9 GB model it was protecting.

**The host reclaim floor is a trim, never a departure.** It exists because the
other four are estimated in PyTorch's units while the host frees against
driver-reported VRAM, so the host can insist on more free than any of them
allowed and claw a little back after every generation — a round trip the preload
then pays for before the next one. Comparing what a finished preload left
resident with what is resident when the next pass starts measures that directly.

But weights leave the card for other reasons, and those readings mean something
else entirely. A checkpoint swap, an unload, or the round trip Forge makes
through system RAM when it merges a LoRA into weights that did not carry one all
move most of the model, and none of them is a statement about headroom. So a
reading larger than **a quarter of what the preload left resident** is refused
rather than folded in, and the console says so:

```
Model Chain: 11.9 GB of Stage 1's weights have left the card since the preload,
             which is too much of the model to be room the host needed — a swap,
             an unload or a LoRA merge moves them the same way. Not folded into
             the reserve
```

The readings this keeps are a few per cent of the model — 0.8 GB of 18.4 is a
typical one. Before the guard, one LoRA merge on a 17.6 GB checkpoint taught a
6 GB reserve, and every generation for the rest of that session wanted 23.6 GB
of a card that could give 22.6: a `reserve miss` warning each time, a language
model allowance driven to `0.0 GB`, and a preload that stopped 1.8 GB short of
warm while the card had 6.7 GB free.

**And the requirement never exceeds the card.** A target larger than physical
VRAM is not demanding, it is impossible, and it fails in the worst available
way: `free_memory` evicts everything it is allowed to, still reports a
shortfall, and the pass runs having thrown away models it could have kept. When
model plus reserve would not fit, the *reserve* is what gives — the model has to
be resident to sample at all, whereas a margin that cannot be honoured is better
spent than pretended.

That trim applies wherever the requirement is built — from measured weights or
from a file size — and to the reserve the preload hands Forge as well.
`load_models_gpu` honours a `memory_required` it cannot satisfy by loading
*less* of the model, so an untrimmed reserve there does not warn about anything;
it just leaves the warm-up permanently short and the remainder to be moved on
demand by the generation that follows.

#### Spending what is left

Stage 1 comes first and always. But a 24 GB card running a pair of quantised
models is routinely left with several GB doing nothing once Stage 1 is back, and
that capacity has an obvious use: Stage 2's components, which the *following*
generation wants and would otherwise drag back across PCIe from scratch.

So once Stage 1 is warm, anything still spare beyond the reserve is spent on
Stage 2:

```
Model Chain: kept 2 of Stage 2's 3 components warm in VRAM (3.0 GB moved,
             1.4 GB free, 1.0 GB reserved) — a Stage 2 retry starts sooner
```

**This runs on the warm-up's thread and nowhere else, so it needs something
that will start one** — either
[keeping the image model in VRAM](#keeping-the-image-model-in-vram-experimental-off-by-default)
or **Warm up before generating**. That boundary was learned the hard way and is
worth stating plainly.
Model Chain frees VRAM from anywhere — `free_memory` moves weights *out*, which
is what the host does on every eviction anyway — but it fills VRAM from exactly
one place. Loading weights *in* rewrites and re-patches them, and doing that
from a script hook rather than from inside the sampler left the model in a state
the very next sampling step rejected outright with `RuntimeError: Inference
tensors do not track version counter`. The warm-up has a deliberate answer to
that, an opt-in switch and a circuit breaker; a hook on the generation thread
has none of the three. With no warm-up asked for at all, nothing is captured and
nothing is warmed.

Four rules keep the rest from becoming the problem it is trying to solve:

- **Free VRAM is not the budget.** Free VRAM *minus the reserve* is, and there
  is a further half-gigabyte of slack on top — speculative work should only
  happen where there is room to be wrong about it. On a card that is tight for
  the pair, nothing is warmed and the console says why.
- **Components are dropped largest-first.** A UNet that does not fit must not
  mean nothing is kept: Stage 2's text encoder and VAE are small and a
  disproportionate share of a switch's cost, so they are what remains when the
  UNet is dropped.
- **Warm components are the first thing released under pressure.** They are in
  no keep-list, so the next pass that needs room takes their VRAM back through
  the ordinary eviction path without anything special happening.
- **Nothing is held when nothing can use it.** The captured components are
  references to real weights, so with no warm-up asked for they are not captured
  at all rather than keeping gigabytes alive for a warm-up that will never run.

One limitation worth stating: whether keeping a given component warm is
genuinely faster than releasing and reloading it is decided here by whether it
fits, not by measurement. Measuring it properly needs per-component movement
timings that this extension does not yet collect, so the conservative rule — only
ever use capacity that is provably spare — stands in for the measurement.

### Interruption

- **During Stage 1** — aborts before any model switch and returns what Stage 1
  produced, labelled as unrefined.
- **During Stage 2** — returns the images refined so far plus the remaining
  unrefined ones, with a warning naming the split. The batch is never silently
  short.

A failed refine pass falls back to that image's Stage 1 output rather than
dropping it.

### Infotext

Every control is written into the generation infotext under a `Model Chain …`
key and restored when the image is pasted back via PNG Info, Send to txt2img or
drag-and-drop. When the extension is disabled no keys are written at all.

Two things worth knowing about the round trip:

- **The primary infotext describes Stage 1** — Model A, the Stage 1 prompt,
  steps, CFG, sampler, size and seed — with the Stage 2 settings alongside it
  under the `Model Chain` keys. This is deliberate: pasting a refined image back
  into txt2img then reproduces the *whole pipeline*. Recording Model B as the
  main checkpoint would restore a configuration that regenerates B → B, which is
  not what produced the image.
- **The recorded Stage 2 prompt is fully resolved** — post-style-expansion — so
  reproduction does not depend on the style library's current contents. Style
  *names* are recorded separately for readability, and a name that no longer
  exists produces a notice rather than a failed paste.

Values containing commas, colons or newlines are quoted by the host's own
`infotext_utils.quote()` and unquoted on parse, which is what keeps
`<lora:name:weight>` tags intact across the round trip.

**LoRA tags are saved at the end of the prompt, one a line.** On Txt2Img
every LoRA tag in the prompt and the two Literal boxes reaches Forge *in front
of* the finished prompt (see *Literal prompts* below), and the `Prompt:` line
Forge saves is that string, so every image used to read back in PNG Info with
its LoRAs first. Since 2026-11-03 the saved text has them after the words, and
since 2026-11-23 each on a line of its own, in the order they had, on every
model and both tabs; `<lyco:…>` and `<hypernet:…>` tags move the same way:

```
Forge is given:   <lora:realfilter:0.85> <lora:detail:-0.5> portrait of a woman, blue hat
the image saves:  portrait of a woman, blue hat
                  <lora:realfilter:0.85>
                  <lora:detail:-0.5>
```

Only the saved text changes (`mc_saved_prompt` wraps Forge's
`processing.create_infotext` and rewrites the head of what it returns). The
picture is made from the prompt Forge was given, exactly as before, and a paste
of the saved text on Txt2Img gives Forge the same prompt as a paste of the old
order did, because the tags are moved in front again before Forge reads it.
Forge reads a prompt over several lines, so the tags on their own lines come
back as part of the prompt. The PNG's text, the text under the gallery,
`params.txt` (what Forge's paste button reads when the prompt box is empty), a
grid's text and a chained image's text all carry the new order; `Krea Source
Prompt` and the two Literal keys stay as you typed them. A saved line that
still holds a `[[` command, or a tag right after a `+` or `-`, is left as it
is, because pasted back those would be read in a different order. The negative
prompt is left as it was written.

**And they come back at the end when you recall an image.** PNG Info's *Send to
txt2img* / *Send to img2img*, a gallery's Send to that reads the image's own
text, and the paste button all go through Forge's paste, which hands the parsed
parameters to this extension before it fills a field (`on_infotext_pasted`).
Every recalled prompt comes back as the words, then each LoRA tag on its own
line — whatever made the image: one saved before 2026-11-03 with its tags in
front, an Img2Img image, another tool's, any model (Krea 2, MOSS-Image, SDXL,
…; until 2026-11-23 only an image whose text carried this extension's
`Krea Literal Command Count` was changed). On Txt2Img this changes nothing that
is generated: the tags are lifted to the front again before Forge reads the
prompt. On Img2Img nothing lifts them, so Forge takes them out where they now
stand: the words are the same, and what differs is only what their removal
leaves — a stray comma or space between the words, which the move tidies away,
and line breaks at the end of the prompt instead of spaces at its start.

**PNG Info shows them at the end too.** The PNG Info tab shows the text an image
holds, so an image saved before 2026-11-03 — or by Img2Img, or by another tool —
used to show its LoRAs wherever they were saved, even though *Send to* put them
at the end of the box. Since 2026-11-23 the tab shows every image's prompt as the
words, then each LoRA tag on its own line, and its *Send to* buttons read that
same text; only the prompt's lines change (the negative prompt and the
parameters line are shown exactly as saved), and the file itself is never
written. An image dropped on the prompt box puts its text there the same way,
and the move runs once more after every other extension's paste hook, so an
extension that writes the prompt back from the text it read cannot put the tags
in front again. A prompt the move would leave alone above is shown as saved, and
so is a JSON record another tool keeps where Forge keeps its text. These are
Python changes: after updating, restart Forge itself (close it and start it
again, or *Apply and restart UI* on the Extensions tab), because *Reload UI* in
Settings keeps the extension's modules as they were loaded.

### Why a switch is slow, and what to check

Read the console. Every transition is now logged, for example:

```
Model Chain: switched to klein.safetensors (VAE/TE: flux2_vae.safetensors, Qwen3-8B.gguf)
             in 1.2s (warm swap from the RAM cache, no disk read) for 1 image
```

A switch has three possible costs, in increasing order:

1. **Warm swap** — a pointer swap, effectively free. The model is in the RAM
   cache and the weights just move back to VRAM on demand.
2. **VRAM movement** — the weights themselves crossing PCIe. Unavoidable when
   both models cannot sit in VRAM together.
3. **Cold load** — reading the checkpoint from disk *and* the host tearing down
   the outgoing model first. This is the expensive one, typically 20s+.

A cold load on the *first* switch to a model in a session is expected and
unavoidable — the host's loader has to read it once. The console says which case
you are in:

```
Model Chain: first load of klein.safetensors this session; later switches to it
             should be warm swaps from the RAM cache.
```

**If every switch is a cold load**, the cache is refusing the model, and the
console names it:

```
Model Chain: not enough system RAM to cache klein.safetensors
             (14.0 GB needed, 10.6 GB available to the cache)
             — it will reload from disk on every switch.
```

Raise **Settings → Model Chain → Max system RAM for model cache (GB)**. A Flux.2
Klein checkpoint with a Qwen3 text encoder is roughly 14 GB resident, so the
budget has to clear that. The default is 60% of system RAM, and the live
free-RAM check still refuses anything that would push the machine into swap.

**Both stages get a clean VRAM budget.** When the two models cannot sit in
VRAM together, whichever one is about to run is given room first — Stage 2
before its refine loop, Stage 1 after its model is swapped back in. Without
that, the incoming model loads into whatever the other one left behind and the
host makes room the slow way, partially unloading in small chunks while it
loads. Measured on a Krea 2 → Flux.2 chain, the same ~8 GB UNet took **11.5s**
squeezed into 900 MB of spare VRAM against **0.8s** with 7 GB spare.

When both models genuinely fit, nothing is evicted and both stay hot.

**If sampling itself crawls** — tens of seconds per step where it was
sub-second — VRAM is over-committed and the driver is spilling into system
memory. On Windows that happens silently: no error, just a 50x slowdown. The
console shows it as `0.00 MB usable` on a load, or `lowvram patches: N` on a
model that should have fit. Model Chain evicts the other model from VRAM before
Stage 2 when the pass will not fit alongside it, and warns when even that is not
enough:

```
Model Chain: still only 2.1 GB VRAM free against 17.2 GB needed for a
             2048x2048 pass. Expect the driver to spill into system memory...
```

Hires. fix makes this much more likely, because Stage 2 then refines at the
upscaled size — a 2x hires pass quadruples the pixels Stage 2 has to work on,
and attention activations grow with them. A smaller Stage 2 size multiplier, a
lower hires upscale, or a more heavily quantised Stage 2 model each reduce the
pressure.

**If the switch is warm but still takes ten seconds**, that is weights crossing
PCIe, and the fix is elsewhere:

- The two models have to fit in VRAM *together* to avoid movement entirely.
  SDXL (~7.5 GB) plus Flux.2 Klein 9B with a Qwen3 encoder (~14 GB) is ~21.5 GB,
  which does not leave activation headroom on a 24 GB card — expect movement.
  A more heavily quantised Stage 2 build is what buys dual residency there.
- Launch the WebUI with `--pin-shared-memory`. Pinned host memory roughly
  doubles transfer speed; without it, ~1 GB/s is typical.
- Launch with `--cuda-stream 2` to overlap weight transfer with compute.

Neither flag is something this extension can set for you — they are host launch
options — but both target exactly the "Moving model(s) has taken N seconds"
lines.

The pre-flight status line in the panel predicts which of these you are in for
before you generate.

### Interaction with the built-in Refiner

They cannot run in the same generation. The Refiner restores Model A's UNet
weights in its own `postprocess()` hook, which runs *after* this extension's;
if a checkpoint switch had already happened, those weights would be written into
Model B. When the built-in Refiner is enabled, Model Chain skips itself for that
generation and says so rather than corrupting the loaded model.

### Whose turn it is on each card

Voice Box — a tab of its own that speaks a script with VibeVoice 7B, a
text-to-speech model of about eighteen gigabytes, or Breeze TTS 2, of about
eight (`docs/23-voice-box.md`, `docs/25-voice-box-engines.md`) — runs on
whichever card you choose and shares that card with whatever already lives
there; this is the part that decides *whose turn it is*. Below, *VibeVoice*
stands for whichever of the two engines the Voice Box renders with: each takes
its turns under its own name, one engine at a time, and the sentences name it
(*Waiting for Breeze TTS 2 on …*). Until an engine is installed nothing asks for
a turn, and the check every generation makes is one dictionary lookup.

The rules, for one card:

1. **A running job is never cut off** — one Generate press (a batch of ten is
   one job), a WanGP video, an LLM reply, a VibeVoice render.
2. **A VibeVoice request goes next**, ahead of every job on its card that has
   not started.
3. **All VibeVoice first**: several requests run back to back before anything
   that waited for them.
4. **One render per card**; the two cards may each run one.
5. **Between requests VibeVoice stays warm**, and leaves — only while idle —
   when an image generation, WanGP or the LLM needs the card, or when system RAM
   runs low under the image model it displaced.
6. **What made room comes back.**
7. **Never the pagefile.** A request that would push VRAM or system RAM over is
   refused before anything loads, with a warning that gives the numbers.

**On Forge's card.** Every txt2img and img2img generation — inpaint is img2img —
asks first, before Model Chain warms or preloads anything. Model Chain's own
script is txt2img-only, so a second always-on script, *Model Chain card turns*,
carries the question on both tabs; it draws nothing and writes nothing into
infotext. A generation that arrives while VibeVoice is next or rendering waits at
its start, and its progress line says *Waiting for VibeVoice on NVIDIA GeForce
RTX 3090 — this generation starts when it is done*. Interrupt and Skip are
honoured the moment the render is over, and not sooner: a job let go early would
still load its checkpoint — and img2img would encode its input — on top of the
render. While a render runs, the turn also holds the WebUI's own job queue, so
Extras and API calls wait as well; it takes that queue only when it is free,
because queueing for it would put VibeVoice behind everything already waiting.

**The image model makes room, and comes back.** *Bring the image model back
after a Voice Box render*:

| Choice | While VibeVoice runs | Afterwards |
| --- | --- | --- |
| **Automatic** (default) | In system RAM when it fits there with 4 GB to spare; otherwise dropped to its recipe | Whichever was used |
| **From system RAM** | The very same model object — checkpoint, VAE, text encoders and whatever LoRA state it had — moved off the card by Forge's own unload, which moves weights and frees nothing | Moved back to the card; the checkpoint is not reloaded from disk. A request that RAM cannot take is refused, and the warning names this setting |
| **From its recipe** | Dropped with Forge's own *Unload*, which keeps the loading parameters; frees its RAM too | Reloaded from its own files, LoRAs applied again by the next prompt |

Nothing is written to disk on either path. When VibeVoice does not stay warm,
the model is warmed straight back; when a generation was waiting, that
generation loads it itself and nothing is started beside it; and when VibeVoice
stays warm, the next generation evicts it and loads its model as it always does.
When the LLM evicts a warm VibeVoice for room of its own, the image model stays
parked — the room is the LLM's — and comes back at the end of the next VibeVoice
turn on that card, or with the next generation, whichever is first. Whether the
next turn has to park anything is decided by what is on the card, not by that
record, so a checkpoint loaded back by hand in between is parked like any other.

*Keep the Voice Box's engine warm between requests*: **On every card**
(default), **Not on the image model's card** (there the image model comes
straight back) or **Off**.

**Never the pagefile, in numbers.** A request is refused when it would leave less
than 4 GB of system RAM available — twice the host floor, because Windows starts
paging parked weights out well before RAM reaches zero — or when the card cannot
hold the render plus 1 GB once everything that may move has moved. RAM is checked
before anything is moved, so a request refused for it leaves the image model on
its card. A card whose free figure cannot be read is no shortfall: the request
goes ahead on VibeVoice's own estimate, the log says so, and WanGP is not asked
to move its weights for a reading that is not one. A warm stay
ends by itself when available RAM falls below 4 GB with the image model parked in
it, which gives the model its card back and frees the RAM.

**On WanGP's card.** VibeVoice asks [Mini Paint NEO](https://github.com/RJSprod/a1111-mini-paint-NEO)
for the card through a lease: Mini Paint stops handing WanGP Clipboard jobs, lets
the one running finish, has its bridge hold WanGP between tasks — WanGP's own
Generate included — and reports the card held. If the render still does not fit,
WanGP is asked for a soft flush (its weights stay in RAM), then a hard one (its
next job reloads them) — each waited for until Mini Paint says it is done — and
the request is refused if even that is short, with Mini Paint's own reason when
it declined one (a paused WanGP run refuses a hard flush). The lease is renewed
every two seconds while VibeVoice renders. A warm
VibeVoice keeps the lease, renewing it every second, and leaves as soon as a
Clipboard job or WanGP's own queue wants the card — after its memory is gone,
because WanGP sizes itself against what the card reports free. A lease nobody
renews expires in twenty seconds, so a WebUI that dies cannot leave WanGP held.
This is the one exception to [WanGP's VRAM is never taken](#wangp-on-the-other-card):
the card is taken between WanGP's jobs, by WanGP's leave. It needs Mini Paint's
bridge 1.12.0; with an older bridge, or a Mini Paint without the lease, WanGP's
card is used only while WanGP is not running, and VibeVoice does not stay warm
there while it is. A WanGP started by hand, outside Mini Paint, cannot be
coordinated; its memory still counts as not free.

**The language model.** A conversation on a card VibeVoice holds waits for the
render and says so (*Waiting for VibeVoice 7B on …*), except the one turn a
generation is itself waiting for — Krea's writer — which is never made to wait
for a turn that is waiting for that very generation. A running LLM turn on the
card finishes before VibeVoice loads; an idle llama-server there is stopped; and
an LLM that needs room evicts a warm VibeVoice before anything else. A
llama-server on the Intel Arc shares no card with any of this.

**What the console says:**

```
Model Chain: VibeVoice 7B asked for NVIDIA GeForce RTX 3090 — next on the card
Model Chain: holding an image generation — VibeVoice 7B is next on NVIDIA GeForce RTX 3090
Model Chain: parked the image model in system RAM for VibeVoice 7B's turn — 18.4 GB was
             on the card, 18.4 GB of VRAM is free again
Model Chain: VibeVoice 7B has NVIDIA GeForce RTX 3090
Model Chain: VibeVoice 7B stays warm on NVIDIA GeForce RTX 3090 until something else
             needs the card
Model Chain: unloaded VibeVoice from NVIDIA GeForce RTX 3090 (18.0 GB) — an image
             generation needs the card
```

## Krea Creative Mode

Type a short idea in the ordinary txt2img prompt box, press Generate, and get a
Krea 2 image made from a full art-direction brief the extension wrote *locally*
and one Krea prompt the local model expanded from it.

```
Creative Mode off:  positive prompt --------------------------------> Forge
Creative Mode on:   positive prompt -> Creative Director -> Krea 2 -> Forge
                                        (no model)         (one call)
```

The Creative Director is ordinary Python over a vendored vocabulary of 164
variant families. It chooses a medium, a lighting treatment, a composition, a
palette and so on with a seeded PRNG, assembles them into a brief, and hands
that to the Krea writer. **No model is asked what to vary.** There is no planner
pass, no candidate generation, no judge and no rewrite — one roll is one model
request, at every setting.

**A batch count above one rolls again for every batch.** The first batch gets
the press's roll, and each batch after it gets a fresh one from the same source,
settings and layout before its images are made — so batch count 2 at batch size
2 is two directions, two images each. A random creative seed is drawn anew for
each roll; a fixed one is offset by the batch, as Forge offsets image seeds
(seed 40 gives 40, 41, 42 …), so a fixed seed still reproduces the whole run.
Batch size alone never re-rolls: the images of one batch share one prompt. Each
image records its own batch's roll — creative seed, recipe and the rest — and
Stage 2 inherits its own batch's prompt. Prompt Neutralize is asked once per
press, not per batch (its answer is a subtraction of the same source), and an
armed replay is spent by the first batch. If the first roll fails, the later
batches are not tried again (they would fail the same way, each after a wait);
if a later re-roll fails, that batch uses the first batch's prompt and the
result says so. A style you picked stays wrapped around each batch's new prompt, and a
wildcard — in the prompt or a Literal box, expanded per image by a wildcard
extension — keeps each image's own pick: a later batch's roll changes only the
writer's words in each image's prompt, whatever else the host made of it. An
image where something else rewrote those same words keeps the first batch's
prompt, and the result says so.

**When the writer runs on another processor, the later prompts are written while
the images render.** With the Creative Writer on an Intel GPU, the CPU or a card
other than the image model's — and the Spatial Composer too, when a Smart
layout composes every roll — nothing the language model does competes with the
sampler. So the moment batch 1's prompt is written and its image starts, the
writer goes straight on to batch 2's prompt, then batch 3's, back to back, as
fast as it can; a batch takes its prompt when it reaches it, and waits only if
that prompt is not finished yet — the bar then says *Waiting for batch N's
Creative prompt…*. The writer still writes one prompt at a time, so when a prompt
takes longer than an image (about 25 s against 6 s for a Krea paragraph on an
integrated Arc), every batch after the first waits the difference: the images
are waiting for the writer, not the writer for the images. These later passes
are quiet: they leave the progress bar to the image, they ignore **Skip** (it is
about the image on screen), and they stop at **Interrupt**, or when the
generation ends early. The first roll's Krea 2 checkpoint check stands for the
whole run. With the writer
on the image card itself, each later batch rolls at its own start instead, with
the image model already loaded and the writer placed around it, as any roll
beside an image job is — a thread writing ahead there would be waiting for the
very job that waits for its prompts. Which one applies is decided per batch: a
writer moved onto the image card mid-run rolls the batches left at their start.

Nothing happens on its own. There is no idle timer, no typing watcher, no repeat
loop. A creative roll happens because you pressed a button.

The roll happens **inside the generation**, on the server, in the hook that runs
before Forge builds the batch. One press of Generate starts everything, and
nothing after the press needs the page: switch windows, lock the screen or close
the browser and Forge finishes the job and writes the files, exactly as it does
for any other generation. (This is a change. Creative Mode used to sequence the
roll and the image from JavaScript, which meant a press started a roll and a
timer in the tab started the image — and browsers throttle those timers to one
tick a second in a hidden tab and one a minute in a frozen one, so a hidden tab
made the image late and a closed one meant it never came.)

### Turning it on

The checkbox is under the txt2img prompt, and off on a fresh install:

```
[ Creative Mode ]   Creativity [0----5----10]   ▸ Creative Controls
```

That is the whole surface until you open the drawer. Forge still owns the image
entirely — the checkpoint, the sampler and scheduler, the size, Steps, the CFG,
the image seed, the extra networks, every other extension's hooks, the saving,
the PNG metadata and the gallery.

The same controls are in **LLM Studio → Krea 2**, sharing one settings file, one
Director and one panel, where they write a prompt and generate no image.

### Literal prompts: text no model may rewrite

Some of what goes in a prompt box is not language for a model to improve. A LoRA
tag, a wildcard, a `$style`, another extension's macro, an instruction about one
of your ImageStitch reference images — all of those are meant for something
*downstream* of the writer, and a prompt-writing LLM handed one will reword it,
move it or drop it, one roll in twenty, silently.

There are two ways to say so, and they do exactly the same thing.

#### The boxes

Under the native Negative Prompt, always:

```
Positive Prompt     portrait of a woman
Negative Prompt     blurry
┌───────────────────────────────────────────────────────┐
│ Positive Literal                                      │
│ <lora:realfilter:1>                                   │
└───────────────────────────────────────────────────────┘
┌───────────────────────────────────────────────────────┐
│ Negative Literal                                      │
│ blue hat                                              │
└───────────────────────────────────────────────────────┘

Stage 1 is given:   <lora:realfilter:1> portrait of a woman blue hat
```

Whatever you type in them is protected from every language model in this
extension and put back around the finished prompt — **Positive Literal** in
front of it, **Negative Literal** after it. Neither has a title above it: like
the two prompt boxes above them, each says what it is inside, in the
placeholder's quiet type, until you type. They are ordinary prompt boxes:
Tag Autocomplete, LoRA completion, copy and paste and the caret all behave as
they do in the two above them, and the Extra Networks browser inserts into
whichever of the four you used last.

They sit one above the other at every width, full width of whatever the prompt
column happens to be, and they ask nothing of that column: no minimum width, no
share of it, nothing that changes shape as you drag Forge's divider.

**Negative Literal is not Forge's Negative Prompt.** It removes nothing. It is
the far side of the same protected run of text — the suffix to the positive
prompt, where `-[[…]]` has always put things.

**Tag completion works in them whatever your Tag Autocomplete settings say.**
That extension treats any box it does not recognise as one of the four core
prompt boxes as a third-party textbox, and its **Active in third party
textboxes** switch gates them — so with that switch off these two completed
nothing. They are now handed over as the prompt boxes they are, with the switch
lifted for that one call and put straight back; every other textbox it covers
still answers to the setting. The boxes also report themselves once per page
load into `<LLM data root>/logs/model_chain.log`, beside the managed LLM's own
log, so if completion is missing the reason is a line in a file rather than
something to go looking for in the browser's developer tools.

**Always on screen, always in effect.** The row is there whether or not
Creative or Spatial is on, and what is in it goes into every generation either
way — what is in effect is what you can see. It used to appear only while one
of them was armed, which on a fresh page (both come up off) meant it was hidden
until you armed one, while its values went on working out of sight. If a theme
or a layout ever does keep the row off screen, the Prompt row of the Image
Pipeline says `2 literals active`, so that still never comes as a surprise.

#### The brackets

The original syntax, still fully supported and still the way to get positional
control the boxes do not offer. Anything you put inside **double square
brackets** is lifted out of the prompt before any language model sees it and
put back at the end, on its way into Forge's own prompt processing:

```
[[<lora:krea2_edit:1>]]
a stylish editorial portrait in an elegant restaurant
-[[__lighting_wildcard__]]
```

```
the writer sees:   a stylish editorial portrait in an elegant restaurant
Krea 2 is given:   <lora:krea2_edit:1> A richly written scene … __lighting_wildcard__
```

The image *saves* its prompt with the LoRA tags moved to the end, after the
words; see *Infotext*.

| Syntax | Where the payload goes |
| --- | --- |
| `[[…]]` | in front of the written prompt (the default) |
| `+[[…]]` | in front, said explicitly |
| `-[[…]]` | after it |

Several commands keep the order you wrote them in within each group, so
`-[[D]] +[[A]] [[B]] -[[E]] +[[C]] scene` becomes `A B C <written scene> D E`.

#### Which goes where

Brackets outrank the boxes, and they outrank them *outwards* — an explicit
command sits further from the prompt than a field on the same side:

```
explicit  +[[…]]  and  [[…]]
    ↓
Positive Literal
    ↓
the finished prompt
    ↓
Negative Literal
    ↓
explicit  -[[…]]
```

So with `+[[A]] scene description -[[D]]` in the prompt, `B` in Positive Literal
and `C` in Negative Literal, you get `A B <scene> C D`. Adding something to a
field can never move something you placed by hand.

**The payload is never interpreted.** Model Chain does not know or care whether
what you bracketed is a LoRA tag, a wildcard, a style, prose, or the syntax of an
extension released next year — it is a run of characters that gets delivered
unchanged to the place your own extensions are already listening. What the
feature guarantees is delivery and position, not what anything downstream then
does with it.

It works the same way with Creative Mode **off**, and in the negative prompt,
which is the point: the brackets mean one thing everywhere, so switching the
writer off for one image does not start sending `[[` to the text encoder.

A few details worth knowing:

* **Reference edits are native.** `[[her shirt from image 1]]` is just text
  reaching Krea; the actual image comes from Forge Neo's own **ImageStitch**
  gallery, which Creative Mode does not touch, caption, re-encode or reorder.
  Nothing here needs a vision projector.
* **Region prompts take both** — see *Spatial Layout* below. The full workspace
  gives every region its own pair of Literal + / Literal − boxes, and a literal
  written in a region stays in that region whichever way it was written.
* **Stage 1 commands never reach Stage 2.** A Model Chain second stage inherits
  a version of the prompt the payloads were never written into, so a Krea edit
  LoRA does not follow your image into a Flux or SDXL pass. Put Stage 2 syntax
  in the Stage 2 controls.
* **Malformed is left alone.** `[[` with no closing `]]` stays in the prompt
  exactly as typed and logs a warning; nothing is silently deleted.
* `[[]]` carries nothing and is ignored. There is no nesting and no escape
  syntax: the first `]]` closes the command.

Both forms are recorded in the image. The brackets are already there twice — in
the restored `Prompt:` line and in the recorded source with their brackets still
on — so only the boxes get keys of their own, `Model Chain Literal Positive` and
`Model Chain Literal Negative` — the keys keep that older wording so images and
saved settings written before the boxes were relabelled still read back.

**Pasting one of your images empties the two boxes**, for the same reason it
switches Creative Mode off: the recorded prompt already has those payloads in
it, and refilling the boxes would insert them a second time. What they held is
shown under *Continue from a pasted image*, and **Restore Creative setup** puts
them back when you ask for it.

This replaced the old **Pinned LoRAs** box. That field accepted one kind of
syntax and lived next to the prompt rather than in it; the Literal Prompt boxes
and `[[<lora:name:0.8>]]` do the same job for every kind of syntax. Images made
with the old field still show what they used, under *Continue from a pasted
image* — nothing applies it any more.

### Neutralize Prompt: taking pose and placement out first

The first row of the Image Pipeline, and the first stage that runs. Switched
on, a short language-model pass reads the prompt you typed and takes two kinds
of thing *out* of it — how a body is arranged (*arms crossed*, *kneeling*, *one
hand on her hip*) and where in the picture something sits (*centred in frame*,
*in the lower left*, *in front of the car*) — and puts nothing in. Everything
else survives, word for word: who and how many, build and clothing, what they
are doing, where they are looking, expression, props, the setting, the light,
the style, the lens. What the Creative Director reads, the writer expands and
the Composer reconciles is then the neutralized text, so a composition
Creative Mode chooses or a layout you drew is no longer arguing with a
placement you typed into the sentence.

```
Neutralize on:   typed prompt -> Neutralizer -> [Creative] -> [Spatial] -> Forge
                                 (deletes only)
```

**It may delete and it may do nothing else.** The instruction says so, and the
reply is *checked* rather than trusted: every word it kept has to be a word
the source had, in the order the source had it, punctuation and capitals
aside. A reply that adds a synonym, moves a clause, writes a "natural pose"
where the old one was, or comes back empty is refused whole — not repaired,
because a repair would be a second editor nobody can see — and the generation
carries on from the prompt as typed. A reply that changes nothing is a
successful run: the stage ran and its answer was accepted, and "ran" has never
meant "changed something". The pass decodes greedily, so the same prompt
neutralizes the same way twice on the same machine and model.

The guard is one-sided on purpose. It proves nothing was added or moved; it
cannot prove too much was taken. Over-deletion is the instruction's job, and
when the instruction is unsure, keeping wins — a word wrongly deleted is worse
than a pose left in.

**What it never sees.** A `[[literal]]`, the two Literal boxes, a bare
`<lora:…>` tag, a region's words, the negative prompt, a reference image.
Those come out before the pass and go back exactly once, where they were, the
same way they do for the writer. Neutralize Prompt works on the transformable
text and nothing else.

**The combinations.** One switch, and it composes with the two rows under it:

| With | What happens |
| --- | --- |
| nothing else | one request; the neutralized text is the prompt Krea is given |
| Creative | the writer expands the neutralized text instead of the typed one |
| Spatial, Direct | the neutralized text is the scene the boxes are merged with |
| Spatial, Smart | the Composer is shown the neutralized text as the source it reconciles against — handing it the original would reintroduce, as a comparison, exactly what was taken out |
| all three | three requests, in that order, on one server if the roles share one |

**It is a switch and nothing else.** No drawer, no caret, no slider. Bypassed it
reads *Bypassed — prompt as-is*; armed it reads *Pose + placement neutralized*,
which describes the next generation rather than the last. It ships off, and
like the other three stages it is never remembered across a page load — an
LLM stage that quietly re-armed itself a week later would be a surprise on
every count.

**When it cannot run, the picture still comes.** No runtime, no model, a server
that will not start, a reply the guard refuses, a timeout: none of those is
fatal. The stages after it work from the prompt as typed, the row is left
unlit, and the image's own comments say what did not run and why, in the same
words as the console. The one thing that is *not* a failure is your own
Interrupt — pressed while the Neutralizer is working it stops the generation,
and nothing after the pass runs.

**Never at the image model's expense.** The Neutralizer is placed in VRAM the
image plan is not using and shrinks down the same ladder as any other role —
context first, then experts, then blocks, then all of it in system RAM. What it
never does is evict the checkpoint: even with **LLM priority** set for its
role, its requests decline that permission, and a pass that cannot be placed
without disturbing the image model fails and the source answers. When it is the
last language-model phase of the press, the card is handed back to the image
generation straight after it; when Creative or a Smart layout follow, the
server stays up between them, because stopping a shared server between two
phases that both want it costs a second model load and a cold prompt cache in
the middle of one generation.

**What the bar says.** *Waiting for the prompt neutralizer*, *Reading the source
prompt*, *Neutralizing pose and placement* — words that name this pass and no
other, so the Neutralize row lights for them and the Creative row does not.
The work is small: the instruction is the same every time and a warm server
has it cached, the prompt is a prompt box's worth of tokens, and the reply is
a subset of it.

**What the image records.** `Krea Neutralize Prompt: True` and
`Krea Neutralize Source` — the prompt exactly as you typed it, brackets and
all. They are written only when the pass ran and its answer was used. The
image's own `Prompt:` line is still the finished prompt, so an ordinary paste
reproduces the picture with no model request, and **switches Neutralize Prompt
off** for the same reason it switches Creative Mode off: the recorded prompt
has already been through it. **Restore Creative setup** puts the typed source
back in the prompt box and turns the stage back on, from what it recorded.

**The Pose Neutralizer is a role.** In LLM Studio → Setup it appears beside the
Creative Writer and the Spatial Composer, and it follows the installation's
runtime, model and placement until you configure it separately — exactly as
those two do. Roles configured identically share one llama-server, whatever
the combination: all three on one, any two on one with the third apart, or a
server each. A fresh install needs nothing new: the Neutralizer inherits
whatever the other roles already have, and the row is simply off.

### The Negative Prompt at CFG 1

Forge already stops the native Negative Prompt doing anything at CFG 1, which is
where distilled models run. The row now collapses and gives its space back while
that is true, and comes straight back when CFG rises above 1.

Presentation only. The text is never read, rewritten or cleared — drop to 1,
come back up, and your negative prompt is exactly as you left it.

### The drawer shows what you decided

Open **Creative** on a fresh install and there is nothing in it:

```
Profile: Factory     [Save] [Save As] [Delete] [Set as default] [Reset to default]
Active direction: None. Creative Mode is not influencing any axis.
[ + Add direction ▾ ]
```

Add one and it becomes a row with an empty picker. Add two and it becomes two:

```
Medium     [ Fashion editorial ×                      ▾ ]  [Remove]
           Medium · Fashion editorial

Lighting   [ 4 selected                                ▾ ]  [Remove]
           Lighting · 4 treatments, chosen by the Creative seed

[ + Add direction ▾ ]
```

An axis you have not touched is **Natural**, and Natural is the absence of a
decision — so it has no row, no dropdown and no space. **Remove** returns an
axis to Natural and takes its row away.

That is the whole design rule: *show the decisions the user has made, not every
decision the software knows how to make.* The panel this replaced drew ten axes
as twenty permanent controls, nine of them saying Vary because the shipped
defaults said Vary — nine art-direction decisions nobody had made, invisible
until you opened the drawer and read the table.

**The Creative seed, anti-repetition and Clear recent memory** are in a
**Settings** accordion below. They are configuration, not everyday art
direction, and they used to sit in the middle of the axis rows.

### One picker, one question

Each active direction has a single **Treatment** field: a filterable
multiselect that asks *which treatments am I willing to use?* How many you pick
is the whole of the answer.

| Selected | What happens |
| --- | --- |
| **none** | the direction has a row and no effect — the axis is left out of the brief entirely, exactly as an axis you never added would be |
| **one** | that treatment is used every roll |
| **two or more** | the Creative seed chooses one of them each roll |

There is no separate mode control and no separate randomise switch, because
they were three controls asking three versions of one question. A row you have
started and not finished keeps its place on screen and says so — *no treatments
chosen — not directed* — so "started" and "doing nothing" never look alike.

Underneath, nothing changed. One selection is still a pinned treatment; several
are still a varying axis with everything unselected excluded. Treatments you did
not choose come out of the pool before anything is weighted, so they are never
chosen — not at Creativity 10, not when the alternatives run short, not ever.
Stable treatment ids, creativity eligibility, compatibility, anti-repetition,
your own words taking precedence, and the written-expression tiers all read the
same three values they always read.

### Profiles

A profile is every Creative setting — the Creativity position, the seed,
anti-repetition, each axis's treatments, and which axes have a row at all —
under a name. That last one matters: a direction you added and have not chosen
treatments for is work you did, and a profile that carried the settings but not
the rows would load as a panel that had quietly forgotten it.

Like Stage 2 presets, the panel names the profile the settings came from and
says **Modified · not saved** the moment they diverge from it. The edited
settings are the ones the next Generate uses; saving updates the stored copy.

| Button | What it does |
| --- | --- |
| **Save** | overwrites the selected profile with what is on screen |
| **Save As** | asks for a name and creates a new one |
| **Delete** | removes a saved profile; the settings on screen are left alone |
| **Set as default** | nominates the profile *Reset to default* restores, and the one the panel opens on before you have loaded any other |
| **Reset to default** | reapplies that profile |

Two profiles are built in and cannot be deleted or overwritten. **Factory** is
the neutral configuration: every axis Natural, nothing pinned, nothing excluded.
**Everything varies** is its opposite — all ten axes on Vary — and it is there
because the creativity package shipped nine of its ten axes that way, so anybody
who used Creative Mode before the panel was rebuilt had been running something
close to it without choosing it. One click puts that back. If the
default you chose has been deleted or the store is damaged, the panel opens on
Factory and says so rather than refusing to build.

Opening the panel *shows* a profile; it never applies one. The dropdown names
the profile your current settings were last loaded from, and the settings
themselves are whatever you left them as — a panel that reapplied its default
every time you opened a tab would silently discard the last tab's adjustments.
**Reset to default** is how you ask for that on purpose.

Profiles do **not** carry whether Creative Mode is on. A profile describes how
the feature behaves; switching it on is a decision you make when you press
Generate.

They live in `krea_creative_profiles.json` in the WebUI's data directory —
beside Model Chain's presets, and for the same reason: updating or reinstalling
the extension must not throw them away. Writes go through a temporary file and
an atomic replace.

### Creativity

One integer, 0 to 10, and it is a *semantic* control rather than a temperature
slider. **It scales directions; it does not create them.** With every axis
Natural there is nothing for it to scale, and the panel says so rather than
promising "extreme direction on every eligible axis" over an empty brief:

```
Creativity 10 has nothing to scale: every axis is Natural, so the prompt is
expanded with no art direction at all. Add a direction to give the slider
something to act on.
```

Given at least one direction, it decides four separate things at once:

- **whether an axis activates at all** — none at 0–1, one at 2, all of them at 10;
- **which variants are eligible** — some treatments only unlock higher up;
- **how strongly the chosen one is expressed** — four written tiers per variant;
- **how hard recent choices are pushed away**.

| Creativity | Axes active | Tier | What a Medium line looks like |
| --- | --- | --- | --- |
| 0 | none | — | *(nothing)* |
| **1** | none | — | *(nothing — legacy behaviour)* |
| 2–3 | 1–2 | light | "a restrained ink-and-wash drawing" |
| 4–6 | 2–5 | moderate | "a clearly authored impasto oil painting, with thick blotches of pigment…" |
| 7–8 | 5–8 | strong | "a pronounced impasto oil painting, strongly emphasizing…" |
| 9–10 | 8–all | extreme | "a fully committed impasto oil painting interpretation… push this treatment far enough to define the visual language" |

Sampling climbs gently alongside — 0.60/0.90 at 1 up to 0.96/0.98 at 10 — because
the *brief* is what makes 10 different from 2. A temperature high enough to
create that difference on its own produces prompts with broken grammar in them.

**Creativity 1 is a compatibility guarantee.** At 1 the writer gets temperature
0.6, top_p 0.9, no extra sampler fields, and a user turn with nothing added to
it: byte-identical to the request made before any of this existed. 0 is the
deterministic end — temperature 0, top_p 1 — and describes intent, not a promise
of identical bytes across llama.cpp builds, model revisions or kernels.

At 10, a bare `car` reaches impasto oil painting, children's-book illustration,
anime keyframes, direct-flash editorial photography, risograph, gouache,
collage, stylized 3D and a dozen more across successive seeds — with different
lighting, framing, palette, texture, mood and detail direction each time.

### The ten axes

Underneath the treatment picker each axis is in one of three states, and which
one it is in is decided entirely by how many treatments you selected:

| State | Reached by | What it does |
| --- | --- | --- |
| **Natural** | no row, or a row with nothing selected | leaves the axis out of the brief entirely — the model decides as it would without Creative Mode. Not a hedged line: *no* line. |
| **Vary** | two or more selected | lets the Director choose between them, scaled by Creativity. |
| **Fixed** | one selected | repeats it every roll. |

You never set these directly, and there is no control that names them. They are
here because they are what the Director reads, what a profile stores and what an
image's metadata records — so this is the table to read when you are looking at
a PNG's infotext rather than at the panel.

Medium, Style, Lighting, Composition, Viewpoint, Lens / Zoom, Palette, Texture,
Mood and Detail emphasis. **Every one of them is Natural on a fresh install**, so
a new configuration contains no art direction you did not ask for. (The library
package ships nine of them on Vary; `defaults.json` is the one file in the
vendored package this extension edits, and
`prompt_master/krea/CREATIVITY_LIBRARY_SOURCE.txt` records that and why.)

**Your own words always win.** Type *oil painting of a car* and Medium stays oil
painting however Medium is configured — the Director detects the constraint from
the library's aliases and skips the axis, and every brief also carries the rule
in words for the phrases no alias list will ever catch. Precedence is: your
prompt, then Fixed, then Vary (minus its exclusions), then Natural.

### Seeds

The **Creative seed** reproduces the art direction. `-1` rolls a new one each
press; a fixed value gives you the same recipe every time. From it the Director
derives the writer's own seed, so one number reproduces the whole chain — the
recipe *and* the way the model was asked about it. Forge's image seed stays
completely independent, which means you can hold the art direction still and
vary the picture, or the other way round.

Every generated image records `Krea Creative Seed`, `Krea Creativity`,
`Krea Creative Recipe` (compact `axis=variant_id` ids), `Krea LLM Seed`,
`Krea Source Prompt`, `Krea Creative Axes`, `Krea Creative Excluded`,
`Krea Anti Repetition`, `Krea Writer Model` and the library version. The
expanded prompt is not recorded separately — it is already the image's own
`Prompt:` line.

### Spatial Layout: saying where things go

Creative Mode decides how a picture looks. **Spatial Layout** is where you say
what goes where — you draw boxes on a canvas the shape of your image, type a
prompt into each one, and those boxes reach Krea 2 as part of a structured
prompt. It is off until you turn it on, and it changes nothing at all while it
is off. It is Krea 2's: with any other recognised checkpoint selected — SDXL,
Flux, MOSS-Image, FIBO 2.0 — the layout is not applied, the result says so, and
your regions are left exactly as you drew them.

```
Spatial                                               [ON]
  Smart · 2 regions · Studio thirds
  ▾ Spatial

    Spatial Layout
    Layout: [ Studio thirds        ▾ ]  ⟳
    Loaded: Studio thirds · Modified · not saved
    Layout name: [                 ]  [Save]  [Delete]

    Composition: (o) Smart Spatial Compose
                 ( ) Direct BBOX Merge

    ┌──────────────────────┐
    │  ┌────────┐          │      ← drag a box to move it
    │  │ Face   │          │
    │  └────────┘   ┌────┐ │
    │               │Sign│ │
    └───────────────┴────┴─┘
    Drag a box to move it. Full Screen for everything else.

    [x] Auto Save   [Undo]  [Save working layout]  [Full Screen]
```

**Your words in a box are yours.** A region prompt never goes near the Creative
writer. Nothing rewrites it, shortens it or "improves" it: it arrives in the
final prompt verbatim, with a framing hint, a camera-angle hint and a plain
position hint appended after it. The same is true of the box itself, the
Object/Text choice, the visible text of a text region and the stacking order —
no model is ever the source of truth for any of them.

```
you typed:   elderly Japanese woman, silver hair, gentle expression
Krea gets:   elderly Japanese woman, silver hair, gentle expression,
             shown in a close-up view, in a three-quarter view from the left,
             positioned in the upper-left area, occupying a medium-sized area
```

**A region prompt takes literal commands too**, and they stay in that region.
Write `[[her shirt from image 1]]` in a box and that instruction reaches *that
element* of the structured prompt, beside its coordinates — it is never flattened
into the global scene, never moved into another box, and never shown to the
Spatial Composer. A box whose entire content is a literal command is a valid
region: it is not empty, it is a region whose content was deliberately kept away
from the language models.

```
you typed:   +[[her shirt from image 1]]
             red satin blouse
             -[[__fabric_detail__]]
Krea gets:   her shirt from image 1, red satin blouse, shown as a medium shot,
             positioned in the left-center area, occupying a medium-sized area,
             __fabric_detail__
```

A LoRA tag written inside a box is *not* regional, and cannot be: the bracket
scope decides where text survives the LLM passes, and Forge's extra-network
system then applies the tag with its own, global, scope. Spatial Layout is not
regional diffusion.

#### The compact canvas

The small canvas in the pipeline does exactly one thing: **move a box**. Drag
whichever region is under your pointer — mouse, pen or finger — and it moves.
Whatever is on top is what moves, so a box behind another one is never grabbed
by mistake, and a drag never changes a region's size, contents, kind or stacking
order.

It deliberately cannot create, delete, rename, resize or restyle a region.
Those are all in the full workspace, one button away. A compact canvas that could
also delete a region would be a second editor competing with the first over the
same document; this is a shortcut into that document, not another copy of it.

**Auto Save** decides what a move commits:

| | |
| --- | --- |
| **on** (default) | letting go commits the working layout — the boxes that will be composed on the next Generate |
| **off** | the boxes move on screen, the panel says **Unsaved working layout**, and **Save working layout** commits them |

**Undo** reverses the last move, and with Auto Save on it commits the result
too — otherwise Undo would leave the screen and the generation disagreeing,
which is the one thing Auto Save exists to prevent.

The canvas is drawn again only when the saved layout, or the box it is drawn
in, has changed. Drawn on every update of the page, as it first was, it kept
the page updating forever whenever a layout held a region — Forge answers any
change to the page's contents with another round of every extension's
after-update callbacks — which the Forge Assistant's *page that never settles*
line now reports.

#### Named layouts, and the two kinds of save

A **Layout** dropdown saves the current composition under a name and loads it
back, so trying a different arrangement no longer costs you the one you had.
Layouts live in `model_chain_spatial_layouts.json` in your WebUI data directory,
beside the Stage 2 presets, and are written the same way — a temporary file and
an atomic replace.

The distinction to hold on to is that **Auto Save and Save are not the same
save**:

* **Auto Save** commits the *working layout*: what the next Generate composes.
* **Save** updates a *named layout*: a copy you asked for by name.

So `Loaded: Studio thirds · Modified · not saved` is an ordinary state to sit in
for as long as you like. The boxes you just nudged are the boxes that will be
composed; *Studio thirds* still holds what it held. Dragging a box never
silently rewrites a layout you named.

#### The full workspace

**Full Screen** hands the whole txt2img work area to a composition workspace:
the canvas on the left at the full height of the tab, and one rail of optional
tools on the right. The rest of the tab is hidden while it is open and comes
back when you close it — your browser keeps its own chrome, its own Back button
and its own address bar throughout, and nothing is torn out of the page to
achieve it.

```
[ Spatial ]  [Direct BBOX|Smart Spatial]  [Quick Add ▾] [Draw] [Clear All] [Panels ▾]
                                             [Undo] [Redo] [Save] [Close]
┌──────────────────────────────────┬─────────────────────────┐
│ 2:3            Fit − 100% + Grid │ ▾ Prompts               │
│ ┌──────────────────────────────┐ │ ▾ Person                │
│ │        ┌────────┐            │ │ ▾ Layers            3   │
│ │        │   1    │            │ │ ▾ Inspector         2   │
│ │        └────────┘            │ │ ▾ Gallery         2/5   │
│ │   ╭──╮        ┌────┐         │ │ ▾ Session               │
│ │   │2 │        │ 3  │         │ │                         │
│ │   ╰──╯        └────┘         │ │                         │
│ └──────────────────────────────┘ │                         │
└──────────────────────────────────┴─────────────────────────┘
```

The frame is the shape of the image you are about to make, and follows the
generation size while you work. The rail scrolls on its own; every widget in it
collapses from its own header, can be switched off entirely from **Panels**, and
can be dragged by the grip in its header to sit wherever you want it in the
rail. Nothing you open in it ever costs the canvas a pixel.

| | |
| --- | --- |
| **Quick Add ▾** | Box, Head, Chest, Waist and a size slider. Tap one to drop it in the middle, or drag it onto the canvas to drop it where you let go |
| **Draw** then drag | a region at exactly the bounds you dragged, selected, with the cursor already in its prompt box. One region, then Draw switches itself off |
| **Clear All** | removes every region in one action — and one **Undo** brings them all back, which is why it does not stop to ask |
| drag a box / drag a corner | move it / resize it, with eight handles and hit targets that grow on a touch screen |
| **double-click a box** | opens the Inspector and puts the cursor in that region's prompt |
| **Panels ▾** | which widgets are in the rail, plus Collapse All and Expand Visible |
| **Save** / **Close** | Save commits and *stays open*; Close asks before discarding anything unsaved, and never saves silently. Close puts the tab back exactly where you left it |
| **Escape** | closes a menu, then abandons a gesture, then offers to close the workspace |
| arrows / **Delete** / **Ctrl+Z** | nudge, delete, undo — with the canvas focused |

#### The rail

| Widget | What is in it |
| --- | --- |
| **Prompts** | your **Prompt**, **Literal +** and **Literal −** — the same boxes as the ones on the tab, not copies of them. Type in either place and the other follows |
| **Person** | a segmented figure whose head, chest, waist, arms, hands, legs and feet can each be dragged onto the canvas on their own. Each part arrives with its own words already in its prompt |
| **Layers** | every region in prompt order. Drag a row to reorder it (or Alt+↑/↓ with a row focused), tap one to select it, and Duplicate, Back, Front and Delete for the rest |
| **Inspector** | the selected region: name, shape, type, prompt, Literal + / −, framing, camera angle, rotation and the position-hint switch. No coordinates — boxes are placed with a finger, a mouse or a pen |
| **Gallery** | the tab's own results, with Previous, Next and **Generate**. Generate presses the ordinary txt2img button, so you can generate, look, change a box and generate again without ever leaving |
| **Session** | frame, ratio, region count, which pipeline is armed, and whether the working layout is saved — plus **Width** and **Height** if you want to change the shape from here |

#### Silhouettes are a drawing, not a mask

A region placed from **Person** or from Quick Add's Head/Chest/Waist looks like
what it is — in the right proportions whatever shape your frame is — and can be
rotated from the Inspector so a raised arm looks raised.
None of that reaches the model. Every region — silhouette or not, rotated or
not — is still one axis-aligned rectangle in normalized coordinates, and that
rectangle is what Krea 2 is given. Rotating a shape does not rotate its box, and
no outline, path or shape name ever appears in the prompt.

The shape and the angle are saved with the layout as `ui_shape` and
`ui_rotation`, and only when they say something: a layout of plain rectangles
serializes to exactly the bytes it always did, a layout drawn before this
existed loads as rectangles at 0°, and a shape from a future build that this one
cannot draw is drawn as a rectangle rather than refused.

Boxes are stored as fractions of the frame (0–1000), not pixels, so **changing
the resolution does not move anything**. Change the *aspect ratio* and the boxes
stay exactly where they are, the frame is redrawn around them, and the Session
widget says the frame changed — your layout is never silently reprojected and
never silently deleted.

#### Smart or Direct

| Mode | What happens | Cost |
| --- | --- | --- |
| **Smart Spatial Compose** | a second, short language-model pass rewrites the *scene* so it stops arguing with your boxes — it removes "centred in the frame" when your subject is upper-left, and stops repeating a subject the layout already places | one extra request per generation |
| **Direct BBOX Merge** | the scene Creative Mode wrote is used exactly as it stands | nothing extra |

The second pass **cannot** change a box, a region prompt, a visible text, a
type, a framing or an angle. It is asked for two strings — the scene and the
background — and two strings are the only thing read out of its reply, so a
model that tries to send back its own coordinates is simply ignored. If it
fails, times out, is interrupted or returns something that is not the expected
shape, the generation falls back to Direct merge and finishes; a copy-editor
being unavailable is not a reason to refuse you a picture.

Direct is also the control half of an A/B: same source, same image seed, same
Creative recipe, same boxes, one radio button apart.

**On a processor-only placement Smart mode is not cheap.** The second pass reads
its own instruction rather than Krea's — Krea's says "expand this" and "no JSON",
which is the opposite of what this pass does — so it does not come out of
llama.cpp's prompt cache, and neither does the following roll's copy of Krea's
instruction. Reckon on roughly thirty seconds a generation with the weights in
system RAM, and well under a second with them on the card. Direct mode costs
nothing at all, which is the lever if you want it back.

#### What a spatial image records

The image's own `Prompt:` line is the finished structured prompt — aspect ratio,
scene, background and every element — because that is exactly what Krea was
given. So pasting the PNG back reproduces the picture with **no model request of
any kind**, and the paste switches Creative Mode, Spatial Layout and Neutralize
Prompt off so nothing rebuilds a prompt that is already built.

Separately, `Krea Spatial Layout` records the canvas itself — every box, every
word, every framing and angle, the stacking order and the compose mode. **Restore
Creative setup** (under *Continue from a pasted image*) puts all of it back: the
short source phrase in the prompt box, the axes on the panel, and the canvas in
the editor, ready to carry on from.

In Smart mode the scene before and after the composer pass are recorded too, so
a Smart and a Direct image can be compared after the fact. There is a checkbox
in **Creative Controls** if you would rather have the bytes back.

#### What this is not

Spatial Layout is **strong composition guidance, not a mask.** There is no
regional diffusion, no latent masking, no per-box LoRA or ControlNet, and no
guarantee that a subject stays inside its rectangle. What it does is say the
same thing to the model in six independent ways at once — a separate element
entry, numeric coordinates, your own words, a framing hint, an angle hint and a
plain-English position — and stop the global scene from contradicting any of
them.

### Pasting a Creative image back

There are two different things somebody means by "get this image back", and
Creative Mode answers them separately.

**Reproduce the picture.** Paste the image — PNG Info, the arrow under the
gallery, a dropped file — and press Generate. Creative Mode assigned the expanded
prompt to `p.prompt` before Forge wrote the infotext, so the recorded `Prompt:`
line *is* the paragraph the image model was given: restoring it reproduces the
image. So a paste also switches **Creative Mode off**, and says so:

> Creative image restored using its final expanded prompt. Creative Mode was
> disabled to prevent re-expansion.

That is the fix for the failure this behaviour used to have. With Creative Mode
left on, the pasted expansion was treated as a fresh short idea and expanded a
second time, and what came out was a picture of the prompt of the picture. A
regression test presses Generate on a pasted infotext and asserts the prompt
handed to the image model is byte-for-byte the recorded one, with zero writer
calls.

**Continue from the idea.** That is a separate, explicit action, under
**Creative Controls → Continue from a pasted image**. It shows what the pasted
image recorded, and **Restore Creative setup** puts the short source phrase back
in the prompt box, the axis configuration back on the panel, and Creative Mode
back on — and Neutralize Prompt back on, from the source it recorded, if the
image used it — the paste turned them off so the picture would reproduce, and
continuing from the source is the opposite request. With *Replay the
recorded recipe exactly* ticked, it also arms the recorded recipe for **one**
generation, which is the only way to get the recorded art direction back
verbatim — re-rolling at the recorded seed re-derives the same draw, and the draw
is weighted by a recent history that is not the history the original roll saw.
It warns, before anything is restored, if the image was made with a different
creativity library version or a different writer model.

Nothing is ever re-rolled and called a reproduction, and nothing writes to your
prompt box unless you press that button.

### What it costs, and what the bar shows

A creative roll is real work and it all happens at the start of the image job,
before a single sampling step. Two spans dominate, and both scale with
Creativity:

| | What it is | Why it costs what it does |
| --- | --- | --- |
| **Reading the prompt** | prompt evaluation | The brief is different every roll, so llama.cpp can reuse its cached prefix only as far as Krea's instruction. Everything after that is evaluated fresh, every time. |
| **Writing the Krea prompt** | token generation | A richer brief produces a longer expansion. |

**Only the brief is read.** llama.cpp keeps a prompt cache, and Krea's
instruction is the same ~650 tokens on every roll, so a server that has already
answered one has it. From a user's own `llama-server.log`, mid-run:

```
1,028 prompt tokens   →   646 out of the cache, 382 evaluated at 27 ms each = 10.5s
```

All ten and a half seconds of that is the brief — which is different every roll
*by construction*, because that is what Vary means. So the reading step is not
overhead that can be optimised away; it is the art direction, priced per press.
The **Creative Controls** drawer says what your configuration costs, in this
machine's own measured seconds, next to the directions that set it.

**And reading is only half of it.** Once the brief is read the model still has
to write the expansion, and that half does not depend on the brief at all — a
one-word prompt with no directions at all still produces a full Krea prompt,
because expanding prompts is what the writer is for. From the same machine's log:

```
write  21.4s for ~110 tokens   (5.2 tokens/sec, ~440 characters)
```

Twenty-one seconds of that press is the model writing, at five tokens a second,
because the weights are in system RAM. The Creative Controls drawer names both
halves so the arithmetic is visible before the bar starts.

Three levers, largest first:

| Lever | Effect |
| --- | --- |
| **Where the language model runs** (LLM Studio → Setup → Device) | The biggest by a wide margin. The same machine that reads at ~36 tokens/sec with the weights in system RAM reads at **~900 tokens/sec** with them on the card — 10.5s becomes under half a second. Mixed and CPU placement both do prefill on the processor. |
| **How many directions** | Linear. One direction at Creativity 10 is ~170 tokens; ten are ~800. A fresh install directs nothing, so this cost is entirely opt-in. |
| **The Creativity position** | The expressions themselves get shorter down the scale: the same axis is ~78 tokens at 5 and ~173 at 10. |

None of the three shortens the *writing* half. Two things do, and neither is on
the Creative panel:

**Which backbone.** In system RAM, generation is bandwidth-bound, so the speed
follows the *active* parameters per token — not the file size. Measured on one
machine, same placement, same prompt:

```
Gemma 4 12B QAT   (dense, ~7.4 GB)    4.9 tokens/sec   ← "Recommended"
Gemma 4 26B-A4B   (MoE,  ~16.8 GB)   12.8 tokens/sec   ← more than twice as fast
```

The 16.8 GB file is 2.6× faster than the 7.4 GB one, because a
mixture-of-experts activates about 4B of its weights per token while a dense 12B
activates all twelve. **LLM Studio → Setup now shows what each backbone measured
on your machine**, beside its size, so this is a fact on the screen rather than
one to be discovered from a log.

The measurement is kept **per placement as well as per backbone**, because the
placement moves it further than the model does: the same 26B writes at forty
tokens a second resident on a card and at five from system RAM, and the rungs
in between are real speeds rather than an interpolation of those two. So the
line names where the number came from — *measured here: 31.4 tokens/s (8 expert
layers in RAM)* — and a rate learned at one placement is never quoted for
another.

**Where it runs.** The same 12B writes at 40–60 tokens/sec resident on a card.
But it has to fit *beside* the image checkpoint: a Krea 2 stack wanting ~17.6 GB
of a 24 GB card leaves about 6 GB, which is a 4B writer, not a 12B. Giving the
writer VRAM the image model needs makes the image slower, not the prompt faster.

### The three placements

| Placement | What it does |
| --- | --- |
| **GPU** | the whole model on the card, shrinking context and then offload if it will not fit — never asking the image side for room |
| **Mixed** | as much as fits in VRAM that is **already spare**, never taking room the image model needs, down to nothing when nothing is free |
| **CPU** | no card involved at all |

Mixed used to mean `--n-gpu-layers 0` — every matrix multiply on the processor
while the card sat idle, which is the one thing its own description promised it
would not do. It now fills whatever is genuinely free after the image model's
needs are set aside, and it never asks the image side to move: somebody who
picked the middle option did not ask for their checkpoint to be evicted so a
prompt could be written faster.

**For a mixture-of-experts model, "offload less" moves the experts, not the
blocks.** Experts are the great majority of the weights and are consulted a
couple at a time; attention is small and every token touches it. So when the
whole model will not fit, the experts go to system RAM and every block's
attention stays on the card — which for a 26B-A4B is 16.8 GB of weights reduced
to about 3.7 GB resident, with all forty blocks still on the GPU.

**And it moves as few of them as the shortfall needs.** `--cpu-moe` is
all-or-nothing, and a model two gigabytes too large for a card used to answer
that by reading *thirty-four* blocks of experts across the bus for the rest of
the session. The ladder now computes how many blocks have to give theirs up —
six, in that example — and asks for `--n-cpu-moe 6`, keeping the other
thirty-four blocks' experts resident. If the real load runs out of memory
anyway, it retries with two more, and only when every block has to give them up
does it fall back to `--cpu-moe`. Whole blocks leave the card after that and
not before.

**Flash attention** is added when the build advertises it and something is
actually offloaded. It and both expert flags are gated on asking the runtime
binary what it supports (`llama-server --help`, cached per build), because a
flag an older build has never heard of is not a slower server — it is a server
that exits at startup. A build with only `--cpu-moe` gets the behaviour it has
always had; one with neither drops blocks as it always did.

There is no sage-attention equivalent: that is a quantised attention kernel for
diffusion models in PyTorch, and llama.cpp has no counterpart. The remaining
knobs — thread counts, batch sizes — are hardware guesses this extension has no
way to verify, so it does not make them.

If a Krea 2 checkpoint and your writer will not both fit on the card, the
catalogue has smaller backbones — **Qwen 3.5 4B** is ~4.5 GB and will sit beside
a Krea 2 checkpoint on a 24 GB card, which is a far better trade for this
feature than a larger model reading from system RAM.

**VRAM.** Creative Mode loads the language model immediately *before* the image
model, which on a fresh restart means it meets an empty card. It is told how
much to leave clear for the checkpoint that follows, so both fit — but that
reserve is only as good as the checkpoint you have selected when you press
Generate. The reserve is room on the image model's card, so a writer placed
anywhere else — another card, the processor, an Intel GPU — is not charged it. Switching to a much larger checkpoint while a language model is
already resident is the case that still costs a restart of `llama-server`, and
the console says so when it happens.

**If the writer cannot run at all** — no model configured, a llama-server that
will not start, a checkpoint that is not Krea 2 — Creative Mode generates the
prompt exactly as you typed it and says why under the image. That is deliberate:
a language model that will not answer is not a reason to refuse a generation you
asked for. The console and **LLM Studio → Setup** have the detail.

All of it is reported on Forge's own progress bar — the generation's own bar,
since the roll is the first part of that generation — with the phase name, a
moving bar and an ETA. Interrupt during the roll stops the generation. The
prediction is time-proportional and self-calibrating: the first roll on a fresh
install uses a built-in guess, and every roll after that uses what your machine
actually measured.

### Anti-repetition

At Creativity 7 and above the Director remembers the last eight rolls' variant
ids and pushes them away; at 10 it avoids them outright whenever a compatible
alternative exists. It also steers the one writer call away from the usual
visual clichés — *35mm cinematic still*, *ultra detailed*, *masterpiece* — before
it writes, rather than stripping words afterwards. Anything you asked for
yourself is never suppressed: type "ultra detailed" and it stays.

**Clear recent memory**, under Settings in the drawer, resets it. Ids are
stored, never prompts. A replayed recipe is not written into it: its ids were
recorded when they were first drawn, and writing them again would push your own
reproduction away from what you asked to reproduce.

### What it will not do

- **Reference images.** Creative Mode is text-only in txt2img. A reference needs
  a captioning pass before a prompt can be written about it, which is a second
  model request per image. LLM Studio → Krea 2 has the reference slots.
- **The negative prompt.** Unchanged, and not sent to the writer.
- **A non-Krea checkpoint.** Creative Mode skips the expansion in txt2img and
  says which architecture is selected in the console and on the result; the
  generation goes ahead with the prompt you typed, which is what that
  checkpoint wanted anyway. The question is asked once, first, for the whole
  pipeline: Spatial Layout is refused with it, whether or not Creative Mode is
  on, so a checkpoint that cannot read Krea 2's structured prompt is never
  handed one by a layout composed around a refused roll, and the plan reserves
  for neither stage. Neutralize Prompt still runs, because its answer is plain
  text any checkpoint can read. MOSS-Image and FIBO 2.0 are such checkpoints —
  recognised, and refused by name — since each reads captions of its own: MOSS's
  JSON layouts, FIBO's VGL.
  LLM Studio does not consult this — writing a prompt settles nothing about
  what draws it.
- **Duplicate a Forge control.** Steps, size, sampler, CFG and the image seed
  stay where they are. A duplicate would put a number in the PNG metadata that
  never happened.
- **Overlap the GPU.** The prompt is written first, the LLM releases the card,
  then the image is generated.

### Extending the vocabulary

`prompt_master/krea/creativity/` is a versioned, data-only package: ten axis
files, an activation and sampling policy, compatibility rules and an
anti-repetition policy. Adding a variant family or an axis, or retuning how many
axes activate at Creativity 6, is a JSON edit — `library.py` is written so none
of it needs a code change. Provenance and the two rules that matter (stable ids,
all four tiers) are in `prompt_master/krea/CREATIVITY_LIBRARY_SOURCE.txt`.

## LLM Studio

A local-LLM workspace, in the same extension and on the same card. It is the
[LTX_Video_Prompt_Claude](https://github.com/RJSprod/LTX_Video_Prompt_Claude)
application's feature set brought into Forge as a native Gradio tab rather than
as an embedded Qt window: the prompt engine, the conversation system, the
MiniMax enhancer and the llama.cpp runtime are the same code, vendored under
`prompt_master/` with its provenance recorded in
`prompt_master/VENDORED_FROM.txt`. The presentation layer is new; nothing
underneath it is.

It lives here rather than in a separate extension for one reason: **whoever
decides when a model leaves VRAM has to decide it for both kinds of model.** Two
extensions independently unloading things from the same GPU is how you get a
checkpoint evicted for an LLM that then evicts itself for the checkpoint. Model
Chain already owns image residency, so it owns the LLM's too.

### Six modes

| Mode | What it is |
| --- | --- |
| **Prompt Studio** | LTX video-prompt generation. Text-to-video and image-to-video, a positive and a negative prompt as two separate outputs, the smart-negative second pass, and the full control set — style, motion, camera, transition, POV, wardrobe, accent and strength, dialogue budget, extra speech, music, duration, FPS, dimensions, output format, lexicon, extra negative terms and seed. |
| **Conversation** | Threaded chat with persistent histories, and per-message actions. Characters are files in a `characters/` folder in the layout oobabooga uses, so cards import and export; chats are documents filed per character. |
| **Conversation+** | A conversation in which the model makes pictures in Forge and videos in WanGP by calling your **macros** -- a tab's settings kept under a name by Snapshot as macro -- and brings them back into the thread ([Conversation+](#conversation)). |
| **MiniMax H3** | The prompt enhancer, as its own workflow. FL2VA and REF2VA variants, an optional reference frame that is captioned first and shown to you, and its own history. **System prompt**, under the variant, opens the writers' instructions in the editor every door shares (*The writers' instructions are kept here*, below): what is saved there is what this workspace writes under. |
| **Krea 2** | Krea 2 image prompts, written by the local model from Krea's own prompt expansion instruction. Text alone, or text plus up to four reference images numbered by the slot they sit in — each one described first, in order, so that "the woman from image 2" survives the trip into the finished prompt. [Creative Mode](#krea-creative-mode) and its ten art-direction axes, shared with txt2img. Writes prompts; generates no images. Its own history. |
| **Setup** | Every LLM choice there is ([The Setup](#the-setup)): the device it runs on, priced before anything running stops; the model, from the [managed backbone catalogue](#managed-backbones) or a file of your own, and the file each device runs; the required context and the caches; the prompt writers; sharing the cards with image generation and WanGP; the model folders, downloads and moves; and what is loaded now. The WebUI's Settings page keeps only whether this tab is shown. |

They share one loaded model and one runtime. They do not share a history, an
output format, or a screen. Switching modes hides a workspace rather than
rebuilding it, so a half-read reply survives a trip to Prompt Studio and back.
The tab opens on the mode you left it on.

### Getting about

The top of the tab is a menu, the name of the workspace you are in, and a state
chip reading *Loaded*, *Unloaded* or *Not set up*. **☰** opens the workspace
chooser and closes it again; the chip does the same for the
[Quick switch](#switching-models). Both are overlays: they open over the
tab and close again, so no workspace is ever laid out around them, and on a
phone nothing they contain can push the thing you were using off the bottom of
the window.

Conversation hides that bar and draws the same three affordances into its own
header, beside the character and the thread: its **● Model** chip opens the
Quick switch, and its **☰** the workspace chooser, which also has **Model**. That
chooser is where you leave Conversation from without going back to a row of
pills above the transcript.

### The Setup

**Setup** is one page, and since 2026-12-06 it holds every LLM choice there is:
the WebUI's Settings page keeps only *Show the LLM Studio tab*. Each control
writes the option the Settings page used to, under the same key, so a value
saved there before carries over. Top to bottom, with two columns beside them:

- **The running line** -- *Running: Qwen4 35B-A3B · UD-IQ4_XS on RTX 3090 ·
  262,144 tokens*; while a start waits for WanGP, the runtime's own words
  (*Waiting for WanGP to give back the RTX 5090*).
- **Run on** -- a tile a device: each card once, the Intel GPU and the
  processor, each with its memory and the file it runs (*· not downloaded* when
  that file is not here). Pressing a tile **prices** that device and stops
  nothing: *N tokens fit on the RTX 3090*, then what goes on the card, what goes
  to system RAM (every expert or a share of them, and any whole blocks a partial
  offload leaves there) and what is read from the disk as it is used (Qwen4's
  n-gram table). **Switch to …** records the device, its llama.cpp build --
  downloaded the first time a device needs one -- and the file, and starts the
  model; a start refused after all, or one that fails, puts every record back
  (*The previous setup is recorded again*). A switch is refused while a reply is
  being written, as a backbone switch always was. A refusal records nothing and
  stops nothing, says which, and offers only what fits it: **Switch when WanGP
  is idle** (recorded, not started: the next message waits for WanGP), **Start
  once at N tokens** (that start only, never done for you) and **Try again**.
  **Full speed** (2026-12-20: "tell me what context window I need to set in
  order to ensure that I get full 5090 speed ... give me a recommendation as
  well if it's not on the card"): under a card's price, and under *Running on …
  now*, the longest of the model's context lengths that runs with every block
  and every expert on the card, MTP on where the start decodes with it and the
  writers' room beside a long context -- *Full speed: every expert and MTP on
  the card up to 131,072 tokens* -- and, when the required context is longer,
  that experts move to system RAM or MTP is left off there and replies are
  slower, what the file's weights would have to come under for that length, and
  the smaller files of the model that run longer at full speed (the largest that
  runs any longer, and the largest that runs the required length when that is
  another). **Use N tokens: full speed** makes that the model's required context
  from its next start; it is offered, never done for you. A start that moved
  experts or left MTP off says so once in the log, in counts and gigabytes
  ([What the log says about waiting](#what-the-log-says-about-waiting)).
- **Model** -- one entry a model, and **A file of your own…**, which keeps the
  GGUF and projector paths with *Use this model* and *Find the projector beside
  it*. Under it a table: each device, the file it runs, its size and where it
  is, with **Change…** on each row, listing that model's files -- *in use*,
  *downloaded* or *not downloaded* -- so **Use this file** keeps one for that
  device. A device nobody chose a file for runs the catalogue's recommendation
  for its memory ([Managed backbones](#managed-backbones)).
- **Context** -- the model's **Required context** ([Context, and what it
  costs](#context-and-what-it-costs)) and what it costs, **Warm caches** (*One
  at 1M, plus a small one* for a required context of 131,072 or more), and
  **Conversation caches** -- *Off*, or *RAM disk* with the folder on it and the
  space they may take ([A conversation's cache across a
  restart](#a-conversations-cache-across-a-restart)).
- **Prompt writers** -- the Neutralizer, Creative and Spatial roles, each on
  LLM Studio's model or on a model and device of its own, and the two choices
  about servers ([More than one llama-server](#more-than-one-llama-server-the-two-settings)).
- **Sharing the cards**, folded -- with image generation
  ([Sharing the card](#sharing-the-card),
  [Generation Memory & Persistent LLM](#generation-memory--persistent-llm)) and
  with WanGP ([WanGP on the other card](#wangp-on-the-other-card)).
- **Advanced**, folded -- *Weights on the card* (Automatic, All or do not start,
  Every expert in RAM, None), the cache type for this model, its draft (MTP,
  or a draft model), Pictures, Gemma 4 (shown for a Gemma model only), Video (where
  llama-server finds ffmpeg, and **Install ffmpeg** on Windows: [Video in a
  conversation](#video-in-a-conversation)), and Files: a `llama-server` of your
  own (**Use your own build**) and the **LLM data folder**.
- Beside them, **Model folders** ([Model folders](#model-folders)), and
  **Loaded now**: each device and what is on it -- our model, *WanGP, idle* or
  *WanGP, generating*, or nothing -- system RAM, **Unload the LLM**, and the
  residency table under *Details*.

**A download is one chooser, one status line and one button**, as every
download this extension makes is. It is offered in Run on when the pressed
device's file is not here. The first time, before any models folder has been
chosen, the row asks where models go -- a **Drive**, the roomiest preselected,
and a folder on it, with Browse -- and **Use this folder** makes that folder the
default for downloads. After that the row has **Download to** (every models
folder with its free space, the default preselected where the file fits, the
first that fits otherwise), **Make this the default for downloads**, and
**Download and use**, with Gradio's progress bar and **Cancel**. The status line
shows the steps (*Download the 19.4 GB file · Running · 42%*; *Reuse the 11.5 GB
n-gram table already in D:\Models · Linked, no download*). The download itself
selects and starts nothing: *and use* is the switch that follows, priced and
refusable like any other. Cancel keeps what arrived, so pressing again carries
on from there.

**A move** -- **Move…** on a model under Model folders -- asks for the folder
(*Move to*, the default preselected) and shows its steps: copy, check, restart
from the copy -- only the servers that ran from it, and none left on the copy if
that restart fails -- and delete the original ([Model folders](#model-folders)).

### Seeds

Every **Seed** box in this tab opens on **−1**, which draws a fresh seed for
each request. That is the default in all four modes and it is not remembered
between restarts: a seed you type wins for as long as the tab is open, and the
box is back on −1 next time Forge starts. Type a recorded number back in to
reproduce a prompt; **0** is a seed like any other and can be typed back in
like any other.

This is deliberate, and it is the one place where the extension opts out of a
host convention. Forge keeps a `ui-config.json` of every labelled control an
extension builds and restores the stored value over the one the panel asked
for — right for a slider you have tuned, wrong for a seed, whose whole default
is *draw a new one*. Worse here than elsewhere: the host's key is built from
the tab, not the column, so all four panels' **Seed** boxes shared one entry
and a single stored number pinned Prompt Studio, Conversation, MiniMax H3 and
Krea together. Every seed control now carries the host's own
`do_not_save_to_config`, which suppresses the restore, so a stale entry left in
the file by an older build has no effect and does not need removing. The same
applies to **Creative seed**, which pins more than itself — the writer's seed
is derived from it.

In Krea mode with Creative Mode on, the writer's seed *is* the one the Director
derives from the Creative seed, exactly as in txt2img: one Creative seed
reproduces the recipe and the prompt written from it, and the recipe card's
*writer seed* is the seed the writer ran at. A number typed into **Seed**
overrides that for the writer only — the Creative seed still governs the
recipe, and the card shows the seed actually used.

A character's own seed is different and is left alone: it is saved *with* the
character because it is a number you chose for it, and a new character has −1
already.

Some passes stay on a fixed seed on purpose, and randomising them would change
nothing: **Neutralize Prompt** runs greedy (there is no draw to seed, and a
constant keeps two requests byte-identical so llama.cpp can reuse its cache),
the caption passes run at temperature 0, and the warm-up and installer probes
discard their single token.

### Managed backbones

The **Model** chooser in [Setup](#the-setup) lists the models this extension was
tested against, one entry a model, and the table under it says which of its
files each device runs. Choose one, press a device in **Run on**, and that is
the whole decision: the exact weights and the matching vision projector are
downloaded, every byte is checked against a checksum stored in the extension,
and the model is started at settings chosen for it.

| Backbone | |
| --- | --- |
| **Gemma 4 12B QAT Balanced** | Recommended · ~7.4 GB + 175 MB vision · Gemma 4 |
| **Gemma 4 E4B Aggressive** | Small Gemma · ~6.3 GB + 990 MB vision |
| **Qwen 3.5 9B Aggressive** | Modern alternative · ~7.4 GB + 922 MB vision |
| **Qwen 3.5 9B Defiant Fable** | Creative alternative · ~7.7 GB + 918 MB vision |
| **Qwen 3.5 4B Aggressive** | Smallest · ~4.5 GB + 676 MB vision |
| **Gemma 4 26B-A4B — Quality** | Quality · ~16.9 GB + 1.19 GB vision · Q4_K_P |
| **Gemma 4 26B-A4B — Balanced** | Recommended 26B · ~13.4 GB + 1.19 GB vision · Q3_K_P |
| **Gemma 4 26B-A4B — Low Memory** | Low memory · ~10.7 GB + 1.19 GB vision · Q2_K_P |
| **Qwen 3.8 27B Abliterated — High** | High quality · ~22.4 GB + 928 MB vision · Q6_K |
| **Qwen 3.8 27B Abliterated — Medium** | Recommended 27B · ~19.5 GB + 928 MB vision · Q5_K_M |
| **Qwen 3.8 27B Abliterated — Low** | Smallest 27B · ~16.8 GB + 928 MB vision · Q4_K_M |
| **Qwen4 35B-A3B Abliterated — UD-IQ2_XS** | Smallest · ~13.0 GB + 11.5 GB n-gram table + 903 MB vision |
| **Qwen4 35B-A3B Abliterated — UD-Q2_K_XL** | Low memory · ~16.2 GB + 11.5 GB table + 903 MB vision |
| **Qwen4 35B-A3B Abliterated — UD-Q3_K_XL** | Recommended for the Intel GPU and the processor · ~19.4 GB + 11.5 GB table + 903 MB vision |
| **Qwen4 35B-A3B Abliterated — UD-IQ4_XS** | Recommended for a 24 GB card · ~20.5 GB + 11.5 GB table + 903 MB vision |
| **Qwen4 35B-A3B Abliterated — UD-Q4_K_M** | Balanced · ~23.7 GB + 11.5 GB table + 903 MB vision |
| **Qwen4 35B-A3B Abliterated — UD-Q4_K_XL** | Quality · ~24.7 GB + 11.5 GB table + 903 MB vision |
| **Qwen4 35B-A3B Abliterated — UD-Q5_K_XL** | Recommended for a 32 GB card · ~27.8 GB + 15.4 GB table + 903 MB vision |
| **Qwen4 35B-A3B Abliterated — UD-Q8_K_XL** | Highest quality · ~40.5 GB + 21.8 GB table + 903 MB vision |
| **Muse Glimmer 1.5 30B Abliterated — IQ3_S** | Recommended for a 24 GB card · ~14.8 GB + 1.66 GB vision + 1.88 GB draft model |
| **Muse Glimmer 1.5 30B Abliterated — Q4_K_M** | Recommended for a 32 GB card · ~16.9 GB + 1.66 GB vision + 1.88 GB draft model |
| **Gemma 4 26B-A4B Balanced** | Current large baseline · ~16.8 GB + 1.19 GB vision · Q4_K_M |

The three **Qwen 3.8 27B** entries are one backbone at three weights, the same
way the Gemma 26B ones are, and they are the entries with multi-token
prediction heads — see [Performance](#performance) below. **Medium (Q5_K_M)**
is the one to start from. **High (Q6_K)** is the highest weight offered on
purpose: Q8_0 exists upstream and is about 29 GB, which leaves even a 32 GB
card too little for 8K of state, compute buffers and a projector, so it is not
in this list. **Low (Q4_K_M)** is the tier a 24 GB card can hold comfortably.

The Gemma 26B group is **one backbone at four weights** — the same uncensored
26B-A4B, the same vision projector, the same instructions — so the choice
between them is a choice about how much of your card the writer may have, not
about which model writes. **Balanced (Q3_K_P)** is the one to start from;
**Quality (Q4_K_P)** is the closest to the Q4_K_M entry this extension has
always shipped, and **Low Memory (Q2_K_P)** is the lowest-memory option and is
not claimed to be the same quality. The Q4_K_M entry keeps its identity and its
files, so an installation already on it stays on it and never migrates to
another quantisation on its own.

Because those four name the same 1.19 GB projector, byte for byte, installing a
second one does not download it again: the verified copy already on disk is
linked into the new bundle, and copied where the filesystem will not link.

**Muse Glimmer 1.5 30B** is Meta's dense 30B at two weights, both abliterated, each
seeing pictures and each downloaded with Meta's own **draft model**: a small second
model that guesses the next words for the big one to check (see
[Performance](#performance)). The vision projector and the draft model are the same
files for both, so the second weight downloads its own model file only. **IQ3_S** is
offered first on a card of 22 GB or more and **Q4_K_M** from 30 GB, on the Intel GPU
and on the processor: IQ3_S is written partly in a 2-bit format (`Q2_0`) that
llama.cpp's Intel build does not list, so it is not suggested there. Estimated on the
card at 32,768 tokens, with the draft model, before Windows' own share: about 15.3 GB
for IQ3_S and 19 GB for Q4_K_M, plus 1.7 GB when it can see. It starts at 32,768
tokens and reads up to 1,048,576 (Setup → Context); a dense model's cache grows by
about 28 KB a token, so 131,072 takes 3.5 GB of the card. The draft model is used
on an NVIDIA card only. Thinking is off: its template has no word for off, so it is
asked for its least and the server ends the thought at once.

**Qwen4 35B-A3B** is one model at eight weights, every one of them seeing
pictures through the same 903 MB projector, and each weight is two files: the
model, and an **n-gram table** llama.cpp maps from the disk as it reads and never
puts on the card -- so the table costs drive space, not VRAM. Six of the eight
carry the same 11.5 GB table byte for byte, and a model folder keeps it once:
the second of those weights downloaded into a folder downloads its own model
file only (a drive that cannot hard-link files -- some network shares, FAT and
exFAT -- gets a copy, and the step says so). Which weight a device is offered
first: **UD-Q5_K_XL** on a card of 30 GB or more (the RTX 5090), **UD-IQ4_XS** from
22 GB (the RTX 3090), **UD-Q3_K_XL** on the Intel GPU and the processor, which use
the machine's own memory; a smaller card is offered the largest weight that fits
in nine tenths of it. The same rule offers the Gemma 26B group its **Balanced
(Q3_K_P)** from 17 GB and the Qwen 3.8 27B group its **Medium (Q5_K_M)** from 23 GB.

**Run on** offers **Download and use** when the file a device runs is not here
and **Switch to …** when it is, so what pressing it costs is on the button rather
than in a dialog afterwards. Anything already on disk is used from disk — a
backbone you have downloaded once is never downloaded again, including one you
downloaded, moved away from, and came back to. An interrupted or cancelled
download keeps what arrived and carries on from where it stopped when you press
again.

**Every download asks which model folder it goes to** (see [Model folders](#model-folders)),
the default preselected; until you have chosen a default the first download asks for one.
Your own GGUFs are never renamed or deleted by a download, and are moved only when you
move them.

Whichever backbone you are using is the backbone **every** mode uses: Prompt
Studio, Conversation, MiniMax, Krea 2 and Creative Mode all resolve the same
model, and switching takes effect without restarting Forge.

**Your own model still works exactly as it did.** **A file of your own…**, the
Model chooser's last entry, keeps the path boxes: they take any GGUF on the
machine, with *Use this model* and *Find the projector beside it*, and every
device runs that file. A model chosen that way runs on the context and cache
type kept for it in Setup's **Context** and **Advanced** sections (see
[Context, and what it costs](#context-and-what-it-costs)). The two routes know
about each other in one direction only: pick a stranger's file and the
catalogue's settings stop applying; put a downloaded backbone's own weights in
the path box and they start again, because the alternative is a curated model
quietly running as an anonymous one.

What you will not find anywhere in Setup is a temperature, a top-k, a min-p, a
repetition penalty or a template flag. A model's sampling defaults are its own,
starting at what its catalogue entry or its card recommends, and are changed in
Conversation's [Generation settings](#generation-settings), for a thread or for
the model; its context and cache type are kept per model, in Setup.
**Creativity 0–10 is unchanged and still means what it always meant**, on every
backbone.

#### When something goes wrong

Nothing about a failure costs you the model you were using.

| | |
| --- | --- |
| Download interrupted, or cancelled | What arrived is kept. Press again to carry on. Your current model never stopped. |
| Checksum does not match | Nothing is installed. The published file has changed since this release, so the extension needs updating — it will not quietly install something else instead. |
| Disk too full | Refused before anything is downloaded, with the numbers. |
| The new backbone will not start | Every record is put back as it was (*The previous setup is recorded again*): a server that was still running keeps running, one already stopped starts again with the next message, and the download you paid for stays on disk. |
| Something is generating | The switch is refused with a sentence. Weights are never taken out from under a running request. |

Exactly one model is ever intentionally in VRAM: the old llama-server is
stopped and *observed to be gone* before the new one starts, and the new one
has to answer a one-line test before it is called active.

#### Model folders

LLM Studio keeps a list of **model folders**, on any drive, and every list of
models reads all of them. The folder it has always used, *Today's folder*, is on
the list for as long as it exists. One folder is **the default for downloads**,
preselected wherever a download asks where.

- **Adding a folder** makes it if it is not there and proves it can be written to
  by writing a small file and removing it. A folder inside another model folder,
  or holding one, is refused, because its models would be listed twice.
- **Taking a folder off the list** deletes nothing in it. Today's folder and the
  folder of the model LLM Studio is set to use cannot be taken off.
- **A download asks where**, and says for each folder whether it fits: what it
  would add to that drive (a shared table already there costs nothing) with 5% --
  at least 512 MB -- to spare. It is put together in a hidden `.downloads` folder
  on that same drive, every file checked against its SHA-256, and only then
  renamed into place, so a full drive never leaves half a model behind.
- **Moving a model** to another folder copies it into a hidden `.moving` folder on
  the drive it goes to, checks the copy's SHA-256, points LLM Studio at the copy --
  restarting the model from it when it is running -- and only then deletes the
  original. Everything kept about the model goes with it: the roles that use it,
  the control vector chosen for it, and the file a device runs. Anything that
  goes wrong leaves the original where it was, still in use, and takes the copy
  away; a file another program still holds is left and deleted at the next start.
- **After a restart of the computer** the extension puts right, before the page is
  built, whatever a download or a move was in the middle of: a half-made copy is
  taken away and the original kept; a copy LLM Studio already names is kept and
  the original deleted; a paused download stays to carry on.

Hidden folders of the extension's own inside a model folder -- `.downloads`,
`.moving`, `.shared` (the one copy of a table several weights share) and
`.prompt-caches` (where earlier builds saved conversation caches; every start now
removes what is left there, see
[A conversation's cache across a restart](#a-conversations-cache-across-a-restart))
-- are never listed as models, counted or moved.

The control vector chosen for a model (see [Injection](#injection)) is now kept
by which model it is, not by its file name: every catalogue model's file is
`model.gguf`, so before this a vector chosen for one was given to whichever was
started next.

### Performance

**Setup → Performance** decides how the language model produces its tokens, and
who owns the card while it does. Those are two questions, so there are two
settings, and the presets are names for pairs of them.

| | What it asks for |
| --- | --- |
| **Normal** | The fastest mechanism this backbone and runtime both have, using the VRAM that is already free. Never asks the image side for any. |
| **Fast LLM** | The backbone's own draft, where it has one (multi-token heads, or a draft model), and permission to release image residency **on this card** if the model needs the room. |

Normal is the default and is exactly what every earlier build did. Upgrading
does not start releasing image VRAM because this exists.

Under **Advanced** the same choices are spelled out as **Acceleration** (Auto,
None, MTP) and **Memory priority** (Cooperative, LLM priority), and *those* are
what runs — a preset writes them and then has no further existence. That
matters because of the combination no preset offers: **MTP + Cooperative** is
the faster decoder without giving the language model priority over the image
side.

**MTP** is multi-token prediction: extra heads inside the GGUF that were
downloaded with the weights. Nothing extra to install and nothing extra to find
room for. A backbone either has them or does not — the three Qwen 3.8 tiers do
— and the line under the controls says which. It also needs a llama.cpp that
takes `draft-mtp` as a speculative type; b10621 and later do, older builds do
not, and there the backbone decodes ordinarily and the status line says so.

**A draft model** is the same idea as a second file. Muse Glimmer 1.5 has one
(DFlash), downloaded with its weights and used wherever MTP would be: under Auto,
under Fast LLM, and off with None. It guesses up to 15 tokens at a time. It needs
room of its own -- 1.8 GB, and a cache as long as the conversation's: about 2.7 GB
at 32,768 tokens and 4.6 GB at 131,072 -- so on a card without it the draft is left
off before anything else is given up, the log and Setup say so, and it comes back
when there is room. An Automatic context is made shorter for it, down to 8,192
tokens. A start it breaks is made again without it. If the file goes missing the
model still runs, and Download in Setup fetches that one file again.

If a llama.cpp ever refuses one of these optional flags outright, the start is
retried without it rather than failing: a flag this extension got wrong is not
a reason you cannot use a model. The console names the flag, the run reports
ordinary decoding, and nothing asks for it again until the runtime changes.

Every memory decision is keyed to one physical GPU. A Creative Writer on a 3090
with **LLM priority** set will never empty a 5090 that is holding a checkpoint,
in either direction and whichever way round the roles are pinned — releasing a
card the model is not being placed on cannot free a byte of the one it is. Each
role has its own Performance setting, so a writer and a composer on two
different cards can answer this differently. The Pose Neutralizer is the one
role the setting cannot give that permission to: its requests never release
image residency, whatever its Performance says — see *Neutralize Prompt* under
Krea Creative Mode.

#### What it measured

The status line reports the mechanism that actually ran and the speed
**llama.cpp timed**, along with how many drafted tokens were accepted where the
build reports it. Nothing here is a promise: the acceptance rate is what
decides whether speculative decoding was worth having, and a run whose drafts
are mostly rejected is slower than ordinary decoding. Learned speeds are kept
per backbone, per placement, per card **and** per accelerator, so an
accelerated rate is never averaged into an ordinary one.

### Switching models

The **Quick switch** — the state chip, Conversation's **● Model** chip, or
**Model** in the workspace chooser — is Setup's Run on and Model in a small
sheet, drawn again each time it opens: *Loaded: …*, the devices with the file
each runs, the model chooser, the plan in a line (*19.0 GB on the card, 5.0 GB
of experts in system RAM*), and **Switch to …**, **Switch when WanGP is idle**
or **Start once at N tokens** as the plan allows, **Unload** and **Setup…**. A
switch to another file says so first: *Another file, so this conversation is
read again there from the start*. When a device's file is not here it offers
**Download …**, which opens Setup at its download row on the same device and
model, because a download asks where it goes. It is a sheet rather than a
permanent row because everything a top bar takes is taken from the conversation
under it.

**A tap outside a sheet closes it** — the Quick switch, the workspace chooser
and the Conversation pop-up alike (since 2026-11-06). The first tap
outside does only that, as the Forge Assistant's Tap Outside to Close does:
nothing under it is pressed. A scroll, a drag, a tap on the bars that open the
sheets, in the Forge Assistant or in a dialog is left alone. On a phone a sheet
covers the whole workspace, so the page around it is outside.

Its model chooser lists the catalogue's models, as Setup's does. A file of your
own is chosen in Setup (**A file of your own…**), and every model in every
[model folder](#model-folders) is listed under Setup's **Model folders**, with
its size and **Move…**.

**Switch to …** records the device and the file and starts llama-server on
them, and the first line then says where it landed and at what context.
**Unload** stops it and gives back every byte of VRAM. Both are also what happens on their own when you send
a message or when an image generation needs the card, so the buttons are for
when you want to decide rather than for making it work.

**A server never outlives the WebUI.** Closing the WebUI, Ctrl+C, and a kill
from the task manager all stop every llama-server this extension started, and on
Windows the operating system stops them even if the WebUI is killed in a way
that runs no Python at all — the servers are put in a job object that ends with
the process that made it. Any that are somehow still there are found and stopped
by their command line the next time the extension loads. A model left resident
after the WebUI has gone is several gigabytes of VRAM you cannot get back
without noticing it first.

Switching model does not carry the previous model's vision projector across,
and does not guess one from the new model's folder. A projector has to match the
model it was made for and a filename does not prove that it does; one sitting
beside the new model is mentioned, and applying it is a press in **Setup**.

A *managed* backbone is the exception, and it is not a guess. The catalogue
records which projector belongs to which backbone, by filename, revision and
SHA-256, so choosing one of those keeps its projector associated however it was
chosen — from the catalogue, from the model drop-down, or by pasting the path
into Setup. Keeping the association is not the same as loading it: whether the
projector is read at every start or at the first picture is the setting
described under *When it is slower than it should be*.

### Pictures in a conversation

Press the paperclip under the message box and the browser's own file picker
opens. The picture it picks is drawn in the row under the box, beside the
paperclip, as tall as the row's buttons and never taller, so nothing in the row
moves; it stays in sight for as long as it waits for the next message, and its
✕ takes it off (2026-12-07: "i want the currently attached image to always
show"). A Send — the button, or Enter or Ctrl/Cmd+Enter in the box — made while
it is still uploading waits for it, the button greyed, and then sends it with the
words; a picture that never arrives sends nothing and says so. A Save of an edit
made while its new picture uploads waits the same way. Once a message has gone, its picture leaves
the composer: after every message, where until 2026-12-07 it left only after the
first one since Forge started and stayed, hidden, for the next message to carry
again (the CLAUDE.md trap *Gradio takes the value out of the update it is
handed*).

**Several pictures in one message** (2026-12-10: "I can upload multiple by attach, or
@image to select from gallery"). A message carries up to eight pictures, or one video
alone. In the Forge Assistant's panel, the WanGP studio and Conversation+'s room, the
paperclip picks several at once and a paste takes every picture it carries. Each is
added after those already attached and drawn beside the first with a ✕ of its own.
Send stays greyed until every one has arrived, and one that failed holds the message
until its ✕ takes it off. LLM Studio's paperclip still holds one: name the others in
the message (`@image.N`), and the @image list picks several. They go in that order --
uploaded, then held, then named -- each numbered in the thread and charged in the window
as a picture is. Under *The last one* the message with the newest pictures shows them
all. A ninth is refused in a sentence, and so is a video beside anything else.

**Your picture as you attached it, the model's copy smaller** (2026-12-15: "LLM does
work with resized, but user always sees the original"). Every picture is kept twice: as you
attached it, in `chat-images/.originals`, and as a small copy of at most 640 pixels, the
record below. You see the first -- in the conversation, the Gallery, full screen, Copy and
the saves -- and the lists draw the second as their small tiles. The model is sent a copy of
the first at Setup's **Picture detail the model sees**: *Standard (640)*, 640 pixels on the
longer side and priced at 300 tokens; *High (1 MP)*, at most a megapixel with the picture's
shape kept, never enlarged, priced at 1,000; *Automatic*, the default, High on an NVIDIA
card and Standard on the Intel GPU or the processor. A video's frames stay at 640.

**A picture only with its message** (2026-12-15: "the reply to my message should "see" all
three, but further messages should not. They can only see the notes!"). A thread's
**Pictures the model sees** has a third choice, the default: **Only with its message**. The
reply to a message sees every picture it carries; after the reply the character is asked,
on the reply's own wire and held to one note a picture by a JSON schema, to write a note of
each (*Noting the pictures…*), and from the next message on each picture goes as its note
in its place. A picture already noted by the character is not asked about again -- but one
uploaded into another conversation is (2026-12-29: "if I upload an image to a different
thread, it should have no notes from the previous activities"): it starts with no notes there,
and keeps those it gets for that conversation and its branches. A picture a macro made keeps its
notes in every thread. The notes are kept per picture and character (`<LLM data root>/picture-notes/`), grow with what
`@deepvision` finds, never written over, and are read, edited, cut and deleted from
**Picture notes…** at the foot of the `@image` list or **Picture notes** in the Conversation
menu's More. *The last one* and *Every one* are as they were; Setup's *Show the model every
picture* on still makes Every one the default -- in LLM Studio's own threads: a Conversation+
thread is always *Only with its message* (below). Under *Only with its message* the
composer says no earlier picture is included, since none is.

**Notes only while their picture is in play** (2026-12-19: "Notes for every image in my
thread is not needed! Just the notes for images i attach or reference"; "i want the LLM last
reply and its image notes to be in cache, but no earlier ... notes before that need to be
pulled in by reference"). In a Conversation+ thread an earlier picture is one line in its
place, *[@image.7 was shown here]*, whatever was noted of it. A picture's whole note, and
what `@deepvision` found in it in this thread, go with your message only while the picture
is **in play**: it is in your message -- attached, or named with `@image.N`, which attaches
it -- or named in its words (*Words for the pictures*, below), or among **your last
attachments**, or in the last exchange, the message the last reply answered and every
picture that reply made. Your last attachments are those of the newest message of yours
that carried any, however much was said since and whatever your message names ("the last
attachments that I gave are always there in full. But messages before that should just be
the reference to its note"). They go at the end of the prompt, with your message, so the
prompt before it is the one the last reply left and llama-server reads only your message
and them; a re-roll of the reply has them too, and the next message has its own instead.
A video is the same (2026-12-19: "I don't want every note from the conversation to be in
the cache"): an earlier one is *[@video.2 was shown here]*, and what the character saw in
it goes with your message only while it is in play -- your last attachment, named in your
words, or in the message the last reply answered; the one your message carries is sent as
itself. So is the prompt a macro made a picture from, which your message brings when it
names that picture: in a later prompt the message is the picture's number, and the prompt
goes with the picture while it is in play. What the thread's cache holds -- the prompt the
next message begins with -- is a number for each picture and video and no note. A picture a
macro made has a note only once the model has seen it (attached or named), or once **Note
what macros make** has looked at it (below); until then what it has of it is the call and
the prompt its reply wrote. For any other picture the model
writes `<notes of="@image.7"/>` in its reply where it needs them, `<notes of="@video.2"/>`
for a video (the thread's system note says how): the reply stops there, the notes are put
after the tag on its wire (*Reading its notes of @image.7…*), and it goes on from there,
four times a reply at most. You never see
the tag or the notes, and the reply is kept without them. LLM Studio's own threads are as
they were ([docs/28 §82](docs/28-conversation-plus.md), §88).

**Conversation+ shows a picture only with its message** (2026-12-19: "earlier videos should
just be a reference. I need to override the everything or last setting. Does that suddenly
even make sense anymore?"). *Pictures the model sees* is fixed at *Only with its message* in
a Conversation+ thread, whatever the thread chose before or Setup's *Show the model every
picture* says: the reply to your message sees its pictures, the character notes them after
it, and from then on each picture and video is its number, what is in play coming as notes.
*The last one* and *Every one* would only send pictures the model already has notes of, and
fill the cache with them. The Conversation pop-up and the panel's ⋯ → Pictures show the
choice ticked and fixed, with a sentence saying why; the composer's *Last picture included*
is not shown, and the service keeps no other choice for such a thread. LLM Studio's own
threads keep all three choices: they have no lookup, so *Every one* is still how a plain
thread keeps every picture before the model ([docs/28 §88.5](docs/28-conversation-plus.md)).

**Note what macros make** (2026-12-19: "yes build it behind the switch, default off"). A
switch in Conversation+'s **⚙** Settings, for every Conversation+ thread, **off** until you
turn it on. On, once the last of a reply's results is in, the character looks at what its
macros made and writes a note of each picture, as it does of yours: what is in it and where,
and where it differs from what its prompt asked for. It looks at the newest run of each of
the reply's calls -- an earlier run of Again or Reroll is not looked at -- one picture of
each call in turn, **8 at most**; never a video, which is seen only with `@video.N`, and
never a picture it has a note of already. It is asked as the thread's own next prompt with
one message of the pictures, so llama-server reads only them, at Setup's **Picture detail
the model sees**, and the question is never part of the thread. The notes go with your next message, since
what the last reply made is in play, and a later message looks them up. It runs while you
read, after the results are in and before the conversation is read ahead; a reply that
begins, in any thread, stops it, and a picture it had not got to keeps no note. Off, nothing
of it runs ([docs/28 §83](docs/28-conversation-plus.md)).

**A note's size, and one picture's copies** (2026-12-19: "Let's move the token limit for
notes to 5,000. Fix both then PR and merge"). A picture's note, and each thing a deep look
finds in it -- a zoom's finding, a layout, a pose, a depth map -- holds up to **5,000
tokens** (17,500 characters; before, a note 6,000 characters, a finding 2,000 and a pose or
depth map 16,000), and the character may write its first notes in 5,000 tokens (2,048
before). A layout is kept whole: one too long for its note keeps every box, its
descriptions shortened a word at a time, and is never cut in the middle of its JSON, as a
layout of two people or more was at 2,000 characters. A picture a macro made that you name
later is kept again as yours, with the same `@image.N`; it is still one picture with one
note: the note is the one you edited, else the first written, and what every deep look
found in it is read from both, wherever a note is read -- with your message, by a
lookup, by `@deepvision` -- and no second note is written for it. A picture you attach
with `@deepvision` in the same message now gets its first note as well; what the look
found had been read as one ([docs/28 §84](docs/28-conversation-plus.md)).

**Words for the pictures** (2026-12-19: "when I refer to something as the last image, I am
talking about the chronological order of the last thing added to the conversation ... if
I say my last image, that means my last attached image ... If I say your, that is
definitely the LLM's work"; "If I don't specify anything at all, I would like my last
attachments to be automatically the reference"; "Satisfaction means use what the model
returned. Or try again means my attachments"). In a Conversation+ thread your words name
pictures and videos as well as `@image.N` does:

- **Whose.** *my*, *mine*, *attachment*, *I sent* are what your messages carried -- a
  picture a macro made that you attached is yours in that message; *your*, *result*, *you
  made* are what the model's macros made; neither is the whole conversation, in order.
- **What.** *image*, *picture*, *photo* are pictures; *video*, *clip* videos; *media* either.
- **Which.** *last* (*latest*, *newest*, *previous*), *second to last* and *last 3* count
  back through the conversation; *first*, *second* and a plural with no number (*my last
  images*) read inside the newest message that has them; several join: *the first and the
  last image*.
- **Where.** *2 messages ago* (yours and the replies both counted: *1 message ago* is the
  last reply), *my last message*, *your last reply*: the words beside it read inside that
  message, and *the images from my last message* is every one there.
- **Each.** *each of them*, *each image*, *one by one*, *separately*: one call a picture.

The message you are sending is never *last*: what it carries is *this*, its own. The model
is told what your words named, on a line with your message -- *[In this message “my last
image” is @image.9.]*, or that they name nothing -- and gets the whole note and findings of
each picture named, and the prompt a macro made one from. The pictures themselves are not
sent again. An edit is given the pictures your message carried, then those your words named.

**A message that names nothing** -- no attachment, no `@image.N`, none of those words -- is
offered two sets: what the last reply made, if you are pleased with it (*that's perfect,
now add snow*), and what the last request worked from, if not (*try that again*). The
model judges which from your words, names its choice in its call, and the card says which
it used: *It worked from your last result: @image.14*, or *It worked again from …*. A call
that names no picture is given the second set. The last request worked from your
attachments, however many tries since, until a result is taken further: then *try again*
goes back to that result. Results are alternatives, each its own call (a call of several
is written as one each); your attachments go together, up to what the macro reads. Two
replies that made nothing end it: the conversation has moved on, and a message then
offers nothing ([docs/28 §85](docs/28-conversation-plus.md)).

**@token** (2026-12-17: "Please introduce a tool that does token count @token ... I would
also like the LLM to be capable of using this tool without me telling it directly"). In a
Conversation+ thread -- elsewhere it is a word -- `@token` hands the model, with that message
alone, how many tokens, words and characters a prompt has: the prompt of each picture or video
the message names or carries (what the model wrote for a macro's run, or what your own
picture's settings say), else the prompt each macro it names was made with or its fixed
prompt, else the newest picture a macro made in the thread. A message that asks about tokens,
a word count or a prompt's length gets the same counts without the word. They are counted by
the conversation's model while it runs and estimated when it does not, and the line says which;
the picture or video model's own text encoder may count a little differently. `token` is no
macro's name, and the room's @ list offers it.

**@inspect** (2026-12-29: "that will show me the full notes of that image"; "I want it to be
visual when I look at it, unless it has to be code"). In a Conversation+ thread it shows, inside
the reply, everything noted of a picture: the pose drawn over it, its depth and depth map, its 3D
skeleton to turn, and the boxes of every layout over it -- the ones a macro made it from too --
then the note whole and each finding with its date, with the text behind each drawing folded
under it. A drawing tapped takes the whole width. `@inspect.image2` (or `.image.2`, or `.2`, or
`.video.1`) names one, up to four a message; `@inspect` alone is what the message carries or
names, else the newest picture. A message of such names alone needs no model; with a question
beside it the character answers from the notes, and no macro runs in that reply. Pose and depth
are there once Enhanced deep vision has worked them out. `inspect` is no macro's name.

**Moving between a conversation's versions** (2026-12-29: "switching between sub threads ( from
retries and send again ) is very slow"). ‹ › and a swipe go to a branch without drawing again what
the two share, and the branches one step away are read ahead while nothing is being written, six
at most. **Full screen** (the same day: "very slow to enter and exit") opens and closes without
Forge's page being laid out again behind it. It opens on a lighter copy of the picture
(2026-12-29: "opening takes way too long"): its own size, up to 2560 pixels, as a WebP at high
quality, usually a tenth of the PNG. That copy is loaded [before you tap](#what-is-loaded) where
it can be, and otherwise as your first tap lands, ahead of everything else. The original comes
when you zoom in, and is what you download and save. A tap on a picture in the Gallery or the
strip opens it at once, with no wait for a second one.

<a id="what-is-loaded"></a>**What is loaded, and when** (2026-12-29: "I just tried to open an image in a previous thread. It
takes about 4 seconds!"). A thread that was opened fetched every picture you had attached in it,
whole, and the one you tapped waited behind them. Now:

- **A conversation** fetches small copies, the ones on screen first, and no further than two
  screens above and below: five times what you see. The rest come as you scroll.
- **Full screen's pictures come before you open them** (the same evening: "it all took about 5
  seconds each to open"). Once the small copies are here, the page loads the full-screen copies one
  by one: the ones on screen, then outward from where you are. It keeps **up to 500 MB** of them in
  the browser's memory, the nearest, which for most conversations is every picture. After you
  scroll it waits until you have been still for **2 seconds** and then goes on from there; a new
  picture is loaded as it arrives. Opening another conversation lets the last one's go.
- **In full screen** the picture you opened comes first, then the next, the one before, and so on
  outward. Moving on starts again from there.
- **The copies are ready on the server** too: made as a picture is made or attached, and kept beside
  it in this extension's own folder (0.2 to 1 MB each), so a restart does not make them again. An
  older picture gets its copy the first time its conversation is opened. They go when it does.
- **An opening of a second or more is said in `model_chain.log`**, once each, in numbers alone: how
  long it took, and how much of it was waiting behind other pictures, the server, the download and
  the page, the page's own part in its steps.
- **One video at a time** is loaded. Playing another turns the first back into its first frame, and
  in full screen a video shows its first frame until its file is here.
- **A turning ring with a percentage** at the top left says how much is here: of the pictures being
  fetched in a conversation; in full screen of the picture you are on, and then, fainter, of the
  ones around it.
- Pictures and videos are no longer compressed again by Forge on their way, which gained nothing
  and held up everything else the page had asked for.

<a id="long-conversations"></a>**A long conversation stays quick** (2027-01-01: "the UI draws slowly or locks up, so I can't
actually do other actions before the reply is complete"). Only what changed is drawn:

- **While a reply is written**, its words are drawn as often as the page keeps up with, up to about
  30 times a second and never less than 4, so a slow moment costs words their smoothness and not
  you your taps.
- **A message sent, a reply saved or a picture that came** draws that one message again, and no
  other. In a conversation of 160 messages each of those had stopped the page for a third to two
  thirds of a second on a slow processor; now for 20 to 35 milliseconds.
- **Edit** opens and closes without touching the page behind it. Nothing behind it can be pressed
  while it is open, as before.
- **A reply's gallery stays where you scrolled it** as its pictures come, also after you have tapped
  one of them: it had gone back to the first at each.
- **The server** sends a card's news alone while pictures are made, not every card's every two
  seconds.

**@upscale** (2026-12-29: "I should be able to tell the LLM to upscale an image winky with
@upscale"). In a Conversation+ thread it makes a picture four times as wide and tall, and sharper,
with [SeedVR2](https://github.com/ByteDance-Seed/SeedVR). `@upscale the one with the
cat` lets the model choose the picture; `@upscale.image2` (or `.image.2`, or `.2`) names it, and a
message of such names alone needs no model. With nothing said and no call in the reply it is the
newest one. A picture over 1 megapixel is brought down to that first, so none comes back over
about 16; a smaller one is not enlarged before. One that is [blurry for its size](#a-blurry-picture-is-made-smaller) is made less than four times as large, and its card says so. The result is a new picture with a card, a number
and the first one's prompt and settings. It waits for an NVIDIA card to come free,
its card saying what it waits for, where it runs and how far it is ([where SeedVR2 runs](#where-seedvr2-runs)); Cancel and Stop all images stop it. It needs the files MOSS Ref Fast sharpens
with (Settings → Model Chain: MOSS Ref Fast), and `upscale` is no macro's name. With a size after it
(2026-12-31: "id like to set a target megapixel for @upscale") it is exactly that: `@upscale to 4mp`,
`@upscale.image2 to 2048 wide`, `@upscale 2x`, 16 megapixels at most. Where SeedVR2 cannot be sharp that
large, the rest of the way is a plain resize and its card says so.

**@edit** (2026-12-31: "very basic functions, such as resize (by scale), add blur, add noise";
"That edited image could be output or sent directly into an @upscale or even other macro!"). Exact
changes to a picture of a Conversation+ thread, with no image model and no graphics card:
`@edit.scale 50%` (half as wide and tall; also `to 1024 wide`, and a pixel budget as you would say it: `to 0.5mp`, `it down to
at most 1mp`), `crop` (`to the face`,
`16:9`, `left half`), `rotate`, `flip.horizontal`, `flip.vertical`, `pad`, `blur`, `sharpen`, `noise`,
`brightness`, `contrast`, `saturation`, `warmth` and `grayscale`. Steps run left to right, one card
for a run of them, and on into anything that takes a picture: `@edit.scale 50% @edit.noise 10%
@upscale.image2`, `@edit.crop to the face, then @krea.edit make her smile`. A message that says it
all needs no reply from the model; a macro in it still has its prompt written from your words.
`@edit make it a bit brighter` goes through the model, which writes the steps. The picture is the
one named, else the one attached, else the newest, and it is always kept.

#### A part of a picture

**@mask** (2026-12-31: "I was thinking about segment anything (SAM2), could you? I could use that as
a mask?"). `@mask the jacket`: the conversation's model says where it is and
[SAM 2.1](https://github.com/facebookresearch/sam2) (large, Apache-2.0, by Meta) traces it, on a
graphics card it waits for as `@upscale` does ([where SAM2 runs](#where-seedvr2-runs)). Its card shows what it holds with the rest dark, and it is `@mask.1` from
then on. `@krea.edit make it red leather @mask the jacket` runs the macro as usual and keeps what it
made inside the mask alone: everywhere else is the first picture's own pixels. It is a composite, not
Forge's inpainting: where the model moved the picture a little, the edge can show. `@edit.blur 30%
outside @mask.1` keeps an edit to one side of it; `@mask.cutout.fit the dog` makes a picture of the dog
alone and no larger than it, 10 pixels round it at most (`20px`, `0px`), on white or `on transparent`;
`@mask.cutout the dog` the same left where it was in the picture; `@mask.invert`, `grow`, `shrink` and `soften` rework one. It needs
a model that sees pictures and one download (Settings → Model Chain: MOSS Ref Fast). Masks go with
macros that edit a picture, not with MOSS Ref, new pictures or video. Neither model is ever given more than
a megapixel: the language model the whole picture brought down to that, SAM2 the part of it round the
thing (2026-12-31: "if there was a 10mp image, and i said Cut out the lamp ... i would love for the lamp to
be cut out of that smaller area"), so a small thing in a large photo is traced from its own pixels and cut
out at its own size.

**@concatenate** (2026-12-31: "pass in two or more images and tell it to stack horizontally or stack
vertically"). `@concatenate.horizontal` joins the pictures attached or named, in their order, each at the
first one's height; `.vertical` stacks them at its width; `@concatenate.upscale` has SeedVR2 make those that
must grow, where the others are resized. After it: `gap 10px`, `on transparent`, and the size of the whole,
`to 1024 tall`, `to 4mp`. A sheet of cutouts is one message: `@mask.cutout.fit the lamp, @mask.cutout.fit the
chair, then @concatenate.upscale`, or `@mask.cutout.fit the girl, then @concatenate` with several pictures
attached. With none named or made it joins what the last reply made
([docs/28 §134](docs/28-conversation-plus.md)).

**@deepvision** (2026-12-15: "what if there is image of a guy wearing a red hat. The first
pass doesnt see it's design well, so i say "@deepvision tell me about that red hat"").
Anywhere in a message in a Conversation+ thread -- elsewhere it is a word -- it has the model look closer before it answers. It is asked once, in a fixed
JSON form, for every look it wants, or none (2026-12-23: "going back and forth between the LLM
is slow"): a **zoom** of a box (0--1000), **compare** two pictures, **colors** measured in a
box, a **frame** of a video, or, when you or a recipe ask for it, a **scan** of the whole
picture in parts. They are made here from the picture as you attached it and shown to it
together in full detail, and it answers -- 4 looks a message on an NVIDIA
card, 2 on the Intel GPU, 1 on the processor, four minutes at most. `@deepvision.zoom` and
the rest offer one tool; `@deepvision.check` looks for what went wrong in a made picture and
`@deepvision.layout` writes a BBox layout, asked on its own in a fixed JSON form, and keeps it
in the picture's note (a finding starting *Layout:*) -- never in the reply, which describes the
picture in plain words, as the character. The layout is always written into the note; the
thread's BBox decides whether a picture is made from it (2026-12-15: "The toggle in the UI for
Bbox is just to tell the model to create an image using Bbox or to not create an image using
Bbox"). With BBox on and a macro named that takes a layout, the layout keeps from each picture
what your message asks for -- the arrangement of one, the character of another -- and that
macro runs it as written (*ran from the layout deep vision wrote*); with none named, the model
is first asked, in a fixed JSON form, whether your message asks for a picture to be made and
with which of your macros that take a layout (*Deep vision: choosing a macro…*; "When I use
layout, I'm often intending to make an image right away"), and may choose none. With BBox off
nothing is made from it. You never see the looks, and the
reply's slot is not saved with them; once the reply is shown the model writes what each look showed into the picture's note, and
a later prompt has it with your message while that picture is in play (*Notes only while their
picture is in play*, above), or when the model looks its notes up. The status line says *Deep vision: zooming
in…* and the like.

**Enhanced deep vision** (2026-12-18: "I want to give the LLM more context for images, that
it can store, and utilize when creating normal or bbox prompts"; docs/30). One switch for
every Conversation+ thread, in the room's ⚙ Settings, **off** until you turn it on; off,
`@deepvision` is exactly as above. **Set up** beside it is one press ("id like a one click
setup for these new tools in settings"): it downloads OpenVINO, NumPy and three models (a
person detector, RTMPose-m for the body and Depth Anything V2 Small, about 330 MB, once,
from Hugging Face and, for the first two, OpenMMLab's own server when Hugging Face cannot
be reached), checks every file and that they run on this machine, then turns the switch
on, with a progress bar Settings can be closed under; the switch pressed before then is
the same press. A failure says why in words, and pressed again it fetches only what it
lacked. On, every `@deepvision` and `.layout` first works out each person's pose (head
direction, body, arms and legs, numbered left to right, left and right the person's own;
the four largest in the note and the rest named there; with depth, each person's **depth
by part** -- the head, the torso and each arm's and leg's two segments, which end of a
segment is nearer (*hand end nearer*), and the nearest and farthest of them -- worked out
for the note each time it is written and never kept in the sidecar)
and the picture's depth as a map of regions covering the whole frame, on the Intel GPU, or
on the processor while the language model is on the Intel GPU or a model will not run
there; both are kept in the picture's note as findings, so a later normal or BBox
prompt has them while the picture is in play, and `.layout`'s character boxes come from the people found -- each
person's box, and the boxes of their head, body, arms and legs measured from their pose
(the head round the face, the body from the shoulders to the hips, each arm and leg along
its joints and on past the wrist for the hand and the ankle for the foot), the model writing
only what is in them and boxing itself a part the pose could not see.
`@deepvision.pose`, `.depth` and `.spatial` (the last adds each person in 3D) bring a picture's note up to date and are answered from it with nothing asked first.
`@deepvision.rotate`, and only that ("i don't want the LLM to call it always, or call it by
mistake"), gives a person of the picture a new pose in 3D: the model says the whole pose once
-- which way they face, how they lean, the head, each arm and leg, the camera -- the skeleton
is worked out here, and the answer or the prompt it writes is held to what came out. Later
prompts and layouts in that thread have it until `@deepvision.pose` brings back the
picture's own; `@deepvision.rotate @deepvision.layout` does one, then the other. It needs a
picture with a person in it. **Depth map detail** (Compact by default, Standard
or Detailed) is how much of the map goes in a note. Everything spatial is kept beside the
notes (`<LLM data root>/spatial/`), the raw depth too; a newer pose or map supersedes the
older one in that thread's note. **Spatial** on a row of **Picture notes** shows it: the
pose over the picture, the depth, the map as SVG (Export SVG), the raw numbers, the 3D
skeleton turned by a drag, every candidate with Compare and **Make active** (the note gets it
with the next reply in a thread that shows the picture), and retries at other settings, ×1,
×5 or ×10, with Cancel. Off, the findings stay in the notes but no prompt carries them, and
the Spatial view only shows.

How long it takes (2026-12-18, "Deep vision seems slow for now, very slow"). The Intel GPU
compiles each model the first time it is used, which took 30 to 50 seconds a model on the
user's machine. Until a model is ready there, the processor answers in its place,
usually in a second or so, while the GPU compiles in the background; the next look uses
the GPU. Depth is worked out at nine fixed shapes, so the GPU compiles each shape once
and keeps it for the next session:

- square;
- 4:3 and 3:2;
- 16:9 and 21:9;
- the same four on their side.

Each picture is fitted into the nearest shape, and the answer is cut back to the
picture. Whether a model's answers on the GPU match the processor's is checked once and
remembered. A model that did not match runs on the processor from then on, without
compiling again. The language model loads while the pose and depth are worked out, and
the reply carries on from where the deep look left the conversation, so it does not read
the conversation again ([docs/30](docs/30-spatial.md), *As built*).

A picture that has been sent is **kept**, and kept where you can find it:

```
<LLM data root>/chat-images/<character>/<content hash>.jpg
```

It is the same JPEG the model was shown — no larger than 640 pixels on its
longer side, its shape kept, never enlarged — so a thread reopened next month
shows exactly what was sent, inline, at a readable size, in the message it
belongs to. That cap holds on every path to the model: a picture stored before
it existed, or put into the folder by hand, is sized on the way out and the
file on disk is left as it is. Content-addressed inside the character's folder, so the same picture
attached twice is one file and a branch shares its parent's pictures rather than
copying them.

Nothing in the extension deletes from that folder. A picture can be reachable
from several threads and from several branches of one thread, so no thread knows
whether it is the last one holding it — and a tidy-up that guessed wrong would
take away part of a conversation. The folder is yours: open it, look through it,
and delete whatever you like. A thread whose picture has been deleted says so
where the picture was, rather than quietly reading as though there had never
been one.

Chats written before there was a folder carried their pictures inside the chat
file. Those are moved out the first time the thread is opened — once, per
thread, without being asked — and the chat file gets smaller by however much
base64 it was carrying.

**What the model is shown.** Every picture stays in the thread, and each thread
chooses which of them the model is shown (2026-12-06): **Pictures the model
sees** on the Conversation pop-up's first screen, and **⋯ → Pictures ›** in the
Forge Assistant's panel, beside Auto Attach — **The last one** or **Every one**.
A thread that has not chosen follows **Setup → Advanced → Show the model every
picture in the conversation**, which is off, so the last one; a branch takes its
thread's choice with it.

*The last one* is the newest picture in the conversation, shown with every
message until a newer one comes. An older picture's message goes on the wire as
its text under a note that a picture was there (`[image: name.jpg]`), and is
never decoded for it. One still is what a conversation is usually about, and it
is what keeps llama.cpp's prompt cache useful — a new picture rewrites only the
previous picture's message, which is recent, so everything before it is resumed
from the cache rather than read again. *Every one* sends every picture in the
window as a still, the way it was before: each costs about 300 tokens of the
context, so a thread full of pictures keeps fewer turns for them, and nothing is
ever taken off a message, so the cache holds either way. From one log, the old
rule — every new picture taking the still off the *oldest* picture — read a
prompt of five thousand tokens from its first token on every turn, which on an
Intel GPU reading 25 to 50 tokens a second was three minutes of *Replying…*
before a word appeared. What the rule costs is the older pictures being
described to the model rather than seen by it. How much of a long conversation
is sent is the next section's.

**What goes with your next message.** A picture the model is still shown goes
with your next message whether or not you attach anything — which, unseen, read
as a picture attached by mistake (2026-12-06: "the next message has it already
attached, but its no visible in the UI"). So the row under the message box says
so in a few quiet words, between the paperclip and the microphone: *Last picture
included* under *The last one*, *All 17 previous pictures included* under *Every
one*, and the count alone where the row has no room for the words, as on a
phone with a picture attached (2026-12-07: "Images that are previous in the
conversation dont need that wide strip line. Maybe a very subtle hint somewhere
that says "All previous images included""). A press on the words opens the
Conversation pop-up at its top with the pictures' card in view, kept there
while the pop-up draws its cards and left alone once you scroll it: the choice,
and **Stop showing**, which puts the pictures sent so far **out of view** — from
then on the model is not shown them, their messages go as text, as an older
picture's always did, and a picture sent afterwards is shown as usual. Under the
choice the pop-up says how many earlier pictures are out of view, with **Show
again**. A picture of your own waiting in the composer is the newest, so under
*The last one* it takes the shown picture's place and the words step aside until
it is sent; under *Every one* both go, and the words stay. The Forge Assistant's
panel says the same in its toolbar, before Send, and a press there opens **⋯ →
Pictures**, which has Stop showing and Show again too. In the panel, what **Auto
Attach** will take is shown over the draft before Send — *Auto Attach · from
txt2img · goes with Send* — with a ✕ that leaves that picture out until the
gallery shows another. A reply in a thread with pictures writes one line in
`model_chain.log` saying how many of them went with it, under which choice, and
where any held back under *Every one* were — out of view, before the window's
front, or not found in the attachments folder (*LLM conversation reply — 3 of
the thread's 5 pictures sent (every one); 2 out of view*). Counts only, nothing
of the pictures or the words. It is the first thing to read when a model says it
sees fewer pictures than it should: a model that was sent five and answers that
it sees one is the model's answer, not the request.

**Editing.** Every message is edited the same way, yours and the character's
alike: pick it and press **Edit**, and its words are in the box you type in —
*✎ Editing* over it, in the send box's place — with the keyboard at their end,
and its picture beside the paperclip under them (2026-12-06: "I should see that
message image in the edit pop up"). Change the words, change or remove the
picture, and **Save** — or Enter, Shift+Enter being a new line; **Cancel** or
Escape leaves the message as it was. Whatever was in the send box before — words
half written, a picture waiting to go — is there again once you Save or Cancel,
and an edit ended from the keyboard gives the keyboard back to it (2026-12-07:
"lets remove that edit pop up. I noticed that the editable text shows up in the
input field anyways, so lets make it so, edits take place in the normal prompt
input field, and when done editing, whatever was in there before gets
returned"). Until then a pop-up opened over that row; the Forge Assistant's
panel still opens it (*The Forge Assistant*, below), with the picture above the
words, and a picture that is gone says so there without naming the file. It
edits the thread. Replies that came after it stay where they are and now follow a turn
that says something else, which is the point — asking "why did you say the sun
was blue" only works if the earlier question really did change. **Branch from
here** is one button along when you want the other thing.

### Video in a conversation

A model whose vision projector is Qwen3-VL's — **Qwen 3.5 and Qwen4** — reads
video, and since 2026-12-09 a conversation can send it one (asked: "enhance
conversation mode with the ability to attach video or reasonable length (maybe
need a quick trimmer option)"). The paperclip takes a video as well as a picture,
in LLM Studio and in the Forge Assistant's panel, and the studio's **Video…**
takes the one WanGP's gallery is playing (*The conversation in the studio*,
below). Either way the video opens in a **trimmer** over the page, where you
choose the part the model is shown:

- the video plays as it does anywhere, and a track under it holds the part
  chosen between two handles — drag them, or move one with the arrow keys (half
  a second, five with Shift; Home and End go to the ends);
- the part starts as the first 20 seconds, or the whole of a shorter video, and
  is one second at least and a minute at most;
- a line under the track says what it costs — *20 s · 40 frames · about 4,522
  tokens of the conversation* — worked out in the page exactly as the server
  works it out, so it is what the clip will be;
- **Use 20 s** has the part cut on the server, and **Cancel** puts the video
  away and lets go of it there.

**What the model reads.** llama.cpp reads a video two frames a second, each pair
of frames one group of the vision tower's tokens, so a part's price is its length:
a 16:9 video costs about 4,500 tokens for 20 seconds and about 11,800 for a
minute, its frames at 640 by 352 and 608 by 320 (a minute is past llama.cpp's
ceiling for a whole video, so it is read a little smaller). The server cuts the
part to exactly that — the frame nearest each half second, turned upright as a
player shows it, a non-square pixel taken in, sized as llama.cpp will size it —
and writes it as a small MJPEG clip, which is what goes to the model. A clip
shorter than a second would have a single frame, which llama.cpp reads at its
least size (96 by 64 for 16:9, nothing to see), so the shortest part is one
second.

**What the conversation shows.** The message's picture is the clip's **contact
sheet**: six of its frames three across, with a bar saying it is a video, its
length, its frames and where in the video it came from (*20 s · 40 frames ·
0:05-0:25 of 1:12*). Until it is sent, the composer says so — in LLM Studio the
chip under the box shows the sheet and the status line says *A 20 s clip (40
frames, about 4,522 tokens) of clip.mp4 is attached to the next message.*; in
the panel the chip says *20 s video · about 4,522 tokens* — with its ✕. A sent
clip is kept with the thread's pictures, the sheet as the message's picture and
the clip and its numbers beside it under the same name, so a regenerate of its
reply, or a message that names it later, sends the same clip again. One picture
or video goes with a message.

**The clock on every frame.** Every frame of a clip cut since 2026-12-09 carries
its time in the video in its top-left corner, white on a dark box, like a
camcorder's clock. llama.cpp tells the model each frame's time from the clip's
start, which is not the video's time for a part cut from the middle of it, and
the character writes down what it saw as a timeline in the video's own times
(*What the character saw*, below). The frames are sized first and stamped at the
size the model reads them.

**A video is seen once.** A video is no part of *Pictures the model sees*
(*Pictures in a conversation*, above), under either choice (2026-12-09: "Video
takes up more space, I never want it to be apart of that list of everything or
even last... Once a video is generated, the only way for the model to see it
should be with the @media tool"). The model is shown a clip with the message it
is attached to and with that message's reply — written, regenerated, continued or
sent again — and after that only when a message names it (*@media, @image and
@video*, below). From the next message on, the message carries what the
character wrote down about the video when it watched it, or a line saying a video
was there when nothing was written; the clip stays on disk with the thread. So a
thread with a few videos costs its context a few hundred words for each rather
than four thousand tokens, and every prompt the thread builds says the same about
them, which keeps llama-server's cache. The meter counts the clip while it waits
for its reply and the words after. A model shown no pictures at all is never
sent one: a video attached for it is refused at Send, in a sentence saying why —
but a video its character has already described goes as the description, which
any model reads. An edit keeps a message's video; LLM Studio's edit row offers
pictures only.

**A model that reads pictures but not video** is sent a clip as its frames
(2026-12-10: "wan2gp video file was not read! I think we need a converter to
convert first so that we can allow the LLM to read images"). So is one whose
llama-server has no ffmpeg, and one whose llama-server could not read a video:
such a failure, before anything of the reply has come, is sent again at once as
frames, and that model's clips go as frames until Forge starts again, which the
log says once. The frames are the clip's own — every one of a clip of ten seconds
or less, two a second, and 20 spread over a longer one, the first and the last
among them — read straight off the clip, each with its clock in the corner, after
a line telling the model what they are. They cost a picture's price each, about
6,000 tokens for 20 frames, and the trimmer says *20 frames as pictures* and that
price before the cut, with why it goes that way.

**ffmpeg.** llama-server reads a video with ffmpeg and ffprobe, which its
releases do not carry. On Windows, **Setup → Advanced → Video** offers **Install
ffmpeg (110 MB)**: one download of a pinned build (ffmpeg 8.1.2, the essentials
build for Windows x64), checked by size and SHA-256 and resumed after a drop as
every download here is; the two programs and the build's licence and readme are
kept in the LLM data folder's `runtime-ffmpeg`, and the archive is removed. A
model already running when it lands is started again once, by the first message
that carries a video, so that it can read it. Elsewhere, ffmpeg and ffprobe on
the `PATH` are used as they are, both from one folder, and the Setup says how to
install them. Without ffmpeg a clip goes as its frames (above), and the trimmer
says where to get it.

**Limits and where things wait.** A video picked from the paperclip is sent to
the server as it is, up to 1 GB, and waits there only while the trimmer is open:
the server keeps three at most, the oldest going first, and anything a closed page
left behind goes after a day. A cut clip waits under its token, as a picture does, until it is sent or
taken off. WanGP's video is read where WanGP wrote it — Mini Paint NEO finds the
file in WanGP's outputs folder by the address the gallery plays (its bridge
1.21.0) — and never copied or moved. Each cut writes one line in
`model_chain.log` with its length, frames, size and tokens, and a reply's
pictures line says how its videos went — *the video your message carries as its
clip*, *as 20 of its frames*, *2 earlier videos as what was written down about
them*; neither names a file.

**A WanGP video with its source pictures embedded is read.** WanGP's *Embed Source
Images* (its Outputs settings, on by default) writes the pictures a video was made from
into an MP4's metadata as their own bytes, and PyAV, which reads every video here, decoded
every metadata value as text when it opened a file: every such video was refused as
*That file is not a video this machine can read*, and `@object.info.attach` found no
settings in it (2026-12-14). A value that is not text is now read past
(`mc_llm_video.open_to_read`), wherever a video is opened. A video that still cannot be
read writes why in `model_chain.log` -- the error's kind and its words, with anything
quoted in them, a file's name or a path, left out (`mc_llm_video.why`).

### @media, @image and @video

Every picture and video in a thread has a number, in the order it came in:
`@image.1`, `@image.2`, … and, counted on their own, `@video.1`, `@video.2`, … —
yours, and in a Conversation+ thread what its macros made. A number is kept for
the thread's life, and a branch keeps its thread's numbers.

Type **@media** in a Conversation+ thread's message box — Conversation+'s room, or the
Forge Assistant's panel or the WanGP studio on such a thread — and a list opens
over the box with the thread's pictures and videos, the oldest at the top and the
newest at the bottom, next to the box (2026-12-10: "its should be newest on bottom,
oldest on top"), and under the newest those this thread's last 50 messages named most,
the most named at the very bottom, where the list opens (see *The @ list's history*).
LLM Studio's own send box has no @ list, and in a thread that is not Conversation+'s
`@image.N`, `@video.N` and every other @ name are words (2026-12-15: "I actually don't
want any of these tools to be available to the normal conversation mode. That @ symbol
to open up a tool is intended to only be used in the conversation+ mode"). Each has its
picture — a video's first frame, with ▶ over it (2026-12-10: "can we get first
frames as the thumb on @video so i can see what?") — its name and what it is: *Your picture*, *Your video · 20 s, 0:00–0:20 ·
described*, *Made by @krea.cat* (2026-12-09: "something like @media where I can
see a list of media, that way I can choose to insert media from the current
conversation as apart of current reply"). **@image** lists the pictures alone and
**@video** the videos alone, and a number begun after the dot narrows the list,
which then opens on the newest of those. ↑ moves to the older and ↓ to the newer.
The list is asked for when it opens and kept for four seconds; nothing is held
open.

**List** and **Grid**, at the list's head, choose how it is drawn, and the browser
keeps the choice (2026-12-10: "option to not only list view, but gallery thumbs
with scrubber style we talk about"). The list is a row each, with what each one
is. The grid is the pictures alone, square, as many to a row as fit — four in the
panel — each name under its picture and what it is when the mouse rests on it; ←
and → move a picture and ↑ and ↓ a row, those keys the grid's while it is open.
While the grid holds more than it shows, a scrubber runs down its right side, as
the Clipboard's does along its strip: the handle is as tall as the share in view
and sits where the view is, a drag on it moves the grid and says which pictures
are in view while it is held — *12–20 of 30* — and a press on the rail takes the
handle there.

Several can be chosen in one go (2026-12-10: "I can upload multiple by attach, or
@image to select from gallery"). A press on a row, or Enter, puts its name in the
message and leaves the list open, the row ticked — in the grid, a tick and a ring
on the picture — and the next one chosen goes after it; a second press on a ticked
row takes its name back out. Enter on a ticked row, Tab (which puts in the row it
is on first), Escape, a tap outside, or typing on puts the list away, and opened
again it ticks what the message already names. An Enter taken by the list never
sends the message. A described video's row has **Watch again**, which puts in
`@video.N.again` — on a video already named, it makes that name `.again`, and on
one named so, it takes the name back out.

A message that names a picture is sent **with it**, as though it were attached
again: every picture it names, in order, after the ones it carries of its own, up
to eight (2026-12-10: "I can upload multiple by attach, or @image to select from
gallery"). `@image.3` is that picture. A video goes alone: a message with nothing of
its own whose first name is a video is sent with that video, and a video named
after anything else stays words. `@video.2` is that video — shown to the model, or what the character wrote down about it when it
has — and `@video.2.again` has it **watched again**, and written down again, over
what was written (2026-12-09: "some sort of operation that I could do in line
that says reanalyze this rather than using the existing description"). A video a
macro made is cut when it is first named, its first 20 seconds or the whole of a
shorter one, and kept with the thread's pictures under the same number. A name
the thread has not given is refused at Send: *There is no @video.7 in this
conversation. Type @video to choose one.* `@media` is the conversation's word,
as `@image` and `@video` are, so no macro may be called `media`, and a macro saved
under that name before is never what `@media` names.

**`@image.N.info` and `@video.N.info`** send how a picture or video was made, and
never the picture or video itself (2026-12-14: "i want the LLM to read a videos
prompt and settings ... i dont want it to analyze the video frames, just its
content"; "Do we have a @image.N.info as well, so the image is not reread? I'd like
that for consistency"). In a Conversation+ thread it reads the settings as
`@object.info.attach` does: for what a macro made, from its file — a Forge
picture's infotext, the settings WanGP wrote into a video — and for what you
attached, from what it carried when you attached it. The model is told its prompt,
and gets a macro of the rest for the thread, `object.info.image.3` or
`object.info.video.2`, so "create `@video.2.info` again but with a new camera angle"
runs its model, size, LoRAs and every other setting with a new prompt; a setting
goes to the model only when the message asks about it, and each run draws a new
seed unless kept. A WanGP video made with *Embed Source Images* on keeps the
pictures it was made from — its first frame, last frame and references, read from
the MP4's tags or an MKV's attachments, and for a video you attached, kept beside
its settings when it is cut — and each is kept as a picture of the thread with a
number of its own, which the model is told (*its first frame @image.12*) and can
name in a call, `first="@image.12"`; it is not shown them unless they are named. A
row of the @ list has **Info**, which puts in `@image.N.info` and takes it back out.
A picture or video that holds no settings is refused at Send in a sentence that
says so, and one whose file is gone as no longer on disk; plain `@image.N` and
`@video.N` are unchanged.

### What the character saw

After a reply that watched a video, the character is asked, in the same
conversation and under its own system prompt, to write down what it saw: a
timeline, a line for each moment that matters, starting with its time in the
video — *0:21 the dog drops the ball* — and saying who and what is there, what
moves, what the camera does, the colours and any words on screen, from two frames
a second and no sound. It is the character's account, in its words (2026-12-09:
"if I have a character and I make that character really stupid ... I would expect
that description to be just as stupid as that character"). The question goes
after the reply on the reply's own wire, so llama-server reads only the question —
the video is already in its cache — and the status line says *Describing the
video…* while it is written; Stop ends it, and it gives up after three minutes.
Then the conversation is read again in the background as the next message will
begin it, with the description in the video's place, so that message does not
wait for the read.

What is written down is kept in a **library** in the LLM data folder,
`video-descriptions`: one text file a description, named for the character, the
video and an id, which can be read and changed outside Forge; its clip's contact
sheet beside it; and an index of who wrote what, when, with which model and of
which part. A description belongs to **a part of a video and a character**. The
video is known by its bytes, so the same file uploaded again, found in WanGP's
folder or attached in another thread is the same video, and another part of it
is another. Another character shown it watches it and writes its own. A video
attached again whose part its character has described is sent as the description;
the trimmer says so — *Already described by Ada: what was written down is sent in
the video's place.* — with a **Watch it again** switch that has it watched and
written down again instead.

Under the reply, **What Ada saw · 0:00–0:20** is drawn folded shut, in LLM Studio,
the Forge Assistant's panel and the studio alike, and opens on the timeline with
**Edit**, on the pop-over, after which it is marked *edited*, and **Delete**,
which takes two presses. Deleted, the video is watched again the next time it is
attached or named. **More → Video descriptions** in the Conversation pop-up, and
**Video descriptions…** at the foot of the @media list, open the whole library on
the pop-over: every description with its picture, its character, its part, when
and with which model it was written, the start of its words, Edit and Delete, and
a choice of character. Nothing in the log carries a description's words or a
video's name: a line says one was kept, written again, edited or deleted, and how
many words it has.

### The context window

A conversation is sent to the model inside its context — 8,192 tokens a
conversation on the managed profiles — and a long one is more than that, so
only its latest messages are sent: its **window**. llama-server keeps what it
has read of a conversation and reads only what is new, as long as the prompt
still begins the way the one it read did; the moment the window's first message
changes, everything after the system prompt is read again. On the Intel Arc,
at about 100 tokens a second, that was 33 seconds before the first word of a
3,300-token window — and with the old rule (the front moved a quarter of an
estimated window at a time, and a thread of 2,000-character replies moved it
every second message or so) it was most messages of a long thread.

- **How full it is** is shown at the right end of the status line, in LLM
  Studio and in the Forge Assistant's panel alike: quiet numbers, *4,401 /
  8,192* — what the next message is added to, out of the context — with *≈* in
  front while no server is running to count it exactly. They take the accent
  colour within a tenth of where the window has to move by itself, the error
  colour past it, and pulse while the thread is compacted. Hover for the whole
  reading (how many messages are sent, the summary, the room kept for a reply);
  press it for the Context controls below.
- **The window stays where it is.** Its start is kept beside the thread
  (`window.json` under the LLM data root, never in the thread's own file), so
  message after message — and a Regenerate, an edit near the end, a restart —
  sends the window the cache holds. It moves only when the next message would
  not fit, and then far enough that the window is three quarters of the room, so
  it does not move again for several messages. It never moves into the last
  exchange.
- **It moves after a reply, not before your message.** When the reply just
  saved leaves too little room for your next message (twice your longest recent
  message, at least 192 tokens), the window moves at once and the conversation
  is read again in the background under it — *Updating cache…* on the status
  line, while the reply is read aloud — so your message reads only itself. If
  you send it while that read is still going, it waits for the rest of it,
  never longer than it would have waited before. It needs a running server.
- **It counts everything a message carries** (2026-12-24). In a Conversation+
  thread a message brings the how-to-prompt guide of each macro it names, or
  whose pictures are in play, BBox's rules, and the notes in play: often five
  thousand tokens. The window makes room for them before the prompt is built,
  after a reply as well as at Send, and for a re-rolled prompt's. Its step is
  then a quarter of what is left beside them.
- **It is counted in the model's own tokens**: a running llama-server is asked
  (`/tokenize`, and `/apply-template` for a whole request), where the old rule
  guessed 3.2 characters a token — about a fifth short of the room on a thread
  that runs at four. Without a server the thread's own measured characters a
  token is used.
- **The room kept for a reply** follows the thread's replies: a quarter more than
  the longest of its last five, at least 256 tokens, never more than the
  thread's Reply tokens (512 for a thread with none yet, Oobabooga's default). A
  thread whose replies run 500 tokens no longer keeps two or three thousand for
  one; a reply much longer than any recent one, in a full window, can be cut
  short, and Continue carries it on.

**Context controls** — **Context window**, under the Conversation pop-up's
**More** in LLM Studio, and **More → Context** in the panel's ⋯ menu; a press on
the numbers opens either. Both say how full the context is and act between whole messages,
never inside one, and never into the last exchange. They write nothing in the
thread, and the thread is read again in the background after each, so the next
message reads only itself.

- **Keep the latest** (tokens) — how much of the conversation to keep as it is;
  it starts at three fifths of the context.
- **Trim** sends the latest messages that fit in that many tokens and leaves the
  older ones out. It can bring older ones back, too, when you keep more than is
  sent now.
- **Compact** has the model write a summary of what the window sends before the
  messages kept — the thread's earlier summary folded in, so the new one covers
  everything it did — in about **Summary length** tokens, and sends it after the
  system prompt (under *[What happened earlier in this conversation]*, before
  the thread's emotion) in place of those messages. It is written in the
  thread's own frame, which is what llama-server already holds, so only the
  request for it is read before it writes; at a cool temperature and none of the
  thread's own sampling. While it is written the status line says how far it
  has got, a message in the thread is refused with a sentence, and **Cancel
  compacting** stops it. A thread edited under it keeps nothing. The summary is
  never in the transcript; Context window and the Context submenu show it. Messages the
  window had already left behind before a compaction are not read back for it.
- **Clear** forgets the summary and the start: the thread sends its newest
  messages that fit again.

Every message stays in the thread, sent or not, trimmed or summarized. A
deleted message before the window keeps it on the same messages; **Delete from
here** back into what a summary covers forgets the summary; a branch keeps the
window and the summary of what it has.

### Injection

Words a thread's replies lean towards, and a push applied inside the model's
layers: **Injection**, under the Conversation pop-up's **More** in LLM Studio,
and **More → Injection** in the panel's ⋯ menu. Its row says what is in force
(*3 words · odds and prompt · vector*).

**Words** are the thread's own, kept beside it (`injection.json` under the LLM
data root, never in its file) and kept by a branch. One a line — commas part a
line too — each with a strength after it if it wants one other than **+2**:
`rain +3`, `tapestry -4`, `delve ban`. A strength needs its sign, a `:` or an
`=` before it, so `Route 66` is a phrase. Sixty-four words at most. **Save
words** keeps the box; each switch below keeps the box with it, so nothing
typed is lost to a press. Two ways they steer, either or both:

- **Weigh the odds** (on unless turned off) — llama-server's own `logit_bias`,
  sent with every reply in the thread. Each time the model picks its next word a
  listed word's chances go up by its strength — about 2.7 times as likely at +1,
  7 times at +2, 20 times at +3 — or down for a negative one, and a banned word
  is never picked. The model never reads the list: once a nudged word is out, it
  carries on from it as if it had meant to say it. Nothing in the prompt
  changes, so nothing is read again. It works on the model's tokens rather than
  words: each word is sent as written and with a capital, after a space (and
  without the space too for a word made rarer or banned, which catches it at the
  start of a line or after an asterisk). A word the model's tokenizer splits
  into pieces has its first piece changed alone — the list says so beside the
  word, because that piece starts other words too. Short, common words that are
  one piece behave best; too much strength puts a word in odd places, and the
  thread's presence or repetition penalties push a word back down once used.
- **Tell the model** (off unless turned on) — a note at the end of the thread's
  system prompt, after any summary and before its emotion (*[Word choice]* —
  the words to use where they fit, the words to avoid), in every request in the
  thread. The model reads it, so it uses the words where they make sense. The
  conversation is read again under a changed note in the background at once,
  as after a change of emotion.

The list says how each word reads against the running model's tokenizer, and
that it will once the model runs.

**Control vector** — the language model's, not the thread's: one direction per
layer, added to the model's hidden state for everything it reads and writes,
made from pairs of prompts that differ in one thing (happy against sad, terse
against wordy). It pushes every reply on that model — every conversation, and
every prompt it writes for the image side and Mini Paint NEO — without a word
in the prompt. A vector is made for one model by llama.cpp's
`llama-cvector-generator`, which none of llama.cpp's Windows release archives
include (it is built only with the backends linked in, and every release links
them dynamically), so a vector is made elsewhere, for the same model, and added
with **Add a vector file…** (LLM Studio) or put in the `control_vectors` folder
of the LLM data root. Each is checked against the model: a vector is one
model's, by its width and its layers, and one that does not fit is listed as
not fitting and cannot be chosen. **Strength** (−8 to 8; a vector from the
generator is one unit long at each layer, and a negative strength pushes the
other way), **From layer** and **To layer** (LLM Studio; by default from about a
third of the way in to the last, as llama.cpp advises), then **Apply**: kept
for the model by its file name, and the model is started again with it as soon
as nothing is being written — every conversation is read in full at its next
message. llama-server is given a copy written with the strength and the layers
taken in (`--control-vector`), because `--control-vector-scaled` takes
`FILE:STRENGTH` and a Windows path's drive already has a colon. A vector
llama-server will not start with is set aside and the model started without
it; the section says so until it is chosen again. A saved prompt cache is kept
to the vector it was saved under.

### Who said what

Every message carries a face: yours on the right of your messages, the
character's on the left of its replies. Set them in the Conversation pop-up —
the character editor's **Picture** and the **You** screen — any image; it is copied, sized down and kept beside the thing it belongs to,
so the character's picture goes next to its file exactly where oobabooga keeps
one. A `.png` character card imported with a picture already has its face.

Whoever has not chosen one gets a drawn stand-in — a letter on a coloured disc,
with the colour taken from the name so two characters are told apart at a
glance. The two sides of one conversation are drawn half a colour wheel apart,
so yours and the character's can never come out the same shade. The letter is
drawn at its size and centred on its own ink, and fills its circle. Until
2026-12-06 no face loaded at all: each one's address had lost its leading slash,
so the browser drew Gradio's alternative text in its place — "bot avatar" cut to
the circle, the "bc" beside every reply. Faces drawn by an earlier build are
drawn again, once.

The bubbles say it a second way, for a reader who has scrolled past the face or
whose thread is one long reply, as a messaging app's do: rounded, with the
corner at the speaker's own side tucked in, and yours a fill of its own — a step
from the page towards its ink — with an edge in the theme's accent, the reply
on the page's neutral surface. Never a wash taken from the accent: a fill strong
enough to be the loudest thing on the page would be, and the transcript's job is
to be read.

The Forge Assistant's panel draws its conversation the same way since
2026-12-07 ("i want updated UI for the fly out that matches the new conversation
view"): the same bubbles, their tucked corners, yours with its fill and its edge
in the accent; a tapped message ringed in the accent; the send box a rounded
field never typed under 16 pixels, and the buttons in the row under it round;
and the status line quiet — the page's subdued colour while it only says how things stand, in
full while a reply is being written, and a warning or an error in its own
colour. The panel draws no faces: what it is sent about a conversation carries
no place on this machine, a face's included, and its bubbles say who is talking.

### How a message is drawn

LLM Studio's transcript and the Forge Assistant's panel draw a message the same
way, yours and the character's alike: **Markdown** — headings, bold and
italics, numbered, bulleted, nested and task lists, tables with their column
alignment, block quotes, rules, `~~strikethrough~~`, code spans and code blocks,
links — **math**, and **quotations**. What is saved is never touched: the thread
keeps exactly what was written, and the model reads its own words back unchanged
(its prompt cache depends on it). Only the copy on screen is drawn.

**Math** is typeset by KaTeX, wherever it is written as:

- `$…$` and `\(…\)` — in the line, as Gemma writes `$\rightarrow$`, `$x^2$`
  or `$25^\circ$C`;
- `$$…$$` and `\[…\]` — displayed on a line of its own;
- an environment that stands on its own — `\begin{align}…\end{align}`,
  `equation`, `gather`, `pmatrix`, `bmatrix`, `cases` and the rest KaTeX knows.

A single `$` follows Pandoc's rule, which is what keeps money out of it: the
opening `$` has no space after it, the closing one no space before it and no
digit after it, and nothing comes between them but the formula, on one line. So
`It costs $5 and $10`, `$1,000-$2,000` and `($5) vs ($6)` stay money, and `\$`
is always a dollar sign. Nothing in code is math, and no formula crosses a blank
line. A formula wider than the bubble scrolls inside it. **Copy** and **Send to
Voice Box** give a typeset formula back as the TeX it was written in, between
dollars.

**Quotations** — `"…"`, `“…”`, `„…“`, `«…»`, `「…」` and `『…』` — are coloured
the way Oobabooga colours them, the quote marks kept: blue by day, amber at
night (Gradio's own `--color-blue-600` and `--color-orange-300`, so a theme can
change them). A quotation is on one line and has words in it; it is never in
code, in a formula, in a link's address or in a tag; `5" tall` is a measurement
and `"word"s` is not a quotation; quotations do not nest, the outer one is the
one coloured. A selection copied from either view gives the quotation's marks
once: until 2026-11-06 LibreWolf (any Gecko browser) copied `"Hello"` as
`""Hello""`, because a quotation was drawn as an HTML `<q>` and Gecko's
plain-text copy writes a mark at each end of one; it is a plain span now.

**One tilde is a tilde**: `3~4 hours and 5~6 days` reads as written, and only
`~~two~~` strikes through (Gradio's own Markdown struck out whatever lay between
two single tildes).

In LLM Studio this is Gradio's own Chatbot doing the drawing, given the message
with its math between two pairs of invisible characters it is told are its LaTeX
delimiters, so it is the KaTeX Gradio bundles (0.16.10) that typesets it; a `$`
is never a delimiter to it, which is why money is safe there too. The panel
draws its own HTML and typesets with the same version of KaTeX, kept in this
extension (`vendor/katex`, MIT) and fetched from `/model-chain/katex/0.16.10/`
only when a message in the panel first holds math — a page with none fetches
nothing. Until it has arrived, or if it cannot, each formula is shown as it was
written, in a quiet monospace. In the panel a picture in a reply is a link to
it (nothing in a reply makes the page fetch anything), the few inline tags a
model writes bare — `<br>`, `<b>`, `<i>`, `<u>`, `<sup>`, `<sub>`, `<mark>`,
`<kbd>` and their like — are drawn, any other HTML is shown as text, and
entities such as `&rarr;` are their characters.

### Reading and typing

2026-12-06: "this page needs to work more like imessage / other mobile message
apps ... my big problem right now is font size and text editing, because its so
small right now."

**Text size.** **Aa** on the Conversation tab's header opens two sliders under
it — **Messages**, the words of every message, and **Typing**, the words you
type: the send box and the box a message is edited in — each from 12 to 40
pixels, applied as it moves, with **Reset** to go back to the page's own. Escape
or a press outside puts them away. The sizes are this browser's and kept in it
(nothing is sent anywhere); the Forge Assistant's panel has its own pair, under
an **Aa** of its own in its composer's row, beside **T** — the sliders drawn in
the conversation between its messages and its send box, so both follow them as
they move, and put away by Aa again, Escape or a press anywhere else — and under
**⋯ → Text size ›**, in its Panel group, which say what they are set to. Until a
size is chosen, the Settings page's **Conversation text size** — which has
always set the panel's — sets LLM Studio's messages and boxes too; a size chosen
with Aa wins over it. A box you type in is never under 16 pixels, because a
phone zooms the whole page for a smaller one.

**The send box grows as you type.** It starts one line tall and takes a line at
a time as the words wrap, up to about a third of the workspace's height, then
scrolls inside itself — the composer stays on screen and the conversation gives
way above it. A new typing size fits the words already in the box at once.
In the panel the box grows to eight lines of its own size or about a third of
the window, whichever is less.

**Enter sends.** In the send box Enter sends and Shift+Enter starts a new line;
**Ctrl+Enter** (⌘+Enter on a Mac) sends too, from anywhere in the words. The box
a message is edited in and Start reply with's go the same way: Enter is **Save**
or **Set**, Shift+Enter a new line and Ctrl+Enter the button as well, and Escape
in the edit's box is **Cancel**. None of them reaches Forge's own Ctrl+Enter,
which would press Generate. For one day Enter was a new line in all of them and
only Ctrl+Enter sent (2026-12-07: "i never want to send by pressing enter on
this page"); it sends again since the same day, at the user's word: "Actually,
let's restore pressing enter to send. I want to undo that change". A box that
holds one line by its nature — a thread's title, an emotion's line, the search,
a character's name or yours — keeps its Enter, and none of them sends a
message. The Forge Assistant's panel has its own keys, the same: there Enter
sends and Shift+Enter starts a new line.

**The composer** (2026-12-06: "i want message input box in chat to be full
width, make a row below contain the buttons, send, microphone, attachment icon,
and images that are attached"): the box has a line of its own, the full width,
and the tools are a row under it — the paperclip and the picture it picked at
the left, then the few words about the thread's earlier pictures, the microphone
and **Send** at the right, **Stop** in Send's place while a reply is written. The
picture is as tall as the buttons, so attaching one moves nothing in the row. On
a phone too narrow for all of it, the words about the earlier pictures shrink to
their count and then go; the picture and Send stay. The panel's composer has
been laid out this way all along. Editing a message in the tab borrows the
composer's place in the same shape — *✎ Editing* over the box, the paperclip and
the message's picture at the left, **Cancel** and **Save** at the right — and
since 2026-12-07 that row is where the message is edited, with nothing drawn over
it (*Editing*, under *Pictures in a conversation*).

### The Conversation pop-up

Everything about the conversation is behind one button on its header,
**Conversation** (since 2026-11-06: "make these all just one "Conversation"
button"; until then Threads, Character, Emotion, Start with, You and Voice
were six chips, each opening a menu of its own). A small dot on the button says
this thread has an emotion or a start set.

Since 2026-12-05 the pop-up shows **one screen at a time** (the user: "the views
are hard to navigate ... top layer to nest: new thread, system prompt,
character, generation settings that are simple not the complicated ones like
repeat and penalty"). Until then it was one long list of folded sections. The
simple things are on the top screen, and everything else is one step in:

- The button opens the **top** screen, titled *Conversation*. Its **‹ Chat**
  closes the pop-up.
- Every other screen is a step in. Its **‹** steps back and says where to:
  *‹ Conversation*, *‹ Threads*, *‹ Talking to*, *‹ Defaults*, *‹ More*.
- A tap outside the pop-up closes it from any screen, and the button opens it
  at the top again.
- A step in starts at the top of its screen, and a step back finds the screen
  scrolled where you left it. Moving between screens asks nothing of the server.

The top screen, in order:

| | |
| --- | --- |
| **Thread** | The open thread's title, how many messages it has and when it was last written to, its star (*Favourite threads*, below), and a pencil to rename it. **+ New thread** starts a new thread with the character. **All threads ›** steps in to every thread. |
| **System prompt** | Which prompt is in force (the character's override, or the default built from its Context and your persona), how it begins, and what this thread adds to it, such as an emotion or injected words. **Edit…** opens the full-window system prompt editor (below). |
| **Talking to** | The character, with a step in to every character. **Edit <name>** and **+ New character** open the character editor. |
| **Generation** | This thread's Thinking (Qwen4 only), Temperature, Top-p, Top-k, Min-p and Reply length, with **More settings ›** and **Defaults…**. See *Generation settings*, below. |
| **More ›** | Emotion, Start reply with, Context window, Injection, Voice and You. Each row says what is in force and steps in to its section, which works as it did before. Last, **Video descriptions**, which opens what each character wrote down about the videos it was shown (*What the character saw*, above). |

**All threads** has the search box, then **Favourites** (every character's
starred threads, shown once one is starred), then the character's threads with
their stars, the open one marked. Tap a thread to open it: the pop-up goes back
to the top, with that thread on its card. **+ New thread** does the same with a
new one. Under the list, **Delete “<title>”…** asks before it deletes, with
**Keep** and **Delete**.

**Talking to** lists every character, the one in use marked. Tap one to talk to
it: its first thread as listed opens, starred first, then the most recently used.
Below the list are **+ New character**, **Import a character card…** (a `.yaml`,
`.json`, or a `.png` V2/V3 card with its JSON inside) and **Reload character
files**.

A press on the context meter at the status line's right end opens *Context
window*, with **‹ More** behind it.

Long texts open in the large box of the pop-over that the gear on Forge's
prompt boxes opens (*The pop-over and the gear*, under *LoRA Viewer*): a
character's Greeting and Context, Injection's words, and You's About you. All
four share one text size, which the pop-over keeps. On a page without the
pop-over, the boxes are typed into where they are.

Every screen is drawn again from what is saved each time it is shown. The
pop-up stays where you scrolled it while you use what is in it (a slider, a
box, a switch, an emotion, a star), while the answer is on its way, however
slow the connection, and while the answer is drawn. Only a step in or back
moves it.

### Characters

**Edit <name>** and **+ New character** on the top screen, and **+ New
character** under *Talking to*, step in to the character editor. It is titled
with the character's name, or *New character*:

| | |
| --- | --- |
| **Picture · Name** | One row. The picture lives beside the character file as `<name>.png`; a card imported with one keeps it. |
| **Greeting** · **Context** | Rows that open the large box. Context is who the character is, and is shown to the model before the first line. |
| **System prompt** | For a saved character, a row saying whether it has an override or the prompt built from its Context and your persona. It opens the full-window system prompt editor (below). |
| **Voice** | Which voice reads the character aloud, and its own delivery if it has one. |
| **Cancel** / **Save character** | Save edits an existing character, and creates a new one (the button then reads **Create character**). Creating over a name already taken is refused. Changing the name renames the character, picture included. Cancel steps back and saves nothing. |
| **Delete <name>…** | Asks first, with **Keep** and **Delete**. The character file and its picture go; its threads stay on disk. |

**Save character no longer writes a system prompt** (since 2026-12-05: "there
is already a full page system prompt editor, can you make sure we reuse that
whenever we want to edit? i tried to make it a common component"). The
full-window editor below is the one place a system prompt changes. Until then
the character editor had its own override box and **Copy into override**, so a
prompt could be changed in two places and the editor had to keep the two in
step.

A reply is sampled at its thread's own settings, or at the model's defaults
(*Generation settings*, below). Some character files still hold a temperature,
top-p, reply tokens or seed: the old sliders wrote them there, and an imported
card can bring them. Those values are not used, and **Save character** leaves
them in the file as they are.

#### The system prompt editor

**Edit…** on the top screen's **System prompt** card, and the character
editor's **System prompt** row, open the character in the pop-over that every
large editor here shares (*The pop-over and the gear*, under *LoRA Viewer*). It
covers 90% of the window with the page dimmed round its edge, and most of it is
the prompt, with the cursor in it. It is the same sheet, with the same buttons
in the same places, as the writers' system prompt editor. The Forge Assistant's
**⋯ → System prompt…** opens the same editor. It opens on what the character is
told now (its override if it has one, otherwise the prompt built from its
Context and your persona), and the line under the box says which:

- **Default** for Ada, built from Ada's Context and your persona. Edit it and
  save an override to replace it.
- **Override saved** for Ada. Restore default forgets it.

| | |
| --- | --- |
| **Save override** | Saves the box as the character's own system prompt (Ctrl+Enter too). It is used wherever the character is talked to, here and in the Forge Assistant. |
| **Restore default** | Forgets the override. The character goes back to the built prompt. |
| **Reload** | Reads the saved prompt again. |
| **Close** | Puts the editor away; so do the cross, a tap on the dimmed edge and Escape. |

Saving the built prompt untouched keeps no override, and neither does saving
an empty box: the character goes on following its Context and your persona.
A saved copy of today's prompt would silently stop following them. `{{char}}`
and `{{user}}` work as they do anywhere else in a character. Close, Escape, the edge and
Reload ask before an edit that has not been saved is thrown away: **Keep
editing**, **Discard** or **Save**, as the writers' editor asks. Nothing can be
saved until the prompt has been read, because an empty box saved would mean
*restore the default*. The System prompt card and the character editor's row
are drawn again whenever the editor saves or restores.

The editor is drawn above everything, focus mode included, and fills what is
actually on the screen rather than the page's layout: on a phone showing a page
wider than itself, the second is wider and taller than the glass, and an editor
sized to it had its buttons off the edge. It follows the screen as it changes,
such as a rotation or a phone's keyboard coming up, so the buttons stay in reach.

### Favourite threads

Every thread in **All threads** has a **star**, and so does the open thread's
card on the top screen. Tap it and the thread is a favourite. It is listed first
among its character's threads, and in **Favourites** at the top of *All threads*
with every other character's, so a thread with any of your characters is a tap
or two away. Tap it again to let it go (since 2026-11-06: "make it easy to
favorite an existing thread i have with one of my characters, so i can quickly
load and continue. I need a star or a pin or something to keep it at top").
Favourites are listed most recently used first; the rest of a character's
threads follow, and the search box matches the title alone. Opening a favourite
with another character chooses that character and opens that thread, not its
newest. The Forge Assistant's **⋯ → Threads** lists the starred threads first
too, with a pin drawn beside them. A star is kept beside the chats (`.pins.json`
in the character's folder), so starring rewrites no conversation and changes
nobody's order of recency. Deleting a thread takes its star with it.

A record of a deleted thread kept beside the chats is never listed as a thread.
Before 2026-11-06, every character a thread had been deleted from listed an
extra *New chat* that was that record.

### Generation settings

How a thread's replies are made is decided in two places. The **model's
defaults** are what every thread on that model starts from. A **thread's own
values** are what you change in it, and are kept for that thread across
sessions. Every setting a thread has not changed follows its model's defaults,
and follows them when they change. (Since 2026-12-05, at the user's word: "1. per
model 2. 512". Until then the defaults were LLM Studio's own for every model, a
temperature of 0.85 and 512 reply tokens.)

Every reply in the thread is made from these: Send, Regenerate, Continue, Send
again, from LLM Studio or the Forge Assistant's panel. The panel has no
generation settings of its own; its replies use the thread's.

**On the top screen**, the Generation card has the settings that change a reply
most: **Thinking** (Qwen4 only, below), **Temperature**, **Top-p**, **Top-k**,
**Min-p** and **Reply length**. The card's head names the model, and for Qwen4
whether it is thinking. A value the thread has chosen says so in its label
(*Temperature · this thread’s own*). Once the thread has any value of its own, a
bar under the card says which, with two buttons:

- **Back to defaults** forgets the thread's own values.
- **Save as defaults** makes them the model's defaults.

**More settings ›** steps in to everything else:

| Thinking (Qwen4) | |
| --- | --- |
| **Thinking length** | The most it may think before the answer starts, 4,096 to 262,144 tokens (262,144 by default). The answer has its own Reply length, and its own room in the context: see *Its room*, below. |
| **Keep earlier thinking** | On by default. Earlier replies are sent back with their thinking, so the next prompt is the one the server's cache already holds. |

| Repetition | |
| --- | --- |
| **Presence penalty** · **Frequency penalty** | 0 is off. |
| **Repeat penalty** | 1 is off. |
| **Penalty range** | How many tokens back the repeat, presence and frequency penalties look; 0 turns them off. |
| **DRY** | A switch. While it is on: its **Strength** (0.8 is a usual start), **Allowed length** (how many tokens may repeat before it starts), **Base** (how fast its penalty grows with the run) and **Range** (how many tokens back it looks; 0 turns it off). It penalises carrying on a run of words already written, more the longer the run. |

| Variety | |
| --- | --- |
| **Dynamic temperature** | 0 is off. The temperature moves this much either way, higher where the model is unsure of the next word. |
| **XTC** · **XTC threshold** | 0 is off. How often the likeliest words are taken out of the running when others are likely too (above the threshold), so the model reaches past its stock phrases. The threshold shows while XTC is on. |

| Seed | |
| --- | --- |
| **New each reply** · **Same every reply** | A new seed for every reply, or the seed in the box for every reply, which repeats a reply exactly. |

For replies that repeat themselves from one to the next, the ranges matter as
much as the strengths. llama-server reads the whole conversation into the
penalties and DRY, but looks back only **64 tokens** unless told otherwise, which
is less than one reply. So a phrase repeated from an earlier reply goes
unpenalised until **Range** (or **Penalty range**) is raised, to 2048 say.
**DRY** at 0.8 with a range like that is the usual cure. **XTC** at 0.5 with its
threshold at 0.1, and **Min-p** at 0.05 to 0.1 with **Temperature** at 1.0 to
1.2, give more varied wording.

**Defaults…** opens *Generation defaults*. Its **Model** list has the model
running and every model with saved defaults; for the model chosen it shows its
Thinking (Qwen4), the four, Reply length and **More settings ›**. A change there
is that model's default at once. **Back to recommended** puts the recommended
values back, and a line says how many of the model's defaults differ from them.

A model's defaults start at its **recommended** values:

- **Qwen4** (any file whose architecture is Qwen4's, your own included) gets its
  model card's values. Without thinking: temperature 0.7, top-p 0.8, top-k 20,
  min-p 0, presence penalty 1.5, repeat penalty 1.0. With thinking: temperature
  1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0. Replies up to 131,072
  tokens.
- **Every other model** gets the values its file recommends (`general.sampling.*`),
  else llama.cpp's own, and **8,192 reply tokens** where nothing names a length
  (512 until 2026-12-12, at the user's word: "512 tokens is, by default, is a very
  low number"; [docs/07 §75](docs/07-llm-studio.md)).

A model's saved defaults are kept in `generation-defaults.json` in the LLM data
folder, by what the model is: its architecture and name as its file states
them, else the file's name without its quantisation and shard. So a model moved
to another drive, or another size of it, keeps them.

A thread's own values are kept beside the threads (`generation.json` in the LLM
data folder), not in the conversation's own file, so changing one never makes the
other window's next message stale. A new thread (**+ New thread**, or the Forge
Assistant's **New thread**) starts with none of its own, whichever thread you
were in. A branch (Regenerate or Send again in the middle of a thread, **Branch
from here**) keeps its thread's, being the same conversation carried on.
Deleting a thread forgets them.

**A number typed into a setting's box is the number kept.** Gradio 4.40 sends a
control's change "once": while one is on its way, every later one is dropped, so
0.9 typed quickly could be kept as its first key, 0 (more often on a slow or
remote connection). Every generation setting now sends the latest value once the
last has been answered.

#### Thinking, for Qwen4

**Thinking** is Off, Low, High or Extra high, chosen per thread on the top
screen's Generation card, and shown only for a model that thinks: Qwen4. It is
**Off** for a new thread and in Qwen4's defaults (the model card's own default
is High; the user: "keep off as default").

A reply's thinking is shown **in a box of its own above its answer**, in LLM
Studio and in the Forge Assistant's panel: outlined and faintly tinted with the
accent, in quieter text than the answer, under a header that is the box's whole
top row — a chevron, *Thinking…* (breathing) while the model thinks and
*Thinking* after, and how many words it holds. A press anywhere on the header
opens or shuts it. The header is the height of a button, and a press on it is
the box's alone: it never opens the message's row of actions.

- **It stays the way you leave it.** Open, it stays open through every piece of
  the reply, its answer, the reply being saved and the conversation drawn again;
  shut, it stays shut. Until 2026-12-08 both views drew the box shut every time
  the reply was drawn again — with every piece — so the thinking could never be
  watched as it came.
- **A new reply's box starts the way you last left one**, in this browser: shut
  until you open one, then open — so the thinking of every reply after it can be
  watched as it comes — until you shut one again. A reply already written when
  the page drew it starts shut, and so does the same reply in another thread (a
  branch).
- **Its words follow the newest while the reply is written**, inside the box,
  which scrolls once it is about a third of the window tall, unless you scroll
  them up; back at their end, they follow again. A reply's thinking opened only
  after the reply was written is read from its beginning. Opened while the
  conversation follows a reply being written, the conversation stays at its
  end, so the newest thinking stays in view; anywhere else the header stays
  where it was under your finger.
- **Showing it costs nothing.** A model that thinks writes its thinking before
  its answer whether it is shown or not, and llama-server sends it to the page
  beside the answer either way; the page used to keep it folded away. Nothing
  more is generated, sent or read, so no reply is slower. (How much of earlier
  replies' thinking goes back to the model is **Keep earlier thinking**'s,
  above, unchanged.)
- **Its room.** The prompt, the thinking and the answer share one context. So
  each reply's thinking is held to what its prompt leaves, less room for the
  answer: what the thread's last replies needed, or half of what is left where
  that is more, up to Reply length. In a small context that can be very little,
  or none; the log says how long a reply may think when it is less than Thinking
  length. For longer thinking, raise the context in LLM Studio → Setup. (From
  2026-12-24: at 16,384 tokens the thinking had used up the room for the picture
  calls after it.)
- **Notes are not thought about.** A picture's note, what deep vision's looks
  showed, a video's description and a note of what a macro made are written at
  once after a reply that thought, so its pictures do not wait for them.
- **Nor are the questions beside a reply.** What **@deepvision** asks before a
  reply, and the question whether something was to be made after a reply that
  called no macro, are asked at the thread's own Thinking level and answered at
  once. The conversation is read once for them and the reply. (Until 2026-12-24
  they were asked with Thinking off, which starts the prompt differently, so a
  thread that thinks was read whole for them and whole again for what followed.)

The thinking is kept with the reply in the thread. It is never part of the
answer: copying a reply, Send to Voice Box and Voice Chat's speech read only the
answer.

Qwen4 writes the thinking level into the first line of its prompt, so a change
of a thread's Thinking (or of Keep earlier thinking) starts the conversation's
prompt differently. The conversation is read again in the background, as a
change of emotion does, and the status line says so quietly — and, once
llama-server has said, how far it has got: *Updating cache… 45% of 26,000
tokens, about 12 s left*, with a thin bar along the line's foot filled to that
share. A message sent before it is done waits for it and says the same in its
progress (*While it is working*, below).

### Conversation, per message

Tap a message in the transcript and its actions open **inside the bubble**, as
one row of icon buttons under the words — nothing opens over the transcript and
nothing is inserted between it and the composer, so neither of them moves. Tap
the message again, tap another message, press Escape or press anywhere else on
the page and the row goes away; Enter or Space opens it from the keyboard. The
row reads left to right in the order the actions get used — Edit and the ways of
asking again, then Branch; then Copy and the two VibeVoice buttons; then the two
that lose something:

| Button | Action | What it does |
| --- | --- | --- |
| ✎ | **Edit** | Rewrite it in place, at any position in the thread, yours or the character's alike — the version showing is the one changed. The picture it carries is kept, and the replies under it are left exactly as they are. |
| ↻ | **Regenerate** (a reply) | Ask for the reply again. At the end of a thread it keeps the one it had and `‹ 2/3 ›` pages between attempts, so one that came back worse is undone rather than re-rolled. In the middle of a thread it **branches**, and the thread it came from keeps every message that followed. |
| ⇢ | **Continue** (a reply) | Carry a reply on from exactly where it stopped. On the last reply in a thread that happens in place. On an earlier one it **branches** first, because continuing a reply that has messages under it would leave them answering a paragraph that no longer says what they were answering. |
| ↪ | **Send again from here** (one of yours) | Answer one of your own messages again, in a **branch**. The thread it came from keeps every message that followed — it used to delete them, which is the same thing Regenerate was fixed for and was never applied here. Your *last* message has nothing after it to keep, so that one is answered in place, in the same thread. |
| ⎇ | **Branch from here** | Copy the thread up to this message into a new one. The thread it came from is untouched. |
| ⧉ | **Copy** | The message's words, as written, onto the clipboard — just the words, not the row. The button reads ✓ for a moment. |
| a waveform | **Send to Voice Box** | Render the message with the Voice Box's setup, as it stands on that tab — its engine included. Below. |
| ▶︎ | **Play Voice Box** | Play (and pause) the render made for this message. Dark until there is one. |
| ✕ | **Delete message** | One message. |
| ⤓ | **Delete from here** | That message and everything after it. |

On a reply with more than one attempt the row also carries the version pager —
`‹ 2/3 ›` and ⊗ **Delete this version** — in the same row, where the sheet used
to show it. Every button has a name a screen reader can say, and the row is
drawn once per message and kept while a reply streams into it, so it does not
close or blink when a word arrives.

**Send to Voice Box** renders the message with the Voice Box tab's own setup —
the engine, the samples, the speakers and the configuration as they are on that
page: the message's words are the script, nothing else is changed, and the
render joins the card's queue exactly as a press of Render there would. The
Voice Box renders with whichever engine it is set to (VibeVoice or Breeze TTS
2), which has to be installed, and what the Voice Box would refuse at its own
Render — no sample for Speaker 1, a sample without its transcript for Breeze, no
card chosen, nothing to speak — is said in the row instead of sending. While the render runs the bubble's edge pulses and Play is dark; when
it lands the edge **blinks** until the audio has been played once, and **Play
Voice Box** plays it — and pauses it — in the tab. It never plays by itself.
Sending the same message again darkens Play until the new render is done, and
only the render of the **last** press is ever offered — one to one: a render
still coming back for an earlier press is left to the Voice Box's own list and
never played here. The renders are the Voice Box's: its Outputs stage lists
them as *LLM Studio · <the first words>*, lanes like any other, and each is
filed under the message it came from, so a page loaded later finds Play where
it was — steady rather than blinking, because it is not news. Playing claims
the page's audio focus, so Voice Chat and the Voice Box go quiet, and either of
them speaking pauses it.

The row is drawn in the browser, because a Gradio 4.40 chat bubble has nowhere
to put a component. Gradio draws each message as a button holding the words;
the row sits beside that button, inside the bubble, and a tap anywhere on the
words — that button included — opens it, while a link in the words stays a
link. A button names which message it is on when it is pressed,
not when the row was drawn, so deleting a message above never re-aims a button
below; the version pager and the message's key travel in a hidden marker at the
start of every bubble, written by the server. A theme that replaces Gradio's
chat DOM entirely may not show the row, and there is no second way to these
actions — the sheet that used to open over the bottom of the transcript is gone.

Regenerating in the middle of a thread makes a branch rather than deleting what
came after it. Both threads are then in **Threads**: the new one is where the
new reply is, the original still holds the reply you had *and every message
after it*, and going back to it loads the whole conversation. Only a reply at
the end of a thread — where there is nothing after it to lose — keeps its
attempts as versions on the one message.

**Edit** edits, and it is the same thing for both roles. The words in the thread
change, the thread stays where it is, and the replies that followed are still
under it — a conversation whose second turn now asks about the sun, with a reply
under it that says "blue", is a conversation you can then ask about. What was
said is what the file says was said, and the file is the only record there is.
Nothing is regenerated to match: rewriting a question does not silently spend a
GPU minute rewriting every answer below it. The editor is the *✎ Editing* row
in the composer's place: the message's words in a box drawn as the send box is
and typed at your typing size, the paperclip and the message's picture, when it
has one, **Cancel** and **Save** — Enter is Save, Shift+Enter a new line,
Ctrl/Cmd+Enter Save as well and Escape Cancel, and the keyboard is in the box,
at the end of the words, as soon as it shows. Save writes the words and the
picture back and the thread is where you left it; Cancel leaves the message as
it was. The send box is only put out of sight meanwhile, so what was in it is
there again either way, with the keyboard back in it after an edit ended from
the keys. Until 2026-12-07 a small dialog opened over that row — the same one
the Forge Assistant's Edit opens — and pressed its Save or Cancel for you: "lets
remove that edit pop up ... edits take place in the normal prompt input field,
and when done editing, whatever was in there before gets returned".

A thread that ends in one of your messages that never got a reply — a cancelled
reply, a model that failed to load — opens with that message already in the
composer, ready to send again. Never over something you were half-way through
typing: a box with anything in it is left alone, and **Edit** will still take
the message back once the box is free. A message with a picture attached stays
where it is (the picture cannot come back into the composer with it); **Send
again from here** answers that one in place.

The transcript is **docked to the bottom** while you are at the end of it, and
follows a reply as it streams. **Only a scroll you make undocks it**: scroll up
away from the bottom by any amount — the wheel, a finger, ↑, Page Up, Home or the
scrollbar — and what you are reading stays where it is while the reply carries on
below, out of view. Scroll back down to the very end (or keep pushing down once
you are there) and it is docked again. There is no "close enough to the bottom":
the end is the end, so a streaming reply cannot pull you back while you are
anywhere above it. A scroll is yours only when your own hand made it — a
finger on the transcript, a press on it (the scrollbar's thumb included, for as
long as the button is held), the wheel turned up over it, or ↑, Page Up, Home or
Shift+Space on it or with nothing focused (a keyboard's or a remote's d-pad);
every other scroll is the page's and never undocks it, however it looks. So
nothing else undocks it: typing in the composer (which fits itself to what is
typed on every key and used to nudge the transcript a few pixels up), the window
or the panel resized, a phone turned or its keyboard opened, the page zoomed
(Ctrl with the wheel, a touchpad's pinch, two fingers on a phone), a tap on a
message, a wheel turned up that scrolled nothing, a message above that grew when
its picture or formula arrived — docked, it is put back at the end every time.
While your hand is on the transcript nothing pulls it out from under you, and a
reply that arrived meanwhile is followed a moment after you let go. Coming down to
the very end docks it again whoever scrolled it there. Gradio's own Chatbot
autoscroll is switched off; this rule is the only thing that moves the transcript.
While you are away from the end, a **↓ Jump to latest** button sits over the
bottom of the transcript; it takes you to the latest message and docks you
again, and it is never there while you are at the end. A thread you open
always opens at its latest message, wherever you had scrolled to in the one
before. And when the transcript is shown again (you come back to LLM Studio's tab,
or the window or the panel changes size) while it is docked, it is put back at the
end: a reply that finished while it was hidden is on screen when you return.

The threads list, the character (chat with, edit, or create) and your persona
are behind **☰** in the header, each on its own screen, and every one of them is
an overlay: it opens over the conversation, has a way back, and leaves the
transcript exactly where it was — same scroll position, same unsent message —
when it closes. One at a time, always.

The composer is the message box on a line of its own with its tools in a row
under it (*Reading and typing*): the paperclip and the picture it picked, then
the microphone and one primary action that reads **Send** and becomes **Stop**
in the same place while a reply is streaming. Enter sends, Shift+Enter starts a
new line, Ctrl/Cmd+Enter sends from anywhere in the box, and Escape stops a run. An
attached picture is drawn in the tools row, as tall as its buttons, with its ✕
(*Pictures in a conversation*).

The workspace sizes itself to the window: the header and the composer are
measured first, the transcript takes whatever is left, and the page does not
scroll — the thread does. So the header — **☰**, who you are talking to, and the
state chip — stays where it is while the thread scrolls under it, and the
composer stays on screen.

That only holds if nothing else is on the page below the workspace, and by
default one thing is: the WebUI's own footer, which sits below the fold and
takes real space, so the page scrolls by the height of a row of links and takes
the header down with it. **Hide the WebUI footer** in Settings → Model Chain is
on by default and takes it off the page. It applies to every tab, because the
footer is one element on the page; turn it off and the footer comes straight
back, no reload needed. That is the same layout at 320px as on a desktop; what
changes with the width is that the sheets become a side panel instead of
covering the screen.

### A thread's emotion

Oobabooga's *character bias*, for every conversation: a short line such as
`*I am so happy*` that tells the character how it feels, so its replies are
written in that state. It steers one of **two ways**, switched at the top of
the Emotion picker in either view (*How it steers*), one choice for every
thread:

- **System prompt** (the default): the line is added **at the end of the
  thread's system prompt**, so the reply is written *from* the feeling and
  starts as a reply starts.
- **Starts the reply** — Oobabooga's own way: the line is written after the
  character's turn opening, followed by an **empty line**, so the model reads it
  as the first words of its own reply and carries on from it on a line of its
  own (or from your **Start reply with** words, which follow the empty line);
  the page shows only what follows, and the line and the empty line are taken
  off what comes back. Replies can begin like the rest of a sentence whose first
  words were cut away — the reason the system prompt became the default.

In the system prompt it is added in one shape for every character:

```
[Current emotion]
Aria feels this right now, in Aria's own words: *I am so happy*
Let it colour Aria's tone, words and actions in every reply until it changes. Do not quote this note, and do not say that you were told how to feel.
```

The character's own system prompt — its override, or the one built from its
Context and your persona — stays exactly as it is in **System prompt…** and the
character editor; the thread's requests are sent with the two together. Either
way the line is never in a reply, never read aloud and never saved.

- **Per thread.** Each thread has its own, chosen in LLM Studio or the Forge
  Assistant; a **new thread starts Off**, a **branch keeps** its thread's, and a
  deleted thread's is forgotten. It is a setting kept beside the thread rather
  than a change to it, so choosing one moves no revision: the other window's
  next message still goes, and a reply streaming meanwhile still saves.
- **Which replies.** In the system prompt: every reply in the thread — Send,
  Regenerate, Send again from here and Continue — from the next one on, until it
  is changed or turned Off. As the start of the reply: Send, Regenerate and Send
  again from here, after a message of yours; **Continue does not**, since it
  carries on a reply already written.
- **One list**, shared by every character and thread, starting with Oobabooga's
  five (`*I am so happy*`, `*sad*`, `*excited*`, `*bored*`, `*angry*`). A line
  is added from the box under the list — Enter adds it and chooses it for the
  thread — and deleted with the bin beside it. **Deleting a line that threads
  are using turns those threads Off**, for good: adding the same line back does
  not turn them on again. A line is one line of up to 200 characters, fifty at
  most; `{{char}}` and `{{user}}` in it are the character's name and yours.
  Kept in `emotions.json` under the LLM data root.
- **Where:** in LLM Studio, **Emotion** under the Conversation pop-up's
  **More** — its row says the line that is on (*Off* without one), and the
  Conversation button carries a dot while one is on (until 2026-11-06 an Emotion
  chip of its own, with a picker under the bar, and the same list again in the
  Character sheet). In the Forge Assistant, the **⋯** menu's **More** has
  **Emotion ›** with the line that is on, and while one is on a pill in the
  composer's row says its word (*● happy*) and opens it in one tap.
- **Replies saved while the line started them** (the first build, before it
  was taken off the stream) began with it. Once, the first time the extension
  started after that was fixed, every reply in a thread written since emotions
  shipped (30 October 2026) that starts with a line from the list, or one of
  Oobabooga's five, had it taken off with the space after it — every version of
  the reply — and the console said how many. A reply the character really
  started with such a line was cleaned too: there is no telling it from a copy.
  It never runs again (`emotion-cleanup.json` under the LLM data root records
  it).

**The cache.** In the system prompt, the system prompt is the front of every
prompt, so while the emotion stays the same the front is the same from one
message to the next, and llama-server keeps the whole conversation cached: a
message reads only what is new, as it would with no emotion at all. **A
change** — another line, or Off — is a new front, after which the next message
would read the whole conversation again before its first word (on the Intel
GPU, 25 to 90 tokens a second, a long thread is minutes). So the moment the
emotion changes, the conversation is **read again in the background** under the
new prompt, while you type: the status line says *Updating cache…* quietly,
with a slow dot, then how far llama-server has read — *Updating cache… 45% of
26,000 tokens, about 12 s left*, with a thin bar along the line's foot filled to
that share — and then *Ready.* Send stays Send. As the start of
the reply, a change costs nothing until the next reply; but llama-server's cache
then holds the line before that reply, which no later prompt has, so the moment
such a reply is saved it is read again in the background instead, the same way.
**Switching between the two ways** with an emotion on is a new front too: the
thread it is switched in is read again at once, every other thread with an
emotion at its next message.

- **It follows the language model's own rules, whatever the model.** It waits
  its turn exactly as a reply does — for an image generation on the model's
  card, a Voice Box render or another language-model job — and never gives up
  because the card is busy. It is built when its turn comes, so a reply being
  written meanwhile is in what it reads. It needs a server that is running:
  with none there is no cache to keep, and the next message reads the
  conversation as it would anyway. It never starts a server.
- **Every chat template.** Where the template writes a reply the model is still
  writing the same way as an older one — Gemma 4 with *Keep Gemma's thought
  marker* on, the default — the update reads the conversation ending on the
  last reply. Everywhere else, Gemma 4's own template among them, it reads that
  reply as an older reply followed by a placeholder message of yours, which
  every template writes the same way the next message will; llama-server keeps
  a resume point at the start of your last message for models that cannot roll
  their cache back freely, so the next message resumes exactly where its words
  begin. A thread that ends on a message of yours is read as it is.
- **A message sent meanwhile.** If the update is already reading, the message
  says how far it has got in its progress, as the busy line — **Waiting for the
  cache update… 45% of 26,000 tokens, about 12 s left** — whose bar fills to that
  share, and starts the moment it is done. It waits as long as the update keeps
  reading, and goes ahead without it only after three minutes in which the
  update has said nothing (until 2026-12-08, three minutes from the start, which
  a long conversation read on the Intel GPU could outlast while still reading). If the update is still waiting for its turn,
  the message takes its place: it reads the same conversation in its own prompt,
  so nothing is waited for twice.
- **Changing it again** while an update waits for its turn replaces that
  update; while one is reading, it reads once more when it is done, with the
  newest emotion.
- **The way it steers** is kept with the list in `emotions.json`.
- **Deleting a line** turns the threads using it Off without reading any of them
  again: the next message in each reads its conversation under the character's
  own prompt.
- **The saved prompt cache.** The update's is kept in the first form, so a
  restart resumes under the thread's prompt; in the second it is not (it holds
  the placeholder), and the last one saved stays. A reply started from the line
  keeps none of its own (it holds the line).

### Start reply with

Oobabooga's *Start reply with*, for **the very next reply**: you write its first
words — *The color is blue* — and ask *What color are my red shoes?*; the reply
**begins with exactly those words** and the model has to carry on from them,
making whatever sense of them its character and system prompt allow. The words
are the reply's own: shown, read aloud and saved as its beginning, and what the
model wrote after them is kept exactly as it wrote it (a comma straight after
*blue*, or a space and a word).

- **Once.** The reply that starts from the words spends them, the moment it is
  accepted, and the thread's next reply starts freely again. Words written
  while that reply is on its way are new and are kept for the one after. A
  message that is refused — another window changed the thread, no vision
  model for a picture — spends nothing.
- **Per thread.** Kept beside the thread as its emotion is (`start_with.json`
  under the LLM data root), so writing them moves no revision. A new thread has
  none; a deleted thread's are forgotten; a branch does not carry them.
- **Which replies:** Send, Regenerate and Send again from here, as with an
  emotion; a Regenerate that lands in a branch uses the words written in the
  thread you pressed it in. **Continue does not**, and leaves them for the next
  reply.
- **With an emotion on**, the emotion steers from the thread's system prompt and
  your words start the turn — or, set to start the reply, its line, an empty
  line and then your words start the turn; either way the model carries on from
  both, and only your words are in the reply. Words on more than one line keep
  their line breaks. (Oobabooga drops the bias for such a reply; here
  the emotion keeps steering it.)
- **Where:** in LLM Studio, **Start reply with** under the Conversation
  pop-up's **More** — its row says the words kept (*Not set* without them), and
  the Conversation button carries a dot while they are — holds the words, **Clear**
  and **Set** (Enter sets, Shift+Enter keeps a line break in the words, and
  Ctrl/Cmd+Enter sets too; for one day, 2026-12-07, Enter was a new line
  there); until 2026-11-06 a Start
  with chip of its own, with a box under the bar. In the Forge Assistant, the **T** button
  in the composer's row, beside the others, is lit while words are kept and
  opens the same box in the conversation's place.
- **The cache.** The words are in the saved reply, so llama-server's cache
  already agrees with the next prompt up to them; the reply is read again in
  the background all the same (*Updating cache…*, as after a change of emotion), which
  costs a token where they agree and makes good whatever was read differently
  where the model's words joined yours.

The conversation file's own `response_prefix` — a start for *every* reply,
vendored from the standalone application — is a different thing and is still
not used.

### While it is working

A two-pixel bar sweeps along the bottom of the status line whenever a request is
in flight, with the seconds it has been running beside it, and both go away when
the run ends. It sits inside the status line that is already there, so nothing
on the page moves when a reply starts. It is indeterminate on purpose — nothing
knows how long a reply will be — and under `prefers-reduced-motion` it stops
moving and stays lit. The state chip says *Loading…* while the model is being
read off the disk.

**How far a prompt has been read** is the one thing that is known, and it is
shown (2026-12-08: "I would like to have seen some sort of progress dialogue for
that waiting"). llama-server reports, as it reads a prompt, how many of its
tokens it has read; so while a reply waits on such a reading the line says how
far, of how much, and how long is left once that can be told — about a second
in — and the bar **fills** to that share and stays still instead of sweeping,
with no count of seconds beside it:

- **Waiting for the cache update… 45% of 26,000 tokens, about 12 s left**: a
  message sent while the conversation is read again in the background (a change
  of emotion, of Thinking, of the window).
- **Reading the conversation… 45% of 26,000 tokens, about 12 s left**: a reply's
  own prompt, when reading it takes more than a second — a long thread whose
  cache did not hold it.
- **Updating cache… 30% of 26,000 tokens, about 14 s left**: the background
  reading itself, on the quiet line, with a thin bar of its own at the line's
  foot.

The count is of what is still to be read: what llama-server's cache already
held is left out of the share and the total. The Forge Assistant's status line
says the same and draws the same bar along its foot. Asking for the reports
costs the reading nothing: they come in the stream the reply already uses, one
after each batch llama-server reads.

**Each step is named** (2026-12-11). A reply's status line says what it is doing:
*Loading Qwen4 35B-A3B onto the NVIDIA GeForce RTX 5090…* when its model has to be
started (*Loading Qwen4 35B-A3B…* on the processor), *Restoring this conversation's
saved cache…* while a saved cache is read back, *Reading the conversation…* with how
far, *Waiting for its turn…* behind another job (*Waiting for resources…* until
now), *Thinking…* at a thinking reply's first thought and *Writing…* from its first
word (*Generating…* until now). The writers', Prompt
Studio's and Krea's *Starting llama-server…*, and the waits for image generation,
keep their words, which Krea's progress reads ([docs/07 §72](docs/07-llm-studio.md)).

**Always ready** (2026-12-20: "It should always be ready for me to hit the button
... I would be okay with that going into some sort of queue"; "we definitely need
more statuses as well ... it's not clear what is happening"). A reply is let go --
shown, its views told it is done, Send free -- as soon as its last word is written.
What follows it is done in the background, each step named on the status line:
the notes of the pictures it made or was given (*Noting @image.7 and @image.8 for
later…*), what the character saw of a video (*Describing the video…*) and the
check of whether to make something (*Checking whether to make something…*). A
message sent meanwhile is not refused: it waits in line -- *In line: Noting
@image.7 for later… Your message goes next.* -- and when the notes are written its
prompt is built again with them, so nothing it should carry is missed; Stop takes it
out of the line. In a Conversation+ thread the next message's start is then read
ahead: the in-play notes your next message carries are put before its words, so
once the reply is out llama-server reads the conversation up to where your words
will go (*Reading ahead, so your next message starts at once…*, then *Reading ahead
the notes your next message carries…* with how far), and the idle status says
**Ready: your next message starts at once.** -- in LLM Studio, the room, the panel
and the WanGP studio. A message sent while it still reads waits for it (*Finishing
the read-ahead of the notes this message carries…*) rather than reading the same
tokens again. Opening a Conversation+ thread gets it ready the same way: the model
is loaded if it is not up (*Getting this conversation ready: loading the model…*)
and the thread is read ahead (*Getting this conversation ready…*), once in 20 s a
thread, and never while a reply is written ([docs/07 §90](docs/07-llm-studio.md),
[docs/28 §89](docs/28-conversation-plus.md)). A new thread, with nothing to read
again, has its system prompt read ahead -- the macros and how to call them -- so
its first message reads only its own words (*Reading ahead how this conversation
begins…*).

**The thread you are on goes first** (2026-12-21). Only the thread on screen is
read ahead: opening a Conversation+ thread stops the background reading of every
other conversation -- one waiting for its turn is dropped, and one reading is
stopped where it is, what it read staying in llama-server's slot -- and a thread
opened while the model still loaded for another is not read once it loads.
**Sending a message** does the same for every view: LLM Studio, the room, the
panel and the WanGP studio. The other conversations' cache updates stop at once, and
none of them takes the card until the reply is done. The only update a message
still waits for is its own conversation's, which reads what the reply would read
anyway. A re-roll's giving back is left to finish, because it takes seconds. A thread
whose reading stopped is read again as soon as it is opened again.

**An opened thread shows while the model loads** (2026-12-21: "the load should only possibly
block or delay a response, not the viewing on a thread!"). Its messages, cards and status
line show at once; the context meter and the token bar are estimates until the model is up,
then counted again. Loading the model only delays a reply. A message sent in another thread
while one is being got ready stops it: a load still waiting for its turn starts nothing, a
load under way finishes for the message, and the opened thread is not read ahead after it
([docs/07 §93](docs/07-llm-studio.md), [docs/28 §94](docs/28-conversation-plus.md)).

The log says what gave way, in counts
(*a message was sent: the cache updates of other conversations gave way -- 1 other
conversation's reading stopped*), and how far a stopped reading had got (*the cache
update stopped reading a conversation, because a message was sent in another
conversation, after 84,211 of 185,707 tokens in 104.2s*)
([docs/07 §91](docs/07-llm-studio.md)).

**Another thread's work waits, and goes on when you open it** (2026-12-21: "switching
back to that thread should continue what was queued for generation, or text that being
written"). A message sent in one Conversation+ thread pauses the others: a reply being
written stops where it is and keeps its words (*Paused: a message in another
conversation goes first. It goes on when you open this one.*), and their pictures
waiting in the queue wait (*Waiting: a message in another conversation goes first*) --
the one being drawn finishes -- with their Count, the prompts written ahead and the
Reroll's passes. Open the thread again, in the room, the panel or the WanGP studio, and
it all goes on: the reply from the words it had, the pictures where the queue left
them. Of what is not held, the queue always makes the thread on screen's pictures
first. Only looking at another thread pauses nothing. A conversation's cache is kept
only on the RAM disk; when it is full, the caches used longest ago make room
([docs/07 §92](docs/07-llm-studio.md), [docs/28 §91.3](docs/28-conversation-plus.md)).

### Conversation+

Conversation+ (2026-12-09) is a conversation in which the model makes pictures
in Forge and videos in WanGP with your **macros**, and brings them back into the
thread. It runs on the same local model, and Conversation works as it always
did. [docs/28](docs/28-conversation-plus.md) has the whole of it.

**Learn**, beside **New thread** in Conversation+, has all of it in plain words: a
short guide with a box to find a topic, and answers to common questions.

**Ask about this** (2026-12-12), at the foot of Learn, opens a conversation with the
character you are talking to, about Conversation+ alone: they answer in their own voice
from a detailed guide written for the model -- far longer than the one you read -- and know
your macros by name. It takes words only and makes nothing: an `@` name there is a word to
ask about. No list of threads shows it. **‹ Back to** your thread returns to where you were,
and **Start over** empties it.

It runs the model at a size of its own (2026-12-12: "the token limit for that chat is
different than the token limit for my normal conversation ... they should have different
values"): the smallest of Setup's sizes that holds the guide, your macros, your question
and room for the conversation, on a start of the model's own for Learn, so every other
thread keeps its own context; the Learn bar says both (*Learn runs the model at 65,536
tokens; your threads keep 32,768.*). A question is refused at Send only where the model
reads fewer tokens than Learn needs at all, saying how many it needs. Leaving it -- **‹ Back
to**, another thread or character, closing the page, or 15 minutes without a question --
stops that start once an answer being written ends, and nothing of the conversation stays
in memory ("let's not keep the cache around after it closes"); it was never saved to disk,
and the thread itself is kept for next time. Your thread comes back from its own saved
cache when the model's own start runs again ([docs/28 §43 and §56](docs/28-conversation-plus.md)).

**A very short tutorial**

1. **Make a macro.** Load Krea 2, MOSS-Image or SDXL on **Txt2Img** and set the tab
   up the way you like it. Then open the Forge Assistant's **⋯** menu and
   choose **Snapshot as macro**. Give it a short name, like `krea.portrait`,
   look over its guide, and press **Save macro**.
   - Txt2Img with ImageStitch on makes a **reference to image** macro: the
     picture you give it goes in as ImageStitch's. Set the model's reference
     setting on the Settings page first (MOSS-Image's Reference Method, Krea 2's
     Enable Reference); the snapshot says so when it would not read the picture.
   - Img2Img makes an **edit** macro.
   - SDXL reads no ImageStitch pictures: an SDXL snapshot with ImageStitch on is
     refused, and its edits are made on Img2Img. Its macros are offered the shapes
     at 1 megapixel. Creative Mode and Spatial Layout are Krea 2's, so a macro of
     any other model runs with both off whatever its snapshot held.
   - WanGP on MiniMax H3, LTX 2.3 or LTX 2.5 makes a **video** macro.
   - A Krea 2 or MOSS-Image macro's **Positive Literal** and **Negative Literal**
     go in front of and after whatever prompt the model writes, exactly as
     written: a LoRA's trigger words, a `__wildcard__`. A `__wildcard__` in the
     tab's prompt starts in the Negative Literal.
2. **Open Conversation+.** In LLM Studio, press **☰** and choose **Conversation+**.
   Its threads are its own, kept apart from Conversation's: **New thread** starts
   one. In any other view, naming one of your macros makes that thread a
   Conversation+ thread, and the Forge Assistant's ⋯ menu has **Conversation+**
   to turn it on or off.
3. **Ask for what you want.** For example, "a fox asleep in the snow, then make
   it wake up". The model picks your macros and runs them in order.
   - To pick the macro yourself, type `@` and choose one:
     `@krea.portrait a fox asleep in the snow`.
   - For an edit, or a video from a picture, attach the picture with the
     paperclip, hold one the conversation already has (a long press, or a right
     click), or name it (`@image.3`).
   - Name one of your wildcards: `@wildcard.kangles` gives the model a line of
     it, and `.before` or `.after` puts one round the prompt.
   - Name a file of your objects folder: `@object.manual.txt` hands the model its
     words, `@object.cars/cary.png` shows it the picture, and
     `@object.info.cars/cary.png` hands it that picture's settings as a macro.
4. **Watch the gallery.** A reply has one card, its gallery along the top: a
   frame for each picture or video its macros make -- one for each picture of
   the thread's Batch size -- waiting at its shape from the moment the model
   names the macro, then the picture or the video, left to right. A frame holds
   only what this reply makes, never a picture of an earlier reply or version,
   and no live preview: it stays until its picture has loaded, so a tile is never
   empty and never changes size ([docs/28 §96](docs/28-conversation-plus.md)).
   Tap one to select it: the card under the
   gallery is its -- its status, its prompt, its buttons. **Cancel** stops a run
   and **Again** runs it once more at the gallery's right end. **⬇** and **💾**
   on a picture save it as the gallery's two buttons do. Double tap a picture or
   a video to see it full screen. The card is in the Forge Assistant's panel and
   the WanGP studio too.
5. **Switches:** **Ask first** is in **⚙**, the other two under **⋯**.
   - **Ask first:** a macro the model picks waits for **Run**, and you can
     change its prompt first.
   - **Pin:** one macro, used for every message in the thread.
   - **BBox:** Krea 2 and MOSS-Image macros are called with a layout, a box for
     each person, thing or text in the picture.
6. **Tap a message** for Continue, Branch, New thread, Copy, Two rows, Delete
   and Delete from here.
7. **More at once.** **Batch size** and **Batch count** on the bar make up to
   10 × 10 pictures for every Forge macro's run in the thread, every one in the
   reply's gallery.

**Macros…** lists every macro. Edit one there (its name, what it is for, its
prompt, size, LoRAs, a Forge macro's literals, guide and which settings the model
may change), take its snapshot again, or delete it.

**What a macro is.** At least what PNG Info shows of a picture it makes. For
Forge it keeps everything the tab would hand Generate -- the checkpoint and the
VAE/TE modules too, so a macro runs on its own model whatever is loaded -- and
every setting the Settings page writes into a picture's infotext (Clip skip, RNG,
MOSS-Image's Skip Layer Guidance and the rest) as it was then, handed to Forge at
every run the way a pasted infotext's are. For WanGP it is the settings WanGP
records for the model WanGP's page says it is on (asked as the snapshot is taken,
the way Mini Paint's Clipboard asks before every send): what WanGP writes into a
video, and reads back with Load Settings. The editor's **Settings** list shows them, named as PNG Info names
them (or as WanGP's settings do), with the Settings page's settings still at
their defaults folded away. Only the name, a few words about it, its kind, its
prompt (written by the model, or fixed), its size, its LoRAs, a Forge macro's
literals, its guide and which settings the model may change are edited by hand; the
rest is the snapshot's.

**MOSS-Image's system guides are instructions for a machine** (2026-12-17: "It just needs to
be very precise. Remember, it's a machine that's reading this"). Written from OpenMOSS's
USERGUIDE: English, literal sentences in a fixed order -- the subject and what it does, its
place in the frame, the background, the light, the camera or medium, the style -- no tag lists,
weights, brackets, or quality and intensity words (masterpiece, 8k, vivid, HDR and their
kind), text to show in double quotes, 60 to 150 words; an edit under 60, the change first and
then what must not change. A burnt picture is its steps and CFG more than its prompt's length:
the USERGUIDE asks for 50 steps or more and a CFG of 3 for a long prompt, and a macro runs at
the steps and CFG it was snapshotted with. A macro made before keeps its own guide until
**Use system default** is pressed.

**How to prompt it: the system's, yours, and the macro's own** (2026-12-15: "i dont
want to remove the system default, i just the ability for new macro to inherit my
customized one"). Every model has a system guide for each kind of macro it makes --
New image, Image edit, and Reference to image through ImageStitch each their own --
which ships with the extension and is never changed. You may keep a default of your own
for any model and kind: **Save as my default**, under a macro's guide, makes what is in
the box yours, and **Clear my default** (pressed twice) goes back to the system's. A
new macro copies your default when there is one, else the system's, once, when it is
made; from then on its guide is its own, seen by no other macro, and a default you
change later never reaches it ("After a macro is created, its content should only be
explicitly updated"). **Use system default** and **Use my default** put either text in
the box, to be saved with the macro. Your defaults are kept in
`plus-guide-defaults.json` in the LLM data folder ([docs/28 §69](docs/28-conversation-plus.md)).

**Literals** (2026-12-10). A Forge macro has a **Positive Literal** and a
**Negative Literal** in its editor, as Txt2Img has under its prompt. The Positive
Literal goes in front of the prompt the model writes and the Negative Literal after
it, exactly as written: the model is told them only when a message asks about them,
and cannot leave them out. Put a
LoRA's trigger words there, or a `__wildcard__`, which the Wildcards engine
draws for every picture (*Wildcards*). The Negative Literal is not Forge's Negative Prompt: it goes
after the prompt, as the box of that name does. A snapshot starts them from what
Txt2Img's two Literal boxes hold, and every `__wildcard__` standing on its own in
the tab's prompt goes to the Negative Literal (one inside brackets, such as
`{a|__b__}` or `(__b__:1.2)`, stays where it is). On Txt2Img a run hands them to
the Literal boxes, so the picture's infotext records them as the page's own are; on
Img2Img, which has no such boxes, they go round the prompt itself. The card shows
them round the prompt it ran. A macro saved before this runs as it always did, with
what the Literal boxes held when it was taken, which its editor now shows, until
you edit them ([docs/28 §20](docs/28-conversation-plus.md)).

**@wildcard** (2026-12-11). In a Conversation+ thread a message names a wildcard file
of the Wildcards folder (*Wildcards*) as `@wildcard.NAME`: the name `__NAME__` would
use, the file's place in the folder without `.txt` (`@wildcard.angles/kangles`). Type
`@wildcard.` and the room's @ list offers yours. When the message is sent each name
draws one line, kept with the message, so every prompt the thread builds reads the same
line in its place and the conversation stays cached:
- `@wildcard.kangles`: the line is given to the model where the name stands
  (*[wildcard kangles: from a low angle]*), the context for that roll whatever the batch
  size or seed, and the model writes its prompt with it;
- `@wildcard.kangles.before` and `.after`: a line goes in front of or after the prompt
  the model writes. The model is told so and does not write it. With **BBox** off that
  is a `__kangles__` round the prompt, which the Wildcards engine draws for every
  picture, so a batch of three has three picks. With **BBox** on it is the roll's one
  line, in a layout's description (below) or round another macro's words. A WanGP
  macro gets the roll's line.

**Re-roll prompt**, and every run of a count after the first, draws new lines; Again
keeps its run's, Retry the message's, and an edited message draws new ones. A name the
folder has no lines for keeps the message from being sent, in a sentence that quotes
it (*The Wildcards folder has no lines for "@wildcard.kangle".*). Outside Conversation+
a message is sent as it was typed. A message names up to eight, and `wildcard` is no
macro's name ([docs/28 §34](docs/28-conversation-plus.md)).

**@object** (2026-12-11). A Conversation+ message can hand the model a file of yours:
a text file, a picture or a video from your **objects** folder -- `objects` in this
extension's own folder until Settings → *Model Chain: Objects* names another; the
repository holds its README and nothing else -- named by its whole name, extension and
all: `@object.manual.txt`, `@object.cars/cary.png`. Type `@object.` and the room's @
list offers the folder's files, a picture and a video with a small copy. Where a name
stands in the message says what it is for; the longest name that fits is the one, case
ignored, and a name ends at a space, a mark or a sentence's full stop.
- **Read once.** A text file's words come after your message, a picture is the
  message's picture, a video its first 20 seconds -- for the reply to that message
  alone. Every later prompt has a line in its place (*[object manual.txt: a text file
  the user showed you earlier, read once ...]*), so the conversation stays cached and
  the file's tokens are spent once. Name it again to show it again: it is read again,
  as it is then.
- **`@object.info.FILE`** hands the model the settings a picture or a video was made
  with, as a macro for this thread named `object.info.FILE` (in lower case, a `-` for
  anything a macro's name does not take), which it may call though no list names it:
  with a prompt of its own, with the picture's own (its wildcards drawn again), or
  with another picture of yours as `picture="@image.N"`. A Forge picture's macro is its
  infotext read as Send to txt2img reads it -- the prompt as typed, its checkpoint, its
  VAE/TE modules, its LoRAs, the Settings page's infotext settings -- for MOSS-Image or
  Krea 2 alone, Txt2Img's unless it was an Img2Img edit; its wildcards go to the macro's
  Negative Literal to be drawn again. A WanGP video's is read by Mini Paint NEO
  (`snapshot_of_file`, its bridge 1.23.0). The model is told its prompt, as typed and
  without its LoRA tags, and how to call it; every other setting stays with the macro,
  and the model is told one only when a message asks about it (2026-12-12: "A prompt,
  text, raw, should be seen ... But that's the only thing that gets seen by default").
  Called with no prompt it makes another from its own, so "make another one of these"
  is enough. Every run has a new seed, a video's macro's too -- something like the
  original -- unless a call fixes one: `seed="@image.N"` of the picture is the seed it
  was made with. Until 2026-12-12 a WanGP video's macro ran at the video's own seed. Its
  numbers go to Forge as Generate's own button sends them, a whole number as one: Forge's
  paste reads a picture's *Steps: 8* as `8.0`, which its samplers cannot count steps with,
  and two picture macros failed in Forge on it until 2026-12-12; one kept before runs too. A checkpoint, VAE/TE module or LoRA it names that this Forge
  (or WanGP) does not have refuses the message at Send, naming it, and a run whose
  checkpoint, module or LoRA has gone since fails with the same sentence.
- **`@object.wildcard.FILE.txt`** is a line of the Wildcards folder's `FILE.txt`, drawn
  where it stands as `@wildcard.FILE` is.
- **Nothing to search.** The model is told what `@object` is in the thread's system
  prompt, and is never given a list: it cannot list, search or open a file, and asks you
  to name one again when it needs it. A bare `@object`, or `@object.info` with nothing
  after it, reaches it as a reference you did not finish.
- **Refused at Send, kept in its box.** A name the folder does not hold, a kind
  switched off (*Text files*, *Pictures*, *Videos*), `@object.info` of a text file, a
  picture or a video for a model that sees none, more than eight pictures in one
  message, or objects that take
  more than their share of the context window (*Most of the context window one
  message's objects may take*, 25% by default, each object's size said) -- each in a
  sentence, in amber and in the log, the message left in the box to put right.

Outside Conversation+ a message is sent as it was typed. Text is `.txt`, `.md`, `.json`,
`.csv`, code and the like (never a PDF), up to 8 MB; pictures `.png`, `.jpg`, `.webp` and
`.bmp`; videos `.mp4`, `.webm`, `.mkv`, `.mov`, `.avi`, `.m4v` and `.gif`. A text file
saved as "Unicode" by Notepad is read too. The log says what kinds a message carried,
never a file's name or its words, and a macro of an object is `@object.info` there
([docs/28 §37](docs/28-conversation-plus.md)).

**@object.info.attach** (2026-12-11: "If i attach an image that has png info, or content
for wan2gp, it should be treated like an object ... This should not cause any of the
information to be attached twice!"). `@object.info.attach.NAME` names a picture or a video
you attached in this Conversation+ thread -- the message's own first, then your earlier
messages', newest first; a reply's pictures are not yours -- by the name it was attached
with, in quotes before its extension where the name holds a space. It is `@object.info`
for that attachment: its settings as a macro for this thread, `object.info.attach.NAME`.
The settings are read off the picture's own bytes as it arrives, before the copy the
thread keeps is made without them -- Forge's infotext in a PNG's `parameters` or a
JPEG's or WebP's EXIF comment, WanGP's settings in a PNG's `comment` or a video's
container -- and kept apart by their digest, so the picture goes to the model once, as
the message's own, and an earlier one is never sent again: the macro is the only copy of
its settings. Type `@object.info.attach.` for the list, with a small copy of each and the
settings it holds (*Its Forge settings*, *Its WanGP settings*, *Holds no settings*).
Attaching it tells the model nothing of them; named, the model is told its prompt alone,
as for `@object.info`, and a setting only when you ask about it, and `seed="@image.N"` of
it runs at the seed it was made with. One with no settings, a name the thread has not, or settings that name a checkpoint, module or
LoRA this Forge or WanGP lacks refuses the message at Send, as `@object.info` does
([docs/28 §40](docs/28-conversation-plus.md)).

**@forge.lora** (2026-12-11: "lets say i have a macro @krea.realism I should be to specify
lora for it by @forge.lora ... As i begin to type, it should work the same as the extra
networks search"). `@krea.photo @forge.lora.realism.safetensors @-0.5` adds a Forge LoRA to
a Krea 2 or MOSS-Image macro for this thread, at the strength after its `@`, from -10 to
10. Type `@forge.lora.` and the room's @ list offers the Forge LoRAs the macro your
message goes to can load (2026-12-12: "The list should only populate compatible lora!"),
each with its picture, its folder, the model it is for and the strength it would get: the
names that start with what you typed first, then those that hold it, then those whose
folder does. That macro is Send's: the one your message names, or the macro of a picture
or attachment it names with `@object.info`, else the thread's pin, else the Forge macro the
thread ran last. A LoRA fits as Forge's extra networks panel shows LoRAs under that model's
UI Preset (`krea` for Krea 2, `moss` for MOSS-Image): its card's **Preset** first, then the
LoRA folders that preset shows, then the model its file names; one nothing tells about
fits. With only a WanGP macro named, the list says what Send would. A choice goes
in by its whole file name, in quotes before its extension where the name has a space
(`@forge.lora."photo real".safetensors`; the quotes are no part of the name). An `@` typed
after it offers its strength: its card's Preferred weight, else 0.5, which is what it gets
when none is written. The LoRA overwrites the strength of one the macro has and is added
otherwise, for every run of that macro in the thread, until a message names the macro
again: that message starts it afresh, with only the LoRAs it adds itself ("lets try again
with @krea.photo"). Naming no macro, the LoRAs go to the thread's pin if it is a Forge
macro, else to the Forge macro the thread ran last. Refused at Send, kept in the box: a
LoRA Forge does not have, one the macro cannot load, judged as the list is (a Krea 2 LoRA
for a MOSS-Image macro: by its card's Preset, the folders the macro's preset shows, its
metadata, LoRA Details' library, then its tensors' names), saying why, a strength outside
-10 to 10, a WanGP macro, or no Forge macro to go to. The model reads each as *[LoRA realism.safetensors
at -0.5, added to @krea.photo for this conversation]* and never writes one into a call; a
card says *LoRAs from this conversation: …* ([docs/28 §38](docs/28-conversation-plus.md)).

**@. for short, and a model of your choice** (2026-12-27: "typing "@." should be the same as
@forge.lora"; "override whatever I'm prompting in to build a new prompt by referencing a
checkpoint that is not the current"). `@.` lists the same LoRAs as `@forge.lora.`, and a choice
goes in by the long form; `@.realism.safetensors @0.8` typed whole is read the same. After
either, `moss.` or `krea.` names the model -- `@forge.lora.moss.`, `@.krea.`, those two alone --
and the list is that model's LoRAs, under a line saying the macro they go to, whatever macro
you are on; the two words are at the top of the list too. With no macro named, the LoRA goes
to the thread's pin if it is of that model, else that model's macro the thread ran last, else
your only macro of it, else the one your messages have used most lately -- and the message then
asks for that macro as if it had named it, pin or not, except that what you had added to it
stays. Refused at Send: a message that names only macros of other models, a model you have no
macro of, and several macros with none used yet, which has to be named. With no model written,
everything works as before. A LoRA whose own file name begins with `krea.` or `moss.` goes in
in quotes ([docs/28 §120](docs/28-conversation-plus.md)).

**@lora.compare** (2026-12-22: "I want you to create a new tool for like LoRa compare ... it
should make the LLM reply with a brand new subcomponent ... that lets me choose which to
keep and apply to my current run. So I might want to keep all the LoRa of the first macro
and 2 of the LoRa from a image that contains a macro"). `@lora.compare` and two of these puts
their LoRAs side by side under the reply: a macro of yours (`@moss.photo`), a picture of the
conversation (`@image.7`), a picture attached to the message, or a picture's settings
(`@object.info.cat.png`, `@object.info.attach.cat.png`, `@image.7.info`). `@lora.compare
@moss.photo @image.7`; or attach two pictures and send `@lora.compare` alone. The two have to
be of one model, whatever their kind: MOSS-Image's new image, edit and ref macros compare
with one another. A macro is what it runs with here now; a picture a macro made is that run,
its LoRAs and the macro that made it; any other picture is the LoRAs in its own settings.

- **The reply** is the character's words about the two -- ask it something, such as "which
  suits a portrait?" -- and the *LoRA compare* under them. It never runs a macro. The model
  is told each side's LoRAs, their strengths and what their cards say triggers them, for
  that reply alone.
- **Choosing.** The first one named is kept as it is to start with. Each LoRA has a row with
  its picture and its strength on side **A** and side **B**: press a strength to keep the
  LoRA at it, press it again to leave the LoRA out. A kept one has a slider and a box, -10 to
  10, for a strength of your own. **Keep all** on a side keeps every LoRA of that side beside
  what is kept already; **Add another LoRA…** opens the Lora Viewer on what is kept.
- **Using them.** **Use them in** names the macro that gets them, the first one named until
  you press the other. **Apply & run** makes its picture again in this reply, the prompt and
  the seed as they were, so what differs is the LoRAs. **Apply** runs nothing. **⋯** saves
  them: **Save into @moss.photo**, for every conversation, or **Save as a new macro…**.
- **For this conversation.** What you applied is what every run of that macro in this thread
  uses, a message that names it again included, until **Put its own back** or a save. A
  `@forge.lora` sent after adds to it. The compare folds to one line that says what was
  chosen; **Change** opens it again.
- **Refused at Send**, the message kept in its box: one thing named, or three; two models; a
  WanGP macro, whose LoRAs can have a strength for each step; a video; a picture with no
  settings; `@forge.lora` in the same message.

**@bbox** (2026-12-28: "Just like compare ... if that image was made with a box prompt, I can
visualize and directly move around the box"). `@bbox @image.7` opens the boxes that picture
was made from under the reply, drawn over the picture. It takes a picture of the
conversation, one attached with its settings in its file, or `@image.7.info` and
`@object.info`'s names; alone, it opens the newest picture here made from boxes. A macro named
beside it runs them, else the picture's own: Krea 2's New image and edit macros, MOSS-Image's
New image and MOSS Ref. The reply never runs a macro, and a message of names alone is answered
without the model.

- **Moving.** Each thing has a colour, a person and their parts one between them. Press a box
  to choose it, drag it or its corners; the arrow keys move it, Delete removes it, Ctrl+Z
  undoes. A person moves with their parts, and a second press takes the one under it.
- **Group and Lock** are the editor's ("I don't think it needs to impact the prompt if I
  group"): grouped boxes move and size as one, a locked one stays and lets presses through.
  Neither is ever in the prompt.
- **A new box** always asks what goes in it ("I would like to have to provide an input prompt
  for every new bbox I draw"): **New box**, a drag, **Thing**, **Person** or **Text**, and
  your words. **Write it** has the model write the box's own description, in the detail and
  style of the others, which takes the place of your words in the prompt; a new person gets
  boxes for their parts where the others have them. Without your words nothing can be applied
  or made, and if the model cannot write it nothing is made and your words stay.
- **Apply & generate** makes the picture in this reply, at its seed and size, from the new
  prompt; what was not written yet is written first, and the picture's own description is
  written again where boxes came, went or moved far, unless you changed it. **Apply** keeps
  the boxes for your next message, once. **Put them back** is the picture's own boxes again,
  and **Original** and **Newest** turn what lies under them.
- **Full view** opens the editor on the pop-over the menus use, the same boxes and changes in
  both. It is in the room, the Forge Assistant's panel and the WanGP studio
  ([docs/28 §121](docs/28-conversation-plus.md)).

**The Lora Viewer in a conversation** (2026-12-22: "bring over the Laura viewer from the
text to image page. so I can directly edit or add LoRa while still in the conversation+
mode"). **LoRAs** on a finished Forge card, and **LoRAs 3** on the top bar -- the pinned
Forge macro's, else the last Forge macro run's -- open Txt2Img's Lora Viewer on what that
macro runs with in the conversation: its slider, box, trigger words and bin, and **Add a
LoRA…** listing the LoRAs that macro's model can load. **Apply & run**, **Apply**, and **⋯**
with **Save into**, **Save as a new macro…** and **Put its own back** do as the compare's do.
Nothing is written into Forge's prompt boxes. Both are in the room, the Forge Assistant's
panel and the WanGP studio ([docs/28 §103](docs/28-conversation-plus.md)).

**@NAME.update** (2026-12-11: "If i type "@krea.photo.update" that should update the macro
to the last run ... The confirmation message should just show up as a quick status"; and
2026-12-12: "all of the settings should be capable of being recorded as default by
.update"). `@krea.photo.update`, alone in a message, saves that macro's last run in this
thread into the macro: the size its call asked for, its LoRAs (a Forge macro's, the ones the
thread added among them), every other setting the call changed, and the seed only when it
was fixed -- by the call or earlier in the thread: the seed the run used -- or after
`seed="new"` a new one each run again. A Forge macro that has not run here saves the LoRAs the thread adds to it over its
own. A WanGP macro is saved the same way, its LoRAs left as they are. The thread's
additions are spent: the next run is the macro as saved, and the saved settings show in
its Settings list marked *(saved)* until **Retake snapshot** clears them. Nothing is sent
to the model; what was saved is said on the status line under the conversation (*@krea.photo
keeps 1344x768, steps 40, seed 2210483 and 2 LoRAs now: …*), in the room, the Forge
Assistant's panel and the WanGP studio; a run at the macro's own settings has nothing to
save, and says so. With other words beside it the message is refused; a name that is no
macro's is words, and is sent as such. `@forge.lora` in the same message puts its LoRAs into
what is saved, last, whether or not the macro has run here (`@krea.photo.update
@forge.lora.detail.safetensors @0.6`). A macro of a file's settings is the thread's and
cannot be saved into: `.new` saves it as a macro of yours ([docs/28 §39, §51 and
§60](docs/28-conversation-plus.md)).

**.new** (2026-12-12: "I also need a way to create a macro from an attached image ...
suggest a way to expand it for a create brand new"; then "take a macro from an uploaded
attached image and add a lora all in the same prompt? Or I load a macro from an image, and
in another prompt, I add a LoRa, and I want to save ... the current setup that's running as
a brand new macro"). `.new` after a macro saves what that macro runs now in this thread as a
new macro of yours, under the name after it, or one chosen as *Snapshot as macro* chooses
one: `@object.info.attach.cat.png.new.krea.cats` of a picture or video you attached,
`@object.info.cars/cary.png.new` of one in your objects folder, `@krea.photo.new.krea.photo2`
of a macro of yours, which stays as it was. What it saves is what `@NAME.update` would: the
macro's last run here, or, if it has not run here, the macro with the LoRAs this thread
added to it; a picture's or a video's own prompt goes with it, so a call with no prompt
makes another as it was made. `@forge.lora` in the same message adds its LoRAs to every
macro the message saves that can load them -- a picture uploaded with the message, its
settings and a LoRA, all in one: `@object.info.attach.cat.png.new.krea.cats
@forge.lora.detail.safetensors @0.6`. Alone in its message, as `.update`, with only
spaces, commas, semicolons and full stops between them; nothing goes to the model, the
status line says what was saved (*Saved @krea.cats, a new macro of cat.png: …*), and the
picture it read leaves the draft. Everything is checked first, so one refusal saves
nothing: among other words, a name taken (*There is already a macro called @krea.cats:
send this again to replace it, or give the new one another name.*), a name starting
with one of the conversation's words, more than 100 macros, more LoRAs than a macro keeps,
or a picture or file that holds no settings. Typing `@krea.photo.` in the room offers its
`.new` row beside `.update`, and so does a picture you attached that holds settings, or a
picture or video of your objects folder. Words naming no macro, such as
`@weather.new.season`, are sent as typed ([docs/28 §60](docs/28-conversation-plus.md)).

**Pasting a file** (2026-12-11: "i need the ability to copy and paste files into the reply
box if they have accepted file types"). A PNG, JPEG or WebP picture, or a video, pasted
into the room's, the Forge Assistant panel's, the WanGP studio's or LLM Studio's send box
goes with the message as one picked with the paperclip does: a picture into the draft (LLM
Studio's chip takes one, and says so when more came), a video to the trimmer, alone, which
is said when pictures came with it. The edit row
of LLM Studio takes a picture. Words pasted with it stay in the box, unless they are only
the file's own name or path, which a file manager puts beside a copied file. A picture
pasted from the clipboard, which every browser names `image.png`, is named by the time it
came, `pasted-143502.png`, so `@object.info.attach` can tell one from the next
([docs/28 §41](docs/28-conversation-plus.md)).

**From Mini Paint NEO's Clipboard** (2026-12-13: "it should just attach whatever I wanted
to send as a part of the sending message, as if I attached it manually. So I could also
delete it from the Conversation+ ui"). The Clipboard's Send selection to lists
**Conversation+** last, while LLM Studio's Conversation+ is on the page. It opens LLM
Studio on Conversation+ and attaches the picture to the message being written, as the
room's paperclip does: beside what the message carries, a chip its ✕ takes off. It goes
as the file it is, so the settings it was made with go too and `@object.info.attach`
reads them. With no Conversation+ thread for the character yet, a new one is started for
it, and from Learn's conversation the room first goes back to the thread it came from. A
refusal -- nobody chosen, no thread, the room not opened -- is said on the room's line and
by the Clipboard. Mini Paint NEO calls this extension's `window.mcPlus.attach`
([docs/28 §63](docs/28-conversation-plus.md)).

**BBox** (2026-12-11). **BBox**, under the top bar's **⋯**, is the thread's, off until
you turn it on. While it is on, a Krea 2 or MOSS-Image macro is called with a layout as
its prompt, written in the reply itself whether you named the macro or the model chose
it (2026-12-20: "When BBOX is turned, thats when the model should be instructed to build
BBOX prompts"); which macros take one comes from their model, never from anything a
macro's snapshot saved. The layout is one line of JSON, the same for both models: the whole picture described,
what is behind, and a box for each person, thing or text that matters, four whole
numbers from 0 to 1000 across and down the picture, at most twenty-four. **Every person
must have a box for their head, their body and each arm and leg that is in the picture**
(2026-12-18), as well as their own: the model numbers the people from the left and gives
each part's box that person's number and the part's name. A part that is not in the
picture -- outside it or hidden entirely -- has no box ("If there are no legs in the
image, there doesnt need to be a bbox for it"): a portrait cut at the chest has no leg
boxes. With too many people for twenty-four boxes, the people nearest the front get
their parts first. The image model reads each part's box as that
part of that person (*person 1's left arm: raised, holding a torch*), drawn over the
person's own. The same rule is in what BBox tells the model, in the refine pass that
writes a layout for a macro, and in `@deepvision.layout`'s question, whose layout goes
into the picture's note. The model is told
the shape, and each macro that takes a layout is marked so in its list. The run hands
the image model a layout of its own:
- **Krea 2**: the Spatial Layout Txt2Img's editor makes, written by that editor's own
  composer with its position hints, for new pictures and for edits (Img2Img and
  ImageStitch);
- **MOSS-Image**: the layout OpenMOSS documents for MOSS-Image (its guide's *Layout
  Prompts* and its compiler, Apache-2.0): the boxes in pixels of the run's own size,
  from the picture's centre, top and left before bottom and right (`yxyx`). OpenMOSS
  calls layouts experimental and for text to image only, so a MOSS-Image edit macro is
  called with words.

A macro's literals and the roll's `.before` / `.after` lines go into the layout's
description word for word. For that run the Literal boxes are left empty, Creative Mode,
Spatial Layout and Neutralize are off (the layout is the prompt already), and so is
Forge's *Remove Comments from Prompts*, which would read a `#` in a description as a
comment. A call whose prompt is not a layout runs as words, and its card says so. Again
keeps its run's BBox, and Re-roll prompt writes in the shape the switch asks for now
([docs/28 §33](docs/28-conversation-plus.md)).

**Settings the model may change.** The size and the seed, until you untick
them (2026-12-12), and every other setting once you tick it. A macro runs at the
settings it was saved with: the model writes its prompt and gives it a picture,
its LoRAs are the ones in its editor, and nothing else changes. Each setting in
the list has a tick; a ticked one the model may change, but only when you ask in
a message ("use 40 steps", "try DPM++ 2M", "wider", "same seed"). A macro's
checkpoint and its VAE/TE can never be ticked. The model puts a change in its
call (`<macro name="krea.portrait" steps="40">...</macro>`); a value the setting
cannot take runs as the macro has it, and the card says so. A setting the model
writes that is not ticked is left out of the saved reply, so it is not read back
and written again, and the card says the macro ran as it has it. The card says
what a run changed (*Changed: steps 40 · sampler DPM++ 2M*), and **Again** keeps
it while the setting stays ticked. The size and the seed are on a line of their
own under it (*1344×768 · 16:9 · seed 2210483*). When a message names a macro (or
it is pinned), the model is told what it may change and what it may not, by name
alone (2026-12-12: "I want the model to know what it can and cannot edit"): the
ticked settings, then the main ones that are locked -- the size, seed, steps, CFG,
sampler, schedule, denoising strength and negative prompt; a WanGP macro's steps,
guidance and frames -- the rest counted (*Locked: steps, sampler, and 2 more.*), and
that only you can unlock one, by ticking it. Asked for a locked one, it says so and
leaves it out of its call. The system prompt says once that every setting a macro's
entry does not list is locked.

**A value only when asked** (2026-12-12: "I don't want the model to store any of its
settings or data in our cache if it's not requested to be changed or read"; "A prompt,
text, raw, should be seen ... But that's the only thing that gets seen by default").
No setting's value goes to the model unless the message's words ask about it -- a seed;
a size ("bigger", "16:9", "1920x1080"); steps, the sampler, the schedule, CFG or
guidance, denoising, frames, the negative prompt; LoRAs; literals; the checkpoint or
VAE; or "settings", "info" or "metadata" for them all -- and then for that request
alone, after your message and never saved with it (*As the user asked, as they are
now: seed=1234 (fixed in this conversation).*), so llama-server's cache of the
conversation is left as it was. A name written with an `@` asks nothing. A picture's
prompt is the one thing the model sees of its settings by default.

**Made with** (2026-12-13: "i would like the prompt that that macro was created with to be
in the macro. The LLM should be able to see it when i ask it to look at it or edit, but
otherwise, it should not"). A macro's editor shows, after Prompt and a Forge macro's two
literals, the prompt its snapshot was taken with: what WanGP's form held, or what the tab's Prompt box held without its LoRA
tags, or, for a macro saved with `.new` from a picture's settings, the picture's own. It is
read-only and folded to its first line, and a new snapshot's form shows it too. It is read
from the snapshot the macro keeps, so macros saved before have it; Retake snapshot brings
the new one, and `@NAME.update` leaves it. The model is told it only with a message that
names or pins the macro and asks to look at it ("look at @ltx.walk", inspect, examine,
review), to edit it ("edit @ltx.walk so it is night", "change the macro"), about its prompt
("what was its prompt?", "the same prompt") or about all its settings -- for that request
alone, never saved (*As the user asked, the prompt it was made with: ...*). "Make an edit
of @image.3", "look at @image.3" and "what is in the negative prompt?" ask nothing of it.

**Sizes** (2026-12-12: "the resolution needs to be based on what the generator
deeme acceptable ... from that list of allowable, our LLM should be left to
decide from whast is recommmended... which is a subset table"). Every macro has
two tables. **Allowed** -- nothing else ever runs: a Forge macro's, what its
tab's Width and Height sliders take (64 to 4096 a side on Txt2Img, 64 to 2048 on
Img2Img, in steps of Settings → Resolution Step, 64 unless you changed it), read
off the sliders at each run; a WanGP macro's, the sizes WanGP's own Resolution
list offers for its model, which Mini Paint NEO's bridge 1.24.0 hands over with
the snapshot. **Recommended** -- what the model is told and picks from: a Forge
macro's, nine shapes (1:1, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16, 21:9, 9:21) at 1, 1.5
and 2 megapixels on the sliders' steps -- MOSS-Image's own recommendation, and
Krea 2's until it says otherwise -- 27 sizes at Forge's default step; a WanGP
macro's, the sizes of its list WanGP itself calls recommended. The macro's editor
lists them under **Sizes it may choose**, each with a tick, all ticked at first;
untick one to keep the model off it, and every one to keep the macro's size. The
model is told the ticked ones by area and picks by what you ask -- bigger,
smaller, wider, taller, portrait, 16:9 -- from the size it is at now, which a message
that asks about a size is told for that request alone: a macro it names gives its own
and its newest run's here, else the newest picture's or video's, or each one the
message names (*[The newest, @image.7 by @krea.portrait, was made at 1344x768
(16:9).]*); given numbers ("1920x1080"), it may write them. A size the generator cannot make runs at the nearest one it can, and the
card says so (*1000x777 is not a size Forge's sliders take (64 to 4096, in steps
of 64): it ran at 1024x768.*); WanGP's nearest is found as WanGP finds it, the
nearest group of its list, then shape, then area. A size set by hand in the editor
is refused with the nearest one the generator takes. A WanGP macro taken before
the bridge said its sizes offers none until **Retake snapshot**, and runs at its
own size ([docs/28 §49](docs/28-conversation-plus.md)). A Forge macro snapshotted with
Hires fix's **Resize width to** and **Resize height to** set keeps its hires pass in the
run's shape: at another size both are the new shape at the area the snapshot's hires pass
reached (2026-12-14: "it looks like it was a widescreen image crammed into a portrait" --
Forge Neo upscales to exactly those two sides, with no crop, so a widescreen first pass
was squeezed into the snapshot's portrait). At the macro's own size too: two sides of
another shape than its first pass are put in the first pass's shape at the same area
(2026-12-19: a macro of 448x576 with Hires fix to 832x1024, 1.86 times across and 1.78
down, made every picture 4.5% wider than it was drawn -- "only increase the scale of the
image proportionally"; it runs to 816x1048). Two sides already in that shape, and one side
set alone, which Forge follows in the first pass's shape, are left as they are.

**Seeds** (2026-12-12: "also, let the model choose to fix the seed"; "lets give llm
the ability to fix or set a seed instead if random"). Every run's seed is drawn by
Conversation+ (0 to 999999999, which Forge and WanGP both take) and recorded, until a
seed is fixed: each picture and video keeps its own -- a batch's one more each -- and
the card says them; the line the model reads after its call says neither the size nor
the seed, and one a reply kept before that said them is read without them. The model
fixes one when you ask, or when you want a picture's look kept, with `seed="same"`
(this macro's last seed in the thread), `seed="@image.3"` or `seed="@video.2"` (that
picture's or video's) or a number. A
fixed seed stays for every later run of that macro in the thread -- "(fixed)" on its
card -- until a call gives `seed="new"` (or "random"), which goes back to a new one
each run there; a branch keeps the thread's fixed seeds. A seed asked for that cannot
be had becomes a new one for that run, said on the card. A seed fixed in the thread
comes before the macro's own: one that `@NAME.update` saved, and a WanGP macro's
snapshot seed unless it is -1; a Forge macro's snapshot seed was never used by its
runs. **Again** always draws a new seed and leaves the fixed one; **Re-roll prompt**
keeps the seed the call asked for, the thread fixed or the macro keeps ([docs/28 §50
and §54](docs/28-conversation-plus.md)). A message with the word "seed" in it is told
the seeds in use, for that message alone (*[Seeds now: @krea.cat 1234, fixed in this
conversation; @krea.dog 77, the macro's own. Every other macro draws a new seed each
run.]*); a macro the message names says its own in its guide, and no other message is
told, so llama-server's cache of the conversation is left as it was. `seed="@image.3"`
of a picture of yours reads the seed the settings it carried say -- an
`@object.info.attach` one's, or an `@object.info` one's -- and a message that asks about
a seed is also told the seeds its pictures were made with, else the newest's (*[Seeds
they were made with: @image.3 2210483.]*) ([docs/28 §55](docs/28-conversation-plus.md)).

**The Last line** (2026-12-12: "lets find a way to just have a last media
resolution printed in the learn menu, like an extra row in the top bar"). Under
the room's bar, *Last: 1344×768 · 16:9 · seed 2210483 · @krea.photo*: the newest
picture or video a macro made in the open thread, hidden until one has, and in
Learn's conversation ([docs/28 §52](docs/28-conversation-plus.md)).

The first build of this list ticked some settings on every new macro by itself
-- a Forge macro's size, steps, CFG scale, distilled CFG, sampler, schedule
type, seed, denoising strength and negative prompt; a WanGP one's size, seed,
steps, guidance, frames and negative prompt -- and a MOSS-Image macro's call ran
at 20 steps where its snapshot said 12. The first time this build reads your
macros it clears those ticks from every macro whose ticks are still exactly
those; ticks you chose are kept. The log says so once: *Conversation+: the
settings ticked for the model by default were cleared from 1 macro*. Since
2026-12-12 the size and the seed are ticked on every macro, new and old: the
first time this build reads your macros it ticks both on every macro whose
settings have them, once, and says so (*Conversation+: size and seed are ticked
for the model on 4 macros now; untick either on a macro to keep it as the macro
has it*); one you untick after stays unticked.

**Retake snapshot** (in a macro's editor) takes the tab's settings again as the
tab is now and saves them, keeping everything else of the macro and the ticks it
still has. A macro saved before its editor had a Settings list needs it once: its
snapshot may hold another extension's settings rather than Generate's own, and a
run of it stops with a sentence asking for it
([docs/28 §15](docs/28-conversation-plus.md)).

There are six kinds of request the model is told about:

| Kind | Made from |
|---|---|
| a new image | Txt2Img |
| an image edit | Img2Img, or Txt2Img with ImageStitch (said as *reference to image*) |
| a MOSS Ref | Txt2Img on MOSS-Image with MOSS Ref Fast on |
| a new video | WanGP |
| first frame to video | WanGP |
| reference to video | WanGP on MiniMax H3 Ref2VA |

**What the model is told.** A Conversation+ thread's system prompt ends with
how to call a macro and a **note** of each macro, one line taken from the macro
as saved -- its name, what it makes, its model, its About, and a fixed prompt,
how many pictures an edit reads or that it needs one (`@moss.fix: image edit,
MOSS-Image, "Fixes", up to 4 pictures`) -- never written by the model, and shown
read-only under **About** in the macro's editor. When nothing fits, the model
says so and suggests Snapshot as macro; it never makes up a macro, and it asks
for a picture a macro needs. A macro's **reference** -- its guide (how its model
wants to be prompted), what it lets the model change, its sizes and how a seed
is fixed -- is never in the system prompt, so editing any of it, ticking a
setting or turning BBox on or off never breaks the cache (2026-12-22: "we dont
need all that sitting in the cache!"). The reference goes with a message that
names the macro or pins it, and with one while a picture or video the macro made
is in play -- one you attach or name, your last attachments, or what the last
reply made -- so the model has it before it replies (2026-12-22: "if i mention
macro(s) or attach an image(s) created by a macro, I'd like its full content
handed to the LLM before it replies"). BBox's rules go with the message being
answered too: while it is on, the layout's shape and the macros that take one;
off, in a thread that wrote layouts, a line saying to write plain words; a
wildcard's and `@object`'s rules go with the message that has one
([docs/28 §101](docs/28-conversation-plus.md)). A macro
the model chooses itself gets its guide the moment the reply writes
`<macro name="NAME"`: the reply stops there, the guide goes on its wire just
before the call, and the reply goes on and finishes the call written that way
(2026-12-20: "If the model chooses the macro, i want it to use the how to
prompt from that macro as well"), once a macro a reply, at most eight macros;
the status line says *Reading how to prompt the macro it chose…* for that
moment, and the page and the thread never see the guide. On the wire it is in a
`<guide of="@NAME">` tag whose first line says it is not part of the reply, and a guide
the model writes itself -- in that tag, or as a message's *[How to prompt @NAME ...]* --
is taken out of what the page shows and the thread keeps, and its example call is never
run (2026-12-21: "i am seeing my "how to prompt" system prompt show up in replies more
often!"; [docs/28 §97.5](docs/28-conversation-plus.md)). A call the reply wrote
with words of its own runs those words as written, whichever macro it named, so
the calls of one reply run back to back with no pass of the model between them
(2026-12-14). The guide reaches the model in a second, short question only for
a call with no words of its own, one the check chose, or plain words where the
thread's BBox wants a layout -- and that question is written **ahead of its
lane**, while the calls before it draw, not just before its own picture. A
re-roll that goes on from the reply's words reads the guides the reply was
written with: the message's after the message, and each chosen macro's before
its first call.

**Pictures start as their calls are written** (2026-12-20). When the language
model runs where Forge's image model does not -- another card, the Intel GPU or
the processor -- each Forge call the reply finishes starts drawing while the
model writes the next. A call that cannot start so is passed over and starts
when the reply is saved, while the ones after it start all the same
(2027-01-02: "the first image does not start until all ten image prompts are
done being written"): a WanGP call (WanGP shares the language model's card and
can stop it), one waiting for Run under Ask first, or one whose prompt is still
to be written, such as plain words where the thread's BBox wants a layout. Only
a call that takes an earlier call's picture, or one of `@edit`, `@mask`,
`@upscale` and `@concatenate`, holds the ones after it too. `model_chain.log`
says which call waited and why. The saved reply keeps each started call that it
reads the same; one it reads otherwise, and every one of a reply that is not
saved, is stopped. On one card with the image model nothing changes.

**A reply is on screen from Send** (2027-01-02: "when i submit a message, i
would like for the reply to be populated ahead of time with placeholder"). Its
bubble is there at once, three dots until its first word; its words come as they
are written, and its gallery has a frame for each picture the moment its call
opens. The page used to ask every two seconds whether the words had begun, so
all of it could be two seconds late; the server now holds that question and
answers as the first word is written.

**Five ways, all at once:**
- name a macro with `@`, and it runs -- with your words as its draft if the
  model's reply does not call it;
- **Ask first**;
- plain words, where the model picks and chains as many calls a reply as you ask for -- and,
  when its reply calls none, is asked once more whether your message wanted
  something made;
- a fixed-prompt macro named alone, which is run without asking the model;
- a pinned macro, run with your words if the reply does not call it.

**Where things run.** Forge's macros run as Generate runs, one at a time, on
Forge's own queue and progress. WanGP's go into WanGP's queue through Mini Paint
NEO, which must be updated to its Conversation+ half, with WanGP running. A
picture never waits behind a video. The calls of one reply run in order, so
"make a picture, then animate it" animates the picture that was made. An edit
is the exception: when your message carried pictures, every edit its reply
calls edits them, whatever the call names (`@output.last`, `@step.N`, or an
`@image.N` the message did not carry), so "three variants of this" makes three
variants of your picture, never a variant of a variant (2026-12-14). A call that
names only pictures of yours keeps its own order.

**Several pictures for one edit, in the order you attached them** (2026-12-14:
"when i attach an image to a message, i need the LLM to know about them in the
order they were attached, so i can refer to them in my message, like "image 1", or
"the second image""). A message of several pictures is read as
`[picture 1: @image.12] [picture 2: @image.15] ...`, so "image 1" or "the second
picture" is the one you meant, and an edit is handed them in that order: on Img2Img
the first is the picture edited and the rest go to ImageStitch, on Txt2Img with
ImageStitch all of them go there -- Forge Neo reads the Img2Img picture and then
ImageStitch's as one list. A call names several as `picture="@image.3 @image.5"`.
Krea 2 is handed up to 3, MOSS-Image and Flux.2 Klein 9B up to 4, SDXL 1: past that the first ones go,
and the card says which were left out. An edit needs no picture: with none it runs,
and Forge decides what that makes ("edit models allows input images but should not
require it, let forge handle") -- it is not handed an older picture you did not name.
A video from a first frame still needs its frame.

**Flux.2 Klein 9B macros** (2026-12-15: "That model is able to support both text to
image and reference to image (edit)"). A snapshot of Txt2Img on Klein 9B is a New image,
with ImageStitch on a Reference to image, and of Img2Img an Image edit; it reads up to 4
pictures, Black Forest Labs' own limit for Klein. Its pictures are read while Forge's
Klein reference setting (`klein_do_reference`) is on, as it is unless turned off; a
snapshot with ImageStitch on and that setting off is refused in a sentence, and the
setting goes with the macro to every run as Krea 2's and MOSS-Image's do. Its LoRAs are
the ones Forge's `klein` UI Preset shows, or a base model of "Flux.2 Klein 9B". Klein 4B
is not a macro's model: it runs none of 9B's LoRAs, and a 4B checkpoint is refused at a
snapshot. A GGUF build whose header says nothing is known by "klein" and "9b" both in
its file's name. Creative Mode and Spatial Layout stay Krea 2's, off for Klein's runs
([docs/28 §68](docs/28-conversation-plus.md)).

**Qwen-Image 2.1 macros** (2026-12-16: "Let's add macro support for qwen 2.1 image and
edit"). Forge Neo's own Qwen-Image 2.1 is a sixth Forge family, with Klein's three kinds: a
snapshot of Txt2Img is a New image, with ImageStitch on a Reference to image, and of Img2Img
an Image edit. It reads up to 10 pictures, the Qwen team's own limit. Its pictures are read
while **[Qwen 2.1] Enable Reference** (`qwen21_do_reference`) is on, as it is unless turned
off; with it on an Img2Img run is an edit by instruction (Forge drops the picture as a
starting point), so it wants denoise 1, and a new angle, pose or style is asked for in
words. An ImageStitch snapshot with the setting off is refused, and the setting goes with
the macro to every run. Its LoRAs are the ones Forge's `qwen21` UI Preset shows, or a base
model that says 2.1; the 20B Qwen-Image before it is another model and is refused at a
snapshot. A GGUF build is known by "qwen" and "21" in its file's name. The chain recognises
it too (`mc_arch`'s `qwen21` row), so the Krea 2 guard refuses it by name under Creative
Mode and Spatial Layout, as it does every recognised model that is not Krea 2
([docs/28 §72](docs/28-conversation-plus.md)).

**MOSS Ref macros** (2026-12-22: "this should safe a new macro type for moss, so not image or
edit, but ref"). A snapshot of Txt2Img on MOSS-Image with
[MOSS Ref Fast](#moss-ref-fast-a-character-reference-for-moss-image) on is a **MOSS Ref**
macro: a new picture of the character in one reference picture. The reference is your
message's first picture, or the one the call names, or your newest earlier one; with none at
all its card says it needs one. It keeps the adapter, strength, size and the rest of the
accordion. Its how-to-prompt text asks for one line of tags that describe the finished picture
as new, never an edit and never how the person looks. With **BBox** on it is called with a
layout: the person, each part of theirs in the picture and each other thing get a box, and the
person's captions say only pose, expression and gaze, because on the real model a described
outfit replaced the reference's (2026-12-22: "Do you think we can use BBOX with this mode?",
"Yes add both"). A macro made before keeps its text; **Use system default** in its editor
brings the new one. Forge's own Reference Method for MOSS-Image has no part in it
([docs/31 §6 and §8](docs/31-moss-ref-fast.md)).

**Reference to video macros** (2026-12-23: "minimax h3 input image as reference (not first
or last image)"). A snapshot of WanGP on MiniMax H3's **Ref2VA** model is a **Reference to
video** macro first of all: a new video of who or what one picture shows, the picture never a
frame of it. A picture you attach without saying what it is for is the reference; of several,
the model chooses the one that shows best what the video is of. A first and a last frame go
with it when you ask ("create a new video with the reference image 1, and make image 2 the
last image"), and only then: when none of your last four messages speaks of one, a call that
gives a picture such a place is saved and run with it as the reference. The video takes the
reference's shape, WanGP's *First Reference Image ... defines Output Dimensions*, and the
macro's size is how many pixels it spends (2026-12-26: "i want our reference macro to use
first reference image as output dimensions", after a wide picture came out as a square). Ask
for a shape ("make it 9:16", "a square one") in one of your last four messages and the size
the model gives is run as it is; without one, a size in its call counts as pixels alone. A
first or a last frame gives the shape instead when there is one, and a size set by hand in
the macro's editor, *Take the picture's shape* unticked, is always kept. The card says the
size the finished video has. It wants a reference unless you say otherwise: say
"prompt only", "text only" or "no reference" and the model calls it with `picture="none"`,
WanGP's *Generate without Reference Images* -- with no frame either, its *Text Only*; "start on
image 1, no reference" keeps the frame. With no picture and nothing said about it, it takes
your newest earlier one, and with none anywhere its card says how to run it without. A
macro of Ref2VA made before is a first frame to video; its editor's **Makes** changes it.
FL2VA takes frames alone and does not offer the kind
([docs/28 §106](docs/28-conversation-plus.md)).

**Back to back, the model stays loaded** (2026-12-12: "If the model that is currently
loaded is the same, and the lora are the same values and strength, there should be no
reload!"). A macro carries the checkpoint and the VAE/TE list of the picture it was made
from, and Forge puts the tab's own selection back after every run. When the two differ,
Forge marks the model to be unloaded at the next run -- and the next run unloaded the very
model and LoRAs it then needed, moved 13.1 GB back and merged its 5 LoRAs again, run after
run. Now, during a Conversation+ run, when Forge still holds the model that run asks for, as
the last run left it, that mark is cleared and the model stays where it is, its LoRAs with
it; Forge's own LoRA loader still decides whether the LoRAs change. Nothing on the tab is
touched, and a run of another checkpoint or VAE/TE loads as Forge decides. The log says it
once a model: *Conversation+ kept … on the card with its LoRAs* ([docs/28 §61](docs/28-conversation-plus.md)).

**A picture keeps its reference settings** (2026-12-13: "if those aren't being set in the
PNG info today, then I need it to be saved by our extension so it can be reloaded or
fetched again for Conversation+"). Forge writes neither Krea 2's `[Krea2] Enable
Reference` nor MOSS-Image's Reference Method, nor the reference size, into a picture. So
every Krea 2 or MOSS-Image picture made from pictures -- on Img2Img, or with ImageStitch
-- now carries them in its PNG Info as `msr_krea2_do_reference` (or
`msr_moss_do_reference`) and `msr_reference_max_side`, and a macro made of that picture
(`@object.info`, `@object.info.attach`, `.new`) runs under them again, whatever the
Settings page says now. A Krea 2 picture made with Krea 2 Edit V2 before this, which
carries V2's own `Krea2 Edit V2` key, counts as made with Enable Reference on. V2's own
settings -- subject and scene boost and placement, fit, grounding -- were already in the
picture and come back as Forge's paste brings them back
([docs/28 §62](docs/28-conversation-plus.md)).

**What it keeps.** A picture is numbered in its thread (`@image.N`) and kept
whole beside the threads. Forge also saves it where your settings have
Generate save. A video (`@video.N`) stays where WanGP put it. Pictures and videos
are counted apart, yours and the macros' alike, and a video is never a picture a
macro is given: the model reads a message of yours with a video as `[@video.2]`,
never as an `@image.N`, and the badge on that message says `@video.2`. In the room, **@media**, **@image** and **@video** are the
conversation's own list (*@media, @image and @video*, above), and the room's @
list offers the macros and `@output.last`.

**The switch belongs to the thread.** A Conversation+ thread is Conversation+
wherever a message is sent from. A message sent from Conversation+ turns its thread
on, unless you turned the switch off by hand. Since 2026-12-15 naming a macro in
another thread turns nothing on: there the name is a word. Conversation+, the Forge Assistant's panel
and the WanGP studio draw the cards. LLM Studio's Conversation shows the reply as
the model wrote it.

**Its threads are a bank of their own** (2026-12-10). Conversation+ lists only its
own threads, and LLM Studio's Threads and Favourites, the Forge Assistant's ⋯ →
Threads and the WanGP studio's list leave them out (a view keeps listing the one it
is on). A thread started in Conversation+ is one of its threads from the start, and
a thread that becomes one -- a message named a macro, or the ⋯ menu turned it on --
moves to Conversation+'s list. Conversation+ opens on the thread you last had open
there for the character, else on its newest, else it offers **New thread**.

**The thread list** (2026-12-11: "I also need the ability to manage conversation+ threads in
the conversation+ view"). The name of the thread you are on stands on the top bar, and a press
on it (2026-12-29; until then a plain drop-down there, and this list behind ⋯) lists the
character's Conversation+ threads on the pop-over -- the starred first, then the newest, as
the head's list has them -- each with when it last changed, under a box that finds one by
the words of its title. Each row shows up to two pictures of what the thread made last
(2026-12-23): the first of each of its two newest replies that made any, a video's first
frame marked ▶, never a picture you attached. An
old thread shows its own as long as their files are there (2026-12-24). The list opens at once as the room last read
it, pictures included, and is read again behind that
([docs/28 §104](docs/28-conversation-plus.md)). A tap on a title or on its pictures opens it
(*Open now* marks the one you are on); the
star keeps a thread at the top, or takes it off; **Rename** changes a title in place (Enter
saves, Escape keeps the old one); **Delete** asks for a second press within three seconds,
and deleting the thread you are on takes Conversation+ to the next one in the list, or to a
new thread when none is left. Each change is sent against what the list or the room last
read: a thread that changed meanwhile is refused with the reason and the list is read
again, and nothing is sent again by itself. Nothing is held open: the list is read when it
opens and after each change ([docs/28 §35](docs/28-conversation-plus.md)).

**Old cards are kept** (2026-12-24: "fix the old picture cards first"). A reply's card, its
place in the Gallery and what an `@image.N` of it says come from the record of the job that
made it. The newest 2,000 are in one file; an older one now has a small file of its own,
and is read when its thread is opened. Until then the oldest were dropped, and their cards
with them. Those are made again, once, soon after Forge starts, or as their thread is opened:
from the reply's call, the thread's numbers, and the pictures, whose own settings say the
prompt, the seed and the size. Such a card says that some of what it ran with is not known
any more (LoRAs added in the conversation, literals, notes). An old video whose record was
lost shows its first frame and cannot be played there: it is still in WanGP's outputs folder.
Nothing is made up for a job with nothing left
([docs/28 §111](docs/28-conversation-plus.md)).

**As wide as the conversation** (2026-12-11). Conversation+ is drawn in the
Conversation tab's column, with its bubble width, text size and density, all from
Forge's Settings → **Model Chain: Forge Assistant**. *Compact* density, which until
now changed nothing, puts less room between messages and inside them, in the tab,
the panel and Conversation+ alike. **Aa** in Conversation+'s composer has its own
**Messages** and **Typing** sliders, 12 to 40 pixels, kept by this browser
([docs/28 §29](docs/28-conversation-plus.md)).

**A message's actions.** Tap a message in Conversation+ for its row: **Retry** and
**Continue** on a reply (an earlier reply is carried on in a branch of its own),
**Edit** on a message of yours, then **Branch** (a branch of everything up to
it), **New thread**, **Copy**, **Two rows** (a reply with a gallery), **Delete** and **Delete from here**. The two deletes
ask for a second press within three seconds (*Delete 2? Press again*). Branch, and
Continue on an earlier reply, open the new branch.

**Edit sends your message again, and keeps what was there** (2026-12-25: "When I choose
to send again by editing my message, I don't want the conversation that took place after
to disapear, instead, treat it the same as if I told the LLM to 'retry'. So I should see
that ability to switch between the different versions of the message I sent, with the same
control to switch between them that the replies have"). Edit opens the message editor with
your words, every picture the message carries and one way to finish, **Send again**: a reply
is written to the new words, and
your message as it was, with everything after it, is a **‹** away beside it. It is a branch
underneath -- everything before the message, copied -- but the same conversation on screen,
under the same title. The pictures are a row over the words: ✕ takes one off, + or a paste
adds more, eight a message at most (2026-12-26: "i cant even see all of my attachments. I
want to see them all, and be able to delete, or add more"), and what is added and not sent is
given up. An edit that changes nothing, or leaves no words and no picture, keeps the editor
open with the reason. Until then the editor had a second way, **Send here**, which deleted
every message after yours; to delete them, press **Delete from here**. The conversation
stays on screen all the way to the new branch, on a slow connection too: a branch this page
has not read is drawn from what is already on it until it has (`Store.moveTo`)
([docs/28 §116](docs/28-conversation-plus.md)).

**While a reply is being written** (2026-12-28: "when LLM is replying I can't navigate the
threads branch or see actions by tapping the reply component. I know it's live, but I need it
to still work in all scenario"). A tap on any message shows its actions, the reply being
written included. Another thread, a new one, **Branches**, and **Branch** on an earlier message
stop nothing, and the reply goes on. **‹ ›** beside a reply being written again turns to the
versions before it, the one being written last; the one you turned to stays as the reply ends,
and is then the thread's. **Retry**, **Continue**, **Edit**'s Send again and the deletes change
the thread, so the reply being written is stopped first, its words kept
([docs/28 §122](docs/28-conversation-plus.md)).

**Branches** (2026-12-25: "need a way to navigate all of these internal to thread branches.
I can think of there being a special tree / branch layout I can trigger to see all the
branches and I can tap at once each node to see what message that branch spawned from").
While a conversation has more than one, **Branches** and their number are under the top bar's
**⋯**, and the *2/3* beside a message opens the same view on that message. It is the
conversation as a tree: a row a stretch of messages with nothing parting in it, under the
row it goes on from, with the branch on screen in the accent down to *You are here*. A tap on
a row says the message it branches from, and marks it in the tree; shows its own words in
full; and offers **Go to this message** and, for a branch no other shares, **Delete this
branch**, which asks a second press. A reply's versions that nothing goes on from are there
too, and so are a row's newest pictures. Every branch lists the ways beside a message in the
same order, so *2/3* is the same one wherever you are. The thread list and the Gallery have a
thread and its branches as one: Rename, the star and Delete go to all of them, and Delete
says how many ([docs/28 §116](docs/28-conversation-plus.md)).

**Your tools in an edit** (2026-12-25: "add the ability for me to call tools inside of
the edit of a previous message. So if I type @f then that should start the drop down
menu for @forge.lora"). Typing **@** in the editor opens the lists it opens in the
composer, over its box: macros, `@forge.lora`, `@object`, `@wildcard`, `@deepvision` and
the rest, and with `@image` or `@video` the conversation's pictures and videos. The edited
words are then read as a new message's are: a picture they
name is attached after the message's own, a file is read again, a LoRA is added, and a
name that cannot be used is refused in the editor, nothing sent. A picture that was on the
message only because its old words named it goes when the new ones do not. `@NAME.update`
and `.new` save a macro and send nothing, so an edit does not offer them; **Wildcards…**
and the picture notes open from the composer
([docs/28 §115](docs/28-conversation-plus.md)).

**Retry** writes a reply again. The newest is written again where it is, and the
one it replaced is kept behind ‹ › beside the reply (*1/2*); so is an earlier one,
with everything that came after it, in a branch. A retried reply's macros run
again ([docs/28 §30](docs/28-conversation-plus.md)).

**One gallery a reply** (2026-12-21: "I have only one sub component "in reply card"
gallery. Just stack them all left to right, tapping one loads its prompt for drop down
and buttons activate for it, as well as status represent.. The content should reflect
the selected card"). A reply has one card whatever its macros made. Along its top is
its gallery: every picture and video of every call, in the order the reply wrote its
calls, and every run made after -- Again, Re-roll prompt, the Reroll's passes -- at the
right end. The card under it is the selected picture's run: its macro, its status,
*Its prompt*, the size and seed line, and its buttons. The selection follows the run
being made until you tap one; then it stays on yours until you press Again or
Re-roll prompt. **Stop all images** (or videos) stays on the card while any of the
reply's runs is still to be made, whichever is selected. With more than one picture,
the Clipboard's scrubber on its side moves the gallery along, and so do a swipe, the left
mouse button pressed on it and dragged, and a sideways wheel (2026-12-24: "press down and
drag left and right. Holding in one place should still have its current action of attaching
to my reply"; [docs/28 §112](docs/28-conversation-plus.md)); an upright wheel over it scrolls the conversation (2026-12-21: "I want
the scroll to only accept left right scroll or drag actions"). **Picture height**, a
slider under the gallery, makes every cell larger or smaller as it moves, from 64 to 720
pixels and never more than four fifths of the window, 240 until you change it, kept by this
browser ("Lets just put a smooth size scrubber"). Every cell is a square, a picture or video
whole inside it at its own shape: a 21:9 one runs the cell's width with bars over and under
it, a tall one has them at its sides (2026-12-23: "The media should all live in square cells
and fit into them"; [docs/28 §105](docs/28-conversation-plus.md)).
**Nothing that comes scrolls it** (2026-12-30: "I want to see the content populated in place, I
should not be scrolled when new content arrives. Stay in view"): a picture fills its own frame and
the row stays where you have it, until you swipe, tap one cut by its edge, or press Again; it
followed the run being made until then. **Two rows**, among a reply's buttons (the same day: "I'd
like a "row" button that toggle two rows of gallery so I can see more content"), lays every reply's
gallery out in two rows, down each column and then along, with the one slider and the one scrubber
for both, and **One row** puts it back; this browser keeps it
([docs/28 §131](docs/28-conversation-plus.md)).
The card's macro, status, prompt and buttons show while its reply shows its own
actions, and hide with them ("The reply and the message media gallery options should
show / hide at the same time"): a tap on the reply's words, or on its card anywhere but
a picture, a button, the slider or the scrubber, shows both, and the next hides both;
a tap on another message moves them there. In the WanGP studio the newest reply, whose
actions always show, shows them too; a card waiting for **Run** always shows them
([docs/28 §98.1](docs/28-conversation-plus.md)). A video is its first frame marked ▶, kept as a
small copy the moment the video is made (2026-12-24: "I would rather them actually use a cached
thumbnail instead of trying to load the whole video"): a tap plays it there and again pauses it,
and the video itself is loaded only then, or for full screen or a save. A tap on a picture
selects, a double tap
shows full screen, a hold attaches. The gallery's pictures are small copies, asked for
only as they come near ([docs/28 §97](docs/28-conversation-plus.md)).

**Drawn as soon as it is known, and kept** (2026-12-21: "as soon as the structure of
the reply is known, the UI should be painted on display and filled with waiting state
for missing content ... an always keep rule"). As soon as the model writes a macro's
name in its reply, the gallery has a frame for each picture that call will make, at
the picture's shape, saying *Waiting for image…* or *Waiting for video…*, and then the
picture fills that same frame. Frames are added and filled, never drawn again or taken
out, so nothing in or under the card jumps as pictures come. The reply's words no longer
show its calls (`@krea.cat` lines): the gallery does
([docs/28 §91.4](docs/28-conversation-plus.md)).

**How far each one has got** (2026-12-21: "A progress bar right on that media would be
good. started at 0% up to 100% when the media is done being generated"). A waiting frame
has a bar along its foot and the percent over it, for its own run whichever run the card
shows: 0% while its run waits its turn, waits for Run or has its prompt written, then
Forge's share or WanGP's, never going back, and 100% once it is made, while the picture
is on its way to the page. A frame too short for both shows the percent alone; a WanGP
run that reports no steps, a moving bar
([docs/28 §99](docs/28-conversation-plus.md)).

**A picture set up as its call opens** (2026-12-21). The moment the model writes a
macro's name, the picture is put first in its queue and set up -- its macro, the
pictures it takes and its size, shown on its card -- and it waits only for the words of
its prompt (*Its prompt is being written…*); as the call closes it starts. A call whose
prompt needs another pass of the model, or a fixed prompt, starts as before
([docs/28 §91.1](docs/28-conversation-plus.md)).

**No names under pictures** (2026-12-11: "I need my view to be compact, so i cannot waste
space on titles / name spamming"). What a card made has no words under it -- in
Conversation+, the Forge Assistant's panel and the WanGP studio, and in a row of a card's
runs -- and its number is kept where it takes no room: what a pointer resting on it is told
(`@image.3`; *Run 2 · @image.5* in a row) and what a screen reader says. A picture attached
by a hold keeps its outline and its *Attached* pill, and the run a card is on has a short
bar in the accent under its tiles in the row ([docs/28 §35](docs/28-conversation-plus.md)).

**A hold attaches it** (2026-12-10). Hold a picture or a video a macro made for half
a second, or right-click it, and it goes with your next message -- in Conversation+,
the Forge Assistant's panel and the WanGP studio, in full screen and in the row
above, and on a picture of yours. In full screen only a hold attaches: a right click
there is what a remote desktop sends as two fingers land to scroll (2026-12-21: "This
gesture collides with two finger drag to scroll, when remote!"; [docs/28 §98.2](docs/28-conversation-plus.md)). It is outlined in the accent, and the composer
has its picture: what is attached is one row of thumbs over the box, each with a ✕ in its
corner, its name in its title (2026-12-26: "I would be okay with a strip of thumbs and x
buttons only"); in the panel a line that names it (*Attached: @image.3*). Hold it
again, or press its ✕ in the composer, to take it off. Another held goes beside it,
up to eight pictures a message, beside any you uploaded too. A video goes alone:
holding one asks before it replaces what is attached, and a picture held while a
video is attached asks before it replaces the video. A press that
moves is a swipe or a scroll, a double tap is still full screen, and the browser's
own menu never shows. It goes by its number: the server sends its own copy, as for a
named one, and nothing is typed into your message.

**Its prompt goes with it** (2026-12-10). A picture or video a macro made, held or
named in your message, carries the prompt the model wrote for it -- never the
macro's literals, which are not the model's. It is kept with your message and goes
with it, after your words: *[@image.3 was made by
@krea.cat from this prompt: A grey cat asleep on a windowsill]*. In a later prompt the
message is the picture's number, and the prompt goes with the message being answered
while the picture is in play (since 2026-12-19, *Notes only while their picture is in
play*). Every view shows it
folded under your picture (*Made by @krea.cat*), and pointing at its thumb in the composer
says it before you send. An edit that takes the picture off, or puts another on, takes the prompt with
it; a branch keeps it. A picture of yours, and one whose job is no longer kept, has
none. The log names the macro, never the prompt.

**Batch size and count** (2026-12-10). The bar has **Batch size** and **Batch count**
each 1 to 10, for the thread open, and every Forge
macro's run in the thread makes Batch size pictures, as Generate's own Batch size does; since
2026-12-17 the count is replies to your message (below). A
WanGP macro makes one video a run: its size is always 1, and its card says so in a
sentence when the bar says more (2026-12-14: "make size always map to 1 with a graceful
message"). A card says its batch (*4 ×
2*); Again and Run under Ask first use the bar as it is when pressed. The pictures
are the batch's alone -- the grid Forge can put in front of them, and anything a
script adds after them, are left out -- and they are numbered in a row, which the
model reads as one range: *[@image.5 to @image.12 made by @krea.cat]*.

**Count is replies to your message** (2026-12-17; until then it re-rolled each call's prompt,
[docs/28 §27](docs/28-conversation-plus.md)). The user: "tell the LLM how many times to auto
'retry' its response. So if i tell it to make ten images with batch count 2, then i should get
two replies, each with ten images", and "make sure they give the LLM the ability to compose the
most fresh prompt, so it does not get influenced by an effort to create the same thing already".
With Count above 1, each message you send (or send again) is answered that many times: each
reply a version of the reply to your message, written from the conversation as it stood at your
message -- it never reads the replies before it -- with a seed of its own, and each running its
own calls at the bar's Batch size and Reroll. A reply that makes nothing is answered again too; a
Retry you press is one reply. The next reply is written while the last one's pictures are made,
and the conversation's window moves only after the last of them. A result written into the
conversation as one reply ends no longer stops the next: it is begun again on the conversation as
it is then ([docs/28 §73, §79](docs/28-conversation-plus.md)).

**Swiping between replies and branches** (2026-12-17: "a swipe gesture, that swipes the message
and all message after it in the same branch ... Even though they are really different threads,
i am navigating them in one page"). Beside a message with more than one way on -- to the right of
a reply, to the left of yours -- ‹ n/m › is always drawn at the message's foot, held at the
view's foot down a long message (2026-12-17: "something that is always present, that does not
require me to tap anything to see it"; "I want it to be lower on the screen. That's where my
finger actually is"); it and a sideways swipe on the words move through them: the reply's versions, and what the other
branches have in its place, your message sent again among them (`mc_plus_tree.ways`). Beside yours
the three are in a row, one line tall, so they never cover the reply above. Turning to a version later messages do not follow makes a branch of everything before
it and that version alone, and the room goes there; a version another thread already goes on
from opens that thread. The message you turned stays where it was on the screen, and the
room's thread list shows a family once ([docs/28 §74](docs/28-conversation-plus.md)).

**The strip** (2026-12-17: "above the composer below the 'jump to latest' ... Near my thumb, so
i can flick scroll ... make it compact, make it hidden when not needed"). A round button with four
squares in the composer's row, drawn as the paperclip and **Aa** are, shows or hides one sideways row of every picture and video of the conversation and its
branches, each once, a small number marking each of your messages before what came of it
(`GET …/plus/strip`, `mc_llm_media.strip`). A tap shows one full screen, moving through all of
them, with **Go to message**: the reply that made it, that version shown, in the conversation on
screen when it is there, else in the branch it was made in. Since 2026-12-29 ("need to contain every
image created in that thread, regardless if it was internally branched") there is no most (it had
been the first 600), what a stopped reply had made is there too, the strip looks again while any
branch is still making something, and the last picture of the last reply on screen is the last of
all. The Gallery lists all of a thread's (it had been 400 a branch) and has **Go to message** too. A hold
attaches it ([docs/28 §75](docs/28-conversation-plus.md)).

**LoRA schedules in a WanGP macro** (2026-12-10). A WanGP macro keeps each LoRA's
strength as WanGP writes it: one number, a strength a guidance phase (`1;0.5`), one a
step (`1,0.8,0.6`), one a step in each phase (`1,0.8;0.7,0.5`), or branches with `:`
-- as your Wan2GP plugin writes them (2026-12-10: "need my macro to support step wise
scheduling"). The macro's editor has a text field for it where a Forge macro has a
number, with an editor of its strengths under it (below), and **Macros…** says *2 LoRAs, 1 scheduled*. While a macro's LoRAs are its
snapshot's own, a run hands WanGP none of them, and WanGP runs the multipliers it
recorded exactly; once you change one, every LoRA goes with its own token. Until
then every run flattened a schedule to its first strength: a macro taken before has
its snapshot's schedule back wherever its strength is still that schedule's first
number. Forge's LoRAs keep one weight, since Forge has no strength a step. Needs
Mini Paint NEO's update ([docs/28 §23](docs/28-conversation-plus.md)).

**A LoRA's strengths by phase and step** (2026-12-24: "I want to be able to edit the
schedule the same way I do in our lora plugin in wan2gp, directly editing strength, phase,
schedule for LTX and minimax lora"). In a WanGP macro's form, new or edited, each LoRA has a
button a phase under its row, saying its strength or *∿ Per step*. A press opens it: **One
strength** -- a slider from 0 to 1, − and + by 0.01, a number from -10 to 10 -- or **Per
step**, a bar for each step that phase runs. In **Tap** a bar pressed is chosen and set
below; in **Drag** it is pulled up or down, the other steps moving by *Others follow*. **Fill
from phase 1** has phase 2 go on from the end of phase 1; **Copy** and **Paste** give another
LoRA the same. The steps are the ones the run has: 8 and 3 on LTX 2.3 and 2.5 Distilled,
whatever the counter says; on MiniMax H3 the snapshot's step count and its *Phase 2 Steps*.
The text field holds what is saved and can be typed in as before, and opening an editor
changes nothing. A list of another length is shown as WanGP spreads it; branches (`:`) are
the text field's alone. The plugin's groups, its on/off switch and its picture and sound
strengths are not here ([docs/28 §109](docs/28-conversation-plus.md)).

**Saving over a macro** (2026-12-24: "I should be able to save macro and overwrite an
existing macro of the same name"). A snapshot saved under a name a macro of yours has asks
*There is already a macro called @krea.cat. Replace it?*, and **Replace** puts it in that
one's place; its About stays if yours is empty, and its how-to-prompt if you changed nothing
in the form's. Of the same model on the same tab it is still the same macro to a
conversation: its cards, its fixed seed and the LoRAs chosen for it there stay. In **Edit**,
a macro renamed to another's name asks too, and the other is deleted. `.new` and **Save as a
new macro…** replace when the same is sent or saved a second time.

**Re-roll prompt** (2026-12-10). A finished card whose prompt the model wrote has
**Re-roll prompt** beside Again: the same message, the same conversation up to it,
a new prompt with a new seed, and a new run with it (2026-12-10: "I want for the
exact same message to generate a brand new prompt"). A prompt the reply's call
carried is written again from the reply's own words up to that call, so the model
writes on where it wrote it; one the macro's guide wrote is asked of the guide
again. A fixed prompt has nothing to re-roll. llama-server's cache holds the
conversation, and reading it up to that reply sets it aside, so it is said where
it happens: the card says *Re-rolling its prompt: setting the conversation aside,
reading it up to this call…* with how far, then *writing it again…*; afterwards
the conversation is read again in the background, and every status line says
*Bringing the conversation back after the re-roll…* with how far. A message sent
meanwhile waits for it, and says so ([docs/28 §24](docs/28-conversation-plus.md)).

**A re-roll keeps the conversation in RAM** (2026-12-17: "should we revisit this idea
of having a separate cache? like a backup cache"). Reading the conversation again after
a re-roll -- every message after the call, every picture in them encoded again -- was the
slow part. Before a re-roll, the slot llama-server holds the conversation in is now saved
with its own slot save, as a file on the RAM disk the conversation caches are kept on;
the re-roll is sent to that slot; after it llama-server restores the slot from that file,
which is a copy, seconds where the reading was most of a minute. *Bringing the
conversation back after the re-roll…* still says it, and a message still waits for it. A
Count of re-rolls saves once and gives back after each; a message, reply or cache update
in between makes the copy stale and the next re-roll saves afresh. The copies share the
space Setup gives the conversation caches -- the saved caches make room for them -- and
the conversation used least recently goes first. It needs **Conversation caches** set to
*RAM disk* with a RAM disk folder: with caches *Off* nothing is written anywhere, and a
re-roll reads the conversation again after it, as before -- as it does without room, or
when llama-server refuses ([docs/07 §81, §82](docs/07-llm-studio.md)). (The first build,
the same day, kept the bytes in this process and wrote the file into the saved caches'
folder on the models drive for a moment; the user asked that nothing of it touch the
SSD.)

Only one write at a time (2026-12-18). The user's re-roll pass froze the room: its backup
and the reply's save went to llama-server in the same second, and llama-server never
answered again. Now:

- A backup waits for any save being made.
- When the conversation's saved cache already holds the conversation as it stands, that
  file *is* the backup, and nothing more is written; a save still waiting is made at
  once and used.
- A llama-server that does not answer its slots question in 10 s gets no save and no
  backup, and the conversation is read again after the re-roll instead.
- A RAM disk that does not report its free space in 5 s gets no save and no backup.

**A llama-server that stops answering is stopped.** Every reply is watched. One that
has brought nothing for 30 seconds has llama-server asked whether it is there, every
15 seconds. After 2 minutes with no word and no answer, the reply fails with *llama-server
stopped answering for 2 minutes … It starts again with the next request.*, llama-server
is stopped, and the card is given back. Until then, a frozen server held the card, and
every reply and picture waited behind it until you gave up
([docs/07 §84](docs/07-llm-studio.md)).

**Reroll on the bar, and the card's presses** (2026-12-17: "let's say I have a retry reply set
to 3 and reroll set to 2. I expect to get 3 replies that have 2 rows in them each for each
image"; "it creates 3 images, then rerolls, then creates 3 more, then rerolls. The LLM reply
should stay the same"). The bar reads *Batch [size] × Reroll [n] × Count [n]*, each 1 to 10, kept
by the thread. With Reroll above 1 every call of a reply that is not a fixed prompt runs that
many times, on its card, in passes: the reply's calls once each with the prompts it wrote, then
every call once more with its prompt written again, and so on. The reply's words stay as they
were. Each pass after the first is one continuation of the reply from its first call -- every
call's prompt written in one go, with a new seed -- and the conversation's slot is given back
once after it ([docs/07 §81](docs/07-llm-studio.md)): Reroll 4 sets the conversation aside three
times. The passes are written while the pass before them is made. Count still multiplies whole
replies, each with its own passes. Ask first's **Run** starts every pass of its card. On a card,
**Again** is one run at the bar's Batch size with the prompt it ran and a new seed; **Re-roll
prompt** is the bar's Reroll of runs, each with its prompt written again. A fixed prompt runs
once, and its card says so. The bar is the thread's whose card was pressed, a branch's in a
branch ([docs/28 §79](docs/28-conversation-plus.md)).

**How far it has got.** A Forge macro's card shows Forge's progress and its live
preview. A WanGP macro's card shows how far the whole video is, while WanGP makes it:
*Step 4 of 8 · First pass of 2 · 22% · 0:42, about 1:03 left*, over a bar that fills,
or moves while WanGP has said no share. WanGP counts each phase on its own -- the prompt,
each pass, the decoding -- and each goes to 100%; here each is its part of the video, so
the share only grows and is at most 99% until the video is there. The shares are
estimates ([docs/28 §119](docs/28-conversation-plus.md)). It shows nothing while the
job waits in WanGP's queue. It needs Mini Paint NEO's bridge 1.22.0, reinstalled from
the WanGP tab once; an older bridge shows WanGP's stage alone, as before ([docs/28 §25](docs/28-conversation-plus.md)).

**Saving.** A picture a card made has the gallery's two buttons: at its top left
**⬇ Download**, or **⬇ Folder** when the Gallery Quadrant saves to a folder
(Settings → Model Chain: Gallery Quadrant), and at its top right **💾 Save**, into
Forge's Save folder (Settings → Paths for saving). A video has the first alone. A
picture is saved as `<macro>-<job>-1.png`, a video under WanGP's name, and nothing
is ever written over another file.

**Full screen.** Double tap a picture or a video -- a card's, a picture of yours, or
a message's picture in the WanGP studio -- to see it alone over the whole of the
browser's window, and double tap again, press ✕ or Escape to leave. **⛶** in the
corner takes the browser's own full screen too, over its tabs and address bar, or
gives it back, and the browser remembers which (2026-12-29: "not working, its still very
slow" -- asking the browser for it as a picture opened held the picture back for over
three seconds; it shows first now, and by itself nothing asks). In focus mode the page
has the whole screen already, and there is no ⛶
([docs/28 §130](docs/28-conversation-plus.md)). It
moves through every picture and video in the conversation on screen, in its order -- this branch
alone, one you shared twice in both its places; the strip and the Gallery step through everything
(2026-12-11): swipe, press ← or → (a remote's D-pad too), or press ‹ › on the
screen, and *3 of 17* in the corner says where you are. **What is made while it shows** joins
its end, and *1 new ›* in the corner goes to the newest (2026-12-30: "I want the full screen view to
know when new content is arrived"); a reply whose new version takes its place, by Count or Retry,
leaves you on the picture you are on with the new ones after it
([docs/28 §131](docs/28-conversation-plus.md)). A video there plays and
pauses by a tap, with Play/Pause, a scrubber, the time and the sound in a bar, and
**Hide controls** / **Show controls** to put the bar away or back, which the browser
remembers; Shift with ← → moves five seconds (the arrows alone used to). On a card,
a tap plays or pauses its video, and its own controls along its foot are its own
([docs/28 §28](docs/28-conversation-plus.md)).

**The gallery's zones over a picture** (2026-12-21: "I want the gallery buttons there
... Basically the same transparent button overlay as text to image tab!"; "don't apply
the gallery tap areas to videos ... swipe should still work ... I would like that
gesture to not trigger the buttons"). Full screen over a picture has the Gallery
Quadrant's five tap zones: **⬇ Download** (or **⬇ Folder**, as its setting says) at the
top left, **✕ Back** to the conversation in the top middle, **💾 Save** at the top right,
**◀ Previous** and **Next ▶** along the bottom. Their words show for half a second when
the first picture shows. A tap or the mouse draws nothing over a zone (the same day: "do
not render those semi transparent overlay when I tap a tap area"); at either end a tap does
nothing, and Forge's Save of a picture of yours says why, ⬇ downloading it. A tap
is its zone's once it is clear no second tap is coming, 300 ms after it, and a double tap
anywhere leaves full screen (the same day: "double tap action should be short enough that if
I tap once and wait, than a single tap goes through to gallery buttons, but a double tap
exits back to Conversation view" -- [docs/28 §93](docs/28-conversation-plus.md)), so two
quick taps on Next leave rather than move twice; a swipe moves and presses no zone;
a hold still attaches. The zones are always the whole view, however wide the window: no
pad at one side and nothing to drag ([docs/28 §95](docs/28-conversation-plus.md)). A video
keeps its own: a tap plays or pauses, a double tap leaves, ‹ › and ✕ on the screen
([docs/28 §91.5](docs/28-conversation-plus.md)).

**The wheel zooms full screen** (2026-12-21: "give the conversation + full screen gallery
some scroll wheel zoom support"). The wheel over a picture or a video full screen zooms it
around the pointer, up to eight times its size, a trackpad's pinch too; zoomed in, a drag
moves it, never past its edges, and is not a swipe; the next one shows whole; the wheel over
a video's bar zooms nothing ([docs/28 §92](docs/28-conversation-plus.md)). Since the
next round ("It should simply zoom into the area of the screen I'm scrolling. When release
it should stay there. Right now it jumps and resets alot") the wheel's turns with no gap
over 250 ms are one gesture, which zooms around where it began however the pointer drifts --
a remote desktop moves it with the two fingers that scroll -- and stays where it is left; a
small turn back within it is none; for 600 ms after the wheel a tap presses no zone, and a
press the wheel turned under is no swipe, tap or hold. Zoomed in, a drag let go of while
moving glides on and slows ("some momentum so I can flick drag the full screen image when
zoomed in"; [docs/28 §98.3, §98.4](docs/28-conversation-plus.md)).

**Tap, then drag, to zoom** (2026-12-21: "single tap and follow by a drag up or down. the
length of drag is the zoom amount. Down is zoom in, up is zoom out"). A tap and, straight
after it, a press at the same place dragged down zooms what full screen shows in, dragged up
out, by the drag's length -- 100 px about 2.7 times -- around where it was pressed, up to
eight times and back to its own size, and it holds where it is let go. The tap before it
presses no zone and pauses no video, and the drag's release is no double tap, wherever it
ends; dragged along instead it is a swipe, or zoomed in a drag that moves it
([docs/28 §100](docs/28-conversation-plus.md)).

**Where you are stays where you are** (2026-12-13). Leaving full screen puts the room
back on the picture or video you opened, where it was on screen, whatever you moved
to in the view and whatever came meanwhile -- runs of a count made, messages added,
the window grown by the browser's full screen. A reply's gallery you opened it from
stays where it was, as one you have moved does. Opened at the end with nothing new
since, the room is docked again; with something new, **Jump to latest** says so.
Away from the end, only your own scroll moves the room: a message drawn again, a
picture arriving above you, a window grown under you or a message you send leave it
where it is, and the browser putting you at the end does not dock you -- your own
scroll there, or **Jump to latest**, does. Docked, it stays at the end.

**Room kept under you** (2026-12-20: "the card redraw a lot and I get scrolled to
different locations when am waiting on reply to finish, or media, or requesting re
roll or again ... reduce unwanted jumping while also respecting our sticky to bottom
rules"). When what is under you gets shorter while you are away from the end -- a
reply cleared for Again or a re-roll, a card that loses a line -- the browser would
have to pull the conversation up to its new end, and you with it. The room keeps
empty space under the conversation instead, as much as your place needs, so what
you were reading stays where it was on the screen; the space goes as you scroll
back up through it or the conversation grows into it. The pull the browser makes
when something shrinks is the layout's, never yours: it neither moves your place nor
docks you, even while your finger is on the screen. At the end of that space a wheel
turned down, a finger moved up, or ↓, Page Down, End or Space docks you, as reaching
the end does; Jump to latest takes the space away and docks you. Docked, nothing
changes: the room stays at the end as replies, pictures and re-rolls arrive. The
panel's transcript keeps its own rule ([docs/22 §3.63](docs/22-forge-assistant.md)).

**Taps and scrolling while pictures are being made** (2026-12-13). A double tap on a
picture opens it even when a run ends or the next starts between your two taps: a
reply's gallery does not slide to the new run while you are pressing or tapping, and
goes to it once you have let go; a picture drawn again meanwhile counts as the one
you tapped. A single tap on a picture in the gallery selects it without moving the
gallery, and so do runs starting and ending: the card, while a run of it is still
being made or it shows a run you chose, never grows shorter; once neither, it is its own height again, so no empty room is left under
**Again** and **Re-roll prompt** (2026-12-15). Scrolling yourself, what changes above
you meanwhile is put back as it is when you are not, and the **Last:** line coming
over the box you write in leaves you where you were on the screen.

**The @ list's history** (2026-12-15: "if I type @d and I've been using layout over and
over, it should be the first result closest to the input field in order ... The images
should be per thread, whereas the tools should be across all conversations"; "a rolling
window of the last 50"; "at the server level"). Every Conversation+ message -- and every
message of saves alone -- is read for the @ names it used (`mc_plus_history`, in the LLM
data folder's `plus-history.json`): tools -- your macros and their `.update` and `.new`,
`@deepvision` and its tools, `@wildcard.NAME`, `@forge.lora.NAME`, `@object.FILE` -- in
one list for every conversation, and `@image.N` and `@video.N` in a list per thread, each
the last 50. The room's @ list ranks its rows by how often each is in its list, the latest
use breaking a tie, and draws them the other way up: the likeliest at the bottom, nearest
the box, where the keys start; one not used lately keeps the list's own order above them.
The pictures-and-videos list does the same under its newest. A thread's list goes with
the thread, a branch keeps a copy, and **Clear @ history**, under **The @ list** in **⚙**
Settings, erases them all on a second press.

**The room's top bar** (2026-12-15: "We dont really need the conversation+ controls to
always be there ... a top bar that only shows up when you drag / scroll down on the view
... I want the conversation thread and the reply area to be the full view"). The room's
head and its bar are one top bar laid over the top of the conversation, which takes the
whole room from Forge's tab bar to the bottom of the window: LLM Studio's own bar is not
drawn while Conversation+ shows. On the bar are **☰** (LLM Studio's workspaces), the thread
you are on, **New thread**, **Batch**, **Reroll** and **Count**, **LoRAs**, **⚙** and **⋯**, one line, or
two where the room is narrow, New thread a + there (2026-12-26: "Things i need on top layer?
LLM Studio settings, thread switcher, new thread button, batch size / re roll / count, Loras,
conversation+ settings ... everything else can be combined"). **⋯** holds the rest: the
character's name, BBox and Pin, Branches, Gallery, Macros…, Learn and LLM Studio's
model chip, with a dot on it while BBox is on or a macro is pinned. **Ask first** is the first
switch in **⚙**, the thread's own as before. The top bar is put away until it is asked for: a finger dragging the conversation
down and held for half a second, a wheel or the scroll bar kept going either way for half a
second, a key held down, or a key that goes back (2026-12-24: "require only 0.5s, 1s is too
long!"; a second until then. 2026-12-17: "Drag down makes it appear, drag up
make is hide ... only appear when i drag down and hold for 1 second"; 2026-12-21: "Any
scroll down that continues input for 1 second"). A new scroll forward puts it away again,
and so does the newest message unless it was asked for there -- never the room keeping their
place as pictures come; it stays while there is nothing to scroll, and while one of its
controls has the keyboard. The status line and the **Last:** line are not in it: they
stay over the box you write in ("i still need the status bar for the conversation").
**Jump to latest** floats over the foot of the conversation and takes no room, and
messages fade out at the conversation's bottom edge rather than stop at a hard line, over
9 px (2026-12-26: "Reduce it by half"). Its top has no fade, and the bar no shadow under it
(2026-12-27: "remove the entire top gradient shadow"); the WanGP studio still fades both
edges, over 18 px. LLM Studio's Conversation keeps its own header. Your own picture in a message keeps its height
while it is drawn again for a new revision.

**The Gallery** (2026-12-11). **Gallery**, under the top bar's ⋯, shows every
picture and video of the character's Conversation+ threads, a group a conversation: the one the
room is on first, every branch of it, and then the others, the newest first, each drawn as it is
read (2026-12-30: "I also keep getting signal is aborted without reason when I try to open gallery"
-- all of them in one answer took longer than the page waits;
[docs/28 §131](docs/28-conversation-plus.md)). One that cannot be read is said, with **Try
again**. Each group's oldest is first. A group's head says its title,
how many pictures and videos it has, and **Open thread**, which takes you to it. A
video is its first frame marked ▶, and a clip of yours is marked *Clip*. **Per row**
sets how many tiles a row holds, 1 to 10, as the Clipboard's does, and this browser
keeps it. Under it are its filters (2026-12-31: "we need a upscaled only filter for gallery. Maybe
a few other filters as well, like a way to turn off user submitted media, or only a particular model
that was used"): pictures, videos or both; **Upscaled only**, what `@upscale` made; **Hide my
uploads**; and the model, by its kind (*Krea 2*) or its checkpoint. They work together, full screen
moves through what is shown, and this browser keeps them; while one is on, the bar says how many are
shown and has **Clear filters**. An upscale or an `@edit` has the model of the picture it was made
from ([docs/28 §133](docs/28-conversation-plus.md)). Tap a video to play it in its tile and again to pause it; tap anything
else, or double tap anything, for full screen, which moves through the whole Gallery
with the same controls as every video. Escape, ✕ or a double tap leaves full screen,
and the Gallery is still there under it ([docs/28 §31](docs/28-conversation-plus.md)).
In full screen a hold attaches what it shows to your next message
(2026-12-13; a right click there too until 2026-12-21): one of the thread the room is on by its number, as a hold on its card
does, and one of another thread by its number and that thread (2026-12-14): the file
kept on this machine goes with the message, nothing is uploaded again, and in this
thread it gets a number of its own; a second hold takes it off. Attached in full
screen, it is ringed around the picture itself for a moment and the ring goes by
itself (2026-12-21: "it needs to go away on its own, or only show up when I perform an
action that attaches that image"); taken off by a second hold, a thinner soft red
ring does the same ("a different color border for removing it ... Make it subtle");
opening one that is attached already draws nothing around it
([docs/28 §92.3](docs/28-conversation-plus.md)). Each picture and
video of a conversation is listed once, in the oldest branch it is in: a branch copies the messages and
replies before it, which are the same files on disk. Only one video plays at a time -- in the room, the Gallery
and full screen: one that starts stops the one that was playing, back at its start.

**Where media lives** (2026-12-14: "whenever I upload an attachment or have the LLM
generate a new image or video, it should be stored on my host machine, So it should be
recallable by any thread that needs that content"). A picture or clip of yours is kept
once, named by what is in it, in the character's folder of the LLM data directory;
what a macro makes is kept once, in Conversation+'s outputs folder. A branch shows the
cards of the replies it copied -- a branch made before this showed none, and now finds
them where they were kept -- and Again on one of them runs in the branch. A deleted
thread leaves what a branch of it still shows. An edit's **Again** and **Re-roll
prompt** edit the picture your message gave it, as its first run did, never the
newest picture a macro made since. A picture's address on the page is kept for as
long as Forge runs, however big the Gallery grows. And a thread with more pictures
than the page keeps at once -- 48 -- shows every one of them: the page let the oldest
go in the same moment it handed them to their pictures, before the browser had read
them, so in a long thread or a branch of one every picture past the newest 48 said
*Picture unavailable* (2026-12-14). A picture the page no longer keeps is let go only
once nothing on the page shows it.

**Settings** (2026-12-12: "a very lightweight version of the conversation button ... top K
and temperature and response token length ... separate from the Regular conversation mode.
I want my characters to be consistent across all the conversation+ conversations"). **⚙**,
after **New thread** in Conversation+, opens **Settings** for the character you are talking
to: **Temperature**, **Top-k**, **Top-p** and **Reply length**, and **Thinking** for a
model that thinks. They are the character's, the same in every Conversation+ thread with
them and in their Learn conversation; LLM Studio's Conversation keeps its own. A setting you
have not changed is the model's default, and **Back to the model's defaults** forgets the
ones you changed. They are kept in `plus-generation.json` in the LLM data folder, a set a
character. **Picture height** under **Pictures** is the reply gallery's own (above)
([docs/28 §44](docs/28-conversation-plus.md)).

**This conversation's prompt** (2026-12-18: "a token visualizer that i can access in
conversation+ settings. I just want a bar that shows how much of the conversation is taken
up in text, or media ... Each media should be represented uniquely on the bar"). The top of
⚙ Settings, while a thread is open, counts the prompt your next message is added to -- the
thread as the model will be sent it, in the window it is in now -- and says how many tokens
that is, of how many the model reads, how much of it is media, and the thread's choice of
**Pictures the model sees**; *about* when the count is an estimate (the model is not
running). The bar under it is that prompt, in one order: **Instructions** (the system
prompt, the macros' note and the rest of what goes before the conversation), **Messages**
(the words of the messages), **Pictures it sees** (a picture sent as a picture),
**Picture notes** (an earlier picture's line, the notes of a picture in play, and the
prompt line of a picture a macro made), **Deep vision findings** and **Videos** (a video seen, or what was written
of it). In the four media kinds every picture and video is a piece of its own, told from
the next by a shade; pointing at a piece, or tapping it, says what it is -- *@image.12:
its note, 412 tokens (3%)* -- and lights every piece of that picture. The legend gives each
kind's tokens and share, and **Each picture and video** lists them all, largest first, each
by what it takes. Settings counts once, as it opens
([docs/28 §81](docs/28-conversation-plus.md)).

**A picture's size** (2026-12-12: "I want that size to be in sync with the size of media
that appears in the gallery view. Height-wise, with fixed aspect ratio"). A card's lone
picture or video is as tall as a picture of its row
of runs would be at the card's width, in the same square cell. So **Picture height**, under a
gallery or in Settings, sizes both at once, in Conversation+, the Forge Assistant's panel and
the WanGP studio, and this browser keeps it. It was up to 22 em tall. A picture smaller than 240
pixels keeps its **⬇** and **💾** to their glyphs.

**Longer replies, and a call that was cut off** (2026-12-12: "512 tokens is, by default, is
a very low number ... I have the VRAM"). Where nothing names a length a reply is 8,192
tokens long, as in LLM Studio. A card's prompt written by the refine pass or a re-roll may
be 4,096 tokens, the check after a reply 4,096, what the character saw of a video 2,048,
and a call's prompt or a fixed prompt 24,000 characters. A limit takes no memory: the model
stops where it ends. A reply its limit cut off inside a call never runs that call: the card
says **Not started**, *The reply reached its length limit before this call was finished, so
it was not run. Raise Reply length in ⚙ Settings, then Retry the reply.* When it was the
context that was full, not the reply that was long, the card says that instead (2026-12-24):
*The conversation filled the model's context (16,384 tokens) before this call was finished, so
it was not run. Raise the context in LLM Studio → Setup, then Retry the reply.* Many pictures
with **BBox** in one reply take room: a layout is about 800 tokens, so ten of them and their
message want a context of 32,768. A reply cut off
that way before it called anything says so where its cards would be. A card's prompt the
refine pass or a re-roll was cut off in fails, saying so; half a prompt never runs
([docs/28 §45](docs/28-conversation-plus.md)).

**Your message is never a prompt itself** (2026-12-24: "i only got one image back and it
seemed to be an image made of images"). When the reply does not call a macro you named, the
model writes its prompt from your message. If it cannot, the card fails and says why; until
then your message ran as the prompt, and "give me ten images of ..." made one picture of ten.
A conversation too long for the model's context says both numbers and what to raise, and that
prompt is asked for once more without the reply that filled it. A reply the model wrote inside
JSON, its quotes escaped, is read out of it and its calls run
([docs/28 §113](docs/28-conversation-plus.md)).

**Stop, and Stop & send** (2026-12-12: "stop and send nothing, or stop and send something
if there is text inside of the user input field"). While the model writes in Conversation+
-- its reply, or a card's prompt -- Send says **Stop**, or **Stop & send** while the box
holds words or a picture. It stops the model and, for Stop & send, then sends your message
on the thread you typed it in; until then it says **Stopping…**. A model that has not
stopped in 20 seconds gives the button back with a line saying so, and your message stays
in the box. Enter sends, never stops.

**Stop all images, Stop all videos** (2026-12-12: "I can see the queue breaker being right
on the media being generated"). A card being made or waiting has its queue's breaker beside
**Cancel**: **Stop all images** on a Forge macro's, **Stop all videos** on a WanGP macro's.
It cancels every Conversation+ job of that queue in every thread -- waiting, writing its
prompt or being made -- and leaves the other queue, a card waiting for **Run**, your own
Generate in Forge and your own jobs in WanGP's queue alone. A run stopped before it made
anything leaves a soft tile in its place, the shape its picture would have had, with a
quiet stop mark ("those media placheholder should have a simple soft graphic for
cancelled"); a pointer resting on it says *Cancelled*. **Cancel** on a WanGP card stops
the video WanGP is making for it, as it always did: only that one task, never another of
WanGP's queue ([docs/28 §46](docs/28-conversation-plus.md)).

**Learn on the fastest card** (2026-12-12: "it has to live on a 5090 ... Do not allow me
to have that chat and waste time loading it on any other processor"). Learn's conversation
runs only while LLM Studio's model is set to run on the NVIDIA card with the most memory --
the RTX 5090 here -- in Setup → **Run on**. Anywhere else **Ask about this** is greyed and
says where to move it, and a question there is refused at Send before anything loads
([docs/28 §47](docs/28-conversation-plus.md)).

**A failed card is in the log** (2026-12-12: "I got this error, and i dont understand it!").
The words a card shows when its run failed or never started are in `model_chain.log` too,
once, as every amber line of the page's is: *Conversation+'s card for @krea.cat showed: …*,
and where Forge itself failed, Forge's own words -- *Conversation+ macro @krea.cat: Forge's
Generate failed: TypeError: … -- Forge's console has its traceback*. A macro of a file of
yours is `@object.info` there ([docs/28 §58](docs/28-conversation-plus.md)).

**Reference to image: ImageStitch and the model's reference setting.** Forge reads
ImageStitch's picture -- and on Img2Img makes its picture the edit's reference
rather than a picture to denoise -- only while the model's own setting on the
Settings page says so: MOSS-Image's *[Moss-Image] Reference Method* (not Disable)
and Krea 2's *[Krea2] Enable Reference*, with Forge's *Maximum Side Length for
Reference Images* sizing the picture. A snapshot keeps those settings and a run
hands them to Forge for that run alone, so a macro runs as it was taken whatever the
Settings page says later, and they are in the macro's Settings list to tick. A
snapshot with ImageStitch on whose model would not read the picture is refused, in a
sentence naming the setting. The macro says *Reference to image · ImageStitch* with
its reference setting (*Reference: Moss-Image-Edit*, *Reference on*) wherever macros
are listed, and on its cards. An Img2Img macro says its reference setting too, since
that setting decides whether Img2Img edits its picture or denoises it. An ImageStitch
macro taken before 2026-12-10 kept none of this: it runs under the Settings page's,
and is refused when that would leave its picture unread -- **Retake snapshot** it
once ([docs/28 §19](docs/28-conversation-plus.md)).

**When nothing is made, the reply says why.** A reply that calls no macro, where
the choice was the model's, is followed by a short question of its own: does your
message ask for a picture or a video, and which macro makes it? The status line
says *Checking whether to make something…* for those few seconds, and Stop ends
it. The macro it names runs as the model's choice, so under Ask first it waits for
**Run**. When something was asked and nothing could be made -- no macro makes it,
the macro needs a picture your message does not carry, or the question got no
answer -- the reply says so in a line where its cards would be.

After every Conversation+ reply, `model_chain.log` has `Conversation+ reply called
@name (state)` for each macro it runs, or `Conversation+ reply called no macro`
and what the model said when asked again. A call written in another form (a tool
call, other quotes, left open) is read and saved in the asked-for form, and the
log says so. At Forge's start, `Conversation+: txt2img's Generate runs N other
event(s) too (...)` names what else an extension has bound to Generate, and a
snapshot says how many settings it kept (`Conversation+ snapshot of txt2img
(moss, 54 settings)`) and how many wildcards went to its Negative Literal, and a run
with literals says where they went (`Conversation+ macro @krea.cat puts its literals
in front of and after its prompt`), never their words. ([docs/28 §13, §14 and §15](docs/28-conversation-plus.md)
tell how a MOSS-Image macro made nothing twice on 2026-12-09, then failed to lay
out its settings, and what changed.)

### The Forge Assistant

A floating panel, available from every workspace in Forge, that carries the
conversation Conversation has open. It runs no model, keeps no history of its
own and starts no session — it is a second window onto work LLM Studio owns, and
everything typed into it goes through exactly the same door as everything typed
into the tab.

It is off nobody's critical path. Turn it off in Settings and the panel, its
listeners and its focus treatment go; Conversation is untouched, and so is
everything below.

**The launcher** sits in one of six places — the corners and the two centres,
top and bottom. Drag it to move it; a setting picks the same six for anybody who
would rather not drag, and a second setting picks the default for new sessions.
What is stored is which of the six, never a pixel position: a window resized
between sessions must not be able to leave the launcher off-screen. **The open
panel has a place of its own**, one of the same six, and the two are kept apart:
drag the launcher and only the launcher moves, drag the open panel and only the
panel does. Opening shows the panel where you last left it, and every way of
closing it — a tap outside, one tap on its header, Escape, the **✕** — shows the
launcher where you last left that, so a launcher in the top right with the panel
along the bottom left goes back to the top right each time the panel closes.
Nothing is moved on closing or opening. Both start from the default, and a
layout from before the two were separate gives the panel the place it shared
with the launcher. Dragging is
one gesture for a mouse, a finger and a pen, it costs six pixels of movement
before it counts as a drag rather than a tap, and it never fires the click it
was. And it moves only what you took hold of: a mouse or pen press that begins
a drag is the panel's own, so the browser starts no text selection from the header and
no drag of a selection that happens to hold the handle (which carried a ghost
of the whole page under the cursor while the panel went nowhere); the
launcher and the header are nothing the browser can select or drag at all;
and a finger on either does not scroll the page under it, even where a
stylesheet has given buttons a touch-action of their own. One browser pans the
page under a finger whatever the page says about the touch, so a finger's or
a pen's drag watches for the page moving under it, and the moment it does the
page is held where the press found it: the scrolling element (and, under focus
mode, the focused workspace) is put back to where it was and held
`overflow: hidden` with its scrollbar's gutter kept so nothing shifts, until
the finger lifts. A page that stays still is never held — holding it costs the
whole visible tab a layout, which is why it is no longer held at the press —
and a mouse never pans, so a mouse drag leaves the page alone. While it is
dragged, the handle moves by a transform on a layer of its own rather than by
its position (and the docked settings column with the panel, by the same
one), so nothing is laid out or painted again on the way; where it is let go
is written once, as a position. A drag leaves nothing in any log: nothing on
the browser's console, nothing in the extension's log and nothing on the
panel's status line.

**The page that never settles.** Forge runs every extension's after-update
callbacks a quarter of a second after anything changes inside its app element,
and a callback that itself changes something on every run keeps the page
updating forever — on one machine about 50 ms out of every 300, felt as a
stutter under every drag of the panel. Two of this extension's own did exactly
that (the theme's header and the spatial compact canvas; both now write only
what changed), and another extension's would be invisible from here. So the
panel counts those runs and, when twenty come within ten seconds while nothing
has been pressed for three and no generation or reply is running, writes one
`Forge Assistant churn` line to the extension's own log,
`<WebUI data directory>/model_chain_llm/logs/model_chain.log`, once per page
load, naming the nodes whose contents changed most: where to look.

**Free Float**, in the **⋯** menu, drops the six and lets you put the launcher
and the panel anywhere in the window, each where you put it. It is two switches
since 2026-11-06, one each: **Free Float Button** for the launcher and **Free
Float Panel** for the open panel, so the button can float while the panel keeps
to one of the six, or the other way round (a Free Float you had on before turns
both on, so nothing moves on the update). Turning one on
leaves both exactly where they are rather than moving them somewhere of its own
choosing, and turning it off snaps each to the nearest of the six to where it
was. It is remembered between sessions — not just this one,
unlike the corner and the width, because whether the thing snaps at all is a
question you answer once. What is remembered is still not a pixel: it is how
far across the window each one was, so a smaller screen next time brings it
proportionally in rather than leaving it outside. Where you let go is where it
stays, to the pixel. Up and down, what keeps its place is the panel's
**header**: when the panel changes height under it — the conversation opening,
the tab bar, the settings column docked — the header, and the button you just
pressed in it, stays put and the panel grows or shrinks below it, moving up
only as far as it must to stay on screen. A panel put against the bottom edge
stays against it whatever its height. **On a phone too**: with Free Float on, the
panel floats where you put it at any width — drag it by its header with a
finger — instead of being the sheet (with Free Float off a phone still gets the
sheet, below). It is never taller than the part of the window that shows, so
when the keyboard comes up the panel shortens and moves to stay above it, the
composer with it.

**A drag never takes the panel off the window.** While you drag the open
panel, it is drawn inside the window: a side you drag past an edge stays at
that edge and the panel gets narrower (down to 320 pixels) or, past the
bottom, shorter (down to 120 pixels); past that it simply stops at the edge,
and its top — the header you are holding — never leaves the window. Drag it
back in and it grows back to its own size as it comes. With Free Float on,
where you let go is where it stays, at the size it was drawn: there is no
spring back onto the window, and the panel keeps that place and that size —
closed and opened again too — until you drag it away from the edge or resize
it by its corner. With Free Float off it still snaps to the nearest of the six
places when you let go, at its own size. A panel as wide as
the window allows — a phone's — stays put sideways, so a finger drifting on
its way up or down does not narrow it.

**Opened**, it is one row of glyphs — 📑 **Workspace**, 💬 **Chat**, the **⋯**
menu, and **✕** while Tap Outside to Close is off — and the conversation under
it. Every glyph carries its word as
a tooltip and to a screen reader. **Chat** shows the conversation or puts it
away, the whole of it: collapsed, the transcript and the composer leave the
layout and the accessibility tree rather than merely stopping being painted,
and the glyph is lit while the conversation is showing. There is no line naming
the character and the thread any more — the **⋯** menu's Chat group is headed
by the character's name, and its **Threads** entry lists the threads with the
one you are on marked. The whole row is what you drag the panel by — a drag
may start on one of its buttons too, and a tap on a button is still that
button — and the space after the buttons, at least a finger's width of it, has
the launcher's quick actions: press it once to put the panel away (back to
the launcher, at the launcher's own place), twice to go back to
the workspace you were in before, three times to turn focus mode on or off
(see *Focus*), four times on the WanGP tab for Super Focused. That space also
says what is free, in small grey italics: system RAM and each NVIDIA card's
VRAM, in gigabytes — `RAM 61.2  5090 18.4  3090 7.1` — with the full names and
totals as a tooltip. It is read with one short request every five seconds while
the panel is open and the page is visible, and not at all otherwise; nothing is
held open for it. The card figures are nvidia-smi's, the whole card's, so
llama-server's and WanGP's allocations count; a figure the last request could
not refresh stays, dimmer, until the next one does. On Mini Paint NEO's
**WanGP** tab a **▶** sits beside the **⋯**: it is WanGP's own Generate for the
page as it is — started at once when WanGP is idle, added to WanGP's queue when
it is busy — with nothing overridden and nothing composed from saved settings.
It is greyed until WanGP's page has answered and never locks after that:
press it as often as you like and every press counts. WanGP's page takes one
request at a time, so the presses line up and go to it one after another, with
how many are still to go on the button's corner. When the line is empty the
button says how it went for three seconds (green taken, red if any press was
refused, the words as its tooltip), since the status line may be put away with
the conversation. It needs Mini Paint NEO with `minipaintWanGP.generate()`.
On **Txt2Img** and **Img2Img** the same **▶** is that tab's own **Generate**
(*Generate in Txt2img*, *Generate in Img2img*): pressed, it presses the tab's
Generate button, so the generation is exactly the one that button would start —
with the settings docked in the panel or not. While the tab is already
generating, Forge covers its Generate with Interrupt and Skip and the **▶**
does not press it either: it says *Txt2img is already generating.* (red for
three seconds, and on the status line) and does nothing. It never locks.
**A right click or a long hold on the launcher**, with the panel put away, is
the same **▶** for the workspace you are on — Txt2Img's or Img2Img's Generate,
WanGP's on the WanGP tab — without opening the panel. Any hold counts: a right
click, the keyboard's menu key on the focused launcher, a finger's or a pen's
long press on a touch screen (a remote session's included, whether it arrives
as a touch or as a right click), or the mouse's left button held still on the
launcher for half a second. While a press is held an accent ring closes in on
the launcher, and on a phone the hold is felt when it is taken. Each press
generates once; letting go after it opens nothing, and a press that moves
first is a drag of the launcher and generates nothing. The browser's own menu
never shows on the launcher — on a tab with nothing to generate a right click
or a hold simply does nothing. The launcher says how it went for three seconds
with an outline (the accent while WanGP is asked, green taken, red refused,
the words as its tooltip).
**✕** puts the panel back to the
launcher, at the launcher's own place; pressing the launcher brings the panel
back at its own. Both
rows — this one and the composer's, where **Send** is a glyph too — are 36
pixels tall rather than a full finger, so a collapsed panel is little more than
the row itself. As the conversation grows — a reply
arriving, a picture loading, a message's actions opening — the panel is placed
again, so one docked along the bottom grows upwards and its composer never goes
off the window.

**Resize it by its corner, like a window.** A small hatched corner sits at the
corner away from where the panel is held — the top-left of a panel along the
bottom right, the bottom-left of one along the top right, and for a floating
panel the corner away from the window's corner it is nearest. Drag it and the
panel is as wide as you make it (320 pixels to 960, and never wider than the
window) and the conversation as tall as you make it (at least 120 pixels, at
most what the window leaves), whatever the conversation holds; the corner stays
under your hand, and a floating panel keeps its other two edges where they
were. A double click (or tap) on the corner puts the panel's own size back —
the width it starts at, and the conversation as tall as its messages up to the
usual cap. With the keyboard, Tab to the corner and use the arrows. The docked
settings column's view (below) is the conversation's height, so the corner
sizes that too. On a phone's sheet the corner is a grabber in the middle of
the sheet's free edge, and only the height changes. There is no corner while
the panel is the tab bar, WanGP's prompt or a menu. The size is kept with the
rest of the panel's layout for the browser tab, as the width always was; the
thin strip along the panel's left edge still drags the width alone.

**A tap outside puts it away.** With the panel open, a tap or a click anywhere
outside it closes it back to the launcher — on the page, on the tab bar, and
inside Mini Paint NEO's WanGP page too. Only a tap counts: a drag, a scroll
(the wheel, a finger, a scroll bar), a pinch, a press that began inside the
panel, or the page's own clicks leave it open. **The first tap only closes
the panel**: it does nothing where it lands — a button under it is not
pressed, a text box under it is not given the keyboard, a link is not
followed, nothing on the page hears it — so doing something outside an open
panel takes two taps, the first to close it. Scrolling is untouched: a
finger's drag still scrolls what it is on, the wheel still scrolls what it is
over, a scroll bar still drags, and the panel stays open through all of
them. A drag that is not a scroll — a slider, a selection, a stroke on a
canvas — does nothing while the panel is open, except that a picture or a
link can still be dragged, so a gallery picture still drops onto the settings
column docked in the panel. Inside the panel, on the settings column docked
in it, and inside a dialog (the panel's own editors, or anyone's) is not
outside. The launcher comes back at its own place, and the panel opens at its
own next time: nothing is moved. If the keyboard was in the panel, it goes to
the launcher. **Tap Outside to Close**, in the **⋯** menu's Panel group, is
on until you turn it off, and remembered in this browser. While it is on the
header has no **✕**: a tap outside, or one tap on the header's space, puts the
panel away, and from the keyboard **Escape** inside the panel does (Escape
anywhere else is still Forge's, which interrupts a generation). Turned off, the
**✕** is back, and closes the panel the same way.

**Press the launcher two, three or four times.** Twice goes back to the
workspace you were in before this one — twice again and you are back where you
started, so two workspaces can be flipped between; with focus on, focus goes
with you to the other workspace, as it does from the picker. Three times turns
focus on or off (the workspace given the window — see *Focus*, below). Four
times, on Mini Paint NEO's **WanGP** tab, turns *Super Focused* on or off —
WanGP's page as a studio (see *Super Focused on the WanGP tab*, below): from
Normal or Focused, four presses are Super Focused; from Super Focused, they are
Focused again; on any other tab, four presses are Focused. The same presses on
the open panel's header — the space you drag it by — do the same, except that
one press there puts the panel away (it opens it on the launcher). Presses count as one gesture when each follows
the last within 300 ms — a double-click's pace — so two unhurried presses are
still two ordinary presses, and a press after four starts a new count. Turning
focus on happens on the third press itself, because a browser grants full
screen only to a press it is still handling, and a fourth press adds Super
Focused to it. Everything else waits those 300 ms to be sure no further press
is coming: one press before the panel opens, two before going back, and three
with focus on before focus turns off — a fourth would mean Super Focused
instead. A keyboard press (Enter or Space) is always a single press and opens
the panel at once, and a drag of the launcher is never counted as a press.

Going back is also the first entry of the workspace menu (the header's
workspace button): **Back to** the workspace before this one.

**Focus mode keeps the tab bar.** With focus on, the workspace's own tab bar —
Forge's, or the Model Chain theme's thin bar of icons — stays along the top of
the window, and the workspace fills the window under it. Pressing a tab on it
moves focus to that workspace, and its buttons work as they do on the page:
the theme's quick settings and extra networks open from the bar's bottom edge,
over the workspace. **Tab Bar in Focus**, in the **⋯** menu's Panel group, is
on until you turn it off, and remembered in this browser. Off, focus mode is
the workspace alone again, and the bar is a tap away: one press on the
launcher, or one tap on the open panel's header (the space you drag it by),
brings it over the top of the workspace for four seconds — longer while you
use it: anything you do on it starts the four seconds again, and it stays
while a mouse rests on it or you type into one of its fields. So does moving
either of them: the moment you drag the launcher or the panel's header —
even a little jiggle, past the few pixels that make a press a drag — the bar
comes, stays for as long as you hold on, and goes four seconds after you let
go. A drag is no press, so the panel neither opens nor closes for it. A drawer
you open from the bar while it is there for its moment -- the extra networks,
the quick settings -- keeps the bar, and itself, on screen until you close it,
so you can search, scroll and look into cards as long as you like. Both
drawers hang from the bar's bottom then too -- the extra networks' title and
close, the quick settings' first settings under the bar rather than beneath
it -- and in either of their layouts the extra networks are the drawer in
focus mode, their cards scrolling under their head. Forge's own
pop-ups work in focus mode as on the page: a card's details and metadata
editor, LoRA Details' dialog, the picture viewer and Generate's right-click
menu all show over the focused workspace. A press on the
launcher still does what it always did (the panel opens after its 300 ms);
two presses still go back and three still turn focus off. Super Focused keeps
the tab bar as focus does, by this setting (since 2026-12-08: "i want it to now
just work like the current focus mode, so i can see the forge neo tab bar (if
enabled)").

**Transpose View.** **Transpose View ›**, in the **⋯** menu's Panel group,
holds two choices, each **Top** (as it always was), **Left** or **Right**, each
chosen apart from the other and remembered in this browser:

- **Tab Bar** — the WebUI's tab bar as a slim strip, 48 px wide, down the left
  or right side of the window. The tabs are icons on it, stacked at the strip's
  foot just above its other buttons (bottom-justified since 2026-11-06, where a
  thumb reaches them on a phone; they scroll from the first when they do not
  fit), whatever the theme's *Tab names* setting says (a tab's name is its tooltip),
  and the theme's own buttons — quick settings, extra networks, light and
  dark, the theme's settings — stand apart at the strip's foot, a line above
  them. The page starts at the window's top beside the strip, with nothing
  above it but its own 8 px. Where the tabs do not all fit, the strip scrolls
  down under a finger or the wheel, the tabs sliding under the buttons at its
  foot, and a tab chosen from anywhere is brought into view on it. The quick
  settings open beside a strip on the left and the extra networks beside one
  on the right, both from the window's top, and the LoRA viewer covers the
  page beside the strip. **In focus mode** the kept tab bar is the strip: the
  workspace fills the window beside it, from the top; with *Tab Bar in Focus*
  off it is hidden off its own side, and a tap or a drag of the launcher or
  the panel's header brings it in over the workspace's edge for four seconds,
  as along the top. The strip is the Model Chain theme's bar laid out again,
  so these choices wait for the theme to be on (*Settings → Model Chain:
  Theme*); without it they are greyed. **The launcher and the panel stand
  beside the strip, never under it**: its width is taken off its side of the
  window as a phone's safe-area insets are, so a resting place on that side
  is beside it, a drag stops against it, the corner and the left edge widen
  the panel only as far as it, the phone's sheet starts beside it, and a
  panel already open moves beside it when the strip comes and back when it
  goes. In focus mode the same holds while the strip shows; hidden (or
  peeking for a moment) it takes nothing, as the workspace beside it does.
- **Panel Buttons** — the open panel's header as a slim strip, 44 px wide,
  down the panel's left or right side: the grip first, at the strip's top —
  the space you drag the panel by, with the memory reading written down it —
  taking the rest of the strip, and the workspace, **Chat**, 🎛, **⋯**, ▶ and
  **✕** stacked at its foot, bottom-justified, in the order the keyboard
  meets them. Everything else in the panel (the conversation, the composer, a
  menu, a docked column) starts at the panel's top beside it. The strip is
  the header in every way: the same presses on its grip, a drag by it, and
  the corner and the left edge that resize the panel sit beside it. A panel
  is never shorter than its strip.

**Collapsed, the panel is a tab bar.** Under the header it lists every
workspace this installation has, one press each — a tab bar you can put
wherever you want one, in focus mode as much as out of it. Pressing one
switches and puts the panel away, back to the launcher: a collapsed panel is
something you pass through, not something you sit in. The workspace you are in
is marked, and the mark follows the host's selection the same way the picker's
does, so a switch made anywhere else on the page moves it too. A workspace the
host cannot activate is shown and not pressable rather than hidden.

The panel keeps its own width here — the same column it is when the
conversation is open — and the tabs are a single line inside it that you drag
sideways to reach the rest of: swipe on a touchscreen, drag with a mouse. A
drag that actually moved will not switch to whatever button you happen to let
go over; only a press switches. The edge that has more row behind it is faded,
so a strip that continues looks like it continues, and there is no scrollbar
to spend the panel's height on. While the tabs are on screen the header's
**Workspace** button goes — it opens the same list one press further away.

**On Txt2Img and Img2Img the panel has a third state: the settings column.**
A **🎛** (*Generation settings*) sits beside **Chat** on Txt2Img and on
Img2Img. Pressed, the tab's whole left column — the prompts, the Literal boxes
and every setting under them; on Img2Img the picture and its canvases too —
leaves the page and is shown in the panel, scrolling up and down inside it,
and the gallery takes the full width of the row: only Generate, the gallery
and what goes with them stay on the page. The panel is as tall
as it is with the conversation at its fullest — the same height, not the
window's — and the column scrolls inside that. Everything in the column works there as it did
in the page: it is the same column, not a copy (Forge and every extension find
the prompt boxes where they always were), drawn over the panel's body and
moving with the panel when it is dragged or resized — through a drag by the
panel's own transform, laid out once more where the panel is let go, and its
text boxes measured again only when the column's width changes or something of
Gradio's changes them, never for a move. **Chat** from there brings
the column back to the page and shows the conversation; **🎛** again brings it
back and returns to whichever view the panel was in, the conversation or the
tab bar. Those two are the only ways it comes back: while it is docked the
column stays out of the page, and the gallery keeps the whole row, whatever
else happens. Close the panel and the column is simply out of sight — the
gallery stays full width, in focus mode and out of it, and leaving focus mode
changes nothing — and opening the panel shows it there again. Generate stays
where your theme put it through all of this: Forge's own mobile script takes a
results column on the row's left edge for a phone and moves the Generate box on
every window resize (the browser's full screen is one), so while the column is
docked beside the settings the gallery keeps a pixel off that edge. Each tab's
choice is its own: docking Img2Img's column leaves Txt2Img's in its page, and
the other way round. On another workspace — the other generation tab with its
column in its page, or any other tab — the panel shows the conversation or the
tab bar, and a docked column stays out of its page out of sight; coming back to
its tab shows it in the panel again. A menu takes the column's place while it
is up, as it does the conversation's. The choice is kept with the rest of the
panel's layout for the browser tab, so a reload with the panel closed keeps the
column out of the page too.

**On the WanGP tab the same 🎛 is WanGP's prompt.** On Mini Paint NEO's
**WanGP** tab the button is called *WanGP prompt*, and pressed, the panel shows
a box holding WanGP's prompt in the conversation's place — the box WanGP
generates from, or the prompt wizard's while WanGP's wizard is on (the line
under the box says so). What you type there is written into WanGP's page a
moment after you stop typing, and at once when you leave the box, as WanGP's
own value: WanGP's page shows it as if you had typed it there, and nothing puts
the old prompt back. **▶** then generates with it — a press waits for what you
just typed to reach WanGP's page first, and one whose prompt WanGP did not take
generates nothing and says why — and **Ctrl+Enter** in the box is **▶** too
(Enter alone is a new line, which WanGP reads as a second prompt). The box reads
WanGP's page each time it is shown, and again when somebody has touched WanGP's
form by hand since, so a prompt typed or loaded on WanGP's own page appears in
it within a few seconds; it never reads over something you typed that WanGP
has not got yet. The box is greyed with a line saying why while WanGP is not
loaded, and while WanGP's bridge is older than 1.14.0 (reinstall it from the
WanGP tab). Only the prompt: every other WanGP setting stays on WanGP's page.
**Chat** or **🎛** again goes back to the conversation or the tab bar, and the
choice is the WanGP tab's own — kept with the panel's layout like Txt2Img's,
and neither one changes the other. It needs Mini Paint NEO with
`minipaintWanGP.prompt()` and `setPrompt()`, and its bridge 1.14.0 in WanGP.

The box shows WanGP's prompt line for line — each line of a WanGP prompt is a
video of its own — with room between the lines, whatever a theme says about
text areas. It starts eight lines tall; drag its bottom corner and that is its
height from then on, in this browser, on every page (as tall as 60% of the
window at most).

**Super Focused on the WanGP tab.** Four presses on the launcher or the
header's space, on the WanGP tab, make WanGP's page a studio of two columns.
On the left, WanGP's prompt, then **the conversation** with the language model
(below), then WanGP's own first frame, last frame and reference pictures — set
there as WanGP sets them — its sizes (resolution, frames, steps) and its LoRAs
(the LoRA panel, with its trigger words). On the right, WanGP's gallery (the
video playing, with its playback controls, and the strip of results), its
**Queue** and its **Queue History** — WanGP's own sections, each opened or
folded with a press on its heading — its progress, and Generate at the foot.
WanGP's title, tabs, model row and every other setting are put away; the panel
goes back to its launcher, the conversation being in the studio; Forge's tab bar
stays as focus mode keeps it (the ⋯ menu's Tab Bar in Focus). The page scrolls
as Txt2Img's split view does: the left column first, to its end, then the
right, never both at once, with Generate always at the window's foot. The
divider between the two columns can be dragged (or moved with the arrow keys
once it has the keyboard, or put back with a double click), and the share you
give the left column is remembered in this browser. Only a phone's page,
narrower than 520 pixels, is one column at a time, as three pages — **Chat**
(the conversation alone), **Prompt** (the prompt and what it is set with) and
**Watch** (the gallery, the queue and its history) — chosen from a bar along
its top, with the progress and Generate at the window's foot on every page and
a dot on Watch when a video arrives while another page shows; a tablet, or a
folded-out phone zoomed in, keeps two columns. While WanGP generates, its own
live controls (One More, Pause, Abort) take Generate's place.

**The conversation in the studio** is the one the panel is on — the same
thread, the same draft — with the character, the thread (a list of its threads)
and New thread at its head; a thread chosen or started there moves LLM Studio's
tab with it. Its messages are drawn as the panel draws them, a reply's
thinking in its box above the answer, kept open or shut as you left it. On the
newest reply, and on an older one when you tap it: **Use** makes the reply
WanGP's prompt — its answer, never its thinking, on one line (WanGP reads each
line of a prompt as a prompt of its own, a video each), after the trigger words
of the running LoRAs your prompt had — **Use & Generate** does that and presses
WanGP's Generate (Add to Queue while WanGP is busy), and **Copy** copies it.
**Show the model** lists None and each of WanGP's first frame, last frame and
references, with a thumbnail: one picture at most goes with a message, the one
you choose, and None until you choose one — the choice is kept in this browser.
A picture already sent and still the thread's newest is not sent again (the
model keeps the newest in view); a model that cannot see pictures is sent none;
each of these is said on the conversation's status line. While WanGP's gallery
plays a video, **Video…** stands after the pictures (alone, with no None, when
there are none): it opens the trimmer on that video (*Video in a conversation*,
above), and the part you choose goes with your next message, said over the
message box — *With your next message: 20 s video · about 4,522 tokens* — with a
✕ that takes it off. A picture chosen in Show the model is not added to a message
that already carries a video, and says so. Video… needs Mini Paint NEO's bridge
1.21.0, and is greyed for a model that cannot see. Enter sends,
Shift+Enter is a new line, and Send is Stop while a reply is on its way.

It is focus, on the WanGP tab. Two presses on the launcher — the one thing
left on the screen — go back to the tab you were on before, still in focus,
with the panel and the tab bar as focus has them there; two more come back to
WanGP, Super Focused again. Any switch does the same — a tab pressed on the
bar, a picture sent to another tab: while focus lasts, the WanGP tab is Super
Focused whenever you come back to it, until four presses make it Focused again.
Three presses leave focus altogether, and everything is as it was: WanGP's page
whole, every setting where it was, the panel open again if it was open before;
Escape and the browser leaving full screen do the same. Focus
turned on again later is Focused, and four presses make it Super Focused. What
you did meanwhile stays: the prompt you typed is WanGP's prompt, and the
gallery holds what you generated. A reload in Super Focused starts outside
focus, as every reload does, with the panel as it was before Super Focused.

It needs Mini Paint NEO, and its bridge 1.20.0 installed in WanGP (from the
WanGP tab): a bridge from 1.15.0 to 1.19.x lays out the earlier studio — the
prompt beside Generate, the progress and the gallery — with no conversation in
it, and with a bridge older than 1.15.0 four presses leave you Focused and the
panel's status line says to reinstall it.
While WanGP is not loaded yet it can still be had: its page is laid out as soon
as it is ready. Mini Paint NEO lays the page out; here it is one class on the
focused panel, `forge-assistant-wangp-studio`, which its WanGP tab reads.

**Docked, a field needs a tap before it takes a drag.** In the panel the whole
column scrolls, and a drag (or the wheel) that starts on a text box, a number
box, a slider, the compact spatial canvas or Img2Img's image canvas scrolls the
column too, rather than the box's text, the slider's value, a region or the
picture — Forge's canvas for the picture, Sketch and Inpaint pans or paints on
every drag and zooms on the wheel, and docked it would otherwise stop the
column scrolling past it. Tap the field first: it is *engaged* — outlined in
the accent colour — and from then on it works as it does in the page; on the
canvas the first tap engages it and the next one draws, pans or uploads. A
picture dragged onto a docked canvas — a file, or one from the gallery beside
it — lands on it without the tap. A tap
on a text box puts the keyboard up with the caret where you tapped, and the
column does not move: what was on screen stays on screen. A tap on a slider's
track lets you slide it (tap its number to type a value instead). Only you let
a field go — a tap anywhere else, or Escape — and nothing else does: not the
panel being re-placed (a phone's keyboard opening), not a script pressing a
button elsewhere on the page. Docked text boxes are as tall as their text and
never scroll inside themselves; they grow as you type, and the column is the
one thing that scrolls.
Dropdowns, checkboxes and buttons are unchanged: a drag across them already
scrolls, and they act on a tap. Back in the page, every field is an ordinary
field again.

The panel is an overlay: it never
pushes the workspace, and it is not modal on a desktop, so nothing behind it
stops working while it is open. On a phone it becomes a sheet anchored to the
half the panel's own place says, and *that* is modal, because a sheet the page scrolls
behind is a sheet you lose — unless Free Float is on, and then it floats where
you put it, as on a desktop, and is not modal.

**It gets out of the way of a dialog.** Mini Paint NEO's *Send to WanGP* popup
publishes an event when it takes the page; the panel puts itself back to its
launcher for it and stays there, so the popup is unobstructed. It does not come
back on its own when the popup closes, and it does not turn focus mode off —
that popup is drawn above focus mode now. Nothing else changes: no subscription
drops, no reply is cancelled.

**The workspace picker** lists the tabs this installation actually has and
activates the host's own tab button. It works in focus mode: focus lifts for
the switch and settles on the workspace you asked for, and if the switch does
not happen it goes back where it was. The menu closes on the press, and it ends
with **Cancel** — every menu here does, because a phone has no Escape key and a
menu you cannot leave without committing is a menu people learn not to open. A
menu opens into the room there actually is, upwards when that is where the room
is, and scrolls if it still does not fit: with the conversation collapsed the
panel is a couple of rows tall, and a menu that could only be as tall as the
panel was a workspace list you could not reach the bottom of. Which tab is
highlighted follows the host's selection, not the press — so a switch made by a
header button, or by another extension's "send to img2img", moves the highlight
too, and a switch that fails says so in the status line instead of highlighting
a workspace you are not in. The panel stays open across the switch.

**The utility menu** — the **⋯** — is four groups, each headed by what its
entries act on, and a **Cancel**. On Txt2Img, Img2Img and WanGP a fifth group
follows Composer, **Macros**, with **Snapshot as macro**: it keeps the tab's settings as a
macro for [Conversation+](#conversation).

| Group | Entries |
| --- | --- |
| **Chat**, headed by the character's name | **New thread**, **Threads ›**, **System prompt…** and **More ›**, in the order of LLM Studio's Conversation pop-up (since 2026-12-05). More opens **Emotion ›**, **Context ›** and **Injection ›** (*A thread's emotion*, *The context window* and *Injection*, above). There are no generation settings here: the panel's replies use the thread's own and its model's defaults (*Generation settings*, above). |
| **Composer** | **Auto Attach**, **Pictures ›** (which of the thread's pictures the model sees, and the ones out of view: *Pictures in a conversation*), **Send to Generate** |
| **Panel** | **Text size ›** (*Reading and typing*; **Aa** in the composer's row draws the same two sliders in the conversation, between its messages and the send box), **Free Float Button**, **Free Float Panel**, **Tab Bar in Focus**, **Tap Outside to Close**, **Transpose View ›**, **Customize…** |
| **Models** | **Unload All Models**, **Unload LLM** |

A menu opens inside the panel, in the conversation's place — or the workspace
row's, when the conversation is collapsed — and scrolls there if it is long.
**Cancel**, Escape or the button that opened it puts the conversation back, and
so does **Chat**, which with a menu up shows the conversation whether or not it
was showing before. The three switches — Auto Attach, Send to Generate, Free
Float — have a ✓ beside them when on; the labels stay lined up either way.
**Threads ›** opens one level down, in the same box: the character's threads,
the one the panel is on marked, under a **‹ Back** that returns to the menu.
Choosing one moves the panel and the tab onto it. Conversation+'s threads are
not listed, being its own (*Conversation+*, above), but the one the panel is on
always is. The two Models entries are
the same request: *I need this card back, now.*

| | |
| --- | --- |
| **Unload All Models** | Stops llama-server, drops this extension's cached checkpoints, and asks the host to put its own checkpoint down. The equivalent of the Actions row on the Settings page, without leaving the workspace you are in. |
| **Unload LLM** | Stops llama-server and nothing else. The image side keeps everything it has. |

Each half is attempted independently and none of them can fail the others, so a
machine that is mid-generation and will not give up the checkpoint still gets
the twenty gigabytes back from llama-server — and what the status line says is
what actually happened, not a tick. Neither is policy: the next request that
needs a model loads it again exactly as it would have.

**New thread** starts a fresh thread with the character the panel is talking
to — made and greeted exactly as the tab's **+ New thread** makes one — and moves
the panel *and the tab* onto it, opening the conversation if it was collapsed:
the two are one conversation, and both start from scratch.
**System prompt…** opens the full-page system prompt editor on that character,
the one **Edit…** on LLM Studio's System prompt card opens (see *The system
prompt editor*); the panel is where you left it when you close it. The Chat
entries are greyed out until the panel is on a conversation.

**Auto Attach** sends the picture you are looking at with your message, so you
do not have to attach it yourself. While it is on — the paperclip is lit to say
so, the same way the read-aloud speaker is: a tint of the theme's accent with a
ring of it, which keeps the glyph readable under a light theme and a dark one
alike — pressing Send in the panel takes the picture showing in the gallery of the
image tab you are on, txt2img or img2img: the one you clicked, or the first
when you have not clicked one, which is the rule Forge's own *Send to img2img*
buttons use. It is uploaded exactly as a picture attached with the paperclip is,
and appears on your message the same way. Like Free Float it is remembered in
this browser.

Nothing is attached when you are on any other tab, when the gallery is empty, or
when you have attached a picture yourself — yours is the one sent. Three more
cases send your words without the picture and say why in the status line:

- the model running cannot see pictures, so the message would be refused;
- the picture could not be read or uploaded;
- it is the same picture Auto Attach sent last time in this conversation, and
  the thread still carries it: the model is still shown it (*Pictures in a
  conversation*), so a second copy costs context and changes nothing. Make a new
  picture and it is attached as usual.

A picture in a format the upload does not take, or larger than it takes, is
redrawn as a JPEG first (no more than 2048 pixels on its long edge — the model
looks at far fewer than that). Forge's live preview of a generation still
running is never taken for the picture.

**Customize…** restyles the launcher — the one control that is always on screen,
and the way to every workspace once the panel is collapsed. It opens a dialog
built for a finger: every control is at least 44 pixels, colours are swatches
with the system picker for anything else, and on a phone it is the whole screen.
Presets come first — *Classic*, *Neon*, *Toxic*, *Aurora*, *Sunset*, *Ember*,
*Mono* and *Match progress bar* — and everything under them can be tuned: the
title, an icon, the size, the text colour (with *Auto*, which picks black or
white against the fill), a fill of one colour or a gradient of two, the border's
colour and width, the corners (to a pill), a glow, and an animation.

The animations are the progress bar's own — **Sheen**, **Pulse**, **Neon** and
**Ooze** (whose bubbles are the progress bar's, on its keyframes) — plus an
**Aurora** rim that turns, and **Match progress bar**, which follows whatever
the progress bar has been set to in Settings, in its colour. Speed is Slow,
Normal or Fast. Every one moves by transform and opacity alone, so the
compositor runs it without the page laying out or painting anything, and it
stops whenever the launcher is not displayed. A system that asks for reduced
motion is honoured unless the dialog is told to animate anyway.

Every change is drawn live on the preview *and* on the real launcher behind the
dialog. **Save** keeps it; **Cancel**, **Escape** or a press outside put the look
back as it was; **Reset** returns to the uncustomized launcher. A title that
would be hard to read on the chosen fill says so, with the contrast ratio. The
look is remembered in this browser, like Free Float; it is not shared with other
devices.

**It recovers on its own.** A few states used to need a reload, and none of them
does now:

- A drag whose release never arrives — a remote-desktop session dropping
  mid-press, a finger lifted while the browser was elsewhere — is ended by the
  next press, by the window losing focus, or by the page being hidden. It used to
  leave the drag preview over the launcher, taking every press, for the life of
  the page; with focus mode on, that left no way to another workspace.
- Two presses on the launcher that land on something else reset the panel, and
  if the launcher is still covered in focus mode, focus mode is left so the
  page's own tab bar is back — and the browser's full screen with it, if focus
  started one. A dialog over the launcher is left alone.
- A handler that fails puts the panel back into a state it knows rather than
  leaving whatever it was doing half done. What was chosen — open, closed, focus
  mode, the draft — is kept.
- A conversation stream that stops talking without closing (sleep, a VPN, a
  network change) is replaced after 45 seconds of silence, or after 20 at the
  moment the network or the page comes back.
- A restarted server — new key, new process — is rejoined without a reload: the
  key is read again from the WebUI's own page configuration, behind the WebUI's
  own sign-in, and the session starts over. Drafts survive it. A message that was
  in flight is not sent again, because the old server may already have written
  it; its text stays in the composer and the conversation shows whether it
  arrived.

**Focus** gives the whole browser viewport to whichever workspace is open: a
theme's header and sidebars, the footer and the other tabs go, and the
workspace takes the space they were using under the tab bar, which stays along
the top unless the **⋯** menu's **Tab Bar in Focus** is off (see *Focus mode
keeps the tab bar*, above). There is no Focus button: press the
open panel's header three times — the space you drag it by, not one of its
glyphs — or the launcher three times, at a double-click's pace, to turn it on;
three more presses turn it off, and Escape turns it off from either. On the
WanGP tab, four presses are Super Focused.

The same press takes the browser full screen as well — its address bar and
tabs, and on a phone the system bars — and the presses that turn focus off bring
back both the page and the browser's own chrome. It is the whole page that goes
full screen, not the workspace, so the assistant, dialogs and popups stay on
it. The two are kept in step:

- If the browser leaves full screen by itself — Escape, Android's back
  gesture, switching browser tabs — focus mode turns off with it.
- Switching workspace from the assistant while in focus stays full screen.
- Only a full screen the assistant started is ever ended by it: one that was
  already there when focus was turned on (another extension's, a video) is left
  alone, and so is a video made full screen on top while in focus.
- Where a browser will not let a page go full screen — iPhone Safari allows it
  only for videos, and a WebUI embedded in a frame may not be allowed it — focus
  mode works exactly as before, without it.

A reload starts outside both: a browser grants full screen only inside a press.

They *go*, rather than being covered. Laying the workspace over the page works
while the chrome is ordinary content and does not work at all under a theme
that draws its own header — a positioned header with a stacking context of its
own stays exactly where it is with the workspace nominally on top of it. So
while focus is on, everything beside the workspace is taken out of the layout:
the tab bar, a theme's chrome, the footer and the other tabs. A dialog the host
opened over the page is not chrome and stays. This was checked against the
Lobe theme's own source rather than assumed: its header, sidebars and footer
go, and its tab strip with them.

The workspace's own nested tabs — the extra-network tabs inside Txt2Img, the
mode tabs inside Img2Img — are the workspace's content and stay exactly as
they were.

One workspace answers focus with more than the room: Mini Paint NEO's **WanGP**
tab. Its workspace is a WanGP page in a frame, so with focus on, that tab is
the frame alone — the whole window, edge to edge, with the tab's *Integration
management* accordion gone until focus is off — and nothing is reloaded or
moved to do it. That extension keys its rule on the class this one puts on the
focused panel, `forge-assistant-focus-root`; renaming it here breaks the WanGP
tab's full page silently, which is why the name is written down on both sides
(`docs/22-forge-assistant.md` here, `docs/wangp/CONTRACTS.md` there).

Nothing is moved to do it, and no element of Forge's is touched beyond a class
going on and coming off, which is what makes leaving focus nothing more than
that, and what means a theme this code has never heard of is handled by the
same rule as one it has. The one exception is deliberate: a column a theme had
pinned some way down the page to stay clear of its own header — Lobe's split
previewer does this to the gallery — is pinned to the top instead while focus
is on, since the header it was clearing is gone, and put back exactly on the
way out. Without that, the gallery sat under a blank band exactly the height
of a header that was no longer there.

**The gallery fills the view**, on Txt2Img and Img2Img, with focus on or off.
What stays on screen is Generate (with Interrupt and Skip in the same place),
the progress bar while a generation runs, the gallery and the gallery's
buttons. They are spaced evenly: the gap the theme draws between the gallery
and its buttons is also the gap above the panel that holds Generate, between
Generate (and the progress bar) and the gallery, and from the buttons to the
bottom of the view, and the gallery takes all the height in between — the
picture scales up to fill it. The top of the view is the top of the window, or
the bottom of a header the theme holds there (Lobe's), or focus mode's own edge;
the panel comes up to one space under it, or under the tab buttons when they are
laid out above the column, and Generate stays inside the panel with the panel's
own padding — the whole right side keeps within the panel's boundary. In the grid view (no picture open) the thumbnails fill the gallery to
its bottom edge in whole rows — as many rows as come nearest the pictures' own
shape — and scrolling moves a row at a time, so no row is cut off. Everything after the buttons — the
generation's infotext, its log, the time taken — is laid out as ever, but
below the view: scroll down to it. A generation's infotext arriving takes
nothing from the gallery, and the progress bar takes its height from the
gallery, so the buttons never move. A progress bar that draws above itself —
the **Ooze** appearance's bubbles rise 34 px over the bar — gets that room
clear under the top of the view, so no header hides it; the room overlaps the
empty space and padding above the bar, and costs only what it needs beyond
them. The room is measured, not guessed as a
share of the window, and written in pixels; it is measured again when the
window or the column changes size — focus on or off, the settings column
docked, a progress bar coming and going, another tab shown. This takes
precedence over a user.css that sizes the gallery against the window
(`#txt2img_gallery_container { height: 85vh !important }` and its like need no
change: the extension's rules name two ids and win whichever loads last). Where
the results sit under the settings rather than beside them — a narrow window, a
phone — nothing is changed. If the gallery is ever the wrong height,
`forgeAssistant.fill.explain()` in the browser console says what was measured.

Escape leaves focus, unless something
closer to hand wants Escape first: the assistant's own menu, an edit in
progress, a dialog, or an IME. A running reply is never interrupted by leaving
focus.

A workspace inside a transformed ancestor — where `position: fixed` resolves
against that ancestor rather than the screen — is focused anyway and says so:
the chrome is gone either way, so it fills what is left of the window, which is
the thing you asked for.

And if a page's layout will not let the chrome go, focus notices and stops
trying. Whether the chrome can be taken out depends on a page this extension
did not build — your theme, your Forge, your other extensions — and the way
that goes wrong is a blank screen with nothing on it to say why. So the
workspace is measured before you see it, and if it is not being drawn,
everything focus changed is put back and it falls back to laying the workspace
over the page instead. That is worse under a theme with its own header and it
is never a blank page. The status line says which one you got.

**The conversation** in the panel is the one in the tab, and the two move
together: choose another thread there — or start one, or branch — and the panel
moves with it; start a **New chat** or choose a thread in the panel and the tab
moves with that. A new panel opens on the conversation Conversation was last
left on. What the panel follows is a *move* of the tab, never its standing
selection, so a thread the panel is put on stays until the tab moves again; a
second browser window can still deliberately sit on a different thread.

**Tap a message to see what you can do with it.** Nothing is drawn under the
messages until you do; the message you tapped gets an outline and a row of
icons, and a second tap on it, or a press anywhere else, puts them away. One
message at a time. A tap on a link in a message follows the link, and selecting
text is reading, not tapping. With a keyboard, a message is focusable and Enter
or Space does what a tap does.

| On | Icons |
| --- | --- |
| The newest message, a reply | **✎ Edit**, **↻ Regenerate**, **✕ Delete**, **➤ Send to prompt** |
| The newest message, yours | **✎ Edit**, **✕ Delete**, **↪ Send again** |
| An older reply | **➤ Send to prompt** |
| An older message of yours | nothing |

**Send to prompt** puts the reply into the positive prompt of the image tab you
are on — txt2img's from anywhere else — and generates nothing. Everything in the
prompt is replaced except what this extension already refuses to let a language
model rewrite: every literal command (`[[…]]`, `+[[…]]`, `-[[…]]`, exactly as
typed) and every `<lora:…>`, `<lyco:…>` and `<hypernet:…>` tag outside one. Those
follow the reply on a line of their own, in their original order:

```
before:  portrait of a woman, <lora:detail:0.5> blue hat -[[__lighting__]]
reply:   A misty harbour at dawn, 35mm
after:   A misty harbour at dawn, 35mm
         <lora:detail:0.5> -[[__lighting__]]
```

The reply goes in as written; nothing guesses which of its sentences is "the
prompt". The Positive and Negative Literal boxes are separate and are not
touched.

**Send to Generate**, a switch in the **⋯** menu, makes the same button generate
as well. While it is on the button is a **▶ Send to Generate**, and a press
writes the prompt exactly as above and then presses that tab's own **Generate**
— so every setting on the page applies, the literal boxes included, as if you
had pressed it. From any tab that is not txt2img or img2img it goes to txt2img
and switches you there first, so you see the generation start. It waits for the
page to take the new prompt before pressing, and it never presses while that tab
is already generating: the prompt is left in place and the status line says to
press Generate when the run finishes. It is off until you turn it on, and
remembered in this browser like Auto Attach.

**Send again** is for a thread that ends with you — after you delete a reply, or
one was stopped or failed. It asks for an answer to that message as it reads now,
edited or not, and the answer arrives in the same thread: your message is not
written a second time and no copy of the thread is made.

**A reply that failed says why.** A reply that fails — the model would not
start, the server it needed was stopped, a context that will not fit — says so
on the status line in amber, in the failure's own words: *The reply failed: …*.
The panel and the studio say it, LLM Studio says it — for a reply it sent, and
for one the panel or the studio sent once it draws the thread again (below) —
and the log has it. While the thread ends with a message of yours that nothing is
answering, **Send again** stands at the end of the line and sends that message
again, in the same thread. It stands beside the failure, or beside *Your last
message has no reply.* after a reload or a reply stopped before its first word.
The failure is said until the thread moves on: a reply that comes, an edit or a
delete takes it away (2026-12-08: "I submitted a prompt and nothing happened").

**LLM Studio follows what the panel and the studio write.** The panel, the
conversation in WanGP's studio and LLM Studio's Conversation tab are one
conversation, with nothing held open between them (2026-12-08: "I expect to see
content reflected in both LLM studio, flyout, and the super focus mode to be in
sync. I don't want live connection though"). When the panel or the studio sends a
message, LLM Studio's tab draws the thread again once the message is in it and
again once its reply has ended, whether or not the tab is on screen; and it looks
again whenever you come back to it — choosing it, or coming back to the window or
the page with it showing. Each of these is one ordinary request, answered at once.
While the panel or the studio is writing a reply, the tab shows your message and
says *A reply is being written in the Forge Assistant.*; the reply is drawn once
it has ended, a reply that failed is said in amber, and a message nothing answers
says *Your last message has no reply.* The Threads list is drawn again with the
thread, which moves up it.

The first time LLM Studio's tab is shown after the page loads, it moves onto the
thread the panel is on: until then it is on the thread it was given when Forge
built the page, which a reload brings back. Nothing the tab is doing is
disturbed. A reply the tab is writing itself is left to it; and with a message
open for editing, the editor, your words and the thread on screen stay as they
are, and the status line says *This thread changed elsewhere: cancel the edit to
see it.* **Cancel** draws the thread as it is now — a **Save** would be refused,
because the thread moved under the edit.

**Edit** opens the message editor — a small dialog over the panel, the one
LLM Studio's Edit opened until 2026-12-07, when LLM Studio's moved into its send
box's place — with the message's words in a box, **Cancel** and
**Done**. Its heading says *Edit your message* or *Edit Ada's reply*, and the
message being changed is outlined in the thread behind it. **Done** — or Enter
— replaces the message's words where it is and does nothing else; no new reply
is asked for (**Send again** or **Regenerate** will). Shift+Enter starts a new
line, and Escape or **Cancel** leaves the message as it was. The dialog is not
full screen: it is sized to the screen you have — no wider than 560 pixels, a
margin from every edge, near the top so a phone's keyboard leaves it alone —
and the box grows with the words and scrolls past what fits. The composer is
not part of it: whatever you had half-typed stays exactly where it was, and a
picture already on the message is kept. If the thread changed in the meantime
the save is refused and the dialog stays open, with your words and the reason
under them; moving to another conversation changes nothing, because Done is
aimed at the conversation the edit began in.

Every icon carries its word as a tooltip and to a screen reader, and every one
that changes the conversation carries the message it was pointing at *and the
revision the thread was at when you pressed it*, so an action aimed at a message
is refused if the thread moved rather than being quietly re-aimed at whatever
is in that place now.

That is the panel, not the conversation. Branching, continuing, sending again
from an earlier message, truncating and the version pager are all still there
in the Conversation tab, which has the room to say what they are about to do;
the panel offers what you want on the thing you just said or just read. So a
reply you regenerate in the panel keeps the one it replaced — you go to the tab
to page back to it.

Both composers on a page share one draft per thread, so a message half-typed in
the tab is there in the panel and back again, and switching thread stores and
restores exactly. Drafts survive a reload; an attachment does not.

Enter sends from the panel and Shift+Enter starts a new line. Once the message
has gone, the box is empty — however it was sent — unless you typed more while it
was sending, which stays; a message the server refuses stays in the box to be
sent again.

**The conversation is a window onto the thread, not the thread.** With it open,
the panel is at most about half the window high — the thread scrolls inside
it — so the workspace behind stays in view; the header, the status line and
the composer keep their size, and only the transcript gives up the room.

**A thread opens at its latest message**, and every thread opens at its own —
scrolling up in one does not open the next one halfway up. While you are at the
end of a thread it stays at the end as replies arrive, including the picture in
a reply, which lands after the words do and used to take the bottom with it.
Scroll up and nothing moves you: the reply carries on arriving below and a
button offers to take you back to it, saying whether there is something new
down there or just the end of what you were already reading. The rule is the
same as LLM Studio's: docked at the bottom, **undocked only by a scroll you
make** — up away from the end by any amount, with the wheel, a finger, ↑, Page
Up, Home or the scrollbar — and docked again only when you scroll down to the
very end (or push down once there). A scroll counts as yours only when your own
hand on the transcript made it (a press counts for as long as it is held); typing
in the panel's box, a resized window or panel, a turned phone or its keyboard
opening, a zoom or a pinch, a tap, a wheel that scrolled nothing and a picture
that grew never undock it; your hand on the transcript holds it still, so a chunk
arriving in the same instant cannot pin you back, and once you let go a docked
transcript goes to the latest.
Opening the panel, or showing the conversation with **Chat**, always lands on
the latest message and docks it again, wherever you had scrolled to before you
put it away; and the conversation coming back from behind a menu or the docked
settings is put back at the end while it is docked, so a reply that landed
while it was out of view is on screen.

**Nothing leaves once it is shown** (2026-12-10: "I want to make sure my reply
sticks when send it, and continue to see LLM reply in realtime building on page.
Nothing should disappear once shown. Most recent is always expected"). In the
panel, the WanGP studio and Conversation+, your message is in the thread from the
moment Send is accepted, with the picture you sent as you saw it, and the reply
builds under it word by word; a reply that has ended stays as it was written until
the saved thread holds it. The page draws the newest thread it has heard of: a
look at the thread that was asked for earlier and answered late never puts back
an older one, and never ends a reply it did not know of. A thread that could not
be read once keeps its words and says why on the status line. Until the thread
holds your message, tapping it offers nothing. LLM Studio's tab draws its thread
through Gradio and was not changed. Until 2026-12-25 a reply still left the screen as it
ended, for as long as its saved thread took to arrive -- a blink on this machine, most of
a second over a remote connection -- with *Your last message has no reply.* in its place.

**Pictures** can be pasted into either composer, or chosen with the panel's
paperclip — or attached for you by **Auto Attach**, above. One per message, and
a second one asks whether to replace the first. The paperclip takes a **video**
too: the trimmer opens, and the part chosen waits in the chip — its contact sheet
and *20 s video · about 4,522 tokens* — for the next message (see *Video in a
conversation*). Only the newest picture in a
thread is shown to the model unless the thread chooses every one (**⋯ →
Pictures ›**, or Setup's **Show the model every picture in the conversation**
for a thread that has not chosen); the older ones stay in the thread and are
named to it, and no picture reaches the model larger than 640 pixels on its
longer side (see *Pictures in a conversation*). A message's picture shows on it
in the panel, fetched with the page's key like every other request the panel
makes; one that has gone, or cannot be fetched, is a placeholder that says
*Picture unavailable*. The file's name is never shown.
A picture is uploaded, decoded, checked and re-encoded before Send will go — so
"the upload finished" is something the server knows rather than something a
timer guessed — and Send says which of those it is waiting for. Paste works over
plain HTTP, which is worth knowing because the microphone does not.

**Voice** in the panel is the voice you already have: the same engines, the same
settings, one microphone and one speaker. Dictation here is always *review*
mode — what you said lands in the box for you to look at — whatever the
auto-send preference says, and it never changes that preference. The words go to
the thread you were in when you started talking, not the one you switched to
while the browser was asking for the microphone.

**Read aloud** — the speaker in the composer — is Voice Chat's *Speak replies
automatically*, one setting for both views, and it shows which it is: a lit
speaker when replies are read aloud, a grey speaker struck through when they are
not (a plain speaker, briefly, until the panel has asked). It is read from the
server whenever the panel looks, so a change made in LLM Studio or on the
Settings page shows the next time you open the panel. Pressing it changes the
setting on the server and, turning it off, silences the page at once and stops
the reply being spoken. And while it is off, every reply the panel asks for is
asked for without speech, so the server starts no voice work for it at all —
no engine warmed, nothing synthesised — even if changing the setting had
failed. (The server may still note, at most once every ten minutes, that
replies are not being read aloud; that line is a note, not audio work.)

While it is on, a reply the panel asks for is read aloud on this page, by Voice
Chat's speaker, from its first sentence — whichever tab you are on. The server
names the reply's speech in its answer to Send, Regenerate, Continue and Send
again, and the panel hands it to Voice Chat (until 2026-11-09 nothing did, and
every reply asked for here was synthesised for thirty seconds for nobody and
dropped). The panel's **Stop** stays up for as long as the reply is read aloud,
which goes on after its last word is written, and silences it.

**When something is happening** the panel says which thing: waiting for
resources, preparing the model, generating, saving. Never "Ready" while a reply
is waiting for the card, which is a gap measured in tens of seconds on a cold
model. Stop is there whenever a reply or its audio is.

**On the Conversation workspace itself** the panel hides its conversation
section and keeps its navigation — the same conversation twice on one screen is
two places to type into and one of them is wrong. One line says so, with a
**Show anyway** if you want it anyway. Leaving the mode or the tab brings it
straight back, and nothing behind it was stopped: no subscription dropped, no
reply cancelled, no audio silenced.

### Two windows on one conversation

Open the same thread in two browser windows and both of them work. That used to
be the way to lose an afternoon.

A chat file was written by whoever wrote last. A second window that had loaded
the thread ten seconds earlier, edited a message and pressed Save, saved *its*
copy — every reply that had arrived in between gone, no error anywhere, nothing
on screen to suggest anything had happened.

Now every conversation carries a revision, every change carries the revision you
were looking at when you made it, and the two are checked together with the
message you aimed at. If the thread moved you are told so, your draft is kept,
and you are offered a fresh look at it. Nothing is overwritten and nothing is
silently reinterpreted.

The same comparison protects a reply. A reply belongs to the server now rather
than to the browser tab that asked for it, so refreshing the page, closing the
panel or switching workspace mid-reply costs you the view and not the reply —
it carries on and saves itself. When it finishes it is written back against the
revision it was *started* at: if the conversation moved while the model was
thinking, the reply is not written over what arrived. It is kept, and you are
offered it — view it, copy it, save it as a branch from the conversation it was
actually answering, or discard it.

While a reply is arriving, changes to that thread are refused rather than
queued: a queue whose head is a language model is a window that has silently
hung. Reading, browsing, selecting a thread, typing and Stop all stay available.

Two smaller things fall out of the same work. A new thread's name is now
reserved on disk as it is invented, so two windows opening a thread in the same
second cannot be handed the same file. And a deleted thread's name is written
down, so a reply still in flight when you deleted the thread cannot recreate the
file with one message in it.

None of this is a setting and none of it can be turned off. Turning the Forge
Assistant off removes a panel; it does not put a conversation back in reach of
the last writer.

**The panel holds a live connection only while a reply is being written.** It
follows the conversation over one live connection, and that connection used to
be held for as long as the page existed - including while the tab sat unseen
for an hour - which is the connection that came back half-dead, open as far as
the page could tell and silent. It was then opened the moment you pressed Send,
which still held it through the half of a reply in which the server has nothing
to say - starting the model, waiting for the card, reading the prompt, which on
a slow placement is minutes - and a connection that is open and silent for
minutes cannot be told from a dead one. So a reply now has two halves and the
panel treats them differently. Until the first word it *asks*: one short
request after another for the reply's phase and how long it has been going,
each held by the server until there is something to say, two seconds at most
(since 2027-01-02; the first word had come up to two seconds late),
and the status line shows the wait (`Replying… 1:35`) rather than a bare word,
or says the server has stopped answering if it has. From the first word to the
last the connection is open and the reply streams in as before; it stays while
the reply is read aloud, and closes when both are done. A reply started
somewhere else - in LLM Studio, or another window - is found the next time the
panel looks, and asked after or followed from there. Every request the panel
makes has a deadline - twenty seconds, two minutes for a picture upload - after
which it is abandoned and said so; a Send whose answer was lost is not sent
again, the panel asks whether it arrived. And while the panel is open with
nothing on its way it looks every fifteen seconds, as well as when it opens,
when the window is focused, when you come back to the page and when you switch
workspace: that is how it picks up a move of LLM Studio to another
conversation, threads made or deleted elsewhere, a reply started from the tab,
and unread counts,
none of which it hears about live. A tab switched away mid-reply keeps the
connection until that reply finishes (at most ten minutes). A closed
connection is its resting state, so the status line never calls it a problem.
Voice Chat's own speech stream works the same way already: it opens for one
reply's speech and closes when that speech ends.

Implementation notes, the gates that still need a running Forge, and what to do
when adding a workspace adapter or a message action are in
[`docs/22-forge-assistant.md`](docs/22-forge-assistant.md).

### Where the log is

`<LLM data directory>/logs/llama-server.log` — beside the runtime and the
models. The LLM data directory is Setup's **LLM data folder** (*Advanced →
Files*), or `model_chain_llm` inside your WebUI data directory when that is
empty; not the extension folder, which an update overwrites. The console names
the file and its folder at every llama-server start, and the full path is shown
in Setup under **Loaded now → Details**, so finding it should never involve
guessing.

### What the log never contains

Nothing this extension writes to `model_chain.log` or the console names a path
on this machine, a file or folder you made or chose, or anything you typed.
That covers the install and data directories, the log file's own folder, the
pictures the Gallery Quadrant copies and where it copies them, the Voice Box's
samples, renders and outputs, LLM Studio's attachments and conversations, and
every prompt and message. A line that needs a location says which folder in
words (*the logs folder of the LLM data directory*); a line about something you
saved says what happened without naming it. Checkpoints are still named,
because a log that cannot say which model was loaded explains nothing -- by their
file alone, never the folder it is in under the models folder (2026-12-21: "remove the
checkpoint folder from that log line"; `mc_log_privacy.model_file`, and the filter takes
any such folder off a line that names a model's file, `unfolder`); presets, profiles
and layouts are named, being choices from a list.

LoRAs are not named (2026-12-30: "lora names are appearing in my logs. This is
violation of PII"). A line gives their number, or a tag, `lora-3f2a`: the same tag for
the same LoRA until Forge starts again and another after, so the lines about one can
be followed. The filter every line goes through puts the tag in place of a name in a
prompt's `<lora:…>`, in a message's `@forge.lora…`, and of any name Forge has for one of
its LoRAs, tracebacks included. One gap: a LoRA whose whole name could be an ordinary
word (*portrait*) is found there, in quotation marks or with its file's ending, and not
bare in a sentence.

Forge's own console lines are held to it too (2026-12-30: "Mask Forge console too"):
*[LORA] Loaded lora-3f2a for KModel-UNet with 228 keys at weight 0.8*, the same tag as
in `model_chain.log`, and so for a LoRA that does not fit the model, is missing or cannot be
read, or is being hashed (`mc_host_console.py`, put on by `preload.py` before Forge reads
the LoRA folders). Nothing of Forge's is changed on disk, and Forge's page still names
them. Not covered: a traceback that Forge or Gradio prints on its own. A log written before this keeps the names it has: delete
`model_chain.log` and its `.1` to `.3` before sharing one.

Conversation+'s macros are not named: their names are yours. A log line says
`@macro-3f2a` where it would have said the macro, the same tag for the same macro
until Forge starts again and another after, so the lines about one macro can be
followed without saying which it is; a macro of a picture's or file's settings is
`@object.info`. The filter every line goes through puts the tag in place of any
macro's name a line carries, so a line written later cannot name one either. And
every Forge run of a macro says what it will make before it starts -- *runs at
first pass 1344x768, Hires fix to 832x1024 -- another shape, which Forge squeezes
the picture into* -- with a line of its own when Hires fix's resize is moved to the
run's shape, at another size or at the macro's own.

A filter on the extension's logger holds the rule for anything a future line
might carry anyway: an absolute path that reaches a line, its arguments or a
traceback is replaced by `<path>` before it is written anywhere. A `<path>`
in your log is a line that should not have carried one, and is worth reporting.
The same filter shortens a line a speech worker's library wrote (in Python
logging's own shape, `WARNING:pocket_tts.…:`): from its first opening quotation
mark it says `…`, because PocketTTS's warning about a long chunk quotes the
reply it is reading. And the Voice Box asks for a card under its engine's name
alone (*Breeze TTS 2*), never a render's name, so the card's lines — *asked
for*, *has*, *stays warm* — and the image model's park reasons name no render
of yours.

### What the log says about waiting

Every wait a reply has, and whether what was done ahead of it helped, is one line in
`model_chain.log`, in counts, tokens and seconds alone -- no prompt, no words of
yours or the model's, no character's or thread's name, no file (2026-12-20: "set logs
so we know if this is effective ... ensure no PII in logs. No prompts or names"):

- *the reply's prompt was 26,412 tokens, 26,390 of them (100%) from llama-server's
  cache; the other 22 read in 0.1s (220 a second); the read-ahead's 26,385 were ready,
  read 41s before* -- how much of a reply's prompt was read already, and whether the
  read-ahead was used (*were not all used: the prompt parted from them at token N*
  when it was not). The notes, video and check questions say the same with their own
  name (*the notes question's prompt was …*).
- *read ahead the next message's start -- 26,385 tokens, 1,210 of them new, read in
  2.3s (526 a second); 2.9s in all; the next message reads its own words alone*, or
  *the next message's start was not read ahead: …* with why, in an error's kind or an
  HTTP status.
- *after the reply was shown, notes written in 14.2 s (1 message(s) waited in
  line for it)* -- what was done after a reply was let go, and for how long.
- *a message waited 9.8 s in line for the last reply's notes; its prompt was built
  again with them*.
- *Conversation+ — a thread was opened: the model was loaded in 21.4 s, it is read
  ahead now*.
- *not at full speed at 1,048,576 tokens -- the experts of 12 of 41 blocks in system
  RAM, MTP off; full speed on this card runs up to 131,072 tokens; at 1,048,576 the
  weights would have to come under 6.1 GB (this file's are 25.9 GB)* -- once, after a
  start on a card that gave something up; and *Setup — the required context was set to
  the full-speed length, 131,072 tokens (was 1,048,576)* after **Use**.

Scrolling is not logged: a drag or a scroll writes nothing anywhere, as since the
drag account was removed.

### Every error the page shows is in the log

A red or amber line anywhere this extension draws one is a line in
`model_chain.log` as well, and on the console: *Model Chain: LLM Studio's Setup
showed: …* followed by the words that were on the screen, at WARNING for amber
and ERROR for red. That covers the lines the server draws — LLM Studio's
notices, in its Setup, its Conversation and its workspaces, LoRA Details and
its Mix, Creative Mode's hints and the Gallery Quadrant's refusals — and the
lines a page draws on its own, which reach the log through the Forge
Assistant's journal: the Forge Assistant's status line, Voice Chat's and the
Voice Box's, the pop-over's message and an Enhance that failed in it, and the
notes of the message editor and the character's system prompt editor. Until
then a red line reached the log only when the code behind it happened to log
the same thing, and much of it did not.

It stays a log rather than a transcript of the screen:

- **Once.** A status line is drawn again on every poll, so a message is one
  line however often it shows, and another only after it has been off the
  screen for five minutes. The same line from two tabs is one line.
- **The cause, where there is one.** A failed LLM Studio operation writes its
  error's type and its traceback, at WARNING (they used to be written at a
  level the log drops); a failed run says them on its own *LLM run failed*
  line. A refusal, a lost connection or llama-server's own answer is a
  sentence and nothing more, and is written as its sentence. Either way the
  notice that then shows the words adds no second line.
- **None of yours.** Markup is taken out and a line is cut at 500 characters;
  whatever a line quotes — a sample's name, a render's — is left out as “…”;
  and a line that names something of yours outside quotation marks is written
  in other words: a LoRA library file that cannot be read is *a library CSV
  could not be read*, and a recording from a Bluetooth headset is *recorded
  from a Bluetooth microphone*, never by the headset's name.

Two kinds of failure had no red line at all and were the console's alone. A
Gradio event of this extension's that raised — Gradio prints the traceback to
the console and tells the page *Error* — is now one ERROR line, *a page event
failed in …*, with its traceback; so is a background thread of the
extension's that stopped on an error. An error a page script of this
extension's did not catch is sent as well, as *a page script showed: …* with
its stack under it, every address in it cut to its file's name. Nothing is
taken from the page or the console: Gradio still tells the page, and the
browser's console still has every error.

A log line is never the reason a screen did not draw. Nothing on the server
side of this raises, and the page sends at most twenty lines a minute, each
with a deadline, waits a minute for the Forge Assistant to be ready and drops
a line it cannot send. docs/07 §55 and docs/22 §3.61 have the rest.

### Is it really on the GPU?

The placement line says where the model was *sent*. The line after it says what
llama.cpp reported when it got there — the layers it offloaded and the size of
each buffer it allocated, read back from llama-server's own log:

```
llama-server ready — all layers on the GPU, 7,168 token context, 18.1 GB VRAM
llama.cpp reports 31/31 layers on the GPU, CUDA0 16.6 GB, CPU_Mapped 0.3 GB, CUDA0 KV 0.9 GB
```

The same summary is in Setup, under **Loaded now → Details**. A 2026 llama.cpp build
writes that report only at its *trace* verbosity, above the level the server
starts at, so the start passes `--log-verbosity 4` when the build's own help
text shows that scale; an older build spelling the same flag on a different
scale is left exactly as it was. A small host
buffer is normal — many models keep their token embeddings there even on a full
offload. A tenth or more of the weights in system RAM is not, and is called out
as a warning: it means the card had less room than this extension could see,
which is either another process holding VRAM (check `nvidia-smi`) or, on
Windows, the driver spilling the allocation into shared system memory rather
than failing it — NVIDIA Control Panel → Manage 3D settings → **CUDA — Sysmem
Fallback Policy**. Both look identical from the outside: the model loads, the
log says it is resident, and every reply runs at a fraction of the speed.

### Two kinds of free VRAM

The WebUI's own free-VRAM figure includes the blocks PyTorch is holding cached
and not using — correct for the WebUI, which reuses them, and a fiction for
llama.cpp, which is a separate process and cannot be handed them. So the LLM
side places against what the *driver* reports instead, and hands the cache back
to the driver before it starts a server. Nothing is unloaded to do that: what
is given up is the empty space between the models already loaded.

If you have seen `cudaMalloc failed: out of memory` on a card with twenty
gigabytes free, that gap is why.

### When it is slower than it should be

Four numbers separate the causes, and they are all in the console at every
start and in Setup under **Loaded now → Details**:

- **"N GB of the card is in use by something this WebUI is not managing"** —
  another process has it. Nothing here can reclaim VRAM it did not allocate;
  check `nvidia-smi` for a stray `llama-server` from a killed session.
- **"only N GB of system RAM is free and the model is M GB"** — llama.cpp reads
  the file through the page cache whatever ends up on the card, so a model
  larger than free RAM means a slow load and slow replies until something else
  gives that memory back.
- **"the card took N GB where this placement needs M GB"** — the weights did
  not all land on the GPU, whatever the placement line above it says. Either
  something else is holding VRAM, or llama.cpp'''s own fitter made room for its
  context and compute buffers by moving weights off the card.
- **"Last reply: llama.cpp measured N tokens/s"** — the only number here that
  is a measurement rather than a plan.

The vision projector is loaded from the start. A backbone that has one starts
with it beside the weights, so attaching a picture never restarts the server:
the first picture is answered by the same process as the text before it, with
its prompt cache intact. An unused projector costs no tokens per second —
llama.cpp runs it only over the image parts of a request, so a text turn is
decoded exactly as it would be without one. (From one log: the same model on
the same card, 7.2 to 8.1 tokens a second text-only against 7.3 to 7.6 with the
projector loaded, the difference tracking context length and not the
projector.) What it costs is over a gigabyte of the same VRAM the weights want,
at start; placement counts it, so on a tight card the backbone may land with
fewer layers on the GPU than it would text-only. **Setup → Advanced →
Vision projector** keeps the old rule as a choice, *When a
picture is attached*: text turns start without it, and the first picture
restarts the server once with the projector, which then stays. Under either
rule vision is a capability a server acquires, not a mode each message switches
on and off:

```
    OFF  ->  TEXT_ONLY  ->  VISION_LOADED
```

and no ordinary request moves it back. A vision-capable server answers text
perfectly well, and rebuilding a smaller one would spend a model load, a CUDA
context and the prompt cache to reclaim memory that has already been paid for.
It is given up when the server itself is — Unload, a model or device change, a
memory reclamation, a crash, or the WebUI closing.

Two llama-servers do not share this. If Creative and Spatial are configured onto
separate processes, one of them loading a projector leaves the other exactly as
it was; if they share a process, they share whatever that process can do.

For a managed multimodal backbone none of this needs setting up. A projector
that is not on disk yet is not fetched for a text-only start; if it is missing
from the bundle when a picture is finally attached, the exact catalogue
artifact is downloaded and hash-verified first, the request is then sent with
its image intact, and nobody is asked to go and find a file. If
that download cannot be completed the request fails and says so; the text model
that was running is left running.

### When it will not start

A card with room on it can still refuse to give that room out in one piece —
22.8 GB free and a single 17.8 GB allocation refused is a real reading from a
real 24 GB card, and Windows is stricter about it than any arithmetic can
predict. So it is not predicted: the reason llama.cpp gives is read out of its
log and reported as a sentence ("it asked the driver for 17.8 GB in one piece
and was refused"), and the start is then tried again with more headroom held
back, up to twice, each attempt logged. What used to be no reply at all is now
a slightly smaller placement that works.

Only running out of memory is retried. A corrupt model, a missing projector or
a port in use fails once, immediately, and says which.

### What the console says

Every run reports itself to the WebUI console: llama-server starting with the
model, device, placement and context; a run starting, what it is waiting for,
what it is doing, and a progress line every few seconds while it generates; how
it ended and how long it took; and llama-server stopping with the VRAM released.
Load, Unload and a model change are logged too.

None of it is content. No prompt, no reply, no message, no character name, no
thread title — only what kind of run it was, how far it got, how big and how
long, and which model on which device.

### What runs it

llama.cpp, in its own process, exactly as the standalone application ran it.
GGUF weights, an optional multimodal projector, and a choice of full GPU
offload, partial offload, mixed system-RAM execution or CPU. Nothing is
converted into a PyTorch model and nothing is handed to Forge's memory manager
to move — a separate process is what makes it possible to hand VRAM back
reliably, because ending it releases the allocation with a certainty no
in-process cache can offer.

**Point it at a model you already have.** LLM Studio looks for its runtime and
weights under a data directory, in this order:

1. `PROMPT_MASTER_ROOT`, the standalone application's own environment variable;
2. Setup's **LLM data folder** (*Advanced → Files*);
3. `<WebUI data directory>/model_chain_llm`.

The first two exist so an existing Prompt Master install is reused as-is —
runtime, weights, characters and chats — rather than downloaded again.

**Which llama.cpp.** Every family -- CUDA 12.4, CUDA 13.5, the processor build
and SYCL -- is pinned to llama.cpp b13608 (Qwen4 needs b12971 or later, Muse
Glimmer 1.5 b13586), with
each archive's size and SHA-256 in `mc_llm_runtime_components.py`, whose pins
win over the vendored manifest's. A runtime folder this extension downloaded
before carries no release marker and is b10621: at its first start, with no
other server of ours running from it, the pinned build is fetched and swapped
into that very folder, and LLM Studio says *Updating llama.cpp from b10621 to
b13608* meanwhile. So is one marked b13007 or any other older release. A failed update leaves the start on the older build with a
line in the log; a model the older build cannot read is refused in a sentence
naming the update. A build you gave it yourself (Use your own build) is marked
adopted and never replaced. What builds since b13007 read differently is handled:
`--load-mode none` in place of `--no-mmap`, version-4 saved caches,
`"echo": true` on every chat request so a continued reply's opening comes back
to be taken off, and thinking turned off in the model's own words (Qwen4's
"off", Muse Glimmer's "low", the rest "none").

### First-time setup

Everything is in **Setup**, and most of it happens by itself: press a device in
**Run on**, choose a model in **Model**, and the first switch to a device gets
what it lacks.

**The llama.cpp runtime.** Each device gets its build the first time it needs
one. A build already sitting in `<data directory>/runtime/` is used -- including
one left there by a standalone install you pointed at -- and otherwise the
switch fetches and SHA-256-verifies llama.cpp b13608 as pinned in
`mc_llm_runtime_components.py` (see [What runs it](#what-runs-it)), the SYCL build
for the Intel GPU, into a runtime directory of its own (see
[Intel Arc through SYCL](#intel-arc-through-sycl)). Those are **Windows x64
archives only**. Elsewhere, or for a build of your own, **Advanced → Files →
Use your own build** takes the path to a `llama-server` binary (or the folder
holding it) from any llama.cpp release you already have, and it is copied into
the data directory; that route works on every platform.

The runtime is copied in rather than referenced where it lies, because it is a
program this extension *starts* — unlike the weights, which it only reads. A
release folder is copied whole, since llama.cpp loads its shared libraries from
beside the server; a distribution-packaged `llama-server` that finds its
libraries on the system path is copied on its own, and the panel says so,
because that one stops working if the package is removed.

**The model.** A catalogue model from the **Model** chooser, downloaded where
you say ([The Setup](#the-setup)), or **A file of your own…**: any GGUF on disk,
with or without a projector. A file of your own changes two lines of state and
downloads nothing. The **Find the projector
beside it** button suggests a neighbouring `mmproj` file — check it belongs to
that model, because nothing in a filename proves it does.

Every path box has a **Browse** button beside it, and it opens your operating
system's own file dialog, so none of this has to be typed. (If the WebUI is
running with `--listen` or `--share` it is being looked at from another machine
and a dialog opened on the server would be no use to you, so a folder browser
opens in the page instead and says why.) If you would rather paste, paste
anything reasonable: Explorer's *Copy
as path* quotes (`"C:\models\thing.gguf"`), a dragged `file://` URL,
`%USERPROFILE%\models`, or the **folder** your models are in — a folder holding
one model is not an ambiguous answer, and a folder holding six is answered by
naming them. Point it at the wrong shard of a split model and it takes the
first, because that is the one llama.cpp wants. Whatever it works out is
written back into the box, so what was recorded is always visible.

### Context, and what it costs

**Each model keeps its own context and cache type**, in Setup's **Context**
section, where they used to be two settings every model shared -- and a
catalogue model's profile overrode them where nobody could see. They are kept by
what the model is -- the architecture and the name its header gives -- so a model
moved to another drive keeps them, and every size of one model shares one set.
Until you set them a model runs with what it ran with before: a catalogue model
its profile's context and cache types, a file of your own the old Settings
page's context in f16, and Qwen4 its native 1,048,576 tokens in q8_0. The cache
types are passed to every start now, so what is priced is what llama.cpp is
told (the old cache-type settings were priced and never passed).

**A context you set is required: a start never runs with less.** *Automatic*
sizes the context to the free memory and gives ground first when a card is
short, as every context did before. A number is never shrunk:

- A long one -- 131,072 tokens or more -- gets room from the experts alone,
  moved to system RAM; then leaves MTP off for that start, its draft context
  being as long as the conversation's (5.6 GB for Qwen4 at a million tokens);
  then gives up the writers' room beside it; then the start is refused. A model
  with no draft blocks has no draft to give up.
- A short one moves experts, then whole blocks, then runs in system RAM, as
  before; only the context no longer gives ground.
- A refusal is a sentence, raised before anything running is stopped: the
  context, what it needs and what is free -- *1,048,576 tokens need at least N GB
  on the NVIDIA GeForce RTX 5090 even with every expert in system RAM, and M GB
  is free there* -- and the longest context that would fit, which Setup offers as
  **Start once at N tokens**: the next start runs at that length once, and the
  one after asks for the required context again. Never done for you.
- System RAM is checked too: a long required context on a card puts experts in
  system RAM, and when they would not fit there above the floor kept free the
  start is refused the same way. On the Intel GPU the shared memory that is safe
  to use is the measure, and a shortfall is refused in a sentence.

**The writers' room.** A long conversation is one cache, and a prompt writer --
Prompt Studio, the Krea writer, Mini Paint's Enhance -- sent to the same server
would push it out. So a long required context runs one pool of its context plus
32,768 cells shared by two slots (`--kv-unified`, `--no-cache-idle-slots`,
`--parallel 2`): the conversation keeps its million tokens and a writer's prompt
is read in the room beside it. Below 131,072 tokens the warm caches are what
they always were.

**What a million tokens costs, priced as b13007 allocates it.** Qwen4's cache is
its ten attention blocks and the sparse-attention indexer's keys beside each:
13,600 bytes a token in q8_0, 13.3 GB at 1,048,576 (a GB here, as on every line
the extension writes, is 2^30 bytes). On top of it, and all reserved when the
server starts, so the card has to hold it before the first message:

- the mask llama.cpp reserves for every cell a prompt is read against (2 bytes x
  512 x cells, 1 GB at a million);
- the sparse attention's selection beside it -- every pool's score, and which
  cells each token attends to (1.8 GB at a million);
- with a quantized cache, the f16 copy of the widest block's keys and values a
  prompt is read through (2.1 GB at a million). On a CUDA card b13007 reserves it
  with the rest, where b10621 took it only when a long prompt was first read;
- with MTP, its draft context: a cache of its own in f16, a mask and a selection
  as large as the conversation's, and a copy of the model's hidden states (5.6 GB
  at a million).

The 5090's first million-token start reported each of them within a percent
(docs/07 §54.10). The experts' share is read from the file's tensor table (88%
of Qwen4, where the header's arithmetic said 98%).

Two costs, kept separate because they behave differently:

- **the cache** — memory for the key/value cache a context implies, which
  Setup's **Context** section shows for the required context;
- **runtime reserve** — llama.cpp's scratch space, which exists whether the
  context is 512 tokens or 128k.

The cache is worked out from the model's own GGUF header rather than from a
tokens-per-gigabyte rule of thumb, because a rule of thumb is wrong for every
model. A grouped-query model with 8 KV heads costs a quarter of what a 32-head
model of the same width costs, and the header is where that is written down.

Where it fits is what **Run on** answers: pressing a device prices it -- *N
tokens fit on the RTX 3090*, then what goes on the card, what goes to system RAM
and what is read from the disk as it is used -- against what is free there now,
the image model and WanGP counted, and stops nothing to find out.

The runtime reserve starts as a coarse allowance and is then replaced by
measurement: the first real load of a given model and placement records what the
card actually lost — on the Intel GPU, the buffers llama.cpp reports allocating —
and the panel says **calibrated** instead of **estimated** from then on. What is
kept is the server's own overhead, with every warm cache's key/value cache taken
out of it, so a load measured with six caches prices one cache, or three, by the
cache arithmetic alone.

**A start llama.cpp says will not fit is stopped.** About a second into a start,
b13007 writes what it will put on the card against what is free there, and when
it has been told how many layers to put on the card it goes on regardless: on
Windows the driver keeps what does not fit in shared system memory, read over
PCIe on every token, and the card reads as full. So the start's own words are
read as they are written: llama.cpp's projection, what it leaves out of it (the
vision projector, MTP's copy of the hidden states) and what is kept on the card
for others, against what was free, with a quarter of a gigabyte to spare. A
start that would not fit is stopped before the weights load, the console says by
how much --

```
Model Chain: llama.cpp projected 31.9 GB on the card, 1.2 GB more beside it, against
             30.3 GB free: 3.0 GB short, so the start was stopped before the weights loaded
```

-- and the next try asks for that much more room, which moves experts to system
RAM or leaves MTP off. A build that writes no projection is left alone. After a
start, buffers that did not fit are said in numbers (*llama.cpp put 31.9 GB of
buffers on a card that had 30.3 GB free … 2.8 GB did not fit*), and the start is
recorded at what llama.cpp says it took, plus its own CUDA context, rather than
at a card that read as full: the next start is priced at what this one really
took.

**A server the card's reading never saw is not added back.** Some drivers report
a card's free memory late, or not at all: on the 3090 of 8 December the reading
was the same before and after a start that put 18.5 GB on the card (*the card's
free VRAM moved by 0.0 GB after llama-server started, but llama.cpp reports
18.5 GB*). The start is recorded at llama.cpp's figure, as above, and beside it
what the reading saw. Every question of the form *how much room is there without
this server* adds back only what the reading saw: whether a running server could
hold more of the model, the price of the start that would replace it, Setup's
**Run on**, LLM Studio's table, and the wait for WanGP's room. Memory the reading
never took away, added back, is counted twice. On that 3090 it read as 41 GB on
a 24 GB card, so every second message stopped a server that worked, to start
one that could not fit.

**An upgrade that will not start goes back.** A running server stopped for a
larger placement that then fails to start is started again as it was, in the
same request, so the reply still comes:

```
Model Chain: llama.cpp projected 26.7 GB on the card, 1.2 GB more beside it, against
             22.8 GB free: 5.3 GB short, so the start was stopped before the weights
             loaded. The placement that was running is started again, and the larger
             one (all layers on the GPU, 6 warm prompt caches) is not tried again until
             the card has 5.3 GB more room
```

The larger placement is not proposed again until the card reads the room it
was proposed in plus what llama.cpp said was missing (3 GB where it said
nothing), or the model's settings change. A start tried again after the stop
counts the stopped server only while the card's reading has not yet given its
memory back.

### Taking turns on one card

Two choices, in LLM Studio's Setup (**The LLM and pictures on one card**, under *Sharing the
cards → With image generation*) and in Conversation+'s **⚙** Settings; one setting for every
conversation, and your next message or picture goes by it:

| Choice | What it does |
| --- | --- |
| **Switch** (the default) | The LLM has the whole card, writes at full speed, leaves for the pictures and comes back. |
| **[Side by side](#side-by-side-on-one-card)** | Both stay on the card and work at the same time. The LLM writes more slowly, and nothing waits or loads again. |

**Switch** is this section.

Where the LLM runs on the card Forge generates on, the extension runs one queue for the two
(2026-12-24: "it is never acceptable to spill over into system ram for image generation! and
i want full speed or fastest LLM"; "manage the queue, and load / unload vram to allow for my
request in best order till queue is empty").

- **Both stay when both fit whole.** Nothing is moved.
- **A picture has the whole card.** Every Generate on Txt2Img and Img2Img, and every
  Conversation+ picture, waits for a reply being written on that card to finish. Then the LLM
  leaves before any of the image model is loaded. Forge's own loader asks once more, for
  whatever it is about to load, so no script or tab goes round it.
- **The LLM has the whole card in its turn**, at the size and speed it has alone. The image
  model is parked in system RAM until its next picture, or dropped and read from its file
  again where system RAM is short. It never runs from there. The LLM is sized to the card as
  it is once the image model has left. Until 2026-12-24 it was sized to an estimate that left
  1.6 GB out, came up with a few blocks' experts in system RAM, and was loaded again by the
  next message; one block's worth of room is no longer a reason to load it again either.
- **The order is the one with the fewest swaps.** Whoever has the card finishes the work that
  is ready, then the other goes: every prompt is written, then every picture is made, then
  the messages sent meanwhile are answered. A card waiting says *Waiting for the language
  model to finish on this card*; a message waiting says *Waiting for 3 pictures queued before
  it…*. Work that was only announced holds the other side for 20 seconds at most.
- **When the pictures are done** the LLM is started again and reads the conversation, so your
  next message does not wait for the load: *The pictures are done: bringing the language model
  back…*.
- **A prompt a picture is waiting for** (Creative Mode, a Smart layout, Neutralize Prompt)
  is written first, and the LLM leaves as Forge begins to load.

**What the card really has free.** On some Windows machines the driver's free figure never
counts llama-server: it says 22.7 GB free with an 18.5 GB model there. The LLM's side has
allowed for that since 2026-12-08; pictures did not, and were loaded past the card into
system RAM. What a reading does not see is now taken off it everywhere, Forge's own reading
included, whichever choice is on. A start says so in the log: *GPU 0's free reading does not
see 18.5 GB of this llama-server*.

An LLM on another card, the Intel GPU or the processor is not part of any of this.

### Side by side on one card

With **Side by side** (2026-12-24: "Slower without interrupt is better than fast with many!")
the LLM is loaded once, in the room your pictures leave, and stays:

- **How much it gets.** The card, less the most any of your last 10 pictures needed, less 1 GB
  kept free. That is the same whether a picture is loaded or not, so the LLM is not loaded
  again from one message to the next. Before the first picture, the checkpoint chosen now is
  priced. *VRAM the LLM may keep* on *Custom* is a ceiling here too.
- **What gives.** A mixture-of-experts model moves its experts to system RAM, as many as it
  must. On a 24 GB card beside a 17 GB picture, Qwen4 at 19 GB and a 16,384-token context
  keeps about 5 GB of itself on the card and about 16 GB in system RAM. It reads and writes
  more slowly for that.
- **Nothing waits.** A reply is written while a picture is drawn. In Conversation+ each
  picture of a reply starts as its call is written, as it does with the LLM on another card.
- **A picture that needs more** than the LLM leaves it waits for the reply being written, and
  then takes the LLM's room. The LLM comes back smaller. The picture never runs from system
  RAM.
- **Loading the LLM** waits for the picture being made, and the next picture waits for the
  load: *Waiting for the language model to load beside this picture…*.

The log says for each picture *side by side — this picture needs 17.0 GB and has 17.8 GB beside
the language model's 4.1 GB; both go on*, or that the LLM leaves for it.

**Which is faster.** Switch, whenever a reply is long. One message on a 24 GB RTX 3090 with
Qwen4, BBox and `@deepvision` (2026-12-24, before the changes below), from Send:

| | Switch | Side by side |
| --- | --- | --- |
| Reading before the first word | 9 s | 134 s |
| Writing speed | 111 tokens a second | 31 |
| Reply finished | 1 min 18 s | 6 min 34 s |
| First picture | 2 min 1 s | 7 min 19 s |
| Every picture | 7 in 3 min 51 s | 6 in 10 min 9 s |

About half of that, by our reckoning, was not the choice's own doing. It has been put right,
and not measured since:

- **Pictures start during the reply** after `@deepvision` too. They had waited for the last word.
  With `@deepvision.layout` they still do.
- **A prompt is read in longer steps**, 2,048 or 1,024 tokens where there is room, not 512. With
  its experts in system RAM, llama.cpp copies them to the card once a step, 5.6 s on that card's
  slot. A step under 256 tokens, a small picture say, is read by the processor instead.
- **The LLM is no longer moved for room that is there.** The card's reading began to see
  llama-server only after its start, and its memory was then counted twice.
- **No picture waits for the conversation being read ahead**, which it had taken for a load.

The writing is what remains: it is your processor and memory that do most of it.

### Sharing the card

For a prompt the running picture is itself waiting for (Creative Mode, a Smart layout,
Neutralize Prompt), one rule:

> **The image model keeps its VRAM. The LLM uses what is left over.**

The image model is the workload; the language model writes a prompt for it. A
helper that throws a fourteen-gigabyte checkpoint off the card so it can think
faster has made the thing it was helping *slower* — the checkpoint is wanted
again seconds later, so every byte borrowed is paid for twice, once moving the
weights out and once moving them back.

So the LLM is placed in the VRAM the image side is not using, and when that is
not enough it makes itself smaller rather than asking:

| Rung | What gives ground |
| --- | --- |
| 1 | It fits in what is free. Nothing moves. |
| 2 | An *Automatic* context is lowered. A cache nobody has filled yet is the cheapest thing on the card to give up. A context you set is never lowered: see [Context, and what it costs](#context-and-what-it-costs). |
| 3 | For a mixture-of-experts model, the experts move to system RAM. They are most of the weights and two are consulted per token, so this buys back the most VRAM for the least speed. |
| 4 | Blocks move to system RAM, four at a time. |
| 5 | The whole model runs from system RAM. Slow, and still an answer. |

Whatever gets reduced is reported. If an *Automatic* context became 24k to fit
alongside a checkpoint, the status line says so.

The other direction is not symmetrical: **an image generation always outranks an
idle LLM.** Ordinary txt2img has to keep working, so a background llama-server
that could starve a generation you are watching would be a bug rather than a
setting.

What else happens to a warm llama-server when a generation starts is a setting. **Side by
side** keeps it whatever this says:

| Setting | Behaviour |
| --- | --- |
| **Keep the LLM loaded** (the default) | llama-server is left where it is. It is holding spare VRAM, so the generation is unaffected and the next prompt starts warm. |
| **Free the LLM for every image** | llama-server is stopped — and a warm VibeVoice unloaded — and the generation gets every last byte, at the cost of a model load per image. |

Neither setting ever *starts* one. **llama-server comes up on the first request
that needs it and not before** — a warm-up is not a request, and a language
model started on spec takes VRAM the image plan may be about to want. From a
user's log, warming it ahead of a generation left 17.7 GB of an 18.4 GB
checkpoint resident where 18.4 had been a minute earlier, so the next Generate
found the image model not ready and the pass that followed stopped llama-server
anyway to get the room back. A generation that consults the language model — a
Krea roll, a Spatial layout — makes that request itself a second into the job,
which is not later than the work needs, and the placement is then sized against
a card whose checkpoint is already resident rather than one that merely looks
empty.

The default's rule is stated as a sentence and implemented as one:

> Never unload merely because another workload started. Demote only because the
> incoming workload actually needs the memory.

"Actually needs the memory" is decided in `make_vram_room`, which is where the
cross-workload reclaim hook lives — so a generation only reaches it by asking
that function for a budget. Stage 1 asks whenever a checkpoint was swapped in
**or** whenever a language model is holding VRAM on the image card, the second
being the case a plan with no Stage 2 would otherwise never produce. With no
language model on the card the question is free and nothing is said, which is
what keeps this off the console of anybody who does not run one.

**A warm-up is not a generation, and never spends the LLM's VRAM.** Warming the
image model between generations goes through the same `make_vram_room`, but asks
it not to reach the reclaim hook: it takes what is genuinely free, moves what
fits, and reports the model partially warm if that is all it managed. Nobody has
pressed anything at that point, so stopping llama-server would cost a model load,
a discarded prompt cache and possibly a conversation for an image that may never
be asked for — and it would buy nothing, because the generation that does arrive
asks the same question for itself and reclaims then. Image-side eviction is
unaffected: moving our own weights to system RAM is cheap and keeps them cached.

That rule is why the default is the fast one. A stopped server is not only a
reload: it is llama.cpp's prompt cache thrown away, so the standing instruction
above your prompt — several hundred tokens that have not changed — is processed
from scratch again before the first word appears.

#### One model, several servers, one copy in system RAM

The same rule reaches system RAM, and there it had a counting error that ended
servers for nothing.

llama.cpp reads a GGUF through `mmap`. That is deliberate and it is the warm
tier for language models: after one load the file's pages are in RAM, stopping
the server does not evict them, and the next start reads at memory bandwidth
instead of off the disk. `--no-mmap` is added for two placements — the one that
overrides some tensors to the processor while the rest stay on the card, and the
Intel GPU, whose buffers are a copy of their own (see
[Intel Arc through SYCL](#intel-arc-through-sycl)) — and never for a placement
that is entirely in system RAM.

It follows that **two servers naming one file are two mappings of one set of
pages.** Roles are separate processes, so a Neutralizer and a Creative on the
same model are two llama-servers; the weights are in memory once, and only each
server's own KV cache and buffers are private.

The accounting summed per server, so it reported a second copy that was never
made. From a user's log:

```
[Neutralizer] system RAM after this server loaded — 47.3 GB free ...
              12.5 GB in our language models
[Creative]    system RAM after this server loaded — 39.1 GB free ...
              25.0 GB in our language models
```

The counter claimed **+12.5 GB**; free RAM fell by **8.2 GB**, most of it the
second server's own cache. Two consequences, and the second one ended processes:

- the figure in every `system RAM` line, and the one `_llm_ram_note` puts on a
  cache refusal, over-stated what the language models held;
- **a start asked the machine for room it did not need.** `_admit_host_ram` asks
  for the model's full size before a server comes up, and when that does not fit
  above the floor the broker stops an idle server to make space. With the same
  GGUF already mapped by a sibling, the ask was for memory already spent — so
  the answer was always no, and the thing that gave ground was the very server
  whose mapping made the ask unnecessary. **A sibling ended to make room for
  itself**, paying a reload and a cold prompt cache for zero bytes.

Both now count per GGUF rather than per server: the largest claim any running
server makes on a file, once. A start asks only for what it *adds*, so a model
a sibling already holds costs nothing and moves nothing, and says so:

```
Model Chain: [Creative] this model is already in system RAM for another server
             — 12.5 GB of it, mapped once and shared — so starting this one asks
             the machine for nothing and nothing was moved to make room
```

A runtime that cannot name its model is counted on its own, exactly as
everything was before. That is the direction that over-states a claim, and
over-stating only ever costs an eviction that was not needed — never a load the
machine could not take.

This is the same correction the image side made first, and it is worth stating
in the same words it used: **the weights that are in system RAM are a stake, not
a demand.** Asking whether there is room for memory that is already committed
gets "no" on a full machine, every time, for a request that needed nothing.

That sharing is the processor's. A placement on a card or on the Intel GPU
copies the weights into device buffers the process allocates for itself
(llama.cpp computes straight from a mapped file only on a device that can, and
neither its SYCL nor its Vulkan backend does on an integrated GPU), so two such
servers of one model are two copies of it.

#### More than one llama-server: the two settings

Two choices under **Setup → Prompt writers** decide how many servers there are
and what happens when they want the same memory:

| Choice | Choices | What it decides |
| --- | --- | --- |
| **When two use the same model and device** | *One server* (default) · *One each* | Whether roles with identical settings share the shared server. One server is one process and one copy of the weights; each mode keeps its own system prompt warm in a cache of its own on it (*Warm caches*, in Setup → Context). One each gives every role a server of its own, and on a card or the Intel GPU a copy of the model each. |
| **When two want the same memory** | *Automatic* (default) · *Take turns* · *Coexist* | What a start does about another of our servers in the same memory. Take turns stops the others first, every time. Coexist never stops anything. Automatic takes turns on one card, and in system RAM — the processor and the Intel GPU — lets them coexist until a start would not fit, and then takes turns. |

Taking turns works in both directions — a role's start stands the shared server
down and the shared server's start stands a role's down — and never stops a
server in the middle of a reply. A server whose own model is already up asks
nothing of the others. Each switch between two servers costs a model load, which
is why identical roles are better on one server than taking turns. In system RAM
it used to do nothing at all: it asked the other server to give back VRAM, which
a server in system RAM declines, and the log still said one had been stood down.

### Why the second prompt is faster than the first

llama.cpp keeps the last prompt and resumes the next one at their common prefix.
Krea's instruction sits above your prompt and the creative brief, and never
changes, so only the brief has to be read on the second roll and every one after
it. Two things make sure that actually happens:

- **The instruction is prefilled at startup**, on a background thread, while
  llama-server has nothing else to do. It never queues in front of your work —
  it asks for the GPU as background and gives up instantly if anything else
  wants it — so the roll it would have delayed is exactly the roll it skips.
- **`--swa-full`** is passed when the build supports it, on every device, unless
  you choose the window in Settings (see *What the window costs and what it
  saves* below). A sliding-window model (Gemma is one) can otherwise only resume
  at a checkpoint llama.cpp happened to take, which on a measured run meant 668
  matching tokens resumed at 460 and the other 208 read again — seven seconds of
  watching a progress bar. The memory this costs is memory the estimator has
  always reserved.

**A server that is up stays up.** Placement is decided when llama-server is
started, not before every message. Once it is running, a message is answered by
the server that is already there — which is what keeps llama.cpp's prompt cache,
so a reply reads the message you just sent instead of reprocessing the whole
conversation. It is replaced when you change something (the model, the device,
the offload, the context, the cache types), when the image side takes the VRAM
back, or when the card has since freed up enough to put meaningfully more of the
model on it than it is running now. It is never replaced with a *smaller*
placement: a running server holds its VRAM whether or not it is using all of it,
so moving it into a corner of the card frees nothing — when the image side needs
that memory it says so, and the server stops.

When the image side does need the VRAM back, you choose what happens to the LLM:
stop the server, which releases every byte and leaves the weights warm in the
system page cache so a restart reads from RAM rather than disk; or keep it
running with its weights in system RAM, which avoids the reload and is much
slower to generate with. Kept running, it is the same server: the context it ran at,
the same cache types, chat template, control vector, saved prompt caches and
accelerator, the vision projector it had loaded, and Learn's start stays Learn's. Your
next message is answered by it, with no reload, for as long as the image job that took
the card is the one in force; when a later image job leaves room for at least a quarter
of the model on the card at the same context, the next message moves it back there, and
otherwise it stays where it is. A move back that runs out of memory goes back to system
RAM. Until 2026-12-12 a moved server came back at 8,192 tokens whatever it had run at,
was started without those settings, and was never reused: the next message stopped it
and loaded the model again, so the reload was only put off
([docs/07 §77](docs/07-llm-studio.md)).

### Gemma's last reply is not read again

Gemma 4's chat template writes the reply it is generating and the reply it
generated differently. With thinking off, every new prompt ends with an empty
thought marker, and the reply is written after it:

```
<|turn>model
<|channel>thought
<channel|>The reply…
```

Once that reply is in the history, the template deletes the marker, so the same
turn reads `<|turn>model` followed straight by the reply. llama.cpp resumes a
prompt where it stops matching its cache, and that was four tokens before the
last reply — so every turn read the model's own last reply again. From one
user's llama-server log, a turn on the Intel GPU read 394 new tokens after a
reply of 331: nearly all of it the reply, at about 80 tokens a second.

llama-server is now given a copy of the model's own template
(`--chat-template-file`) in which a past reply keeps the marker it was written
after, when thinking is off. The next prompt then matches the cache through the
end of the last reply, and a turn reads only what is new. Checked against
llama-server b10621 with Gemma 4's own template: the match moved from four
tokens short of the last prompt to the whole of it.

- **Only Gemma 4's template is copied.** It is read from the model file and
  recognised by all three parts of the asymmetry: the turn opening (exactly
  once), `strip_thinking` on past model turns, and the empty marker at the end
  of the prompt. Any other template is left as it was.
- **Replies are read as before.** llama-server picks Gemma's reply parser from
  the template's markers, and the copy keeps every one of them.
- **A first message renders exactly as it did**; the marker is added only in
  front of a past reply.
- **The copies are kept in `chat_templates`** under the LLM data root, each
  named for its own content.

**Setup → Advanced → Gemma 4 → Empty thought marker on past replies** is
*Keep* by default; with *Drop*, llama-server uses the model's own template as it
always did. Either way takes effect at the next start of llama-server.

If a turn still reads the last reply again, llama-server's log says how far
each prompt matched (`checking sim`). The first thing to look at is whether the
replies begin with a space or a new line: the template trims a past reply, so
the match would then stop where the reply begins rather than where it ends.

### Your conversations in system RAM

When a reply takes the warm cache another conversation was using, llama-server copies
that conversation into system RAM first, and a later reply that continues it picks it up
from there instead of reading it again (llama.cpp b13007's own prompt cache, up to 8 GiB).
That is how a question in another thread leaves your thread as it was. Qwen4's copy is
about 0.7 GB for a 50,000-token thread. Conversation+'s Learn runs on a start of its own
since 2026-12-12, which keeps nothing once Learn closes ([docs/28 §56](docs/28-conversation-plus.md)).

- **Room for a long context.** A model started with a required context of 131,072 tokens or
  more gets room for one conversation at its whole length -- never less
  than llama.cpp's 8 GiB and never more than a sixth of your RAM -- and the console says so
  (`llama-server may keep up to 17.2 GB of conversations in system RAM`). It is a ceiling, not
  memory taken: llama-server lets the oldest copy go when it is full.
- **Said after every reply.** `model_chain.log` says how much of the reply's prompt came from
  llama-server's cache and what its copies take now (`the reply's prompt was 41,230 tokens,
  41,180 of them (100%) from llama-server's cache; it keeps 1.4 GB of conversations in system
  RAM`), and Setup's **Loaded now** shows the copies beside the model's own RAM.
- **Not counted elsewhere.** Starting and stopping the model is decided as before, and a model
  on the card is never stopped for its copies.

[docs/07 §74](docs/07-llm-studio.md) has the rest, and the one case where a thread is still
read again.

### A conversation's cache across a restart

llama-server keeps what it has read of a conversation only while it runs. The
first reply after a WebUI restart, Unload, or a change of model or device reads
the whole conversation again — from one user's logs, four to six thousand tokens
at 25 to 90 a second on the Intel GPU, one to four minutes before the first word,
on top of the model load. A cache kept on the RAM disk spares that while Forge
runs: after an Unload, a change of device, WanGP taking the card back, or a server
ended for not answering. Never after Forge itself restarts: Forge's end empties the
RAM disk of them (below).

**A Conversation+ reply is read again once its results are in** (2026-12-18, from
the user's logs: "there is still delay / latency on the chat thread"). Each picture or
video a reply's call makes writes a line into the reply -- what it made, by which macro
-- after llama-server has read that reply. A model that goes back only to a checkpoint,
Qwen4 among them, then read the whole reply again at the next message: about 2,400
tokens, 5 s on the 5090, every time. Once the last result of a thread is written, with
nothing of the thread still queued, writing its prompt or running, the conversation is
read again in the background (*Updating cache…*), so the next message reads only itself.
A job waiting for **Run** under Ask first does not hold it back. A re-roll's giving back
that is waiting is not replaced; the reading comes after it.

**A Conversation+ thread is read again when its macros change** (2026-12-18,
from the user's logs: a macro saved and two deleted cost the next reply 28.8 s reading
25,676 tokens; "Fix rereads then merge"). A Conversation+ thread's system prompt ends
with a note of each of your macros, so adding, removing or renaming one, or changing its
About, kind or fixed prompt, is a change at the front of every later prompt. Four seconds
after the last such change -- or Conversation+ itself turned on or off -- the thread is
read again in the background (*Updating cache…*) if what its system prompt ends with is
not what its cache was read with, so the next message reads only itself. A burst of
changes is one reading. A change of the macros reads the Conversation+ thread that last
sent a message, a switch its own thread; a change the notes do not show -- a guide,
ticks, sizes, LoRAs, literals -- reads nothing, and since 2026-12-22 neither does BBox,
whose rules go with the message; with no model running there is no cache to keep
([docs/07 §87](docs/07-llm-studio.md)).

**Kept on a RAM disk, or nowhere** (2026-12-17: "rebuild our cache handling so that it
never writes to SSD. There should be a toggle to decide whether or not I want to save
that cache inside of my RAM folder or not at all"). Setup's **Conversation caches** is
*Off* by default: llama-server is then started with no folder for slot files and
writes none, on any drive. *RAM disk* keeps them in **RAM disk folder**, a folder on a
RAM disk you made (AIM Toolkit's, say). A folder on the drive Windows runs from is
refused and not saved; a network folder or a relative path is too. Any other drive is
taken as the RAM disk you say it is, and Windows is not asked what it is (2026-12-19,
of AIM Toolkit's 16 GB RAM disk on R: refused as *a drive*: "i setup the drive, i know
its a ram disk"; "yes remove the check"): AIM's disk is a virtual SCSI disk, which
Windows can list on a bus a real drive uses, so what Windows reported could refuse a
real RAM disk. Choose the folder on your RAM disk, then; one on an SSD would be
written to. A RAM disk that is not there when the model loads -- not made yet after a
reboot -- leaves that start keeping nothing, and never falls back to a drive. Nor does
one that does not answer: the question whether the RAM disk is there, the listing of
its folder and the making of it each wait **10 s** at most. The line under the setting
then says *The RAM disk did not answer, so nothing is kept for now*; that start keeps
nothing, and the next model load asks again. A drive that holds one question is not
asked another until it lets go (2026-12-18: "after i installed extension and rebooted,
forge wont start!" -- the console stopped while the page was being made, where the
Setup asks the RAM disk about itself). Every start, and the first start of the page,
removes the cache files earlier builds kept on a drive -- `.prompt-caches` in each
models folder and `prompt_caches` in the LLM data folder; the page waits 20 s at most
for that and for what an interrupted download or move left behind, and builds itself
while the rest goes on. The line under the setting says where caches are kept and how
much they take, or why nowhere.

**Emptied whenever Forge ends, starts or reloads** (2026-12-18: "Can we ensure that
we empty our memory from RAM disk when [Forge is] restarted or killed? I don't want it
to be held if we have to do a restart for any reason"). A cache on the RAM disk is
memory, and kept after Forge has gone it is memory nothing will read. So this
extension's files in the RAM disk folder -- the saved caches (`.slot`) and a re-roll's
backups (`.reroll`) -- are removed:

- **When Forge ends, however it ends**: closed, Ctrl+C, Forge's own restart, the
  process killed in Task Manager or by a launcher. A process that is killed runs
  nothing of its own, so the first time a model is given the RAM disk folder a small
  Python process is started beside Forge -- no window, nothing of the extension's
  imported, nothing logged -- that waits for Forge's process to end, removes the files
  and ends itself. The console says once *the RAM disk is emptied of the conversation
  caches when Forge ends, however it ends*.
- **At every start**, before anything is loaded: whatever an earlier Forge left --
  one whose watcher was ended with it, say, by a launcher that ends every process it
  started.
- **At Reload UI**, once the language model has stopped.

Only files directly in that folder whose names end in `.slot` or `.reroll` are removed,
whether caches are on or off; nothing else in the folder, and nothing in a folder on
the drive Windows runs from, is ever touched. A RAM disk that does not answer is not
waited on: its files go at the next start. So the first reply of a conversation after
Forge starts again reads it whole, as after a reboot of the computer.

**When the RAM disk is off** (2026-12-18: a very large error when the RAM disk is off
but believed on, to be acknowledged before going on; "Yes, lets build this"). While
**Conversation caches** is *RAM disk*, the extension writes a few kilobytes into the RAM
disk folder, reads them back and removes them -- 5 s at most, after the 10 s question
whether the drive is there -- when Forge has started, when a model is started with the
folder, when a conversation view opens, and whenever a cache save does not finish. When
that fails, LLM Studio's Conversation, Conversation+, the Forge Assistant's panel and the
WanGP studio open a large notice: *Your RAM disk is off. Conversation caches are not
being kept.* It says what that means -- everything still works and nothing goes to your
SSD instead, but a reply after the model reloads, and every re-roll, reads the whole
conversation again -- and why, in plain words: *R: is not there*, *R: stopped
answering*, *it is full*, and *Windows has only 1.1 GB of memory free* when that is
so. **Send is locked** -- and Enter, Retry, Regenerate, Continue, Send again and an
edit's send -- in every conversation view until you press **I understand, continue
without caches**; the server refuses a reply until then too, so a view that had not
heard yet says so on its status line. **Check again** asks the RAM disk again. After
you have chosen, a red **RAM disk off** chip stays in the view's header (in
Conversation+, in its top bar) and opens the notice; your choice lasts until Forge
restarts, or until the RAM disk answers again and then stops again. Nothing is said
while Conversation caches is *Off*.

AIM is only watched, never driven, and nothing asks for an administrator: the notice
says whether AIM's RAM disk program (`RamDyn.exe`) is running and how much memory
Windows has free, and offers **Open AIM's RAM disk settings** where its settings program
(`RamDiskUI.exe`) is found -- beside the running RAM disk program, or in Program
Files' *AIM Toolkit* or *ImDisk* folder. It opens on the computer Forge runs on, and
Windows asks first. The extension never makes, starts or stops a RAM disk
([docs/07 §88](docs/07-llm-studio.md)).

**When Forge does not finish starting.** From the moment this extension loads until
Forge has started, a start that takes more than **2 minutes** writes, on the console,
where every thread of Forge is waiting -- *Timeout (0:02:00)!* and then each thread,
most recent call first -- and again every 2 minutes until it has started. A start in
time writes nothing. Copy those lines into an issue: they say what the start is
waiting for. They name no picture or prompt, but they do show folder names of the
Forge installation, as any traceback does.

With caches on the RAM disk:

- **Saved after every completed reply**, by llama-server itself
  (`--slot-save-path`), into the RAM disk folder, once the reply's cache has
  settled for a second and a half: a save of Qwen4 at 86,000 tokens is 3.5 GB and
  about 5 s, and llama-server serves nothing else while it writes. A request that
  uses the same cache before then -- the question that notes the reply's pictures,
  a cache update -- means that save is not made, and what used the cache saves it
  as it is then; a server about to stop makes a save still waiting first
  (2026-12-18). The reply
  asks llama-server which of its warm caches answered, so the right one is saved
  when several roles share the server. A stopped reply is not saved. A reply
  written with the thread's emotion is not saved either — its cache holds the
  emotion's line, which no later prompt has — and the cache update after it is
  (*A thread's emotion*, above).
- **Read back before the first reply after the server starts again** while Forge
  runs, once per conversation, into a warm cache nobody has used since the server
  started, and that reply is sent to it. It then reads only what is new, as it would
  have before the server stopped.
- **Filed under the conversation and the server that wrote it**: the llama-server
  build, the model file, the projector, the kind of window cache, the cache types
  and the chat template. Another combination's file is never offered. A file
  llama-server refuses is removed, and the next reply's save replaces it.

**A model with a sliding window — Gemma among them — is read back only where the
resume is exact.** When llama.cpp writes a slot it keeps only the positions
inside the window for the sliding-window blocks, and it does that with the full
cache too. Checked against llama-server b10621 with a real save, restart and
restore: with the window cache the restored slot was never resumed; with the
full cache it was resumed exactly when the new prompt continued the saved one
token for token, and anywhere else with part of the window missing for the
tokens read again. (b13007 writes its files as version 4, with the server's
context checkpoints after the cache; both versions are read.) So for such a
model:

- **It is saved only on the full cache** — the default, see *What the window
  costs and what it saves* — and for Gemma 4 only with its thought marker kept
  (above), without which no prompt continues the one before it.
- **It is read back only after a check.** llama-server renders and tokenizes the
  new request, and the file is read back only when that prompt begins with every
  token the file holds. A regenerated reply, an edit, or a picture anywhere in
  the conversation fails the check; the prompt is then read in full, as it would
  have been without saving, and the console says where it parted from the saved
  one.

It costs the RAM disk's room. **RAM disk space for them (GB)** caps the folder (4 GB
by default), counting a re-roll's backups too, and removes the least recently used
first; 0, or **Conversation caches** *Off*, keeps nothing. All three are in Setup's
**Context** section. The console says each step:

```
Model Chain: saved this conversation's prompt cache — 4,861 tokens, 212 MB in 0.3s
Model Chain: restored this conversation's saved prompt cache — 4,861 tokens, 212 MB
             in 0.8s; the reply reads only what is new since it was saved
```

**A save is made only when it fits.** A saved cache is the conversation's whole
key/value cache: tens of megabytes for a short conversation, about 15 GB for
Qwen4 at a million tokens. Before each save it is weighed — llama-server's own
count of the slot's tokens, times what one token of the model's cache weighs at
its cache types, with a hybrid model's recurrent state and the checkpoints
llama.cpp appends to it — and made only when the RAM disk keeps **2 GB free** after
it. The conversation's previous file counts as room (llama-server writes over
it), and so do the caches the budget would remove once the new one is written,
which now go *before* the write rather than after it: the RAM disk never holds one
conversation's million-token cache and the next one's at once. The newest cache
is still kept whatever it weighs, which is what lets a long conversation come
back after a restart. A save that does not fit removes nothing, and says so:

```
Model Chain: this conversation's prompt cache was not saved: it takes about 14.6 GB
             and the drive it is kept on has 9.3 GB free, and a save leaves 2 GB
             there. Its next start reads the conversation in full
```

So make the RAM disk a few gigabytes larger than the space you give the caches. A
million-token Qwen4 conversation's cache, about 15 GB, needs a RAM disk of about 20
GB and that much space given; a shorter conversation is a fraction of a gigabyte.

The model still has to load: the first reply after a restart waits for
llama-server to start, and then skips the re-read.

### Taking turns

Models may share VRAM; jobs do not share the GPU. An LLM turn will not start
while the WebUI has a job running, and a generation waits — once, briefly — for
an LLM turn already in flight. The wait is bounded in both directions, so a
wedged runtime delays a generation rather than preventing one.

The one thing this deliberately does *not* do is hold a lock across a whole
generation. `postprocess` is not called from a `finally`, so a generation that
raised would leave the lock held and LLM Studio dead until the WebUI restarted —
a far worse failure than the brief overlap the lock would have prevented.

A VibeVoice render is waited for the same way: an LLM turn on the card it holds
does not start until the render is over. See
[Whose turn it is on each card](#whose-turn-it-is-on-each-card).

### WanGP on the other card

[Mini Paint NEO](https://github.com/RJSprod/a1111-mini-paint-NEO)'s WanGP tab
runs a video generator in a process of its own, on a card of its own — and the
language model here can be configured onto either card. Every rule above is
about the card Forge generates on: the image model keeps its VRAM, the LLM takes
what is spare. Nothing knew the other card had an owner. From a user's log,
llama-server was placed on WanGP's card in the room a generation had not yet
taken, put twenty-one of sixty-five layers there and the rest in system RAM, and
then ran the processor flat out for seven minutes — on the card WanGP was
rendering with and the cores WanGP was feeding it from.

The rule, stated once:

> **WanGP's VRAM is priority one and is never taken from it.** The language
> model may use what WanGP is not using, is stopped when WanGP grows into the
> room kept for it, and is never a reason WanGP runs short. A card WanGP is not
> running on is the language model's to claim in full, and a language model on
> any other card costs WanGP nothing.

**How it knows.** Mini Paint owns the WanGP child and answers for it in this
same process — `minipaint_neo.wangp.presence.report()`, one plain dict with the
card's UUID, whether the child is up, and (when its bridge has said) whether it
is generating. It is looked up by name, only once the host has loaded that
extension, and read at most once a second. Without Mini Paint, or with the
setting off, none of this exists and every placement behaves exactly as it did
before. A WanGP you started by hand, outside Mini Paint, is not seen: its VRAM
still counts — it is not free, so the ladder places around it as always — but
nothing here knows it has priority.

Three mechanisms carry the rule, and each is small:

| Mechanism | What it does |
| --- | --- |
| **A ceiling on WanGP's card** | While WanGP is running there, a placement on that card may spend at most *the card, less WanGP's footprint, less a reserve*. The footprint is the larger of what WanGP holds now and the most it has been seen holding this session — a video model is loaded and unloaded around every generation, so the idle reading is the one number never to size against. The same ladder then shrinks the context, moves the experts and drops blocks against the smaller figure, and lands in system RAM when nothing is spare. |
| **A watch that stops the server when it is squeezed** | Nothing in WanGP asks this extension for memory; it allocates, and either gets it or fails. So while a llama-server of ours holds VRAM on WanGP's card, a thread reads that card every two seconds and stops the server the moment it holds more than the ceiling allows — WanGP has grown into the reserve, or WanGP's known peak leaves no room for it — or the moment WanGP goes from idle to generating on a card whose needs have never been measured. Stopping is the only surrender a process has, and the weights stay warm in the page cache; the next request places again against what WanGP now leaves. |
| **Fewer processor threads while WanGP is up** | A placement with weights in system RAM runs its arithmetic on the processor, and llama.cpp takes every core for it by default. WanGP needs the processor too — to encode a prompt, move tensors, decode a frame — so while WanGP is running, any start that leaves part of the model on the processor is held to half the physical cores (`--threads` and `--threads-batch`, in the spelling the build advertises). A full offload is not touched, whichever card it is on. |

**Full and Shared** (2026-12-17, with Mini Paint NEO's bridge 1.25.0). The user: "as soon as
wan2gp needs vram that's not available, LLM should jump into shared mode, so wan2gp only
generates with vram"; "It should abandon the current response ... a real retry at that point";
and "for return to full, i want it immediate when there is no queue pending in wan2gp". The
language model has two sizes on WanGP's card:

- **Full**, while WanGP has nothing to do: the card, less what WanGP holds now, less the reserve.
- **Shared**, while WanGP has work -- a run, anything in its queue, a job of the Clipboard's
  being prepared for it, or one of Conversation+'s videos waiting: the card, less the most
  WanGP has needed for the model it runs, less the reserve. That peak is kept a model at a
  time, across Forge's starts (`wangp-peaks.json` in the LLM data folder), so WanGP's growth
  from step to step within a video is never a reason to move. A model WanGP has never been
  watched running gets the whole card for its first run, and its peak is kept.

Mini Paint's bridge announces every WanGP run from in front of WanGP's GPU lock, before it loads
anything, and waits a few seconds at most for Forge to say the card is clear
(`minipaint_neo.wangp.starts`). The language model's server is stopped at once if it holds more
than Shared leaves -- a reply being written included -- and that reply is written again once,
from its start, with the same request and the same seed, in Shared: *WanGP needed the card:
writing the reply again in shared mode…*. It often comes out the same; it can differ, because
part of the model then runs from system RAM. The moment WanGP has nothing pending, a server
placed in Shared is stopped (after a reply being written ends) and started again for the whole
card, reading the conversation back in: *Taking the whole card back from WanGP: reading the
conversation into it…*. Without bridge 1.25.0 everything is as described below
([docs/07 §80](docs/07-llm-studio.md)).

**What is remembered.** WanGP's peak on its card, for the session, and the least
it has held there, which is what a long required context waits for (below). The first
generation after Forge starts is the one whose needs are unknown, so if the LLM
is on that card when WanGP goes from idle to generating, the whole card is given
back rather than a guess being bet on; once a generation has been watched
through, or has squeezed the server once, the peak is trusted and a server that
fits under it stays put for every generation after. A server placed while a
generation was already running was sized against that generation and is not
sent away for it.

**The model's own overfill, while WanGP rests** (2026-12-12: "If the model does not
change, and the LLM is running on my 5090, there should have been no reloading."). A start
is placed by what it measured, and llama.cpp can take a little more after it: a message's
first picture allocates the vision encoder's buffers. On the 5090, with WanGP idle at
1.0 GB and the model placed at the ceiling, that left WanGP 1.9 of its 2.0 GB, and the
watch stopped the server in the middle of the reply. While WanGP is not generating, what
the card holds above WanGP at rest -- up to half a gigabyte -- is now counted as the
model's: never filed as WanGP's peak, so the ceiling stays where it was, and an overfill of
the model's own stops nothing while it leaves WanGP half its reserve. One that takes more
waits for the reply being written on that card, and is looked at again when it ends. The
console says each once: *… WanGP is at rest, so the server stays where it is*, or *… a reply
is being written, so the server is looked at again when the reply ends*. WanGP growing into
the reserve, and an overfill while WanGP generates, stop the server at once, as before.

**A server in system RAM is not WanGP.** A server moved to system RAM (Setup's *Keep it
running in system RAM*), or placed there by Mixed Conservative, still holds its CUDA
context and llama.cpp's buffers on the card it names -- 2.4 GB on the 5090. The watch read
that as WanGP's (a WanGP holding 1.0 GB read as 3.2 GB for the rest of the session), and
the start that moved the model back onto the card was placed against it and put seven
layers' experts in system RAM. It is the model's own now: not WanGP's, and room that the
server's stop gives back when it moves onto the card again
([docs/07 §78](docs/07-llm-studio.md)).

**A long required context takes turns with WanGP instead.** Qwen4 at its million
tokens on the 5090 cannot share the card with a WanGP generation — its cache alone
is 15 GB — and a required context is never shrunk or sent to system RAM to fit
(*Context, and what it costs*). So a model whose required context is 131,072
tokens or more takes turns with WanGP on WanGP's card, as you chose:

- **Sized to what WanGP holds now**, less the reserve, rather than to its peak —
  the peak would keep the model off the card for the rest of the session once
  WanGP had generated once. While WanGP is known to be generating, the peak is
  the measure again.
- **Stopped when WanGP needs the card.** The watch stops the server the moment
  WanGP grows into the reserve, or starts generating while the model holds more
  than WanGP's peak leaves. A reserve filled by the model itself, with WanGP no
  bigger than at rest, is not WanGP growing, and the console says so: *the
  language model holds more of GPU 0 than it was placed to …*, and the next start
  is placed by what this one really took.
- **A message waits** while WanGP holds room it gives back at rest — the least it
  has held this session — and the model starts again once that room has stayed
  free for ten seconds (WanGP's next queued task may be about to load), picking
  the conversation up from its saved cache. LLM Studio and the Forge Assistant's
  panel say *Waiting for WanGP to give back the NVIDIA GeForce RTX 5090…*
  meanwhile, where they used to say *Starting llama-server…*, and the message
  holds nothing another request needs while it waits; a cancelled request ends
  the wait, and a wait of 45 minutes is refused instead.
- **A card too small even with WanGP at rest** is refused at once, with the
  numbers.

In LLM Studio's **Setup → Sharing the cards → With WanGP**:

| Choice | Default | What it decides |
| --- | --- | --- |
| **WanGP on its card** | On WanGP's terms | Off makes WanGP invisible to placement, as before this existed. |
| **Kept free for WanGP (GB)** | 4 | Room above WanGP's peak for its next allocation. It is the time between WanGP starting to grow and llama-server being gone; raise it if WanGP has ever run out of memory with llama-server beside it. |
| **Processor threads while WanGP runs** | 0 (half the physical cores) | How many cores a placement that touches the processor may take while WanGP is up. |

**What the console says**, once per change rather than once per rung of the
ladder:

```
Model Chain: WanGP is running on GPU 1 — it holds 12.0 GB there (peak 26.0 GB this
             session) and 4.0 GB stays free for it, so the LLM may hold up to 2.0 GB
             of the card's 32.0 GB
Model Chain: WanGP is running, so this placement — which runs part of the model on
             the processor — is held to 8 threads to leave WanGP the rest of the cores
Model Chain: stopped llama-server on GPU 1 for WanGP — WanGP has grown into the 4.0 GB
             kept for it on GPU 1 (2.3 GB free); the weights stay warm in the system
             page cache, and the next request places again against what WanGP now leaves
```

LLM Studio's residency table (Setup → **Loaded now → Details**) carries the same picture as one line — *WanGP:
running on GPU 1 and idle — holds 12.0 GB (peak 26.0 GB this session); 4.0 GB
stays free for it, so the LLM may hold up to 2.0 GB there* — and the VRAM that
neither family accounts for, which on that card is WanGP's, is named as WanGP's
rather than as a stray to go hunting for with `nvidia-smi`.

**What it does not do.** It never asks WanGP to give anything up, and it never
refuses a request it can place: a language model that cannot fit beside WanGP
goes to system RAM, capped in threads, and says so — the fallback contract
everywhere else in this extension. A required context is the exception, above:
it waits for WanGP or is refused in a sentence, because the context is what it
was asked to keep. The watch is a reading every two seconds, so a WanGP that
allocates its whole model faster than that on a card the LLM was still holding
can still run out before the server is gone; the reserve and the "unmeasured
generation gives the whole card back" rule are what make that a first-time
event rather than a repeating one. And LLM priority — the setting that lets the
language model release *image* residency on its card — does not reach WanGP's:
that is not image residency, and it is not anybody's to release.

The one thing that does ask WanGP for its card is a VibeVoice turn, and it asks
Mini Paint rather than taking: between WanGP's jobs, with the running one
finished first and WanGP held until the render is done. See
[Whose turn it is on each card](#whose-turn-it-is-on-each-card).

### Intel Arc through SYCL

An Intel GPU — the Arc built into a Meteor Lake processor, or a discrete Arc
card — is a target for the language model, through llama.cpp's SYCL / oneAPI
Level Zero backend. It appears in Setup's device menu whenever Windows reports
Intel graphics (or a SYCL build is already installed), for the installation and
for each of the three roles, from the one device list every "Configure for"
scope reads:

```
Intel(R) Arc(TM) Graphics — SYCL / shared system memory — up to 54.4 GB shared
```

A role that follows the installation inherits the Intel choice exactly as it
inherits a CUDA or CPU one; a split role may choose Intel while another stays
on an NVIDIA card or the processor. Nothing is moved to Intel by itself, and
Intel is never the default: a machine with Intel graphics and no NVIDIA card
still defaults to the processor until you choose the Arc.

**One mode, not four.** The Intel target offers the whole model on the device
and nothing else. Mixed Aggressive, Minimum and Conservative describe moving
weights between a card's VRAM and system RAM, and an integrated Arc has no
separate VRAM to move them between — a mode by those names would promise a
memory separation the hardware does not have.

**The memory is the system's.** Three numbers are kept apart and never
collapsed into one:

| Number | What it is | Where you see it |
| --- | --- | --- |
| Shared GPU limit | The ceiling Windows may let graphics use — 54.4 GB on the machine this was built against. A limit, not free memory, and not memory set aside. | A refusal on the Intel GPU, which names it |
| Available host RAM | What the machine has free right now | Setup's **Loaded now** |
| Safe for LLM now | Available RAM above this extension's host reserve, capped by what remains under the shared limit once its own Intel servers are counted | The number placement is admitted against; a refusal names it |

The Windows *Adapter RAM* field — 2 GB on that machine — is recorded for the
label and used for nothing; a model far larger than it loads whenever the
numbers above permit. When they do not, the warm prompt caches give ground
first, straight to one, then the context, down to its floor, and below that
the request is refused in a sentence with both numbers in it rather than
started on a machine that would page the model against itself:

```
The requested model and context need 18.4 GB of shared system memory; 4.0 GB is
currently safe after the 2.0 GB host-RAM reserve, within the 54.4 GB shared GPU limit.
```

**The model is in system RAM once.** llama.cpp loads a GGUF by mapping the
file and copying each tensor into the device's buffers, and on Windows it cannot
give back the parts of a mapping it has finished with — so a mapped load left
the whole file in the process beside the Arc's copy, and both copies were system
RAM. From a user's log, a 12.5 GB Gemma 4 with six warm caches and its vision
projector took **34.4 GB** of free RAM at every start: about 19.4 GiB of device
buffers (weights 12.5, cache 5.5, projector and compute 1.4) and the 12.5 GiB
file again. No token ever read the mapping. An Intel server is therefore started
with `--no-mmap`: the file is read once into the buffers it ends up in, and the
second copy is gone. The start takes about as long — every byte was read either
way — and the file's pages stay in the OS cache for the next one.

An Intel server is charged as **host RAM** — its whole device footprint, the
weights, the cache, the compute buffers and the projector when one is loaded,
which is what the `system RAM` lines' *in our language models* figure and
stopping the server both mean — never as VRAM on any card. So it never asks for
an NVIDIA checkpoint to leave the 3090 to make itself fit — not even under LLM
priority — and an image generation short of system RAM may stop an idle Intel
server exactly as it may stop an idle processor one. Nor is it charged the room
Creative Mode keeps on the image card for the generation after its roll: from a
user's log, a writer on the Arc was refused because 20.4 GB of the 3090's room
had been added to its 11.1 GB of system memory. The charge is its own: another
server mapping the same GGUF saves an Intel start nothing, because the Intel
server does not map it — and two Intel servers of one model are two copies of
it, because each copies the weights into device buffers of its own. One server
serves every mode that shares its settings, each mode's prompt warm in a cache
of its own. The status line says "Shared system memory: about
17.2 GB (estimated)" rather than a VRAM figure, because nothing outside the
process can measure what it took from the shared pool.

**What a start took is what the next is priced at.** llama.cpp writes in its
own log every buffer it allocates — the weights on the Intel GPU and the copy
of the embeddings it keeps on the host, the cache, the compute and output
buffers — and after an Intel start those figures are recorded for that model
and placement, as a card's start records the VRAM it took. The next start is
admitted at them rather than at the estimate's coarse allowance for scratch,
and so is the charge the *in our language models* figure and stopping the
server mean. The vision projector stays charged apart, at its file size and a
quarter. The ready line then says *16.1 GB of shared system memory, as
llama.cpp reported its buffers*, and the status line *Shared system memory:
16.1 GB, as llama.cpp reported it*; before a start has reported, both still say
estimated. From a user's log, the session that crashed: Gemma 4 26B-A4B with
six warm caches was admitted at 17.1 GB — 15.4 GB of weights and cache, a
0.3 GB compute allowance and 1.4 GB for the projector — against 17.3 GB safe.
llama.cpp's own buffers came to 16.1 GB before the projector's 1.3 GB, and
system RAM read 1.7 GB after the load, under the 2.0 GB floor. Priced at what
it took, the same start gives its caches back to one (*warm prompt caches
reduced from 6 to 1 to fit the shared system memory that is safe to use*) and
leaves about 4.6 GB more of the machine free, context unchanged. The first
start of a model on the Intel GPU is still admitted at the estimate, because
nothing has reported yet.

**A different processor.** An Intel LLM and an NVIDIA image generation share
no processor, so they run at the same time; two Intel requests still take turns.
A backbone switch on the Intel GPU is the same: the stop, the start and the
smoke test it holds the LLM for are Intel work, and a generation on the NVIDIA
card does not wait for them — not even for the minutes a first Intel start
spends compiling kernels.
The console says so once: *image generation is on GPU 1 and the LLM is on the
Intel GPU (SYCL0) — they use different processors and run at the same time.*

**The runtime.** Download fetches the official `llama-b13608-bin-win-sycl-x64.zip`
— the same llama.cpp release every other family is pinned to, verified against
the SHA-256 recorded in `mc_llm_runtime_components.py` — into
`runtime-llama-runtime-sycl/` beside whatever CUDA or CPU family is already
installed. Nothing is overwritten and there is no cudart companion: the archive
carries its oneAPI runtime libraries inside it. The Intel graphics driver, which
provides Level Zero, is the one thing it needs from the machine. Before an
Intel choice is recorded the chosen build is run with `--list-devices` and has
to enumerate the device: a build that lists none is refused with *the SYCL
llama-server could not see Intel Arc*, a CUDA-only installation with *Intel Arc
is available — install the SYCL llama.cpp runtime*, and a recorded device that
has since disappeared with *the recorded SYCL device is no longer enumerated*.
None of those is ever reworded as a CUDA problem.

**The first start is slow, and it is a compiler.** The official Windows SYCL
release ships no precompiled kernels, so llama.cpp builds them for your device
the first time a build runs on it — listed under its own Known Issues as *"the
startup is slow (JIT) in first time, but subsequent performance is
unaffected"*. Measured here: **6 min 14 s** from the command line to a server
that would answer, of which **5 min 47 s** was inside llama.cpp's warm-up run —
one forward pass over an empty batch, which the same server then repeated in
106 ms. Nothing in this extension can shorten it, so it says so before the wait
instead, in the console and on the progress caption, and prints how long the
start took when it runs long. Compare that figure with your next start: quick
means the graphics driver kept the compiled kernels, and as slow again means it
is not keeping them and every start will pay it.

`SYCL_CACHE_PERSISTENT=1` would skip the compile on later starts and this
extension deliberately does not set it. llama.cpp's SYCL documentation asks
projects not to: the cache is keyed loosely enough that a changed binary mixes
new and old code and crashes, and its Q&A names this as exactly the advice an
AI is apt to give. The driver's own shader cache is the supported route.

**What to expect from the speed.** On the same machine and the same 26B-A4B
backbone at Q4_K_M:

| Placement | Prompt | Generation |
| --- | --- | --- |
| Processor | 45 tok/s | 8.9 – 9.4 tok/s |
| Intel Arc via SYCL | 64 tok/s | 9.4 tok/s |

Prompt processing is **43% faster**; generation is **the same**. That is the
shape to expect from an integrated GPU rather than a disappointment in this
implementation. Generating a token reads the active weights from memory once —
about 2.7 GB for this model — and the Arc and the processor cores sit behind
*the same* memory controller, so moving that work across cannot raise a ceiling
they share; both measure about 25 GB/s of effective traffic. Prompt processing
multiplies hundreds of tokens at once, which is arithmetic rather than traffic,
and that is where the GPU's extra lanes count.

So the Intel target is not the fast option, it is the option that **leaves your
NVIDIA card alone**. For speed, put the language model on the card: a 3090 has
roughly ten times the memory bandwidth of a laptop's system memory.

**Where the shared memory goes.** Two choices dominate it, and both are yours.
Warm caches multiply the whole cache, and `--swa-full` — which this
extension passes on every device by default, so llama.cpp can resume a cached
prompt exactly rather than at a checkpoint — holds the sliding-window layers at
the full context instead of `n_swa + n_ubatch` cells. On the 26B-A4B backbone at
8,192 tokens:

| Warm caches | `--swa-full` | Key/value cache |
| --- | --- | --- |
| Six | on (the default) | 10.3 GB |
| Six | off (the window, when chosen) | 2.7 GB |
| One | on | 1.7 GB |
| One | off | 0.45 GB |

If shared memory is tight, **Warm caches** in Setup → Context is the larger
lever of the two.

**What the window costs and what it saves.** The choice is **Setup → Advanced
→ Gemma 4 → Sliding-window cache**: *Full cache* (the default, on every device)
or *Window*. The memory is
the table above. The time is what made the full cache the default on the Intel
GPU too, where the window was the default for a while. With the window,
llama.cpp takes context checkpoints as it reads a prompt — at the last user
message, and four and 516 tokens before the end — and it reads the prompt in
separate batches to take them: on one user's Arc a turn that continued a thread
was read in 3.6 batches on average, where the full cache reads it in one. A
batch of a mixture-of-experts model costs about a second and a half on SYCL
before its first token is read (`ggml_sycl_mul_mat_id` waits on the host once
per layer), so at those figures the window cost about four seconds of every
turn. The full cache is also the only one a saved prompt cache can be resumed
on exactly (see *A conversation's cache across a restart*).

What the window gives up besides is an edit far back in the thread, a reply
regenerated from long ago, or a branch taken from early on: the full cache
resumes at the edit, the window at the nearest checkpoint before it. llama.cpp's
own spacing puts that checkpoint at the start of the thread, so with the window
this extension passes `--checkpoint-min-step 2048`, which keeps one every two
thousand tokens — at about 160 MB of system RAM each with a q8_0 cache, twice
that at f16 — and an edit then re-reads at most that far back plus the edit
itself. Generation speed at a long context may improve with the window, because
the window layers then attend over at most 1,536 cells rather than the whole
context; that is the arithmetic, not a measurement, and the console line *Last
reply: llama.cpp measured N tokens/s* is where to check it.

**The launch.** The server is started with `--device SYCL0` and every layer on
the device. `CUDA_VISIBLE_DEVICES` is emptied for that start — the number the
launcher would otherwise write there is a SYCL ordinal being read as an NVIDIA
slot, and it must never become the selection — and `ONEAPI_DEVICE_SELECTOR`
is left as your shell had it. A build that cannot see the device at start time
is a refusal, never a quiet start on the processor with Intel still showing as
the target. Flash attention is asked for as `auto` so llama.cpp decides per
model; the same capability probing that gates every other optional flag gates
these.

Not in this version: Vulkan or OpenVINO as alternative Intel backends, Intel
equivalents of the mixed modes, or running the image side on Intel.

### If it goes wrong

Nothing in the LLM half can take the image half with it. The tab is built inside
a guard and renders an explanation rather than raising; a runtime that will not
start is a sentence in the status line; a reclaim that fails costs an eviction,
not a generation. If you never open LLM Studio, none of it runs — and the
Settings toggle removes the tab entirely.

### Other extensions can ask for MiniMax H3 and LTX 2.3 / 2.5 prompts

Another extension in the same WebUI can have H3 prompts written for it, without
a person opening this tab. It imports `mc_llm_api`, hands over a prompt and up
to three pictures, and gets back an id it can track, subscribe to and cancel.
It can ask for **LTX 2.3** and **LTX 2.5** prompts the same way — Mini Paint
NEO's Clipboard tab does, for WanGP's LTX 2.3 and 2.5 Distilled models — with a
first frame the language model is shown directly (it needs a model with vision),
under instructions written from Lightricks' own LTX prompt enhancer without its
biases: no style, camera move, mood or look of the writer's own, structured
notes turned into LTX's single chronological paragraph with nothing dropped, and
the soundtrack woven in. LTX 2.5 is written for under exactly the LTX 2.3
instructions — one system prompt for both — and only its name differs: its
progress line, the console and its saved entry say LTX 2.5. The answer is always
one line, because WanGP reads an LTX prompt one line per prompt.
The full contract is in [`docs/21-external-llm-api.md`](docs/21-external-llm-api.md);
what matters from this side of the screen is the following.

**Nothing gets interrupted.** External requests form a queue. One runs at a
time, a request that arrives during another waits behind it, and nothing can
jump the line. On the GPU they are the same as any other LLM turn: they take the
workload lock, so one that arrives while you are mid-way through a MiniMax,
Krea or Conversation run waits for yours to finish, and they wait for an image
generation on the same card exactly as a Krea roll does.

**MiniMax H3 goes inert while its requests run.** Open the workspace during an
external MiniMax request and the Enhance button is disabled behind a banner
saying which extension is asking, how long its request has been going, its id,
and how many more are behind it. Two buttons sit under it: **Stop the running
request**, and **Cancel all queued**. So the card is never held by something
you cannot see and cannot stop. An external LTX request does not hold the
MiniMax panel; a run you start anywhere while one is writing waits for it, and
says what it is waiting for.

**They appear in your history.** A finished external MiniMax prompt is filed in
MiniMax's own Saved prompts like one you asked for. A finished LTX prompt is
filed in **Prompt Studio → Saved generations**, marked **[No settings]**: it was
written from a typed prompt and a picture rather than from Prompt Studio's
controls, so loading it brings back your words and the written prompt, leaves
every control exactly as it is, and says whether it was written for LTX 2.3 or
2.5. A calling extension can opt out of either — which
a caller writing hundreds of them should. Nothing else is written down: the
records live in memory for fifteen minutes and are gone at a restart, and no
picture is ever kept.

**The writers' instructions are kept here.** The system prompts the MiniMax H3
and LTX writers write under — six sets: FL2VA and Ref2VA, and the one LTX set
for 2.3 and 2.5, each with a picture and without — are edited in one editor and
kept in this extension (`writer-instructions.json` in the LLM data folder).
Every request that brings no instructions of its own runs under what is saved
there: the MiniMax workspace's own, Mini Paint NEO's Clipboard tab and Send to
WanGP popup, any other caller. The editor opens from the workspace's **System
prompt**, and from Mini Paint's two doors on the set their press would use; it
is the pop-over every large editor shares, with **Writer** and **Instructions
used** to move between the sets, **Save override**, **Restore default** and
**Reload**, and an unsaved change asked about before it is thrown away. Saving
the shipped text unchanged keeps no override. A caller's own `system_prompt`
still wins for its one request, and `@` / `@@` in a prompt still add to or
replace whichever applies. Until 2026-11-24 Mini Paint kept its own edits and
sent them with its presses alone; it hands what it kept to this extension once,
and an edit made here first is never overwritten by it.

Only these two writers are exposed. Prompt Studio's own control-driven
generation, Conversation and Krea 2 have no external surface. The API adds no web server, no port and no password — it is an
import, usable only by code already running inside this WebUI. Turning LLM
Studio off in Settings turns this off with it: a request made while the tab does
not exist is refused, not queued. A request carrying a picture is refused the
same way, before anything is queued, when the model running has no vision
projector — the answer you would have got from the panel.

## Voice Chat

Hold a button, talk, and read what you said in the message box. Turn on *Speak
replies automatically* and hear the answer back. Both halves run on this PC, on
the CPU, from models you downloaded once — after that there is nothing for them
to reach the Internet for, and nothing about what you said leaves your machines.

It is deliberately two small I/O adapters bolted to the Conversation workspace
rather than a second AI subsystem. There is no wake word, no open microphone, no
voice activity detection and no GPU. Dictation fills the composer that was
already there, and Send is the Send that was already there — so attachments,
threads, characters, sampling settings, Stop and every per-message action behave
exactly as they did.

**Replies are spoken while they are still being written.** The server decides
where a reply can safely be cut into sentences, Kokoro starts on the first one
before the model has finished the second, and raw audio streams to the browser
as it is produced — so the first words arrive seconds into a long answer rather
than after all of it. Stop is one button for both halves: it ends the generation
*and* the speech, and it stays on screen while the speaker is still talking.

Audio leaves the speech worker at one of two granularities, and the Voice
runtime line in the log says which one you have. *Segment streaming* waits for a
whole committed segment to be synthesised and hands it over at the end.
*Callback streaming* hands back each sentence batch as sherpa finishes it, which
needs NumPy in the speech runtime — and since this release the runtime has it,
pinned in the same closure as the engine itself.

What that is worth is worth stating precisely, because it is easy to oversell.
The worker asks sherpa for one sentence per batch, so callback mode delivers one
block per sentence: measured on the pinned runtime, a four-sentence request hands
its first audio over at 64 ms of a 286 ms synthesis, and a *one*-sentence request
gets its single block when the synthesis is already finished. So callback mode
buys overlap across sentences and nothing at all inside one — which is why the
segment targets, the early worker start and the browser's own buffer are separate
work rather than things NumPy was going to fix.

**The synthesis lane has four CPU threads**, fixed. It is the stage the pause
between the first and second sentence is actually made of, and it gets the
threads for that reason: measured across a real session, four threads synthesise
a second of speech in 0.59 seconds where two took 0.74 to 0.88. Nothing rotates
the number, runs an A/B or picks it from a measurement: a feature that
reconfigures itself is a feature whose logs describe a different program every
time you read them. Six was considered and declined — the same measurements
model it at 9–19% over four with a hard ceiling not far past that, which is not
worth 50% more CPU on every reply when synthesis already runs 1.7× faster than
speech is spoken. Speech-to-text is untouched, because a transcription is one
burst after you have stopped talking.

**And every ordinary run says which stage was slow.** `model_chain.log` gets one
line per synthesis unit — how long the text took to arrive, how long the
synthesis took, when the first callback came back, how much speech came out — a
configuration line naming the thread count, the streaming mode and the worker's
effective priority, and a report from the browser saying whether the speaker
actually ran dry and for how long. All of it is durations and counts. None of it
is anything you or the model said.

**There are twenty-eight voices**, all the English ones the installed Kokoro
bundle ships, chosen in Settings and auditioned there. On Linux, an optional
offline cloning tool can add your own.

**And there are two more engines, if you want one.** Sopro V2 Turbo makes a
voice from five to twenty seconds of you talking — no training job, no separate
cloning tool, and about a minute on a Windows CPU from pressing record to
hearing yourself read a reply. **PocketTTS** is the third: a streaming CPU model
that ships with reviewed official voices and clones from a shorter recording,
with the cloning half behind an upstream access gate you accept yourself. Both
install themselves, run in PyTorch runtimes of their own that never touch
Kokoro's, each other's or Forge's, and are CPU-only like everything else here.

One engine speaks at a time. Choosing one changes which voice settings appear
everywhere — this page, the Voice menu, every character — and the other engines'
controls are *gone from the page* rather than hidden on it. Their voices,
defaults and per-character settings are kept exactly as they were and come back
when you choose one again. Dictation is not part of the choice: Whisper has its own model
and its own process, and switching engines does not reload it or touch your
microphone settings.

### Setting it up

**Settings → Voice Chat is a page at a time** (since 2026-11-06). A row of
pages at its top shows one purpose: **Engine** — which engine speaks, its install
and its own settings, and *Speak replies automatically*; **Voices** — the voice
list, Test, the delivery sliders, cloning and the stored voice settings;
**Dictation** — the speech-to-text qualities and *Automatically send
dictation*; **Pipeline** — the Voice Pipeline and its stages; **Setup** — the
access token, the voice runtime, every installer (the recording cleanup's too)
and the folders. **All** is the whole section in one column, as it was. The page
you chose is remembered in this browser, and while Forge's settings search has
text every page is shown, so a match is never hidden on a page you are not on.

**Settings → Voice Chat** has two downloads:

| | |
| --- | --- |
| **Speech to text** | Whisper Small, multilingual, INT8, about 375 MB |
| **Text to speech** | Kokoro-82M v1.0, twenty-eight English voices |

Pressing either one also provisions the shared CPU speech runtime, so there is
no third "download the engine" button to find. Everything is staged under
`.downloads`, checked against a SHA-256 committed in this repository, and moved
into place in one rename — a failed or interrupted download leaves whatever you
had before running exactly as it was.

Pressing either button also installs the shared CPU engine, so there is normally
no third thing to think about. It has a row of its own anyway, because installing
both models from files you already have downloads nothing — and then the engine
is still missing with no model button left to press.

Both models have to be installed before the microphone will record, even though
dictation technically only needs the first. That is on purpose: a microphone
that transcribes and then cannot answer aloud is a half-installed feature that
looks finished.

Everything lives in `<WebUI data directory>/model_chain_voice/` — a root of its
own, not a corner of the LLM one, because speech models have a different
lifecycle from language models and should keep working across changes to either.
Point *Voice data directory* somewhere else if that drive is full.

No account is needed for any of it. The sherpa-onnx wheels come from PyPI and
the two model bundles from their publishers as public files — no Hugging Face
token, no GitHub login, nothing to sign up for.

### Who vouches for the bytes

Every artifact is checked before it is installed, and the row says who did the
vouching, because there are two answers and they are not equally strong.

**The runtime wheels are pinned in this repository** — twenty-four of them, the
engine, its compiled core and NumPy for each of eight platform and Python
combinations, with real sizes and SHA-256s committed in
`voice/managed-voice-models.json` and reviewed like any other source file. A byte
that does not match is discarded. They are
installed by *unpacking* rather than by a package manager: a wheel that needs no
build step is a zip, and installing one is unzipping it into the runtime. That
is not only simpler, it is the fix for a real failure — pip can exit zero having
installed somewhere else entirely, because `PIP_TARGET`, `PIP_USER`, `PIP_PREFIX`
and a stray `pip.ini` all redirect it and it is perfectly happy about that. There
is no package manager left in that path, so there is nothing to redirect, and
"the installer resolves nothing" stops being carefully arranged and becomes
trivially true. The isolated environment is built without pip for the same
reason: `ensurepip` is one of the likelier things to be broken on the embedded
Pythons a WebUI is launched from, and it was being installed only to be used
once.

**NumPy is installed into that runtime and nowhere else.** It is there because
sherpa hands a batch of samples back through a pybind11 `py::array_t<float>`,
which needs NumPy in the interpreter running the callback — and that interpreter
is the isolated one. Voice Chat never adds, upgrades, downgrades or removes a
package in the Forge environment, which has its own NumPy with its own
constraints and its own things depending on it.

The manifest also carries a fingerprint of exactly which wheels a platform
installs, derived from their names and hashes. That is what noticed this change:
sherpa's version and the platform id were both unchanged when NumPy joined, so
an existing installation would have reported itself current while missing the
one wheel this release adds. Settings says the runtime needs installing again,
one press reprovisions it, and nothing else on the machine is touched.

**The model bundles are resolved from the publisher at install time.** Pinning
those means fetching several hundred megabytes and hashing them, which is a
maintainer's job on a machine that can reach huggingface.co — and this build was
cut on one that could not. So the installer asks first: a HEAD to the hub
returns the LFS object's own digest, and that digest is enforced exactly as a
committed one is. It is the publisher's attestation read over TLS rather than a
constant somebody reviewed, which is weaker, and that is why it is labelled
rather than blurred: the install record names the source for every file.

What arrived is then written into `voice/managed-voice-models.local.json` — an
untracked overlay that survives a `git pull` and can only *fill in* a hash,
never change one this repository committed. So the second install of a bundle is
checked against a constant, and a file that changes under you afterwards is a
refusal rather than a substitution.

An earlier version refused to download anything it could not pin. That was the
wrong trade: whether this repository's release machine could reach a publisher
is a fact about that machine, and it has no business standing between a user
with an Internet connection and a Download button.

**Pin it up front if you prefer.** `python tools/pin_voice_models.py` on a
machine that can reach the publishers does the same resolution ahead of time and
writes the same overlay, so the first install is checked against a recorded
constant too.

**Or install from files you fetch yourself.** All three rows — the engine and
both models — have an *Or install from files you download yourself* section
listing the exact addresses, a box for the folder you put them in, and a button.
It is there for a machine that cannot reach the publishers at all, and for the
day an automatic install fails for a reason nobody has got to the bottom of yet.
The original filenames are fine; nothing needs renaming, and an archive works
either packed or already extracted. The engine's wheels are pinned here, so a
hand-supplied wheel is checked against a committed hash — better verified than
the models, not worse.

What is different about that path is stated on screen rather than glossed over.
There is no committed hash for a file this repository has never seen, so the
checks are the ones that can honestly be made: every required file present,
none of them empty, each ONNX file really an ONNX file (which catches the two
mistakes people actually make — a saved error page, and the LFS pointer a plain
`git clone` leaves behind), and the token list really text. A hash is computed
and recorded at install time, so later tampering still shows, and the status
line reads *installed from files you supplied* rather than claiming a
verification that did not happen.

### Choosing a voice

**Settings → Voice Chat → Voices** lists every English voice the installed
Kokoro bundle has, grouped American and British, with an editable *Test text* at
the top. Every row has **Test**, which speaks that phrase in that voice through
the ordinary speech engine, and **Set as Default**, which is the only thing that
changes what replies are read in — selecting a row and auditioning it does not.

The default is stored as a stable id (`official:af_heart`), never as a speaker
number. Numbers move when a voice bank is rebuilt; the id does not, which is
also the fix for a real bug: the V1 manifest said `af_heart` beside speaker `0`,
and in the upstream sherpa map speaker 0 is `af_alloy`. Every reply this feature
had ever spoken had been spoken by Alloy. Upgrading corrects it.

A reply snapshots its voice when it starts, so changing the default mid-answer
applies to the next one rather than switching voices mid-sentence.

On PocketTTS the list, and the character screen's picker, group the official
voices the same way and put every official voice that is neither American nor
British under **Official** — PocketTTS's own voices say only "English", and a
list of the two accents alone showed none of them, only your cloned ones.

A character's Save writes only the selected engine's voice and delivery and
carries every other engine's forward as it was. The list of fields that did
that belongs to the character format itself (`characters.VOICE_FIELDS`, held to
the character's fields by a test); the copy the character screen used to keep
had never gained PocketTTS's, so every Save — on any engine — dropped a
character's PocketTTS voice and delivery.

### Sopro V2: making a voice from a recording

**Settings → Voice Chat → Text-to-speech engine** has three cards. Choosing
**Sopro V2** replaces every other engine's control on the page with Sopro's,
cancels any speech, and unloads whichever engine was resident — so the ones you
are not using cost nothing but disk.

You can choose it before installing it. That is the state in which its own page
explains itself and offers **Install Sopro**: about 141 MB of pinned wheels
(Sopro 2.0.5, PyTorch 2.11.0 CPU, torchaudio, NumPy, safetensors, SentencePiece,
soundfile) unpacked into an interpreter of its own, then the model artifacts.
Both halves have an *install from a folder you downloaded yourself* path beside
them, for a machine that cannot reach PyPI or a proxy that will not pass a
hundred-megabyte binary — and what you supply is checked against the same hashes
the download is.

Nothing is promoted until it has proved itself. The staged runtime has to import,
report the CPU, and pass a fixed-seed attention check at the exact thread policy
it will run at — because a PyTorch build whose CPU attention is not repeatable
does not produce slightly worse speech, it produces speech that differs between
two identical requests, and that is a bug nobody can reproduce and everybody
blames on the model.

Then **Clone voice**: a name, an optional language hint, and five to twenty
seconds of one clear speaker — recorded here or a WAV you already have. The
recording is checked, normalised, prepared, written, *read back from the files it
just wrote*, and auditioned through exactly the path Conversation uses. Only then
is the voice saved, and the audition you hear is that one rather than a fresh
take. If any of it fails, nothing is registered and the recording is not left
behind.

The recording is kept beside the voice on purpose, so a future Sopro update can
rebuild it without asking you to record yourself again. Deleting the voice
deletes the recording.

**Speed on Sopro is not the same thing as speed on Kokoro**, and the page says
so. Kokoro takes a speaking rate; Sopro has no such input, so Voice Chat
time-scales its output instead — without changing the pitch, and carrying the
processing across the pieces Sopro streams so there is no click between them.
Pitch is separate and composes with it: changing Speed at Pitch 0 does not
transpose the voice, and changing Pitch does not change how long the sentence
takes. Measured on a test tone, a 220 Hz fundamental stays at 219.9 Hz from 0.8×
to 1.5×.

*Variation*, *Top-p* and *Top-k* are Sopro's own sampling controls. They change
how much one take differs from another. They are **not** emotion, warmth or
energy controls — the model has no such input, and a slider claiming to be one
would be making a promise nobody has tested. Left alone they follow the model's
own configuration.

### The Voice Lab (experimental)

Sopro's speaker encoder produces eight learned numbers it calls `style_ctrl`.
Nobody has measured what they mean. **Settings → Voice Chat → Voice Lab** is
where you can find out: eight neutral sliders, a *Conditioning Blend* that
recombines two voices' speaker conditioning, a fixed seed, and A/B playback so a
difference you hear is attributable to the control you moved rather than to
sampling noise.

Nothing in it can be saved. There is no *Apply*, no *Promote* and no route one
could call if there were: a Lab session lives in memory, is dropped when you
reload the page or switch engines, works on copies, and writes no setting, no
character and no voice file. The sliders are numbered rather than named, and
they stay numbered until repeatable listening tests across several voices
justify names — naming them now would be inventing a product claim about eight
numbers nobody has characterised.

### PocketTTS, and the one thing its Stop cannot promise

**PocketTTS** is the third card in *Settings → Voice Chat → Text-to-speech
engine*. Choosing it replaces every other engine's control on the page with
Pocket's, cancels any speech, and unloads whichever engine was resident.

It arrives with voices, which Sopro does not: the public model repository ships
precomputed official voice states, installed locally and never fetched again, so
a fresh installation can speak the moment it finishes downloading. **Clone
voice** is separate, because Pocket's cloning-capable weights are a *different*
upstream repository behind an access gate — you accept its conditions on the
publisher's page with your own account and give Voice Chat an access token, and
then it is one Install button like everything else. Without that, official
voices still work and the clone panel tells you what is missing rather than
offering a button that cannot work.

This build pins **PocketTTS 3.3.0** (`voice/managed-pocket-models.json`),
Kyutai's release of 24 September 2026, and it is faster than the 3.0.2 earlier
builds pinned for reasons that are upstream's: its decoder now decodes every
latent queued for it in one call rather than one at a time, and its activations
use the cheaper tanh GELU, so a sentence costs fewer and larger steps on the
same cores. (The *audio.cpp* project's recent PocketTTS speed-ups — a depthwise
upsampling in its decoder — belong to its own C++ decoder and do not reach this
engine, which runs Kyutai's PyTorch package.) The release also brings the
cooperative Stop described below, a `tokenizers`-based tokenizer in place of the
`sentencepiece` one (the model folder gains a `tokenizer.json`), and new default
English weights. **An installation made by an earlier build needs a reinstall**,
and the card says so: each of its lines names what is at an earlier revision —
*Installed — PocketTTS 3.0.2; this build pins PocketTTS 3.3.0. Press Reinstall
to update.* — and one sentence above them says what to do about all of them:
*PocketTTS needs a reinstall: this build pins PocketTTS 3.3.0 and what is
installed is 3.0.2. Press Reinstall — your saved voices are kept, and are
rebuilt for the new model.* Until then PocketTTS does not speak, as an
installation from a different closure never did. **Reinstall** is a button
beside Install on the Pocket card (and Install does the same on an installation
that is stale): it stops the worker, removes the runtime, the model, the
official voices and the staging area, and installs everything the manifest
declares — the gated cloning weights too, when a token is saved. Custom voices
are never touched: each keeps the recording it was made from, and its prepared
states live under the model's fingerprint. The reinstall then **rebuilds each
saved voice for the new model** from the recording you already gave it, one at
a time, on the install's own row (*Rebuilding saved voice 1 of 2 for the new
model…*) — when PocketTTS is the selected engine and its cloning weights are
installed; otherwise, and for any voice whose rebuild fails, **Rebuild** in the
voice library does the same for one voice. One reinstall runs at a time: a
second press while one is running is refused before anything is removed.

**A reply is never spoken in a voice PocketTTS was not given.** The worker is
handed only the voices with prepared data for the model and precision in force,
so a saved voice left stale — by a reinstall that could not rebuild it, or by a
change of precision — used to be asked for anyway, and every reply failed in
the worker (*That voice is not one PocketTTS has been given*) while Test on an
official voice played. A reply now asks first, as Test always did: a voice that
cannot be spoken is passed over for the default, or the first voice that is
ready, and `model_chain.log` says once why — *Voice is reading replies in
another voice — the saved PocketTTS voice asked for has no prepared data …
(Rebuild it in Settings → Voice Chat …)*. A PocketTTS that needs a reinstall is
logged as that, rather than as *not installed*.

**Where the token comes from.** Paste it once under *Settings → Voice Chat →
Access token* and Voice Chat keeps it for every gated download, for every
engine; or set `HF_TOKEN` in the environment you start the WebUI from and leave
the field empty. The saved one wins when both exist, because it is the more
recent thing you did on purpose. A saved token is written to a file in the Voice
Chat folder that only your account can read, and the panel can only ever tell
you its last four characters — there is no request anywhere that returns it.
Either way it is sent only to the publisher, stripped before the signed download
redirect, never given to a speech process, and never written to the log. The
difference worth knowing: an environment variable dies with the shell that set
it, and a saved token sits there until you press **Forget it**.

**Speed, Pitch, Volume and Pause are Voice Chat's**, exactly as they are on
Sopro, because the reviewed Pocket API has no speaking-rate input either.
*Variation* is Pocket's own sampling temperature: higher values vary one take
more, lower values are more repeatable, and it is **not** an emotion, warmth or
energy control — the model has no such input. Left alone it follows the model's
own recommendation. In a character's **Own delivery**, a Variation the character
leaves to the model opens at the model's own number — the one the running worker
reported, or the installed model's recipe before a worker has started — rather
than at the slider's minimum, which a Save with Own delivery ticked used to keep
as the character's Variation.

**Precision and Generation quality are engine-wide**, not per character. They
change how the runtime executes, so changing one stops the worker and the next
reply starts it again. The row says what the change did at once: it used to
read the wrong part of the answer and go blank until the page was reloaded.
Neither precision claims to be the faster one until it has been measured on
real hardware; the turn summary in `model_chain.log` reports the real-time
factor either way. There is no thread control, and the panel says why:
PocketTTS sets its own CPU thread policy internally, and a slider that set
`OMP_NUM_THREADS` and called it a Pocket thread count would be telling you
something untrue.

**And then there is Stop.** On Kokoro and on Sopro, Stop cancels: playback stops
and the synthesis is abandoned. PocketTTS 3.0.2 could not do that safely — its
generation ran on threads of its own, abandoning it left them running, and its
model is documented as not thread-safe — so on it Stop meant *stop what I am
hearing now*: the browser went silent at once, the one sentence already inside
the model finished on its own, silently, with everything it produced thrown
away, and the Play control said *Voice finishing…* until the engine reported it
was free. Kyutai merged cooperative cancellation in 3.2.0 —
`generate_audio_stream()` takes a `stop` event and returns at the step it is
set — and this build pins 3.3.0, so **Stop now stops the model too**: the worker
sets the event, the sentence ends within a step, and the engine is free well
inside a second rather than at the end of the sentence. The worker decides which
Stop it has by reading the loaded model's own signature, not its version string,
and says so in its handshake and every reply (`interrupt_mode`: `cooperative`,
or `drain_unit` on an older runtime that has not been reinstalled), so the page
shows *Voice finishing…* for exactly as long as the engine is busy either way,
clears it when the engine reports it is free and never on a timer, and nothing
else about Stop changes. Everything the reply had not started yet is dropped in
both cases.

Custom Pocket voices keep the recording they were made from, and their prepared
data is stored per model — so changing the model or the precision does not
destroy the version that worked, and **Rebuild** makes a new one from the
recording you already gave it.

### The Voice Pipeline (optional): cleaning and widening what was spoken

PocketTTS on a processor is a small model, and small models produce speech with
a narrow top end and a faint synthesis texture underneath it. Two published
models fix those two things, and this release can put them between the speech
engine and your speakers:

    PocketTTS → DPDFNet → LavaSR → 48 kHz → 1.0× playback

**DPDFNet** takes noise and synthesis artefacts out. **LavaSR** restores the
speech bandwidth a small model cannot generate and delivers 48 kHz. They are
installed separately, switched on separately, and every combination works —
neither, either alone, or both. The order is fixed and shown as *1* and *2*:
cleaning a signal before asking a bandwidth model to rebuild its missing top is
the way round that does not ask the second model to rebuild the first model's
hiss.

It is off until you turn it on, and turning it on is one switch — the two stages
are already ticked underneath it. There is nothing else to configure. No window
sizes, no thread counts, no crossfade curves; those are release decisions with
measurements behind them rather than questions to put to somebody who wanted
better-sounding speech.

**It does not change how quickly a reply starts talking.** There is no server
buffer in front of the browser's own, and there is deliberately no "wait until
two seconds are ready": the pipeline adds the delay its own analysis window
needs and the time the models take, and nothing else. What it does add is
bounded backpressure — if enhancement cannot keep up on your machine, the
speech engine is slowed down rather than a queue growing until something runs
out of memory, and the diagnostics say so in a measured real-time factor rather
than a guess.

The models load with PocketTTS and unload with it. They are never resident with
nothing to enhance, they never outlive the WebUI, and Stop is exactly as
immediate as it was — a cancelled reply's enhancement state is thrown away and
no tail of it is ever played after the silence.

**DPDFNet installs and runs today. LavaSR does not, and the row says why.**

DPDFNet's runtime is pinned byte for byte — thirty-two wheels resolved from PyPI
for Windows on CPython 3.13, each checked against the digest PyPI publishes for
it — and the speech path is upstream's own streaming enhancer, handed a model
file this extension downloaded and verified rather than a name it could go
looking for. Open Installation & Components, pick DPDFNet and press Install: the
runtime it runs inside is a prerequisite rather than a second decision, so it is
installed first and the panel says so before you press anything.

LavaSR is a different problem, and it is not the one it looked like. Its
documentation advertises 8–48 kHz input; its code resamples 16 kHz to 48 kHz
unconditionally, in both branches, so whatever you hand it is read as 16 kHz —
give it PocketTTS's 24 kHz and the reply comes back half again too long,
sounding like speech, with nothing saying anything is wrong. That question is
now settled and written into the manifest. What stops it shipping is the
dependency list: there is no published package, and it wants PyTorch plus a
`vocos` fork pinned to a git branch rather than a release, which is not
something this extension can check the way it checks everything else.

The DPDFNet model is pinned to the publisher's current branch rather than to a
fixed release, and its detail panel says so in those words. That is a real
difference: a file with a committed hash is checked against a number this
extension promised, and one without is checked against what the publisher says
at the moment you download it. Both refuse a file that arrives wrong; only the
first refuses a publisher who changed their mind.
`docs/19-voice-chat-pipeline.md` and `tools/pin_pipeline_models.py` are the
measurement and the pinning.

### From an Android phone

This is the deployment the feature was designed for: the browser is on the
phone, Forge is on the PC, and they are on the same network.

**Voice Chat does not refuse a page for being HTTP.** It used to, and that was
its own rule rather than the browser's. What it does now is ask whether the
browser exposed a microphone to this page and, if it did, open it — and report
whatever the browser says if that fails, in the browser's own terms:
*permission was not allowed*, *no microphone is available*, *the microphone
could not be opened*.

The practical reality has not changed and is not this extension's to change:
mainstream browsers restrict `getUserMedia` to secure contexts, and `localhost`
is only a secure context for the machine it *is* — which, from a phone, is the
phone. So `http://192.168.x.x:7860` on Android will usually still not open a
microphone, and what you will see is *this browser did not make microphone
capture available for this page* rather than a claim about HTTPS that Voice Chat
is not entitled to make. Serve Forge over TLS with `--tls-keyfile` /
`--tls-certfile`, or put it behind a local reverse proxy with a certificate
Android trusts. Everything else — spoken replies, voice selection, Test — works
over plain HTTP exactly as it does anywhere else.

Playback follows Android's own media route, so a Bluetooth speaker or a pair of
headphones gets the reply without anything to configure. Mobile browsers also
suspend audio until the page has been touched, so the first spoken reply after a
fresh load may ask you to tap Conversation or the microphone once — a persisted setting
is intent, and only a gesture is permission.

### Using it

Conversation grows a **Voice** screen under its pop-up's **More** (a chip of
its own on the header until 2026-11-06, when the header's six chips became one
**Conversation** button), and a microphone beside Send. The screen has the
same two switches Settings has — they are the same stored values, written the
moment you tap them, so there is no Apply to remember. While an engine is
still finishing a reply that was stopped, the Conversation button says so.

- **Slide the microphone to the right and hold** to record; let go to
  transcribe. The microphone sits at the left of a short track twice its own
  width, and recording starts when it reaches the far end. A press that never
  slides sends nothing and says so.

  It is a slide rather than a long press because a long press on Android belongs
  to the operating system before it belongs to a web page — it raises the
  context menu, or the selection callout, over the composer, and no combination
  of `touch-action` and `user-select` reliably takes that back. A slide is a
  gesture no platform wants, and opening a microphone stops being something
  anybody does by brushing against a button. Holding **Space** or **Enter** on
  the focused microphone is the same contract from a keyboard.
- **The microphone opens when the slide begins, and nothing is sent unless it
  finishes.** Everything a browser has to do before the first sample exists —
  ask permission, open the device, hand over a stream, build the audio graph —
  used to happen *after* the handle reached the end of the track, which is why
  a word said while sliding could be lost. The travel is now the window all of
  that happens in, and audio arriving during it is kept in the page and belongs
  to nobody yet.

  What the gesture decides is unchanged, because it was never "is the
  microphone touched" — it is "does anything leave this machine". Let go short
  of the end and every track stops, every sample is dropped, and no
  transcription is asked for. The browser's own microphone indicator is the
  honest signal that the device is open, and it comes on when the slide starts.
- **Amber means the microphone is open; red means you are being recorded.** The
  control says "Opening microphone" while the browser is still deciding,
  "Microphone open — slide to record" once samples are arriving, and turns red
  only when the slide has finished over audio that exists. The label says the
  same three things for anybody who cannot read a colour. When it says it is
  recording, it is recording — and the recording includes what you said on the
  way there.
- Under a quarter of a second is treated as a slip, not an utterance — measured
  from the first frame of audio, so a device that was slow to wake spends its own
  time and not yours. Sixty seconds is the ceiling, counted the same way, at
  which point it stops and transcribes what it has — all of it: Whisper hears
  thirty seconds at a time (its runtime drops the rest of a longer stream), so a
  longer recording is heard in pieces of at most twenty-eight seconds, each cut
  at the quietest moment near its end, and the words joined; a piece that heard
  nothing adds nothing. Letting go while it is still
  opening sends nothing, says nothing about being too short, and stops the
  microphone the moment the browser gets round to handing it over.
- If your browser will not open a microphone at all, Voice Chat says which of
  the reasons it was. The common one on a phone is the page not being a secure
  context — `http://192.168.…` is the ordinary way to reach a WebUI from a
  handset, and Chrome withholds `getUserMedia` entirely there. Reach the WebUI
  over HTTPS, or allow that exact address in
  `chrome://flags/#unsafely-treat-insecure-origin-as-secure`. Voice Chat has no
  rule of its own about HTTPS and never refuses on its own authority: it asks
  the browser and reports what the browser said.
- The transcript is **appended** to whatever is already in the box, and is not
  sent unless *Automatically send dictation* is on.
- The microphone is unavailable while a reply is generating. Press Stop first.
- While a reply is being spoken, **engaging the microphone stops the speaker** and
  starts recording. That is the interrupt gesture; it also cancels the synthesis
  on the PC rather than merely silencing it, and it is what stops a phone from
  recording its own loudspeaker.
- *Speak replies automatically* starts speaking as soon as the reply's first
  complete sentence exists, and keeps up with it from there. The first sentence
  is committed the moment it is whole, even if the next one has begun arriving in
  the same chunk; a long opening sentence is cut at a comma so speech starts
  sooner, though never mid-clause, because a seam in the first thing you hear is
  not worth the second it saves; the second segment has a lower threshold than
  the rest, because it is the one with nothing queued in front of it; and the
  speech worker starts warming while the model is still writing, so a cold run
  does not read four hundred megabytes of ONNX after the first sentence instead
  of during it.
- **Stop stops both.** One press ends the generation and the speech, and Stop
  stays in the composer — visible *and* pressable — while the speaker is still
  talking, so a long answer that has finished arriving can still be silenced.
  You are not expected to know which half is busy: whichever of them is, one
  press ends the response.
- Turning *Speak replies automatically* off mid-answer stops that answer.
  Turning it on mid-answer applies to the next one.
- Replies asked for from the **Forge Assistant's panel** are read aloud the same
  way, on the page that asked, whichever tab it is on.
- **A browser that has not yet let the page make a sound** — a page nobody has
  touched since it loaded — does not lose the reply. The status line says the
  browser is holding the audio back, and the first tap or key anywhere on the
  page starts it. Nothing tapped within 25 seconds of the reply arriving and the
  reply is let go, with *audio is locked until a gesture* in `model_chain.log`.
- A reply no page opened the audio of — nothing was listening for it — is let go
  by the server after thirty seconds, and `model_chain.log` says so: *Voice turn …
  was not read aloud — no page opened its audio within 30 s*. That line is the
  first thing to look for when a reply was written and not spoken.
- A reply already spoken cannot be unspoken. What Stop guarantees is that
  nothing *further* is said — which is the one thing streaming changes about the
  old promise that a cancelled reply was never read aloud.

### The Voice engine, loaded and unloaded

The Voice overlay distinguishes what is *installed* from what is *in RAM right
now*:

```
Voice engine
● Loaded — CPU, idle          [Unload]
```

Nothing is preloaded when the WebUI starts; the first dictation or reply loads
it, and it stays warm after that. **Load** pays that cost while you are still
typing rather than in the middle of your first sentence. **Unload** frees the
worker's memory, cancels anything being spoken, and changes nothing on disk —
the next voice use starts it again. It is a state, not a setting, and it is not
persisted.

### Cloning a voice (optional, Linux)

If you want a voice that is yours, **Settings → Voice Chat → Voice cloning**
will build one from a ten-to-twenty-second recording, entirely offline, on the
CPU. It is genuinely optional: nothing about ordinary speech needs it, and a
voice cloned once is spoken from then on by the same sherpa-onnx engine as every
official voice — the cloning tool is not running while you talk, and is not
installed on most machines at all.

**It is not one click yet, and the row says so.** Cloning is
[Storytime](https://github.com/kuym/storytime), a separate offline CLI, and this
repository will not download an unpinned binary: everything else Voice Chat
installs has a committed size and SHA-256, and a "one-click" that resolved a
package at install time would be exactly the trust model the rest of the feature
refuses. So until a pinned bundle is published, *Manual setup* is the path —
point Voice Chat at a Storytime folder you prepared, and it validates each part
separately and tells you which one is missing.

What happens then:

- The recording is normalized to mono 24 kHz here, so you do not have to run
  `ffmpeg` first, and is deleted when the job ends either way.
- Storytime runs at low priority in a process group of its own. You can close
  Settings, keep talking, generate images, load and unload models — none of it
  touches the clone, and the clone does not touch the GPU (its process cannot
  see one).
- Progress and **Abort** are in the row. Abort ends the whole process tree, not
  just the one process, and deletes the job's checkpoints.
- **Closing the WebUI ends it.** A clone is hours; a cloning process that
  outlived Forge would be a CPU-saturating job with no window to stop it from.
- When it finishes, the voicepack is validated, written into a rebuilt voice
  bank, and then *spoken through the ordinary engine* before it is registered.
  Only if that works does it appear as `* Yourname` in the Voices list. If any
  of it fails, the previous bank is restored and nothing is registered.

Custom voices get thirty-two reserved slots. Their numbers are allocated once
and never renumbered — deleting one leaves every other voice exactly where it
was, because a saved default points at a number.

**Only clone a voice you own or have permission to clone.** The recording never
leaves the machine.

<details>
<summary>How a custom voice reaches an engine that has no idea about it</summary>

sherpa-onnx's Kokoro loader reads `n_speakers` and `style_dim` out of the ONNX
model's metadata, loads `voices.bin` as one flat block of float32, refuses to
start unless the block is exactly `style_rows × style_dim × n_speakers` values,
and picks a speaker by pointer arithmetic. The graph never sees the speaker id —
what reaches it is a 1×256 style vector.

So a new voice needs no new weights, no retraining, no fork of sherpa and no
second TTS engine. It needs a longer `voices.bin` and a model whose metadata
agrees about how long it is. Model Chain therefore keeps a bank of its own —
the official speakers in their exact upstream order, then thirty-two reserved
slots — and a *derived* model that is the pinned one byte for byte with a single
metadata string rewritten. Building the candidate, promoting it and rolling it
back are three renames on one filesystem, so there is no moment at which a
half-written `voices.bin` is what the engine would load.

The reason a clone is synthesized before it is registered is the same loader: a
speaker id past `n_speakers` is *not* an error there. sherpa logs a warning and
uses speaker 0. A bank whose metadata had not taken would produce a clone that
works perfectly and sounds like somebody else, and the only way to find that out
is to listen.

</details>

### What is actually private

After the two downloads, speech needs no Internet connection at all: no API key,
no account, no cloud endpoint, no telemetry, no model-hub call on first use. The
speech worker has no HTTP client in it — not "does not use one", does not have
one — and the tests run a full transcribe-and-synthesize round trip with socket
creation made impossible.

What that does and does not claim, stated precisely, because the honest version
is more useful than the marketing one:

- Your recording **does** leave your phone. It crosses your own connection to
  the PC running Forge, the same connection the rest of the WebUI is using.
- It does not leave that boundary. OpenAI, Google, Microsoft, Hugging Face, the
  Kokoro authors and the sherpa-onnx project do not receive any of it.
- Microphone audio and generated speech stay in memory. Nothing is written to
  the WebUI temp directory, the Gradio cache, the output folder or the
  conversation attachments — there are no `.wav` files anywhere in normal use.
- Transcripts, your messages and the model's replies never appear in the console
  or in `model_chain.log`. Byte counts, durations, model ids and per-turn speech
  metrics — characters, segments, seconds of audio, compute time, which voice
  category — do. That list is built by naming what may be reported rather than
  by filtering out what may not, so a field added later is absent from a log
  until somebody puts it there on purpose.
- Spoken audio streams from the worker through a pipe, through the WebUI, to the
  browser's Web Audio queue. It is never a file, never a Gradio audio component
  and never cached — the responses carry `no-store, no-transform`.
- A clone's reference recording is the one audio file Voice Chat writes, it goes
  in a directory of its own, and it is deleted when the job ends.
- Once you press Send, the transcript is an ordinary message and is saved in your
  thread exactly like typed text. That is Conversation's own history and it is
  the one place any of this is kept.

### On the machine

Speech runs on the CPU, in a process of its own, beside everything else. It does
not join the GPU broker, does not appear in the residency planner, and does not
wait for an image job — so you can dictate while a generation is running and
neither one notices. `CUDA_VISIBLE_DEVICES` is emptied for that process and the
runtime is refused if it reports anything but a CPU provider, so "CPU only" is
enforced rather than labelled. Thread counts are conservative and deliberately
not settings: the point of running beside Forge is lost if speech takes every
core from the image that is rendering.

VibeVoice, in Voice Box, is the one speech engine that runs on a graphics card,
and it is not a Voice Chat engine — the engines above stay on the processor
whatever it does. It takes a card only through a turn, like any other job on it:
see [Whose turn it is on each card](#whose-turn-it-is-on-each-card).

The speech process talks to Forge over a private pipe — no port, no local HTTP
authentication problem, no firewall prompt, and no way to bind to a network
address by accident. **It cannot outlive the WebUI.** That is a release
requirement rather than a nicety, and it needed five doors: the extension-unload
callback, `atexit`, chained SIGINT/SIGTERM handlers, the pipe closing, and — for
the hard kill that runs no handler at all — a Windows job object with
`KILL_ON_JOB_CLOSE` and `PR_SET_PDEATHSIG` on Linux. The last one is the only
answer to being force-quit *while the worker is inside a native inference call*,
which is exactly when somebody force-quits a WebUI that "has hung", and there is
a test that does precisely that.

**Supported platforms** are Windows and Linux on x86-64, with Python 3.10 to
3.13. Those are the platforms with a tested runtime *and* a tested hard-parent-
death mechanism, and the second half is why the list is not longer: a platform
where that cannot be proved is not one this feature will claim, so it is not
offered a runtime rather than being offered one that might leave a process
behind.

**Voice cloning is offered on Linux only**, for the same reason and one more:
Storytime's ONNX path uses CoreML on macOS, so `--backend onnx` is not a
CPU-only claim anybody should make there. Voices cloned elsewhere still work
wherever the ordinary runtime does — using a clone and making one are different
questions.

Inside the speech process, protocol 2 splits what used to be one blocking loop
into a command loop that is always reading, one inference lane that serializes
Whisper and Kokoro, and one writer. That is what makes Stop reach the worker
*while* it is computing, and what lets the status a page polls answer during a
three-second synthesis instead of queueing behind it.

### If it goes wrong

Voice fails smaller than Conversation, always. Models absent, JavaScript
disabled, microphone refused, HTTPS missing, the speech process crashed — every
one of them is a sentence in the status line and a chat window that works
exactly as it did. A synthesis that fails cannot cancel a reply that has already
arrived, and nothing in the voice half can reach the image half's memory.

**There is no sign-in.** Voice Chat has no login of its own, does not re-check
the WebUI's, and needs no account, API key or access token anywhere — not for
this WebUI, and not for the sites the model files come from. If you can reach
the Settings page, you are past whatever authentication this WebUI has, and that
is the whole of it.

What guards the routes instead is the page token: a random value minted per
WebUI process and put into exactly two places, both of them pages the WebUI
itself served. Somebody who cannot get past the WebUI's login never receives
one, and it is 24 random bytes, so they cannot guess one. A cookie check used to
sit behind that and it locked legitimate users out twice — once by mistaking an
unrelated attribute for a login, and then on an installation that really does
pass `--gradio-auth`, whose user was of course already signed in. Reaching the
page is the proof of access; asking for it again only produced a way to fail.
The one gap that leaves, stated rather than hidden: a token already handed to a
browser stays usable until the WebUI restarts, so revoking an account
mid-session does not close a page that is already open.

The failure you can still see is a tab left open across a WebUI restart, whose
token is from the previous process. It says so, and says to reload — and says
explicitly that it is *not* asking anybody to sign in to anything.

**Everything it does says so.** Voice lines go to the console and to
`<LLM data root>/logs/model_chain.log`, beside the rest of the extension's log —
there is no second log file to find. On start-up it writes where the voice
folder is and what is installed; a download writes a line per artifact with its
size, the transfer rate and the fact that its hash was verified; a failure
writes its reason at warning level; and a refused browser request writes *which
gate refused it* — no page token, a stale page token, a mismatched Origin, or a
caller that is not signed in. That last one exists because a 403 with nothing in
the log is a bug report nobody can answer:

```
Model Chain: Voice Chat routes registered at /model-chain/voice/status, …
Model Chain: Voice Chat data directory is C:\Roots\Neo3\model_chain_voice
Model Chain: Voice Chat host — windows/amd64, Python 3.11 (3.11.9), runtime platform
             windows-x86_64-cp311, pinned sherpa-onnx 1.13.6, isolated interpreter absent,
             voice root C:\Roots\Neo3\model_chain_voice, local pins absent
Model Chain: Voice Chat install requested for the STT model
Model Chain: Voice Chat expects small-decoder.int8.onnx to be 262.0 MB with digest
             3f1c… — according to the publisher, over HTTPS
Model Chain: Voice Chat STT — Downloading 2 of 3 — small-decoder.int8.onnx (262 MB)
Model Chain: Voice Chat fetched small-decoder.int8.onnx — 262.0 MB in 41.3s (6.3 MB/s);
             digest matched the publisher, over HTTPS
Model Chain: Voice Chat refused a request to /model-chain/voice/status — no page token was sent
```

That host line is written at start-up *and* again whenever an install fails, so
diagnosing one is reading a log rather than a round of questions about which
Python, which architecture, and what is already on disk.

What never appears is anything anybody said. The lines carry file names, byte
counts, durations, model ids and error reasons; transcripts, messages and
replies do not reach them, and `tests/test_voice_privacy.py` puts a sentinel
phrase through both directions to keep that honest.

The Settings row reports itself the same way. A download that is refused says
why in the row and re-enables its button, a download in flight shows the file it
is on and a percentage, and a status check that cannot reach the WebUI says
that rather than leaving the row frozen — which is what the first version did,
because every failure path in it resolved to nothing at all.

And it stops. The row polls quickly only while an install is running, slowly
when nothing is, backs off to a minute when the WebUI is refusing it, and not at
all while the tab is in the background; the log throttles a repeated refusal to
one line with a count of the rest. A fixed poll that logged every failure turned
one configuration problem into a hundred and thirty-six identical warnings in
three minutes, which buried the line that explained it.

## Voice Box

A tab that turns a script into speech on whichever of your cards you choose,
with one of two engines: **VibeVoice 7B** — Microsoft's long-form, multi-speaker
text-to-speech model, as it survives in MIT-licensed community copies — or
**Breeze TTS 2**, BreezeBlue's expressive single-speaker model that clones a
voice from a sample *and its words*, designs one from a description and takes a
direction per line. It is the second thing in this extension that wants a whole
graphics card, and everything about how it shares one is in [Whose turn it is on
each card](#whose-turn-it-is-on-each-card): a render goes *next* on its card and
never cuts anything off, the image model that made room for it comes back, and a
request that would overflow VRAM or RAM is refused with the numbers before
anything loads. This section is about the rest — the engines, the page, what it
keeps, and the workers behind it. The design is in `docs/23-voice-box.md` and,
for the two engines, `docs/25-voice-box-engines.md`.

### Engines

The **Engine** select heads the Configuration stage. One engine renders at a
time: switching is refused while anything is queued or rendering (the page
says so and offers Cancel and Clear queue), and a switch ends the other engine's
workers on every card first — through the turn system, so a parked image model
comes back and WanGP's card is handed back — and starts nothing; the chosen
engine's worker starts with its first render. An engine that is not installed is
still selectable, and its Install appears. Everything on the page that names an
engine — Install, Keep warm, Unload, the status line — names the one chosen.

| | VibeVoice 7B | Breeze TTS 2 |
|---|---|---|
| A section | One generation, every speaker in it: a conversation in one breath | A line at a time in its speaker's voice, joined with a gap between speakers |
| A voice | A sample | A sample **with its exact transcript**, or a **description** designed once and kept as a sample |
| Direction | — (accepted in the script and dropped) | A slot's standing direction, and a line's own: `Speaker 2 (whispering):` |
| Vocal events | Read as words | `(laugh)`, `(sigh)`, `(cough)`, `(clears throat)`; `[笑]`, `[叹气]`, `[咳嗽]`, `[清嗓子]` |
| Takes | A batch in one pass | One after another |
| Memory | About 19 GB of weights | About 7.7 GB; about 1 GB more on the fast path |
| Licence | MIT | **Research and non-commercial use only** (the BreezeBlue Research and Non-Commercial License; the inference code is Apache-2.0) |

Breeze's runtime is its own closure — PyTorch 2.9.1 for CUDA 12.8, transformers
4.57.3, Qwen's codec, the community Flash attention 2 wheel and Breeze's own code
at a pinned commit — in its own folder, beside VibeVoice's and sharing nothing
with it.

### The page

Four stages in a row, read left to right like a pipeline without wires —
**INPUT → PROMPT → CONFIGURATION → OUTPUTS** — as cards you swipe through, and
above them a **pipeline bar**. A pipeline is one pass through the four stages kept the way a
conversation is kept: a file of its own holding its prompt, the configuration
it points at and the outputs it made, so you can have several going and come
back to any of them.

The stages fit the window: the tab takes the height the window has below
Forge's header, and nothing in it makes the page itself scroll. What grows —
the sample library, the prompt history and favourites, the configuration form,
the output lanes — scrolls inside its own stage, while the part of the stage you
work with (the file picker and trimmer, the script box, the configuration's
header, Render) stays where it is. The height is measured and written in pixels
whenever the window, the phone's visible area or the tab changes, because a
percentage height inside Gradio's containers means nothing. It never goes below
420 pixels: in a window smaller than that the page may scroll after all, and
each stage then scrolls as a whole.

The stages are cards side by side, **three to the view** when the tab is 900
pixels wide or more and one, as wide as the screen, below that — a phone. How
many share a wide view is yours to choose: **⋯** (More), at the end of the
pipeline bar after New, Rename and Delete, opens a menu whose **Stages in view**
is **2**, **3** or **4**. The choice is drawn at once — the stage at the left
stays at the left, unless the row would then end before the last stage — and
this browser remembers it, because how many fit is a question of the screen; a
phone has no ⋯, since one card fills it whatever the choice. **Swipe left or
right** — a finger, or two on a touchpad — to move one card at a time: three to
the view you see Input, Prompt and Configuration, then Prompt, Configuration
and Outputs, and the row stops there and at the first three; a swipe past
either end goes nowhere — while the tab is on screen it holds the page's
sideways overscroll, which would otherwise be the browser's Back or Forward and
take you out of the WebUI. **Scroll up and down** inside a stage; the two never
fight, because the direction of the swipe decides. A bar above the cards —
**Input · Prompt · Config · Outputs** — marks the stages in view, and a press on
it brings a stage into view, moving the row as little as it can (a stage to the
right of the ones in view comes in as the rightmost, a stage to the left as the
leftmost) — the way along with a mouse, since no scrollbar is drawn under the
cards. With four in view every stage is on the screen, nothing swipes and there
is no bar. However many share the view, the lists scroll inside their own stage
as above. On
the phone each card scrolls as one piece: the lists have no scroll areas of their
own and the script box grows with its text, while the card's title (and, on
Configuration, Render and the status line) stays put. Sideways drags that belong
to something stay with it: the trimmer's waveform and handles, a slider, and the
waveform that is playing; a sideways swipe over any other waveform turns the
page.

**Render** is at the top of the Configuration stage (disabled with the reason
when it cannot run — the engine not installed or its install failed, an empty
script, a speaker without a sample, no card), with **Install** beside it while a
part is missing, and under it **one status line** says the one thing that matters most
right now: an install and how far it has got; the render that is running — its
phase, its section when it has more than one, the time since it started, and
how many wait behind it — with **Cancel** and, when renders are queued, **Clear
queue**; only the number queued; the last render you started having failed,
and why; VibeVoice warm on a card, with **Unload**; why Render cannot run; or
*Ready*. The count is of renders on every card, whichever pipeline they came
from, and a render of this page's own is the one shown when two cards are busy.
Something the page has to tell you — an error, *Saved to …*, *Copied* — takes
the line for a few seconds (five, or twelve for a warning) and has a × to
dismiss it; hovering the line shows what every card is doing, the image model
parked or WanGP's card on lease included.

The page draws its own switches and icons rather than using the browser's
checkboxes or text symbols, so a WebUI theme can neither squeeze them to nothing
nor swap them for icons of its own (the Lobe theme does both to what it finds),
and nothing the page hides can be brought back by a theme's rules.

The page is one block of HTML painted once and a script that owns it. Everything
it shows it fetched from the WebUI on the page token, every request has a
deadline, a second press waits for the first instead of adding a request, and a
render's progress is read by polling a record the server owns — never by a
stream, because a stream held open on Forge's origin is a connection the page
cannot spare (Mini Paint NEO's browser-connection incident). Settings a live page
changes — the save folder, configurations, favourites, the chosen card — live in
Voice Box's own files, so *Apply settings* cannot write a stale copy over them.

### Input: samples, trimmed where they are

Choose an audio or video file. The browser decodes it and draws its waveform on
your device — nothing is uploaded to look at it. Drag the in and out points (the
selection starts as the first sixty seconds), play or loop the selection, give it
a name, and **Save as sample**: only the selection is encoded, as 16-bit mono at
24 kHz, and sent. A file too long to decode whole — over twenty minutes or two
hundred megabytes — is captured by playing the selection through the page's own
audio graph, in real time, with a progress bar. A **Record** button takes a sample
from the microphone the same way. The server normalises what arrives exactly as
it does for every engine that clones from a recording (`mc_voice_reference`):
a sample is three to sixty seconds long, has a voice in it, and is at most
64 MB on the way in.

The **sample library** underneath is a list of titles with waveforms. Each row
plays, renames on a double click, deletes, and carries four buttons — **1 2 3
4** — that put the sample on a speaker of the configuration being edited. A
sample that a configuration uses can still be deleted; that speaker's slot is
simply empty again. Each sample has a quiet tint of its own, worked out from the
sample itself, as a thin edge on its row; every output made with it carries the
same edge, one stripe per sample it used, so a glance says which voices a render
was made from. The tint is only a help to the eye: the names say the same.

With Breeze chosen, each sample row also holds the sample's **transcript** — the
exact words spoken in it, which Breeze clones a voice from. A sample without one
is marked *needs a transcript*, and a speaker that uses it refuses Render, naming
the sample. Type the words, or press **Transcribe**: Voice Chat's Whisper reads
the sample (once Voice Chat's models are installed — the button says so when they
are not) and puts what it heard in the box for you to check and save (**Save**, or
Ctrl+Enter in the box); nothing is saved until you do. The words are kept in the sample's own record beside its
sound and nowhere else. A sample kept from a voice design is born with the
sentence it spoke.

### Prompt

The script. `Speaker 1:` … `Speaker 4:` at the start of a line names who says
it (`[2]:` is accepted too); a line with no name continues the one before it,
or is Speaker 1's when nobody has spoken yet. `[pause]` puts 700 ms of silence
in; `[pause:1500]` puts 1500 ms (50 to 10000, and two pauses with nothing between
them add up, to that cap). A pause is a break between separately generated
sections: the model renders each section on its own and the silence is put
between them, which is why the summary under the box says how many sections
there are, along with the speakers and the word count. A prompt with no words,
or one naming a fifth speaker, is refused before anything is asked of a card.

`Speaker 2 (whispering, afraid): I heard something.` gives that line a
**direction**. Breeze says the line that way — over the slot's standing direction,
if it has one — and VibeVoice accepts the syntax and drops the direction, so a
script moves between the engines without edits. Breeze also performs **vocal
events** written into a line where they happen — `(laugh)`, `(sigh)`, `(cough)`,
`(clears throat)`, and in Chinese `[笑]`, `[叹气]`, `[咳嗽]`, `[清嗓子]`; VibeVoice
reads them as words. The Voice Box's own tags (`[pause]`, `[pause:ms]`, a leading
`[2]:`) are matched exactly, so they never clash.

Every render puts its prompt at the top of the **history**; the same words are
one entry. The history keeps a hundred and lets the oldest go; a prompt you
**star** is a favourite and is never let go.

### Configuration

A named set of the knobs a render takes, kept and chosen by name. The list of
configurations heads the stage on one row with three icon buttons: **Save**,
**Save as** (a new configuration) and **Delete**. Every configuration holds the
model, the card (each named, and marked when it is the image model's card or
WanGP's), a **seed** (blank for a different one each time — drawn when the render
is queued and written on its output, so every render has a seed that makes it
again), the **batch** (one to four takes), the four **speaker** slots, each
holding one sample, and **each engine's own fields**, drawn from the engine and
kept for each engine separately: switching engines and back loses nothing, and a
configuration last saved for the other engine says so once ("Saved for
VibeVoice — Breeze TTS 2's settings start at their defaults").

VibeVoice's fields are **diffusion steps** (1–50, twelve by default), **CFG**
(1.0–3.0, 1.3 by default), the **solver** and the **attention** (below), **max new
tokens** (blank for the model's own limit), and **sampling** with its
**temperature** (0.1–2.0) and **top-p** (0.05–1.0), both 0.95 by default. A
configuration saved before a field existed reads with that field's default and
keeps every value it was saved with — its step count included.

Breeze's fields are **CFG** (1.0–8.0, 4 by default), which guides a line with a
direction and a designed voice — a line spoken plainly in a cloned voice is
always at 1, all upstream's cloning allows; the **attention** (below); **max new
tokens** (1–1500 codec frames, twelve and a half to a second; blank sizes each
line, and a line longer than one call allows is split at its sentence ends and
cloned piece by piece from the same sample); the **line gap** (0–2000 ms, 150 by
default), the silence between one speaker's line and the next speaker's — none
between one speaker's lines; and **sampling**, **on** by default as upstream ships
it, with **temperature** 0.9 and **top-p** 1.0, applied to both of Breeze's
decoders; off is greedy. Each speaker slot also takes a standing **direction**
("calm and slow") and a **description** of a voice to design (below).

Breeze's **attention** is **Flash attention 2** by default, then **SDPA** and
**Eager** (upstream's). Flash attention 2 runs Breeze's text encoder; its two
decoders hand transformers a kind of attention mask its Flash attention path
cannot read, so under that choice they run Eager — the same model, so switching
between the two needs no reload, where SDPA does. The Flash attention 2 wheel is
installed with Breeze's runtime and proved by importing it; until it loads the
choice is listed greyed with *not installed* or *installed, but it would not
load*, and refused at Render.

**Design** turns a slot's description into a voice: one take of a short sentence
(English, Chinese for a mostly Chinese description, or your own) in a voice made
from it, with the configuration's card, attention, sampling, CFG and seed, played
when it lands; **Redraw** makes another at the next seed. **Keep** makes the take
a sample under a name you give it — its transcript the sentence it spoke, the
description, seed and CFG kept with it — and puts it in the slot, so every line after that is a clone of
the same voice across lines, sections and renders. A slot with a description and
no voice yet refuses Render with *Design it and Keep it first*. A design makes
nothing in any pipeline.

VibeVoice's **solver** is how its diffusion head walks each frame of speech from
noise, and every solver its own scheduler can finish is listed: **DPM++ 2M**, the
one the model is built with and upstream's `inference_from_file.py` renders with
(the default, marked *upstream*); **DPM++ 2M SDE**, which upstream's Gradio demo
switches to the moment it loads (*upstream demo*); **DPM++ 3M**; and the
first-order **DPM++ 1M** — DDIM — and **DPM++ 1M SDE**. The SDE solvers add fresh
noise at every step, so the seed shapes more of a take. There is no third-order
SDE: that update takes no noise. The scheduler can also space its steps by
Karras's sigmas or Lu's log-SNR, and neither is offered: on VibeVoice's cosine
noise schedule both put several steps on timestep 999 and the scheduler runs
off the end of its noise levels on the last step — at 45 and 42 of the step
counts from 1 to 50 (`tests/test_vibevoice_upstream.py` shows it).

VibeVoice's **attention** is how its language part attends: **SDPA**, PyTorch's
fused kernels (the default); **Eager**, plain matrix products with the softmax
in 32-bit float; and **Flash attention 2**, which upstream loads on a CUDA card
(*upstream*) and which needs the `flash-attn` package in VibeVoice's runtime.
Until that package is there it is listed, greyed, with *not installed*, and a
configuration that holds it is refused at Render. The three compute the same
attention and differ only in rounding; switching needs no second load of the
model.

**Batch** renders one to four takes of the script, each its own output: the
first at the seed and every next one at the next seed — a batch of four from
9990 is 9990, 9991, 9992 and 9993 — and each is the take its seed makes on its
own, so **Use seed** on any of them makes that take again (give or take the last
bit of a batched sum). VibeVoice makes the takes in one pass through the model,
which reads its weights once for all of them, so four take much less than four
times as long; the card is asked for the weights once and a working set for each
take. Breeze makes them one after another, the whole script per take, so four
take four times as long and the card is asked for one take's memory. A drawn
seed is drawn low enough that the whole batch fits below the largest seed; a
fixed one that would pass it is refused at Render.

**Sampling** is a switch: the whole button, its name included, turns it on or
off, and its knob sits to the right, on a filled track, while it is on. While it
is off, temperature and top-p are greyed out and not used. VibeVoice's is off by
default: off, the model makes its own most likely choice at every step — greedy
decoding, as its publisher ships it and as both upstream scripts run it.
VibeVoice has two parts: the voice — tone, texture, how each word
comes out, which the seed, CFG and steps shape — and a pacer that decides,
every eighth of a second of speech, whether to keep talking, take a break or
stop. Sampling only touches the pacer: with it on, pauses land in different
places and lines are timed a little differently from take to take, and set too
high it can stop before the script ends or run on past it (the output then
says it reached its token budget). The seed still makes a sampled take again
exactly. Temperature and top-p keep their values while sampling is off, so
turning it back on brings them back.

An edit puts a dot on **Save** until you save it, and Render never saves for
you: an unsaved configuration is sent along with the render as it stands. The
card and model you pick become the defaults for the next configuration. The
values a render actually used are written on its output. Controls the model
cannot honour are not on the page.

### Players

Every sound on the page — each sample in the library, the trimmer's selection,
each output — has the same icon buttons: **Play/Pause**, **Play from the
start** and **Stop**, which pauses and goes back to the beginning (for the
trimmer, the selection's start), and **Loop** where a player loops. An output's
Play/Pause is a round button at the left of its waveform, on every lane, chosen
or not. Only one
sound plays at a time, and only the one you last started and have not stopped —
playing, or paused with its own Pause — shows a playhead and can be scrubbed by
pressing or dragging along its waveform. Every other waveform ignores presses and
drags, so scrolling or swiping over a list never moves a sound you did not
start. On a touch screen a press on a waveform waits until the finger moves
along it or lifts, so a scroll that begins there scrolls. Play resumes where a
sound was paused; Play from the start starts over. An output other than the
one you last played always plays from its beginning, wherever you left it, so
pressing Play down the list compares takes from the top. A right button or a
long press on a waveform never moves its playhead.

### Outputs

Every render is a lane. Until you choose it, a lane is one compact line —
when it was made, in your own time, and its name (rename on a double click) —
and its waveform with **Play/Pause** at its left, its samples' tint along its
edge: press Play to hear it without opening anything, press it again to pause.
Tap or click a lane to choose it (one at a time; Enter or Space does it from the
keyboard) and it opens: the rest of the player's buttons (Play from the start,
Stop, **Loop**, remembered per output), **Trim to sample** — the same
trimmer as the input stage, on the render, so a phrase you like becomes a voice
sample without leaving the page — **Save**, **Download**, **Delete**, a line of
metadata (model, seed, steps, CFG, the speakers' samples, the length, how long it
took, and, when it sampled, its temperature and top-p), and its **infotext**. A
render you just made opens by itself when it lands, and the list — only the list
— scrolls to it.

A tap or click anywhere outside the open lane closes it again — Render and the
page's other buttons included — and so does Escape; a scroll or a swipe does
not, and neither does a press anywhere inside the lane — its waveform, its
buttons, its metadata or its infotext. Closing a lane never touches what it is
playing: the sound plays on, the compact waveform keeps its playhead, and the
lane's buttons act on it as before when you open it again.

**Right-click a lane** — chosen or not; a long press on a touch screen, or the
keyboard's menu key (Shift+F10) on a lane with the focus — for its menu:
**Play** or **Pause**, **Play from the start**, **Stop** (while it is the one
playing or paused), **Loop** with a tick while it loops, then **Rename**,
**Trim to sample**, **Save to the folder** and **Download**, then **Copy
infotext**, **Use seed** and **Reuse settings**, and **Delete** last, apart.
Each does what the open lane's button of the same name does, and nothing opens
the lane. The menu opens where you pressed, kept inside the window, and goes
away on a choice, a press outside it, a scroll, Escape or Tab; the arrow keys,
Home and End move through it. In the infotext and in a name being renamed the
browser's own menu stays, for its Copy and Paste.

The **infotext** is the render's fingerprint, written the way a WebUI writes an
image's: the prompt as it was, then one line — `Steps: 12, Solver: DPM++ 2M,
CFG scale: 1.3, Seed: 1234567, Attention: SDPA, Model: vibevoice-7b, Speaker 1:
Ada, Speaker 2: Brook, Sections: 2, Length: 41.3 s, Render time: 95.0 s`, with
`Temperature: 0.95, Top-p: 0.95` after the seed when the render sampled. A render
made before the solver and the attention were recorded says nothing of either.
A Breeze render's line names its engine first and lists Breeze's own fields —
`Engine: Breeze TTS 2, CFG scale: 4, Seed: 7, Temperature: 0.9, Top-p: 1,
Attention: Flash attention 2, Model: breeze-tts-2, Speaker 1: Ada, Speaker 1
direction: calm and slow, Line gap: 150 ms, …` (`Sampling: greedy` when it did
not sample). **Copy** puts it on the clipboard. It
is also written into the file itself, so a render saved or downloaded says what
made it wherever it goes: in the MP3's ID3 comment (with the whole record as
JSON under `voicebox`), or in a WAV's `INFO` chunk. A render made before seeds
were recorded has no seed to give, and its line says nothing of one.

**Use seed** puts the render's seed into the configuration you are editing.
**Reuse settings** puts back what made the render: its prompt, and its
configuration as unsaved changes — the configuration it came from, when it
still exists, with the render's values over it (its seed included, so Render
makes the same take again; clear the seed for a new one; its sampling,
temperature and top-p, its solver, attention and batch too, and a render made
before sampling existed turns sampling off), or a new unsaved configuration
named after the render when that one is gone. A speaker whose
sample has since been deleted is left empty, and the page says which. A render
made by the other engine than the one chosen puts back the prompt and the
shared fields — model, card, seed, batch, speakers and their slots — and says
which engine made it; the engine is never switched for you.

A render is kept as an **MP3** — 160 kb/s, the most an MP3 at the model's own
24 kHz can hold, made by LAME at its most careful setting straight from the
model's 32-bit float samples, in memory: no WAV is made first and nothing is
rounded to 16 bits on the way. Mono at 24 kHz because that is what the model
makes: a second channel would be a copy, and a higher rate a resample. At this
rate LAME keeps everything up to about 11.3 kHz, which is also where the voice
samples the model clones from stop (the resampler that prepares them cuts
there), so nothing the voice was given is lost. About 1.2 MB a minute, where a
WAV of the same sound is 2.9. The encoder's delay and padding are written into
the file, so it decodes to exactly the samples that were rendered and a looped
render has no gap. It is encoded in the WebUI's own process by PyAV, which Forge Neo already
installs; nothing is added to Forge for it. A Forge that cannot encode one keeps
the render as a WAV, as every render made before this was, and the page plays,
trims and saves either the same way. Samples are always WAV: they are what the
model is conditioned on.

**Save** writes the render into a folder on the Forge PC that you choose
**once**: the first press opens the machine's own folder dialog (or, when the
WebUI is served to other machines, asks you to type a path), and every save
after that goes there without asking. A name already taken — by a render or by
the `.json` beside one — is never overwritten: the second is `name (2).mp3`. The
`.json` beside each carries the metadata and the infotext. **Download** is the
browser's own download of the same bytes, named `<name>.mp3` (or `.wav`).

### A render's life

Press **Render** and the job appears in the status line. Everything that can be
refused before a card is asked for is refused at the press, in a sentence:
the prompt has no words, *Speaker 2 has no sample*, no card is chosen, the
engine is not installed, and with Breeze a sample with no transcript or a
described voice not yet designed. Then:

| Phase | What it means |
|---|---|
| **queued** | Behind another render on the same card. Renders on one card run in order; the two cards may each run one |
| **waiting** | Asking for the card: the line says what the turn is waiting for — a generation finishing, WanGP's task, the image model being parked |
| **loading** | The model is going onto the card (the first render after an eviction; a warm engine skips it) |
| **rendering** | Section *n* of *m*, and how many seconds of speech so far — with Breeze also the line and the take |
| **done** | The output is in the list |
| **failed** | With the reason. A request the card or the RAM cannot hold fails here, with the turn's own warning — nothing was loaded and nothing was paged |
| **cancelled** | Withdrawn by you, or the WebUI closed |

**Cancel**, beside the running render, withdraws its turn while it waits for
the card — a queued turn holds every image job on its card, so it is not left
there — and tells the worker to stop at its next step once it is rendering,
which it does within a second or two. **Clear queue** withdraws every render
still queued, on every card, and leaves the running one to Cancel; the queue
is a count on the page, so queued renders go together rather than one by one.
The time a render has been running is the server's count, carried on by the page
between answers, so a page on another device's clock still counts right.
Whatever the ending, the card is handed back — before the output's file is made,
which is work for the processor that no image job waits for — and whether the
engine stays warm on it follows *Keep the Voice Box's engine warm between
requests* in Settings → Model Chain; Voice Box's own **Keep warm** switch, in the
Configuration stage, can decline a warm stay but never force one against that
setting. A render is named after its
pipeline and its number in it (*Trailer 3*) unless you name it; two renders
queued as one ends can no longer be given the same number. Every take of a
batch is an output with its own number — a batch of four after the third render
is *Trailer 4* to *Trailer 7* — and one named while a batch is still rendering is
numbered after all of its takes. A batch lands as one lane a take, the first
take chosen, and a cancelled batch keeps none of them.

A render can be asked for from another tab. **Send to Voice Box** on a message
in LLM Studio's conversation sends that message's words as the script, with the
Voice Box page's own engine, samples, speakers and configuration as they stand,
and the job joins the card's queue like a press of Render; what the Voice Box
would refuse at its own Render is refused there, in the message's row. Such a
render carries an **origin** — who asked (`llm`), a key for the message and a
label, three short strings, and the engine that answered — on the job and in the
output's record (`render.origin`), and is named *LLM Studio · <the first words>* in the
Outputs list, where it is a lane like any other. The origin is how the asking
tab finds its render again after a reload. The page's script offers the bridge
(`window.mcVoiceBox`: `canRender`, `renderText`, `jobById`, `outputsFor`,
`outputAudioUrl`); nothing in the Voice Box depends on who calls it.

### Where it lives

Under the voice data root, in `voice_box/`: `samples/<id>/` (the sound and its
metadata, its transcript included), `prompts.json`, `configurations/<id>.json`,
`pipelines/<id>.json`, `outputs/<id>/` and `settings.json` (the engine among
them). A sample is always mono 16-bit WAV at 24 kHz, both engines' own rate; an
output is `audio.mp3` at that rate, or `audio.wav` where no MP3 could be made and
for every render made before, beside its `meta.json`. Each engine keeps its
runtime, model, settings and measurements in a tree of its own beside it —
`vibevoice/` and `breeze/`. Nothing is written to Forge's settings store.

### Audio focus

Voice Box and Voice Chat share one rule about the speakers and the microphone,
carried by one event on the page (`mc:audio-focus`): when Voice Box plays or
records, Voice Chat stops speaking and closes any microphone it had open — the
composer's, the flyout's dictation and the clone recorder's — and when Voice Chat
speaks or listens, Voice Box pauses. Neither side needs the other to exist.
LLM Studio's **Play Voice Box** is a third party to the same rule: playing a
render there pauses Voice Box and stops Voice Chat, and either of them pauses
it. Voice Box and LLM Studio yield to any owner that is not themselves; Voice
Chat yields to the two it knows, so an event nobody recognises cannot cut a
reply off.

### The workers

VibeVoice runs in a process of its own, one per card it is used on, started with
`CUDA_VISIBLE_DEVICES` set to that card's UUID and offline (`HF_HUB_OFFLINE`,
`TRANSFORMERS_OFFLINE`), out of a runtime that is its own closure and nobody
else's. Its handshake reports the UUID of the card it actually came up on, and a
worker on any other card is refused rather than used. It loads the model in
bfloat16 with PyTorch's scaled-dot-product attention, sets the diffusion steps,
the solver and the attention each render asks for — the solver is the model's
own scheduler reconfigured, as upstream's demo does it, and the attention one
attribute of the language model's configuration, which transformers 4.51 reads
at every forward pass — and renders a section at a time, each seeded with the
render's seed; a cancel is checked at the top of every generation step. A batch
is one `generate` over the same prompt repeated, and `generate` draws its random
numbers from Torch's global generators in three places — the voice prompt's
encoding, the diffusion head's noise and, when sampling, the token choice — so
for a batch the worker gives each take a generator of its own, seeded with that
take's seed, and draws for it exactly what a render of that seed alone draws.
`tests/test_vibevoice_upstream.py` runs this against upstream's own code, a tiny
VibeVoice on the CPU: a single take through the per-take draws is identical bit
for bit to the plain render, and take *k* of a batch matches the render of seed
+ *k*. A single take keeps the global generators, as it always has, so a seed
recorded before batches existed makes the same render. It answers with each
take's 32-bit float samples. A
section's render slot is free before its reply is written, because the Voice Box
asks for the next section the moment it reads the last one's reply, and a slot
freed a moment later refused it as a second render. The protocol runs on a copy
of the process's standard output taken for it alone; the standard output itself
is pointed at the log, so a line some library prints can never land in the
middle of a frame and cost the worker. What it holds on the card is what the turn
system sees (`resident_bytes`), and *evicting* it means ending the process, so
the card is really free — the CUDA context included — before whoever needed it
goes next. **Unload** on the page does the same by hand, through the turn system,
so a parked image model comes back.

Every render reports the highest memory the card saw; the next request asks for
at least that much (`calibration.json` beside the engine's settings), so the
estimate a turn is checked against — the shard sizes plus a 2 GB working
allowance until then — learns from the machine rather than from a number written
here. The figure kept is one take's: a batch holds the weights once and a
working set per take, so its peak is brought back to one take's before it is
kept, and a batch asks for the weights plus as many working sets as it has
takes. The peak is noted once per render, by the runtime. A render's output
also says when the model stopped at its token budget rather than at the end of
the script, so a truncated render is visible instead of silent: upstream's own
flag for that is never raised by the 7B (its loop ends one step before the check
that would), so a render that used its whole budget without ending on
end-of-speech is what counts as stopped at it.

**Breeze** runs the same way — a process of its own per card, under that card's
UUID, offline, out of its own runtime, its handshake proving the card, ended to
evict it — and differs in what it does with a section. It imports Breeze's own
streaming runtime (never its HTTP server), loads the model in bfloat16 with the
decoders' attention, and renders each line as one call of Breeze's own: the
line's words, the speaker's sample and its transcript, the line's direction or
the slot's, at the configuration's CFG when there is a direction or a
description and at 1 when there is not, seeded with the take's seed. Each
speaker's sample is encoded to codec frames once per render, in memory — no
file is written for a reference — and every call that needs it is handed those
frames. A line longer than one call allows is split at its sentence ends, then
its clauses, then its words, and nothing is dropped or reordered. The cancel
flag is read at every chunk of audio the codec hands back, which is every 80 ms
of speech on the fast path and 160 ms off it, and the progress frames say which
line and take is rendering and how many seconds it has made. The answer is each take's 32-bit float samples,
exactly as VibeVoice's is.

Breeze's **fast path** is a setting of the engine's, **on by default** — the
**Fast path** switch beside Keep warm while Breeze is chosen — not of a
configuration. It replays CUDA graphs for the backbone's decode, the depth
decoder's fifteen steps and the codec, each captured on the first line that
needs its shape after a load (a plain clone and a guided line are two), which
makes that first line slower and every line after it much faster, and it holds
about a gigabyte more of the card while warm, which the turn asks for. Off,
every frame runs the depth decoder and the codec as thousands of eagerly
launched kernels: on an RTX 5090 under Windows a frame took 424 ms, five times
slower than real time, with the card mostly idle. Upstream ties the depth
decoder's and the codec's graphs to compiling them with `torch.compile`, which
needs Triton, and Windows has none; there the worker captures both uncompiled,
as upstream's own batch path does for the depth decoder, and the log says *fast
path (CUDA graphs, no torch.compile)*. A card that will not take the graphs
refuses the render with *turn Fast path off*, and `model_chain.log` says why.
Under **SDPA** it graphs the text encoder too; upstream's text-encoder graph
runs the encoder on SDPA whatever was chosen, so under Flash attention 2 or Eager
the encoder, which runs once a line, runs ungraphed on the choice, and the
attention an output names is the one that ran. A warm worker keeps the path it
loaded with until it leaves the card. Breeze's figures are kept per path, so the
fast path's measurement never inflates an eager render's request. Every
render's line in the log says how long a frame took (*N ms a frame*): a frame is
80 ms of speech, so under 80 ms a frame is faster than real time.

### Installing

Everything is in `voice/managed-vibevoice-models.json`, read the way every other
voice manifest is ("Who vouches for the bytes", above). The runtime closure —
the community `vibevoice` package, `transformers` 4.51.3 and `accelerate` 1.6.0,
which it needs, `diffusers` below the release that needs a newer hub client, and
their dependencies, thirty-one wheels in all — is named, sized and hashed from
pypi.org, wheel by wheel, for Windows with CPython 3.13 and CUDA 12.8; torch
2.8.0 comes from the CUDA 12.8 index, matched by its exact version, and its
digest is checked against what that index publishes. Nothing the worker never
imports is shipped: the demo's Gradio and WebRTC stack, librosa and soundfile
(vibevoice reaches for them only to read and write files, which the worker never
does), torchaudio, and `httpx`, which `diffusers` declares for its pipelines and
which none of the scheduler modules vibevoice imports ever touches.
The 7B weights, from a community mirror, and the Qwen tokenizer it needs are
declared but not hashed: the machine that wrote the manifest could not reach the
hub. Until `tools/pin_vibevoice_models.py` runs on one that can, each file is
checked against the digest its publisher reports at install time and recorded in
the untracked overlay, exactly as for the Voice Pipeline. The shard list is read
from the model's own index at install, so a mirror that ships the weights in a
different number of pieces still installs. Installing from a folder you filled
yourself works for the runtime and the model alike; a model folder without the
tokenizer beside it has the four tokenizer files fetched, or is refused with the
exact folder to fill when the hub cannot be reached.

The installer writes a local `preprocessor_config.json` beside the weights that
points the processor at the tokenizer directory it installed — the community
code picks its tokenizer class by the word *qwen* in that path, and would
otherwise reach for the hub — and keeps the mirror's own copy beside it.

**Breeze** is `voice/managed-breeze-models.json`, written by
`tools/pin_breeze_models.py`, and installs in two parts the same way. The
**runtime** is four things in one virtual environment of its own: the PyPI closure
— `qwen-tts` 0.1.1 (Breeze's audio codec), the `transformers` 4.57.3 and
`accelerate` 1.12.0 it pins, and everything they declare that the worker
reaches, librosa, sox, onnxruntime and einops included because `qwen_tts` imports
them, fifty wheels named, sized and hashed from pypi.org; **torch and torchaudio
2.9.1** from the CUDA 12.8 index, matched by exact version and checked against
the digests the index publishes; the community **Flash attention 2** wheel for
CPython 3.13, torch 2.9.1 and CUDA 12.8 (Wildminder's AI-windows-whl), checked
against the digest its host states; and **Breeze's own code**, which is not a
wheel at all — its repository's files at one commit, each pinned with its
SHA-256 and fetched from GitHub's raw host, put in `runtime/breeze-tts/` with a
`COMMIT` file the worker reports. Demo-only and server-only packages (gradio,
fastapi, uvicorn) are not shipped. Before anything is promoted the worker's
self-test runs in the staged interpreter: it imports torch, torchaudio,
transformers and Breeze's code, then what a load imports — `qwen_tts` with the
native libraries its codec loads (onnxruntime, librosa's numba) and the streaming
codec — so a library that will not load fails the install rather than the first
render; and it **imports Flash attention 2**, recording whether it loads. A
runtime built by an earlier build of this extension — other wheels, another
Flash attention wheel or another Breeze commit — is **stale**, and the page says
so; Install rebuilds it. So is a runtime whose worker later fails an import —
a part removed or damaged on disk, a quarantined library being the usual cause
on Windows: the page says *install the runtime again*, and Install rebuilds it.
A model whose codec does not speak at 24 kHz is refused at its load. The **model** is `BreezeBlue/Breeze-TTS-2`,
listed from the hub's own file tree at the commit `main` names: every file
(except the model card's README and media) with its size and the digest the hub
states — a weight's LFS SHA-256, a small file's git blob id — fetched at that
commit and checked as it lands; a listing without `config.json`, the
`audio_tokenizer/` folder Breeze's loader needs or a weight is refused before a
byte. The first install records the commit and the files in the untracked
overlay, and every later install on the machine is that same commit. If the
publisher puts the model behind its terms, the hub token Voice Chat keeps
(Settings → Voice Chat → Access token, or `HF_TOKEN`) is offered to
huggingface.co only, and a refusal says to accept the terms. Installing from a
folder works for both parts: wheels with a clone or an unpacked archive of
Breeze's repository beside them, any file of Breeze's that is not the pinned
bytes refused; or the model's files, checked against the listing when the hub
can be reached and taken as they are, with their digests recorded, when it
cannot. The install card names the commit of the code and of the model, and the
licence: the weights are for research and non-commercial use only.

### The routes

Under `/model-chain/voice-box`, on the same page token and origin check as Voice
Chat's routes and with the same absence of a sign-in gate: status (the active
engine's, every engine's installation, and whether Whisper can transcribe),
install, settings and the folder dialog; the engine switch (`/engine`, 409 while
anything renders — `/settings` never switches it); samples (a raw WAV upload with
its title in a header), a sample's transcript and its Whisper reading, prompts,
configurations, pipelines; render (with an optional `origin`, kept with the job
and the output), voice design, its take's audio and Keep, jobs and cancel;
outputs, their audio, save and download; and one runtime action. Audio is fetched with
the token and played from memory. A request that is refused says why with the
status that fits — 400 for a bad value, 404 for something no longer there, 409
for something that cannot happen right now, 413 for too large.

## Theme

A theme of this extension's own: the page the Lobe theme drew, without the Lobe
theme. **Off by default.** Turn it on under **Settings → Model Chain: Theme →
Use the Model Chain theme**, then Reload UI; with the Lobe extension still
enabled the theme stands down by itself (the page says `data-mc-theme="lobe"`
on its root and nothing is touched), so turn this on first and disable that
one second.

### What it draws

- **A black page** with calm surfaces: blocks a step above the page, lines a
  step above those, text at 90% white, no shadows but under a dropdown's list.
  By day, the same page in light. The palette is a Gradio theme — the host's
  own mechanism, which every control reads in both modes — so it takes a
  Reload UI to apply, and so does the **Accent colour** (a hex colour; empty is
  white at night and black by day, which is where [A quieter night
  mode](#a-quieter-night-mode) comes in) and the **Typeface** (a Google Fonts
  family name; empty is the system's).
- **The tabs in a 64 px bar** at the top, which stays there while the page
  scrolls. It is Forge's own tab bar, styled in place and never moved, with a
  **title** first (a setting), and last a quick-settings button, a **⋯ menu of
  the tabs the bar has no room for** (the selected one is always shown), a
  light/dark toggle and a button that opens these settings (a swatch book;
  the gear is the Settings tab's). **Tab names** can be left as Forge writes
  them, spaced ("Txt 2 Img"; "LoRA" and "WanGP" stay whole), or **icons**.
- **Icons for tabs** (*Tab names* set to *icons*). Every tab is drawn as an
  icon, with its name on hover, and **every tab stays on the bar**: where
  they do not fit, the bar scrolls sideways under a finger, a touchpad or a
  mouse's wheel, instead of folding tabs under ⋯. The bar is **thinner** in
  this mode, 44 px: its 36 px buttons with 4 px above and below, and
  everything held under the bar (the drawers, the results column's hold)
  follows it. Changing tab never shows a tab's name, not for a frame: Gradio
  makes the pressed tab's button and the one that was selected again on every
  change, and their icons are drawn before the browser paints them, with
  their names given no size even before that. The header's own buttons
  stay at the bar's right edge, over the tabs scrolling under them, and the
  title scrolls away with the tabs. A tab selected from somewhere else —
  Send to img2img, Mini Paint's sends, the settings button — is scrolled
  into view once; a finger that scrolls the bar to look for another tab is
  not undone at the next update. The icons (Lucide's, like the tool
  buttons'): txt2img a **T**, img2img a **picture** (the gallery's Send to
  img2img draws the same), Extras **upscale**, PNG Info a **scan with a
  magnifier**, Checkpoint Merger **two lines merging**, LLM Studio a
  **bot**, Voice Box a **waveform**, Mini Paint a **palette**, Clipboard a
  **clipboard**, WanGP a **clapperboard**, LoRA Details an **open book**
  (by the id it has had since it was carried in here), Settings the **gear**, Extensions a **puzzle piece**. A tab the
  theme has no icon for — another extension's — shows its first two letters
  (ADetailer reads AD). The name stays in each button, at no size, so
  Forge's scripts and Mini Paint's, which find a tab by its text, and a
  screen reader read it as before. While the tabs are icons, a sideways
  swipe that the bar cannot take (past its first tab, say) is not the
  browser's Back: the page holds its root's sideways overscroll at none, as
  the Voice Box does while it is on screen.
- **The bar down one side.** The Forge Assistant's *Transpose View* (its **⋯**
  menu; see *Transpose View* under the Forge Assistant) lays this bar out as a
  48 px strip down the window's left or right side: the tabs as icons whatever
  *Tab names* says, stacked at the strip's foot above the bar's own buttons
  and scrolling from the first where they do not fit, the bar's own buttons at the strip's foot under a line, no title, and
  the page beside it from the window's top. Everything held under the bar
  (the drawers, the results column's hold) starts at the window's top
  instead. It is still Forge's own strip, moved by nothing.
- **The tabs in your order.** While every tab shows — along the top, the
  icons with no scrolling or the names with nothing under the **⋯**; down a
  rail, nothing scrolling — drag a tab along the bar (or, on a rail, up and
  down) and the others make room as it passes them; let go and the order is
  kept in this browser, through a change of tab, a reload and focus mode. A
  press is still a tap until it has moved a few pixels along the bar, a move
  across the bar is the page's (a finger scrolls the page up and down from
  the bar as before), and Escape while dragging puts the order back. A bar
  that scrolls is scrolled, not reordered, and under the names the tabs that
  fold under the **⋯** are the last ones in your order. A tab added since
  takes its place beside the tab before it in Forge's order. Nothing on the
  page is moved — the order is a stylesheet keyed on each tab's panel, so
  Forge's scripts, the keyboard's Tab order and the Forge Assistant's
  workspace list keep Forge's own.
- **Generate under the gallery's buttons, the prompt boxes at the top of the
  settings column** — the split view — in Txt2Img and Img2Img, with the classic
  and the compact prompt-box styles both handled. Generate heads the gallery
  until 2026-11-06; it is now the last thing in the results panel's kept part —
  the progress bar while a run goes, the gallery, its buttons, then Generate —
  where a thumb reaches it on a phone, and the Forge Assistant's fill keeps all
  of them in view together. Forge's own mobile script moves Generate on a
  resize; the theme puts it back under the buttons on the next frame. The results column stays where it
  rests while the settings scroll, a margin under the bar at least (the one
  scroller, below, says how). Generate is 44 px tall (Forge gives
  it a 4.5 em floor), the frames Gradio draws around every tab panel, one
  inside the other around the generation UI, are gone, and the page's own
  padding — Gradio's 16 px above and below and 32 px at the sides — is the
  8 px the Forge Assistant's focus mode insets a workspace by, so the content
  meets the window outside focus mode as it does inside it, and the bar's
  ground reaches the window's edges through that padding. Interrupt and
  Skip, which Forge draws as light grey
  blocks over Generate's place, are the secondary surface with a line,
  Interrupt's tinted with the cancel colour: no bright spots. The gallery
  fills its container, as the Lobe page drew it, so a `user.css` that sizes
  the container against the window gets a gallery that size, and the Forge
  Assistant's fitted results column, which reads the gap between the gallery
  and its buttons as the one space it spaces everything by, reads the real
  gap. With the assistant on the page, then, Generate, the progress bar, the
  gallery and its buttons fit the view under the bar without a scroll, the
  gallery as tall as that leaves, and what follows the buttons scrolls; the
  results column is held where it rests while the settings scroll, and under
  the assistant's focus mode, where the workspace is its own scroller under
  the bar the assistant keeps (or the whole window, with that bar hidden), it
  is held at the workspace's padding instead, so the fitted gallery stays
  whole there too.
- **One scroller for the page: the settings first, then the results** (a
  setting, on). Asked for: "the entire page takes one scroll action ... first
  move the left column until I reach bottom, then the right column until I
  reach bottom ... both columns should never move at the same time ... the
  generation button stays locked in position as I scroll through the left
  column". The page's own scroller is the one control -- a wheel, a finger,
  the scrollbar and the keyboard all drive it -- and it spends the movement
  on the settings column first, down to its end, with Generate, the gallery
  and its buttons locked where they rest; then on the results column, down
  to the generation details, with the settings held at their end. Never
  both at once, and no stretch where nothing moves. Nothing moves the page
  by the scroll: both columns are held by sticky positioning from two measured
  numbers -- the settings column is held once its bottom edge meets the
  view's (a sticky offset of the view's height less its own), and the row is
  given the least height the two phases need (the settings column's plus
  the results' part under the view), so the results column, which a sticky
  rule never lets out of its row, is released exactly when the settings
  end. Before this the row was as tall as the taller column: the results
  held only while the settings were the taller, both moved together over
  the infotext's height at the end, with few settings open or a long
  infotext Generate scrolled off with the page, and a column resting lower
  than the bar's margin crept up to it first. The same two phases under the
  Forge Assistant's focus mode, where the workspace is the scroller. With
  the settings column docked in the assistant's panel the column is out of
  the row and scrolls inside the panel, which contains its own scrolling,
  and the page scrolls the results alone; stacked on a phone, the page
  scrolls as it does. A gesture that starts inside something with a
  scroller of its own -- the gallery's grid view, a prompt box, a list --
  stays on that thing until its end, as browsers do. **A flick's momentum
  stops at the boundary between the two phases, like an edge** ("if I flick
  scroll to reach the bottom of column one, I do not want it to continue
  momentum into column two"): a fling that would carry from the settings
  into the results ends where the settings end, and one that would carry
  from the results back into the settings ends there too; from that
  position the next gesture goes either way. A finger still on the screen
  is a drag and crosses as it likes; the wheel and the keyboard are not
  momentum and are never stopped. A fling is the browser's own scrolling
  after the finger has lifted, so for the fling's time the page is given an
  edge there -- downward the scroller's range is cut to end at the boundary
  (Gradio's container clipped by the difference; under focus mode the
  element under the workspace), upward a fling read crossing it is put back
  and the scroller held for the moment, which ends the fling -- and the
  page is whole again the moment the scroll ends. Measured in Chromium with
  flings synthesized from a finger's movements; not run on a Gecko build.
  The generation details
  of the picture in view are a whole settings column away; a **Details**
  button at the end of the gallery's button row that jumped there and back
  was built with the one scroller and removed at the user's word ("I don't
  need this scroll jump button"), so the gallery's button row is Forge's
  own. Off, the split view's hold alone: the results column held a
  margin under the bar while the row is taller than it. The hold is written
  by id as well as by attribute: Forge Neo's own stylesheet makes
  `#txt2img_results` and `#img2img_results` sticky half an em from the
  window's top, an id outranks any attribute selector, and on the user's
  page that rule had been holding the column under the header, Generate cut
  off, all along; and the row's least height goes on its grid track too, so
  Forge's divider between the columns, as tall as the track, runs to the
  row's end through the second phase. The page never widens past the window
  under the theme: Gradio's container is clipped sideways (Forge makes its
  overflow visible for the sticky columns and the dropdown lists; the clip
  on one axis keeps both), because a phone's browser widens its layout
  viewport -- what sticky and fixed boxes are held against, and what the
  page can be zoomed out to -- to a page wider than the window, and the
  columns were then held against that instead of the screen, with the
  gallery filled to the zoomed-out glass. The measure is taken again on a
  pinch, when the page is shown again and when the browser's full screen
  comes or goes, and a view with no room -- a scroller with no height for
  the moment -- holds nothing until there is room.
- **A generation without the Interrupt and Skip row.** While Forge's progress
  bar runs, the row is not drawn: the bar is the results panel's first thing,
  14 px tall with its line of text at 11 px, and the Forge Assistant's fitted
  column keeps the room its Ooze bubbles rise into clear of the header (Forge
  draws the bar 14 px above the panel, where this header covered its top and
  every bubble). The bar and its ooze take about a fifth less than the bar
  and the row did, and the gallery has the rest. Interrupt and Skip are still
  there: Forge's own **Escape** interrupts, **Alt+Enter** skips and
  **Ctrl+Enter** interrupts and starts again, and a **press on the bar** (or
  in the ooze above it) brings the row back for the rest of the run, another
  press puts it away. The next run starts without it. With Forge's "Show
  progressbar" off there is no bar to show, so the row stays. The completion
  flash, where it is on, shows at the panel's top without taking room.
- **The page's text size everywhere.** Gradio sets its body text size on its
  container alone, so the Forge Assistant's panel and launcher, which live on
  the page's body, and this theme's own drawers were drawn at the browser's
  16 px, a seventh larger than the page. The theme gives the body the page's
  size, as the Lobe page did, and keeps its own spacing a notch tighter
  (12 px boxes, 8 px between the prompt boxes).
- **Quick settings in a drawer** on the left, under the bar: *off* leaves the
  checkpoint row where Forge draws it; *collapsed* moves it into the drawer,
  opened from the header; *open* opens it at every load. The drawer remembers
  whether you left it open, per browser, Escape closes it, and its width is a
  setting. **A tap outside it closes it** too ("i want it to close when i tap
  outside of it"), and it is remembered closed, as with Escape: a click a
  mouse or a finger makes outside the drawer, with the pointer about where it
  went down. A scroll or a pinch makes no such click and leaves it open; so
  does a press that began in the drawer and was let go past its edge (a
  slider dragged out of it), a drag across the page, a key that clicks a
  button, and the page's own scripted clicks. A dropdown's list in the drawer
  is the drawer's, wherever on the screen it opens. The header's button still
  toggles it. The tap is heard on its way down, before anything can stop it
  (the Gallery Quadrant stops a tap on the gallery), and nothing is taken
  from it: what it landed on still gets it.
- **The extra-network pages beside the generation UI**: Textual Inversion,
  Checkpoints, LoRA and the rest, which Forge draws as tabs beside Generation
  so that a page shows in its place, show beside it instead -- one page at a
  time, under a head of the theme's own with the page's own search, sort and
  refresh, opened from the header. Two layouts, a setting: a **drawer** over
  the right edge of the page, or a **column** that puts the pages beside the
  generation UI and takes its width from the results column (what the Lobe
  theme's fixed sidebar did; its `extraNetworkFixedMode` is read on the next
  import). Either way the head's left edge **drags to a width** between the
  setting's bounds (the arrow keys move it too, with the edge focused), and
  that width is remembered per browser until the width setting changes,
  which then wins. *off* leaves the pages as Forge's tabs; *collapsed* and
  *open* say how the drawer starts, and it remembers whether you left it
  open; Escape and its close button close it.
  **The pages are Forge's own, in place**: nothing is moved but the controls
  strip Forge builds, and that only within Forge's own tabs element, which
  the head joins as one more child -- because Forge's live search filters the
  cards it finds under `#<tab>_extra_tabs`, and a page moved out of there
  (the first build) was a page whose search filtered nothing. A card's press
  writes into the prompt as it always did, and search, sort and refresh are
  Forge's, untouched. The head sits before the pages in the document, where
  Forge's own strip sat: Forge renders each page twice and keeps a hidden
  copy of its controls inside it, and its sort reads the pressed sort button
  as the first one in the document, so a head after the pages (the build
  before) made every sort button do nothing. A page shown in the drawer is
  sorted as Forge's settings say, once each time its cards are rendered:
  Forge does that when its own tab is selected, which the drawer never
  selects. Each generation tab has a drawer of its own, which
  goes with the tab: Txt2Img's pages on Txt2Img, Img2Img's on Img2Img,
  nothing on any other tab (the header's button is disabled there), and
  back on a generation tab it is as it was; under the assistant's focus mode,
  with the bar it keeps shown or peeking, the header's button opens it over
  the workspace's right edge from the bar's bottom, in either layout, and with
  that bar hidden it stays out of the workspace -- unless you open it while
  the bar is peeking: then it keeps the bar, and itself, until you close it.
  In focus mode the column layout is the drawer, exactly as the drawer layout
  draws it -- its width, its page scrolling under its head to the window's
  bottom, a phone's whole width -- and a column left open on the page is the
  drawer when focus comes on and a column again when it goes (until
  2026-11-14 the column's page in focus mode was as tall as its cards, so it
  did not scroll, and lay over its own head; and a drawer opened from the
  peeking bar hung from the window's top, its title and close under the
  bar). A page is taken only once Forge's script has wired it (it
  does so after the page's HTML arrives, later than the page's load), and is
  drawn at the drawer's density: the search box on a row of its own, as tall
  as a button, its magnifier in its left padding and centred (Forge draws the
  glyph loose beside the box on a line taller than its own), a row's space
  under it, then the sort buttons, the direction, the tree view and refresh
  on one row (Forge's spacers between the groups are gone and its icons are
  20 px, which is what had rolled the last two onto a third row; in a drawer
  narrower than 300 px the *Sort:* label goes too, because the row has no
  room for it beside the seven buttons, which say what they do as tooltips),
  the directories as small buttons, a card's name at 11 px over its picture,
  where Forge's page, laid out for the window's width, has them at a size
  that fills a drawer with buttons and names.
- **Cards per row, and their names on or off**, from a row of the drawer's
  head over the cards ("the same thing for extra networks" as the Clipboard's
  pictures per row, "so that the grid can better evenly distribute"; "the
  ability to show hide titles"). Forge lays the cards out at one size, which
  left a strip of empty grid at the end of nearly every row; in the drawer
  they are a grid of as many equal columns as the **slider** says, each card
  as wide as its column and half as tall again, so every row is filled to
  the pixel at every count. The slider offers the counts whose cards come out
  between 60 and 320 px at the cards' width, with the count beside it, and
  they move with that width: the drawer's edge, the window, Forge's tree view
  beside the cards. A browser starts at the count whose cards come nearest
  the **card size** setting and follows the width while it is there; a count
  you choose is kept per browser, through a resize within what the width
  allows (narrower than that, it is held to what fits and comes back when
  there is room), until the card size setting changes, which then wins -- as
  with the drawer's width. The drawer's page keeps its scroll bar's room
  whether one is drawn or not, so the row does not change width as cards
  come and go under a search. The **names button** beside it shows or hides
  the band Forge draws over the bottom of each card's picture, the name and
  the description in it, leaving the picture alone; Forge's search still
  finds a card by its name. Both are the drawer's: every page in it, both
  generation tabs' drawers, remembered per browser. With the names hidden, the
  card under the mouse shows its own (a finger's tap does not: only a pointer
  that can hover reveals one).
- **What the prompt already has is dimmed.** A card whose tag is already in
  the tab's **Prompt** -- or, on Txt2Img, in either **Literal** box, the boxes
  the LoRA viewer reads -- takes a slightly transparent dark overlay over its
  picture, its name still drawn over it. A card counts as in the prompt when
  its type and name are there, whatever the weight (`<lora:name:0.6>`, a
  second weight, or none), the same test Forge's own click uses to take the tag
  out again; `<lyco:...>` is a LoRA, as Forge loads it. The marks follow what you
  type, a card you press, and a prompt the page writes for you (a picture's
  settings pasted, a style applied) at the page's next update.
- **Extra networks newest created first.** At the first start with this
  build, Forge's own *Default sorting method* and *Default sorting order* for
  Extra Networks cards (Settings, Extra Networks) are set to *Date Created*
  and *Descending*, if both were still at Forge's defaults (*Path*,
  *Ascending*): a choice made there before stands, one made there afterwards
  is never undone, and a hidden record makes it happen once. It happens with
  the theme on or off. *Date created* means the file's creation time
  wherever the system keeps one (Windows, macOS): Forge, like A1111, filed a
  file's modification time under it and the creation time under *date
  modified*, so a LoRA copied in from another drive sorted among the oldest.
  Where no creation time is kept (Linux), Forge's keys stand.
- **A card's metadata editor as a dialog.** Forge's popup is the window: a
  backdrop with a 56 em box inside it, which on a window not much wider runs
  past the 90% it is capped to and sits off centre, with no scrolling of its
  own, so a tall one scrolls the whole popup; its name at 18 pt, its fields
  at Gradio's prose padding and gaps. Under the theme it is a dialog: centred,
  24 px inside the window both ways, no wider than the window, scrolling
  inside its box when it is taller, the name at 16 px, the file's details in
  a tight table and the fields at the theme's gaps. Only the box changes;
  the editor is Forge's.
- **Generation info as a panel**: the parameters Forge writes under the
  gallery, drawn as the prompt and the negative prompt in blocks with a copy
  button each, and every setting as a chip, with a button that copies the
  whole text. Forge's own paragraph stays in the page, out of view, for the
  buttons that read it -- its one line clipped `!important`, because Gradio
  writes every block's overflow inline and the paragraph had been widening
  the page by the infotext's length (a scrollbar on a desktop; on a phone
  the page zoomed out to it). Off leaves Forge's text.
- **Resizable prompt boxes**, in the monospace face, with the token counter as
  a pill on the corner.
- **Drawn icons** on the tool buttons — paste, clear, styles, refresh, the
  seed buttons, folder, save, the send-to buttons — in place of their emoji.
  Only a button whose *whole* text is one of those emoji is touched, never a
  span and never a word; the icons are Lucide's (ISC licence, the notice is in
  the script).
- **A section's whole title row, to a finger.** On Txt2Img and Img2Img the
  whole row inside an accordion's border works it, 48 px tall, where only the
  strip the words are on did. A section that can be off — Hires. fix, MOSS
  Ref Fast, ImageStitch — has two controls on its row: the **switch** at the
  left end, the row's full height and 64 px wide, turns it on or off, and
  **the rest of the row** opens or closes it. Neither does the other's work:
  opening a section no longer switches it on, closing it no longer switches
  it off, and a pasted picture that uses it sets the switch and leaves the
  section open or shut as it was. Turning the theme off puts Forge's rows
  back at once, but the two stay apart until the page is loaded again.
- **Ask before leaving the page**, off by default.

Both drawers live inside Forge's own `<gradio-app>` element, where Forge's
scripts (and this one) look things up: a drawer outside it would put the
quick settings and the extra-network pages out of their reach.

Every switch but the palette is read live: turn one off and its element goes
back where Forge had it, with nothing left behind; turn the whole theme off
and the page is Forge's again without a reload. A page that was themed
yesterday is themed before the host has said it is loaded, from what the
browser remembered.

### Applied again, quietly

The theme applies itself again after every update of the page and writes only
what changed: the same title is not written again, a class already on a button
is not put on again, the **⋯** menu is rebuilt only when the tabs it holds
or their names change, a tab's icon is drawn once and its label written only
when its name changes, the one scroller's numbers are written only when they
change. That is not tidiness. Forge answers any change to the
page's contents with another round of every extension's after-update callbacks
a quarter of a second later, so a theme that rewrote its title on every apply
kept the page updating for as long as it was open, on every tab (the first
build did; the Forge Assistant's *page that never settles* line is how such a
loop shows itself now).

### Moving over from the Lobe theme

On the first start after the update the extension reads your own
`lobe_theme_config.json` from the Lobe extension's folder, once, and starts
its switches where yours were: the split view, the quick settings drawer and
its width, the extra-network drawer, its width and its card size, the
generation-info panel, the prompt boxes, the icons, the footer, the
confirmation, a custom title and a named primary colour. A switch you have
already set here is yours and is not overwritten; the file is never written
to; the record of what was read, kept and ignored is in a hidden setting, with
the file itself, so a build that learns to use more of it (the drawer and the
panel came one round after the first import) reads the record again rather
than the file. Then: turn the theme on, Reload UI, disable
`sd-webui-lobe-theme` under Extensions, restart. Mini Paint NEO needs nothing:
it reads the page's variables and the dark class, and both are there.

Not built: Lobe's prompt editor and highlighter, its translations, its
background glow, its logo, and its floating (as against fixed) panels.

The reasoning, the review of the Lobe repository it came from and the
licence question that decided the approach are in
[`docs/24-lobe-theme-host.md`](docs/24-lobe-theme-host.md).

## Gallery Quadrant

Five tap zones over the gallery's preview, carried in from the user's own
`sd-gallery-quadrant` extension (2026-10-17) so that one extension is installed
instead of two. **On by default**, under **Settings → Model Chain: Gallery
Quadrant**; it needs the lightbox off (Settings → Gallery → the full-page image
viewer, `js_modal_lightbox`), as the standalone did. The zones:

```
┌───────────┬───────────┬───────────┐
│⬇ Download │  ✕ Unfocus│  💾 Save  │
├─────────────────┬─────────────────┤
│     ◀ Prev      │      Next ▶     │
└─────────────────┴─────────────────┘
```

- **Top-left** saves the picture: to the browser's downloads, as before, or to
  **a folder on this machine**. The second setting chooses between the two and
  the third names the folder (an absolute path, or one relative to the WebUI's
  data directory; made if it is missing). The WebUI itself writes the copy,
  under the picture's own name and never over another file: the same picture
  saved twice is one file, a different picture of the same name gets a number.
  The zone says `⬇ Folder` while the folder is chosen. A tap shows nothing
  but the zone's own flash, as the top-right zone's Save does; a save the
  WebUI refused (no folder set, a picture outside Forge's output folders, a
  folder that cannot be made) tints the zone red for a moment, with the
  reason on the browser's console.
- **Top-middle** leaves the preview (Gradio's own Clear).
- **Top-right** is Forge's own Save, the one under the gallery (a copy into
  `outdir_save`).
- **Bottom-left** and **bottom-right** are previous and next.

The titles flash for half a second when the pointer enters the preview, the
zone under the pointer darkens for a quarter of one, and Gradio's own download
and clear icons over the picture are hidden. The overlay covers the whole
preview, thumbnail strip included, as the standalone drew it; the clicks are
read against the picture itself.

**The zones are always the whole preview**, however wide it is. From
2026-12-01 a wide preview with a mouse (the gallery alone across the window,
its settings column in the Forge Assistant's panel) had them as a pad 240 px
wide at one side of the picture, dragged or clicked to the other side by a
grip, with a Settings switch, *On a wide gallery with a mouse, the zones as a
pad at one side*. That was taken out on 2026-12-21 at the user's word ("every
time I'm in full screen, the button should be in full screen. There should be
no ability to drag a smaller touch area"): there is no pad, no grip and no
switch. A value Forge kept for the switch, and the side the browser kept, are
read by nothing. Conversation+'s full-screen view had the same pad and lost it
the same day ([docs/28 §95](docs/28-conversation-plus.md)).

The script, the stylesheet section and the markers it leaves are the
standalone's own, so a page with that extension still enabled draws one overlay
and takes one action: whichever script reaches a gallery first marks it and the
other skips it. Disable the standalone once this is on; its own setting (under
Settings → Gallery) is not read here.

The copy is made by `POST /model-chain/gallery-quadrant/save` with the preview's
`src`, a Gradio file URL. The route takes only an existing file under one of
Forge's output folders (every `outdir_*` setting) or Gradio's temporary folder,
and only a request from this WebUI's own page. The copy is a byte copy
(`shutil.copy2`), so the picture's PNG info travels with it. FastAPI reads the
handler's `request: Request` annotation as a string (the module uses postponed
annotations) and resolves it against the module's globals, so `Request` is
imported at the top of `mc_gallery_quadrant.py`: imported inside `install()`,
it resolved to nothing, FastAPI read `request` as a required query parameter,
and every save answered HTTP 422.

## LoRA Details

What a LoRA is, from inside its card: the user's own
`SD-ForgeNeo-ExtendedLoraDetails` extension, carried in (2026-10-23) so that one
extension is installed instead of two. A CSV library of what Civitai says about
each LoRA — its name, version, base model and creator, its trigger words, its
description and version notes, its gallery prompts and the images behind them —
a fetch that fills the library, and Forge's own LoRA dialog redrawn to show all
of it beside Forge's fields, **the width of the window**. On by default, under
**Settings → Model Chain: LoRA Details**; its own tab, **LoRA Details**, holds
the library, the fetch, the folders per UI Preset, the **Mix** page that makes
one LoRA out of two, and the jobs.
`docs/26-lora-details.md` is the record of the design.

### The dialog

A LoRA card's *edit metadata* dialog opens as it always did and is laid out
again: a head row, three columns, Forge's buttons last. Nothing of Forge's is
rebuilt — its components are moved, so every field saves as before.

- **The head row.** Forge's name for the card; then what Civitai calls it, with
  its version, base model and creator as pills, **Open on Civitai**, and how the
  row was found ("Matched by SHA256 in civitai-moss.csv (row 2)"). A LoRA the
  library has nothing for says so here instead.
- **File.** Forge's preview (gone when there is none), its table of the file's
  fields, and every field you edit, in Forge's order: Description, Preset, the
  training tags, Activation Text, Preferred Weight, Negative Prompt, Random
  Prompt, Notes.
- **Civitai.** The facts (version, base model, creator, the model and version
  ids, the architecture read from the file's own tensor names, the SHA256 and
  Forge's hash); the trigger words as chips — a click puts the word into the
  Activation Text or takes it out again, and a lit chip is one that is in it;
  **Copy all**, **Use** (the whole list as the activation text) and **Append**
  (only the missing words); the description and the version notes, long ones
  folded with **Show more**; the negative prompt with **Copy** and **Append to
  negative**; and, folded away, **All fields** of the row and the **Raw CSV
  row**. For a LoRA the library has nothing for, **Fetch from Civitai** looks
  up the LoRAs in its folder the library does not have yet, in the background;
  for one Civitai had nothing for last time, **Retry on Civitai**. A LoRA's
  **First image** heads the column when it came without a prompt, so the
  gallery prompts cannot show it (once a fetch has downloaded it, the picture;
  until then, where it is to come from). A LoRA the **Mix** page made says
  **Mixed from** with its two LoRAs and their strengths, and is offered no
  Civitai fetch: Civitai has nothing for it.
- **Gallery prompts** — only when there are any. A selector with ‹ › through
  every prompt (a MOSS-Image layout prompt is named by its caption); the
  selected prompt large beside its image, with **Download this image**,
  **Download all images**, **Append to prompt** and **Replace prompt** (which
  closes the dialog); and every prompt as a card with its thumbnail or a
  **Download image** button, **Copy**, **Append**, **Replace**, and the
  card's number to open it above.
- **Cancel**, **Replace preview** and **Save**, across the width.

The three columns are 3 : 4 : 6 of the width and wrap one under the other when
the window is too narrow for them. With the theme on or off alike; the
checkpoint and embedding dialogs are not touched. If the dialog cannot be laid
out — another extension changed what Forge draws — Forge's dialog is left as it
was, with the details under the notes, and the console says so. **Draw a LoRA
card's details dialog the width of the window** (default on) turns the whole
thing off; it needs a Reload UI.

### The library

CSV files in `library/` under the data root (below), or wherever **Library
directory** points; every CSV in the folder, recursively, read on first use and
re-read when one changes. A LoRA is matched to a row by its SHA256 first,
computed when the dialog opens unless **Compute a missing SHA256 when the dialog
opens** is off (then **Precompute hashes** on the tab does it ahead of time, and
Forge's own short hash is tried); then by its path relative to a LoRA folder,
its file name, its name without the extension. Rows from several CSVs for one
LoRA are pooled. Column names are forgiving: `sha256` or `SHA-256`, `Model
Name` or `civitai_model_name`, `prompt_1` or `positive_prompt_1`, and so on;
a column this does not know is kept and shown under **All fields**. Add a CSV
on the tab's **Library** page (drop it in, reload the folder, remove one), from
the uploader in **Settings**, or by writing it into the folder.

### The Civitai fetch

The tab's **Fetch from Civitai** page: the folder to scan (the last one scanned
is remembered), **Include subfolders**, the CSV's name, **Only fetch LoRAs the
library does not already have**, **Keep rows already in the target CSV**,
**Also retry LoRAs Civitai could not resolve last time**, **Fetch model
descriptions**, **Fill in text details missing from rows already in the
library**, the base-model gate (**Only accept these base models**, several
comma-separated; **Require an explicit base-model label**), the API key, the
gallery images inspected per version, the delay and the timeout. **Start fetch**
queues a job, which ends by downloading **each LoRA's first image** — the one
Civitai shows first for the version, whether or not it has a prompt — for every
row the CSV holds, the ones a refresh skipped included, so a library fetched
before this came gets its first images on its next fetch (**Download each
LoRA's first gallery image after a fetch**, on). One picture reaches a fetch
twice — in the version's showcase and from its gallery — and the two copies are
one record, each filling in what the other lacks, so the first image keeps its
prompt when Civitai has one for it; until 2026-11-14 the copy without the
generation data won, and the first image was then left out of the library
altogether. **Cancel running job** stops it; **Cancel running job** stops it; the **Jobs** page shows each
job's progress, log and outcome. Every file is hashed and looked up by hash;
a version whose own file hashes disagree with the file is refused; a MOSS-Image
LoRA is recognised by its tensor names (`layers.N.proj.ffn_up_gate`,
`ffn_down`), which count as an explicit label; a layout prompt from a MOSS-Image
gallery is kept exactly as Forge compiles it. Descriptions are stored as text.
The key Civitai last accepted is remembered in `last_used.json` (owner-only)
and offered next time; **Remember the Civitai API key that last worked** off
forgets it. `tools/civitai_lora_csv.py` runs the same fetch from a terminal.

### Gallery images

Downloaded into one flat folder, `images/` under the data root or **Folder for
downloaded gallery images**, as `civitai-<id>.<ext>`; whether an image is there
is read from disk, so one you delete is offered again. Thumbnails for the cards
are made once, under `cache/thumbs`. The size cap and the timeout are settings;
the tab's **Images** page counts them, **Download every LoRA's first image**
fetches the first image of every LoRA in the library that the folder does not
hold yet, and the folder is emptied after a confirmation. The LoRA viewer takes
a LoRA's first image for its picture when its card has none.

### Mixing two LoRAs

The tab's **Mix** page makes one new LoRA file out of two: **First LoRA** and
**Second LoRA**, each typed to filter Forge's LoRAs by where they are under the
LoRA folder, each with its **Strength** (−5 to 5); **Into folder**, the LoRA
folder or any folder under it, which starts empty every time the page loads and
again after every mix, so it is chosen for each one; and **Name**, which shows
`mix_<first>_<second>` once both are chosen and is used when left empty. **Mix**
runs in the background (the **Jobs** page shows it too); **↻** reads the LoRA
folders again.

- **Exact.** The new LoRA changes the model by exactly what the two would
  together at those strengths: the two LoRAs' ranks side by side, nothing
  approximated. Its rank is the two ranks together, its size about theirs
  together. A layer both change with different sizes means they were made for
  different models, and the mix is refused, naming the layer. So are DoRA,
  LoHa, LoKr, OFT and GLoRA LoRAs, which cannot be mixed exactly, and a file
  that is not safetensors.
- **One layer, however it is spelled.** One trainer writes
  `lora_unet_layers_0_attn_qkv`, another `diffusion_model.layers.0.attn.qkv`;
  Forge reads both as one layer, so the mix writes it once.
- **Never over a file.** A name already in the folder, whatever its case, or
  one Forge already knows a LoRA by, is refused before anything is read.
- **Remembered.** Each mix is listed under **Mixes made here** (what from, at
  which strengths, its rank and size, when, and its picture), carries what it
  was made from in its own file, and gets a description in Forge's user
  metadata, with both LoRAs' activation texts.
- **A placeholder picture** — the two LoRAs as two discs, each as large as its
  strength, under the new name — until you set one with **Replace preview** in
  its card's dialog, which writes over it; one of yours put beside it any other
  way replaces it too.

### Folders per UI Preset

The tab's **Preset folders** page: pick the UI Preset (on Forge Neo 2.34 and
newer, the kind of model it is for: folders assigned to `krea` are those of
every Krea preset, `Krea-2-Turbo` among them), then for each network
type (LoRA, Checkpoints, Textual Inversion, whatever is registered) the
**Folders shown for this preset** and which of them **include their
subfolders**; **Apply to the network browsers** rebuilds them. With folders
assigned, that preset's browsers list only the networks in them and a search
cannot surface the others; the folder buttons above the cards keep only the
assigned folders (**Also hide the folder buttons of folders that are not
assigned**); switching preset rebuilds the browsers (**Rebuild the network
browsers when the UI Preset changes**); a preset with nothing assigned shows
everything unless **Show nothing when the active preset has no folders
assigned** is on; and Forge's own Checkpoint quick setting can follow the
Checkpoints assignment (**Also narrow Forge's own Checkpoint quick setting**,
off by default; the loaded checkpoint always stays listed). The assignments are
`preset_folders.json` under the data root, so a settings reset leaves them.

### The folder row

The drawer's **show / hide folders** (Forge's Tree View button) works again
under the theme: the theme drew the row of folder buttons with a rule that
outranked Forge's hiding one, so the button changed the pane and nothing
changed on screen. And **Show only top-level folders in the folder buttons**
(default on) keeps the row to the folders directly under a LoRA directory — a
button for `SDXL`, none for `SDXL/LIGHTING`; pressing `SDXL` still lists the
subfolders' LoRAs, because the button searches by path. Off draws every
folder's button, as Forge does.

### Coming from the standalone extension

The first start brings the standalone's files and settings over, once: its
`library/`, `images/`, `preset_folders.json`, `last_used.json` and hash cache
into the data root where nothing of the name is there yet (a file already
here is never overwritten), and each `eld_*` setting into its
`model_chain_lora_*` where the setting here is still at its default. The
record goes into a hidden option, and the console says how many files and
settings came over and that the extension can be uninstalled. Its folder is
left as it is: uninstall it, or disable it under **Extensions** — while it is
installed its own panel and folder filter run beside these, and the console
says so at every start. Three of its settings have no counterpart, because
the panel they described is gone: the panel opened by default, opened on a
match, or drawn above Forge's fields.

### Settings

**Model Chain: LoRA Details** — **Draw a LoRA card's details dialog the width
of the window** (on), **Library directory**, **Add a CSV to the library** (the
uploader, with the library's status), **Match a LoRA to its CSV row by SHA256
first** (on), **Compute a missing SHA256 when the dialog opens** (on), **Prompt
cards drawn in the dialog** (50), **Characters of each prompt shown in the
selector** (90), **Folder for downloaded gallery images**, **Largest gallery
image to download** (32 MB), **Gallery image download timeout** (30 s).

**Model Chain: Civitai fetch** — **Civitai API key**, **Remember the Civitai
API key that last worked** (on), **Open the fetch tab on the folder that was
scanned last** (on), **Fetch the model description** (on), **On a refresh, fill
in text details missing from LoRAs already in the library** (on), **On a
refresh, look up LoRAs Civitai had nothing for last time** (off), **Minimum
delay between Civitai requests** (0.15 s), **Civitai request timeout** (30 s),
**Gallery images inspected per version** (0 = all), **Download each LoRA's first
gallery image after a fetch** (on), **Only accept these base models**,
**Require an explicit base-model label** (off).

**Model Chain: Extra networks** — **Filter the extra-network browsers by the
folders assigned to the active UI Preset** (on), **Also hide the folder buttons
of folders that are not assigned** (on), **Show only top-level folders in the
folder buttons** (on), **Also narrow Forge's own Checkpoint quick setting to
the assigned folders** (off), **Show nothing when the active preset has no
folders assigned for a network type** (off), **Rebuild the network browsers
when the UI Preset changes** (on).

### Where things are

```
<WebUI data>/model_chain_lora/
    library/               the CSV files            (Library directory)
    images/                downloaded gallery images (Folder for downloaded gallery images)
    cache/hashes.json      SHA256 and AddNet hashes, by file
    cache/thumbs/          the cards' thumbnails
    preset_folders.json    folder assignments per UI Preset
    last_used.json         the key and folder of the last fetch, owner-only
    mixes.json             the mixes made on the Mix page
```

## The pop-over and the gear

Every large editor here is one pop-over (`javascript/mc_sheet.js`): 90% of the
window with the page dimmed round its edge, sized to what the screen shows (a
phone's keyboard makes it shorter, so its buttons stay above the keyboard), the
cursor in its box. A second one opens over the first a little smaller, so the
first shows round it; Escape, a tap on the dimmed edge and the cross are the top
one's, and so are Tab (it goes round inside it) and Ctrl+Enter — which over
Forge would otherwise press Generate behind it. The Forge Assistant's panel stays
where it is under one.

Four things are drawn on it: the gear's editor, below; the writers' system
prompt editor (*The writers' instructions are kept here*, above); a character's
system prompt editor (*The system prompt editor*, above); and Mini Paint NEO's
Send to WanGP prompt editor, with its own **Enhance**.

**The gear.** Txt2Img's and Img2Img's **Prompt** and **Negative prompt** have a
small gear in their top right corner, clear of Forge's token counter and of the
box's scroll bar, with room kept so no word sits under it. It opens the box's
text in the pop-over; **Done** (or Escape, or the edge, or the cross) writes it
back as typing would, **Cancel** leaves the box as it was. A tap into the box
itself types there, as it always did. The gear works where the box is: on the
page, or in the Forge Assistant's panel with the settings column docked.

**Text size.** The prompt editor has a slider between a small and a large **A**
at the start of its bottom row (since 2026-12-01): it sizes the text in the box,
and an Enhance result beside it, from 12 to 40 pixels, and nothing else in the
pop-over. Your browser keeps the size for that view: the gear's four boxes share
one, and Mini Paint NEO's Send to WanGP editor keeps its own. Until you move it
the box has the pop-over's own size (15 pixels, 16 on a touch screen), which the
slider shows. The system prompt editors have no slider.

## LoRA Viewer

Every LoRA in the prompt, with its picture, its trigger words and a slider for
its weight, behind one button named **Lora Viewer**: a row of its own as wide as
the Prompt, on the line directly under the Prompt on Txt2Img and Img2Img, with
the Negative Prompt and the two Literal boxes each on its own line below it
(since 2026-11-23; from 2026-11-06 it was meant to sit under the Negative
Prompt and on a real page stood beside it, and before that it was the upright
sliders after Forge's Apply Styles, at the top of the tool row and out of a
thumb's reach on a phone). Pressed, it covers
the page under the tab bar — or beside it, when the Forge Assistant's
*Transpose View* has put the bar down one side — (centred, and no wider than
880 px, on a wide screen) with one thin row for each `<lora:…>` or `<lyco:…>` tag in the Prompt
and, on Txt2Img, the two Literal boxes, in the order they are on screen:

- **The picture** is the LoRA's own card picture from Forge's LoRA browser;
  without one, the first Civitai example picture LoRA Details has downloaded;
  without either, its initials. Round corners, 44 px. **A press on it opens
  the LoRA's description** — Forge's own editor for its card, the one the
  LoRA browser's edit button opens, with its description, notes, activation
  text, Preferred weight and LoRA Details' library rows (a small ⓘ in the
  picture's corner says it can). The viewer steps aside while it is open,
  keeping every change made in it, and comes back when the editor is put
  away — Save, Cancel, its backdrop or Escape — with that LoRA's trigger
  words read again. A LoRA not in your folders, or a page without Forge's
  editor, has no description to open.
- **The name** is the tag's, beside the box it is in: Prompt, Literal + or
  Literal −. The same LoRA in two boxes is two rows.
- **Trigger words** are pills: LoRA Details' Civitai words first, then Forge's
  own activation text for the LoRA split at its commas, none twice. A tap
  copies one. A word already in the prompt has a tick; a tag's own name does
  not count, and neither does a word inside a longer one. What does not fit
  the row's one line folds into **+N**, which opens the row.
- **The weight** is a box that takes any number, and a slider from −5 to 5 in
  steps of 0.05 across the row, with − and + at its ends that move it one step
  and repeat while held (on a phone a step is under 2 px of finger travel).
  Past ±5, typed in the box, the knob sits hollow at the end of the slider; a
  negative weight draws orange. A focused slider takes the arrow keys (0.05),
  Page Up and Page Down (0.5), Home and End.
- **↺** beside a changed weight puts back the one it opened with; **Reset all**
  in the header does every row. The bin marks a LoRA to be taken out of its
  box; pressed again, it stays.
- A tag that names no LoRA in your LoRA folders, looked up the way Forge looks
  one up when it loads it (after one rescan of the folders, as Forge does), says
  **Not in your LoRA folders** in amber; its weight can still be changed and it
  can still be removed.
- A tag that sets its weights by name, `<lora:x:te=0.5:unet=0.8>`, shows
  **named** and its slider is off, since a slider of the first weight could not
  change it. A tag's second weight, `<lora:x:0.8:0.5>`, is kept as typed; the
  slider is the first.

**Add a LoRA…**, the box under the title, adds one at a time. It has the
cursor as the viewer opens, so the first letter you type goes into it (on a
phone the keyboard comes up with the viewer; since 2026-11-06). Typing in it
suggests the LoRAs of the folders assigned to the UI Preset you are on — the
ones the extra networks panel shows you for it (*Model Chain: LoRA folders*;
nothing assigned is every LoRA, unless the strict reading is on) — matched as
that panel's search matches, every word typed somewhere in the name, the names
that start with it first, eight at most, **each with its picture beside it**
(its initials without one, a shimmer while it is fetched). ↑ and ↓ choose, **Enter** or a tap
adds, **Escape** puts the list away (and then what was typed) before it closes
the viewer. The list is inside the viewer under the box, never over the edge
of the window, and scrolls there. A LoRA already in the prompt is marked
*In the prompt* and is pointed to rather than added twice. An added LoRA is a
new row marked **New in Prompt**, with its picture and trigger words, at the
card's own *Preferred weight*, or Forge's default multiplier without one, as a
press on its card would write it; its bin takes it back, and **Reset all**
takes out every added one. The names come from
`GET /model-chain/lora-viewer/names`, once a viewer, as it opens (the box has
the focus then), with an eight-second limit; no file is read for them. The pictures of
the names shown are asked of the details route a moment after the typing
stops, one request at a time with the same limit, and kept while the viewer
is open: a name seen once is drawn at once after that, and a LoRA added from
the list brings its picture, trigger words and weight with it.

**Apply** writes each changed weight into its tag where the tag is, takes out
the tags marked for removal (and closes the gap: one space between words, no
doubled comma), adds each new LoRA at the end of the Prompt, after Forge's
separator (*extra_networks_add_text_separator*, a space), and changes nothing
else in the boxes. Each box it changed gets
the input event Forge's own controls send, so Generate sends what is on screen,
and a Literal box is saved as when you leave it. A box whose text changed while
the viewer was open is left alone, and the page says so. **Cancel**, **Escape**,
**a tap outside it** and a change of tab close it with nothing changed (a tap
outside, since 2026-11-06: it did nothing before). A tap outside that leaves
changes unwritten says so — *Closed without applying: the change was not
written.* — and the tap is taken: nothing under the viewer gets it, except
the tab bar, where a tab still changes the tab. A press that moved (a swipe)
or that began inside the viewer, such as a slider's knob dragged past its
edge, is not a tap outside. On a phone the viewer leaves only a thin margin,
which the browser gives to the viewer under a finger, so there the tap
outside is a tap on the tab bar.

On a phone, swiping up and down scrolls the list and never moves a slider: a
slider moves on a sideways drag, a tap on its track or a drag of its knob, and
while it is dragged its value shows above the knob, clear of the finger.

The viewer is opaque: it is painted with the page's own ground
(`--background-fill-primary`), not a block's, because Forge Neo's own
stylesheet makes every block's fill transparent.

The names and weights are read in the browser the moment it opens. The pictures
and trigger words come from `GET /model-chain/lora-viewer/details?name=…`
(`mc_lora_viewer.py`), one request for all of them with an eight-second limit;
after it, the rows work without them and **Try again** asks once more. Opening
it never hashes a LoRA file: the library is asked with a cached hash, the file's
path and its name. The route is a plain handler, which FastAPI runs on its
thread pool, so the files it reads hold up no other request. The viewer draws on
the dialog layer Mini Paint NEO's popup and the Forge Assistant share
(`--minipaint-dialog-layer`, 2000), says so with the `minipaint:overlay` event
(the assistant puts its panel away for it), and takes Escape before Forge's own,
which would interrupt a running generation, and the assistant's, which would
leave focus mode.

Conversation+ opens the same viewer on a macro's LoRAs (since 2026-12-22;
*The Lora Viewer in a conversation*, under *Conversation+*): what it lists comes
from the macro, not from the prompt boxes, and Apply hands the list back to the
conversation. On Txt2Img and Img2Img nothing about it changed.

## Settings in accordions, and the Settings Manager

On Txt2Img and Img2Img, everything under the prompt boxes — the Prompt, the
Lora Viewer, the Negative Prompt and the two Literal boxes stay as they are — is
a list of accordions (since 2026-11-23: "everything that is not prompt ... to be
in an accordion ... and a last item ... a "Settings Manager", which would have
options for me to rearrange or show/hide the other accordions in real time"):

- **What was not an accordion is put in one**, open until you close it: Tools &
  Styles (the compact prompt-box style's tool buttons and styles), Sampling,
  Size & Batch (or Size and Batch, when Forge draws them apart), CFG, Seed,
  Override Settings, Script (the Script choice and the chosen script's own
  controls), and on Img2Img the Image (its tabs and Resize Mode), Inpaint and
  Denoising. A block an extension draws in the column that is not an accordion
  gets one too, named by its first label.
- **What already was is left as it is**: Hires. fix, Refiner, and every script's
  own accordion. Their open state is theirs — Forge's Hires. fix switches itself
  on when its accordion opens, unless the [Model Chain theme](#theme) is on, which
  gives it a switch of its own — so nothing here opens or closes them.
- **Settings Manager** is the last accordion: a row for every other one with a
  grip to drag it (a finger or a mouse; the arrow keys on the grip), ↑ and ↓, and
  an eye to show or hide it. Every change is made on the page as you press it,
  and kept in this browser for each tab, with which accordions you closed;
  **Reset** puts Forge's order back with everything shown and open.
- A section with nothing to draw is not drawn — Override Settings until a paste
  fills it, Img2Img's Inpaint off the Inpaint tab — and is drawn again the moment
  Forge shows its controls. Its row in the manager is greyed meanwhile.

The accordions are built of the classes of one of Gradio's on the page, so
they look like Gradio's under any theme. Nothing is copied or rebuilt: Gradio's
own blocks are moved into them, still found by their ids and still driven by
Gradio. **Settings in accordions, with a Settings Manager** in Settings → Model
Chain: Page, switched off, puts every block back where Forge drew it, on the
page, without a reload; switched on again, your arrangement comes back with it.

## The two columns, swapped by a double tap

On Txt2Img and Img2Img a double tap, or a double click, on the divider between
the settings and the results — Forge's own, the strip you drag to size the two —
puts each column on the other side, and another puts them back (since
2026-11-23: "double tab the drag area that i can drag to resize the columns
should switch them left and right"). Forge's own double tap there put its first
widths back; it swaps instead now.

- **Each column keeps its width.** Drag the settings to 500 px and swap, and they
  are 500 px wide on the right.
- **The drag works either way round.** The divider follows the finger or the
  mouse, and the column on its left grows as it goes right, whichever column
  that is.
- **Kept in this browser, for each tab,** and drawn from the page's first paint:
  a reload does not show Forge's order first.
- **Only while the divider shows.** Below 704 px Forge stacks the two, the
  settings on top, and that stays Forge's; widened again, the swap is back.
- The mouse events a browser makes of a double tap land where the finger was,
  which after a swap is the other column (a picture in the gallery, a button
  among the settings): they are taken for half a second.
- **With the Forge Assistant's panel open, the first press only closes it**, as
  every tap outside it does: a double tap or double click on the divider whose
  first press put the panel away is that and one plain tap — no swap, and no
  reset of Forge's either; the next double tap swaps.
- Nothing is moved on the page: the columns are drawn in the other order, so
  every script that finds them by their ids — Forge's, Gradio's, the Forge
  Assistant's dock, the Settings Manager — finds them as before. Forge's own
  mobile script, which moves Generate into the results when it takes the page for
  a phone's, never takes the swapped page for one; the Forge Assistant's fill and
  the Model Chain theme's one scroller work the same with the results on the left.

**Double tap the divider to swap the two columns** in Settings → Model Chain:
Page, switched off, draws Forge's order again, on the page, and leaves the double
tap to Forge; your choice is kept for when it is on again.

## Wildcards

`__name__` in a prompt is filled with one line of `wildcards/name.txt`, drawn
again for each picture, as the sd-dynamic-prompts extension filled it, so the
prompts written for that extension go on working without it (since
2026-12-11). [docs/29](docs/29-wildcards.md) is the record.

- **The files are yours.** They live in the `wildcards` folder in this
  extension's own folder: one choice a line, blank lines and lines starting with
  `#` left out, and `people/names.txt` is `__people/names__`. The repository
  holds that folder's README and nothing else, so a pull or an update never
  touches a file of yours.
- **The same lines Dynamic Prompts drew.** Picture *i* is drawn from the seed its
  infotext records (with a variation seed, the batch's seed), its prompt and its
  negative prompt each from a draw of their own, so a seed gives the same lines it
  gave under Dynamic Prompts 0.31 -- checked against that library itself, 504
  prompts, none different. A name no file at the top has finds that file in any
  folder, and `*` stands for any part of a name (`__hair/*__` draws from every
  file in `hair`); a line may hold wildcards of its own, drawn where it goes; a
  line written twice is drawn as one, so repeating a line does not make it more
  likely, as there; and a wildcard in a comment is not drawn -- after `#` on its
  line, and in a `//` or `/* */` comment where one begins the prompt or follows a
  wildcard, which is where Dynamic Prompts read one -- the comment left for
  Forge's *Remove Comments from Prompts* (on by default; with it off a comment's
  words reach the model, where Dynamic Prompts took them out itself).
- **Each picture's own prompt is filled.** Dynamic Prompts filled the first
  picture's prompt for every picture of a batch; here a batch whose pictures were
  given different prompts -- a prompt matrix, an X/Y/Z plot -- keeps each one's.
- **Hires. fix**: a hires prompt left as the prompt is the prompt as drawn; one
  of its own keeps its wildcards as written, Dynamic Prompts' rule.
- **A Literal box's wildcards are drawn too**: the boxes are put in the prompt
  before each picture's prompt is made from it.
- **Only `__name__` is read.** Dynamic Prompts' `{a|b}` choices, `${variables}`,
  its `%{...}` wrap and its JSON and YAML files are not: they stay in the prompt
  as written, and the manager shows the lines of a file that hold them. A name
  no file has lines for stays as written too, and the picture's comment under
  the gallery says which.
- **A chained generation's Stage 2** records the prompt each picture was drawn,
  so a refine reads what its picture was given. A wildcard in Stage 2's own
  prompt box is not drawn.
- **Style Variables first.** With SirVeggie's Style Variables extension
  installed, its `$variables` are put in before a wildcard is drawn, so a
  wildcard a variable holds is drawn too, as under Dynamic Prompts, which ran
  after it. Forge's callback order is the extensions' folder order; this
  extension moves Style Variables' `process` in front of its own drawing alone,
  and says so once in the log.

Settings → Model Chain: Wildcards:

| Setting | Default | What it does |
|---|---|---|
| Fill `__wildcards__` in prompts | on | Off, a prompt reaches the model with its `__name__` as written. |

**The prompt as typed, in every picture** (2026-12-11). A picture's `Prompt:` line is
the prompt the model was given: its wildcards drawn, the Literal boxes merged in. So
every generation also records the four boxes as they were typed --
`msr_prompt_positive`, `msr_prompt_negative`, `msr_literal_positive` and
`msr_literal_negative`, each only when its box held something -- and a paste (PNG
Info's Send to, the paste button, a picture dropped on the prompt) puts each back in
its own box: its seed draws the same lines again, a new seed new ones. A picture whose
prompt Creative Mode, Spatial Layout or Neutralize Prompt wrote keeps its old rule: the
finished prompt comes back and the feature is switched off. Img2Img has no Literal
boxes, so there the literals go round the prompt as Txt2Img's hook put them. A picture
made before has none of the four: its prompt as typed is read from Style Variables'
`sv_prompt` and `sv_negative`, else Dynamic Prompts' `Template` and `Negative Template`,
else the prompt it recorded. The setting that wrote `Template` (*Write the prompt as
typed into the infotext*, off by default) is gone: the four keys are written for every
picture.

Under them is **the manager of the folder**: a search box over the files'
names, the list (each name with its number of lines), and **New**, **Upload**
(several `.txt` files at once; one whose name is there already is left, and
*Replace them* puts the new one in its place), **Import from Dynamic Prompts**
(its folder's files copied in under the same names, never over a file here; its
JSON and YAML files counted and left) and **Refresh** (after a file was changed
by hand). A file chosen shows its lines in a text box with **Save** (Ctrl+Enter;
a file changed on disk since it was opened is not saved over without *Save
anyway*), **Rename** (a `/` in the name moves it into a folder) and **Delete**
(a second press within four seconds); under it, what is written more than once
and what is left as written, with the line numbers, a press on one putting the
caret on that line. **Try** draws a prompt for a seed and up to ten pictures,
picture *i* from seed + *i*, as a batch draws them -- from the saved files, and
it says so while the file on screen has changes. A file is not left with
changes without being asked: Keep editing, Discard or Save.

The same manager opens on the pop-over, from any tab and whether or not the
Settings page was opened: `window.mcWildcards.open()`, which Conversation+'s @
list calls (`open({name})` opens a file). It holds nothing open: the list is
read the first time the manager is seen, every request is one with a deadline,
and nothing is asked again until you press something.

The log says how many pictures were drawn and how many files were saved,
uploaded or copied, never a file's name or a prompt's words. With the Dynamic
Prompts extension enabled as well, and the filling here on, the start writes one
warning: both fill `__name__`, and a batch would draw what neither would alone,
so turn one of them off.

## Layout

```
mc_arch.py            architecture detection + per-architecture geometry
mc_theme.py           the theme: palette as a Gradio theme object, settings, the Lobe import
mc_gallery_quadrant.py the Gallery Quadrant's settings, the picture a gallery URL names,
                      the copy into the folder and the route that makes it
mc_wildcards.py       wildcards: the folder's files, their names and the draw, as
                      Dynamic Prompts 0.31 draws
mc_wildcards_fill.py  each picture's wildcards drawn from its seed, in a generation
mc_wildcards_api.py   the wildcards' settings, the folder's operations and their routes
mc_raw_prompt.py      the four boxes as typed, written into every picture's infotext and
                      put back on a paste
mc_script_order.py    Style Variables' process before this extension draws a wildcard
mc_seedvr2_queue.py   every SeedVR2 and SAM2 request in one line, the card each waits for and its turn there
mc_seedvr2_runtime.py their process on that card (seedvr2_worker/worker.py): start, ask, end
mc_upscale_blur.py    how soft a picture is, and the size it is no longer too soft at
mc_plus_edit.py       @edit: a picture scaled, cropped, turned, blurred ... with Pillow, step by step
mc_plus_mask.py       @mask: what to look for, where the model says it is, a macro kept to it
mc_plus_concatenate.py  @concatenate: pictures joined into one, side by side or stacked
mc_plus_chain.py      a message of @edit, @mask and @concatenate read as its calls, with no model
mc_plus_tools.py      @upscale, @edit, @mask and @concatenate, found where a macro is
mc_sam2.py            SAM 2.1 large, on a card in SeedVR2's line or the processor (vendor/sam2/still.py)
mc_plus_made_with.py  what a picture was made with, for the Gallery's filters
mc_plus_objects.py    @object: the objects folder, what a message names, reading once,
                      @object.info's macros
mc_pipeline_panel.py  the Image Pipeline shell: four stage rows, the drawer
                      every disclosure is made with, and the slots they offer
mc_literal_prompts.py the two Literal Prompt boxes, and the out-of-sight note
mc_profile_state.py   loaded / modified / not saved, said one way for all three
mc_memory.py          image model residency / cache management
mc_plan.py            the generation's execution plan and the VRAM budget from it
mc_plan_panel.py      the Generation Memory & Persistent LLM section on txt2img
mc_lora.py            prepared LoRA state + stage isolation
mc_lora_details.py    the LoRA dialog the width of the window: Forge's components moved
                      into three columns, and the details that fill them
mc_lora_settings.py   the LoRA details' three settings sections, the uploader, and the
                      one-time carry-over from the standalone extension
mc_lora_paths.py      where the LoRA details keep their files: one data root
mc_lora_common.py     the LoRA details' logger, settings reader and normalisers
mc_lora_library.py    the CSV library: rows, and matching by hash, path and name
mc_lora_civitai.py    the Civitai client, the base-model gate, the scan of a folder
mc_lora_descriptions.py   a model page's HTML as readable text
mc_lora_layouts.py    MOSS-Image layout prompts, read and labelled
mc_lora_hashing.py    SHA256 and AddNet hashes, cached
mc_lora_images.py     the gallery images: downloads, thumbnails, one flat folder
mc_lora_jobs.py       the background jobs: a fetch, a hash run, image downloads
mc_lora_last_used.py  the key and the folder of the last fetch
mc_lora_render.py     every HTML fragment of the dialog and the tab
mc_lora_tab.py        the LoRA Details tab: library, folders, images, fetch, jobs
mc_lora_viewer.py     the LoRA viewer's routes: a picture, trigger words and preferred weight per LoRA;
                      the add box's names, kept to the UI Preset's LoRA folders
mc_extra_networks_folders.py     folder assignments per UI Preset and network page
mc_extra_networks_folders_ui.py  the editor of those assignments, on the tab
mc_extra_networks_filter.py      the network pages narrowed to them; the folder buttons
mc_infotext.py        infotext write + paste-field registration
mc_saved_prompt.py    LoRA tags at the end of a prompt, one a line: an image's
                      saved prompt (Forge's create_infotext, wrapped), what PNG
                      Info shows and sends (run_pnginfo), a dropped image's text
                      (image_data) and a recalled prompt (on_infotext_pasted,
                      run again after every paste hook), every model, both tabs
mc_presets.py         named Stage 2 configurations
mc_spatial_profiles.py     named Spatial layouts
mc_progress.py        whole-job progress model + measured timings
mc_references.py      Stage 2 supplemental reference routing
mc_styles.py          style library integration helpers

mc_broker.py          cross-workload residency policy and the workload lock
mc_turns.py           whose turn it is on each card: a speech guest's turns, the
                      image gate, parking and return, warm stays, WanGP's lease
mc_turns_guests.py    each Voice Box engine registered as a guest of the cards, and the
                      client the Voice Box asks for its card through (neither is a voice module)
mc_gguf.py            GGUF metadata header reader
mc_llm_context.py     context capacity estimation and its calibration
mc_llm_runtime.py     the managed llama.cpp process and its placement
mc_llm_paths.py       where LLM Studio keeps its data
mc_llm_files.py       what a pasted path means, and what is in a folder
mc_llm_browse.py      the Browse button beside every path box
mc_llm_native.py      the operating system's own file dialog
mc_llm_setup.py       getting a llama.cpp runtime in place
mc_llm_sycl.py        Intel graphics through SYCL: discovery, budget, launch environment
mc_llm_runtime_components.py   runtime archives pinned beyond the vendored manifest
mc_llm_accel.py       acceleration and VRAM priority, as two settings
mc_llm_managed_models.py   the managed backbone catalogue: verify, install, switch
mc_llm_vision.py      which projector belongs to the model, and repairing it
mc_llm_attachments.py      where a conversation's pictures are kept
mc_llm_state.py       shared preferences + the mode histories
mc_llm_sessions.py    the run orchestrations, as streaming generators
mc_llm_slot_cache.py  a conversation's llama.cpp slot, saved to the RAM disk and read back after
                      the server starts again; the RAM disk emptied at each start and reload
mc_ram_disk_guard.py  the small process that empties the RAM disk once Forge has ended, however
                      it ends
mc_llm_template.py    Gemma 4's chat template with its thought marker kept on past replies
mc_llm_instructions.py     the writers' system prompts as the user saved them, read by every run
mc_llm_instructions_api.py the route the system prompt editor reads and writes them over
mc_llm_studio.py      the LLM Studio tab shell, model chooser and Setup mode
mc_llm_prompt_panel.py     Prompt Studio workspace
mc_llm_chat_panel.py       Conversation workspace
mc_llm_minimax_panel.py    MiniMax H3 workspace
mc_llm_krea_panel.py       Krea 2 workspace
mc_llm_ui.py          shared UI helpers and the element-id contract

mc_llm_conversation_store.py    the one place a conversation is written: locks,
                      revisions, receipts, tombstones and collision-free names
mc_llm_conversation_service.py  the one door in: envelopes, deduplication,
                      every message action, snapshots and refusals
mc_llm_conversation_ops.py      a reply the server owns, from acceptance to the
                      guarded completion, with checkpoints and a recovery store
mc_llm_conversation_feed.py     page feeds: monotonic cursors, bounded rings
mc_llm_conversation_api.py      the browser routes the floating panel speaks
mc_llm_conversation_startup.py  what all of that does once, at start-up
mc_llm_attachment_staging.py    an uploaded picture, validated and held, with a
                      readiness that is a state rather than a timer
mc_llm_overlays.py    one owner for all six of LLM Studio's pop surfaces
javascript/mc_sheet.js        the pop-over every large editor opens, and the gear on Forge's prompt boxes
mc_assistant_settings.py        the floating panel's settings, validated twice

mc_voice_paths.py     where Voice Chat keeps its runtime, models, bank and clones
mc_voice_models.py    the voice trust root: manifest, verified install, status
mc_voice_state.py     the two persisted switches, and the one place they live
mc_voice_segment.py   where a reply may safely be cut so a sentence can be spoken
mc_voice_turn.py      one reply on its way to a speaker: identity, bounds, stopping
mc_voice_engines.py   which engine is selected, and what a voice id means now
mc_voice_api.py       the browser routes, their auth parity and the audio stream
mc_voice_ui.py        the Voice screen of the Conversation pop-up, and the microphone

mc_voice_kokoro.py    Kokoro behind the facade: qualified ids in, sherpa SIDs in
mc_voice_runtime.py   the Kokoro worker process, its pipe, and its five exits
mc_voice_registry.py  which voices exist, their names, and which number each is
mc_voice_bank.py      the Kokoro voice bank: metadata, layout, atomic transactions
mc_voice_profile.py   Kokoro's delivery: speed, pitch, volume, pacing
mc_voice_clone.py     optional offline cloning, contained and never left running
voice_worker/worker.py     the Kokoro sidecar: framed stdin/stdout, no network
voice/managed-voice-models.json  the pinned Kokoro artifact manifest (data only)

mc_voice_sopro.py     Sopro: install, status, voice library, clone transaction
mc_voice_sopro_runtime.py  the Sopro worker process, and the same five exits again
mc_voice_sopro_profile.py  Sopro's delivery, and which half of it is Sopro's own
mc_voice_lab.py       the experimental Lab, and why it cannot become a setting
sopro_worker/worker.py     the Sopro sidecar, and one of two that import Torch
voice/managed-sopro-models.json  the pinned Sopro closure (data only)
tools/pin_sopro_models.py  resolves that closure from PyPI (maintainers only)

mc_voice_pocket.py    PocketTTS: install and reinstall, five readiness states and a
                      stale one, clone transaction
mc_voice_pocket_runtime.py  the Pocket worker process, and the drain that is its Stop
mc_voice_pocket_profile.py  Pocket's delivery, and the one control that is Pocket's
pocket_worker/worker.py    the Pocket sidecar, in a Torch that is not Sopro's
mc_voice_reference.py the shared reference decoder, so two engines cannot drift

mc_voice_pipeline.py  the Voice Pipeline: two fixed stages, and the turn snapshot
mc_voice_pipeline_runtime.py  the enhancement worker, its one queue and its five exits
pipeline_worker/worker.py  the enhancement sidecar: the sample clock lives here
voice/managed-pipeline-models.json  the pipeline trust root (data only, unpinned)
tools/pin_pipeline_models.py  resolves and pins it after Phase 0 (maintainers only)
voice/managed-pocket-models.json  the Pocket closure and its voices (data only)

mc_voice_vibevoice.py the VibeVoice engine: manifest, installer, settings, the estimates
mc_voice_vibevoice_runtime.py  one worker per card, the handshake that proves the card
vibevoice_worker/worker.py  the VibeVoice sidecar, the one that runs on a card: the
                      solvers, the attentions, a batch's takes each at its own seed
mc_voice_breeze.py    the Breeze TTS 2 engine: manifest, installer (runtime, Flash attention,
                      Breeze's code at a commit, the model listed from the hub), settings,
                      the estimates, its fields and capabilities
mc_voice_breeze_runtime.py  one Breeze worker per card, the handshake that proves the card
breeze_worker/worker.py  the Breeze sidecar: a section line by line in each line's voice,
                      directions, designed voices, takes at seed + k, long lines split
mc_voice_box_engines.py  the Voice Box's engines: which there are, which is active, the switch
mc_voice_box_fields.py   an engine's configuration fields, validated generically
mc_voice_box_render.py   the engine-neutral render job and result every runtime speaks
mc_voice_box.py       the Voice Box's files and its render service (it names no engine)
mc_voice_box_api.py   the Voice Box's routes
mc_voice_box_ui.py    the Voice Box tab: one root, painted once
javascript/voice_box.js  the page: four stages, the trimmer, the lanes, audio focus
voice/managed-vibevoice-models.json  the VibeVoice closure (wheels pinned; model declared)
tools/pin_vibevoice_models.py  resolves the closure, and pins the model on a machine
                      that reaches the hub (maintainers only)
voice/managed-breeze-models.json  the Breeze closure and code (pinned; torch, torchaudio,
                      the Flash attention wheel and the model declared)
tools/pin_breeze_models.py  solves that closure, pins Breeze's code file by file, and
                      records the rest on a machine that reaches them (maintainers only)
tools/pin_pocket_models.py  resolves that closure from PyPI (maintainers only)
mc_neutralize.py      Neutralize Prompt: one subtraction pass, and what it answers
mc_creative_krea.py   Creative Mode: settings, roll history, one roll
mc_creative_panel.py  the Creative control surface, built once for both surfaces
mc_creative_profiles.py    named Creative configurations and the chosen default
mc_llm_progress.py    the Krea roll, reported on the host's progress bar
mc_spatial.py         Spatial Layout preferences and the composer pass
prompt_master/        vendored LTX business logic (see VENDORED_FROM.txt)
prompt_master/krea/creativity/    the versioned creative vocabulary (data only)
prompt_master/krea/library.py     loads and validates that package
prompt_master/krea/director.py    the local Creative Director; no inference
prompt_master/krea/variation.py   Creativity 0-10, as sampling settings
prompt_master/krea/neutralizer.py the Neutralizer's request, cleanup and subtraction guard
prompt_master/krea/neutralize.txt its standing instruction, read and never rewritten
prompt_master/models/managed-models.json  the curated backbone registry (data only)
prompt_master/models/managed_profiles.py  the hidden per-backbone quality profiles

scripts/model_chain.py                Script class, UI, orchestration
scripts/model_chain_krea_creative.py  the txt2img Creative Mode panel and its hook
scripts/model_chain_turns.py          the card's turn gate, on txt2img and img2img
scripts/model_chain_wildcards.py      each picture's __wildcards__ drawn, on txt2img and img2img
style.css             progress-bar appearance, LLM Studio, the Image Pipeline, the LoRA dialog,
                      the LoRA viewer
javascript/           the settings-to-CSS layer, LLM Studio polish, the pipeline,
                      the two spatial canvases, Voice Chat's capture and playback
javascript/forge_assistant.js        the panel: docking, transcript, composer
javascript/forge_assistant_store.js  the page's copy of the conversation
javascript/forge_assistant_host.js   Forge's tabs and header, as an adapter
javascript/forge_assistant_focus.js  workspace focus, as a reversible transaction
javascript/model_chain_theme.js      the theme's page work: header, split view, drawers, info panel, icons
javascript/model_chain_night.js      the quieter night mode's one attribute
javascript/model_chain_lora_details.js  the LoRA dialog's chips, clipboard, cards and preset watcher
javascript/model_chain_lora_viewer.js   the LoRA viewer: the Lora Viewer button under the Prompt and the dialog
javascript/forge_assistant_strengths.js A WanGP macro's LoRA strengths, edited by phase and step
javascript/forge_assistant_compare.js   @lora.compare's panel under a reply, and the viewer on a macro's LoRAs
javascript/forge_assistant_boxes.js     @bbox's editor under a reply and on the pop-over
javascript/model_chain_settings_manager.js   the settings under the prompts as accordions, and the Settings Manager
javascript/model_chain_columns.js     Txt2Img's and Img2Img's two columns swapped by a double tap on Forge's divider
javascript/mc_wildcards.js            the wildcards folder's manager, in Settings and on the pop-over
tests/                pytest suite (runs without a WebUI)
pytest.ini            the suite's temporary folders: kept only for failures
tools/                maintainer scripts; never imported by the extension
tools/run_tests.py    the suite on every core, or only what a change reaches
tools/affected_tests.py  which test files a change can reach
tools/civitai_lora_csv.py  the Civitai fetch from a terminal, into the library
tools/make_wildcards_fixture.py  records what Dynamic Prompts 0.31 draws, for the equivalence test
wildcards/            the user's wildcard files; the repository holds only its README
docs/                 revised specifications for the progress and LLM work
```

The LLM modules stack in one direction and never the other:

```
mc_llm_*_panel  ->  mc_llm_sessions  ->  mc_llm_runtime  ->  mc_broker
       |                                      |                  |
mc_llm_browse  ->  mc_llm_native        mc_llm_context      mc_memory
       |                                      |
mc_llm_files  <-  mc_llm_setup            mc_gguf

mc_llm_studio  ->  mc_llm_managed_models  ->  mc_llm_paths
                              ^
                    mc_llm_vision  <-  mc_llm_runtime  ->  mc_llm_accel
                            |
                   mc_llm_runtime (stop / start / one switch at a time)
```

`mc_llm_managed_models` is below the panels and beside the runtime rather than
inside it, for the reason the catalogue exists at all: downloading a model and
starting one are separate lifecycles with separate failure modes, and the
runtime should not grow a network stack to gain a list.

The voice modules stack the same way, and what matters about them is the arrows
that are *not* there:

```
scripts/model_chain.py  ->  mc_voice_api  ->  mc_voice_engines  -+-> mc_voice_runtime
mc_llm_chat_panel       ->  mc_voice_ui                          |      -> voice_worker
                                |                                |         (sherpa)
                          mc_voice_state                         |
                          mc_voice_paths                         +-> mc_voice_sopro_runtime
                                                                        -> sopro_worker
                                                                           (torch)

mc_voice_*     -X->  mc_memory    mc_broker    mc_plan    mc_llm_runtime
voice_worker   -X->  Forge packages    CUDA    the Internet    sopro_worker
sopro_worker   -X->  Forge packages    CUDA    the Internet    voice_worker
mc_voice_engines -X->  the speech-to-text model, its process, its quality tier
```

Voice is not a second model-residency domain. It publishes nothing to the
broker, asks the planner for nothing, and waits for no image job — which is what
lets it transcribe while a generation is running. `mc_voice_models` is the only
module with a network transport in it, so "no Internet after setup" is a property
of the import graph rather than a promise; `test_voice_independence.py` reads
that graph and fails on any of the arrows above.

The two engines meet at `mc_voice_engines` and nowhere below it. They start
different interpreters out of different dependency closures, and neither
worker's file can import the other's — which is what makes "Sopro's PyTorch
never reaches Kokoro or Forge" a property of the import graph rather than a
promise. They share the wire format by *agreement* rather than by import, and
`test_voice_sopro_worker.py` holds that agreement to byte equality.

The last arrow is the one an optional second engine makes easiest to draw by
accident: speech-to-text is not part of the engine selector. Whisper has its own
process, its own closure and its own quality tier, and `test_voice_engines.py`
switches engines repeatedly and proves none of them moved.

`mc_voice_runtime` and `mc_voice_sopro_runtime` each duplicate about forty lines
of Windows job-object code rather than sharing it — from `mc_llm_runtime` and
from each other. That is the deliberate half of the trade: a neutral helper
would have meant editing the file holding the proven llama-server shutdown in
order to add a speech feature, and then editing the file holding the proven
Kokoro shutdown in order to add an optional one. That is how a working shutdown
path acquires a regression.

`mc_memory.py` does not import `mc_broker`, and that is deliberate rather than
incidental: the image half stays importable, testable and correct on an
installation that never loads the LLM half. What it has instead is one optional
hook, installed by `mc_broker` at import, which it calls when Forge's own
eviction has fallen short. It never decides *whether* another workload should
give ground — that is the broker's to hold.

`mc_lora.py` deliberately depends on nothing else in the extension. It is a
description of two host mechanisms — the extra-network tag syntax and the LoRA
hash on `sd_model` — and keeping it free of settings lookups and cache
internals is what makes it testable against the host's behaviour rather than
against ours.

Two deviations from the layout in the design document, both forced by how Forge
Neo loads extensions:

- **Helper modules live at the extension root, not in `scripts/`.** `load_scripts()`
  imports *every* `.py` file in an extension's `scripts/` directory as a separate
  script module, so helpers placed there would be loaded twice under two module
  identities — fatal for a module holding cache state. The extension root is what
  gets added to `sys.path`, so root-level helpers import cleanly as top-level
  modules. This is the same structure the bundled `sd_forge_lora` extension uses.
- **`mc_arch.py`, `mc_presets.py` and `mc_references.py` are additional
  modules**, for architecture detection (needed by both the UI and the
  orchestration code), preset storage, and Stage 2 reference routing.
- **`tools/` is not `scripts/`.** `tools/pin_managed_models.py` is a
  maintainer's command-line tool that resolves the catalogue's Hugging Face
  revisions to immutable commits and fills in exact byte counts, and
  `tools/pin_voice_models.py` does the equivalent for the speech bundles. Both
  reach the network, so they must never be files Forge imports when somebody
  opens a WebUI.
- **`voice_worker/` is a package the parent barely imports.** It is run by path,
  under a different interpreter, in an environment Forge cannot see. The parent
  imports it for one thing — the frame format — which is why nothing in it may
  import the speech engine at module level, and why a test asserts that.

`mc_references.py` is the only module that knows ImageStitch exists, and it
reaches for exactly one thing: the contents of the user's input gallery, read
out of `p.script_args`. It never calls ImageStitch's `process()`, never touches
its cached parameters as a data source, and never writes to its gallery.

`mc_memory.py`'s two-slot cache is private to that module. `ensure_resident()` /
`get_model()` expose no slot count, so swapping in an LRU pool for 3+ models
needs no change to the orchestration code.

## Tests

```
pip install pytest pytest-xdist pillow numpy psutil httpx jinja2
python3 tools/run_tests.py                       # every test, on every core
python3 tools/run_tests.py --affected            # only the tests a change reaches
python3 tools/run_tests.py --affected --list     # which ones, and why
```

`tools/run_tests.py` runs the whole suite on every core with pytest-xdist: about
two and a half minutes on four cores, against seven and a quarter on one. Where
pytest-xdist is not installed it runs on one core and says so; `--serial` asks
for one core, and anything after `--` goes to pytest. A Claude Code session on
the web installs pytest-xdist as it starts (`.claude/hooks/session-start.sh`).

`--affected` is for while you work. It compares the working tree with where the
branch left `main` (`--base` names another commit) and runs only the test files
that can reach a changed file (`tools/affected_tests.py`). A file reaches a
test through an import, through a file named in a string (a page script, the
stylesheet, a manifest, a worker started by its path), through a folder the
test lists, or through a fixture of `tests/conftest.py` the test asks for. A
change to `tests/conftest.py` or `pytest.ini` runs everything. A page script or
a test file reaches a handful of test files; most extension modules reach about
half the suite, because `scripts/model_chain.py` imports most of them. It was
checked by breaking seventeen files one at a time and running everything:
every test file that failed was one it had picked, except where the broken
file sits under a fixture every test runs, which fails every test, the ones
it picked included. It cannot see what one test leaves behind for the next,
so the full run is the check before a push.

One file runs only where VibeVoice's own packages are installed, which neither
Forge nor this suite installs, and is skipped everywhere else:
`tests/test_vibevoice_upstream.py` builds a tiny VibeVoice from upstream's own
classes and drives the worker through it on the CPU, to prove what stand-ins
cannot — that every solver finishes on the model's schedule, that attention
switches without a load, and that take *k* of a batch is the render of seed +
*k*. Install `torch`, `transformers` 4.51.3, `diffusers`, the `vibevoice` 0.0.1
wheel and pytest in a venv and run `<venv>/bin/python -m pytest
tests/test_vibevoice_upstream.py`; it takes about a minute.

A passing test's temporary folder is deleted as it passes (`pytest.ini`); a
failing test's is kept to look at. A test that writes into the extension's own
data folders (`model_chain_voice/`, `model_chain_llm/` and `model_chain_lora/`,
where the stand-in host's data path puts them), or into the user's `wildcards/`,
fails: every test and every run share those
folders, and so do workers running side by side.

The suite stubs the host, so it runs without a WebUI checkout or any model
files. It covers the acceptance criteria that can be verified without a GPU:
N-in/N-out batch behaviour, exactly-one-switch sequencing, per-image seed
inheritance, prompt and style resolution, LoRA tag pass-through, sampler and
schedule-type overrides, aspect-ratio preservation and grid alignment, infotext
round-tripping, the residency cascade and RAM budget, per-checkpoint
VAE/text-encoder selection and its cache keying, model-flag restoration across a
warm swap, edit-mode scoping and polarity, preset round-tripping and recovery
from a damaged store, encoder pinning and its fallbacks, the background Stage 1
warm-up and its failure handling, prepared-LoRA-state reuse and every case that
invalidates it, stage isolation of extra-network tags, the VRAM reserve and its
four floors, speculative warming of Stage 2, interruption handling, Stage 2
reference routing in all three modes with its ordering, capability and cleanup
rules, whole-job progress and its measured calibration, the UI's control-order
contract, and inertness when disabled.

The LLM half adds: the GGUF metadata reader against synthetic headers and every
way one can be malformed; per-model context arithmetic, including the
grouped-query case a constant would get wrong; the model's own context ceiling;
the calibration that replaces the estimated runtime reserve and survives a
context change; the residency rule that the image model keeps its VRAM in both
modes and for every placement, and the ladder the LLM shrinks down instead;
rank protection for active and pinned residency; workload
serialisation and the bounded waits either side of it; placement negotiation and
the requirement that every reduction is reported; the estimator preview being
free of side effects; the two mode histories staying separate files; the three
run orchestrations and their event sequences; the panels assembling with their
control lists in agreement; and the theme contract — extension-owned element
ids, no hard-coded colours, no Gradio-generated selectors.

The managed backbone catalogue adds four files, and what they mostly assert is
that a failure costs nothing. `test_llm_managed_registry.py` holds the trust
root to its shape — a full SHA-256 on every artifact, an HTTPS source, and a
refusal for every id or filename that could be read as a path — and covers the
maintainer tool that pins revisions, including its refusal to write a hash the
hub reports over the one checked in. `test_llm_managed_download.py` runs the
real vendored downloader against a fake Hugging Face, so the resume, the
rejected-range restart, the SHA-256 check and the verify-then-rename are the
ones that ship: a hash mismatch, a 404, a missing projector, a full disk, a
file that is not a GGUF and a promotion that cannot happen each leave the
previous selection running and nothing half-installed, a bundle already on disk
is never fetched twice, and a resume only continues from a sidecar that matches.
It also covers the shared vision projector the four Gemma 26B tiers name: the
second tier links the verified copy instead of downloading it, copies it where
the filesystem will not link, and downloads it after all if the file on disk no
longer hashes to what its manifest claims.
`test_llm_managed_switch.py` drives the switch through a runtime fake that
refuses to start a second model while one is up, and checks the order (refuse
if busy, stop, observe the stop, start, prove it answers) and the rollback that
restores and restarts the previous backbone. `test_llm_managed_profiles.py`
checks both halves of a hidden profile: that it really reaches the command line
and the request payload for a managed backbone, that it reaches neither for a
hand-picked GGUF, and that nothing it contains is nameable anywhere in Setup —
including that the three 26B quant tiers each get their own profile, that only
the two smaller ones buy their cache back with q8_0, and that choosing a
different quantisation moves no sampler.

Voice Chat adds seventeen files, and the ones worth naming are the four that
defend an invariant rather than a behaviour.

The conversation half adds eight files, and most of what they cover is failures
that do not show up with one window open.

`test_conversation_store.py` runs two threads at one revision through the real
transaction and asserts that exactly one of them commits and the other is
refused — the defect this whole layer exists for, stated as an assertion rather
than as a paragraph. It also holds the store to the rules a counter has to
follow to be worth having: a file without one reads as zero and is not
rewritten by the reading, a write that changes nothing does not move it, and a
counter that is negative, a float or `True` refuses every write rather than
being repaired to zero — a counter a reader reset is a counter two windows can
then both win against. The identifier tests ask for sixty-four names in one
second and check they are sixty-four different files that actually exist on
disk, which is the part the old "look, then use" could not promise.

`test_conversation_ops.py` drives real replies through the real guarded saving
with only the model's event stream replaced. The two authorised behaviour fixes
are there as their original failures: the thread "Send again from here" came
from still holds every message that followed it, and the reply "Continue" was
carrying on is still exactly what it was. The completion guard has two tests
deliberately, because the obvious one passes for the wrong reason — a
conversation that *grew* is caught by the target index alone, so there is a
second where an earlier message is edited instead, the length never changes, and
the revision is the only thing that knows.

`test_conversation_service.py` is mostly refusals: a protocol version this
server does not speak, an epoch from a process that has gone, a field it does
not understand (refused rather than ignored — a newer client's "and also delete
the rest" dropped silently is the worst possible reading of it), and the three
shapes of a repeated request. `test_conversation_api.py` covers the gates and
the feed's promises, including a cursor the server has trimmed past being
reported as a gap rather than papered over. `test_attachment_staging.py` is an
SVG, an HTML document, a nine-thousand-pixel-square PNG and an animation, each
refused before any pixel is read.

`test_overlays.py` walks all forty-two ordered pairs of LLM Studio's seven pop
surfaces from the one function that now decides, which is the shape of the
defect: three correct mechanisms that had never heard of each other.

`test_assistant_js.py` and `test_assistant_focus_js.py` run the browser code
under node. The anchor arithmetic is asserted against a viewport a test chooses,
because the mistakes that put a panel under a phone's keyboard — the layout
viewport instead of the visual one, the gap before the safe-area inset — all
look correct on a desktop. The Markdown renderer gets the most tests of
anything here: it turns text a language model wrote into HTML this page inserts,
which is the one place in the feature where a mistake is a scripting hole rather
than a layout bug. It is `forge_assistant_markdown.js` now, with a file of its
own: `test_assistant_markdown_js.py` draws every block and inline it knows,
the math with the vendored KaTeX loaded the way the panel loads it, and feeds
it seeded soups of Markdown, HTML, addresses and its own private marks to check
that every element and attribute that comes out is one it writes;
`test_chat_format.py` holds its reading of math and quotes to LLM Studio's on a
shared table of cases and on generated messages. And focus mode is tested by *leaving* it: every mark it put
on the page has to come off again, and an adapter that throws on the way out
must not be able to trap somebody in a mode they cannot leave. The rule that
hides the chrome is asserted against the stylesheet itself, because the class
and the rule that reads it are each half of the mechanism and either one alone
does nothing — and one test asserts a rule is *absent*, because the rule it
names looked like a free safety net and hid a whole page.

`test_assistant_v2_js.py` is the panel's second round, one class per ask. The
read-aloud switch is drawn through the panel's own `render` rather than called
directly, because a switch drawn by a function nothing calls was the defect;
and the `voice: false` on a command that asks for a reply is checked on the
envelope that is actually sent, including that a retry is never restamped.
Send to prompt's keep rule is pinned to the same literal-command and LoRA cases
the Python modules are tested with, because it is a JavaScript copy of them.
Auto Attach is tested for each way it leaves a picture out as well as the way
it attaches one. Every decision in the file was checked by reverting it.

Every guard in this work was checked by removing it. Take out the revision
comparison, the exclusive name reservation, the branch that replaced the
truncation, or the completion guard, and the tests that name each one fail —
which is the only way to know a test is testing the thing it is named after.
Writing them found two bugs that reading had not: the page store's cache could
spin for ever the first time its oldest entry was a thread with a draft in it,
and an exact tie between two dock anchors picked the earlier one in the list
rather than the one the drag already had. Neither was reachable from the
outside; both were one unlucky sequence away from being reported as something
else entirely.

What is left to a real browser and a real host is written down rather than
implied. The tab's bubble geometry reaches inside `gr.Chatbot` and therefore
depends on class names Gradio writes rather than ones this extension owns, so
it can stop matching after a Gradio or theme upgrade — deliberately all at
once, so what is left is the component's own layout rather than half of this
one; the workspace picker and focus mode read Forge's own
tab registry, which is not in this checkout; and dictation from a phone needs a
secure context, so a deployment served over plain HTTP has a keyboard and no
microphone. Pasting a picture works there, because the paste event needs neither
permission nor HTTPS.

`test_voice_shutdown.py` is a release gate. Every test in it starts a real parent
process, which starts a real worker, and then ends the parent one particular way:
a normal exit, Ctrl+C, SIGTERM, the extension-unload callback, an unload followed
by a rebuild, and — the one the others cannot stand in for — a `SIGKILL` delivered
*while the worker is inside a loop standing in for a native inference call*, so
the closing pipe is not something it will look at. Nothing is mocked on either
side, because the whole question is what the operating system does when there is
nothing left to ask, and the answer has to be "no worker" every time. It finishes
by reading the process list for anything carrying the worker's own marker.

`test_voice_sopro_shutdown.py` is the same gate for the second engine, and it is
a separate file rather than a parametrisation because Sopro is a second process
with a second lifecycle out of a second closure — and the one thing a release
gate must never do is assume a guarantee proved for one process holds for
another that shares none of its code. It also starts *both* workers and kills
the parent, because a state the product does not allow is exactly the state
worth proving the exit path survives.

That file is worth one more paragraph, because it was wrong twice and both
failures looked like success. The fake Sopro worker did not arrange
parent-death containment at all, so every test in it passed while proving
nothing; and once that was fixed, the kill was still landing while the worker
was blocked on a read, where EOF ends it perfectly well and the OS mechanism is
never exercised. Both are fixed — the fake arranges containment the way the real
one does, and the test waits for a marker the worker writes on entering its busy
loop — and the gate was then re-run with the real worker's `prctl` call removed,
to watch it fail. A containment test that cannot fail is not a containment test.

`test_voice_privacy.py` puts a sentinel phrase through a dictation and a
synthesis, reads back everything the extension logged, and asserts the sentinel
is not in any of it — twice, once for each direction — while checking the
diagnostics that *are* written are still there. It snapshots the filesystem
around a full round trip and asserts nothing appeared, and it runs the worker's
request loop with `socket.socket` made to raise, proving both operations complete
with no sockets available at all.

`test_voice_models.py` holds the trust root to its shape — an HTTPS source, a
full SHA-256 and a byte count on every runtime artifact, a refusal for every id
that could be read as a path, a complete wheel closure for each of the eight
supported platform/Python pairs — and then proves the offline claim rather than
asserting it: a real venv, a real `pip install`, and a recording HTTP server
configured as the index pip would use if it were allowed one. The server must
never be asked for anything. It also drives the download transaction against
every way it can fail, and covers the archive expansion refusing a member that
would be written outside its bundle.

`test_voice_bank.py` is the other one worth naming, because what it defends is
arithmetic nobody can see. It hand-writes a real ONNX `ModelProto`, derives an
extended-speaker copy of it, and asserts that exactly one metadata string
changed and that the derivation is byte-identical twice running. Then it fills
every official and reserved slot with a marker only that slot should hold and
reads them back at their expected offsets — so "af_heart is still speaker 3" and
"the clone in slot 2 is at speaker 55" are numeric claims rather than hopes.
Rollback is tested by promoting a bank and putting the previous bytes back.

The rest are ordinary. `test_voice_runtime.py` drives a real subprocess
speaking the real framed protocol — a fake worker that implements the framing
independently, so the protocol is checked against something other than itself —
and covers the handshake refusing a non-CPU provider, a missing parent-death
mechanism, a mismatched protocol and the wrong models; one restart after an
unexpected death and no more; the escalation to `terminate` and then `kill`
inside a bounded time; and, in two places, that a process which fails after
`Popen` is stopped before its handle is dropped. It also drives a whole streaming turn through that subprocess and asserts the
things gate 1 exists for: audio arrives before the turn is finished, a cancel
reaches the worker while it is computing and stops it without killing the
process, `status()` still answers during a synthesis, a speaker the bank does
not have is refused rather than quietly swapped for speaker 0, and frames for a
turn nobody is listening to are dropped.

`test_voice_clone.py` runs a Storytime-shaped script that forks a child of its
own, and asserts that Abort and WebUI shutdown each end the whole process group
— checking `/proc` state rather than `kill(pid, 0)`, because a killed orphan is
a zombie until something reaps it and a zombie answers the easy question wrong.
`test_voice_api.py` runs the
routes on a real FastAPI app at the origin root *and* mounted under a subpath,
refuses a foreign origin and a missing page token, and holds the line that there
is no sign-in gate: a WebUI with `--gradio-auth` configured still serves a page
that carries the token, and no route can answer 401. `test_voice_ui.py` walks the built
Conversation panel and asserts the speech marker is attached with `.success()`
rather than `.then()`, on all five reply paths, as one shared handler.
`test_voice_engines.py`, `test_voice_engine_surfaces.py` and
`test_voice_lab.py` defend the engine boundary from three sides. The first
asserts the rules — one engine selected, no cross-engine fallback, per-engine
state that cannot overwrite the other's, and a speech-to-text stack that does
not move when the engine does. The second renders every surface on both engines
and reads the markup and the payloads for leakage, because "absent rather than
hidden" is only checkable by looking. The third moves every Lab control, runs
auditions, and then hashes the production asset, reads back the default profile
and resolves a Conversation turn to prove none of it went anywhere — including
an assertion that the module has grown no `save`, `apply` or `promote`.

`test_voice_sopro_worker.py` measures the delivery DSP rather than describing
it. Sopro has no speaking-rate parameter, so Speed is Voice Chat's own
time-scaling, and the obvious implementation transposes the voice. The test
synthesizes a 220 Hz tone, pushes it through in deliberately awkward chunk
sizes, and measures the fundamental at 0.8×, 1.0×, 1.25× and 1.5× — and again
with pitch shifts composed on top. Speed must not move the fundamental, pitch
must not move the duration, and the largest sample-to-sample step must stay
where the source's own is, which is what "no click between streamed chunks"
means when it is a number.

`test_voice_independence.py` reads the import graph: no voice module may import
the memory planner, the broker, the execution plan or the LLM runtime at any
depth, only the model manager may import a network transport, and the worker
imports nothing but the standard library at module level. `test_voice_chat_js.py`
runs the browser script under node against a DOM whose clock and timers a test
controls, and covers the slide-to-talk contract, 48 kHz being resampled to 16,
the composer being appended to rather than replaced, auto-send pressing the
existing button and only when the setting says so, a token never being spoken
twice, and a Gradio update never installing a second set of pointer listeners.

Progressive expert offload is covered on both sides of the estimate.
`test_llm_context.py` holds the arithmetic to the design intent's formula —
linear in the number of blocks moved, clamped at both ends, discounting nothing
when the header will not say how many blocks there are — and checks that a
calibration recorded at one split is never read back at another.
`test_llm_runtime.py` drives the ladder itself: the fewest blocks that cover the
shortfall, more for a bigger shortfall, `--cpu-moe` only once every block has to
give them up, whole blocks only after that, the two-block step a failed start
forces, and the three builds it has to survive — one with both flags, one with
only the older one, and one with neither. The measured-speed store is checked
for the property the placement key exists to give it: two placements of one
backbone never average into one number.

Creative Mode adds three kinds of test. `tests/test_krea_creative.py` measures the
Director over hundreds of rolls, because its promises are properties of a
distribution rather than of a function: that a bare "car" at Creativity 10
reaches a dozen different mediums, that a stated medium is never replaced, that
a Natural axis produces no line at any position, that Fixed survives Creativity
0, that a fixed Creative seed reproduces the recipe *and* the derived writer
seed, and that recent variants are avoided at 10 without the pool ever emptying.
It also counts model calls — always exactly one per roll, at every position —
checks Creativity 1 as a payload *and* as a message, and reads the package's own
`acceptance_cases.json`, failing if the data grows a promise no test claims.

The same file covers the control surface and the round trip. An excluded
treatment is asserted never chosen over three hundred rolls; excluding an entire
axis is asserted to skip it, say so, and not cost another axis its line; a fresh
install is asserted to direct nothing at any position. The compact panel is
driven the way a browser drives it — add a direction, change its mode, exclude
something, return it to Natural — and what is checked each time is which rows and
editors the render makes visible. Profiles are saved, reloaded from the file,
deleted and nominated as the default, including a store that will not parse and a
default that has been removed behind the panel's back. And the reproduction fix
has its own end-to-end case: one Creative image, its infotext parsed as a paste
would parse it, Creative Mode found switched off, Generate pressed, and the
prompt handed to the image model asserted byte-for-byte identical with the writer
never called.

`tests/test_krea_creative_js.py` runs the browser file under node against a
synthetic clock and a fake page. What it defends is an absence: a click
dispatched at the real listener list has to reach the native submission, no
timer may be armed by a press or by an hour of nobody touching anything, and the
hidden roll button the old gate pressed has to go unpressed. Those are the
properties that make a generation survive a hidden tab and a closed one. It
skips where node is absent, as `tests/test_llm_studio_js.py` does. `tests/test_llm_studio_live.py` goes one step further for the conversation's action row: it runs the real script on a real Gradio 4.40.0 page in Chromium (`tests/live/llm_studio_row_live.py`) when `MC_GRADIO_PYTHON` names a venv that has Gradio 4.40.0 and Playwright, and skips otherwise — because a node stand-in for Gradio's bubbles passed a build on which no tap worked. Each of the four real-Gradio checks runs twice: on stock Gradio 4.40.0's page bundle, and on the bundle as Forge Neo serves it since 2026-11-30 (its `GradioFastPropChangeMiddleware`), installed from the Forge Neo checkout `MC_FORGE_ROOT` names (`tests/live/forge_bundle.py`; skipped without one). The second run fails when Forge's patch no longer applies to this Gradio, since then the user's page runs stock code again.

`tests/test_krea_progress.py` covers the other half of the same change: that the
roll reports itself on the bar the generation already has without ever starting
or finishing that task, and — driven on a thread with a deadline, because a
deadlock hangs a test run rather than failing it — that a roll requested from
inside a running image job completes instead of waiting for the job that is
waiting for it.

`tests/test_krea_neutralizer.py` holds Neutralize Prompt to its one authority.
The guard is driven with every way a model tidies a sentence — a synonym, a
connector, a reordered clause, a repeated word, a replacement pose, an empty
reply — and each is refused, while a deletion, the punctuation repair around
it and an unchanged reply pass; the acceptance cases that ship with the
instruction are read as fixtures, so what must survive and what must go are
asserted against the same wording the model is given. The pipeline is then
pressed through every combination of the three switches, asserting what each
language-model pass was handed and what the image model received, that a
literal, a bare tag, a region's words and the negative prompt never reach the
pass and are restored exactly once, that a refused or unavailable pass leaves
the writer the typed prompt while an Interrupt runs nothing after it, and that
the card is handed back after the last language-model phase and never between
two. The role is checked as a role: it inherits, it splits, all five ways of
partitioning three roles across servers resolve to the right number of
servers, and — with the image model resident and the free VRAM too small — the
writer's request is allowed to use LLM priority and the Neutralizer's, in the
same registry under the same setting, is not.

Three of those files are lopsided on purpose, because their failure modes are:

```
tests/test_lora_state.py       reusing prepared state that is no longer valid
                               produces a wrong image and no error anywhere,
                               so the invalidation cases outnumber the
                               preservation ones
tests/test_warming.py          warming into the reserve costs an OOM or, worse,
                               a silent spill to system RAM, so most of the file
                               is about warming *not* happening
tests/test_residency_speed.py  a warm-up that fails must cost one generation
                               rather than every one
```

One invariant in `mc_memory.py` is worth stating outright, because breaking it
cost a user every generation until they restarted the WebUI: **the cache may
release its own reference to a model, never a caller's.** `drop()` pops the
entry and stops there. It must not blank `entry.sd_model`, because an entry
handed out by `get()` is a live object someone may still be holding — and
someone is. `reinstate_pending()` looks its entry up, then stashes the outgoing
Stage 2 model, and that stash can evict the very entry it is holding: the two
models are the two largest things in the cache, and Stage 2's arrival is exactly
when the budget runs out. Blanking made the swap back install nothing, leaving
the host with no model and `forge_hash` still asserting there was one — which
`forge_model_reload()` believes, so every later generation died the same way.

The criteria that need real hardware — that an SDXL → Flux.2-Klein chain
produces coherent output, that a Krea 2 Edit refine responds to its Edit LoRA,
that a LoRA visibly affects the refined image, that a warm switch is measurably
faster than a cold disk load, that a preserved LoRA state survives 20–50
alternating jobs without drift, and that multiple Stage 2 references visibly
condition a Flux.2 Klein or Krea 2 + Edit LoRA refine — are left to manual
verification.

The LoRA details' tests (`tests/test_lora_*.py`,
`tests/test_extra_networks_folders.py`) cover the CSV library and its matching,
the Civitai scan against a stub shaped like the API, the gallery downloads
against a local server, the background jobs, the folder assignments and the
filter, the top-level folder buttons, the one-time carry-over from the
standalone extension, the three settings sections, and the dialog: Forge's
components moved into the columns against a stand-in of Gradio's block tree,
and the stylesheet and the script run for real in Chromium — the dialog the
window less its gutters with the theme on and off, and the drawer's folder row
hidden by Forge's toggle under the theme. The `lora_root` fixture puts the LoRA
data root under `tmp_path`.

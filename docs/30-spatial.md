# 30. Spatial: pose, depth and camera for @deepvision (2026-12-18)

Status: **built, steps 1–8 of §12, on `claude/spatial-spec-draft`, as one PR. Run for real
on a CPU, not yet on the Arc.** The three model files were fetched from their publishers,
and their sizes and SHA-256 are pinned in `spatial_worker/manifest.json` (Depth Anything V2
Small at a fixed revision, `4472b736`, not `main`). Set up installed the runtime and the
models from those addresses, and the worker ran on real photos (*Checked on real photos*,
below). The live check on the Arc and the A/B of §14 (step 9) are with you. Where the
build differs from what follows, *As built* says so.

### As built

- **No RTMLib.** The worker runs the YOLOX person detector's and RTMPose-m's ONNX files
  through OpenVINO with pre- and post-processing of its own (letterbox, SimCC decoding,
  the flip test), so nothing is installed beyond OpenVINO and NumPy (§10).
- **No Three.js.** The Spatial view's 3D skeleton is a canvas of its own, turned by a drag
  or the arrow keys (Home faces it again): 700 KB of library for a stick figure was not
  worth vendoring (§11).
- **Retries are of RTMPose-m alone**, the only pose model installed: the flip test, the
  detector's threshold and the crop's padding, ten combinations; depth at 518 or 770 (§11).
- **One-click Set up** in ⚙ Settings (§9.1), at the user's word: "if we need a setup lets
  make that, id like a one click setup for these new tools in settings".
- **Two sources for OpenMMLab's models** (2026-12-18). Your first Set up, on Windows,
  could not reach `download.openmmlab.com`: three tries, each fetching the 95 MB of wheels
  again, then *yolox_m_8xb8-300e_humanart-c2c7a14a.zip could not be downloaded
  (URLError)*. The same two zips, byte for byte, are in `Tau-J/RTMPose` on Hugging Face
  (RTMLib's author's, Apache-2.0), at revision `cd4d7095`. They are tried first, and
  OpenMMLab's server second. A failure now says why in words, and checked files are kept
  for the next press (§9.1).
- **Which four people the note holds:** the four largest by box, still numbered from left
  to right, and the rest named (*3 more people in the sidecar: 3, 4 and 7.*). A person
  with no joint seen gets no Joints line (§4).
- **Depth by part instead of the nearest and farthest point** (2026-12-18, "i was hoping
  for depth detail at a limb level. so body, head, and limbs ... it should go into the
  notes, not the sidecar"). Each person's block ends with the depth of the head, the
  torso and each segment of each arm and leg, which end of a segment is nearer, and the
  nearest and farthest of them. It is worked out each time the note is written and never kept in
  the sidecar (§4).
- **The first run on your machine, and what changed after it** (2026-12-18, "Deep vision
  seems slow for now, very slow. Can you show visually what is taking all that time?").
  The first `@deepvision` took 108.7 s: 48.4 s for depth to compile for the Arc and be
  checked against the CPU, 10.9 s for pose to compile there and fail its check, 13.2 s to
  load the language model after them, 19.5 s to read the prompt with no cache, then 9.1 s
  for the reply to read 7,834 tokens of it again. A picture of another shape (2:3) cost
  30.9 s more to compile. Built at the user's word ("build those and your recommendations
  for deepvision"):
  - **Depth at nine fixed shapes** (`DEPTH_ASPECTS`: square, 4:3, 3:2, 16:9 and 21:9,
    upright and on their side, short side 518 or 770). A picture is fitted into the
    nearest, its edges carried out over the rest, and the answer cut back to the picture
    (`depth_fit`, `depth_input`, `depth_cropped`). Each shape is compiled once, and
    OpenVINO's cache keeps it for the next session. Before, the processor's own size
    followed each picture's proportions, so every new shape of picture was another
    compile.
  - **The CPU answers while the Arc compiles.** A job wanted on the Arc whose models are
    not compiled there yet is answered by the CPU, and one thread compiles them for the
    Arc, one model at a time (`_compile_later`). The next request finds them ready. At
    start, the worker begins compiling the pose models and the last two depth shapes used
    on the Arc (`warm`).
  - **What the Arc's check found is kept** in `arc-checks.json` in the compiled-model
    cache. It is keyed by the job's model files (name and size), the GPU's name,
    OpenVINO's version and the check's own version. A job that did not match goes to the
    CPU at once in the next session; one that matched is not checked again. A compile or
    a run that failed is not kept, because it may be the machine's moment.
  - **Pose on the Arc at full precision** (`INFERENCE_PRECISION_HINT` `f32` for the
    detector and RTMPose). The joints check allows 4 grid units instead of 2 and names
    the gap it found. Your Arc's half precision had failed the 2-unit check, by an amount
    nobody recorded.
  - **The Arc picked by its name.** OpenVINO lists `GPU.0` to `GPU.4` on your machine. The
    worker takes the one whose name says Intel, Arc first (`pick_gpu`), and *worker is
    running* names it.
  - **The language model loads while pose and depth are read** (`mc_llm_sessions.preload`,
    on a thread of its own, through the card's turn as any reply takes it).
  - **The reply goes on from the last question.** llama-server resumes a prompt only from
    a checkpoint it kept: before a picture, and over the last few hundred tokens of a
    prompt. The deep look's question with the spatial operations offered is about 590
    tokens. A reply written over its end resumed from before the picture. With the switch
    on, the reply now repeats the last question's prompt exactly, then the model's answer
    to it and *[Deep vision] Now answer the message above…* (`rounds`' `ended`). Off, the
    reply is written as before.

### Checked on real photos

On 2026-12-18, in the build session's container (a 4-core Xeon at 2.1 GHz, Linux,
Python 3.13; OpenVINO 2026.5.1 on the CPU), Set up installed everything in 39 s, every
download matching its pinned digest. Three COCO pictures from mmpose's test data, seven
annotated people:

- **Pose:** OKS 0.90 to 0.97 against the annotations for every one of the seven, and 0.07
  to 0.37 with left and right swapped, so the decoding (letterbox, crop, SimCC, flip) and
  the person's own left and right are right.
- **Depth:** 1 nearest holds. The ground at the foot of each frame read .7 to .95 and the
  far background .01 to .06.
- **Two faults found and fixed:** the depth line called the person *nearest* when the
  ground in front of them was nearer (§6.6), and a crowd put a small figure far back in
  the note and the subject's companions in the sidecar (§4).
- **Both sources fetched for real:** from scratch, Hugging Face first, Set up took 22 s.
  With Hugging Face made unreachable, the two OpenMMLab zips came from OpenMMLab's server
  and matched their pins. Depth Anything, which has no other source, failed in words.
- **Not checked:** the Arc, the check of the Arc against the CPU (§10) and the A/B.

Source: the user's *Spatial Image Understanding and Pose Control* design intent, reviewed
against this repository at `a614482`, with the user's decisions of 2026-12-18:

- Pose is kept **in the picture notes**, only what matters at this level: head direction,
  body, arms and legs. No face, hands or feet in the note.
- The full data lives in a **sidecar** beside the notes, reachable by tool.
- The tools run on the **Intel Arc** (integrated, shared system RAM), and on the **CPU**
  when the language model is on the Arc or a model cannot run there.
- **MotionBERT is skipped.**
- Compact **SVG path data for depth** is included (§6), and so is a deterministic full-SVG
  serializer at the tool boundary.
- **One PR.**

And of the second round:

- The intent's *Galaxy* was a mistake in the intent; its corrected version says *spatial
  tool interactions*. There is no other harness.
- The inspector is in **LLM Studio's picture-notes library only**.
- The pose model is **RTMPose-m, body only** (COCO's 17 points).
- Pose runs with **every `@deepvision`** and every `.layout`, and the spatial recipes are
  dedicated calls that bring a picture's notes up to date (§7).
- Where the depth array lives is **open** (§5, §15).

And of the intent's third version (2026-12-18), which redefines depth (§6):

- **Whole-image depth vectorization is required**: every visible region -- people, objects,
  floor, walls, sky -- in one vector map that covers the frame, with holes, disconnected
  parts and invalid depth accounted for. Nothing is dropped to save room; detail is reduced
  instead.
- **Smooth depth inside a region** is a linear gradient fitted to the depth values, with
  sharp edges kept at depth discontinuities and regions split where the fit is poor. Flat
  bands remain the fallback.
- **The raw depth array is preserved**, so the fit can be checked and refined and Qwen can
  ask for exact values.

And of the third round:

- **Every spatial tool is a `@deepvision` tool** (§7): there is no other way in.
- **Depth maps are `compact` by default**, and the default is a setting (§6.5).
- **The depth map goes in the picture's note**, whole, at the quality it was made; spatial
  findings get a larger allowance than other findings (§6.6).
- **The raw array is kept on the SSD**: the tools read it after the first extraction and it
  never changes (§5).

And of the fourth round:

- **A plain `@deepvision` builds the enhanced notes**: it runs pose and a depth map on the
  message's pictures, then Qwen's looks, and everything found reaches the notes, which every
  later prompt -- a reply's own calls, the refine pass, a re-roll, a BBox layout -- reads
  (§9).
- **Enhanced deep vision is one switch for all of Conversation+** (§9.1). Off, everything
  works as it does today.

---

## 1. What this adds, in one paragraph

`@deepvision` gains spatial tools. Qwen can ask for a picture's pose and depth, which a
warm worker computes with pretrained models on the Arc or the CPU. A compact pose of each
person is written into the character's note of that picture, and the full data is kept in a
sidecar. Qwen can turn a pose, move a limb, move the camera or change the lens through tool
calls. Geometry code does the math and hands back the new coordinates. `.layout` takes its
`character` boxes from detected people instead of Qwen's guesses. An inspector in the
picture-notes library shows, retries, compares and selects the results. Prompt composition,
BBox's format, macros and the image models are unchanged.

## 2. Where it lives in what exists

| Need | Existing piece | Change |
|---|---|---|
| Tool calling | `mc_llm_deep_vision.rounds` and `plan_schema` | New tools and recipes (§7) |
| Memory | `mc_llm_picture_notes`, one note per picture and character, with findings | A pose finding per extraction (§4) |
| Full data | none | A sidecar store per picture (§5) |
| BBox | `mc_plus_layout`, a 0–1000 grid with `character`, `object` and `text` labels | `.layout`'s character boxes from code (§9) |
| Worker process | `pipeline_worker` (its own interpreter, length-prefixed JSON frames, no network) | `spatial_worker/` in the same pattern (§10) |
| Inspector | the picture-notes library (`mcMedia.notesLibrary`, `{PREFIX}/picture-notes`) | A Spatial view per note (§11) |
| Scope | @ tools are Conversation+ only (handoff 135) | Same: the spatial tools work only in Conversation+ |

## 3. Conventions (stated once, used by every tool description)

- **Image coordinates:** whole numbers 0–1000 across and down the picture, origin top-left,
  the same grid as BBox and `@deepvision`'s boxes.
- **Left and right:** joint names use the **person's own** left and right (`l_wrist` is
  their left wrist). Directions say both: *facing image-left (their right)*.
- **Subject frame (3D):** origin at the mid-hip, +Y up the spine, +X toward the person's
  left, +Z out of their chest. A positive turn about +Y turns them toward **their own
  left**. Units are relative body lengths (torso = 1.0), not metres.
- **Camera frame:** the camera looks at a target (default: the subject's mid-torso).
  `orbit` moves the camera around the subject and leaves the subject still. `turn` rotates
  the subject and leaves the camera still. Every tool description says which one it is.
- **Depth:** Depth Anything V2 output is **relative inverse depth**, normalized per picture
  to 0–1, **1 = nearest**. It cannot be compared across pictures and is not a distance in
  metres.
- **Estimated vs. known:** every result says `estimated`, and each joint carries a
  confidence. A joint the model could not see is marked `?` in the note.

## 4. The pose in the note

One finding per extraction, added with `add_finding(tool="pose")`. A finding may hold 2,000
characters; this one is about 300 per person.

```
Pose p2 (current) of @image.3, estimated. Person 1, box [120,80,520,980]:
standing, weight on left leg, right arm raised above head, left arm at side.
Head: facing image-left (their right), three-quarter, tilted slightly down.
Joints: neck 318,190; r_sho 270,230; r_elb 230,140; r_wri 250,60; l_sho 366,232;
l_elb 380,330; l_wri 372,420?; r_hip 290,520; l_hip 350,522; r_kne 286,700;
l_kne 356,705; r_ank 280,900; l_ank 362,905.
Depth by part: head .81; torso .68 (shoulders nearer than hips); right arm: upper .79,
forearm .9 (hand end nearer); left arm: upper .73, forearm ?; right leg: thigh .54,
shin .42; left leg: thigh .54, shin .43. Nearest: right forearm; farthest: right shin
and left shin.
```

- **Kept:** 13 points (neck, which is the mid-shoulder point, plus shoulders, elbows,
  wrists, hips, knees and ankles), the person's box, the head's direction and tilt, a
  one-line description of the pose, and, with depth, the depth of each part (as built:
  *Depth by part*, below).
- **Depth by part** (as built, 2026-12-18: "i was hoping for depth detail at a limb level.
  so body, head, and limbs ... it should go into the notes, not the sidecar"). On the
  depth note's scale (0–1, 1 nearest, this picture only):
  - **Head:** read at the middle of its seen points (nose, eyes, ears) and half way
    from there to each, never at a point itself. In profile the nose is the head's
    outline: through the real models it read the background behind it, .27 where the
    rest of the head read .83. A head with fewer than two points seen is not read.
  - **Torso:** read at twelve points inside the shoulders and hips. It says which end is
    nearer (*shoulders nearer than hips*) and which of the person's own sides is, when
    they differ by .05 or more.
  - **Each arm and leg:** two segments (upper arm and forearm, thigh and shin), each read
    at seven points along its middle, never at its ends, where a joint's point can sit
    on what is behind the limb.
    - A segment whose far end reads .05 or more nearer than its near end says so, by the
      end's name: *hand end nearer*, *foot end farther*, *elbow end nearer*, *knee end
      farther*. It is said as which end is nearer, not as a movement. A leg hanging
      straight down, seen from a little above, has its foot end nearer, and was not
      kicked toward the camera. Through the real models a segment's own readings wander
      by a few hundredths, hence .05 and not the .03 that names no nearest part.
    - One lying mostly inside the torso says *across the body*.
    - A segment with an end not seen is `?`; a limb with neither, *not seen*.
  - **Head against torso:** Depth Anything reads a face turned to the camera a little
    farther than the chest, about .1 in two seated people through the real models, the
    whole head evenly. That is the model's reading, not the sampling. A head .1 behind
    the torso says little.
  - **Nearest and farthest:** named from these same readings, so the line never
    disagrees with itself. Before, the note named them from single points.
  - **Small people:** a person whose box is less than 150 of 1000 tall gets the head and
    torso alone.
  - **Where it lives:** it is worked out from the pose's points and the raw depth each
    time the note is written (`mc_spatial_pose.depth_by_part`), and is never kept in the
    sidecar. A pose with no depth read for its picture has no such line.
- **Head direction is computed, not stored as face points:** yaw from the nose against the
  eyes and ears (and which ears are visible), pitch from the nose against the eye–ear line,
  roll from the eye line. It is written in coarse words: front, three-quarter, profile,
  back; up, level, down.
- **The description is computed** from joint angles (arm raised, elbow bent, knee bent,
  sitting, crouching, weight shift). Qwen does not write it.
- **More than one person:** one block per person, numbered by box from left to right. At
  most 4 people go in the note, the four largest by box (as built); the rest are in the
  sidecar, counted and named (*2 more people in the sidecar: 1 and 4.*).
- **Never overwritten:** choosing another candidate, or keeping an edited pose (§8), adds a
  new finding marked `(current)`. The old ones stay, as notes do today. The 60-finding cap
  applies as it does today.

**How a finding reaches prompts.** Today a finding is placed at the reply that found it
(`findings_for_reply`, by digest), so the prompt prefix before it never changes and
llama-server's cache holds. A pose found by `@deepvision` keeps that rule. A pose chosen in
the inspector has no reply. It is written as a **pending** finding (`reply=""`,
`pending=True`) and stamped with the digest of that character's next saved reply in a thread
that shows the picture. So a choice made in the inspector reaches the conversation with your
next message, and nothing earlier in the prompt moves.

**Notes belong to a picture and a character; the sidecar belongs to the picture.** Pose and
depth are facts about the picture, so they are computed once. Each character gets its own
note finding the first time it asks.

## 5. The sidecar

`<LLM data>/spatial/<sha256 of the picture record>/`:

- `spatial.json`: candidates, versions, the active ids, provenance and dependencies.
- `depth-<id>.npz`: the raw depth array, **float32**, compressed, at the model's working
  size (518 on the short side, about 1.4 MB raw, typically under 1 MB compressed), on the
  SSD beside the notes. It is written once, when the depth model runs, and only ever read
  after that: an edit changes the map, never the array. It is read for exact values
  (`depth_at`), finer detail (`depth_detail`), checking a map (`depth_check`), a map at
  another quality, the depth at the joints of a pose chosen or edited later, the 3D lift,
  and the inspector's depth view. Recomputing it instead would cost a second each time and
  could differ slightly from the first run on another device (the Arc or the CPU), so maps
  made from the two would not line up exactly. It is deleted with its picture's spatial
  data.
- `map-<id>.json`: the whole-image vector map at full detail (§6), a few tens of KB.

Its records:

| Id | What | Provenance |
|---|---|---|
| `p1`, `p2`, … | A 2D pose candidate: COCO's 17 body points (nose, eyes and ears included) with scores, plus person boxes | model, model size, detector threshold, input size, flip test, device, time |
| `d1`, … | A depth candidate and its array file | model, input size, device, time |
| `m1`, … | A whole-image vector depth map (§6) made from a depth candidate | source depth id, quality, bands, edge threshold, error tolerance, simplification, measured error |
| `m1.e1`, … | An edited version of a map (§6, round trip) | parent map, list of changes |
| `s1`, … | A 3D skeleton lifted from a pose and a depth | source pose and depth ids, method |
| `v1`, … | An edited version or a camera view (§8) | parent id, list of operations, camera state |

- **Active ids:** one active pose and one active depth per picture.
- **Dependencies:** when the active pose changes, every `s` and `v` made from the old one is
  marked `outdated` and kept. The inspector offers *Refresh from the active pose*. Nothing
  is deleted silently.
- **Cache:** the store is keyed by content hash, so the same picture attached again reuses
  it, and an edited picture is a new record. RAM holds at most 8 depth arrays (LRU); the
  rest are read from disk when needed.

## 6. The whole-image depth map, as vectors

### 6.1 What it is

The depth model gives one float per pixel for the **whole picture**. The vectorizer turns
that array into a set of regions that together **cover the frame**, each with a path and
either one depth (flat) or a linear depth gradient (smooth). It is an approximation of the
depth field, stated as one, and its measured error is part of the answer. The array stays
the truth (§5).

### 6.2 How it is made (deterministic, NumPy, SciPy and OpenCV)

1. **Invalid depth.** Non-finite values, and a margin the model pads in, become an
   `invalid` mask. It is a region of its own (`depth: null`), never silently filled.
2. **Edges first.** Depth discontinuities are found from the gradient of the depth
   (Sobel), relative to the local depth, above an edge threshold. Regions are never allowed
   to cross these edges, so a person's outline stays sharp against the wall behind them.
3. **Bands.** The depth is quantized into N bands (by quality, §6.5) at the array's
   quantiles, and each band is cut further along the edges of step 2. Connected components
   (`cv2.connectedComponents`) give the regions, so disconnected parts of one band are
   separate regions.
4. **Fit.** In each region, a plane `depth = a + b·x + c·y` is fitted by least squares
   (`numpy.linalg.lstsq`) to the region's actual samples, and its error (RMSE and the
   largest residual) is measured against the array.
5. **Refine.** A region whose error is above the tolerance is split -- along the line
   where its residual changes sign, else in half across its longest side -- and refitted, up
   to a depth limit. A region whose gradient is tiny is written flat.
6. **Outlines.** `cv2.findContours` with the two-level hierarchy (`RETR_CCOMP`) gives each
   region's outer boundary and its holes; `cv2.approxPolyDP` simplifies them at the
   quality's tolerance. Holes are kept as subpaths of the same path, filled even-odd.
7. **Coverage.** The map always starts with a **base region covering the whole frame**,
   at the picture's median far depth. Regions are listed in **paint order, back to front**
   (by their mean depth), so a renderer painting them in order reproduces the map and no
   part of the frame is left unpainted, even where simplification opened a gap.

A plane over a region is exactly an SVG linear gradient: the gradient runs along `(b, c)`,
and depth is constant across it. So a planar fit loses nothing in SVG. Where one direction
is not enough, the region is split (step 5) rather than given a gradient that cannot
represent it. The intent's warning stands: an SVG gradient cannot hold an arbitrary 2D
field, and the map does not pretend to.

### 6.3 In context

```
Type: Estimated vector depth map. Image: @image.3. Source: d1 → m1 (quality: compact).
Coordinates: 0–1000 across and down, origin top-left (viewBox 0 0 1000 1000).
Depth: relative inverse, 0–1, 1 = nearest; this picture only, not metres.
Coverage: entire image. Paint order: as listed, back to front. Fill rule: even-odd (holes
are subpaths). Error against the raw map: RMSE 0.021, worst region m1.14 (0.058).
Regions: 38, from 6 bands. Ask for a region in more detail, or for exact values, by id or box.

m1.0  d=.18 path="M0 0H1000V1000H0Z"
m1.1  d=.22 g=[0,0,0,700]>[.16,.31] path="M0 0H1000V700L0 740Z"
m1.2  d=.36 g=[0,700,0,1000]>[.36,.72] path="M0 740L1000 650V1000H0Z"
m1.7  d=.56 person=1 path="M180 270L310 250L400 650L170 740Z M240 400L260 400L255 430Z"
m1.9  d=null invalid path="M0 0H1000V12H0Z"
```

- `d` is the region's mean depth. `g=[x1,y1,x2,y2]>[d1,d2]` is a linear gradient: depth
  `d1` at the first point, `d2` at the second, constant across that line. A region without
  `g` is flat.
- `person=N` links a region to a person of the active pose when most of it lies inside
  that person's outline. `invalid` marks missing depth.
- Coordinates are the same 0–1000 grid as BBox, `@deepvision`'s boxes and the pose, so a
  depth region, a person's box and a layout item can be compared directly. (The intent's
  example uses 0–1; the intent leaves the convention open as long as it is stated, and one
  grid for every tool is simpler for Qwen.)

### 6.4 The tool boundary: full SVG, and the round trip

- **Full SVG** (`depth_svg`): written from the stored map by a serializer: `<svg
  viewBox="0 0 1000 1000">`, one `<linearGradient gradientUnits="userSpaceOnUse">` per
  smooth region with its two stops, one `<path fill-rule="evenodd">` per region in paint
  order, grey from depth (black far, white near, invalid a hatch pattern), and `data-id`,
  `data-depth` and `data-gradient` on each path so the depth meaning survives without the
  colours. Used by the inspector and *Export SVG*. Qwen never writes SVG markup.
- **Round trip** (`depth_map_set`): Qwen changes regions in the compact form above -- a
  vertex, a region's depth or gradient, a region removed or added. The tool validates
  (closed paths, inside the frame, depth 0–1, no self-intersection, the base region kept),
  stores a new version `m1.e1`, and answers in the compact form again. A full SVG made
  after the edit reflects the edit, and a partial excerpt is completed from the stored map
  before any full SVG is written.
- **Edits are of the map, not of the array.** The raw depth is the model's estimate and is
  never changed; an edited map says how far it now departs from it.

### 6.5 Quality and context size

| Quality | Bands | Simplification | Error tolerance | Typical size in context |
|---|---|---|---|---|
| `compact` (default) | 4 | coarse | loose | about 15 regions, 400 tokens |
| `standard` | 6 | medium | medium | about 40 regions, 1,000 tokens |
| `detailed` | 10 | fine | tight | about 120 regions, 3,000 tokens |

- **The default is a setting**: LLM Studio → Setup, *Depth map detail* (Compact, Standard,
  Detailed), beside *Picture detail the model sees*. A message can still ask for another
  (`@deepvision.depth` with "in detail", which Qwen passes as `quality`).
- `budget` (tokens) chooses the quality for Qwen: the map is made at the finest quality
  that fits, by **coarsening**, never by leaving regions out.
- **Detail is supplementary:** `depth_detail` re-vectorizes one region or box from the raw
  array at a finer quality and returns it alongside, without replacing the whole map.
- **Exact values:** `depth_at` reads the raw array -- at points, along a line, or a box's
  minimum, maximum, mean and median.
- **Verification:** `depth_check` measures a map (or an edited one) against the raw array
  and answers its error per region.
- The full-detail map is always stored (§5); the compact view is made from it on request.

### 6.6 What reaches the note

The whole map goes in the note, in §6.3's form, as a finding with `tool="depth"`, at the
quality it was made. With it, one line saying what it shows:

```
Depth d1 (current) of @image.3, estimated: nearest the person (centre-left, .56–.72),
a floor rising to the back, far wall at .18. Map m1, compact, 15 regions:
m1.0 d=.18 path="M0 0H1000V1000H0Z"
...
```

The person is called *nearest* only when no region is nearer. Otherwise the line says
where the nearest region is: *the person (centre, .57–.64), nearest at [0,240,1000,1000]
(.86)*.

**The note's allowance grows for spatial findings.** Today a finding holds 2,000 characters
(`mc_llm_picture_notes.MAX_FINDING`). A compact map is about 1,500–2,500 characters, a
standard one about 4,000 and a detailed one about 12,000, so:

- a finding whose tool is `pose` or `depth` may hold **16,000 characters**
  (`MAX_SPATIAL_FINDING`); every other finding keeps 2,000;
- the 60-finding cap counts spatial findings as it counts any other.

**Since 2026-12-19** every finding, spatial or not, holds 5,000 tokens, 17,500 characters
(`MAX_SPATIAL_FINDING` is `MAX_FINDING`; docs/28 §84): a detailed map still fits whole.

**What it costs.** A finding goes into every later prompt of the thread from the reply that
found it, as findings do today, so a compact map adds about 400 tokens to every later prompt
of a thread that showed that picture, and a detailed one about 3,000. That is why compact is
the default.

**A newer map supersedes the older one.** When a picture gets a new depth map (a retry
made active, or a map at another quality), the older depth finding is shortened to its one
line plus *superseded by m2*, so a thread does not carry two maps of one picture. This
changes text earlier in a thread's prompt, so llama-server reads that thread again once,
the next time it is used. Pose findings are handled the same way: only the current pose of
a picture is carried in full. The library keeps every version in the sidecar.

## 7. The tools Qwen operates

> **Superseded 2026-12-23 by §16.** The model is asked once for its looks, and the operations
> below are gone from `@deepvision`: `@deepvision.rotate` alone poses a person, in one answer.
> `@deepvision.pose`, `.depth` and `.spatial` stand, as does what every look carries, shorter.

**Every spatial tool is a `@deepvision` tool.** Nothing here is reachable any other way,
and like `@deepvision` itself, only in Conversation+.

- **What you type:** `@deepvision`, `@deepvision.layout` and the existing tools as today, and
  three new ones, `@deepvision.pose`, `@deepvision.depth` and `@deepvision.spatial`, which
  the @ list offers beside the others.
- **What Qwen chooses inside a `@deepvision`:** the operations below. `@deepvision`'s
  rounds stay as they are; the schema gains a `spatial` look whose `op` and `args` are held
  to a JSON schema llama-server turns into a grammar (`plan_format`). So "turn her 45
  degrees to her left @deepvision" lets Qwen choose `turn`, and `@deepvision.pose` starts
  with `pose`.

| `op` | Args | Answers |
|---|---|---|
| `pose` | `picture`, optional `retry` (§11) | §4's block for each person, and the id |
| `pose_detail` | `id`, `person` | All 17 points of that person with their scores, and the person's box |
| `depth` | `picture`, optional `quality` or `budget` | The whole-image map in §6.3's form, depth at each person's joints, and the ids |
| `depth_detail` | `map`, `region` or `box`, optional `quality` | That part re-vectorized finer, beside the whole map |
| `depth_at` | `depth`, `points`, or `line` with `samples`, or `box` | Exact values from the raw array |
| `depth_check` | `map` | The map's error against the raw array, per region |
| `depth_map_set` | `map`, `changes` | The edited map's id, in §6.3's form |
| `depth_svg` | `map` | Where the full SVG was written, for the inspector and export (never the markup itself) |
| `lift` | `pose`, `depth` | A 3D skeleton `s`: joint coordinates in the subject frame |
| `turn` | `of` (`body`, `head`, `torso`), `degrees`, `axis` (default the vertical) | A new version `v`, and its projected joints |
| `limb` | `limb` (`r_arm`, `l_arm`, `r_leg`, `l_leg`, `head`), `action` (`raise`, `lower`, `bend`, `straighten`, `forward`, `back`, `out`, `in`), `degrees` | Same as `turn` |
| `preset` | `name` (`standing`, `sitting`, `walking`, `arms_crossed`, `hands_on_hips`, `t_pose`, `kneeling`) | Same as `turn` |
| `camera` | any of: `orbit` (yaw, pitch in degrees), `distance` (in body heights), `height` (a landmark such as `face`, `chest`, `waist`, `knee`, `ground`, or a number in body heights), `target` (a landmark), `roll`, `fov` or `focal_mm`, `projection` (`perspective`, `fisheye`), `fisheye_k` (k1–k4), `relative` (bool, default true) | A new version `v`: projected joints, person box, limb paths, camera state |
| `view` | `id` | A version's state again: pose, camera and projection |
| `use` | `id` | Makes a version the current spatial context (§9) |

- **Relative by default.** `turn 45` adds 45 degrees. `relative:false` sets an absolute
  value. Limits: `turn` ±180, `orbit` pitch −80 to +80, `fov` 20–160 degrees (fisheye up
  to 200), `distance` 0.3–10 body heights. A value outside its limit is refused with a
  sentence saying the limit.
- **Edits keep the skeleton plausible.** Bone lengths are fixed from the lifted skeleton,
  joint angles are clamped to human ranges (for example, an elbow bends 0–150 degrees), and
  a clamp is reported (*the right elbow stopped at 150°*).
- **Every answer** carries the new id, what changed, the computed one-line description, and
  the projected 13 joints and box. Qwen never computes geometry.
- **Budget.** Spatial ops don't count against `budget()`'s picture looks (4, 2 or 1),
  because they show Qwen no picture. They have their own cap of 16 per message, inside the
  existing four-minute `DEEP_LIMIT_SECONDS`.
- **Pose and depth with every look:** any `@deepvision` -- a plain one, a tool such as
  `.zoom`, or `.check` -- and every `.layout` runs `pose` and `depth` (a map at the default
  quality, §6.5) on the pictures of the message (or, where it has none, the pictures the
  look chooses among) before the first round. Their results are on the wire for Qwen's looks
  and its reply, and their findings reach the notes. A picture already posed and mapped is
  read from the sidecar, so this costs a picture once (about 0.5–1.5 s the first time). A
  picture with no person in it is recorded as such, so it is not asked again, and its note
  gets no pose finding.
- **Dedicated calls that bring the notes up to date:** `@deepvision.pose`, `.depth` and
  `.spatial` (pose, depth and lift). Each runs its ops on the message's pictures and writes
  the findings to their notes even when the sidecar already has a result -- a fresh pose is
  a new candidate made active, at the settings of the last retry chosen in the inspector, so
  asking again is how the notes are refreshed. Qwen then answers in words. None of them
  spends a picture look.

Interactions from the intent, as they would run:

- *"Turn the character 45 degrees to their left"*: `turn {of: body, degrees: 45}`.
- *"Show me the same pose from a low angle"*: `camera {height: "knee", orbit: [0, -20]}`.
- *"Raise the right arm and move the camera closer"*: `limb {limb: r_arm, action: raise,
  degrees: 90}`, then `camera {distance: -0.5}`.
- *"Use this view for image generation"*: `use {id: v3}`.

## 8. 3D, camera and lens

- **Lift without MotionBERT:** geometric. Bone lengths come from standard adult
  proportions scaled to the person's torso in the picture. Each bone's depth sign comes
  from depth at its two joints, and each bone's out-of-plane angle from its foreshortened
  2D length. Every 3D joint is marked `estimated`, and a joint that was hidden in 2D is
  marked `inferred`.
- **Projection:** perspective by the pinhole formula. Fisheye with
  `cv2.fisheye.projectPoints` (equidistant model, k1–k4). A limb under fisheye is sampled
  at 16 points along its 3D bone and returned as a quadratic-Bézier SVG path fitted to
  them. Under perspective a limb stays a straight segment.
- **One camera for everything:** the same camera projects the joints, the person's box and,
  where one exists, the depth regions (as a plane at each region's depth). The note and
  every answer say that a skeleton is not a body surface: volume, clothing and anything
  hidden in the original are for the image model to invent.

## 9. Reaching generation, unchanged

How the spatial notes reach every prompt Qwen writes (checked against the code at
`a614482`):

1. **The reply after `@deepvision`** is written on the wire its rounds built
   (`mc_llm_deep_vision.rounds`), so the pose, the depth map and the looks are in view when
   it writes a call's prompt.
2. **Every later message** is built through `_as_sent`, which puts each finding at the reply
   that found it (`mc_llm_picture_notes.as_sent`, `findings_for_reply`).
3. **The refine pass and a re-roll** build their request with `plus_request`, which goes
   through `_sent` and `_as_sent` too, so they read the same notes.
4. **Order:** a reply's findings are kept (`_keep_findings`) before any job of that reply
   starts its refine pass. Today the order is not guaranteed for a job whose refine pass
   starts at once; the build makes it so and a test holds it.

What it does not do: the image model never reads coordinates or depth. The gain is Qwen's
better understanding, written as words or as BBox's boxes. Whether that makes better
pictures is measured, not assumed (§14).

- **`.layout`:** before its boxes are asked for, it runs `pose` (and uses an active pose if
  there is one). Each detected person's box goes into the layout as a `character` item, and
  Qwen writes only that item's `caption`. Since 2026-12-18 each person's head, body, arms
  and legs go in too, as part items with boxes measured from the pose
  (`mc_spatial_pose.part_boxes`, `Session.people_parts`; docs/28 §33.1). Boxes for objects and text are still Qwen's,
  because there is no object detector here. With BBox on, the macro runs that layout as it
  does today. With BBox off, the layout is kept in the note as it is today.
- **`use`:** the version's projected boxes replace the character boxes of the picture's
  next layout, and its pose block is added as a finding marked `(view v3)`, so Qwen's next
  plain-words prompt can draw on it. The prompt-writing instructions are not changed.
- **Generated pictures** can be analysed like any other: they are already candidates for
  `@deepvision`.

### 9.1 The switch: Enhanced deep vision

One switch for **every Conversation+ thread**, in the room's ⚙ Settings, beside the
character's generation settings but not one of them (it is the same for every character).
Stored in LLM Studio's preferences (`mc_llm_state`), **off** until it is turned on, so an
update changes nothing until you choose it.

**On:** everything in this document -- pose and depth with every `@deepvision`, the
`.pose`, `.depth` and `.spatial` tools in the @ list, the spatial operations offered to Qwen
inside its rounds, `.layout`'s character boxes from detected people, the spatial findings in
prompts, and the inspector's Spatial view.

**Off:** Conversation+ works as it does at `a614482`:

- the spatial worker is not started (and is stopped if it was running), so it holds no RAM;
- `@deepvision` offers its current tools only, and its schema is the current one;
- the @ list does not offer `.pose`, `.depth` or `.spatial`; one typed anyway is read as a
  plain `@deepvision`, and the status line says *Enhanced deep vision is off*;
- `.layout`'s boxes are Qwen's, as today;
- the spatial findings stay in the notes, the sidecar and the library, but are **left out
  of prompts** (`as_sent` skips findings whose tool is `pose` or `depth`);
- the inspector's Spatial view shows what is kept, read-only, and says the switch is off.

**Changing it** changes what earlier messages carry, so each thread's prompt is read again
once, the next time it is used, as after a change of emotion.

**Set up, in one press** (2026-12-18: "if we need a setup lets make that, id like a one
click setup for these new tools in settings"). Under the switch, while nothing is
installed, **Set up** says what it downloads (OpenVINO, NumPy and the three models, about
330 MB, once) and, pressed, installs them on a thread of its own -- every file checked
against its SHA-256, then a model run in the new runtime before anything replaces what
was there -- with a progress bar and its words; Settings can be closed meanwhile. When it
succeeds, the switch turns on. The switch pressed while nothing is installed is the same
one press; pressed again while it installs, it stays off once done. A failure says why,
in words and naming each address tried, and offers Set up again. Each model has its
sources in order, every one held to the same digest: the two OpenMMLab zips come from
Hugging Face first and from OpenMMLab's own server second, and Depth Anything V2 Small
from Hugging Face. A file that passed its check is kept (`<LLM data>/spatial/.downloads`)
until an install succeeds, so Set up pressed again fetches only what it lacked. Installed, the section shows the switch, **Depth map detail**, what is
installed and where it runs, **Install again** and **Remove** (pressed twice; the tools go
off, and what was kept of the pictures stays). `POST …/plus/spatial` `{"setup": true}`
(`mc_spatial_api.setup`).

**Tests:** with the switch off, a Conversation+ request is built byte for byte as at
`a614482` (the same discipline as Spatial Layout's *Off is off*, `mc_spatial.py`).

## 10. Where it runs: the Arc, else the CPU

- **Process:** `spatial_worker/worker.py`, started once by `mc_spatial_runtime.py` on its own
  interpreter, using the existing workers' framing (length-prefixed JSON header and
  payload). No network. `CUDA_VISIBLE_DEVICES` is empty in its environment.
- **Runtime:** OpenVINO alone; no ONNX Runtime-DirectML. The YOLOX person detector and
  RTMPose-m run from OpenMMLab's ONNX exports, and Depth Anything V2 Small from its ONNX
  export, all through OpenVINO, with the worker's own pre- and post-processing (as built:
  RTMLib is not used).
- **Placement, decided at each call:**
  1. If the language model is on the Arc (`mc_llm_setup_panel.current_place()` starts with
     `sycl:`), use the CPU.
  2. Otherwise, use the Arc (the GPU OpenVINO lists whose name says Intel, Arc first)
     for each model that compiles there and passes a one-picture check against its CPU
     result (joints within 4 grid units, pose at `f32`; depth correlation above 0.99).
     Until a model is compiled for the Arc, the CPU answers while one thread compiles it
     (as built, 2026-12-18). The check's verdict is kept for the next session in
     `arc-checks.json`.
  3. A model that fails either step runs on the CPU, and the reason is logged once.
  4. If the language model moves onto the Arc later, the next call moves the models to the
     CPU.
- **Warm models:** the pose model and the depth model stay compiled. The lift and the
  geometry need no model. OpenVINO's compiled-model cache lives in `<LLM data>/spatial/.ov-cache`.
- **Memory:** the Arc's allocations are system RAM, so the worker's working set is
  declared to the RAM side of the broker, like a SYCL server's. Planning budget: 2 GB;
  the measured peak is recorded in the log.
- **Concurrency:** one inference at a time in the worker. Pose and depth for one picture
  run back to back. A batch retry queues and never blocks a reply's look for longer than
  the item in progress.

## 11. Inspector, retries and candidates

A **Spatial** view in each picture note of the library:

- The picture with the active pose drawn over it (each person boxed and numbered, the
  person's left in blue and right in orange), a depth view (nearer is lighter), the full SVG
  preview of the regions with **Export SVG**, the raw numbers, and a rotatable 3D view of the
  lifted skeleton and its versions, with **Refresh from the active pose** (as built: a canvas
  of its own, not Three.js; inferred joints hollow, which way the chest faces dashed).
- **Retry ×1, ×5 or ×10** for the pose, **×1 or ×2** for the depth: each retry changes a
  real setting rather than repeating the same one, the next one not yet tried each time:
  for the pose (RTMPose-m) the flip test, the detector's threshold and the crop's padding,
  ten combinations; for depth, input size 770 or 518. They are asked for one at a time, each
  shown as it arrives, and **Cancel** stops after the one being made. None is made active.
- **Compare** two candidates side by side, then **Make active**: that adds a pending
  finding (§4) and marks dependent results outdated (§5).
- **Not from a chat:** retries need no message and no prompt.

## 12. Build order (one PR)

1. The sidecar store, its records and the compact formats (pure Python; tests).
2. The geometry: lift, turn, limb, presets, camera, perspective, fisheye, limb paths,
   the whole-image depth vectorizer (invalid mask, edges, bands, plane fits, refinement, holes, coverage), its error measure, the SVG serializer and validator (NumPy and OpenCV; tests).
3. The worker and its runtime: install, handshake, OpenVINO placement and fallback, pose,
   depth (tests with a fake worker; a live test marked `spatial_live`).
4. The notes: the pose finding, pending findings, current markers (tests).
5. The `@deepvision` tools, recipes, schema and budget (tests with a fake `ask`).
6. `.layout`, `use`, the switch (off is byte for byte today's), and the order of findings
   before refine passes (tests).
7. The inspector, its routes and its page (tests in the page harness).
8. README, Learn's guide and reference, and the CLAUDE.md row.
9. The A/B check of §14, with you, on your machine.

**Stop for one live check after step 3:** latency and accuracy on the Arc and the CPU, on
about 10 of your pictures, before steps 4–8 build on them.

## 13. Licences to confirm before shipping

- The RTMPose-m body checkpoint and the YOLOX-m person detector (Human-Art) are Apache-2.0
  as published by OpenMMLab. **Confirm each checkpoint used.** (RTMLib is not used.) The
  two files fetched are OpenMMLab's own ONNX exports, from `download.openmmlab.com`, each
  zip holding one `end2end.onnx` and its `pipeline.json`. The pipelines match the worker's
  constants. The same zips, byte for byte, are fetched first from `Tau-J/RTMPose` on
  Hugging Face, whose card says Apache-2.0.
- Depth Anything V2 **Small**: Apache-2.0, as the model card at the pinned revision says.
  Base, Large and Giant are CC BY-NC 4.0 and are not offered.
- OpenVINO: Apache-2.0. OpenCV: Apache-2.0. NumPy: BSD. (Three.js is not used.)
- Not used: CMU OpenPose, MotionBERT, RTMW and RTMW3D (whole body; the body is enough).

## 14. Targets to measure (goals, not promises)

| What | Target |
|---|---|
| Cached pose or depth answer | under 50 ms |
| Geometry operation (turn, camera, project) | under 20 ms |
| Uncached pose, one person, warm | under 300 ms on the Arc, under 600 ms on the CPU |
| Uncached depth, warm | under 500 ms on the Arc, under 1.5 s on the CPU |
| Whole-image vectorization, standard quality | under 150 ms on the CPU |
| Standard map's error against the raw array | RMSE under 0.03 on the test set |
| Better pictures (A/B) | Same message and picture with the switch on and off, about 10 pairs, normal and BBox: does the made picture keep the pose, facing, framing and who is in front? Judged by you; recorded in this document |
| First call after start (cold) | recorded, not targeted |
| Worker RAM, warm | under 2 GB, measured at peak |

Measured on a CPU on 2026-12-18 (the container of *Checked on real photos*, not your
machine), warm, five runs each:

- pose, one person: 105 to 136 ms; seven people: 189 to 235 ms;
- depth: 87 to 102 ms;
- standard vectorization: 56 to 110 ms;
- first calls after start: 1.0 s for pose and 0.7 s for depth with OpenVINO's cache
  filled, 8.5 s for depth's very first compile;
- the worker's peak: 0.87 GB.

On your machine, the first `@deepvision` after Set up (2026-12-18, before the changes in
*As built*, *The first run on your machine*): depth's compile for the Arc and its check,
48.4 s; pose's compile, check and CPU answer, 10.9 s; a picture of a second shape, 30.9 s
for depth alone. In the build container, after them, with the CPU standing in for the
Arc: the first picture of a shape was answered on the CPU in 19 s, its own CPU compile
uncached and sharing four cores with the stand-in's compile (18.6 s, once a shape); then
0.22 to 0.58 s for depth. With OpenVINO's cache filled, the CPU's compile is 0.7 s.

## 15. Open questions

None at this draft.

Settled on 2026-12-18: *Galaxy* (the intent's mistake), the inspector (LLM Studio's
picture-notes library only), the pose model (RTMPose-m, body only), when pose runs (every
`@deepvision` and `.layout`, plus the dedicated recipes), every tool under `@deepvision`,
compact depth maps by default as a setting, the whole map in the note with a larger
allowance, the raw array on the SSD, a plain `@deepvision` building the full notes, and one
*Enhanced deep vision* switch for all of Conversation+, off by default.

## 16. One pass, and a new pose by name (2026-12-23)

**Why.** "Going back and forth between the LLM is slow ... maybe we could bundle the other ones
into a single context and then allow the model to choose where it wants to zoom." Measured with
the user's model at their 3090's speeds, a message asking for every detail took 3 looks, 5
calls and about 21 s, of which 12.4 s was reading and 5.5 s was writing between looks. The
tools themselves were a small part. Two thirds of the report was the depth map's outlines.

**The order now** (`mc_llm_deep_vision.rounds`):

1. The report, worked out here: each person's pose in one line with the depth of each part, the
   depth in a line, and each picture's colours. The joints and the map's outlines stay in the
   note (§4, §6.6), and are on the wire only for `.pose`, `.depth` and `.spatial`.
2. With `.rotate`, the new pose (below).
3. One question: every look, up to the device's budget, or none. `scan` is offered only to
   `.check`, `.layout` and `.scan`: it alone costs what all the other looks do.
4. The looks, made together and shown in one turn; one that cannot be made says so.
5. `.layout`'s macro and layout questions, as before.
6. The reply. What each look showed is asked once it is shown (`saw_question`), beside the
   picture notes, and kept under that reply.

Each question goes on from the last answer; nothing sent is written over, so llama-server
reads only what is new (docs/07 §79.4). One log line gives each step's seconds.

**`@deepvision.rotate`.** "I like @deepvision.rotate to tell the LLM that i want it to use a
tool to rotate the image we are talking about", and "i don't want the LLM to call it always, or
call it by mistake". No other message is told that a new pose can be made.

- The fifteen operations of §7 are gone from the wire. By steps, the user's own example took 7
  calls and ended three-quarter with a bent elbow, while the reply said profile and straight.
- The model says the whole pose in one answer (`mc_spatial_tools.pose_schema`): facing, lean,
  head, each arm, each leg, stance and camera, each a name from a fixed list or `keep`. They
  are where a part **ends up**, never a step, so a bent arm comes out straight.
- **Every choice is listed in the question.** Held to the schema alone, the model guessed a
  word and was given the nearest: "show her from behind" came back half turned.
- **A turn by degrees is a direction in words and a number** (`TURNS`), offered only when the
  message speaks of degrees, and it stands over a facing given beside it. Given a signed
  number, the model turned "90 degrees to her own left" the wrong way, or not at all.
- `mc_spatial_geometry.repose` makes it: bone lengths kept, the head held to 80 degrees from
  the shoulders, and someone wholly in the frame kept in it.
- What comes back is measured from the skeleton made, in words the reply is told to keep to.
- The version is made active and noted, so later prompts and layouts have it. A layout keeps
  the other people. `@deepvision.pose` makes the picture's own pose current again.
- It starts from a person in a picture. Posing with no picture, and in a message without
  `@deepvision.rotate`, are not built.

**Checked on the real model** (Qwen4 35B-A3B, seconds at the 3090's speeds): the user's example, "body
turned 90 degrees to her own left and her right arm raised straight up", took 2 calls, 2,225
tokens read and 242 written, about 5 s with 2 s of pose and depth, where the operations took 7
calls and about 15 s. The skeleton came out as asked and the reply was the prompt, in the same
terms. "Every detail" of five skiers was 4 zooms asked for in one answer, 2 calls, about 5 s
before the reply where the rounds took about 15.

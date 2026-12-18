# 30. Spatial: pose, depth and camera for @deepvision (draft, 2026-12-18)

Status: **draft for review. Nothing here is built.** Built as one PR, in the layer order of
§12, with tests at each layer.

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
l_kne 356,705; r_ank 280,900; l_ank 362,905. Nearest: right hand; farthest: left foot.
```

- **Kept:** 13 points (neck, which is the mid-shoulder point, plus shoulders, elbows,
  wrists, hips, knees and ankles), the person's box, the head's direction and tilt, a
  one-line description of the pose, and the nearest and farthest body parts from depth.
- **Head direction is computed, not stored as face points:** yaw from the nose against the
  eyes and ears (and which ears are visible), pitch from the nose against the eye–ear line,
  roll from the eye line. It is written in coarse words: front, three-quarter, profile,
  back; up, level, down.
- **The description is computed** from joint angles (arm raised, elbow bent, knee bent,
  sitting, crouching, weight shift). Qwen does not write it.
- **More than one person:** one block per person, numbered by box from left to right. At
  most 4 people go in the note; the rest are in the sidecar and counted (*2 more people in
  the sidecar*).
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
- `depth-<id>.npy`: float16 at the model's working size (518 on the short side, about
  0.7 MB a picture).

Its records:

| Id | What | Provenance |
|---|---|---|
| `p1`, `p2`, … | A 2D pose candidate: COCO's 17 body points (nose, eyes and ears included) with scores, plus person boxes | model, model size, detector threshold, input size, flip test, device, time |
| `d1`, … | A depth candidate and its array file | model, input size, device, time |
| `r1`, … | Depth regions (§6) made from a depth candidate | source depth id, number of bands, simplification tolerance |
| `s1`, … | A 3D skeleton lifted from a pose and a depth | source pose and depth ids, method |
| `v1`, … | An edited version or a camera view (§8) | parent id, list of operations, camera state |

- **Active ids:** one active pose and one active depth per picture.
- **Dependencies:** when the active pose changes, every `s` and `v` made from the old one is
  marked `outdated` and kept. The inspector offers *Refresh from the active pose*. Nothing
  is deleted silently.
- **Cache:** the store is keyed by content hash, so the same picture attached again reuses
  it, and an edited picture is a new record. RAM holds at most 8 depth arrays (LRU); the
  rest are read from disk when needed.

## 6. Depth as compact geometry, and SVG

**In context**, a depth result reaches Qwen as a short header plus stripped path data:

```
Type: Estimated depth regions. Image: @image.3. Source: d1 → r1.
Coordinates: 0–1000, origin top-left. Depth: relative inverse, 1 = nearest, this picture only.
Coverage: 4 bands, largest regions only, 6 of 11 regions shown; ask for more by id.
{"regions":[
 {"id":"r1.1","band":4,"depth":0.86,"path":"M120 80L520 80L540 980L110 975Z"},
 {"id":"r1.2","band":1,"depth":0.12,"path":"M0 0L1000 0L1000 420L0 450Z"}]}
```

- **How it is made:** the depth array is split into N bands (default 4, at the array's
  quantiles); `cv2.findContours` traces each band, `cv2.approxPolyDP` simplifies the
  contours, regions under 1% of the picture are dropped, and each region's median depth is
  kept. A region overlapping a detected person carries `"person":1`.
- **What is left out:** no `<svg>` wrapper, namespace, styles, colours or transforms.
  Anything those would have meant (stacking order, depth) is a field instead.
- **Deterministic full SVG at the tool boundary:** `spatial_svg(id)` writes a complete
  document from the stored regions: `viewBox="0 0 1000 1000"`, one `<path>` per region in
  far-to-near order, grey fill from depth (black = far, white = near), and `data-depth`
  and `data-id` on each path. It is used by the inspector's preview and by *Export SVG*.
  Qwen never writes SVG markup.
- **Round trip:** Qwen can change regions as compact data (`depth_regions_set`: move a
  vertex, change a region's depth, delete a region). The tool validates the data (a closed
  path, inside 0–1000, depth 0–1, no self-intersection), stores a new `r` version, and
  answers with the compact form again. A full SVG made afterwards reflects the edit.
- **Why include SVG if nothing else reads it:** the spec asks for it, the compact path form
  is a good context format, and the serializer is about 60 lines of deterministic code
  that the inspector needs for previews anyway. What stays out is any step where Qwen
  rebuilds SVG markup itself.

## 7. The tools Qwen operates

`@deepvision`'s rounds stay as they are. The schema gains a `spatial` look whose `op` and
`args` are held to a JSON schema llama-server turns into a grammar (`plan_format`).

| `op` | Args | Answers |
|---|---|---|
| `pose` | `picture`, optional `retry` (§11) | §4's block for each person, and the id |
| `pose_detail` | `id`, `person` | All 17 points of that person with their scores, and the person's box |
| `depth` | `picture` | Depth at each person's joints, nearest and farthest, and the id |
| `depth_regions` | `id`, optional `bands`, `region`, `more` | §6's compact regions |
| `depth_regions_set` | `id`, `changes` | The new compact regions |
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
- **Pose with every look:** any `@deepvision` -- a plain one, a tool such as `.zoom`, or
  `.check` -- and every `.layout` runs `pose` on the pictures of the message (or, where it
  has none, the pictures the look chooses among) before the first round, and the pose finding
  reaches the note. A picture already posed is read from the sidecar, so this costs a
  picture once. A picture with no person in it is recorded as such in the sidecar, so it is
  not asked again, and its note gets no pose finding.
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

- **`.layout`:** before its boxes are asked for, it runs `pose` (and uses an active pose if
  there is one). Each detected person's box goes into the layout as a `character` item, and
  Qwen writes only that item's `caption`. Boxes for objects and text are still Qwen's,
  because there is no object detector here. With BBox on, the macro runs that layout as it
  does today. With BBox off, the layout is kept in the note as it is today.
- **`use`:** the version's projected boxes replace the character boxes of the picture's
  next layout, and its pose block is added as a finding marked `(view v3)`, so Qwen's next
  plain-words prompt can draw on it. The prompt-writing instructions are not changed.
- **Generated pictures** can be analysed like any other: they are already candidates for
  `@deepvision`.

## 10. Where it runs: the Arc, else the CPU

- **Process:** `spatial_worker/worker.py`, started once by `mc_spatial_runtime.py` on its own
  interpreter, using the existing workers' framing (length-prefixed JSON header and
  payload). No network. `CUDA_VISIBLE_DEVICES` is empty in its environment.
- **Runtime:** OpenVINO alone; no ONNX Runtime-DirectML. RTMLib runs with
  `backend="openvino"`, and Depth Anything V2 Small runs from its ONNX export through
  OpenVINO.
- **Placement, decided at each call:**
  1. If the language model is on the Arc (`mc_llm_setup_panel.current_place()` starts with
     `sycl:`), use the CPU.
  2. Otherwise, use `GPU` (the Arc) for each model that compiles there and passes a
     one-picture check against its CPU result (joints within 2 grid units, depth
     correlation above 0.99).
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

- The picture with the active pose drawn over it, a depth view, the full SVG preview of the
  regions, the raw numbers, and a rotatable 3D view of the lifted skeleton and its versions
  (Three.js, MIT, vendored in `vendor/three`).
- **Retry 1, 5 or 10:** each retry changes a real setting rather than repeating the same
  one: pose model size (RTMPose-s, -m, -l; -m is the default), input size, flip test,
  detector threshold, crop padding; for depth, input size 518 or 770. Results appear as they arrive, and the
  queue can be cancelled.
- **Compare** two candidates side by side, then **Make active**: that adds a pending
  finding (§4) and marks dependent results outdated (§5).
- **Not from a chat:** retries need no message and no prompt.

## 12. Build order (one PR)

1. The sidecar store, its records and the compact formats (pure Python; tests).
2. The geometry: lift, turn, limb, presets, camera, perspective, fisheye, limb paths,
   depth bands and contours, the SVG serializer and validator (NumPy and OpenCV; tests).
3. The worker and its runtime: install, handshake, OpenVINO placement and fallback, pose,
   depth (tests with a fake worker; a live test marked `spatial_live`).
4. The notes: the pose finding, pending findings, current markers (tests).
5. The `@deepvision` tools, recipes, schema and budget (tests with a fake `ask`).
6. `.layout` and `use` (tests).
7. The inspector, its routes and its page (tests in the page harness).
8. README, Learn's guide and reference, and the CLAUDE.md row.

**Stop for one live check after step 3:** latency and accuracy on the Arc and the CPU, on
about 10 of your pictures, before steps 4–8 build on them.

## 13. Licences to confirm before shipping

- RTMLib: Apache-2.0. The RTMPose body checkpoints (s, m, l) and RTMLib's YOLOX person
  detector are Apache-2.0 as published by OpenMMLab. **Confirm each checkpoint used.**
- Depth Anything V2 **Small**: Apache-2.0. Base, Large and Giant are CC BY-NC 4.0 and are
  not offered.
- OpenVINO: Apache-2.0. OpenCV: Apache-2.0. NumPy: BSD. Three.js: MIT.
- Not used: CMU OpenPose, MotionBERT, RTMW and RTMW3D (whole body; the body is enough).

## 14. Targets to measure (goals, not promises)

| What | Target |
|---|---|
| Cached pose or depth answer | under 50 ms |
| Geometry operation (turn, camera, project) | under 20 ms |
| Uncached pose, one person, warm | under 300 ms on the Arc, under 600 ms on the CPU |
| Uncached depth, warm | under 500 ms on the Arc, under 1.5 s on the CPU |
| First call after start (cold) | recorded, not targeted |
| Worker RAM, warm | under 2 GB, measured at peak |

## 15. Open questions

1. **Where the depth array lives**, and so what the depth tools can do after the first
   extraction. See the discussion of 2026-12-18; this section is written once it is settled.

Settled on 2026-12-18: *Galaxy* (the intent's mistake), the inspector (LLM Studio's
picture-notes library only), the pose model (RTMPose-m, body only), and when pose runs (every
`@deepvision` and `.layout`, plus the dedicated recipes).

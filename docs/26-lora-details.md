# LoRA Details — the standalone extension carried in, and the dialog the width of the window

The user's `SD-ForgeNeo-ExtendedLoraDetails` extension — a CSV library of what
Civitai says about each LoRA, the fetch that fills it, the gallery images
behind the prompts, the folders each UI Preset shows, and a panel of all of it
inside Forge's LoRA dialog — lives here now, as `mc_lora_*` and
`mc_extra_networks_*`. This file is the design: what was asked, what was
decided, how the dialog is laid out, where the files went, and what is
still open. Behaviour people see is in `README.md` ("LoRA Details"); the
reasoning behind a line of code is in that module's docstring.

The brief was the user's, 2026-10-23, after a screenshot of the standalone's
new panel: "it still renders everything in a narrow column in the middle of
the page." Three asks, one pull request, no phases:

1. "Move all the functionality of lora extender into the modelswitchrefiner so
   I can uninstall the lora extender repo. Make sure we keep the nice
   organization of the modelswitchrefiner repo."
2. "Update the view so that extra networks is a full page (full width) view
   instead of the current narrow strip. Feel free to completely redesign ...
   compact and easy to review content ... group similar items, as well as
   handle when content is missing. Do not remove any existing features."
3. "'show / hide' folders doesn't work in the extra networks drawer, so lets
   make sure that works. ... I'm okay with hiding all subfolders in general
   from the folder buttons. I made all lora folders model names, like SDXL,
   and I do have some subfolders like SDXL\LIGHTING, but I have no need to tap
   on it directly."

---

## 1. Decisions

| Question | Decision |
|---|---|
| Where the standalone's modules go | Flat `mc_lora_*.py` and `mc_extra_networks_*.py` at the root, one module per concern, like every other area; no package. `mc_lora_common.py` holds the logger, the settings reader and the normalisers the others share |
| The log | Through the `model_chain` logger, every line opening `Model Chain LoRA details:`; never a path, a file's name or a user's text in a line (the standing convention since handoff 47). Every line the standalone wrote with a path was rewritten to say how many, or what kind |
| Where the files go | One data root, `<WebUI data>/model_chain_lora/`, like the LLM's and the Voice Chat's: `library/`, `images/`, `cache/` (hashes, thumbnails), `preset_folders.json`, `last_used.json`. The library and the image folder can each be pointed elsewhere by a setting |
| The settings | Three sections — **Model Chain: LoRA Details**, **Model Chain: Civitai fetch**, **Model Chain: Extra networks** — every key the standalone's with `eld_` read `model_chain_lora_`, same defaults; a sentence or two under each, as the settings test holds the other sections to. Three of the standalone's settings have no counterpart: the panel they described (opened by default, opened on a match, drawn above the fields) no longer exists |
| The carry-over | Once, on the first start with the settings loaded: the standalone's files copied into the data root where nothing of the name is there yet, a setting still at its default here taking the standalone's value, the record in a hidden option. Nothing deleted; the user uninstalls the standalone. While it is still installed a log line says so, because both would draw into the dialog |
| The dialog | Not a panel under Forge's fields: the whole dialog laid out again, Forge's components moved into the first of three columns under one head row, the width of the window with the theme and without it. Nothing of Forge's rebuilt, so Save saves as before |
| The folder row | A stylesheet fix at the theme's own specificity, and a setting, on by default, that keeps the folder buttons to the top level |
| Tests | Every test of the standalone's ported into pytest style under the `host` and `lora_root` fixtures, and new ones for what was built: the move, the carry-over, the settings sections, the stylesheet and the script in Chromium |

---

## 2. The map

| Standalone (`extended_lora_details/`) | Here | Holds |
|---|---|---|
| `common.py` | `mc_lora_common.py`, `mc_lora_paths.py` | the logger, `opt()`, the host's LoRA folders, normalisers; the data root and every path under it |
| `hashing.py` | `mc_lora_hashing.py` | SHA256 and AddNet hashes, cached in `cache/hashes.json`, resolved when first needed |
| `library.py` | `mc_lora_library.py` | the CSV rows, the aliases a column may go by, matching by hash, short hash, path, name, stem |
| `civitai.py` | `mc_lora_civitai.py` | the client, the base-model gate, MOSS-Image by tensor names, the scan of a folder into a CSV |
| `descriptions.py` | `mc_lora_descriptions.py` | a model page's HTML as text (its extractor's state out of `HTMLParser`'s way) |
| `layouts.py` | `mc_lora_layouts.py` | MOSS-Image layout prompts, parsed and labelled, kept verbatim |
| `images.py` | `mc_lora_images.py` | downloads into one flat folder, presence read from disk, thumbnails under `cache/thumbs` |
| `jobs.py` | `mc_lora_jobs.py` | the one-at-a-time job runner: a fetch, a hash run, image downloads |
| `state.py` | `mc_lora_last_used.py` | the key and folder of the last fetch, owner-only |
| `render.py` | `mc_lora_render.py` | every HTML fragment, classes `mc-lora-*` |
| `details_ui.py` | `mc_lora_details.py` | the dialog: gathering, the move, population, the fetch button, the cards' bridge |
| `settings_ui.py`, `scripts/extended_lora_details.py` | `mc_lora_settings.py` | the three sections, the uploader widget, the carry-over |
| `tab_ui.py` | `mc_lora_tab.py` | the **LoRA Details** tab: Library, Preset folders, Images, Fetch from Civitai, Jobs |
| `preset_folders.py` | `mc_extra_networks_folders.py` | folder assignments per UI Preset and network page |
| `folders_ui.py` | `mc_extra_networks_folders_ui.py` | the editor of those assignments, on the tab |
| `network_filter.py` | `mc_extra_networks_filter.py` | the pages narrowed to the assignments; the folder buttons: assigned, and top-level only |
| `javascript/extended-lora-details.js` | `javascript/model_chain_lora_details.js` | the chips, the clipboard, the cards' actions, the preset watcher |
| `style.css` | `style.css`, section "Model Chain -- LoRA Details" | the fragments' rules, and the dialog's |
| `tools/civitai_lora_csv.py` | `tools/civitai_lora_csv.py` | the fetch from a terminal |

`scripts/model_chain.py` registers the three sections and the hidden record,
wraps the page class and the editor class before the page is built
(`on_before_ui`), announces the tab (`on_ui_tabs`), runs the carry-over and
loads the library once the settings are up (`on_app_started`), and cancels
the jobs and writes the hash cache out when the script is unloaded.

---

## 3. The dialog

### 3.1 Why the panel could not be widened

Forge builds a LoRA's *edit metadata* popup in `LoraUserMetadataEditor.create_editor()`:
one `Group` with class `edit-user-metadata`, a row of the name, the
description, the file table and the preview, then the training tags, the
activation text, the weight, the negative prompt, the random prompt and the
notes, then `create_default_buttons()` — Cancel, Replace preview, Save.
Forge's stylesheet gives the box 56 em. The theme (docs/24) draws the popup as
a dialog: `.global-popup` padded 24 px, its inner wrapper scrolling, and the
box `min(56em, calc(100vw - 48px))` wide, at specificity (0,3,0). The
standalone's `.edit-user-metadata:has(.eld-panel) { width: min(84em, 94vw) }`
is (0,2,0): under the theme it never applied, and the panel under the notes
stayed in the 56 em column. Hence the screenshot.

### 3.2 The move

`create_default_buttons` is the one moment Forge gives an extension inside
the dialog with every stock component built and the box still open, so
`mc_lora_details.install()` wraps it (once; `Reload UI` re-runs every script
and leaves `ui_edit_user_metadata` in `sys.modules`), and `build_dialog()`
lays the whole thing out again:

- a head row (`mc-lora-head-row`): Forge's name for the card first, then the
  title strip — Civitai's name, version, base model and creator as pills, the
  link to the page, and how the row was matched;
- a body row (`mc-lora-body`) of three columns, 3 : 4 : 6, each a card as tall
  as what it holds:
  - **File** (`mc-lora-col-file`, 280 px at least): Forge's preview and file
    table, then every field you edit in Forge's order — description, preset,
    training tags, activation text, weight, negative prompt, notes — then
    whatever else Forge or another extension put in the box before this ran
    (the random prompt row among them), in the order it came;
  - **Civitai** (`mc-lora-col-about`, 320 px): the facts, the fetch button
    when there is work for it, and the side HTML: trigger-word chips, the
    description and version notes, the negative prompt, every field of the
    row and the raw row folded away;
  - **Gallery prompts** (`mc-lora-col-gallery`, 480 px, hidden without
    prompts): the selector with stepping, the selected prompt beside its
    image with its downloads, Append and Replace, and every prompt as a
    card;
- Forge's own buttons last, across the whole width, because Forge makes them
  after the wrapper returns.

Gradio keeps the page's layout as a tree of `children` lists, read when the
configuration is built (`Blocks.get_config_file`, at launch); a component's
`parent` is the context it was made in. Moving one is taking it out of one
list and appending it to another with `parent` to match — the two writes
Gradio's own `with` blocks make — so every component keeps its id, its events
and its place in Forge's `put_values_into_components` and save handlers. A
text box Gradio has already wrapped in a pseudo `Form` (`fill_expected_parents`,
at the row's close) is moved out of that form, and a form left empty is
dropped with it; the moved boxes get their forms back by the same call on the
column. The hidden name box and the hidden button Forge opens the dialog with
stay where they are, as does any block that holds nothing visible. The row
Forge drew, now empty, is detached. The box gets the class `mc-lora-dialog`,
which is what the stylesheet widens under.

Should any of it fail — `edit_name` not found, the row not where Forge drew
it, an exception — the dialog is left exactly as Forge built it, with our
rows appended under the notes as the standalone's panel was, and the console
says so. Population is a *second* listener on the same `button_edit` click
Forge uses, so Forge's outputs are untouched and the stock dialog works if
ours raises. The whole wrapper is behind one setting, **Draw a LoRA card's
details dialog the width of the window**, on by default.

### 3.3 The width

In the stylesheet's section: the popup's inner wrapper, Forge's inline-block
at most 90% wide with 2 em of padding, is lifted to the whole width with 24 px
of padding by a `:has()` rule while it holds the laid-out box (the theme pads
the popup itself, so under it the wrapper's padding is 0); the box is 100% of
that, at specificity (0,4,0) under the theme, above the theme's (0,3,0). The
dialog is 1552 px wide in a 1600 px window either way; without the class —
the fallback, and the checkpoint and embedding editors — Forge's 56 em stands.
Gradio's Group wraps its children in a `.styler`, so no rule asks for a child
of the box; and Gradio gives every block `width: 100%`, which in a wrapping
row is a line of its own, so the name block is `width: auto` — the one rule
the first mutation check caught missing.

### 3.4 Verified

A Gradio 4.40 harness with Forge Neo's own editor, Forge's `popup()` and the
real `style.css`, in Chromium, with the theme on and off: the dialog the
window less 48 px, the three columns 356 / 467 / 687 px wide, the preview card
the column's width or gone when empty, and the standalone's 49 interaction
checks — chips, Copy, Use, Append, typing re-syncing the chips, Show more, the
negative prompt into its box, the raw row as JSON, the viewer's stepping and
the layout prompt's summary, the cards' Copy / Append / Replace / view /
download, the viewer's download and the heading's count, Replace closing the
dialog, the unmatched LoRA's fetch button queueing a job and reading *Retry*
once Civitai had nothing — all passing. Not run on the user's machine.

---

## 4. The folder row and the buttons

Forge's Tree View button (`extraNetworksControlTreeViewOnClick`) toggles
`extra-network-dirs-hidden` on the page's pane, and Forge's stylesheet hides
the folder row under it: `.extra-network-dirs-hidden .extra-network-dirs {
display: none }`, (0,2,0). The theme draws the row as a flex box of small
buttons with `:root[data-mc-theme="on"] .mc-theme-networks-page
.extra-network-dirs { display: flex }`, (0,4,0): the toggle flipped the class
and nothing changed. The fix is one rule beside the theme's at (0,5,0), hiding
the row when the pane carries the class. `tests/test_lora_css.py` toggles the
class in Chromium under the theme and without it.

The buttons: `create_dirs_view_html` walks every folder off disk and writes
one button per folder, nested ones as `SDXL/LIGHTING/`. The wrapper in
`mc_extra_networks_filter` now keeps the buttons whose label has one path
part — `SDXL/`, `/Flux/`, `Krea 2\` whichever way Forge spells it, and the
"all" button — before the preset filter runs. A LoRA in `SDXL/LIGHTING` is
still listed when `SDXL` is pressed, because Forge's button searches by path
prefix; what goes is the button the user never presses. **Show only top-level
folders in the folder buttons**, on by default, turns it off. The Tree style
of the browser draws no buttons and is untouched.

---

### 4.1 A UI Preset with a name of its own (2026-12-22)

Until Forge Neo 2.34 a UI Preset was its architecture (`krea`). Since then it has a name
(`Krea-2-Turbo`), an architecture can have several, and `shared.opts.forge_preset` is the
name. Folders assigned before the update matched no preset, so every browser showed every
network, and nothing said so. Now (`mc_extra_networks_folders`):

- `architecture_of(preset)` reads the preset's `arch` from Forge's `ALL_PRESETS`; a name
  Forge does not know, and every name on an older Forge, is its own.
- `rules_of(preset, page)`: the folders assigned under the preset's own name, else its
  architecture's. The file is not rewritten: what was assigned before works as it is.
- The **Preset folders** page offers the architectures, and any other name that has folders,
  opens on the one the active preset's folders come from (`assigned_as`) and says so.
- Conversation+'s LoRA list compares presets by architecture too (`mc_plus_loras`).

Checked on a running 2.34: with `Krea-2-Turbo` active, a folder assigned to `krea` on 2.29
narrows the LoRA panel to it; before, both test LoRAs showed.

## 5. The carry-over

`mc_lora_settings.import_standalone(opts, extensions_dir, defaults=...)`,
from `on_app_started`, when the hidden record (`model_chain_lora_import_record`)
is empty and either the standalone's folder is under `extensions/` (found by
name, case-insensitively) or an `eld_*` key is in `config.json`:

- files, where nothing of the name is here yet, never over one that is:
  `library/` and `images/` tree by tree, `preset_folders.json`,
  `last_used.json` (made owner-only again, it holds the API key) and
  `.cache/hashes.json` into `cache/hashes.json`; the standalone's code never;
- settings, each `eld_*` to its `model_chain_lora_*`: written where ours is
  still at its default and the standalone's differs from it, kept as set
  where ours was set here, and `eld_panel_first`, `eld_open_by_default`,
  `eld_open_on_match` left behind;
- the record: version, the folder it came from, when, what was copied and
  kept by kind, which settings were applied (the API key's name never
  recorded) and which kept; `opts.save()` after.

A copy that fails writes no record, so the next start tries again. The log
says how many files and settings came over and that the extension can be
uninstalled; while it is still installed, every start says its own panel and
filter run beside these.

---

## 6. Tests

`tests/test_lora_library.py` (hashing, rows, matching, descriptions, layouts,
the fragments), `tests/test_lora_fetch.py` (base models, MOSS-Image, the scan,
the jobs, the remembered key and folder), `tests/test_lora_images.py` (the
downloads against a local server, thumbnails, the bulk job),
`tests/test_extra_networks_folders.py` (the rules, the filter, the buttons,
attaching to Forge), `tests/test_lora_dialog.py` (the move against a stand-in
of Gradio's block tree, population from a real library, the fetch plan, the
patch), `tests/test_lora_settings.py` (the sections, the carry-over, the
paths), `tests/test_lora_tab.py`, `tests/test_lora_css.py` and
`tests/test_lora_details_js.py` (the stylesheet and the script in Chromium).
The `lora_root` fixture in `tests/conftest.py` puts the data root under
`tmp_path` and forgets the two stores that cache their path; the checkout
guard at the bottom of that file now watches `model_chain_lora/` too. Nine
mutations were tried; eight failed a test at once and the ninth (the name
block's `width: auto`) got its assertion.

---

## 7. Open

- The standalone extension, while still installed, wraps the same two Forge
  classes; the dialog then carries its accordion under the notes as well. The
  log says so at every start. Uninstalling it is the user's step.
- `:has()` carries the wrapper's width; a browser without it (none the user
  runs) gets the theme's dialog width with the three columns inside it.
- The gallery column's cards grid is `auto-fill` at 13.5 rem; the Gradio
  `Image` of the selected prompt is capped at 24 em. Neither was tuned on the
  user's screen.

---

## 8. The LoRA viewer, and LoRA tags at the end of the saved prompt (2026-11-03)

Two asks, one pull request, after a mockup the user approved (artifact *LoRA
Viewer Mockup*): "when a image we created is read back from .png info, all the
lora are at the front of the prompt, i want the lora to always be at the end";
and a button beside the four in the prompt tool row that opens "a lora viewer
... mostly full page (below tab bar)": every LoRA in the prompt and either
Literal box, its picture, its name, its trigger words as pills that copy, a
slider from -5 to 5 in steps of 0.05 the width of the view with a box for a
value outside it, scrolling, Cancel and Apply; "compact and mobile friendly",
round-cornered pictures, thin rows, a slider a finger can use. Asked "did I
forget anything?", the mockup added what is listed in 8.2; the user kept all of
it, answered **no** to a long press that would add a trigger to the prompt
(pills copy, nothing else), and took the upright sliders for the icon.

### 8.1 Decisions

| Question | Decision |
|---|---|
| Why the tags were in front | This extension's doing: `extra_networks.protect` brackets every bare tag in the Txt2Img prompt and `literals.restore` puts the payloads in front of the finished prompt, on every generation, Creative on or off; the saved `Prompt:` line is that string |
| Where they move | In the **saved text only**. Moving them in what Forge is given would change the whitespace an LLM text encoder may read, and so images from old seeds; the saved text costs nothing to move, and a paste of it lifts the tags in front again, so it generates what a paste of the old order did (`tests/test_saved_prompt.py` holds that over 2,500 generated prompts) |
| How | `mc_saved_prompt` wraps Forge's `processing.create_infotext` at app start and puts it back on unload, like `mc_prompt_padding`. Forge builds its text exactly as before (its `Hires prompt` comparison included, which reads the prompt as Forge has it); only the head of the result is replaced, and only when the result starts with the prompt Forge put there. Model Chain's Stage 2 infotexts call the function through Forge's module now, not a name imported from it |
| Which images | Only a generation the Krea hook lifted a tag in (`_mark_lifted`, a mark on `p`): Img2Img has nothing that lifts a tag back, so moving its tags would change what a paste generates |
| The viewer's data | The browser reads the tags (names and weights on screen at once); one `GET` per opening answers pictures and trigger words for all of them, with an 8 s deadline. Found as Forge's `load_networks` finds a LoRA (alias, or the file's name for an ambiguous alias, one rescan for a name not known yet); the card is `create_item(name, enable_filter=False)`; the triggers are LoRA Details' library, then Forge's activation text split at commas; never a file hashed |
| Its place on the page | `document.body`, fixed, under whatever tab bar is on screen, on the shared dialog layer (2000), announced with `minipaint:overlay`; Escape taken on the window's capture phase, before Forge's interrupt and the assistant's focus exit (and a guard in the assistant's `documentKey`, as for the message editor) |
| Its colours | The page theme's Gradio variables, so it follows the theme in use; the three that mean something are Gradio's orange, yellow and green (a negative weight, a LoRA not on disk, a trigger already in the prompt), each with a fallback, because every section of `style.css` after the first mention of LLM Studio is held to the host's variables by two tests |

### 8.2 What the mockup added

The bin (undoable until Apply), ↺ per row and Reset all, − and + at the
slider's ends with hold-to-repeat, a vertical swipe that never moves a slider
(`touch-action: pan-y` on the track, a finger's drag decided by its first
6 px), the value above the knob while dragging, a hollow knob past ±5 and an
orange one below 0, the tick on a trigger already in the prompt, **+N** for the
pills that do not fit, the amber row for a tag that names no LoRA, the picture's
fallbacks, two rows for a LoRA in two boxes, a tag with named weights shown
fixed, Escape as Cancel, a tap outside that does nothing (a tap outside is
Cancel since §8.7), a change of tab as
Cancel, and the assistant's panel stepping aside.

### 8.3 Tests

`tests/test_saved_prompt.py` (the move, the paste invariant, the wrapper
against a copy of Forge's `create_infotext` with its `Hires prompt` callable,
the hook's mark), `tests/test_lora_viewer.py` (the lookup, the card, the
triggers, the pictures, never hashing, the route as a plain handler; its real
FastAPI test also ran under Forge Neo's pins, FastAPI 0.127.1 and Pydantic
2.10.6), and `tests/test_lora_viewer_js.py` (the script and its stylesheet
section in Chromium on a Forge-shaped page, and the assistant's guard in node).
`tests/test_orchestration.py`'s chained-infotext test, its fixture translated
to patch Forge's module, holds the Stage 2 call. Fifty-six mutations, each
reverting one decision, each failed a test.

### 8.4 Open

- Neither has run on the user's machine. The viewer's pictures are Forge's
  `thumb` URLs and LoRA Details' thumbnails, checked against stand-ins of both.
- `inputmode="decimal"` brings up a keyboard without a minus sign on some
  phones; a negative weight past -5 is then typed with the slider at -5 and
  the box's number changed, or from a full keyboard.
- The saved text of an image made before this change keeps its tags in front;
  it pastes and generates as before.

### 8.5 Opaque, and adding a LoRA from the viewer (2026-11-04)

Asked: "please make its background opaque, right now it's transparent and I
see what's being it when it's open. I would also like the ability to add lora
from this view, but only for the model type I have in the preset. This should
work the same way as the extra networks panel. What ever lora folder I have
assigned should be the source for adding. I should be able to add one at a
time, and see a suggested auto complete when I am typing in a lora name much
like how extra networks work. Please keep it compact, mobile friendly, and
bound to the visible display area."

| Question | Decision |
|---|---|
| Why it was see-through | Forge Neo's own `style.css` ("general gradio fixes") says `--block-background-fill: transparent` on `:root` and `.dark`, and the viewer's surface was that variable. The test page had given it a colour, which is why no test saw it; the page now carries Forge's rule. The surface is the page's ground, `--background-fill-primary` |
| Where the names come from | `GET /model-chain/lora-viewer/names` (`listing`): Forge's `networks.available_networks`, kept to the active preset's folders by `mc_extra_networks_filter.active_rules` on the LoRA page and `item_allowed` -- the extra networks panel's own filter, so nothing assigned is every LoRA unless the strict reading is on, and the filter's switch turns both off. Names only, no file read, sorted, at most 20,000 |
| The tag's name | `get_alias()`, as a card press writes it (the alias, or the file's name when Forge prefers it or the alias is ambiguous); the suggestion shows the file's name and the tag's when they differ, and matches either |
| The weight | The card's *Preferred weight* (Forge's user metadata, 0 being none), answered by the details route as `weight`; without one Forge's `extra_networks_default_multiplier`, read off the page's `opts`. A weight the hand moved before the details arrived is kept |
| Where it goes | The end of the Prompt box, after Forge's `extra_networks_add_text_separator` (none at the start of an empty box or after a space), on Apply -- the saved prompt keeps LoRA tags at the end (8.1) -- never a Literal box |
| Matching | Forge's browser search: every word typed somewhere in the name or the tag; the names that start with what was typed first, then those with a word that does, then the rest, each alphabetically; eight at most |
| One at a time, compact, bound | One box under the title (38 px, 16 px text so a phone does not zoom), its list inside the dialog under it as a flex item capped at 45 % of the viewer and scrolling, the rows giving way; never a popup over the window's edge. A choice empties the box for the next |
| Already in the prompt | Marked *In the prompt*; chosen, the row it has is shown (scrolled to, flashed), not added twice |
| The keys | ↑ ↓ round the list, Enter adds the one chosen or the first, Escape puts the list away, then what was typed, before it closes the viewer (taken on the window's capture phase as before) |
| No live connection | One request with an 8 s deadline, when the box is first used in a viewer (as the viewer opens since §8.7, the box having the focus then); failed or late, the list says so and typing again asks again. The details of an added row are one more request of its own, so the full load's Try again does not cut it short |

Tests: `tests/test_lora_viewer.py` (the listing: every LoRA without folders,
only the preset's with and without subfolders, nothing under the strict
reading, the tag's name, the browser's rules asked of the LoRA page, no file
read; the preferred weight and 0 as none; the names route as a plain handler,
its failure as a sentence, a details route already there; and a real FastAPI
app answering it, run under FastAPI 0.112.2) and
`tests/test_lora_viewer_js.py` (Chromium, on a page carrying Forge's
transparent block fill: the viewer opaque; the suggestions and their order,
listed once; a chosen one at its preferred weight written at the Prompt's end
by Apply; Forge's default multiplier and separator; one already in the prompt
shown, not added; the keys and Escape; nothing matching naming the preset; a
new row taken back and Reset all; the names' deadline; on a phone the list
inside the viewer and the window, and a tap adding). Not run on the user's
machine; the user's own folder assignments and Forge's real LoRA registry were
stood in for.

### 8.6 The description from the viewer, and pictures in the list (2026-11-05)

Asked: "I want the ability to get to the extra network content description by
our new lora menu. Also, Please show the images of the lora as well in the
predictive typing area. I need to see the image next to the lora name in that
list."

| Question | Decision |
|---|---|
| Which description | Forge's own **user metadata editor** for the card -- the one its LoRA browser's edit button opens, with the description, notes, activation text and Preferred weight, and, since 51, LoRA Details' library rows, laid out the width of the window. Nothing of ours to keep in step with it |
| How it is opened | Forge Neo's `extraNetworksEditUserMetadata(event, tabname, extraPage)`, which reads the card's name off the pressed element's **grandparent** (`data-name`): the viewer hands it a small detached element whose grandparent carries the card's name (`cardEvent`), and the card's name is the file's (`card` in the details answer, `entry.name`), where the tag may carry the alias. Offered only when the page has the editor for the tab (`<tab>_lora_edit_user_metadata`) and the function, and the row's card is known |
| Where it is pressed | The row's **picture**, a button now (`.mc-lv-thumb`, a small ⓘ badge in its corner): a separate button would have taken a phone row's name. Disabled for a LoRA not on disk, a row whose card the answer did not give, or a page without the editor |
| The layers | Forge's global popup is at 1001, under the viewer's 2000, so the viewer **steps aside** (`stepAside`: dialog and scrim hidden, everything in it kept) and a MutationObserver on the popup's `style` brings it back when Forge sets `display: none` -- Save and Cancel (`_js="closePopup"`), its backdrop, and Escape, which is Forge's while the viewer is aside (the viewer's own capture-phase Escape stands down). Back, it is measured again, the LoRA's details are asked again (its activation text or Preferred weight may have changed) and its picture takes the focus. A change of tab while aside cancels the viewer as before, and its close disconnects the watch |
| The pictures in the list | The names route stays names only (a folder of thousands at once); the **details route** is asked for the names shown, 150 ms after the typing stops, one request with the 8 s deadline at a time, the names shown by then asked in turn (`askPictures`, `fetchPictures`). What it answers is kept for the viewer's life (`known`): a name seen once is drawn at once, a name the answer left out or a request that failed is drawn as its initials and not asked again in that viewer, and a LoRA added from the list fills its row from it with no request of its own |
| The list's row | A 32 px picture before the name (`.mc-lv-option-thumb`): the LoRA's picture, its initials without one, a shimmer while asked for; drawn again only when what it shows changed (`data-drawn`) |

Tests: `tests/test_lora_viewer.py` (the card named by the file's name where the
tag carries the alias) and `tests/test_lora_viewer_js.py`, whose page now
carries Forge Neo's own `gradioApp`, `popup`, `closePopup`,
`extraNetworksEditUserMetadata` and its window Escape, with a description
editor per tab (`TestTheDescription`: opened by the card's own name on Forge's
popup with the viewer aside, a change made before kept, Escape Forge's, Save,
Cancel and the backdrop bringing it back with the details asked again and the
focus on the picture, nothing to open for a LoRA not on disk, a row with no
card or a page without the editor, a change of tab while aside, a theme's
button rule; `TestTheSuggestionsPictures`: the picture first in each
suggestion, its initials without one, a shimmer first, one request for the
names shown and none again, 32 px, an added LoRA with no request of its own,
the deadline and no retry). Twenty-four mutations each fail a test; three
survived a first pass -- a size hold against a theme's button rule and a
guard behind a watch `close` already disconnects were taken out as changing
nothing, and a test of a row with no card was added. Not run on the user's
machine; Forge's real editor and its LoRA cards were stood in for.

### 8.7 The add box ready to type into, and a tap outside that closes (2026-11-06)

Two asks in one message: "When i open the lora panel we created, the text
field should be auto selected, cursor in the field, ready for me to type a
character"; and "Tapping outside of that lora pop up should close it" -- the
reverse of §8.2's "a tap outside that does nothing".

| Question | Decision |
|---|---|
| Which field | **Add a LoRA…** (`.mc-lv-add-input`), focused by `open` inside the press that opened the viewer, so a phone's keyboard comes up with it (a focus outside a press shows no keyboard on a phone). The dialog takes the focus only if the box is missing or disabled |
| The names | The box's focus lists them (`listNames`), so they are asked **as the viewer opens**, once a viewer, with the 8 s deadline -- no longer when the box is first used. An empty box still suggests nothing |
| What a tap outside does | **Cancel**, as Escape and a change of tab: nothing written. When that leaves changes unwritten the page says so (*Closed without applying: the change was not written.*, the toast), because the old rule existed so that a stray tap could not throw changes away silently |
| What is a tap outside | A trusted primary press whose target is outside the dialog and the toast, heard on the window's capture phase while the viewer is open (`onOutsideDown`), and its **click** -- the tap's last event, so nothing under the scrim gets what follows the press once the scrim is gone -- within 16 px of where it went down (`onOutsideClick`, `OUTSIDE_SLOP`). A press the browser takes for a scroll or a drag sends no click; a press begun inside the viewer (a knob dragged past its edge, a press on its foot let go on the scrim) is the viewer's |
| What under it gets the tap | Nothing on the scrim: its click is stopped. On the tab bar the click goes on, so a tab still changes the tab (which cancels the viewer as before) |
| Stepped aside | While Forge's description editor is up the page is Forge's: a press then is not recorded, and its backdrop brings the viewer back as before |
| On a phone | The viewer leaves 8 px of scrim at each side, and Chromium's touch adjustment gives a finger there to the row beside it -- as a real finger is -- so on a phone the tap outside is in practice a tap on the tab bar |

Tests: `tests/test_lora_viewer_js.py` -- `TestATapOutside` (Cancel with the
toast and the tap taken, the focus back on the button and Escape Forge's
again; nothing changed and nothing said; a swipe, a knob dragged out and a
press begun inside and let go 8 px outside are no tap; a finger on the margin
adjusted onto the viewer and on the bar closing it; a tab on the bar closing
the viewer and changing the tab; stepped aside, Forge's backdrop bringing it
back), `TestTheAddBoxHasTheFocus` (the cursor in the box after the press, the
names asked as it opens, the first letters typed suggesting; on a phone and on
Img2Img too), and `test_a_tap_outside_does_nothing` translated into the first
of those. Ten mutations: seven failed a test at once; three survived -- the
stepped-aside guard was in both handlers and the press's cancel had its own
listener, and a browser sends no click after a cancelled press -- and the
duplicates were taken out, after which the one guard left fails its test.
Not run on the user's machine or in a Gecko build.

### 8.8 The button on the line under the Prompt (2026-11-23)

> "the "lora viewer" is not appear the way i want. You can see in both narrow
> and wide view, it takes a lot of space. My idea, i want it to appear as a
> single row button that is wide as the column, just like positive prompt. It
> should appear below positive prompt, everything else goes below it."

**What was so.** The holder was put directly after the Negative Prompt's block
-- inside the form Gradio wraps that block in, inside Forge's negative prompt
row -- and took "the whole line" by `.mc-lv-launch { flex: 1 1 100% }`. On a
real page Gradio's row rule on its form's children (`div.svelte-sa48pu > .form >
*`, 0,2,1: `flex: 1 1 0%; min-width: min(160px, 100%)`) outranks that, so the
button stood beside the Negative Prompt at half the width, and on a wide window
the Literal row beside both. The test page had no form wrapper and no such
rule, so every placement test passed (measured in Chromium on Gradio 4.40 with
Forge Neo's own prompt rows, `ui_toprow.create_prompts`, and its stylesheet).

| Question | Decision |
|---|---|
| Where | The child after `#<tab>_prompt_row` in the column that holds the prompt rows (`#<tab>_prompt_container`, or the Prompts accordion's column under that prompt-box style), on both tabs: Gradio's column gives every child the whole width (`div.svelte-… > * { width: 100% }`). Nothing else is between it and the Prompt |
| The rest | The Negative Prompt's row follows it, then the Literal row, which `model_chain_literals.js` now puts on the line after the Negative Prompt's row (docs/11 §11); at CFG 1 that row is put away with the box, and the Literal row is the line under the button |
| Its look | A button to look at: Gradio draws its own buttons with rules scoped to the buttons it builds, so this one wears the secondary surface's variables itself (background, line, radius, hover), 40 px tall |
| A page without Forge's prompt row | After the Prompt's own block, in its form, where `div.form > .mc-lv-launch` (0,2,1, later in the page) takes the line |
| The mark | `data-mc-under-negative` and the Literal script's reading of it are gone: nothing stands between the Negative Prompt and the Literal row any more |

Tests: `tests/test_lora_viewer_js.py`'s page now builds the prompt boxes in
Forge Neo's nesting with Gradio's row, form and column rules at their real
weight (`GRADIO_LAYOUT_CSS`); `TestTheButton` holds the line under the Prompt
on both tabs, the button's surface, CFG 1 (the empty row put away), a page
without the prompt row, and the order of the four lines with the Literal
script loaded, at 1400 px. `tests/test_literals_js.py` holds the row's anchor.
Five mutations, each failing a test.

---

## 9. Each LoRA's first image (2026-11-14)

> "Right now, it seems that it is NOT downloading the first image and detailed
> prompt of the first image for a lora. Lets make it so that atleast the first
> image (if available) gets downloaded."

**What was so.** A fetch downloaded no image at all: the standalone's design
("Gallery images are never downloaded here"), said in the module, the setting
and the tab. And the first image could be lost before that, in
`CivitaiClient.gallery_prompts`:

- one picture reaches a scan twice, in the version's own showcase list
  (`modelVersion.images`, in the order Civitai shows them) and from the gallery
  endpoint (`/images?modelVersionId=`), and the scan kept the copy seen first
  (`setdefault` by identity), the showcase one; when that copy came without
  its generation data the gallery copy's prompt was thrown away;
- an image without a prompt was not recorded at all, its address included, and
  the library (`parse_row`) keeps an image only beside a prompt;
- the order was `createdAt` ascending, which a showcase copy may lack, not the
  order Civitai shows.

Civitai's own answers could not be read from this session (the host is refused
by its network policy), so the fix holds whichever of those shapes the user's
fetches meet.

**What is built.**

- `image_aliases` and `merge_image`: copies of one picture -- the same id, or
  the same UUID in the address whatever its size options -- are one record,
  each filling what the other lacks, and a copy with no prompt takes the
  generation data of one that has it.
- `CivitaiClient.gallery` returns the prompts and the **cover**: the version's
  first showcase image, else the first image there is; first among the prompts
  when it has one, and returned whether it has one or not
  (`gallery_prompts` is it without the cover, for a caller that needs no
  more). `Resolution.cover`; the row's `cover_image_url` and `cover_image_id`,
  owned by the fetcher like its other columns.
- `LibraryRecord.cover` and `first_image`: the cover, else the first prompt
  with an image (a row from before, or a hand-made CSV with `first_image_*`).
- The fetch job ends with `download_first_images` over every row the CSV holds
  -- the ones a refresh skipped too, so an older library gets its first images
  -- each picture once, one already in the folder not fetched again, stopped
  by a cancel; the summary counts them. **Download each LoRA's first gallery
  image after a fetch** (on) under *Model Chain: Civitai fetch*. The **Images**
  page's **Download every LoRA's first image** does the same for the whole
  library (`submit_first_images`).
- The dialog: a **First image** block heads the Civitai column when the first
  image came without a prompt, so the gallery column cannot show it
  (`_first_image`, `first_image_html`). The LoRA viewer takes the first image
  for its picture when its card has none (`fallback_picture`).

**Tests.** `tests/test_lora_first_image.py`: the real client with its one
network method stood in by pages shaped like the API's (a showcase copy with
no generation data, with some but no prompt, without an id; a cover with no
prompt anywhere; no showcase; the order; the cache), the row and the library,
the downloads, the fetch job with the setting on and off, the dialog's block
and the viewer's picture. The fetch tests' `stub` fixture stands in for the
download, so no fetch test reaches the network. Fourteen mutations each fail a
test (one survived a first pass -- a showcase copy with generation data but
no prompt -- and the test was added).

---

## 10. Mixing two LoRAs (2026-11-14)

> "I would like an advanced setting as well, were i can mix lora. This is a
> whole new feature and should be a new menu in the lora details tab, where i
> can choose two lora by typing out and prefill (just like extra networks), i
> can choose their strength, and we can mix them into a single new lora that i
> can put into a choose directory in the lora directory. I should be forced to
> choose output folder everytime. I can also choose to name it something
> different. Once the lora is created, our extension should remember it was
> made by the extension, i would like a placed holder image until i set one
> myself."

### 10.1 Decisions

| Question | Decision |
|---|---|
| How two LoRAs become one | **Exactly, by putting their ranks side by side.** Forge applies a layer as `strength * alpha / rank * up @ down` (its vendored ComfyUI `weight_adapter/lora.py`); two at `s_a`, `s_b` sum, and the sum is one LoRA whose down matrices are stacked and up matrices set side by side, each up scaled by its `c = s * alpha / rank`. The larger `|c|` goes into the new alpha so the stronger LoRA's matrices are written as they were; only the weaker's up is scaled. Nothing is approximated, so no rank is asked for; an SVD to a smaller rank would lose some of each LoRA and was not built |
| One-sided layers | Matrices kept, `alpha = |c| * rank`; a negative strength flips the up matrix's sign (exact), so the alpha stays positive |
| Other patch kinds | `diff`, `diff_b`, `w_norm`, `b_norm` summed at the two strengths; a LoCon Tucker `lora_mid` folded into its down matrix exactly as Forge folds it. DoRA, LoHa, LoKr, OFT, BOFT, GLoRA, `set_weight` and `reshape_weight` refused by name: none mixes exactly |
| Naming | Forge maps `lora_unet_X`, `diffusion_model.X`, `transformer.X`, `unet.X`, `lycoris_X` and bare `X` to one weight, and two names for one weight in one file overwrite each other in its `load_lora`. Layers are matched by one canonical name and written once, in the first LoRA's spelling; a name twice in one LoRA is refused |
| Different models | A shared layer of another size refuses the mix, naming it. No shared layer and no naming scheme in common refuses it too (another model, or tools whose spellings would reach one weight twice); no shared layer in the same scheme (one LoRA on attention, one on the MLP) is mixed |
| Precision | Each layer as its inputs were; half beside bfloat16 written as bfloat16 (range), single beside either as single. bfloat16 by its bits, rounded to nearest even |
| The file | numpy, no torch or `safetensors` (neither is in the test container, and Forge needs no GPU for this). Metadata of its own: `ss_output_name` the new name (Forge reads the alias from it -- a copied one would have named the mix after its first LoRA), `modelspec.title`, `mc_mix` (JSON: made by, when, the two files, their SHA256 and strengths), and the inputs' `modelspec.architecture`, `modelspec.implementation` and `ss_base_model_version` where they agree. Never the inputs' `sshs_model_hash`, which Forge would take for the mix's hash |
| The folder | Chosen every time: the picker starts empty on every load and is emptied once a mix is queued (kept on a refusal, which made nothing). It lists the LoRA folder and every folder under it (hidden ones left out), by labels the server looks up afresh at the press, so no path comes from the page |
| The name | `mix_<first>_<second>`, shown as the box's placeholder once both are chosen; a name no folder can hold is refused, never altered; one in the folder in any case, or one Forge knows a LoRA by, refused before anything is read; the file written beside its place and hard-linked in, so it never replaces one that appeared meanwhile |
| The pickers | Gradio dropdowns that filter as typed, every safetensors LoRA Forge knows by its place under its LoRA folder. The LoRA viewer's picture-list box was not reused: the Mix page is a Gradio page, and the dropdown is Gradio's own type-ahead |
| Where it runs | The LoRA jobs' runner (one job at a time, cancellable, on the Jobs page); the page arms a Timer only while its job runs. A refusal found in the job is the job's answer, not its failure: the runner logs a failed job's traceback, and a refusal names the LoRAs and the name chosen |
| What is remembered | `mixes.json` in the data root (the Mix page's list), the file's own `mc_mix` (the dialog's **Mixed from**, wherever it is moved), and Forge's user metadata `<name>.json` when there is none: a description saying it is a mix, both activation and negative texts joined, the base model where both agree |
| The placeholder | A drawn card (two discs, each as large as its strength, the name and the two LoRAs under them) saved as `<name>.<samples_format>`, the file Forge's Replace preview writes, so a picture set there replaces it in place. Forge finds a card's picture in a *set* of extensions, in no fixed order, so a placeholder still as drawn is deleted whenever another picture is beside the mix (`sweep_placeholders`: after a mix, when the page lists the mixes, at every start) |
| Forge's list | `update_available_networks_by_names` with the new name, as Forge's own lookup of an unknown name does; the extra-network browser shows the card after its own refresh |
| The log | Counts only: "made a LoRA mix: N layer(s), M changed by both, rank up to R"; the job's own lines, on the page, name the LoRAs |

### 10.2 The map

`mc_lora_mix.py` (the file format, the layers, the mix, the names and folders,
the registry, the placeholder, the user metadata, `check`, `run`, `submit`),
`mc_lora_mix_ui.py` (the page and its handlers as module functions),
`mc_lora_tab.py` (the **Mix** page between Fetch and Jobs),
`mc_lora_render.py` (`mixes_html`, `mix_html`), `mc_lora_details.py` (a mix's
record, no fetch offered), `mc_lora_settings.on_app_started` (the sweep), and
the stylesheet's LoRA Details section (`.mc-lora-mixes`).

### 10.3 Tests

`tests/test_lora_mix.py`. The mix is checked against Forge's arithmetic written
out apart from the mixer (`forge_deltas`, the Tucker fold included): every
layer of the written file changes the model by `s_a * delta_a + s_b * delta_b`
-- shared and one-sided layers, negative strengths, kohya, PEFT and Mochi
spellings of one layer, half and bfloat16, a Tucker middle, summed diffs,
disjoint layers in one scheme. Then the refusals; the request (folders, the
pickers, every refusal before anything is read, a name in any case, the
finished file never over another); making one (its metadata, the registry,
Forge told, the placeholder in Forge's images format, yours replacing it in
place or beside it, the user metadata); the job (its summary, no name or path
in the log, a refusal as its answer); the page (the folder emptied once
queued, the name's placeholder, the tab's dropdowns); the dialog. Twenty-nine
mutations each fail a test (one survived a first pass -- a zero-strength LoRA's
diff patches -- and the test was extended).

### 10.4 Open

- Not run on the user's machine, on a real Forge or Gradio page, or with real
  LoRAs: the arithmetic is checked against Forge's formula as read from its
  source, not against a generation.
- A mix is the two ranks together; a smaller file would need an SVD and would
  no longer be exact. Not built.

---

## 11. The viewer opened on a macro's LoRAs (2026-12-22)

> "bring over the Laura viewer from the text to image page. so I can directly edit or add
> LoRa while still in the conversation+ mode"

`window.mcLoraViewer.openFor(source, opener)` opens the same dialog on a list handed to it
instead of on the prompt boxes. `source`: `line` (what it is of, *For @moss.photo*), `loras`
(its rows, `{name, weight, label}`), `names` (what **Add a LoRA…** lists, `{name, tag}`),
`weight`, `placeholder`, `empty`, `words` (the prompt a trigger word is looked for in),
`applyLabel`, `runLabel` with `runTitle` and `runs` (false greys it), `menu` (`{label, named,
act(loras, name)}`) and `apply(loras, run)`. `apply` and `act` answer a promise: the viewer is
locked while it is on its way, closes when it is kept, and stays open with its changes and
the reason when it is refused. The function says whether the viewer opened.

| | On Txt2Img and Img2Img | For a macro |
|---|---|---|
| Its rows | the tags of the Prompt and the Literal boxes | the list handed over |
| Add a LoRA… | the UI Preset's folders | the LoRAs that macro's model can load |
| The buttons | Cancel, Apply | ⋯, Apply, Apply & run, and a ✕ at the top |
| Apply | writes the tags | hands the list back |
| Announced to the Forge Assistant | as a dialog: the panel is put away | as a sheet: the panel stays |

The pictures and trigger words come from `/model-chain/lora-viewer/details` either way. A
change of what `source` or an act takes is made in `javascript/forge_assistant_compare.js`
too, its one caller.

Tests: `tests/test_plus_compare_page.py`; `tests/test_lora_viewer_js.py` holds the prompt's
side unchanged.

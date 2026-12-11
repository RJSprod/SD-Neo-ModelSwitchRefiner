# Wildcards (2026-12-11)

`__name__` in a prompt filled from a line of `wildcards/name.txt`, a draw for each
picture, in the place of the sd-dynamic-prompts extension for what it was used for:
the same files, the same names, and for a prompt and a seed the same lines. Five
parts:

| Part | Where |
|---|---|
| The engine: names, files, the draw | `mc_wildcards.py` |
| The draw in a generation | `mc_wildcards_fill.py`, `scripts/model_chain_wildcards.py`, and one call in `scripts/model_chain.py`'s `process` |
| The settings, the folder's operations and their routes | `mc_wildcards_api.py`; Settings → Model Chain: Wildcards |
| The manager on the page | `javascript/mc_wildcards.js`, the stylesheet's *Wildcards* section |
| The folder | `wildcards/`: its README is the repository's, every other file the user's (the root `.gitignore`) |

## 1. What Dynamic Prompts did, read from its code

sd-dynamic-prompts 2.x (`sd_dynamic_prompts/dynamic_prompting.py`, `process`) runs
as an always-on script's `process`, after Forge has built `p.all_prompts` (styles
applied) and `p.all_seeds`. With its defaults (random mode, no fixed seed, no
variation seed) it:

- takes the first picture's prompt and negative prompt as the templates
  (`_get_effective_prompt`: `p.all_prompts[0]`);
- sets `p.all_seeds` again (`helpers.get_seeds`): `seed + i`, or the batch's seed for
  every picture with a variation seed -- what Forge had already set;
- generates picture *i*'s prompt and negative prompt with the library's
  `RandomPromptGenerator`, picture *i* from `random.Random(all_seeds[i])`, the
  negatives from a generation of their own with the same seeds;
- with Hires. fix on, gives each picture its drawn prompt as its hires prompt when
  the hires prompt as typed was the prompt, and otherwise the hires prompt as typed,
  undrawn (`_get_hr_fix_prompts`); the negatives likewise;
- writes `Template` and `Negative Template` into the infotext only with its
  *Write raw template* setting (off by default), and sets `p.prompt` to the template.

The library, Dynamic Prompts 0.31.0 (what the extension pins): a wildcard is
`__name__`, its files are every `.txt` under the folder named by their path, lines
stripped, blank and `#` lines dropped; a name is a glob, every file it matches is
pooled, a name that matches nothing is tried as `**/name`, the pool loses its repeats
and is sorted; a line's own wildcards are drawn where it goes, from the same
`Random`, depth first. `mc_wildcards.py`'s docstring has the rules as built.

## 2. Where the draw happens

`scripts/model_chain_wildcards.py` is an always-on script with one hook, `process`,
on both tabs. Forge runs extension scripts by extension folder, then by file name, and
its own built-in scripts after every extension's, so the draw is before Forge's
*Remove Comments from Prompts* (a wildcard inside a comment is not drawn, as Dynamic
Prompts' parser never reached one) and after every picture's prompt and seed exist.
Model Chain's own `process` comes first and records Stage 2's prompt from
`p.all_prompts`; it calls `mc_wildcards_fill.fill(p)` itself as its first act on a
chained generation, so the recorded prompt is the drawn one, and the script's own
call then returns at once (`MARK`: the prompt list the run's draw left; a loopback's
next pass builds a new list and is drawn again). What this extension writes into the
prompt itself -- Creative Mode's prompt, the Literal boxes put round it, a literal
command restored -- is written in `before_process`, before Forge builds
`all_prompts`, so a wildcard in any of them is drawn as the prompt's are.

`fill` draws with one `mc_wildcards.Library()` a run (every file read once, then
kept), never raises -- a failure is one log line with its kind, and the generation
goes on with its prompts as Forge built them -- and changes nothing until everything
is worked out, then assigns the lists.

Since 2026-12-11 Style Variables' `process` runs before either of this extension's
drawing scripts, as it ran before Dynamic Prompts' (§8.3).

## 3. What is drawn, and where it differs from Dynamic Prompts

The same:

- picture *i* from `random.Random(seed_i)`, `seed_i` the seed its infotext records
  (`p.all_seeds[i]`, else `p.seed + i`); the negatives from a `Random(seed_i)` of
  their own;
- Hires. fix by `_get_hr_fix_prompts`'s rule, picture by picture;
- the prompt as typed in the infotext -- since 2026-12-11 under this extension's own
  keys, for every picture (§8), where Dynamic Prompts wrote `Template` and `Negative
  Template` behind a setting that was off.

Deliberately different:

- **each picture's own prompt is drawn**, where Dynamic Prompts drew the first
  picture's for all of them: a batch whose pictures were given different prompts (a
  prompt matrix, an X/Y/Z plot, Forge's own batch from a file) keeps them;
- **seeds are never written** (Dynamic Prompts set `all_seeds` and `all_subseeds`
  again, to the same values in its default mode);
- **`p.prompt` is left as typed** (Dynamic Prompts set it to the styled template);
- **a prompt with no wildcard is not touched at all**, the same list object left;
- the prompt as typed is written for every picture, wildcard or not, under keys of
  this extension's own, the Literal boxes with it (§8);
- **only `__name__` is read**: `{a|b}`, `${...}`, `%{...}`, Jinja and the JSON and
  YAML wildcard files are left as written, which also lets a wildcard sit in a
  layout's JSON, where Dynamic Prompts refused the whole prompt at its first brace;
- **a wildcard with no lines stays as written** and the picture's comment says which
  (`No wildcard file has lines for __a__; it stays in the prompt as written.`);
  Dynamic Prompts did the same silently;
- **a comment is left in the prompt** for Forge's *Remove Comments from Prompts*
  (`enable_prompt_comments`, on by default), which runs after every extension's
  script; with that setting off, a comment's words reach the model, where Dynamic
  Prompts' parser took them out itself. A wildcard inside a comment is drawn by
  neither;
- a line naming its own file, or a ring of files, stops at depth 32
  (`mc_wildcards.MAX_DEPTH`) and stays as written, where Dynamic Prompts recursed until
  Python gave up.

Not drawn, as under Dynamic Prompts: a wildcard in Model Chain's Stage 2 prompt box
(Stage 2 runs without scripts); the Stage 2 pair Krea's literals hand down
(`mc_lora.stage1_inheritable`); and a prompt Creative Mode writes for a later batch
(`before_process_batch`), which it writes after `process`.

## 4. The settings

`mc_wildcards_api.SECTION`, *Model Chain: Wildcards*, registered like the Gallery
Quadrant's, its own section:

| Key | Default | |
|---|---|---|
| `model_chain_wildcards` | `True` | *Fill __wildcards__ in prompts* |
| `model_chain_wildcards_manager` | -- | the manager's row: Forge's `OptionHTML` (`do_not_save`), the markup `manager_markup()` |

*Write the prompt as typed into the infotext* (`model_chain_wildcards_template`, off),
which wrote Dynamic Prompts' `Template` keys, was taken out on 2026-12-11: the four keys
of §8 are written for every picture. A value saved for it stays in the settings file and
is read by nothing.

Forge draws an HTML row as a dotted box 48 em wide (`#settings .settings-info`), on
the block and again on the `.prose` inside it, and colours every `span` of the page
(`#settings span`); the stylesheet takes the row to its column's width, and the page
script draws no coloured text in a span. Gradio's `.prose` rules (every element's
colour, a button's and a box's margin) are passed by starting every rule at
`.mc-wildcards[data-view]`.

At the start, when our setting is on and an enabled extension's folder holds
`dynamic-prompts`, one warning: both fill `__name__`, so a batch draws what neither
would alone -- where this extension's scripts run first, as its folder's name sorts
on the user's machine, Dynamic Prompts then fills every picture again from the first
picture's drawn prompt; turn one off.

## 5. The routes

Under `/model-chain/wildcards`, every handler a plain `def` (Starlette runs it in its
threadpool, off the event loop), `Request`, `JSONResponse` and the upload's
`UploadFile`, `File`, `Form` module globals (FastAPI resolves a postponed annotation
against the module), every POST refused unless it came from this WebUI's page
(`mc_gallery_quadrant.same_origin`), every answer `Cache-Control: no-store`, every
refusal `{ok: false, error, code}` with a sentence the page shows and the log has
once (`mc_log_shown`), and a failure `500 {code: "failed"}` logged by its kind alone.

| Route | Asks | Answers |
|---|---|---|
| `GET /list` | -- | `{ok, folder, found, files: [{name, lines, distinct, size, modified, version, callable}], count}`, sorted as a person sorts |
| `GET /file?name=` | a name | `{ok, file}`: the list's fields and `text`, `too_large`, `undecodable`, `inside`, `repeated: [{text, count}]`, `repeated_total`, `warnings: [{kind, message, lines, count}]` (`kind` one of `variable`, `wrap`, `choice`, `braces`, `nothing`) |
| `POST /write` | `{name, text, create?, version?}` | `{ok, file, created}`; `exists` (409) for New over a file, `changed` (409) when `version` is not the file's now, `large` (413) past 2 MB |
| `POST /upload` | multipart `files` (several), `replace` | `{ok, files: [{file, name, result, reason}], added, replaced, exists, refused}`, `result` one of `added`, `replaced`, `exists`, `refused` |
| `POST /delete` | `{name}` | `{ok}`; a folder left empty goes too |
| `POST /rename` | `{name, to}` | `{ok, name, file}`; a `/` moves it into a folder, never over another file |
| `POST /refresh` | -- | the list, every file read again |
| `POST /import` | -- | `{ok, found, same_folder, copied, same, different, failed, others}` |
| `POST /try` | `{template` or `name, seed?, count?}` | `{ok, seed, template, pictures: [{seed, text}], names, missing}`; picture *i* from seed + *i*, at most 10, a missing seed or -1 drawn |

Names: `\` read as `/`, `.txt` taken off; letters, digits, spaces and `- _ . ( )`,
`/` between at most eight parts of at most 100 characters, 200 in all; not `..`, not
`__` (a prompt could not call it), not ending with `_`, no part starting or ending
with a space or a dot, no Windows device name. A name holding `(` is listed with
`callable: false`: Dynamic Prompts read `__name(...)__` as a call, so only a pattern
reaches it. Caps: 2 MB a file (a larger one is listed and drawn from, not sent), 16
MB and 200 files an upload. A save writes UTF-8 with `\n` line breaks, through a
file beside it and a rename, so a draw never meets half a file; an upload keeps the
bytes it was sent; a file reached through a link out of the folder is read and drawn
from and never changed. The import copies Dynamic Prompts' folder -- its
`wildcard_dir` setting, else its extension's `wildcards` -- keeping names and folders
exactly, never over a file here.

## 6. The page

`javascript/mc_wildcards.js` draws one manager into every row `[data-mc-wildcards=
"settings"]` it finds (at load, `onUiLoaded`, `onAfterUiUpdate`, changing nothing on
a settled page), reads its list the first time the row is seen (an
`IntersectionObserver`), and lets go of a manager whose row the page drew again.

`window.mcWildcards`:

| | |
|---|---|
| `version` | 1 |
| `open(options)` | the manager on the pop-over (`mcSheet.open`, `name: "wildcards"`), from any tab and whether or not the Settings page was built or seen; `options.name` opens that file; a second call is the same sheet; null without `mcSheet`. Conversation+'s @ list calls it with nothing |
| `mount(element, view)` | a manager drawn into an element |
| `scan()` | draws every row that has none |
| `state()`, `debug()` | `{version, managers: [{view, files, loaded, current, dirty, drawn}], requests, last, sheet, notes}` |

Every request is one `fetch` with a deadline (20 s; 2 min for an upload or an
import), aborted when it passes; nothing polls and nothing is held open. A refusal is
the server's sentence, in the log already; a request never answered, one the server
never worded, and every amber line of the page's own go to the log through
`mcShown`, words of the page's alone (an upload's refused files are counted there,
never named). A file is not left with changes unasked: on the Settings page a row
in the pane (Keep editing, Discard, Save), on the pop-over the sheet's own question;
Escape is Keep editing. Ctrl+Enter in the text box saves and stops there, because on
Forge's document it is Generate.

## 7. Checks

- `tests/test_wildcards_equivalence.py`: the engine against Dynamic Prompts 0.31.0
  itself -- `tools/make_wildcards_fixture.py`, run in a venv with `dynamicprompts`
  0.31.0, records 21 prompts over 8 seeds and three pictures (504 prompts) from a
  folder of 15 files that holds the awkward cases (comments, CRLF, a BOM, bytes that
  are not UTF-8, a file naming itself, repeats, folders, globs, a name no file has);
  every one drawn the same, prompts with comments compared as a tokenizer reads them.
  The tool makes the fixture again byte for byte.
- `tests/test_wildcards_fill.py`: the draw in a generation, batches of the fixture's
  prompts through the hook, the negatives, Hires. fix, no `Template` written, once a run,
  what is said and logged, the script, Model Chain's `process` recording the drawn
  prompt, and a Literal box's wildcard drawn after Creative Mode's hook has put the
  box in the prompt.
- `tests/test_wildcards_api.py`: names, every operation, and the routes as FastAPI
  reads them, and on a real FastAPI app where one is installed.
- `tests/test_wildcards_page.py`: the manager in Chromium on a page shaped like
  Forge's Settings page, served by a server in the test's process whose every
  request is the real operations against a folder of the test's own; Playwright's
  interception was not used because Chromium leaves a file's bytes out of an
  intercepted request's body.

Every check was put to the mutation that must break it, one at a time: 39 on the
server's side (the draw, the operations, the routes, the hook, Model Chain's early
draw, Creative Mode's Literal boxes) and 36 on the page's (29 of the script's, 7 of
the stylesheet's), each failing a test -- two only once a test was written for it (a
second call in a run saying again what the first left as written; a refusal the
server never worded, logged from the page). One more changed nothing and its code
was taken out: the text box's `white-space: pre`, which the script's `wrap="off"`
already gives it in Chromium and Gecko, and whose mutation the wrap check now
catches. The conftest guard's new entry was checked by a test that writes into the
checkout's `wildcards/`: an error with it, a pass without it.

Once, and not as a committed test: the manager on a real Gradio 4.40 Settings page
built as Forge Neo builds it (`create_setting_component`, `OptionHTML`, Forge's
`gradio-*` classes), Forge Neo's own `style.css` linked before this one, on the stock
bundle and on Forge's patched one -- the row as wide as its column with no dotted
box, Gradio's button rules passed, nothing asked before the row was seen, a save by
Ctrl+Enter that Forge's Generate never heard, and the pop-over opened from another
tab on a file and put away by Escape.

## 8. The prompt as typed, and Style Variables first (2026-12-11)

> "I want sv_prompt as a fallback. From now on, when user creates an image, our extension
> should add its own field ... maybe better yet msr_prompt_positive, msr_prompt_negative,
> and two more for literals!"

> "i have older picture that use this feature ... i expect those old picture to be able
> to read to recreate exactly in forge."

### 8.1 Four keys in every picture

A picture's `Prompt:` line is the prompt the model was given: every `__wildcard__`
drawn, the Literal boxes merged in (Creative Mode's hook puts them round the prompt in
`before_process`). Pasted back, it makes the same picture only by luck and never another
of its kind. So `mc_raw_prompt.record` writes the four boxes exactly as typed into
`p.extra_generation_params`, called from the Krea script's `before_process` on Txt2Img,
which holds the Literal boxes, and from the wildcards script's on both tabs:

| Key | The box |
|---|---|
| `msr_prompt_positive` | Prompt |
| `msr_prompt_negative` | Negative Prompt |
| `msr_literal_positive` | the Literal box put in front of the prompt |
| `msr_literal_negative` | the Literal box put after it |

Each only when its box held more than spaces, so an ordinary picture says nothing of a
box it left empty, and a picture that has any of the four is one of ours: a box it does
not name was empty. The first write of a key wins, so the wildcards script's call, after
the Krea script has merged the literals into the prompt, changes nothing already written.

### 8.2 Read back on a paste

`mc_saved_prompt.on_infotext_pasted`, which runs after every other extension's paste
hook, calls `mc_raw_prompt.on_paste`: each of the four goes back into its own box
(`Prompt`, `Negative prompt`, and the Krea panel's two Literal boxes), so the seed draws
the same lines again and a new seed draws new ones. A picture whose prompt Creative
Mode, Spatial Layout or Neutralize Prompt wrote keeps the rule it always had
(`mc_infotext`): its finished prompt comes back and the feature is switched off, because
writing it again would not write the same words.

Img2Img has no Literal boxes, so its Prompt is the prompt as typed with the literals
round it, as Txt2Img's hook put them, and its own `[[...]]` commands resolved as that
hook resolved them (`prompt_without_boxes`, from `mc_saved_prompt`'s wrapper of Forge's
`connect_paste` for that tab): Send to img2img gives the words the picture was made
with, as it always did, with its wildcards to be drawn again.

A picture made before has none of the four. Its prompt as typed is read
(`mc_raw_prompt.read`) from Style Variables' `sv_prompt` and `sv_negative`, then Dynamic
Prompts' `Template` and `Negative Template`, else the prompt recorded. One line in the
log says which, with no words of the prompt.

### 8.3 Style Variables before the draw

SirVeggie's Style Variables (`extension-style-vars`) puts a saved text in place of
`$name` in its `process` and records the prompt it was handed as `sv_prompt`. Forge runs
the extensions' `process` in the order of their folders' names, so on the user's machine
`extension-style-vars` ran before `sd-dynamic-prompts`: a `$name` was put in, then any
wildcard it held was drawn, and `sv_prompt` kept the wildcards as written. This
extension's folder sorts before both, so its draw ran first: a wildcard inside a `$name`
was never drawn, and `sv_prompt` held lines already drawn.

`mc_script_order` wraps Forge's `script_callbacks.sort_callbacks` (installed by
`scripts/model_chain_wildcards.py`, put back on its unload): for the `script_process`
list alone, where Style Variables' callback would run after the first of this
extension's two drawing scripts (Model Chain's own `process`, which draws first on a
chained generation, and the wildcards script's), it is moved to run just before it.
Nothing else moves; nothing moves without Style Variables or when it already runs first;
a user's own order from Settings → Callbacks is applied by Forge before this. Style
Variables is found by its script's file name and class (`style_vars.py`, `StyleVars`),
never by its folder's name, which a user may have cloned under another; this
extension's scripts by their own folder. One log line says the order was changed.

### 8.4 Checks

- `tests/test_raw_prompt.py`: the four keys written as typed and only for a box that
  held something, the first record kept, the paste on both tabs, Creative, Spatial and
  Neutralize pictures left to their rule, the fallback order, Img2Img's prompt with its
  literals round it.
- `tests/test_script_order.py`: the order (moved, not moved, found by file and class,
  never by folder), the wrapper on Forge's own keywords and categories, its install
  and unload from the wildcards script.
- `tests/test_saved_prompt.py`, `tests/test_krea_literals.py` and
  `tests/test_wildcards_fill.py`, translated where they wrote or read `Template`. The
  last's four checks of the setting that wrote it are two: the fill writes nothing into
  the infotext, and the setting is gone.
- `tests/test_krea_creative.py`, `tests/test_krea_neutralizer.py` and
  `tests/test_krea_spatial.py`, translated where they held that a generation writes
  nothing into the infotext: every picture whose boxes held words now records them,
  so those checks set the four keys aside (`typed_aside`) and hold the rest as before.

Every check was put to the mutation that must break it: 34, each failing a test but two
-- one took out a guard that changed nothing (a transformed picture was already left by
the reading), and its code was removed; the other, the wildcards script's install, was
caught once its test asked for the wrapper itself.


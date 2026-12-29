# Hosting the Lobe theme — a review of `sd-webui-lobe-theme` 3.5.4, and what it takes

Written 2026-10-13 against the user's own copy of `lobehub/sd-webui-lobe-theme`
(the `main` branch as a zip: `package.json` says 3.5.4, the changelog's last
entry is 2024-05-24) and against Forge Neo's loader as read the same day from
`Haoming02/sd-webui-forge-classic`, branch `neo` (`modules/ui_gradio_extensions.py`,
`modules/scripts.py`, `modules/extensions.py`).

The question asked: *could this extension be the theme's host — run it, import
everything Lobe has including my settings, so I can uninstall the original and
only this extension controls the theme — so seamlessly that Mini Paint NEO
needs no change?*

The short answer is **yes**, and most of it is less work than it looks, because
Forge does not know which extension a theme is: it loads every enabled
extension's `javascript/*.js` and `style.css` and nothing else distinguishes
the Lobe folder. The bundle is the theme; whoever serves its five routes and
keeps its one settings file is its host. The two things that need care are the
hand-over itself (one settings file to import, and one load where both copies
could mount) and the licence. Section 7 has the plan; section 8 what to decide.

Nothing in this document has run on the user's machine. The first goal the user
set — fewer bright spots at night, Generate first — was built in the same
session as this review, as this extension's own stylesheet and a setting
(`README.md`, *A quieter night mode*; `tests/test_night_mode.py`), and does
not wait on anything below.

---

## 0. The decision, and what was built instead (2026-10-13, same day)

The user read section 8 and declined the licence: *"i really dont want that
license. Can we just recreate the parts of the theme i want, reverse
engineered?"* So **sections 4 and 7 below are retired** — nothing of the
Lobe extension is vendored, served or patched — and what was built is an
independent theme of this extension's own, from a description of the page and
from Forge's own DOM, with nothing taken from `src/`. The user then sent their
`lobe_theme_config.json`, which is the specification of what they had on and
is read once, as their data, to start the new switches where theirs were.

What that file says, and what became of each line:

| Lobe setting | Value | Here |
|---|---|---|
| `layoutSplitPreview` | true | **Generate under the gallery's buttons, prompts at the top of the settings column** (`model_chain_theme_split`; Generate headed the gallery until 2026-11-06) |
| `enableSidebar`, `sidebarExpand`, `sidebarWidth` | true, false, 280 | **Quick settings** in a drawer, collapsed, 280 px (`model_chain_theme_quick`, `_quick_width`) |
| `promptTextareaType` | resizable | **Resizable prompt boxes** (`model_chain_theme_prompts`) |
| `svgIcon` | true | **Drawn icons** on the tool buttons (`model_chain_theme_icons`), buttons whose whole text is the emoji and nothing else |
| `layoutHideFooter` | true | **Hide the WebUI footer**, which this extension already had |
| `confirmPageUnload` | false | **Ask before leaving the page** (`model_chain_theme_confirm_unload`) |
| `primaryColor`, `neutralColor` | none | the automatic accent: white at night, black by day (`model_chain_theme_accent`) |
| `logoCustomTitle` | none | **Title in the header** (`model_chain_theme_title`, "Forge") |
| `enableExtraNetworkSidebar`, `extraNetworkSidebarExpand`, `extraNetworkSidebarWidth`, `extraNetworkCardSize` | true, false, 340, 86 | **The extra-network pages in a drawer** on the right, collapsed, 340 px, 86 px cards (`model_chain_theme_networks`, `_networks_width`, `_networks_card`). Built one round after the first import: a record from that round is read again for these (`IMPORT_VERSION`) |
| `enableImageInfo` | true | **Generation info as a panel** (`model_chain_theme_image_info`): the prompt and the negative prompt in blocks with copy buttons, every setting a chip, Forge's paragraph kept out of view for what reads it |
| `enableWebFont` | true | a **Typeface** setting of ours (`model_chain_theme_font`, a Google Fonts family; empty is the system's) |
| `extraNetworkFixedMode` | fixed | **The extra networks as a column** beside the generation UI (`model_chain_theme_networks_mode`: *column*; *drawer* is Lobe's float). Built two rounds after the first import, read from the record's `raw` by the third version |
| `i18n`, `liteAnimation`, `promptEditor`, `enableHighlight`, `logoType`, `logoCustomUrl`, `sidebarFixedMode` | — | not built: translations, the background glow, Lobe's prompt editor and highlighter, its logo, the quick settings as a fixed column |
| `detail` | "Not Found" | a 404 body the theme once saved as a setting; ignored |

**Applied quietly (2026-10-14).** `apply` runs on every after-update, and
Forge raises the next after-update 250 ms after any change to a child list
inside its app element: the first build wrote the title's text and rebuilt
the ⋯ menu on every apply, so the page updated every 300 ms on every tab for
as long as it was open -- a 50 ms stall under every drag of the Forge
Assistant, in the user's own log. Every write is conditional now (`show`,
`setClass`, `menuFor`), and `tests/test_theme_layout.py` holds that an apply
to a settled page changes no child list. docs/22 §3.36 has the measurements.

**The extra-network pages, in place (2026-10-14).** The user's second run of
the drawer: the live search no longer filtered as they typed, the search box
sat loose, Lobe's fixed-column layout was missing, and the drawer stayed open
on tabs that have no pages. Forge Neo's `extraNetworks.js` filters a page's
cards with `#<tab>_extra_tabs div.card` and shows a page's controls with
`#<tab>_extra_tabs .extra-networks-controls-div > div`: the first build had
moved the pages into an aside outside that element, so the search found no
cards. The pages stay Forge's own tab panels now, the drawer's head (title,
close, page strip, drag edge, and Forge's controls strip moved only within)
is one more child of `#<tab>_extra_tabs`, and the stylesheet draws the shown
page under the head -- fixed over the page's right edge, or sticky in the
second column of a grid the host becomes (`data-mc-theme-networks="column"`).
One drawer per generation tab, which goes with its tab; the edge drags to a
width remembered per browser until the width setting changes; `tests/
test_theme_layout.py` runs Forge's own filter over the drawer's search box.

**The page's margins (2026-10-14).** From three of the user's screens: the
content 8 px from the display's edge under the Forge Assistant's focus mode
(its workspace root pads 8 px) and about four times that outside it, the tab
bar inset with it. Gradio 4.40 pads its page 16 px above and below and 32 px
at the sides (`.app { padding: var(--size-4) var(--size-8) }` in its built
stylesheet), which the theme had left alone; and the bar's ground reached a
fixed 16 px into that padding, 16 px short of each edge on the real page. The
theme pads the page 8 px on every side now (`--mc-theme-page-pad`, the focus
root's inset, on `.gradio-container.app`) and the ground reaches by the same
variable. The layout test page had modelled Gradio's padding as 16 px all
round, which is why the short ground passed; it carries Gradio's own numbers
now, and `test_the_page_meets_the_window_as_focus_mode_does` measures the
content's edges against the window's in both modes, the ground's reach, and
Gradio's padding back when the switch is off.

**The sort buttons, and newest created first (2026-10-15).** "In the extra
networks, the sort buttons don't work! ... Also, default sort to newest
created to oldest." Forge renders each page twice -- empty when the UI is
built (`create_html(empty=True)`, which already carries the page's controls),
whole when the page loads (`interface.load`) -- and its script wires the
first render's controls into its strip, so every page keeps a second, hidden
copy of its controls under the same ids. Its sort reads the pressed sort
button with `gradioApp().querySelector('#<page>_controls
.extra-network-control--sort.extra-network-control--enabled')`, the first in
the document; Forge's own strip sits in the tab bar, before the pages, and
the drawer's head, holding that strip, had been appended after them, so the
sort read the hidden copy's button -- the default, never pressed -- and only
the direction, which Forge holds from when it wired the page, still turned
the list round. Reproduced with Forge Neo's own `extraNetworks.js` on the
layout test page: sorts with the theme off, does nothing in either layout
once the page has been rendered twice. The head now goes right after Forge's
tab strip (`placeHead`, moved only when out of place), a level above the
shown page in the drawer layout so its edge still runs down the page's side.
The default is Forge's own two settings, set once to Date Created and
Descending while both are still at Forge's defaults
(`mc_extra_networks_sort.default_newest`, a hidden record), and Forge's sort
keys are corrected so that `date_created` is the file's creation time where
the platform keeps one (Forge files the modification time there, and on
Windows the creation time under `date_modified`). And since Forge sorts a page
only when its own tab is selected, and its load renders the cards in the
listing's order, the drawer asks Forge's `applyExtraNetworkFilter` for the
page it shows once for each rendering of the page's cards (`sortShown`).
`tests/test_theme_layout.py` carries Forge's sort re-expressed and the hidden
second render; `tests/test_extra_networks_sort.py` the keys and the default.

**One scroller for the page (2026-10-17).** "When I scroll on text to image
or image to image view, the entire page scrolls, and in a weird way. The
generation button seems to scroll with the left side column. The two columns
scrolling independently seems to impact each other's positioning." Then the
rule asked for: the page takes one scroll action; the left column moves first,
down to its bottom, then the right column; the two never move at once;
Generate stays locked while the left column scrolls; and "scrolling needs to
now become a single master control that controls the two columns from one
master scroller" -- with the Forge Assistant's flyout still able to take the
left column, "so we will need handling to be completely independent for
gallery column and the configuration column." What the page had: the split
view's results column was `position: sticky` under the bar, and a sticky
element never leaves its containing block, the row, which was as tall as the
taller column. So the results held only while the settings were the taller;
both moved together over the last stretch, the infotext's height; with few
settings open or a long infotext the results never held and Generate
scrolled off with the page; and resting 88 px down with the hold at 80 the
column crept 8 px up to the bar's margin before holding (measured on the
layout test page, which has the user's shape). Built (`model_chain_theme.js`,
"one scroller for the page"; `model_chain_theme_scroll`, on): the master is
the page's own scroller -- the workspace's under focus mode -- and nothing
listens to it; the script measures three numbers and the stylesheet holds
the columns by them with sticky positioning, so the compositor moves them
(a script moving columns on scroll events would lag the finger on the user's
Gecko browser). The results column is held where it rests, never above its
place in the row (`--mc-theme-results-hold`, the greater of the bar's margin
and its place). The settings column is held once its bottom edge meets the
view's, by a sticky offset of the view's height less its own -- negative for
a column taller than the view; a shorter one is held where the results are
(`--mc-theme-scroll-hold`, `.mc-theme-scroll-settings`, a stacking context a
step above the results' so what the settings open over them is drawn over
them). And the row is given the least height the two phases need: the
settings column's plus the results' part under the view
(`--mc-theme-scroll-row`), so the results column is released exactly when
the settings end (`scrollPlan`, pure). Where the results are held is read off
the layout while they are held, because Chromium measures a sticky offset
from inside a scroller's padding and Firefox from its edge, and the settings
column's offset goes in the same convention. Measured again on every size
change of the row and the columns, every change of the body's classes (focus
coming and going changes the scroller without resizing anything), every
window resize and every apply, written only when changed. The scenarios: the
settings column docked in the assistant's panel is `position: fixed` by the
dock's rule, out of the row, scrolling inside the panel with its own
`overscroll-behavior: contain`; the script writes nothing for it, the row is
the results' height, nothing holds, and the page scrolls the results from
the first pixel; released, the two phases are back. Under focus mode the
workspace is the scroller and the phases are the same. A settings column
shorter than the view is held where it rests while the results scroll.
Stacked under the results on a phone, nothing is written. A **Details**
button at the end of the gallery's button row (`mc-theme-jump`, appended
once, its glyph rewritten only when the page's end comes or goes) took the
scroller to the results' end and back to the top from there: the one price
of the order, one press instead of the flicks -- built without the user's
choosing, called out as droppable, and **removed at their word once they
had it on screen** (2026-10-17, after #292: "I don't want it. Remove this
button, I don't need this scroll jump button"). The gallery's button row is
Forge's own again, nothing listens to the scroll, and
`test_the_gallerys_button_row_is_left_as_forge_drew_it` holds the absence.
`tests/test_theme_layout.py`
holds all of it in Chromium with the assistant's scripts on the page, on the
flex row and on Forge's resize-handle grid row, sampled every 97 px so that
each step's movement is one column's and adds up to the step; sixteen
mutations each fail a test. Not run on the user's machine or in Firefox.

**The momentum break between the two phases (2026-10-18).** "If I flick
scroll to reach the bottom of column one, I do not want it to continue
momentum into column two. Instead it should stop at the bottom like it hit an
edge. From that bottom position, I should be able to scroll to see what's
above, or scroll to see what's below." A fling is the browser's: once the
finger lifts, Chromium's browser process synthesizes inertial scroll updates
from the finger's last movements and the compositor applies them until the
curve ends or an update cannot be applied; a page's scroll listener runs
after the frame that crossed has been drawn, and a position written back
from it is a frame or two late while the fling keeps pushing. CSS scroll snap
was tried first and is not the tool: a snap area larger than the snapport
leaves the scroll alone only when the intended position is more than a
snapport away from the area's aligned edge, so every position within a view
of the boundary snapped to it (proximity's third of a view, mandatory's whole
one), and `scroll-snap-stop: always` on the area stopped no fling (Chromium
141, flings driven through `Input.dispatchTouchEvent` with timestamps). What
the browser does stop at is its own edge, so the page gives it one for the
fling's time (`model_chain_theme.js`, "the momentum break between the two
phases"): when the finger lifts with the scroll in the first phase, the
row's ancestor just inside the scroller -- Gradio's container on the page,
the element under the workspace under focus mode -- is given `max-height`
and `overflow-y: clip` (inline, important, against Forge's `overflow:
visible !important`) by the difference between the scroll height and the
boundary plus the view, so the range ends exactly at the boundary while the
row and its sticky columns are untouched and nothing on screen changes (the
clip edge is the view's bottom at the boundary); the fling meets the edge
and the browser ends it (Android draws its edge glow). A fling read crossing
the boundary upward is put back to it and the scrolling element held
unscrollable (`overflow: hidden`, as the Forge Assistant holds a page under a
drag), which the browser reads as the fling's end; the settings move for the
frame the reading took and come back. The clip comes off at `scrollend` (one
that follows a scroll of the fling: a script's scroll finished just before
the lift has a `scrollend` of its own a frame later), the hold after fifteen
animation frames without a scroll event (the scroll back to the boundary
has its own `scrollend` too; frames rather than a timer, because a frame's
scroll events are dispatched before its animation callbacks, and under four
workers a starved main thread handed the fling's movements over after a
quarter-second timer had already let go), and either at the next input of
any kind or the page going hidden, so the page is whole again for the next
gesture, whichever way it goes. A crossing upward is read as "at or past the
boundary a frame ago, below it now": a fling can land on the boundary exactly
in one frame, and "above, then below" missed four runs of six. A finger
still down is a drag and crosses as it likes; the wheel and the keyboard are
never stopped. The boundary (`scrollBoundary`, pure: the row's content edge
plus the settings column's margin box less the view's bottom) is measured
beside the plan; `explainScroll()` shows it and `explainBrake()` the state.
Tests: `TestTheMomentumBreak` in Chromium, with flings synthesized through
the DevTools protocol in a touch context -- down, up, a drag that crosses, a
drag that stops short and is not pulled, the wheel passing, a scroll past the
boundary without a fling writing nothing, focus mode -- and the node test of
the boundary; five mutations each fail a test (no clip, no hold, never
released, a `scrollend` trusted before the fling scrolled, a fling braked
with a finger still down); the whole class six times over for the upward
flick's timing. Not run on a Gecko build: Gecko's APZ should meet
the same edge once the painted scroll range reaches it.

**The user's first run (2026-10-17, the same day).** "This didnt work ... im
able to partially scroll the page, and instead of the left column moving
only, i see the right column move down and the generation button gets cut
off a bit." The screenshot showed the results column moving with the page
over its first fifty pixels, Generate going under the header. Not Gecko's
doing: a Gecko build (Zen, Firefox 158, driven through geckodriver; Mozilla's
own hosts are refused from this container) held the layout test page exactly
as Chromium does, with and without LibreWolf's fingerprinting defence and
letterboxing. The difference was the page, found by building Txt2Img in
Forge's shape on stock Gradio 4.40.0 with **Forge Neo's own `style.css`**,
read from its repository and served as Forge serves it, as `<link>` tags
(Gradio's `css=` prefixes every selector with its container class and
breaks a `:root` selector on a second line of a list): Forge makes
`#img2img_results, #txt2img_results, #extras_results { position: sticky;
top: 0.5em }` itself, and an id outranks the theme's
`:root[data-mc-theme="on"] [id$="_results"]`, so on the user's page the
column had been held half an em from the window's top, under the 64 px
header, since the theme was built -- "the generation button scroll off
page" in their first report was this rule, not the row's height -- while
the layout test page, which carried no such rule, held it under the bar.
The hold is written on the same two ids under the theme's attribute now
(1,2,0 against 1,0,0), and the test page carries Forge's rule, under which
the first build fails. Found beside it: Forge's `.unequal-height {
align-content: flex-start }` keeps a grid's one row track at its content
height, so the room `min-height` adds lies under the track; both engines
still hold a sticky grid item inside the grid container's content box
(measured with the rule reverted), but Forge's divider, `.resize-handle {
height: 100% }`, is as tall as the track and stopped at the settings
column's end through the second phase, so the least height goes on the
track as well (`grid-auto-rows: minmax(..., auto)`; the test page carries
Forge's divider rule and holds the divider to the row's height). And a
flaw of the first build that Gecko's run showed before the page did: a
measure taken in the second phase read the column's pushed position as its
hold and shrank the row -- the hold is the offset from the scroller's edge
now, with the browser's own addition to it read only while the column is
drawn held and kept per scroller (`entry.shift`), and a test measures in
the second phase and expects the same numbers. Checked on the Forge-shaped
Gradio page in Chromium and in the Gecko build: the column locked at its
resting place through the first phase, the two phases exact. Gradio's
container says `overflow: hidden`, under which nothing sticky in it could
hold against the page; Forge's stylesheet puts `overflow: visible
!important` back on it, which is why the theme's header sticks at all.

**The user's second run (2026-10-17, the phone).** Three screenshots from a
phone (a browser 720 px wide): "It doesn't do this initially, but after
returning back or going into focus and out of focus, it looks like the
layout does not stay constrained. I'm able to zoom out too far and scroll
far to the right and scroll all the way down." The zoomed-out screenshot had
the page at about a third of the layout's width with the gallery grown to
the whole of it; the others had the settings column cut off at the left
edge and a row running far past both columns. Reproduced in Chromium's
mobile viewport (Playwright's `is_mobile`, the viewports read through
`Page.getLayoutMetrics`) on the Forge-shaped Gradio page: a page wider than
the window widens the browser's **layout viewport** -- what `position:
fixed` and `position: sticky` are held against, what `innerWidth` and
`innerHeight` report -- to the page's width, and the height to match, and
lets the page be zoomed out to it; `documentElement.clientHeight` stays the
window's (a sticky `bottom: 0` probe sat at 1472 px on an 870 px window).
So the one scroller's hold, computed from `clientHeight`, held the settings
against a view half the scrollport's height, and the Forge Assistant's fill,
which measures the *visible* viewport, grew the gallery to the zoomed-out
glass, the row growing with it -- "scroll all the way down". What was wide
was the generation-info panel's own doing: Forge's `html_info_*` paragraph
is kept in the page for what reads it, as a box one pixel wide with
`overflow: hidden`, `clip` and `white-space: nowrap`, and Gradio 4.40
writes every block's `overflow` **inline** (`Block.svelte`'s
`allow_overflow`, visible for an HTML component), which outranks the
stylesheet: the paragraph's overflow showed, and a one-pixel box under
`nowrap` is as wide as the whole infotext on one line, a page's width or
two. "Initially" there is no infotext; after the first generation there is,
and the desktop had had a horizontal scrollbar since #272 that nobody had
reported. Every test had passed because the test page's block carried no
inline style; Chromium's cascade, read through CDP
(`CSS.getMatchedStylesForNode`), showed the three rules and the inline
style. Not focus mode's doing: its root is `position: fixed`, whose overflow
widens nothing, so the page was its width under focus and wide again on the
way out -- "going into focus and out of focus". Fixed: the paragraph clips
its line `!important`; Gradio's container is clipped sideways under the
theme (`overflow-x: clip !important` on `div.gradio-container.app`, over
Forge's `overflow: visible !important`; `clip` makes no scroll container,
so the sticky columns still hold against the page, and the vertical
overflow stays visible for the dropdown lists), so a stray wide box of
anyone's widens neither the page nor the layout viewport -- measured with a
1500 px box in the page: content size and layout viewport at the window's
width, a zoom-out refused, the columns held; the fill measures the visible
viewport but never more of it than the window holds at rest; the measure
is taken again on the visible viewport's `resize` (a pinch), `pageshow`,
`visibilitychange` and `fullscreenchange`; and a view with no room -- a
scroller with no height for the moment, a window shorter than the bar's
margin -- holds nothing and writes nothing until there is room again, where
the first build wrote a row of the two columns' heights added up. The test
page's infotext blocks carry Gradio's inline style now, with an infotext a
few windows wide for the width tests, and `TestOnAPhonesBrowser` runs the
mobile viewport. `html { overflow-x: hidden }` was tried first and holds
nothing on a phone: Chromium takes the minimum scale from the document's
layout overflow, which the root's clip does not shrink; a clip on a box
inside the page does.

**Cards per row, the cards' names, and a tap outside the quick settings
(2026-10-19).** Three asks in one: "I want the ability to show hide titles in
the extra networks panels"; "we recently created a new scrubber for
clipboard gallery that scrub the number of thumbs in a row, so that the grid
can better evenly distribute ... Let's have the same thing for extra
networks" (Mini Paint NEO's *Pictures per row*, its #119); and "The quick
settings panel right now comes out from the left, and i like it, but i want
it to close when i tap outside of it." Built (`model_chain_theme.js`, "the
cards: their names, and how many to a row", and the quick-settings drawer's
"tap outside"):

- **Cards per row.** The shown page's cards box is a grid of
  `--mc-theme-networks-cols` equal columns (`repeat(n, minmax(0, 1fr))`, an
  8 px gap, 4 px of room for the cards' shadows, which Forge's `overflow:
  clip` on that box would cut), each card `width: auto`, stretched to its
  column, `height: auto` with `aspect-ratio: 2 / 3` -- Forge's inline size
  and its 16 by 24 rem give way, `!important` as before -- so every row is
  filled to the pixel. The script measures the cards box's content width
  (`perRowRange`, pure: the counts whose cards come out within the card size
  setting's 60–320 px bounds) and writes the count on the host; a
  ResizeObserver on the shown page's cards box measures again when its width
  changes -- the drawer's edge, the window, Forge's tree view, which is no
  update of the page -- and the count's own writes change only the box's
  height, so the box watched is never the box sized. A browser starts at the
  count nearest the card size setting (`perRowNearest`) and follows the width
  while it is there; a chosen count is kept per browser with the setting it
  was chosen against (`mc-theme-networks-per-row`, `{count, setting}`), held
  to what each width allows and back when there is room, and a changed
  setting wins, as with the drawer's width. A drawer that is not laid out
  (the other generation tab's) is given the chosen count held to its last
  width, so it is never shown a frame at the old one. The page keeps its
  scroll bar's room (`scrollbar-gutter: stable`): the row is shared out from
  the cards' width, and a bar that came with sixteen cards and went with one
  changed that width by the bar's as a search was typed. The slider is
  a plain range input in the accent, `touch-action: pan-y`, with the count
  beside it, in a row of the head's own after Forge's controls strip -- never
  inside that strip, whose children Forge shows and hides by page -- and is
  disabled when only one count fits. Not built: the Clipboard's other
  scrubber, the scroll bar of its own, which the drawer's page does not need.
- **The names** (the "titles": Forge's `.card .actions` band, the name and
  the description in it) are hidden by a class on the host,
  `mc-theme-networks-untitled`, from a toggle beside the slider
  (`aria-pressed`, Lucide's `captions` and `captions-off`), per browser
  (`mc-theme-networks-titles`). Forge's search reads the search terms inside
  the band whether it is drawn or not.
- **A tap outside the quick settings** puts the drawer away, remembered
  closed as Escape does. A tap is the click that ends a press made outside
  the drawer and its header button, within 16 px of where it went down --
  a scroll or a pinch makes no click (the Voice Box's lane listens for
  `click` for the same reason), a press that began inside and was let go
  just past the edge is not a press outside, and a drag is not a tap. Heard
  in the capture phase, because the Gallery Quadrant stops a tap on the
  gallery in the bubble phase. A synthetic click neither taps nor spends the
  press -- the first draft spent it, which left the tap itself unheard when a
  script clicked something as the finger lifted; found while choosing this
  round's mutations. The pointer's type is
  never asked: LibreWolf under its fingerprinting defence reports no touch
  points. Inside is decided by the event's path, so a Gradio dropdown's list
  (fixed on the screen, inside the dropdown in the DOM) is the drawer's
  wherever it reaches. Nothing is taken from the tap.

Tests: `TestTheCardsInTheDrawer` and two new quick-settings tests in
`tests/test_theme_layout.py` (Chromium; the test page now carries Forge's own
rules for the cards box, its pane content and `.hidden`, and a LoRA page of
sixteen cards), `TestTheCardsPerRow` in node; the two tests that held the old
fixed card size translated to the row shared out. Twenty-nine mutations each
fail a test. Not run on the user's machine or in a Gecko build.

**Icons for the tabs, on a bar that scrolls (2026-10-22).** "I want to extend
the ModelSwitchRefiner theme, to the tab bar ... propose icons for each tab
bar tab, so I can have a icon only button. This would allow me to surface
all the buttons in the tab bar always, instead of today where I have to
access an overflow menu on mobile because of the narrow display." A
proposal page came first (an artifact, *Forge Tab Bar Icons*: an icon and
three or four alternates per tab, the bar previewed at desktop and phone
widths). It showed that icons alone do not put every tab in one row on a
phone: thirteen 36 px icons and the header's four buttons need about 750 px,
a phone's bar is 344 to 396 px, and the proposal's answer was two wrapped
rows. The user took the icons as proposed and asked for the bar to scroll
sideways instead of wrapping. Built (`model_chain_theme.js`, "the tabs as
icons"; `style.css`, the same heading):

- **A third tab-name choice, `icons`** (`TAB_LABEL_MODES`; the default stays
  `as_forge`). Each tab button gets the icon for its tab, by the tab's panel
  id less `tab_` (`tabId`, `TAB_ICONS`: Forge Neo's seven and the user's
  extensions' six by their `on_ui_tabs` ids), ahead of its text, which stays
  in the button at `font-size: 0` and on the button as its `aria-label` and
  `title`, followed when the tab is renamed. Nothing is moved and no text is
  written, so `textContent` is what Forge wrote: Forge's scripts, Mini
  Paint's `showTab` and the theme's own menu read it. A tab with no icon is
  its first two letters, drawn by a `::before` from
  `data-mc-theme-monogram`, so they never join the text (`monogram`). The
  spaced names are put back before an icon is drawn, since putting one back
  writes the button's text and would take the icon with it.
- **The bar scrolls sideways** (`overflow-x: auto`, no scroll bar drawn), and
  in this mode `fit` hides nothing and the ⋯ is not shown (`fitIcons`). The
  header's buttons are `position: sticky; right: 0` inside the bar, on the
  page's colour with a fade on their left; the title scrolls with the tabs.
  The selected tab is scrolled into view when the selection changes
  (`reveal`, the least scroll that clears the header's buttons) and only
  then, because `fit` runs at every update and a finger that scrolled the bar
  to find a tab must not be undone. A mouse's vertical wheel over a bar that
  overflows scrolls it sideways until its end in that direction, and from
  there the page's (`wheelTabs`, non-passive on the bar alone).
- **The ground**: a scroller clips the absolutely placed `::before` that
  reaches the bar's ground into the page's side padding, so in this mode the
  pseudo-element is not drawn and the two strips are the bar's own box
  shadows, which its overflow does not clip: the page's colour, with the
  bar's line showing one pixel at the bottom.
- **The browser's Back**: the root holds `overscroll-behavior-x: none` while
  the tabs are icons, from the stylesheet (`data-mc-theme-tabs="icons"` on the
  root), and the bar leaves its own at auto, which is what Chromium reads
  (CLAUDE.md, the trap of a swipe past the end of a sideways scroller). The
  Voice Box's inline hold of the same property gives back what it found,
  which leaves the stylesheet's rule in force.
- **The header's Theme settings button** is a swatch book now, so the
  Settings tab has the only gear. Lucide's licence lists `type` and
  `clipboard` among its icons derived from Feather; the file's notice now
  names every such icon it draws (`moon` and `x` were drawn already and not
  named).

The layout test page carries the user's tabs by their real ids now
(`tab_minipaint_clipboard`, `tab_mc_voice_box`, `tab_extended_lora_details`;
Train stays as a tab with no icon), and the node harness feeds the script to
node on standard input: with the icons it is over Linux's 128 KiB limit on one
argument. Tests: `TestTheTabsAsIcons` in `tests/test_theme_layout.py`
(Chromium: the icons and the names kept, a phone's bar scrolling with the
header's buttons at its edge, the selected tab revealed once, a finger
driven through the DevTools protocol past the first tab going nowhere, the
wheel, the strips by their pixels, the round trip through the other choices
and off, no child list changed on a settled page, a renamed tab) and in
`tests/test_theme_js.py` (the id, the monograms, the table against the
extensions' ids and the header's glyphs, the choice as Python registers it),
and the setting in `tests/test_theme.py`. Twenty mutations each fail a test.
Not run on the user's machine or in a Gecko build.

**A thinner bar, a tab change that never shows a name, and the bar in focus
mode (2026-10-22, after #298).** The user, with every tab on the bar: "make
the tab bar shorter in height, more fit to the size of the buttons, but not
all the way ... Minimum paddings"; "Let's make that entire row available in
focus mode" (the Forge Assistant's side, docs/22 §3.37); and "when changing
tab sometimes the tab name text renders and then turns back into icon.
Let's make it so that never happens." Built:

- **44 px** while the tabs are icons (`--mc-theme-header` on the root under
  `data-mc-theme-tabs="icons"`, at every width): the 36 px buttons with 4 px
  above and below. Everything held under the bar reads that property, so the
  drawers and the results column's hold follow; the bar of names keeps its
  64 px (56 on a phone).
- **The flash.** Gradio 4.40's Tabs.svelte draws the selected tab and the
  others from two branches of one `{#if}`, so every change of tab throws away
  the pressed button and the one that was selected and makes new ones holding
  only the name; the theme drew icons at Forge's after-update, a quarter of a
  second after the page settles, and the new buttons showed their names until
  then. Now a MutationObserver on the bar's own child list (`watchTabs`)
  draws them in the microtask after the change, before the browser paints,
  and the stylesheet gives the name no size on every tab button of the bar,
  drawn or not (`.mc-theme-bar > button[role="tab"]`), so a button the script
  has not reached shows nothing rather than its name. Watching the bar's
  child list alone means an icon going into a button never wakes the
  observer. Buttons Gradio threw away are dropped from what is put back
  (`drawTabIcons`). Checked on **real Gradio 4.40.0** in Chromium (a Tabs page
  with this script and stylesheet, a tab pressed, the buttons read in the next
  animation frame): with `main`'s build every rebuilt button was painted with
  its name at 14 px; with this one none was, and the buttons were still
  rebuilt on every press. The layout test page now rebuilds the two buttons on
  a press as Gradio does, instead of moving a class between them.
- **The bar in the Forge Assistant's focus mode.** The assistant keeps the
  workspace's own tab bar along the window's top (docs/22 §3.37); the theme's
  two drawers go with it. The quick settings drawer is marked
  `forge-assistant-focus-keep` so focus's rule leaves it in the layout, and
  under focus it hangs from the bar's bottom edge, a step above the workspace,
  and is not drawn while the bar is hidden. (From the workspace's top,
  `--forge-assistant-focus-top`, until 2026-11-14; from the header's height
  since, the bar's bottom whether it is shown or peeking: docs/22 §3.56.) The extra networks drawer, which focus mode used to
  keep out of the workspace, opens with the bar shown or peeking as on the
  page, over the workspace's right edge from the bar's bottom, in both layouts
  (the column layout's grid is not drawn in focus mode). In focus mode the bar
  is fixed 8 px in from each side, so its ground (the icons mode's shadows, the
  names mode's `::before`) reaches the window's edges as on the page.

Tests: in `tests/test_theme_layout.py`, the bar's 44 px with the drawer
hanging from it and the names bar's 64 px; a change of tab with the new
buttons read synchronously (no size for their names) and in the next frame
(icons and labels drawn); `TestTheBarInFocusMode` (the assistant's scripts on
the theme's page); the phone test's 56 px translated to 44; two focus tests
that held the bar out of focus mode translated to hold it with the bar
hidden, and to measure it kept. Mutations are listed in docs/22 §3.37 and
the commit. Not run on the user's machine or in a Gecko build.

**The bar down one side (2026-11-03).** The Forge Assistant's *Transpose View*
(docs/22 §3.47): "the tab bar of webui render on a slim strip on the left of
screen, all of its now buttons, separated between tabs and other stuff ... the
top of the view should be minimally padded content ... an option to choose
right side", and in focus mode as well. The assistant writes the side on the
root (`data-forge-assistant-rail`, `left` or `right`), and this theme lays its
header out from it — the same bar, moved by nothing:

- a **48 px strip** (`--mc-theme-rail`) fixed down the window's height on that
  side, the tabs stacked at its foot above the header's buttons (since
  2026-11-06; the bar's `::before` is the room above them, and gives it up
  when they do not fit), the selected tab's accent on the side
  that faces the page; `--mc-theme-header` is 0, so the drawers and the
  results column's hold start at the window's top, and the page is padded by
  the rail's width on its side plus its own 8 px;
- **always icons** on a rail (`rail()` in `installTabIcons`), whatever *Tab
  names* says, and back to names when the rail goes and the setting says
  names;
- the header's own buttons (`.mc-theme-actions`) **apart at the strip's
  foot**, sticky there under a line, the tabs scrolling under them; no title,
  and none of the icon bar's side strips (its shadows) beside the rail;
- the selected tab brought into view **down** the rail (`revealDown`), once
  per change of selection and once when the axis changes; the wheel left to
  the rail (`wheelTabs` stands down);
- the **quick settings drawer** beside a rail on the left, the **extra
  networks drawer** beside one on the right, on the page and in focus mode;
  the column layout needs nothing.

Focus mode keeps the rail as the kept bar, the workspace beside it from the
top (the assistant's rules; docs/22 §3.47). Tests: `tests/test_transpose_layout.py`.

**The tabs in your order, and LoRA Details' icon (2026-11-05).** "I notice my
self wanting to switch between tabs a lot, and re order them. Lets make the
tab bar capable of changing order. So, and only when all tabs are shown (when
we detect that screen is wide or tall enough in side bar mode to show all the
tab icons), then only then will drag to re order be default. if i try to
drag, it should live let me drop to re order, and remember the setting. Also,
now that lora details is native to this repo, make its icon the correct one
instead of letters."

- **Nothing is moved.** Gradio 4.40 makes a tab's button again on every change
  of tab (its Tabs.svelte, CLAUDE.md's trap), so a button moved under its
  keyed list would be put back, or somewhere else, on the next one. The order
  is a stylesheet the script writes (`<style id="mc-theme-tab-order">`,
  `orderRules`): one rule a tab, keyed on the panel its button shows
  (`aria-controls`, or its `<panel>-button` id), giving it a flex `order`,
  under `data-mc-theme="on"`. A new button meets it before it is painted,
  along the top, down a rail and on the bar focus mode keeps. The DOM's order
  -- what Forge's scripts, Mini Paint's `showTab` and the Forge Assistant's
  workspace list read -- is Forge's own, and so is the keyboard's Tab order
  through the bar. The header's own buttons stay after every tab
  (`order: 100000`); the title, first in the bar and given no order, stays
  first.
- **Kept in this browser** (`localStorage["mc-theme-tab-order"]`, the panels'
  ids). Read against the tabs there are (`arranged`): a saved tab in its
  saved place, a tab added since beside the one before it in Forge's own
  order (first when none is), one gone forgotten, a repeat once. Nothing saved
  is no stylesheet at all.
- **Only while every tab shows** (`everyTabShows`): along the top, an icon bar
  that does not scroll, or names with nothing in the menu under the
  ellipsis; down a rail, one that does not scroll. A bar that scrolls is a
  bar a finger scrolls; a folded tab cannot be dragged. Under the names the
  tabs that fold are now the last ones *drawn* (`fit` plans in `drawnOrder`).
- **The drag** (`pressTab`, `moveTabDrag`, `followTabDrag`, `endTabDrag`): a
  press is a tap until it has moved 6 px along the bar (`TAB_DRAG_PX`); a move
  across it first is the page's. Then the bar takes the pointer
  (`setPointerCapture`, so the click that ends the drag lands on the bar and
  chooses no tab), the tab follows the hand, lifted above the others
  (`mc-theme-tab-dragged`), and the others make room as its middle passes
  theirs, the stylesheet rewritten as it does. Let go, the order is saved;
  Escape, a cancel or the bar going away puts back the order it began with.
  A finger's press is captured by the icon it landed on, and taking the
  capture onto the bar makes that one say it lost it -- only the bar's own
  lost capture is a cancel (a finger's drag was cancelled at once until it
  was).
- **A finger.** While a drag can reorder, the bar says so before a finger
  lands (`mc-theme-tabs-movable`, written at every fit): its tabs take
  `touch-action: pan-y` along the top, so a sideways move is the bar's and an
  up-and-down one still scrolls the page, and `pan-x` down a rail.
- **LoRA Details' icon.** The table keyed the open book on the standalone
  extension's tab id, `extended_lora_details`; carried in (handoff 51), the
  tab is `model_chain_lora_details` (`mc_lora_tab.TAB_ID`) and was drawn as
  its letters. The book is keyed on that id now, and the test of the user's
  tabs reads it from the module.

Tests: `TestTheTabsOrder` (node: the merge, the rules, the header's buttons
last), `TestReorderingTheTabs` (Chromium: a mouse drag live, under the hand,
saved, through a change of tab and a reload, the drop choosing nothing; a tap
still choosing; a press across the bar first; Escape; a bar that scrolls;
the names folding the last drawn and holding still while one is folded; a
finger along the bar and across it) and `TestReorderingDownARail`
(`tests/test_transpose_layout.py`: a rail tall enough, a short one, a finger
on a phone's rail with the page still, the order on focus mode's kept bar).
Twenty-eight mutations each fail a test; two survived a first pass (the
pointer capture, and passing a neighbour's start for its middle) and the
main drag test was rewritten to drag an unselected tab and to look at 75 px.
Three things that changed nothing were taken out: a rule giving the title an
order, a listener swallowing the drop's click (the capture already sends it
to the bar), and a guard in `fit` no drag reaches. Not run on the user's
machine or in a Gecko build.

The pieces, and where they are:

- `mc_theme.py` — the **palette as a Gradio theme object** (the host's own
  mechanism: `gr.Blocks(theme=shared.gradio_theme)`; every attribute becomes a
  CSS variable, light and dark), installed on `on_before_ui` while the master
  switch is on and the host's own theme object put back when it is off; the
  **settings section** *Model Chain: Theme*; the **one-time import** of the
  user's file (newest `extensions/*/lobe_theme_config.json`; only a switch
  still at its default is written; the record in a hidden option, with the
  raw file, which a later build reads again for what the earlier one could
  not use — `_import_again`, the record's `version`).
- `javascript/model_chain_theme.js` — the page work, every piece a switch
  read live and undone when it goes off: Forge's own `#tabs > .tab-nav` as a
  64 px sticky **header** (never moved or wrapped: Forge reads the current tab
  from `#tabs > .tab-nav > button.selected`), with a title first, and last a
  quick-settings button, a **⋯ menu of the tabs that do not fit** (the
  selected one is always shown), a theme toggle and a settings button; the
  **split view** (the classic top row to the head of the settings column, the
  Generate box to the head of the gallery's container, in both tabs, with the
  compact layout's box handled too); **a generation without the Interrupt
  and Skip row** (`pressBar`: a press on the running bar or in what it paints
  above itself, never on a control, marks the bar to bring the row back,
  and the mark goes with the bar); the **quick-settings drawer** (fixed
  under the header, opened from the header or by the setting, closed by
  Escape or a tap outside it, remembered per browser); the **extra-network
  drawer** on the right, its cards as many to a row as its slider says and
  their names on or off
  (Forge's `.extra-page` tabs and the controls strip Forge's script gathers
  moved into an aside with a strip of its own, one page shown at a time,
  Generation staying the selected Gradio tab; a page is taken only once that
  strip exists, because Forge wires the pages after their HTML arrives and
  looks for them as its own tabs' children; Forge's tab strip is hidden
  under a class the script puts on it, never by a selector naming tab bars);
  the **generation-info panel** (Forge's `html_info_*` paragraph read through
  its `<br>`s and parsed as `infotext_utils` parses it — a last line of three
  pairs or more is the parameters, a quoted value keeps its commas — drawn as
  blocks and chips beside the paragraph, which the stylesheet clips out of
  view; redrawn when the markup changes); **resizable prompts**; **icons**
  from the ISC-licensed Lucide set (the notice is in the file); optional
  **tab names with spaces** ("Txt 2 Img", but "LoRA" and "WanGP" stay) or
  **as icons** on a bar that scrolls sideways;
  **ask before leaving**; the **typeface** link. It **stands down** while a
  Lobe root is on the page (`data-mc-theme="lobe"`), and marks the root from
  the last configuration at the first paint so a themed page is themed before
  the host has said it is loaded.
- `style.css`, *Model Chain -- the theme* — keyed on `data-mc-theme="on"`:
  the header, the menu, the two drawers (the extra-network one with its
  strip, its page's cards a grid of the count chosen, its pane as tall as its
  cards), the
  info panel's blocks, chips and copy buttons, the split view's rows, the
  sticky results column, a running progress bar in the results panel's flow
  at 14 px with the Generate box not drawn beside it (`:has()`, keyed on a
  bar Forge has not hidden and the press's mark), the boxes down the settings column, the
  token-counter pill, the 36 px tool buttons, the gallery's checkerboard
  ground, the phone sizes. Colours only from the host's variables;
  `!important` only where Forge, Gradio's inline style on a tab panel or a
  card, or a theme's rule about every button says it first.
- Tests: `tests/test_theme.py` (settings, palette, theme object, install,
  import, the record read again), `tests/test_theme_js.py` (the pure parts in
  node, the infotext parser, the stylesheet as text),
  `tests/test_theme_layout.py` (Chromium: the bar, the overflow, the split,
  both drawers — the extra-network one against Forge's own markup, with the
  pages wired late as Forge wires them — the info panel, the prompts, the
  icons, standing down, off, the first paint, a phone width).

How the user moves over: Settings → Model Chain: Theme → *Use the Model Chain
theme* on, Apply, Reload UI (the imported switches are already there); then
Extensions → disable `sd-webui-lobe-theme`, Apply and restart; the page is
the same page, drawn by this extension. Lobe's folder is never written to.

The analysis below is kept as the record of what was found in the Lobe
repository and how Forge loads a theme, which is what the rebuild was designed
from; its plan is not.

---

## 1. What the Lobe extension is made of

| | |
|---|---|
| `javascript/main.js` | 2.2 MB. A Vite build of `src/` (React 18, antd 5.17.0, `@lobehub/ui`, antd-style/emotion, i18next, zustand). A **classic script** — no top-level `import` or `export`, which is why Forge's plain `<script src>` can load it — with one dynamic chunk, `javascript/giscus-BNK3dBIH.js`, pulled in by `import("./giscus-BNK3dBIH.js")` relative to the bundle's own URL when the feedback dialog opens. |
| `scripts/settings.py`, `scripts/lib/*.py` | On `on_app_started`, five routes: `GET /lobe/package` (its `package.json`, for the version shown), `GET /lobe/prompt` (`data/prompt.json`, the prompt formatter's library), `GET /lobe/locales/{lng}` (`locales/*.json`, i18n), and `GET`/`POST`/`DELETE /lobe/config` — **the user's settings**, as `lobe_theme_config.json` in the extension's own folder (git-ignored there). |
| `preload.py` | One launch flag, `--lobe-debug`, which `scripts/lib/lobe_log.py` reads at import as `shared.cmd_opts.lobe_debug`. |
| `package.json`, `data/`, `locales/` | Read by the routes above. |
| `src/` and the build files | The TypeScript source, `vite.config.ts`, `tsconfig.json`, lint and release configuration. The release workflow does **not** build: the committed `javascript/main.js` is built by hand. |
| `LICENSE` | **AGPL-3.0** (the file is AUTOMATIC1111's licence text reused; `package.json` says `AGPL3`). |

### What the bundle does to the page

Read from `src/`, and already modelled by this repository's tests
(`tests/test_assistant_js.py`'s `lobify`, `tests/test_assistant_focus_js.py`,
`tests/test_assistant_layout.py`'s host CSS, `tests/test_llm_studio_js.py`'s
`LOBE_SWAPS`):

1. On `DOMContentLoaded` it appends `<div id="root">` to `gradio-app` and
   renders a React tree into it: a 64 px sticky header with its own tab
   strip, two sidebars, a content column and a footer, with a loading screen
   until `onUiLoaded` has fired and its store has loaded.
2. Then it **moves Forge's own elements** into that tree (`useInject`):
   `.app` into the content column, `#footer` into its footer, `#quicksettings`
   into the left sidebar, the extra-networks panels into the right. With
   *split previewer* on it also moves `#txt2img_toprow` into
   `#txt2img_settings` and `#txt2img_generate_box` into the gallery's
   container (which is why Generate sits above the gallery in the user's
   screenshot), and the same for img2img and Extras.
3. It injects about fifteen stylesheets through antd-style into `<head>`:
   Gradio's own variables redefined on `:root, .dark` from antd tokens
   (`src/styles/tokens.ts`), and rules for buttons, inputs, galleries, tabs,
   dropdowns, the lightbox, other extensions' panels, and a mobile layout.
   The accent is `token.colorPrimary`, **white in night mode and black by
   day** unless a primary colour is chosen in its settings; that white is the
   Generate button the user asked about.
4. It puts `dark` or `light` on `<body>` (from `?__theme=` or
   `prefers-color-scheme`), runs `replaceIcon` once at mount (the SVG icon
   swap this repository's CLAUDE.md warns about), and installs the prompt
   editor, the prompt formatter, the share dialog and the image-info overlay.
5. Off the page it talks to: the five `/lobe/*` routes (local); GitHub's API
   for the latest release (the version tag in the feedback dialog); a CDN for
   its favicons and, with *web fonts* on, its typefaces; Giscus when the
   feedback dialog opens.

### The settings

`src/store/initialState.ts` declares the whole set, 27 keys:
`confirmPageUnload`, `enableExtraNetworkSidebar`, `enableHighlight`,
`enableImageInfo`, `enableSidebar`, `enableWebFont`, `extraNetworkCardSize`,
`extraNetworkFixedMode`, `extraNetworkSidebarExpand`,
`extraNetworkSidebarWidth`, `i18n`, `layoutHideFooter`, `layoutSplitPreview`,
`liteAnimation`, `logoCustomTitle`, `logoCustomUrl`, `logoType`,
`neutralColor`, `primaryColor`, `promptEditor`, `promptTextareaType`,
`sidebarExpand`, `sidebarFixedMode`, `sidebarWidth`, `svgIcon`.

Where they live, in the order the bundle reads them (`src/store/action.ts`):

1. the server, `GET /lobe/config` — the file `lobe_theme_config.json`;
2. the browser, `localStorage["SD-LOBE-SETTING"]`;
3. the browser again, the older `localStorage["SD-KITCHEN-SETTING"]`;
4. the defaults.

Whatever it finds is merged over the defaults and **posted straight back to
the server**, and every change is written to both the server and
`localStorage`. So the one file is the whole of "my settings", and every
browser that has used the theme carries a copy of its own. There is no other
server-side state: the prompt library and the locales are read-only data that
ship with the extension.

### Quirks worth knowing before vendoring

- **No lockfile.** `.npmrc` says `lockfile=false`, `.gitignore` ignores
  `bun.lockb` and `package-lock.json`, and `resolution-mode=highest`. A rebuild
  from source today resolves today's `@lobehub/ui` 1.x and friends, not the
  versions the committed bundle was built from in May 2024, and would not
  reproduce the bundle byte for byte. The committed `main.js` is the artefact
  the user actually runs.
- **`process.env` is inlined whole.** `vite.config.ts` has
  `define: { 'process.env': process.env }`, so the build machine's environment
  is in the bundle; in this copy only `NODE_ENV: "production"` is visible, but
  it is a reason to prefer the committed build over one made on a machine
  with secrets in its environment.
- **A URL containing `dev` switches the theme off.** `src/main.tsx` skips
  loading when `window.location.href.includes('dev')` in a production build,
  and the built bundle carries it: `href.includes("dev")&&!0||document.addEventListener(...)`.
  A Forge reached as `https://dev.something/` or with `dev` anywhere in its
  query shows no theme and says nothing.
- **Gradio 3 hashes.** `src/styles/components/label.ts` and others target
  `.svelte-1ojmf70`, `.svelte-1p4r00v`, `.svelte-awbtu4`, `.svelte-j1gjts`:
  Gradio 3-era classes that match nothing on 4.40. Dead weight, harmless.
- **Upstream is quiet.** 3.5.4 is from 2024-05-24; the version check against
  GitHub reports "latest" as long as that holds, and would nag the moment
  upstream tags a release the vendored copy does not have.

---

## 2. How Forge loads it — and why the host can be anyone

From Forge Neo's own code:

- `modules/extensions.py`, `list_extensions()`: the extension folders in
  `sorted(os.listdir(...))` order, which is case-sensitive, so on this
  machine the order is `SD-Neo-ModelSwitchRefiner`, `a1111-mini-paint-NEO`,
  `sd-webui-lobe-theme`. An extension is enabled unless its folder name is in
  `shared.opts.disabled_extensions` (or Forge's own always-disabled list).
- `modules/scripts.py`, `list_scripts("javascript", ".js")`: the files **at
  the top** of each enabled extension's `javascript/` folder (no recursion),
  sorted by filename within the extension, extensions in the order above, then
  a topological sort on any `metadata.ini` `Before`/`After`/`Requires` lines.
- `modules/ui_gradio_extensions.py`: one `<script type="text/javascript"
  src="file=<path>?<mtime>">` per file, written into `<head>` after Forge's
  own `script.js`; one `<link rel="stylesheet">` per enabled extension's
  top-level `style.css`, then `user.css`, written before `</body>`. Both go
  through the `file=` route, which serves anything under the extension's
  folder — the giscus chunk's relative import works for the same reason.

So the Lobe extension is, to Forge, a folder with one script and five routes.
A bundle with the same bytes in any enabled extension's `javascript/` folder
is the same theme, and the only things that tie the bundle to its folder are:

1. the five `/lobe/*` routes, served by whoever registers them — FastAPI keeps
   the first registration of a path, and this extension's `scripts/` load
   first by the order above;
2. `giscus-BNK3dBIH.js`, which must sit beside the bundle;
3. `package.json`, `data/prompt.json` and `locales/*.json`, read by the routes.

---

## 3. Why Mini Paint NEO needs no change

Checked by reading both repositories for anything that names the Lobe
extension, its folder, or its routes:

- Mini Paint NEO names neither `sd-webui-lobe-theme`, nor `/lobe/`, nor
  `lobe_theme_config` anywhere outside test stand-ins
  (`tests/test_wangp_protocol.py` serves a stylesheet from a made-up
  `extensions/lobe/` path to test cross-origin font handling). This
  repository names the folder only in test docstrings and CLAUDE.md.
- What Mini Paint depends on is **the bundle's behaviour**, read at runtime:
  the page's CSS variables (`--font`, `--font-mono`, the text, page and
  accent colours its WanGP theme hijack samples), the `.dark` class on the
  body, Lobe's `button { min-width: fit-content !important }` (which its
  Clipboard tiles pin against), the sticky results column and 64 px header
  its layout tests carry, the `visibility: hidden` reading of a parked panel,
  and this extension's `forge-assistant-focus-root`. All of it is the same
  bundle doing the same things from a different folder.
- **Load order.** Hosting moves the bundle from the last extension's slot to
  the first's. The bundle does nothing at evaluation but register a
  `DOMContentLoaded` listener (and spill its top-level `var`s onto `window`,
  which it already does; Mini Paint's bundles are closures and read none of
  them). Its React mount still happens at `DOMContentLoaded`, its moving of
  Forge's elements still happens in a microtask after the `onUiLoaded`
  callbacks have all run (React 18 batches a state change made outside a
  React event), so nothing Mini Paint registers with `onUiLoaded` sees a
  different page than it does today. Mini Paint's bundles register no
  `DOMContentLoaded` listener of their own except one in
  `browser/minipaint_wangp.js`, which does not look for Lobe's tree.

What *would* break Mini Paint is a different bundle: one rebuilt from source
with today's dependencies could draw a different `button` rule, a different
header height, different variables. That is the argument for vendoring the
committed build as it is (section 4) and making every change of our own as a
layer on top (section 6), which is also what the night mode already is.

---

## 4. The design

### 4.1 Vendor the build, keep the source beside it

- `theme/lobe/` — upstream's tree as reference: `src/`, `locales/`, `data/`,
  `package.json`, `vite.config.ts`, `tsconfig.json`, `LICENSE`, `README.md`,
  `CHANGELOG.md`; no `node_modules`, no build here.
- `javascript/lobe_theme.js` and `javascript/giscus-BNK3dBIH.js` — the built
  bundle and its chunk, **byte for byte the user's 3.5.4** apart from the one
  anchored patch in 4.4, so that what the user runs after the move is what
  they run now. (`lobe_theme.js` sorts among this extension's own scripts,
  between `llm_studio.js` and `mc_message_editor.js`; nothing here depends on
  evaluation order, every script waits for the page.)
- `tools/vendor_lobe_theme.py <zip or folder>` — copies the above into place,
  applies the patch, records upstream's SHA-256 and version in
  `theme/lobe/VENDORED.json`, and refuses a bundle in which the patch's
  anchor occurs other than exactly once. A test holds that the vendored
  bundle carries the patch and the recorded hash matches the file.

### 4.2 The routes

`mc_theme_api.py`, installed on `on_app_started` like `mc_voice_box_api`:

| Route | Answer |
|---|---|
| `GET /lobe/package` | the vendored `package.json` |
| `GET /lobe/prompt` | the vendored `data/prompt.json` |
| `GET /lobe/locales/{lng}` | the vendored `locales/<lng>.json`, `{"error": …}` when missing, as upstream |
| `GET /lobe/config` | the settings file, or `{"empty": true}` with 404 when there is none (the bundle then falls back to the browser's copy) |
| `POST /lobe/config` | writes the settings file |
| `DELETE /lobe/config` | removes it |

The settings file lives at `<WebUI data path>/model_chain_theme/lobe_theme_config.json`
— under the data directory like every other thing this extension keeps, never
inside the checkout (the test guard forbids writes there, and an update of the
extension must not lose the theme's settings the way updating Lobe's own
folder could). `--lobe-debug` is registered by a `preload.py` here, or read
with a `getattr` default, so a launch script that still passes it keeps
working.

The route names stay `/lobe/*` on purpose: the bundle asks for them by those
names, nothing else in the WebUI or in Mini Paint does, and keeping them is
what lets the bundle stay unpatched there.

### 4.3 Importing the user's settings

On the first start with no settings file of ours, `mc_theme_api` looks for
`lobe_theme_config.json` in every folder under `extensions/` that looks like
the Lobe extension — identified by content, not by name: a `scripts/lib/config.py`
that names `lobe_theme_config.json`, or a `javascript/main.js` that asks for
`/lobe/config` — enabled or disabled, and copies the newest. One console line
says what was imported from where. Nothing is deleted from the original.

That covers the user's machine. The bundle's own fallback covers everything
else: with no server file it loads `localStorage["SD-LOBE-SETTING"]` and posts
it straight back to `/lobe/config`, so a browser that has used the theme
restores the settings by itself on its first load after the move, even if the
original folder was removed before this extension ever ran.

### 4.4 One load where both could mount

While the original extension is still enabled, two copies of the bundle are on
the page and each would append a `#root` and render — two headers, Forge's
elements moved into whichever rendered first, and no clean way back. The
hosted copy has to stand down while the original is present, and the decision
has to be made **before `DOMContentLoaded`**, because that is when the bundle
mounts; nothing Gradio renders exists yet, and `opts` is not published until
later.

Two ways, both workable:

- **A loader with a cached decision (recommended).** The bundle is not in
  `javascript/` at all but at `theme/lobe/javascript/main.js`, and a small
  `javascript/lobe_theme_loader.js` decides synchronously from
  `localStorage["mc-theme-host"]` whether to `document.write` the bundle's
  `<script>` tag (same-origin, so no browser intervention applies), then
  fetches `/model-chain/theme/state` and stores the server's current answer
  — host or not, and whether an original Lobe extension is enabled — for the
  next load. No cache means *do not host*: on the very first load after
  installing, the original (still enabled) draws the page exactly as before
  and nothing changes; once the user disables it, the next load's cache says
  host and the hosted copy takes over. A decision that changes takes effect
  on the next load, which is how Lobe's own settings dialog already works
  (it reloads the page on save). The one window is a load straight after
  re-enabling the original, when a stale cache lets both mount once.
- **A patched mount.** Keep the bundle in `javascript/` and replace, at
  vendoring time, `document.addEventListener("DOMContentLoaded",` with
  `(window.mcThemeHost||document).addEventListener("DOMContentLoaded",`;
  a guard script that sorts before it provides `mcThemeHost`, whose listener
  checks `document.scripts` at `DOMContentLoaded` for another
  `/javascript/main.js` from a folder other than ours and stands down if
  there is one. Deterministic on every load, at the price of a (one-line,
  anchored, tested) patch to the bundle.

The loader also answers the question of **other users of this extension**: a
theme they did not ask for must not appear because they installed an LLM and
voice extension. `model_chain_theme` (none / Lobe) defaults to *none*; the
user flips it once, and the loader's cache does the rest. Settings → Model
Chain shows one read-only line: which theme is hosted, where its settings file
is, what was imported, and — while the original is still enabled — that the
hosted copy is standing down and why.

### 4.5 What the user does

1. Update this extension; start Forge; nothing changes (the original still
   draws the page; the settings file is imported in the background).
2. Settings → Model Chain → *Theme*: Lobe. Disable `sd-webui-lobe-theme` in
   the Extensions tab (or delete its folder). Reload.
3. The same page, drawn by the hosted copy; every setting as it was; Lobe's
   own settings dialog still works and now writes to our file.

---

## 5. Risks and limits

- **Updates stop flowing by themselves.** Upstream has been quiet since
  2024-05-24, and re-importing a new release is one run of the vendoring
  tool; but a Gradio or Forge change that breaks the theme is now this
  repository's to handle. That is the price of being the host.
- **The `dev` URL quirk** and the GitHub version nag stay as upstream built
  them unless the bundle is patched or rebuilt (section 6).
- **Two bundles for one load** in the window described in 4.4.
- **The licence** (section 8).
- **Nothing has run on the user's machine**, as with everything in this
  repository until it has.

---

## 6. Changing the theme itself

Three layers, from cheapest to most involved:

1. **This extension's stylesheet and scripts over the bundle** — what the
   night mode is. The bundle stays the user's bytes; the change is a Forge
   setting with a test that measures it in a real browser. Right for colour,
   spacing and small behaviour.
2. **Anchored patches at vendoring time** — one-line, counted, tested text
   replacements in the built bundle, for things a stylesheet cannot reach: the
   mount gate, the `dev` quirk, the version check. Right while they stay few.
3. **A reproducible build from source** — a lockfile made with the
   dependency versions of May 2024 (`npm install --before=2024-05-25` resolves
   to what was published before that date) and a check that the result
   behaves as the committed bundle does, after which `src/` is ours to edit
   and `tools/build_theme.py` makes the bundle. Right once there is a change
   worth making in React — a settings page of our own, the icon swap taught
   not to eat a span's whole content, the CDN calls removed.

The night mode would move from layer 1 to layer 3 only if the user wants it
*in* the theme rather than over it; nothing requires that.

---

## 7. Phases

| Phase | What | Where it stands |
|---|---|---|
| 0 | A quieter night mode: Generate and every primary button as a dim, accent-tinted surface in the dark theme; a setting, on by default; measured in Chromium | **built**, this session |
| 1 | Vendor 3.5.4 (bundle, chunk, source, data, licence), the five routes, the settings file under the data path, the import from the original folder, the loader with its cached decision, the Settings line, the vendoring tool and its tests | next session |
| 2 | The user migrates (4.5); then the original folder goes; `tests/` stand-ins keep modelling the bundle as they do now | with the user |
| 3 | Optional: the reproducible build, and whatever theme changes the user wants inside the theme | when asked |

---

## 8. The licence — the one thing to decide first

`sd-webui-lobe-theme` is **AGPL-3.0**. Copying its source and build into this
repository is allowed by that licence on its terms: the copy keeps its
copyright and licence notices, and the combined work, when distributed, is
itself under the AGPL-3.0 with its source available. This repository carries
**no `LICENSE` file today**, which in law is *all rights reserved*, and
redistributing an AGPL work inside it under that would not be permitted.
Mini Paint NEO is MIT and is a separate work; nothing there changes.

So vendoring means one of:

- adding an `AGPL-3.0` licence to this repository (the simplest honest
  position: it is a Forge extension, Forge itself is AGPL-3.0, and so is the
  theme);
- or keeping the Lobe extension as a **dependency** rather than a part — a
  `git submodule` or a pinned download into the data path at install time —
  which keeps the two works separate at the cost of the "one folder, one
  extension" simplicity the user asked for.

The first is recommended; it is the user's call, and nothing in phase 1 is
started until it is made.

---

## 9. What was read, and what was not

Read in full: `preload.py`, `scripts/settings.py`, `scripts/lib/*.py`,
`src/main.tsx`, `src/app/*`, `src/layouts/index.tsx`, `src/store/*`,
`src/styles/*` and `src/styles/components/*`, `src/features/Header/*`,
`src/features/Content/*`, `src/features/Footer/index.tsx`,
`src/features/Setting/{index,data}.tsx` and `Form/Appearance.tsx`,
`src/hooks/useInject.ts`, `src/scripts/replaceIcon.ts`, `src/const/url.ts`,
`vite.config.ts`, `package.json`, `.npmrc`, `.gitignore`, `.github/workflows/*`.
Searched, not read: the 2.2 MB bundle, for its routes, storage keys, dynamic
imports, its mount, the inlined environment and the `dev` quirk.

Not read: the sidebars', share, prompt-formatter and image-info features in
detail (they move and decorate Forge's elements and need nothing from a host),
the locales, the prompt library.

## Generate under the gallery's buttons (2026-11-06)

> "I would like to move the "generate" button that is in text to image and
> image to image, so that it appears below the image gallery buttons. This
> should not change how this content all fits into page, i still expect to see
> the progress bar (when in progress), gallery, gallery buttons, and generate
> button all in view of the screen, I just want to reorder it so the generate
> button is reachable on my phone display. Its hard to reach the top of the
> page"

The split view puts `#<tab>_generate_box` directly after `#image_buttons_<tab>`
in the results panel (`placeGenerate`; a page whose gallery has no buttons row
keeps it at the head of the gallery's container). It stays inside the results
panel, so the rule that does not draw its row while a progress bar runs holds
as it did, and a press on the bar still brings the row back -- under the
buttons now.

**Fitted together.** The Forge Assistant's fill (docs/22 §3.33,
`forge_assistant_layout.js`) kept from the first of Generate, the bar, the
gallery's container and the gallery down to the buttons. `keptBox` now ends the
kept part at the lowest kept thing -- Generate when it is under the buttons --
and `measure` counts what it nudges under the gallery (`movedBelow`) as it
counted what it nudged above it, so the gallery is what is left once the bar,
the buttons and Generate each have their one space: on a 900 px window under
the header, the gallery 96-796, its buttons 804-840, Generate 848-892. The room
the fill leaves under the kept part (`--forge-assistant-fill-after`) is under
Generate when Generate is last (style.css, `:has(+ #<tab>_generate_box)`).

**Forge's mobile script.** It moves Generate on a resize that changes its
answer to "is this a phone" -- to the top of the results column, or beside the
prompts -- and no Gradio update follows. `scheduleSplit` lays the split view
out again on the next frame after every resize.

**Verified.** `tests/test_theme_layout.py`: Generate after the buttons in the
results panel (the head of the gallery's container without a buttons row); put
back after the mobile script moves it; the fill with the gallery's container
first under the header and Generate one space under the buttons and one over
the window's bottom, scrolled and in focus mode; a run's bar where the gallery
sat at rest, the buttons taking Generate's place at the bottom while its row is
away, and the row back under the buttons on a press. Not run on the user's
phone.

## Extra networks: what the prompt has, names on hover, and focus mode (2026-11-08)

> "In extra networks, i would like to see some sort of indication of which are
> already applied in the prompt, so lets make them take a slightly transparent
> dark overlay when that lora is already in the prompt text."

> "Also, i want to see the lora name revealed in extra networks if i have names
> hidden, but i hover over it with my cursor"

**What the prompt already has** (`markApplied`, `NETWORKS_APPLIED_CLASS`). A card's
tag is read off its own click, as Forge Neo writes it -- `cardClicked('{tabname}',
"<lora:" + alias + ":" + weight + ">" ..., ...)`, the name a JSON-quoted JavaScript
string (`modules/ui_extra_networks.py`, `extensions-builtin/sd_forge_lora`) -- as
`type:name` (`cardTag`, cached per click, escapes undone), `<lyco:` read as a LoRA
(`tagKey`). The prompt's tags are every `<type:name>` and `<type:name:...>` in the
boxes the LoRA viewer reads (`APPLIED_BOXES`: the Prompt, and on Txt2Img both Literal
boxes). A card is applied when its `type:name` is among them, whatever the weight:
the test Forge's own click uses to take a tag out again
(`tryToRemoveExtraNetworkFromPrompt`). Marked again, on the next frame and once,
when a box is typed in (an `input` listener in the capture phase), a card is pressed
(its click, whatever it wrote and however), the drawer opens, and a page is shown --
which every update of the page does, so a prompt the page wrote with no typing (a
picture's settings pasted, a style applied) is read at the next update. Only while
the drawer is open; only a class is written, and only when it changes. An embedding's
card writes no tag and is never marked.

The overlay (`::after` on the card) is Gradio's darkest neutral (`--neutral-950`) at
45% opacity, so the section still states no colour of its own; Forge's card is
positioned and clips, its picture, name band and buttons placed in it, and the name
band and the buttons are lifted over the overlay (z 1 and 2) so the name stays as
readable as on any card.

**Names on hover.** With the names hidden (the drawer's names button), the card a
mouse is over shows its band, under `@media (hover: hover)`: a finger's tap leaves
`:hover` on what it tapped, and a phone says it cannot hover.

**In focus mode** (docs/22 §3.52): the drawer's head is marked
`forge-assistant-focus-keep`, so an open drawer keeps a peeking bar, and itself,
until it is closed; and Forge's popup, lightbox and context menu are drawn over the
focused workspace. Since 2026-11-14 (docs/22 §3.56) the column layout's rules are the
page's alone (`body:not(.forge-assistant-focused)`), so in focus mode the column is
the drawer and its page scrolls -- undone property by property before, its
`align-self: start` had left the page as tall as its cards over its own head -- and
the drawer hangs from the header's height, the bar's bottom whether it is shown or
peeking, where a drawer opened from the peeking bar had its title and close under it;
the quick settings drawer the same, its first settings having been under it.

Tests: `TestWhatThePromptHas` (Chromium: a typed tag dims its card with the name over
the overlay, `<lyco:...>` and any weight count, a word or a longer name does not; a
card pressed is marked and another tab's prompt marks nothing here; a prompt the page
wrote is read at the next update; one changed while the drawer was shut is read when
it opens; a Literal box counts), `TestNamesOnHover` (a card under the mouse shows its
name; on an emulated phone a hover reveals nothing), `TestTheTagACardWrites` (node:
Forge Neo's own click strings, quotes and escapes, an embedding's). Thirteen mutations
each fail a test; one survived a first pass (a mark scheduled at every update, which
the page shown at every update already does) and the redundant call was taken out.
Not run on the user's machine.

## The two columns swapped by a double tap on the divider (2026-11-23)

> "Unrelated, want an option to be able to switch the two main columns on text to
> image and image to image tab. I'm thinking, double tab the drag area that i can
> drag to resize the columns should switch them left and right. Double tap seems
> like a natural gesture."

Not the theme's: `javascript/model_chain_columns.js`, its section of `style.css`
(*Model Chain -- the two columns, swapped by a double tap on the divider*) and one
setting, `model_chain_swap_columns` (Settings → Model Chain: Page, on). It is here
because the layout of the two columns is, and two readings of it changed.

**The drag area is Forge's.** Forge Neo's `javascript/resizeHandle.js` (read at
6d5aa3b) makes each `.resize-handle-row` a grid of three tracks -- the row's first
child, a 16 px `.resize-handle` placed by `grid-column: 2 / 3`, the last child --
writes `1fr 16px 1fr` (kept as `style.originalGridTemplateColumns`), and below
704 px (`GRADIO_MIN_WIDTH * 2 + PAD * 4`) makes the row a flex row with the handle
`display: none`, 100 ms after a resize. Its drag writes `${w}px 16px 1fr`, `w` the
row's first child's width at the press plus the pointer's travel; a double click,
or two touchstarts within 200 ms, put the first template back; a window resize
scales the first track by the row's change of width.

**Swapped by order, nothing moved.** The script names the swapped tabs on the root
(`data-mc-columns-swapped`, per tab in `localStorage["mc-columns-swapped:<tab>"]`,
written when the script loads, so Forge's grid is drawn swapped from its first
paint); the stylesheet orders the row's items under it -- the results 1, the
handle 2, everything else 3 -- only while `:has(> .resize-handle:not([style*="display:
none"]))`, Forge's own word for "divided". All three orders are written: the
handle's column is definite and its row automatic, so placed after the settings it
finds column 2 taken and drops to a second row. A swap keeps each column's width:
equal halves keep Forge's first template; anything else is written as Forge's
`${w}px 16px 1fr` with the width of the column now first (`swappedTemplate`, read
before the attribute changes and written after, nothing painted between).

**What it takes from Forge.** The window's capture phase hears every press before
the handle does. A dblclick, and a second touch on the same divider within 300 ms of
a first that did not travel (`isDoubleTap`, Android's double-tap time), swap and
stop the event, so Forge's reset never runs. While a tab is swapped its mousedown
and touchstart on the divider are taken too and the drag is the script's: Forge's
would size the first track from the settings' width, the DOM-first child, wherever
they are drawn. The script's drag writes Forge's format with Forge's clamp
(`dragWidth`; the row's own `minLeftColWidth`/`minRightColWidth`, crossed) and
Forge's `resizing` class on the body. The touch listener is passive -- a
non-passive one on the window would hold up every touch on the page -- so
`touch-action: none` on these two dividers keeps a finger's drag from panning
the page; and since nothing cancels a swapped double tap's touches, the browser
makes mouse events of them where the finger was, on the other column after the
swap (Chromium: mousedown, click, and a dblclick for the pair), so those are
taken for half a second (`swallow`), and a second swap within that half second is
the same gesture's (`SWAP_GUARD_MS`). And while the Forge Assistant's panel is
open, a press outside it only puts it away (the user's rule, docs/22 §3.45), so a
double tap whose first press landed then is that closing tap and one plain tap:
neither a swap nor Forge's reset, decided from the assistant's own state -- its panel
open with Tap Outside to Close on, read at a touch's press (`closingPress`, the touch
and any mousedown of it kept from Forge too), and for a double click, whose first
press the browser never hands the page once the assistant has cancelled it, the tap
the assistant records as it puts the panel away (`lastTapOutside`: within a second
and 16 px of the dblclick, `afterClosingTap`).

**Forge's mobile script** reads a results column at `offsetLeft === 0` as a phone
and moves Generate into it at the next resize. Gradio 4.40's row is positioned, so
a results column on its left edge is exactly that: swapped, the results get the
dock's pixel of margin (`margin-left: 1px !important`, as
`.forge-assistant-docked-beside`), only while divided -- stacked on a phone they are
the phone's column and the script must see 0.

**Two readings of the row.** The one scroller (`measureScroll`) and the Forge
Assistant's fill (`Fill.read`) took "the settings' right edge past the results'
left" for a stacked row, which a swapped row is, and held and filled nothing. Both
ask now whether the two columns share any of the row's width (`sideBySide`).

Tests: `tests/test_columns_swap.py` (Chromium, Gradio 4.40's row, column and tab
rules at their values, Forge Neo's own resize handle and mobile scripts as they are:
a double click and a double tap swap and swap back, each column's width kept and
Forge's reset not run, one touch or two slow ones not a double tap, a drag then a
touch not one, the double tap's mouse events pressing nothing, two swaps at once
one; Forge's drag sizing the settings unswapped, the script's sizing the results
swapped with every width written on the way the results', a finger's too without a
pan, Forge's minimums, Forge's class during the drag; a reload swapped from the
first paint, a narrow window stacked in Forge's order and swapped again when wide,
a window resize scaling the swapped drag; Generate never moved by the mobile
script, with and without the theme; the theme's one scroller holding the swapped
columns; with the Forge Assistant's scripts on the page, a swapped tab docked in its
panel filling the row as an unswapped one does, Generate unmoved through window
resizes, a double tap where the divider was doing nothing while docked, and undocking
bringing the swap back; off drawing Forge's order and leaving the double click to
Forge, the setting remembered for the first paint), `tests/test_columns_swap_js.py` (node: the
template, the clamp, the double tap, the first paint, the listeners), and in
`tests/test_theme_layout.py` the two phases with the columns swapped and the
assistant's fill on, and the fill's stacked reading on a phone. Thirty mutations
of the script, the stylesheet and the two readings and fifteen of the pure parts
each fail a test; four survived a first pass (the mouse's stop, masked by the
script's later write -- now every write on the way is read; the guard, which the
first touch test reached only after the columns had moved from under the
finger; Forge's touch drag, from equal halves; the fill's stacked side, which no
test had read) and their tests were tightened. The dock's check was added after a
review asked for it, and needed no change to the code: six more mutations -- the
swap's pixel of margin, and the dock's hidden divider, one track, pixel of margin
and reading of "beside" -- each fail it; a seventh, the swap's rule for the results
off while docked, changes nothing (the dock gives the same pixel, and one column has
no order). Not run on the user's machine or in a Gecko build.

## An accordion's title row, all of it a control (2026-12-29)

Asked, over a screenshot of Txt2Img's settings column on a phone: "you would think
the entire area in the boarder of a accordion title activates that one, but it
doesnt! seems like only the narrow strip where text lands can be interacted with!
... I want these to be touch friendly now, with two toggles on each button row for
the accordion title 1. Open / close accordion 2. On the left, toggle on off if
applicable"; and "with other theme stuff", so it is the theme's.

**Why only the strip.** Gradio 4.40 draws an accordion as a padded block holding a
button (`button.label-wrap`) as tall as its text: 21 px of a row of 45. The padding
is the block's, which hears nothing.

**What is done** (style.css, *an accordion's title row*). On `#txt2img_settings` and
`#img2img_settings` the button takes the block's padding, by a negative margin as
wide, and is at least 48 px tall. The body below it is untouched. Every accordion in
the two columns, inner ones too, but the pipeline's stage cards, whose two-line
header is laid out on its own. The switch is Forge's own visible checkbox, stretched
to the row's height and 64 px wide; what is seen of it, a pill with a hole for its
knob, is a mask, because a mask takes no press away and a clip does.

**The tie, and letting go of it.** Forge's `inputAccordion.js` ties a section's
switch to its title: opening switches on, closing switches off, switching opens and
closes, until the first press on the checkbox, whose click listener clears `linked`
for good. The flag is a closure's, so `rowSwitches` (model_chain_theme.js) sends each
checkbox one plain `Event("click")`: the listener runs, and no browser changes a
checkbox for an event that is no MouseEvent. Once a checkbox. Forge's own
`inputAccordionChecked`, which a paste runs, then sets the switch and writes the
value without opening anything. It cannot be tied again without a reload.

Tests: `tests/test_theme_accordion_rows.py` (Chromium: every edge of a row by mouse
and by finger, the switch's whole end, the two apart, the keyboard, a paste, the
theme off, applied again). Twelve mutations each fail one. The rows were also pressed
on a real Gradio 4.40 page with Forge Neo's own script and stylesheet, in Chromium
and in a Gecko build (Firefox 162's engine), by mouse and by finger. Chromium gives a
finger just beside the switch, within some 10 px, to the switch. Not run on the
user's machine.

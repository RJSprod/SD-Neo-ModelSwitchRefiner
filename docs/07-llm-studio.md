# LLM Studio and cross-workload residency — implementation notes

Companion to the *Model Switch + LLM Studio for Forge Neo* design intent
(18 August 2026). That document is deliberately not an implementation recipe;
this one records the choices made against it, and — more usefully to whoever
picks this up next — the ones that were made *differently* and why.

Section numbers below are the design intent's.


## 1. What was brought across, and how

`prompt_master/` is a copy of `src/prompt_master/` from
[LTX_Video_Prompt_Claude](https://github.com/RJSprod/LTX_Video_Prompt_Claude)
at commit `eb80c60`, with two directories removed and **no edits at all**:

- `ui/` — the PySide6 window, chat page, MiniMax page, character editor, model
  chooser and setup wizard;
- `app.py` — the standalone Qt entry point.

Everything else is byte-identical, which is the point (§17): the prompt engine,
its vendored upstream, the MiniMax enhancer, the chat stores, the llama.cpp
client and the provisioning pipeline still `diff -r` clean against their
sources, and the parity tooling those trees carry still describes them
accurately. Updating means re-copying and re-deleting, not merging.

`krea/creativity/` is a second vendored package under the first, and is data
only — it carries its own provenance in
`prompt_master/krea/CREATIVITY_LIBRARY_SOURCE.txt` and is not from the
LTX_Video_Prompt_Claude tree at all. See `docs/08-krea-creative-mode.md`.

Two consequences are recorded in `prompt_master/VENDORED_FROM.txt` and repeated
here because they will otherwise be rediscovered the hard way:

- `core/paths.py::application_dir()` looks for `app.py` three directories up and
  will not find one. It is left exactly as upstream wrote it so the file still
  diffs clean; `mc_llm_paths.py` constructs `AppPaths` against a Forge-chosen
  root instead of letting it discover one.
- `setup_cli.py` is kept. It is the console half of the provisioning pipeline,
  it never needed Qt, and it remains a working way to provision a runtime when
  the Gradio panel cannot — a headless install, or a first run before the WebUI
  starts.

The Qt workers were not vendored, because they *are* presentation. Their
orchestration — the order of the passes, what is emitted when — was reproduced
in `mc_llm_sessions.py` as generators. The sequence of events is deliberately
the sequence the Qt signals had, because that sequence is the product: Prompt
Studio still emits its positive and negative separately (§4.2 forbids one merged
blob), MiniMax still emits its caption before its prompt (§4.4), Conversation
still emits one stream of reply text.


## 2. Where the design intent was followed exactly

| § | Requirement | Where |
| --- | --- | --- |
| 4.1 | One top-level Forge tab, compact mode selector, dedicated workspaces | `mc_llm_studio.py` |
| 4.2–4.4 | Three modes that share a runtime and share nothing else | three `mc_llm_*_panel.py` modules |
| 4.5 | Output first, then session, composer, contextual controls, advanced | panel layouts + `style.css` |
| 5 | Extension-owned ids, scoped CSS, no Gradio-generated selectors, no hard-coded colours | `mc_llm_ui.py`, `style.css`, asserted in `tests/test_llm_panels.py` |
| 6 | llama.cpp kept as an isolated subprocess; GPU / partial / mixed / CPU all preserved | `mc_llm_runtime.py` over the vendored `LlamaProcess` |
| 7–10 | Hybrid and Exclusive modes, residency ranks, demote-only-under-pressure | `mc_broker.py` |
| 11–12 | Three separate budgets; per-model capacity estimation with calibration | `mc_llm_context.py`, `mc_gguf.py` |
| 13 | Graceful degradation with every reduction reported | `mc_llm_runtime.negotiate` |
| 14 | Concise status, detail in a collapsible view, "why" answerable | `mc_llm_studio._runtime_line` / `_residency_html` |
| 16 | Shared preferences separate from three independent histories | `mc_llm_state.py` + the vendored chat stores |


## 3. Where it was followed differently, and why

### 3.1 The workload lock does not span a generation

§15 asks for image and LLM execution to be serialised through "a shared workload
lock or equivalent coordination mechanism". A literal reading — hold the lock
from `before_process` to `postprocess` — is unsafe on this host: `postprocess`
is not called from a `finally`, so a generation that raises leaves the lock held
and every later LLM request blocked until the WebUI restarts. That failure is
much worse than the race it prevents.

The equivalent mechanism used instead is asymmetric:

- the LLM refuses to *start* a turn while `shared.state` says the host has a job
  running, and re-checks after taking the lock, because the check and the
  acquisition are not atomic;
- an image generation *waits*, once and with a bound, at the top of
  `before_process` for an LLM turn already in flight — and then proceeds holding
  nothing.

`shared.state` is maintained by the host in its own try/finally, so reading it
cannot leak. The residual window is the few microseconds between an LLM's last
check and its first token. What happens if it is hit is that the two overlap for
one completion: both are on the card, both are slower, neither is corrupted —
because co-residency was always allowed and it was only the *timing* that was
meant to be tidy.

The lock itself is not a `threading.RLock`, for a related reason. A workload
here is held across a generator, and a generator is not guaranteed to finish on
the thread that started it: Gradio runs a handler on a worker thread, and an
abandoned run — a cancelled one, a closed tab, one whose frame ended up in a
reference cycle because it raised — is finalised by the garbage collector, on
whichever thread happened to trigger the collection. `RLock.release` from that
thread raises `RuntimeError: cannot release un-acquired lock`, so the `finally`
that was giving the card back does not, and the lock stays held for the rest of
the session; because an `RLock` lets its owning thread re-enter, the damage is
invisible until a run lands on a different Gradio worker and waits for the GPU
forever. `mc_broker._JobLock` therefore records an owner for *reentrancy only* —
a chained generation is still one workload with two stages — and accepts the
release from anywhere, because `workload` releases exactly once per acquisition
and it is that pairing, not the thread it happens on, that keeps the count
honest.

### 3.2 The broker never asks a family to make room for itself

§9's eviction ranking is implemented for cross-workload decisions only. Image-on-
image eviction stays entirely in `mc_memory`, which has the cache bookkeeping and
the Forge entry points to do it properly; the broker would only be guessing at
both. `_victim_order` therefore never returns the asking family.

### 3.3 An image generation always outranks an idle LLM

The deciding is one-directional, and this is the direction §18 forces. A
foreground image pass can reclaim an idle llama-server's VRAM, because
"ordinary txt2img/img2img remains functional" outranks any placement the LLM
would have preferred.

The reverse never happens. §13 used to make it a setting — three policies, one
of which ("LLM priority") demoted image residency to pay for a placement — and
the setting is gone, because in practice there is no case for it. The image
model is the workload the user is waiting on; the language model writes a
prompt for it and then has nothing to do. A checkpoint evicted for a prompt is
wanted again seconds later, so the borrowed VRAM is paid for twice, and on a
24 GB card that arrived in a user's console as `Moving model(s) has taken 5.92
seconds` followed by `Moving model(s) has taken 8.07 seconds` — thirteen
seconds added to every press of Generate to undo an eviction that had bought
the writer a few seconds. `_victim_order` now answers `()` for the LLM in both
residency modes, and `negotiate` shrinks instead of asking.

The rule holds in **system RAM** as well, and for the same reason rather than by
analogy. The card was only ever where it was first noticed; what the rule is
actually about is which of two workloads somebody is waiting on. The image side
keeps every weight that is not currently on the card in host RAM — Forge's
`unload_all_models()` moves them to the offload device and does not free them —
so a RAM-resident llama-server is charged to every move the image model makes,
not just to the one generation that wanted a prompt.

What made this worth implementing rather than leaving as a preference is that
the cost is **silent**. A VRAM shortage announces itself: the pass does not fit,
`free_memory` runs, and what is left over is a number. A host-RAM shortage
produces no error at all. The operating system serves whichever pages it still
has, reads the rest off the pagefile, and the only evidence is the clock. From
one user's console, the same 12866.82 MB module:

```
Moving model(s) has taken 11.35 seconds     RAM free            1134 MB/s
Moving model(s) has taken 83.30 seconds     12.5 GB llama-server in it   154 MB/s
```

So `mc_memory.make_host_ram_room` asks before the weights move rather than after
a shortfall. Two things about how it asks were got wrong the first time and are
worth stating as rules:

- **The weights not on the card decide whether the image side has a stake.** Not
  the model's size — the model's size minus what is already resident in VRAM,
  which after a good preload is zero. A weight in VRAM is not going to be read
  from system RAM and is not a demand on it. The first version asked for the
  whole model and ended an idle llama-server on every press of Generate while the
  next log line said all 18.4 GB was on the card. Activations do not count
  either; they are a VRAM cost.
- **The floor decides whether to act.** By the time this hook runs, the weights
  that are not on the card are already committed in this process — Forge's
  offload copy after an unload, the RAM cache before a Stage 2 switch, the
  loader's state dict after a cold load — and reading them back onto the card
  allocates nothing of any size. So the question is not "is there room for
  them" (memory already spent; always no on a full machine) but "is the machine
  below its floor" (paging risk). The second version stacked the weights on top
  of the reserve and stopped a server with 3.2 GB free, for a read-back that
  then ran at 1037 MB/s — full speed, thirty seconds of restart bought for
  nothing. Now the demand is zero and the reserve alone is asked: above the
  floor the server stays; below it — free RAM at nothing with a 12.5 GB
  llama-server in it, the crash log's shape — it goes.
- **It runs after every language-model phase and before the first weight moves.**
  The model-chain `process` hook for Stage 1 — after every script's
  `before_process`, where the Creative Writer runs, and before conditioning loads
  the text encoder — and the switch for Stage 2. Not `make_vram_room`, which
  `before_process` reaches *before* the writer: a reclaim there stopped a server
  the same generation restarted twenty milliseconds later. On a machine that is
  genuinely short, the order is the language model runs, *then* it goes, then
  the weights move.

A warm-up never asks, for exactly the reason it does not ask for VRAM: nobody has
pressed anything yet, and the generation that does arrive asks for itself.

"Idle" means the same thing in both domains — no `FAMILY_LLM` workload holding
the lock — and is checked twice, at the fan-out and again inside each runtime,
because a read and a stop are not one atomic act and the one thing this must
never do is end a reply somebody is watching arrive.

### 3.4 The warm tier for the LLM is the OS page cache

§7.2 asks that the intent of a warm layer survive where the mechanism differs,
and for llama.cpp it differs completely: there is no "move these weights to
system RAM" call to make. What there is instead is `mmap` — after one load the
GGUF's pages are resident in system RAM, and stopping the server does not evict
them, so a restart reads at memory bandwidth rather than from disk.

Nothing has to be done to get this except *not* do the one thing that would lose
it, which is to thrash RAM hard enough that the kernel drops the pages. That is
why the default release mode stops the server rather than reloading it
elsewhere. The alternative — restarting with `--n-gpu-layers 0` — is offered as
a setting for people who would rather spend the RAM than the reload.

### 3.5 Reduction instead of displacement

§13 asks for "whichever residency creates the least disruption" to be demoted.
With displacement of the image side off the table (§3.3), what is left is an
order in which the LLM gives up its *own* resources, and it is the order of
increasing cost: the context first, because a cache nobody has filled is the
cheapest thing on the card to give up and a 128k context sized automatically to
fill free VRAM is frequently exactly that; then, for a mixture-of-experts
model, the experts, which are most of the weights and are consulted two at a
time; then blocks, four at a time; then the whole model in system RAM.

Every rung is reported, which is §13's other requirement and the reason the
ladder is legible from a console log rather than only from a debugger.

### 3.6 Gradio 4.40, not newer

§5 says to target the components the host actually has. Two visible
consequences: `gr.Chatbot` is used with the `[user, bot]` pair value rather than
the message-shaped one, and grouped style options are flattened with the group
kept as a label prefix, because Gradio 4's `Dropdown` has no optgroup.


## 4. The estimator

The arithmetic is:

```
kv bytes per token = blocks × kv heads × (key width + value width) × element size
```

with each of those read from the GGUF header (`mc_gguf.py`), and both cache
halves sized separately because llama.cpp quantises them separately. This is
what makes the estimate model-specific in the way §12 requires: a grouped-query
model with 8 KV heads costs a quarter of what a 32-head model of the same width
costs, and no constant is right for both.

Weights and cache are close to exact. The compute buffer is not — it depends on
the batch size, the backend, and the graph llama.cpp plans — so it starts as a
coarse allowance and is then *replaced by measurement*. What is recorded is the
**overhead**: observed total minus the weights and cache the arithmetic already
accounts for. Storing the total would be useless the moment the context changed,
because the cache term scales with context and the overhead does not.

`Estimate.calibrated` is what lets the panel say "calibrated from a real load"
rather than "estimated", which §12 asks for explicitly.

One thing to preserve if this is refactored: **the estimator preview must not
reclaim.** `negotiate(reclaim=False)` exists because the panel is rendered when
the tab is built and every time the accordion opens, and a preview that evicted
a checkpoint to populate a table would be a worse bug than any it was drawing
attention to.


## 4a. Not every block is the same block

The arithmetic above reads `blocks × kv heads × …` and that is how it was
first written — one scalar per model, multiplied by the block count. GGUF does
not promise that. The four attention keys may be **arrays with one entry per
block**, and llama.cpp writes them that way for every architecture whose blocks
differ from one another: hybrid attention/state-space models where only some
blocks attend at all, and interleaved local/global designs where the
sliding-window blocks are shaped differently from the full-attention ones.

Reading one of those as a scalar is not a rounding error. `int([8, 8, 0, 8])`
**raises**, and it raised inside a property — so choosing such a model put

> `int() argument must be a string, a bytes-like object or a real number, not 'list'`

in front of a user who had done nothing but pick a file, and put it there again
on every reply. The estimator panel showed it as a bare "Error" toast, because
its HTML is one of the outputs of *Use this model* (see 6c).

So `mc_gguf` reads these four keys as **tuples with one entry per block** —
`head_counts`, `head_counts_kv`, `key_lengths`, `value_lengths` — a scalar
being the one-entry case that applies to every block. The single-number
properties (`head_count_kv` and friends) are derived from the tuples for status
lines, rather than the tuples being derived from them. `_whole()` makes every
read total: a header that says something unexpected is a reason to estimate
coarsely and say so, never a reason for a property access to raise into a panel
that was only drawing itself.

`kv_bytes_per_token` then **sums per block** instead of multiplying. That is
not only about not crashing: multiplying the widest block by the block count
overstates a hybrid model's cache by a factor of two or more, which a user sees
as a context ceiling far below what their card can actually hold. A partial
offload is costed from the *end* of the model, because that is the end
llama.cpp offloads.

## 4b. One place the sampling numbers are written down

Conversation's temperature, top-p and reply-token defaults come from
`prompt_master.chat.characters` — `DEFAULT_TEMPERATURE`, `DEFAULT_TOP_P`,
`DEFAULT_MAX_REPLY_TOKENS` — and the seed's "draw a fresh one" sentinel comes
from `core.models.RANDOM_SEED`. The panel had its own literals, which happened
to hold the same numbers; the point is not the numbers but that a second copy
of them is how a front end quietly stops matching the engine it is a front end
for.

`ChatRequest`'s field defaults use `default_factory`, because a dataclass field
default is evaluated at *import* and nothing in the LLM half may import the
vendored package then (§18). A factory is evaluated per request, which is late
enough.

Below that, every control falls back twice: to the value the character was
saved with, and then to the vendored default. A cleared Gradio number box hands
the handler `None`, and the answer to that is the character's own setting —
never a crash, and never a literal invented in the panel.

Prompt Studio and MiniMax already worked this way and were left alone: their
per-pass temperatures live in `prompt_engine.motion`, `speech` and
`minimax.enhancer`, which carry upstream's numbers with upstream's reasons
beside them.

## 5. Layering, and the one hook

```
mc_llm_*_panel  ->  mc_llm_sessions  ->  mc_llm_runtime  ->  mc_broker
       |                                      |                  |
mc_llm_browse  ->  mc_llm_native        mc_llm_context      mc_memory
       |                                      |
mc_llm_files  <-  mc_llm_setup            mc_gguf
```

`mc_llm_files` imports neither Gradio nor the vendored package, which is what
lets `mc_llm_setup` use it and what lets it answer on an installation where
neither of those will import — the installation most likely to be typing a path
into the setup panel.

`mc_memory` does not import `mc_broker`. The image half stays importable,
testable and correct on an installation that never loads the LLM half — which is
also how §18's regression requirements are met by construction rather than by
care. What `mc_memory` has instead is one optional callback,
`set_foreign_reclaim`, installed by `mc_broker` at import and called only when
Forge's own eviction has fallen short. It never decides *whether* another
workload should give ground.

Two details of that seam are easy to get wrong and are worth stating:

- **Units.** `mc_memory` passes a *deficit* (bytes still missing, reserve
  already included). `mc_broker.request_vram` takes a *requirement* and
  subtracts free VRAM itself. `_reclaim_for_image` converts between them. Handing
  the deficit straight over subtracts free VRAM twice, evicts something, and
  leaves the pass short anyway.
- **Lock ordering.** The two reclaim paths take their locks in opposite orders,
  so `Runtime.release` acquires its lock with a timeout rather than blocking.
  Giving up costs an eviction that did not happen — which the caller already
  handles as a shortfall — where a deadlock would cost the whole WebUI.


## 6. What was not built

Recorded so it is a decision rather than an oversight:

- **No cross-extension protocol.** §19 lists it as a non-goal for a first
  release. The broker's `register_reclaimer` is shaped like one and could become
  one, but nothing outside this extension can register today.
- **No simultaneous image and LLM inference.** §19 again, and §8: co-residency
  is not co-execution.
- **No replacement of Forge's memory manager.** Every image-weight movement in
  this work goes through `memory_management.free_memory`, which moves weights to
  their offload device rather than discarding them — so a checkpoint demoted for
  an LLM stays in `mc_memory`'s RAM cache and coming back is still a warm swap.
- **No full provisioning wizard.** `mc_llm_setup.py` covers the runtime — the
  part with no alternative — by three routes: detect one already in place,
  adopt one from anywhere on the machine, or download the pinned build where
  the manifest has one. Choosing a GGUF and a projector, and reusing an
  existing standalone install whole, are in the panel too. What is *not* here
  is downloading the pinned 16-27 GiB model, which `setup_cli.py` already does
  and is already tested upstream.

  This was originally left out entirely, and that was wrong: the panel could
  reach a state whose only recovery instruction was upstream's "Run Models and
  Hardware setup first" — a Qt wizard that does not exist in this extension. A
  dead end is worse than a missing feature, because the user cannot tell it is
  one. Two lessons worth keeping: an error message inherited from another front
  end may name a way out that this one does not have, and a two-step setup
  offered second-step-first is not a setup flow.
- **No response prefix in Conversation.** The standalone application can write
  the first words of a reply and have the model carry on from them
  (`prompt.prefix_instruction`, `Conversation.response_prefix`); the storage and
  the instruction are both vendored and unused here. It is a composer feature
  rather than a per-message one and was left for a later pass. (Section 41's
  *Start reply with* is the user's version of it: for the next reply only,
  kept beside the thread, and put on the wire as a prefill rather than asked
  for by an instruction. Both vendored pieces are still unused.)


## 6a. The containment rule, and what it costs

`AppPaths.contained` requires the runtime to resolve to a path inside the
install root, and `AppPaths.locate` deliberately does not require that of the
weights. Upstream's distinction, kept: the runtime is a program this extension
*starts*, the weights are a file it reads, and a state file that could point the
launcher at an executable anywhere on the disk is a different kind of object
from one that points at a model anywhere on the disk.

Three consequences fall out of it, all in `mc_llm_setup.py`:

- **Symlinks are out.** `contained()` calls `resolve()`, which follows them, so
  a symlink into the root resolves back outside it and is refused. Copying is
  the only honest way to satisfy the rule.
- **A release directory is copied whole**, because llama.cpp loads its shared
  libraries from beside the server and the executable alone would not start.
- **A system-packaged binary is copied alone**, because its directory is
  `/usr/bin` and copying that would be absurd. `_is_build_directory` is the test
  that separates the two cases — it looks for sibling `llama-*`/`ggml-*` files —
  and the single-file result is reported with its caveat rather than silently.

`MAX_ADOPT_BYTES` and `MAX_ADOPT_ENTRIES` are not a limit on how big a llama.cpp
release may be. They are the guard against being pointed at a folder that
*contains* a release rather than at the release.


## 6b. Paths typed into a text box

Three of the panel's controls ask for an absolute path, and for a while a text
box was the only way to supply one. That is a fine interface for somebody who
already has the path on a clipboard and a poor one for everybody else — and it
was worse than it looked, because *the obvious way to get a path onto a Windows
clipboard produces a path that names nothing*. Explorer's **Copy as path**
copies `"C:\models\thing.gguf"` **with the quotes**, and the resulting "there
is nothing at ..." names a path that reads as exactly right.

`mc_llm_files.py` is what stands between a paste and a `Path`. Everything it
undoes is something a real clipboard does:

| What arrives | Where from |
| --- | --- |
| `"C:\models\thing.gguf"` | Explorer's *Copy as path* |
| `file:///C:/models/thing%20one.gguf` | a file dragged onto the box |
| `%USERPROFILE%\models`, `$HOME/models` | a path written down in a note |
| a path with the line break still in it | a copy out of a chat window or a PDF |

It also answers two questions that used to be refusals:

- **A folder is an answer.** "My models path" is, to most people, the folder the
  models are in. Given that folder, the honest replies are "here is the one
  model in it" and "it holds these six — which one?". Refusing both with "there
  is no model file at ..." sends somebody back to the file manager to do work
  this can do.
- **A shard is corrected.** llama.cpp is handed `-00001-of-00003.gguf` and finds
  the other two itself; handed the third it loads a third of a model and fails
  oddly. Picking the wrong shard out of a folder listing is a reasonable
  mistake, so it is fixed and reported.

Everything the module works out is *reported and written back into the box* —
the panel's four outputs from **Use this model** exist so that a user who
pasted one thing and got another can see which. A silent correction would be
the same bug in a nicer coat.

`mc_llm_browse.py` is the other half: **Browse**, so the paths need not be
pasted at all. It opens the operating system's own dialog
(`mc_llm_native.py`), because that is what the word means to everybody who
presses the button, and because reaching a models folder eight levels down a
drive is one keystroke there and eight clicks in anything drawn in a page.

The in-page listing is still there, as the fallback, because the native dialog
is not always the right thing to open — and this was originally built the other
way round, which was wrong:

- A WebUI started with `--listen` or `--share` is being looked at from another
  machine. A dialog opened by the server appears on the *server's* screen, and
  from the browser's side the button does nothing at all until it times out. So
  `mc_llm_native.available()` reads the host's own `cmd_opts` and declines
  before opening anything, and the in-page drawer opens instead **with the
  reason in it**. A Browse button that silently does nothing is the one outcome
  worth engineering around.
- A dialog runs in a **subprocess**, never in the Gradio worker thread. Tk is
  not thread-safe, a Tk that dies takes its process with it, and a dialog
  nobody dismisses would otherwise hold a worker forever. A child process can
  be killed on a timeout; a thread cannot.
- On Windows the route is **PowerShell and `System.Windows.Forms`** before
  `tkinter`, because the popular one-click Forge packages ship an embedded
  Python and an embedded Python has no `tkinter` — missing on precisely the
  installations most likely to want this. A route that reports itself missing
  falls through to the next; a route that timed out does not, because somebody
  who has already left one dialog open does not need a second.

One picker is built per box because Gradio wires outputs statically and a
shared one cannot know at build time which box it will fill. Navigation binds
to `input` where the host has it, because a dropdown whose choices the handler
replaces fires `change` on the replacement and walks a folder deeper on every
click.

## 6c. Panels that draw failure instead of raising it

`_estimator_html`, `_residency_html` and `_runtime_line` each wrap a body that
can raise. The estimator's wrapper is the load-bearing one: its HTML is *one of
four outputs of "Use this model"*, and Gradio discards every output of a handler
that raises. So a model could be recorded correctly, the panel show nothing at
all, and the only feedback be the word **Error** in a toast — which is
indistinguishable, from the user's side, from the model having been rejected.

The rule this settles on: a panel that cannot draw itself says which panel and
why, in the space where it would have drawn, and lets the rest of the click
stand.

The same class of confusion produced the memory radios' refresh on
`block.load`. Those controls are built once, when the WebUI starts, from
settings the Settings page can change afterwards — so the panel could show
*Hybrid* while the residency view directly under it said *Exclusive*. Both were
telling the truth about different moments.

## 7. Tests

`tests/test_gguf.py`, `test_llm_context.py`, `test_broker.py`,
`test_llm_runtime.py`, `test_llm_studio.py`, `test_llm_panels.py`,
`test_llm_files.py`, `test_llm_accel.py` and `test_cross_workload.py`. They run
without a GPU, a model file or a WebUI.

Three are shaped by their failure modes rather than by their feature size:

- `test_broker.py` is mostly about evictions **not** happening, because
  "never unload merely because another workload started" is the invariant and
  every violation of it is silent;
- `test_cross_workload.py` exists only for the seams between the two halves,
  which is where the two bugs found during implementation both were;
- `test_llm_panels.py` builds every panel against the faked Gradio, because a
  UI this size is mostly wiring and wiring fails at build time or not at all;
- `test_llm_files.py` is a list of real pastes rather than invented edge cases.
  Every string in it is something a clipboard actually produces, which is the
  only reason any of them is worth handling;
- `test_gguf.py`'s per-block class is written from the format specification
  rather than from a model: the smallest model that would exercise it is 16 GB,
  and a synthetic six-block header exercises it in a millisecond;
- `test_llm_accel.py` asserts, more than anything else, a **reclaimer that was
  never called**. Cooperative memory is not "little was released", it is
  "nothing was asked for", and a test that checked free VRAM afterwards would
  pass against an implementation that asked and was refused.

`test_llm_setup.py` has one fixture worth reading before adding to it: the
install root is a *subdirectory* of `tmp_path`, not `tmp_path` itself, so that a
test writing "a llama.cpp build elsewhere on the machine" is really writing it
outside the root. Rooting the install at `tmp_path` made every such build
contained and every containment assertion vacuous — which is how it was written
the first time, and all six containment tests passed while asserting nothing.

What still needs real hardware: that a GGUF loads and answers, that a vision
projector actually sees an attached image, that co-residency of a real
checkpoint and a real LLM behaves as the estimator predicts, that calibration
converges on a real card, and that the tab survives a third-party theme.


## 8. The Conversation redesign (19 August 2026)

Six complaints, one shape. They are recorded together because four of them turn
out to be the same mistake made in four places: *the tab was laid out as though
it were a page rather than an application*.

### 8.1 The tab opened on the wrong mode

`_build` restored the mode selector from preferences and hard-coded
`visible=True` on Prompt Studio's column. A tab left on Conversation therefore
opened with the selector reading **Conversation** and Prompt Studio's panel
underneath it. Both controls were telling the truth about different things,
which reads — correctly — as the mode selector not working.

The fix is one expression (`visible=(value == initial)`), and the lesson is the
one §6c already records about the memory radios: **a control restored from
storage and a layout decided at build time are two states, and two states of
one fact will disagree.** Anything read out of preferences has to be read once
and used everywhere it is expressed.

### 8.2 Three columns, and the conversation in the middle of them

§4.3 asks for the conversation to receive most of the visual space, and the
first version answered it with proportions: a 1-part rail, a 4-part stage, a
2-part inspector. Proportions are not the same answer. A rail that is always
there is not secondary, it is *narrow*, and it costs the transcript a third of
the window permanently to hold controls that are looked at once a session.

So the two side columns are one drawer, hidden with `visible=False` rather than
made small. That distinction is the whole of it: Gradio does not render a
hidden column at all, so the stage is not "given more space", it is given the
window. Threads, the character and the persona are accordions inside it.

Choosing, editing and creating a character are also one section rather than
three places, because they are three things done to the same object: the
drop-down is who you are talking to, and the editor under it is that same
character, opened when it is being changed.

### 8.3 The transcript's height came from a number

`gr.Chatbot(height=560)` is an inline style, and an inline style is the end of
the argument — no stylesheet can respond to the window after it. So the panel
was 560px of transcript plus however much composer, action row and status the
mode happened to have, and whatever that added up to is what the page scrolled
to show. Scrolling a page to reach the box you type into is the one thing a
chat window must never make anybody do.

The component is now built with no height at all, and the height is decided in
two halves:

* `javascript/llm_studio.js` measures the distance from the top of the tab to
  the bottom of the viewport and publishes it as `--mc-llm-available`. This is
  the half that cannot be done in CSS: where the tab starts depends on the
  browser chrome, the host's header, how many rows the tab strip wrapped to and
  any theme in play.
* `style.css` makes the workspace that tall, makes the stage a flex column, and
  lets exactly one child grow. Everything else — the head, the action bar, the
  attachment row, the composer — is `flex: 0 0 auto` and measured by its
  contents.

Every `var(--mc-llm-available, …)` carries a pure-CSS fallback of the same
quantity, so the tab lays out correctly with the script absent and exactly with
it — which is §5's rule about JavaScript being enhancement, applied to layout.

Two escape hatches: below 900px the drawer becomes a full-width row above the
stage, and below 560px of *height* the page gets its scroll bar back, because a
transcript squeezed into nothing is not a transcript.

### 8.3a Two things the first attempt at that got wrong

Both were reported from a real browser and neither was visible from reading the
code, which is why `tests/test_llm_studio_js.py` now executes the arithmetic
under node.

**It measured the wrong element.** `--mc-llm-available` was measured from the
top of `#mc-llm-studio` and applied to the workspace — but the mode selector,
the model chooser and the status line sit in between, so the workspace was
given their height as well. That difference is exactly how far below the fold
the composer sat. It is measured from `#mc-llm-chat`, the workspace itself, and
published there.

**It fed itself.** The measurement was `innerHeight - getBoundingClientRect().top`,
and a rect's `top` falls as the page scrolls. So a scrolled page measured
*larger*; the workspace was then set taller; a taller workspace makes the page
taller; a taller page allows more scroll; the next measurement is larger again.
Over a dozen clicks a 756px workspace became 1485px, with the extra height
showing as blank space under the messages because Gradio's `.bubble-wrap` is
`height: 100%` over content that starts at the top.

The fix is to measure the element's position in the *document* —
`rect.top + scrollY` — which does not depend on the height being set, because
nothing above the workspace does either. Two guards sit behind it: the result is
clamped to the window height, so a measurement that has gone wrong costs a
workspace that is a little short rather than one that cannot be scrolled back
out of, and the workspace is `overflow: hidden` so a child that mis-measures
itself cannot make the page taller and start the loop again.

The scroll-invariance is the test worth keeping: same element, same place in the
document, two scroll positions, one answer.

### 8.3b The composer is sized first

"Fits the window" is not the same requirement as "the transcript is tall", and
when they conflict the composer wins — a thread too short to read is scrolled, a
composer below the fold cannot be used at all. So the stage states the priority
the only way a layout can: the head, the action bar, the image box and the
composer are `flex: 0 0 auto`, measured by their contents and never shrunk, and
the transcript is `flex: 1 1 0` with a deliberately small `min-height` and takes
whatever is left.

Three ceilings keep the fixed half honest, since all three sit between the
transcript and the bottom of the window: the composer is at most a third of the
stage (and its textarea stops at six lines rather than twelve), the action bar
at most 40% with its own scroll, and the image box at most 30%.

### 8.3c One gesture, both ways

A `Chatbot` bubble has one affordance — a click — so the click that opens the
action bar on a message is also the click that puts it away. Clicking a
*different* message moves the bar to it. The ✕ stays, because a bar left open
above the composer wants a way out that is not "find the message again", but it
is no longer the only one.

### 8.4 The upload box overlapped the buttons beside it

`gr.Image` was a column inside the composer row, sharing it with the message
box. A drop target has a minimum size of its own and does not shrink into the
gap left for a text box, so it drew over the send controls. It is now a row of
its own, hidden until **Attach** opens it — which also means the composer is
two controls rather than three for everybody not sending a picture, and that
the "this model has no vision projector" warning arrives when the box is
opened rather than when the reply fails.

### 8.5 Per-message actions, and the constraint that was mistaken for a wall

§6 recorded "no per-message affordances in Conversation" because Gradio 4's
`Chatbot` has nowhere to hang a `⋯`, and branching was reduced to "copy the
thread from its last turn, then delete back". That was the wrong trade. The
actions are the feature; the component only decides *where they are drawn*.

`Chatbot` has a `select` event. So a click nominates a message, and the actions
are one bar under the transcript applying to whichever message is nominated —
edit, regenerate, continue, send again from here, branch from here, delete,
delete from here, and the version pager. Everything the standalone application's
menu offers, in one row instead of sixty menus.

Three details are load-bearing:

- **The row/column a click reports is not a message index.** `Chatbot` takes
  `[user, bot]` pairs, so one exchange is one row holding two messages and two
  replies in a row are two rows with an empty left side. The map is built *with*
  the transcript, in one pass, and carried in a `gr.State`. Deriving it a second
  time somewhere else is how a click would come to name the message beside the
  one clicked.
- **Regenerating pages rather than replaces.** `history.Message` has kept its
  versions all along (`add_version`, `show`, `drop_version`) and the Gradio
  panel was throwing them away by deleting the reply and appending a new one.
  It now does what the standalone application does, which is what makes a
  regenerate reversible: the attempt that came back worse is undone with `◀`
  rather than by regenerating until luck returns.
- **The transcript is rebuilt, not patched.** Every action returns the whole
  view — rows, position map, selection, action bar — from one function, because
  they are one fact about one conversation and a handler that returned three of
  the four would leave the fourth describing a thread that is no longer on
  screen.

`Regenerate`, `Undo` and `Clear thread` are gone from the bottom of the panel.
The first is per-message now; the second is "delete from here" on your own
message; the third was a thread deletion with the file left behind.

### 8.6 Setup was a footnote to whichever chat was open

"Models, hardware and memory" was an accordion under the mode views. Two things
were wrong with that, and they pull in opposite directions.

Everything in it that is a **plain value** — context sizing, the buffer, the
context size, the two cache types, the residency mode, the policy, the release
behaviour, the folders — describes the installation rather than the click being
made. That is exactly the test this extension already applies to decide that a
control belongs on the Settings page (see the comments on `OPT_VRAM_RESERVE`
and the progress theme). So they are registered as Forge settings, the host
persists them in `config.json` with everything else, and they survive a restart
without this extension writing a line of storage code for them.

Everything in it that is **not** a plain value — the OS file dialogs, the
pinned-build download, the estimator, the residency table — cannot be drawn on
the Settings page at all: `ui_settings` builds one control per registered option
and there is no hook for a panel. Those are now **Setup**, a fourth mode in the
same selector as the other three.

`mc_llm_state.preferences()` is what keeps this from being a migration. It
reads three layers — the defaults, the preferences file, then the Settings page
for the five keys in `HOSTED` — so `mc_llm_runtime.config()` and the estimator
ask the same function the same question they always asked, and a headless
install with no `modules.shared` still answers from the file. `remember()`
writes both, because writing only the file for a key the Settings page is
authoritative for would make it look like it had worked and change nothing
anybody could observe.

One shape worth keeping if this is refactored: the option **default** for a
radio is a *label*, not a value (`label_for_context_mode`). What a Gradio radio
stores is the string it displayed, which is also why `mc_broker.resolve`
accepts either half of the pair.

### 8.7 What is left on the tab

A model chooser, `↻`, **Load**, **Unload**, and the status line.

The chooser is filled by `mc_llm_files.library()`, which walks the models folder
(`mc_llm_paths.models_root()`, its own setting because a models folder is very
often on another drive and shared with another front end) and drops the three
things nobody would choose to *run*: vision projectors, every shard of a split
model but the first, and anything below a depth cap so pointing it at a whole
drive costs a bounded walk. The **currently recorded model is added even when it
is outside that folder** — a model may be recorded from anywhere, and a chooser
showing nothing selected on an installation that works perfectly reads as the
model having been lost.

Choosing and loading are separate presses because they cost differently:
recording is a line in a file, loading is twenty gigabytes off a disk, and a
dropdown that loaded on every change would make scrolling the list an expensive
mistake. The chooser binds to `input` and not `change` for the reason §6b
already records for the picker's dropdowns — this code refills it on load and on
every rescan, and `change` fires on the refill.

The projector is deliberately not carried across a model switch or inferred from
the new model's folder. `model_choice`'s own reasoning stands: a projector has to
match the model it was made for and a file name does not prove that it does. One
sitting beside the new model is mentioned, and applying it is a press in Setup.

### 8.8 What the console is told

Every LLM run narrates itself to the WebUI console at INFO, through one wrapper
— `mc_llm_sessions._traced` — rather than through each mode logging for itself,
because what is worth saying is the same for all three: it started, what it is
waiting for or doing, how it ended, and how long it took. A run in progress says
so every five seconds with a character count, which is slow enough to read in a
terminal that is also carrying a generation's progress bar and quick enough that
a run which has stalled is visibly not moving. `mc_llm_runtime` adds the two
lifecycle lines around the one that was already there — starting llama-server
with the model, device, placement and context, and stopping it with the VRAM
released — and the tab logs Load, Unload and a model change.

**Nothing logged is content.** No prompt, no reply, no message, no character
name, no thread title. What is logged is the kind of run, the stage it reached,
sizes, elapsed times, and the model and device — which is the same class of
thing the image half already logs about checkpoints. Failures are logged with
their message, because the whole purpose of that message is to be read by the
person who has to fix it, and the vendored layers raise sentences about paths
and servers rather than about what was said.

`tests/test_llm_studio.py::TestWhatTheConsoleIsTold` asserts the second
paragraph, because the difference between a status line and a transcript of a
private conversation is one careless format string.

### 8.9 The top bar was four hundred pixels of chrome

Reported from a real install, and worth recording because none of it was a
layout bug — every element did exactly what it was told.

The status line said:

> Model: Q4_K_M · Device: NVIDIA GeForce RTX 3090 (24575 MiB, 23304 MiB free) ·
> Server: stopped

It was in a `gr.HTML` with no `scale`, in a `gr.Row` whose other child was a
`gr.Column(scale=4)`. A Column takes the width a Row's scale gives it and then
makes its contents fit *that*, however tall that turns out to be — so the
status was given the narrow remainder, wrapped to ten lines, and set the height
of the whole bar. The four mode radios wrapped to two rows underneath. Between
them the tab's chrome was taller than its conversation.

Three changes, in order of how much they were worth:

**The status is a chip, not a sentence.** One word — *Loaded*, *Unloaded*,
*Loading…*, *Not set up* — with a dot, `white-space: nowrap`, and a `max-width`
so it can never wrap the row it lives in whatever it is asked to say. The
sentence is not thrown away: it is the chip's `title`, it is the first line of
Setup's residency view, and every state change is already in the console with a
timestamp. `ui.state()` is the helper, and it escapes into an HTML *attribute*
now as well as into a body — a GGUF's `general.name` is still somebody else's
free text.

`_load_model` became a generator so the chip can say *Loading…* before the
load and *Loaded* after it. That is a state a status can only report by being
told, because at the moment it matters nothing has changed yet.

**The bar is flat.** One `gr.Row` with six controls and no nested Column, every
one of them `scale=0, min_width=0` except the model chooser, which is the only
control whose text is not known in advance and so is the only one allowed to
take the slack.

**It is sized as chrome.** `font-size: 0.9em`, tight button padding, and the
mode radios' labels given `white-space: nowrap` and small padding so four fit on
one line. 38px, measured, against roughly 400 before.

The composer's side buttons were the same class of mistake one level down:
Send, Stop and Attach stacked vertically were taller than the three-line message
box beside them, so *they* decided how tall the composer was. Stop and Attach
share a row now, and the stack stretches to the box's height rather than
setting it.

### 8.10 Following a reply, and the question that has to be asked first

The transcript is meant to do what every chat window does: stay at the end while
you are at the end, and hold your place while you are not.

The first version asked the question from inside the `MutationObserver` —

```js
const distance = target.scrollHeight - target.scrollTop - target.clientHeight;
if (distance <= FOLLOW_SLACK_PX) target.scrollTop = target.scrollHeight;
```

— and a `MutationObserver` runs *after* the new content is in the DOM. So a
reply taller than the slack made `distance` large for a reader who had been
pinned to the bottom a millisecond earlier, and the answer came back "no". There
is no reading of the DOM after the fact that answers "were you at the end?",
because the thing that moved is the definition of "the end".

So it is answered from `scroll` events, which fire only when the position
actually changes, and the observer does what the recorded answer says:

- **pinned** → `scrollTop = scrollHeight`, which the browser clamps to the real
  maximum, so the value is "the end" rather than a number that was right once;
- **not pinned, and `scrollTop` has collapsed to 0** → put it back. Nobody
  scrolled there: a full re-render empties the list for an instant and
  `scrollTop` is clamped against a `scrollHeight` that was briefly zero;
- **not pinned otherwise** → leave it exactly alone.

`FOLLOW_SLACK_PX` is 100 and not a number of this file's own, because that is
what Gradio's `ChatBot.svelte` uses in its own `beforeUpdate` check. Two
components disagreeing about whether you are at the bottom is worse than either
answer, and a scroller seen for the first time starts pinned, which is what
makes an opened thread show its newest message.

One honest note about how this was verified. Gradio 4.40 gets the algorithm
right for itself — its `beforeUpdate` captures pinned-ness before the DOM
changes, exactly as above — and in a browser harness that reproduces its update
cycle, it *masks* the old observer entirely: both the old and the new script
pass the end-to-end check. What does not pass is the observer driven directly,
which is what `tests/test_llm_studio_js.py::TestAnchoringTheTranscript` does by
capturing the callback and setting the scroller's numbers itself. Five of its
six cases fail against the old script. The behaviour now holds because this file
decides correctly on its own rather than because Gradio happens to decide first.

The per-message copy button went with it. It put an icon under every bubble in a
transcript whose whole job is to be read, to do something a selection and
Ctrl+C already do — and it was one more thing between two bubbles that are meant
to read as a conversation. There is no Copy in the action bar either: a server
cannot write to a clipboard, and a button that needs its own JavaScript to do
what selecting text already does is not worth the line.

## 9. The conversation that got slower with every message (19 August 2026)

A chat session with no image generation anywhere in it, in Exclusive mode, on a
24 GB card. Three replies, 35 s, 94 s and counting, and the console said why —
without anybody noticing what it was saying:

```
LLM a conversation reply — Starting llama-server…
starting llama-server — Q4_K_M …, 6 layers on the GPU, 8,192 token context
offload reduced to 6 of 30 layers on the GPU; the rest run from system RAM
…
LLM a conversation reply — Starting llama-server…
llama-server stopped — making way for a new placement
starting llama-server — Q4_K_M …, all layers on the GPU, 7,168 token context
llama-server ready — all layers on the GPU, 7,168 token context, 17.3 GB VRAM
…
LLM a conversation reply — Starting llama-server…
llama-server stopped — making way for a new placement, 17.3 GB of VRAM released
starting llama-server — Q4_K_M …, 2 layers on the GPU, 8,192 token context
```

Every message restarted the server. Every restart placed it worse than the last
one. The third reply was running two of thirty layers on a card that had been
holding all thirty a minute earlier.

### 9.1 A model negotiating against its own footprint

`negotiate` decides a placement from `mc_broker.free_vram_bytes()`, and
`Runtime.client` compares what it decided against the placement the running
server was started with. Different answer, different signature, restart. That
is the right shape when the question is asked once. It is a trap when it is
asked before every message, because **a running llama-server is the reason free
VRAM is low**. 17.3 GB of the card was this model; the negotiation was told
about the 5.5 GB beside it, concluded that the model would not fit, and placed
it in the gap it was about to leave — two layers, and the other twenty-eight in
system RAM. The next message asked again, from a card that now had 22 GB free
because the model was no longer on it, and swung back the other way.

Two costs, and the second is the larger one. Layers in system RAM are slow, and
that is visible in the log. What is not visible is that a restart throws away
llama.cpp's prompt cache: the server keeps the processed prefix of the previous
turn, so an ordinary reply only reads the new message. A replaced server reads
the *whole conversation* again before it writes a word — which is what
`generating, 1 characters in 67s` is a picture of.

So the negotiation is now told what it already owns. `already_ours` is added to
free VRAM in every fit calculation, and it is only ever correct because of what
the caller does next: every path that acts on the answer stops the running
server before it starts another one, so those bytes really are free by the time
anything is placed in them. With that one term, the same reading of the same
card gives the same answer twice running, which is all the stability the
comparison downstream ever needed.

Setup's estimator takes the same term, for the same reason and with the same
consequence if it does not: a table drawn while the model is loaded read the
card it is loaded on as a card with no room, and reported that the model
currently answering at 7,168 tokens could not be given a context at all.

### 9.2 Settings are honoured at once; arithmetic is not

The comparison itself changed shape too, because "the answer came out
different" and "the user asked for something different" had been the same test.
They are now two:

- **`_identity`** — the runtime, the model, the projector, the device, the
  offload and context the user chose, the KV types. Change any of these and the
  server is replaced immediately, as it must be.
- **`_worth_restarting`** — everything the card decided. More layers than the
  server is running, or a quarter more context, is worth a reload. Anything
  *less* is not worth anything: a running server holds its VRAM whether or not
  it is using all of it, so re-placing it smaller frees nothing anybody asked
  for. The image side has its own way of asking, and it is `release`, which
  stops the process outright.

A warm turn therefore costs a tuple comparison and one read of the model's
header, and asks the image side for nothing at all. That last part was a real
change in Exclusive mode, which used to sweep the image family before every
message: the sweep was narrowed to the moment the LLM is *placed*, which is
when ownership of the card would actually have changed hands. Re-sweeping
before a message about to be answered out of VRAM the LLM is already holding
evicts a checkpoint to buy nothing.

§25 finished the job: the LLM does not sweep the image family when it is placed
either, or ask for its VRAM in any other way. What is described below as "the
image side has its own way of asking" is now the only direction that asks.

The recovery path is the same rule read the other way. A placement made while
the card was full is not permanent: `_outgrown` re-checks it before each
request with `reclaim=False` — a preview may never evict anything to answer a
question — and one restart buys back every layer once there is room for them.

### 9.3 Three things the console was saying wrongly

Fixed alongside, because all three cost time in reading the log above:

- **"LLM run abandoned"** after every completed reply. Gradio closes a
  handler's generator once it has consumed the last event, so `GeneratorExit`
  arrives a moment after the run says it is complete. Only a run that had not
  finished is abandoned now.
- **"Starting llama-server…"** before every message. True when every message
  restarted it. A warm turn says `Preparing…`.
- **"on NVIDIA GeForce RTX 3090 (24575 MiB, 23304 MiB free)"** beside a live
  placement decision. That parenthetical is part of the device name recorded
  during setup and is a snapshot of a moment months ago; sitting in the same
  sentence as the placement it appears to explain, it is the number a person
  debugging that placement will believe. The name is kept, the parenthetical is
  dropped, and the line says what was actually free when the decision was made.

### 9.4 The activity bar

The other half of the same report: with a minute between a message and its
reply, nothing on the page said the request was alive.

It is two pixels along the bottom edge of the status line that is already
there, so a reply starting moves nothing — not the transcript, not the
composer. It is indeterminate, because nothing on the server knows how many
tokens a reply will run to and a bar filling towards an invented number is a
worse answer than one that only claims the request is alive. `ui.working` is
`ui.notice` plus one class, so a theme that styles status lines styles this
one, and the bar is the only difference between them.

Which lines get it is a decision about truth rather than decoration. A busy
line is one a run is still working behind: "Starting…", "Waiting for image
generation…", "Replying…", and "Stopping…" — a stop asks the run to finish and
what is already streaming keeps arriving until it does. "Reply complete.",
"Cancelled." and every error are `ui.notice`, because a bar still sweeping
under a finished run says the opposite of the sentence printed beside it. The
top bar's state chip does the same thing where there is room for a dot and not
for a bar: `Loading…` pulses. Since §55 a `warn` or `error` notice is a line in
`model_chain.log` as well.

Two details are worth their lines. The bar is a `<span>` this extension emits
rather than a `::after` on the status line, for the reason the rest of the
stylesheet gives about the host's progress bar and `tests/test_progress.py`
then holds the whole file to — a pseudo-element may already be somewhere a
theme is drawing. And under `prefers-reduced-motion` it is reduced rather than
removed, for the reason the ooze theme is: it is the only thing on the page
saying the request is still alive, and a ninety-second request is exactly when
somebody needs to be told. The sweep becomes a still bar along the whole edge.

The elapsed count beside it is in `llm_studio.js`, and that is not an arbitrary
split. The server could have written the number; it could not have kept
writing it, because a status is repainted when the run yields and the whole
complaint was runs that yield nothing for a minute while a server loads and
reprocesses a prompt. A clock that stops during the wait it exists to measure
is worse than no clock. The bar is CSS and runs without the file; the number is
the one thing here that needs a second to be able to pass without a round trip.
Where the clock is *kept* is the part with a bug in it, and the part the tests
drive: a run's status line is replaced wholesale every time the run says
something new — "Starting…" and "Replying…" are separate elements, not one
element with two texts — so a start time stored on the line resets at each of
them and a ninety-second reply reads as five. It is kept on the component,
which survives the run, and cleared when the line stops being busy.

## 10. Four reports from the same afternoon (19 August 2026)

### 10.1 A CUDA library that was not the problem

> `[WinError 5] Access is denied: 'C:\Roots\Neo3\model_chain_llm\runtime\cublas64_12.dll'`

— on pressing **Use this runtime** after changing the device. The filename is
the reason this took a while to read: it names a CUDA library, so it reads as a
driver or a permissions problem, and it is neither. Windows will not rename or
delete a file that a process holds open, llama-server holds every DLL beside it
open for as long as it runs, and adopting a build replaces that whole folder —
`_copy_tree` renames the old `runtime/` out of the way, `extract_zips_atomic`
deletes it outright.

`_apply_runtime` already stopped the server. It stopped it *after* the copy, on
the reasoning that the running server holds the build it was started with — true,
and the exact reason the stop has to come first. Both handlers now stop before
they touch the folder, and both paths turn a `PermissionError` on the
replacement into a sentence naming the folder and saying to press Unload,
rather than a Windows error code pointing at cuBLAS.

### 10.2 The character controls that emptied into a blank gap

Open the drawer, open **Threads**, and the **Character** section below it loses
its contents — leaving the heading, a gap, and no scrollbar.

The drawer is a `gr.Column`, which Gradio renders as a flex column, inside a
workspace whose height is fixed by `--mc-llm-available`. Its sections are
therefore flex items with the default `flex-shrink: 1`, and the Threads
accordion is as tall as the thread history is long. When the total stopped
fitting, the sections underneath were *shrunk* rather than the drawer being
scrolled — and `overflow-y: auto` never fired, because from the drawer's point
of view everything fitted exactly.

```css
#mc-llm-studio .mc-llm-drawer > * { flex: 0 0 auto; }
```

The stage next door has carried the same rule since it was written — the
action bar, the attachment row and the composer are all `flex: 0 0 auto` there,
so that the transcript is the one thing that gives ground. The drawer was the
half of that idea that never got written down.

### 10.3 The Stop button that walked off the bottom of the screen

A Gradio `Textbox` grows from `lines` towards `max_lines` as text arrives.
MiniMax's output box was `lines=18, max_lines=44`, so it grew by twenty-six
lines *while a generation streamed into it* — carrying the composer, the
Enhance button and Stop down the page ahead of it, at the one moment somebody
wants to press Stop. Prompt Studio's two outputs were 16 and 40.

`max_lines == lines` on every box a generation writes into. A box that cannot
change size cannot move a button, and text longer than the box is read by
scrolling inside it, which `overflow-y: auto` in the stylesheet guarantees
whatever the component decides for itself.

### 10.4 "It says GPU only, but it is slow"

The restarts were gone — the log showed one start and then `Preparing…` on every
message after it, which is what section 9 was for. What remained was a fully
resident model generating at roughly a fifth of the rate a fully resident model
on that card generates at, with a prefill to match: fifty-one seconds to the
first character of a seven-thousand-token context that a 3090 should chew
through in a few.

Nothing this extension had written down could tell anybody why, and that is the
finding. `all layers on the GPU` is a *decision*. `18.1 GB VRAM` is a
measurement of free memory before and after, which cannot tell VRAM that is on
the card from VRAM the driver has quietly backed with system memory. Between
those two numbers there was no evidence at all about what llama.cpp actually
did — and llama.cpp writes it down, in its own log, in the folder nobody opens:

```
load_tensors: offloaded 31/31 layers to GPU
load_tensors:        CUDA0 model buffer size = 17000.00 MiB
load_tensors:   CPU_Mapped model buffer size =   300.00 MiB
```

So it is read back, from the byte the log ended at before this start, and
reported on the line after the placement. When a tenth or more of the weights
are in system RAM, that is a warning rather than a note, and it says where to
look — another process holding VRAM, or a driver spilling an allocation it
could not fit, which on Windows is a policy with a name and a setting.

The threshold is not zero on purpose: a full offload still leaves a
token-embedding buffer on the host for many models, and a warning that fires on
every load is a warning nobody reads.

One unknown was removed while the instrument was being fitted.
`--n-gpu-layers` was being passed the word `all`, which is this project's word:
llama.cpp's own argument is an integer, and every invocation of it in the wild
passes one. It is now the model's own block count plus one for the output
layer, or 999 when the header could not be read — deliberately far too big,
because llama.cpp clamps a count above the model's own while a guess that came
out too small would silently leave layers on the processor. A build that does
not understand `all` refuses to start rather than offloading less, so this was
never the cause of a slow reply; it is one fewer thing a slow reply could be.

## 11. The drawer that was drawn outside the box (19 August 2026)

Section 10.2 fixed one half of this and named the other half without seeing it.
The sections in the drawer were being shrunk to fit, so `flex: 0 0 auto` on the
drawer's children stopped that — and the next report was worse: expanding
**Character** made the whole drawer blank, with a screenful of nothing above a
stage sitting on the bottom edge of the workspace.

Which is the same bug seen from the other end. The workspace is a Row with a
fixed height and `overflow: hidden`. What decides how tall its two columns are
is `align-items`, and that is a property the host's own Row — or a theme over
it — is entitled to set. Aligned to an edge rather than stretched, both columns
are sized by their own contents: the stage becomes as tall as a status line, a
transcript and a composer, which is why it sinks to the bottom with a gap above
it; and the drawer becomes as tall as its contents, which once the Threads list
is open is taller than the row, so its top half is pushed out through the clip.
Nothing was hidden. It was drawn outside a box that does not scroll, and
stopping the sections from shrinking is exactly what let them grow far enough
to be pushed out.

Three declarations, and each one is a different half-truth removed:

- `align-items: stretch` on the workspace — both columns are the row's height,
  whatever anything upstream would rather they were;
- `height: 100%` on each column — the same statement made where a percentage
  can resolve against the row's own fixed height, so it does not depend on the
  first being honoured;
- `min-height: 0` on the drawer — a flex item's automatic minimum size is its
  content size, so without it the declared height is overridden from
  underneath and the `overflow-y: auto` that has been on the drawer all along
  never has anything to scroll.

The stage has carried `min-height: 0` since it was written. The drawer had
`min-width: 0` and never its opposite number, which is the kind of asymmetry
that survives every reading of the file and none of the resizes.

## 12. Two questions the console could not answer

### 12.1 Where the log is

`<LLM data directory>/logs/llama-server.log` — beside the runtime and the
models, not in the extension folder, because the extension folder is a git
checkout that an update overwrites. That was already true and written down in
exactly one place nobody had reason to open.

So it is printed, in full, on every start, and it is in Setup's residency panel
whether or not anything has gone wrong. One line per start, and starts are rare
now.

### 12.2 What llama.cpp reported

Section 10.4 added a line reporting llama.cpp's own load report. It never
appeared, and the reason is the same reason the report is worth having: what a
program says about itself and what a reader can see are two different things.
`/health` answers the moment the model is loaded, and what llama-server wrote
while loading is on the other side of its own output buffer — which, when the
output is a file rather than a console, is a block buffer on Windows rather
than a line one. Reading once, immediately, found an empty file on the platform
that most needed the answer.

It is now read for up to five seconds, stopping the moment there is something
to read, and a start that still has nothing says so with the path rather than
printing nothing at all: with silence after the placement line there is no way
to tell a report that said everything was fine from a report that was never
read.

### 12.3 "Nothing evictable was found"

True, and on its own misleading. It reads as though the card were full of
things this extension chose not to move; what it usually means is that the card
is full of something it cannot see at all. A user's log had the LLM short by
18.2 GB with 4.7 GB free, the image side reporting nothing resident and freeing
nothing when asked — because there was nothing of the image side to free. Some
other process had nineteen gigabytes of that card: another program, or a
llama-server left running by a WebUI that was killed rather than closed, which
holds its allocation for as long as it lives and is invisible to every check
here.

`unaccounted_bytes()` subtracts what each family admits to holding, and a
gigabyte for the driver and the desktop, from what the card says is in use.
When the remainder is real it is named — in the shortfall note, and in Setup's
residency panel, which is the panel somebody opens when a placement makes no
sense and is the one explanation no row in its table can ever show.

It also subtracts a second gigabyte when a llama-server of *ours* is up holding
nothing on the card. A server placed in system RAM reports nothing resident and
declares nothing, which is right — its weights are not there and the image side
must not come looking for them — but its process is on the card all the same,
and a CUDA context is hundreds of megabytes before a single weight is loaded.
That is what the driver's own gigabyte allows for, so a second CUDA process
gets a second allowance. Without it a user running the LLM entirely in system
RAM was told, on every roll, that 0.9 GB was held by "a llama-server left
running by a previous session" — which was their own, running on purpose, and
not something any amount of hunting through `nvidia-smi` would have fixed.
`stray_explanation()` therefore branches on whether we have a server up, and is
shared by the console note and the panel so the two cannot drift into two
accounts of one card.

### 12.4 A reason is a noun phrase

Every message built from a `reason` reads it as the subject of a sentence:
"X is short 2 GB", "freed 2 GB for X", "released 2 GB of image VRAM for X".
Half the callers passed a clause instead, and the same user's console read
`a Krea image generation follows is short 18.5 GB`. The reasons are noun
phrases now — "the image generation that follows a Krea roll", "the LLM
workload taking VRAM ownership" — and so is the fallback for a request that
did not say, which used to be the bare family key and produced "llm is short
2 GB".

## 13. The drawer, and a llama-server that would not start (19 August 2026)

### 13.1 It expanded to the right

"When it expands, it expands to the right off page, instead of expanding
vertically."

That sentence names the mechanism, and it is the third and last thing wrong
with the same eight lines of CSS. The drawer's rules arrange three sections in
a column, scroll them, and stop them being squashed — and never once say that
the sections are in a column. `display` and `flex-direction` on a host
container were left to Gradio, and laid out as a *row* instead, with the
children told not to shrink by §10.2, the three sections stand side by side at
their natural widths and walk straight off the right-hand edge of the page.

The stage next door has declared both since the day it was written. Every fix
to this drawer has been a property the stage already had:

| | stage | drawer |
| --- | --- | --- |
| `display: flex; flex-direction: column` | from the start | §13.1 |
| `min-height: 0` | from the start | §11 |
| `flex: 0 0 auto` on children | from the start | §10.2 |
| `height: 100%` / `align-items: stretch` | §11 | §11 |

A column that was written as "the drawer is the narrow one" and a column that
was written as "this is a flex layout and here is what each rule is for".

### 13.2 And it stays where it can be read

The drawer is a fixed-height scrolling column, so a section opened near the
bottom of it opens below the fold — the click landed on the heading, and the
heading was already visible, which is why no browser fixes this for you.

`llm_studio.js` brings it back: after the section has had a moment to open, the
drawer is scrolled by the smallest amount that shows it. Deliberately not
`scrollIntoView`, which scrolls every scrollable ancestor including the page,
and the page is the one thing this tab does not move. The rule is arithmetic —
already visible, taller than the drawer, or below the fold — so it is run in
the test harness rather than described.

Only a press on a section's heading does this, since 2026-11-09 (§49): the
first build did it after *every* press in the drawer, and a press on anything
inside an open section moved it.

### 13.3 The load report that was never in that format

§12.2 said the load report was missing because it had not been flushed yet.
That was a good guess and it was wrong, which the user's own
`llama-server.log` settled in one line:

```
common_init_result: fitting params to device memory ...
```

This is a 2025 build with its own memory fitter. It logs none of the three
lines the parser was written against — no `load_tensors:`, no per-buffer
accounting, no `offloaded N/M layers to GPU`. What it does log is the context
it settled on, what it saw free on each device, why a load failed, and, after
every request, how fast that request actually ran. All four are now read, and
the fixture in `tests/data/` is that build's own output, kept because a format
nobody can reproduce from memory is a format that quietly stops being parsed.

Two of them earn their place immediately. The context llama.cpp *settled on* is
not always the one it was asked for — 7,168 asked, 6,912 run — and a number
this extension reasons about while the server runs a different one is worth a
line. And the timings are the measurement every other number here is a proxy
for: on that one card, that one model and that one week, the same placement
reported by this extension as "all layers on the GPU" produced **106 tokens per
second** on the first start and **2.68** on a later one. Characters per second,
which is all this side can count, cannot tell those apart from a chattier
model. `llama.cpp measured 6.7 tokens/s` on the end of the run line can.

### 13.4 A card with room that refuses to give it out

The run where nothing worked at all:

```
device_info:
  - CUDA0 : NVIDIA GeForce RTX 3090 (24575 MiB, 23304 MiB free)
ggml_backend_cuda_buffer_type_alloc_buffer: allocating 18231.52 MiB on device 0:
    cudaMalloc failed: out of memory
llama_model_load: error loading model: unable to allocate CUDA0 buffer
srv llama_server: exiting due to model loading error
```

22.8 GB free, and a single 17.8 GB allocation refused. That is not a
contradiction, it is the difference between how much memory a driver has left
and how much of it it will hand out in one piece — and Windows is stricter
about it than any arithmetic in this module can model. Every check here passed;
the placement was sound; the server died anyway, and what reached the user was
"llama-server exited before becoming ready", which is true of every failed
start and useful for none of them.

Two changes, and the order matters:

- **Say what happened.** The reason is in the log, one line before the server
  goes. It is read and raised: *"llama-server could not fit on the card: it
  asked the driver for 17.8 GB in one piece and was refused (out of memory),
  with 22.8 GB reported free."* A sentence somebody can act on, in place of a
  sentence about a process exiting.
- **Then try again with less.** Nothing here could have predicted the refusal,
  so it is learned instead: up to two more attempts, each holding back three
  more gigabytes than the last, each one logged. Three gigabytes rather than
  one because a step that only trimmed the context would ask the driver for the
  same allocation it had just refused — the weights are what did not fit, and
  only fewer layers make that number smaller.

Only an out-of-memory failure is retried. A corrupt file, a missing projector
or a port already in use fails once, immediately, with its own sentence.

## 14. Free memory that was not free (19 August 2026)

The retry ladder from §13.4 worked exactly as designed and did not help:

```
allocating 18231.52 MiB on device 0: cudaMalloc failed: out of memory
allocating 15244.86 MiB on device 0: cudaMalloc failed: out of memory
allocating 10588.65 MiB on device 0: cudaMalloc failed: out of memory
```

Three placements, each smaller than the last, every one refused — on a card
whose own start-up line said `24575 MiB, 23304 MiB free`, sixteen times in one
session. A driver that will not hand out ten gigabytes of the twenty-two it
says it has is not being cautious about fragmentation. It does not have them.

### 14.1 Two questions, one number

`mc_memory.free_vram_bytes` is the host's own figure, and the host computes it
the way every ComfyUI derivative does:

```python
mem_free_cuda, _  = torch.cuda.mem_get_info(dev)
mem_free_torch    = mem_reserved - mem_active      # the allocator's cache
mem_free_total    = mem_free_cuda + mem_free_torch
```

That second term is right, and it is right *for the host*. PyTorch keeps the
blocks it has finished with, because keeping them is what makes the next
allocation fast, and it will reuse them before it asks the driver for anything.
Counting them as free is how a checkpoint knows it can load.

For another process they do not exist. llama-server cannot be handed a block
PyTorch is sitting on, and llama-server is the whole point of this half of the
extension: section 6's separate process, chosen deliberately, and paid for in
exactly this coin. Every placement decision in `mc_llm_runtime` was being made
against a number that included between twelve and nineteen gigabytes of memory
the model it was placing could never have — so the arithmetic said "all thirty
layers fit", the driver said "out of memory", and the extension's own reading
of the card agreed with the arithmetic right up until the process died.

It also explains the forty-fold speed spread in §13.3 without any new theory. A
build with its own memory fitter reads the *driver's* free memory, not the
host's, and quietly leaves expert tensors in system RAM to fit what it really
sees. Two starts, the same placement on paper, 106 tokens per second and 2.68.

### 14.2 The fix, and the part of it that is not arithmetic

`device_free_vram_bytes()` asks the driver — `torch.cuda.mem_get_info`, without
the allocator's cache added back — and every figure the LLM side places against
is now that one. Two functions because there are two questions: what can *this*
process spend, and what can *another* process be given. Answering the second
with the first is the whole of this bug, and the broker now picks by family:
an image pass gets the host's figure, an LLM request gets the driver's.

Reporting it honestly would have been enough to stop the crashes and not enough
to make anything work — a truthful four gigabytes places two layers of thirty
on the card and runs the rest from system RAM. So the cache is handed back
before a server is placed. `release_cached_vram()` is `soft_empty_cache`, which
unloads nothing and moves no model: what it gives up is the *empty* space
between the things that are loaded, which is worth doing exactly once, at the
one moment another process is about to be asked to fit in it.

Only on a path that is really going to start a server. A warm turn touches
nothing, and neither does the preview `_outgrown` runs before every request —
emptying an allocator to answer a question nobody asked would be a fine way to
turn this fix into the next regression.

## 15. The drawer, again, and for the last time

Three reports, one shape: sections side by side, sections cut off, a toggle
that would not close. Every fix so far has been a CSS property the stage next
door already had, and each one moved the problem rather than removing it,
because the thing being fixed was a layout the host was free to disagree with.

So the accordions are gone. The drawer is a chooser and three sections, exactly
one of which is in the layout:

```
[ Threads | Character | You ]     <- a radio, stuck to the top of the drawer
[ the chosen section              ]
```

What was asked for was "always vertically stacked, one open at a time, and the
open one takes the emphasis until I close the drawer". An accordion cannot
promise any of the three — it is laid out by the host, it opens independently
of its neighbours, and it is as tall as whatever is inside it. Three columns
and a radio promise all three by construction, in a drawer of fixed height
where two open at once would leave neither readable.

The toggle button now carries its own next action as its label: **☰ Threads &
character** when the drawer is shut, **✕ Close panel** when it is open. That is
not decoration either. The open/closed flag lives in a `gr.State` and the
visibility lives in the component, and nothing in Gradio keeps two such things
in step: a reload can leave the state saying "closed" underneath a drawer that
is on screen, and then the press that should close it opens it again — which is
exactly what "it opens but does not toggle close" looks like from outside. A
button that says which way it is about to go is one whose next press is
predictable, and one that says the wrong thing is a bug somebody can see and
report rather than a control that feels dead.

## 16. The context window was already rolling

Worth writing down because it is the kind of thing that gets asked twice.
`prompt.build` sizes a budget from the context, subtracts the system prompt and
the reply allowance, and keeps the newest messages that fit — oldest first out,
last message always in. A conversation longer than the window has never been
sent whole.

What it was sized against had drifted, though. The budget came from the
placement this extension *asked* for, and a build with its own fitter answers
with 6,912 tokens against a conversation trimmed to fit 7,168. It now prefers
the context llama.cpp reported, then the one that was asked for, then the
setting — most-informed first, which is the only order that is ever right.

## 17. Stop left the panel unable to do anything else

`stop.click(..., cancels=[running])` closes the running generator where it
stands, which is what makes a stop immediate. It is also why the generator
never reaches the yield that would have re-enabled the submit button and greyed
out Stop: there is no code left to run. So the run stopped, the partial output
stayed — both correct — and the panel sat there permanently busy with no way to
ask for anything else.

Whatever restores those controls has to be the stop handler, because it is the
only thing that still runs. All three panels now return the two button updates
along with the status line, and the click is wired to all three outputs, which
is the half that is easy to leave out and the half a test can catch.

## 18. Memory this extension does not own

The report that prompted this section is worth quoting, because it is the right
complaint: *"I should not have had to clear the system RAM from another app to
make things work."*

Some of that is fixable here and some of it is not, and the honest thing is to
be exact about which is which.

### 18.1 What was fixable, and is fixed

**The vision projector was being loaded for text-only turns.** llama.cpp
announces its own worst case for it — 1,285 MiB for this model's f16 projector
— and that memory comes out of the same budget as the weights. A gigabyte and a
third on a card that is already within two of its limit is not a rounding
error: unaccounted for, it is a gigabyte and a third llama.cpp has to find
somewhere, and where it finds it is by leaving part of the model in system RAM.

It is now loaded for a request that carries an image and for no other, and its
size is counted against the card when it is. The cost is one restart the first
time a picture is attached, which is the trade the right way round.

### 18.2 What is not fixable here, and is now said out loud

**Another application's memory.** There is no call this extension can make that
takes system RAM back from a program that is using it, and there is none that
takes VRAM back from a process it did not start. Section 12.3 already reports
VRAM on the card that neither family admits to holding; this adds the other
half. Before every start, free system RAM is compared against the size of the
model file — llama.cpp reads a GGUF through `mmap`, so the file goes through
the page cache whether the weights end up on the card or not — and a shortfall
is a warning naming both numbers. It is a warning and not a refusal: it is the
machine's memory, the user may know exactly what else is using it, and
llama.cpp will make an honest attempt either way. What is not acceptable is for
it to be slow for a reason nothing on screen mentions.

**llama.cpp's own fitter.** A 2025 build fits the model to what *it* sees free
and does not say what it decided. Told to put thirty layers on the card, it
will still move expert tensors into system RAM to make room for its context and
compute buffers, and the only external sign is the reply rate.

So the last thing this extension can do without reading anybody's log is
arithmetic on its own measurement: the placement says all thirty layers, the
weights are seventeen gigabytes, and the card's free memory fell by four. That
is now a warning naming both figures, and it works on every build of llama.cpp
because it reads nothing llama.cpp wrote.

### 18.3 What is on screen now

Setup's residency panel carries the four numbers that separate the cases, and
the console carries all of them at every start:

| what it says | what it means |
| --- | --- |
| VRAM in use by something this WebUI is not managing | another process has it; nothing here can reclaim it |
| only N GB of system RAM is free and the model is M GB | close something, or expect a slow load |
| the card took N GB where this placement needs M GB | the weights are not all on the card, whatever the placement says |
| Last reply: llama.cpp measured N tokens/s | the only number that is not a plan |

## 19. Conversation rebuilt as a messaging application (19 August 2026)

Every fix in sections 10, 11, 13 and 15 was a fix to the same thing: a drawer
beside a transcript, in a row, laid out by a host that is entitled to disagree
about how a row works. The sections stopped being squashed, then stopped being
drawn outside the box, then stopped expanding to the right, then stopped being
accordions — and the last report was the one none of that could reach, because
it was not a bug in the drawer. It was the drawer.

A drawer is a column. A column is in the layout. Below 900px Gradio wraps it to
a full-width block *above* the stage, which is a screenful of configuration on
top of the conversation and a composer somewhere under the fold — and the
mobile rules that made that survivable set the workspace to `height: auto`,
which gave up the one property the whole panel depends on. The old top bar was
the same mistake one level up: a mode selector, a model chooser, a rescan, Load,
Unload and a status line, above every workspace, at all times, wrapping to four
rows on a phone.

So Conversation is now what it always was: a messaging application. One
permanent screen, and everything else an overlay.

### 19.1 The screen

```
┌──────────────────────────────────────────────┐
│ ☰   Ada                              ● Loaded│  header, flex: 0 0 auto
│     harbour at night                         │
├──────────────────────────────────────────────┤
│                                              │
│  the transcript                              │  flex: 1 1 0, scrolls
│                                              │
├──────────────────────────────────────────────┤
│ Ready.                                       │  one line, never taller
│ 📎 [ Message…                    ] [  Send  ]│  flex: 0 0 auto
└──────────────────────────────────────────────┘
```

Three controls in the header: the menu, who you are talking to and about what,
and whether the model is up. Three in the composer: attach, the message, and
one primary action — **Send**, which becomes **Stop** in the same place while a
reply is streaming. Two components rather than one, because a single Gradio
button cannot carry two click handlers without both of them firing, and only
ever one of them is on screen or interactive.

The composer starts at one line and grows to six. The status line above it has
a minimum height, so a reply starting does not move the transcript by a pixel;
a long error scrolls inside it rather than growing.

### 19.2 Everything else is a sheet

`position: absolute` inside the workspace, which is `position: relative`. That
is the whole responsive contract, and it is one declaration rather than a media
query: a surface that opens takes no room in the layout, at any width, so
nothing it opens over can be pushed anywhere. The transcript stays mounted
behind it and comes back unchanged — same scroll position, same unsent message
— when it closes.

| surface | what is on it |
| --- | --- |
| Menu | Threads, Character, You; then Model / Runtime, Setup, Switch mode |
| Threads | search, the list, New, Rename, and Delete behind its own heading |
| Character | Talking to, Edit/New, the editor, card import, advanced sampling, Delete |
| You | your name, about you, Save |
| Message actions | the version pager and every per-message operation — **superseded, §39**: a row of buttons inside the bubble |
| Model and runtime | the chooser, Rescan, Load, Unload, the state, Open Setup |
| Workspace | the four modes |

Only one is ever open. That is not a rule somebody has to remember: it is
`_screens()` in `mc_llm_chat_panel.py` and `_sheet()` in `mc_llm_studio.py`,
each of which answers for *all* of its surfaces at once, and every handler that
opens one returns that whole answer rather than toggling a component of its own.

On a display wider than 900px the menu and the screens become a 23em left
sheet and the shell's sheets a corner panel, because a full-screen overlay for
a model chooser on a 27-inch monitor is a gesture rather than a layout. The
information architecture does not change with the width; only the geometry
does.

### 19.3 Editing borrows the composer

An edit used to open a six-line editor between the transcript and the composer,
which moved both of them. Now the action sheet closes, the composer is replaced
in place by an **Editing message** row with Save and Cancel, and the transcript
stays exactly where it was. Cancel restores the composer with whatever unsent
text was in it, because that text was never touched — it is a different
component.

The state of the edit row and of the composer are the last two entries in
`SELECTION_ORDER`, so *every* refresh of the transcript returns the panel to the
home state. There is no second handler that has to remember to.

### 19.4 The shell is a menu, a title and a state

The mode selector is still one `gr.Radio` over one list of modes — which mode is
open is a thing a radio says by construction — but it is in a sheet now, reached
from **☰** in the shell bar or from **Switch mode** in Conversation's own menu.
The model chooser, Rescan, Load and Unload are in the other sheet, reached from
the state chip in either header, from **Model / Runtime** in either menu, and
leading on to Setup for the residency, the estimator and the paths.

Prompt Studio, MiniMax H3 and Setup are untouched inside their own workspaces.
What changed for them is how you arrive: a menu instead of a row of pills, and a
state chip instead of a filename, a rescan and two buttons above everything they
draw.

While Conversation is open the shell bar is not drawn at all, because
Conversation's header carries the same three affordances beside the character
and the thread rather than above them. The two state chips are updated together,
from the runtime itself, after anything that can have changed it.

### 19.5 What is kept

Nothing in `prompt_master.chat` changed, and no handler's behaviour did:
`CharacterStore`, `ChatStore`, `_thread_choices`, `_load`, `_view`, the position
map, message versioning, branch, delete-from, continue, resend, the streaming
generator, cancellation, the character editor and card import, the persona, the
sampling fallbacks, the vision-projector refusal and the measured context size
are the same code. What was replaced was the presentation layer and the CSS
under it — wholesale, rather than by another override on top of the last one.

One behaviour is new rather than moved: pressing Enter in a one-line composer
now sends, because the message box is bound to `_send` through its `submit`
event as well as through the button. Ctrl/Cmd+Enter still submits and Escape
still stops, from `javascript/llm_studio.js`, which is also where the workspace
is still measured against the window into `--mc-llm-available`.

### 19.6 The sheet that would not close (19 August 2026)

The first build of the rebuild shipped with every sheet permanently on screen.
What that looked like: the model sheet floating over Setup with its ✕ doing
nothing, **☰** apparently dead, and no way back to Conversation — because the
mode sheet was there too, underneath the model sheet, and the model sheet was
covering the radio that would have got you out.

The cause is one declaration:

```css
#mc-llm-studio .mc-llm-sheet { display: flex; }   /* wrong */
```

Gradio hides a `Column` by putting a class on it whose rule is `display: none`
at *class* specificity. Any rule of ours that names `#mc-llm-studio` and sets
`display` outranks it, so `visible=False` had no effect on anything carrying
`.mc-llm-sheet`. The handlers were firing and their updates were being applied
the whole time — pressing **Open Setup** switched the workspace, which proves
it — and the element simply would not go away.

The mode views next door are the same component hidden the same way, have never
had a `display` rule, and have never failed to hide. That is the experiment run
both ways round in one screenshot.

The fix is to state no `display` at all: a Gradio Column is already a flex
column, so nothing was gained by restating it. `flex-direction` stays, because
it is inert unless something else makes the element flex.

This is also the real explanation for the report §15 answered with a button
label — "it opens but does not toggle close" was never a `gr.State` that had
drifted out of step. It was `#mc-llm-studio .mc-llm-drawer { display: flex; }`,
added one section earlier to stop the drawer expanding sideways, quietly
outranking the host's own way of hiding it.

Two things now hold the line:

- `tests/test_llm_panels.py` reads every container the panels build with a
  `visible=` argument, collects the `elem_classes` those containers carry, and
  fails if any rule under `#mc-llm-studio` sets `display` on one of them. The
  list is derived from the source, so a surface added tomorrow is covered the
  moment it exists.
- The menu buttons are toggles rather than openers, against a `gr.State` that
  names the open surface. A menu that can only open is one you cannot dismiss
  from the control you opened it with — and on a desktop, where the sheet is a
  corner panel that does not even cover the button, pressing it again looked
  like a dead control.

## 20. Krea 2 (20 August 2026)

A fifth workspace, and the first one added since the shell became a menu. It
writes Krea 2 image prompts with the local model: text alone, or text plus up
to four reference images.

Structurally it is MiniMax and not Conversation — one task in, one finished
prompt out, its own history, its own screen. It is explicitly *not* a
Conversation persona, not a variant of MiniMax and not an extension of LTX
Prompt Studio, because a prompt compiler and a chat are different products and
the tab has spent five sections learning not to merge them.

It generates no images. There is no sampler here, no CFG, no steps, no edit
LoRA strength, no grounding resolution, no style-reference strength, no
moodboard, no mask and no negative prompt. Those belong to an
image-generation integration; this is the thing that writes what such an
integration would be handed.

### 20.1 Whose words these are

The base system prompt is Krea's own `expansion.txt`, vendored byte-for-byte
from `krea-ai/krea-2` into `prompt_master/krea/` with its origin, its retrieval
date and its sha256 in `UPSTREAM_SOURCE.txt`. It is the file Krea's prompting
guide points at: *"If you wish to use LLM assistance for generating longer
prompts, check out expansion.txt and use it as a system prompt for LLM of your
choice."*

Nothing edits it. Everything this extension has to say about reference images
is a separate `REFERENCE_ADDENDUM` in `enhancer.py`, appended under a heading
that names it, so anybody reading an assembled system message can see where
Krea stops and we start. A text-only run gets upstream's file and nothing else,
which is also why it needs no vision projector and works on any model that can
hold a conversation.

The tests hold that line rather than trusting it: `test_llm_krea.py` asserts
the addendum is *not* in the upstream text, and that a text-only system message
is byte-identical to the vendored file.

One consequence worth stating, because it looks like a bug. Upstream's
instruction opens with *"Think step by step about the request before writing
the answer"* and then asks for the paragraph after the thinking. A model that
emits a visible `<think>` block is therefore obeying a file this package may
not edit, and the cleaner takes it off afterwards. The cleaner removes a
thinking block and a single enclosing code fence, and it is deliberately
incapable of anything else: a cleaner that improved prompts would be a second
prompt writer nobody can see, running after the one whose instructions are on
disk.

### 20.2 Image 1 has to stay Image 1

This is the whole feature, and everything else is arranged around it.

The request people actually make is *"replace the face of the woman in image 1
with the woman from image 2, keeping image 1's body, outfit, pose, framing,
lighting and background"*. That sentence means nothing at all if image 1 and
image 2 can trade places somewhere between the upload control and the finished
prompt — and it fails silently when they do, because what comes back is a
fluent paragraph describing the wrong edit.

So identity comes from the **slot**, and from nothing else. Not the filename,
not the upload time, not the temporary path, not the backend's tensor order,
not the caption text, and never from classifying what a picture appears to
contain. That rules out a multi-file upload control — a Gradio file list
reorders itself when an entry is deleted and replaced — so the references are
four explicit numbered slots.

A gap in the slots is **refused**, not closed up. Filling slot 1 and slot 3 and
pressing Generate gets a sentence saying Image 2 is empty; it does not quietly
promote the third picture, because the user has written "image 3" in their
instruction and would get a prompt about a picture the writer is calling
Image 2. The same rule governs a reference that cannot be described: the run
stops, naming the image that failed, rather than writing from the survivors.

The numbering is announced on the page, beside the slots, because the feature
rests on the user and the model agreeing which picture is which and an
agreement one side was never told about is not one. It is also announced as
*ours*: "Image 1" is an LLM Studio convention for talking to the prompt writer,
not Krea syntax, and the panel says so.

### 20.3 Caption first, in order, one at a time

The same shape MiniMax uses. Each reference is described on its own by the
vision model; the pass that writes the prompt is a text-only request over those
descriptions, laid out under their own numbers:

```
user_prompt:
Replace the face of the woman in image 1 with the woman from image 2.

reference_images:
Image 1: <description>
Image 2: <description>
```

The writer is never handed a row of unlabelled paragraphs and asked to work out
which is which — that is the failure this section exists to prevent, arriving
through the back door.

The captioning loop is sequential, and not for want of a thread pool: one
server answers one request at a time here anyway. It is sequential because a
sequential loop emits its captions in slot order *by construction*, which is
what lets the panel pair the first `CAPTION` event with Image 1 without either
side carrying an index around. §10 of the design intent allows exactly that,
and `test_llm_krea.py` tests the guarantee it rests on rather than assuming it.

The captioner is told to describe and nothing else: no naming real people, no
inferring what is out of frame, no deciding how the picture should be edited.
It is never shown the user's instruction. A captioner that knows what is about
to be asked for starts answering that instead, and then the writer writes a
prompt about the captioner's opinion.

### 20.4 A model that cannot see is told so

Text-only works anywhere. References require a vision projector, and when there
isn't one the run is refused **before** anything starts, with a sentence saying
what to do about it. It never falls back to text-only: silently dropping the
pictures would return a plausible paragraph about a request nobody made, and
the pictures were the request.

The refusal is stated twice on purpose — once in the panel, where nothing has
been started and nothing holds the GPU, and once where the client is actually
obtained, for anything that got past the first check.

Cancellation works during captioning and during writing, and the workload lock
comes back in a `finally` either way. There is no Krea-specific concurrency,
threading or GPU arbitration anywhere: it takes the same broker lock every
other run takes, for the same reason.

### 20.5 What history keeps, and what it refuses to keep

`krea-history.json`, its own file, alongside the others. A session holds the
request, the finished prompt, the seed, and two parallel ordered lists: the
reference **names** and the reference **captions**.

No image bytes. No data URLs. No temporary upload paths — a Gradio upload path
is a directory name nobody chose and a file name that means nothing, and a
history file that grew a base64 JPEG per entry is one nobody could open. A test
writes a session from a reference carrying pixels and a `/tmp/gradio/...` path
and asserts neither reaches the file.

Loading a session restores the text, the prompt and the captions, and says
which pictures it was written from — as information. It does not refill the
slots, because the files are not saved and may not exist. Writing another
reference-aware prompt means attaching them again, and the status line says so
rather than leaving it to be discovered.

### 20.6 The boundary this leaves open

Prompt synthesis and Krea image-edit conditioning are different systems, and
the seam between them is where reference order gets quietly redefined.

So a run does not reduce to one string. `prompt_master/krea/references.py`
keeps a `Reference` — its UI index, its path, its caption, and a
`semantic_role` that is only ever filled in from something the user said —
and a `KreaPromptResult` that carries the prompt *and* those references. A
future backend adapter may need them in a different order than the person
supplying them saw: a Forge Neo Krea identity edit may present subject-first
inputs while reordering scene and subject internally to match how the LoRA was
trained. That reordering is the adapter's to do.

What it may never do is redefine what "Image 1" meant to the user, or to the
prompt it is handed alongside. User order is the semantic source of truth;
backend order is a detail of whatever eventually draws the picture. Version 1
ships the first half and leaves the second unclaimed.

## 21. Two ways to lose something (20 August 2026)

Reported together, from one afternoon and one `llama-server.log`: the card was
full while the tab said *Unloaded*, and the first replies of every old thread
came back blank.

They are unrelated, and both are the same shape of bug — a thing that exists
in memory and never reaches the place that outlives memory.

### 21.1 What the log actually said

41 starts. 19 loaded a model, 22 died on `cudaMalloc failed: out of memory`.
Two things in that are worth reading twice.

The first is a staircase. Four consecutive starts, all successful, all reading
free VRAM on the way in:

```
free = 3078 MiB   →   2963   →   2868   →   2766
```

Roughly a hundred megabytes gone per cycle and never coming back. That is about
the size of a CUDA context, and those four starts are the *move the model to
system RAM* path being exercised four times — which is where the leak below
lives.

The second is nineteen starts in a row failing to allocate while the device
reported **23304 MiB free**, the same figure to the megabyte on 33 of the 41
starts. A number that never moves is not a measurement. The genuine readings in
the same file (22987, 7493, 4744, 3745, 3078, 2963, 2868, 2766) all differ from
each other, as real ones do. So on this machine llama.cpp's own free-VRAM line
is not a live reading, and an 18 GB allocation failing under it tells you only
that *something else has the card* — not what.

The retry ladder is visible too: 18231 MiB → 15244 → 10588, three attempts,
then the start gives up. All three failed, every time.

### 21.2 The server that outlived its handle

`Runtime._restart_in_system_ram` moves the model off the card without losing
the loaded server: stop the old process, start a new one with no GPU layers,
wait for it to answer. Its failure branch logged *"could not move the LLM to
system RAM; stopping it instead"* and stopped nothing.

`start()` can succeed and `wait_ready()` still fail — a server that came up and
then died, or one slower than the timeout. What was left behind was a live
`llama-server` that nothing had a handle to any more. It is launched into its
own process group and with `CREATE_NO_WINDOW`, which is exactly right while the
WebUI owns it and exactly wrong once it does not: it outlives its parent, holds
its CUDA context and its weights, and is invisible anywhere except Task
Manager.

From the tab, that is a card with no free VRAM, a chip reading *Unloaded* —
truthfully, about the runtime it knows about — and an Unload button that
correctly reports it has nothing to stop. Forge's own unload cannot reach it
either; it is not Forge's process.

The main start path has always stopped its process on this failure. This one
now does too.

### 21.3 Unload means the card, not the handle

Fixing the leak stops new strays. It does nothing about the ones already
running, and *"my VRAM is full"* is not a problem you solve by shipping a fix
that only helps next time.

So `mc_llm_runtime.strays()` looks for `llama-server` processes whose `--alias`
is the one this extension passes, minus the one this WebUI owns, and Unload
stops them and says what it found:

> Also stopped 1 stray llama-server left running by an earlier session,
> releasing 15.9 GB.

From a press rather than at startup, deliberately. Two WebUIs sharing one card
would each see the other's server as a stray, and a startup that quietly killed
it would be a worse bug than the one being fixed. A press is somebody asking
for their card back.

The alias lives in a vendored file that is not ours to edit, so the constant is
restated in `mc_llm_runtime` and a test asserts the two still agree. Matching is
on the *value* of `--alias`, not on the word appearing anywhere on the command
line: a model kept in a folder of that name would otherwise make every server
on the machine look like ours.

### 21.4 The reply that was on screen and not on disk

`_stream` writes a reply into the conversation and saves it, on four paths:
finished, cancelled, failed, and raised. There is a fifth, and it was the one
Stop used.

Stop is wired as `cancels=`, and what Gradio does with that is *close* the
handler's generator. Closing raises `GeneratorExit`, which derives from
`BaseException` and goes straight past `except Exception` — so the branch
holding the only `store.save` never ran. The reply stayed on screen, because
Gradio keeps the rows it was last given; it was never written to the thread. It
came back missing the next time the thread was opened, and `_view` rendered
what was left as a message of yours with nothing under it. A browser refresh
mid-reply and a dropped queue entry went the same way.

The save now happens in a `finally`, through one idempotent `keep()` that every
exit goes through. Saving is safe there where yielding would not be: yielding
during a `GeneratorExit` is a `RuntimeError`, writing a file is not. What gets
saved is whatever the message holds — a partial reply is a real reply, which is
what the CANCELLED branch had already decided, and `_tidy` still clears up a
reply that produced nothing rather than leaving an empty bubble in the thread.

This is the same lesson `mc_llm_sessions._traced` learned about `GeneratorExit`
and the GPU lock, arriving a second time about a different resource. The rule
generalises: **anything a streaming handler owns and must not lose belongs in a
`finally`, because the way these generators most often end is the way that
skips every `except`.**

The test for it closes the generator after one chunk and reads the thread back
off disk. Neutering the `finally` fails that test and only that test.

## 22. Managed backbones (20 August 2026)

LLM Studio has always run any GGUF on the machine. That is the right floor and
it is a poor first experience: a new installation has no weights, no way to know
which of several thousand models this application was written against, and no
way to find out except by downloading a few and comparing. The catalogue is the
other half — six backbones chosen in advance, each with the settings it should
run at already decided.

The design intent for it is `llm_studio_managed_backbones_design_intent.txt`.
What follows is where the implementation matches it, and the three places it
does not.

### 22.1 The registry is the trust root, and it is the only reachable thing

`prompt_master/models/managed-models.json` is checked in, reviewed like source,
and carries a SHA-256 for every byte it names. `mc_llm_managed_models.entry()`
is the only route to a download and it accepts an id from that file or nothing,
so there is no code path from the UI to an arbitrary URL — not because the UI
declines to offer one, but because no function underneath it takes one.

Every row is validated at load: the id against a regex with no separators in it
(the id becomes a directory name, so that regex *is* the traversal defence), the
filename as a plain `.gguf`, the source as HTTPS, the hash as 64 hex characters.
These are checks against a file inside the extension, which is exactly why they
are cheap enough to be worth having.

The publisher's filename never becomes a path. A bundle on disk is always
`model.gguf`, `mmproj.gguf` and `installed.json`; the real name is *recorded* in
the manifest so a bundle can say what it is, and is used only to build the URL.

### 22.2 Shipped on a branch, and why that is not the hole it looks like

The design intent says to pin an immutable revision. The six entries ship with
`"revision": "main"` and `"bytes": null`, because the machine this was written
on cannot reach huggingface.co and neither commit shas nor exact byte counts can
be invented.

That is a real gap and it is not a security one. The trust anchor is the
SHA-256 committed here, and it is checked after every transfer, so a publisher
who re-uploads gets a **refusal**, never a substitution — which is the property
§7.3 actually asks for. What a branch costs is the *quality* of that refusal: a
moved `main` fails as a hash mismatch and a sentence asking for an extension
update, where a pinned commit would simply have kept working. The panel says
which of the two an entry is.

`tools/pin_managed_models.py` closes it in one run on a machine with network
access. It resolves the commit and the LFS object sizes, and it **never writes
the hub's hash over the one checked in** — a disagreement fails the whole run
with a sentence, because a publisher whose files have really changed is a review
decision and not something a script does at three in the morning. `bytes` stays
optional either way, which is the precedent `release-manifest.json` already set:
the size is used for the disk-space check and the progress fraction, and the
hash is what decides whether a file is the right file.

### 22.3 The transaction, and the reason it reuses the vendored downloader

Stage under `managed/.downloads/<id>/`, verify, write the manifest, and rename
the directory into place. Until that rename the installed tree does not know the
download exists, which is what makes every interesting failure boring: a
cancelled download is a `.part` file, a corrupted one is a deleted `.part`, a
crash is a staging directory nothing reads, and in all three the model selected
a minute ago is still selected, still on disk and still startable.

The transfer itself is `prompt_master.provisioning.downloader`, unchanged. It
already has HTTP Range resumption, a retry budget that only counts attempts
which moved no bytes, the 416-means-start-again rule, and a verify-then-rename
that keeps a failed hash from ever becoming a file with a real name. Writing a
second downloader to gain a catalogue would have been two of them to keep
correct. What this module adds around it is the sidecar: a `.part` file is a
pile of bytes with no memory of what it was going to be, so the expectations are
written down first and a staging directory whose sidecar does not match the
entry being downloaded *now* is discarded rather than continued. Appending the
current quantisation to the previous one's prefix produces a file of exactly the
right length that is not any model at all.

Two checks the hash cannot make are made anyway. Free space is checked against
the *remaining* bytes plus `max(512 MB, 5%)`, before anything is created, so a
refusal is a sentence at the start rather than an `OSError` at 94%. And every
verified artifact has its GGUF header read: a file can match its SHA-256
perfectly and still be the wrong kind of thing, which without this would surface
as a llama-server startup failure several minutes and one discarded model later.

Promotion moves a previous bundle aside and puts it back if the rename fails —
the pattern §3 of `mc_llm_setup` established for the runtime, for the same
reason. `rmtree` walks a directory file by file, so deleting first would leave
an installation that had a working model with half of one.

### 22.4 Applying is a different transaction with a stricter rule

Downloading eight gigabytes while a model is loaded is fine and deliberately
does not disturb it. Swapping which model is *resident* is the operation with
the hard invariant: at no point may two llama-server processes intentionally
hold weights.

So a switch refuses first (an LLM generation in flight, or the GPU held by an
image job, are both a sentence rather than a queue), snapshots the state, stops
the server and then **waits until it is observed gone** — `stop()` returning is
a statement about a handle, and on Windows the server can still be unmapping a
17 GB file for several seconds — writes the new selection atomically, starts the
new backbone through the existing placement negotiation, and runs one eight-token
completion. A server that reaches `/health` has loaded a file; it has not
necessarily loaded a chat model or applied a template, and without the smoke
test the first thing to discover that would be somebody's real generation, with
the previous model long since discarded. Any failure after the snapshot restores
it and restarts what was there, keeping the downloaded files.

### 22.5 A profile is not a settings object

`prompt_master/models/managed_profiles.py` holds them as constants. `config()`
reads three layers as it always did — state file, preferences, Settings page —
and then, for a managed backbone only, a fourth that wins. That precedence *is*
the feature: somebody who chose "Gemma 4 12B QAT Balanced" chose an 8192
context, a q8_0 cache and a chat-template flag along with it, whether or not
they know that, and leaving the Settings page authoritative would run a curated
model at whatever the previous one happened to need.

It reaches exactly as far as the profile's own fields. No profile names a GPU
index, forces an offload or asks for mixed mode, and the dataclass has no field
in which one could: **profiles control model behaviour, the broker controls
where the model fits.** `context_mode` is forced to `fixed` rather than left on
`auto`, because automatic sizing spends whatever VRAM is free on context and
8192 is a decision about this workload rather than a floor to grow from —
negotiation may still shrink it to fit, which is a report and not a setting.

Temperature and top_p are deliberately absent from `SAMPLER_FIELDS`. They arrive
per request from Creative Mode's 0–10 curve, and a checked-in file that set them
would be overriding the user's own Creativity slider. The remaining fields go
out in the request body, filtered against the same whitelist at both ends —
"whatever the profile dict contained" is not a thing to put in a JSON payload.

The profile id is part of `_identity()`, so switching backbones restarts the
server even when the two agree about context and cache: `--jinja` and the cache
types are start-time arguments, and a running server cannot be told about
either. Without it, a switch between two similar models would have reused the
process that was still holding the previous weights.

### 22.6 What a manual install gets, which is nothing

`_profile_arguments` returns `{}` without a profile and the llama-server command
line is byte-for-byte the one this extension has always built. That is a
decision rather than an omission, and it leaves one thing visibly odd: the
Settings page's KV cache types have never been passed to llama-server at all —
they feed the VRAM estimate and nothing else. Quietly starting to honour them
here would have changed both the quality and the footprint of every existing
install as a side effect of adding a catalogue. It is worth fixing on its own
terms; it was not worth fixing inside this one.

### 22.7 The two routes had to know about each other

A managed bundle lives under the LLM data root, which is also where the ordinary
model chooser scans, so a downloaded backbone appears in that list like any other
GGUF the moment it arrives. Picking it there used to be indistinguishable from
picking a stranger's file — which would have silently dropped the hidden profile
that is the entire reason to have downloaded it.

`follow_path()` is called by both manual routes and settles it in both
directions: a path inside a bundle restores the managed selection, anything else
clears it. Without the second half, a profile written for one model would be
applied to another — an 8192 context and a q8_0 cache imposed on a file nobody
measured for them.

### 22.8 What is on screen

One dropdown, one line, one button, and a link to the model card. The button
reads **Download & Use** or **Use**, so what pressing it costs is on the button
rather than in a dialog afterwards. The line is role, size, family and state
(*Not downloaded*, *Download interrupted*, *Installed*, *Installed — older
revision*, *Active*), and nothing else: no temperature, no top-k, no cache type,
no template flag, for managed models. The test for that reads the labels off the
panel Setup actually builds, so a control added later fails there rather than
being noticed by a user.


## 23. CPU placement could not start at all (21 August 2026)

Reported as *"Creative Mode is on and my prompt is not changing"*, with a
`llama-server.log`. The log answered it in three lines, repeated twenty-three
times:

```
E llama_prepare_model_devices: invalid value for main_gpu: 0 (available devices: 0)
E llama_model_load_from_file_impl: failed to load model
E srv  llama_server: exiting due to model loading error
```

Every one of those starts enumerated one device — the CPU. The last start that
worked had listed `CUDA0` and a 3090, loaded, answered one request and stopped;
everything after it was this. In between, the installation's placement had been
changed to **CPU (system RAM)** in Setup.

### 23.1 Two halves of one command line disagreeing

`prompt_master/inference/llama_process.py` writes the same flags every time:

```
--device none --split-mode none --main-gpu 0
```

`--device none` is llama.cpp's own token for *no devices* — CPU placement also
empties `CUDA_VISIBLE_DEVICES`, so the process genuinely has none.
`--split-mode none --main-gpu 0` is *use device number 0*. Both have been in
that line since the tree was vendored, and llama.cpp used to ignore the second
when the first had emptied the device list. It validates it now:

```cpp
if (params.split_mode == LLAMA_SPLIT_MODE_NONE) {
    if (params.main_gpu >= (int)model->devices.size()) { ...error... }
```

So the failure is not a degraded language model, it is no language model, and
every surface that needs one is affected at once. LLM Studio says llama-server
exited before becoming ready. Creative Mode does what it is designed to do when
the writer will not answer — generate the prompt as typed — which is why the
symptom that got reported was "my prompt is not changing" rather than "the LLM
is down".

### 23.2 The fix is not in the vendored file

`prompt_master/VENDORED_FROM.txt` is explicit: *"Do not hand-edit these files —
changes belong in the mc_llm_* modules that sit on top of them."*

The command is assembled inside `LlamaProcess.start`, so a subclass overriding
that method means copying the whole assembly into this repository, where it
would silently stop matching the next version of the vendored tree. Instead
`mc_llm_runtime._Launcher` stands in for the `subprocess` name inside that one
vendored module: it forwards every attribute untouched and rewrites exactly one
command shape on its way to the operating system, via
`without_gpu_selection()`. The vendored file stays byte-identical and `diff -r`
stays clean.

`without_gpu_selection` only ever removes `--split-mode` and `--main-gpu`, only
when `--device none` is in the same line, and says so in the log when it does.
A GPU or Mixed placement is untouched, and a command that is not llama-server's
— a device probe spawned while a server is starting — passes straight through.

### 23.3 Two things that made it hard to see

**The log said the symptom, not the cause.** `read_failure()` reports
llama.cpp's own last words, and its `failed to load model '...'` pattern matched
first — true, and useless. It now recognises the device-selection failure
specifically and says what produces it: a CPU placement on an extension that
predates this fix, or a card that is not reaching llama.cpp at all
(`CUDA_VISIBLE_DEVICES` set in the environment, a runtime build with no CUDA
backend beside it).

**Creative Mode fell back in silence.** Falling back to the typed prompt is
right — a writer that will not answer is not a reason to refuse a generation
somebody asked for — but it was said only in the console, and what a user sees
is an image made from their four words with nothing indicating that anything was
meant to happen. `ScriptKreaCreative.postprocess` now puts the reason on the
result, beside the image, where this extension already puts the sentence when
Stage 2 fails.


## 24. Mixed placement was a mode that did nothing (21 August 2026)

Asked for directly: *"can you make it so mixed mode keeps some parts on GPU such
that only what is necessary to make the GPU run the LLM is loaded"* and *"can we
apply sage or other speed ups for GPU only and mixed mode?"*

### 24.1 What Mixed was

`Config.__post_init__` forced `gpu_layers = NO_OFFLOAD` for `MIXED_MODE`,
`Config.on_gpu` was therefore False, and `negotiate()` returned at its first
branch — *"System RAM or CPU execution: there is no VRAM decision to make"*. The
command line got `--n-gpu-layers 0`, llama.cpp put nothing on the card, and the
mode's own description said "card used for processing".

The whole partial-offload ladder already existed and Mixed was the one mode
forbidden from reaching it.

### 24.2 What Mixed is

`_requested_placement` now asks for every layer with `on_gpu=True` when the mode
is Mixed and a card is configured, and the ladder does the rest: shrink the
context, move the experts, drop blocks, and land on zero — today's behaviour,
unchanged — when nothing is free. Mixed originally forced a preserve-image
policy for its own call, to be sure the middle option could never cost somebody
their checkpoint; §25 made that the rule for every placement, so the special
case is gone and the guarantee is wider than it was.

Two properties are worth stating because they are what make this safe to do by
default:

- **It never asks anything to move.** Preserve-image never calls the broker, so
  no checkpoint is evicted and no image generation is slowed to make a prompt
  faster.
- **It sizes against the image model's needs.** A Creative roll already passes
  `image_reserve_bytes()` as `extra_reserve`, so what Mixed fills is what is
  spare *after* the picture that is about to be generated has been accounted
  for.

### 24.3 Moving the experts instead of the blocks

`_shrink_offload` stepped down in fours: 40 layers, 36, 32… Each step moves a
whole block, which is that block's attention *and* its feed-forward. For a
mixture-of-experts model that is the wrong thing to give up first: the experts
are the great majority of the weights and are consulted a couple at a time,
while attention is small and every token touches it.

So for an MoE model the first degradation step is now `--cpu-moe` — all layers
resident, experts in system RAM — and only if that still does not fit do blocks
start leaving. Simulated against a 26B-A4B's real shape:

```
6.4 GB free →  all 40 blocks on the GPU, experts in system RAM   (3.7 GB)
3.0 GB free →  28 of 40 blocks, experts in system RAM            (3.0 GB)
0.5 GB free →  system RAM                                        (as before)
```

`Placement.cpu_experts` carries it, `weights_bytes` prices it from
`Gguf.expert_share` (estimated from the header's expert count and widths, since
the tensor list is past the metadata block `mc_gguf` promises not to read), and
`Placement.key` includes it so calibration does not file two different
footprints under one identity.

### 24.4 Asking the build rather than assuming

`--cpu-moe` and `--flash-attn` were both added to llama.cpp at different times,
and `--flash-attn` changed from a switch to `on|off|auto` along the way. The
runtime is whatever build the user copied in, and a flag it has never heard of
is not a slower server but a server that exits at startup — the failure this
extension already spent a week on (§23).

So `runtime_capabilities()` runs `llama-server --help` once per binary, caches
the answer against the executable's modification time, and reduces it to the set
of long options it advertises. `accelerator_flags()` adds only what is in that
set, only for a placement that puts work on the card, and passes `--flash-attn`
its value only when the help text shows the three-state spelling.

They reach the command through `_Launcher`, the same stand-in that removes the
impossible flag pair, because the vendored `LlamaProcess.start` has a fixed
keyword list with no room for arbitrary arguments and
`prompt_master/VENDORED_FROM.txt` forbids editing it.

### 24.5 What was not added, and why

Sage attention is a quantised attention kernel for diffusion models in PyTorch.
There is no llama.cpp counterpart and nothing to enable. The remaining llama.cpp
knobs are thread counts and batch sizes, which are hardware guesses — on a
hybrid Intel part the right thread count is often *fewer* than the default, and
which is right cannot be determined from here. Now that every request's measured
tokens per second is kept per backbone (§23.3), that is the shape a future
answer should take: measure, then choose — not guess in a docstring.


## 25. The language model was evicting the image model (21 August 2026)

Asked for directly, and twice in one message: *"i see the image model is being
moved in and out of vram. it should always stay!"* and *"The goal is to always
prioritize image model in vram over LLM."*

### 25.1 What the log said

A 24 GB card, a 13.9 GB checkpoint, a 12B model in Q4_K_M, Exclusive mode. Every
press of Generate produced this:

```
released 13.9 GB of image VRAM for the LLM taking VRAM ownership in Exclusive
mode (8.7 GB -> 22.6 GB free)
demoted the image checkpoint (kromaV02TurboINT8_v02) (13.9 GB)
starting llama-server — 16 layers on the GPU, 22.5 GB free
...
llama-server stopped — the image generation that follows a Krea roll
Moving model(s) has taken 5.92 seconds
Moving model(s) has taken 8.07 seconds
```

Three separate faults, each of which made the next one worse.

### 25.2 Fault one: Exclusive mode swept in both directions

`request_vram` read the mode and swept "the other family", whichever family was
asking. For an image pass that is the mode's promise. For an LLM it was a
13.9 GB eviction to make room for a model that had asked for about ten — and the
checkpoint was needed again a second and a half later, so the generation paid
`5.92s + 8.07s` to move the same weights back. Every press.

The sweep is now the image family's alone: `sweeping = exclusive_sweep and
family == FAMILY_IMAGE and mode() == MODE_EXCLUSIVE`. Backing it up,
`_victim_order` answers `()` for the LLM under both modes, so nothing anywhere
can demote an image residency for a language model.

### 25.3 Fault two: the reserve did not know the checkpoint was there

`image_reserve_bytes` is how a Krea roll tells `negotiate` to leave room for the
generation that follows. It subtracts what the image family already holds,
because reserving that a second time would shrink the writer to make room for a
model already on the card — and it read that figure from
`mc_broker.resident_bytes`, the residency *register*.

Image checkpoints are never in the register. They are loaded and moved by Forge,
and `mc_memory` cooperates with that rather than announcing every load to the
broker; the honest answer comes from asking the reclaimer, which is what
`reported_bytes` does and what `status()` had always used. So the register said
0 for a checkpoint sitting in fourteen gigabytes of VRAM, the roll reserved
13.9 GB for it all over again, and the writer was sized against 8.7 GB *minus*
13.9 GB. That is why a 3090 with room to spare ran sixteen of forty-eight blocks
on the card.

`mc_broker.held_bytes(family)` is now the one function to ask when the question
is "is it already there", and it is `max(declared, reported)`.

### 25.4 Fault three: the two faults fed each other

`hand_back_vram` runs after a roll and asks for `required - held`. With the
checkpoint swept off the card by fault one and `held` misread by fault two, it
asked for the full 13.9 GB — which in Exclusive mode swept llama-server out, so
the next roll started a cold server. Time to the first character in that log was
28 seconds. With the checkpoint resident and counted, the call is a no-op, the
server stays up, and the next roll is warm.

### 25.5 What the policy setting became

`OPT_POLICY` had three values and all three answered the same question: what may
the LLM take from the image side. The answer is now "nothing", so the setting
was removed rather than left on the Settings page describing a choice it no
longer makes. `Status.policy` is gone with it, and LLM Studio's residency panel
states the rule instead of reporting a setting.

What remains configurable is the direction that still has two honest answers —
what happens to llama-server when a generation starts:

| Mode | Behaviour |
| --- | --- |
| **Hybrid** (default) | It is left alone. It is holding spare VRAM, the generation is unaffected, and the next prompt starts warm. |
| **Exclusive** | It is stopped and the generation gets the whole card. More headroom for one large pass, at the cost of a model load per image. |

An Exclusive sweep that actually stops a server now says which setting would not
have, once, in the console — because "a model load per image" is a real cost and
the mode was chosen, in this user's case, to fix the very problem §25.2 was
causing.

### 25.6 Rewording a radio label must not reset it

`MODES`' labels changed in this work, and what a Gradio radio stores is the
whole displayed string. `resolve` therefore falls back to matching the *naming*
half of a label — everything before the em dash — so an installation holding
`Exclusive — one family owns VRAM at a time` still resolves to `exclusive`
rather than silently reverting to the default.

### 25.7 `preferences.json` and `[WinError 5]`

Visible in the same log, unrelated to VRAM: `os.replace` is atomic on POSIX and
merely usually-atomic on Windows, where a scanner or indexer holding the
destination open for a moment answers `Access is denied`. The write gave up on
the first refusal, so a preference was lost and a traceback reached the console.
It now retries five times over a widening backoff, and removes the temporary
file when it truly cannot land — the log also showed a leftover
`preferences.jsonfyz9tar1.tmp` in a directory users open to read their settings.


## 26. Twenty seconds before the first character (21 August 2026)

Six runs from one session — three on Mixed, three on the processor — and two
observations, both correct:

> "Starting llama-server…" appears often. After a first run on a mode, it should
> never have to start again.

> Look at those numbers for CPU mode, it takes over 20 seconds to get to the
> first character from LLM even when warm.

### 26.1 Why it kept restarting

§25 stopped the LLM from evicting the image model. It did not stop the image
model from evicting the LLM, and with VRAM residency set to Exclusive that
happened on every roll:

```
llama-server stopped — the image generation that follows a Krea roll, 4.4 GB released
the image generation that follows a Krea roll: demoted the LLM (Q4_K_M) (4.4 GB)
```

The request behind that was `hand_back_vram`, asking for `required − held` —
about 2 GB, with 4.3 GB free. It fitted. Exclusive mode swept anyway, because
that is what Exclusive mode meant: ownership rather than arithmetic.

That meaning is now empty. The LLM is confined to spare VRAM by construction
(§25) and a Krea roll reserves the coming pass its full requirement before it
places itself, so "the image family owns the card" describes a state that is
already true. What the sweep still did was cost a model load per image — and,
worse than the load, llama.cpp's prompt cache, which is where the next section
begins.

So the setting was renamed to the only thing it still decides:

| Setting | Behaviour |
| --- | --- |
| **Keep the LLM loaded** (default) | llama-server stays in the spare VRAM. The generation is unaffected and the next prompt starts warm. |
| **Free the LLM for every image** | llama-server is stopped and the pass gets every last byte, at the cost of a model load per image. |

The constants behind them are still `hybrid` and `exclusive`, so a config
holding either value resolves. A config holding an old *label* does not, and
falls back to the default deliberately: "one family owns VRAM at a time" was an
answer to a question that no longer exists, and carrying it onto "stop
llama-server for every image" would be carrying a preference about one thing
onto another.

A pass that genuinely does need the room still gets it. `mc_memory` calls
`_reclaim_for_image` when its own eviction falls short, and that path demotes
the LLM on evidence rather than on principle.

### 26.2 Why a warm roll still cost twenty seconds

From the llama-server log, one processor-only server, three consecutive rolls:

```
task 5   | prompt eval time = 35337 ms / 1065 tokens
task 199 | prompt eval time = 21335 ms /  601 tokens
task 405 | prompt eval time = 20258 ms /  596 tokens
```

Nothing was wrong with generation — 4.8 tokens a second, as expected from system
RAM. The twenty seconds were *prefill*, and the reason it is 600 tokens rather
than 60 is two separate things.

**The first is that a checkpoint, not the prefix, decides where a warm turn
resumes.** llama.cpp's own accounting says so:

```
slot get_availabl: selected slot by LCP similarity, sim_best = 0.630
slot update_slots: Checking checkpoint with [0, 1061] against 0...
slot update_slots: Checking checkpoint with [0, 460] against 0...
slot update_slots: restored context checkpoint (pos_max = 460, n_past = 460)
slot update_slots: erased invalidated context checkpoint (n_swa = 1024)
```

668 tokens matched (`sim_best = 0.630` of 1,060). 460 were resumed. The other
208 were read again, because Gemma is a sliding-window model, most of its blocks
keep only a 1,024-token window of the cache, and a prompt can therefore only be
resumed at one of the checkpoints taken on the way past. `--swa-full` keeps the
whole cache, which removes both the window and the checkpoints: llama.cpp then
resumes at the true common prefix. It is added for every placement, processor
included, because what it buys is reuse rather than throughput — and the memory
it costs is memory `mc_llm_context.estimate` has always charged for, since that
function sizes the cache at the full context for every block.

**The second is that the first roll on a server pays for the instruction.** 1,065
tokens against 601: the difference is Krea's standing instruction, which is the
same text every time and is known before anybody presses anything. There is no
reason for a person watching a progress bar to be the one who reads it, so it is
prefilled when llama-server starts, on a thread nobody is waiting on, with a
one-token completion whose answer is discarded.

What makes that safe to fire from *any* start — including a re-placement in the
middle of a roll — is the workload lock. The prime asks for the GPU as
background work and does not wait, so a start that some job is holding the card
for finds it taken and does nothing at all. The roll it would have queued in
front of is precisely the roll it existed to help.

### 26.3 What is left, and what it is not

On the machine those logs came from, a warm processor-only roll should now
prefill about 390 tokens rather than 597, and a warm Mixed roll about 390 rather
than 1,050 with no server start in front of it — eighteen seconds to the first
character becoming roughly three.

The 390 that remain are the creative brief, and they are genuinely new text: a
different roll of the axes is a different brief. Nothing in the plumbing can
cache what has not been written yet. Below that number the levers are the
placement (126 tokens a second on Mixed against 30 on the processor, so the same
brief is three seconds or thirteen) and the size of the brief itself, which is
what the Creativity slider and the number of non-Natural axes control.

## 27. Three more weights of one backbone, and a ladder with rungs (21 August 2026)

Design intent: `gemma26b_quant_tiers_speed_design_intent.txt`.

The managed catalogue shipped one 26B-A4B entry, at Q4_K_M, which is 16.8 GB of
weights plus a 1.19 GB projector. That is a backbone for a 24 GB card with
nothing else on it, and the machines this extension runs on have a Krea 2 stack
on the same card. The answer is not a different model — the whole reason the 26B
is in the catalogue is that it writes prompts the way this application wants and
generates fast for its size, because a mixture-of-experts activates about 4B of
its weights per token. The answer is the *same* model at fewer bits.

### 27.1 Three entries, one backbone

`prompt_master/models/managed-models.json` gains Q4_K_P (~16.9 GB), Q3_K_P
(~13.4 GB) and Q2_K_P (~10.7 GB) from the publisher this catalogue already
names, pinned to commit `96c11c22`. Q3_K_P is the one marked as the recommended
26B; Q2_K_P is labelled *Low memory* and nothing in the catalogue calls it
equivalent, because it is not.

The existing Q4_K_M entry keeps its id, its hashes and its revision. That is not
tidiness: the id is what an installed state file names and the hashes are what
`Installed.matches` compares, so anything else would have shown every existing
26B install as *Installed — older revision* and invited a re-download of files
that had not changed. The three new entries are pinned; the shipped one is left
exactly as the installations that have it expect to find it, and
`tools/pin_managed_models.py` remains the way to close that on a machine with
network access, which is also where the `bytes` fields get filled in.

Each tier gets its own hidden profile in `managed_profiles.py`. The only thing
that differs between them is the KV cache: f16 for the quality tier, because
that tier exists to be as close to the known Q4 baseline as a checked-in file
can make it, and q8_0 for the other two, because the cache is the term that
scales with context rather than with the file and is therefore the cheapest
gigabyte on the card to buy back. No tier sets a sampler. A different number of
bits per weight is not a reason to move a temperature, and stacking two lossy
decisions on the low-memory tier would leave nobody able to say which of them a
bad caption came from.

**One projector, four names.** All four tiers name the same
`mmproj-…-f16.gguf`, byte for byte and hash for hash. Installing all four used
to mean fetching 1.19 GB four times and keeping four copies of it. The
downloader now looks for an installed bundle whose manifest records exactly the
hash it wants, re-reads that file's digest — the manifest describes the past and
this is somebody's disk — and hard-links it into the new bundle, copying where
the filesystem will not link. Every failure in that path returns "no" and the
file is downloaded exactly as it always was, because a disk optimisation that
can fail an install is not one worth having.

### 27.2 `--cpu-moe` was a cliff

The residency ladder already preferred moving an MoE model's experts over
dropping whole blocks, and for the right reason: experts are the great majority
of the weights and are consulted a couple at a time, while attention is small
and every token touches it. What it had was one flag to say it with.
`--cpu-moe` moves *every* expert. So a model two gigabytes too large for a card
answered that by reading thirty-four blocks' worth of experts across the bus for
the rest of the session, when six blocks' worth would have closed the gap.

llama.cpp has `--n-cpu-moe N`, which keeps the experts of the first N blocks in
system RAM and leaves the rest where they are. `Placement.cpu_experts` was a
boolean and is now `cpu_expert_layers`, an integer with three meanings: nothing
moved, N blocks moved, or the `ALL_EXPERTS` sentinel that still means
`--cpu-moe`. `cpu_experts` survives as a property, because "are any of them
elsewhere" is the only question most callers were asking.

The count is **solved rather than searched**. The saving is linear in the number
of blocks moved — `expert_share × N / block_count` of the file — so
`_minimum_expert_layers` measures what moving all of them would save, divides the
shortfall by the per-block share of it, and returns one number. The caller
verifies that number against the real arithmetic anyway, and steps it up if the
estimate was optimistic. The ladder in `_shrink_offload` is then:

1. `--n-cpu-moe N`, for the smallest N that fits;
2. `--cpu-moe`, once N has reached every block anyway;
3. whole blocks, four at a time;
4. system RAM.

with `--n-cpu-moe <block_count>` standing in for step 2 on a build that has the
new flag and not the old one.

**A driver that refuses is evidence.** Everything above is planning, and
planning cannot see fragmentation, another process, or a Windows allocator that
will not hand out 17.8 GB in one piece from 22.8 GB free. So a start that ran
out of memory does not merely re-derive the same number: `_next_expert_floor`
raises the floor by two blocks and the retry negotiates against it, alongside
the headroom penalty that has always been applied. The server signature gained
the expert split for the same reason — it is a start-time argument, and a
signature that could not tell 6 from 8 would have handed back the server that
had just failed.

Both flags are capability-gated, separately, because they were added to
llama.cpp at different times and a build may have either. A partial split is
never promoted to `--cpu-moe` on a build that lacks `--n-cpu-moe`: the placement
was negotiated against an estimate of N layers, and moving every expert instead
is a different footprint and a different speed than the one that was planned.
`--flash-attn` and `--swa-full` are unchanged, and MTP is deliberately not
attached to any of these three — the publisher's MTP head is built for a
separate QAT release, and mixing artifacts across releases on the strength of a
shared family name is how a bundle verifies and then fails at load.

### 27.3 A speed is a fact about a placement

`llm:write:<backbone>` was already an improvement on one global number: measured
on one machine in system RAM, a dense 12B wrote at 4.9 tokens a second and the
26B at 12.8, and the catalogue had been implying the opposite from the file
sizes. But the backbone is not the axis that moves it furthest. The same 26B
writes at forty tokens a second resident on a card and at five from system RAM,
and the new rungs in between are real speeds rather than an interpolation of
those two.

So the key gained the placement: `llm:write:<backbone>:gpu`,
`:ncmoe-8`, `:cpu-moe`, `:cpu`, with a `-l20` suffix for the case the design
intent does not list and the ladder can still reach — every expert gone *and*
blocks leaving, which covers placements an order of magnitude apart. Nothing
writes the backbone-wide key any more, so nothing can average two placements
into one number; it is still *read*, last, because a store written before this
change holds it and a stale approximation is a better first guess than none.

The catalogue asks a different question from the progress bar — it is drawn for
entries that are not loaded and mostly never have been at the placement they
would get next — so it goes through `best_measured`, which prefers the running
placement when the entry is the running backbone and otherwise reports the
fastest on record. Either way the line names it: *measured here: 31.4 tokens/s
(8 expert layers in RAM)*, rather than a number that reads as a property of the
model.

## 28. Qwen 3.8, and an accelerator that is not a memory setting (27 August 2026)

Design intent: `DESIGN_INTENT_QWEN38_DFLASH2.txt`, with the developer package
beside it (`IMPLEMENTATION_MAP`, `VRAM_AND_PLACEMENT_MATRIX`, `TEST_PLAN`).

The feature is one backbone family and one accelerator, and the interesting
part of it is a shape decision that the obvious implementation gets wrong.

### 28.1 The switch that would have cost people VRAM

The natural way to ship speculative decoding is one control — call it
*Lightning* — meaning **use the fast decoder and empty the card for it**. It
reads well and it is two facts stapled together:

* an accelerator is a *decoding mechanism*. MTP and DFlash2 produce the same
  tokens as ordinary decoding and produce more of them per step. Neither is a
  quality setting and neither is a memory setting.
* a memory priority is a statement about *ownership of one card*.

Stapled, they produce a machine whose backbone and draft model already fit
having to evict a checkpoint to get a decoder it could have had for nothing.
And on a two-card machine they produce something worse: a Creative Writer on a
3090 selecting Lightning and emptying a 5090 it was never going to be placed
on, which frees not one byte of the card that is short.

So `mc_llm_accel` holds two settings —

    accelerator      auto | none | mtp | dflash2
    memory priority  cooperative | llm_priority

— and the presets are a mapping over them, in `PRESET_AXES`, computed in one
direction and reversed rather than written down twice. `Settings.preset` is
*derived*: the advanced controls are authoritative, and a stored preset that
disagrees with them is a stale label. The combination no preset names is the
one the design intent calls mandatory and is the reason for all of this:

> **DFlash2 + cooperative** — the fast decoder, with nothing released to get
> it, whenever the complete plan already fits.

`custom` is a state the panel *reports* and not one it offers, because picking
it from a menu would mean nothing: the values it would apply are the ones
already in force.

The defaults are `auto` and `cooperative`, which is exactly what every earlier
build did. An upgrade does not begin releasing image VRAM because a feature
exists.

### 28.2 Two stages, because they cost different things

`Runtime.client` reaches the accelerator twice.

`accelerator_choice` asks about *files and records*: does the catalogue entry
advertise anything, is the draft on disk, is a DFlash2 runtime installed, did
it pass its smoke test. Nothing in it reads free VRAM, so its answer does not
change between two requests a second apart — which is what lets it into the
warm server's identity. A forced request that fails here fails before a
twenty-second model load, with a sentence naming the missing piece.

`accelerator_plan` is the fit, and it is the only place image residency can be
released for the language model. It runs on a path that is really going to
start something, for the reason `client` stopped re-negotiating placements on
warm turns: a number that is different every time it is read restarts a server
every time it is read.

The split shows up again in the warm comparison. `_identity` carries the
*chosen* axes — a setting change restarts the server — and `Runtime._accelerator`
carries the *resolved* plan beside it, because `auto` legitimately turns from
ordinary decoding into DFlash2 the moment a draft model appears on disk, with
no setting having changed at all.

### 28.3 There is no smaller DFlash2

`negotiate` exists to make a model fit by giving things up: context first, then
experts, then whole blocks, then system RAM. Every one of those rungs is
forbidden under DFlash2, and not as a matter of taste — a Lightning run that
quietly became a partial offload is *slower than the Normal run it replaced*
and says the opposite on screen.

So a speculative plan does not go through the ladder at all.
`_speculative_negotiation` builds the requested placement and nothing else, and
`accelerator_plan` has already proved the complete thing fits:

    target weights + target cache + recurrent state
  + draft weights + draft cache + compute
  + projector allowance, when *this request* carries an image
  + safety margin

against what is spendable on **one** CUDA card. If it does not fit, the plan is
refused with both numbers in the sentence and a note saying whether any image
VRAM was released. The retry loop in `client` is also cut off for a speculative
plan: every attempt in it asks for less of the card, which is precisely the
outcome that must not be labelled Lightning.

### 28.4 Reclaim, scoped to a card

`mc_broker._victim_order` returns nothing for an LLM request, and that stays
true. `release_for_llm` is a second door, reached only from a plan whose memory
priority the user set, and it is narrower than `request_vram` in three ways
that are the whole point: it is scoped to one physical card, it asks for the
deficit and never sweeps, and it **re-measures** afterwards so the launch
decides against what the driver says rather than against what it hoped.

`_same_card_as_the_image_side` answers *no* to an unanswerable question, which
is the opposite of `mc_llm_runtime.shares_the_image_card` and is the same
caution pointing the other way: there, an unknown card costs a smaller language
model; here it would cost an evicted checkpoint.

One asymmetry is deliberate and worth naming. Under LLM priority, `_spendable`
is asked with `image_budget=False`, so `mc_plan`'s reservation for the image
side stops capping the fit — overriding that reservation on one card is the
entire content of what the user asked for. The *learned* cap is not lifted with
it: that one records an allocation a driver actually refused, and no amount of
permission makes a refused allocation succeed.

### 28.5 A hybrid model keeps memory in two places

Qwen 3.8 interleaves Gated DeltaNet blocks with periodic full attention.
`mc_gguf` already read `attention.head_count_kv` as a per-block array — llama.cpp
writes a zero for every block that keeps no cache — so the cache half was
already right. The other half was missing entirely: those blocks hold a fixed
recurrent state per sequence, and a planner that charged nothing for it reports
a 27B as cheaper than it is, in the direction that ends in an allocation
failure rather than an avoidable eviction.

`Gguf.recurrent_state_elements` is llama.cpp's own arithmetic in its own terms —
a convolution window of `conv_kernel - 1` over the inner width plus the two
group projections, plus `state_size × inner_size` — and `recurrent_bytes` is a
separate term in `Estimate` rather than folded into the cache, because it does
**not** grow with the context and putting it in the cache term would make it
scale with a number it does not follow. A header that does not describe the
shape is charged `RECURRENT_FALLBACK_BYTES` per block instead of zero, and the
measured footprint recorded after a real load supersedes it.

### 28.6 Help text is not proof

Upstream llama.cpp already carries DFlash terminology, so a build that has
never heard of pull request 27342 can advertise `--spec-type` and print
`draft-dflash` in its help. `mc_llm_dflash` therefore treats the help text as a
*necessary* condition asked first because it is free, and writes the capability
record only from a real load of the real target with the real Blackfrost
sidecar answering a question with one right answer.

`dflash2_text` and `dflash2_vision` are two fields because the pull request's
multimodal work moved separately from its text path.

That is also the one place a *forced* accelerator does not refuse. A request
carrying an image, on a runtime whose text path is verified and whose image
path is not, gets a note and ordinary decoding. The distinction is between a
configuration that cannot do what was asked — no runtime, no sidecar, no room,
all of which stop the start — and a *request* this configuration cannot
accelerate, where the very next text request runs on DFlash2 unchanged.
Refusing would also break the operation this product is mostly for: Krea
captions references and then writes a prompt, so an installation with text
verified and vision not — the expected state until phase 3 — would fail every
generation carrying a reference. Section 13 of the intent asks for one
validated mechanism per request, and that is this. It is reported rather than
silent: a warning in the log, a note on the report, and the status line naming
ordinary decoding.

Writing a text result always clears the vision one — in both directions, because a fresh verification
that never sent an image must not leave "vision verified" on screen. The record
carries the executable's size and mtime, and a record whose fingerprint no
longer matches is treated as absent, so dropping a different build into the
same directory does not inherit the previous one's proof.

The family lives under the same `runtime*` naming as every other, because it is
installed by the same staged-then-swapped mechanism — `stage_build`, `swap_in`
and `server_in` were named for it. It is excluded from `runtime_families` and
`detect` by its provenance marker, so a machine whose ordinary runtime is
missing cannot silently adopt an unmerged pull request as the runtime for every
model, every role and every mode.

There is no published archive to download. `dflash2-runtimes.json` describes
the two builds with a null URL and a null digest, and `download` refuses an
unpublished entry rather than guessing at one — there is no route through the
module that fetches bytes this repository does not name. The route that works
today is `adopt`: build the branch at the pinned commit, point Setup at the
directory, verify it.

### 28.7 The sidecar is its own transaction

A managed download is finished by a directory rename, which is why its failure
modes are boring. Adding a 3.86 GB draft to a bundle that exists and is in use
has no directory to rename, so `install_draft` does the smallest thing that
cannot half-succeed: stage and verify exactly as any other artifact,
`os.replace` into the bundle, and **only then** rewrite `installed.json`.

A crash before the rewrite leaves a bundle that does not know about a file,
which `installed` reads as a bundle with no sidecar — which is what it had a
minute earlier. A crash after it leaves a complete one. There is no ordering
that leaves a bundle claiming a draft it has not got, and a manifest write that
fails takes the file back out rather than leaving one.

`Installed.matches` deliberately does not look at the draft: an absent sidecar
is the normal state of a current bundle, and asking for it there would report
every ordinary install as superseded. `drafts()` is the separate question, and
it is false both for "no sidecar" and for "a sidecar the catalogue has moved
off" — the second being a bundle that would start DFlash2 against a draft
nobody tested with these weights.

The staging directory is `<id>~draft`, and `~` is a character `_ID` does not
allow. Two directories rather than one because `_prepare_staging` discards a
staging directory whose expectations have changed, and sharing one would have
fetching a 3.86 GB sidecar throw away nine tenths of an interrupted 22 GB
download.

### 28.8 What the numbers are keyed by

Section 17 of the intent asks for learned speed keyed by backbone, quantisation,
physical GPU, placement **and** accelerator, and forbids averaging a DFlash rate
with an ordinary one. `measurement_token` composes the last three onto the
placement token, omitting each suffix when it would say nothing — so ordinary
decoding on an unknown card is still `gpu`, exactly as it was, and every rate a
machine has already measured keeps answering.

`read_speculation` parses the drafted and accepted counters out of the log,
accepting both shapes llama.cpp has printed them in, and reports `known=False`
rather than zero when it recognises neither: *no drafted tokens were accepted*
and *this build does not report acceptance* are different news. Nothing about a
generation depends on it — parsing a log is the only way to get the figure from
another process, and a parser that failed loudly when a format moved would
break generation for a statistic.

### 28.9 Advertising an option is not accepting a value for it

Reported from a real machine within hours of the first build, and worth the
section because the mistake is easy to make twice.

`runtime_supports` asks whether `llama-server --help` lists a long option, and
that gate has been right for every flag this module added before now:
`--n-cpu-moe` either exists or it does not. `--spec-type` is a different shape.
It has existed since the speculative framework landed, so the gate says yes on
every build in the wild; *which types* it takes is an enumeration that has
grown release by release, and it is printed in the option's own usage line:

```
--spec-type none,draft-simple,draft-eagle3,draft-mtp,draft-dflash,draft-dspark,…
```

The value written here was `mtp`. llama.cpp's is `draft-mtp`. So b10621 printed
`error while handling argument "--spec-type": unknown speculative type: mtp`
and exited before it loaded a tensor — and because that happened inside
`_start_and_smoke_test`, the managed switch rolled back and told the user
*"Qwen 3.8 27B Abliterated — Medium was downloaded but would not start"*, about
a backbone that was perfectly fine.

Three things came out of it.

**The spelling.** Both constants are prefixed now, `draft-mtp` and
`draft-dflash`, and the docstring beside them says why the prefix is worth a
sentence.

**A second gate.** `runtime_accepts(flag, value)` asks whether the value
appears as a whole word anywhere in the help output, and both flag builders now
take an `accepts` predicate beside `supports`. The match is deliberately loose
rather than a parse of the usage block — llama.cpp has formatted that block
three ways and `draft-dflash` is distinctive enough that finding it anywhere
means the build knows it. A false negative costs an accelerator that would have
worked, and says so; a false positive costs one failed start, which is what the
third thing is for.

**The model stops paying for this extension's mistakes.** `read_failure` now
recognises `error while handling argument`, and `Runtime.client` responds to one
by dropping the accelerator and starting again — once — rather than by letting
the failure stand. The scoping is the careful part in two directions:

- Only flags on `OPTIONAL_FLAGS` — the ones this extension *chooses* to append
  — are treated this way. `--device` produces the identical message shape and
  is a symptom of a card that could not be enumerated, which is diagnosed above
  in far more useful terms; the existing tests for that caught the first
  version of this branch swallowing it, which is exactly what they are for.
- Once. A second argument error is a real failure, and retrying past it would
  hide whatever is actually wrong behind a loop.

The refused value goes into a session-scoped negative cache, so the next start
does not repeat the doomed attempt. Not persisted: relearning it costs one
failed start per session, and a file on disk claiming a runtime cannot do
something would outlive the runtime being replaced.

This is also why the DFlash2 capability record exists in the form it does. The
help text is evidence, and it is evidence about what a build *says*. Only a
real load of the real target answering a real question is evidence about what
it does.

### 28.10 What is not here

**No published DFlash2 archive.** The manifest entries carry the shape, the
commit, the CUDA version and the compute architectures, and null bytes. Filling
them in is building the branch, hashing the archive and editing one file; until
somebody does, the `adopt` route is the whole of it and the panel says so.

**No cross-device split.** llama.cpp exposes draft-device controls and v1 does
not use them. Target and draft go on one card or the plan is refused: splitting
them complicates the performance contract for a path this product does not
need.

**No Q8_0 tier.** It is about 29 GB, which leaves a 32 GB card too little for a
draft model, 8K of state, compute buffers and a projector. Q6_K is the highest
sensible managed weight and Q5_K_M is the recommended one, and promoting Q6
past it is a decision for the project's own prompt-quality corpus rather than
for a file size.

## 29. Three reports from one evening (27 August 2026)

Unrelated to each other except in having been found in the same session, and
recorded together because two of them are the same mistake in different
clothes: a control that reads a value from somewhere it has no business reading
it from.

### 29.1 New + Save renamed the character you had

Reported as *"I created a new character, tried to switch back to existing and
it wasn't an option."*

`save_character.click` was wired `inputs=[character, name, …]`, where
`character` is the **Talking to** drop-down, and `_save_character` passed that
first value to `CharacterStore.save` as `previous_name`. That parameter means
"the character this file is currently on disk as", and `save` acts on it:

```python
renaming = bool(previous_name) and previous_name != character.name
...
old.unlink(missing_ok=True)
```

So pressing New, typing a name and pressing Save renamed whichever character
was selected — moved its file, carried its picture across with it, and deleted
the original. The list then held one character where there had been two, and
the one the user started from was gone. Not a display bug: their file was
unlinked.

The drop-down says *who you are talking to*. It has never said *what the editor
is editing*, and the fix is to stop pretending it does. `editing` is a `State`
holding the name the editor is bound to — the empty string while a new
character is being written — and Save reads that and nothing else. Around it:

- `_editor_fields` is the single shape every handler touching the editor
  returns, so none of them can leave the name box, the sampling and the
  character being written to describing three different characters. A test
  asserts all five answer the same length, because a handler returning a
  different number of values is a panel that breaks on a button press.
- **New** resets the Advanced sampling with the rest of the editor. Leaving it
  alone had a new character silently inherit the settings — including the
  seed — of whichever one was selected when New was pressed.
- **Cancel** restores those boxes from the selected character, because they are
  also the *conversation's* per-message override and New had just cleared them.
- Creating over a name already taken is refused. Overwriting somebody's
  character silently is the same loss by a shorter road.
- Saving sets `editing` to the saved name, so a second Save edits rather than
  trying to create again.
- **↻ Refresh** re-reads the folder, and **Delete** lands on whatever is left
  rather than on nothing.

### 29.2 The path the panel already knew

Reported as *"Even though I chose to download the DFlash2 llama.cpp build, LLM
Studio doesn't seem to know its location."* — and the clarification is the
whole of it: the button pressed was *Download the draft model*.

Under one Advanced heading sat a download button for the **draft model**
(weights, in the backbone's bundle) and a path box for the **llama.cpp build**
(a program, in its own directory). Two installs, one heading, and a download
next to the wrong box. Pressing the download and then the button beside the
empty box produced *"Enter the path to the DFlash2 llama.cpp build"* — true,
unhelpful, and silent about the fact that the thing being asked for has no
download anywhere yet.

Three changes, and only one of them is code that does anything:

- The two are **numbered and separated on screen**, each with a sentence saying
  it is needed as well as the other and not instead of it.
- The runtime has a **Download button of its own**, wired to
  `mc_llm_dflash.download`. There is no published archive, so what it does
  today is say so and name the commit to build — which is the answer to the
  question that was actually being asked. A button that answers is worth more
  than no button at all.
- The **path is kept**. The box is filled from `mc_llm_dflash.installed()`, an
  empty box means "use the build you have" rather than an error, and adopting
  rewrites the box to where the build now *lives* — inside the data directory
  rather than wherever it was compiled — so pressing the button twice is a
  no-op instead of a second install of the same thing.

### 29.3 A seed of 7

`prompt_engine.options.DEFAULTS["seed"]` is `7`, and Prompt Studio's box opened
on it through `initial("seed", 7)`. That value is not a default anybody chose
for a user: it is what upstream's node self-tests use, picked so two runs come
out identical, which is the exact opposite of what a seed control is for. A
panel that opens on it hands every user a generator that repeats itself until
they notice the box.

So the seed is the one control in that panel that does not go through
`initial`: it reads `stored` directly and falls back to `RANDOM_SEED`, which
leaves a seed somebody actually chose still remembered and still winning.
MiniMax and Krea already opened on −1 and now say so with the constant rather
than a literal — the same reason the Conversation panel gives about its
Advanced accordion, that a second set of literals in the UI is how a panel
quietly stops matching the engine behind it.

Conversation was already right in the two places that matter: `Character.seed`
defaults to `RANDOM_SEED`, and the box does too. What it did not do was reset
that box when New was pressed, which is 29.1's bug wearing this one's clothes.

## 30. DFlash2 taken back out (27 August 2026)

Reported after one evening with it: *"DFlash mode is just not available for my
CUDA, please remove it and LIGHTNING FAST mode."*

It is worth recording as its own section rather than quietly reverting, because
the thing that was wrong with it was not a bug. Every mechanism in section 28
worked as designed: the runtime family installed apart, the capability record
refused to trust help text, the planner would not report a partial offload as
Lightning. What it could not do was run, on the machine it was built for,
because DFlash2 is llama.cpp pull request 27342 and that user's CUDA build is
not it — and no amount of correct refusal machinery is worth carrying for a
mechanism that never starts.

So the accelerator, the preset, the runtime family, the capability record, the
speculative sidecar, the full-residency planner and the two Setup rows are
gone: `mc_llm_dflash.py` and `dflash2-runtimes.json` deleted,
`accelerators.dflash2` out of the registry, `Speculator` and the draft out of
`mc_llm_managed_models`, and `Plan` down to the mechanism and the binary.

### 30.1 What stayed, and why it is not sentiment

**The two axes.** Acceleration and memory priority are still two settings and
not one switch. That was never a fact about DFlash2 — it is a fact about the
difference between *how a model decodes* and *who owns the card*, and MTP with
cooperative memory is as real a combination as DFlash2 with cooperative memory
ever was. It is still the one no preset offers and still reachable in one
dropdown.

**The value gate.** `runtime_accepts` and the argument-error retry came out of
section 29.3 and apply to `draft-mtp` exactly as they did to `draft-dflash`.

**The hybrid state arithmetic.** Qwen 3.8 interleaves Gated DeltaNet blocks with
periodic full attention whatever is decoding it, and a planner that charges
nothing for the recurrent half reports the model as cheaper than it is.

**The two-stage choice.** `accelerator_choice` still answers from files and
`accelerator_plan` still asks the binary, because the first is stable enough to
put in the warm identity and the second costs a `--help`.

### 30.2 The setting that would have become a lie

`llm_priority` had exactly one caller: the DFlash2 fit. Removing DFlash2 without
noticing would have left **Fast LLM** as a preset whose second half did nothing
at all — a control that says "this card's image residency may be released for
it" and never releases anything.

So `_make_room_for_the_llm` now runs on the ordinary placement path: under LLM
priority, and only then, it asks the broker for the configured placement's
deficit on the card that placement is going to. It sits in `Runtime.client`
before the negotiation rather than inside it, because `negotiate` promises to
move nothing and the estimator relies on that — what this does is find more
free VRAM than there would have been a moment ago and let the ordinary ladder
place against it.

`mc_broker.release_for_llm` is unchanged and is still the narrow door section
28.4 describes: one card, the deficit, re-measured, never a sweep.

### 30.3 What an upgraded installation is left holding

A `draft.gguf` inside any bundle whose sidecar was downloaded — about 3.9 GB,
now referenced by nothing. It is **not** deleted on upgrade: reading a manifest
is not a licence to remove four gigabytes of somebody's disk, and a bundle with
an unreferenced file in it is a bundle that works. `cleanup` sweeps the
`~draft` staging directory, which nothing writes any more; the installed file
is the user's to remove.

## 31. Five things after an evening in Conversation (27 August 2026)

Reported together, and they are five separate things: one is a resource leak,
one is a layout, two are the same complaint about regenerating, and one is a
thing the panel knew and would not say.

### 31.1 A server that outlived the WebUI

> *"If I kill the webui process, there tends to be llama-server.exe running on
> my system. Can these processes be closed on webui exit?"*

Yes, and this is the failure that costs the most: a resident model is several
gigabytes of VRAM that nothing on the machine will reclaim, and nothing tells
you it is still there. There was already a stray sweep — `release_strays`, run
when the extension loads — but sweeping on the way *in* only ever helps the next
session, and only if there is one.

Three doors, because a WebUI stops in three different ways and only the first of
them runs any Python of ours:

- **`on_script_unloaded`** — the host's own "the UI is going away" callback, in
  `scripts/model_chain.py`. `shutdown()` stops every runtime in the registry and
  then calls `release_strays()`, so a server whose `Popen` handle was lost to a
  reload is stopped as well as the ones still held.
- **`atexit` and the signals.** `stop_on_exit()` arms an `atexit` hook and
  chains `SIGTERM` and `SIGINT` — *chains*, so the previous handler still runs
  and Ctrl+C in the console still stops the WebUI the way it always did. It is
  armed from `_repair_launcher()`, which is to say the first time this extension
  is in a position to have started anything.
- **The job object**, for the case none of the above covers: an End Task, a
  crash, a kill -9. On Windows every server is created inside a job created with
  `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, and the kernel ends the job — and every
  process in it — when the last handle to it closes, which happens when the
  WebUI process dies however it dies. `_die_with_us` assigns each child as it is
  launched, from `_Launcher.Popen`, and fails quietly on anything that is not
  Windows or refuses the assignment, because a server that has to be stopped by
  one of the two doors above is still better than no server at all.

### 31.2 A header that scrolled away

> *"I would like the options bar to stay docked to the top of the screen in
> conversation mode."*

`position: sticky; top: 0` on `.mc-llm-chat-header`, with the surface's own
background painted behind it and a `z-index` above the transcript. It needs the
background stated: a sticky element with a transparent background has the
messages scrolling *through* it.

### 31.3 Regenerate, twice

*Superseded by §39: the icon became one button of a row every message carries,
nominated the same way; the ordinal rule below is now the row's.*

Two of the five were the same feature, and the second is the one that mattered.

> *"Add a regenerate icon directly next to the chat response in thread view."*

There is nowhere in a Gradio 4.40 `Chatbot` bubble to put a component, so the
icon is drawn in `javascript/llm_studio.js` and does exactly one thing: it
writes **which reply it is on** — counted down the transcript — into a hidden
`Textbox` and presses a hidden `Button`. `_regenerate_reply` turns that ordinal
into a message index through the same `positions` map a click on a bubble goes
through, and then calls `_regenerate`. The browser nominates and decides
nothing, which is the line that file stays on.

The ordinal is read **when the icon is tapped**, not when it was drawn. An
ordinal captured in a closure names the wrong message as soon as anything above
it is deleted, and for this button naming the wrong message means rewriting a
reply the reader did not point at. There is a node test that moves the bubbles
underneath the icon and then taps it.

This is also the one place in that file that reads the host's own DOM, because a
bubble carries no id of ours. The shapes Gradio 4 and the themes that reskin it
are known to use are tried in turn, and when none matches **no icon is drawn and
nothing else changes** — Regenerate is still on the sheet a tap on the bubble
opens. A theme this cannot read costs an icon, never an action.

### 31.4 What regenerating in the middle used to cost

> *"When I decide to regenerate a message that is mid threaded response, it
> should effectively create a branch. … If I go back to the original response, I
> expect the entire thread to load!"*

It did not, and the reason is one line:

```python
conversation.truncate_after(index)
message.add_version("")
```

Regenerating **deleted every message after the reply** and then added a version
to it. So `◀ 1/2 ▶` paged back to the original reply with the rest of the
conversation gone for ever — the versions were the only thing kept, and a
version is one string.

That is the shape of the bug, and it says what the fix has to be. The thing that
has to come back is *every message that followed*, and a list of strings on one
message cannot hold it. The store's own word for a conversation that diverges is
a **branch**, and `ChatStore.branch` already made one.

So `_regenerate` is now positional:

- **At the end of a thread**, where nothing follows, it appends a version and
  `◀ 2/3 ▶` pages between the attempts. Nothing is lost because there was
  nothing after it, and that is what makes it reversible.
- **Anywhere else**, it branches at the message *before* the reply — so the
  branch ends on the turn the reply was answering — writes the new reply there,
  and moves the panel onto it. The thread it came from keeps every word.

Index nought is included in "anywhere else", and it is the case that would have
been easiest to leave out: an opening reply has no turn before it, so the branch
starts empty. Still a branch, and still nothing lost, which is the whole point.

The two rules together are also what makes the pager safe from here on: versions
now only ever exist on a message with nothing after it.

Regenerate is the one streaming handler whose outputs carry the thread list and
the open thread, because it is the one that can change which thread the panel is
on — `_into_thread` prefixes every event `_stream` yields. A panel left pointing
at the thread it came from would apply the next action to the wrong
conversation.

### 31.5 A system prompt the panel would not show

> *"Please expose the current system prompt in the character view. … Let me see
> the default right in the character edit view so I can edit if I want."*

The character editor now shows the prompt **composed the way it will be sent**,
by calling `prompt_master.chat.prompt.system_text` — not a description of it and
not the template with the fields left in. It follows the name, the description
and the override as they are typed, so what a change does is visible before it
is saved.

**Edit this system prompt** copies what is showing into the override box, where
it becomes this character's own; emptying that box puts them back on the common
default. It will not overwrite an override somebody has already written, and
what it copies is what was *running* — the preview and the copy are the same
call, so the two cannot disagree.

The preview never raises into the panel: a character mid-edit is a character
that may not compose, and a stack trace where a prompt should be is worse than a
sentence saying so.

## 32. A prompt is edited where prompts are written (27 August 2026)

Two more after another evening, and the second one is the answer to a thing 31.2
did not actually fix.

### 32.1 Edit was two verbs wearing one word

> *"When I decide to edit a user submitted prompt in conversation mode, the edit
> view is messed up. It seems to hang."*

Underneath the symptom is a category error, and it is worth naming because the
symptom is only what it looked like from outside.

**A reply is text on the transcript.** Editing it means rewriting that text, and
an in-place editor is the right shape for that.

**One of your own messages is a prompt that was sent.** Editing it means sending
a different one — and the answer it already got is part of what is being
replaced. Rewriting the string in place produces a thread where you asked one
thing and were answered another, with no way to re-ask short of finding
*Send again from here* on a sheet.

The old editor treated both as the first thing: a second text box under the
transcript, with its own Save, borrowing the composer's space. So editing a
prompt left the panel showing an editor where the composer had been, and a
message changed but never re-asked. The rule that replaces it was given with the
report:

> *"If I want to edit a prompt, I should see it immediately in the user prompt
> field, where if I submit a prompt mid thread (where there are replies after)
> it should start a branch."*

So a message of yours is **taken back** — `_take_back`: lifted out of the thread
and into the composer, where it is an ordinary unsent message and Send is
already the thing that sends it. No new state, no second box, no third button.
The transcript and the composer never hold the same message at once, which is
the property that makes it legible: what is in the box is what will be sent, and
what is in the thread is what was.

Mid-thread, lifting it would destroy every reply that followed, so it happens
**in a branch** — the thread is copied up to the turn before the message, and
that copy is what gets edited. Section 31.4's rule, applied to the other half of
the transcript, for the same reason.

The branch is made when Edit is pressed rather than when Send is. The end state
is the same either way, and doing it early means the panel can *show* you that
you are in a new thread before you commit to anything, rather than moving the
ground after you press Send. It also means no state has to be carried between
the two presses, and stale state is what the first version of the character menu
lost people's files to.

Two edges worth stating:

- **The first message of all** has no turn before it, so the branch starts
  empty. Still a branch; the thread it came from is still whole.
- **A picture cannot come back.** The composer's attachment is a file on disk
  and a saved one is a data URL inside the thread. Rather than invent a
  temporary file for the rarest path here, it is said out loud — and in the
  branching case nothing is lost at all, because the thread it came from still
  has it.

Saving an edited **reply** now returns to the conversation rather than reopening
the action sheet over the message it just saved. The sheet covers the bottom of
the transcript; putting it back up after the work is done is the panel looking
stuck on a finished thing, which is the other half of what "hangs" described.

### 32.2 A message nobody ever answered

The same lift, applied automatically. A thread can end in one of your messages
with no reply: `_send` saves your message before the request goes out —
deliberately, so it survives the reply not arriving — and `_tidy` then removes
the empty bubble that was going to hold the answer. What is left is a question
nobody answered, and the only thing to do with it is ask again.

So `_unanswered` finds exactly that shape and `_open_thread` puts it back in the
composer. Guarded twice: never over a box with something in it (the message
stays in the thread, where Edit will still take it back later), and never one
carrying a picture.

### 32.3 The footer, and why 31.2 did not dock anything

> *"#3 from the last improvements did not work, the bar is not docked… The real
> problem is that in forge neo web ui, the FOOTER takes up real space on the
> page."*

Correct, and the diagnosis is the fix. `position: sticky` sticks an element
within its **scrolling ancestor**, and the conversation header's scrolling
ancestor is the workspace — a flex column of a fixed height, in which the header
is already `flex: 0 0 auto` and already stays put while the transcript scrolls
under it. The header was never the thing moving. *The page* was moving, and
taking the whole workspace with it.

The workspace is measured to end 16px above the bottom of the viewport, so
nothing below it should exist to scroll to. One thing does: the WebUI's footer,
which is outside anything this extension lays out and adds a strip below the
fold. The page then scrolls by the height of a row of links, and everything —
header included — goes up with it.

`model_chain_hide_footer`, on by default, takes it off the page. The shape is
the one the progress styling already uses and needs no endpoint and no Gradio
component: every registered option is dumped into the browser's global `opts`,
`llm_studio.js` reads it and writes `data-mc-footer="hidden"` on the root, and
`style.css` does the hiding. So it is one attribute, overridable by a theme or a
user stylesheet, nothing is removed from the DOM, and turning the setting off
puts the footer back on the next update rather than at the next reload.

It applies to every tab, which is stated in the setting rather than hidden: the
footer is one element on the page and there is no per-tab version of it.

The sticky rule stays. It does nothing in the ordinary layout and costs nothing,
and it is the correct behaviour for the case where the workspace itself is the
thing that scrolls — a window too short to lay out in, where `fit` publishes
nothing and `style.css` hands the page its scroll bar back.

### 32.4 One try/catch was one too few

Found while testing the above, and worth its own note because the failure was
silent. `wire()` ran all six features inside a single `try`, so the first one
throwing took the five after it with it — a tab with no reply icons, no
Ctrl+Enter and no fitted workspace, and one line in the console. The file's own
header promises the opposite: *"if an id is missing, the feature it drives is
skipped and the rest carry on."*

Each concern is now wired through `attempt(what, run)` with its own `try`, and a
node test breaks the first feature deliberately and asserts the icons are still
drawn.

## 33. Vision was a mode, and it should have been a capability (27 August 2026)

Local multimodal inference did not work, and the reason was not one function. It
was a lifecycle mistake repeated in three places, each of which was individually
defensible.

### 33.1 The three facts that had become one

There are three separate things to know about a multimodal backbone, and the old
code kept them in one variable:

| | |
| --- | --- |
| **declared** | the catalogue says this backbone has a projector |
| **present** | that projector is a file on this disk |
| **loaded** | the running llama-server was started with `--mmproj` |

Conflating them produced two bugs pointing in opposite directions.

*The selection bug.* The ordinary model chooser records a model with no
projector — correctly, because a filename does not prove which weights a
projector was made for — and clears `mmproj` doing it. Recognising the path as a
managed bundle afterwards restored the source, the id and the hidden profile,
and not the projector. What that left was a state file which knew a managed
multimodal backbone was selected and reported that it had no eyes: *declared*
was true, and the only record of it had been erased. `follow_path` now restores
the association with the profile, and the switch path records the declared path
rather than the present file, because a bundle whose projector has been deleted
still has one declared for it and that is what a repair works from.

*The lifecycle bug.* `Runtime.client` read the current request's `needs_vision`
as a complete description of the server that ought to be running:

```python
projector = configuration.mmproj if needs_vision else None
```

So `needs_vision=False` did not mean "no upgrade required". It meant "restart
without the projector". A conversation with pictures in it thrashed:

```
    text  ->  text server
    image ->  restart with the projector
    text  ->  restart without it
    image ->  restart with it again
```

Every one of those restarts costs a model load, a CUDA context, a VRAM
re-placement and llama.cpp's prompt cache — which is the whole conversation
re-evaluated from the first token before a single character appears.

### 33.2 Capability, and it only moves upward

The runtime now records what the *process* was started with, in `_projector`,
beside the identity that records what the *user* chose. A request asks for the
capability it needs rather than for the server it imagines:

```
    OFF  ->  TEXT_ONLY  ->  VISION_LOADED
```

`_wanted_projector` is the whole rule. A picture names the compatible projector.
Anything else inherits whatever the running process already holds, because
vision capability is a superset of text capability and a superset satisfies the
subset. There is no path by which an ordinary request moves the state back.

Two things had to follow it or the fix would have been undone elsewhere:

- **`_outgrown` previews with the projector accounted for.** A vision-loaded
  server is holding over a gigabyte, so a placement previewed *without* it looks
  roomier — and "it now fits better" is a restart. That would have reintroduced
  the thrash through the placement path instead of the capability path.
- **`_restart_in_system_ram` carries the loaded projector, not the configured
  one.** It is a relocation of the server that is running, so it has to come
  back with the capability it went away with. Starting from
  `configuration.mmproj` would have given a text-only server a projector in
  system RAM to satisfy nothing; starting from `None` would have taken vision
  away from a conversation that was mid-picture.

Stickiness ends where the process does: Unload, a model or device change, a
broker eviction, a crash, or shutdown. It is per runtime, so one server
acquiring a projector leaves every other server's process, placement and prompt
cache untouched.

### 33.3 Repair happens before the lock, not inside it

`mc_llm_vision` is the new module, and it is small on purpose: it answers "which
file" and leaves "is it loaded" to the runtime. When a managed bundle's
projector is missing, the first image request downloads the exact catalogue
artifact — same revision, same SHA-256, through the same verified downloader —
and records it, without anybody being asked to go and find a file.

`repair_projector` is deliberately not `download()`. That call is a whole-bundle
transaction: stage everything, verify everything, rename a finished directory
over the installed one. Re-running it to obtain one missing sidecar would
re-verify, and possibly re-fetch, seventeen gigabytes of weights that are
already on the disk and quite possibly mmapped by a server that is answering
requests. So one artifact is staged, verified and `os.replace`d in beside
weights nothing touched, and its own staging directory is separate so an
automatic repair cannot discard somebody's paused model download.

It runs *before* `Runtime._lock` is taken. A gigabyte over somebody's connection
must not hold the process lock of a llama-server that is answering other
requests perfectly well — and nothing is stopped at that point either, so a
repair that cannot be completed leaves a running text server running rather than
destroying a usable text model over an optional upgrade. The run's cancellation
is passed down, so Stop stops the transfer and what has arrived is kept.

### 33.4 What "OpenAI-compatible" does not mean

llama.cpp speaks an OpenAI-compatible chat schema. Those words describe the
shape of a JSON body; they authorise nothing. `prompt_master/inference/
local_only.py` turns that from a comment into two checks:

- **The endpoint is loopback or it is refused** — at construction, which is the
  last moment before a prompt, a character card, a Creative brief or Spatial
  data can be attached to it. There is no setting anywhere in these paths that
  can redirect inference at a host, public or private, and no fallback to a
  hosted API on any failure.
- **Images are embedded or they are refused** — llama.cpp will fetch a remote
  `image_url` if it is given one, which would make the *server* perform a
  data-dependent network request. Every caller in this project already builds a
  `data:` URI; the guard is at the point of transmission so that stays true of
  the sixth caller as well as the five that exist.

The only thing that reaches the network is provisioning: a model, a projector, a
runtime binary. With those on disk, pulling the network cable changes nothing
about inference.

### 33.5 What the tests assert

Mostly process identity and counts, because a test that only checked each
request eventually succeeded would have passed against the broken lifecycle. A
mixed session of `text, text, image, text, text, image, text` has to produce
exactly one start and exactly one capability upgrade, and the process object has
to be the same one across every turn after it. Two runtimes are driven side by
side and the second one's process identity is asserted unchanged while the first
upgrades.

The provisioning validator does the half that mocks cannot: it starts the real
llama-server the install has just downloaded, proves the text probe loaded no
projector, upgrades once for an embedded image, and then requires the *same
process* to answer a text follow-up. Upstream multimodal regressions have
shipped in builds where the request schema and the projector configuration were
both correct, and only a real binary can catch that.

### 33.6 The picture never got past Gradio (27 August 2026)

Reported after the above shipped: attaching an image to a conversation still
produced a text-only reply, and the console carried three copies of

```
File "gradio/components/image.py", line 197, in preprocess
File "gradio/image_utils.py", line 30, in format_image
    path = processing_utils.save_pil_to_cache(im, cache_dir=cache_dir, name=name, format=format)
TypeError: save_pil_to_file() got an unexpected keyword argument 'name'
```

Nothing in this extension appears in that traceback, and nothing in it needed
to. Gradio 4.40's `format_image` preprocesses a `type="filepath"` image by
calling `processing_utils.save_pil_to_cache(im, cache_dir=…, name=…, format=…)`.
The WebUI replaces that function — `modules/ui_tempdir`, so that saved images
carry their PNG info — with one whose signature is
`(pil_image, cache_dir=None, format="png")`. It predates the `name` parameter.

So *every* `gr.Image(type="filepath")` input in this host raises inside
`preprocess_data`, before any handler runs. The four image inputs LLM
Studio owns — the Conversation attachment, Prompt Studio's start frame,
MiniMax's reference frame and Krea's four reference slots — were all of them
that kind, which is the whole of "vision does not work" as a user experiences
it. The llama-server log for the reported session confirms it from the other
end: two text prompts, 290 and 377 tokens, no projector, no image.

The fix is not to patch the host. `format_image` returns the decoded image
immediately for `type="pil"` and never reaches the replaced function, so the
four inputs ask for the picture instead of a path. That is also the better
answer independent of the bug: one decode rather than a second copy of
somebody's photograph written into a cache and read straight back, and the
bytes never touch the disk on the way to a local model.

Output is unaffected and was never broken — `save_image`, which postprocesses a
component's value, does not pass `name`.

What it costs is the filename. Gradio consumes the upload's original name
inside its own decode (`im.convert(self.image_mode)` returns a new image, and
`PIL` does not carry `filename` across that), so a handler receiving a picture
receives no name for it. `ui.picked_name` answers `"attached image"` there
rather than an empty string, because empty would take the `*[…]*` marker out of
the transcript and leave nothing on screen to say a picture had been attached
at all. A path still contributes its basename, and never the path itself.

`ui.data_url` now takes either shape, `prompt_master.imaging.preprocess.encode`
is the half that works on an already-decoded picture, and Krea's `Reference`
grew a `picture` field beside `path` so a slot can carry either without the
numbering contract in §4 knowing which. A test asserts no image input in the
extension asks Gradio for a filepath again, and a second one asserts the inputs
still exist — because deleting them is the other way to make the first pass.

## 34. Six things about pictures and chrome (27 August 2026)

### 34.1 A conversation could not keep its pictures

A chat carried its attachments inside itself: the JPEG the model was shown,
base64-encoded, in the same JSON file as the words. Durable, and honest — the
file held exactly what was sent — and wrong in three ways that only appear once
somebody uses it for a week.

*It could not be shown.* The transcript is re-sent to the browser on every token
of a reply, so a picture inside a message is re-sent on every token: a hundred
and fifty kilobytes per chunk, per image. Which is why the transcript only ever
rendered `*[frame.png]*` — a line of italic text where a photograph had been.
Reported as a screenshot of exactly that, a week later, with the reply
underneath about something the reader could no longer see.

*It could not be found.* A picture inside a JSON file is not a picture on a
disk. No folder, nothing to look through, nothing to delete without editing a
conversation by hand.

*It could not be shared between turns.* The same picture attached twice was
stored twice; a thread branched five times was six copies.

So `mc_llm_attachments` puts the bytes on disk and the conversation keeps a
path:

```
<LLM data root>/chat-images/<character>/<content hash>.jpg
```

Content-addressed inside the character's folder. Storing the same picture twice
finds the file already there and writes nothing, a branch shares its parent's
pictures, and an edit that re-attaches the same photograph is a no-op — the name
*is* the hash, so all three fall out of one rule rather than three checks.

The transcript then shows the picture through the host's own `file=` route,
which costs a path per token instead of a photograph. That route needs the file
to be allow-listed; the WebUI launches with its data directory already on
Gradio's list and the LLM data root is inside it, so most installations need
nothing — and where they do, `modules.ui_tempdir.register_tmp_file` is the
host's own answer to the question and is what gets called, memoised, because
`markup()` runs once per message per token.

`Message` grew `image_path` beside `image`, and writes one or the other and
never both — writing the inline copy beside the path would keep every migrated
chat exactly as large as it was, which is the thing moving them out was for.
Chats written before the folder existed are migrated when they are opened,
once, in `_load`, rather than by a script somebody has to know to run. A picture
that cannot be decoded is left exactly where it is: losing an attachment to a
tidying-up would be far worse than a chat that goes on carrying one.

Nothing deletes. A picture is reachable from several threads and from several
branches of one thread, so no thread can know it is the last one holding it. The
folder is the user's, and being able to find and delete these by hand is what it
was asked for.

### 34.2 The attach control was a panel

Pressing the paperclip opened a full-width drop target above the composer:
a panel's worth of empty dashed border to say "no picture yet", on the one
surface in this mode that must never grow. Reported with a screenshot of the
empty gallery stretched across the window.

The picker was always one tap away inside that target, so the paperclip now
forwards its press to the component's own file input —
`javascript/llm_studio.js`, the same place the per-reply regenerate icon lives —
and the component is a 4.5em chip inside the composer row, not in the layout at
all until there is a picture in it. Python still handles the press as well: it
makes the chip visible and says whether the model running can be shown a picture
at all, so a browser where the script did not run has a target to click rather
than nothing.

`sources=["upload"]` and not the default three. With more than one source Gradio
draws a chooser and the file input is not in the DOM until somebody has picked
"upload", which would make the paperclip do nothing.

### 34.3 Scrolling past the bottom of the content

Hiding the WebUI's footer (§32.3) took away the links and left the room they
were in. The page still scrolled, now into blank space.

`fitOne` measures from the top of the workspace to the bottom of the window,
which is right only if nothing sits below the workspace — and something always
does: the container's own bottom padding, and whatever the host puts after the
tab. No list of selectors can be relied on to find every element that could be
responsible, and hunting for them is how this kind of fix breaks under the next
theme.

So none is used. What is measured is the *result*: after the height is applied,
if `documentElement.scrollHeight` still exceeds `clientHeight`, the workspace
gives back exactly that much. Reading `scrollHeight` forces the layout that was
just invalidated, which is the point — the correction is against what the
browser did, not against what the script expected it to do. It converges because
it only ever shrinks and because `documentTop` is scroll-invariant, and it stops
at the floor the layout needs, where the honest outcome is that there is not
enough window and the page keeps its scroll bar.

### 34.4 Three destinations behind a menu

Threads, Character and You were entries in a menu the `☰` opened. A menu whose
entire contents are three destinations is a tap in front of each of them, and
they are the three this mode is navigated by, so they are buttons on the header
now. The answer to a narrow display is `flex-wrap: wrap` — a second line of
chips, which is a smaller loss than a hidden one.

### 34.5 One button, one behaviour

`☰` opened LLM Studio's workspace chooser everywhere except Conversation, where
it opened a menu of Conversation's own. Same glyph, same corner, two meanings.
Conversation's menu is gone, so the button does what it does everywhere else:
the panel's own handler puts its surfaces away and the shell's second handler on
the same button opens the chooser.

The shell's sheets also moved to the left on a wide display. They were anchored
`left: auto` — the far corner from the control that had just been pressed, which
on a 27-inch monitor is most of a screen away from where the eye already is.

### 34.6 Edit had become a second Branch

Editing one of your own messages *took it back*: lifted it out of the thread and
into the composer, where Send would ask it again. Mid-thread that would have
destroyed the replies after it, so it branched first — which meant Edit and
Branch did the same thing, one button apart.

Edit now edits. The words in the thread change, the thread stays where it is,
and the replies stay under it. That the conversation's meaning changes is the
feature and not a side effect: a thread where you asked about the sky, were told
"blue", and then made the question about the sun is a thread you can go on to
ask about. The file is the only record there is, and what it says is what was
said.

Both roles go through one path now, so `SELECTION_ORDER` grew `edit_image` and
the editor gained a picture chip of its own — a message that was sent with a
picture is edited as a whole, so the picture has to be changeable and removable
where the words are. The chip is filled from the message's stored path; the one
case where it is *not* the message's picture is a chat too broken to have been
migrated, and `_commit_edit` checks for that rather than reading an empty chip
as "the user took the picture away".

`_take_back` is gone. `_unanswered` — a message that never got a reply going
back into the composer when the thread is opened — is a different feature that
happened to share it, and is unchanged.

## 35. Three corrections (27 August 2026)

### 35.1 The header stacked instead of filling the bar

Putting Threads, Character and You on the conversation header (§34.4) came with
`flex-wrap: wrap`, on the reasoning that a narrow display should get a second
line rather than a menu. What it produced on a *wide* one was three lines: the
menu button alone, then the heading, then the chips — three rows of chrome above
a conversation, on the page whose entire layout is about not wasting vertical
space.

Gradio gives a block `width: 100%`. In a wrapping flex row that is the heading's
hypothetical main size, so it takes a line to itself and pushes everything
around it onto lines of their own; items are only shrunk below their base size
when the row does not wrap. `flex-wrap: nowrap` puts them back on one row and
the heading — `flex: 1 1 auto; min-width: 0`, both lines truncating — is the one
thing there that can lose width without losing meaning. The chips and the menu
are pinned `flex: 0 0 auto; width: auto`, because a button squeezed to an
ellipsis is a button nobody can identify.

### 35.2 The footer that was actually left, and the space that was not there

§34.3 measured the page's residual scroll overflow and gave it back from the
workspace, on the theory that a strip left behind by a hidden footer could be
found by its effect rather than by a selector.

It found the wrong thing. This page's scroll overflow is not all this
extension's — the host's own layout has some — so what the workspace gave back
was somebody else's, and the result was a band of empty space *above* the strip
it was trying to remove, with the page still scrolling. Reported as "it seems
your fix added space instead of removed it".

The correction is gone. A measurement that cannot tell whose overflow it is
measuring should not be acting on it.

The strip itself turned out to be nameable after all. It is
`footer.rc-footer` — LobeTheme's own footer, several levels down inside its
layout, so `.gradio-container > footer` never reached it: the WebUI's `#footer`
went, and a 32px `section.rc-footer-bottom` stayed. The rule is a descendant
selector on the tag now rather than a list of theme class names, and the safety
argument is unchanged and stronger than guessing: the element is a `footer`,
whoever drew it, and nothing this extension builds is one.

### 35.3 Two speakers, one grey column

"It gets difficult to track my reply vs a response when the messages get long."
Two answers, because in a long thread one is not enough.

**A face beside each message.** Gradio's Chatbot takes `avatar_images` as
`(user, bot)` and already draws the first on the right of your messages and the
second on the left of the replies — which is exactly where they were asked for.
A character's picture lives beside its file as `<name>.png`, which is where
oobabooga keeps one and where importing a `.png` card already wrote it; the
vendored store had `avatar_for`/`set_avatar` all along and nothing had ever used
them. Yours lives beside the persona it belongs to. Both pickers are `type="pil"`
for the host reason in §33.6, so `set_avatar` learned to take a decoded picture
as well as a path.

`avatar_images` is resolved through `Blocks.serve_static_file`, which passes a
dict straight through and, for a bare path, copies the file into Gradio's cache
first. The dict form is used for both: one code path for the initial build and
for a later change of face, and nothing is copied out of the folder the user can
edit.

Whoever has not chosen a picture gets a drawn one — a letter on a disc, with the
hue from a hash of the name. A face on one side and a gap on the other is worse
than either, because the gap reads as a message that failed to load. Drawn
rather than shipped: a checked-in PNG is a binary in a repository of text, and
one that would have to be two to sit honestly on either theme.

The colour needed one more rule. Name-derived hues are well spread over three
hundred and sixty degrees and still land next to each other often enough to
matter when there are only two on screen — "Ada" and "Chatbot" hash three
degrees apart, which on a dark theme is the same red twice. So the other side of
a conversation is turned half a circle by construction, and the two can never
collide whatever the names happen to be.

**An edge on the bubble**, for a reader who has scrolled past the face or whose
thread is one long reply: two pixels of the host's accent on the side each
message is aligned to. An edge and not a wash — a background strong enough to
separate two speakers on a dark theme is strong enough to be the loudest thing
on a page whose job is to be read.

## 36. One server for the installation, and a report a newer build hides (13 September 2026)

Two findings from one log, in which a 24 GB card ended up 23.7 GB full for a
single 15.6 GB language model, and the console had said "0.1 GB VRAM" about
the first copy of it.

### 36.1 The registry filed the singleton once and never moved it

Every request path -- a conversation reply, a MiniMax job, the Krea writer --
resolves its server through `RuntimeRegistry.for_role`. LLM Studio's Load and
Unload buttons and a backbone switch drive the module singleton directly. The
two agreed for as long as the installation's identity did not change: the
registry adopted the singleton for the shared identity the first time anybody
asked, and filed it under that identity.

Then the identity changed -- a backbone switch, a device change in Setup -- and
the entry did not move. The next request for the new identity found the
singleton "already held" under the old one, built a second `Runtime` for the
new one, and started a second llama-server on the same settings. In system RAM
the second mapping cost nothing, because the operating system shares the pages
and `_admit_host_ram` said so in as many words. On a card, two processes are
two copies of the weights. The log has Load starting the installation's server
on the 3090 and the MiniMax request forty seconds later starting another one on
the same card, and both being stopped by Unload.

`_instance` now re-files the singleton under the installation's current
identity when the installation has moved, dropping the entry that filed it
under the superseded one, and the singleton keeps its register key across the
move so a process declared under one key is retired under the same one.
`Runtime.configuration()` also answers for the installation rather than for a
role that once shared the singleton: a role split with settings that happened
to equal the installation's keeps its settings and gets a server of its own at
its next request. The tests reproduce the log's sequence -- resolve, change the
installation, resolve again -- and failed before the change.

### 36.2 A sliver is as suspect as a zero

The residency a start records is the difference of two free-VRAM readings
taken either side of it. A zero was already retried, because the health
endpoint answers before the driver's figure catches up (§4h of the memory
document). The same failure took a second shape in this log: an "all layers on
the GPU" start of a 15.6 GB model measured 0.1 GB -- the CUDA context and
nothing else -- and was believed at once, because a tenth of a gigabyte is not
zero. Forty seconds later the next start read the card as still having 22.7 GB
free and placed against it.

Below a quarter of the weights the placement sends to the card
(`RESIDENCY_PLAUSIBLE_FRACTION`), a reading is now treated as a zero was:
asked again, briefly, before it is written down. A card that genuinely took a
quarter reads the same after the wait and is then believed, and the shortfall
warning is about a measurement rather than a guess.

### 36.3 The report was there to be read, and the build had hidden it

llama.cpp's own report outranks a reading the driver has not caught up with:
when the difference is a sliver and the load report names gigabytes of weights
and cache on the card, the report's figure is what reaches the register, and
the console says which was used.

The report has to be written to be read. A 2026 build maps the library's
informational lines -- offloaded layers, per-device buffer sizes, what the
loader saw free -- to its *trace* verbosity, one above the level the server
starts at (`common_get_verbosity` returns `LOG_LEVEL_TRACE` for
`GGML_LOG_LEVEL_INFO`), so on such a build every start ended "llama.cpp wrote
no load report this run". The start now passes `--log-verbosity 4` when the
build's own help text names the scale on which four means trace. An older
build spells the same flag on a different scale, where four would mean every
request body in the log, and is left exactly alone. The loader's newer
`using device ... MiB free` line is read as well, because it is the one reading
from inside the process that did the allocating.

## 37. Intel Arc through SYCL (13 September 2026)

A design intent for an Intel Arc target arrived with the log above: one
central Intel/SYCL device, selectable for the installation and each of the
three roles, with the memory model stated up front and the vendored tree left
byte-identical. What follows is the shape it took and the decisions inside it;
`README.md` carries the behaviour.

### 37.1 Two resources, modelled apart

The execution resource is the Intel GPU. The broker's execution-domain
vocabulary gained a fourth kind, `EXEC_SYCL`, whose whole truth table is: a
SYCL workload conflicts with another SYCL workload on the same ordinal, with an
unnamed one conservatively, and with nothing else. An image generation on the
3090 and a conversation on the Arc run at the same time; two Arc requests take
turns. `CUDA0` and `SYCL0` are different namespaces, so the ordinal lives in
the domain's `card` field only as "which one" and is never compared across
kinds.

The memory resource is system RAM. This is the part the design intent calls
the most important, and it is carried by one flag on the placement --
`Placement.uma` -- read by everything that turns "on the GPU" into a VRAM
figure. A UMA placement declares nothing to the VRAM register, reads no card's
free memory, keys its measured speed under `uma` rather than `gpu`, and reports
itself in the memory's own words. Its weights are charged in full by
`host_ram_demand`, which is what lets the image side's host-RAM floor rule stop
an idle Intel server exactly as it stops an idle processor one, and what keeps
`_make_room_for_the_llm` -- LLM priority's one authority over image residency
-- from ever firing for it: there is no card to make room on.

### 37.2 The budget, and why it is a refusal

`mc_llm_sycl.Budget` keeps the three numbers apart: the OS shared-GPU limit,
available host RAM, and what is safe -- the smaller of what remains under the
limit once this extension's own Intel servers are counted and what host RAM
has above the reserve. Placement is admitted against the third alone. The
limit is read from the DirectX adapter records under
`HKLM\SOFTWARE\Microsoft\DirectX`, which carry the same `SharedSystemMemory`
figure Task Manager shows, and never from WMI's `AdapterRAM`, which is the 2 GB
field the design intent names as the number that must not become a ceiling.
An unreadable limit is reported as unknown and the budget falls back to host
RAM alone; an unreadable host admits everything and says the check could not
be made, for the reason every other unanswerable memory question here
proceeds rather than refuses.

`_negotiate_uma` has two rungs where the CUDA ladder has six, because the
others do not apply: moving layers or experts "off the device" moves them from
one part of system RAM to another and frees nothing. Warm caches give ground,
then the context down to its floor, and below that the placement does not fit.
That is a refusal, in the sentence the design intent asks for, rather than the
CUDA ladder's last rung -- run from system RAM instead -- because system RAM is
where this placement already was. A selected Intel target never quietly becomes
something else, which is also why a build that cannot enumerate the device at
start time is a failure rather than the launcher's usual recovery of dropping
the selection and starting on the processor.

### 37.3 Identity, old files, and the collision that a test caught

`compute_backend` joined `STATE_FIELDS`, written by `record` for every device
and resolved by `mc_llm_sycl.resolve_backend` when absent: `none` or CPU mode
is the processor, a `SYCL` token or a SYCL runtime family is SYCL, everything
else is CUDA. `Config.uses_cuda_compute` is now `backend == "cuda"`, which is
exactly what it used to compute for every file written before the field
existed and differs only for the new one.

The menu token is `sycl:0`, and the first test written against it caught the
vendored resolver answering `gpu:0` with the Arc on a machine with no NVIDIA
card, because the Arc carries `0` and `gpu` like the first CUDA card does.
`device_for_token` now answers every token that is not Intel's from the devices
that are not Intel, and `preferred_device` never answers with the Arc -- a
machine with Intel graphics and no NVIDIA card keeps defaulting to the
processor.

### 37.4 Provisioning without touching the vendored manifest

`mc_llm_runtime_components.py` pins the SYCL archive from the same `b10621`
release every other family comes from, verified against the archive itself
(119,290,141 bytes, `llama-server.exe` beside `ggml-sycl.dll` and the oneAPI
runtime DLLs), and answers "which archives does this device need" by backend:
one for SYCL, the vendored pair for CUDA. `runtime_directory` gives it a
directory of its own beside the CUDA and CPU families, and `record` runs the
chosen build with `--list-devices` and refuses to write `SYCL0` beside a build
that cannot see it.

### 37.5 Found on the way

Two things the Intel path made visible. A processor placement's start and
ready lines printed the image card's free VRAM and a "VRAM" figure read off
it -- from the log, "5.8 GB VRAM" for a server holding none, taken while the
image model happened to be loading; only a CUDA placement reads a card now,
and the other two name the memory they are actually going into. And the Setup
menu built its current value as `mode:index`, which Mixed Minimum shares with
Aggressive, so a Minimum installation showed as Aggressive; the menu now asks
the same question `configured_device` already answered.

## 38. Six minutes of nothing, and a cache charged at twice its width (13 September 2026)

The Intel target from §37 ran on the machine it was written for. Two things
came back from that first run: a start that sat still for six minutes, and a
generation speed that was not what the user expected. One is a defect in what
this extension says; the other is arithmetic, and a third thing turned up
underneath it that had been costing the NVIDIA card as well.

### 38.1 The hang is a compiler, and it is llama.cpp's

`llama-server.log`, with `--log-verbosity 4` finally making the load report
visible (§36.3):

```
0.26.854.644 cmn common_init_: warming up the model with an empty run - please wait ...
6.13.590.338 srv    load_model: initializing, n_slots = 6, n_ctx_slot = 8192
```

Five minutes and forty-seven seconds, in `common_init_`'s warm-up: a single
forward pass over an empty batch. The same server then ran that pass in 106 ms
once it was up — a factor of three thousand between the first and the second.
Nothing else in the start comes close: the tensor copy of 16 GB took 10.5 s and
the 9.4 GB key/value allocation 7.6 s, both separately timed in the same log.

A factor of three thousand on identical work is a compiler. llama.cpp says so
itself, under Known Issues in `docs/backend/SYCL.md`: *"Missed the AOT
(Ahead-of-Time) in building. Bad: The startup is slow (JIT) in first time, but
subsequent performance is unaffected."* The official Windows SYCL release ships
SPIR-V, and the graphics driver turns it into this device's instructions the
first time a build runs.

The extension contributed 0.1 s of the 6 min 14 s. What it contributed to the
*experience* was the whole of it: a progress caption reading "Starting Gemma 4
26B-A4B Balanced… — 0.0%" and a console that had said nothing since the launch
line. So the fix is the sentence rather than the seconds. `FIRST_START_SLOW` is
said before the wait, `COMPILING` goes on the progress caption of both routes
that can trigger one, and `_report_start_time` prints the elapsed figure above
`SYCL_SLOW_START_SECONDS` together with the one thing that would settle whether
it recurs: the next start's figure.

One thing was already right and is worth recording, because getting it wrong
would have turned this into a failure rather than a wait. §37 gave a SYCL start
the processor's `CPU_READY_TIMEOUT` of 1200 s rather than `GPU_READY_TIMEOUT`
of 180 s, on the reasoning that unified memory loads at system-RAM speed. With
the card's timeout this start would have been abandoned at three minutes.

**What was rejected.** `SYCL_CACHE_PERSISTENT=1` does skip the JIT on later
starts. The same document asks projects not to set it: the cache is keyed
loosely enough that a changed binary mixes new and old code and crashes, "it
has brought more failed cases", and — in as many words — *"We find some AI will
tell user this cmd to speed up SYCL backend."* A test walks every `mc_*.py` for
a string literal equal to that name, comparing for equality so the paragraph
explaining the refusal is still allowed to mention it.

### 38.2 The speed is the memory bus, and it is shared

Same machine, same backbone, same quantisation:

| Placement | Prompt | Generation |
| --- | --- | --- |
| Processor | 45 tok/s | 8.9 – 9.4 |
| Intel Arc via SYCL | 64.5 tok/s | 9.41 |

Prompt processing gained 43%; generation gained nothing. That is the expected
shape and not a fault in the placement — the log confirms the placement was
exactly what was asked for: `offloaded 31/31 layers to GPU`, `SYCL0 model
buffer size = 16002.91 MiB`, `graph splits = 2`, flash attention resolved on.

Generating one token reads the active weights once. For a 26B-A4B at 5.32 bits
a weight that is about 2.7 GB, and 2.7 GB at 9.41 tokens a second is 25 GB/s.
The processor measures the same 25 GB/s, because an integrated GPU and the
cores are behind one memory controller: the work moved, the bus did not. Prompt
processing multiplies 492 tokens at once, which is arithmetic rather than
traffic, and that is the half the GPU can win.

So the honest framing for the Intel target is the one the design intent gave
it: not the fast option, the option that leaves the NVIDIA card alone. The
card is where speed lives, and §36.1 is what makes the card worth using again.

### 38.3 Twenty-five blocks of thirty, charged at twice their width

The ready line said 35.3 GB of shared system memory. llama.cpp allocated
26.0 GB — 16002 MiB of weights, 10560 MiB of cache, 112 MiB of compute. The
9 GB of daylight is one reading error, and it predates every part of §37.

Gemma 4 holds two attention shapes. Its five dense blocks carry two key/value
heads at 512 wide; its twenty-five sliding-window blocks carry eight at 256.
`llama_hparams::n_embd_head_k` picks between them per block —
`is_swa(il) ? n_embd_head_k_swa : n_embd_head_k_full` — and llama.cpp prints
the result at load: `n_embd_k_gqa = [2048, 2048, 2048, 2048, 2048, 1024, ...]`.

`mc_gguf.key_lengths` read `attention.key_length` and spread it across every
block, never reading `attention.key_length_swa`. Twenty-five blocks of thirty
were therefore charged at twice their true width, which is why the estimator
panel read **430,080 bytes** a token where the truth is 225,280, and 3.3 GB of
cache where llama.cpp allocates 1.7 GB.

What that cost was capacity, not caution, and it was costing the 3090 too. The
over-estimate is subtracted from the same budget the warm prompt caches are
bought out of, so on 22.7 GB of card it reduced six caches to one — where the
true figure fits three — and every mode that shares a cache then re-reads the
others' prompts.

`swa_blocks` reads `attention.sliding_window_pattern`, and `_windowed` places
the narrow width on the blocks it names. Only the unambiguous form is honoured:
a bool array with one entry per block. The same key is also written as a scalar
*stride*, and a stride means different blocks depending on whether the
architecture counts its dense one first — `set_swa_pattern` takes a
`dense_first` flag for exactly that and nothing in the header says which way
round it is. Anything that is not one entry per block is read as no answer, and
every width stays what it was, which is also what a file carrying no
sliding-window keys gets (llama.cpp defaults them to the dense widths the same
way).

The tests are checked against the load rather than against the sum: 1760 MiB a
sequence, and 960 + 9600 MiB at the six sequences that run actually used.

### 38.4 Where the shared memory went, for anyone reading the same log

Not a defect, but worth writing down, because two settings dominate the figure
and both are the user's. `--swa-full` holds the sliding-window layers at the
full context instead of `GGML_PAD(min(n_ctx, n_swa + n_ubatch), 256)` — 8192
cells instead of 1536 here, a factor of 5.3 across twenty-five of thirty
blocks. Warm prompt caches multiply all of it. At 8,192 tokens on this backbone:

| Warm prompt caches | `--swa-full` | Key/value cache |
| --- | --- | --- |
| Six | on | 10.3 GB |
| Six | off | 2.7 GB |
| One | on | 1.7 GB |
| One | off | 0.45 GB |

Neither is changed here. `--swa-full` was chosen in §26.2 for prompt reuse and
the cache count is a setting somebody picked; what was missing was the
arithmetic to choose between them, and §38.3 is that.

## 39. The sheet goes: a row of buttons in the bubble (8 October 2026)

> *"All of the options should appear in a row below when i tap, as buttons with
> icons that represent the actions … the same for prompts i submitted. No more
> flyout box in LLM Studio to see message options, make it appear in the cell as
> a row of buttons that toggles when i tap the message in the cell."*

### 39.1 What a tap does now

A tap on a message reveals one row of icon buttons under its words, inside the
bubble; the next tap on it, a tap on another message, Escape, or a press
anywhere else puts it away, and Enter or Space from the keyboard opens it (the
bubble has `tabindex="0"` and `aria-expanded`). The sheet of §19.2 is gone from
`mc_llm_chat_panel.py` — `SELECTION_ORDER` is edit, edit box, edit image and
composer — and so is §31.3's lone ↻: Regenerate is one button of the row.

The order is the order the actions get used, read left to right: Edit; the ways
of asking again (↻ Regenerate and ⇢ Continue on a reply, ↪ Send again on a
prompt); ⎇ Branch; ⧉ Copy; the two VibeVoice buttons (a drawn waveform for Send,
▶︎ for Play — *"an icon of waveform, because thats vibey"*); then the two that
lose something, ✕ Delete and ⤓ Delete from here. A reply with versions carries
the pager in the same row, ‹ 2/3 › and ⊗ *Delete this version*. Every button has
an `aria-label` equal to its `title`.

Every glyph was compared with what LobeTheme's `replaceIcon` swaps (every
button, span or link whose text *contains* one of its strings; the list is in
`tests/test_llm_studio_js.py` as `LOBE_SWAPS`, read from its source), not with a
guess at what counts as an emoji. ↪ is not ↩, which Lobe swaps; the waveform is
an SVG inside a button with no text; no span of the row holds a cross.

### 39.2 How a press reaches the server

A Gradio 4.40 chat bubble still has nowhere to put a component, so the row is
drawn by `javascript/llm_studio.js` and the server is reached the way §31.3's
icon reached it, generalised: one hidden `Textbox` (`mc-llm-chat-action-at`)
and ten hidden `Button`s built by `_nominated_buttons()` from
`NOMINATED_ACTIONS` (`mc-llm-chat-<name>-now`, the name dashed). A press writes
`role:ordinal` — the message's role and its place among the bubbles of that role,
counted down the live transcript *at the moment of the press* — fires `input`
so Gradio learns the value, and presses the button a tick later. `_nominated`
turns that into a message index through the same `positions` map the sheet's
tap went through, `_prompt_at` for prompts; a nomination that no longer matches
the thread is refused with `STALE_NOMINATION` rather than applied to whatever
moved into the place. Every handler ends in `_settle`, which puts the panel in
its home state — the sheet's `_close_selection` had nothing left to close.

The pager and the message's key cannot be counted off the DOM, so the server
writes them into the message: `_meta()` puts a hidden
`<span class="mc-llm-meta" data-mc-role data-mc-versions data-mc-active
data-mc-key hidden>` first in every bubble's markdown, and the row reads it. The
key is `<thread>:<sha1(role + newline + text)[:12]>`, the same for the same words
at the same place, so a reload finds the same key. A row is drawn once per
message and rebuilt only when the marker under it changed (a version paged):
`wireBubbles` runs after every host update, and a row rebuilt on every streamed
word would lose what it was saying — the note, Copy's ✓ — which is what the
redraw test holds.

### 39.3 Copy

Copy puts the message's words on the clipboard — `messageText`, the bubble with
the row and the marker left out — through `navigator.clipboard` where it exists
and `execCommand("copy")` on a page that only has that, and reads ✓ for a
moment. *"Copy should just copy."*

### 39.4 Send to VibeVoice, Play VibeVoice

*Renamed **Send to Voice Box** and **Play Voice Box** on 2026-10-14, when the
Voice Box gained a second engine (docs/25): the buttons send to the Voice Box,
which renders with whichever engine it is set to, and a render's origin names
that engine. What follows is otherwise unchanged.*

> *"When i send to vibevoice, it should try to use the set up already in the
> page … This button simply feeds in the prompt (for now). … It does not auto
> play, but i would like to have something like a blinking stroke on taht
> message to indicate it has audio ready to play. If i send to vibevoice again,
> the play button should disable as it waits for the requested audio to
> complete. It should be 1 to 1."*

The Voice Box's page offers a bridge, `window.mcVoiceBox` (`canRender`,
`renderText`, `jobById`, `outputsFor`, `outputAudioUrl`; docs/23 §8), and LLM
Studio uses only that: nothing of the Voice Box is imported here, and a page
without it has a dark Send that says why. Send asks `canRender(text)` first, so
what the Voice Box would refuse at its own Render is said in the row instead,
and then `renderText(text, {name, origin})`: the Voice Box's own samples,
speakers and configuration, the message as the script, queued like a press of
Render. The render carries an **origin** — `{kind: "llm", key, label}` — which
`mc_voice_box.render()` keeps on the job and writes into the output's record
(`render.origin`); the Voice Box lists it as *LLM Studio · <the first words>*.

One **record per message**, keyed by the marker's key: the job in flight, the
output that came back, and whether it was played. A second press replaces the
record, so the earlier render — whatever it returns — is never this message's:
Play is dark while the new one renders and offers only the last press's output.
That is the one-to-one rule, and a mutation that keeps the first record while
one is pending fails its test. The bubble carries `data-mc-vibe`: `rendering`
(the edge pulses; Play dark), `ready` (the edge **blinks** until played), then
`played` (steady). Jobs in flight are looked at once a second through
`jobById`, which reads the list the Voice Box's own poll keeps current — LLM
Studio opens no request of its own for it — and a job that disappears from that
list for twenty looks is given up with a note. Nothing plays by itself.

A page loaded later finds the renders again: once per thread, `outputsFor` is
asked for the thread's key prefix and every output with an origin key becomes a
record marked played — steady rather than blinking, because it is not news — the
newest first, so the latest render of a message is the one offered. Playing
goes through one `<audio>` for the transcript, claims `mc:audio-focus` as
`llm-studio`, and pauses when anybody else claims it; Voice Chat names it among
the owners it yields to (`FOCUS_RIVALS`, beside the Voice Box) and still
ignores a stranger's claim, which its own test holds.

### 39.5 Found on the way

- The render watcher was first named `watch`, and `javascript/llm_studio.js`
  already had a `watch(target)` — the transcript's scroll watcher. Two function
  declarations in one scope: the later wins, the transcript's follow broke, and
  the old anchoring tests caught it (`state.pinned` of `undefined`). Renamed
  `watchRenders`, `lookAtRenders`, `settleRender`.
- The row's class was first `mc-llm-actions`, which three panels already use
  through `ui.classes("actions")` on rows Gradio hides; the theme contract test
  (`test_no_rule_sets_display_on_anything_gradio_hides`) refused the stylesheet's
  `display: flex` on it. The row is `mc-llm-message-actions`, its buttons
  `mc-llm-message-action`.
- The harness ran every timer at once, so the row's four-second note cleared
  itself as it was written; zero-delay timers (the nomination's next tick) run
  at once, delayed ones wait for `fire()`. Node 22's `globalThis.navigator` has
  only a getter; the clipboard stand-in is defined with `Object.defineProperty`.
- `mc_llm_overlays` owns six surfaces now, not seven.

### 39.6 The user's first run: a tap did nothing (8 October 2026)

> *"I just tried to tap action a message in the LLM Studio … and nothing
> happened. It didnt bring up the button row or the old pop up UI."*

Gradio 4.40 draws a message as `div.message-row > div.flex-wrap > div.message
> button[data-testid="bot"]` (its `ChatBot.svelte`): the **words are inside a
button**, the host's select target, which also turns Enter into a click. The
row's first build took that button for the bubble — `[data-testid="bot"]` is the
first selector — and `bubbleAt` refused every tap that landed inside a button,
so on the real page no tap could ever open a row. Every node test passed,
because the harness drew a bubble as a `div[data-testid]`: a stand-in that
proved nothing about the host.

The fix: a matched button stands for its `.message` wrapper (`bubbleOf`), the
row is appended there — beside the button, never inside it, because a button
inside a button presses both — and a press inside the host's own message button
is a press on the message (`messageButtonOf`), while a link in the words, or a
button of the row, stays its own. The wrapper gets no `tabindex` when the host's
button is there to focus, and the keydown handler leaves a bubble that *is* a
button to the click the browser makes of its Enter. Escape, which the README had
promised, was not wired at all; it is now, from anywhere on the page.

Two tests came out of it. The node harness draws bubbles in three shapes —
`flat`, `gradio` (the real markup, with Gradio's `handle_select` stood in for)
and `button` (a theme that kept the button and dropped the wrapper) — and
`TestGradiosOwnBubble` holds the row beside the button, the tap inside it, the
link, the row press not selecting, Enter once, and the ordinal counted in
wrappers; four mutations of the fix each fail a test. And **a live test on real
Gradio 4.40.0 in Chromium**: `tests/live/llm_studio_row_live.py` builds the
panel's page (the Chatbot with its id and class, the hidden box and buttons,
the real script and stylesheet, Forge's `onUiLoaded`/`onAfterUiUpdate` stood in
for), taps, presses Regenerate and reads `regenerate:assistant:1` back from a
server handler, and checks the marker survives Gradio's markdown sanitizer with
its attributes and `hidden`, the rows hidden at rest, the pager, the prompt's
row, dismiss, Escape, Enter once and Copy. `tests/test_llm_studio_live.py` runs
it in the interpreter `MC_GRADIO_PYTHON` names and skips without one; with the
first build put back it fails the way the user's page did. Stock 4.40.0 needs
Mini Paint NEO's pins (`fastapi==0.112.2`, `pydantic==2.8.2`,
`huggingface_hub==0.24.6`, `gradio-client==1.2.0`) to launch at all, and its
`Chatbot` has no `autoscroll` keyword, which the panel passes: the user's Forge
Neo builds the panel, so its Gradio is a 4.40-lineage build of its own (Forge
Neo pins `fastapi==0.127.1`, `pydantic==2.10.6`); the live script passes
`autoscroll` only where the signature takes it.

## 40. A thread's emotion, and the cache update after it (30 October 2026)

Asked for: Oobabooga's *character bias* in every conversation -- "on the fly set
the emotional state of the character you are chatting with" -- per thread, Off in
a new one, from a list that can be added to and deleted from, with the LLM
Studio chip and the flyout's ⋯ menu as the ways in. And, once the cost below was
explained, "the bias should only be considered for writing the current prompt",
with "some indication somewhere that is subtle" that the cache is being updated
after a send, and the wait said in the progress area when a message is sent
before that is done.

**Superseded in part by 40.8**: the emotion is no longer a prefill of the reply
but the end of the thread's system prompt, and the cache update runs after a
change of emotion rather than after every reply. 40.1 to 40.6 describe the
prefill as built and are kept as the record of why it was replaced.

### 40.1 What Oobabooga does, and what it costs here

Its `extensions/character_bias/script.py` implements `bot_prefix_modifier`, and
`modules/chat.py` appends that to the end of the rendered prompt -- after the
assistant turn's opening, for a fresh reply only (not Continue, not Impersonate)
-- and never stores it. The reply is generated after the line and the line is
nowhere in the history. That is reproduced exactly (`mc_llm_emotions`,
`mc_llm_conversation_ops._emotion_for`): the line is a trailing assistant
message, which llama-server b10621 continues rather than closes
(`continue_final_message = AUTO` in `server-common.cpp`, on unless
`--no-prefill-assistant`), rendering Gemma 4's turn as `<|turn>model\n<|channel>
thought\n<channel|>` and then the line -- the opening an ordinary reply gets.
It does send the line back, at the front of the reply's first piece, which
the user's first run showed (section 40.6); it is taken off here. Reasoning is
off on every conversation request, so nothing lands in a thought block. The note in
`prompt_master/chat/prompt.py` that the endpoint "closes the assistant turn" is
about older builds.

What it costs is the prompt cache. llama-server resumes at the longest common
prefix, and the cache after such a reply is `... user, opening, line, reply`
while the next prompt has `... user, opening, reply, user, ...`: they part at the
line, so every turn with an emotion on would read the whole last reply again --
the very cost section 26 and handoff 30's thought-marker template took out of
every turn (about 4 s for a 331-token reply at 80 tokens a second on the Arc),
and a saved slot for a sliding-window model would never be restored, since it
would never be extended exactly. Keeping the line in the history instead (the
first alternative put to the user) costs nothing in the cache but shows the model
its past replies opening with mood lines, which it then imitates once the emotion
is off; the user had never seen that in Oobabooga and did not want it.

### 40.2 The cache update

So the reply is read again without the line, in the background, the moment it
is saved (`mc_llm_cache_update`, scheduled from `_finish` before the reply's end
is announced). The request is the conversation as it now stands, ending on the
reply -- a continuation again -- with one token asked for and thrown away, so
llama-server reads from the start of the reply to its end and keeps it.
Cutting the line out of the cache instead (llama-server's KV shifting,
`--cache-reuse`) is not available and would not be right: b10621 turns it off for
a server with a projector loaded (this extension's default) and for any context
that cannot shift (a hybrid like Qwen 3.5), and the reply's cached entries were
computed with the line in view, so its memory of the reply would stay biased.

- **Only where it helps** (replaced in §40.5: it reads on every template now). A continued reply has to render exactly as the same
  reply does as a past turn, or the update reads for nothing. Before reading,
  llama-server renders both (`/apply-template`, with the request's own template
  fields) and the update goes ahead only when the continued request is the start
  of the followed one (`continues`). Gemma 4's own template fails that -- the
  asymmetry `mc_llm_template` patches -- and with the patch on it passes.
- **Nothing started, nothing waited on** (the waiting replaced in §40.5: it waits its turn as a reply does). `Runtime.warm_client` hands back the
  server already up from the settings in force, or nothing; an image job on its
  card or a speech guest's turn stands it down; it takes the language model's
  lock as background work under the name *the cache update* with two seconds'
  patience. Skipped, the next message reads the reply again, as it would have.
- **The next message waits for it**, in the same conversation, and says so at
  once: `_conversation` yields *Waiting for the cache update…* before it asks for
  the card (`mc_llm_cache_update.wait`, at most three minutes; since §62.4,
  three minutes with no word of how far it has read). Started beside it
  in another slot it would read the whole conversation. Anything else that
  wants the model meanwhile waits on the lock under the same name.
- **Saved caches.** A prefilled reply's slot is not saved (`ChatRequest.prefilled`
  → `stream_conversation(save=False)`); the update's is, so a restart restores a
  file the next prompt extends.
- **Said quietly.** `cache_update` on the conversation feed when it starts (before
  the reply's terminal event, so the page's feed is still open) and ends, and on
  the snapshot. The flyout keeps its feed open while it runs (`needsFeed`) and
  says *Updating cache…* with a pulsing dot; the tab chains a generator after
  `_settle` that does the same in its status line and stops writing the moment a
  reply is running in the thread, so the two never take turns on the line. A
  message's own *Waiting for the cache update…* is its operation's status, drawn
  as progress in both views.

### 40.3 Where the choice is kept

Not in the conversation file. A write there is a new revision: the other
window's next Send would be refused as stale, and a choice made while a reply
streams would make that reply's save refuse as a conflict (the completion guard
compares the bytes). So `emotions.json` under the LLM data root holds the list
and each thread's choice by character and thread; `set_emotion` is a command
that needs and changes no revision, a branch is given its source's
(`_branch_from` → `carry`), a deleted thread's is forgotten, and a thread whose
line was deleted from the list reads as Off and its record is dropped, so adding
the line back does not revive it.

### 40.4 Checked, and not

Read against llama.cpp b10621's own `server-common.cpp`, `server-task.cpp` and
`common/chat.cpp` (continuation, Gemma 4's generation prompt; the prefill's
echo was misread, section 40.6), and against Oobabooga's current `character_bias` and `chat.py`. Not run
against a real llama-server or on the user's machine; the first things to look
at there are llama-server's `checking sim` lines on the turn after a reply with an
emotion (the match should run through the end of the last reply) and the
console's *the cache update read the last reply again in …* line. Both views
were drawn in Chromium (the flyout on the layout test page, the tab on a stand-in
with the real stylesheet and script); not on a real Gradio 4.40 page.

### 40.5 The cache update follows the language model's rules (after #310)

The user, reading the README's account of when the update did nothing: "It
should never skip for other AI models, I mean, it just needs to follow the rules
of the LLM studio LLM. If my LLM doesn't skip, than the cache step should not."
Three things had made it do nothing, and two of them were not the language
model's rules:

- **It gave way** to an image job on its card or a Voice Box render, and gave up
  on the language model's lock after two seconds, where a reply waits its turn.
  Now it takes the card through a reply's own acquisition
  (`mc_llm_sessions._Gpu`, under the name *the cache update*), waiting as long as
  a reply would. The one thing that stops it is a message in the same
  conversation sent while it is still waiting for its turn: that message takes
  its place (`wait` stops it and goes ahead without a word), because it reads
  the same reply as part of its own prompt -- a message sent once it is reading
  waits for it, as before. (Since §91 a message in *another* conversation stops
  it too, waiting or reading, and no update of another conversation takes the
  card while a reply is under way.) Each update is an `_Update` (done, reading, the
  stop), and it is marked reading only once it holds the card and the server is
  still the one that wrote the reply.
- **It did nothing on a template that renders a continued reply differently
  from a past one** -- Gemma 4's own, and others that write the newest reply
  differently from older ones. Now it reads there too, in a second form: the
  reply finished, followed by a placeholder message of yours (`PROBE`). Every
  template renders a past reply the same way in that request and in the next
  one, and b10621 breaks a prompt's processing at the start of the last user
  message to keep a context checkpoint there for a model that cannot roll back
  freely (`server-context.cpp`: "break at the last user message", for a
  recurrent or hybrid context and a sliding window without the full cache), so
  the next prompt resumes where its own words begin. The first form stays where
  it renders the same (`continues`), because its slot is the one a restart can
  restore exactly; the second's slot is not saved (`save=False`), since it holds
  the placeholder, and the last saved file stays. A render that fails reads as
  "not the same", so the second form is the fallback rather than nothing.
- **No server** stays: the server that wrote the reply was unloaded, evicted or
  replaced with other settings, its cache is gone and nothing is left to
  update; the next message reads the conversation as it would without an
  emotion. It is asked before the wait, so nothing queues for the card for
  nothing, and again once the card is held.

Tests: the waits driven through `_Gpu`'s own checks (an image job and a Voice
Box render that clear after a few polls, the lock held by another workload), the
take-over, a server gone while it waited, the second form's request and its
unsaved slot. Nine mutations each fail a test; two survived a first pass (a
measurement taken after the holder's thread had been joined, and a test of the
no-server case that the second check also caught) and the tests were tightened.

### 40.6 The line is taken off the front of the reply (after #311)

The user's first run: "every reply is starting with the emotion string. So if it
is *I am happy* I am seeing *I am happy* start the reply. This not how it worked
in Oobabooga. Your fix should not remove support of asterix enclosed text, I
still need that, but the emotion string should not be in the response."

Section 40.1 had read b10621 as leaving the prefill out of the stream, and it
does not. Under a content continuation its chat code puts the line at the end
of the *generation prompt* (`common_chat_params_init_gemma4` and every other
format: `generation_prompt += ... + msg.render_content()`), and every parse of
the reply is a parse of the generation prompt plus what the model wrote
(`common_chat_peg_parse`'s `effective_input`), so the line is part of the
message's content from the first token. `task_result_state` would start its
message from an empty parse, leaving the line out of the first delta, only when
`chat_parser_params.is_continuation` is true; `common/chat.h` defaults it to
false, its constructor from `common_chat_params` copies the format and the
generation prompt alone, and nothing in `server-common.cpp`,
`server-context.cpp` or `server-task.cpp` sets it. So the first piece streamed
is the line, then the model's first token, and the client joined them.

Oobabooga never had this to undo: its prompt is a raw text completion that ends
on the line, and the reply is only the tokens generated after it, with leading
spaces stripped (`chat.py`). The same is done here, in the stream:
`mc_llm_emotions.Unechoed` holds the reply's first pieces while they could still
be the line (leading whitespace aside), drops the line and the whitespace after
it when it is there, and lets everything else through as it came -- a reply
that opens with an action of its own in asterisks diverges from the line at its
second character and is shown at once. Only the very front is compared, so the
character's own asterisks, the same words written later and every other reply
are untouched. `mc_llm_sessions._conversation` applies it to a prefilled request
alone (`_prefill`: the request is marked and ends on an assistant message), to
every piece before it is yielded and to the finished or stopped text with
`without`, the same rule over the whole string; so the reply patch, the speech
turn, the checkpoint and the saved reply never see the line. Continue and the
written opening of a reply are not prefills (each ends on an instruction of
yours) and are not touched. Replies saved before this keep the line they were
saved with; editing or regenerating them is the user's.

Tests: the rule over every way three pieces can fall for twelve samples (the
stream says what the whole does), pieces held only while they could be the line,
the model's own asterisks kept, a reply without the line passed exactly, words
still held at the end streamed then, and, through the real runtime with a client
that echoes as b10621 does, the stream, the done and stopped texts, a request
that is not a prefill left alone, and a thread's reply patches and saved reply.
Fourteen mutations each fail a test. Not run against a real llama-server or on
the user's machine.

### 40.7 The line saved with replies before 40.6, taken off once

The user, told that replies saved before 40.6 keep the line: "yes, add the
one-time cleanup too". `mc_llm_emotions.clean_saved_replies`, run by
`mc_llm_conversation_startup` with its other start-up jobs: every saved thread
last written on or after `LEAK_BEGAN` (2026-10-30 00:00 UTC, the day #310
shipped; a thread written before cannot hold a reply started from a line) is
read, and every version of every reply that starts with a line from the list or
one of Oobabooga's five has it taken off by `without`'s rule, longest line
first, through the guarded store's `transaction` (the revision moves, a
`conversation_changed` is published). The record, `emotion-cleanup.json` under
the LLM data root, is written when a pass ends, or at once when there is no
chats folder (nothing was ever saved, so a fresh install after the fix never
cleans anything); a folder that is there and cannot be read is looked at again
next start. A reply the character really started with a listed line cannot be
told from a copy and is cleaned too, which the user was told before asking for
it. Seven tests; nine mutations each fail one.

### 40.8 The emotion in the thread's system prompt (after #313)

The user, after #313 merged: "Although the emotion string is now gone, it just
doesn't work like Oobabooga. In Oobabooga, when i set an emotion, the LLM does
not treat it like the first part of the response ... Right now, the replies are
starting in a weird way like there is hidden response thats been cropped out.
And that is because there is! ... maybe it needs to be something that appends to
the system prompt in a uniform way ... so that way it stays hidden ... the
system prompt that i see or override stay as is, but the real system prompt that
gets used for the thread is the most recent concatenation." And, while it was
being built: "Once the concatenated system prompt is applied, it doesn't need to
be reapplied unless it changes."

**What Oobabooga does, read again from its source.** `generate_chat_prompt`'s
`make_prompt` renders the messages with the generation prompt and then, in chat
and chat-instruct mode and never for Continue or Impersonate, does
`prompt += apply_extensions('bot_prefix', "", state)`; `character_bias`'s
`bot_prefix_modifier` answers `f'{string} {bias} '` -- the line with a space on
each side, after the character's turn opening. So Oobabooga *is* a prefill: the
model reads the line as the first words of its own turn, and the page shows
what was generated after it (`reply.lstrip(' ')`). The user's reading of the
mechanism was mistaken; their reading of the result was not, and the cropped
start is inherent in a prefill: a model carries the line on as a sentence (in
Oobabooga's chat mode the prompt is a transcript, `Aria: *I am so happy* `,
where an action in asterisks is a whole beat, and the trailing space makes the
next token a new word; neither holds inside Gemma 4's turn after an empty thought
block). So the user's own design was built.

**What is built.**

- `mc_llm_emotions.system_note(line, name, you)`: one shape for every line and
  character -- a `[Current emotion]` heading, *"{name} feels this right now, in
  {name}'s own words: {line}"*, and a sentence that lets it colour tone, words
  and actions until it changes and asks the model not to quote it.
  `{{char}}`/`{{user}}` in the line are substituted as everywhere else.
- `prompt.build(..., system_extra=)`: put after the character's system text, a
  blank line between, counted in the budget. The character's own prompt (its
  override or the built one) is never edited: `system_prompt` and the editor
  show it as before.
- `mc_llm_conversation_ops._capture` builds every request in the thread with the
  thread's emotion as `system_extra` -- Send, Regenerate, Send again **and
  Continue**, which the prefill skipped -- so the system prompt is the same for
  every request while the emotion is, and llama-server keeps the conversation
  cached from one message to the next (the user's "it doesn't need to be
  reapplied unless it changes"). The prefill is Start reply with's alone
  (section 41), and a reply written with an emotion schedules no cache update.
- **A change of emotion reads the conversation again in the background**: the
  service's `set_emotion`, when the line actually changes (Off included), calls
  `ops.rewarm`, which schedules `mc_llm_cache_update` on a running server only
  (`warm()`), with `_thread_request` -- the stored conversation under the
  thread's prompt as it now stands, ending on its last message, `None` for an
  empty thread.
- `mc_llm_cache_update` builds its request **once its turn has come** (`_update`
  takes `build`), so a reply written while it waited is in it; a conversation
  that ends on a message of yours is sent as it is with `save=False`; a second
  change while one waits for its turn **replaces** it (the replaced one is
  cancelled and says nothing to the pages), and one while it reads has it
  **read once more** with the newest build (`again`). The console line says
  *read the conversation again*.
- LLM Studio chains `_cache_status` after choosing or adding an emotion, so the
  status line says *Updating cache…* until it is done; the flyout already opens
  its feed for a snapshot with `cache_update` (`review` after `refresh`).
- Deleting a line turns its threads Off without reading any of them again.

**The cost moved, not removed.** A change of emotion makes the next prompt's
front new, which is a whole read of the conversation; it now happens when the
change is made rather than at the next message, and a message sent while it is
still reading waits for it, said in its progress.

Tests: the wire's in `tests/test_character_emotion.py` translated -- the system
prompt ends with the note and nothing starts the reply, every request in the
thread has one system prompt, Off is the character's own exactly, an override
stays as written; the cache update's -- a change reads under the new prompt, Off
too, the same line again and no server read nothing, a reply needs none, an
empty thread has nothing, the request built after the wait, a thread ending on
your message, a replacement and a read once more; the stand-in server echoes the
request's own prefill, as b10621 does. In `tests/test_start_reply_with.py`, an
emotion with a start is the system prompt and the words, and the update after
such a reply reads under the same prompt. Nineteen mutations each fail a test;
two survived a first pass because the test settled before the replaced update
had ended, which also showed the replaced update announcing an end it did not
own -- fixed with `replaced`. Not run against a real llama-server or on the
user's machine.

### 40.9 Both ways, behind a switch (after #314's first commit)

The user, once the system prompt was built: "I would like to have a toggle that
allows me to switch between the two ways of emotion bias. This new way and the
old way."

**One switch for every thread**, kept with the list in `emotions.json`
(`mc_llm_emotions.mode()`, `set_mode()`; `SYSTEM`, the default, and `PREFILL`),
at the top of the Emotion picker in both views: two halves of one control in
LLM Studio (`_emotion_modes`, nominated as `{"do": "mode", "line": ...}` through
the picker's hidden box), and a *How it steers* group of two radio entries at
the end of the flyout's Emotion submenu (`emotionModeRow`,
`Store.setEmotionMode`). The command is `set_emotion_mode` against no revision,
named against a thread; the snapshot carries `emotion_mode`.

- **System prompt**: section 40.8 as it stands.
- **Starts the reply**: #313's prefill brought back -- the line as a trailing
  assistant message for a fresh reply only (`_fresh_reply`: Send, Regenerate,
  Send again after a message of yours; never Continue, never after a reply),
  followed by an empty line and a start of yours when there is one (below),
  taken off the stream by
  `Unechoed` (with `trim` on for the line alone, off once your words follow),
  the reply's slot unsaved, and the conversation read again after the reply is
  saved (`_update_cache_after` on `prefilled`). The system prompt is then the
  character's own (`_emotion_note` answers nothing for this way), and a change
  of emotion reads nothing at once (`_set_emotion` rewarms only under
  `SYSTEM`).
- **Switching** with an emotion on changes the front of every thread that has
  one: the thread named is read again at once (`_set_emotion_mode` rewarms it
  when the way changed and the thread has an emotion), the others at their next
  message. `_cache_request` and `_thread_request` build under the way the plan
  or the moment has, so the background read agrees with the next prompt.

Tests: the switch (the default, kept with the list, an unknown way refused,
the command and the snapshot), the start-of-reply way (the line under the
character's own prompt; Regenerate and Send again yes, Continue no; never after
a reply; the line never in the reply through the real runtime; a start of yours
after the line; the read after the reply; no read on a change), the switch's
reads (with an emotion, without, the same way again), and both views' controls.
Twenty mutations each fail a test. Drawn in Chromium.

**Then an empty line after the line.** The user: "when emotion is set to
(hidden) prepend text instead of editing system prompt, let's make that
prepended text end in a new line ... so the reply (or start with...) starts on
a new line and not directly after the last character of the emotion bias", and
then "Make it a double new actually, so there is a one empty line gap that is
there. All of that should then be hidden". Under `PREFILL` the turn now starts
`mc_llm_emotions.opening(line)`: the line and `BREAK`, `"\n\n"` -- where
Oobabooga's `bot_prefix_modifier` ends on a space -- with a start of yours
written straight after it (`prefill = line + start`; no space put in). Read
again in llama.cpp b10621's `common_chat.cpp`: the continued message's content
is appended to the generation prompt as it is (`render_content`), every
template but StepFun's leaving its whitespace alone, so the empty line reaches
the model. What comes back is the line, the empty line, your words if any and
the model's; `Unechoed` and `without` take the first two off (the line alone:
the whitespace after it with `trim` on) or all three (your words put back as
the reply's first). Found on the way: both compared the line **folded to one
line** (`clean`), so a start of yours with a line break inside it -- possible
since §41, whose box keeps its lines -- never matched its echo and the reply
came back with your words twice, under either way. They compare the line as it
was sent now, its ends trimmed. Tests: the opening (the empty line, Off opens
with nothing), the wire for Send, Regenerate and Send again, the server cutting
the line and the empty line into pieces of their own, a start with a line
break of its own after the line and alone, through the panel and through the
runtime. Eight mutations each fail a test.

## 41. Start reply with (31 October 2026)

The ask: "There is the ability to set the beginning of the LLM response ... it's
not an emotion applied to every response. It's the ability to set the very next
response beginning ... I could set the beginning response to be the color is
blue. And then I can ask the LLM, what color are my red shoes? And it would be
forced to start off with the color is blue ... I'm thinking it could be a button
next to the others."

Oobabooga's `generate_chat_reply_wrapper` turns a non-Continue generation with
`start_with` set into a Continue of a reply whose text is the start: the start
is shown at once and the reply is the start plus what follows, kept in the
history. Its field persists until cleared; here, at the user's word, it is
spent by the next reply. Its bias is skipped under Continue, so Oobabooga never
combines the two; here they combine (below).

### 41.1 What is built

- **`mc_llm_start_with`**: the start per thread in `start_with.json` beside
  `emotions.json`, for the emotion's reason (a write to the conversation file
  is a revision); `write` (ends trimmed, line breaks kept, 2000 characters at
  most), `spend` (clears only the start it is given, so one written while the
  reply is on its way stays), `forget` on a deleted thread. A branch does not
  carry it.
- **`set_start_with`** on the service, against no revision and moving none, as
  `set_emotion`; `start_with` on the snapshot's conversation.
- **The request** (`mc_llm_conversation_ops._capture`): for Send, Regenerate
  and Send again after a message of yours (`_start_for`),
  read from the thread the command names, so a Regenerate that lands in a branch
  uses the start written where it was pressed. The prefill was the emotion's
  line and the start, joined by a space; since 40.8 it is the start alone, the
  emotion being in the system prompt; `ChatRequest.start_with` says the request
  ends on words of yours. The start is spent after the operation is accepted
  (`_spend_start`), never while planning, so a refused command keeps it, and a
  `conversation_changed` tells both views.
- **The reply** (`_execute`, `_finish`): the start is the operation's `opening`
  with `fresh_opening`, so the stream is appended to it with no space put in,
  it is the first text the speech turn is given (and `begin_speech` is told no
  opening), and the turn completes with the whole reply. `mc_llm_sessions` takes
  the prefill off the stream as in 40.6 with `trim` off, so the model's first
  space is kept. The cache update runs after any prefilled reply
  (`plan["prefilled"]`): where only a start was sent the cache already agrees up
  to it, and the read costs a token there and makes good a tokenisation that
  differs where the model's words join the start.
- **LLM Studio**: a **Start with** chip beside Emotion with the emotion's dot
  (`data-start` on the heading, redrawn by every run's settle, so it empties
  once the reply spends it), and a box under the bar (`mc-llm-chat-start`):
  the words, Clear and Set; `llm_studio.js` opens it with the words focused and
  puts it away on Set, Clear, Enter, a press elsewhere or Escape.
- **The flyout**: a **T** button in the composer's row before Send, lit
  (`aria-pressed`) and titled with the words while they are kept; a tap opens
  the same box in the conversation's place (`showMenu("start")`), Set, Enter and
  Clear close it and give the message box the keyboard. No ⋯ entry: the button
  is always on the row.

### 41.2 Checked, and not

Tests: `tests/test_start_reply_with.py` (the store, the command, the next reply
through the service with the runtime replaced -- the words and what follows,
spent once, the next reply free, with an emotion, Regenerate in place and in a
branch, Continue, two refusals, the cache update, speech -- and through the real
runtime with a client that echoes as b10621 does, and the tab's handlers),
`tests/test_assistant_start_js.py` and `TestTheStartBox` in
`tests/test_llm_studio_js.py`. Twenty-eight mutations each fail a test; two
that survived were the two boxes closing each other, which the page's click
listeners already do, and were removed. Both views drawn in Chromium (the flyout
on the layout test page, the tab on a stand-in with the real stylesheet and
script). Not run against a real llama-server, a real Gradio 4.40 page or on the
user's machine.

## 42. How a message is drawn: math, quotes and Markdown (5 November 2026)

The ask: "Sometimes gemma4 responds with syntax like "$\rightarrow$", i want for
all of the syntax formats to be handled correctly. Also, when text is in quotes
like "this" i want it to be slightly more highlight. I think oobabooga does well
with formatting. Overall, let's make a formatting update so our webui extension
catches the syntax and properly formats." For LLM Studio and the Forge
Assistant's chat alike; the panel's half is docs/22 §3.49.

### 42.1 What Oobabooga does, read from its source

`modules/html_generator.py` wraps every quotation in `<q>` with its quote marks
inside it (`replace_quotes`: straight, curly, guillemets, low-9, by lazy match
across lines), and `css/main.css` colours it -- `.message q { color: #3480be }`,
`.dark .message q { color: #f5b031 }` -- with `q::before, q::after { content: "" }`
so the browser adds no marks of its own. Math is KaTeX's auto-render
(`js/main.js`, `doSyntaxHighlighting`) with `$$`, `$`, `\(` and `\[`,
`throwOnError` off, KaTeX vendored in its `css/katex` and `js/katex`; before
Markdown, `*`, `_` and `|` inside LaTeX are swapped for placeholders.
Oobabooga's `$` takes every pair, money included.

### 42.2 What Gradio 4.40's Chatbot does, read from its bundle

The Chatbot's `MarkdownCode` (in `templates/frontend/assets`, Gradio 4.40.0 as
Forge Neo installs it; Forge Neo's `repair()` only drops keywords a component
does not take, which is where `autoscroll` goes):

- marked with GFM and `breaks` (a newline is a line break), Prism, code in
  `div.code_wrap` with a copy button; then DOMPurify (`q`, `class`, `data-*`
  and `hidden` survive it); KaTeX 0.16.10's auto-render in `afterUpdate`, on
  the delimiters the component was built with -- `$$` alone by default, which is
  why `$\rightarrow$` reached the screen as written.
- Before marked, every pair of every delimiter is lifted out of the message --
  **code included** -- and put back after marked as raw HTML, before DOMPurify.
  A piece holding `<` or `&` is read as HTML when it is put back.
- A block-level `latex` rule added to marked whose start is the first *left*
  delimiter anywhere in the text: a lone left delimiter clips the paragraph
  there, and marked joins the halves with a newline -- a line break, under
  `breaks`.
- marked's `del` is `/^(~~?)(?=[^\s~])([\s\S]*?[^\s~])\1(?=[^~]|$)/`: text
  between two single tildes is struck out, so `3~4 hours and 5~6 days` was.
- Server side, `Chatbot._postprocess_chat_message` runs `inspect.cleandoc` over
  every string message (unchanged by this round).

### 42.3 What is built

- **`mc_llm_format.py`**, the reading: code first (fenced blocks at any
  indentation, one left open running to the end; an indented block after a
  blank line below flush prose that is not a list item; code spans), then the
  pieces nothing may reach into (math, tags and autolinks, a link's address,
  escapes), then quotes and lone tildes. The rules are in its docstring and the
  README's *How a message is drawn*: `$…$` by Pandoc's rule (no space inside
  either dollar, no digit after the closing one, the first unescaped `$` after
  the opening one closes it, on one line, no backtick between), `$$…$$`,
  `\(…\)`, `\[…\]`, standalone environments from KaTeX's list; no math across a
  blank line; quotations of six pairs on one line, never across a table's `|`,
  a straight mark opening only after a non-letter and closing only before one,
  and a mark that can only open ending the search for a closer, so in
  `"word"s here "ok"` the quotation is `"ok"`.
- **`for_chatbot`**, applied by `mc_llm_chat_panel._body` to the copy of the
  words the transcript draws, for every message of either role (the marker's
  digest is taken from the words as saved; the picture is put before them
  untouched): math between two pairs of invisible characters --
  `U+2061 U+2063 … U+2063 U+2061` inline, `U+2062 U+2063 … U+2063 U+2062`
  displayed, all default-ignorable, neither left one a prefix of the other --
  with its text escaped for HTML; each quotation in `<q class="mc-llm-quote">`
  around its own marks (a `<span>` since §45); each lone tilde as `\~`. Cached on the text (an LRU of
  1024), because every yield of a streaming reply draws the whole thread again.
- **The Chatbot** is built with `latex_delimiters=mc_llm_format.latex_delimiters()`
  -- those two pairs and nothing else. Not `$`: Gradio would take every dollar on
  the page, and a lone one would clip its paragraph. Not `\(` and `\[`: Gradio
  lifts every pair out of code as well, and a regular expression in a code block
  with `\(`, `\)` and a `<name>` between them lost its `<name>` to DOMPurify when
  it was put back, and a lone `\(` in a sentence broke its line -- both seen on a
  real Gradio 4.40 page built with `\(` as its delimiter (`(?P<n>\d+)` came out
  `(?P\d+)`). Nobody types U+2061 to U+2063; where marked draws one as
  text after all (math the reading found where marked decided on code), it is
  drawn as nothing.
- **`style.css`**: `q.mc-llm-quote` (`span.mc-llm-quote` since §45) in `--color-blue-600` by day and
  `--color-orange-300` under `.dark` -- Gradio's own palette, defined on every
  Gradio page, the nearest to Oobabooga's -- the browser's marks switched off;
  `.katex-display` scrolls inside the bubble.
- **`llm_studio.js`**: `messageText` -- what Copy and Send to Voice Box take --
  gives each typeset formula back as its TeX between dollars (`texBack`, from
  KaTeX's `annotation`), as KaTeX's own copy-tex does; the text of the hidden
  MathML copy and the drawing together read "→\rightarrow→".

### 42.4 Checked, and not

`tests/test_chat_format.py`: the shared table (`tests/fixtures/chat_format_cases.json`,
45 cases) read by `mc_llm_format.describe` and by the panel's script under node;
1500 seeded messages of every token the rules turn on read the same by both;
what the Chatbot is given (both pairs, escaping, quotes, tildes, code and money
untouched); the transcript drawn through the reading with the thread unchanged,
the marker's key from the saved words, the Chatbot built with the two pairs.
`tests/test_llm_studio_js.py`: Copy with two typeset formulas. And on real
Gradio 4.40.0 in Chromium, `tests/live/llm_studio_format_live.py` (opt-in
through `MC_GRADIO_PYTHON`, `tests/test_llm_studio_format_live.py`): every
formula typeset by Gradio's KaTeX and none in error, money and a code block with
`(?P<n>\d+)` exactly as written, the quotation blue by day and amber at night
with its own marks, one tilde not struck and two struck, and Copy giving
`$\rightarrow$` back. Mutations: each rule of the reading in both languages,
the escaping, the tildes, the delimiters, the transform in `_body`, the Chatbot's
keyword, the key, `texBack` and the quote colour each fail a test. Not run on
the user's machine.

## 43. A tap outside a sheet puts it away (6 November 2026)

> "I need the pop ups in LLM studio to close when i tap outside of them"

The pop-ups are the six sheets `mc_llm_overlays` answers for: the shell's
Workspace and Model and runtime, and Conversation's Threads, Character, You and
Voice. Each already closes by its own button -- a shell sheet's ✕, a screen's
‹ Back -- whose handler returns the whole answer of which surface shows, so
`javascript/llm_studio.js` (`wireSheetTaps`) presses that button when a tap
lands outside the open sheet, exactly as a person would: nothing about which
sheet is open is decided in the browser.

**What a tap is**, as the Forge Assistant's Tap Outside to Close has it (docs/22
§3.42, §3.45): a trusted, primary press of the first button, let go within 16 px
of where it went down, not cancelled -- the browser cancels a press it takes for
a scroll, and a press on a scroll bar is not taken at all. And as there, the
first tap outside does only that: its `pointerdown` is taken from the page as it
goes down (no focus, no selection, no control under it reacting), its release
too, and its click and a mouse's own events after it, until the click or the
next press (`onSheetTrail`, a second at most). A pan is never taken: cancelling
a pointerdown stops no scroll. Clicks the page makes -- the close pressed here,
Gradio's own -- are never held.

**Where outside is.** Anywhere on the page but the sheet, while LLM Studio is
the tab on screen: below 901 px a sheet covers the whole workspace, so on a
phone what is left to tap is the page around it, Forge's tab bar included. Not
outside: the bars that open the sheets (Conversation's header, the shell bar --
their own handlers toggle the sheets, and a close pressed as well would open one
again), the emotion and start pickers, the Forge Assistant (exempt both ways, as
`mc_llm_overlays` says), and any dialog drawn over the page (the message editor,
the LoRA viewer, Gradio's toasts).

**Verified.** `tests/test_llm_studio_sheet_taps_js.py` runs the script in
Chromium on a page shaped like the studio, with a mouse and with a finger: a tap
beside the sheet presses its ‹ Back and nothing under it (no click, no focus, no
`pointerdown` a control could act on); a tap on the page around it does the
same; the tap after the one that closed lands; a tap inside, an opener, the
assistant, a drag, no sheet open and the tab not on screen are left alone.
Mutations: the press not taken, the exemptions dropped, the close not pressed
and a drag closing each fail a test. `tests/test_llm_studio_live.py` (the action
row on real Gradio 4.40.0) passes with it. Not run on the user's machine.

## 44. A thread pinned as a favourite (6 November 2026)

> "Make it so that in LLM studio conversations, I am able to PIN a thread as favorite"

**Where a pin lives.** `ChatStore.PINS`, `.pins.json` beside the chats in the
character's folder: the ids pinned, most recently pinned first. Not in the
conversation file: a guarded write would bump the thread's revision and its
`updated`, refuse while a reply is being written, and rewrite a file an older
build reads as it always did. `pinned`, `set_pinned` and `toggle_pinned` read and
write it; `delete` drops the deleted thread's pin.

**How it is listed.** `listing()` returns `ChatInfo.pinned` and sorts the pinned
first, then the rest, each by `updated`, so every list built on it -- LLM
Studio's Threads and the Forge Assistant's ⋯ → Threads (`threads()` in
`mc_llm_conversation_service` carries `pinned`) -- agrees. LLM Studio marks a
pinned title with 📌 in the radio's label (`PIN_MARK`; the search reads the
title alone); the assistant marks its menu item with a class and the stylesheet
draws the pin, because the host's theme replaces the emoji in a *button* with an
icon and takes the words with it (the Lobe trap). For the same reason the
Threads screen's **Pin this thread** / **Unpin this thread** button carries no
emoji; its label is the open thread's (`_pin_label`, written by a second
handler on the Threads chip's press, the screen's own outputs unchanged).

**A phantom fixed on the way.** `listing()` read `glob("*.json")`, which
matches `.tombstones.json` -- the record `delete` writes -- so every folder a
thread had been deleted from listed a *New chat* with the id `.tombstones`. A
file whose name starts with a dot is the folder's own record and is skipped.

**Verified.** `tests/test_llm_panels.py` (`TestAThreadPinnedAsAFavourite`,
`TestTheFoldersOwnRecordsAreNotThreads`) and `tests/test_assistant_js.py`
(`test_a_thread_pinned_in_llm_studio_is_marked_in_the_threads_menu`). Mutations:
dotfiles listed, pinned not first, a delete keeping its pin, the button not
wired and the assistant's mark dropped each fail a test.

## 45. A copied quotation keeps one pair of marks (6 November 2026)

The report, after §42: "now when i copy text that includes ", it becomes "".
So when have a dialogue: Character stepped in the room "Hello" and waves. Now
the dialogue: Character stepped in the room ""Hello"" and waves. Please fix the
text so when i copy from this screen by selecting text, i should not get a ""
where i expect a "."

**Why.** §42 drew a quotation the way Oobabooga does, as an HTML `<q>` around
the message's own marks, with the browser's generated marks switched off in the
stylesheet. On screen that is one pair. But a Gecko browser -- LibreWolf, the
host's -- serialises a selection to plain text with a mark of its own at each
end of a `<q>`, whatever the stylesheet says, so the clipboard held two pairs.
Checked in a Gecko build (Zen, driven by Selenium: a selection over
`Character stepped in the room <q>"Hello"</q> and waves.` copied and pasted
back gives `""Hello""`, and its `getSelection().toString()` says the same; over
a `<span>` it gives `"Hello"`). Chromium copies either one once, so no
Chromium check can see it.

**What changed.** A quotation is a `<span class="mc-llm-quote">` in LLM Studio
(`mc_llm_format._for_chatbot`) and a `<span class="forge-assistant-quote">` in
the Forge Assistant's panel (`forge_assistant_markdown.js`, `draw`); the
stylesheet colours `span.mc-llm-quote` and `span.forge-assistant-quote` as it
coloured the `q`s (the same specificity), and the rules that switched the
browser's marks off are gone with the element that had them. DOMPurify keeps a
span and its class as it kept the `q`. What is saved was never touched.

**Verified.** `tests/test_chat_format.py` and `tests/test_assistant_markdown_js.py`
(`test_a_quotation_is_a_span_never_a_q_element`: the user's sentence drawn with
a span, and no `<q` from any case of the shared table, or from a block quote, a
list item or a bare `<q>` a model wrote; the panel's allow-list no longer has
`q`), and `tests/test_assistant_markdown_layout.py`
(`test_llm_studios_quotation_is_coloured_where_the_formatter_draws_it`: the
formatter's own output under the stylesheet in the transcript's ancestors, a
span, amber at night and blue by day, no generated marks, the sentence's text
as written). Five mutations -- either renderer drawing a `<q>` again, and each
of the three colour rules naming `q` -- each fail a test. Not run in LibreWolf
itself; the Gecko build stands in for it.

## 46. One Conversation button, and a star on every thread (6 November 2026)

The ask, with a picture of the chips: "It's time to clean up chat controls. The
current control menu is a MESS ... Each of these buttons opens its own menu
which is difficult to navigate. And then, some of these menus show up in
others. What we need is a single pop up that allows me to configure the
CONVERSATION. So make these all just one "Conversation" button ... The most
important top level menu should still be there, but everything else can be
nested as you recommend. So the whole character selection, editing, creation,
etc, can be nested, while top level is just select from existing or +new ...
And also make it easy to favorite an existing thread i have with one of my
characters, so i can quickly load and continue. I need a star or a pin or
something to keep it at top." And a second picture: the Generation settings,
which lived in the Character sheet.

**What there was.** Six chips on Conversation's header -- Threads, Character,
Emotion, Start with, You, Voice -- beside ☰ and the model chip. Four opened a
sheet each (`SCREENS` = threads, character, persona, voice), two a picker under
the bar (llm_studio.js opened and put them away), and the Character sheet held
the Emotion list a second time, the Generation settings, the import and the
delete. The pin of §44 was a button on the Threads sheet for the open thread.

**What is built.** One chip, **Conversation** (`mc-llm-chat-to-conversation`),
opening one sheet (`SCREENS = ("conversation",)`, `mc_llm_overlays.CHAT`), whose
top level is what the conversation is navigated by and whose rest is folded:

| Part | What it is |
|---|---|
| **Favourites** (`_favourite_rows`) | Every starred thread of every character, most recently used first, with whose it is; nothing until one is starred. Read cheaply: `ChatStore.favourites(character)` opens only the pinned files, one each, so a long history costs nothing extra |
| **Talking to** · **+ New** | The drop-down and New; the character editor under them, opened by New here or by Edit in the Character section (llm_studio.js brings it into view either way: `REVEALS`) |
| **Threads** · **+ New thread** · find | Rows (`_thread_rows`): the thread, and its **star** -- `aria-pressed`, a drawn SVG filled while starred, never an emoji (the Lobe trap) |
| Folded (`gr.Accordion`) | **Emotion · …** and **Start the next reply with · …**, whose labels say what is in force (`_emotion_label`, `_start_label`, set by `gr.update(label=...)`); **Generation**; **Voice** (`mc_voice_ui.section`); **Character** (Edit, Refresh, System prompt, Import, Delete); **This thread** (Rename, Delete); **You** |

Each part is drawn again from what is stored on every press of the button, by a
handler of its own on the same press (`_open_conversation`, `_emotion_view`,
`_start_view`, `mc_voice_ui.section_values`, `_persona_view`). The dot the two
chips carried is one dot on the Conversation chip, filled while the thread has
an emotion or a start (read off the heading's `data-emotion` / `data-start`).
Voice Chat's script marks the Conversation chip where it marked the Voice chip
(the engine finishing; the press that unlocks audio).

**A row is pressed in the browser and decided in Python**, as the emotion rows
are: a press writes `{"do": "open"|"star", "character", "thread"}` into
`mc-llm-chat-thread-at` and presses `mc-llm-chat-thread-now`;
`_thread_pressed` reads it against what is on disk -- a thread gone meanwhile
is said, never opened or starred into a pin to nothing, and a character that is
not one of yours is not a press this page made. A star keeps the pop-up open
and changes nothing else. A thread of the character you are talking to opens as
Threads always opened one.

**A favourite with another character** is the part that rests on Gradio. The
handler remembers it (`_selected`) and answers the drop-down with that
character; the drop-down's own `change` then runs `_select_character`, which
opens the thread remembered for the character it is given when the selection
remembered is that character's -- else its newest, as before. A choice in the
drop-down remembers nothing first, so it still opens the newest.

**Checked on real Gradio 4.40.0 in Chromium**: `tests/live/llm_studio_conversation_live.py`
(opt-in through `MC_GRADIO_PYTHON`, `tests/test_llm_studio_conversation_live.py`)
builds the panel itself (`mc_llm_chat_panel.build()`) on the host the tests
stand in, with two characters and their threads, and drives it: one chip and
none of the six; Favourites and Threads as stored, the remembered thread
marked; the sections folded with what is in force; a star putting the thread
first and into Favourites with the pop-up still open; an emotion chosen
relabelling its section and dotting the chip; + New opening the editor in view;
and Bob's favourite pressed from Ada's pop-up landing on Bob's starred thread,
not his newest -- the `change` after the press, which no stand-in can say.

**Verified otherwise.** `tests/test_llm_panels.py` (`TestAThreadStarredAsAFavourite`,
`TestTheSurfaces`, `TestTheHeaderCarriesTheDestinations`), `tests/test_llm_studio_js.py`
(`TestTheEmotionRows`, `TestTheThreadRows`, `TestThePickersAreGone`, the editor
brought into view), `tests/test_overlays.py` (three surfaces), the emotion's and
the start's own files (the sections' labels), `tests/test_voice_ui.py` and
`tests/test_voice_chat_js.py` (the Conversation chip as Voice Chat's), and
`tests/test_llm_studio_conversation_css.py` (Chromium, under the real
stylesheet: the chip's dot with an emotion or a start and none without, a
starred thread's star in the accent and filled, the thread open marked, a
favourite's character beside its title). Tests of the six chips and the two
pickers' opening and closing went with them, at the user's word; the rest were
translated. Nineteen mutations each fail a test. Three survived a first pass
and their tests were tightened: the press with a name not one of yours had
nominated another character's thread, so a missing file answered first; the
favourites' recency had matched the characters' order; and the remembered
thread's character mattered only when two characters share a thread's id,
which a test now builds. **Found on the way:** `read_json` answers a missing
file with `{}`, so a pin to a thread deleted outside LLM Studio listed an
untitled favourite -- `favourites` asks whether the file is there first.

**Looked at on the page.** Screenshots of the real Gradio 4.40 page at a
phone's width and a desktop's showed + New thread squeezed beside its heading to
two lines of half a word each (Gradio's row gives every child a basis of
nothing; the buttons beside the heading and the drop-down are `flex: 0 0 auto`
now) and the search box drawn as a text area with a resize grip (one line at
most now, which Gradio draws as an input). A Chromium check and a build check
hold each.

## 47. Jump to latest, and a thread opened at its end (8 November 2026)

> "I noticed that sometimes when i open conversation mode it is not at the
> most recent message by default. Lets fix this. Also, if i am scrolled away
> from the most recent message, i should see a option to scroll back and
> scroll locks to the bottom of the page / most recent messages. I would like
> to see this as a button that does not appear when i am at the bottom
> already."

The transcript's follow (§ on docking, `javascript/llm_studio.js`) acted only
when content changed, and two of its gaps were the "sometimes":

- **A thread opened kept the last thread's place.** Gradio keeps the one
  scroller for every thread, so a reader who had scrolled up in one stayed
  undocked in the next and it opened away from its end. The thread is read off
  the first message's marker -- its `data-mc-key` is the thread and a digest
  (`_meta` in `mc_llm_chat_panel.py`; `threadOf`) -- and a different thread docks
  the transcript: it opens at its newest message.
- **A reply that landed while the tab was hidden** could not be followed: a box
  with no height has nowhere to scroll, and `scroller()` finds nothing to watch.
  Nothing moved the transcript when the tab showed again. A `ResizeObserver` on
  the transcript's holder now anchors again whenever its box changes -- the tab
  shown, the window or the panel resized -- by the same decision as new content
  (`anchorTo`): docked, the end; reading, where the reader was.

**Jump to latest** (`mc-llm-jump`, made by `jumpButton` in the holder, over the
transcript's bottom edge) shows while the reader is undocked *and* away from the
end (`jumpWanted`): a wheel turned up at the end undocks before it scrolls, and
one that scrolls nothing leaves the reader at the end with no button. Pressed,
it docks the transcript and goes to the end (`toLatest`); scrolled back to the
end by hand, it goes. Painted on every scroll, gesture and anchoring
(`paintJump`); its own show and hide are attribute changes, which the content
observer does not hear. A holder that cannot take a child, or a page with no
`createElement`, has no button and follows as before.

**Verified.** `tests/test_llm_studio_js.py` (`TestJumpToLatest`, a box that
scrolls as a browser's does -- clamped, nothing while not drawn, its offset kept):
shown away from the end and never at it, a wheel at the end showing nothing;
pressed, at the end and followed again; a thread opened at its latest message,
the same thread keeping the reader's place; drawn again after a reply landed
while hidden, at the end. The anchoring tests before them pass unchanged. Eight
mutations each fail a test. Not run on real Gradio 4.40 or on the user's machine.

Amended by §56: a wheel turned up no longer undocks before it scrolls -- only
the scroll the reader makes does -- so a wheel that scrolls nothing leaves the
reader docked, and the button shows only once they have scrolled away.

## 48. Each thread's generation settings, more of them, and the thread lists folded (9 November 2026)

> "It seems for LLM studio that my generation settings (like temperature) are
> not being kept. I have to keep setting them again when i return to the
> conversation. These should be kept per conversation. I would also like more
> controls there, surfaced to the interface. Im not able to get random enough
> output, and infact, i get a lot of repetition. Lets surface controls that can
> help with that. Last thing, the favroite threads needs to be collapsed on
> open. Right now, the conversation button opens a menu that has a list of
> threads, and i dont want that at the top level, i should have to open up a
> menu to see those thread and choose what to apply."

**What there was.** Four controls in the pop-up's Generation section --
Temperature, Top-p, Reply tokens, Seed -- that were the *character's*: the same
components as the character editor's sampling, written to the character's file
by `_remember_sampling` whenever one moved, and loaded from it only by a change
of character (`_select_character`). Gradio draws a component at the value it
was built with, and Forge builds the page once, so every page loaded later
showed the package's defaults -- and the tab sent what it showed with every
reply (`_settings` in the payload, which the service let override the
character's). A reload put every reply back at 0.85 while the choice sat in the
file. Worse for the second complaint: a seed typed once stayed in the file while
the box showed -1 again, and a request's -1 meant "no preference", which
`_capture` answered with the file's seed -- every Regenerate the same reply.

**What is built.** `mc_llm_generation.py`:

- **Each thread's choices**, by character and thread, in `generation.json`
  beside `emotions.json` and `start_with.json` -- not in the conversation's
  file, for the emotion's reason (a write there is a revision). Sparse: only
  what the thread chose (`choose`, `for_thread`); `None` forgets one;
  `reset`; a value out of range held at its end as llama-server's soft limits
  hold one (`value_of`); `carry` for a branch (`_branch_from`) -- the same
  conversation carried on; `forget` on delete. A new thread has none.
- **The defaults** (`base`): the package's own for the four (a blank
  `Character`'s: 0.85, 0.95, 512 tokens -- 8,192 since §75 -- a new seed each reply) -- never the
  four in a character's file -- and for the rest llama-server's own order: its
  built-in default (b10621's `common_params_sampling`), the model file's
  recommendation (`general.sampling.*`, read with `mc_gguf.describe`;
  llama-server's `common_init_sampler_from_model` makes it the default of every
  request that does not say, and this extension sets no sampling flag that
  would stop it), then the managed profile's fields (`sampler_arguments`, sent
  with every request). That is what an untouched control shows.
- **Every request reads them where it is built** (`mc_llm_conversation_ops._capture`):
  the four from the thread's choice, else the package's default, under what a
  request names for itself (`settings`, which the external API can still send,
  its allowed names now every `KEYS`); the rest only as chosen
  (`request_fields` -> `ChatRequest.sampling`). A thread's -1 is a choice and
  draws a seed; a request's -1 still says nothing. The conversation read again
  after a change of emotion (`_thread_request`) budgets its window with the
  same reply tokens (`_reply_tokens`), where it used the character's. The tab sends no settings at
  all now (`_send`, `_regenerate`, `_continue`, `_resend` and their row
  handlers lost the four arguments), so a page drawn before a change cannot
  send the old values; the Forge Assistant's panel never sent any.
- **On the wire** a thread's fields go after the profile's, so its choice of
  top-k wins over the catalogue's: `REQUEST_SAMPLER_FIELDS` and
  `request_sampling` in the vendored `llama_client` (a whitelist, as the
  profile's is) and `request_body` in `mc_llm_slot_cache`. `mc_llm_sessions`
  passes `sampling=` to the client only when there is some, as it passes
  `save=`, so a client or a test double from before the keyword is called as it
  always was.

**The controls** are what b10621 reads from a request
(`tools/server/server-schema.cpp`) that bear on variety and repetition, in
three groups drawn two to a row: Temperature, Dynamic temperature, Min-p,
Top-p, XTC and its threshold, Top-k; Repeat penalty, Penalty range, Presence
and Frequency penalty, DRY, DRY range, DRY base, DRY allowed length; Reply
tokens and Seed. Read from llama-server's source, two facts decided the ranges:
the server gives the repetition samplers every token of the prompt
(`server-context.cpp`, `init_sampler`), but each looks back only as far as its
range, **64 tokens** by default -- less than one reply, so a phrase repeated
from an earlier reply was never penalised -- and both ranges are refused below
zero (`set_hard_limits`, no -1 for "the whole context"), so their sliders run
from 0 (off) to 4096 and 8192. Left out: Mirostat (it replaces the rest of the
chain), adaptive-p (it acts only when named in a request's `samplers`),
typical-p and top-nσ.

**In the pop-up** (`mc_llm_chat_panel.py`): the section is built from
`mc_llm_generation.SETTINGS` (`_generation_control`), every control out of
Forge's `ui-config.json` as the seed box is (`do_not_save_to_config`: the host
writes a labelled control's stored value and a slider's range back over what is
built, and these share labels with the tab's other panels). Each control keeps
what it says for the open thread on `input` and again on `release`
(`_generation_chosen`), so the value kept is the last whichever request lands
last; the section is drawn from what is kept as the pop-up opens, after another
character is chosen and after a delete (`_generation_view`); its label says what
the thread chose (`label`: *Generation · Temperature 1.1 · DRY 0.8 · +2*);
**Reset to defaults** forgets them (`_generation_reset`). The character editor
no longer carries the four, and **Save character** leaves the character's file
as it has them.

**The thread lists folded.** Favourites and Threads are folded sections
(`favourites-section`, `threads-section`), folded again every time the pop-up
opens by a handler of their own on the same press (`_thread_lists_folded`) --
`gr.update(open=False)` folds an accordion the user opened, because Gradio
compares it with the component's current value, which the click changed.
Favourites' label counts them and the section is there only once one is
starred (`_favourites_section`, after a star and after a delete). **+ New
thread** moved to the pop-up's head, beside ‹ Back, so starting a thread is
still one tap.

**Found on the way.** On a phone the sliders' labels scrolled *over* the
pop-up's sticky head: Gradio 4.40 draws every labelled control's title at
`--layer-4` (`BlockTitle.svelte`, `position: relative; z-index:
var(--layer-4)`), and the head sat at 2 -- true of the old Seed box too, hidden
until there were sixteen labels. Sheet heads are one layer above it now.

**Verified.** `tests/test_llm_generation.py` (the table against the client's
whitelist and llama-server's limits and defaults; what a thread keeps; `base`
with a stand-in model file and profile; every way of asking in a thread, the
tab's Send, a request's own settings, the seed; the client asked only when there
is something; new threads, branches, deletes); `tests/test_llm_slot_cache.py`
(both clients' bodies: the thread's fields after the profile's, nothing off the
whitelist); `tests/test_llm_panels.py` (`TestTheGenerationSection`,
`TestTheThreadListsAreFolded`, and the `_remember_sampling` tests translated to
the thread: a control kept and drawn back, the character left alone, Save
keeping its sampling, nothing kept without a thread, a thread's random seed);
`tests/test_assistant_v3_js.py` (New chat names no thread);
`tests/test_llm_studio_conversation_css.py` (+ New thread on one line on the
head, a Gradio title scrolled under the head staying under it). **On real Gradio
4.40.0 in Chromium** (`tests/live/llm_studio_conversation_live.py`): both lists
folded as the pop-up opens and folded again after Threads was opened, + New
thread on the head, sixteen sliders, a DRY value typed kept with the thread and
the section relabelled, a value changed behind the page drawn on the next open,
another thread showing its own, + New thread from a tuned thread at the
defaults, and the tuned thread's value there again after the page was loaded
again. Fifty-eight mutations each fail a test (two survived a first pass: one
changed nothing and was replaced; the other found the redraw after another
character was chosen untested, which a test now holds). Not run against a real
llama-server or on the user's machine.

**Then, the same day: the defaults until a thread changes one.**

> "It should be default until I override for a thread. And then kept for that
> thread through sessions"

The first build started a new thread with the settings of the one it was made
from (`like` on `create_thread`, sent by the tab's + New thread and by the
panel's New chat) and took an untouched setting's four from the character's
file. Both went: a new thread starts at the defaults (the service no longer
understands `like`, and neither view sends it), and the four's default is the
package's -- the file's were written by the old sliders, whatever they showed,
a typed seed among them, and nothing shows them any more. A branch still
carries its thread's, being the same conversation. Ten of the fifty-eight
mutations are this round's.

## 49. The pop-up holds its place while its options are used (9 November 2026)

> "A small bug, interacting with the options in the conversation menu often
> makes the menu scroll without me taking action. Let's make the menu hold its
> current position through configuration updates."

**What it was.** §13.2's rule -- a section opened near the foot of the pop-up is
brought into view -- was wired to every press in the pop-up, not to the
opening of a section: `wireSheet` listened for any click, waited 80 ms
(`OPEN_SETTLE_MS`) for "the section to open", and then scrolled the pop-up to
show the section the press had landed in. A press on a control is not an
opening, and the rule's own case for a section taller than the pop-up -- show
its beginning, "where the control you just pressed is" -- is wrong for a
control half way down it. Generation, open, is taller than the pop-up: on a
real Gradio 4.40 page the DRY box near its end, centred at a scroll of 1189 and
pressed, sent the pop-up back to Generation's heading at 353, and the last
slider, at 1639, did the same. A control in a section that ran on below the
fold moved it to show the section's end. The 80 ms landed with the server's
answer -- the section's label, redrawn -- which is why it read as the
configuration update moving the menu.

**What it does now.** Only a press that opens something moves the pop-up: a
section's heading (Gradio 4.40's `button.label-wrap`, read up from the words
inside it, and only once the section is `open` -- a heading that closed its
section moves nothing), and + New and Edit, which open the character editor
elsewhere in it (`REVEALS`). A press on anything in a section -- a slider, a
box, a switch, a row of a list, a button -- leaves the pop-up where the reader
put it (`toggleOf` in `javascript/llm_studio.js`). The Workspace and Model
sheets, which the same listener serves, have nothing a press reveals and
lose nothing.

**Checked.** Gradio's own updates were measured first and move nothing: on the
real page, with the fix, the DRY box pressed and typed into, a slider pressed
and moved by a key, an emotion chosen (its list drawn again), Start's Set, a
thread's star, a Voice switch and a heading pressed to close its section each
left the pop-up's scroll and the control's place in it exactly as they were,
while opening Generation from the top and You at the foot still brought them
into view. The Forge Assistant panel's Emotion submenu, rebuilt the same way
after each choice, keeps its place already: Chromium keeps a box's scroll when
it is emptied and refilled in one go (500 stays 500) and loses it only if
layout is read while it is empty (0), which nothing in that rebuild does.

**Verified.** `tests/test_llm_studio_js.py`: the opened-section arithmetic, now
pressed on the heading (and on the words inside it, and on a heading in a
section inside a section); a control deep in a section taller than the pop-up,
one in a section running below the fold and one in a section scrolled part
way off the top, and a heading that closed its section, each leave it where
it was. `tests/live/llm_studio_conversation_live.py` (opt-in, real Gradio 4.40
in Chromium): the DRY box and the last slider hold, which they did not with
the first build put back, an emotion chosen in a short window holds through
its list's redraw, and Generation's heading still brings it into view. Five
mutations each fail a test. Not run on the user's machine or in a Gecko build.

**While the answer is on its way (9 December 2026).** The live check above
failed in a full run with its live checks on, under four workers' load: the
pop-up, held through an emotion chosen near its foot, ended 4 px from where it
was. Gradio 4.40's HTML and Markdown blocks take a minimum height of 96 px
(`.min`, `--size-24`) from a press until its answer lands, whatever the
event's `show_progress` says (its HTML `Index.svelte`: `min_height` is
`loading_status.status !== "complete"`). On the local page the answer usually
lands before the next frame; on a remote connection -- the user's -- it never
does. With the answer held half a second, as such a connection holds it, the
bar's heading (`#mc-llm-chat-title`, redrawn with every emotion) and the
emotion's one-line status each became 96 px tall, the workspace and the
pop-up grew 60 px, its scroll jumped, and once the answer came scroll
anchoring put it back 4 px short -- on the code before this round too. The
status line had always kept its height, by a minimum of its own that outweighs
Gradio's. Now every HTML and Markdown block of the Conversation's keeps its
own height while it waits (`#mc-llm-studio #mc-llm-chat .prose.min` in
`style.css`); LLM Studio's blocks elsewhere keep Gradio's room, where Setup's
downloads draw their progress. The emotion's choice and its additions draw no
progress of Gradio's (`show_progress="hidden"`), whose spinner would otherwise
stand out of that one-line status over the rows. The live check now holds the
press's answer half a second and asks that the pop-up keep its size and its
place while it waits, as well as after; a check in Chromium puts Gradio's own
rule on the page beside the stylesheet (`tests/test_llm_studio_conversation_css.py`);
seven mutations each fail one, and the pop-up held through three runs of the
live check beside six busy processes.

## 50. The context window: kept, counted, read ahead; Trim and Compact (9 November 2026)

> "i get a lot of delay still between reply. see my very last for example. why
> did it take so loo ng between my submitted message and time to first token?"

> "Yes I like those. Build it. Also I want the ability to see how full my
> context window is, make it something subtle, like where the status message
> is. I would like the ability to adjust the context window before my next
> reply, so for example, if I am approaching 8,000 limit, I can choose to cut
> some of the content and keep keep the 5,000 latest as an example. Also, I
> would like a compacting option as an alternative to that, so instead of
> keeping just the latest, the LLM can summarize the previous content into a
> smaller compact form that is hidden, and slot that hidden content to be read
> instead of the whole window. Maybe make it so I can choose how much to
> compact. Both of these option should not cut off a message"

**What the logs said.** The last message's 33 seconds were llama-server reading
the whole conversation again -- 3,321 tokens at 102 a second on the Intel Arc --
because only 200 of its tokens matched the cache: the conversation had outgrown
the room left for it, and the trimmer (§29's "front moves in steps") moved its
front, so everything after the system prompt began with a different message.
Of that day's new messages in the thread, three of five moved it: the step was
a quarter of the room, estimated at 3.2 characters a token, and the thread's
2,000-character replies made a quarter about two exchanges. The room itself was
small: 8,192 less the thread's Reply tokens (two or three thousand, kept for
500-token replies) less the system prompt, at an estimate a fifth short for a
thread that runs at about four characters a token. Oobabooga, read for
comparison (`modules/chat.py`, August 2026), drops one message a turn, so a full
thread is read in full every message unless its *streaming-llm* switch has
llama-server shift its cache (`--cache-reuse 1 --swa-full`), which llama.cpp
b10621 turns off whenever a vision projector is loaded, as it always is here.

**What is built.** `mc_llm_window` keeps each thread's window -- where it starts,
a summary that stands in for what is before it, the thread's measured ratio --
in `window.json` beside the threads (never in the thread's file, for the
emotion's reason). `mc_llm_conversation_ops._windowed` is where every request in
a thread chooses its window: `_capture` (every reply), `_thread_request` (the
cache update after a change of emotion, a trim, a summary, a move) and
`_cache_request` (after a prefilled reply), each handing the builder the window
whole (`prompt.build(..., trim=False)`, a keyword added to the vendored builder
with `system_message`, which the count shares).

- **Kept, not worked out.** The window starts where it started (`start_of`)
  while it fits, and moves only when it does not -- far enough that it fills
  three quarters of the room (`STEP`), never into the last exchange
  (`last_kept`). A restart, a Regenerate and an edit near the end send the
  window the cache and the saved slot hold.
- **Read ahead.** After each reply (`_update_cache_after` → `_look_ahead`), if
  the next message would not fit with an allowance for it (twice your longest
  recent message, at least 192), the window moves at once and the thread is
  read again in the background through §40's cache update, which a message sent
  meanwhile waits for (`mc_llm_cache_update.wait`). With no server running
  nothing is moved early.
- **Counted.** `mc_llm_tokens.Counter` asks the running server -- `/tokenize`
  for a message, cached by a digest of its text and the model;
  `/apply-template` then `/tokenize` for a whole request -- and falls back to
  the thread's measured ratio (or 3.2) without one, saying which (`exact`).
  A message costs its text, eight tokens of turn markers, and 300 for a still.
- **The reply's room** (`reserve`): a quarter more than the longest of the last
  five replies, at least 256, never more than the thread's Reply tokens; 512
  for a thread with no reply.
- **The meter** (`context_reading`, remembered per thread revision and window):
  `used`, the next message's prompt before it; `limit`; `room`; `reserve`;
  `sent` of `messages`; the summary; a running compaction's progress. In the
  snapshot as `context`, and drawn by LLM Studio from a hidden box
  (`_context_meter`, `context-now`) that `javascript/llm_studio.js` shows at the
  status line's end and asks for again when the line changes (never for its
  own writes or the seconds a busy line counts); a press opens the pop-up at its
  Context section.
- **The Context section** (between Start reply with and Generation): the
  reading; *Keep the latest* (0 to the context in hundreds, three fifths of it
  to start); *Summary length* (100 to 1,500, 300); Trim, Compact, Clear and,
  while compacting, Cancel; the summary, read-only. Its label is `Context ·
  4,401 / 8,192` (`· summary` with one). Commands `set_window`, `compact`,
  `clear_window`, `cancel_compact`, against no revision, refused while a reply is
  written; `keep_latest` decides Trim's start between whole messages.
- **Compact** (`mc_llm_compact`): the span is what the window sends before the
  latest `keep_tokens`; one request in the thread's own frame (its system prompt
  with the earlier summary and the emotion, the span as the window sends it,
  then the instruction as a message of yours) so llama-server reads only the
  instruction; `TEMPERATURE` 0.3, none of the thread's sampling; the summary's
  length asked in words (0.75 a token), cut at 1.5 times it; a heading the model
  adds taken off. Kept only if the span's words are unchanged (a digest);
  `set_summary` starts the window at its end; the thread is read again. Progress
  on the feed (`context` events); a message refused with a sentence meanwhile.
  The console says how many messages and tokens and how long, never a word.
- **Deletes and branches** keep the window on the same messages
  (`mc_llm_window.removed`, from the service after a delete; `carry` from
  `_branch_from`); Delete from here into the summary drops it; a deleted thread
  forgets its window.

**Superseded.** §29's "the front moves in steps of a quarter of the window" for
conversation replies: the builder's `_fit` and `TRIM_STEP` remain in the
vendored package for anything that calls it without a window, and no reply
does. Messages already out of the window when a compaction is asked for are not
read back for it -- reading a long thread's whole past on the Arc would be
minutes.

**Verified.** `tests/test_llm_window.py` (the rules: kept, moved to three
quarters, never into the last exchange, the reserve, Trim's whole messages, the
lookahead, deletes, branches, the file), `tests/test_llm_tokens.py` (exact with a
server, cached, never another model's, a lost server estimated from then on, a
request rendered then counted with its specials, a picture charged),
`tests/test_llm_context_window.py` (through the real service, store and builder:
a long thread begins its prompt the same way message after message; the window
moves after a reply and the next message begins where that read began; a window
counted at the thread's ratio is sent whole; Trim, Clear, a summary's place
before the emotion; Compact in the thread's frame, kept without its heading,
folded into the next, refused messages meanwhile, cancelled, discarded when the
thread changed; the snapshot's reading; deletes and branches),
`tests/test_llm_studio_context.py` and `tests/test_llm_studio_context_js.py`
(LLM Studio's meter, section, actions and wiring), and
`tests/live/llm_studio_conversation_live.py` on real Gradio 4.40: the meter
inside the status line at its right end, a press opening the pop-up at Context,
Trim saying what it kept. Twenty-eight mutations each fail a test. Not run
against a real llama-server or on the user's machine.

## 51. Injection: words a thread leans towards, and the model's control vector (9 November 2026)

> "Is there a way to make a list of words the the LLM becomes more likely to
> include in its response? Like a word injection into the mind of the LLM that
> can be used to subconsciously steer it."

> "Good, and I like all three options, give it a menu for "Injection""

**The three ways put to the user**, and what each is. The **odds**:
llama-server's own `logit_bias`, a number added to a token's score each time
the model picks one -- the model never reads it, nothing in the prompt changes,
and it works on tokens rather than words. A **note** in the system prompt, as
the emotion's is (§40.8): the model reads it, uses the words where they fit,
and a change of it is a new front to the prompt. A **control vector**: a
direction per layer added to the hidden state -- the closest thing to a thought
put into the model -- made from contrasting prompts, given to llama-server only
when it starts and so the model's rather than a thread's.

**The words** (`mc_llm_injection`). Each thread keeps a list beside it
(`injection.json`), for the emotion's reason: a write to the conversation's own
file is a revision. A word or phrase a line, commas parting a line too, a
strength after it when not the default +2 -- signed, or after `:` or `=`, so a
phrase ending in a number stays a phrase -- or `ban`; sixty-four words, each at
most sixty-four characters, the rest named as left out (`parse`). A branch
keeps the list, a deleted thread forgets it, a list back at the defaults leaves
the file. `SET_INJECTION` keeps `words`, `odds` and `prompt` -- each only when
given -- against no revision; the snapshot's `injection` is the list, how each
word reads and the note (`view`).

- **The odds.** `_capture` puts the thread's entries on the request
  (`ChatRequest.injection`) when its odds are on; `mc_llm_sessions._injected`
  reads them into the answering server's tokens as the reply is sent
  (`mc_llm_tokens.for_client`) and hands the client `logit_bias`. The vendored
  client and the cache-saving one take the keyword (`request_bias`, a whitelist
  as `REQUEST_SAMPLER_FIELDS` is; prompt_master/VENDORED_FROM.txt names it). Each
  word is sent as written and with a capital, a space before each, and a word
  made rarer or banned without the space too (`forms`): a boosted token with no
  space joins onto other words, a penalised one is no danger there. Each form
  is read by the server's tokenizer *after another token*
  (`Counter.pieces`, `PIECE_CONTEXT`) -- a tokenizer that puts a space before
  the start of a text answers for ` rain` alone with a lone space first -- and
  a form it splits has its **first piece** changed alone: llama-server would
  change every piece, and a piece like `estry` is inside other words. Two words
  sharing a first piece add up within ±10; a ban wins. When the tokenizer cannot
  be asked the forms are sent as text and the server reads them itself. Nothing
  else carries them: not the cache update, not compaction, not the external API.
- **The note.** `_window_extra` puts it after the summary and before the
  emotion (`[Word choice]`: the words to use where they fit, the words to
  avoid, and not to mention it), for every prompt the thread builds through
  `_windowed` -- every reply, the cache update's read, the look ahead -- and
  compaction's frame, so the cached front is the same for all of them. The
  context reading's memo includes it. A change of the note (`SET_INJECTION`
  compares it before and after) reads the conversation again in the background
  (`ops.rewarm`); a change of the odds alone reads nothing.

**The control vector** (`mc_llm_control_vector`). llama.cpp's
`llama-cvector-generator` makes one from a model and two files of prompts. It
is in none of llama.cpp's Windows release archives -- `tools/CMakeLists.txt`
builds it only when `NOT GGML_BACKEND_DL`, and every release builds the
backends as loadable libraries -- which the b10621 archives this extension
installs confirm: twenty-one programs in the CUDA archive, twenty-two in the
SYCL one, and not that one (read from each archive's central directory). And no
program in them gives a model's per-layer hidden states, which making a vector
needs: `imatrix` keeps squares, `results` keeps logits. So a vector is made
elsewhere and added here; making one inside the extension waits on a generator
the user can run.

- **Read** (`read`): a GGUF of `direction.N` tensors, N from 1, each one row of
  32-bit numbers, all the same width -- the loader's own rules
  (`common_control_vector_load_one`), checked first because a vector llama-server
  will not load stops the model starting. **Fits** (`fits`): its width the
  model's `embedding_length`, no layer past `block_count`.
- **Chosen** per model by its file name (`control_vector.json`): the vector, a
  strength within ±8 (the generator's directions are unit length), and layers,
  by default from about 30% in to the last (llama.cpp's README: better past the
  first ten of thirty-two). `SET_CONTROL_VECTOR` chooses it against no revision.
- **Given** as a copy written with the strength and the layers taken in
  (`applied`: `control_vectors/applied/<digest>.gguf`, the digest of the file's
  stamp and the choice), passed with `--control-vector` -- because
  `--control-vector-scaled` splits `FILE:STRENGTH` at every colon and refuses
  three parts, which a Windows path with its drive gives (`common/arg.cpp`). A
  path with a comma, which the flag reads as a list, starts without it. The flag
  is optional (`OPTIONAL_FLAGS`); a start that fails with it for anything but
  memory sets the vector aside and starts again without it
  (`set_aside_after_failure`), until it is chosen again.
- **Applied**: a change stops the servers of that model when the broker says
  nothing is being written (`mc_broker.llm_busy`), else a thread waits for that,
  up to ten minutes, and the next request starts it with the new copy. The saved
  prompt caches' identity includes the copy (`mc_llm_slot_cache.identity`'s
  `steering`), left out when there is none so a server started as before keeps
  its caches.
- **Added**: an uploaded file is read as a vector before it is copied in, under
  a name made safe and never over another.

Nothing about a vector reaches a log by name: a vector's file name is the
user's (the standing convention).

**The menus.** LLM Studio's Conversation pop-up has an **Injection** section
after Generation (`_injection_view` and the handlers after it): the words box,
*Weigh the odds* and *Tell the model* (`input`, so the section being drawn
never saves), how each word reads (escaped), Save words; then the vector's
drop-down (one that does not fit marked so), Strength, From layer and To layer,
*Add a vector file…*, Apply and where it stands; every control out of Forge's
`ui-config.json`. Its label says what is in force, *· vector* once one is on or
coming. The panel's is docs/22 §3.55.

**Tests.** `tests/test_llm_injection.py` (the list, the forms, the odds, the
note, the store; through the real service and builder: what a reply carries,
the note before the emotion, in the cache update's request and compaction's
frame, the meter counting it, the command, the snapshot, branch and delete; the
reply resolving its words and the clients' bodies), `tests/test_llm_tokens.py`
(pieces read after another token, remembered, read alone when the context does
not stay whole), `tests/test_llm_control_vector.py` (the file, the fit, the
choice, the copy, the flag, the set-aside, the runtime's start, the cache
identity before and after, the stop when idle, adding a file, what the menus
show), `tests/test_llm_studio_injection.py` (the handlers and the wiring) and
three checks in `tests/live/llm_studio_conversation_live.py` on real Gradio
4.40.0. Fifty-six mutations each fail one; three survived a first pass and their
tests were tightened (the file read raw, the cache identity against the formula
before the change, a switch that is not true or false). Not run against a real
llama-server, with a real vector, or on the user's machine.

## 52. The writers' system prompts, kept here and edited from the MiniMax workspace (24 November 2026)

Asked of the system prompt editor Mini Paint NEO drew on 23 November: "those are
related LLM studio IMO ... should it be removed from mini paint and put in
modelswitchrefiner?" It was. Until then an edit to a writer's instructions lived in
Mini Paint and reached Mini Paint's presses alone: this tab's MiniMax H3 workspace
called the same writer (`mc_llm_sessions.minimax`) with no instructions of its own,
so it wrote under the defaults while the Clipboard wrote under the edit.

**One set of instructions for every door.** `mc_llm_instructions.py` keeps the
user's own instructions for the six sets -- FL2VA and Ref2VA, and the one LTX set
for 2.3 and 2.5, each with a picture and without -- in `writer-instructions.json`
in the LLM data folder, and `mc_llm_sessions.minimax` and `ltx` read the set a run
is written under when the run starts (`_instructions`): a request's own
`system_prompt` first (the external API's, docs/21 §6), then the saved set, then the
default. The console line says *under saved instructions*, never the text. Saving
the shipped text unchanged keeps no override; blank and over-long text is refused,
never cut. The external API answers for them (`instructions`, `save_instructions`,
`restore_instructions`, `adopt_instructions`, `capabilities()["keeps_instructions"]`;
docs/21 §6.1), and Mini Paint hands over what it kept, once, stops sending its own,
and opens the same editor from its Clipboard tab and its Send to WanGP prompt
editor.

**The editor.** The workspace's inspector has **System prompt** under *Variant*: it
opens `mcSheet.systemPrompt` (`javascript/mc_sheet.js`, the pop-over every large
editor here shares) on the variant chosen, with a picture's instructions when the
reference frame holds one. A press is the browser's alone (`OPEN_SYSTEM_PROMPT`, no
Gradio round trip); the editor reads and writes over
`POST /model-chain/llm/instructions` (`mc_llm_instructions_api.py`: `describe`,
`save`, `restore`), behind the page's own origin and the conversation routes' key.
It offers **Writer** and **Instructions used** to move between the sets, **Save
override**, **Restore default**, **Reload** and **Close**, and asks about an
unsaved change before it is thrown away or another set is shown.

`tests/test_llm_instructions.py` holds the store, the runs (the workspace's own
through `_enhance`, an external request through the queue), the API, the route on
a real FastAPI app where there is one, and the button; `tests/test_sheet_layout.py`
the editor in Chromium against the route's own answers.

## 53. An Intel start priced at what it took (1 December 2026)

Asked of a crash: two logs, `model_chain.log` and `llama-server.log`, with neither
holding the crash itself. Forge died within seven seconds of 11:22:13 -- every
Generate since 09:29 ran three batches whose next began three to seven seconds
after the last, and the third press's second batch never began -- while system RAM
sat at this extension's 2.0 GB floor for most of the hour before. The language model
on the Arc held 17.1 GB of it, by this extension's own count; at 10:57 its start had
left the machine at 1.7 GB, under the floor. Whether RAM is what killed Forge the
logs cannot say (a press at 10:58 ran with 1.3 GB and finished); Forge's console and
Windows' event log can.

### 53.1 What the admission got wrong, and by how much

The start was admitted exactly as §37 says: 17.1 GB against 17.3 GB safe. Of the
17.1, 15.4 GB was weights and cache, 0.3 GB the compute allowance (192 MiB and
48 KiB a unit of embedding width) and 1.4 GB the projector (its file and a quarter).
llama.cpp's own log itemised 16.1 GB before the projector: 10186 MiB of weights on
the device, 577.5 MiB of embeddings kept on the host -- Gemma 4 ties its output head
to its embeddings, and llama.cpp keeps the input copy on the host beside the
device's -- 5610 MiB of cache, and 149 MiB of compute and output buffers. The
estimate had no term for the host's copy, and the allowance stood in for the rest
on every start, because an Intel start never recorded a measurement: a card's start
corrects its estimate from the VRAM the card lost (`record_observation`), and
nothing outside a process measures shared memory. So the admission's margin of
0.2 GB was smaller than its error, and the machine ended under its floor.

### 53.2 What was built

**llama.cpp's report is the measurement.** `read_offload` reads the compute and
output buffers as well (`_SCRATCH`, by the functions that write them, so the vision
projector's own `reserve_compute_meta` lines stay out; a reserve made again
replaces the one before) and the sequences the context was built for
(`n_seq_max`). `Offload.footprint_bytes` is every buffer the model holds, wherever
it is, and nothing when the report does not itemise both the weights and the cache.
After an Intel start, `_calibrate_shared_memory` records it for the model and
placement, filed under the caches and context llama.cpp built, so the next start of
that placement is admitted at it -- and the warm caches go back to one, then the
context gives ground, when the full set would cross the floor. The charge
(`host_ram_demand`) reads the same calibrated estimate. The ready line says *N GB of
shared system memory, as llama.cpp reported its buffers*, and the status line
*Shared system memory: N GB, as llama.cpp reported it*; without a report both still
say estimated.

**A measurement with several caches prices one.** `record_observation` subtracted
one slot's cache from a measurement and `estimate` added every slot's back, so a
load measured with six caches filed five under the overhead and priced six as
eleven -- on a card as much as on the Arc, wherever a server ran more than one
cache. It subtracts every slot's cache and recurrent state now; the overhead is the
server's, and every other count is priced by the cache arithmetic alone. A stored
calibration taken the old way prices high, the safe direction, until that
placement's next start records it again.

Replayed with the user's figures, the 10:56 start becomes *warm prompt caches
reduced from 6 to 1 to fit the shared system memory that is safe to use*, at
8,192 tokens, and leaves about 4.6 GB more of the machine free.

### 53.3 What it does not do

The floor is unchanged: a start may still take the machine to it, as §37 defines
safe. What the driver takes beyond llama.cpp's own buffers is not counted -- RAM
fell by about 17.6 GB at that start, where llama.cpp itemised 17.4 with the
projector -- and the projector's file-and-a-quarter, 0.1 GB over its real 1.3 GB
there, covers most of it. A model's first Intel start is still admitted at the
estimate. And the setting that put six caches on the Arc was the user's own:
*Warm prompt caches llama-server keeps* was Six, where Automatic keeps one on the
Intel GPU.

`tests/test_llm_sycl.py` (`TestAnIntelStartIsPricedAtWhatItTook`) replays the start
with a llama.cpp report in b10621's own lines; `tests/test_llm_context.py` and
`tests/test_llm_accel.py` hold the arithmetic at six caches and for a hybrid's state.
Eleven mutations each fail a test, and the replay alone fails each of the four that
decide the outcome.


## 54. Qwen4 35B-A3B, a million tokens it is never given less of, and llama.cpp b13007 (6 December 2026)

Asked: Qwen4-35B-A3B from `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` in LLM Studio,
with vision, on whichever device is chosen at the moment -- the RTX 5090, the RTX 3090,
the Intel Arc or the processor -- at the tiers recommended for each (UD-Q5_K_XL on the
5090, UD-IQ4_XS on the 3090, UD-Q3_K_XL or UD-IQ2_XS on the Arc or the processor); every
llama.cpp family moved to one release together, with every model already in use still
working; models kept in folders on any drive, with every download asking where and a move
that copies, checks the copy and only then deletes; the LLM settings out of Forge's
Settings page into a Setup of LLM Studio's own; and of Qwen4's context: "this model is
supposed to have a 1m token context. I really need that ... please protect for it." Then a
redesign of the conversation's settings, per model, with a Thinking mode for Qwen4 that
starts Off. Reading files into a conversation was asked about and left for later (§54.9).
The same day the user's first million-token start on the 5090 showed what the price had
missed, and what the extension misread after it (§54.10).

### 54.1 llama.cpp b13007 for every family

Qwen4 (`qwen4exp`) needs llama.cpp b12971 or later, and the user chose to move every
family together rather than run two releases. `mc_llm_runtime_components.py` pins b13007
for all of them, each archive's size and SHA-256 streamed from the release on the day:
CUDA 12.4 with its cudart (the same cudart archive as b10621's), CUDA 13.5 with its own
(13.3 is gone from the release), the processor build -- flat, `llama-server.exe` and its
`-impl` library at the root -- and SYCL. The extension's pins win over the vendored
`release-manifest.json`, which is left byte for byte as vendored.

**An older build of ours is replaced where it stands.** A runtime folder this extension
downloads carries a release marker now (`.llama-release`); one without it, and without
the mark of a build the user gave it (`.adopted`), is b10621. At its first start with no
other server of ours running from that folder, the pinned build is fetched and swapped
into that very folder, so every path a state file records starts the new build; LLM
Studio says *Updating llama.cpp from b10621 to b13007* while it happens. A failed update
leaves the start on the older build with a line in the log, and a model the older build
cannot read -- Qwen4 -- is refused with a sentence naming the update rather than with
llama.cpp's *unknown model architecture*. An adopted build is never replaced.

**What b13007 reads differently**, each found by reading its source against what this
extension sends, and each handled:

- `--no-mmap` is gone. `--load-mode none` takes its place where the build's help lists
  it; `--no-mmap` only for a build without it; never both.
- Saved prompt caches are version-4 files, with the server's context checkpoints and its
  draft state after the tokens. Only the header is read here, and it is the same at
  version 2, so both are read (`SEQUENCE_VERSIONS`).
- A continued reply's opening is sent back only when asked: every chat request says
  `"echo": true`, so *Start reply with* and the emotion's line are taken off exactly as
  §40.6 does.
- Thinking is turned off in the model's own words. Qwen4's template lists `off` among its
  levels and writes the effort into the prompt, where every other template here reads
  `none`, so `mc_llm_thinking` asks each model in its own word, and the token counter and
  the cache update render with the same words as the reply they stand for. The vendored
  client takes them as `request_fields`, laid over its fixed body (`VENDORED_FROM.txt`).

### 54.2 A million tokens, priced as b13007 allocates it

The estimate (§12, §37, §53) priced a context as its key/value cache plus a flat
allowance sized for 8K contexts. At a million tokens what that allowance never had to
hold is larger than some whole models, so each is its own term now, read from b13007's
source. The first build of these terms missed three, found by the 5090's first
million-token start the same day; they are written here as corrected (§54.10).

- **The cache** is Qwen4's ten attention blocks alone: its other blocks keep a recurrent
  state, and its draft block is cached by MTP's draft context, priced apart below. Beside
  each attention block the sparse-attention indexer keeps its own keys, raw and pooled
  (`indexer_rows`), in the key cache's type. 13,600 bytes a token in q8_0: 13.3 GB at
  1,048,576 tokens (this extension's lines count a GB as 2^30 bytes).
- **The mask** llama.cpp reserves with its compute buffer, f16, one entry for every cell
  a prompt is read against for every token of a micro-batch (`mask_bytes`): 1 GB at a
  million cells. For Qwen4, whose attending blocks build no ordinary mask, it is the
  first of the sparse attention's two of that shape.
- **The selection** (`selection_bytes`): b13007's `build_qsa_sel` scores every pool of
  `compress_ratio` cells (f32), masks the pools no token may see (f16) and writes the
  cells each token attends to as a second mask over every cell --
  `ubatch x (2 x cells + 6 x cells / compress_ratio)`, 1.8 GB at a million cells. The
  first build took the mask for the selection and priced one of the two.
- **The staging.** With a quantized cache, the flash-attention kernels read a prompt
  through an f16 copy of the widest attending block's keys and values (`staging_bytes`):
  2.1 GB at a million cells in q8_0. Up to b10621 it came out of the CUDA pool when a
  long prompt was first read; b13007 reserves it with the compute buffer, at the start,
  on a CUDA card -- the first build priced it as taken later.
- **MTP's draft context** (`draft_bytes`), when the start builds one: an f16 cache of
  the draft block and its indexer at the conversation's length, a compute buffer with a
  mask and a selection as large as the conversation's, and `h_nextn`, a batch of the
  model's hidden states -- 5.6 GB at a million cells. The first build priced none of it.

What a start reserves at its context -- the mask, the selection, on a CUDA card the
staging, and a draft context it built (`_held_at_start`) -- is in every measured start,
so `record_observation` takes it out at the measured context and `estimate` puts it back
at the asked one. An Intel GPU's staging is left in its measurement, as before, because
that backend's buffers were never shown to hold it.

**The experts' share** decides how much moving them to system RAM frees. It is read from
the file's tensor table when that adds up to the file: 88% of Qwen4, where the header's
arithmetic said 98% and would have promised room that was not there.

### 54.3 A required context per model, never shrunk

Every context here could shrink on the way to a start: the catalogue's fixed 8,192, the
automatic sizing to free memory, the cap at the header's own length, and above all the
placement ladder, whose first rung on a short card was the context. The user's
"please protect for it" is a context that is *required*:

**Kept per model** (`mc_llm_model_settings`), where there had been two installation-wide
settings that a catalogue profile silently overrode. The key is what the model is -- the
architecture and the header's `general.name`, else the file's name without its
quantisation and shard -- so a moved file keeps its settings and every size of a model
shares one set. Until somebody sets them a model runs with what it ran with before: a
catalogue model its profile's context and cache types, a file of the user's own the old
Settings page's context in f16, and a model whose native length is the point of it --
Qwen4 (`NATIVE_CONTEXT_ARCHITECTURES`) -- that length, 1,048,576, in q8_0. The cache
types are passed to every start now; the old cache-type settings had been priced by the
estimate and never passed to llama-server.

**Never shrunk.** `required()` is every fixed context; *Automatic* is the one that grows
into the free memory and gives ground first, as every context did before. A long
required context (131,072 tokens or more, `_long_ladder`) gets room from the experts
alone, then leaves MTP's draft context off (§54.10), then gives up the writers' room
(below), then is refused; a short one moves experts, then whole blocks, then goes to
system RAM.

**Refused in a sentence, before anything stops.** `ContextRefused` (kind `card`,
`wangp` or `ram`) is raised before the running server is stopped, so a refused switch
leaves the conversation where it was. It carries the longest context that would fit
(`fits_at`), searched on the same ladder the start would use -- a short trial found on
the short ladder would have offered a context the long one could not place -- and the
Setup offers it as **Start once at N tokens**: `start_once` keeps it in memory for the
model's next start alone, which clears it. Never done for the user. A long required
context on a card is also refused when the experts it would move do not fit in system
RAM above the floor kept free; on the Intel GPU the shortfall of the shared memory that
is safe to use is the refusal (`shortfall_sentence`).

**The writers' room.** A million-token conversation is one cache, and a prompt writer
sent to the same server would push it out. A long required context on a build that
takes `--kv-unified`, `--no-cache-idle-slots` and `--parallel` runs one pool of its
context plus 32,768 cells (`SIDE_CACHE_TOKENS`) shared by two slots; the launcher is
given half the pool a slot, rounded up, which is how llama.cpp divides it.

### 54.4 Qwen4 and WanGP on the 5090

WanGP's rule (§28) sized the language model on WanGP's card against the most WanGP had
held this session, because a video model loads and unloads around every task. For a
million-token Qwen4 on the 5090 that bars the card for the rest of the session the
moment WanGP has generated once. The user chose between two answers: "Qwen4 stops, and
any message you send waits. When WanGP is idle, Qwen4 starts again on the 5090 and picks
the conversation up from its saved cache." So a long required context *steps aside*
(`mc_wangp.steps_aside`):

- its ceiling on WanGP's card is the card less what WanGP holds now less the reserve --
  WanGP's peak again only while WanGP is known to be generating (`cap_now`);
- the watch stops it when free memory falls into the reserve, or when WanGP is
  generating and it holds more than the peak leaves (`_squeeze(..., aside=True)`); a
  reserve the model filled itself, WanGP no bigger than at rest, is said as the model's
  doing (`_ours_filled_it`, §54.10);
- a start refused because WanGP holds room it gives back at rest -- the least WanGP has
  held this session (`Observation.floor`, `room_at_rest`) -- waits, before the request
  takes the card (`_Gpu.acquire` in `mc_llm_sessions`, through `Runtime.wangp_waits`;
  `Runtime._wait_out_wangp` for a caller with nobody to tell): polled every 2 s, started
  once the room has stayed for 10 s (`WANGP_SETTLE_SECONDS`, because WanGP's next queued
  task may be about to load), ended by a cancel, refused after 45 minutes; the status
  line says *Waiting for WanGP to give back ...* once meanwhile (`Runtime.waiting`), and
  the request holds no lock while it waits, because the card's lock is every other
  request's too;
- a card too small even with WanGP at rest is refused at once.

Mini Paint's `generating` is three-valued and comes from the bridge's last hello within
fifteen seconds, so it is often unknown while WanGP is idle; unknown is treated as not
generating, and the watch's reading of free memory is what moves the model.

### 54.5 Saved caches on the models drive

A saved cache (§30) is the conversation's whole key/value cache, written after every
reply: about 15 GB for Qwen4 at a million tokens, into the LLM data folder, on the drive
the user had said was nearly full, with the newest kept whatever it weighed. Once a
default models folder has been chosen they are kept in a folder of their own inside it
(`.prompt-caches`, `directory()`), and a start that saves sweeps the caches kept in any
other of this extension's cache folders (`sweep`), since a server reads only from the
folder it was started with. A save is weighed before it is made -- `n_prompt_tokens`
from `/slots` (b13007's, else the slot's whole context) times the model's cache per
token at the start's types, wherever its blocks run, with each token's own sixteen bytes
and a hybrid model's recurrent state once and again for each checkpoint llama.cpp may
append (`expected_bytes`) -- and made only when it leaves 2 GB free on its drive
(`FREE_LEFT_BYTES`), counting the conversation's previous file and the caches the budget
would remove anyway, which go before the write now rather than after. A save that does
not fit removes nothing and says so in a line naming no folder.

### 54.6 Model folders, a download that asks where, and a move that copies first

**Qwen4 in the catalogue.** *Qwen4 35B-A3B Abliterated* (SC117's Unsloth Dynamic
quantisations, pinned by commit) is eight catalogue tiers, `qwen4-35b-a3b-ud-<tier>`, from
UD-IQ2_XS to UD-Q8_K_XL, each with the same BF16 vision projector (903 MB). Each tier is
two files -- the model and an **n-gram table** llama.cpp maps from the disk as it reads and
never puts on the card -- stored as `model-00001-of-00002.gguf` and
`model-00002-of-00002.gguf`, because llama.cpp finds the second beside the first by that
name. Six of the tiers carry the same 11.5 GB table byte for byte: a model folder keeps it
once (`.shared/<sha256>.gguf`) and every bundle in it holds a hard link, so a second tier
downloaded there costs its own weights only; a drive that cannot hard-link gets a copy and
the step says so, and the table goes once no bundle uses it. The profile is Qwen 3.8 27B's
sampler choices with the model's own 1,048,576 tokens recorded; how much of it a start asks
for is §54.3's.

**A model with tiers.** The catalogue is read as models, each with its tiers smallest
first (`mc_llm_library.groups()`), every id anyone's setup records still valid. Which tier
a device is offered first is the catalogue's `groups` table (`recommended_tier`): a card at
least as large as a size it names gets that tier, a smaller one the largest tier that fits
in nine tenths of it (else the smallest), and the Intel GPU and the processor, which use
the machine's own memory, the tier named for the system. Qwen4: UD-Q5_K_XL from 30 GiB (the
RTX 5090), UD-IQ4_XS from 22 GiB (the RTX 3090), UD-Q3_K_XL for the system. Gemma 4 26B and
Qwen 3.8 27B get the row each calls Recommended -- Q3_K_P from 17 GiB, Q5_K_M from 23 GiB,
and those on the system -- where the library's first build offered each one's first row,
its Quality tier. A model the table says nothing about answers its first row.

**The folders.** LLM Studio keeps a list of model folders in `<LLM data>/data/library.json`.
*Today's folder* -- the models folder it has always scanned -- is on it while it exists
and cannot be taken off. One folder is the default for downloads; until one is chosen,
downloads go where they always went (`models/managed/<id>`), and the Setup asks before the
first (`designated()`). A folder is added only once a small file has been written there and
removed (a permission bit does not say what a network share or a virus scanner allows), and
refused, in a sentence, when it is a file, relative, inside another model folder or holding
one (its models would be listed twice), one of the extension's own, or not writable. Taking
one off deletes nothing, and is refused for today's folder and for the folder of the model
LLM Studio is set to use. Today's folder keeps its catalogue models in `managed/<id>/` as
before; any other holds them directly, `D:\Models\<id>\`; a bundle is recognised by its
`installed.json` wherever it is. Every list of models reads every folder, the default's
first; a split file of one's own is one entry and a projector never one. The extension's
own folders inside a model folder -- `.downloads`, `.moving`, `.shared`, `.prompt-caches`
(§54.5) -- and a bundle set aside while a newer copy replaces it (`<id>.previous`) are never
listed, counted or moved.

**A download asks where.** Every download names a folder (`download(managed_id, folder)`).
For each folder the Setup is told what the download would add to that drive -- a shared
table already there costs nothing -- and whether it fits with 5% (at least 512 MB) to spare
(`targets(managed_id)`); one that does not says how much it needs and has. The download is
staged in `<folder>/.downloads/<id>/` on that same drive, every file checked against its
SHA-256 and renamed into place, so a full drive or a failure never leaves half a model in
the folder; Stop keeps what has arrived. A file the machine already has with the same bytes
(the shared table, the projector Gemma 26B's tiers share) is linked or copied rather than
downloaded, and checked like the rest. A model already on disk anywhere is not downloaded
again. A download never selects a model or starts anything.

**A move copies, checks, then deletes.** `move(model, folder)`: a catalogue model's whole
bundle, or a file of one's own with its other part and its projector, keeping its place
relative to its folder. *Copy* into `<folder>/.moving/` on the drive moved to, *Check
SHA-256* (a catalogue file against the hash it was downloaded with, a file of one's own
against the original's, read while copying), *Point LLM Studio at the copy* -- or *Restart
from the copy* when the model is running -- and only then *Delete the original*. Everything
LLM Studio records about the model moves with it (`repoint`): the installation's and every
role's model and projector, the control vector chosen for it, and the file a device runs
(§54.7). A file a program still holds is tried for a few seconds and then left, said in the
step, and deleted at the next start. Stop, a copy that does not check, or a restart from the
copy that fails leaves the original where it was, LLM Studio naming it, and takes the copy
away. Refused in a sentence: a folder not on the list or not writable, a name already taken
there, not enough room, a model not whole on disk or being downloaded, a second move, and a
running model the caller gives no way to restart.

**After a restart of the computer.** Before the page is built, what an interrupted download
or move left is put right (`recover()`, from `model_chain._recover_llm_models` at
`on_before_ui`; it asks only which files are there): a half-made copy is taken away and the
original kept; a copy LLM Studio already names is kept and the original deleted; a finished
download's leftovers go, a paused one stays to carry on; a bundle set aside is put back or
removed. Saved prompt caches are never touched.

**The control vector, kept per model.** A choice (§51) was kept under the model file's
name, and every catalogue model's file is `model.gguf`, so all of them shared one choice: a
vector chosen for one was handed to whichever started next. It is kept by the model's
identity now (`key_of`): a catalogue model by its id wherever its folder is, a file of one's
own by where it is, carried by a move. A choice kept the old way is carried over once, to
every model of that file name here that the vector fits; a name no model here has is dropped
(the log gives the count, never a name).

### 54.7 LLM Studio's Setup, the Quick switch and the Settings page

**The Setup** (`mc_llm_setup_panel`, the Setup tab `mc_llm_studio` builds; the mockup the user
approved on 2026-12-06: "setup mockup approved, build it"). One page, in the screen's order:
the running line; **Run on**, a tile per device -- each card once, the Intel GPU, the
processor -- with its memory and the file it runs; **Model** (the chooser by group, the file
each device runs with Change…, and *A file of your own…*, which keeps today's paths);
**Context**; **Prompt writers**; **Sharing the cards** and **Advanced**, folded; and beside
them **Model folders** and **Loaded now**. A card's four entries in the old device list are
one tile: how much of the model goes on the card is Advanced -> *Weights on the card*
(`PREF_WEIGHTS` in the preferences file; Automatic, All or do not start, Every expert in RAM,
None, compute only -- the old Mixed Aggressive, GPU / VRAM Only, Mixed Minimum and Mixed
Conservative, `_PREFIX_OF`), kept and recorded on the card in use.

**A press prices; a switch records and starts.** Pressing a tile prices that device and
stops nothing (`price`, `plan`): what goes on the card, in system RAM and read from disk as
it is used (the shared n-gram table), from the runtime's own estimate on a card and from
`_host_estimate` on the Intel GPU and the processor, where the runtime's estimate is zero;
the whole blocks a partial offload leaves in RAM are counted with the experts
(`_blocks_in_ram`). **Switch** (`switch`) prices again, records the device, its llama.cpp
build and the file, and starts the model the way Load does; a start refused or failed puts
every record back and takes a *Start once* length back, and the device's file is remembered
only once a start has run (`_remember_file`). A refusal records nothing and stops nothing,
and offers only what its reason allows: *Switch when WanGP is idle* (recorded without a
start, the next message waiting for WanGP, §54.4), *Start once at N tokens* (§54.3), *Try
again*. **A reply being written refuses a switch** (`busy`: `mc_broker.active()` holding an
LLM workload), as the managed switch's `Busy` always did, so the weights are never taken out
from under a request; an image on the card is no reason to refuse. The **Quick switch**
(`build_quick_switch`, the model sheet that was, behind LLM Studio's Model button) is the
same plan in a line or two with the same buttons, drawn again each time it opens; its
*Download …* opens the Setup at the download row for the same device and model.

**Download and Move.** A device whose file is not on disk shows the download row. The first
time no models folder has been chosen it asks for one -- a drive, the roomiest preselected, a
folder on it with Browse, *Use this folder* -- which becomes the default for downloads;
after that it is *Download to* (every folder with its free space, the default preselected
where the file fits, a folder that cannot hold it saying why), *Make this the default for
downloads* and one *Download and use* with Gradio's progress and Cancel, the library doing
the work (§54.6) and the status line showing its steps. A cancelled download keeps what
arrived -- `mc_llm_managed_models` keeps a cancelled download's part files -- and the next
press carries on from it (the page's first draft said the half-downloaded file was gone,
which it never was). A finished download keeps the file for the device and switches, priced
and refusable like any switch. Model folders' *Move…* copies, checks, restarts only the
servers that ran from the original and deletes it; a restart that fails leaves no server on
the copy and puts everything back. There is no button to take a folder off the list.

**Every choice is saved as it is made.** Each control writes the option it wrote on the
Settings page, key and value -- never its label (`write_option`; a stored label is still read
as its value, `chosen`) -- and a number as it is typed. Every pick, every number and the
hidden nomination are bound with `trigger_mode="always_last"` (`mc_llm_ui.CHOSEN_TRIGGER`,
the Conversation panel's too; the trap in CLAUDE.md), because Gradio 4.40 drops a change
made while another is pending; the actions keep `"once"`, so a second press of Switch, Start
once, Download and use or Move while the first runs is ignored. Gradio 4.40's `Number` has no
blur event (change, input, submit, focus), so the first build's numbers, saved on blur, were
saved on Enter alone on a real page; they are saved through `input` now. `build()` returns
every control it draws, and `tests/test_llm_setup_panel.py` holds that every setting the
Settings page gave up is written by one of them and that every option the Setup writes is
one the host registered, since Forge's `Options.set` refuses any other.

**The file each device runs** (`mc_llm_device_files`). One model, and the file each device
runs: per model group and per device, a catalogue id or the path of a file of the user's
own, kept in `<LLM data>/data/device-files.json`. It is kept by the device's *place* -- a
card by its index, the Intel GPU by its SYCL ordinal, the processor -- and not by the whole
device token, which also says how a card holds its weights (`gpu:0`, `mixed_aggressive:0`,
`minimum:0`): that is Advanced -> Weights on the card, and a change of it is no change of
file (`place_of`). Unset, a device runs what the library recommends for its memory: a card
is asked by its own total VRAM, the Intel GPU and the processor as the machine's memory
(`mc_llm_library.recommended_tier`), and a card that is not there gets nothing. A move's
`repoint` follows into it; catalogue ids are left alone, being the same wherever their
folder is.

**The Settings page.** Settings -> Model Chain: LLM Studio keeps only *Show the LLM Studio
tab*, whose line says the rest is in LLM Studio -> Setup. Every other LLM Studio setting is
registered as it was, key and default, in a section the host stores and never draws
(`LLM_HIDDEN_SECTION`, id None -- the host's way for a setting it keeps and does not show,
as the theme's records are), so a saved value is read as before and every reader of the
option keeps working; `model_chain.LLM_STORED` lists them. Four of them have no control any
more -- the context sizing, the context size and the two cache types are the defaults
`mc_llm_model_settings` reads for a file of the user's own (§54.3) -- and *LLM context /
VRAM buffer* none at all, because nothing reads it. The old *LLM models folder*
(`mc_llm_paths.OPT_MODELS`) has none either: it still says which folder is *today's
folder*, and another is added to the library's list of folders (§54.6) rather than put in
its place.

### 54.8 The Conversation pop-up as screens, defaults per model, and Thinking for Qwen4

**Screens.** The user: "the views are hard to navigate ... top layer to nest: new
thread, system prompt, character, generation settings that are simple not the
complicated ones like repeat and penalty". The pop-up's folded sections (§46) are
screens now: each a `gr.Column` (`mc-llm-chat-screen-<name>`, class `mc-llm-screen`),
shown by the stylesheet from the pop-up's `data-mc-screen`, which
`javascript/llm_studio.js` keeps as a stack of steps (`goTo`, `goBack`, `goHome`,
`stepsTo`), so moving between screens asks nothing of the server. A step in starts at
the screen's top and a step back puts back the scroll it left; ‹ is the old back
button, a trusted press taken in the capture phase while there is a step to go back,
and on the top screen it closes the pop-up as before -- a tap outside presses it
untrusted, so it always closes. A handler that has to send the pop-up somewhere (a
step back after a character is saved, the top after one is deleted) writes the place
into a hidden HTML channel (`mc-llm-chat-conversation-nav`, `data-mc-go` with a stamp,
because an equal string is no change to Gradio), and the page goes. Opening a thread
from *All threads* goes home with the pop-up open, so the change shows on its card.
§49's rule is narrower still: only a step moves the scroll.

**One system prompt editor.** "there is already a full page system prompt editor, can
you make sure we reuse that whenever we want to edit? i tried to make it a common
component". The System prompt card's Edit… and the character editor's System prompt
row open `forgeAssistant.systemEditor` -- the character's editor drawn on the shared
pop-over (§52; `mcSheet.systemPrompt` is the writers' instructions, another thing) --
and Save character no longer writes `system`: the override box and *Copy into
override* are gone, so the prompt changes in one place. The editor dispatches
`mc:system-prompt-saved` after a save or a restore (`syncStudio`), and the page
presses a hidden button that draws the card and the row again. The other long texts
-- a character's Greeting and Context, Injection's words, You's About you -- are
hidden boxes with a row the page opens in `mcSheet.prompt` (name
`conversation-text`, one text size for the four); without the sheet the boxes are
shown and typed into.

**Defaults per model.** The user's answers: "1. per model 2. 512". `mc_llm_generation`
keeps each model's defaults in `generation-defaults.json`, keyed as
`mc_llm_model_settings` keys a model (architecture and `general.name`, else the file's
name without quantisation and shard), and a thread's own choices in `generation.json`
as before (§48); a setting a thread has not chosen is its model's default, read where
every request is built. The model is the one LLM Studio is set to run
(`current()`, from `mc_llm_runtime.config().model`). A default starts at the model's
recommended value: Qwen4's card (`qwen4exp`) for any Qwen4 file -- 0.7 / 0.8 / 20 / 0
with a presence penalty of 1.5 without thinking, 1.0 / 0.95 / 20 / 0 with none with
it, 131,072 reply tokens -- else the file's own `general.sampling.*`, else
llama.cpp's, and **512** reply tokens where nothing names one (8,192 since 2026-12-12,
§75). LLM Studio's own
0.85 temperature is gone with that. A seed is *New each reply* or *Same every reply*;
a stored −1 is forgotten.

**Thinking, for Qwen4** (`mc_llm_thinking`). Off, Low, High, Extra high per thread,
Off for a new thread and in Qwen4's defaults ("keep off as default"; the card's own is
High), offered only for `qwen4exp`. The launcher keeps starting llama-server with
`--reasoning off --reasoning-budget 0`, and a reply that thinks overrides both for
itself, which b13007's `oaicompat_chat_params_parse` allows (read from its
`server-common.cpp`): `chat_template_kwargs.enable_thinking` true sets the request's
own `enable_thinking`, `reasoning_effort` "low" | "high" | "xhigh" goes into the
template's kwargs, and `reasoning_budget_tokens` replaces the server's budget -- a
request without it gets the server's 0, which ends the thinking at once. So a thinking
request is `reasoning_effort`, `chat_template_kwargs: {"enable_thinking": true,
"preserve_thinking": <Keep earlier thinking>}` and `reasoning_budget_tokens: <Thinking
length>` (`architecture_fields`), laid over the client's off fields (§54.1), and its
`max_tokens` is the reply length plus the thinking length, never more than the context
(`_reply_budget`), since llama.cpp counts both against it. The reasoning streams as
`delta.reasoning_content` (the server's `--reasoning-format` is its default, `auto`),
read by the vendored client's `assistant_parts` into an `on_reasoning` callback, never
into the answer; `mc_llm_sessions` sends it on as `THINKING` events. It is kept in the
conversation file's extras under `thinking`, keyed by a digest of the answer it came
before, written in the reply's own write, so it is no revision of its own (the
emotion's trap), and pruned to the replies that still have it at the thread's next
write. While Keep earlier thinking is on, a past reply goes back with its
`reasoning_content` (`with_reasoning`), so the next prompt renders as the server's
cache holds it. Qwen4's template writes the effort into the prompt's first line, so
every rendering that stands for a reply -- the reply, the token counter's
`/apply-template`, the cache update, the look-ahead, compaction -- carries the thread's
own thinking fields, and a change of them reads the conversation again in the
background, as a change of emotion does. Speech, Copy and Send to Voice Box read only
the answer.

**Typed values kept.** Gradio 4.40's default `trigger_mode="once"` drops a control's
change while one is pending, and a 0.9 typed quickly into a slider's box was kept as
its first key, 0. Every generation control says `trigger_mode="always_last"`
(`CHOSEN_TRIGGER`). The live check (`tests/live/llm_studio_conversation_live.py`,
rewritten for the screens, 43 checks) fails with the old mode, on stock Gradio 4.40
and on Forge's patched bundle.

### 54.9 Not built: reading files into a conversation, for Qwen4 on the 5090

Asked about with the rest and set aside at the user's word, as a note for later, and
specifically for Qwen4 on the 5090. What limits it is reading speed, not context: a
ten-page PDF is about 5,000 tokens, a minute and a half to two before the first word on
the Arc and a second or two on the 5090, and with saved caches that is paid once per
thread. What it would take: the text drawn out of the file in Forge's process (no model
needed), sent as a part of the message, with the thread's window (§50) and compaction
already handling the length.

### 54.10 The first million-token start on the 5090

The user tried Qwen4 at its required 1,048,576 tokens on the RTX 5090 the day it was
built, and sent both logs: every start failed the same way, and the extension misread
what it saw afterwards.

**What the logs showed.** Four starts at 1,081,344 cells (the conversation and the
writers' room). A second into each, llama.cpp's own fit (`common_params_fit_impl`)
projected 31.9 to 34.1 GB on the card against 30.3 GB free: 1.6 to 3.9 GB short before
the vision projector's 1.1 GB. A start that names its layers -- this extension always
passes `-ngl` -- is not adjusted by that fit: it says so and goes on. The last one's load
report put 32,714 MiB of buffers on the card, with the projector's worst case of 1,134
MiB to come, against 30,991 MiB free: 2,857 MiB did not fit. On Windows the CUDA driver's
system-memory fallback kept the rest in shared system memory, read over PCIe on every
token, and the card read 0.3 GB free. The report's compute buffers -- 5,324 MiB for the
conversation's context, 2,989.5 for the draft's -- are the terms §54.2 lacked: the
selection, the staging b13007 reserves at the start, and MTP's draft context; priced now,
each matches the report within a percent.

**What it misread afterwards.**

- *The calibration.* A CUDA start is recorded at the free VRAM it took. With the
  overflow in shared memory that is the whole card, whatever was allocated, and filed it
  would have priced the next start at nearly 8 GB of overhead. A start is filed now at
  the larger of the card's reading and llama.cpp's own account of its buffers plus what
  the card lost before llama.cpp measured -- its CUDA context, about 0.74 GB on the 5090
  (31.0 GB free before the server, 30.3 at the fit) -- less the vision projector, which
  is priced apart and was priced twice (`_calibration_reading`). Every calibration of a
  sparse-attention model from before stays unread (`/qsa` on its signature), and a start
  that built a draft context says `/draft` on its own.
- *The WanGP watch.* The reserve gone, it said "WanGP has grown into the 2.0 GB kept for
  it" about an idle WanGP and stopped the server mid-reply, for the next message to
  start the same placement again. Every reading now keeps the floor before it
  (`Observation.rested`); a reserve gone with WanGP within half a gigabyte of that floor
  is the model's doing (`_ours_filled_it`), said as such, and the next start is placed by
  what this one took. With no reading before it, only a WanGP holding next to nothing is
  known not to have grown.
- *The load report.* "llama.cpp settled on a 1,081,344 token context, not the 1,048,576
  asked for": llama.cpp reports a shared pool's whole for each sequence, so the
  comparison is with the pool's cells (`stream_cells`). "82% of the weights are in system
  RAM … check nvidia-smi": Qwen4's per-layer n-gram table is on the host by design and
  the plan had moved experts there too, so the warning now needs the card to hold less
  than 90% of what was planned for it and the placement to have moved no experts
  (`_took_what_was_planned`). An overflow is said in its own numbers, read per context
  from the report (`Offload.overflow_bytes`).

**What was built.**

- The price of §54.2: `selection_bytes`, the staging held at the start on a CUDA card,
  `draft_bytes` and `draft_hidden_bytes`, from what `mc_gguf` now reads of the draft
  block, the indexer and the pools (`draft_attention`, `embedding_length_out`,
  `compress_ratio`).
- The ladder (§54.3): a long required context gives up MTP's draft context after every
  expert and before the writers' room, with a note on the status line. The negotiation
  records it (`Negotiation.draft_given_up`) and the start leaves MTP's flags off
  (`_plan_for`) -- read off the negotiation, because a model with no draft blocks has a
  placement without a draft too, and keeps the MTP it was given. A warm server is
  compared with the plan as chosen, so a warm turn does not restart it over a draft left
  off, and the refusal's longest-that-fits is searched without the draft.
- The guard (`_ProjectionGuard`): the start's own log, read from where the start began,
  for the projection, for up to a minute. When the projection, what it leaves out (the
  projector's estimate, the draft's `h_nextn`), what is kept on the card for others --
  read before the server exists, so llama.cpp's CUDA context is not counted twice -- and
  256 MiB more come to more than the free memory llama.cpp named, the server is ended
  before the weights load and the start is tried again with that many bytes more
  reserve: the rung a failed start already took, now with the number. A build that
  writes no projection, the Intel GPU and the processor are not guarded.

**Not run on the user's machine.** Priced as the logs found the 5090 -- about 29 GB to
spend once what others hold and WanGP's 2 GB are kept -- the draft does not fit beside a
million tokens even with every expert in system RAM, so the next start is likely to
leave MTP off and bring some experts back to the card. The `llama.cpp reports` line, any
guard line and MTP's note are the first things to read.

**Not done.** The fused selection (`fused_top_k_mask`, which llama.cpp probes per
device) writes the selection once; it is priced as the unfused path, the larger, which is
what the 5090 ran. The draft is given up only once every expert is in system RAM, so a
card that could hold MTP or more experts holds MTP; which is faster was not measured.

## 55. Every notice in the log (6 December 2026)

The user: "i need all errors in logs. it flashes some red text but you don't see it in
logs?" Until then LLM Studio's red and amber lines reached `model_chain.log` only when
the code behind them logged as well, and the most common one did not: `ui.failure(exc)`,
which turns an exception into the words of a red notice, wrote its traceback at DEBUG,
which the logger, at INFO, drops before the file or the console sees it. A failed run
logged its words and never its cause.

`mc_log_shown` is the one place a red or amber line becomes a log line:

- **`ui.notice`** with `kind` `warn` or `error` hands its words to
  `mc_log_shown.shown`, named for the screen whose module asked (`surface_of` and the
  table `SURFACES`: *LLM Studio's Setup*, *LLM Studio's Conversation*, the MiniMax,
  Krea and Prompt Studio workspaces, else *LLM Studio*; the Voice Box, Voice Chat,
  LoRA Details and its Mix, the LoRA dialog and Creative Mode the same way). The line
  is `Model Chain: <where> showed: <words>`, at WARNING for amber and ERROR for red,
  its markup taken out, its entities read, folded onto one line and cut at 500
  characters. `info`, `ok` and the busy lines are what the page says while things go
  right, and are not written.
- **Once.** The key is the place, the level and the words, and every sighting moves
  the window, so a line redrawn on every poll is one line, and another only after five
  minutes off the screen (`first`, 256 remembered).
- **`ui.failure`** writes the failure through `mc_log_shown.failed`: `Model Chain:
  <where> failed: <Type>: <words>` at WARNING, with the traceback unless the failure
  is a sentence and nothing more, once; then `explained(words)`, so the notice that
  shows those words -- alone or inside a longer sentence, on this screen or another,
  from the server or a page -- adds no line of its own while it keeps being shown. A
  sentence and nothing more (`sentence_only`) is an exception this extension raises
  with a sentence for the screen (a name ending `Refused`, `Refusal` or `Rejected`,
  or one of `SENTENCE_TYPES`), what llama-server answered as the vendored client words
  it (`LLM error:`, `LLM HTTP `, `LLM connection failed:`), or a connection that went
  or never came, its cause included; its traceback would say only where the sentence
  was written.
- **A run's failure** (`mc_llm_sessions`): every `FAILED` event carries the exception
  (`Event.error`, never shown), and the *LLM run failed — <label> after Ns* line it
  already wrote at WARNING now says the type and carries the traceback by the same
  rule, then explains its words.
- **What a line quotes** is left out: everything between double quotation marks --
  straight, curly or angled -- becomes `“…”`, because a message names a thing of the
  user's there (a sample, a render, a library file). A message that names one outside
  quotes hands the log a sentence of its own: `mc_lora_render.notice`'s `logged`, *a
  library CSV could not be read: <why>*. Absolute paths are `NoPaths`'s, as on every
  line.
- **Nothing raises.** A log line that cannot be written is never the reason a screen
  did not draw.

The same module writes LoRA Details' notices (`mc_lora_render.notice`), Creative
Mode's hints (`scripts/model_chain_krea_creative.py`) and the Gallery Quadrant's
refusals (`_refused`, as *the Gallery Quadrant*); a page script's own lines come in
through the Forge Assistant's journal (docs/22 §3.61) and are written by
`mc_log_shown.shown` too.

Two failures drew nothing red at all. A Gradio event of this extension's that raised
was Gradio's to print, on the console only, and the page was told *Error*.
`mc_log_uncaught` wraps Gradio 4.40's `route_utils.call_process_api` at app start --
the queue and the `/run/predict` route an event with `queue=False` takes both call it
-- and for a failure whose handler is this extension's (its code in this folder,
`functools.partial` unwrapped) or whose traceback passes through it, writes `Model
Chain: a page event failed in <module.function>: <Type>: <words>` at ERROR with the
traceback, once a window, and raises it again so Gradio tells the page as before; a
cancelled event is no `Exception` and never reaches it. A thread of this extension's
that stops on an error is the other: a `threading.excepthook`, chained to the one
before it, writes *a background thread (<name>) stopped on an error* the same way.
Both come off at script unload, Gradio's function and the earlier hook put back.

Tests: `tests/test_log_shown.py` (the module, `ui.notice` and `ui.failure`, the runs,
LoRA Details, Creative Mode, the Gallery Quadrant, and the wrapper and the hook against
a stand-in of `gradio.route_utils`), and `tests/test_log_uncaught_live.py`, which runs
`tests/live/log_uncaught_live.py` on a real Gradio 4.40 server when `MC_GRADIO_PYTHON`
names one: a queued event and a `queue=False` event that raise are one ERROR line each
with its traceback, a second failure is no second line, the page is told it failed, an
event that answers is answered, and once the wrapper is off nothing is written.
Seventy-three mutations of the server side each fail a test, and six of the wrapper
-- the failure swallowed, one key for every event, nothing wrapped, nothing put back,
WARNING for ERROR, no traceback -- each fail the live check.

## 56. Docked until the reader scrolls (6 December 2026)

Amended by §57 the same day: a scroll that came with the box and its content as
they were is no longer the reader's; only their hand makes a scroll theirs.

> "the chat conversation view keep undocking from bottom, so i have to keep
> tapping jump to last reply to see whats new. Please make it so it always shows
> the last reply unless I explicitly scroll. It seems like a screen resize or
> window resize or some other actions cause it to lose the dock. I need to dock
> the stick until I explicitly start scrolling the page."

The rule is the Forge Assistant's (docs/22 §3.62), written here in
`javascript/llm_studio.js`: `watch`, `scrolled`, `wheeled`, `hold`, `letGo`,
`follow`, `paintDock`, `observeContent`. What undocked LLM Studio's transcript
was what undocked the panel's -- a gesture read as leaving before it scrolled
anything (a wheel turned up, Ctrl with the wheel, a finger's 4 px, ↑, Page Up,
Home), and the browser's scroll anchoring -- and two things of its own:

- **Its scroller, while a reply was pending.** `scroller()` took the first box
  that overflowed. While a reply is pending Gradio 4.40's Chatbot draws a line
  for screen readers (`span.sr-only`, absolutely placed) after the messages;
  its containing block is the wrapper *around* the scroller, so the wrapper and
  the transcript's own box -- `overflow: hidden`, style.css -- overflowed by
  the whole thread for as long as it showed, and the transcript's own box was
  taken. A script can scroll a box the reader cannot: moved to its end, it
  carried the whole transcript up out of its frame (26 of about 120 frames of
  a streamed reply on the test page), and a second dock state on it, docked,
  painted Jump to latest hidden against the first. Only a box the browser lets
  the reader scroll is the scroller now (`scrollable`: `overflow-y` auto,
  scroll or overlay; a page with no styles to ask is taken at its overflow).
- **Changes of size it did not hear.** The holder alone was observed; a
  message that grew with no node added -- a picture, a formula, a row shown by
  a class -- moved the end and nothing followed. The scroller and what it holds
  are observed too (`observeContent`, observed again only when they change).

**The rule**: undocked only by a scroll the reader makes, upward and away from
the end -- theirs when their hand was heard in the last `HOLD_MS` (300 ms: a
wheel turned up, a finger, a press, a key that reads back) or when the box and
its content were as they were (`note`); any other scroll is the layout's and,
docked, the transcript goes back to its end. The hand holds the transcript
still and is let go of 300 ms after it was last heard (`letGoLater`, one timer
at a time), when a docked transcript goes to the latest. Ctrl or Cmd with the
wheel is ignored, two fingers are a pinch, a wheel or one finger pushing down
at the end docks. No scroll anchoring while docked (`overflow-anchor: none`
inline, given back while reading). Jump to latest and a thread opened drop the
hold.

**Verified.** `tests/test_llm_studio_js.py::TestDockedUntilTheReaderScrolls`
(21, with a clock and timers the scenario moves) and the anchoring and jump
tests before it, translated where a gesture used to leave; the harnesses are
handed to node on standard input, because the script and a harness together
passed Linux's 128 KiB limit on one argument. On a real Gradio 4.40 page in
Chromium, `tests/live/llm_studio_dock_live.py` (run by
`tests/test_llm_studio_dock_live.py` when `MC_GRADIO_PYTHON` names a venv, on
stock 4.40 and, with `MC_FORGE_ROOT`, on Forge's patched bundle): the panel's
own layout -- the workspace the script measures to the window, its stage, the
Chatbot, a composer -- opened at the end; four window sizes; a message above
that grows and shrinks; a reply streamed through Gradio's queue, every frame
drawn at the end and never undocked, the transcript's own box never scrolled; a
wheel that scrolls nothing (with Ctrl and without); a press during which a reply
lands, held and then followed; a wheel that scrolls up (undocked, the anchoring
back, Jump to latest shown); a reply and a resize while reading (nothing moved);
Jump to latest, and the next reply followed. On the previous script the
transcript's own box was scrolled in 26 frames of the stream and the wheel that
scrolled nothing undocked it, the next reply left unfollowed. Mutations of the
rule each fail a node test. Not run in a Gecko build or on the user's machine.

## 57. Only the reader's own hand undocks (6 December 2026)

> "i updated and restarted, it didnt work. I noticed that simply entering the
> input field of the send box, it causes the "jump to latest" button to show. I
> think there is still shifting and scrolling or something happening. Again i
> only want the docking to stop when i explicitly scroll away, it should not be
> any other event but me touching the screen, dpad, or scroll wheel. No other
> event should un dock it."
>
> "Its actually when i type the first character ... That's when the jump to
> button shows up again, indicating that somehow, typing into the field caused
> the undock"

**What undocked it.** §56 counted two kinds of scroll as the reader's: one made
while their hand was heard, and one that came with the box and its content as
they were (`same`, for a scroll bar in a browser that tells the page nothing of
the press). The composer made the second kind on every key. Gradio 4.40's
Textbox fits itself to what is typed in its `resize`, run on every `input` and
every change of value: it sets the text area's height to one pixel, reads its
scroll height and sets the height back, all in one go. In between, the composer
is shorter and the transcript -- which takes what the workspace has left --
taller, and the forced layout pulls the transcript's scroll into the smaller
range; when the composer is back the transcript is its own size again and the
scroll stays where it was pulled. After a key, then, the transcript was the
same size as before and a few pixels short of its end, and the rule read the
scroll event as the reader leaving. Found on a real Gradio 4.40 page with the
panel's own composer -- one line that grows to six, no container, beside Send
-- in Chromium: on main's script the first character left it 8 px short and
undocked with Jump to latest shown, exactly as reported; on the real panel
built by `mc_llm_chat_panel.build()` the second character did it, 6 px, because
the first had shrunk the box from the two lines its placeholder wrapped to.

**The rule** (`scrolled`, `held`, `handDown`, `handUp`, `wireHands`): a scroll
is the reader's only while their hand is on the transcript -- a wheel turned up
over it, a finger on it, a mouse's or a pen's press on it (the scroll bar's
thumb included), a key that reads back (↑, Page Up, Home, Shift+Space) pressed
on it or with nothing focused, or a scroll the hand is making. Every other
scroll is the layout's, whatever changed with it, and docked, the transcript
goes back to its end. The hand is held for `HOLD_MS` (300 ms) after it was last
heard, and a mouse's or a pen's press for as long as it is down -- a thumb can
rest on the scroll bar longer than that before it drags -- then 300 ms more
after it is let go, anywhere on the page (`pointerup`, `pointercancel`). A
release the page was not told of is the next move with no button down, or the
window losing focus; Jump to latest and another thread drop a press still down.
A finger's press is not held past the finger: its scroll comes as a stream of
moves and scrolls, each heard again, and a finger resting on the glass does not
keep the latest reply off the screen. A key with nothing focused goes to the
page rather than to the transcript, and the browser scrolls the box last
pressed with it, so the page's own key listener holds the transcript for it; a
key typed in a box never does. Coming down to the end docks whoever made the
scroll: there is nothing to lose by following from the end.

What this gives up: a browser that reports no press on its scroll bar (none
known: Chromium sends `pointerdown` and `pointerup` to the scroller for a press
on its scroll bar) would have its scroll bar dragged up put back at the end,
and a find-in-page that scrolls up to a word does not undock either. The user
named the hands that count, and those two are not among them.

**Verified.** `tests/test_llm_studio_js.py`: the anchoring tests and
`TestDockedUntilTheReaderScrolls` translated where a reader's scroll had come
with no hand (each now turns the wheel first), the size-unchanged scroll
translated to the layout's, and nine new tests -- the composer fitting itself,
a scroll with no hand, a press held still and let go, a release the page was
not told of (a move with no button, a pen's press and the window's blur, a
cancelled pointer), a finger's press, a key with nothing focused and one typed
in a box, Jump to latest and another thread dropping a press, and a scroll
down to the end with no hand. On a real Gradio 4.40 page,
`tests/live/llm_studio_dock_live.py` now builds the panel's own composer row
and types a key, more keys, three lines with Shift+Enter and the box emptied,
holds a press for 600 ms while a reply lands, and presses Page Up with nothing
focused; on stock Gradio and Forge's patched bundle every check holds, and on
main's script the first key undocked it and every later check failed. Sixteen
mutations of the rule each fail a node test, and three the live check. Not run
in a Gecko build or on the user's machine.

## 58. The Conversation as a messaging app draws one (6 December 2026)

> "for vision capable models, i need an option that lets the model see all
> images in a thread, or just the last one ive shared. By default, it should be
> just the last. I want this option in the conversations menu somewhere that
> makes sense, as well in the flyout menu "..." somewhere near the auto attach
> image option"
>
> "after i attach an image to a message, the next message has it already
> attached, but its no visible in the UI that a image is attached ... Also need
> to add the attached image to the edit pop up when i edit a message i
> previously sent with an image ... I want the conversation view to have a
> scroll bar just like that one we added to the gear icon ... this page needs to
> work more like imessage / other mobile message apps. I shoudl be able to not
> only resize the text in the conversation, but resize the text in the input
> field i use to send. If i type something that is long the input field should
> grow as it wraps text. I noticed the chat sender and replier profile image
> bubble is often cut off the letter it inserts by default. Like the letters
> "bc" are cut off ... Dont remove any features, i really like that i can tap
> any message and get options, but my big problem right now is font size and
> text editing, because its so small right now."
>
> "i want message input box in chat to be full width, make a row below contain
> the buttons, send, microphone, attachment icon, and images that are attached
> ... ofcourse order it so send is to the right, make a smart order, but the
> message in out field should not share horizontal space"

### 58.1 Which pictures the model sees, per thread

The rule since handoff 30 -- the newest picture as a still, every older one as
its text under a note -- was Setup's alone (*Show the model every picture*). It
is each thread's now (`mc_llm_window`): `pictures` is `last` or `every`, kept in
`window.json` beside the thread's front and summary, so a choice asks for no
revision and changes none; a thread that has not chosen follows Setup, whose
default is the last. A branch takes the choice with it. The command is
`SET_PICTURES` (`pictures`, or `sight`: `now`, `all`), taken even while a reply
is written -- that reply was built already -- and a change reads the
conversation again in the background (`ops.rewarm`), because another set of
stills is another front for every later prompt. The pop-up's first screen has
**Pictures the model sees** (`_pictures_control`, out of Forge's
`ui-config.json` as every per-thread control is) with a note under it; the
panel has **⋯ → Pictures ›** beside Auto Attach (docs/22 §3.64).

**Out of view** (`sight`). A picture the model is still shown goes with the
next message whatever is attached, and nothing on screen said so -- the user's
"already attached ... not visible". So whatever the next message carries is
drawn over the composer (`_pictures_strip`: up to four thumbnails, the rest
counted, *Goes with your next message too*), and its ✕ (`sight: now`) puts
every picture sent so far out of view: `stills` and `in_view` count only the
pictures on messages from `sight` on, so their messages go on the wire as text,
the meter and compaction stop charging for them, and a picture sent afterwards
is shown as usual. A delete or a branch moves `sight` with the messages. The
note under the choice says how many earlier pictures are out of view, with
**Show again** (`sight: all`). Under *The last one* a picture waiting in the
composer is the newest and replaces the one in view, so a `:has()` rule takes
the strip away while one waits; under *Every one* both go, and it stays.

Found on the way: `stills` asked whether a message held a picture by its inline
copy alone, which a message whose picture is on disk never holds until its
request is built -- so a window counted every picture at nothing
(`mc_llm_window.pictured`).

### 58.2 The edit pop-up shows the message's picture

The message editor (`javascript/mc_message_editor.js`) takes `picture` --
`{src}`, `{load}` for one fetched first, or `{missing: true}` -- and draws it
over the words, at most 30% of the room the glass gives the dialog (64 to 280
pixels), never named when it cannot be shown. A second Edit replaces the
dialog: the first message's picture, and its "unavailable", are taken off at
once, and a late answer of the first fetch is dropped (`pictureTicket`). LLM
Studio hands it the picture Gradio draws in the edit row's chip
(`editPicture`, `pictureIn`): the row, its words and its picture arrive in one
update and the picture's element can follow the row by a frame, so the dialog
waits up to three seconds for it, then says it is unavailable. It also takes
`textSize`, the conversation's typing size, never under 16 pixels. (LLM Studio
opens the dialog no more since §61, the same week: its edit row is the editor,
and the picture is the one in that row's chip. The Forge Assistant's panel still
hands the dialog its `picture` and `textSize`.)

### 58.3 Text sizes, the box that grows, and the faces

**Two sizes, this browser's** (`javascript/mc_text_size.js`, shared with the
panel): Messages and Typing, 12 to 40 pixels, kept per view and kind in
`localStorage` (and on the page when the browser keeps nothing). **Aa** on the
header opens them under it (`openTextSizes`): a dialog over the transcript and
under the sheets, the first slider focused, Escape or a press outside closing
it. A size is a custom property on `#mc-llm-studio` with an attribute saying one
is chosen (`data-mc-message-size`, `data-mc-typing-size`); the stylesheet reads
the message size as Gradio's own `--chatbot-body-text-size` declared on the
transcript -- nearer than the body, where Gradio's Chatbot writes it -- and the
typing size on the send box and the edit row's box. Every write is only of what
changed, because it runs on every update the host makes.

**The Settings page's Conversation text size reaches this tab** at last
(`mc_assistant_settings.style`), keyed `:not([data-mc-*-size])` so the two never
apply at once. Its first version lost on a real page: Forge links `style.css`
before `</body>` (`ui_gradio_extensions.reload_javascript`), after everything
Gradio draws -- the Settings page's `<style>` among it -- so the box's 16-pixel
floor, two ids and an element like the Settings rule, won the tie. The `:not`
is an attribute's weight more.

**The send box grows** a line at a time to 35% of the workspace's measured
height (`--mc-llm-available`; never under 4.4 em), then scrolls inside itself.
Gradio fits a box to `max_lines` lines of its own 21 pixels whatever the text
size, so the old six held a bigger typing size to three or four lines:
`COMPOSER_MAX_LINES` is 20, and the stylesheet's `max-height` -- which caps an
inline height whatever its weight -- is the ceiling that holds. Gradio fits a
box only on `input`, so a new typing size left a box it had sized at the old
size's height until the next key; `refitTyping` asks Gradio's own listener with
an `input` that does not bubble. The placeholder is one word, *Message…*: the
old one said the two keys too and, at a larger size or on a phone, wrapped, so
an empty box stood two to four lines tall (Chromium counts a wrapped
placeholder in the text area's scroll height).

**The faces.** `mc_llm_attachments.file_data` gave Gradio `file=...`, and Gradio
puts the page's root -- which has no slash at its end -- in front of every file
URL (`processing_utils.add_root_url`), so the address was
`https://host:7860file=...`: no face ever loaded, and the browser drew the
picture's alternative text, Gradio's "bot avatar", cut to the circle -- the
user's "bc". The URL starts with `/file=` now. The letter is drawn at its size
where Pillow can size its font (10.1 and later), cut to its own ink and centred
on it; faces drawn by the earlier build are drawn again under a new name
(`AVATAR_DRAWING`). Gradio pads an avatar's picture six pixels inside the ring it
draws, which in a circle two letters wide left a twelve-pixel disc: `padding: 0`.

**The bubbles**: rounded 1.15 em with the speaker's own bottom corner tucked in,
yours a fill a step from the page towards its ink with an edge in the accent,
the reply the neutral surface; the text box inside the bubble paints nothing.
The 2 px accent stripe drawn on the text box -- a padding's width in from the
bubble's edge -- is gone.

### 58.4 The composer: the box on its own line

At the user's word, the composer is a `gr.Column(scale=0)` with the box first,
the whole width, and the tools in a row under it (`composer-tools`): the
paperclip and the picture it picked, then the microphone's track and Send
pushed to the right (`margin-left: auto` on the track), Stop in Send's place.
`scale=0` because Gradio writes a column's share inline (`flex-grow`), and at 1
the composer took the transcript's room. The edit row is laid out the same way
(`gr.Column(scale=0)`, `composer-stack`): *✎ Editing* on a line over its box,
then the paperclip and the message's picture, Cancel and Save -- Save at the
right end, where Send is, in the dialog's order. The label was in the tools at
first, and beside a picture, Cancel and Save the row was wider than a phone.
Its words had been about nine pixels: Gradio puts an HTML block's classes on
the block and again on the prose inside it, and the words were a third element
with the class, so `0.85em` was taken three times; it is taken once now, at
0.9 em. The edit box grows as the send box does.

On a phone 360 pixels wide the paperclip, a picture, the microphone's track and
Send came to ten pixels more than the row. The track is a gesture two handles
across and Send must stay whole, so the picture's chip gives way (`flex: 0 1
auto`; the picture is cropped to the chip anyway). And Aa on the header had left
the character's name two letters and an ellipsis at that width: under 400 pixels
the header's gap and its chips' side padding are smaller, and the name is whole.
Prompt Studio's and MiniMax's composers are rows still, with the old cap of a
third of the stage.

**Verified.** `tests/test_llm_thread_pictures.py`,
`tests/test_llm_studio_pictures_js.py` and `tests/test_assistant_pictures_js.py`
hold 58.1 (eighty-two mutations each failing one);
`tests/test_message_editor_js.py`, `tests/test_text_size_js.py`,
`tests/test_assistant_text_size_js.py`, `tests/test_llm_studio_text_size.py` and
`tests/test_llm_attachments.py` hold the rest, ninety mutations of 58.2 to 58.4
each failing a test (four survived a first pass -- a second edit's frame shown
with the first's picture or its "unavailable", Aa wired three times, which opens
the panel on a press as once does, and the panel's sizes applied only when
asked -- and their tests were tightened). On a real Gradio 4.40 page,
`tests/live/llm_studio_text_size_live.py` (run by
`tests/test_llm_studio_text_size_live.py` when `MC_GRADIO_PYTHON` is set) builds
the panel itself with `style.css` linked as Forge links it -- Gradio's `css=`
prefixes every rule with a heavier copy and drops every `@supports` block, so a
check through it is not Forge's cascade -- and holds 25 checks on stock Gradio
and the same 25 on Forge's patched bundle, with one more there that the bundle
served is Forge's: the faces loaded and whole, the sizes and their
order against the Settings page and the floor, the sliders, the box growing line
by line to its share and refitting, the composer and the edit row laid out on a
desktop and on phones of 412 and 360 pixels, a picture picked on both, the
header's name, the bubbles light and dark, the strip, and the edit pop-up's
picture. With the chip's and the header's narrow-phone rules undone, exactly
their two checks fail. The dock check's composer is rebuilt in the new shape
and holds on both bundles, and the Conversation check now draws the faces (it
had stubbed them out, blaming the stand-in for the missing slash). Not run in a
Gecko build or on the user's machine.

## 59. A picture attached is shown, sent once and gone (7 December 2026)

> "I changed the setting that should let the model see all previous images,
> but it cannot ... Even when i leave the setting on and send images, it says
> it only sees the last.
>
> Also, the UI is not what i want. You made the images that were previous show
> up in that line, and the line incorrectly goes full width.
>
> Also, when i tap the paper clip attachment icon, then i see that the previous
> image is attached. It should not ... In conversation mode, after an image is
> attached and sent, it should not stay attached.
>
> Images that are previous in the conversation dont need that wide strip line.
> Maybe a very subtle hint somewhere that says "All previous images included"
> or something like that, but no need to have that strip. And i want the
> currently attached image to always show. It shouldn't have to be revealed by
> tapping that attachment button ... i want the buttons and the image to have
> the same height. Shrink the image so it fits the row and not displace it."

### 59.1 What a request carries, and a line in the log that says so

*Every one* sends every picture in the window, and that was so before this
round: through the real service, store and request builder with only the model
stood in, a thread under *Every one* sends a still for each picture in view
(`TestWhatEachRequestSends` in `tests/test_llm_thread_pictures.py`), and on a
real Gradio 4.40 page the third message of the live check went with all three
pictures of its thread. What the model answers about how many it sees is the
model's, and a model reads its own earlier answers back with the thread -- a
thread in which it said it sees one picture at a time goes on saying so. A
reply's request can be told from its answer now: a reply in a thread with
pictures writes one line, counts only (`_note_pictures` in
`mc_llm_conversation_ops`):

```
LLM conversation reply — 3 of the thread's 5 pictures sent (every one); 2 out of view
```

naming the choice, and where each picture not sent is: *out of view* (the
pop-up's Stop showing), *before the window's front*, or *not found in the
attachments folder* when the request was built. A thread with no picture adds no
line.

### 59.2 The chip was emptied once per start: Gradio spends an update's value

The picture "already attached" at the next paperclip was the server's clear.
Every message's first yield emptied and hid the composer's picture with one
update, `SENT = gr.update(value=None, visible=False)`, kept at module level --
and Gradio 4.40's `postprocess_update_dict` takes `value` out of the very dict
it is handed (`update_dict.pop("value", ...)`). The first message after Forge
started emptied the chip; every later one sent `{visible: false}` alone, which
hid the chip with its picture still in it, and the next message carried that
picture again, out of sight -- a copy of it saved with each message of words
alone -- until the paperclip showed the chip once more. Found by the queue's own
messages on a plain Gradio 4.40 page: the first message's update carried
`"value": null`, the second message's the same update without it. With a fresh
update per message (`_sent()`), twenty-four ways of attaching and sending -- the
chip there from the start or shown by a paperclip first, the upload held back by
the browser or not, Send pressed at once or 300 ms after the picture showed, by a
script or by a real click -- all empty the chip; with the kept one, only the
first message of each start did.

An update with no `value` loses nothing and may be kept (`_UNTOUCHED`, which is
compared by identity). `tests/test_gradio_updates.py` reads every module of the
extension for a `gr.update(...)` carrying `value=` that runs once -- at the top
of a module, in a class body, as a default argument or a decorator -- and finds
none.

### 59.3 A Send pressed while the picture uploads waits for it

The other half, separate from the clear: a Gradio image chip holds nothing while
its upload is in flight -- `ImageUploader` sets its value to null as the upload
starts, and to the picture only once it has landed -- so a Send pressed in
between went without the picture, and the picture landed in the chip a moment
later to go with the next message instead (the real panel on real Gradio 4.40,
on both bundles: the first message saved without its picture, the second -- and,
under §59.2's clear, the third -- with it). `javascript/llm_studio.js` holds such
a press (`HOLDS`, `onSendPress`, `onBoxKey`, `holdUntilUploaded`): on the
window's capture phase, before Gradio's own listeners, a click of Send -- or of
the edit row's Save -- Enter in the one-line send box, or the click Ctrl+Enter
makes, made while the chip shows Gradio's upload progress (`.uploading`), is
cancelled; the button is marked `data-mc-waiting="upload"` (faded, a progress
cursor) and `aria-busy`; a MutationObserver on the chip waits
for the progress to go and, 60 ms later (`UPLOAD_SETTLE_MS`, Gradio draws the
picture a frame after it takes the progress away), presses the button itself if
the picture is there. A second press while it waits adds nothing. An upload that
ends with no picture sends nothing: *The picture did not upload, so nothing was
sent. Attach it again, or send the words alone.* One still going after two
minutes (`UPLOAD_WAIT_MS`) lets the press go and sends nothing: *The picture is
still uploading, so nothing was sent. Press Send again once it shows.* Both are
amber on the status line and in the log (`mcShown.say`). Shift+Enter, a
composition's Enter and the edit box -- two lines, from which no key sends --
are left alone. (§60, 7 December 2026, made Enter send nothing on this page and
took the hold's key half, `onBoxKey`, away with it; §61 put both back the same
day, and the edit box is one line tall since, so an Enter there is a press of
Save and held as one: `HOLDS` names each hold's box.)

### 59.4 The picture in the row, always, as tall as the buttons

The chip was a block Python showed when the paperclip was pressed, so a picture
it held -- the one the clear had left -- appeared at the next paperclip, and one
just picked stood taller than the row it was in. Now the paperclip opens the
browser's picker itself, inside the press (`wirePicker`: the chip's file input
clicked there, where a browser lets a page open one; 60 ms later for a chip not
drawn yet), and the stylesheet decides what the chip looks like by what it
holds, for a chip the script has marked (`data-mc-llm-chip`): empty, it is drawn
out of sight and out of the row -- one pixel, clipped, transparent, no pointer,
and `display: block !important` over Gradio's `display: none` for a hidden
block, so its input is there to click -- and holding a picture or an upload, it
is shown at once, stretched to the row's height (`align-self: stretch`, the
buttons setting it), 2.75 em wide, the picture cropped to it, Gradio's ✕ small
in its corner, breathing while it uploads. A page whose script never ran goes by
Python's visibility as before, the paperclip showing Gradio's upload target. The
display contract's one exception, in `tests/test_llm_panels.py`, is a selector
naming `[data-mc-llm-chip]`.

### 59.5 The strip is a few quiet words

`_pictures_strip` draws no thumbnails now: a button in the tools row, after the
paperclip and the picture and before the microphone -- a drawn picture glyph,
then *Last picture included* under *The last one*, *All 17 previous pictures
included* under *Every one* (*Previous picture included* for one), at 0.8 of the
row's size and a little faded -- with a sentence for its title. Its block
(`pictures-line`) is a container taking only what the tools and Send leave
(`flex: 1 1 0%`, `overflow: hidden !important` over the overflow Gradio writes
inline on an HTML block): under 13 of its own em the words give way to the count
alone, and under 2.6 em it shows nothing -- the longest words, *All 117 previous
pictures included*, take 12.6 em, measured on the real page, so they are whole
or absent, never cut. Under *The last one* a `:has()` rule hides it while a
picture waits in the composer, which is then the last one.

A press on it opens the Conversation pop-up at its top (`openPictures`): the
chip pressed only when the pop-up is not open, the steps put at the top screen,
and the pictures' card -- the choice, the note under it with **Stop showing**
and **Show again** (`_pictures_note`) -- brought into view by the smallest move
(`showCard`, the in-view rule's `sectionScroll`, the card's place read off the
screen). Kept there while the pop-up is drawn (`revealPictures`): Gradio draws
the top screen several times after the press -- on the real page its content was
1,103 pixels tall, then 1,452, then 1,278, the browser clamping the scroll, then
1,401, all within half a second of the press. The first build scrolled the card
into view once, and the cards drawn after it pushed it out; the second watched
until the pop-up had kept its size for three looks and stopped in a lull, which
on the real page left the card wholly under the pop-up's foot (the pop-up 16 to
844 pixels, the card 852 to 935, the scroll at 336 where the card needed 429).
So it watches for six seconds (`PICTURES_TRIES` looks a tenth of a second apart)
and, through a ResizeObserver on the top screen, before the browser paints
whenever the screen changes size; and it ends at once when the reader scrolls,
presses or types in the pop-up (`wheel`, `touchstart`, `pointerdown`, `keydown`,
heard on its capture phase), when the pop-up closes or leaves its top screen, or
when the line is pressed again -- the scroll is theirs from then on.

The panel's half is docs/22 §3.65: the same words in its toolbar, before Send,
opening ⋯ → Pictures.

**Verified.** In node: `tests/test_llm_studio_upload_hold_js.py` (26 tests:
the press and the keys held, the button's mark, the settle, a picture that
never comes and one that is late, the edit row's Save, the wiring once),
`tests/test_llm_studio_pictures_js.py` (29: the press, the pop-up at its top,
the card kept in view -- an answer seconds later, a screen still growing, a
change before the next look, the reader's four ways of taking the scroll, a
pop-up closed, moved on or opening late, the watch's end and its listeners), the
picker's in `tests/test_llm_studio_js.py`, and `tests/test_assistant_pictures_js.py`
for the panel. In Python: `tests/test_llm_thread_pictures.py` (the log's line,
eight tests, and three messages in a row each emptying the chip, Gradio's
spending of the last update copied between them), `tests/test_gradio_updates.py`
(the reading of a module, and the extension), and the display contract in
`tests/test_llm_panels.py`. Eighty-nine mutations, each failing a test but one
shown equivalent: twenty-seven of the hold (the equivalent: the edit box taken
for a key box, which no key sends from), four of the picker, six of the press on
the line, fifteen of the watch, twelve of the panel's line, eighteen of the
Python, and seven of the fresh clear and its guard. On a real Gradio 4.40 page,
`tests/live/llm_studio_text_size_live.py` holds 31 checks on stock Gradio and 32
on Forge's patched bundle, among them: the line between the paperclip and the
microphone with no picture of the thread's drawn, an empty chip out of sight and
out of reach, a picture picked shown at once at the row's height with the row no
taller, the line stepping aside under *The last one* while a picture waits, the
chip empty after a message, the pop-up opened at its top with the card in view,
*Every one* chosen there and said in the line, a Send pressed while the
upload was held by the browser's route waiting -- nothing asked of the model
while it waited -- and going with the picture, the next message carrying none,
and on phones of 412 and 360 pixels the count alone or nothing, never a word cut
short. Not run in a Gecko build or on the user's machine.

## 60. Enter is a new line in the Conversation (7 December 2026)

*Undone the same day (§61): Enter sends again, at the user's word. What is kept
from here is Ctrl/Cmd+Enter as the button in the edit row's box and Start reply
with's, and the message editor's Ctrl+Enter going no further than its box
(§60.3).*

> "for the input fields for the conversation view in llm studio, please make it
> so enter is new line. i never want to send by pressing enter on this page.
> the flyout menu can stay how it is."

### 60.1 Which boxes, and what does what they did

The boxes words are written in, on LLM Studio's Conversation: the send box
(`mc-llm-chat-message`), the edit row's box (`mc-llm-chat-editor`), *Start reply
with*'s (`mc-llm-chat-start-text`) and the message editor opened from the tab
(`mc_message_editor.js`). In every one of them Enter starts a new line, Shift,
Alt or neither, and **Ctrl+Enter** (⌘+Enter) is the box's button: Send, the
edit row's Save, Set, the editor's Done. Escape in the send box stops a reply
as before; in the other two it stops nothing, having no Stop.

Kept as they were: the boxes of one line by intent -- a thread's title, an
emotion's line and the search (each an `<input>`), and a character's name and
yours (a text area one line tall, Gradio's default, where a line break would end
up in the name). None of them sends a message, and Enter there is what it was.
The Forge Assistant's panel keeps its keys at the user's word ("the flyout menu
can stay how it is"): Enter sends, Shift+Enter breaks the line, and the editor
opened from it keeps Enter for Done.

### 60.2 How: Gradio's Enter never reaches it

Gradio 4.40's Textbox hears Enter as a `keypress` on the text area
(`Textbox.svelte`, `handle_keypress`): in a box declared one line tall -- the
send box and Start reply with are -- Enter is cancelled and submitted, and in a
taller one Shift+Enter is, whether or not anything listens for `submit`; either
way no line is broken. So `javascript/llm_studio.js` stops that `keypress` for
the four boxes on the window's capture phase, before Gradio's listener on the
box (`NEW_LINE_BOXES`, `newLineBox`, `onConversationEnter`, wired once by
`wireEnter`), and cancels nothing: the browser breaks the line itself. A box
Gradio draws again is the same holder by id, so it is heard as well.

On the server, the send box is bound to no `submit` and Start reply with's box
to no `submit` either (`mc_llm_chat_panel.build`): Send and Set are the only
ways, each pressed by hand or by Ctrl/Cmd+Enter, which `wireComposer` makes a
click on the button -- now for the edit row and Start reply with too
(`CONVERSATION_ACTIONS`). So the speech marker's registration covers four runs
where it covered five: the send box's `submit` was the fifth.

The upload hold of §59.3 lost its key half (`onBoxKey`, `holdOfBox`,
`oneLine`): every press it can hold is a click -- the button, the click
Ctrl/Cmd+Enter makes, or the editor's Done pressing Save -- so a Send made while
the picture uploads still waits for it, whichever way it was made, and an Enter
in the meantime is a new line.

### 60.3 The editor: Enter as the opener asks, and Ctrl+Enter is the dialog's

`mcMessageEditor.open` takes `enter: "newline"` (LLM Studio asks for it; the
panel does not): Enter, Shift or not, is a new line and Ctrl/Cmd+Enter is Done,
and the line under the box says so -- *Enter starts a new line. Ctrl+Enter is
Done.* -- where it says *Enter is Done. Shift+Enter starts a new line.* for an
opener that does not ask; each open says its own (`newLines`, `DONE_HINT`,
`NEW_LINE_HINT`).

Found on the way: Forge's `script.js` listens on the document for Ctrl+Enter
and presses the tab's Generate, and the editor's own Ctrl+Enter, Done until
then too, went on to it. Its `keyed` stops the chord's propagation now, in
either mode, so a Done never presses Generate behind the dialog. The send box,
the edit row and Start reply with stop it already (`wireComposer` stops what it
presses).

**Verified.** In node: `tests/test_llm_studio_enter_js.py` (12: the send box's
Enter, Shift+Enter and Alt+Enter are new lines and send nothing, Ctrl/Cmd+Enter
sends, another key is Gradio's; the edit row's and Start reply with's boxes
break the line and save or set on Ctrl+Enter, Escape stops nothing there; a name
drawn one line tall, a one-line input and another workspace's composer keep
Gradio's Enter; wired once, and a box drawn again heard too), the hold's
translated in `tests/test_llm_studio_upload_hold_js.py` (Enter while a picture
uploads is a new line and sends nothing; Ctrl+Enter's click held), and the
editor's in `tests/test_message_editor_js.py` (Enter a new line and Ctrl or Cmd
Done; the line under the box; an open that does not ask has Enter as Done again;
Ctrl+Enter goes no further than the box). In Python:
`tests/test_llm_studio_enter.py` (the send box and Start reply with listen for no
`submit`, no box words are written in has one, a thread's title and an emotion's
line still take Enter) and `tests/test_voice_ui.py` (four runs share the speech
marker). Twenty-four mutations, each failing a test: ten of the key's capture,
four of Ctrl+Enter's buttons, one of the editor asked for, one of the hold's
Save, six of the editor and two of the server. On a real Gradio 4.40 page,
`tests/live/llm_studio_enter_live.py` (run by `tests/test_llm_studio_enter_live.py`
when `MC_GRADIO_PYTHON` is set) walks the panel itself with Playwright's
keyboard and holds 8 checks on stock Gradio and 9 on Forge's patched bundle:
Enter and Shift+Enter break the line in the send box, which grows, and nothing
is asked of the model; Ctrl+Enter sends the words with their line breaks; Edit's
pop-up keeps Enter as a new line and says so, and its Ctrl+Enter is Done; Start
reply with breaks the line and sets on Ctrl+Enter; and a stand-in of Forge's own
Ctrl+Enter, listening on the document, never hears one of them. Not run in a
Gecko build or on the user's machine.

## 61. Enter sends again, and a message is edited in the send box's place (7 December 2026)

> "Actually, let's restore pressing enter to send. I want to undo that change.
> Also, now that we have a pretty good edit view thanks to text resize, lets
> remove that edit pop up. I noticed that the editable text shows up in the
> input field anyways, so lets make it so, edits take place in the normal prompt
> input field, and when done editing, whatever was in there before gets
> returned."

### 61.1 Enter sends, as it did before §60

§60 is undone. The send box (`mc-llm-chat-message`) and Start reply with's
(`mc-llm-chat-start-text`) are bound to `submit` again beside Send and Set, and
both are one line tall, so Gradio's own `handle_keypress` sends on Enter and
leaves Shift+Enter to the browser's line break. Nothing of the page's stands
between the key and Gradio: `NEW_LINE_BOXES`, `newLineBox`,
`onConversationEnter` and `wireEnter` are gone. Ctrl/Cmd+Enter stays the box's
button (`wireComposer`), and goes no further than the box, so Forge's own
Ctrl+Enter -- the tab's Generate, from the document -- never hears it. The
speech marker covers five reply runs again, the send box's `submit` the fifth.
The upload hold's key half is back (`onBoxKey`, `holdOfBox`, `oneLine`): Enter
in a one-line box while its chip uploads is held as a press of its button, and
Shift+Enter is left alone.

The message editor (`mc_message_editor.js`) loses `enter: "newline"` (`newLines`,
`DONE_HINT`, `NEW_LINE_HINT`) -- only LLM Studio asked for it, and LLM Studio
opens it no more (§61.2) -- and says *Enter is Done. Shift+Enter starts a new
line.* again. What §60.3 found stays: `keyed` stops Ctrl+Enter's propagation,
so a Done made with the chord never presses Generate behind the dialog, which
the Forge Assistant's panel still opens.

### 61.2 The edit row is the editor

LLM Studio's Edit has drawn its row in the composer's place since §19.3 -- *✎
Editing* over a box drawn as the send box is (§58.4), the paperclip and the
message's picture, Cancel and Save -- with the composer put out of sight while
it shows, never emptied. From §58.2 the message editor's dialog opened over that
row with the row's words and picture, and pressed the row's Save or Cancel with
its answer; the words the user saw "in the input field anyways" were the row's,
behind the dialog. So nothing moved: the dialog no longer opens (`wireEditor`,
`openEditor`, `editPicture`, `pictureIn`, `typingSize` and the `EDIT_*`
constants are gone from `llm_studio.js`), and the row does by itself what the
dialog did for it.

* **The keys are the send box's.** The row's box (`mc-llm-chat-editor`) is one
  line tall, as the send box is, and grows as it does (`max_lines` the
  composer's), so Enter is Gradio's submit, bound to `_commit_edit` beside Save,
  and Shift+Enter a new line. Ctrl/Cmd+Enter presses Save and Escape presses
  Cancel (`CONVERSATION_ACTIONS`, `wireComposer`; an input method's Escape is
  the composition's). A Save made while a new picture uploads in the row's chip
  waits for it, as Send does (§59.3).
* **The keyboard.** `wireEditRow` watches the row's `class` and `style` --
  Gradio shows and hides a column by a class -- and asks `offsetParent`. When
  the row appears, a frame later, because the row and its words arrive in one
  update and the observer can run on the first of them, the box takes the
  keyboard with the caret at the end of the words and the box scrolled to them,
  as the dialog's box did (`startEdit`). When the row goes after an edit ended
  from the box's own keys -- Enter, Ctrl/Cmd+Enter or Escape, with no other key
  or press since (`noteEditKey`, on the window's capture phase, so a key the
  hold takes still counts) -- the send box takes the keyboard back, the caret at
  the end of what was left there (`endEdit`), so a half-written message can be
  gone on with at once, and on a phone the keyboard does not go down and come up
  again. An edit ended by a press, a row put away by something else (another
  window's change, a refresh) and a keyboard that went elsewhere in the meantime
  are left alone.
* **What was there before is there after.** No step of an edit -- Edit, Save,
  Enter in the row's box, Cancel -- names the send box or its picture's chip
  among its outputs, and each one decides the composer's visibility with the
  row's, so the row and the send box never show together or both go; Cancel's
  answer is the row put away, its chip emptied and the composer shown. Words half
  written and a picture waiting to go are there again either way.

What the dialog had that the row has not: the picture over the words, up to 30%
of the dialog's room (the row's chip is as tall as its buttons, §59.4), and the
frame saying the picture is unavailable when it could not be drawn, which
Gradio's chip shows in its own way. A message whose file is gone from the
attachments folder shows no picture in the row, as it did in the dialog
(`_editable_picture`). The Forge Assistant's panel has no such row and keeps the
dialog (docs/22, *Editing in a dialog*).

### 61.3 Verified

In node: `tests/test_llm_studio_js.py`'s `TestEditingInTheSendBoxsPlace` (17:
the row watched and nothing done before it shows; no dialog, and the box taking
the keyboard with the caret at the end and its end in view; a frame waited for;
a row already showing when the page is wired; a row that stays showing not
started again; Enter, Ctrl+Enter and Escape giving the send box the keyboard
with its words untouched; a press, no key, a later key, a composition, a key in
another box and a keyboard gone elsewhere each leaving it; from nothing; wired
once; the ids the panel's), `tests/test_llm_studio_enter_js.py` (14: the send box's Enter sends,
Shift+Enter is a new line, Ctrl/Cmd+Enter presses Send and Forge hears nothing;
the edit row's box saves on Enter and Ctrl+Enter, breaks the line on
Shift+Enter, cancels on Escape but not a composition's; Start reply with sets;
nothing of the page's takes Enter from Gradio), the hold's in
`tests/test_llm_studio_upload_hold_js.py` (Enter in the send box and in the edit
box waits for its picture, Enter and Ctrl+Enter together save once, Shift+Enter
is a new line), `tests/test_text_size_js.py` (the row's box at the typing size,
nothing handed to a dialog) and `tests/test_message_editor_js.py` (Enter is Done
again whatever an opener asks; Ctrl+Enter goes no further than the box). In
Python: `tests/test_llm_studio_enter.py` (8: Enter in each box is its button's
handler, each box one line tall, the edit box growing as the send box does, a
title and an emotion's line keeping Enter), `tests/test_llm_studio_edit_in_place.py`
(9: no step of an edit writes the send box or its chip, each decides the
composer and the row, Cancel's answer) and `tests/test_voice_ui.py` (five runs
share the speech marker). Forty-five mutations, each failing a test: twenty of
the row's keyboard, twelve of the keys and the hold, ten of the server and three
of the dialog.

On a real Gradio 4.40 page, `tests/live/llm_studio_enter_live.py` walks the panel
with Playwright's keyboard and holds 11 checks on stock Gradio and 12 on Forge's
patched bundle: Shift+Enter breaks the line and sends nothing; Enter sends the
words with their line break and empties the box; Ctrl+Enter sends and Forge's
stand-in hears nothing; Edit with a half-written message in the send box opens
no pop-up, puts the message's words in the row's box with the keyboard at their
end and keeps the half-written one out of sight; Shift+Enter there saves
nothing; Enter saves, Ctrl+Enter saves, Escape cancels, and after each the send
box is back with the half-written message and the keyboard at its end; editing
asks the model nothing; Start reply with sets on Enter. And
`tests/live/llm_studio_text_size_live.py`'s edit checks are translated -- no
pop-up, the message's words at the typing size with the keyboard, its picture
in the row's chip, and Cancel giving the send box back with what was typed into
it, on the desktop and at 412 and 360 pixels -- and it holds 32 checks on stock
Gradio and 33 on Forge's bundle. Not run in a Gecko build or on the user's
machine.

## 62. A reply's thinking in a box of its own, and how far a prompt has been read (8 December 2026)

> "I was in the middle of a conversation and switched to thinking mode, the
> highest setting, and it took a while because I saw a message that said
> waiting for the cache update. I would like to have seen some sort of progress
> dialogue for that waiting. And also, Want to see what it's thinking. So it
> should be in a subtle, maybe like within its own outline box that is within
> the paragraphs of response. It should stand out a little bit and indicate
> that it's the thinking. And I should be able to collapse and expand whatever
> the thoughts were. Can we reveal them without adding any additional tokens to
> the response so it can keep the same speed?"

And, of the first box, while it was being built: "Its too hare to tap it. Make
it easier tap, and also, it should stay open when I open it. The box closes
while an active reply is being written".

### 62.1 Why the thinking was not seen

Since §54.8 both views kept a reply's thinking and drew it folded above the
answer -- LLM Studio's `_folded_thinking` a `<details>` with a bare
`<summary>Thinking…</summary>`, the panel's `thinkingFold` the same (docs/22
§3.60) -- shut, and drew it again shut with every piece of a reply being
written. Gradio 4.40's Chatbot draws a message's HTML with `{@html}`, which
makes every node again whenever the message changes, and LLM Studio hands it
the whole transcript with every piece and once more after it; the panel makes a
bubble again when its reply is saved and when the thread moves on. So a box the
reader opened came back shut at the next piece, nothing opened one by itself,
and while a reply was written its thinking could not be watched -- on a real
Gradio 4.40 page in Chromium, and in a Gecko build, which does give a press
inside Gradio's message button to the box. The header was the summary's one
line of text inside that button, whose press is Gradio's select and LLM
Studio's tap that opens the message's row of actions.

### 62.2 The box

**Drawn.** `_folded_thinking(thinking, live)` draws `<details
class="mc-llm-thinking" data-mc-thinking="live|done">`, never with `open` --
whether it is open is the reader's -- and in it a header (`mc-llm-thinking-head`)
of a chevron (`-mark`, an element, `aria-hidden`, not a pseudo-element a theme
may already draw into), the label (*Thinking…* while the answer has not begun,
*Thinking* after) and the count of words the box holds (`-size`,
`_thinking_size`), then the words (`-text`): escaped, never Markdown, each line
break a `<br>`, the Chatbot's own math marks taken out (§42). The panel's
`thinkingFold` draws the same shape (`forge-assistant-thinking`,
`data-thinking`, `thinkingSize`).

**Its look** (`style.css`, both): an outline in the accent mixed 35% into the
border's colour and a 6% tint of the accent, the subdued text colour at 0.92
em, corners of 0.6 em; the header a flex row the box's whole width and at least
2.75 rem tall -- a button's height, 44 pixels -- with `touch-action:
manipulation`, nothing selectable and the browser's own marker hidden; the
label breathing while the reply is written and holding still under reduced
motion; the words scrolling inside the box past `min(24em, 40vh)` (the
panel's `min(22em, 40vh)`), so an open box never takes the whole transcript.

**Kept as the reader left it** (`llm_studio.js`'s thinking section:
`foldFor`, `keepFolds`, `placeFoldWords`, `pressFold`, `turnFold`,
`scrolledFold`, `wireFolds`; the panel's the same names on `Shell`):

- A box belongs to a reply: the thread and the reply's place -- LLM Studio's
  `threadOf` and the box's bubble's place among the replies, the panel's
  `foldThread` (the conversation's key) and the bubble's index -- which a reply
  being written keeps from its first piece to its last and to the transcript
  drawn after it, while its marker's key, made from its words, changes with
  every piece. A box at that place whose first 80 characters neither start the
  other's is another reply's (a message deleted above it), one being written
  again after it was written (Regenerate, Continue) is a new reply, and the same
  reply in another thread (a branch) is another box.
- Every new copy of a box is given what is kept for its reply before the
  browser draws it: LLM Studio's from the transcript's MutationObserver, which
  runs before the paint (`tests/live/llm_studio_thinking_live.py` counts the
  frames: none drawn shut), the panel's right after `renderTranscript` places
  the bubbles.
- A reply's box starts the way the reader last left one, in this browser
  (`mc-llm:thinking-open`, `forge-assistant:thinking-open`): shut until one is
  opened, then open, so the thinking of every reply after it can be watched as
  it comes, until one is shut. A reply already written when it is first seen
  starts shut.
- A press on the header is the box's alone: heard on the transcript in the
  capture phase, ahead of the tap that opens a message's row and of Gradio's
  select on its button, the default action and the rest of the press stopped,
  and the box opened or shut here, the choice remembered. Opened on a reply
  being written that the transcript follows, the transcript is followed still
  (`follow`, `followNow`), so the newest thinking stays in view. Anywhere else
  the header stays where it was under the finger -- which Chromium's scroll
  anchoring already does, the box growing below its header; the script puts it
  back should an engine move it -- and the transcript stays docked only if it
  can still see its end.
- The words follow the newest while the reply is written, unless the reader
  scrolled them (`scrolledFold`, heard in the capture phase, because a `scroll`
  does not bubble); back at their end, they follow again. A reply's thinking
  opened only after it was written is read from its beginning.

### 62.3 Showing it costs nothing

The user's question -- "Can we reveal them without adding any additional tokens
to the response so it can keep the same speed?" -- has a plain answer: a model
that thinks writes its thinking before its answer whether a page shows it or
not, and llama-server streams it beside the answer (`delta.reasoning_content`,
§54.8) either way. The page had it all along and kept it folded away; nothing
about any request changed in this round, so nothing more is generated, sent or
read. What goes back to the model of earlier replies' thinking is Keep earlier
thinking's (§54.8), unchanged.

### 62.4 How far a prompt has been read

Before it writes a word, llama-server reads a prompt from where it parts from
its cache to its end, and a conversation read again whole -- the cache update
after a change of the thread's Thinking or emotion (§40), a reply on a server
that lost its cache -- is minutes on a slow card. Asked with `return_progress:
true` on a streamed request, b13007 reports as it reads, in chunks of their own
whose only choice's delta is an empty assistant turn: `prompt_progress` with
`total` (the prompt's tokens), `cache` (those the cache held), `processed` (read
so far, the cached ones counted) and `time_ms`; one report once the cache is
matched and one for each batch read after it. A build that does not know the
field ignores it and reports nothing.

- **`mc_llm_reading`** takes a report in (`reading`), and says it: the share of
  what this request reads -- never of what the cache held, which would start a
  long reading at 90% -- of how many tokens, and the time left at the speed so
  far, once the reading has gone on a second (`SETTLED_MS`): `said` makes the
  line (*Waiting for the cache update… 45% of 26,000 tokens, about 12 s left*)
  and `view` what a page draws a bar from (`share`, `read`, `of`, `left`).
- **Asked only by a caller that shows it.** The vendored client's
  `stream_chat(on_progress=)` puts `return_progress` in the body only then, and
  `assistant_parts` hands every report over; `prompt_master/VENDORED_FROM.txt`
  lists it among the changes to the vendored copy. The cache-saving client
  (`mc_llm_slot_cache`) does the same.
- **The cache update** (`mc_llm_cache_update`) keeps its last reading and a
  count of reports (`_Update.progress`, `reports`), publishes `cache_update`
  with `progress` and its quiet `line` at most twice a second (`TELL_EVERY`) and
  always at its end, starts a second reading of the same update from nothing,
  and logs its tokens and its speed when it ends. A reply waiting for it
  (`wait`) says *Waiting for the cache update…* at once, and how far each time a
  new report has come and half a second has passed, as `STATUS` events carrying
  the view (`data={"progress": …}`); the line and the count of reports it
  answers are read together (`_told`), so a report that lands as the wait first
  speaks is said next. **`WAIT_LIMIT` counts silence**: the wait goes ahead
  without the update only after three minutes with no new report. It counted
  from the start, which a long conversation read on the Intel GPU could outlast
  while still reading -- and then the reply read it all again in a slot of its
  own.
- **A reply's own reading** (`mc_llm_sessions`): the client is handed
  `on_progress` only if its signature takes it (`_takes`), and a reading that has
  gone on a second and is not done is said as *Reading the conversation…* at most
  twice a second (`READING`, `READING_EVERY`, `_Shown`), so a short message on a
  warm cache flashes nothing.
- **To the pages.** An operation keeps the view with the status it came with and
  drops it with the next move (`Operation.progress`), and its description and
  the feed carry it; the snapshot carries the update's (`cache_reading`).
  LLM Studio's busy line (`mc_llm_ui.working(progress=)`) is marked
  `mc-llm-measured` with the share in `--mc-llm-reading`, so its bar is that
  share of the line, still and solid, and the tab's clock (`tickStatus`) counts
  no seconds beside it -- the line says how long is left; the quiet line
  (`updating(progress=)`) gains a two-pixel bar at its foot that takes no room,
  told again by `_cache_status` as the reading moves. The panel's store keeps
  the operation's and the update's readings (`readingOf`, `cacheReading`), and
  `say(text, kind, share)` draws a two-pixel bar along its status line's foot
  (`data-reading`, `--forge-assistant-reading`) that the next line takes away
  (docs/22 §3.67).

### 62.5 Verified

The thinking: `tests/test_llm_thinking_mode.py` (the box drawn shut and saying
whether its reply is being written, its header's row and count; the old fold's
tests translated), `tests/test_llm_studio_thinking_js.py` (10, in Chromium on a
transcript in Gradio's message shape drawn again as Gradio draws it, with the
real stylesheet: a box opened open in every copy before it is drawn; a new reply
as the last was left and a written one shut; another reply at the place, one
written again and a branch afresh; a press the box's alone; the header under the
finger; a followed reply followed still; the words following unless scrolled; a
reply opened after it was written read from its beginning; the header a button's
height across the box), `tests/test_assistant_thinking_js.py` (19, nine new: the
panel's rules in node) and `tests/test_assistant_layout.py` (the panel's box on
the real panel in Chromium: a header a button's height across the box, a press
at its far end opening it with no actions shown, open through more thinking,
the answer and the reply saved, and shut by a press on its word). The reading:
`tests/test_llm_reading.py` (81: a report's arithmetic and words; both clients
asking only when shown and handing every report over, against a stand-in server
streaming b13007's chunks; a reply's own reading said after a second and twice a
second at most, never through a client that cannot take it; the update keeping
how far and a second reading starting from nothing; a waiting reply saying it,
again as it moves, a report landing as it first speaks said next, and the limit
counted from the last report on a stand-in clock; the snapshot, an operation and
LLM Studio's lines), `tests/test_assistant_reading_js.py` (13: the panel's store
and status line), `tests/test_llm_reading_layout.py` (5, Chromium: the measured
bar's width, still and solid, under reduced motion too; a line with no share as
it was; the quiet line's bar at its foot taking no room), the panel's bar in
`tests/test_assistant_layout.py`, and the tab's clock in
`tests/test_llm_studio_js.py`.

On a real Gradio 4.40 page, on stock Gradio and Forge's patched bundle:
`tests/live/llm_studio_thinking_live.py` (14 checks, 15 on Forge's) builds the
panel with a stand-in model that thinks in pieces -- a box shut until opened, a
press at the header's far end opening it with no row of actions, not one frame
drawn shut through the rest of the reply, the words following inside the box,
the header under the finger, a new reply's box starting open, words the reader
scrolled staying put as more come, every box shut after a reload once the last
was shut -- and `tests/live/llm_studio_reading_live.py` (9 checks, 10 on Forge's)
a reply waiting on an update's reading at 45% and 92% (the line, its bar, no
count beside it), the update's quiet line at 30% with its bar, then *Ready.*

Mutations: fifty-seven of the reading, each failing a test; thirty-six of the
box, thirty-four failing one. Two are equivalent: LLM Studio's header kept
under the finger -- on the real page, on both bundles, the header stays without
the script's correction, the browser's scroll anchoring holding it as the box
grows below it -- and the panel's press heard in the capture phase, since its
listener is registered on the transcript before `tapBubble`'s and runs first in
either phase, and `tapBubble` leaves a press inside a header alone by its own
test. A first pass let six through; four tests were added and one extended for
them -- a followed reply's box, a reply opened only after it was written in both
views, and the thread in both views' keys -- with one more mutation for LLM
Studio's own key. Not run in a Gecko build or on the user's machine.

## 63. A server the card's reading never saw (8 December 2026)

> "I was trying to chat in the new superfocus mode. I submitted a prompt and
> nothing happened. I go over to LLM studio conversation view and the message is
> not there. I had to resend it and reinvoke."

And then: "If my 3090 is not good for this use case im okay to not use it, but i
thought it was enough vram on my 3090 to run this model!" It is. Every start on
the 3090 in that log worked: 18.5 GB on the card, the experts of 3 of 41 layers
in system RAM, 65,536 tokens, writing at 92 to 101 tokens a second. What kept
failing was the extension stopping that server.

### 63.1 What the log showed

The replies alternated: those at 17:33:03, 17:40:22 and 17:45:02 failed, and
those at 17:33:56 and 17:41:31 worked. Before each failing one, the growth check
(`_outgrown`) found that the card could now hold every expert and six warm
prompt caches, and stopped the working server to start that placement. llama.cpp
projected 26.7 GB on the card and 1.2 GB beside it, against 22.8 GB free, and
the guard (§54.10) stopped the start before its weights loaded. The ladder then
tried again "with 5.3 GB more headroom" and "with 10.7 GB more", and got the
same placement both times. The reply failed with no server left; the next
message started from nothing on the placement that fits, and worked. Then the
cycle began again.

### 63.2 Why

`_free_vram(already_ours)` is the card's free reading plus what this server
holds. That assumes the reading took the server's memory away when it started.
On the user's Windows 3090 it never did: every start logged *the card's free
VRAM moved by 0.0 GB after llama-server started, but llama.cpp reports 18.5 GB*,
and since §54.10 the start is recorded at llama.cpp's figure
(`_reconciled_residency`). Added back to a reading that still held it, the
18.5 GB was counted twice: 22.7 + 18.5 = 41 GB, on a 24 GB card.

The retries counted twice on any card. Each was negotiated with
`already_ours` = the server that had just been stopped, against a reading that
had already given its memory back. So each retry's extra headroom came out of
bytes that were free twice over, and the placement never changed.

### 63.3 What was built

- **What the reading saw, recorded beside what the server holds.** `_launch`
  returns, beside the residency it records, what the card's free reading saw
  the server take, where that is less (`Report.seen_bytes`; -1 where the two
  agree, as on any card whose reading moves). `Runtime.counted_bytes(card=)` is
  the smaller of the two. Every question of the form *how much room is there
  without this server* asks it: the growth check and its preview, the plan
  allowance's overspend (`_overspending`), the start's own negotiation and its
  RAM refusal, making room from a warm guest or for the language model, Setup's
  **Run on** price (`mc_llm_setup_panel.price`), LLM Studio's estimate table
  (`_estimate_html`) and the wait for WanGP's room (`wangp_waits`). On a card
  whose reading moves nothing changes.
- **A stopped server is counted once.** The reading just before the stop is
  kept, and every negotiation after the stop adds back only what the reading has
  not yet given back since (`_unreturned`): nothing on a reading that caught up,
  the rest on one that lags, all of it on one that has not moved.
- **An upgrade that will not start goes back.** When the growth check said yes
  because the card has room (`OUTGROWN_ROOM`, not a server giving back what an
  image plan wants, `OUTGROWN_OVERSPEND`), with the same settings and the same
  accelerator, the working placement is kept (`_Working`). If the larger one then
  fails out of memory, the working one is started again in the same request, so
  the reply comes. A setting change, a projector arriving and an overspend each
  make the old placement the wrong answer, and none of them goes back.
- **And is not tried again until the room is there.** The refusal is remembered
  (`_RefusedUpgrade`): the room the upgrade was proposed in, plus the deficit
  llama.cpp named, or `RETRY_HEADROOM` (3 GB) where it named none. The growth
  check does not propose that placement, or one that covers it (`_covers`: as
  much on the card, as few experts off it, as many caches, as long a context,
  the draft if it had one), until the card's spendable room reaches that figure.
  The refusal is forgotten once the settings change or such a placement starts.
  The log says it once: *The placement that was running is started again, and
  the larger one (…) is not tried again until the card has 5.3 GB more room.*

### 63.4 The context

Asked whether a shorter context would help on the 3090 ("bringing it down where
I currently have it, I think at around 65,000 ... even around a quarter of
that"): not much. At 65,536 tokens with one cache, Qwen4's context costs about
0.9 GB on the card, and the draft's about 0.16 GB more. llama.cpp projected
19,572 MiB against 23,336 MiB free for that placement, leaving 3.7 GB. A quarter
of it, 16,384 tokens, saves about 0.75 GB. That could bring the experts of one
of the three layers kept in system RAM back onto the card, a small gain on a
placement already writing 92 to 101 tokens a second. The failures were the
re-placement above, not the context, so the context stays where it was.

### 63.5 Verified

`tests/test_llm_unseen_residency.py` (29):
- **The user's 3090:** a reading that never moves through a start, against a
  stand-in llama.cpp report of 17.5 GB. The start records `seen_bytes` 0 and
  counts nothing. The growth check keeps the server, and three requests make one
  start. A card whose reading follows the server still counts all of it; a
  partial reading counts what it saw.
- **`_unreturned`:** five cases.
- **A retry after the stop:** it asks for less than before the stop, against a
  card that tracks what is held.
- **The going back:** the working placement and signature started again, with
  the log line above; not tried again at 20 or 21 GB, but tried at 22.5; the
  refusal forgotten for other settings; a setting change and a plan's overspend
  never going back.
- **`_covers`:** eight cases.
- **Everything else counts what the reading saw:** another card's server,
  the plan's allowance, LLM Studio's table and the wait for WanGP's room.

`tests/test_llm_setup_panel.py` holds that Setup's price adds back what the
reading counts. The 891 tests of the runtime's other files pass unchanged.

Twenty-five mutations each fail a test. Two survived a first pass (the growth
check's preview adding back the whole server, and the WanGP wait counting what
is held) and are caught since the two tests were added. Not run on the user's
machine or a GPU.

## 64. A reply that failed says why, with Send again (8 December 2026)

> "I was trying to chat in the new superfocus mode. I submitted a prompt and
> nothing happened. I go over to LLM studio conversation view and the message is
> not there. I had to resend it and reinvoke. I think there is something wrong
> with the ability to send a reply, get status, and get the response."

The reply had failed (§63 is why). The message was in the thread, but no view
said the reply had failed, let alone why.

### 64.1 Why nothing was said

A failed reply's status was `PHASE_TEXT[FAILED]`, *That did not work.*, and the
reason went to the operation's `error` and the log. LLM Studio drew that status
in red for a reply it sent itself, and for no other. The panel and the studio
show a reply only while it runs: the store's `operationFor` returns a running
operation and nothing else. So the moment a reply ended, failed or not, the
panel said *Ready.* and the studio said nothing.

### 64.2 What the server says

- **Why, in the status.** `failed_status(error)` is *The reply failed:* and the
  failure's own words: on one line, started with a capital, ended as a
  sentence, and cut at `FAILED_WORDS` (320 characters) with an ellipsis. With no
  words it is *That did not work.* as before. `_advance` gives every FAILED phase
  that line, so the terminal event, the operation's own answer and LLM Studio's
  follower all carry it.
- **In the thread.** `last_failure(key, revision)` is the thread's newest reply
  when it failed and the thread is as it left it. The test is the conversation's
  token now, against the one the failure left: the reply's own write when it
  saved what it had written, else the one it was accepted at. An edit, a delete
  or another reply since is a thread the failure no longer describes. Every
  snapshot carries it as `failure` (None otherwise). That is what says it after
  a reload, in another window, or in a view that saw the reply end only as no
  longer running.

### 64.3 What the page does

- **The store** (`javascript/forge_assistant_store.js`) has two witnesses of how
  the thread's newest reply ended, and the later decides (`failureFor`):
  - the end as this page heard it: the terminal event, or the answer to asking
    after the reply, stamped `ended`;
  - the thread's snapshot, kept with the time it was asked for (`askedAt`). A
    snapshot asked before the reply ended cannot take back what the end said.

  A reply on its way is no failure. `unanswered` is the thread's last message,
  `{index, version}`, when it is yours and nothing is answering it or about to.
  `sendAgain` sends it as `resend_from_user`, which the server answers in place
  (`_plan_resend`), once a press: a second press while the first is on its way
  is the first.
- **The panel and the studio** say the failure's line in amber (`warn`), which
  goes to the log as every amber line does (`mcShown`). While the thread is
  unanswered, **Send again** stands at the line's end: beside the failure, or
  beside *Your last message has no reply.* after a reload or a stopped reply. A
  press hides it, and a refusal is told. The panel's button is put away with the
  panel while LLM Studio shows the conversation, whose own message row has Send
  again. docs/22 §3.69 has the panel's and the studio's half.

### 64.4 Verified

- `tests/test_reply_failure.py` (20): the status says why, in the operation, its
  answer and the terminal event; one that raised; none; a stopped reply is no
  failure. `failed_status`'s four rules. The snapshot's `failure` after a failed
  send, none after a reply, none once Send again is answered, the new one when it
  fails again, none after an edit, standing at a partial reply's own write,
  another thread's not this one's, none while a reply is on its way, and a token
  that is not the thread's matching nothing.
- `tests/test_reply_failure_js.py` (26, under node): the store's two witnesses
  and their order, an old failure under a reply on its way, a refresh kept with
  the time it was asked for; the unanswered message; Send again once a press,
  at the thread seen, and again once answered; the panel's line, its Send again,
  its log line, its refusal and its suppression.
- In Chromium: the real panel and store (`tests/test_assistant_layout.py`), and
  the studio (`tests/test_assistant_studio_layout.py`, 3): the line in amber and
  logged, Send again drawn and pressed, a message with no reply, a reply taking
  it away, a refusal said.

Thirty-eight mutations each fail a test. Not run on the user's machine.

## 65. LLM Studio follows the thread the Forge Assistant writes to (8 December 2026)

> "I go over to LLM studio conversation view and the message is not there ... I
> expect to see content reflected in both LLM studio, flyout, and the super
> focus mode to be in sync. I don't want live connection though because that
> risk disconnect problems we used to have, i need a good solution."

The panel and the conversation in WanGP's studio draw from the page's store
(docs/22), so they agree with each other. This tab is Gradio, and it heard
nothing of what they wrote.

### 65.1 Why the tab did not have it

- **Nothing pressed its refresh bridge.** The tab had one -- a hidden box naming
  a thread and a hidden button, `refresh-at` and `refresh-now`, whose handler
  reads the thread again -- and nothing on the page pressed it.
- **Its thread is the one the page was built with.** The tab's thread, its
  transcript and its revision are values Gradio gives every page from when Forge
  built the UI, so a browser reload brought the build's thread back, possibly a
  different one from the panel's, which starts on the thread last chosen.
- **The handler was never written for a press from elsewhere.** With no thread
  it drew a blank transcript. It redrew the editor and the selection, so it would
  have put away an edit somebody was in the middle of. It would also have drawn a
  reply the tab was writing itself from a file that does not hold it until it
  ends.

### 65.2 What the page presses, and when

Nothing is held open: each press is one Gradio event (`queue=False`), one
request answered at once.

- **The store** (`javascript/forge_assistant_store.js`) tells `onThreadMoved`'s
  listeners which thread moved, `(thread, character)`. It does so when a command
  of this page's is accepted (`after`, the thread it landed in), and when an
  operation this page sent is heard to end (`endedHere`), however that is heard:
  - the feed's terminal event (`phase`);
  - the answer to asking after it (`noteProgress`);
  - a snapshot that no longer holds it running (`noteOperation`);
  - a server with no record of it (`pollOperation`: no operation in the answer,
    or a 404).

  Each operation's end is said once (`_mine`). Another page's operations say
  nothing: LLM Studio's own follower draws its own replies. A follower that
  throws is said on the console and stops no other.
- **The shell** (`javascript/forge_assistant.js`):
  - `followInStudio(thread, follow)` gathers one moment's presses (250 ms) into
    one. Two threads become `""`, the thread the tab shows whatever it is, and a
    thread to follow is kept.
  - `pressStudioRefresh` writes `refresh-at` and `follow-at` as typing (Forge's
    `updateInput`, else an input event), the follow box every time so a thread
    left in it cannot move the tab again, then presses `refresh-now`.
  - `studioShown` presses on three moments: when LLM Studio's tab is chosen
    (`navigated`, a move into it and not a stay), when the window is focused, and
    when the page becomes visible with the tab showing. The first showing in a
    page carries the conversation's thread as `follow`. Before the conversation
    is ready, `noteReady` gives it the thread once it is, which also covers a
    page loaded straight onto the tab.

### 65.3 What a press draws

`_follow_from_event` answers `[threads, thread_state] + view`.

**The refresh** (`_refresh_from_event`, through `_drawn_now`) draws according
to what it finds:

- **Nothing at all** for a press about another thread (`wanted`), a tab on no
  thread, or a thread that cannot be read.
- **Nothing** while a reply the tab is writing itself runs: an operation with no
  `page_id`. Its follower draws it a piece at a time.
- **An open edit** (`edit_open`) keeps the editor, its words, the transcript and
  the revision the edit began on. If the thread moved, the status says *This
  thread changed elsewhere: cancel the edit to see it.* in amber. A Save would
  be refused: it is checked against the thread the edit began on.
- **Otherwise**, the rows, the positions, the header and the revision are drawn
  when the file has moved past the revision the tab drew. The status line
  (`_thread_said`) is drawn then, and whenever the thread has something to say:
  - *A reply is being written in the Forge Assistant.* for a running operation
    with a `page_id`;
  - the tab's own running reply's status;
  - the failure (`ops.last_failure`, §64), in amber, which changes no file;
  - *Your last message has no reply.*

  Otherwise the status is left to what the tab last said there.

The refresh never answers the editor, the selection or the composer, and never
writes. The Threads list is drawn again whenever the transcript is: a thread
written to moves up it, and its first message names it.

**The follow.** On the first showing, `follow` is the panel's thread. The tab
opens it as the open bridge does: `_selected`, the list, the transcript, and the
status as `_thread_said` says. It is one call, the refresh's own, so no redraw
of the old thread can land after it. It only follows when the thread is not the
tab's, no edit is open, no reply of the tab's own runs, and the character has
the thread; otherwise it is the refresh alone. A thread of another character is
not followed.

**`edit_open`** is a fifth entry of `SELECTION_ORDER`: a `gr.State` that
`_selection_updates` writes with the edit row's visibility, in every answer that
writes the row. `selected` cannot say it: paging a reply's versions and a
refused command keep a message selected with the editor shut, which the first
draft read as an edit.

**Cancel** (`_cancel_edit`) draws the thread as it is now: the editor away, the
composer back, and the row's words untouched. An edit keeps the revision it began
on, so this is where the thread catches up.

**`trigger_mode="always_last"`**: a message accepted and its reply ended can be
two presses close together, and Gradio 4.40's default drops the second while the
first is on its way.

### 65.4 Verified

- `tests/test_llm_studio_follow.py` (35): the thread's state in words; a message
  and reply from the panel drawn, the editor, selection and composer untouched; a
  thread that has not moved left whole; a failure said with no file moved; the
  message drawn while the panel writes, and the tab's own reply left alone;
  another thread's press, no thread and an unreadable thread drawing nothing;
  never a write; an open edit kept, and a selected message with the editor shut
  not an edit; every answer saying whether the editor is open; Cancel's three
  cases; the follow and its five refusals; the wiring (the State the press reads
  is the one Edit writes, `always_last`, Cancel's outputs, the ids the page
  presses).
- `tests/test_llm_studio_follow_js.py` (28, under node): the store's accept, the
  four ways an end is heard, once each, never another page's, a throwing
  follower, unsubscribe and dispose; the shell's gathering, both boxes as typing,
  the follow box emptied, no bridge, dispose, the first showing's follow once,
  ready later, a page loaded onto the tab, and a stay that presses nothing.
- `tests/test_llm_studio_follow_layout.py` (1, Chromium): the real store and
  shell on a Forge-shaped page with the tab and its bridge. It covers a send
  accepted and its reply ended while the tab is hidden; the tab chosen; the
  window focused, the page made visible, and both in one moment; and nothing for
  another tab.
- `tests/live/llm_studio_follow_live.py` on real Gradio 4.40, stock and Forge's
  bundle (9 checks, 10 on Forge's). It runs the panel itself, the commands sent
  through the service from a page of their own, and the bridge pressed as the
  shell presses it:
  - drawn after a reply, and while one is written;
  - another thread drawing nothing;
  - a second press made during a slow first one sent once the first answers;
  - an open edit kept, and Cancel drawing the thread;
  - the first showing's follow;
  - no press opening a stream.
- Cancel's test in `tests/test_llm_studio_edit_in_place.py` translated: called
  with no thread, it still writes only the composer, the row and the row's chip.

Forty-nine mutations each fail a test. One survived a first pass: a thread to
follow given in the moment's first call only, and its test was tightened. Three of
them -- an open edit ignored, the default trigger mode and the old Cancel -- fail
the live check on real Gradio too. Not run on the user's machine.


## 66. Video in a conversation (9 December 2026)

> "I've heard that qwen4 can accept video input. Something about it sampling the
> video images at a frame rate that is a fraction of the real, taking those
> stills and reading them. Can you confirm this? ... Just enhance conversation
> mode with the ability to attach video or reasonable length (maybe need a quick
> trimmer option)."

And, once confirmed and costed: "Download ffmpeg from Setup, yes to all, build
it submit PR and merge" -- ffmpeg downloaded from the Setup; a video one picture
to the thread's *Pictures the model sees*; the trimmer's first part 20 seconds;
LLM Studio, the panel and the studio in one pull request, and Mini Paint NEO's
bridge 1.21.0 in one of its own.

### 66.1 What llama.cpp b13007 does with a video

Read from its source (`tools/mtmd/mtmd.cpp`, `mtmd-image.cpp`, `mtmd-helper.cpp`,
`tools/server`), not from a model card:

- **The projector decides.** A video is read by Qwen3-VL's projector
  (`clip.projector_type` `qwen3vl_merger`), which Qwen 3.5's and Qwen4's GGUF
  projectors are. Every other projector reads pictures only.
- **ffmpeg reads it, outside llama-server.** The server runs `ffprobe` and
  `ffmpeg` as processes, found on the `PATH` or in the folder
  `--video-ffmpeg-dir` names. No release archive carries them.
- **Two frames a second.** `mtmd_video_config_init`: `n = (int)(frames / fps *
  2)`, clamped to 4 .. 768, and never more than the video has.
- **Sized as one block of pixels.** `smart_resize` with the frame count: each
  side to the nearest multiple of 32, then the whole video (`t_bar * h * w`,
  `t_bar = nearbyint(n / 2) * 2`, half to even) into 4,096 .. 25,165,824 pixels.
- **A pair of frames is one group of tokens.** Each pair costs `(W / 32) * (H /
  32)` tokens and 6 for its timestamp, and the video 2 more around it.
- **One frame is read at the least size.** A video of one frame has `t_bar = 0`,
  which the minimum branch answers with the least size a video may have: 96 by
  64 for 16:9.
- **The request.** A video travels in an `input_video` part holding a
  `data:video/...;base64` URL.

So a 16:9 video costs 4,522 tokens for 20 seconds (40 frames at 640 by 352) and
11,762 for a minute: 120 frames at 640 by 352 is past the ceiling, and llama.cpp
reads them at 608 by 320.

### 66.2 ffmpeg from the Setup (`mc_llm_ffmpeg.py`)

- **The pin.** GyanD's ffmpeg **8.1.2** essentials build for Windows x64:
  109,728,040 bytes, SHA-256 `db5800…84a2ec`, fetched by the verified downloader
  every llama.cpp build is fetched with (size and hash checked, a drop resumed).
- **What is kept.** `ffmpeg.exe` and `ffprobe.exe` from the archive's `bin`, and
  its `LICENSE` and `README.txt`; nothing else, and no member's path is trusted
  (each is written flat by its name). They go into `runtime-ffmpeg` beside the
  llama.cpp runtimes, through a folder put in place by the runtimes' own rename,
  with a release marker written first: a folder without the marker is not one
  this module filled. The archive is removed after.
- **One install at a time**, refused off Windows x64, where ffmpeg and ffprobe on
  the `PATH` are used -- both from one folder, or neither.
- **`find()`**: the Setup's install first, then the `PATH`; `INSTALLED`,
  `ON_PATH`, `MISSING` (Windows, downloadable) or `UNAVAILABLE`.
- **The flag.** `launch_flags` gives `--video-ffmpeg-dir <folder>` only on a
  build whose help lists the flag and only for the Setup's own folder: the
  `PATH`'s is found without it.
- **A server started before the install.** The runtime records the folder a
  server was started with (`_video_dir`). The first request carrying a video that
  finds a different one starts it again, once (`_lacks_video`), and never for the
  `PATH`. A background read (`warm_client`) never starts anything for it.
- **No ffmpeg.** A request carrying a video is refused in a sentence before the
  server reads anything (`_require_ffmpeg`): llama.cpp would only say *Failed to
  load image or audio file*, after reading the whole prompt. **Since 2026-12-10**
  (§69) a clip goes to such a server as its frames, so no request carries a video
  to it.
- **Setup → Advanced → Video**: the line (installed, on the `PATH`, not
  installed with the download's size, not found), and **Install ffmpeg (110 MB)**
  with Gradio's progress where it is offered. Info lines only: a missing ffmpeg
  is a download not made yet, and an amber line would be logged at every draw.

### 66.3 A source, the trimmer and the cut (`mc_llm_video.py`, `mc_llm_video_api.py`, `javascript/mc_video_trimmer.js`)

**The routes** are under `/model-chain/conversation/v2/videos`, behind the
conversation's key:

- `GET /capability`: whether a video can be sent, why not, and the numbers the
  trimmer estimates with.
- `POST` the video itself: streamed to disk and counted, refused at the chunk
  that passes 1 GB, probed when it ends.
- `POST /wangp {src}`: WanGP's gallery video, by its address.
- `POST /{source}/cut {start, end, name}`: the clip, staged.
- `DELETE /{source}`: let go of a source.

Every route is a coroutine that hands its file work to a thread.

**A source** is a video a clip can be cut from:

- **Probed with PyAV**, Forge's own: its length, its rate and its size *as
  shown*. The rotation is taken in, and so is a non-square pixel, read off the
  stream (PyAV 17's frames carry no `sample_aspect_ratio`).
- **WanGP's video** is adopted where it is, never moved, copied or removed. Mini
  Paint NEO says which file the address names (`mc_wangp.studio_video_file`,
  its `minipaint_neo.wangp.studio.video_file`): only a video in WanGP's outputs
  folder is ever the answer, so no page can have a file read by naming its path.
- **Kept briefly.** Three sources are kept at most, the oldest let go first, and
  a day's sweep removes any folder a closed page left.

**The trimmer** (on the shared sheet, `mcSheet.open`):

- The video plays from the file picked (an object URL) or WanGP's address. A
  browser that cannot play it says so, and the part is chosen by its times.
- The track's handles are sliders: half a second an arrow, five with Shift, and
  Home and End.
- The part starts as the first 20 seconds, and is 1 to 60 seconds.
- The cost line is the server's arithmetic in the page, held to the same table by
  a test: *20 s · 40 frames · about 4,522 tokens of the conversation*.
- **Use** waits for the upload, then has the part cut. **Cancel**, or closing,
  lets go of the source. A clip cut after the trimmer closed is dropped.

**The cut** (`cut`):

- Decoded from the keyframe before the start to a second past the end, and no
  further.
- The frame nearest each half second, upright and at its shown shape, sized as
  llama.cpp will size it. One pass of `smart_resize` settles every clip this
  makes; that was checked for every side up to 640 and 2 to 120 frames.
- A part shorter than a second has its one frame twice (§66.1).
- Written as an MJPEG AVI at two frames a second, `yuvj420p`, quality 3.
- A **contact sheet** beside it, 640 wide: six frames three across, the columns
  sharing the whole width, and a bar with a drawn play mark and *20 s · 40 frames
  · 0:05-0:25 of 1:12*.
- Staged as a picture is (`mc_llm_attachment_staging.stage_video`, kind
  `VIDEO`, under a token), and the source let go of. A staged clip's folder goes
  when it is consumed, discarded or expired.

### 66.4 Sent, kept and counted

- **At Send** a staged clip is refused in a sentence, before anything is
  written, when the model cannot read video (`mc_llm_video.refusal`): no
  projector, a projector that reads pictures only, or no ffmpeg. **Replaced on
  2026-12-10** (§69): only a model shown no pictures is refused one; the others
  are sent its frames.
- **Kept** with the thread's pictures (`keep`):
  - the sheet is the message's picture, `<hash>.jpg`;
  - the clip and its numbers sit beside it as `<hash>.avi` and `<hash>.json`;
  - the hash is the clip's bytes', so the same clip kept twice is one set of
    files.
- **On the wire**, a message's picture whose record has a clip beside it goes as
  the clip (`request_url`) while the model can read video, and as its sheet
  otherwise. `as_video_parts` moves each clip into an `input_video` part in every
  prompt the thread builds: replies, the cache update and the look-ahead.
  `needs_video` tells the runtime what that needs (vision and ffmpeg), passed
  only when it is so, so a runtime from before the word is asked as it always
  was.
- **The vendored builder is not touched.** It knows pictures only; the one
  vendored change is `local_only.check_messages`, which holds a video part to the
  rule a picture's is held to: embedded, never fetched (`prompt_master/VENDORED_FROM.txt`).
- **One picture to the thread's choice.** A video is one picture for *Pictures
  the model sees*: the newest picture or video under *The last one*, every one
  under *Every one*. **Replaced the same day** (§68): a video is no part of that
  choice, and is seen by its own message's reply alone.
- **Counted at what it costs.** The window and the meter charge a carried video
  its clip's tokens (`message_tokens`, from its `.json`). The token counter reads
  a request's clip off the AVI's own header (`url_tokens`).
- **Edits.** An edit keeps a message's video. An edit that replaces a message's
  picture with a staged clip is refused the same way when the model cannot read
  it, and its staging folder goes once used. LLM Studio's edit row offers
  pictures only.
- **The log.** One line a cut: *a video clip was cut: 20.0 s, 40 frames at
  640x352, about 4,522 tokens*. A reply's pictures line says *1 as video*.

### 66.5 Where it is offered

- **LLM Studio** (`javascript/llm_studio.js`, `mc_llm_chat_panel.py`):
  - The paperclip's input is offered videos as well (`accept`), and only once
    the trimmer has loaded, said again at every wiring and press.
  - A video picked there is taken on the window's capture phase before Gradio's
    picture component hears of it. It is cut, and handed to Python by its token
    over the paste bridge (`_attach_staged`).
  - The chip then shows the sheet, and the status line says *A 20 s clip (40
    frames, about 4,522 tokens) of clip.mp4 is attached to the next message.*
  - Send sends the clip's token (`video_token`, a `gr.State` written only by the
    bridge, an upload of a picture and the chip's clear) once and never again.
  - The edit row's chip takes pictures only.
- **The panel** (docs/22 §3.71): the paperclip, `Shell.stageVideo`; the chip
  says *20 s video · about 4,522 tokens*.
- **The studio** (docs/22 §3.71): **Video…**, on WanGP's gallery video.

### 66.6 Verified

- `tests/test_llm_video.py` (53):
  - the cost against llama.cpp's own lines (`smart_resize`, the frame count, a
    pair's tokens), half to even as C's `nearbyint`;
  - a range kept inside the video and a minute;
  - whether a video can be sent, and why not;
  - sources: kept three at most, one in use never swept, a clip waiting to be
    sent outliving the next video's arrival, a file on this machine never moved;
  - the cut: two frames a second at the size the model reads, a turned video
    upright the way ffmpeg's own command line turns it, an anamorphic one at the
    shape it is shown, the sheet, decoding stopping a second past the part, a
    part shorter than a second its frame twice;
  - kept and sent: one set of files for one clip, a clip whose numbers are gone
    or are not a video's a plain picture, the clip to a model that reads video and
    the sheet to one that does not.
- `tests/test_llm_video_api.py` (18): the five routes behind the conversation's
  key, the 1 GB cap at the chunk that passes it, WanGP's address answered only for
  a file in its outputs, and a Mini Paint whose studio cannot answer naming none.
  Six of them run the routes on a real FastAPI app: they skip without FastAPI, and
  pass under FastAPI 0.112.2 and under Forge Neo's 0.127.1 with Pydantic 2.10.6.
- `tests/test_llm_ffmpeg.py` (18): the pin; the install against an archive made
  for the test -- the programs from `bin` and the texts from the top, no member's
  path trusted, a program anywhere else not taken; one install at a time; `find`
  and the flag.
- `tests/test_llm_video_conversation.py` (50): the refusal at Send and at an edit;
  `input_video` in a reply, the cache update and the look-ahead; one picture to the
  thread's choice; the window and the meter charging a clip its tokens; the
  projector asked for only where a video needs it; the restart for ffmpeg, once;
  the Setup's line and its button, not offered while an install runs.
- `tests/test_video_trimmer_js.py` (6, under node): the page's estimate the
  server's for every size and length in the table.
- `tests/test_video_trimmer_layout.py` (9, Chromium): the trimmer on the pop-over,
  against the routes' own Python and a real WebM. It covers the upload, the
  handles by key and by drag, Use and Cancel, a model that cannot read video, a
  refused upload, and WanGP's video by its address and by the length its gallery
  said.
- `tests/test_assistant_video_js.py` (14) and `tests/test_llm_studio_video_js.py`
  (15), under node, and 13 checks more in `tests/test_assistant_studio_layout.py`
  (Chromium): the panel's and LLM Studio's paperclips and chips, and the studio's
  Video….

141 mutations, each a decision undone. Twenty-one survived a first pass:

- Three change nothing. `smart_resize` run once rather than to a fixed point, in
  Python and in the page: one pass settles every clip this cuts. And LLM Studio's
  paperclip wired twice: the browser keeps one listener for one function.
- Eighteen were caught once checks were added.

One of the eighteen was a defect: a clip whose numbers file was gone, or was not
a video's, was sent as a clip and priced as a still, because two functions read
the record two ways. One rule decides both now (`_video_of`).

Five checks from before failed on the first whole run and were settled:

- the Setup's queued presses now include ffmpeg's install;
- the chip's ✕ now also empties the clip's token;
- the cache update asks a warm server with one word, as it always did, unless the
  request carries a video (two checks);
- LLM Studio's paperclip looks for its file input only once a trimmer can use it,
  so the old check's chip drawn late is still drawn late.

The eleven live checks on real Gradio 4.40 pass, ten of them on both bundles.

The unpacking was also run on GyanD's own archive, which holds exactly the two
programs and the two texts. Not run with a real llama.cpp reading a video, on
Windows, or on the user's machine.

## 67. Conversation+ (9 December 2026)

A sixth mode of LLM Studio, on the same model as Conversation, in which the model
makes pictures in Forge and videos in WanGP with macros: snapshots of a tab kept under
a name. **docs/28 is its record**: the tutorial, what a macro keeps, what the model is
told, the five ways it is used, the jobs, the page, Forge's and WanGP's halves, the
routes, the log and the checks.

Only these touched LLM Studio's own files:

- `mc_llm_studio.py` builds the mode's workspace (`mc_plus_panel.build`) and, outside
  every workspace, the hidden capture that Snapshot as macro presses
  (`mc_plus_panel.wire_capture`, docs/28 §7).
- `mc_llm_conversation_ops.py` and `mc_llm_conversation_service.py` carry the
  thread's Conversation+ switch, its hidden instructions, its calls and its result
  lines. A thread with the switch off is built exactly as before.
- `javascript/llm_studio.js` tells the store when the workspace is on screen.

Conversation, Prompt Studio, MiniMax, Krea and the Setup are unchanged.

**A macro that made nothing (the same day).** A MOSS-Image macro named in a
Conversation+ thread made no picture, and nothing said why: the model wrote no call
this extension read (docs/28 §13). Since then, in these two files:

- a message turns its thread into a Conversation+ thread when it names one of your
  macros, or when it is sent from Conversation+'s room (`plus: true` in the send's
  payload, a boolean or refused) unless the switch was turned off by hand
  (`_plus_adopt`, `mc_plus.adopt`). Regenerate and Send again read the message they
  answer the same way. The picture a message carries is kept whole first;
- a Conversation+ reply is saved with its calls in the asked-for form, a named macro it
  did not call called with your words, before the reply is committed (`_plus_calls`,
  `mc_plus.settle`), and the log says what it called or that it called nothing;
- the snapshot of a thread with the switch off says `kept_off`, which Conversation+'s
  banner reads.

**A reply that called nothing, again (the same day).** Asked in plain words, the model
said it was making the picture and wrote no call (docs/28 §14). Since then, in
`mc_llm_conversation_ops.py`, a Conversation+ reply that calls nothing where the choice
was the model's is followed by the check (`_plus_check`): one question on the reply's
own wire, its answer held to a JSON schema sent through a request's own fields
(`ChatRequest.fields` in `mc_llm_sessions`, laid over its thinking's), with *Checking
whether to make something…* on the status line while it is asked. A reply that made
nothing though something was asked keeps why (`plus_note`), which the snapshot carries
beside its jobs. A thread with the switch off is still built exactly as before.

**Conversation+'s threads, a bank of their own (10 December 2026).** "The Conversation+
threads should be a separate bank" (docs/28 §19.4). In LLM Studio's files:

- `mc_llm_chat_panel.py`: the Conversation pop-up's Threads list (`_threads`, its search
  included) and Favourites (`_favourites_of_everyone`) leave Conversation+'s threads out.
  A page built with the tab remembering one opens the newest of the character's own
  instead and remembers that (`build`), and choosing the character does the same
  (`_select_character`).
- `mc_llm_conversation_service.py`: `threads` says which are Conversation+'s (`plus`),
  and `create_thread` with `payload.plus` true (a boolean, or refused as before) makes a
  thread that is Conversation+'s from the start (`_plus_from_the_start`).

A thread becomes Conversation+'s, and leaves these lists, when a message names one of
your macros (`mc_plus.adopt`, unchanged) or its switch is turned on in the Forge
Assistant's ⋯ menu.

## 68. @media, a video seen once, and what the character saw (9 December 2026)

> "I need a new tool, something like @media where I can see a list of media, that
> way I can choose to insert media from the current conversation as apart of
> current reply ... We do have that setting to allow the model to read all images
> in a thread or just the last. Video takes up more space, I never want it to be
> apart of that list of everything or even last... Once a video is generated, the
> only way for the model to see it should be with the @media tool."

Then, once the plan was put to the user: "I don't plan to have any macro by the
title of image. So I really wanted to reserve that for this use case"; a library
of what the model wrote down about each video, "so that I could eventually go back
to it. That way we don't need to reprocess each video when I attach it again ...
and delete it if I wanted to get rid of it, so that when I attach it again, it does
a regeneration"; "some sort of operation that I could do in line that says
reanalyze this rather than using the existing description"; descriptions
"timestamped somehow"; and "it should be on the lens of the character when it's
creating a description". And: "Yes, submit PRs for all of these and merge them
all."

### 68.1 Numbers, and a name that attaches (`mc_llm_media.py`)

- **Every thread numbers its pictures and videos** in the order they come in --
  `@image.N`, and `@video.N` counted on their own -- in `mc_plus`'s thread state,
  which a branch carries and a delete forgets, for any thread, Conversation+ or
  not. A thread written before is numbered the first time it is listed or named
  (`number_history`); a message sent since is numbered as it is saved
  (`_number_media`).
- **A message with no picture of its own that names one is sent with it**
  (`_plan_send`, `_named_media`, `resolve`): the first name in it -- since 2026-12-10
  every picture it names, beside its own, up to eight, and a video alone (§70). `@image.N` is a
  picture of yours, or a picture a macro made, kept with your pictures as the
  message is saved; `@video.N` a video of yours, or a video a macro made, cut as
  it is first named (its first `DEFAULT_SECONDS`, `_cut_output`) and kept under
  the same number (`keep`, `mc_plus.alias`). A name the thread has not given, or
  whose file is gone, is refused at Send in a sentence (`MediaRefused`). The
  commands route now runs off the event loop (`_off_loop`), since a cut is
  blocking work.
- **`@media` is the conversation's word**: `mc_plus_macros.RESERVED` gains
  `media`, so no macro is called that, and `mc_plus.RESERVED` too, so a macro saved
  under it before is never what `@media` names.

### 68.2 A video seen once

- **No part of the last or every picture.** `mc_llm_window.stills`,
  `prompt._fit`, `prompt._limit_images` and `mc_llm_chat_panel._with_pictures`
  leave a video out of the choice; the one a request carries is added whatever
  the choice keeps (`mc_llm_media.carried`: your last message, while its video
  was not sent as its description).
- **How a video goes is chosen at Send and kept with the message**
  (`Message.shown_as`, written only when there is one): `look` -- nobody had
  described it; `again` -- `@video.N.again` or the trimmer's Watch it again asked;
  `description` -- the character's description in its place. A regenerate or a
  continue of its reply is shown what the first was.
- **Every prompt the thread builds says the same** (`mc_llm_media.as_sent`,
  through `ops._as_sent`): the video your last message carries, after a line
  saying where it is in its video and, for a stamped clip, that each frame shows
  its time; every other video as `[A video was shown here (20 s, 0:00–0:20). What
  you saw: …]`, or *You kept no description of it.* when nothing was written.
  Replies, the window, the cache update, the look-ahead, the meter and compaction
  all go through it, so a description in a video's place never changes the
  prompt's front between one request and the next. `spent` treats the last
  message's video as a later message's: what the next message's prompt will
  begin with, which is what a thread ending on a reply reads ahead
  (`_thread_request`, `_windowed(ahead=True)`, the meter's `_reading`).
  `as_sent` marks what it copies, so a history passed through it twice is changed
  once.
- **Counted as sent.** The meter's memo holds the library's revision, so a
  description written, edited or deleted is counted at once. A reply's pictures
  line says *the video your message carries as its clip* (or *as its sheet*) and
  *N earlier videos as what was written down about them*.

### 68.3 What the character saw (`mc_llm_video_descriptions.py`)

- **The question** (`ops._describe`): after a reply whose request carried the
  clip, to a message whose video the character has not described -- or asked to
  look again -- the character is asked to write a timeline in the video's own
  times (`describe_instruction`). It goes after the reply on the reply's wire
  (`_describe_request`): a trailing prefill is taken off, the whole reply and the
  question are added, prefilled so the slot is not saved, with the reply's own
  thinking fields and budget, so llama-server reads only the question.
  *Describing the video…* on the status line; Stop ends it, three minutes is the
  most it waits (`DESCRIBE_LIMIT_SECONDS`), and nothing fails the reply. A
  description kept starts the read-ahead (`_read_ahead`).
- **The clock** (`mc_llm_video.stamp`, `stamped`): every frame of a clip cut since
  is stamped with its time in the source video, the frames sized once first;
  `Clip.clock` says so in the clip's numbers, and the question tells the model to
  read the times off the frames. A clip cut before is told where it starts.
- **Which video** (`identity`): the source's SHA-256 (`Source.digest`: hashed as
  an upload arrives, read through once for a file on this machine), the start to
  the half second and the frames; a clip from before fingerprints is known by its
  record's name. The trimmer asks before the cut (`planned_identity`).
- **The library**: `video-descriptions` in the LLM data folder, a text file a
  description (`<character> - <video> - <id>.txt`), the contact sheet beside it
  (`.jpg`) and `index.json` with who, which part, when, which model, edited or not
  and how many words. Kept per part and character (`entry_id`); written again over
  an old one; read again only when its file changed; a file taken out by hand is no
  description; a description is at most 12,000 characters. Nothing it logs carries
  a word or a name.
- **Routes** (`mc_llm_media_api.py`, behind the conversation's key, read off the
  loop): the thread's media for the list (the thread alone is enough: its
  character is found by its id, `character_of`), the library, one description,
  its edit and delete, and its picture. The trimmer's `described` route
  (`mc_llm_video_api.py`) answers whether the chosen part is described, never its
  words; the cut takes `look`.

### 68.4 On LLM Studio's page

- **Under the reply**: `_folded_saw` draws *What Ada saw · 0:00–0:20* folded, one
  line of escaped HTML with the math delimiters taken out, its Edit and Delete
  spans with a button's role (a Chatbot message is itself a button), never while
  the reply is being written. `llm_studio.js` (`pressSaw`, `keySaw`) opens and
  shuts it, edits it on the pop-over and deletes it on a second press, ahead of the
  message's tap and Gradio's select; Copy leaves it out.
- **More → Video descriptions** (`_descriptions_row`) opens the library
  (`wireLibrary`, `mcMedia.library`).
- **The send box's list** (`wireMedia`): fixed on the page's body over the box,
  because Gradio writes `overflow: hidden` on a text box's block; it names the
  thread alone. The paperclip's trimmer is told the thread.

### 68.5 Verified

- `tests/test_llm_media.py` (79):
  - names and their numbers;
  - a video out of the last or every picture: `stills`, `in_view`, the builder's
    `_limit_images` and its own `_fit`, which charges a video a still's price;
  - `as_sent` and `spent`, the window and the builder;
  - the library: kept per part and character, written over, edited, deleted, a
    file taken out or emptied by hand, another data folder read as itself, its
    picture;
  - the question in the video's own times, after the reply on its wire;
  - the box under the reply in LLM Studio, never while it is written; the meter
    following a description as it is written, edited and deleted; compaction
    summarizing a video from what was written down;
  - the list: the newest sixty, what a macro made where its reply is, a picture
    sent again where it was last sent;
  - Conversation+ reading a video as `[@video.N]`, its snapshot naming it so, and
    never handing it to a macro as a picture;
  - the routes, on a real FastAPI app where there is one.
- `tests/test_llm_media_video.py` (40, with PyAV):
  - the video's fingerprint: uploaded, adopted or in another folder, the same
    video; a part's start to the half second;
  - the clock on every frame at its time in the video, a part further in included;
  - what a record says, remembered for thirty seconds and then read again;
  - the question after a reply that watched, with its status, Stop, limit and
    failure, and none after a reply that was not shown the video;
  - a part attached again goes as its words; `.again` and Watch it again look and
    write over; another part or character watches for itself;
  - a named picture or video attached, refused to a model that cannot see or read
    it before anything is kept, and numbered as it is sent whether or not the list
    was opened; a macro's video cut when first named.
- `tests/test_media_list_page.py` (25, Chromium): the list on `@media`, `@image` and
  `@video`, asked for once as it opens; the keys (Enter chooses and sends nothing,
  Shift+Enter the box's new line, Tab, Escape), a press that keeps the keyboard in
  the box; a late answer for another thread not drawn; the foot; the library, its
  edit and two-press delete; the box, and a press inside it its own.
- `tests/test_media_in_the_views_page.py` (16, Chromium): LLM Studio's box and list
  over its clipping block; the panel's box -- on the same revision, as the reader
  left it, left alone when the thread is drawn again for something else, not drawn
  under a reply being written again -- and its list; the studio's box, gone when
  deleted, and its list; Conversation+'s room standing aside for `@video`.
- Added beside earlier checks: `tests/test_llm_video_conversation.py` (54, 4 more:
  the window moving by what the next request carries, and Stop showing counting no
  video), `tests/test_video_trimmer_layout.py` (13, 4 more), `tests/test_llm_studio_js.py`
  (Copy leaves the box out), `tests/test_llm_studio_video_js.py` (the trimmer told the
  thread), `tests/test_plus.py` (`@media` naming no macro saved before),
  `tests/test_plus_page.py` (the badge on your video says `@video.N`), and
  `tests/test_assistant_video_js.py` translated: 172 tests more in all.
- 236 mutations -- 161 of the server's half and 75 of the page's -- each fail a test:
  182 on the first pass, and the 51 that survived it, with the 3 made afterwards for
  code changed since, once a test was written for each or, for one, tightened (the
  studio's box went with a delete only because a new revision made its bubble again).

### 68.6 The list the other way up, as a grid, and several at once (10 December 2026)

> "i want ability to change how the @image gallery renders. its should be newest on
> bottom, oldest on top. Also option to not only list view, but gallery thumbs with
> scrubber style we talk about."

> "I can upload multiple by attach, or @image to select from gallery."

All of it is the page's (`javascript/mc_media.js`): the `/media` route, its order
and the sixty it answers are as they were, no route was added, and nothing is held
open.

- **The other way up.** The server answers newest first and `update()` draws the
  answer reversed: the oldest at the top, the newest at the bottom, next to the box.
  Rows drawn new (`show()`'s `fresh`: the list opened, or a different set, as a
  narrower number gives) open on the newest, scrolled to the end; the same rows drawn
  again keep the row the keys are on. ↑ is the older and ↓ the newer, wrapping at
  either end as before, and only the list's own scroller moves to keep that row in
  sight (`reveal`), never the page.
- **List or Grid** (`VIEWS`, `viewOf`, `keepView`): two buttons with `aria-pressed` in
  a head over the rows, there while there are rows; the choice is kept by the browser
  (`localStorage["mc-media:view"]`, one for every view) and drawn at once, the box
  keeping the keyboard. Both views draw the same row (`row()`), so a press, the tick
  and Watch again are one path: the grid hides what each one is (the row's `title`
  says it) and draws the picture square, `object-fit: contain`, in
  `repeat(auto-fill, minmax(96px, 1fr))` columns -- four in a 460 px panel -- with the
  name under it. `grid-auto-rows: max-content` is not decoration: in a scroller given
  a height, `auto` rows share that height, and every picture overflowed a 38 px row.
  In the grid ← and → move a picture and ↑ and ↓ a row, stopping at the ends
  (`target`, `columns`), ↓ onto a short last row landing on its last picture; those
  keys are the grid's while it is open, where in the list ← and → stay the caret's.
- **The scrubber** (`scrubber`, `drawScrubber`), the Clipboard's and Again's row's
  drawn upright: a rail down the grid's right side, there only in the grid and only
  while the grid holds more than it shows; a handle as tall as the share in view (at
  least 32 px), where the view is; a drag with the pointer captured scrolls the grid
  however far the pointer drifts sideways; a press on the rail puts the handle's
  middle there and drags on; while held, *12–20 of 30* beside the handle -- the
  pictures whose middles are in view, of those listed (at most `ROWS_MOST`). It asks
  the server nothing.
- **Several at once.** A press or Enter puts the name in (`add`) and leaves the list
  open, the row ticked (`aria-selected` and ✓; in the grid a badge and a ring on the
  picture). The first goes in place of the `@` word and each one after it after the
  last: `held` is the box as the list's last choice left it, so its own `input`
  event and a click that moves nothing keep the list as it is, and anything else --
  typed, or the caret moved -- is the choosing over, the list following the word
  under the caret again or put away. A second press on a ticked row takes its name
  back out with the space after it (`remove`). Enter on a ticked row ends the
  choosing, so Enter, Enter never takes a name out by accident; Tab puts in the row
  it is on if it is not in, and puts the list away; Escape and a tap outside put it
  away. The ticks are read from the box every time (`mark`, `named`), never kept, so
  a list opened again ticks what the message names. Watch again puts in
  `@video.N.again` on a video not yet named, makes a plain name `.again`, and takes
  out a name that is so already (`again`). The list only writes names; what a
  message that names several carries is the server's (§68.1).
- **A key the list took** (`taken`): its keyup would read as the caret moving and ask
  for the list again once the four seconds are up, so it is ignored -- and every
  keydown clears it first, so a keyup lost with the focus swallows no later key.
- **On the page's body** (LLM Studio's send box), a name that makes the box grow has
  the list placed again over it (`write` places it, and again on the next frame).

**Verified.**

- `tests/test_media_list_page.py` (45, 20 more, Chromium), on thirty pictures where
  it needs a grid that scrolls:
  - the order: opened on the newest at the bottom and in view; ↑ the older, its row
    kept in view; a narrower number opening on its own newest;
  - the grid: the switch, kept across a reload and back; square pictures with names
    under, ▶ on a video's, what it is in its title; four columns, opened at the end;
    its keys by a picture and a row with the box untouched; the keys it takes asking
    the server nothing, and a keyup lost with the focus swallowing no later key; a
    picture chosen and taken back out, and Watch again, in the grid;
  - the scrubber: the grid's alone; only while the grid holds more than it shows; its
    handle the share in view, a drag moving the grid by the handle's travel with its
    label, to the top and back, the keyboard kept in the box; a press on the rail;
  - several at once: presses adding two and a second press taking one back out, one
    `input` event each and no blur; Enter adding and Enter on one added ending it;
    Tab; typing on, a name taken out first, and Backspace with nothing added; a tap
    outside; Watch again on a video already named; the list on the page's body placed
    again over a box that grew.
- Translated, not loosened, from newest first:
  `test_at_media_lists_the_threads_pictures_and_videos_oldest_at_the_top`,
  `test_image_and_video_list_one_kind_and_a_number_narrows_it`,
  `test_the_keys_choose_and_enter_sends_nothing_while_it_is_open` (Enter adds and the
  list stays open), `test_a_press_chooses_and_the_keyboard_stays_in_the_box` and
  `test_words_after_the_caret_keep_their_place_and_the_list_stays_shut`; and in
  `tests/test_media_in_the_views_page.py`, LLM Studio's list, where a second Enter
  puts the list away and a third sends.
- 46 mutations of `mc_media.js` each fail a test, the last two made for the keyup's
  bookkeeping once its tests were written. Not run in a Gecko build or on the user's
  machine.

## 69. A video to any model that reads pictures, and @video by its first frame (10 December 2026)

> "wan2gp video file was not read! I think we need a converter to convert first so
> that we can allow the LLM to read images. Also, can we get first frames as the thumb
> on @video so i can see what?"

A clip reached the model as llama.cpp's video only (§66.1): a Qwen3-VL projector,
ffmpeg beside llama-server, and a build that reads video. Anything else was refused at
Send, and a server that could not read the clip failed the reply with *Failed to load
image or audio file* after reading the whole prompt. Now a clip goes as llama.cpp's
video where it can, and as its frames, which are pictures, everywhere else.

### 69.1 How a clip goes (`mc_llm_video.way`)

- **As a video** (`VIDEO`): the projector reads video, ffmpeg is there (§66.2), and
  llama-server has not failed on a video this session. As before.
- **As its frames** (`FRAMES`): any other model with a vision projector. The reason is
  said on a line of its own under the trimmer's cost (`frames_reason`, `.mc-video-why`):
  *reads pictures but not video*, *ffmpeg is not installed* (with where to install it),
  *ffmpeg is not on the PATH*, or *llama-server could not read a video earlier*.
- **Refused** (`""`): a model with no vision projector, the one left that cannot be
  shown a clip at all (`refusal`), at Send and in an edit, in a sentence.

### 69.2 The frames

- **Read, never decoded.** A clip is a two-frames-a-second MJPEG AVI (§66.3), and each
  of its packets is a whole JPEG: the frames are read off them as they are
  (`clip_frames`, through PyAV's demuxer), each already stamped with its time in the
  video (§68.3). 0.0013 s for a five-second clip.
- **Which.** Every frame of a clip of ten seconds or less; past that, 20
  (`FRAMES_MOST`) spread evenly over it, the first and the last among them
  (`frames_sent`).
- **The request.** In the clip's place: a line saying what follows -- *[The video, as
  its 10 frames in order, two a second; each shows its time in the video at its top
  left.]*, or *as 20 of its frames in order, spread over its 40 seconds* -- then the
  frames as pictures (`frame_parts`). A clip that cannot be read is a line saying so,
  and no picture. Every prompt the thread builds sends a clip the same way
  (`as_video_parts`, asking `way` once a request, and only of one carrying a clip).
- **The cost.** A still's price for each frame (`IMAGE_TOKENS`, 300) and 40 for the
  line (`frames_tokens`): 20 frames are 6,040 tokens, where twenty seconds as a video
  are 4,522. The trimmer says *20 frames as pictures* and that price before the cut,
  and the window and the meter charge it (`message_tokens(how)`).
- **The log.** A reply's pictures line says *as 20 of its frames*.

### 69.3 A server that could not read it

A request carrying a video that llama-server refuses before anything of the reply has
come -- an error naming *failed to load*, *video*, *ffmpeg*, *ffprobe* or *decode*, with
nothing streamed but how far the prompt was read -- is sent again at once with every
video in it as its frames (`mc_llm_sessions._frames_if_refused`, `as_frames`). That
projector's clips go as frames from then on, until Forge starts again (`note_refused`),
and the log says so once:

> llama-server could not read the video a reply carries (…); it is sent as 20 of its
> frames instead, as every video is until Forge starts again

A failure after the reply began, or one that is not about the video, is the reply's,
as before.

### 69.4 @video by its first frame

The @ list (§68.1) shows a video by its first frame, upright as a player shows it, with
a ▶ over it (`mc_media.js`):

- a clip kept with a message: the first JPEG of its AVI, read off with nothing decoded,
  through the attachment route the sheet is served by (`?first=1`,
  `mc_llm_video.first_frame`);
- a video a macro made: its first frame decoded from WanGP's file
  (`mc_llm_video.first_picture`), kept small (384 px) in Conversation+'s own folder --
  never beside WanGP's file -- made again when the video is newer, and gone with its job
  (`mc_plus_jobs._first_frame`, through the card's `?small=1`).

### 69.5 Verified

- `tests/test_llm_video_frames.py` (40, with PyAV): how a clip goes for each projector,
  ffmpeg and a refusal, the trimmer's numbers; which frames go and what they cost; the
  frames as the clip's own JPEGs, read once a clip; the request as a video and as
  frames, and every kind of video part turned to frames; a thread whose model reads
  pictures only sent the frames, its log and its meter, and an edit; the retry: once,
  remembered, not after words, not for another failure, not for reading progress,
  through a whole reply, and never around a reply with no video; the first frames and
  the route.
- The page: `tests/test_video_trimmer_js.py` holds the trimmer's estimate as frames to
  `estimate(how=FRAMES)` over its whole table, and the count of frames that go to
  `frames_sent` for every `frames_most`; `tests/test_video_trimmer_layout.py` (Chromium)
  reads *12 frames as pictures* and the reason under it, and no reason for a clip sent
  as a video; `tests/test_media_list_page.py` finds ▶ on a video's thumbnail alone.
- Translated, not loosened: the refusals in `tests/test_llm_video.py`,
  `tests/test_llm_video_conversation.py` and `tests/test_llm_media_video.py` (a model
  that reads pictures is sent the frames; one shown none is the one refused), and the
  list's thumbnails in `tests/test_llm_media.py`.
- Checked against PyAV 17.1.0 on clips this extension cut. Not run with a llama-server
  reading the frames, nor on the user's machine: if a video is still not read, the
  log's pictures line says how it went, and a *could not read the video* line says the
  server refused it.

## 70. Several pictures in one message (10 December 2026)

> "I can upload multiple by attach, or @image to select from gallery."

A message carried one picture or video. It carries up to eight pictures now
(`MAX_PICTURES`, in `prompt_master/chat/history.py` and the conversation service and
operations), or one video alone.

### 70.1 Kept (`Message.more_images`)

- **The first picture stays where a picture always was** (`image_path`, `image_name`,
  `made_from`), so a reader of the file from before -- and everything that asks only
  for "the message's picture" -- reads the first. The rest are `more_images`, each
  `{path, name, made_from?}`, written only when there are some (`to_dict`), read back
  capped at seven with a path required (`more_images_of`), carried by a branch.
- `records`, `picture_count` and `_records(message)` (`mc_llm_media`) give every
  picture of a message, first to last; `more_urls` is a request's own copy of the rest,
  read back as data addresses (`mc_llm_chat_panel._read_back`), never written.

### 70.2 Sent (`_plan_send`)

- **In order**: the pictures uploaded for it (`attachment_token`, then
  `attachment_tokens`, each once), then the thread's own held on (`media`, one or a
  list), then those its words name (`_named_all`): every `@image.N`, in order, each
  once and never one already there. A message with nothing of its own whose first name
  is a video's goes with that video alone, as before; a video named after anything else
  is words.
- **Refused in a sentence, before anything is kept**: more than eight (*A message
  carries at most 8 pictures.*, the page's list checked before any upload is resolved),
  a video beside anything else (*A video goes alone in its message: send the pictures
  in another one.*), an `attachment_tokens` that is not a list. Everything resolved
  for it is let go on a refusal, and every token is spent on a send.
- **Numbered** in the thread one by one (`_number_media`), so `@image.4` and
  `@image.5` are a message's second and third.
- **The log** says *a message is sent with 3 pictures* for more than one, and a
  reply's pictures line counts pictures, not messages.

### 70.3 What the model is shown

- Every picture of a message is an image part, in order, after its words
  (`prompt._content`); under *The last one* the message with the newest pictures shows
  them all, and the rest are notes, one a picture: `[image: a.png] [image: b.png]`.
- The window and the meter charge each picture (`IMAGE_TOKENS` each: `mc_llm_window.costs`,
  `prompt._cost`), and LLM Studio's own copies keep up to sixteen fitted pictures
  (`FITTED_KEPT`, from eight).
- Conversation+ labels every picture a message carries (`[@image.4] [@image.5] …`,
  `mc_plus.labelled`), so a macro is given any of them by its number, and a picture's
  prompt goes with each one a macro made (`made_lines`).

### 70.4 Shown and edited

- A message's view carries the rest as `attachment.more`, each `{url, available, name,
  made?}`, and Conversation+'s numbers as `plus_more`; LLM Studio draws them in a row
  (`mc-llm-attached-many`).
- An edit that removes the picture, or replaces it, takes the rest with it. LLM Studio's
  Edit keeps them while its chip shows the first picture unchanged
  (`_same_as_kept`), since its chip holds one.
- LLM Studio's paperclip and chip hold one picture, as before: several go from there by
  naming them (`@image`, whose list now picks several, §68.6). The Forge Assistant's
  panel, the WanGP studio and Conversation+'s room attach several (docs/22 §3.77).

### 70.5 Verified

`tests/test_several_pictures.py` (43): kept and read back, capped, a branch; the prompt,
under either choice, and the window's cost; sent -- uploads, their numbers, an old
thread's numbering, a token twice, holds, names, a name already held, the cap and its
refusal before anything is resolved, every item let go past eight, a list that is not
one and entries that are not pictures, the log, and the last or every picture; a video
alone, named first and named after; the view's `more` and `plus_more`; an edit, and LLM
Studio's chip the same and another of the same size. Translated, not loosened:
`tests/test_plus_attach.py`'s upload and hold together, refused before, now both go.

## 71. The status line while the conversation comes back after a re-roll (10 December 2026)

A re-rolled prompt (docs/28 §24) reads the thread as it was when the prompt was first
written, which sets the conversation's reading aside in llama-server's slot; the
conversation is then read again in the background, and says so (2026-12-10: "I just
want it to be very explicitly shown within the progress dialog").

- **Its own words from its start.** The cache update takes a lead (`schedule(key,
  build, said)`; `lead(conversation)`): `LINE`, *Updating cache…*, or `RESTORE`,
  *Bringing the conversation back after the re-roll…*. A lead other than `LINE` is on
  the pages before llama-server has said anything (`CACHE_UPDATE {updating, line}`, and
  the snapshot's `cache_reading` `{line}` alone), then with how far
  (`line(found, said)`): *Bringing the conversation back after the re-roll… 40% of
  2,000 tokens, about 3 s left*.
- **Everywhere the cache's line is drawn**: LLM Studio's quiet line (`_cache_status`),
  the Forge Assistant's status line, the WanGP studio's and Conversation+'s room's,
  from the store's `cacheReading()`, which keeps a line before any progress
  (`{line}`).
- **A message sent meanwhile** waits for it, saying *Waiting for the conversation to
  come back after the re-roll…* and how far (`RESTORE_WAITING`, `_told`).
- **One asked while another reads** reads next, saying what it is for when its reading
  starts (`again_lead`): a plain reading after a re-roll's says *Updating cache…*, and a
  re-roll's after a plain one says it is bringing the conversation back.

Verified: `tests/test_plus_progress.py`'s `TestTheCacheLine` (the first line, how far
after its words, a plain update, the wait, one asked while another reads in either
order, the reading asked for saying so, LLM Studio's quiet line, the snapshot before and
after llama-server says) and the store's in `tests/test_plus_progress_js.py`.

## 72. A reply's steps, named on the status line (11 December 2026)

The round's approved list: "Name each step on the status line" -- *Loading Qwen4 onto
the RTX 5090…*, *Restoring this conversation's saved cache…*, *Reading the
conversation… 45%*, *Thinking…*, *Writing…*.

- **Loading.** A conversation's reply that starts its server says which model goes where
  (`mc_llm_sessions._loading`): the catalogue's name for a model of the catalogue, else
  the name its header gives, onto the card the runtime names (*the NVIDIA GeForce RTX
  5090*), or with no card on the processor. A warm server says *Preparing…*, an update of
  llama.cpp says itself, and a model it cannot name *Starting llama-server…*.
- **Restoring.** A saved prompt cache read back says so while it is
  (`RESTORING`, from `mc_llm_slot_cache.stream_conversation`'s report before
  `restore`, `saved`), then how far the rest is read (§62.4).
- **Thinking… and Writing…** A reply that thinks says *Thinking…* at its first thought
  (`THINKING_TEXT`), and *Writing…* from its first word (`PHASE_TEXT[GENERATING]`,
  *Generating…* until now), and the panel's line when a reply has said nothing yet
  (`progressLine`). Waiting for a turn says *Waiting for its turn…* (*Waiting for
  resources…* until now).
- **Kept as they were**: the writers', Prompt Studio's and Krea's *Starting
  llama-server…* and the GPU's waits (*Waiting for image generation on GPU 1…*): Krea's
  progress reads its phases from those words (`mc_progress`).

Checks: `tests/test_llm_step_names.py`.

## 73. A picture or a video pasted into the send box (11 December 2026)

> "i need the ability to copy and paste files into the reply box if they have accepted file
> types".

`javascript/llm_studio.js` hears a paste on the window's capture phase (`onPasted`) and,
for one in the send box or the edit row's box (`PASTE_BOXES`), asks the Forge Assistant's
reading of it (`forgeAssistant.pastedFiles`, docs/28 §41) what it carries: the pictures the
server takes (PNG, JPEG, WebP), and in the send box a video while the trimmer is on the
page. A video goes to the trimmer as the paperclip's does (`takeVideo`), alone, the status
line saying so when pictures came with it, as the panel says it; a picture to the
chip's own Gradio file input, set from a `DataTransfer` with its `change` sent, which
Gradio's upload hears as a picked file (`handTo`) -- the first, the status line saying so
when more than one came (`noteHeld`), since the chip holds one. The edit row's box takes a
picture into the edit row's chip and leaves a video alone. Words pasted with them stay in
the box, unless they are only the file's own name or path; a paste of words alone is the
box's own. A picture pasted from the clipboard, which the browser names `image.png`, is
named by the time it came (`pasted-143502.png`).

Checks: `tests/test_llm_studio_paste_js.py` (node), and `tests/test_llm_studio_paste_live.py`
on a real Gradio 4.40 page on both bundles, which pastes through headless Chromium's own
clipboard (`navigator.clipboard.write` with the clipboard permissions, then Ctrl+V): a
trusted paste whose picture lands in the chip and is sent with the message's words.

## 74. llama-server's copies of conversations in system RAM (12 December 2026)

> "rather than writing to disk, can we just go to system RAM? If I understand correctly,
> Qwen4 cache is less than 1 GB, and I have plenty on my system RAM."

Asked of Learn's conversation (docs/28 §43): a question asked there and the thread the user
comes back to should each find their state, not be read again. llama.cpp b13007 already
does this, and nothing here had to make it. When a request takes a slot whose conversation
it would mostly lose, the server copies that conversation's state into system RAM -- its
cache, its draft's cache, its checkpoints (`update_prompt_cache`, `prompt_save`) -- and
loads the copy the new request extends furthest (`prompt_load`). That prompt cache is on
for every model but the ones llama.cpp calls decision models, up to `--cache-ram` (8,192
MiB unless told otherwise). Learn's conversation is therefore never written to disk (its
slot is not saved, docs/28 §43.6); the copy in RAM is what brings the thread back. (Since §76
Learn's conversation runs on a start of its own, stopped when Learn closes, and its copies go
with the process: a thread reopened there is read again.)

The user's reading is right for an ordinary thread. Qwen4's cache is 13,600 bytes a token
at q8_0 (§54.2), so a 50,000-token thread's copy is about 0.7 GB, and under 1 GB up to about
70,000 tokens. What `mc_llm_prompt_ram` adds around llama.cpp's copies:

- **Room for a long context.** One conversation at a whole long context is larger than
  llama.cpp's limit -- Qwen4's cache alone is 13.3 GB at a million tokens -- and a copy
  larger than the limit is not made (*prompt state size … exceeds cache size limit*), so
  that thread would be read whole again. A start of a long required context (131,072 tokens
  and up, where the writers' room begins: `SIDE_CACHE_FROM`) is given `--cache-ram` room for
  one conversation at its whole context (and, until §76, Learn's beside it: Learn has a start
  of its own now, given no flag), with a quarter
  more for the draft's cache and the checkpoints a copy carries, never less than llama.cpp's
  own 8,192 MiB and never more than a sixth of the machine's RAM (`flags`, `wanted_mib`). The
  start says so: *llama-server may keep up to 17.2 GB of conversations in system RAM
  (1,048,576 tokens of context)*, Qwen4 at a million on a machine of 96 GB. Every other start
  keeps llama.cpp's own limit and is given no flag, as is a build that does not list it. The
  limit is a ceiling the copies grow to, not memory taken: llama-server lets the oldest go
  when it is reached.
- **What came from the cache, after every reply.** `mc_llm_sessions` keeps the newest of a
  reply's reports of how far its prompt has been read (`return_progress`, §62.4) and says,
  when the reply ends: *the reply's prompt was 41,230 tokens, 41,180 of them (100%) from
  llama-server's cache; it keeps 1.4 GB of conversations in system RAM* (`_say_cached`). A
  return to a thread that was set aside for another conversation is read off that line:
  nearly all from the cache, or not.
- **What the copies take.** At the verbosity this extension starts llama-server with, b13007
  writes *cache state: N prompts, X MiB* into llama-server.log as a request starts on a
  slot. `Runtime.prompt_cache_bytes` reads the last of those since the server started
  (`held_bytes`), which the line above ends with and LLM Studio's Setup shows beside what is
  loaded: *System RAM: LLM · 12.0 GB, conversations kept by llama-server · 1.4 GB*.

**Counted only where it is said.** What a start or a stop decides is unchanged. A server
whose weights are on the card is never stopped for its copies, and the free RAM every
decision reads is the operating system's, which has the copies in it.

**Where a thread is still read again.** In the writers' room -- one cache of the
conversation's context and 32,768 tokens beside it, shared by its two slots (§54.3) --
llama-server clears an idle slot to make room, without a copy, when the cache runs out
while a prompt is read (`try_clear_idle_slots`). That takes a thread within 32,768 tokens of
its whole context (and, until §76, Learn's conversation past the writers' 32,768 tokens); the
thread is then read again whole when the user returns to it.

Checks: `tests/test_llm_prompt_ram.py`, two more in `tests/test_llm_reading.py` (the line
after a reply, and none without a report) and one in `tests/test_llm_setup_panel.py`.

## 75. Replies 8,192 tokens long where nothing names a length, and why a reply ended (12 December 2026)

> "512 tokens is, by default, is a very low number ... can you please update those token
> limits to be something that is a lot more useful for me, creating very long prompts and
> long conversations? I have the VRAM."

**8,192 where nothing names a length.** A reply's length where neither a thread, a
character's Conversation+ settings (docs/28 §44), a model's saved defaults nor its card
names one is 8,192 tokens (`mc_llm_generation.REPLY_DEFAULT`, the `reply_tokens` setting's
default), where it was 512 at the user's word of 5 December (§54.8: "1. per model 2. 512").
Qwen4's card still says 131,072, and a length a thread chose, or a model's defaults saved
with **Save as defaults**, still goes over it: a saved default holds only what was chosen,
so a model whose defaults were saved before keeps its 512 only if 512 was chosen. Reply
length's choices are unchanged (512 to 131,072, never longer than the context). The limit
costs no memory: llama-server reserves nothing for it, and a reply ends where the model
ends it. The reply's room in the window for a thread with no reply yet is unchanged at
512 (`mc_llm_window.RESERVE_NEW`, §50): the window measures the replies a thread has
written and moves when a longer one would not fit. The other limits Conversation+ asks
for -- its refine pass, its check, what the character saw of a video, a call's prompt --
are docs/28 §45's.

**Why a reply ended.** llama-server says it in a streamed reply's last chunk,
`finish_reason`: `stop` where the model ended it, `length` where its limit did. The
vendored client reads it (`llama_client.finish_reason_of`, `finishing`) and hands it to a
caller that asks for it (`stream_chat`'s `on_finish`); the saving client does the same
(`mc_llm_slot_cache.stream_conversation`'s `on_finish`); a client from before is called as
it always was (`mc_llm_sessions._finish_to`). A reply's `DONE` carries it
(`data["finish"]`; `mc_llm_sessions.finish_of`, `LENGTH_FINISH`), the conversation keeps it
on the operation (`Operation.finish`) for Conversation+ to read (docs/28 §45.3), and a
reply its limit ended says so in the log: *a reply reached its length limit (8,192 tokens)
before it ended*. Nothing is shown on the page for an ordinary reply: what was written is
the reply, and Continue writes on from it.

Checks: `tests/test_plus_limits.py` (the two clients, `DONE`, the log line);
`tests/test_llm_generation.py` and `tests/test_llm_generation_defaults.py` translated to
the new default.

## 76. Learn on a start of its own, and a server moved to system RAM keeps its context (12 December 2026)

> "I want the token limit adjusted so that I can actually do the learn chat. but not
> adjusted for the normal chat. they should have different values."

Learn's conversation (docs/28 §43) had run on the model's own server, so on the user's
5090 its prompt -- the character, the whole reference, the user's macros -- did not fit the
model's own context, and the only way through was a larger context for every thread. Since
docs/28 §56 a Learn question asks for a context of its own, and this section is the
runtime's half: what a start of its own is, and how it stays apart from the model's own.

**A start of its own.** `sized(configuration, context)` is the configuration a request
asking for `context` tokens of its own runs at: that many tokens, required (never shrunk to
fit, §54.3), and `Config.asked_context` set; for 0 it is the configuration itself.
`Runtime.client(context=…)` takes it, and the WanGP wait before it is asked at that size
(`wangp_waits(cancel, context)`, `_wait_out_wangp`), so a Learn start long enough to step
aside for WanGP waits for WanGP's floor as a long required context of the model's own does
(§54.4), where the model's own short context would not. The signature a running server is
compared against (`_signature_of`) and the identity of the settings it was started from
(`_identity`) both carry `asked_context`, so Learn's start is never the model's own start and
the model's own never Learn's: a request for one stops the other and starts its own, even
where both placements came out the same. What a start of its own leaves to the model's own:
the one-time start (*Start once at N tokens*, `_once`), the writers' room
(`_wants_writers_room`), and the RAM copies' room (`mc_llm_prompt_ram.flags`, §74): its
copies go with its process.

**Which start is up.** `Runtime._asked` is the size the running server was started for, 0
for the model's own, set with the process by every start and every move (below) and read
only while a server runs. `serves(context)` says whether the running server is the start a
request asking for `context` would get, which the status line asks before a reply to say the
model is loaded again for it. `context_for(asked)` is what a request runs at: what llama.cpp
granted the last start of that kind, else what that start asked for, else `asked` itself or
the configuration's context -- the model's own last report kept apart (`_own_report`), so a
request of the model's own built while Learn's start runs, or after it stopped, is fitted to
the model's own context and not to Learn's. `stop_asked(reason)` stops the running server
only when it is a start of its own, which is how Learn's close lets go of everything that
start held of its conversation (docs/28 §56.3); the model's own server is never stopped
there. `warm_client()` never hands Learn's start to a background job: its identity is not
the configuration's.

**Moved to system RAM, it keeps its context.** With Setup's *When the image side takes the
VRAM back* set to *Keep it running in system RAM* (the default stops llama-server), a server
on the card is moved off it by `_restart_in_system_ram`. That move read the server's
placement after `_stop_locked` had cleared it with the rest of the process's state, so every
server moved there came back at a placement's default of 8,192 tokens, whatever it had run
at: the model's own threads then sent prompts sized for their own context to a server that
could not read them. Found on 12 December 2026 by the first check that let the stop run (the
checks before stubbed it); the placement, the projector and Learn's size are read before the
stop now. A start of its own is moved as itself -- at its own size, `_asked` kept, its
identity `sized` -- so the model's own next request starts the model's own and Learn's close
stops the moved one.

**Found, not changed.** A server moved there is never reused by the next request that
reaches the runtime. `_stop_locked` clears the accelerator identity (`_accelerator`) that
`client()`'s early return compares with the plan's, which is never empty, and the move puts
nothing back; the negotiation's reuse check compares the signature the move records -- the
seven parts the runtime used before the signature grew -- with what `_signature_of` builds
now, and the two never match. So the next request stops the moved server and starts another
wherever the negotiation then places it, back on the card when it finds room. And a moved
server still reads as holding its VRAM: its placement keeps `on_gpu` with no layers
(`with_layers(NO_LAYERS)`) and its report is the start on the card, so `resident_bytes` (and
with it `counted_bytes` and the growth check) count memory it has given back. Both are older
than this round and arise only under that non-default setting; they are left for the user's
word. `tests/test_plus_learn_start.py`'s moved checks ask what the move itself sets, and
stop before a later request. (Changed in the next round, at the user's word: §77.)

Checks: `tests/test_plus_learn_start.py` (36): `sized`; Learn's start beside the model's own,
either after the other, at its own number; a second question on the same start; a warm
client never Learn's; `context_for` before, during and after Learn's start, and what
llama.cpp granted; closing stops Learn's start alone; a one-time start and the writers' room
left to the model's own; the reply asking for it; the status line's size; a start moved at
its own size and still Learn's, and the model's own moved at its own size; the WanGP wait at
Learn's size. `tests/test_llm_prompt_ram.py`: Learn's own start is given no `--cache-ram`.

## 77. A server moved to system RAM is the server it was, and is reused (12 December 2026)

> "For the next round, I want the RAM fix"

§76 found it: with Setup's *When the image side takes the VRAM back* on *Keep it running in
system RAM* (the default stops llama-server), a server the image side took the card from was
started again in system RAM (`Runtime._restart_in_system_ram`) and never reused. Reading the
move against a start found more than §76 said. The move started the process bare -- the
launcher's fixed arguments and nothing else -- so it ran with llama.cpp's default cache types
where the start may have had q8_0, one slot where it may have had more, and without
`--jinja`, the patched chat template, the control vector, `--slot-save-path`, `--cache-ram`,
the video folder and the accelerator. A moved server was another server, and
reusing it as it was would have answered a conversation with no control vector, a different
template and a cache that could not be saved.

**The same start, in system RAM.** The move now starts the server through `_launch`, as a
start of that placement is: the placement it ran with made system RAM's
(`_moved_to_system_ram`: no layers, `on_gpu` false, no expert split; the context, cache
types, caches and draft kept), the configuration it ran from (`sized` with `_asked`, so
Learn's start stays Learn's), the projector it had loaded and the plan it was started with,
so every flag a start of that placement gets is given (`_launch_flags`, `_profile_arguments`).
The card stays named on `--device`, as for Mixed Conservative's placement -- llama.cpp can
still hand it the operations it hands a card holding no layers -- and like that placement it
is counted as holding no VRAM: `resident_bytes` and `counted_bytes` answer 0, the register
holds nothing for it (`_record` retires the key), `_touch` declares nothing, a reclaim finds
nothing to give (`release` answers 0 for a placement off the card, and stops nothing), and
`host_ram_bytes` counts the model. `_launch(..., moving=True)` leaves out the line that says
the card is idle for want of room, which is advice for a placement nothing was free for.

**Recorded as a start is.** The process, the placement, the signature (`_signature_of`, which
the negotiation's reuse check compares), the identity, `_asked`, the projector, `_working`
(what a failed upgrade falls back to), the report (`_record`, with a note saying why it is
there: *moved to system RAM for <what took the card>; it stays loaded and answering, more
slowly*) and the accelerator identity it ran with, which `client()`'s early return compares.
A move whose card reading has not caught up answers what the server held on the card, and is
kept running either way: `release` no longer stops a server it has just moved because the
reading said 0.

**When it goes back onto the card.** The move notes the plan in force (`_note_placement`):
the plan that took the card is the plan this placement answers. Under it, every request
reuses the moved server -- room in the middle of a generation is not an offer (`_outgrown`).
At the next plan, or with no plan and no image job on its card, the growth check previews a
placement, and `_worth_restarting` now answers the one case it had answered by the card
alone: from system RAM back onto the card only for at least a quarter of the model's blocks
(`_worthwhile_layer_gain`) and never for less context than the moved server holds -- a
preview that lands on no layers, or shrinks the context to fit, would stop a server that is
answering for one that is no better, or forgets the front of the conversation. A move back
that runs out of memory starts the moved placement again (`_working`), as any upgrade does,
and is not tried again until the card has the room it was short of (`_RefusedUpgrade`). Left
unnoted, as the move left it before, no later plan was a boundary, and the server would have
stayed in system RAM for as long as any plan was in force -- once one generation has run,
always.

**And a start that cannot be read is stopped.** A failure between a start's answer and its
report (reading the card, the load report, the slots) now stops the process it started
before the failure leaves `_launch`, for the move and for every start: nothing is left running
that no handle reaches (§21.2).

Checks: `tests/test_llm_moved_to_ram.py` (29): the next request reuses it while the image side
holds the card, under the plan that took it even with room, while an image job runs with no
plan, for Learn's start and for a background job; it goes back at a plan that leaves room, not
at one that leaves none (and the plan is recorded as considered), with no plan and no job when
the card has room, and back to system RAM when the move back runs out of memory; what is worth
going back for, on `_worth_restarting` itself; the moved placement; the flags, cache types,
slots, card and projector of the start; no idle-card line; the identity, accelerator and
signature recorded; no VRAM held and the model counted in system RAM; the report's note; a
reclaim that finds it moved; a move whose reading has not caught up, and what it reports
freed; a start that cannot be read after it answered, and a move that fails. Twenty-three
mutations of the move, the launch, the reclaim and `_worth_restarting` each fail one.
`tests/test_llm_studio.py`'s check of a move whose process fails its health check builds a
real configuration now: the move reads the whole of one, where the bare start read six fields.

## 78. The model's own overfill, and a server in system RAM, are not WanGP's (12 December 2026)

> "If the model does not change, and the LLM is running on my 5090, there should have been
> no reloading."

The user's `model_chain.log` and `llama-server.log`, read with WanGP's own log ("wan2gp did
not have any models in memory"): at 15:21:41 WanGP held 1.0 GB of the 5090, idle, with no
model loaded; its ceiling left the language model 28.8 GB, and the model held 28.7. A
message's first picture allocated the vision encoder's buffers past what the start had
measured, and the card's free memory fell to 1.9 GB of the 2.0 GB kept for WanGP. The watch
read the reserve filled by the model itself (§54.10's `_ours_filled_it`) and stopped the
server -- under *Keep it running in system RAM*, moved it (§77) -- in the middle of the reply,
whose connection was reset. In system RAM the server still held 2.4 GB of the card, its CUDA
context and the buffers llama.cpp keeps for the card it names, and the watch filed that as
WanGP's: WanGP at 3.2 GB, a peak for the rest of the session, and the next start onto the card
put seven layers' experts in system RAM to leave WanGP room it never used.

### 78.1 The model's own, while WanGP rests

`mc_wangp.observe`: with a server of ours on the card and WanGP not generating, what the card
holds above WanGP at rest before this reading (`rested`), by no more than `GROWTH_TOLERANCE`
(512 MB, what an idle WanGP moves by), is ours -- added to `ours` and recorded as the
reading's `grown`, never to `others`. So it is never filed as WanGP's peak or floor, the
ceiling stays where it was, and the next start is placed against the WanGP there is. Past the
tolerance, or while WanGP generates, every byte is WanGP's, as before.

`_squeeze` asks `_overfilled(seen, reserve, answering, generating)` for an overfill of ours
(the reserve gone with WanGP no bigger than at rest), on both of its paths -- a server placed
under WanGP's peak, and one that steps aside (§54.4). While WanGP rests it stops the server
only when the overfill leaves WanGP less than half its reserve (`OVERFILL_LEFT`) and no reply
is being written on the card: `_answering_on` finds a turn of the language model holding that
card's processor, compared by the server's own execution domain, else by the card. A reply
being written is waited for, and the next tick after it decides. While WanGP generates, the
reserve is its working room, and the server steps off at once, as before; WanGP grown into the
reserve stops it at once, reply or not. Each case that keeps the server is said once a card
(`_say_overfill`): *… WanGP is at rest, so the server stays where it is*, or *… a reply is
being written, so the server is looked at again when the reply ends*.

Under a peak of WanGP's above its rest, from an earlier generation, a server over the ceiling
only by what it took after it was placed (`ours - grown <= cap`), with the whole reserve still
free, stays: counted as ours, the same few hundred megabytes would otherwise read as *WanGP's
peak … leaves the LLM …* and stop it.

### 78.2 What a server in system RAM keeps on the card

`Runtime.off_card_bytes(card=)`: what a running server placed off the card, on CUDA, still
holds on the card it names -- its report's `observed_bytes`. Zero for a server on the card, a
process that has died or been stopped, another card, the processor, and settings that cannot
be read. It is not `resident_bytes`: a reclaim gives none of it back (§77). The watch takes it
out of what it files as WanGP's (`mc_wangp._off_card`), and `_counted` adds it to the room a
placement counts as the server's own, so the server moving back onto the card is placed
against what its stop gives back -- still no more than the card's reading saw it take
(`seen_bytes`, §63).

### 78.3 Checks and mutations

`tests/test_wangp_ours_at_rest.py` (25, new): the user's buffer kept and said once, and said
again after the watch forgets; counted as ours and never as WanGP's peak, the ceiling 29 GB
again once it is gone; with nothing of ours on the card, every byte WanGP's; half the reserve
still free enough; WanGP past the tolerance stopping it; an overfill that takes most of the
reserve waiting for the reply and stopped after it; WanGP growing into the reserve and a reply
on the other card not waited for; a reply found by its card when the server cannot name its
processor; WanGP generating, its growth its own; under a remembered peak, a server over the
ceiling only by its own buffer kept and one placed above it stopped; a server in system RAM
not filed as WanGP's, given nothing to stop, and another card's not taken off this one. Nine
of them run twice, for a server placed under WanGP's peak and one that steps aside.
`tests/test_llm_moved_to_ram.py` gains ten (`TestWhatItKeepsOnTheCard`): what a moved server
keeps, on its own card alone; counted as room its stop gives back, unless the card's reading
never saw it; nothing for a server on the card, a stopped one, a dead one, one on the
processor or one whose settings cannot be read; the server back on the card as big as the
card allows with 2 GB read free beside it; a reclaim that still gives back nothing. Two
checks of `tests/test_wangp.py` are translated to an overfill that takes most of the reserve,
as on the 5090 of 2026-12-06 (0.3 of 2.0 GB left), which the rule they hold still stops.

Every check was put to the mutation that must break it: 41, of which 40 were caught at first
and the last once the on-card server's check gave it a measurement of its own -- its stand-in
held nothing, so it read 0 for the wrong reason. Code that changed nothing was taken out while
choosing them: two guards of `mc_wangp._off_card` that its `try` already covers, and an Intel
GPU's check in `Runtime._off_card` that the CUDA check already makes.

Not run on the user's machine or against a real WanGP. If a reply is still cut off on WanGP's
card, the console's *stopped llama-server on GPU … for WanGP* line says which rule stopped it,
and WanGP's own log says whether WanGP had grown.


## 79. Pictures as attached, only with their message, their notes, and @deepvision (15 December 2026)

Asked in one conversation, after a review of a vision tool's design: the model's copy of a
picture at most a megapixel, its shape kept ("not to change the actual image that is saves"),
as a setting beside 640; the picture as attached kept and shown ("I dont want the shrunken
images in the gallery... or really even in the conversation+ thread"); a picture seen by the
reply to its message alone, every picture of that message, and notes after ("Those notes need
to be living"); and `@deepvision`, the model choosing its own tools ("which could be
multiple"), its looks hidden ("1. hidden"), no grid labels the user would speak ("2. I dont
need the grid labels").

### 79.1 The picture as attached, and Picture detail

`mc_llm_attachments.store` keeps the decoded picture as a PNG beside the record
(`keep_original`, `chat-images/.originals/<sha256 of the record>.png`; Conversation+'s
`plus-originals` read as a fallback, `original`). What is shown (`shown_file`, `markup`,
`serving_url(whole=True)`) and what the model is sent (`data_url`, through
`mc_llm_vision.for_model` at `picture_detail()`) start from it; a record whose small copy is
gone shows nothing, as before. `mc_llm_media.listing` draws tiles from the small copy and
`url` from the original. `mc_llm_vision`: `OPT_PICTURE_DETAIL` (Automatic, Standard, High),
`picture_detail` (Automatic is High on a `card:` place), `fitted_size`, `for_model` (a JPEG
already within the cap with no orientation goes as it is), `still_tokens` (300 or 1,000), read
by the window's costs, the meter's reading and `mc_llm_tokens`.

### 79.2 Only with its message

`mc_llm_window.ONCE` (`"message"`) beside `LAST` and `EVERY`; `mode`, `default_mode` (Setup's
every picture on, EVERY; off, ONCE), `sees_once`. `mc_llm_picture_notes.as_sent`, the last
step of `ops._as_sent` (every prompt the thread builds goes through it), takes every picture
of every message of yours but the last -- or all of them when `spent`, the next message's
prompt -- and writes its note in its place; and in every thread puts each `@deepvision`
finding into the message whose reply found it, by the reply's digest (`findings_for_reply`).
The tests before this round run under the old defaults (`conftest`'s
`_pictures_as_the_older_tests_knew_them`; `pictures_as_shipped` marks the new ones).

In a Conversation+ thread, since 2026-12-19, neither: an earlier picture is one line, and a
note and its findings go with the message being answered only while the picture is in play,
the model looking any other up with `<notes of="@image.N"/>` (docs/28 §82). The rule above
stays for LLM Studio's own threads.

### 79.3 The notes

`ops._write_picture_notes`, after `_describe` and before the cache update: in a ONCE thread,
for the pictures of the message just answered that the character has no note of, one question
on the reply's wire, prefilled (`_note_request`, `note_question`), held to `note_schema(n)`
(one string a picture), asked again without the schema if the server refuses it, two minutes
at most, Stop ends it. Read by `read_notes`. Kept with `save_note`; a note's later growth is
`add_finding`, dated, with the tool and the reply's digest, never written over; at most 60
findings. A prompt carries a note's first words cut to 1,600 characters. A read ahead follows.
Since 2026-12-19 a note and every finding hold 5,000 tokens (17,500 characters; 6,000 and
2,000 before), the question may write 5,000 (2,048 before), a picture is noted only when no
copy of it has a note with words -- a deep look's findings alone are none -- and a layout's
finding is kept whole (docs/28 §84).
Routes `{PREFIX}/picture-notes` (`mc_llm_media_api`), the page's `mcMedia.notesLibrary`.

### 79.4 @deepvision

> **Since 2026-12-23 the model is asked once** for every look, not once a look, and what the
> looks showed is written down after the reply: docs/30 §16. What follows is how it was built;
> the tools, the budget, the notes and the rule that nothing sent is written over stand.

`mc_llm_deep_vision`: `asked` (`@deepvision` and `.zoom`, `.scan`, `.compare`, `.colors`
(`.colours`), `.frame`, `.check`, `.layout`; an unknown tool is no ask), `candidates` (the
message's pictures, its named ones, else the thread's 6 newest, each with its note and a file),
the tools (`zoom`, `scan` with `scan_grid`, `compare`, `colours`, `frame`, each from the file as
attached, each picture through `for_model` at High), `rounds` (each round a question appended
to the last user turn and an answer held to `plan_schema`: `saw`, `next` from the tools offered
and `answer`, `picture`, `other`, `box`, `time`; the look appended as an assistant JSON turn and
a user turn of its pictures; at the budget one more question for the last look's `saw`; the
answer's instruction after the last look, and `.layout`'s even without one), `budget` (4, 2,
1), `keep`. `ops._deep_vision` runs it before the reply streams, on the reply's own wire, four
minutes at most, then replaces the request's messages with `saved=False`; `_keep_findings`
grows the notes once the reply is saved. `deepvision` is reserved (`mc_plus.RESERVED`,
`mc_plus_macros.RESERVED`); Conversation+'s @ list offers it and its tools.

`.layout` with a macro (2026-12-15: "take the layout of image one, and create a BBOX layout with
character from image 2"; the macro your message named had run from your words): the answer's
instruction names the macro and asks for its call with the layout alone as its prompt
(`answer_words(recipe, macro)`, the macro from `ops._layout_macro` -- the first your message
names, else the pin, that takes a layout in a thread whose BBox is on), keeping from each
picture what the message asks for. A reply that writes the layout and no call has the layout
run all the same: `ops._reply_layout` reads it (`mc_plus_layout.read`) and hands it to
`mc_plus.settle` as `drafted`, which calls the named macro with it marked `drafted`, and
`mc_plus_jobs.create` runs a drafted call as written, its card saying *ran from the layout
the reply wrote* (with BBox off, the reply's prompt without its JSON, *ran from the prompt
the reply wrote*). `Record.recipe` says which recipe a message's look was.

**Replaced the same day** (2026-12-15: "When i ask for a @deepvision.layout it is printing a
BBOX prompt in the reply, but i want those details to go into the image notes that are hidden,
not in the reply ... With @deepvision, i want the LLM character to describe in natural
language, but the result of the tool should go into the image notes"): after the looks, the
layout is asked on its own (`layout_question`, the macro's form when one is named), held to
`layout_schema` (`layout_format`, `LAYOUT_TOKENS` 4,096 a reply long -- `ops._deep_fields`
takes `max_tokens` out of the fields as the reply's length -- asked again without the schema
when the server refuses it), read by `read_layout` (`mc_plus_layout.read`, a layout with no box
being none) into `Record.layout`, kept as a finding of the first picture (`Layout: ` and the
JSON, `tool` `layout`), and given to the reply's wire as the model's own turn, followed by
`answer_words(recipe, macro, layout=True)`: answer in your own words, plainly, no JSON, the
layout already in the picture's note, and with a macro, that it runs it and not to call it.
`ops._reply_layout` reads `Record.layout`, never the reply's words: the JSON with BBox on,
else the caption, background and boxes' descriptions as plain words; the card says *ran from
the layout deep vision wrote* (*..., as words*). *Deep vision: writing the layout…* on the
status line while it is asked.

Not built: `.text` (reading words), `.measure`, a video's `frame` from a WanGP output (only a
clip you attached), and the plain threads' @ list offering `@deepvision` (typing it works).

Not run on the user's machine, against a real llama-server answering a JSON schema with a
picture, or with Qwen4's grounding. If a deep look takes none, the log's `deep vision — N
look(s)` line and the failure before it are the first thing to look at.

## 80. Full and Shared on WanGP's card (17 December 2026)

The user, after reading why ten pictures with a re-rolled count took fifteen minutes (the model
was held to WanGP's session peak while WanGP was idle, 29 of 41 layers on the card and the
experts in system RAM): "as soon as wan2gp needs vram that's not available, LLM should jump into
shared mode, so wan2gp only generates with vram"; "It should abandon the current response ... a
real retry at that point" with "the same cache and seed"; "for return to full, i want it
immediate when there is no queue pending in wan2gp".

**Hearing WanGP.** Mini Paint NEO's bridge 1.25.0 wraps wgp's `acquire_main_GPU_ressources`, the
one call a run makes before it loads anything, and waits up to 8 s for Forge's word that the
card is clear; its `minipaint_neo.wangp.starts` keeps one watch open and hands subscribers each
`start` (with the run's model) and each change between `busy` and `idle`. `mc_wangp.listen`
subscribes once, from the watch's `arm`.

**Busy** (`mc_wangp.busy`): Mini Paint's `pending()` -- a worker, a task, anything queued, a
Clipboard job being prepared -- or a Conversation+ video queued or writing its prompt
(`mc_plus_jobs.videos_waiting`). None when nobody can say, which keeps the old rule.

**The two sizes** (`cap_bytes`): busy, `shared_cap` -- the card, less the most WanGP has needed
for the model it runs (`model_peak`, kept in `wangp-peaks.json` in the LLM data folder, noted by
`observe` while WanGP has work), else its session peak, less the reserve; a model never watched
running here (`_starts["learning"]`) gets the whole card for its first run. Not busy, `cap_now`.
The watch reads a not-busy card by the step-aside rules (`aside=True`), and stops a server over
the shared size while busy at once.

**A start** (`_make_room_for_a_run`): every server of ours on WanGP's card over the shared size is
stopped at once, reply or not, and `aside_at` noted. `mc_llm_sessions._conversation` writes a
reply whose server went then once more from its start: the same request, its seed drawn first
when it asked for a new one (`_same_again`), a `RESTART` event that the ops and the re-roll take
as "start again from nothing" (*WanGP needed the card: writing the reply again in shared mode…*).

**Idle** (`_grow_back`, also each watch tick): a server placed while WanGP had work
(`_shared_cards`) is stopped when no reply is being written on its card and the whole card would
hold more, and `ops.regrow` reads the last conversation into a server started for the whole card
(`mc_llm_cache_update.schedule(..., start=True)`, `_started`; *Taking the whole card back from
WanGP: reading the conversation into it…*).

Tests: `tests/test_wangp_full_shared.py`; Mini Paint's `tests/test_wangp_starts.py`.


## 81. A re-roll keeps the conversation's slot in RAM (17 December 2026)

The user, after round 137's re-rolls: "I'm starting to think that reroll takes too long.
especially when I have image data in the cache that's being re-rolled. should we revisit
this idea of having a separate cache? like a backup cache"; then, "I'm okay with reroll
pushing a save of the cache to my system RAM, and it should not compete with any other of
my cached LLM RAM. It's a whole new container per se."

### 81.1 Why it was slow

A re-rolled prompt (`mc_plus_jobs._reroll`) is the thread up to the call, sharing the
conversation's front, so llama-server writes it into the conversation's own slot: the
front kept, everything after the call dropped. The update after it (`RESTORE`) read the
rest again -- every message after the call, every picture encoded again, and on a hybrid
model (Qwen4) from the checkpoint before the cut. llama-server's `--cache-ram`
(`mc_llm_prompt_ram`, §74) never helps: it saves a slot's state only when a request would
lose most of it, and a re-roll shares the front. A second slot was weighed and not built:
the re-roll would read the whole front in it.

### 81.2 What it does

- **Whose each slot is.** `mc_llm_slot_cache.Server` counts every conversation request
  that uses a slot (`note`): `KEPT` -- a reply or a cache update, which leaves the slot
  holding the conversation as it stands; `STIRRED` -- a prefilled question beside it
  (the refine pass, the check); `ASIDE` -- a re-roll. A request stopped before the slot
  is known stirs the conversation's. `clean_slot` answers the slot holding the
  conversation untouched since; a disk restore counts as `KEPT`.
- **Kept.** `ChatRequest.aside` (set by `_reroll`, through `_set_aside`) reaches
  `stream_conversation` as `cache=ASIDE` (`mc_llm_sessions._leaves`, asked only of a
  client that takes the word). There `mc_llm_reroll_backup.keep` saves the clean slot
  with llama-server's slot save (`.reroll`, in the saved caches' folder), reads the
  bytes into its container, removes the file, and the re-roll is pinned to that slot
  (`id_slot`).
- **Given back.** `_reroll` asks `ops.rewarm(..., restore=True)`, which schedules the
  cache update with `restore`: once its turn comes (`_Gpu`), `_given_back` writes the
  bytes back, `POST /slots/N?action=restore`, removes the file and marks the slot clean
  again (`restored_to`). Not given back -- no backup still good, a refusal -- it reads
  the conversation again as before. A message waits for it rather than taking its
  place (`holds`); another re-roll's while it waits is the same giving back, and any
  other change comes after it (`again`).
- **Stale.** A backup is good while the conversation's last `KEPT` turn is the one it
  was saved at and the server is the one it was saved on; a Count of re-rolls saves once.
- **Its room.** `SHARE` (a sixth) of total RAM, `RAM_LEFT` (4 GB) always free, the
  least recently used let go first (`_make_room`), and the drive's own 2 GB for the
  moment of the file. A stopped server's backups are let go (`_let_go_of_backups` in the
  runtime), and a start sweeps `.reroll` files a stopped process left.

Correctness never rests on it: llama-server keeps a slot's tokens with its state and
resumes only as far as they match, so a backup that does not hold what the next prompt
has is a slower start, never a wrong word.

### 81.3 The Count on a card

`mc_plus_jobs.again` reads the bar's Count of the thread pressed in (`_thread_count`;
`mc_plus.batch_for` answers a count of 1 since §73 of docs/28): Again's runs after the
first and every run of Re-roll prompt are `_count_run`s, each re-rolled when its turn
comes. A fixed prompt runs once.

Tests: `tests/test_llm_reroll_backup.py` (a stand-in llama-server that keeps what each
slot holds), `tests/test_plus_reroll_count.py`; `tests/test_plus_batch.py`'s Again
translated to the Count's runs.


## 82. Conversation caches on a RAM disk, or nowhere (17 December 2026)

Asked of §81's hand-over file: "Isn't that going to introduce SSD thrashing? Why can't we
just write it directly to the RAM? I don't want this to touch my SSD." Read against
llama.cpp b13007's own server: the only way it hands a slot over is a file it writes
itself (`SERVER_TASK_TYPE_SLOT_SAVE` and `_RESTORE` call `llama_state_seq_save_file` and
`_load_file` on a path in `--slot-save-path`); there is no slot-to-slot copy on the API
and no way to pass the bytes. And the saved prompt caches of §30 and §54.5 had written
every reply's slot to the models drive since they were made. Then: "rebuild our cache
handling so that it never writes to SSD. There should be a toggle to decide whether or
not I want to save that cache inside of my RAM folder or not at all."

### 82.1 The setting

`mc_llm_slot_cache.OPT_SAVE` is now `model_chain_llm_ram_disk_caches`, **off** by
default, beside `OPT_FOLDER` (`model_chain_llm_ram_disk_folder`); the old switch
(`model_chain_llm_saved_caches`, `RETIRED_SAVE`) is not read. Setup → Context:
**Conversation caches** *Off* / *RAM disk*, **RAM disk space for them (GB)** (the old
budget's key), **RAM disk folder** with **Use this RAM disk folder**, and a line saying
where they are kept and how much they take, or why nowhere (`ram_disk_html`,
`why_not`).

`directory()` is that folder or None, and `launch_flags` gives llama-server a folder only
then: with none it writes no slot file anywhere, the saved caches stand down and so does
§81's backup. A RAM disk not there at a start (`_drive_there`) leaves that start keeping
nothing, said once a session; it never falls back to a drive. Since §85 so does one
that does not answer in 10 s.

### 82.2 What counts as a RAM disk

`folder_refusal`: a whole path, not a network folder, its drive there, and not the
drive the machine starts from (`drive_kind`, asked once a drive until `forget_kinds`):
on Windows the drive in `SystemDrive`, on Linux the filesystem mounted at `/`. Any other
drive is taken as the RAM disk the user says it is. The Setup never saves a folder
refused there; one whose RAM disk is not made yet is saved and said.

As built on 17 December, a drive was also refused when PowerShell said it was real
(`Get-Partition | Get-Disk`, `Get-PhysicalDisk`: SSD, HDD or SCM media, or a bus in
`PHYSICAL_BUSES`). That refused the user's AIM Toolkit RAM disk, and was removed on
19 December (§89).

### 82.3 The backup's file stays on the RAM disk

`mc_llm_reroll_backup` keeps the slot's file where llama-server wrote it rather than
reading it into this process and writing it back at each hand-over: one copy, no copy
step. `_Backup` holds the path and size; a backup whose file is gone is stale; `forget`,
`let_go` and `_make_room` remove the files. Its room is the caches' own: a backup bigger
than the space given is not made, backups make room among themselves least recently used
first, the saved caches' prune counts what backups take (`beyond_budget(reserved=)`), and
the RAM disk keeps `FREE_LEFT_BYTES`. §81's `SHARE` and `RAM_LEFT` are gone.

### 82.4 The old files

`sweep` runs at every start, saving or not, and at the page's first build
(`model_chain._recover_llm_models`, waited for 20 s at most since §85.2): `.slot` and
`.reroll` files in the LLM data folder's `prompt_caches` and every models folder's
`.prompt-caches` are removed.

Tests: `tests/test_llm_ram_disk_caches.py`; `tests/conftest.py`'s `ram_disk` fixture and
`keep_caches_on_ram_disk`, through which every test of saving now says where its RAM disk
is; `tests/test_llm_saved_cache_drive.py`'s folder tests replaced by the sweep's;
`tests/test_llm_reroll_backup.py` translated to the file on the RAM disk.


## 83. A reply's save settles; a thread is read again once its results are in (18 December 2026)

The user, with `model_chain.log` and `llama-server.log` from a day on the RAM disk:
"based on logs, feel like there is still delay / latency on the chat thread, even with
the ram drive. Let me know if you can see any other improvement opportunities." Read
from them, on Qwen4 at 86,000 tokens with the experts of 12 of 41 layers in system RAM:

- every message after a Conversation+ reply read about 2,400 tokens again (5.2 s at
  about 520 a second), the checkpoint restored at the end of the message before it;
- the reply's result lines were written into it as each picture finished, after
  llama-server had read the reply, and the one cache update that ran (after the
  picture notes) came after the first of four results;
- every reply was saved at once -- 3.4 to 3.55 GB in about 5 s -- and the question
  that notes its pictures waited behind that save (6.1 s to read 117 tokens); the
  cache update then saved again.

Built at the user's word ("lets go with your low risk recommendations"):

### 83.1 Read again after the last result

`mc_plus_jobs.write_pending` notes each thread a result was written into, and once a
thread has nothing still to write -- no job of it queued, writing its prompt or running,
and no result of it waiting (`_results_to_come`) -- reads it again through `ops.rewarm`
(`_read_ahead`). One reading for a reply's results, never one a result. A job waiting for
Run under Ask first is the user's to start and holds nothing back. `mc_llm_cache_update.schedule`
keeps a re-roll's giving back that is waiting, and reads after it.

### 83.2 A reply's save settles

`mc_llm_slot_cache.Server.save_later` waits `SAVE_SETTLE_SECONDS` (1.5) before the save,
and makes it only when the slot's turn (`_touched`, kept by `note`) is the one the reply
left and no later save of the conversation is waiting (`_waiting`, `_take_waiting`). A
request of the same slot first -- the picture notes, the check, a cache update -- means
the save is not made; what used the slot saves it as it is then (a reply its own, a
question beside the conversation the cache update after it). `Runtime._stop_locked` makes
a save still waiting before it lets the process go (`_save_waiting`, `Server.save_waiting`),
only for a process still running.

Not built, and said to the user to try and measure: a larger `--ubatch-size` for prompt
reading with experts in system RAM (it takes compute-buffer VRAM), and fewer context
checkpoints (about 70 MB each, 30 in each 3.5 GB file).

Tests: `tests/test_llm_save_settles.py`; `tests/conftest.py`'s `_saves_made_at_once`,
under which every other test's save is made at once, as they were written for.


## 84. One cache write at a time; a server that stops answering is ended (18 December 2026)

The user, with `model_chain.log` and `llama-server.log`: "I asked the LLM to generate
images with re-roll on, and i saw the first set of images, but then it looked like two
reply occurred, and the second set of images for both never loaded. Also, i tried
deepvision ... second time i ran it go no response". Read from them:

- At 12:49:10.6 the cache update after the reply finished, and its save settled 1.5 s
  later (§83.2): llama-server answered the save's question about its slots and began
  writing the file (`/slots/0?action=save`).
- In the same second the reply's re-roll pass (§81, Count's Reroll) began. Its backup
  asked about the slots too. The question was never answered: llama-server's log has no
  line after that moment. It was dropped after 10 s, and the save timed out after its two
  minutes (*could not save this conversation's prompt cache (timed out)*).
- The pass held the card's turn throughout. Row 2's four jobs never ran, and the next
  `@deepvision` waited 275 s behind it until the user stopped it.
- The "second reply" was the re-roll pass, which is written as a continuation of the reply.
- The single re-rolls before it had worked: their save and their backup were at least
  4 s apart.

Space was not the cause. Each file is about 2 GB, the RAM disk is 16 GB, and 2 GB is
always left free (§54.5). What stopped llama-server's loop -- two writes of one slot's
2 GB at once, or the RAM disk not answering -- is not in either log. So every wait now
has an end, and the two writes can no longer meet.

Built at the user's word ("build those"):

### 84.1 One write at a time, never the same bytes twice

- `mc_llm_reroll_backup.keep` takes the saves' own lock (`Server._saving`), so a backup
  and a save are never asked of llama-server together. A restore after the re-roll
  (`put_back`) takes the lock too.
- A save still settling for the same turn is made at once (`Server.take_waiting`), and
  that saved file *is* the backup. When the conversation's saved cache holds the slot
  as it stands (`Server.saved_file`: saved by this process at this turn, and still on
  the drive), nothing more is written. Such a backup is not the backup's own file
  (`_Backup.owned` False): it is never removed when the backup is let go, and it does
  not count against the backups' room. A reply after the save makes the next re-roll
  write a file of its own, as before.
- A question about the slots that times out means nothing is written. A save is not
  made, and a backup is not kept (`_expected(strict=True)`, `NotAnswering`). The
  conversation is read again after the re-roll instead.
- A drive that does not say how much room it has within 5 s (`free_bytes` on a thread of
  its own, `DRIVE_TIMEOUT`, `DriveStalled`) gets no save and no backup, rather than
  holding the reply that asked.

### 84.2 A server that stops answering is ended

`mc_llm_watchdog.Watch` watches every conversation reply (`mc_llm_sessions._conversation`,
`_streamed(watch=)`). It hears every piece the reply hands on: words, thinking, reading
progress, *Restoring…*.

- A reply quiet for 30 s has its server asked about its slots every 15 s. llama-server's
  loop answers that between two batches, so any answer, even an error, is a loop that
  turns.
- A reply with no sign of life for 2 minutes, whose last question also went unanswered,
  is a stopped loop. `Runtime.end_stuck` ends the child process first, without the
  runtime's lock, because whoever holds the lock may be waiting on that same server. It
  then drops the saves still settling (`Server.drop_waiting`), so nothing is sent to
  whatever starts next on that port, and stops the runtime as any stop does.
- The reply fails in a sentence: *llama-server stopped answering for 2 minutes … so it was
  stopped to give the card back. It starts again with the next request.* The card is
  given back, and the next request starts the server again.

Tests: `tests/test_llm_reroll_backup.py` (*TestTheSavedCacheIsTheBackup*,
*TestNothingIsAskedOfAServerOrDriveThatDoesNotAnswer*), `tests/test_llm_slot_cache.py`
(*TestNothingIsAskedOfAServerThatDoesNotAnswer*, *TestASaveKnowsWhatItHolds*),
`tests/test_llm_watchdog.py`.


## 85. A RAM disk that does not answer never holds the start (18 December 2026)

The user, after updating the extension and restarting the computer: "major issue, after
i installed extension and rebooted, forge wont start!" The console stopped after the
theme's line (*this Gradio does not know chatbot_code_background_color …*) and said
nothing more. `model_chain.log` ended with the session before the restart, because the
log file is opened only at `app_started` (`mc_logfile.attach`). The session before it
ran the build before §84, and nothing §84 or docs/30's later rounds added runs at the
start or while the page is made.

What runs there and touches the RAM disk is §82's: `_recover_llm_models`, a
`before_ui` callback, sweeps the old folders with `directory()`, and the Setup's
Conversation caches line, made with the page, asks `why_not()` and `usage()`. On
Windows each asks `Path(anchor).exists()` of the RAM disk and, on a drive not yet
asked, PowerShell's storage cmdlets; nothing bounded the first, and `subprocess.run`'s
own timeout, on Windows, kills PowerShell and then reads its pipes again with no
limit. A process held in a disk driver -- a RAM disk's driver still coming up after
a restart -- cannot end until the driver lets go, and its pipe stays open until then.
That is the likeliest hold. It was not seen happen: nothing was logged.

### 85.1 Every question to the RAM disk is bounded

- `drive_answer` asks whether the drive is there and what it is on a thread of its own
  and waits `DRIVE_CHECK_SECONDS` (10 s). Past that, `DriveStalled`, and
  `folder_refusal` answers `STALLED`: *The RAM disk did not answer, so nothing is kept
  for now. It is asked again the next time the model loads.* The question is left to
  finish (`_Asking`, in `_asking` by folder). Until it has, the same folder's next
  question raises at once and starts no thread. A question still inside its time is
  waited for, to the end of that time.
- `usage()` lists the folder (`_count`) through `_within`, at the same limit, and
  counts nothing past it. `launch_flags` makes the folder the same way and keeps
  nothing past it, said once.
- `_powershell` was a `Popen` with `stdin` `DEVNULL` and `communicate(timeout=15)`,
  then `_end_tree` and `DriveStalled`. It went with the drive-type check on
  19 December (§89): nothing here starts a process now.
- The Setup saves a folder whose RAM disk did not answer, as it saves one whose RAM disk
  is not there: every model load asks its drive again before anything is written.

### 85.2 The start waits 20 s at most

`model_chain._recover_llm_models` runs `mc_llm_library.recover()` and the sweep on a
thread (`_recover_llm_models_now`). The page waits for it `RECOVER_WAIT_SECONDS` (20 s)
at most, then says so and builds itself while the thread goes on.

### 85.3 A start that stalls says where

`mc_startup_watch.arm()` runs first when `scripts/model_chain.py` loads:
`faulthandler.dump_traceback_later(120, repeat=True, file=sys.__stderr__)`. If Forge has
not started 2 minutes on, every thread's stack is written to the console, and again
every 2 minutes. `disarm` cancels it, on `app_started` (the first callback this script
registers) and on `script_unloaded`. A start in time writes nothing. It is the
console's alone: Model Chain's log file is not open yet, and `NoPaths` cannot filter
`faulthandler`, which writes past `logging`. A stack names the installation's folders,
as any traceback on that console does.

Tests: `tests/test_startup_stall.py`; `tests/conftest.py`'s
`_no_stall_report_left_armed`, which cancels the report the import of
`scripts/model_chain.py` sets, after every test.


## 86. The RAM disk emptied whenever Forge ends, starts or reloads (18 December 2026)

The user, after §85: "Can we ensure that we empty our memory from RAM disk when [Forge
is] restarted or killed? I don't want it to be held if we have to do a restart for any
reason." Until now a WebUI restart kept the saved caches, by design (§30, §82): the
first reply after it read the file back. On a RAM disk that file is memory, and a Forge
that does not come back, or comes back with another model, leaves it held until the
computer restarts. Since this round nothing of ours outlives the Forge that wrote it.

### 86.1 What is removed, and where

`mc_llm_slot_cache.empty_ram_disk(when)` removes the files directly in the RAM disk
folder (`folder_setting()`) whose names end in `_suffixes()` -- `.slot` and
`mc_llm_reroll_backup.SUFFIX`, `.reroll` -- and answers `(files, bytes)`. It runs
whether caches are on or off: a folder chosen once is emptied for as long as it is
chosen. It never touches a folder `folder_refusal` refuses -- a real drive, a RAM disk
not there, one that did not answer -- and lists and removes through `_within` at
`DRIVE_CHECK_SECONDS`, so a stalled RAM disk costs a start 10 s at most and its files go
at the next. The log line counts files and gigabytes and names no folder. Never raises.

It runs:

- **At every start**, in `model_chain._recover_llm_models_now` after the sweep of
  §82.4, before any model is loaded (`"left from before this start"`), inside §85.2's
  20 s.
- **At Reload UI**, in `_on_script_unloaded`, after `mc_llm_runtime.shutdown()` has
  stopped llama-server, so no server is writing; `mc_llm_reroll_backup.forget()` lets go
  of the backups it held first, since their files are about to go.

### 86.2 A process that waits for Forge to end

A killed process runs no `atexit`, no signal handler and no `finally`, so the emptying
at the end is another process's: `mc_ram_disk_guard.py`, Python's own library alone
(`-I -S`; it imports nothing of the extension's). `launch_flags` asks for one
(`_guard`, then `mc_ram_disk_guard.watch(folder, suffixes)`) the first time it gives a
llama-server the folder; one a folder, started again only if the last one has ended.
`watch` logs once a session and never raises; a guard that cannot start leaves the
folder to the next start.

The guard (`main`):

1. **Waits for Forge's process** (`wait_for(parent)`). Windows: `OpenProcess(SYNCHRONIZE)`
   and `WaitForSingleObject(INFINITE)`; `ERROR_INVALID_PARAMETER` (87) from
   `OpenProcess` means the process is already gone. Any other refusal, or a handle it
   cannot get, removes nothing. Linux: once a second, whether `os.getppid()` is still
   Forge's process -- once Forge ends the guard is handed to another parent.
2. **Empties the folder** (`empty`): only files directly in it whose names end in the
   suffixes it was given, and only those last written no later than
   `LATER_SECONDS` (10 s) after Forge ended, so a file a new Forge has already written
   is never touched. A file still held open -- a llama-server Windows is ending with
   Forge's job (`mc_llm_runtime._die_with_us`) -- is tried again every half second for
   `EMPTY_SECONDS` (30 s).
3. Ends. It writes nothing anywhere else and logs nothing.

It is started on its own, so that what ends Forge does not end it (`_options`):
Windows `CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB`,
standard handles on `DEVNULL` and none inherited; a job Forge was started in that
refuses the breakaway is retried without it (`_spawn`). Closing Forge's console ends
every process attached to it, and the guard is attached to none. Linux:
`start_new_session=True`.

### 86.3 What it does not cover

A guard ended together with Forge -- a launcher whose job ends every process its
children start and refuses a breakaway, or a Linux kill of the whole process tree --
removes nothing; the next start does. A power loss or a crash of Windows takes the RAM
disk with it. And the files are only this extension's: a RAM disk's other files, and
the RAM disk itself, are AIM's or the user's.

What it costs: the first reply of each conversation after Forge starts again reads the
conversation whole, as after a reboot of the computer. Within one Forge session a
saved cache is read back as before -- after an Unload, a change of device, WanGP's
Shared mode (§80), a server ended by the watchdog (§84) or a move to system RAM.

Tests: `tests/test_ram_disk_emptied.py`, among them a real Forge stand-in killed on
Linux whose files are gone within seconds while a file not ours stays;
`tests/conftest.py`'s `_no_ram_disk_guard_started`, which keeps every other test from
starting a guard (a test that wants one is marked `ram_disk_guard`).

## 87. A Conversation+ thread read again when its macros or BBox change (18 December 2026)

From the user's logs of 18 December: at 16:24:48 a reply read 25,676 tokens from
nothing, 28.8 s, after a macro was saved at 16:23:02 and two deleted at 16:24:16 and
16:24:18; at 16:35:48 one read 36,237, 41.2 s, after BBox was turned on at 16:34:58.
Both are the front of the prompt changing: a Conversation+ thread's system prompt ends
with the list of the user's macros and, with BBox on, the layout's rule
(`mc_plus.plus_note`), and everything after a change is read again. The user: "Fix
rereads then merge"; then "Also those BBOX changes too". A re-roll's wait for the cache
update was looked at in the same logs and kept: the re-roll then read 95% of its prompt
from the cache.

**Since 22 December 2026** (docs/28 §101) BBox is no part of the system prompt -- its rules
go with the message being answered -- and each macro is a note there, its guide, ticks and
sizes in its reference: turning BBox on or off, and a change of a macro's guide, settings or
sizes, change no note and read nothing again. The thread route calls `system_changed` for
the Conversation+ switch alone; `BBOX_ON` and `BBOX_OFF` are gone. Adding, removing or
renaming a macro, or a change of its About, kind or fixed prompt, is still read again as
here.

### 87.1 What its cache was read with

`ops._plus_note(key)`, which every request of a thread calls -- a reply's and the cache
update's (`_windowed`), Learn's measure (`_learn_needed`) and Compact's -- keeps a
SHA-256 of the note it answered in `_notes_read`, by character and thread, the empty
note of a plain thread too, and the thread in `_latest_plus` when its note is not empty:
the Conversation+ thread whose request was built last. Learn's conversation (§76) is not
kept: it has its own start and its own note. Nothing is written to disk; a thread not
sent in this process has no cache in llama-server to keep.

### 87.2 A change, and the reading after it settles

`ops.system_changed(key=None, why="")` is told of a change:

- by `mc_plus_macros._write`, after every write of the macros file (`_changed`, with no
  key: the thread in `_latest_plus`), saved, renamed, deleted or edited. It only starts
  a timer, so it is safe under the store's lock;
- by the thread route (`mc_plus_api.thread_set`), with the thread, when its BBox or its
  Conversation+ switch changed (`BBOX_ON`, `BBOX_OFF`, *Conversation+ was turned on* or
  *off*). Ask first, the pin, the batch and Reroll are not in the system prompt and tell
  it nothing.

It answers False for a thread `_notes_read` does not have and when
`mc_llm_cache_update.warm()` says no server is running. Otherwise it (re)starts a timer
of `SETTLE_SECONDS`, 4 s, for that thread, cancelling one already waiting: a macro saved
and two deleted are one reading. When the timer runs out, `_settled` reads the note
again and, if its digest is not the one kept, calls `rewarm(key)` -- the cache update of
§40, *Updating cache…*, with its rules: a message sent while it waits takes its place,
one sent while it reads waits for it. The update builds the thread's request, which
keeps the new note's digest, so the same note is never read twice. The log line names
why and no thread: *Conversation+ — the macros changed, so a thread's system prompt
changed; it is read again in the background so the next message reads only itself*.

A change back before the timer runs out (a macro added and deleted) reads nothing; so
does a change the list does not show -- a guide, LoRAs, literals (`fingerprint`, §20
of docs/28). Never raises: a failure is a debug line and the next message reads the
conversation whole, as before.

### 87.3 What it does not cover

Only the thread last sent is read again after a change of the macros: every other
Conversation+ thread lists them too and reads its conversation whole at its next message,
as before: reading every one would hold the card once for each, for threads that may
not be sent again. `forget_notes()` empties it all, for the tests (`tests/conftest.py`'s
`_forget_conversation_plus_notes`).

Tests: `tests/test_plus_system_rewarm.py`.

## 88. The RAM disk notice, and Send locked until it is acknowledged (18 December 2026)

The user, after a RAM disk that was off while Forge believed it on: a very large error,
dismissible only by acknowledging it before going on, and whether the extension can talk
to AIM or start it. Of the proposal: "Yes, lets build this."

### 88.1 The check

`mc_ram_disk_check`. While caches are on (`OPT_SAVE`, with room given), `_ask`:

1. `mc_llm_slot_cache.folder_refusal` -- the drive is there and is not the system
   drive, 10 s at most (§85, §89);
2. `_try_folder` -- the folder made if it is not, `CHECK_BYTES` (4 KiB) of random bytes
   written to `.model-chain-check-<pid>`, flushed, read back, compared and removed, on a
   thread of its own, `WRITE_SECONDS` (5 s) at most (`_within`). The name ends in neither
   `.slot` nor `.reroll`, so the emptying (§86) never counts it.

The reading: `off` (caches off, or no room given: nothing is said), `ok`, or `failed`
with `reason` in plain words and `cause` (`missing`, `stalled`, `unset`, `refused`,
`write`). The drive is named in the reason (*R: is not there*), never in a log line;
under `LOW_MEMORY_BYTES` (2 GB) free the reason ends *Windows has only 1.1 GB of memory
free*, because a RAM disk that grows as it is written cannot grow without it.

When: `mc_ram_disk_api.install` at `app_started` (`check_later("start")`); every
`launch_flags` with caches on (`"model"`); a `Server.save` refused for its folder, short
of room, or whose `/slots` save failed (`"save"`; not when llama-server did not answer,
which is not the drive's); and a view's GET (`check_if_old`: a reading under
`FRESH_SECONDS`, 3 s, answers without asking). `check_later` runs one check however
often it is asked while one waits or runs; `check` waits for one already running
instead of asking twice.

### 88.2 The lock

`_State.episode` counts the times the reading went from anything else to `failed`;
`acknowledge(episode)` keeps the episode on the user's screen, and an older one is
ignored. `blocks` is `failed` and not acknowledged. So the acknowledgement lasts while it
keeps failing, and ends when the RAM disk answers again and then fails again, or when
Forge restarts (the state is the process's).

Every view holds its sends (§88.3); the server holds too:
`mc_llm_conversation_ops.begin` raises `Refused(RAM_DISK_OFF, REFUSAL, ram_disk=...)`
(409) after its other refusals and before the plan, so every generating command --
send, regenerate, continue, resend_from_user -- from any view, LLM Studio's Gradio Send
included, is refused with *Your RAM disk is off, so conversation caches are not being
kept. Open the RAM disk notice and choose “I understand, continue without caches”, or
“Check again” once it is back.* Follow-ups that do not pass `begin` (a Count's next
reply, `rewarm`, Conversation+'s card runs) are not held: they come from a send the user
already made.

### 88.3 The views

`service.capabilities()` carries `ram_disk` (`summary()`: state, reason, drive, episode,
acknowledged, blocks), so the panel, the studio and the room hear it with every bootstrap
and idle look. `GET/POST /model-chain/llm/ram-disk` (`mc_ram_disk_api`, behind the
conversation key): the full reading with `memory_free` and `aim`; `check`,
`acknowledge`, `open_settings`.

`javascript/mc_ram_disk.js` (`window.mcRamDisk`) keeps the page's reading and draws the
notice, an `mcSheet` of kind `ram-disk`: the lead, what it means, *Why: …*, AIM's
program and the free memory, what Send does now, and **Open AIM's RAM disk settings**
(where found), **Check again**, **I understand, continue without caches** (or **Close**
once chosen). `take(reading, visible)` opens it for an episode this page has not shown
while a view is on screen; `opened()` asks the route as a view comes on screen;
`holds()` at a send opens it and answers true while it blocks; `chip(doc)` is a red
*RAM disk off* button with its own inline look (so a shadow root needs no style), shown
while the reading is `failed`, opening the notice. Each view:

- **The panel** (`forge_assistant.js`): `Shell.send`, `sendAgain` and `act`'s
  regenerate, continue and resend_from_user hold; the chip before the grip
  (`paintRamDisk`, from `render`); `open` asks.
- **The studio** (`forge_assistant_studio.js`): `send`, `sendAgain`; the chip at the end
  of the head; `open` asks.
- **Conversation+** (`forge_assistant_plus.js`): `Plus.send` (Learn's too), `command`'s
  regenerate, continue and resend_from_user, and an edit's `sendEdit`; the chip in the
  head, inside the top bar; `Plus.open` asks.
- **LLM Studio** (`llm_studio.js`): the upload hold's capture-phase listeners hold Send
  and Enter in the send box (the edit row's Save is not a send); `nominate` holds
  regenerate, continue and resend; a press that goes asks the route for the next one; the
  chip after the Conversation chip (`wireRamDisk`), and the header coming into view asks.

### 88.4 AIM, watched

`aim_status`: on Windows, whether `RamDyn.exe` is running (psutil's process list by name;
None when it cannot be read) and whether `RamDiskUI.exe` is found -- in the running
program's folder, else Program Files' `AIM Toolkit` or `ImDisk`. `open_settings` opens it
with `os.startfile`, so Windows asks for an administrator's leave as when it is opened
by hand. Nothing here makes, starts or stops a RAM disk, nor needs an administrator.

Tests: `tests/test_ram_disk_check.py` (the check, the lock, the refusal, the route),
`tests/test_ram_disk_notice_page.py` (the notice through Conversation+),
`tests/test_llm_studio_ram_disk_js.py` (LLM Studio's holds) and
`TestTheRamDiskHoldsSend` in `tests/test_assistant_v2_js.py` (the panel's). Every other
test runs with `check_later` a no-op and the state forgotten (`conftest`).

## 89. The RAM disk folder taken at your word (19 December 2026)

The user, with the notice of §88 open -- *Why: This machine reports that folder's drive
as a drive, not a RAM disk, so nothing is kept* -- and AIM Toolkit's own settings: a
16 GB RAM disk on R:, dynamic allocation, NTFS, virtual memory, made at Windows'
start, with `RamDyn.exe` running. "im getting this error. see also my setup"; "do we
need to care about how its reported?"; "i setup the drive, i know its a ram disk";
"yes remove the check, PR and merge".

### 89.1 Why it was refused

AIM's RAM disk is a disk presented by its own StorPort miniport (`phdskmnt`), as a
SCSI disk. Windows lists such a disk with a bus type of its choosing -- SCSI, RAID or
another -- and §82.2's check took RAID, and every bus in `PHYSICAL_BUSES`, as a real
drive. *A drive*, in the sentence, was the bus, not the media. Which bus the user's
Windows gave was not seen: the user's machine was not reachable from here.

### 89.2 What is checked now

`folder_refusal` refuses an empty folder, a relative path, a network folder, a drive
that is not there (`NOT_THERE`), a drive that did not answer in 10 s (`STALLED`), and a
folder on the system drive (`SYSTEM_DRIVE`: *That folder is on the drive this machine
starts from, which is not a RAM disk, so nothing is kept.*). `drive_kind` answers
`"system"` or None: `_windows_kind` compares the drive with `SystemDrive`, `_posix_kind`
asks whether the folder's mount is `/`. PowerShell is not started, so nothing about a
drive is logged and nothing can hold a start for 15 s. `PHYSICAL_MEDIA`,
`PHYSICAL_BUSES`, `RAM_FILESYSTEMS`, `_powershell`, `_end_tree` and
`POWERSHELL_SECONDS` are gone.

§88's write test still runs: a folder that cannot be written and read back is still
*RAM disk off*. What it cannot tell is a folder on an SSD that the user chose as a RAM
disk; that is taken at the user's word, and a slot file would then be written to the
SSD. The README and Learn's reference say to choose a folder on the RAM disk.

Tests: `TestTheFolder`, `TestWhatWindowsSays` and `TestOnLinux` in
`tests/test_llm_ram_disk_caches.py` (`test_an_aim_ram_disk_folder_is_taken` with
`subprocess` stood in to hold that nothing is started), the system drive in
`tests/test_ram_disk_check.py` and `tests/test_ram_disk_emptied.py`; `TestPowerShell`
in `tests/test_startup_stall.py` went with what it tested.

## 90. Always ready: the reply let go first, a line to wait in, the next message read ahead, full speed said (20 December 2026)

The user, after §89 and a plan approved in conversation ("Sounds good"): "It should always be
ready for me to hit the button ... I would be okay with that going into some sort of queue";
"we definitely need more statuses as well, because now [I] often have to wait and it's not
clear what is happening"; "tell me what context window I need to set in order to ensure that
I get full 5090 speed ... give me a recommendation as well if it's not on the card"; "make
sure you set logs so we know if this is effective ... ensure no PII in logs. No prompts or
names". The room's side -- the read-ahead's request, Ready on open, room kept under the
reader -- is docs/28 §89.

### 90.1 The reply let go first

`ops._finish` used to write a reply's picture notes (§79.3) and what the character saw of a
video (§68) before it let the reply go, so Send stayed busy through them -- 10 to 20 s for a
picture on the 5090. Now the reply is let go at once (`_release`, the views told, the
operation ended) and what follows it runs on a thread of its own (`_follow_up`): the video's
description, the notes, the check, then the cache update and the read-ahead. Each is said on
the quiet line while it runs (`_noting`: *Noting @image.7 and @image.8 for later…*;
`DESCRIBING_TEXT`; `CHECKING_TEXT`), and `_cache_reading` hands the pages that line
(`ops.ready_line`) while `ops.getting_ready(key)` holds.

A registry of what follows each thread's last reply (`_Ready`, keyed by character and thread)
holds its line, whether anything was written (`changed`), how many messages waited for it
and an event set when it is done. `drain()` waits for the registry to empty as it waits for
operations, and `reset()` sets every one done.

### 90.2 A line to wait in

A message sent while what follows the last reply runs is not refused. `_execute` waits at
`WAITING` (`_wait_ready`), its status *In line: {what is being done} Your message goes
next.* (`QUEUED_TEXT`), polled every 0.2 s (`READY_POLL_SECONDS`), Stop taking it out of the
line; past `READY_LIMIT_SECONDS` -- the note's and the description's limits and a minute --
it goes ahead without them. When notes were written meanwhile its request is built again
(`_rebuild`), so the notes in play reach it as they would have before.

### 90.3 The next message's start, read ahead

`mc_llm_next_turn.read(client, ahead, conversation, cancel, on_progress)` reads the request
docs/28 §89.1 builds: rendered by llama-server's `/apply-template` with the thread's
thinking fields, cut before `NEXT_MARK`, both the whole rendering and the cut tokenized as a
chat request's prompt is (`/tokenize`, `add_special` and `parse_special`), and the tokens
they share (`_common`) sent to a streamed `/completion` with `n_predict` 1, `cache_prompt`,
temperature 0 and `return_progress`, to the conversation's own slot (`server.clean_slot`);
the slot is noted KEPT, or STIRRED if the read failed. b13007 keeps a checkpoint 4 and
`4 + n_ubatch` tokens before the end of every completion's prompt, so a hybrid model's next
message resumes there and reads its own words alone. Nothing it reads is saved to disk.

The cache update runs it after its own reading, on the same turn of the card
(`_Update.ahead`, `_read_ahead`), its line *Reading ahead the notes your next message
carries…* (`next_turn.LINE`) with how far. A message sent while it reads waits for it, as it
waits for any reading update (§40.5), and says *Finishing the read-ahead of the notes this
message carries…* (`AHEAD_WAITING`). When it ends with tokens kept, the update's last
publication carries `ready`, and the pages' idle status says *Ready: your next message starts
at once.* (`READY_LINE`, `NS.READY_AHEAD`) until a message takes it (`next_turn.taken`).

### 90.4 What the log says

Counts, tokens and seconds alone; no prompt, words, character, thread or file:

- The reply's line (`sessions._say_cached`) adds how long the uncached part took and how
  fast, and, for a reply after a read-ahead, `next_turn.verdict`: *the read-ahead's N were
  ready, read S s before*, or *were not all used: the prompt parted from them at token M*
  (within `SLACK_TOKENS`, 8, counts as found). The notes, video and check questions say the
  same as *the notes question's prompt …* (`ChatRequest.purpose`, a log-only field).
- The read-ahead: *read ahead the next message's start -- N tokens, M of them new, read in
  X s (R a second); Y s in all; the next message reads its own words alone*, or *not read
  ahead: …* with an error's kind or an HTTP status (`_why`).
- *after the reply was shown, notes written in X s (N message(s) waited in line for it)*;
  *a message waited X s in line for the last reply's notes[; its prompt was built again with
  them]*; *Conversation+ — a thread was opened: the model was loaded in X s, it is read ahead
  now*.

### 90.5 Full speed in the Setup

`mc_llm_runtime.full_speed(configuration, gguf=None, *, already_ours, vision,
extra_reserve, draft)` prices each length `mc_llm_model_settings.choices_for` offers the
model, longest first, as a required context with every block and expert on the card
(`gpu_layers` all, `cpu_expert_layers` none), the draft where the start would build it and
the writers' room from `SIDE_CACHE_FROM`, against `_spendable` less the safety margin and the
projector, as `negotiate` would. `FullSpeed` carries the longest that fits (`context`), the
required one (`required`, 0 for Automatic), the length the weights room is for (`target`),
the file's weights and, for every length, the room left for weights (`rooms`, `reach`). None
off a CUDA card.

`mc_llm_setup_panel.price` keeps it on the price of a card (`Price.speed`), the running
plan works it out with the running server's bytes counted as free (`_running_speed`), and
`_speed_notes` says it under the plan: the longest full-speed length, whether the required
one runs so, what the weights would have to come under at it, and the smaller files of the
model that run longer (`_smaller_files`: the largest that gains, and the largest that runs
the required length when that is another). **Use N tokens: full speed** (`speed`,
`on_speed`, unqueued) sets the model's required context with `set_context`, only when the
required one is longer (`Plan.speed_offered`).

A start that moved experts, blocks or the draft (`speed_given_up`) prices full speed before
it stops anything (`_full_speed_for_log`, with the room its negotiation saw) and says both
after it has started (`_say_speed`): *not at full speed at 1,048,576 tokens -- the experts
of 12 of 41 blocks in system RAM, MTP off; full speed on this card runs up to 131,072
tokens; at 1,048,576 the weights would have to come under 6.1 GB (this file's are 25.9
GB)*. No model or file is named.

### 90.6 Tests

`tests/test_plus_always_ready.py` (§90.1--90.4), `tests/test_llm_full_speed.py` (§90.5: the
longest length on the real Qwen4 header at three cards, the draft, the weights room,
Automatic, off a card, what a start gave up and its log line, a real start's line and
silence at full speed, the Setup's notes, the files named, Use).
`tests/test_picture_notes_limits.py`, `test_plus_objects_conversation.py` and
`test_plus_pictures_choice.py` wait for what follows a reply (`drain`) before reading notes.

## 91. The thread you are on goes first (21 December 2026)

The user, after the first start since §90: "I just opened after update, and went to my
conversation+ and tried to open a new thread with a new message. Its been over two minutes and
i just see a status message about cache updating. What's going wrong? Also, if I send a new
message, i really need all the cache loading for none relevant content to be halted. I mean,
primarily on the initialization state. It looks like its loading cache for a thread im not
even on."

The logs. The RAM disk is emptied at every start (§86), so every thread was read from
nothing. Opening the room on one thread loaded the model (22.9 s) and read that thread:
90,787 tokens in 110.9 s. A second thread, opened 75 s in, waited its turn and was read
next: 185,707 tokens in 233.7 s. The first thread, opened again, waited behind that, and so
did the new, empty thread, which had nothing to read once its turn came. The message sent
into the new thread found the card held by "the cache update" (§40.5: a message in
another conversation waits for an update that reads). It waited 3.5 minutes. It then
lost the card again to the first thread's queued update, and waited 2.7 s more for that
thread's save. Its own 11,109 tokens, the system prompt nearly all of them, read in 12.6 s.
The guide pause of §90's PR said *LLM run cancelled* in the log, though nothing was
cancelled.

### 91.1 A message stops the others

`ops.begin` registers the operation, then calls `_others_give_way(key, SENT_WORDS)`, which
calls `mc_llm_cache_update.give_way(name, SENT)`. Every update of another conversation is
stopped: its cancel is set and `stopped` records why. One waiting for its turn returns from
`_Gpu.acquire`. One reading has its request ended where it is, because its stop is now
the stream's own (`update.cancel.event` handed to `stream_conversation` and `stream_chat`).
llama-server notices the closed connection at its next progress report and releases the slot.
What it read stays in that slot, and the conversation's next reading resumes from it if
nothing else has used the slot. A read-ahead under way (`mc_llm_next_turn.read`) stops the
same way. Only an update with `holds` set, a re-roll's giving back, is left to finish: it
takes seconds, and a reply of its own conversation may be waiting for it. If the giving back
fails and the update reads instead, `holds` is cleared, and a message may stop it like any
other reading.

The same conversation's update is left alone: §40.5 stands. A reply drops its own update
while that update still waits, and waits for it while it reads, because it reads the same
tokens.

### 91.2 Nothing gets in front of a reply

Before it asks for the card, an update calls `_after_replies` and waits, polling, while
`ops.replying(besides=name)` holds: a reply of another conversation is asked for and not
yet in a terminal phase. So an update scheduled after the message (a thread opened, the
macros saved, a regrow) can never take the card first. It says once *a cache update waits
for a reply in another conversation before it takes the card* (`BEHIND`). An update of the
reply's own conversation is never held, and neither is one with `holds` set: a reply waits
for both, so holding either would deadlock. A stopped update counts as gone
(`pending` is false), and a new update of its conversation takes its place
(`schedule`: the stopped one marked `replaced`, so its end does not tell the pages the new
one is done).

### 91.3 The thread on screen

`get_ready(key)` notes the thread as the one on screen (`_on_screen`) and calls
`_others_give_way(key, OPENED_WORDS)` before anything else, so every other conversation's
update stops (`OPENED`). The room asks only while it is on screen, once a thread
(`Plus.getReady`), so that is the thread you are on. If the model has to load first and
another thread is opened meanwhile, `_open_ready` finds it is no longer on screen
(`_still_on_screen`) and reads nothing. A thread whose update was stopped has its open time
forgotten (`_opened_at`), so opening it again reads it at once, inside §90's 20 s.

A new thread has nothing to read again, but its first message begins with the system prompt:
the character, the macros and the note on how to call them, about 11,000 tokens in the log.
`_ahead_request` now builds the first message's start for an empty Conversation+ thread
(`first`, the mark the whole message). The update with no conversation to read hands it
to `_ahead_alone`, which reads it ahead as §90.3 reads a next message's start. Its line is
*Reading ahead how this conversation begins…* (`next_turn.FIRST_LINE`), and a message
waiting for it says *Finishing the read-ahead of how this conversation begins…*
(`FIRST_WAITING`).

### 91.4 A pause is not a cancel

`sessions.Cancellation.pause(why)` stops a part of a reply that goes on after it, and the
run's log says *LLM run paused — a conversation reply after X s: why* rather than
*cancelled* (`_traced(label, events, cancel)`). Two pauses use it: the stop at a chosen
macro's call (`PAUSED_FOR_GUIDE`) and the one at a lookup (`PAUSED_FOR_NOTES`). The user's
Stop clears the reason as it cancels (`_Linked._follow`).

### 91.5 What the log says

Counts and seconds alone:

- *a message was sent: the cache updates of other conversations gave way -- 1 other
  conversation's reading stopped, 2 waiting dropped*.
- *Conversation+ — a thread was opened: the cache updates of other conversations gave way --
  …*.
- *the cache update stopped reading a conversation, because a message was sent in another
  conversation, after 84,211 of 185,707 tokens in 104.2s*, or *because another conversation
  was opened*.
- *a cache update waits for a reply in another conversation before it takes the card*.
- *Conversation+ — a thread was opened: the model was loaded in X s; another was opened
  since, so this one is not read*.
- *the next message's start was read ahead in part: it was stopped X s in*.

### 91.6 Tests

`tests/test_llm_cache_update_gives_way.py` covers:

- what gives way and what does not, a stopped update no longer pending, and a new update taking a stopped one's place;
- the reading's stop, and a stopped reading's line;
- updates waiting behind another conversation's reply, never for their own or for a giving back, and `ops.replying`;
- a send stopping the others, with its log line in counts;
- an opened thread stopping the others, one overtaken while the model loaded, and a stopped thread read again when it is opened again;
- the new thread's system prompt read ahead;
- the pause's log line.

## 92. A reply paused for another conversation's message, and going on from its words (21 December 2026)

The user: "If i switch conversations, I expect only the conversation in view to take up
memory. In those scenarios, I'm okay with a write to disk, the main thing is that when I
return, any work that was in progress and abandoned should continue. Let's say ten images
are being created and we were on number three when I abandoned by starting a new prop in a
new thread, switching back to that thread should continue what was queued for generation,
or text that being written." Conversation+ alone; the pictures' side is docs/28 §91.3.

### 92.1 Held

A message sent in a Conversation+ thread (`ops.begin`, but for a Count's own next reply)
first lets its own thread go on (`resume`), then holds every other Conversation+ operation
not yet ended (`hold_others`): `held` set, the thread's id in `_held`, and the reply's stream
stopped where it is (`operation.link.token.pause(PAUSED_FOR_OTHER)`: a pause, not a cancel,
§91.4). `_with_lookups` keeps what the part had written (`done_raw`, `done_wire`), then waits
(`_wait_while_held`): the reply's status *Paused: a message in another conversation goes
first. It goes on when you open this one.* (`HELD_TEXT`), the card given back with the
stream's close, the call it was opening dropped (docs/28 §91.1). `replying()` leaves a held
reply out, so the message's cache updates are not held behind it (§91.2). A Count's next
reply of a held thread waits too (`_held_counts`).

### 92.2 Going on

Opening the thread again (`resume`, from the room's `/ready` or the panel's and studio's
`/resume`) wakes it: *Going on from where it stopped…* (`GOES_ON_TEXT`), and the next part is
asked from a prefill of the words it had (`_continued`, as a lookup's is, thinking off), so the
saved reply is the words before the pause and after, once, read from the stream (`went_on`).
A Stop while it waits ends it as a Stop does. The paused reply's slot is not saved by
llama-server when its stream stops early; the conversation's cache saved after its last
reply, and the prefix the server still holds, are what the reading starts from.

### 92.3 The RAM disk's room

A conversation's cache is saved to the RAM disk after its reply (§82, §86), never elsewhere.
When the RAM disk has no room for a save once the budget's removals are made, the caches used
longest ago are removed until it has (`mc_llm_slot_cache.oldest_for_room`, `Server._short_by`):
*N of the oldest saved conversation caches make room on the RAM disk for this one*. When even
all of them would not do, nothing is removed and the save is not made, as before.

### 92.4 Tests

`tests/test_plus_on_screen_first.py` and
`tests/test_llm_saved_cache_drive.py::test_a_full_ram_disk_gives_up_its_oldest_copies_first`.

## 93. A thread shows while the model starts (21 December 2026)

The user, after a restart, opening a Conversation+ thread while the model loaded: "it should
show me the conversation as soon as possible. right now, its waiting for load. the load should
only possibly block or delay a response, not the viewing on a thread!" Then: "make it show asap
while load is in background. Load get interrupted if I send a prompt from a different thread
than what's loading".

### 93.1 What held the view

Every view draws a thread from its snapshot (`mc_llm_conversation_service.snapshot`), which
carries the context meter (`ops.context_reading`) and how the thread's injected words are read
(`_injection_of`), each counted in the running model's tokens. To learn whether a model ran,
both asked `Runtime.warm_client`, which takes the runtime's lock -- and a start holds that lock
from its first step to the server's answer (`client` → `_launch`): 23.2 s in the user's log.
The snapshot waited for all of it, in LLM Studio, the room, the panel and the WanGP studio, and
so did LLM Studio's own Conversation drawing a thread (`mc_llm_chat_panel._context_reading`).

### 93.2 A page never waits for a start

A page's counts ask `Runtime.client_now` (`mc_llm_tokens.for_view`), which waits for the lock
`CLIENT_NOW_SECONDS` (0.25 s) at most -- anything quick the lock is held for -- and answers
None if it is still held, and then, for `CLIENT_NOW_MEMORY` (2 s), does not wait at all: one
snapshot asks twice. The page's counts are estimated meanwhile, as with no server up
(`exact` false), and the store draws the thread again when a cache update ends while they are
(`forge_assistant_store.js`'s `cache_update`), counted in the model's own tokens. The views
that do so: the context meter, Conversation+'s token bar (`ops.prompt_parts`) and the
injection's view, in the snapshot, after a change of it and in LLM Studio's own menus.
What a request is built with still asks `warm_client` (`for_server`) and waits: a reply's
window, Trim to the latest, compacting, a call's token counts.

### 93.3 The preload's stop

`mc_llm_sessions.preload` takes `waiting`, a Cancellation of its caller's: set while the
card's turn is still waited for, it starts nothing (`_Gpu.acquire` reads it on each pass, and
it is read again once the turn is taken); set once the start is under way, the start is let
finish, its own stop never the caller's. Its log line says what it was loaded for (`why`:
*the language model was loaded for a Conversation+ thread opened (23.2 s)*, or *while pose and
depth were read* as before). Conversation+'s use of it: docs/28 §94.

### 93.4 Tests

`tests/test_plus_open_while_loading.py`.

## 94. Muse Glimmer 1.5, and the draft model beside it (23 December 2026)

The user: "Im interested in expanding support in conversation+ to meta glimmer 1.5", "Also
supporting the draft model", and after the sizes were compared, "build with both sizes, plus
the draft model." Everything Conversation+ does goes through the LLM Studio server, so all of
this is the server's.

### 94.1 What was added

Two catalogue entries, one model group: **IQ3_S** (Abiray's file, 14.8 GB) and **Q4_K_M**
(mrfakename's, 16.9 GB). Both name the same vision projector and the same DFlash draft model
from mrfakename's repository, so a file of an entry may name a repository and commit of its own
(`Artifact.repo_id`, `revision`; a branch is refused). The sidecar of a paused download gains
the two keys only where they are set, so nothing already paused starts again.

The draft is a fourth kind of file: `draft.gguf`, role `draft` in `installed.json`, in
`Installed.files` so moves and deletes carry it. `complete` is still the weights alone.
`matches` is false without it, so Download puts back that one file.

### 94.2 llama.cpp b13608

Every family moves from b13007 (this replaces §54.1's pin, not its rules). b13007 loads the
model and never ends its thinking: it has no parser for `<|eom|>`. b13586 has. Read between the
two builds: every option passed here still exists, `LLAMA_STATE_SEQ_VERSION` is 4 and
`LLAMA_SESSION_VERSION` 11 in both, and the log lines read here have not changed.

The server drops an effort of `none` or `off` before the template sees it, and the template then
writes its default, *Reasoning strength: 512*, into a request that wants no thinking. So
`off_effort` answers `low` (strength 8) for `muse-glimmer`; the budget of 0 ends the thought.

### 94.3 One setting, two mechanisms

`auto` and `mtp` both ask for the backbone's own draft. `accelerator_choice` answers `mtp` for
heads in the model's file and `dflash` where the entry has a draft model: a CUDA device, the file
on disk, and no start it broke this session. `accelerator_plan` adds
`--spec-type draft-dflash --model-draft FILE --n-gpu-layers-draft all --spec-draft-n-max 15`
for a build that takes them. A preview asks the same questions (`_draft_model_of`), or a running
server would be found short of a draft it could never have. §30 took DFlash2 out because it
needed a llama.cpp of its own; it is in the official releases now, so none of that came back.

### 94.4 The price and what gives way

The draft costs its file, an f16 cache of its five blocks at the conversation's length (20 KB a
token), its mask and 256 MB (`_draft_model_bytes`). It is in the placement (`draft_model`) and
in the calibration's key (`/dflash`).

A placement that does not fit gives up its extra warm caches, then the draft model, then goes
down the ladder as before: on a dense model one block in system RAM costs more speed than the
draft gives. Automatic, whose context is what is left over, is shortened for it instead, to
`DRAFT_CONTEXT_FLOOR` (8,192) at the least. Room that comes back is worth one restart
(`_worth_restarting`). A move to system RAM leaves it off. A start that fails with it for any
reason but memory is made again without it, and a second failure clears it of blame.

llama.cpp keeps the token embedding in system RAM. It is taken off the price for `muse-glimmer`
alone (2.5 GB of the IQ3_S file): the other models' stored measurements were made against a
price that held it. `Q2_0`, in the IQ3_S file, joined the tensor types this can size.

### 94.5 Also mended

The accepted share of a draft was never read from b10621 on: the line is `draft acceptance =
0.71000 ( 213 accepted / 300 generated)` and the pattern wanted the two numbers side by side.
MTP's share shows now too.

### 94.6 What was run, and what was not

`tests/test_llm_draft_model.py`. The published headers of all four files were read and priced.
The Linux processor build of b13608 was started by the extension's own start with a small
random-weight model and draft of the same two architectures: the flags were taken, tokens were
drafted (none accepted, as random weights would have it), a reply came back, and the start with
the draft given up named no draft file. **Not run:** the real weights, any Windows or CUDA
build, a picture, the draft's real speed, and IQ3_S on the Intel GPU.

## 95. One card, two models, one queue; and what a press costs the page (24 December 2026)

The user: "I was running LLM on my 3090 and i noticed that if i try to run an image, it is not
smartly leaving memory! ... it is never acceptable to spill over into system ram for image
generation! and i want full speed or fastest LLM. I need model switch to work in that
scenario. Also the UI is super slow!"; then "The goal is for our extension to manage the queue,
and load / unload vram to allow for my request in best order till queue is empty".

### 95.1 Why a picture spilled

§63's reading, from the other side. The driver on that machine never takes llama-server off the
card's free figure. The language model's side has allowed for it since 2026-12-08
(`Runtime.counted_bytes`); `mc_memory.free_vram_bytes`, which is Forge's `get_free_memory`, did
not. `make_vram_room` read 22.7 GB, said nothing had to leave, and Forge loaded 14 GB beside an
18.5 GB server. Three more: Img2Img asked for no room at all; after the first picture
`_spendable` capped the model at what the image plan left, LLM priority or not, so it ran slow;
and nothing decided an order.

### 95.2 The reading

`_record` files what the reading did not see (`mc_broker.note_unseen`: observed less seen, by
card), `_stop_locked` forgets it. `free_vram_bytes` takes it off, and answers 1 rather than 0,
which every caller reads as "could not be asked". `mc_card_queue.install` takes it off Forge's
own `get_free_memory` for the image card. Forge's `--pynvml` counts other processes itself, and
twice on a card whose reading saw them: there torch is asked instead. The language model's side
goes on reading `device_free_vram_bytes`, uncorrected, with `counted_bytes`.

### 95.3 Room, in both directions

`image_starts(p)` runs in `before_process` on both tabs, after the Voice Box's gate and once a
job (again if the model has had the card since): it waits for a reply on the image card without
a limit, then asks `make_vram_room` for the whole job at the checkpoint the job runs with, a
macro's own included. A generation whose own prompt is written first
(`writer_first`) leaves that to the net: `free_memory` is wrapped, and what Forge still lacks
after its own freeing comes from the model (`_forge_needs`), then the reading is waited for
(`settle`). The extension's own moves use the unwrapped function (`_host_free_memory`), and a
request over `UNLOADS` is Forge unloading, not loading.

`_negotiate_a_turn` prices the model twice, beside the image model and with the card to itself,
and takes the first where it is as good: every block, expert and draft the other has, and no
context under 32,768 where the other's is longer. For the second, `image_gives_way` moves the
whole image model, since Forge samples a model moved in part from system RAM. A prompt the
running generation waits for is priced beside it as before, and never restarts a server placed
for a turn.

### 95.4 The order

`mc_card_queue` keeps whose card it is. `image_waits` holds Conversation+'s next picture while
it is the model's turn and a request waits, runs or is about to come (`ops.at_work`,
`prompts_to_write`); `llm_waits_for` holds a request while it is the pictures' turn and one could
be made now (`pictures_ready`, and Forge's own queue). The side that has the card never waits, so
the two cannot wait for each other. Announced work counts for `SOFT_SECONDS` (20). The picture
lane's own prompts never wait for the lane. On a shared card every call's prompt is written ahead
(`_write_first_locked`). Reading ahead gives way to every picture. A Generate pressed on a tab
is Forge's own job: it waits for the reply being written and no more.

After the last picture `_read_ahead` starts the model again and reads the thread
(`ops.bring_back`), if it had left.

### 95.5 Share

Setup's **The LLM and pictures on one card** (`model_chain_llm_image_card`). *Share*, the old
placement, was the other choice for a day; §96 replaced it.

### 95.6 What a press costs the page

Measured on real Gradio 4.40 with 3,900 components, which is about what Forge has: each update
goes over every component, about 90 ms, and an event is an update as it goes out and as it lands.
A change of workspace was four events and the Conversation pop-up eleven.

- `ui.together` joins views drawn from one press into one event. A view that fails leaves its own
  parts and is in the log. The pop-up is two events, what follows a thread or a character one.
- A workspace is shown by the page itself (`_show_workspace_js`), and one event brings what the
  server knows: 410 ms to 195 ms there, and nothing the server waits for delays it.
- `mc_llm_runtime.glancing`: a model's start holds its runtime's lock to the end, and every
  reading the Setup makes waited for it. A page being drawn waits 0.25 s, once, and says *The
  model is being loaded or moved.*
- The device list is the last one known, asked for again behind it (`_ask_again`): it was
  nvidia-smi, the OS and a llama.cpp build after every minute elsewhere.
- A Setup that takes over a second to draw says in the log where the time went.

### 95.7 What was run

`tests/test_card_queue.py` and `tests/test_llm_page_cost.py`; the tests before run under Share,
which `tests/conftest.py` sets unless a test is marked `card_turns`. **Not run:** a GPU, Windows,
a real Forge or llama-server, or the user's machine.

## 96. Switch, or side by side (24 December 2026)

The user ran §95 on the 3090 and on the Intel Arc, ten pictures a reply, and sent both logs.

| | Arc | 3090, taking turns |
|---|---|---|
| writing | 6.5 to 7.2 tokens/s | 79 |
| reply | 225 s, 282 s | 40 s |
| ten pictures from Send | 225 s, 280 s at 832x1024 | 225 s at 832x1280 |

The turns held: nothing spilled. Then: "Slower without interrupt is better than fast with
many!", "fix the 15 second reload, and build side by side as an option in the conversation+
settings", "lets keep switch and add side by side option. share was no good". So the choice is
**Switch** (§95, the default) or **Side by side**. A stored *Take turns* or *Share* is neither
label and reads as Switch (`mc_broker.resolve`).

### 96.1 The reload

A turn's placement was reckoned with the image model gone: free, plus its resident weights. It
gives back more, the blocks PyTorch keeps around them: 17.1 GB for 15.5 on that card. So the
server came up with the experts of 5 (or 7) of 41 blocks in system RAM, and the next message's
preview, with the image model really gone, found room for 4 more and stopped it: 15 s and the
conversation read again. Now `_image_held` counts those blocks (`mc_memory.image_held_bytes`);
once the image model has left, `client` negotiates again on the card as it is and takes that if
it asks for at least as much (`_covers`); and one block's experts are no reason to restart
(`MINIMUM_EXPERT_GAIN`, 2): that is what the reading drifts by.

### 96.2 Side by side: the room

`_spendable`, where `beside_image`, is `_beside_room`: free, what our server holds and what the
image model holds, less `mc_card_queue.picture_room()`. None of those terms changes the sum as
models come and go, so the placement is one placement. `picture_room` is the most any of the
last `PICTURES_KEPT` (10) pictures needed, kept in `model_chain_side_by_side.json` because a
thread opened after Forge starts loads the model before any picture; with none, the chosen
checkpoint is priced. A picture's price holds the global margin, so the negotiation's own is
given back but for `SPARE` (1 GB): llama-server's CUDA context is in no price until measured.
The active plan, its learned cap, a caller's image reserve and LLM priority play no part; a
typed ceiling does. A server that holds more than its room -- chosen while it had the card to
itself -- comes down at the next message (`_outgrown`).

### 96.3 Side by side: what waits

Nothing, but for three things:

- **A picture that does not fit.** `_beside_starts` prices the job (`_picture_needs`: its first
  pass, and its plan's peak where the plan has a later stage), remembers it, and where it is
  more than `SLACK` short waits for the reply and takes the model's room. A later shortfall
  comes through `_reclaim_for_image` → `picture_is_short`: Forge's unused blocks first, then
  the same, and what was lacking is remembered.
- **A model being loaded.** `loads` marks it, from the request's turn (`_Gpu`) to the server
  being up or found up (`llm_is_up`, `nothing_to_load`). A picture waits for it at the start of
  its job, with nothing loaded (`_wait_for_a_load`), and does not count as made meanwhile
  (`picture_inside`), so the load does not wait for that picture in turn. The load waits for a
  picture already past that point. `Runtime.settled` says whether there is anything to load.
- **Forge asking for a model that is there.** Forge's loader asks for the whole of a model whose
  copy was never itself loaded: 15.9 GB with 13.2 of it resident. On Switch the language model is
  gone by then. Here it would have been sent away for it (`_there_already`).

`apart_from_images` is true, so each call of a reply starts as it is written, as on two cards.
`make_vram_room` gives back unused blocks before it moves anything.

### 96.4 The reading again

§95.2 took off what llama.cpp's report named and the reading did not see: weights and cache. The
compute buffers, the projector and the CUDA context are on the card too, 1.9 GB on the user's.
On Switch the model has left when it matters; beside it, Forge would have loaded into room that
is not there. `_record` counts them (`CUDA_CONTEXT_BYTES`).

### 96.5 Where it is set

`GET`/`POST …/plus/card` for Conversation+'s ⚙ Settings (`cardSettings`), and Setup's radio,
which reads the stored value again whenever the Setup is drawn.

### 96.6 What was run

`tests/test_side_by_side.py`, `tests/test_side_by_side_page.py` (Chromium) and
`tests/test_card_queue.py`. **Not run:** a GPU, Windows, a real Forge or llama-server, or the
user's machine; how fast a Qwen4 with its experts in system RAM writes beside a picture is the
user's to measure.

## 97. Thinking held to the room its answer leaves (2026-12-24)

"thinking mode failed to render images." Three replies on Qwen4 at a 16,384-token context, the
thinking length at its 262,144:

| Prompt | Left | Thought, about | Its calls |
|---|---|---|---|
| 11,025 | 5,359 | 1,000 | six ran, the seventh cut off |
| 9,006 | 7,378 | 6,800 | the only one cut off |
| 9,315 | 7,069 | 5,600 | one ran, the second cut off |

The thinking and the answer are one `max_tokens` and one context to llama-server, and the budget
sent was the thread's own length whatever was left.

- **The share** (`mc_llm_thinking.share`). Of what the context has after the prompt, the answer
  keeps what the window set aside for the reply (`mc_llm_window.reserve`), or half where that is
  more, up to Reply length. The thinking gets the rest, up to its own length, and none under
  `LEAST_THINKING` tokens. Half, because a message can ask for more pictures than the last ones.
- **Where** (`mc_llm_sessions._making_room`). As the request is sent: the server is up by then, so
  its prompt is counted exactly, deep vision's looks included (`PROMPT_SLACK` for pictures, which
  are priced). A request says its `answer` and `answer_room`; one that says neither is left alone.
  `max_tokens` is written again with it, so a reply its own length ended is not said to have
  filled the context. The window is not moved for the thinking's sake.
- **Notes** (`mc_llm_thinking.silent`): a picture's, deep vision's looks', a video's, and what a
  macro made. The effort stays and the budget is 0. Turned off instead, the effort's line at the
  prompt's front would be another, and the conversation read again from its first token. b13608
  reads the budget from the request and ends the thinking at its first token
  (`common/reasoning-budget.cpp`), as it does for every request with thinking off.
- **A compaction** shares its room the same way.

- **The questions beside a reply** (the same day, in a round of their own): deep vision's before
  it (`_deep_vision`'s `ask`) and the check after one that called nothing (`_check_request`) are
  `silent` too. They had been asked with thinking off, so a thread that thinks was read whole for
  the first of them and whole again for the reply or the next message.

Left as it was: a reply gone on with from its own words -- after a lookup or a chosen macro's guide
(`_continued`), and a call's prompt re-rolled in its place (`plus_request`'s `prefill`) -- asks
with thinking off, and so with another first line. Those end on the assistant's own turn, and what
b13608 does with a prefill while thinking is on has not been checked.

`tests/test_llm_thinking_room.py`. **Not run:** a real llama-server, or Qwen4 itself.

## 98. Side by side, measured (2026-12-24)

"The side by side mode was very slow." The same message twice on the 3090, Qwen4 at 16,384 tokens:

| From Send | Switch | Side by side |
|---|---|---|
| deep vision's question read | 6,144 new tokens at 2,529/s | 8,338 at 78/s, 107 s |
| the reply's prompt | 576 at 706/s | 744 at 27/s, 27 s |
| writing | 111/s | 31/s |
| reply | 78 s | 394 s |
| first picture | 121 s | 439 s |
| pictures | 7 in 231 s | 6 in 609 s |

- **No early picture.** `_EarlyCalls._allowed` refused after any deep look. Only `.layout` can make
  the saved reply run something but its words (`_looks_for_a_layout`).
- **A load that was none.** `_Gpu` marks every request that has the turn as about to load, until the
  runtime says otherwise; a cache update asks `warm_client`, which says nothing. Reading ahead is not
  marked any more unless its server is not up (`_blocked_by_a_picture` marks that). 55 s.
- **Counted twice.** At the start the card's reading saw nothing of llama-server's 4.7 GB
  (`note_unseen`). With 12.7 GB of the picture model there it saw 2.8 of them: free and held came to
  15.2 GB where there were 18.0, and the model was moved to system RAM for a picture that fitted. An
  entry keeps what other processes held on the card then (`mc_memory.vram_others_bytes`: the total,
  less free, less PyTorch's own); what they hold more is taken off the unseen (`_seen_since`), from a
  third of it on, so that a browser is not taken for it. `Runtime._counted` adds the same back.
- **Reading.** `ggml-cuda` works out a step of 32 tokens or more on the card wherever its weights
  are, and copies the experts there for it: 5.6 s for 512 tokens and 3 to 4.5 s for 48 to 180, about
  3 GB a second. `_negotiate_beside` places the model once as before and, where half its experts or
  more are in system RAM, again with the room a longer step takes held back (`READ_STEPS`: 133 MiB
  each 512 tokens and context, from that card's compute buffers with every expert on it). It may cost
  experts, never a layer, the context or the draft. `Placement.read_step` reaches `--ubatch-size`,
  and with it goes `GGML_OP_OFFLOAD_MIN_BATCH=256`. Its calibration is filed apart: the step's room
  is held back, not priced.

What is left is the writing, 229 of the 394 s. On this card Switch stays the faster for a long reply.

`tests/test_side_by_side_speed.py`. **Not run:** a GPU. The gain in reading is worked out from the
log's steps, not measured.

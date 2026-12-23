"""Just enough GGUF to answer "how much context fits in this much VRAM".

Section 12 asks for a context estimate that is *model-specific* rather than a
tokens-per-gigabyte constant, and the numbers that make it model-specific are
all in the file's own metadata header: how many blocks it has, how wide they
are, and how many key/value heads each one keeps. So this reads that header.

Scope, deliberately small: the metadata block only. GGUF puts every key/value
pair before the first tensor, so the answer is a few kilobytes into a file that
is tens of gigabytes, and nothing below ever reads past it. No tensor data is
touched, no weights are loaded, and a 27 GB model is described in a few
milliseconds without disturbing whatever is currently on the card.

Format reference: ggml-org/ggml docs/gguf.md. Versions 2 and 3 are read (both
use 64-bit counts and lengths); version 1 used 32-bit ones and is refused with
a sentence rather than silently misparsed -- nothing has shipped v1 since 2023.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"GGUF"

# gguf_metadata_value_type
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)

_SCALARS = {
    UINT8: ("<B", 1), INT8: ("<b", 1),
    UINT16: ("<H", 2), INT16: ("<h", 2),
    UINT32: ("<I", 4), INT32: ("<i", 4),
    FLOAT32: ("<f", 4), BOOL: ("<?", 1),
    UINT64: ("<Q", 8), INT64: ("<q", 8),
    FLOAT64: ("<d", 8),
}

MAX_METADATA_BYTES = 64 * 1024 * 1024
"""Ceiling on how much header this will read before giving up.

A tokenizer vocabulary is a metadata array and a large one runs to a few
megabytes, so the limit has to be generous. It exists because the alternative
to a limit is trusting a length prefix out of a file the user picked, and a
corrupt one would otherwise ask for an allocation the size of the disk.
"""

KEPT_ARRAY_LENGTH = 1024
"""Longest metadata array kept as its values rather than as its length.

A settings array -- a rope scaling table, a list of head counts -- is a handful
of numbers and is worth having. A tokenizer vocabulary is a quarter of a million
strings, is read by nothing here (see :class:`Gguf`, which asks only for
``general.*`` and ``{architecture}.*`` keys), and is the reason this file used
to take the better part of a second to parse.
"""


class GgufError(ValueError):
    """The file is not a GGUF this module can read."""


def _whole(value, default: int = 0) -> int:
    """One metadata value as an integer, and ``default`` for anything else.

    Total on purpose. Everything below is read out of a file somebody else
    wrote, and a header that says something unexpected is a reason to estimate
    coarsely and say so -- never a reason for a property access to raise into a
    panel that was only drawing itself.
    """
    if isinstance(value, bool):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


DEFAULT_EXPERT_SHARE = 0.85
"""What fraction of a mixture-of-experts model's weights are experts, when its
header does not say enough to work it out. Every published MoE is above this."""


@dataclass(frozen=True)
class Gguf:
    """A model's shape, as its own header describes it."""

    path: Path
    architecture: str
    metadata: dict
    file_bytes: int
    tensor_count: int
    expert_bytes: int = 0
    """The routed experts' tensors (``*_exps``), in bytes, read from the file's
    tensor table. Zero when the table could not be read or did not add up to
    the file -- see :func:`_tensor_sizes` -- and then :attr:`expert_share`
    falls back to its arithmetic from the header."""
    tensor_bytes: int = 0
    """Every tensor in this file, in bytes. Zero when not measured."""
    embedding_bytes: int = 0
    """The token embedding (``token_embd.weight``), in bytes, for a file with an
    output matrix of its own (``output.weight``). llama.cpp keeps the embedding
    in system RAM wherever the blocks go. Zero when not measured, and for a file
    whose output *is* its embedding: that one is on the card too."""

    # -- the numbers the estimator actually needs ------------------------- #

    @property
    def block_count(self) -> int:
        """Transformer blocks. Each one keeps its own K and V cache."""
        return _whole(self._arch("block_count", 0))

    @property
    def context_length(self) -> int:
        """The context the model was trained for -- its own ceiling (section 12)."""
        return _whole(self._arch("context_length", 0))

    @property
    def embedding_length(self) -> int:
        return _whole(self._arch("embedding_length", 0))

    # -- mixture of experts, which changes what "offload less" should mean -- #

    @property
    def expert_count(self) -> int:
        """Experts per block, or 0 for a dense model."""
        return _whole(self._arch("expert_count", 0))

    @property
    def expert_used_count(self) -> int:
        """Experts actually consulted per token. The number speed follows.

        A 26B model that uses two experts of 4B does roughly 4B of arithmetic
        per token, which is why it can be three times faster than a dense 12B
        on the same machine while being twice the file. Nothing else in this
        header explains that, and without it a chooser sorted by size is sorted
        by the wrong thing.
        """
        return _whole(self._arch("expert_used_count", 0))

    @property
    def expert_feed_forward_length(self) -> int:
        return _whole(self._arch("expert_feed_forward_length", 0))

    @property
    def feed_forward_length(self) -> int:
        return _whole(self._arch("feed_forward_length", 0))

    @property
    def mixture_of_experts(self) -> bool:
        """Whether this model has experts at all."""
        return self.expert_count > 1

    @property
    def expert_share(self) -> float:
        """Roughly what fraction of the weights are expert tensors.

        Estimated from the header rather than measured from the tensors,
        because the tensor list is past the metadata block this module has
        promised not to read past -- and because the number is only ever used
        to *choose between two placements*, where being right to a few per cent
        is as good as being exact.

        Three matrices per expert (gate, up, down), each ``embedding_length ×
        expert_feed_forward_length``, against everything else in a block:
        attention projections and the shared feed-forward, if any. A model whose
        header does not answer gets the conservative default -- experts dominate
        every published mixture-of-experts, so under-estimating their share is
        the direction that keeps a placement fitting.
        """
        if not self.mixture_of_experts:
            return 0.0
        if self.expert_bytes > 0 and self.file_bytes > 0:
            # Measured, which beats the arithmetic below whenever there is a
            # measurement: Qwen4's blocks carry linear-attention projections,
            # hyper-connections and a draft block the formula has no term for,
            # and it put 98% of the file in the experts where the tensors say
            # 85% -- leaving a card three gigabytes short of what it was told
            # the rest of the model needs.
            return min(max(self.expert_bytes / self.file_bytes, 0.0), 1.0)
        width = self.embedding_length
        expert_ff = self.expert_feed_forward_length or self.feed_forward_length
        if width <= 0 or expert_ff <= 0:
            return DEFAULT_EXPERT_SHARE

        experts = 3 * self.expert_count * width * expert_ff
        heads = max(self.head_counts[0] if self.head_counts else 0, 1)
        kv_heads = max(self.head_counts_kv[0] if self.head_counts_kv else heads, 1)
        head_width = width // heads if heads else width
        attention = 2 * width * width + 2 * width * (kv_heads * head_width)
        shared = 3 * width * self.feed_forward_length if self.expert_feed_forward_length else 0
        rest = attention + shared
        if experts + rest <= 0:
            return DEFAULT_EXPERT_SHARE
        return min(max(experts / (experts + rest), 0.0), 0.98)

    # -- per block, because the attention shape is not always one shape ---- #
    #
    # GGUF allows the four attention keys below to be *arrays with one entry
    # per block*, and llama.cpp writes them that way for every architecture
    # whose blocks differ from one another: hybrid attention/state-space models
    # where only some blocks attend at all, and interleaved local/global
    # designs where the sliding-window blocks are shaped differently from the
    # full-attention ones. Reading such a value as a scalar is not a rounding
    # error -- ``int([8, 8, 0, 8])`` raises, and it raised *inside a property*,
    # which put "int() argument must be ... not 'list'" in front of a user who
    # had done nothing but choose a model.
    #
    # So the per-block tuple is the real answer here and the scalars below are
    # derived from it, rather than the other way round.

    @property
    def head_counts(self) -> tuple[int, ...]:
        """Attention heads, one entry per block."""
        return self._spread(self._numbers("attention.head_count"))

    @property
    def head_counts_kv(self) -> tuple[int, ...]:
        """Key/value heads per block. Fewer than ``head_counts`` under GQA,
        which is most modern models and is exactly why a per-model figure
        matters: a grouped-query model's cache can be a quarter the size of
        what a multi-head estimate would predict for the same width. Zero for
        a block that keeps no cache at all, which is what makes a hybrid
        model's cache a fraction of what its block count suggests."""
        found = self._numbers("attention.head_count_kv")
        spread = self._spread(found) if found else self.head_counts
        # A hybrid that names its recurrent blocks outright (Qwen4 writes
        # ``attention.recurrent_layers``, true for every linear-attention block)
        # keeps no key/value cache in them, whatever the scalar head count says:
        # the scalar is the attention blocks' shape, spread over every block.
        recurrent = self.recurrent_layers
        if recurrent and len(recurrent) == len(spread):
            spread = tuple(0 if state else heads for heads, state in zip(spread, recurrent))
        # Nor in its built-in draft block, for Qwen4: llama.cpp b13007 builds the
        # conversation's memory for the blocks below ``n_layer()`` alone
        # (``il < hparams.n_layer()`` in ``llama_model::create_memory``) and gives
        # the draft block a cache only in a draft context of its own, which
        # exists only while speculative decoding with it is on -- never here.
        drafts = self.nextn_blocks
        if self.architecture == "qwen4exp" and 0 < drafts < len(spread):
            spread = (*spread[:-drafts], *(0 for _ in range(drafts)))
        return spread

    @property
    def recurrent_layers(self) -> tuple[bool, ...]:
        """Which blocks keep a recurrent state, from ``attention.recurrent_layers``.

        One bool per block, as llama.cpp reads it for Qwen4 (``qwen4exp``):
        true for a Gated DeltaNet block, false for an attention block. Empty
        when the file does not write the key, or writes it at another length --
        an array that does not cover every block places nothing.
        """
        raw = self._arch("attention.recurrent_layers", None)
        if not isinstance(raw, (list, tuple)) or len(raw) != self.block_count:
            return ()
        return tuple(bool(entry) for entry in raw)

    @property
    def indexer_key_length(self) -> int:
        """``attention.indexer.key_length``: the sparse-attention indexer's key width.

        Qwen4 (and DeepSeek's sparse attention) score every cached token with a
        small indexer before attending to the best of them, and the indexer
        keeps a cache of its own beside each attention block's: one key head of
        this width per token. Zero for every model without one.
        """
        return _whole(self._arch("attention.indexer.key_length", 0))

    @property
    def indexer_rows(self) -> int:
        """How many key rows of :attr:`indexer_key_length` the indexer caches a token.

        Qwen4's indexer keeps each token's raw key and its pooled key side by
        side (llama.cpp's ``llama_memory_hybrid_idx``: "qwen4exp: key | pooled"),
        so two. One for an indexer that keeps only the key, which is every other
        architecture llama.cpp gives one to today.
        """
        if not self.indexer_key_length:
            return 0
        return 2 if self.architecture == "qwen4exp" else 1

    @property
    def nextn_blocks(self) -> int:
        """``nextn_predict_layers``: the built-in draft (MTP) blocks at the end of the file.

        llama.cpp runs them only in a draft context of its own, for speculative
        decoding: the conversation's cache has no rows for them (see
        :attr:`head_counts_kv`). That draft context is built when a start passes
        the MTP flags (``mc_llm_accel.mtp_flags``), and costs the card a cache
        and a compute buffer of its own at the conversation's length -- see
        ``mc_llm_context.draft_bytes``.
        """
        return _whole(self._arch("nextn_predict_layers", 0))

    @property
    def compress_ratio(self) -> int:
        """The sparse attention's pool size: how many cells the indexer scores as one.

        ``attention.compress_ratios``, one entry per block, as llama.cpp b13007
        reads it for Qwen4 (``qwen4exp``): every attending block pools its
        indexer keys in blocks of this many cells, one size for the whole model
        (the loader refuses two), and zero for a block that does not. The one
        size, or zero for a model without the key -- every model before Qwen4.

        What it changes is the compute buffer a start reserves, not the cache:
        the selection of the cells a prompt is read against is a scratch the
        size of the whole cache for every token of a micro-batch, and its scores
        one for every pool (``mc_llm_context.selection_bytes``).
        """
        raw = self._arch("attention.compress_ratios", 0)
        if isinstance(raw, (list, tuple)):
            return max((_whole(entry) for entry in raw), default=0)
        return max(_whole(raw), 0)

    @property
    def hyper_connections(self) -> int:
        """``hyper_connection.count``: how many residual streams a block carries.

        Qwen4 carries four, so what one token hands its draft block is four
        embeddings wide (:attr:`embedding_length_out`). Zero for every model
        without hyper-connections.
        """
        return max(_whole(self._arch("hyper_connection.count", 0)), 0)

    @property
    def embedding_length_out(self) -> int:
        """The width of what a token's last block hands on: llama.cpp's ``n_embd_out``.

        The embedding length, times :attr:`hyper_connections` for a model that
        has them. The draft (MTP) block reads the target's last hidden state at
        this width, and llama.cpp keeps a device buffer of it for every token of
        a batch (``h_nextn``).
        """
        return max(int(self.embedding_length), 0) * max(self.hyper_connections, 1)

    @property
    def draft_attention(self) -> tuple[tuple[int, int, int], ...]:
        """``(kv heads, key width, value width)`` of each built-in draft block.

        The last :attr:`nextn_blocks` blocks, read without the rule that keeps
        them out of the conversation's cache (:attr:`head_counts_kv`): in the
        draft context of their own they attend like any other block. Empty for
        a model without draft blocks, or one whose per-block keys disagree on
        how many blocks there are.
        """
        drafts = self.nextn_blocks
        if drafts <= 0:
            return ()
        found = self._numbers("attention.head_count_kv")
        heads = self._spread(found) if found else self.head_counts
        keys, values = self.key_lengths, self.value_lengths
        if not (len(heads) == len(keys) == len(values)) or drafts > len(heads):
            return ()
        return tuple(zip(heads[-drafts:], keys[-drafts:], values[-drafts:]))

    @property
    def swa_blocks(self) -> tuple[bool, ...]:
        """Which blocks attend over a sliding window, one entry per block.

        From ``attention.sliding_window_pattern`` when the file writes it as a
        bool array with one entry per block, which is how llama.cpp records
        an interleaved local/global design: true is a sliding-window block,
        false a dense one (``llama_hparams::is_swa_impl``).

        Empty for everything else, and that is the conservative half. The same
        key is also written as a *scalar stride*, and a stride means different
        blocks depending on whether the architecture counts its dense block
        first -- llama.cpp's ``set_swa_pattern`` takes a ``dense_first`` flag
        for exactly that, and nothing in the header says which way round it is.
        Guessing would move the widths below onto the wrong blocks, so an
        answer that is not one entry per block is read as no answer at all and
        every width stays what it was.
        """
        raw = self._numbers("attention.sliding_window_pattern")
        blocks = self.block_count
        if blocks <= 1 or len(raw) != blocks:
            return ()
        return tuple(bool(entry) for entry in raw)

    @property
    def sliding_window(self) -> int:
        """How many tokens a sliding-window block attends over, or 0 for none.

        ``attention.sliding_window`` as llama.cpp reads it. A model with a
        window keeps only that many positions of most blocks' cache in a saved
        llama.cpp slot, which is what :mod:`mc_llm_slot_cache` has to know.
        """
        found = self._numbers("attention.sliding_window")
        return max(found) if found else 0

    @property
    def key_lengths(self) -> tuple[int, ...]:
        """Per-head key width per block, from the file when it says so.

        Only some architectures record it. When they do it is authoritative --
        a model with a different key and value width, or with a head dimension
        that is not ``embedding_length / head_count``, is described correctly
        only by these keys.
        """
        declared = self._numbers("attention.key_length")
        widths = self._spread(declared) if declared else self._head_dims
        return self._windowed(widths, "attention.key_length_swa")

    @property
    def value_lengths(self) -> tuple[int, ...]:
        declared = self._numbers("attention.value_length")
        widths = self._spread(declared) if declared else self._head_dims
        return self._windowed(widths, "attention.value_length_swa")

    def _windowed(self, widths: tuple[int, ...], suffix: str) -> tuple[int, ...]:
        """``widths``, with the sliding-window blocks given their own head width.

        A model can hold two attention shapes at once, and Gemma 4 holds the
        pair that costs the most to confuse: its dense blocks are 512 wide per
        head and its sliding-window blocks are 256, while the sliding-window
        blocks carry *four times* as many key/value heads. Reading one width
        for all of them is not a small error in either direction -- against a
        real load of that model, twenty-five blocks of thirty were charged at
        twice their true width and the cache came out at 3.3 GB where
        llama.cpp allocated 1.7 GB.

        What that over-estimate costs is not caution, it is capacity. It is
        subtracted from the same budget the warm prompt caches are bought out
        of, so on a 24 GB card it reduced six caches to one where three would
        have fitted, and every mode that shares a cache then re-reads the
        others' prompts.

        ``llama.cpp`` defaults these keys to the dense widths when a file does
        not carry them (``llama-model.cpp``: ``n_embd_head_k_swa =
        n_embd_head_k_full`` before the optional read), and so does this: a
        file with no sliding-window keys, or no per-block pattern to place
        them by, keeps exactly the widths it had before this existed.
        """
        narrow = self._numbers(suffix)
        pattern = self.swa_blocks
        if not narrow or narrow[0] <= 0 or len(pattern) != len(widths):
            return widths
        return tuple(narrow[0] if windowed else width
                     for width, windowed in zip(widths, pattern))

    # -- one number each, for a status line ------------------------------- #

    @property
    def head_count(self) -> int:
        return max(self.head_counts, default=0)

    @property
    def head_count_kv(self) -> int:
        return max(self.head_counts_kv, default=0)

    @property
    def key_length(self) -> int:
        return max(self.key_lengths, default=0)

    @property
    def value_length(self) -> int:
        return max(self.value_lengths, default=0)

    @property
    def attending_blocks(self) -> int:
        """Blocks that keep a cache at all. Equal to ``block_count`` for an
        ordinary transformer and smaller for a hybrid one."""
        return sum(1 for heads in self.head_counts_kv if heads > 0)

    # -- the other half of a hybrid model's memory ------------------------ #
    #
    # A block that keeps no key/value cache is not a block that keeps nothing.
    # Qwen 3.8 interleaves Gated DeltaNet blocks with periodic full attention:
    # the attending blocks grow a cache with the context, and the rest hold a
    # fixed recurrent state per sequence that does not grow at all. Counting
    # only the first half reports a hybrid 27B as cheaper than it is, and the
    # error goes the wrong way -- it is an out-of-memory error at load rather
    # than an avoidable eviction.
    #
    # The keys below are llama.cpp's own, written for every state-space and
    # linear-attention architecture it supports. Where a build writes none of
    # them the state is unknown rather than zero, and
    # ``mc_llm_context.recurrent_bytes`` charges a conservative allowance
    # instead -- see :attr:`recurrent_blocks`.

    @property
    def state_size(self) -> int:
        """Width of one recurrent state slot, ``ssm.state_size`` in the header."""
        return _whole(self._arch("ssm.state_size", 0))

    @property
    def convolution_kernel(self) -> int:
        """``ssm.conv_kernel``: how many steps the short convolution remembers."""
        return _whole(self._arch("ssm.conv_kernel", 0))

    @property
    def inner_size(self) -> int:
        """``ssm.inner_size``: the width the recurrent path runs at."""
        return _whole(self._arch("ssm.inner_size", 0))

    @property
    def group_count(self) -> int:
        """``ssm.group_count``, or one group when the header does not say."""
        return _whole(self._arch("ssm.group_count", 0)) or 1

    @property
    def recurrent_blocks(self) -> int:
        """Blocks holding a recurrent state rather than a key/value cache.

        Derived from the per-block attention array rather than from a count of
        its own, because that array is where llama.cpp already records the
        difference: a Gated DeltaNet block is written with zero key/value
        heads, which is the same fact :attr:`attending_blocks` reads from the
        other side.
        """
        return max(self.block_count - self.attending_blocks, 0)

    @property
    def recurrent(self) -> bool:
        """Whether any block keeps a recurrent state at all."""
        return self.recurrent_blocks > 0

    @property
    def recurrent_state_described(self) -> bool:
        """Whether the header carried enough to size that state exactly."""
        return bool(self.recurrent and self.state_size and self.inner_size
                    and self.convolution_kernel)

    @property
    def recurrent_state_elements(self) -> int:
        """Elements of state one recurrent block holds, per sequence.

        llama.cpp's own arithmetic, in its own terms: a convolution window of
        ``conv_kernel - 1`` steps over the inner width and the two group
        projections beside it, plus the recurrent state itself at
        ``state_size x inner_size``. Zero when the header does not describe it,
        which is a question for the caller rather than a licence to assume the
        state is free.
        """
        if not self.recurrent_state_described:
            return 0
        convolution = (self.convolution_kernel - 1) * (
            self.inner_size + 2 * self.group_count * self.state_size)
        return max(convolution, 0) + self.state_size * self.inner_size

    @property
    def uniform_attention(self) -> bool:
        """Whether every block is shaped the same, which decides only how the
        panel words itself -- the arithmetic is per block either way."""
        shapes = set(zip(self.head_counts_kv, self.key_lengths, self.value_lengths))
        return len(shapes) <= 1

    @property
    def name(self) -> str:
        return str(self.metadata.get("general.name") or self.path.stem)

    @property
    def usable(self) -> bool:
        """Whether the header carried enough to size a cache from."""
        return bool(self.block_count and any(self.head_counts_kv)
                    and (self.key_length or self.value_length))

    @property
    def _head_dims(self) -> tuple[int, ...]:
        width = self.embedding_length
        return tuple(width // heads if heads > 0 and width > 0 else 0
                     for heads in self.head_counts)

    def _numbers(self, suffix: str) -> tuple[int, ...]:
        """One architecture key as whole numbers, scalar or array alike."""
        value = self._arch(suffix, None)
        if value is None:
            return ()
        if isinstance(value, (list, tuple)):
            return tuple(_whole(entry) for entry in value)
        return (_whole(value),)

    def _spread(self, values: tuple[int, ...]) -> tuple[int, ...]:
        """``values`` as exactly one entry per block.

        A scalar applies to every block. A short array -- which a header should
        not contain, and a truncated one does -- is extended with its last
        entry rather than dropped, because a cache sized from four fifths of a
        model is a worse answer than one sized from an assumption stated here.
        """
        blocks = self.block_count
        if blocks <= 0:
            return tuple(values)
        if not values:
            return (0,) * blocks
        if len(values) == 1:
            return (values[0],) * blocks
        if len(values) >= blocks:
            return tuple(values[:blocks])
        return tuple(values) + (values[-1],) * (blocks - len(values))

    def _arch(self, suffix: str, default):
        return self.metadata.get(f"{self.architecture}.{suffix}", default)


def read(path: str | Path) -> Gguf:
    """Read ``path``'s metadata header. Raises :class:`GgufError` on anything else."""
    file_path = Path(path).expanduser()
    try:
        size = file_path.stat().st_size
    except OSError as exc:
        raise GgufError(f"{file_path} cannot be read ({exc})") from exc

    with file_path.open("rb") as handle:
        magic = handle.read(4)
        if magic != MAGIC:
            raise GgufError(f"{file_path.name} is not a GGUF file")
        version, = struct.unpack("<I", _exactly(handle, 4))
        if version < 2:
            raise GgufError(
                f"{file_path.name} is GGUF version {version}; this reads version 2 and later"
            )
        tensor_count, kv_count = struct.unpack("<QQ", _exactly(handle, 16))
        reader = _Reader(handle, size)
        metadata: dict = {}
        for _ in range(min(int(kv_count), 1_000_000)):
            key = reader.string()
            value_type, = struct.unpack("<I", reader.take(4))
            metadata[key] = reader.value(value_type)

        experts, tensors, embedding = _tensor_sizes(handle, int(tensor_count), size)

    architecture = str(metadata.get("general.architecture") or "")
    return Gguf(path=file_path, architecture=architecture, metadata=metadata,
                file_bytes=size, tensor_count=int(tensor_count),
                expert_bytes=experts, tensor_bytes=tensors, embedding_bytes=embedding)


GGML_TYPE_SIZES = {
    0: (4, 1), 1: (2, 1), 2: (18, 32), 3: (20, 32), 6: (22, 32), 7: (24, 32), 8: (34, 32),
    9: (36, 32), 10: (84, 256), 11: (110, 256), 12: (144, 256), 13: (176, 256),
    14: (210, 256), 15: (292, 256), 16: (66, 256), 17: (74, 256), 18: (98, 256),
    19: (50, 256), 20: (18, 32), 21: (110, 256), 22: (82, 256), 23: (136, 256), 24: (1, 1),
    25: (2, 1), 26: (4, 1), 27: (8, 1), 28: (8, 1), 29: (56, 256), 30: (2, 1),
    34: (54, 256), 35: (66, 256), 39: (17, 32), 42: (18, 64),
}
"""Bytes per block and elements per block of every ggml tensor type a GGUF holds.

ggml's own table (``ggml.c``'s ``type_traits``), for the types a published
model is written in. A tensor of a type not listed here makes the whole
measurement unknown rather than partly right."""

MAX_TENSOR_TABLE_BYTES = 64 * 1024 * 1024
"""The most this reads of a file's tensor table: names, shapes and types only."""

TENSOR_TABLE_SLACK = 0.05
"""How far the tensors may fall short of the file and still be believed.

The rest of a GGUF is its header and the alignment padding between tensors,
a few megabytes. A table that adds up to much less than the file is a file
written with zeros where its tensors should be -- every fake model in the
tests -- or a reading gone wrong, and either way not a measurement."""


def _tensor_sizes(handle, count: int, file_bytes: int) -> tuple[int, int, int]:
    """``(expert bytes, all tensor bytes, embedding bytes)`` from the table after the metadata.

    Read only far enough to know each tensor's name, shape and type -- never
    the weights -- and only to answer how much of the file the routed experts
    are, and its token embedding (:attr:`Gguf.embedding_bytes`). Zeros whenever
    the answer is anything short of certain: a type this does not know, a table
    that runs past its budget or the file, or tensors that do not add up to the
    file they are in.
    """
    try:
        budget = MAX_TENSOR_TABLE_BYTES
        experts = total = embedding = 0
        output = False
        for _ in range(min(int(count), 1_000_000)):
            length, = struct.unpack("<Q", _exactly(handle, 8))
            if length > 4096:
                return 0, 0, 0
            name = _exactly(handle, int(length)).decode("utf-8", "replace")
            dimensions, = struct.unpack("<I", _exactly(handle, 4))
            if dimensions > 8:
                return 0, 0, 0
            elements = 1
            for _ in range(dimensions):
                extent, = struct.unpack("<Q", _exactly(handle, 8))
                elements *= int(extent)
            kind, = struct.unpack("<I", _exactly(handle, 4))
            _exactly(handle, 8)  # the tensor's offset in the data section
            budget -= 24 + int(length) + 8 * dimensions
            if budget < 0 or kind not in GGML_TYPE_SIZES:
                return 0, 0, 0
            block_bytes, block_elements = GGML_TYPE_SIZES[kind]
            size = elements // block_elements * block_bytes
            total += size
            if "_exps" in name:
                experts += size
            embedding = size if name == "token_embd.weight" else embedding
            output = output or name == "output.weight"
    except (GgufError, OSError, struct.error, ValueError):
        return 0, 0, 0
    if total <= 0 or total > file_bytes or total < file_bytes * (1 - TENSOR_TABLE_SLACK):
        return 0, 0, 0
    return experts, total, embedding if output else 0


_described: dict[Path, tuple[tuple, "Gguf"]] = {}
"""Headers already parsed, against the file stamp they were parsed from.

Small and deliberate. :func:`describe` is called on the path that leads to
*reusing* a running llama-server -- before every request, once the active plan
has moved -- and the header it reads cannot have changed unless the file has.
Keeping the answer turns that call from a parse of the whole header into a
stat, which is the difference between a second of silence before a warm request
and none.
"""

_DESCRIBED_LIMIT = 8
"""How many models are remembered before the lot is dropped.

A ceiling rather than a policy. Nobody has eight backbones in play at once, and
an eviction that gets it wrong costs one re-parse -- so the simplest rule that
cannot grow without bound is the right one here.
"""


def _stamp(path: Path) -> tuple:
    """What has to be unchanged for a parsed header to still be true."""
    status = path.stat()
    return (status.st_mtime_ns, status.st_size)


def forget(path: str | Path | None = None) -> None:
    """Drop remembered headers, for ``path`` or for everything.

    Nothing in the extension needs this -- the stamp already notices a file that
    changed -- but a test that writes two different headers to one path inside a
    single mtime tick does, and so does anybody debugging a header by hand.
    """
    if path is None:
        _described.clear()
        return
    _described.pop(Path(path).expanduser(), None)


def describe(path: str | Path) -> Gguf | None:
    """:func:`read`, or ``None`` when the file cannot be described.

    Used by the UI, where a model whose header will not parse is a reason to
    fall back to a coarser estimate and say so -- never a reason to refuse to
    draw the panel.

    The answer is remembered against the file's size and modification time, so a
    second call on an unchanged file costs a ``stat`` instead of a parse. A file
    that has been touched at all is parsed again: the stamp is the guarantee,
    not the path.

    A failure is not remembered. It is cheap -- a header that will not parse
    fails in its first few bytes -- and a model being copied into place is
    exactly the case that must not be answered from a cache of "no".
    """
    file_path = Path(path).expanduser()
    try:
        stamp = _stamp(file_path)
    except OSError:
        return None

    remembered = _described.get(file_path)
    if remembered is not None and remembered[0] == stamp:
        return remembered[1]

    try:
        described = read(file_path)
    except (GgufError, OSError, struct.error):
        return None

    if len(_described) >= _DESCRIBED_LIMIT:
        _described.clear()
    _described[file_path] = (stamp, described)
    return described


class _Reader:
    """Sequential metadata reader with a budget. See ``MAX_METADATA_BYTES``."""

    def __init__(self, handle, file_bytes: int = 0):
        self._handle = handle
        self._spent = 0
        self._file_bytes = int(file_bytes)

    def take(self, count: int) -> bytes:
        count = int(count)
        if count < 0 or self._spent + count > MAX_METADATA_BYTES:
            raise GgufError("GGUF metadata is implausibly large; refusing to read further")
        self._spent += count
        return _exactly(self._handle, count)

    def skip(self, count: int) -> None:
        """Step over ``count`` bytes, spending the budget and keeping nothing.

        A seek rather than a read, which is the whole point: the bytes being
        stepped over are a tokenizer vocabulary, and reading them costs the same
        whether or not anything is done with them afterwards.

        The end-of-file check that :func:`_exactly` performs for free has to be
        done by hand here, because seeking past the end of a file succeeds
        silently. Without it a truncated GGUF would be reported as one with a
        very short vocabulary rather than as the damaged file it is.
        """
        count = int(count)
        if count < 0 or self._spent + count > MAX_METADATA_BYTES:
            raise GgufError("GGUF metadata is implausibly large; refusing to read further")
        self._spent += count
        landing = self._handle.seek(count, 1)
        if self._file_bytes and landing > self._file_bytes:
            raise GgufError("GGUF file ended inside its metadata header")

    def string(self) -> str:
        length, = struct.unpack("<Q", self.take(8))
        return self.take(length).decode("utf-8", "replace")

    def value(self, value_type: int):
        if value_type == STRING:
            return self.string()
        if value_type == ARRAY:
            element_type, count = struct.unpack("<IQ", self.take(12))
            element_type, count = int(element_type), int(count)
            # Vocabularies run to hundreds of thousands of entries and nothing
            # here reads one, so a long array is walked to keep the stream
            # aligned and reported as its length. Only an array short enough to
            # be a real setting is built.
            if count > KEPT_ARRAY_LENGTH:
                self._walk(element_type, count)
                return count
            return [self.value(element_type) for _ in range(count)]
        layout = _SCALARS.get(value_type)
        if layout is None:
            raise GgufError(f"unknown GGUF metadata value type {value_type}")
        fmt, width = layout
        return struct.unpack(fmt, self.take(width))[0]

    def _walk(self, element_type: int, count: int) -> None:
        """Advance past an array's payload without materialising any of it.

        The stream is sequential, so an array that is not wanted still has to be
        stepped over exactly -- but stepping over it and building it are two
        very different amounts of work. A 262,144-entry vocabulary built as a
        Python list of ``str`` and thrown away immediately afterwards was
        costing the better part of a second per call, on a call this extension
        makes before every language-model request.

        Fixed-width elements are one seek for the lot. Strings still cost one
        length prefix each, because that is the only way to know where the next
        one starts, but not the decode and not the object.
        """
        layout = _SCALARS.get(element_type)
        if layout is not None:
            self.skip(layout[1] * count)
            return
        if element_type == STRING:
            for _ in range(count):
                length, = struct.unpack("<Q", self.take(8))
                self.skip(length)
            return
        if element_type == ARRAY:
            for _ in range(count):
                nested_type, nested_count = struct.unpack("<IQ", self.take(12))
                self._walk(int(nested_type), int(nested_count))
            return
        raise GgufError(f"unknown GGUF metadata value type {element_type}")


def _exactly(handle, count: int) -> bytes:
    data = handle.read(count)
    if len(data) != count:
        raise GgufError("GGUF file ended inside its metadata header")
    return data

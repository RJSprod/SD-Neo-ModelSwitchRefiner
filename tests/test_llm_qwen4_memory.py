"""What a million-token context costs, read the way llama.cpp b13007 allocates it.

Qwen4 35B-A3B is the first model this extension runs whose context is the
point: a million tokens, which the user asked to be protected rather than
shrunk. At 8K every error in the estimate was a few megabytes; at a million it
is gigabytes, so the arithmetic here is checked against the shape llama.cpp's
own Qwen4 builder gives the cache (``src/models/qwen4exp.cpp`` and
``llama_model::create_memory`` at b13007):

* attention only in the blocks ``attention.recurrent_layers`` says are not
  recurrent, and never in the built-in draft block, which only a draft context
  of its own caches;
* beside each attending block's keys and values, the sparse-attention
  indexer's cache: a raw and a pooled key of ``indexer.key_length`` per token,
  in the key cache's type;
* a mask of the cells a prompt is read against for every token of a
  micro-batch, reserved at the start, and with a quantized cache an f16 copy
  of one block's keys and values, taken only when a long prompt is read.

The routed experts' share of the file is measured from its tensor table, where
the formula from the header put 98% of Qwen4 in its experts and the tensors
say 88%.
"""
from __future__ import annotations

import struct

import pytest

import mc_gguf
import mc_llm_context as ctx
from test_gguf import _bools, _text, _u32, write_gguf  # noqa: F401

_MB = 1024 * 1024
MILLION = 1_048_576
ATTENDING = tuple(index for index in range(40) if index % 4 == 3)
"""Qwen4's attention blocks: every fourth of the forty, then the draft block."""


def qwen4_metadata(architecture: str = "qwen4exp", *, blocks: int = 41,
                   attending=ATTENDING + (40,), drafts: int = 1) -> bytes:
    recurrent = [index not in attending for index in range(blocks)]
    return b"".join([
        _text("general.architecture", architecture),
        _text("general.name", "Qwen4-35B-A3B"),
        _u32(f"{architecture}.block_count", blocks),
        _u32(f"{architecture}.context_length", MILLION),
        _u32(f"{architecture}.embedding_length", 2048),
        _u32(f"{architecture}.attention.head_count", 16),
        _u32(f"{architecture}.attention.head_count_kv", 2),
        _u32(f"{architecture}.attention.key_length", 256),
        _u32(f"{architecture}.attention.value_length", 256),
        _bools(f"{architecture}.attention.recurrent_layers", recurrent),
        _u32(f"{architecture}.attention.indexer.head_count", 4),
        _u32(f"{architecture}.attention.indexer.key_length", 128),
        _u32(f"{architecture}.attention.indexer.top_k", 2048),
        _u32(f"{architecture}.nextn_predict_layers", drafts),
        _u32(f"{architecture}.expert_count", 256),
        _u32(f"{architecture}.expert_used_count", 8),
    ])


@pytest.fixture
def qwen4(tmp_path):
    return mc_gguf.read(write_gguf(tmp_path / "qwen4.gguf", qwen4_metadata(), 16,
                                   padding=64 * _MB))


@pytest.fixture(autouse=True)
def calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(ctx, "_store_path", lambda: tmp_path / "calibration.json")
    ctx.forget()
    yield
    ctx.forget()


def q8(context: int = MILLION) -> ctx.Placement:
    return ctx.Placement(context=context, kv_type_k="q8_0", kv_type_v="q8_0")


class TestTheCacheIsTheAttentionBlocksAlone:
    def test_the_conversation_caches_ten_blocks(self, qwen4):
        """Forty main blocks, every fourth attending: ten. The scalar head count
        spread over all forty-one made a 47 GB cache of a 14 GB one."""
        caching = [index for index, heads in enumerate(qwen4.head_counts_kv) if heads]

        assert caching == list(ATTENDING)

    def test_the_draft_block_keeps_no_cache_in_the_conversation(self, qwen4):
        assert qwen4.nextn_blocks == 1
        assert qwen4.recurrent_layers[40] is False
        assert qwen4.head_counts_kv[40] == 0

    def test_another_architecture_keeps_its_draft_blocks_cache(self, tmp_path):
        """Read from Qwen4's builder only: another model's last block is left as
        its header describes it, rather than guessed away."""
        other = mc_gguf.read(write_gguf(tmp_path / "other.gguf",
                                        qwen4_metadata("glm4moe"), 16, padding=_MB))

        assert other.head_counts_kv[40] == 2

    def test_the_indexer_keeps_two_rows_for_qwen4_and_one_elsewhere(self, qwen4, tmp_path):
        other = mc_gguf.read(write_gguf(tmp_path / "other.gguf",
                                        qwen4_metadata("glm4moe"), 16, padding=_MB))

        assert (qwen4.indexer_key_length, qwen4.indexer_rows) == (128, 2)
        assert (other.indexer_key_length, other.indexer_rows) == (128, 1)


class TestAMillionTokens:
    def test_a_token_costs_its_keys_values_and_indexer_rows(self, qwen4):
        """Per attending block in q8_0 (34 bytes for 32 elements): two heads of
        256 keys and 256 values, and the indexer's raw and pooled 128."""
        per_block = 2 * (256 + 256) * 1.0625 + 2 * 128 * 1.0625

        assert ctx.kv_bytes_per_token(qwen4, q8()) == pytest.approx(10 * per_block)
        assert ctx.kv_bytes_per_token(qwen4, q8()) == pytest.approx(13_600)

    def test_in_f16_the_indexer_is_f16_too(self, qwen4):
        placement = ctx.Placement(context=MILLION)

        assert ctx.kv_bytes_per_token(qwen4, placement) == pytest.approx(
            10 * (2 * (256 + 256) * 2 + 2 * 128 * 2))

    def test_the_mask_is_reserved_for_every_cell_and_every_micro_batch_token(self, qwen4):
        assert ctx.mask_bytes(qwen4, q8()) == 2 * 512 * MILLION

    def test_a_quantized_cache_is_staged_in_f16_one_block_at_a_time(self, qwen4):
        """The widest attending block's keys and values at every cell: two heads
        of 256 and 256, two bytes each."""
        assert ctx.staging_bytes(qwen4, q8()) == 2 * (2 * (256 + 256)) * MILLION

    def test_an_f16_cache_needs_no_staging(self, qwen4):
        assert ctx.staging_bytes(qwen4, ctx.Placement(context=MILLION)) == 0

    def test_the_processor_reserves_nothing_on_a_card(self, qwen4):
        on_processor = ctx.Placement(context=MILLION, on_gpu=False)

        assert ctx.working_bytes(qwen4, on_processor) == 0

    def test_the_estimate_counts_both_on_top_of_the_overhead(self, qwen4):
        guessed = ctx.estimate(qwen4.path, q8())

        assert guessed.compute_bytes == (ctx.compute_bytes(qwen4, q8())
                                         + ctx.mask_bytes(qwen4, q8())
                                         + ctx.staging_bytes(qwen4, q8()))

    def test_a_measured_start_keeps_the_mask_out_and_never_had_the_staging(self, qwen4):
        """A start reserves the mask at its context and takes no staging until a
        long prompt is read: the overhead is what the start took less the mask,
        and the estimate adds both back."""
        placement = q8()
        mask = ctx.mask_bytes(qwen4, placement)
        staging = ctx.staging_bytes(qwen4, placement)
        before = ctx.estimate(qwen4.path, placement)
        observed = before.resident_bytes + mask + 700 * _MB

        assert ctx.record_observation(qwen4.path, placement, observed)

        after = ctx.estimate(qwen4.path, placement)
        assert after.calibrated
        assert after.compute_bytes == pytest.approx(700 * _MB + mask + staging, abs=2)


class TestTheWritersShareThePool:
    def test_a_pool_is_the_conversation_and_the_writers_room_once(self):
        shared = q8().with_unified_extra(32_768)

        assert shared.slots == 2
        assert shared.total_context == MILLION + 32_768
        assert shared.stream_cells == MILLION + 32_768

    def test_without_a_pool_a_prompt_is_read_against_its_own_slot(self):
        six = q8(8192).with_slots(6)

        assert six.total_context == 6 * 8192
        assert six.stream_cells == 8192

    def test_the_pool_is_charged_once_and_each_slot_its_own_state(self, qwen4):
        shared = q8().with_unified_extra(32_768)
        alone = ctx.estimate(qwen4.path, q8())
        both = ctx.estimate(qwen4.path, shared)

        assert both.kv_bytes == pytest.approx(
            ctx.kv_bytes_per_token(qwen4, shared) * (MILLION + 32_768), abs=1)
        assert both.kv_bytes < 1.04 * alone.kv_bytes
        assert ctx.mask_bytes(qwen4, shared) == 2 * 512 * (MILLION + 32_768)

    def test_no_pool_puts_each_slot_back_to_its_own_cache(self):
        shared = q8().with_unified_extra(32_768)

        assert shared.with_unified_extra(0).unified_extra == 0
        assert shared.with_unified_extra(0).total_context == 2 * MILLION

    def test_a_pool_is_calibrated_apart_and_says_so(self):
        shared = q8().with_unified_extra(32_768)

        assert shared.key != q8().key
        assert "32,768 tokens beside it for the writers" in shared.describe()


def tensor_info(name: str, dims, kind: int, offset: int) -> bytes:
    encoded = name.encode()
    return (struct.pack("<Q", len(encoded)) + encoded + struct.pack("<I", len(dims))
            + b"".join(struct.pack("<Q", extent) for extent in dims)
            + struct.pack("<IQ", kind, offset))


def write_with_tensors(path, tensors, metadata: bytes, pairs: int, *, extra: int = 0):
    """A GGUF whose tensor table is real: names, shapes, types and offsets, and
    the data region as a hole the size the table says (``extra`` more)."""
    table = b""
    offset = 0
    data = 0
    for name, dims, kind in tensors:
        table += tensor_info(name, dims, kind, offset)
        block_bytes, block_elements = mc_gguf.GGML_TYPE_SIZES[kind]
        elements = 1
        for extent in dims:
            elements *= extent
        size = elements // block_elements * block_bytes
        offset += -(-size // 32) * 32
        data += size
    header = (mc_gguf.MAGIC + struct.pack("<I", 3)
              + struct.pack("<QQ", len(tensors), pairs) + metadata + table)
    with open(path, "wb") as handle:
        handle.write(header)
        aligned = -(-len(header) // 32) * 32
        handle.truncate(aligned + offset + extra)
    return path, data


def moe_metadata() -> bytes:
    return b"".join([
        _text("general.architecture", "qwen3moe"),
        _u32("qwen3moe.block_count", 1),
        _u32("qwen3moe.embedding_length", 64),
        _u32("qwen3moe.expert_count", 8),
        _u32("qwen3moe.expert_used_count", 2),
    ])


class TestTheExpertsAreMeasured:
    def test_the_experts_share_is_read_from_the_tensors(self, tmp_path):
        path, data = write_with_tensors(tmp_path / "moe.gguf", [
            ("blk.0.ffn_up_exps.weight", (65536, 16), 0),
            ("blk.0.ffn_down_exps.weight", (65536, 16), 8),
            ("blk.0.attn_q.weight", (65536, 4), 1),
        ], moe_metadata(), 5)

        model = mc_gguf.read(path)

        experts = 65536 * 16 * 4 + 65536 * 16 // 32 * 34
        assert model.expert_bytes == experts
        assert model.tensor_bytes == data
        assert model.expert_share == pytest.approx(experts / model.file_bytes)

    def test_a_table_well_short_of_its_file_is_not_believed(self, tmp_path):
        """A table that does not add up to the file is a reading gone wrong, or a
        file of zeros -- every fake model the other tests write."""
        path, _data = write_with_tensors(tmp_path / "moe.gguf", [
            ("blk.0.ffn_up_exps.weight", (65536, 16), 0),
        ], moe_metadata(), 5, extra=8 * _MB)

        model = mc_gguf.read(path)

        assert (model.expert_bytes, model.tensor_bytes) == (0, 0)

    def test_a_type_it_does_not_know_measures_nothing(self, tmp_path):
        """Even a small tensor of an unknown type: a guess at its size would
        still add up to the file, and be a measurement that is partly made up."""
        path, _data = write_with_tensors(tmp_path / "moe.gguf", [
            ("blk.0.ffn_up_exps.weight", (65536, 16), 0),
            ("output_norm.weight", (64,), 0),
        ], moe_metadata(), 5)
        raw = bytearray(path.read_bytes())
        at = raw.index(b"output_norm.weight") + len("output_norm.weight") + 4 + 8
        raw[at:at + 4] = struct.pack("<I", 99)
        path.write_bytes(bytes(raw))

        model = mc_gguf.read(path)

        assert (model.expert_bytes, model.tensor_bytes) == (0, 0)

    def test_a_file_of_zeros_falls_back_to_the_header(self, qwen4):
        assert (qwen4.expert_bytes, qwen4.tensor_bytes) == (0, 0)

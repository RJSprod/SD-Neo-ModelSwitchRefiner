# SAM 2.1 large for still pictures, vendored

SAM 2 is Meta's network that outlines what a point or a box shows:
<https://github.com/facebookresearch/sam2>, Apache-2.0. `still.py` is this extension's rewrite of it
for one picture and its boxes, made from `models/sam2/modeling_sam2.py` of
<https://github.com/huggingface/transformers> 4.56.2 (Apache-2.0), whose names the published weights
use. `LICENSE` is Meta's own, unchanged.

What `still.py` changes:

- **Functions over the weights, no modules**, for large's shape alone: nothing of Forge's that wraps
  PyTorch's modules reaches it, and it needs PyTorch only, not `transformers`.
- **Boxes alone.** The video memory, points, mask prompts and the three-mask answer are left out.
- A box is followed by the padding point Meta's own predictor writes, which transformers 4.56.2
  leaves out (later versions have it).

Checked against transformers 5.27.1's `Sam2Model` with the real weights at float32 on a processor: a
photo of 1800 by 1200 with three boxes answers the same numbers to the last bit (docs/28 §132).

The weights are not here: Settings, Model Chain: MOSS Ref Fast downloads them, checked by size and
SHA-256. `mc_sam2.py` runs this, on an NVIDIA card
(`seedvr2_worker/worker.py`) or, where Settings says so, on the processor.

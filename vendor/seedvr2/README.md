# SeedVR2 3B for still pictures, vendored

SeedVR2 is ByteDance Seed's video restoration network: <https://github.com/ByteDance-Seed/SeedVR>,
Apache-2.0. `still.py` is this extension's rewrite of it for one picture at a time, made from the
copy in <https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler> at
`f7362118d67db1045f4374428a0f5c814c7d0b7a` (version 2.5.24). `LICENSE` and `pos_emb.pt` (the one
fixed prompt the network is given, already encoded; sha256
`fa07a14844314772266b66c3b95deb0027696d8fe7065721263db5176f45d799`) are from there, unchanged.

What `still.py` changes:

- **Video is taken out.** For one frame every moment a causal 3D kernel looks at is the same
  picture, so the kernel is summed over time when it is read and the autoencoder is a 2D one. The
  transformer's windows are one frame deep.
- **Windows and MLPs work in place, a few thousand tokens at a time**, so a picture of 16 megapixels
  needs about 2.6 GB beside the weights and is never cut into tiles for the transformer.
- **Only the autoencoder is tiled** (1024 pixels, 128 shared), its tiles blended into each other.
- The last convolution, which makes the pixels, runs at full precision; a side that is not a
  multiple of 16 is carried out with its own edge instead of black; the noise is drawn on the
  processor, so one seed is one picture on every card.
- It needs PyTorch, `gguf` and `safetensors`, which Forge has: not `peft`, `rotary_embedding_torch`,
  `diffusers`, `einops` or `omegaconf`.

Checked against the original's own modules at float32 with the real weights: the autoencoder's two
halves agree to 5e-7 and 2e-7, twelve of the transformer's blocks to 4e-7, the unpacking of Q5_K with
`gguf.quants.dequantize` to the last bit (docs/31 §15 says how).

The weights are not here: Settings, Model Chain: MOSS Ref Fast downloads them, checked by size and
SHA-256. `mc_seedvr2_runtime.py` starts `seedvr2_worker/worker.py`, which runs this.

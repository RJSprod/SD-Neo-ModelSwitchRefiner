# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright 2025 The Meta AI Authors and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
# except in compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the
# License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied. See the License for the specific language governing permissions
# and limitations under the License.
#
# CHANGED from transformers 4.56.2, models/sam2/modeling_sam2.py: one picture and its boxes
# (each followed by the padding point of Meta's own predictor, which 4.56.2 leaves out),
# large's shape alone, written as functions over the published weights. The video memory, the
# points, the mask prompts and the three-mask answer are left out. See README.md.
"""SAM 2.1 large for one still picture: the outline of what each box holds."""

import math

import torch
import torch.nn.functional as F

SIDE = 1024
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
# Every block of the encoder: its heads, its window (0 for the whole picture), whether it halves.
STAGES = ((2, 2, 8), (6, 4, 4), (36, 8, 16), (4, 16, 8))
WHOLE = (23, 33, 43)
EPS = 1e-6
STABLE, DELTA = 0.98, 0.05
NEEDED = ("vision_encoder.", "prompt_encoder.", "mask_decoder.", "shared_image_embedding.",
          "no_memory_embedding")


def needed(name):
    """Whether a tensor of the published file is read here."""
    return name.startswith(NEEDED) and not name.startswith("prompt_encoder.mask_embed.")


def _linear(w, name, x):
    return F.linear(x, w[name + ".weight"], w[name + ".bias"])


def _norm(w, name, x, eps=1e-5):
    return F.layer_norm(x, x.shape[-1:], w[name + ".weight"], w[name + ".bias"], eps)


def _halved(x):
    return F.max_pool2d(x.permute(0, 3, 1, 2), 2, 2).permute(0, 2, 3, 1)


def _windows(x, size):
    batch, high, wide, across = x.shape
    down, right = -high % size, -wide % size
    x = F.pad(x, (0, 0, 0, right, 0, down))
    high, wide = high + down, wide + right
    x = x.view(batch, high // size, size, wide // size, size, across)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, size, size, across), (high, wide)


def _joined(x, size, padded, wanted):
    high, wide = padded
    batch = x.shape[0] // (high // size * (wide // size))
    x = x.view(batch, high // size, wide // size, size, size, -1).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(batch, high, wide, -1)[:, :wanted[0], :wanted[1]]


def _attended(w, name, x, heads, halve):
    batch, high, wide, _ = x.shape
    q, k, v = _linear(w, name + ".qkv", x).reshape(batch, high * wide, 3, heads, -1).unbind(2)
    if halve:
        q = _halved(q.reshape(batch, high, wide, -1))
        high, wide = q.shape[1:3]
        q = q.reshape(batch, high * wide, heads, -1)
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return _linear(w, name + ".proj", out.transpose(1, 2).reshape(batch, high, wide, -1))


def _block(w, name, x, heads, window, halve):
    kept = x
    x = _norm(w, name + ".layer_norm1", x, EPS)
    if halve:
        kept = _halved(_linear(w, name + ".proj", x))
    wanted = x.shape[1:3]
    if window:
        x, padded = _windows(x, window)
    x = _attended(w, name + ".attn", x, heads, halve)
    if window:
        if halve:
            window //= 2
            wanted = kept.shape[1:3]
            padded = tuple(side + -side % window for side in wanted)
        x = _joined(x, window, padded, wanted)
    x = kept + x
    y = _norm(w, name + ".layer_norm2", x, EPS)
    return x + _linear(w, name + ".mlp.proj_out", F.gelu(_linear(w, name + ".mlp.proj_in", y)))


def _seen(w, pixels, tick):
    """The picture as the decoder reads it: its three sizes, largest first."""
    at = "vision_encoder.backbone."
    x = F.conv2d(pixels, w[at + "patch_embed.projection.weight"], w[at + "patch_embed.projection.bias"], 4, 3)
    place = F.interpolate(w[at + "pos_embed"], size=x.shape[-2:], mode="bicubic")
    window = w[at + "pos_embed_window"]
    place = place + window.tile([whole // part for whole, part in zip(place.shape, window.shape)])
    x = (x + place).permute(0, 2, 3, 1)
    total, number, ends = sum(stage[0] for stage in STAGES), 0, []
    before = STAGES[0][2]
    for stage, (blocks, heads, size) in enumerate(STAGES):
        for block in range(blocks):
            first = stage > 0 and block == 0
            window = 0 if number in WHOLE else before if first else size
            x = _block(w, f"{at}blocks.{number}", x, heads, window, first)
            number += 1
            tick(number, total)
        before = size
        ends.append(x)
    at = "vision_encoder.neck.convs."
    sides = [F.conv2d(end.permute(0, 3, 1, 2), w[f"{at}{3 - place}.weight"], w[f"{at}{3 - place}.bias"])
             for place, end in enumerate(ends)]
    small = sides[2] + F.interpolate(sides[3], scale_factor=2.0, mode="nearest")
    fine = [F.conv2d(sides[place], w[f"mask_decoder.conv_s{place}.weight"], w[f"mask_decoder.conv_s{place}.bias"])
            for place in (0, 1)]
    return fine[0], fine[1], small + w["no_memory_embedding"].view(1, -1, 1, 1)


def _placed(w, where):
    """Places from 0 to 1, as the network says them."""
    turned = 2 * math.pi * ((2 * where - 1) @ w["shared_image_embedding.positional_embedding"])
    return torch.cat([turned.sin(), turned.cos()], dim=-1)


def _heads(w, name, q, k, v):
    def split(part, x):
        x = _linear(w, f"{name}.{part}", x)
        return x.view(x.shape[0], x.shape[1], 8, -1).transpose(1, 2)

    out = F.scaled_dot_product_attention(split("q_proj", q), split("k_proj", k), split("v_proj", v))
    return _linear(w, name + ".o_proj", out.transpose(1, 2).flatten(2))


def _layers(w, name, x, inner):
    x = F.relu(_linear(w, name + ".proj_in", x))
    for layer in range(inner):
        x = F.relu(_linear(w, f"{name}.layers.{layer}", x))
    return _linear(w, name + ".proj_out", x)


def _outlined(w, seen, boxes):
    """The outline of each box, as numbers over 0 where it is inside, 256 a side."""
    fine, middle, small = seen
    count = boxes.shape[0]
    corners = _placed(w, (boxes.view(count, 2, 2) + 0.5) / SIDE) + w["prompt_encoder.point_embed.weight"][2:4]
    at = "mask_decoder."
    own = torch.cat([w[at + "obj_score_token.weight"], w[at + "iou_token.weight"], w[at + "mask_tokens.weight"]])
    # A box is followed by "no point here", as Meta's own predictor writes it.
    none = w["prompt_encoder.not_a_point_embed.weight"].expand(count, -1, -1)
    tokens = torch.cat([own.expand(count, -1, -1), corners, none], dim=1)
    high, wide = small.shape[-2:]
    down, across = torch.meshgrid((torch.arange(high, device=small.device) + 0.5) / high,
                                  (torch.arange(wide, device=small.device) + 0.5) / wide, indexing="ij")
    place = _placed(w, torch.stack([across, down], dim=-1).to(small.dtype)).flatten(0, 1).expand(count, -1, -1)
    picture = small + w["prompt_encoder.no_mask_embed.weight"].view(1, -1, 1, 1)
    keys = picture.flatten(2).transpose(1, 2).expand(count, -1, -1)
    queries = tokens
    for layer in (0, 1):
        name = f"{at}transformer.layers.{layer}"
        asked = queries if layer == 0 else queries + tokens
        found = _heads(w, name + ".self_attn", asked, asked, queries)
        queries = _norm(w, name + ".layer_norm1", found if layer == 0 else queries + found)
        queries = _norm(w, name + ".layer_norm2", queries + _heads(
            w, name + ".cross_attn_token_to_image", queries + tokens, keys + place, keys))
        queries = _norm(w, name + ".layer_norm3", queries + _layers(w, name + ".mlp", queries, 0))
        keys = _norm(w, name + ".layer_norm4", keys + _heads(
            w, name + ".cross_attn_image_to_token", keys + place, queries + tokens, queries))
    queries = _norm(w, at + "transformer.layer_norm_final_attn", queries + _heads(
        w, at + "transformer.final_attn_token_to_image", queries + tokens, keys + place, keys))
    x = keys.transpose(1, 2).reshape(count, -1, high, wide)
    x = F.conv_transpose2d(x, w[at + "upscale_conv1.weight"], w[at + "upscale_conv1.bias"], 2) + middle
    x = F.gelu(_norm(w, at + "upscale_layer_norm", x.permute(0, 2, 3, 1), EPS).permute(0, 3, 1, 2))
    x = F.gelu(F.conv_transpose2d(x, w[at + "upscale_conv2.weight"], w[at + "upscale_conv2.bias"], 2) + fine)
    each = torch.stack([_layers(w, f"{at}output_hypernetworks_mlps.{one}", queries[:, 2 + one], 1)
                        for one in range(4)], dim=1)
    masks = (each @ x.flatten(2)).view(count, 4, *x.shape[-2:])
    good = _layers(w, at + "iou_prediction_head", queries[:, 1], 1).sigmoid()
    # The one outline it is asked for, or the best of its other three where that one is unsure.
    one = masks[:, 0].flatten(1)
    outer = (one > -DELTA).sum(-1).float()
    sure = torch.where(outer > 0, (one > DELTA).sum(-1).float() / outer, torch.ones_like(outer)) >= STABLE
    best = masks[torch.arange(count, device=masks.device), 1 + good[:, 1:].argmax(-1)]
    return torch.where(sure[:, None, None], masks[:, 0], best)


def outlines(weights, picture, boxes, tick=lambda done, steps: None):
    """The outline of each of ``boxes`` in ``picture``: ``[boxes, 256, 256]`` over the whole of
    it, over 0 inside, for the caller to enlarge. ``picture``: ``[height, width, 3]`` from 0 to 255; ``boxes``: ``[boxes, 4]`` in its
    pixels, left, top, right, bottom. ``tick(done, steps)`` may raise to stop."""
    with torch.inference_mode():
        first = weights["no_memory_embedding"]
        high, wide = picture.shape[:2]
        pixels = picture.to(first.device, torch.float32).permute(2, 0, 1)[None] / 255
        pixels = F.interpolate(pixels, (SIDE, SIDE), mode="bilinear", antialias=True)
        mean, std = (torch.tensor(each, device=first.device).view(1, 3, 1, 1) for each in (MEAN, STD))
        seen = _seen(weights, ((pixels - mean) / std).to(first.dtype), tick)
        scale = torch.tensor([SIDE / wide, SIDE / high] * 2, device=first.device)
        return _outlined(weights, seen, (boxes.to(first.device, torch.float32) * scale).to(first.dtype)).float()

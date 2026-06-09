"""Converts CogVideoX model weights from HuggingFace Diffusers format back to the original
SAT (SwissArmyTransformer) checkpoint format used by https://github.com/zai-org/CogVideo.

This is the reverse of scripts/convert_cogvideox_to_diffusers.py.

Usage:
    python scripts/convert_cogvideox_to_original.py \
        --transformer_path path/to/diffusers/transformer \
        --transformer_output_path transformer.pt

    python scripts/convert_cogvideox_to_original.py \
        --vae_path path/to/diffusers/vae \
        --vae_output_path vae.pt

Note: A few keys that were discarded during the original conversion (embed_tokens,
freqs_sin, freqs_cos, position_embedding) cannot be recovered and will not appear in
the output checkpoint.
"""

import argparse
from typing import Any, Dict

import torch

from diffusers import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel


PREFIX_KEY = "model.diffusion_model."


def merge_query_key_value_inplace(key: str, state_dict: Dict[str, Any]):
    # key is a to_q key; concatenate to_q, to_k, to_v back into query_key_value
    to_k_key = key.replace("to_q", "to_k")
    to_v_key = key.replace("to_q", "to_v")
    qkv_key = key.replace("to_q", "query_key_value")
    to_q = state_dict.pop(key)
    to_k = state_dict.pop(to_k_key)
    to_v = state_dict.pop(to_v_key)
    state_dict[qkv_key] = torch.cat([to_q, to_k, to_v], dim=0)


def merge_query_key_layernorm_inplace(key: str, state_dict: Dict[str, Any]):
    # Reverse of reassign_query_key_layernorm_inplace:
    # norm_q -> mixins.adaln_layer.query_layernorm_list.{N}
    # norm_k -> mixins.adaln_layer.key_layernorm_list.{N}
    parts = key.split(".")
    layer_id = parts[1]  # transformer_blocks.{N}.attn1.norm_q.weight -> N at index 1
    weight_or_bias = parts[-1]

    if "norm_q" in key:
        new_key = f"mixins.adaln_layer.query_layernorm_list.{layer_id}.{weight_or_bias}"
    else:
        new_key = f"mixins.adaln_layer.key_layernorm_list.{layer_id}.{weight_or_bias}"

    state_dict[new_key] = state_dict.pop(key)


def merge_adaln_norm_inplace(key: str, state_dict: Dict[str, Any]):
    # Reverse of reassign_adaln_norm_inplace:
    # norm1.linear + norm2.linear -> mixins.adaln_layer.adaLN_modulations.{N}.1
    #
    # Forward split was:
    #   norm1 = cat(chunks[0:3] + chunks[6:9])
    #   norm2 = cat(chunks[3:6] + chunks[9:12])
    # So to reconstruct original 12 chunks:
    #   original[0:3]  = norm1_chunks[0:3]
    #   original[3:6]  = norm2_chunks[0:3]
    #   original[6:9]  = norm1_chunks[3:6]
    #   original[9:12] = norm2_chunks[3:6]
    parts = key.split(".")
    layer_id = parts[1]  # transformer_blocks.{N}.norm1.linear.weight -> N at index 1
    weight_or_bias = parts[-1]

    norm2_key = key.replace("norm1.linear", "norm2.linear")
    adaln_key = f"mixins.adaln_layer.adaLN_modulations.{layer_id}.1.{weight_or_bias}"

    norm1 = state_dict.pop(key)
    norm2 = state_dict.pop(norm2_key)

    norm1_chunks = norm1.chunk(6, dim=0)
    norm2_chunks = norm2.chunk(6, dim=0)

    combined = torch.cat(
        list(norm1_chunks[0:3]) + list(norm2_chunks[0:3]) + list(norm1_chunks[3:6]) + list(norm2_chunks[3:6])
    )
    state_dict[adaln_key] = combined


def reverse_replace_up_keys_inplace(key: str, state_dict: Dict[str, Any]):
    # Reverse of replace_up_keys_inplace: undo the up-block index reversal and
    # rename up_blocks back to up.
    key_split = key.split(".")
    layer_index = int(key_split[2])
    replace_layer_index = 4 - 1 - layer_index

    key_split[1] = "up"
    key_split[2] = str(replace_layer_index)
    new_key = ".".join(key_split)

    state_dict[new_key] = state_dict.pop(key)


# Applied in order. Key ordering constraints:
#   - "norm_final" must precede "norm_out.norm" because the latter produces "norm_final" in its output
#     and we don't want that to be re-processed.
#   - "attn1" must precede "norm2.norm" because the latter produces "post_attn1_layernorm" which
#     contains "attn1"; having "attn1" first ensures it is already past in the loop by then.
#   - "patch_embed.pos_embedding" must precede the generic "patch_embed".
REVERSE_TRANSFORMER_KEYS_RENAME_DICT = {
    "norm_final": "transformer.final_layernorm",
    "norm_out.norm": "mixins.final_layer.norm_final",
    "norm_out.linear": "mixins.final_layer.adaLN_modulation.1",
    "proj_out": "mixins.final_layer.linear",
    "patch_embed.pos_embedding": "mixins.pos_embed.pos_embedding",  # must precede "patch_embed"
    "patch_embed": "mixins.patch_embed",
    "time_embedding.linear_1": "time_embed.0",
    "time_embedding.linear_2": "time_embed.2",
    "ofs_embedding.linear_1": "ofs_embed.0",
    "ofs_embedding.linear_2": "ofs_embed.2",
    "attn1": "attention",
    "norm1.norm": "input_layernorm",
    "norm2.norm": "post_attn1_layernorm",
    "ff.net.0.proj": "mlp.dense_h_to_4h",  # must precede generic "ff.net" handling
    "ff.net.2": "mlp.dense_4h_to_h",
    "to_out.0": "dense",
    "transformer_blocks": "transformer.layers",  # handles both "transformer" and ".layers" reversal
}

# Substring keys that trigger special handlers. Only process to_q (not to_k/to_v) and
# norm1.linear (not norm2.linear) since the partner keys are consumed in the same call.
REVERSE_TRANSFORMER_SPECIAL_KEYS_REMAP = {
    ".attn1.to_q.": merge_query_key_value_inplace,
    ".attn1.norm_q.": merge_query_key_layernorm_inplace,
    ".attn1.norm_k.": merge_query_key_layernorm_inplace,
    ".norm1.linear.": merge_adaln_norm_inplace,
}

# Applied in order; specific mid-block patterns must precede "resnets." and "down_blocks.".
REVERSE_VAE_KEYS_RENAME_DICT = {
    "encoder.mid_block.resnets.0": "encoder.mid.block_1",
    "encoder.mid_block.resnets.1": "encoder.mid.block_2",
    "decoder.mid_block.resnets.0": "decoder.mid.block_1",
    "decoder.mid_block.resnets.1": "decoder.mid.block_2",
    "resnets.": "block.",
    "down_blocks.": "down.",
    "downsamplers.0": "downsample",
    "upsamplers.0": "upsample",
    "conv_shortcut": "nin_shortcut",
}

REVERSE_VAE_SPECIAL_KEYS_REMAP = {
    "up_blocks.": reverse_replace_up_keys_inplace,
}


def convert_transformer_from_diffusers(transformer_path: str, dtype: torch.dtype) -> Dict[str, Any]:
    transformer = CogVideoXTransformer3DModel.from_pretrained(transformer_path, torch_dtype=dtype)
    state_dict = dict(transformer.state_dict())

    # Step 1: Reverse the special-key remapping (must come before rename dict).
    for key in list(state_dict.keys()):
        if key not in state_dict:
            # Already consumed as a partner key (e.g. to_k/to_v, norm2.linear).
            continue
        for special_key, handler_fn in REVERSE_TRANSFORMER_SPECIAL_KEYS_REMAP.items():
            if special_key not in key:
                continue
            handler_fn(key, state_dict)
            break

    # Step 2: Reverse the rename dict and add the original model prefix.
    new_state_dict = {}
    for old_key, value in state_dict.items():
        new_key = old_key
        for replace_key, rename_key in REVERSE_TRANSFORMER_KEYS_RENAME_DICT.items():
            new_key = new_key.replace(replace_key, rename_key)
        new_state_dict[PREFIX_KEY + new_key] = value

    return new_state_dict


def convert_vae_from_diffusers(vae_path: str, dtype: torch.dtype) -> Dict[str, Any]:
    vae = AutoencoderKLCogVideoX.from_pretrained(vae_path, torch_dtype=dtype)
    state_dict = dict(vae.state_dict())

    # Step 1: Reverse the special-key remapping (up-block index reversal).
    for key in list(state_dict.keys()):
        if key not in state_dict:
            continue
        for special_key, handler_fn in REVERSE_VAE_SPECIAL_KEYS_REMAP.items():
            if special_key not in key:
                continue
            handler_fn(key, state_dict)
            break

    # Step 2: Reverse the rename dict.
    new_state_dict = {}
    for old_key, value in state_dict.items():
        new_key = old_key
        for replace_key, rename_key in REVERSE_VAE_KEYS_RENAME_DICT.items():
            new_key = new_key.replace(replace_key, rename_key)
        new_state_dict[new_key] = value

    return new_state_dict


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--transformer_path",
        type=str,
        default=None,
        help="Path to a diffusers CogVideoXTransformer3DModel directory",
    )
    parser.add_argument(
        "--vae_path",
        type=str,
        default=None,
        help="Path to a diffusers AutoencoderKLCogVideoX directory",
    )
    parser.add_argument(
        "--transformer_output_path",
        type=str,
        default=None,
        help="Where to save the converted transformer checkpoint (.pt file)",
    )
    parser.add_argument(
        "--vae_output_path",
        type=str,
        default=None,
        help="Where to save the converted VAE checkpoint (.pt file)",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=False,
        help="Save weights in fp16",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        default=False,
        help="Save weights in bf16",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()

    if args.fp16 and args.bf16:
        raise ValueError("Cannot pass both --fp16 and --bf16 at the same time.")

    dtype = torch.float16 if args.fp16 else torch.bfloat16 if args.bf16 else torch.float32

    if args.transformer_path is not None:
        if args.transformer_output_path is None:
            raise ValueError("--transformer_output_path is required when --transformer_path is provided.")
        transformer_state_dict = convert_transformer_from_diffusers(args.transformer_path, dtype)
        torch.save(transformer_state_dict, args.transformer_output_path)
        print(f"Saved converted transformer to {args.transformer_output_path}")

    if args.vae_path is not None:
        if args.vae_output_path is None:
            raise ValueError("--vae_output_path is required when --vae_path is provided.")
        vae_state_dict = convert_vae_from_diffusers(args.vae_path, dtype)
        torch.save(vae_state_dict, args.vae_output_path)
        print(f"Saved converted VAE to {args.vae_output_path}")

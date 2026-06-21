"""
gpt_download.py — download OpenAI's released GPT-2 checkpoints and load
them into our from-scratch GPTModel.

Source: chapter 5, §5.5. Training a good GPT-2 from scratch needs far more
compute than a laptop has, so the book's approach is to download OpenAI's
original TensorFlow checkpoint files and copy their weights, tensor by
tensor, into the architecture built in chapter 4. The `download_and_load_gpt2`
function here mirrors the book's companion script; `load_weights_into_gpt`
does the actual tensor-by-tensor assignment.
"""

import json
import os
import urllib.request

import numpy as np
import tensorflow as tf
import torch
from tqdm import tqdm


def download_and_load_gpt2(model_size: str, models_dir: str):
    """Download one of the four official GPT-2 checkpoints and parse it.

    Source: chapter 5, §5.5. `model_size` is one of "124M", "355M", "774M",
    "1558M". Returns (settings, params) where `params` is a nested dict of
    numpy arrays matching OpenAI's original checkpoint structure.
    """
    allowed_sizes = ("124M", "355M", "774M", "1558M")
    if model_size not in allowed_sizes:
        raise ValueError(f"model_size must be one of {allowed_sizes}")

    model_dir = os.path.join(models_dir, model_size)
    base_url = "https://openaipublic.blob.core.windows.net/gpt-2/models"
    backup_base_url = "https://f001.backblazeb2.com/file/LLMs-from-scratch/gpt2"
    filenames = [
        "checkpoint", "encoder.json", "hparams.json",
        "model.ckpt.data-00000-of-00001", "model.ckpt.index",
        "model.ckpt.meta", "vocab.bpe",
    ]

    os.makedirs(model_dir, exist_ok=True)
    for filename in filenames:
        file_url = os.path.join(base_url, model_size, filename)
        backup_url = os.path.join(backup_base_url, model_size, filename)
        file_path = os.path.join(model_dir, filename)
        _download_file(file_url, file_path, backup_url)

    tf_ckpt_path = tf.train.latest_checkpoint(model_dir)
    with open(os.path.join(model_dir, "hparams.json"), "r") as file:
        settings = json.load(file)
    params = _load_gpt2_params_from_tf_ckpt(tf_ckpt_path, settings)

    return settings, params


def _download_file(url: str, destination: str, backup_url: str | None = None):
    """Download a file with a progress bar, retrying a mirror on failure."""
    def _attempt(u):
        with urllib.request.urlopen(u) as response:
            file_size = int(response.headers.get("Content-Length", 0))
            if os.path.exists(destination):
                if file_size == os.path.getsize(destination):
                    print(f"File already exists and is up-to-date: {destination}")
                    return True
            block_size = 1024
            progress_bar_description = os.path.basename(u)
            with tqdm(
                total=file_size, unit="iB", unit_scale=True,
                desc=progress_bar_description,
            ) as progress_bar:
                with open(destination, "wb") as file:
                    while True:
                        chunk = response.read(block_size)
                        if not chunk:
                            break
                        file.write(chunk)
                        progress_bar.update(len(chunk))
        return True

    try:
        if _attempt(url):
            return
    except urllib.error.HTTPError:
        if backup_url is not None:
            print(f"Primary URL failed. Attempting backup URL: {backup_url}")
            try:
                _attempt(backup_url)
            except urllib.error.HTTPError:
                raise RuntimeError(
                    f"Failed to download from both primary and backup URLs: {url}"
                )
        else:
            raise


def _load_gpt2_params_from_tf_ckpt(ckpt_path: str, settings: dict) -> dict:
    """Read TF checkpoint variables into the nested dict structure GPTModel expects."""
    params = {"blocks": [{} for _ in range(settings["n_layer"])]}
    for name, _ in tf.train.list_variables(ckpt_path):
        variable_array = np.squeeze(tf.train.load_variable(ckpt_path, name))
        variable_name_parts = name.split("/")[1:]  # skip "model/" prefix

        target_dict = params
        if variable_name_parts[0].startswith("h"):
            layer_number = int(variable_name_parts[0][1:])
            target_dict = params["blocks"][layer_number]

        last_key = variable_name_parts[-1]
        if variable_name_parts[-1] == "w" and len(variable_name_parts) > 1:
            last_key = variable_name_parts[-2] + "_" + last_key

        target_dict[last_key] = variable_array

    return params


def _assign(left: torch.Tensor, right) -> torch.nn.Parameter:
    """Copy `right` into a new Parameter, after a shape sanity check."""
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))


def load_weights_into_gpt(gpt, params: dict) -> None:
    """Copy OpenAI's GPT-2 weights into our from-scratch GPTModel, in place.

    Source: chapter 5, §5.5. Maps the OpenAI checkpoint's naming convention
    onto our module names (`tok_emb`, `pos_emb`, `trf_blocks[i].att/ff`,
    `final_norm`, `out_head`). Note the final line: OpenAI's GPT-2 *ties*
    the output head's weights to the token embedding ("wte"), so
    `out_head.weight` is assigned from the same tensor as `tok_emb.weight`
    rather than having its own independent weights.
    """
    gpt.pos_emb.weight = _assign(gpt.pos_emb.weight, params["wpe"])
    gpt.tok_emb.weight = _assign(gpt.tok_emb.weight, params["wte"])

    for b in range(len(params["blocks"])):
        q_w, k_w, v_w = np.split(
            params["blocks"][b]["attn"]["c_attn"]["w"], 3, axis=-1
        )
        gpt.trf_blocks[b].att.W_query.weight = _assign(
            gpt.trf_blocks[b].att.W_query.weight, q_w.T
        )
        gpt.trf_blocks[b].att.W_key.weight = _assign(
            gpt.trf_blocks[b].att.W_key.weight, k_w.T
        )
        gpt.trf_blocks[b].att.W_value.weight = _assign(
            gpt.trf_blocks[b].att.W_value.weight, v_w.T
        )

        q_b, k_b, v_b = np.split(
            params["blocks"][b]["attn"]["c_attn"]["b"], 3, axis=-1
        )
        gpt.trf_blocks[b].att.W_query.bias = _assign(
            gpt.trf_blocks[b].att.W_query.bias, q_b
        )
        gpt.trf_blocks[b].att.W_key.bias = _assign(
            gpt.trf_blocks[b].att.W_key.bias, k_b
        )
        gpt.trf_blocks[b].att.W_value.bias = _assign(
            gpt.trf_blocks[b].att.W_value.bias, v_b
        )

        gpt.trf_blocks[b].att.out_proj.weight = _assign(
            gpt.trf_blocks[b].att.out_proj.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T,
        )
        gpt.trf_blocks[b].att.out_proj.bias = _assign(
            gpt.trf_blocks[b].att.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"],
        )

        gpt.trf_blocks[b].ff.layers[0].weight = _assign(
            gpt.trf_blocks[b].ff.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T,
        )
        gpt.trf_blocks[b].ff.layers[0].bias = _assign(
            gpt.trf_blocks[b].ff.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"],
        )
        gpt.trf_blocks[b].ff.layers[2].weight = _assign(
            gpt.trf_blocks[b].ff.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T,
        )
        gpt.trf_blocks[b].ff.layers[2].bias = _assign(
            gpt.trf_blocks[b].ff.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"],
        )

        gpt.trf_blocks[b].norm1.scale = _assign(
            gpt.trf_blocks[b].norm1.scale, params["blocks"][b]["ln_1"]["g"]
        )
        gpt.trf_blocks[b].norm1.shift = _assign(
            gpt.trf_blocks[b].norm1.shift, params["blocks"][b]["ln_1"]["b"]
        )
        gpt.trf_blocks[b].norm2.scale = _assign(
            gpt.trf_blocks[b].norm2.scale, params["blocks"][b]["ln_2"]["g"]
        )
        gpt.trf_blocks[b].norm2.shift = _assign(
            gpt.trf_blocks[b].norm2.shift, params["blocks"][b]["ln_2"]["b"]
        )

    gpt.final_norm.scale = _assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = _assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = _assign(gpt.out_head.weight, params["wte"])

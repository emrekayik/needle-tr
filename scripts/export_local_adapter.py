"""Merge Needle 3 LoRA weights offline, reusing an existing archive's tokenizer."""

import argparse
from pathlib import Path

import jax.numpy as jnp
from needle.model.architecture import ConfidenceHead, effective_kv_window, ladder_order
from needle.model.checkpoints import read_adapter
from needle.model.export import read_tokenizer_blob, write_export
from needle.model.finetune import merge_lora, rung
from needle.model.quantize import WEIGHT_BITS
from needle.model.run import load_checkpoint


def export(checkpoint, adapter_path, archive, output, layers=None, drop_layer=None):
    if output.exists():
        raise FileExistsError(output)
    adapter = read_adapter(str(adapter_path))
    params, config = load_checkpoint(str(checkpoint))
    if drop_layer is not None:
        if layers is not None or not 0 < drop_layer < config.num_layers - 1:
            raise ValueError("Choose a single interior layer without --layers")
        # Keep the original ordering of all retained blocks and both endpoints.
        order = ladder_order(config)
        config.ladder_order = tuple(i for i in order if i != drop_layer) + (drop_layer,)
        layers = config.num_layers - 1
    if layers is not None and not 2 <= layers <= config.num_layers:
        raise ValueError(f"layers must be between 2 and {config.num_layers}")
    lora = {
        tuple(key.split("/")): {k: jnp.asarray(v) for k, v in pair.items()}
        for key, pair in adapter["lora"].items()
    }
    merged = merge_lora(params, lora, adapter["scale"])
    # Local LoRA training does not calibrate the confidence head.
    merged = {k: v for k, v in merged.items() if k != ConfidenceHead.key}
    merged, config = rung(merged, config, layers)
    return write_export(
        merged, config, str(output), bits=WEIGHT_BITS,
        tokenizer=read_tokenizer_blob(archive), kv_window=effective_kv_window(config),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/needle3.safetensors"))
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path("needle3-tr.cact"))
    parser.add_argument("--output", type=Path, required=True)
    depth = parser.add_mutually_exclusive_group()
    depth.add_argument("--drop-layer", type=int, help="Remove one interior block by zero-based index")
    depth.add_argument("--layers", type=int, help="Number of layers to retain (default: all)")
    args = parser.parse_args()
    print(export(args.checkpoint, args.adapter, args.archive, args.output, args.layers, args.drop_layer))

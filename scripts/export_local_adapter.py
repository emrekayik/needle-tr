"""Merge Needle 3 LoRA weights offline, reusing an existing archive's tokenizer."""

import argparse
from pathlib import Path

import jax.numpy as jnp
from needle.model.architecture import ConfidenceHead, effective_kv_window
from needle.model.checkpoints import read_adapter
from needle.model.export import read_tokenizer_blob, write_export
from needle.model.finetune import merge_lora, rung
from needle.model.quantize import WEIGHT_BITS
from needle.model.run import load_checkpoint


def export(checkpoint, adapter_path, archive, output):
    if output.exists():
        raise FileExistsError(output)
    adapter = read_adapter(str(adapter_path))
    params, config = load_checkpoint(str(checkpoint))
    lora = {
        tuple(key.split("/")): {k: jnp.asarray(v) for k, v in pair.items()}
        for key, pair in adapter["lora"].items()
    }
    merged = merge_lora(params, lora, adapter["scale"])
    # Local LoRA training does not calibrate the confidence head.
    merged = {k: v for k, v in merged.items() if k != ConfidenceHead.key}
    merged, config = rung(merged, config, config.num_layers)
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
    args = parser.parse_args()
    print(export(args.checkpoint, args.adapter, args.archive, args.output))

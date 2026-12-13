#!/usr/bin/env python3
"""Update Hugging Face Model Card for emrekayik/needle-tr with native Needle 3 info."""

import os
from pathlib import Path
from huggingface_hub import HfApi

def main():
    token = os.environ.get("HF_TOKEN")
    if not token and Path(".env").exists():
        for line in Path(".env").read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                token = line.split("=", 1)[1].strip("\"' ")

    api = HfApi(token=token)
    repo_id = "emrekayik/needle-tr"

    readme_content = Path(__file__).resolve().parents[1].joinpath("MODEL_CARD.md").read_text(encoding="utf-8")

    api.upload_file(
        path_or_fileobj=readme_content.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="docs: sync Needle-TR model card",
    )
    print("✓ Successfully updated emrekayik/needle-tr Model Card on Hugging Face!")

if __name__ == "__main__":
    main()

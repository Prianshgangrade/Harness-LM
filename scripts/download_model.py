"""Download the quantized Phi-2 GGUF generator weights required for local RAG inference."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any, Dict

from huggingface_hub import hf_hub_download


def main() -> int:
    repo_id = "TheBloke/phi-2-GGUF"
    filename = "phi-2.Q4_K_M.gguf"

    local_dir = Path("models")
    local_dir.mkdir(parents=True, exist_ok=True)

    dest_path = local_dir / filename
    if dest_path.exists():
        print(f"Model already downloaded at: {dest_path.resolve()}")
        return 0

    print(f"Downloading {filename} (~1.79 GB) from Hugging Face ({repo_id})...")
    download_kwargs: Dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
        "local_dir": str(local_dir),
    }
    if "local_dir_use_symlinks" in inspect.signature(hf_hub_download).parameters:
        download_kwargs["local_dir_use_symlinks"] = False

    try:
        downloaded_path = hf_hub_download(**download_kwargs)
    except Exception as exc:
        print(f"Error downloading model: {exc}", file=sys.stderr)
        return 1

    print(f"Success! Model downloaded to: {Path(downloaded_path).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

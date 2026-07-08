import os
from pathlib import Path
from huggingface_hub import hf_hub_download

def main() -> None:
    repo_id = "TheBloke/phi-2-GGUF"
    filename = "phi-2.Q4_K_M.gguf"
    
    local_dir = Path("models")
    local_dir.mkdir(parents=True, exist_ok=True)
    
    dest_path = local_dir / filename
    if dest_path.exists():
        print(f"Model already downloaded at: {dest_path.resolve()}")
        return
        
    print(f"Downloading model {filename} from {repo_id}...")
    try:
        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=local_dir,
            local_dir_use_symlinks=False
        )
        print(f"Success! Model downloaded to: {Path(downloaded_path).resolve()}")
    except Exception as e:
        print(f"Error downloading model: {e}")

if __name__ == "__main__":
    main()

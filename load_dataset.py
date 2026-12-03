
from pathlib import Path
from huggingface_hub import snapshot_download

REPO_ID = "Quanbro7/Data-Mining-Individual"


def load_hf_dataset(
    repo_id: str = REPO_ID,
    local_dir: str = ".",
    token: str | None = None,
) -> Path:
    target = Path(local_dir).resolve()
    path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=target,
        ignore_patterns=[".gitignore", ".gitattributes"],
        token=token,
    )
    return Path(path)

load_hf_dataset()
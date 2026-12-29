"""Fetches the pinned llama.cpp build and model, and verifies both checksums."""

import hashlib
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

RUNTIME_DIR = Path("runtime")
LLAMA_DIR = RUNTIME_DIR / "llama.cpp"


@dataclass(frozen=True, slots=True)
class Artifact:
    url: str
    sha256: str

    @property
    def path(self) -> Path:
        return RUNTIME_DIR / self.url.rsplit("/", 1)[1]


# Vulkan build: one small download that runs on NVIDIA, AMD and Intel GPUs.
LLAMA_WINDOWS = Artifact(
    "https://github.com/ggml-org/llama.cpp/releases/download/b13759/"
    "llama-b13759-bin-win-vulkan-x64.zip",
    "fd87831806e9cfb0287c46d0d923fd31fc040abbc57b0e3c72177a800963d8b8",
)
MODEL = Artifact(
    "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/"
    "9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
)


def fetch(artifact: Artifact) -> Path:
    """Download to a temporary name and rename only after the checksum matches."""
    if artifact.path.exists():
        print(f"already present: {artifact.path}")
        return artifact.path
    artifact.path.parent.mkdir(parents=True, exist_ok=True)
    partial = artifact.path.with_suffix(".part")
    digest = hashlib.sha256()
    print(f"downloading {artifact.url}")
    with urllib.request.urlopen(artifact.url, timeout=60) as source, partial.open("wb") as out:  # noqa: S310
        while block := source.read(1 << 20):
            digest.update(block)
            out.write(block)
    if digest.hexdigest() != artifact.sha256:
        partial.unlink()
        raise RuntimeError(f"checksum mismatch for {artifact.url}")
    partial.replace(artifact.path)
    return artifact.path


def main() -> None:
    fetch(MODEL)
    if sys.platform == "win32":
        archive = fetch(LLAMA_WINDOWS)
        with zipfile.ZipFile(archive) as files:
            files.extractall(LLAMA_DIR)
        print(f"llama.cpp unpacked to {LLAMA_DIR}")
    else:
        print("Install llama.cpp for your platform and put llama-server on PATH.")


if __name__ == "__main__":
    main()

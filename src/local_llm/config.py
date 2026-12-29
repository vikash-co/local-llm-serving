"""Settings from ``LLM_*`` environment variables."""

import re
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .download import LLAMA_DIR, MODEL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLM_", env_file=".env", extra="ignore")

    # Maps user name to the SHA-256 hex digest of that user's API key.
    api_key_hashes: dict[str, str] = Field(default_factory=dict)
    host: str = "127.0.0.1"
    port: int = 8000

    slots: int = Field(default=4, ge=1, le=64)
    max_queue: int = Field(default=16, ge=0)
    queue_timeout_s: float = Field(default=10, gt=0)
    max_per_user: int = Field(default=4, ge=1)
    request_timeout_s: float = Field(default=60, gt=0)
    max_output_tokens: int = Field(default=512, ge=1)
    max_prompt_chars: int = Field(default=6_000, ge=1)
    max_body_bytes: int = Field(default=65_536, ge=1_024)

    engine_url: str = "http://127.0.0.1:8081"
    engine_key: SecretStr = SecretStr("")

    # Used by llm-serve to start llama-server.
    engine_binary: str = str(LLAMA_DIR / "llama-server.exe")
    engine_port: int = 8081
    model_path: Path = MODEL.path
    context_per_slot: int = Field(default=2_048, ge=256)
    gpu_layers: str = Field(default="all", pattern=r"^(all|auto|\d{1,3})$")
    device: str | None = None

    @field_validator("api_key_hashes")
    @classmethod
    def _check_digests(cls, value: dict[str, str]) -> dict[str, str]:
        if any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in value.values()):
            raise ValueError("API keys must be stored as SHA-256 hex digests")
        return value

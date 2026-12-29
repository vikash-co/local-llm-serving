"""Runs llama-server and the gateway together: ``llm-serve``."""

import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from types import FrameType

import uvicorn
from pydantic import SecretStr

from .config import Settings
from .gateway import create_app

START_TIMEOUT_S = 90


def engine_command(config: Settings) -> list[str]:
    binary = shutil.which(config.engine_binary) or shutil.which("llama-server")
    if binary is None or not config.model_path.exists():
        sys.exit("Engine or model not found. Run llm-download first.")
    command = [
        binary,
        "--model", str(config.model_path),
        "--host", "127.0.0.1",
        "--port", str(config.engine_port),
        "--parallel", str(config.slots),
        "--ctx-size", str(config.slots * config.context_per_slot),
        "--n-gpu-layers", config.gpu_layers,
        "--cache-ram", "0",
        "--offline",
        "--no-ui",
        "--no-slots",
        "--log-verbosity", "1",
    ]  # fmt: skip
    if config.device:
        command += ["--device", config.device]
    return command


def wait_until_ready(process: subprocess.Popen[bytes], port: int) -> None:
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            sys.exit(f"llama-server stopped with code {process.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.3)
    sys.exit("llama-server did not become ready in time")


def warm_up(port: int, key: str, slots: int) -> None:
    """Fill every slot once before taking traffic, so no user pays the first-request cost.

    In testing, the first prompt after a start took about three times as long as later ones.
    """

    def ask(index: int) -> None:
        body = {
            "messages": [{"role": "user", "content": f"Warm-up {index}: count to fifty."}],
            "max_tokens": 16 * (index + 1),
        }
        request = urllib.request.Request(  # Fixed loopback address.
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=START_TIMEOUT_S) as response:  # noqa: S310
            response.read()

    started = time.monotonic()
    with ThreadPoolExecutor(slots) as pool:
        list(pool.map(ask, range(slots)))
    print(f"warm-up took {time.monotonic() - started:.1f} s", flush=True)


def _exit(number: int, _: FrameType | None) -> None:
    raise SystemExit(128 + number)


def handle_stop_signals() -> None:
    """Turn stop signals into a normal exit, so ``finally`` blocks run.

    uvicorn shuts down cleanly and then sends itself the same signal again. The default action
    would end this process on the spot and leave llama-server running.
    """
    signal.signal(signal.SIGTERM, _exit)
    if sys.platform == "win32":
        signal.signal(signal.SIGBREAK, _exit)


def main() -> None:
    handle_stop_signals()
    config = Settings()
    key = secrets.token_urlsafe(32)
    config = config.model_copy(
        update={
            "engine_key": SecretStr(key),
            "engine_url": f"http://127.0.0.1:{config.engine_port}",
        }
    )
    # The key goes through the environment because command lines are visible to other processes.
    process = subprocess.Popen(  # noqa: S603
        engine_command(config), env={**os.environ, "LLAMA_API_KEY": key}
    )
    try:
        wait_until_ready(process, config.engine_port)
        warm_up(config.engine_port, key, config.slots)
        uvicorn.run(create_app(config), host=config.host, port=config.port, access_log=False)
    finally:
        process.terminate()
        process.wait(timeout=10)


if __name__ == "__main__":
    main()

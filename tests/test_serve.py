import signal
import subprocess
import sys
import textwrap

import pytest

from local_llm.config import Settings
from local_llm.serve import engine_command


def test_engine_is_private_and_offline(tmp_path):
    model = tmp_path / "m.gguf"
    model.touch()
    command = engine_command(
        Settings(_env_file=None, engine_binary=sys.executable, model_path=model, slots=2)
    )
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--ctx-size") + 1] == "4096"
    assert {"--offline", "--no-ui"} <= set(command)
    assert "--api-key" not in command


def test_missing_model_gives_a_hint(tmp_path):
    with pytest.raises(SystemExit, match="llm-download"):
        engine_command(Settings(_env_file=None, model_path=tmp_path / "none.gguf"))


def test_cleanup_runs_after_uvicorn_repeats_the_stop_signal():
    """Runs a real uvicorn in a child process, because it ends by signalling itself."""
    name = "SIGBREAK" if sys.platform == "win32" else "SIGTERM"
    assert hasattr(signal, name)
    code = f"""
        import signal, threading, uvicorn
        from local_llm.serve import handle_stop_signals
        async def app(scope, receive, send): ...
        handle_stop_signals()
        threading.Timer(1, signal.raise_signal, [signal.{name}]).start()
        try:
            uvicorn.run(app, port=0, lifespan="off", log_level="critical")
        finally:
            print("cleaned up", flush=True)
    """
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=30
    )
    assert "cleaned up" in result.stdout, result.stderr

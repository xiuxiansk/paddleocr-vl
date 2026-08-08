#!/usr/bin/env python3
"""Start and supervise the local PaddleOCR-VL llama.cpp server."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from ocr_settings import MODEL_DIRECTORY, PROJECT_ROOT


DEFAULT_SERVER_PATH = (
    Path.home()
    / ".lmstudio"
    / "extensions"
    / "backends"
    / "llama.cpp-win-x86_64-vulkan-avx2-2.27.1"
    / "llama-server.exe"
)
IDLE_TIMEOUT_SECONDS = 5 * 60
WATCH_INTERVAL_SECONDS = 15
STALE_BUSY_TIMEOUT_SECONDS = IDLE_TIMEOUT_SECONDS


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def bounded_integer(minimum: int, maximum: int):
    def parse(value: str) -> int:
        try:
            number = int(value)
        except ValueError as error:
            raise argparse.ArgumentTypeError(f"must be an integer from {minimum} to {maximum}") from error
        if not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(f"must be an integer from {minimum} to {maximum}")
        return number

    return parse


def activity_path(port: int) -> Path:
    return PROJECT_ROOT / "logs" / f"llama-server-{port}.activity"


def pid_path(port: int) -> Path:
    return PROJECT_ROOT / "logs" / f"llama-server-{port}.pid"


def trace_path(port: int) -> Path:
    return PROJECT_ROOT / "logs" / f"llama-server-{port}.watchdog.trace.log"


def write_trace(port: int, message: str) -> None:
    path = trace_path(port)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(f"{utc_now()} {message}\n")


def listener_pid(port: int) -> int | None:
    """Return the PID listening on a Windows TCP port, if any."""
    completed = subprocess.run(
        ["netstat", "-ano", "-p", "TCP"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    port_pattern = re.compile(rf"(?:\]|:){port}\s+\S+\s+LISTENING\s+(\d+)\s*$", re.IGNORECASE)
    for line in completed.stdout.splitlines():
        match = port_pattern.search(line)
        if match:
            return int(match.group(1))
    return None


def process_name(pid: int) -> str | None:
    completed = subprocess.run(
        ["tasklist", "/FO", "CSV", "/NH", "/FI", f"PID eq {pid}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    rows = list(csv.reader(line for line in completed.stdout.splitlines() if line.strip()))
    if not rows or len(rows[0]) < 2:
        return None
    try:
        return rows[0][0] if int(rows[0][1]) == pid else None
    except ValueError:
        return None


def is_llama_server(pid: int) -> bool:
    name = process_name(pid)
    return name is not None and name.casefold() in {"llama-server", "llama-server.exe"}


def process_exists(pid: int) -> bool:
    return process_name(pid) is not None


def write_pid(port: int, pid: int) -> None:
    path = pid_path(port)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pid": pid, "started_at": utc_now()}) + "\n", encoding="utf-8")


def remove_runtime_markers(port: int) -> None:
    activity_path(port).unlink(missing_ok=True)
    pid_path(port).unlink(missing_ok=True)


def stop_server(port: int, expected_pid: int = 0) -> bool:
    owner_pid = listener_pid(port)
    if owner_pid is None:
        print(f"No listening process was found on port {port}.")
        return False
    if expected_pid and owner_pid != expected_pid:
        print(f"Port {port} is now owned by PID {owner_pid}, not expected PID {expected_pid}.")
        return False
    if not is_llama_server(owner_pid):
        name = process_name(owner_pid) or "an unknown process"
        raise RuntimeError(f"Port {port} is owned by {name} (PID {owner_pid}), not llama-server. It was not stopped.")

    os.kill(owner_pid, signal.SIGTERM)
    deadline = time.monotonic() + 10
    while process_exists(owner_pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    if process_exists(owner_pid):
        raise RuntimeError(f"llama-server PID {owner_pid} did not stop within 10 seconds.")
    remove_runtime_markers(port)
    print(f"Stopped llama-server PID {owner_pid} on port {port}.")
    return True


def health_is_ready(port: int) -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload.get("status") == "ok"
    except (URLError, TimeoutError, json.JSONDecodeError):
        return False


def active_busy_files(port: int, now: float) -> list[Path]:
    files = list((PROJECT_ROOT / "logs").glob(f"llama-server-{port}.busy.*"))
    active: list[Path] = []
    for path in files:
        try:
            if now - path.stat().st_mtime > STALE_BUSY_TIMEOUT_SECONDS:
                path.unlink(missing_ok=True)
            else:
                active.append(path)
        except OSError:
            continue
    return active


def watch_server(port: int, expected_pid: int) -> None:
    write_trace(port, f"Started for PID {expected_pid}.")
    try:
        while True:
            time.sleep(WATCH_INTERVAL_SECONDS)
            if listener_pid(port) != expected_pid:
                write_trace(port, f"Exiting: listener is missing or no longer owned by expected PID {expected_pid}.")
                return

            now = time.time()
            if active_busy_files(port, now):
                continue
            marker = activity_path(port)
            last_activity = marker.stat().st_mtime if marker.is_file() else now
            if now - last_activity >= IDLE_TIMEOUT_SECONDS:
                write_trace(port, f"Stopping PID {expected_pid} after {IDLE_TIMEOUT_SECONDS // 60} minutes of inactivity.")
                stop_server(port, expected_pid)
                return
    finally:
        write_trace(port, "Exited.")


def server_arguments(model_path: Path, mmproj_path: Path, port: int, gpu_layers: str, context_size: int) -> list[str]:
    return [
        "--model", str(model_path),
        "--mmproj", str(mmproj_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--gpu-layers", gpu_layers,
        "--mmproj-offload",
        "--ctx-size", str(context_size),
        "--temp", "0",
        "--flash-attn", "auto",
        "--no-webui",
    ]


def start_server(args: argparse.Namespace) -> None:
    if listener_pid(args.port) is not None:
        raise RuntimeError(f"Port {args.port} is already in use. Stop the existing server or choose another port.")
    for path, label in ((args.server_path, "llama-server"), (args.model_path, "model"), (args.mmproj_path, "mmproj")):
        if not path.is_file():
            raise RuntimeError(f"{label} was not found: {path}")

    logs = args.log_directory.resolve()
    logs.mkdir(parents=True, exist_ok=True)
    activity_path(args.port).write_text(utc_now(), encoding="utf-8")
    stdout_path = logs / f"llama-server-{args.port}.stdout.log"
    stderr_path = logs / f"llama-server-{args.port}.stderr.log"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(
            [str(args.server_path), *server_arguments(args.model_path, args.mmproj_path, args.port, args.gpu_layers, args.context_size)],
            cwd=args.server_path.parent,
            stdout=stdout,
            stderr=stderr,
            creationflags=creationflags,
        )
    write_pid(args.port, process.pid)

    deadline = time.monotonic() + args.startup_timeout_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            remove_runtime_markers(args.port)
            raise RuntimeError(f"llama-server exited during startup (exit code {process.returncode}). Check {stderr_path}")
        if health_is_ready(args.port):
            break
        time.sleep(1)
    else:
        process.terminate()
        process.wait(timeout=10)
        remove_runtime_markers(args.port)
        raise RuntimeError(f"llama-server did not become ready within {args.startup_timeout_seconds} seconds. Check {stdout_path} and {stderr_path}")

    watchdog_stdout = logs / f"llama-server-{args.port}.watchdog.stdout.log"
    watchdog_stderr = logs / f"llama-server-{args.port}.watchdog.stderr.log"
    with watchdog_stdout.open("w", encoding="utf-8") as stdout, watchdog_stderr.open("w", encoding="utf-8") as stderr:
        watchdog = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "_watch", "--port", str(args.port), "--expected-pid", str(process.pid)],
            cwd=PROJECT_ROOT,
            stdout=stdout,
            stderr=stderr,
            creationflags=creationflags | getattr(subprocess, "DETACHED_PROCESS", 0),
        )
    time.sleep(0.5)
    if watchdog.poll() is not None:
        stop_server(args.port, process.pid)
        raise RuntimeError(f"llama-server watchdog exited during startup (exit code {watchdog.returncode}). Check {watchdog_stderr}")

    print(f"ProcessId: {process.pid}")
    print(f"Endpoint: http://127.0.0.1:{args.port}")
    print(f"Model: {args.model_path}")
    print(f"Mmproj: {args.mmproj_path}")
    print(f"IdleTimeoutMinutes: {IDLE_TIMEOUT_SECONDS // 60}")


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Start or stop the local PaddleOCR-VL llama.cpp server.")
    subparsers = parser.add_subparsers(dest="action")
    start = subparsers.add_parser("start", help="Start the local server.")
    stop = subparsers.add_parser("stop", help="Stop the llama-server listening on the configured port.")
    watch = subparsers.add_parser("_watch")
    defaults = {
        "server_path": DEFAULT_SERVER_PATH,
        "model_path": MODEL_DIRECTORY / "PaddleOCR-VL-1.6-GGUF.gguf",
        "mmproj_path": MODEL_DIRECTORY / "PaddleOCR-VL-1.6-GGUF-mmproj.gguf",
        "port": 8088,
        "gpu_layers": "all",
        "context_size": 8192,
        "startup_timeout_seconds": 180,
        "log_directory": PROJECT_ROOT / "logs",
    }
    for argument_parser in (parser, start):
        argument_parser.set_defaults(**defaults)
    start.add_argument("--server-path", type=Path, default=argparse.SUPPRESS)
    start.add_argument("--model-path", type=Path, default=argparse.SUPPRESS)
    start.add_argument("--mmproj-path", type=Path, default=argparse.SUPPRESS)
    start.add_argument("--port", type=bounded_integer(1, 65535), default=argparse.SUPPRESS)
    start.add_argument("--gpu-layers", choices=("auto", "all"), default=argparse.SUPPRESS)
    start.add_argument("--context-size", type=bounded_integer(1024, 131072), default=argparse.SUPPRESS)
    start.add_argument("--startup-timeout-seconds", type=bounded_integer(10, 900), default=argparse.SUPPRESS)
    start.add_argument("--log-directory", type=Path, default=argparse.SUPPRESS)
    stop.add_argument("--port", type=bounded_integer(1, 65535), default=8088)
    watch.add_argument("--port", type=bounded_integer(1, 65535), required=True)
    watch.add_argument("--expected-pid", type=int, required=True)
    return parser


def main() -> int:
    args = parser().parse_args()
    action = args.action or "start"
    if action == "start":
        start_server(args)
    elif action == "stop":
        stop_server(args.port)
    else:
        watch_server(args.port, args.expected_pid)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)

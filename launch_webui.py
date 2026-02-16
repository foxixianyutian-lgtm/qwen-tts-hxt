#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib.util
import io
import os
import shlex
import socket
import sys
import warnings
from contextlib import closing, redirect_stderr, redirect_stdout
from typing import List

DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"


def _is_port_available(host: str, port: int) -> bool:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
        return True


def _find_open_port(host: str, start: int, end: int) -> int:
    if start > end:
        raise ValueError(f"port range is invalid: {start}>{end}")
    for port in range(start, end + 1):
        if _is_port_available(host, port):
            return port
    raise RuntimeError(f"no free port found in range {start}-{end}")


def _resolve_local_ip() -> str:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as sock:
        try:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def _auto_device() -> str:
    try:
        import torch
    except Exception:
        return "cpu"

    try:
        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass

    try:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass

    return "cpu"


def _auto_dtype(device: str) -> str:
    if device.startswith("cuda"):
        return "bfloat16"
    if device == "mps":
        return "float16"
    return "float32"


def _has_flash_attn() -> bool:
    return importlib.util.find_spec("flash_attn") is not None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch Qwen3-TTS web UI with auto local-network port selection."
    )
    parser.add_argument(
        "--checkpoint",
        default=os.environ.get("QWEN_TTS_MODEL", DEFAULT_MODEL),
        help=f"Hugging Face model id or local path (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("QWEN_TTS_HOST", "0.0.0.0"),
        help="Bind host for web UI (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Explicit port. If omitted, a free port is selected automatically.",
    )
    parser.add_argument(
        "--port-start",
        type=int,
        default=int(os.environ.get("QWEN_TTS_PORT_START", "7860")),
        help="Auto-selection port range start (default: 7860).",
    )
    parser.add_argument(
        "--port-end",
        type=int,
        default=int(os.environ.get("QWEN_TTS_PORT_END", "7999")),
        help="Auto-selection port range end (default: 7999).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device override, e.g. cpu, cuda:0, mps. Default auto-detect.",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
        help="Torch dtype override. Default auto-selected from device.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=int(os.environ.get("QWEN_TTS_CONCURRENCY", "4")),
        help="Gradio queue concurrency (default: 4).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Enable Gradio public share link.",
    )
    parser.add_argument(
        "--flash-attn",
        dest="flash_attn",
        action="store_true",
        default=None,
        help="Force-enable FlashAttention-2.",
    )
    parser.add_argument(
        "--no-flash-attn",
        dest="flash_attn",
        action="store_false",
        help="Force-disable FlashAttention-2.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved launch command and exit.",
    )
    return parser


def _resolve_port(args: argparse.Namespace) -> int:
    env_port = os.environ.get("QWEN_TTS_PORT")
    if args.port is not None:
        if not _is_port_available(args.host, args.port):
            raise RuntimeError(f"requested port {args.port} is already in use")
        return args.port
    if env_port is not None:
        candidate = int(env_port)
        if _is_port_available(args.host, candidate):
            return candidate
    return _find_open_port(args.host, args.port_start, args.port_end)


def _build_demo_argv(args: argparse.Namespace, passthrough: List[str], port: int) -> List[str]:
    device = args.device or _auto_device()
    dtype = args.dtype or _auto_dtype(device)
    flash_attn = args.flash_attn
    if flash_attn is None:
        flash_attn = device.startswith("cuda") and _has_flash_attn()

    demo_argv = [
        args.checkpoint,
        "--device",
        device,
        "--dtype",
        dtype,
        "--ip",
        args.host,
        "--port",
        str(port),
        "--concurrency",
        str(args.concurrency),
        "--share" if args.share else "--no-share",
        "--flash-attn" if flash_attn else "--no-flash-attn",
    ]
    demo_argv.extend(passthrough)
    return demo_argv


def _is_known_noise_line(line: str) -> bool:
    lower = line.lower().strip()
    if not lower:
        return False
    if lower == "********":
        return True
    if "warning: flash-attn is not installed" in lower:
        return True
    if "sox could not be found" in lower:
        return True
    if "if you do not have sox" in lower:
        return True
    if "if you do (or think that you should)" in lower:
        return True
    if lower.startswith("- - - http://sox.sourceforge.net/ - - -"):
        return True
    if "path variables." in lower:
        return True
    if "operable program or batch file." in lower:
        return True
    if "'sox'" in line and "not recognized as an internal or external command" in lower:
        return True
    if "'sox'" in line and "不是内部或外部命令" in line:
        return True
    return False


def _print_filtered_output(text: str) -> None:
    out_lines = []
    for raw in text.splitlines():
        if not _is_known_noise_line(raw):
            out_lines.append(raw)
    cleaned = "\n".join(out_lines).strip()
    if cleaned:
        print(cleaned)


def _import_demo_main():
    capture = io.StringIO()
    with redirect_stdout(capture), redirect_stderr(capture):
        from qwen_tts.cli.demo import main as qwen_demo_main  # type: ignore

    _print_filtered_output(capture.getvalue())
    return qwen_demo_main


def main(argv: List[str] | None = None) -> int:
    warnings.filterwarnings(
        "ignore",
        message=r"The parameters have been moved from the Blocks constructor to the launch\(\) method in Gradio 6\.0: theme, css\.",
        category=UserWarning,
    )

    parser = _build_parser()
    args, passthrough = parser.parse_known_args(argv)

    try:
        port = _resolve_port(args)
    except Exception as exc:
        print(f"[error] failed to resolve port: {exc}", file=sys.stderr)
        return 2

    demo_argv = _build_demo_argv(args, passthrough, port)
    lan_ip = _resolve_local_ip()
    resolved_device = demo_argv[demo_argv.index("--device") + 1]
    resolved_dtype = demo_argv[demo_argv.index("--dtype") + 1]
    resolved_flash = "--flash-attn" in demo_argv

    print(f"[qwen-tts] checkpoint: {args.checkpoint}")
    print(f"[qwen-tts] runtime: device={resolved_device}, dtype={resolved_dtype}, flash_attn={resolved_flash}")
    print(f"[qwen-tts] web UI: http://127.0.0.1:{port}")
    if args.host in {"0.0.0.0", "::"}:
        print(f"[qwen-tts] LAN URL: http://{lan_ip}:{port}")
    print("[qwen-tts] Starting web UI...")

    if args.dry_run:
        cmd = ["python", "-m", "qwen_tts.cli.demo", *demo_argv]
        print("[qwen-tts] Dry run command:")
        print(shlex.join(cmd))
        return 0

    try:
        qwen_demo_main = _import_demo_main()
    except Exception as exc:
        print(f"[error] failed to import qwen_tts. Run setup first. Details: {exc}", file=sys.stderr)
        return 3

    return int(qwen_demo_main(demo_argv) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib.util
import io
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import warnings
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Tuple

DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
DEFAULT_CLONE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DEFAULT_CLONE_LANGS = [
    "Auto",
    "Chinese",
    "English",
    "German",
    "Italian",
    "Portuguese",
    "Spanish",
    "Japanese",
    "Korean",
    "French",
    "Russian",
]
AUDIO_MEDIA_EXTENSIONS = [
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".aac",
    ".ogg",
    ".opus",
]
VIDEO_MEDIA_EXTENSIONS = [
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".avi",
]
SUPPORTED_MEDIA_EXTENSIONS = AUDIO_MEDIA_EXTENSIONS + VIDEO_MEDIA_EXTENSIONS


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


def _cuda_supports_bfloat16(device: str) -> bool:
    if not device.startswith("cuda"):
        return False

    try:
        import torch
    except Exception:
        return False

    try:
        checker = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(checker):
            return bool(checker())
    except Exception:
        pass

    try:
        index = 0
        if ":" in device:
            _, raw_index = device.split(":", 1)
            index = int(raw_index)
        major, _minor = torch.cuda.get_device_capability(index)
        return major >= 8
    except Exception:
        return False


def _auto_dtype(device: str) -> str:
    if device.startswith("cuda"):
        return "bfloat16" if _cuda_supports_bfloat16(device) else "float16"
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
        "--clone-checkpoint",
        default=os.environ.get("QWEN_TTS_CLONE_MODEL", DEFAULT_CLONE_MODEL),
        help=f"Checkpoint for reference-audio cloning (default: {DEFAULT_CLONE_MODEL}).",
    )
    parser.add_argument(
        "--host",
        "--ip",
        dest="host",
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
        dest="share",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Enable Gradio public share link (default: disabled).",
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
    parser.add_argument(
        "--extract-top-db",
        type=float,
        default=30.0,
        help="Silence split threshold for reference media extraction (default: 30).",
    )
    parser.add_argument(
        "--extract-max-seconds",
        type=float,
        default=12.0,
        help="Maximum kept reference speech length in seconds (default: 12).",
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


def _ffmpeg_in_path() -> bool:
    return shutil.which("ffmpeg") is not None


def _is_video_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_MEDIA_EXTENSIONS


def _is_audio_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in AUDIO_MEDIA_EXTENSIONS


def _probe_media_duration(src_path: str) -> float | None:
    source = Path(src_path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"reference media not found: {source}")

    if _is_audio_path(source):
        try:
            import soundfile as sf

            info = sf.info(str(source))
            duration = float(getattr(info, "duration", 0.0) or 0.0)
            if duration > 0:
                return duration
        except Exception:
            pass

    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        probe_cmd = [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(source),
        ]
        try:
            proc = subprocess.run(probe_cmd, capture_output=True, text=True, check=False)
        except Exception:
            proc = None
        if proc and proc.returncode == 0:
            raw = (proc.stdout or "").strip()
            if raw:
                try:
                    duration = float(raw)
                    if duration > 0:
                        return duration
                except ValueError:
                    pass

    if _is_audio_path(source):
        try:
            import librosa

            duration = float(librosa.get_duration(path=str(source)))
            if duration > 0:
                return duration
        except Exception:
            pass

    return None


def _resolve_clip_window(src_path: str, clip_start: float | None, clip_end: float | None) -> Tuple[float, float | None, float | None, bool]:
    total_duration = _probe_media_duration(src_path)
    start = max(0.0, float(clip_start or 0.0))
    end_input = float(clip_end or 0.0)

    if total_duration is not None:
        start = min(start, total_duration)

    end: float | None = None
    if end_input > 0:
        end = end_input
    elif total_duration is not None:
        end = total_duration

    if total_duration is not None and end is not None:
        end = min(end, total_duration)

    if end is not None and end <= start + 1e-3:
        raise ValueError("clip end must be greater than clip start")

    use_clip = start > 1e-3
    if end is not None:
        if total_duration is None:
            use_clip = True
        elif end < total_duration - 1e-3:
            use_clip = True

    return start, end, total_duration, use_clip


def _same_optional_float(left, right, tol: float = 1e-3) -> bool:
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    try:
        return abs(float(left) - float(right)) <= tol
    except Exception:
        return False


def _coerce_media_path(file_obj):
    if file_obj is None:
        return None
    if isinstance(file_obj, str):
        return file_obj
    if isinstance(file_obj, dict):
        for key in ("path", "name"):
            value = file_obj.get(key)
            if isinstance(value, str) and value:
                return value
        return None
    if isinstance(file_obj, list) and file_obj:
        return _coerce_media_path(file_obj[0])
    return None


def _to_gradio_audio(wav, sr):
    import numpy as np

    return int(sr), np.asarray(wav, dtype=np.float32)


def _extract_voice_reference(
    src_path: str,
    top_db: float,
    max_seconds: float,
    clip_start: float = 0.0,
    clip_end: float = 0.0,
):
    import librosa
    import numpy as np
    import soundfile as sf

    if not _ffmpeg_in_path():
        raise RuntimeError("ffmpeg not found in PATH; install ffmpeg to use Reference Media Clone")

    source = Path(src_path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"reference media not found: {source}")
    if source.suffix.lower() not in SUPPORTED_MEDIA_EXTENSIONS:
        raise ValueError(
            f"unsupported extension: {source.suffix or '(none)'}; "
            f"supported: {', '.join(SUPPORTED_MEDIA_EXTENSIONS)}"
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="qwen_tts_ref_"))
    raw_wav = tmp_dir / "raw.wav"
    speech_wav = tmp_dir / "speech.wav"
    applied_clip_start, applied_clip_end, _total_duration, use_clip = _resolve_clip_window(
        str(source),
        clip_start,
        clip_end,
    )

    decode_cmd = ["ffmpeg", "-y"]
    if use_clip and applied_clip_start > 0:
        decode_cmd.extend(["-ss", f"{applied_clip_start:.3f}"])
    decode_cmd.extend(["-i", str(source)])
    if use_clip and applied_clip_end is not None:
        decode_cmd.extend(["-t", f"{applied_clip_end - applied_clip_start:.3f}"])
    decode_cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-f",
            "wav",
            str(raw_wav),
        ]
    )
    try:
        proc = subprocess.run(decode_cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg not found in PATH; install ffmpeg to use Reference Media Clone") from exc
    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        raise RuntimeError(f"ffmpeg decode failed: {err[-400:] if err else 'unknown'}")

    wav, sr = librosa.load(str(raw_wav), sr=24000, mono=True)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size == 0:
        raise ValueError("no audio extracted from media")

    max_len = int(max(1.0, float(max_seconds)) * sr)
    intervals = librosa.effects.split(wav, top_db=float(top_db))
    chunks = []
    total = 0
    min_seg = int(0.12 * sr)
    gap = np.zeros(int(0.03 * sr), dtype=np.float32)
    for start, end in intervals:
        seg = wav[start:end]
        if seg.size < min_seg:
            continue
        remain = max_len - total
        if remain <= 0:
            break
        seg = seg[:remain]
        chunks.append(seg)
        total += seg.size

    if chunks:
        out = chunks[0]
        for seg in chunks[1:]:
            out = np.concatenate([out, gap, seg], axis=0)
    else:
        trimmed, _ = librosa.effects.trim(wav, top_db=float(top_db))
        out = trimmed if trimmed.size else wav
        out = out[:max_len]

    if out.size == 0:
        raise ValueError("failed to keep speech-like audio from media")

    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out = out / peak * 0.95

    sf.write(str(speech_wav), out, sr, subtype="PCM_16")
    clip_label = "full media"
    if use_clip:
        clip_end_label = f"{applied_clip_end:.2f}s" if applied_clip_end is not None else "end"
        clip_label = f"{applied_clip_start:.2f}s to {clip_end_label}"
    status = f"reference prepared: {source.name}, selected={clip_label}, duration={out.size / sr:.2f}s"
    return str(speech_wav), _to_gradio_audio(out, sr), status, applied_clip_start, applied_clip_end


def _import_demo_module():
    capture = io.StringIO()
    with redirect_stdout(capture), redirect_stderr(capture):
        import gradio as gr  # type: ignore
        import qwen_tts.cli.demo as qwen_demo  # type: ignore

    _print_filtered_output(capture.getvalue())
    return qwen_demo, gr


def _resolve_upstream_options(qwen_demo, checkpoint: str, passthrough: List[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    upstream_parser = qwen_demo.build_parser()
    upstream_args, _unknown = upstream_parser.parse_known_args([checkpoint, *passthrough])
    gen_kwargs_default = qwen_demo._collect_gen_kwargs(upstream_args)

    launch_kwargs: Dict[str, Any] = {
        "ssl_verify": True if getattr(upstream_args, "ssl_verify", True) else False,
    }
    ssl_certfile = getattr(upstream_args, "ssl_certfile", None)
    ssl_keyfile = getattr(upstream_args, "ssl_keyfile", None)
    if ssl_certfile is not None:
        launch_kwargs["ssl_certfile"] = ssl_certfile
    if ssl_keyfile is not None:
        launch_kwargs["ssl_keyfile"] = ssl_keyfile
    return gen_kwargs_default, launch_kwargs


def _launch_enhanced_demo(
    args: argparse.Namespace,
    passthrough: List[str],
    port: int,
    resolved_device: str,
    resolved_dtype: str,
    resolved_flash: bool,
) -> int:
    qwen_demo, gr = _import_demo_module()
    gen_kwargs_default, extra_launch_kwargs = _resolve_upstream_options(
        qwen_demo,
        args.checkpoint,
        passthrough,
    )

    torch_dtype = qwen_demo._dtype_from_str(resolved_dtype)
    attn_impl = "flash_attention_2" if resolved_flash else None
    tts = qwen_demo.Qwen3TTSModel.from_pretrained(
        args.checkpoint,
        device_map=resolved_device,
        dtype=torch_dtype,
        attn_implementation=attn_impl,
    )

    demo = qwen_demo.build_demo(tts, args.checkpoint, gen_kwargs_default)
    clone_model_holder = {"model": None}
    clone_lang_map = {label: ("Auto" if label == "Auto" else label.lower()) for label in DEFAULT_CLONE_LANGS}
    ffmpeg_available = _ffmpeg_in_path()

    def get_clone_model():
        if clone_model_holder["model"] is not None:
            return clone_model_holder["model"]
        clone_model_holder["model"] = qwen_demo.Qwen3TTSModel.from_pretrained(
            args.clone_checkpoint,
            device_map=resolved_device,
            dtype=torch_dtype,
            attn_implementation=attn_impl,
        )
        return clone_model_holder["model"]

    with demo:
        gr.Markdown("---")
        with gr.Tab("Reference Media Clone"):
            if not ffmpeg_available:
                gr.Markdown(
                    "Reference Media Clone requires `ffmpeg` in PATH. Basic TTS tabs still work without it."
                )
            gr.Markdown(
                "Preview the uploaded audio/video below, then set clip start/end seconds to choose the segment used as the reference."
            )
            ref_state = gr.State({})
            with gr.Row():
                with gr.Column(scale=2):
                    media_file = gr.File(
                        label="Reference media (drag mp3/mp4/audio/video)",
                        file_types=SUPPORTED_MEDIA_EXTENSIONS,
                        type="filepath",
                    )
                    uploaded_audio = gr.Audio(
                        type="filepath",
                        label="Uploaded audio preview",
                        visible=False,
                    )
                    uploaded_video = gr.Video(
                        label="Uploaded video preview",
                        visible=False,
                    )
                    media_info = gr.Textbox(lines=3, label="Uploaded media info")
                    clip_start = gr.Number(value=0.0, precision=3, label="Clip start (seconds)")
                    clip_end = gr.Number(
                        value=0.0,
                        precision=3,
                        label="Clip end (seconds, 0 = end of file)",
                    )
                    top_db = gr.Slider(15, 45, value=args.extract_top_db, step=1, label="Speech split top_db")
                    max_seconds = gr.Slider(3, 30, value=args.extract_max_seconds, step=1, label="Max reference seconds")
                    prepare_btn = gr.Button("Extract reference voice", interactive=ffmpeg_available)
                    preview_audio = gr.Audio(type="numpy", label="Extracted reference preview")
                    prepare_status = gr.Textbox(lines=4, label="Reference status")
                with gr.Column(scale=3):
                    target_text = gr.Textbox(lines=5, label="Target text")
                    clone_lang = gr.Dropdown(choices=DEFAULT_CLONE_LANGS, value="Auto", label="Language")
                    xvec_only = gr.Checkbox(
                        value=True,
                        label="x-vector only (no reference transcript required)",
                    )
                    ref_text = gr.Textbox(
                        lines=2,
                        label="Reference transcript (required when x-vector only is off)",
                    )
                    synth_btn = gr.Button(
                        "Synthesize with reference",
                        variant="primary",
                        interactive=ffmpeg_available,
                    )
                    clone_audio = gr.Audio(type="numpy", label="Output audio")
                    clone_status = gr.Textbox(lines=4, label="Clone status")

            def load_media_preview(media):
                try:
                    media_path = _coerce_media_path(media)
                    if not media_path:
                        return (
                            gr.update(value=None, visible=False),
                            gr.update(value=None, visible=False),
                            "",
                            0.0,
                            0.0,
                            {},
                            None,
                            "",
                            None,
                            "",
                        )
                    resolved = str(Path(media_path).expanduser().resolve())
                    duration = _probe_media_duration(resolved)
                    media_kind = "video" if _is_video_path(resolved) else "audio"
                    info_lines = [
                        f"file: {Path(resolved).name}",
                        f"type: {media_kind}",
                        (
                            f"duration: {duration:.2f}s"
                            if duration is not None
                            else "duration: unavailable"
                        ),
                    ]
                    return (
                        gr.update(value=(resolved if _is_audio_path(resolved) else None), visible=_is_audio_path(resolved)),
                        gr.update(value=(resolved if _is_video_path(resolved) else None), visible=_is_video_path(resolved)),
                        "\n".join(info_lines),
                        0.0,
                        round(duration, 3) if duration is not None else 0.0,
                        {},
                        None,
                        "",
                        None,
                        "",
                    )
                except Exception as exc:
                    return (
                        gr.update(value=None, visible=False),
                        gr.update(value=None, visible=False),
                        f"{type(exc).__name__}: {exc}",
                        0.0,
                        0.0,
                        {},
                        None,
                        "",
                        None,
                        "",
                    )

            def prepare_reference(media, clip_from, clip_to, split_db, keep_seconds):
                try:
                    media_path = _coerce_media_path(media)
                    if not media_path:
                        return None, {}, "please upload a media file first"
                    processed_path, preview, status, applied_start, applied_end = _extract_voice_reference(
                        media_path,
                        top_db=split_db,
                        max_seconds=keep_seconds,
                        clip_start=clip_from,
                        clip_end=clip_to,
                    )
                    state = {
                        "source": str(Path(media_path).expanduser().resolve()),
                        "processed": processed_path,
                        "clip_start": applied_start,
                        "clip_end": applied_end,
                        "top_db": float(split_db),
                        "max_seconds": float(keep_seconds),
                    }
                    return preview, state, status
                except Exception as exc:
                    return None, {}, f"{type(exc).__name__}: {exc}"

            def run_reference_clone(
                media,
                state,
                text,
                lang_disp,
                use_xvec_only,
                transcript,
                clip_from,
                clip_to,
                split_db,
                keep_seconds,
            ):
                try:
                    if not text or not text.strip():
                        return None, "target text is required"
                    media_path = _coerce_media_path(media)
                    if not media_path:
                        return None, "reference media file is required"

                    normalized_source = str(Path(media_path).expanduser().resolve())
                    resolved_clip_start, resolved_clip_end, _duration, _use_clip = _resolve_clip_window(
                        normalized_source,
                        clip_from,
                        clip_to,
                    )
                    processed_path = ""
                    if (
                        isinstance(state, dict)
                        and state.get("source") == normalized_source
                        and _same_optional_float(state.get("clip_start"), resolved_clip_start)
                        and _same_optional_float(state.get("clip_end"), resolved_clip_end)
                        and _same_optional_float(state.get("top_db"), split_db)
                        and _same_optional_float(state.get("max_seconds"), keep_seconds)
                    ):
                        cached = state.get("processed", "")
                        if cached and Path(str(cached)).exists():
                            processed_path = str(cached)
                    if not processed_path:
                        processed_path, _, _status, _applied_start, _applied_end = _extract_voice_reference(
                            media_path,
                            top_db=split_db,
                            max_seconds=keep_seconds,
                            clip_start=clip_from,
                            clip_end=clip_to,
                        )

                    transcript_text = (transcript or "").strip()
                    if not use_xvec_only and not transcript_text:
                        return None, "reference transcript is required when x-vector only is off"

                    clone_tts = get_clone_model()
                    model_kind = getattr(clone_tts.model, "tts_model_type", "")
                    if model_kind != "base":
                        return None, (
                            f"clone model must be base, but got '{model_kind}'. "
                            "Please set --clone-checkpoint to a Qwen3-TTS Base model."
                        )

                    lang = clone_lang_map.get(lang_disp, "Auto")
                    supported = set(clone_tts.get_supported_languages() or [])
                    if lang != "Auto" and supported and lang.lower() not in {x.lower() for x in supported}:
                        lang = "Auto"

                    wavs, sr = clone_tts.generate_voice_clone(
                        text=text.strip(),
                        language=lang,
                        ref_audio=processed_path,
                        ref_text=(None if use_xvec_only else transcript_text),
                        x_vector_only_mode=bool(use_xvec_only),
                        non_streaming_mode=True,
                    )
                    return _to_gradio_audio(wavs[0], sr), f"finished, language={lang}"
                except Exception as exc:
                    return None, f"{type(exc).__name__}: {exc}"

            media_file.change(
                fn=load_media_preview,
                inputs=[media_file],
                outputs=[
                    uploaded_audio,
                    uploaded_video,
                    media_info,
                    clip_start,
                    clip_end,
                    ref_state,
                    preview_audio,
                    prepare_status,
                    clone_audio,
                    clone_status,
                ],
                api_name="load_reference_media_preview",
            )
            prepare_btn.click(
                fn=prepare_reference,
                inputs=[media_file, clip_start, clip_end, top_db, max_seconds],
                outputs=[preview_audio, ref_state, prepare_status],
                api_name="prepare_reference_media",
            )
            synth_btn.click(
                fn=run_reference_clone,
                inputs=[
                    media_file,
                    ref_state,
                    target_text,
                    clone_lang,
                    xvec_only,
                    ref_text,
                    clip_start,
                    clip_end,
                    top_db,
                    max_seconds,
                ],
                outputs=[clone_audio, clone_status],
                api_name="run_reference_clone",
            )

    demo.queue(default_concurrency_limit=int(args.concurrency)).launch(
        server_name=args.host,
        server_port=port,
        share=args.share,
        **extra_launch_kwargs,
    )
    return 0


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
    print(f"[qwen-tts] clone checkpoint: {args.clone_checkpoint}")
    print(f"[qwen-tts] runtime: device={resolved_device}, dtype={resolved_dtype}, flash_attn={resolved_flash}")
    print(f"[qwen-tts] web UI: http://127.0.0.1:{port}")
    if args.host in {"0.0.0.0", "::"}:
        print(f"[qwen-tts] LAN URL: http://{lan_ip}:{port}")
    print("[qwen-tts] Starting web UI...")

    if args.dry_run:
        cmd = ["python", "launch_webui.py", *demo_argv, "--clone-checkpoint", args.clone_checkpoint]
        print("[qwen-tts] Dry run command:")
        print(shlex.join(cmd))
        return 0

    return int(
        _launch_enhanced_demo(
            args=args,
            passthrough=passthrough,
            port=port,
            resolved_device=resolved_device,
            resolved_dtype=resolved_dtype,
            resolved_flash=resolved_flash,
        )
        or 0
    )


if __name__ == "__main__":
    raise SystemExit(main())


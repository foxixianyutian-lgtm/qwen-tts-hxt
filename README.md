# Qwen3 TTS Web UI

Local Qwen3-TTS project with:
- one-command setup + launch
- auto dependency install in `.venv`
- automatic free local-network port selection
- LAN-accessible Gradio web UI

## Default model

This project defaults to:

`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`

You can override with `--checkpoint`.

## Quick start (Windows)

```powershell
cd "e:\AI\Qwen3 tts"
.\scripts\run.ps1
```

Or double-click / run:

```bat
run.bat
```

If PowerShell blocks scripts, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Quick start (Linux/macOS)

```bash
bash scripts/run.sh
```

## What happens automatically

1. Creates `.venv` if missing.
2. Installs torch runtime first:
   - NVIDIA GPU detected: CUDA build (`cu128`)
   - no NVIDIA GPU: CPU/default build
3. Installs/updates dependencies from `requirements.txt`.
4. Picks a free port automatically (default scan range: `7860-7999`).
5. Starts an enhanced `qwen-tts` Gradio demo.
6. Prints both local and LAN URLs.

## Run options

Examples:

```powershell
# choose a different model
.\scripts\run.ps1 --checkpoint Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice

# force CPU
.\scripts\run.ps1 --device cpu --no-flash-attn

# set a fixed port
.\scripts\run.ps1 --port 8000

# show resolved command without launching
.\scripts\run.ps1 --dry-run
```

You can also pass generation args supported by upstream demo, for example:

```powershell
.\scripts\run.ps1 --temperature 0.8 --top-p 0.95
```

## Environment variables

- `QWEN_TTS_MODEL`: default model id/path
- `QWEN_TTS_CLONE_MODEL`: checkpoint used by the Reference Media Clone tab
- `QWEN_TTS_HOST`: bind host (default `0.0.0.0`)
- `QWEN_TTS_PORT`: preferred single port (used if free)
- `QWEN_TTS_PORT_START`: auto range start (default `7860`)
- `QWEN_TTS_PORT_END`: auto range end (default `7999`)
- `QWEN_TTS_CONCURRENCY`: Gradio queue concurrency (default `4`)
- `QWEN_TTS_TORCH_FLAVOR`:
  - Windows `setup.ps1`: `cu128`, `cpu`, `skip`
  - Linux/macOS `setup.sh`: `auto`, `cu128`, `cpu`, `default`, `skip`

## Notes

- First launch downloads model weights from Hugging Face, so initial startup is slower.
- If `flash-attn` is not installed, inference still works (slower). This project auto-disables flash-attn unless the package exists.
- The Reference Media Clone tab can preview uploaded audio/video and lets you set clip start/end seconds before extracting the reference segment.
- The Reference Media Clone tab requires `ffmpeg` on `PATH`. The rest of the UI can still run without it.
- On Windows, missing `sox.exe` can cause startup noise. Install once:
  `winget install --id ChrisBagwell.SoX -e --accept-source-agreements --accept-package-agreements`

## Clone and run on another device

```bash
git clone https://github.com/foxixianyutian-lgtm/qwen-tts-hxt.git
cd qwen-tts-hxt
# Windows:
powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1
# Linux/macOS:
bash scripts/run.sh
```

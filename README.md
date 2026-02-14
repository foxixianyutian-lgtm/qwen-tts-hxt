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
2. Installs/updates dependencies from `requirements.txt`.
3. Picks a free port automatically (default scan range: `7860-7999`).
4. Starts the official `qwen-tts` Gradio demo.
5. Prints both local and LAN URLs.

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
- `QWEN_TTS_HOST`: bind host (default `0.0.0.0`)
- `QWEN_TTS_PORT`: preferred single port (used if free)
- `QWEN_TTS_PORT_START`: auto range start (default `7860`)
- `QWEN_TTS_PORT_END`: auto range end (default `7999`)
- `QWEN_TTS_CONCURRENCY`: Gradio queue concurrency (default `4`)

## Notes

- First launch downloads model weights from Hugging Face, so initial startup is slower.
- On Windows, upstream `qwen-tts` may warn if the system `sox` binary is missing.
  The default 12Hz model path works, but you can install SoX for full compatibility:
  `winget install --id ChrisBagwell.SoX -e`

## Clone and run on another device

```bash
git clone https://github.com/foxixianyutian-lgtm/qwen-tts-hxt.git
cd qwen-tts-hxt
# Windows:
powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1
# Linux/macOS:
bash scripts/run.sh
```

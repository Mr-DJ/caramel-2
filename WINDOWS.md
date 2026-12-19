# Caramel-2 on Windows with an NVIDIA GPU (PyTorch port)

Upstream Caramel-2 runs on Apple Silicon with MLX. On Windows the `mlx` wheel installs
but fails at import time with `ImportError: DLL load failed while importing core`
(and there is no `mlx[cuda]` Windows wheel), so this fork adds a PyTorch port:

- **`caramel_torch.py`** — a PyTorch reimplementation of `caramel.py` that loads the
  original safetensors weights unchanged and runs on an NVIDIA GPU (CUDA, bf16 model,
  fp32 vocoder) or CPU.
- **`web.py`** — updated to use the PyTorch engine (`caramel_torch.py`), with
  background jobs, live progress, a Cancel button, soft long-text guidance, and
  HTTP Range streaming for audio playback.
- **`caramel.py`** — the original MLX implementation is untouched for Apple Silicon.

Tested on Windows 11 with Python 3.12, an NVIDIA GeForce RTX 4070 Laptop GPU (8 GB,
CUDA 13.0 build of PyTorch), and ffmpeg 8.1.

## Requirements

- Windows 10/11
- NVIDIA GPU with a recent driver (an RTX 4070 Laptop GPU used ~2.5 GB VRAM peak).
  CPU-only works via `CARAMEL_DEVICE=cpu`, but generation is extremely slow.
- ~4 GB free disk space (weights are ~2.4 GB)
- [git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/), and
  [ffmpeg](https://ffmpeg.org/) on `PATH`
  - `winget install Git.Git`
  - `winget install astral-sh.uv`
  - `winget install Gyan.FFmpeg`
  - Reopen PowerShell after installing so `PATH` is refreshed.
- Python 3.12 is fetched automatically by `uv` (`uv venv --python 3.12`).

`ffmpeg` is used for the Opus voice-conditioning pass in mastering. Without it,
audio still generates, but sounds slightly different (this matches upstream behavior).

## Automated setup (recommended)

From the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
```

The script:

1. Checks for `git`, `uv` and `ffmpeg` (warns if `ffmpeg` is missing).
2. Creates `.venv` with Python 3.12 (or reuses an existing one).
3. Installs `requirements.txt`, then removes `mlx`.
4. Installs `torch` with `--torch-backend=auto` (picks the right CUDA wheel for
   your NVIDIA driver) and `safetensors`.
5. Downloads the six model files from `naklecha/caramel-2` into `weights\`
   (skipped with `-SkipWeights`).
6. Prints the PyTorch/CUDA check and generates `generations\hello.wav`
   (skipped with `-SkipSmokeTest`).

## Manual setup

```powershell
git clone https://github.com/Mr-DJ/caramel-2.git
cd caramel-2

uv venv --python 3.12 .venv

# Upstream requirements (mlx is installed too, but unusable on Windows)
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv pip uninstall --python .venv\Scripts\python.exe mlx

# PyTorch port dependencies
uv pip install --python .venv\Scripts\python.exe torch --torch-backend=auto
uv pip install --python .venv\Scripts\python.exe safetensors

# Download the model (~2.4 GB)
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='naklecha/caramel-2', allow_patterns=['config.json','tokenizer.json','model.safetensors','vocoder.safetensors','voices.safetensors'], local_dir='weights')"
```

Check the GPU:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Use it

The CLI options are the same as upstream (`--voice`, `--tone`, `--schedule`,
`--seed`, `--steps`, `-o`), plus:

- `--best-of 1..8` — number of takes to generate and auto-select from (default 4;
  5–8 run in an extra parallel batch and are slower).
- `--all-takes` — also save every candidate (`name_take1.wav`, ...) so you can pick
  one by ear.
- `--max-seconds` — optional safety cap on generated audio length per take.

```powershell
# one line of speech
.\.venv\Scripts\python.exe caramel_torch.py -o hello.wav "Hey, um... I'm Caramel. This is actually my voice."

# male voice, happy tone, single fastest take
.\.venv\Scripts\python.exe caramel_torch.py --voice caramel-2-male --tone happy --best-of 1 -o line.wav "Wait, hold on... you actually got the apartment?"

# save all four takes for auditioning
.\.venv\Scripts\python.exe caramel_torch.py --all-takes -o take.wav "I can't believe you remembered."
```

WAV files are written to `generations\`.

### Web page

```powershell
.\.venv\Scripts\python.exe web.py
```

Open <http://127.0.0.1:7860> and type your text, pick a voice and tone, and press
Generate. Generation runs in a background job with live progress and a Cancel
button; reloading the page reconnects to a running job.

### Python

```python
from caramel_torch import CaramelEngine

engine = CaramelEngine()
path, seconds, took = engine.generate(
    "Honestly, you can make me say anything.",
    voice="caramel-2-female",
    style="happy",
)
```

Force CPU with `CARAMEL_DEVICE=cpu` in the environment (very slow).

## Prompting and quality tips

See [PROMPTING.md](PROMPTING.md). Short version: keep each generation to 1–3
sentences, write hesitations/stutters the way people say them (`um,`, `I... I`),
use `<p:200>`/`<p:500>`/`<p:900>` pause hints, pick a tone, spell out numbers,
and audition takes with `--all-takes` or a different `--seed`. The model is
English-only.

## Troubleshooting

- **`ImportError: DLL load failed while importing core`** — you're running the
  upstream MLX `caramel.py`. Use `caramel_torch.py` on Windows (or run
  `setup_windows.ps1`, which removes `mlx`).
- **`torch.cuda.is_available()` is `False`** — update your NVIDIA driver, then
  reinstall PyTorch with `uv pip install --python .venv\Scripts\python.exe --reinstall-package torch torch --torch-backend=auto`.
- **Audio sounds different / ffmpeg warning** — install ffmpeg and make sure
  `ffmpeg -version` works in a new PowerShell window.
- **Long text takes a long time** — generation time scales with audio length and
  the number of takes. Split long passages into separate 1–3 sentence lines for
  better quality and faster iteration. The web page shows a soft-worded note
  (but does not block) for long lines and lets you cancel running jobs.
- **Port 7860 in use** — run `web.py --port 7861`.

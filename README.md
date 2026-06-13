# Cognysis Backend (Fixed for Render)

## What Changed (Fixes Build Error)

| Problem | Fix |
|---------|-----|
| Python 3.14 incompatible | `render.yaml` forces Python 3.11 |
| `openai-whisper` build fails | Switched to `faster-whisper` (pre-built wheels, no ffmpeg) |
| `pkg_resources` missing | Added `setuptools>=70.0.0` and `wheel` first in requirements |

## Deploy Steps

1. Copy `cognysis_model.pkl` into this folder
2. Push to GitHub
3. Deploy to Render.com
4. Set env vars: `BASE_URL`, `FRONTEND_URL`

# Cognysis Backend (Docker)

## Why Docker?

Render's Python runtime does not include `ffmpeg` or `libsndfile` system libraries. The Dockerfile installs them via `apt-get`, ensuring all audio packages build correctly.

## Files

| File | Purpose |
|------|---------|
| `Dockerfile` | Builds the container with ffmpeg + Python 3.11 |
| `requirements.txt` | Python packages (setuptools first) |
| `render.yaml` | Tells Render to use Docker runtime |
| `main.py` | The API (faster-whisper, no ffmpeg binary needed at runtime) |

## Deploy to Render

1. Copy `cognysis_model.pkl` into this folder
2. Push to GitHub
3. On Render: **New +** → **Web Service** → **Docker** runtime
4. Select your repo
5. Deploy

## Environment Variables

| Key | Value |
|-----|-------|
| `BASE_URL` | `https://cognysis-api.onrender.com` |
| `FRONTEND_URL` | `https://cognysis-dashboard.vercel.app` |
| `TWILIO_SID` | (optional) |
| `TWILIO_TOKEN` | (optional) |
| `TWILIO_PHONE` | (optional) |

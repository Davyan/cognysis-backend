# Cognysis API (Backend)

FastAPI backend for Cognysis dementia screening tool.

## Deploy to Render.com

1. Push this folder to a GitHub repo
2. Go to [render.com](https://render.com) → New Web Service
3. Connect your GitHub repo
4. Settings:
   - **Runtime**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port 10000`
   - **Plan**: Free
5. Add Environment Variables:
   - `TWILIO_SID` (optional, for live calls)
   - `TWILIO_TOKEN` (optional)
   - `TWILIO_PHONE` (optional)
   - `BASE_URL` (your Render URL, e.g. `https://cognysis-api.onrender.com`)
   - `FRONTEND_URL` (your Vercel URL, e.g. `https://cognysis.vercel.app`)

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/screen` | POST | Upload audio file |
| `/patients` | POST | Create patient |
| `/patients` | GET | List patients |
| `/screenings` | POST | Save screening |
| `/screenings` | GET | List screenings |
| `/screenings/{id}` | GET | Get screening details |
| `/twilio/incoming` | POST | Twilio webhook (incoming calls) |
| `/twilio/recording` | POST | Twilio webhook (recording finished) |
| `/twilio/call` | GET | Trigger outbound call |

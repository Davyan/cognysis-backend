# ───────────────────────────────────────────────────────────
#  COGNYSIS API — Hugging Face Spaces Deployment
#  Downloads model from HF Hub if not present locally
# ───────────────────────────────────────────────────────────

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Request, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from datetime import datetime
from pathlib import Path
import shutil
import librosa
import noisereduce as nr
import soundfile as sf
import numpy as np
import json
import joblib
import shap
import requests
import os
import logging

from faster_whisper import WhisperModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── ENVIRONMENT ───────────────────────────────────────────
TWILIO_SID = os.environ.get("TWILIO_SID", "")
TWILIO_TOKEN = os.environ.get("TWILIO_TOKEN", "")
TWILIO_PHONE = os.environ.get("TWILIO_PHONE", "")
BASE_URL = os.environ.get("BASE_URL", "")
FRONTEND_URL = os.environ.get("FRONTEND_URL", "*")

# ─── DATABASE ──────────────────────────────────────────────
SQLALCHEMY_DATABASE_URL = "sqlite:///./cognysis.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Patient(Base):
    __tablename__ = "patients"
    id = Column(Integer, primary_key=True, index=True)
    first_name = Column(String)
    last_name = Column(String)
    age = Column(Integer)
    sex = Column(String)
    education = Column(Integer)
    language = Column(String)
    phone = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)

class Screening(Base):
    __tablename__ = "screenings"
    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, index=True)
    patient_name = Column(String)
    filename = Column(String)
    source = Column(String, default="upload")
    risk_score = Column(Float)
    risk_level = Column(String)
    features_json = Column(Text)
    shap_json = Column(Text)
    explanation_json = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ─── FASTAPI ───────────────────────────────────────────────
app = FastAPI(title="Cognysis API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL] if FRONTEND_URL != "*" else ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── FOLDERS ───────────────────────────────────────────────
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
FEATURES_DIR = Path("data/features")
for d in [RAW_DIR, PROCESSED_DIR, FEATURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── DOWNLOAD MODEL FROM HF HUB IF NOT PRESENT ─────────────
MODEL_PATH = "cognysis_model.pkl"
MODEL_URL = os.environ.get(
    "MODEL_URL",
    "https://huggingface.co/davyanh/cognysis_model/resolve/main/cognysis_model.pkl"
)

if not os.path.exists(MODEL_PATH):
    logger.info("Downloading model from HF Hub...")
    try:
        r = requests.get(MODEL_URL, timeout=120)
        r.raise_for_status()
        with open(MODEL_PATH, "wb") as f:
            f.write(r.content)
        logger.info(f"Model downloaded: {os.path.getsize(MODEL_PATH)} bytes")
    except Exception as e:
        logger.error(f"Model download failed: {e}")
        raise RuntimeError(f"Could not download model: {e}")

# ─── LOAD MODELS ─────────────────────────────────────────
logger.info("Loading Whisper (faster-whisper)...")
whisper_model = WhisperModel("base", device="cpu", compute_type="float32")
logger.info("Whisper ready")

logger.info("Loading risk model...")
risk_model = joblib.load(MODEL_PATH)
logger.info("M4 loaded")

logger.info("Loading SHAP...")
shap_explainer = shap.TreeExplainer(risk_model)
logger.info("M5 loaded")

FEATURE_NAMES = ["speech_rate_wpm", "pause_ratio", "pitch_std_hz", "short_utterance_count", "duration_seconds"]

# ═══════════════════════════════════════════════════════════
#  HEALTH CHECK
# ═══════════════════════════════════════════════════════════
@app.get("/")
def home():
    return {
        "name": "Cognysis API",
        "version": "1.0.0",
        "modules": ["M1","M2","M3","M4","M5","M6","M7","M8"],
        "twilio_configured": bool(TWILIO_SID),
        "base_url": BASE_URL
    }

@app.get("/health")
def health():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}

# ═══════════════════════════════════════════════════════════
#  PATIENTS
# ═══════════════════════════════════════════════════════════
@app.post("/patients")
def create_patient(
    first_name: str, last_name: str, age: int = 0, sex: str = "",
    education: int = 0, language: str = "", phone: str = "",
    db: Session = Depends(get_db)
):
    p = Patient(first_name=first_name, last_name=last_name, age=age, sex=sex,
                education=education, language=language, phone=phone)
    db.add(p)
    db.commit()
    db.refresh(p)
    return {"id": p.id, "name": f"{first_name} {last_name}", "phone": phone}

@app.get("/patients")
def list_patients(db: Session = Depends(get_db)):
    return db.query(Patient).order_by(Patient.created_at.desc()).limit(50).all()

# ═══════════════════════════════════════════════════════════
#  SCREENINGS
# ═══════════════════════════════════════════════════════════
@app.post("/screenings")
def save_screening(
    patient_id: int, patient_name: str, filename: str,
    risk_score: float, risk_level: str,
    features_json: str, shap_json: str, explanation_json: str,
    source: str = "upload", db: Session = Depends(get_db)
):
    s = Screening(patient_id=patient_id, patient_name=patient_name, filename=filename,
                  source=source, risk_score=risk_score, risk_level=risk_level,
                  features_json=features_json, shap_json=shap_json, explanation_json=explanation_json)
    db.add(s)
    db.commit()
    db.refresh(s)
    return {"id": s.id, "saved": True}

@app.get("/screenings")
def list_screenings(db: Session = Depends(get_db)):
    rows = db.query(Screening).order_by(Screening.created_at.desc()).limit(50).all()
    return [{"id": r.id, "patient_name": r.patient_name, "risk_score": r.risk_score,
             "risk_level": r.risk_level, "source": r.source,
             "created_at": r.created_at.isoformat()} for r in rows]

@app.get("/screenings/{screening_id}")
def get_screening(screening_id: int, db: Session = Depends(get_db)):
    r = db.query(Screening).filter(Screening.id == screening_id).first()
    if not r:
        raise HTTPException(status_code=404, detail="Not found")
    return {
        "id": r.id, "patient_name": r.patient_name, "filename": r.filename,
        "source": r.source, "risk_score": r.risk_score, "risk_level": r.risk_level,
        "features": json.loads(r.features_json), "shap": json.loads(r.shap_json),
        "explanation": json.loads(r.explanation_json), "created_at": r.created_at.isoformat()
    }

# ═══════════════════════════════════════════════════════════
#  M1: FILE UPLOAD
# ═══════════════════════════════════════════════════════════
@app.post("/screen")
async def full_screen(file: UploadFile = File(...)):
    if not file.content_type.startswith("audio/"):
        raise HTTPException(status_code=400, detail="Upload an audio file.")
    
    raw_path = RAW_DIR / file.filename
    with open(raw_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    processed_path = clean_audio(raw_path)
    features = extract_all_features(processed_path)
    prediction = predict_and_explain(features)
    
    return {"filename": file.filename, "features": features, "prediction": prediction, "status": "screened"}

# ═══════════════════════════════════════════════════════════
#  M8: TWILIO LIVE CALLS
# ═══════════════════════════════════════════════════════════
@app.post("/twilio/incoming")
def twilio_incoming():
    from twilio.twiml.voice_response import VoiceResponse
    
    resp = VoiceResponse()
    resp.say(
        "Hello, this is Cognysis, your cognitive health screening assistant. "
        "Please describe your day yesterday, from when you woke up to when you went to bed. "
        "Speak naturally for about one minute. Press hash when finished.",
        voice="alice"
    )
    resp.record(
        action=f"{BASE_URL}/twilio/recording",
        method="POST",
        finish_on_key="#",
        max_length=120,
        play_beep=True
    )
    return PlainTextResponse(str(resp), media_type="application/xml")

@app.post("/twilio/recording")
async def twilio_recording(
    RecordingUrl: str = Form(...),
    From: str = Form(default="unknown"),
    CallSid: str = Form(default=""),
    db: Session = Depends(get_db)
):
    logger.info(f"Recording from {From}: {RecordingUrl}")
    
    try:
        auth = (TWILIO_SID, TWILIO_TOKEN) if TWILIO_SID else None
        r = requests.get(RecordingUrl + ".wav", auth=auth, timeout=30)
        r.raise_for_status()
    except Exception as e:
        logger.error(f"Download failed: {e}")
        return PlainTextResponse(
            "<Response><Say>We could not process your recording. Please try again.</Say></Response>",
            media_type="application/xml"
        )
    
    filename = f"twilio_{CallSid}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.wav"
    raw_path = RAW_DIR / filename
    with open(raw_path, "wb") as f:
        f.write(r.content)
    
    processed_path = clean_audio(raw_path)
    features = extract_all_features(processed_path)
    prediction = predict_and_explain(features)
    
    patient_name = f"Phone ({From})"
    s = Screening(
        patient_id=0, patient_name=patient_name, filename=filename,
        source="twilio", risk_score=prediction["risk_score"],
        risk_level=prediction["risk_level"],
        features_json=json.dumps(features),
        shap_json=json.dumps(prediction["shap_breakdown"]),
        explanation_json=json.dumps(prediction["explanation"])
    )
    db.add(s)
    db.commit()
    
    from twilio.twiml.voice_response import VoiceResponse
    resp = VoiceResponse()
    score = int(prediction["risk_score"] * 100)
    level = prediction["risk_level"]
    
    if level == "high":
        resp.say(f"Your screening indicates a high risk score of {score} out of 100. Please contact your doctor for follow-up. Goodbye.", voice="alice")
    elif level == "moderate":
        resp.say(f"Your screening indicates a moderate risk score of {score} out of 100. We recommend scheduling a check-up. Goodbye.", voice="alice")
    else:
        resp.say(f"Your screening indicates a low risk score of {score} out of 100. Continue monitoring your health. Goodbye.", voice="alice")
    
    return PlainTextResponse(str(resp), media_type="application/xml")

@app.post("/twilio/status")
def twilio_status():
    return PlainTextResponse("OK")

@app.get("/twilio/call")
def make_outbound_call(phone_number: str, patient_id: int = 0):
    if not TWILIO_SID:
        raise HTTPException(status_code=500, detail="Twilio not configured")
    
    from twilio.rest import Client
    client = Client(TWILIO_SID, TWILIO_TOKEN)
    
    try:
        call = client.calls.create(
            to=phone_number,
            from_=TWILIO_PHONE,
            url=f"{BASE_URL}/twilio/incoming"
        )
        return {"success": True, "call_sid": call.sid, "status": call.status}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ═══════════════════════════════════════════════════════════
#  CORE PIPELINE (M2–M5)
# ═══════════════════════════════════════════════════════════
def clean_audio(file_path: Path):
    audio, sr = librosa.load(file_path, sr=16000, mono=True)
    cleaned = nr.reduce_noise(y=audio, sr=sr, stationary=True)
    trimmed, _ = librosa.effects.trim(cleaned, top_db=20)
    out = PROCESSED_DIR / f"clean_{file_path.stem}.wav"
    sf.write(out, trimmed, sr)
    return out

def extract_all_features(audio_path: Path):
    return {"acoustic": extract_acoustic(audio_path), "linguistic": extract_linguistic(audio_path)}

def extract_acoustic(audio_path):
    y, sr = librosa.load(audio_path, sr=16000)
    dur = librosa.get_duration(y=y, sr=sr)
    
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfccs_mean = np.mean(mfccs, axis=1).tolist()
    
    f0 = librosa.yin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr)
    voiced = f0[f0 > 0]
    pitch_mean = float(np.mean(voiced)) if len(voiced) > 0 else 0.0
    pitch_std = float(np.std(voiced)) if len(voiced) > 0 else 0.0
    
    frame_len = int(sr * 0.02)
    hop = int(sr * 0.01)
    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop)[0]
    thresh = np.mean(rms) * 0.1
    pause_ratio = float(np.sum(rms < thresh) / len(rms)) if len(rms) > 0 else 0.0
    
    intervals = librosa.effects.split(y, top_db=20)
    short_count = sum(1 for iv in intervals if 0.05 < (iv[1]-iv[0])/sr < 0.35)
    
    return {
        "mfccs_mean": mfccs_mean, "pitch_mean_hz": round(pitch_mean, 1),
        "pitch_std_hz": round(pitch_std, 1), "pause_ratio": round(pause_ratio, 3),
        "short_utterance_count": short_count, "duration_seconds": round(dur, 2)
    }

def extract_linguistic(audio_path):
    segments, info = whisper_model.transcribe(str(audio_path), language="en", beam_size=5)
    text = " ".join([segment.text for segment in segments]).strip()
    words = text.split()
    
    y, sr = librosa.load(audio_path, sr=16000)
    dur = librosa.get_duration(y=y, sr=sr)
    rate = len(words) / (dur / 60.0) if dur > 0 else 0.0
    
    lt = text.lower()
    fillers = ["um", "uh", "erm", "hmm", "ah"]
    fc = sum(lt.count(f) for f in fillers)
    
    return {
        "transcript": text, "word_count": len(words),
        "speech_rate_wpm": round(rate, 1), "filler_count": fc,
        "filler_rate": round(fc / len(words), 3) if words else 0.0,
        "whisper_confidence": round(info.language_probability, 3),
        "note": "Whisper may strip verbal fillers. Use acoustic.short_utterance_count as proxy."
    }

def predict_and_explain(features: dict):
    X = [[
        features["linguistic"]["speech_rate_wpm"],
        features["acoustic"]["pause_ratio"],
        features["acoustic"]["pitch_std_hz"],
        features["acoustic"]["short_utterance_count"],
        features["acoustic"]["duration_seconds"],
    ]]
    
    risk_score = float(risk_model.predict_proba(X)[0][1])
    
    shap_vals = shap_explainer.shap_values(X)
    at_risk_shap = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]
    
    shap_breakdown = []
    for name, val in zip(FEATURE_NAMES, at_risk_shap):
        shap_breakdown.append({
            "feature": name, "impact": round(float(val), 4),
            "direction": "increased" if val > 0 else "decreased",
            "description": f"{name} {'increased' if val > 0 else 'decreased'} risk by {abs(float(val)):.4f}"
        })
    shap_breakdown.sort(key=lambda x: abs(x["impact"]), reverse=True)
    
    explanation = generate_explanation(features, risk_score, shap_breakdown)
    return {"risk_score": round(risk_score, 3), "risk_level": score_to_level(risk_score),
            "shap_breakdown": shap_breakdown, "explanation": explanation}

def score_to_level(score: float):
    if score < 0.3: return "low"
    elif score < 0.7: return "moderate"
    return "high"

def generate_explanation(features, risk_score, shap_breakdown):
    a = features["acoustic"]
    l = features["linguistic"]
    reasons = []
    for driver in shap_breakdown[:3]:
        fname = driver["feature"]
        impact = driver["impact"]
        if fname == "pause_ratio" and impact > 0:
            reasons.append(f"Elevated pause ratio ({a['pause_ratio']}) contributed +{impact:.3f} to risk")
        elif fname == "speech_rate_wpm" and impact > 0:
            reasons.append(f"Slow speech rate ({l['speech_rate_wpm']} WPM) contributed +{impact:.3f} to risk")
        elif fname == "pitch_std_hz" and impact > 0:
            reasons.append(f"Reduced pitch variation ({a['pitch_std_hz']} Hz) contributed +{impact:.3f} to risk")
        elif fname == "short_utterance_count" and impact > 0:
            reasons.append(f"Frequent short utterances ({a['short_utterance_count']}) contributed +{impact:.3f} to risk")
        elif fname == "duration_seconds" and impact > 0:
            reasons.append(f"Extended duration ({a['duration_seconds']}s) contributed +{impact:.3f} to risk")
        elif impact < 0:
            reasons.append(f"{fname} acted as protective factor (-{abs(impact):.3f})")
    if not reasons:
        reasons.append("Speech patterns fall within typical range")
    return {
        "summary": f"Risk score: {round(risk_score, 3)} ({score_to_level(risk_score)}).",
        "key_indicators": reasons,
        "top_shap_driver": shap_breakdown[0]["feature"] if shap_breakdown else "none",
        "clinical_note": "Screening triage tool — not a diagnosis. Elevated scores warrant formal assessment (MoCA/MMSE).",
        "model_note": "Proof-of-concept trained on simulated data with 8% label noise. Requires local validation."
    }
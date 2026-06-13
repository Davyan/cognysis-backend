---
title: Cognysis API
emoji: 🧠
colorFrom: blue
colorTo: cyan
sdk: docker
pinned: false
---

# Cognysis — Dementia Risk Screening API

AI-powered cognitive screening via speech analysis.

## Endpoints

| Endpoint | Description |
|----------|-------------|
| `/` | Health check |
| `/screen` | Upload audio file |
| `/patients` | Create/list patients |
| `/screenings` | Save/list screenings |
| `/twilio/incoming` | Twilio webhook |

## Deployment

Built with FastAPI + Docker + faster-whisper + XGBoost + SHAP.

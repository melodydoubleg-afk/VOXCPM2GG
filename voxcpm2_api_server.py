"""
Khmer Studio Neural TTS API Server for pyVideoTrans & Dubbing
- Powered by high-definition Microsoft Neural Voices:
    - km-KH-PisethNeural (Male Lead / Friend / Supporting Male)
    - km-KH-SreymomNeural (Female Lead / Madam / Supporting Female)
- Custom TTS endpoint: POST /tts and GET /tts
  Accepts: text, voice, rate, language
  Returns: {"code": 0, "msg": "ok", "data": "data:audio/mp3;base64,..."}
- OpenAI-compatible TTS: POST /v1/audio/speech
- Health check: GET /health and GET /
"""

import asyncio
import base64
import io
import os
import subprocess
from pathlib import Path
from typing import Optional
import edge_tts
import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, Form, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="Khmer Studio Neural TTS API",
    description="High-definition Neural TTS Server for pyVideoTrans & Drama Dubbing",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMP_DIR = Path("tmp_tts")
TEMP_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_RATE = 48000

# Voice Mapping
VOICE_MAP = {
    "piseth": "km-KH-PisethNeural",
    "km-kh-pisethneural": "km-KH-PisethNeural",
    "spk0": "km-KH-PisethNeural",
    "male": "km-KH-PisethNeural",
    "alloy": "km-KH-PisethNeural",
    "echo": "km-KH-PisethNeural",
    "onyx": "km-KH-PisethNeural",
    "fable": "km-KH-PisethNeural",
    
    "srey_monm": "km-KH-SreymomNeural",
    "sreymonm": "km-KH-SreymomNeural",
    "sreymom": "km-KH-SreymomNeural",
    "km-kh-sreymomneural": "km-KH-SreymomNeural",
    "spk1": "km-KH-SreymomNeural",
    "female": "km-KH-SreymomNeural",
    "nova": "km-KH-SreymomNeural",
    "shimmer": "km-KH-SreymomNeural",
}

def resolve_voice(voice_name: Optional[str]) -> str:
    if not voice_name:
        return "km-KH-SreymomNeural"
    v = voice_name.lower().strip()
    return VOICE_MAP.get(v, "km-KH-SreymomNeural")

def normalize_rate_str(rate_val: Optional[str]) -> str:
    if not rate_val:
        return "+0%"
    s = str(rate_val).strip()
    if s.endswith("%"):
        if not s.startswith("+") and not s.startswith("-"):
            s = f"+{s}"
        return s
    try:
        val = float(s)
        pct = int(round((val - 1.0) * 100))
        return f"{pct:+d}%"
    except ValueError:
        return "+0%"

async def synthesize_neural_mp3(text: str, voice_name: Optional[str], rate: Optional[str] = None) -> bytes:
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Empty text provided.")
    
    selected_voice = resolve_voice(voice_name)
    rate_str = normalize_rate_str(rate)
    
    tmp_out = TEMP_DIR / f"tts_{os.getpid()}_{asyncio.current_task().get_name()}.mp3"
    comm = edge_tts.Communicate(text=text.strip(), voice=selected_voice, rate=rate_str)
    await comm.save(str(tmp_out))
    
    if not tmp_out.exists() or tmp_out.stat().st_size == 0:
        raise RuntimeError("Neural TTS generated empty audio file.")
        
    mp3_bytes = tmp_out.read_bytes()
    tmp_out.unlink(missing_ok=True)
    return mp3_bytes

# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "engine": "Microsoft Neural Studio (km-KH)",
        "sample_rate": SAMPLE_RATE,
        "available_voices": ["piseth", "srey_monm"],
    }

@app.get("/v1/models")
def list_models():
    voices = ["piseth", "srey_monm", "km-KH-PisethNeural", "km-KH-SreymomNeural", "tts-1", "tts-1-hd"]
    return {
        "object": "list",
        "data": [{"id": v, "object": "model", "owned_by": "microsoft-neural"} for v in voices],
    }

@app.post("/tts")
async def custom_tts_post(
    request: Request,
    text: Optional[str] = Form(None),
    voice: Optional[str] = Form("srey_monm"),
    rate: Optional[str] = Form("0%"),
    language: Optional[str] = Form("km"),
):
    if not text:
        try:
            body = await request.json()
            text = body.get("text")
            voice = body.get("voice", voice or "srey_monm")
            rate = body.get("rate", rate or "0%")
            language = body.get("language", language or "km")
        except Exception:
            pass

    if not text:
        raise HTTPException(status_code=400, detail="Missing required field: text")

    mp3_bytes = await synthesize_neural_mp3(text=text, voice_name=voice, rate=rate)
    b64_str = base64.b64encode(mp3_bytes).decode("ascii")

    return {
        "code": 0,
        "msg": "ok",
        "data": f"data:audio/mp3;base64,{b64_str}"
    }

@app.get("/tts")
async def custom_tts_get(
    text: str = Query(..., description="Khmer text to synthesize"),
    voice: Optional[str] = Query("srey_monm", description="Character voice name"),
    rate: Optional[str] = Query("0%", description="Speech rate"),
    language: Optional[str] = Query("km", description="Language"),
):
    mp3_bytes = await synthesize_neural_mp3(text=text, voice_name=voice, rate=rate)
    b64_str = base64.b64encode(mp3_bytes).decode("ascii")

    return {
        "code": 0,
        "msg": "ok",
        "data": f"data:audio/mp3;base64,{b64_str}"
    }

class OpenAITTSRequest(BaseModel):
    model: Optional[str] = "tts-1"
    input: str
    voice: Optional[str] = "piseth"
    response_format: Optional[str] = "mp3"
    speed: Optional[float] = 1.0

@app.post("/v1/audio/speech")
async def openai_speech(req: OpenAITTSRequest):
    rate_str = f"{(req.speed - 1.0) * 100:+.0f}%" if req.speed else "+0%"
    mp3_bytes = await synthesize_neural_mp3(text=req.input, voice_name=req.voice, rate=rate_str)
    return Response(content=mp3_bytes, media_type="audio/mpeg")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8080)

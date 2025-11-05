from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import speech_recognition as sr
import base64
import wave
import io
import os
import tempfile
import audioop

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory="static"))
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request":request})
@app.post("/get-input")
async def get_input(audio_file: UploadFile = File(...)):
    try:
        # Check file size
        content = await audio_file.read()
        if len(content) < 1000:
            raise HTTPException(status_code=400, detail="Audio file too small. Please speak louder and longer.")
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name
        
        try:
            # Initialize recognizer
            r = sr.Recognizer()
            
            # Convert and process audio
            with sr.AudioFile(temp_path) as source:
                # Adjust for ambient noise
                r.adjust_for_ambient_noise(source, duration=0.5)
                # Record the audio
                audio = r.record(source)
            
            # Check audio energy (volume)
            if audio.frame_data:
                rms = audioop.rms(audio.frame_data, 2)  # Root mean square for volume check
                if rms < 100:  # Threshold for too quiet
                    raise HTTPException(status_code=400, detail="Audio too quiet. Please speak louder.")
            
            # Convert to text
            text = r.recognize_google(audio)
            
            return {
                "status": "success", 
                "text": text,
                "message": "Voice converted to text successfully"
            }
            
        except sr.UnknownValueError:
            raise HTTPException(status_code=400, detail="Could not understand the audio. Please speak more clearly.")
        except sr.RequestError as e:
            raise HTTPException(status_code=500, detail=f"Speech recognition service error: {str(e)}")
        finally:
            # Clean up
            if os.path.exists(temp_path):
                os.unlink(temp_path)
                
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")


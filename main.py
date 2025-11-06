from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import speech_recognition as sr
import base64
import wave
import io
import os
import tempfile
import audioop
import requests

load_dotenv()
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

client = InferenceClient()
import os
from huggingface_hub import InferenceClient

client = InferenceClient(
    provider="fireworks-ai",
    api_key=os.getenv("HF_TOKEN"),
)



def query_huggingface_model(prompt: str):
    """
    Query Hugging Face model using InferenceClient
    """
    try:
        completion = client.chat.completions.create(
            model="meta-llama/Llama-3.1-8B-Instruct",  # You can change this model
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=500,
            temperature=0.7
        )
        return completion.choices[0].message.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model error: {str(e)}")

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

            # Feed text to Hugging Face model
            model_response = query_huggingface_model(text)
            
                # The structure might vary based on the model, adjust accordingly
            if isinstance(model_response, list) and len(model_response) > 0:
                model_output = model_response[0].get('generated_text', 'No response generated')
            elif isinstance(model_response, dict):
                model_output = model_response.get('generated_text', 'No response generated')
            else:
                model_output = str(model_response)

            return {
                "status": "success",
                "input_text": text,
                "model_response": model_output,
                "message": "Voice processed and model response generated successfully"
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



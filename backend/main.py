from fastapi import FastAPI, File, UploadFile, Form, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import uvicorn
import io
import fitz  # PyMuPDF
import docx
import psutil
import asyncio

from backend.chunking import ChunkingEngine

app = FastAPI(title="Document Similarity API")

# Allow CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalyzeRequest(BaseModel):
    source_text: str
    target_text: str
    config: Dict[str, Any]  # Replaces 'models: List[str]' with full config

@app.get("/")
def read_root():
    return {"status": "Semantic Similarity Engine Running"}

async def extract_text(file: UploadFile) -> str:
    content = await file.read()
    filename = file.filename.lower() if file.filename else ""
    
    if filename.endswith(".pdf"):
        doc = fitz.open(stream=content, filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()
        return text
    elif filename.endswith(".docx"):
        doc = docx.Document(io.BytesIO(content))
        text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
        return text
    else:
        # Default to utf-8 text
        return content.decode("utf-8", errors="replace")

@app.post("/api/upload")
async def upload_documents(
    source_file: UploadFile = File(None),
    target_file: UploadFile = File(None)
):
    """
    Endpoint for handling actual file uploads. Reads the text and returns it.
    """
    source_text = ""
    target_text = ""
    
    if source_file:
        source_text = await extract_text(source_file)
        
    if target_file:
        target_text = await extract_text(target_file)
        
    return {
        "source_text": source_text,
        "target_text": target_text
    }

@app.websocket("/ws/stats")
async def websocket_stats(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            cpu = psutil.cpu_percent(interval=None)
            ram = psutil.virtual_memory().percent
            await websocket.send_json({"cpu": cpu, "ram": ram})
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass

from backend.pipeline import SystemPipeline

@app.post("/api/analyze")
async def analyze_similarity(req: AnalyzeRequest):
    """
    Main endpoint for computing similarity using the 5-layer pipeline.
    """
    try:
        res = SystemPipeline.run_analysis(req.source_text, req.target_text, req.config)
        return res
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8001, reload=True)

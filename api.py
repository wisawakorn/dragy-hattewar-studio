from fastapi import FastAPI, UploadFile, File, Depends, Request
from model import TinyTransformer
from tokenizer import SimpleTokenizer
from video_engine import VideoEngine
from binary_compressor import BinaryCompressor  # เปลี่ยนมาใช้ชื่อที่ถูกต้องตรงนี้แล้ว
from security import DefensiveSecurity
import torch
import os

app = FastAPI(title="Quantum AI & Ultra Video H.265 Server")

security_system = DefensiveSecurity()
video_engine = VideoEngine()
tokenizer = SimpleTokenizer()

# เรียกใช้งานโมเดลสมองกล
model = TinyTransformer(vocab_size=tokenizer.vocab_size)
if os.path.exists("model.pt"):
    model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()

@app.get("/")
async def root(req: Request, _=Depends(security_system.monitor_request)):
    return {"status": "online", "crypto_standard": "post-quantum ready"}

@app.post("/video/compress")
async def compress_video(
    file: UploadFile = File(...), 
    _ = Depends(security_system.monitor_request)
):
    input_path = f"./uploads/{file.filename}"
    with open(input_path, "wb") as f:
        f.write(await file.read())
        
    report = video_engine.compress(input_path, profile="render_free")
    return report

@app.post("/ai/generate")
async def generate_text(prompt: str, _ = Depends(security_system.monitor_request)):
    ai_reply = model.generate(tokenizer, prompt, max_new_tokens=30)
    compressed_reply = BinaryCompressor.compress_string(ai_reply)
    
    return {
        "raw_length": len(ai_reply),
        "compressed_data": compressed_reply,
        "note": "Decode using BinaryCompressor.decompress_string() on client side."
    }
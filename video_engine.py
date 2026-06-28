import subprocess
import os
import uuid
from pathlib import Path
from typing import Dict

class VideoEngine:
    """
    Server-Grade Video Optimization
    - H.265/HEVC: บีบอัดได้ดีกว่า H.264 ~50%
    - CRF 28: สมดุลการจัดสรรข้อมูลอัจฉริยะสำหรับสตรีมมิ่งผ่านเว็บและมือถือ
    """
    def __init__(self, upload_dir: str = "./uploads", output_dir: str = "./outputs"):
        self.upload_dir = Path(upload_dir)
        self.output_dir = Path(output_dir)
        self.upload_dir.mkdir(exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)
        
        self.profiles = {
            "render_free": {
                "crf": "28",
                "preset": "ultrafast", # ประหยัด CPU/RAM สำหรับ Render Free
                "codec": "libx265",
                "pix_fmt": "yuv420p",
                "tag": "hvc1",         # รองรับ iOS / Safari
                "max_width": 854,
                "max_height": 480,
                "audio_codec": "aac",
                "audio_bitrate": "96k",
                "fps": 24
            }
        }
    
    def compress(self, input_path: str, profile: str = "render_free") -> Dict:
        """บีบอัดวิดีโอด้วยเทคนิค H.265 + CRF 28 ในทุกไฟล์ที่ส่งออก"""
        cfg = self.profiles[profile]
        output_id = str(uuid.uuid4())[:8]
        output_path = self.output_dir / f"h265_crf28_{output_id}.mp4"
        
        cmd = [
            "ffmpeg",
            "-i", str(input_path),
            "-c:v", cfg["codec"],
            "-crf", cfg["crf"],
            "-preset", cfg["preset"],
            "-pix_fmt", cfg["pix_fmt"],
            "-tag:v", cfg["tag"],
            "-r", str(cfg["fps"]),
            "-vf", f"scale='min(iw,{cfg['max_width']})':'min(ih,{cfg['max_height']})'",
            "-c:a", cfg["audio_codec"],
            "-b:a", cfg["audio_bitrate"],
            "-movflags", "+faststart",
            "-y",
            str(output_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg Error: {result.stderr}")
            
        original_size = os.path.getsize(input_path)
        compressed_size = os.path.getsize(output_path)
        
        return {
            "status": "success",
            "output_path": str(output_path),
            "original_size_mb": round(original_size / (1024 * 1024), 2),
            "compressed_size_mb": round(compressed_size / (1024 * 1024), 2),
            "ratio": f"{round((1 - compressed_size / original_size) * 100, 2)}%"
        }
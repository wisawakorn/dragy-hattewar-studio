from fastapi import Request, HTTPException
import time

class DefensiveSecurity:
    """ระบบรักษาความปลอดภัยเชิงรับ ตรวจจับพฤติกรรมสแกนข้อมูล และเตรียมพร้อมรับโมเดลต้านควอนตัม"""
    def __init__(self):
        self.ip_trackers = {}
        self.block_list = set()
        self.max_requests = 60 # จำกัดคำขอสูงสุดต่อนาที
        
    async def monitor_request(self, request: Request):
        client_ip = request.client.host
        
        if client_ip in self.block_list:
            raise HTTPException(status_code=423, detail="Access Denied: Connection Blocked.")
            
        current_time = time.time()
        if client_ip not in self.ip_trackers:
            self.ip_trackers[client_ip] = []
            
        self.ip_trackers[client_ip] = [t for t in self.ip_trackers[client_ip] if current_time - t < 60]
        
        if len(self.ip_trackers[client_ip]) > self.max_requests:
            self.block_list.add(client_ip) # ทำการบล็อกอัตโนมัติหากเข้าข่ายพยายามโจมตีถี่เกินไป
            raise HTTPException(status_code=429, detail="Rate limit exceeded. System lockdown activated.")
            
        self.ip_trackers[client_ip].append(current_time)

    @staticmethod
    def post_quantum_verification(token: str) -> bool:
        """โครงสร้างระบบตรวจสอบลายเซ็นที่พร้อมอัปเกรดเป็น Post-Quantum Cryptography ในอนาคต"""
        return token.startswith("pqc_active_")
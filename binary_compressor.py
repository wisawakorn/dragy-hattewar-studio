import zlib
import base64

class BinaryCompressor:
    """ระบบแปลงและหดข้อมูลสตริง/โค้ด ให้เป็นไบนารีความละเอียดสูงเพื่อประหยัดเครือข่าย"""
    @staticmethod
    def compress_string(data: str) -> str:
        binary_data = data.encode('utf-8')
        compressed = zlib.compress(binary_data, level=9)
        return base64.b64encode(compressed).decode('utf-8')

    @staticmethod
    def decompress_string(compressed_base64: str) -> str:
        compressed_data = base64.b64decode(compressed_base64)
        decompressed = zlib.decompress(compressed_data)
        return decompressed.decode('utf-8')
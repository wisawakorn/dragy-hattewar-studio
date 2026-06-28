import torch
import torch.nn as nn
import math

class QuantumPositionalEncoding(nn.Module):
    """Quantum-inspired Positional Encoding ใช้ superposition ของ sine/cosine"""
    def __init__(self, dim, max_len=128):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(
            torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)  # |0⟩ state
        pe[:, 1::2] = torch.cos(position * div_term)  # |1⟩ state
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class MultiHeadAttention(nn.Module):
    """เขียน Attention เองทุกบรรทัด ไม่ใช้ nn.MultiheadAttention"""
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.dim_head = dim // heads
        self.scale = math.sqrt(self.dim_head)
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        
    def forward(self, x, mask=None):
        b, t, d = x.size()
        qkv = self.qkv(x).view(b, t, 3, self.heads, self.dim_head)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        
        scores = torch.einsum('bthd,bshd->bhts', q, k) / self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
            
        attn = torch.softmax(scores, dim=-1)
        out = torch.einsum('bhts,bshd->bthd', attn, v)
        out = out.reshape(b, t, d)
        return self.proj(out)

class FeedForward(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(dim, heads)
        self.ffn = FeedForward(dim, dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        x = x + self.dropout(self.attention(self.norm1(x), mask))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x

class TinyTransformer(nn.Module):
    """AI สมองกลขนาดเล็กที่สร้างจากศูนย์"""
    def __init__(self, vocab_size=130, dim=64, heads=2, layers=2, max_len=128, dropout=0.1):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_enc = QuantumPositionalEncoding(dim, max_len)
        
        self.layers = nn.ModuleList([
            TransformerBlock(dim, heads, dropout) for _ in range(layers)
        ])
        
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)
        self.max_len = max_len
        self.vocab_size = vocab_size
        
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        
    def forward(self, x, mask=None):
        b, t = x.size()
        x = self.token_emb(x)
        x = self.pos_enc(x)
        
        for layer in self.layers:
            x = layer(x, mask)
            
        x = self.norm(x)
        return self.head(x)
    
    def generate(self, tokenizer, prompt, max_new_tokens=20, temperature=1.0):
        self.eval()
        tokens = tokenizer.encode(prompt, max_len=self.max_len)
        input_ids = torch.tensor([tokens[:len(prompt)]])
        
        with torch.no_grad():
            for _ in range(max_new_tokens):
                if input_ids.size(1) >= self.max_len:
                    break
                    
                logits = self(input_ids)
                logits = logits[:, -1, :] / temperature
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                input_ids = torch.cat([input_ids, next_token], dim=1)
        
        return tokenizer.decode(input_ids[0].tolist())
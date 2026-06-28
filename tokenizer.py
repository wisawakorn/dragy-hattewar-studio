class SimpleTokenizer:
    """ตัวแปลงอักขระให้เป็นตัวเลขลำดับ (Tokens) สำหรับการประมวลผลในชั้น Embedding"""
    def __init__(self):
        self.vocab = {chr(i): i for i in range(128)}
        self.vocab['<PAD>'] = 128
        self.vocab['<UNK>'] = 129
        self.vocab_size = 130
        
    def encode(self, text, max_len=128):
        tokens = [self.vocab.get(c, self.vocab['<UNK>']) for c in text[:max_len]]
        return tokens + [self.vocab['<PAD>']] * (max_len - len(tokens))
    
    def decode(self, tokens):
        reverse = {v: k for k, v in self.vocab.items()}
        return ''.join([reverse.get(t, '') for t in tokens if t < 128])
#!/usr/bin/env python3
"""Export Music3 tokens for a given prompt+lyrics. No torch needed."""
import json
import struct
import sys

# Minimal BPE tokenizer implementation based on tokenizers.json format
class Qwen2Tokenizer:
    def __init__(self, tokenizer_json_path):
        with open(tokenizer_path := tokenizer_json_path) as f:
            data = json.load(f)
        
        model = data['model']
        self.vocab = model['vocab']  # token_string -> id
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        
        # Parse merges
        self.merges = []
        for merge_str in model.get('merges', []):
            parts = merge_str.split(' ')
            self.merges.append((parts[0], parts[1]))
        
        # Build merge ranking
        self.merge_rank = {}
        for i, (a, b) in enumerate(self.merges):
            self.merge_rank[(a, b)] = i
        
        # Special tokens
        added = data.get('added_tokens', [])
        self.special_tokens = {}
        for tok in added:
            self.special_tokens[tok['content']] = tok['id']
        
        # Pre-tokenizer (split on whitespace/punctuation)
        import re
        self.pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""", re.UNICODE)
    
    def _bpe(self, token):
        """Apply BPE merges to a single token."""
        word = tuple(token)
        if len(word) < 2:
            return word
        
        pairs = []
        for i in range(len(word) - 1):
            pairs.append((word[i], word[i+1]))
        
        while pairs:
            # Find highest priority (lowest rank) merge
            min_rank = float('inf')
            best_pair = None
            for pair in pairs:
                rank = self.merge_rank.get(pair)
                if rank is not None and rank < min_rank:
                    min_rank = rank
                    best_pair = pair
            
            if best_pair is None:
                break
            
            # Apply merge
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i+1]) == best_pair:
                    new_word.append(word[i] + word[i+1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            
            word = tuple(new_word)
            if len(word) < 2:
                break
            
            pairs = [(word[i], word[i+1]) for i in range(len(word) - 1)]
        
        return word
    
    def encode(self, text):
        """Encode text to token IDs."""
        tokens = []
        
        # Check for special tokens first
        for special, sid in self.special_tokens.items():
            if special in text:
                # Split on special token
                parts = text.split(special)
                result = []
                for i, part in enumerate(parts):
                    if i > 0:
                        result.append(sid)
                    if part:
                        result.extend(self._encode_text(part))
                return result
        
        return self._encode_text(text)
    
    def _encode_text(self, text):
        """Encode plain text (no special tokens)."""
        import re
        tokens = []
        for match in self.pat.finditer(text):
            word = match.group()
            # BPE encode each word
            word_tokens = self._bpe(word)
            for t in word_tokens:
                tid = self.vocab.get(t)
                if tid is not None:
                    tokens.append(tid)
        return tokens

def main():
    tokenizer_path = sys.argv[1] if len(sys.argv) > 1 else r"D:/1aivoice/WuBuMM/models/MiniMax-Music3/tokenizer/tokenizer.json"
    text = sys.argv[2] if len(sys.argv) > 2 else "Hello world"
    output_path = sys.argv[3] if len(sys.argv) > 3 else r"D:/WuBuMM_build/music3_tokens.bin"
    
    tok = Qwen2Tokenizer(tokenizer_path)
    tokens = tok.encode(text)
    
    print(f"Text: {text[:80]}...")
    print(f"Tokens: {len(tokens)}")
    print(f"First 20: {tokens[:20]}")
    
    # Save as int32 binary
    with open(output_path, 'wb') as f:
        for t in tokens:
            f.write(struct.pack('<i', t))
    
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    main()

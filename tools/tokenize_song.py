#!/usr/bin/env python3
import sys
sys.path.insert(0, '.venv_wubumm/Lib/site-packages')
import tokenize
if not hasattr(tokenize, 'open'):
    import builtins
    tokenize.open = builtins.open

from tokenizers import Tokenizer
import struct

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
tokenizer = Tokenizer.from_file(f"{MODEL_DIR}/tokenizer/tokenizer.json")

text = """[Verse 1]
Morning light filtering through the pine
Every quiet street is yours and mine
The world is waking up to something new
And every morning I wake up to you
[Chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right
[Verse 2]
Golden rays across the kitchen floor
I keep finding reasons to love you more
The coffee's warm the radio plays
We're living in the best of days
[Chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right
[Bridge]
And when the evening comes we'll do it all again
The morning light my forever friend
[Final Chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right"""

tokens = tokenizer.encode(text).ids
print(f"Tokens: {len(tokens)}")

with open("D:/WuBuMM_build/tokens.bin", "wb") as f:
    for t in tokens:
        f.write(struct.pack("<i", t))

print("Saved to D:/WuBuMM_build/tokens.bin")

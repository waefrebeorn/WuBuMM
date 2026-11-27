#!/usr/bin/env python3
"""Run Wan2GP's actual VAE decoder module on our input."""
import sys
import os
os.environ['PYTHONPATH'] = ''

# Mock gradio to avoid import error
import types
sys.modules['gradio'] = types.ModuleType('gradio')
sys.modules['gradio'].__version__ = 'fake'
sys.modules['gradio'].Blocks = type('Blocks', (), {})
sys.modules['gradio'].Row = type('Row', (), {})
sys.modules['gradio'].Column = type('Column', (), {})

# Now import the VAE
from models.minimax_h3.components.video_autoencoder import MiniMaxH3VideoViTDecoder3d

print("VAE module imported successfully!")
print(f"Module: {MiniMaxH3VideoViTDecoder3d}")

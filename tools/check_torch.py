import sys
print(sys.executable)
print(sys.version)
import torch
print(f"torch {torch.__version__}")
print(f"cuda available: {torch.cuda.is_available()}")

import sys
print("prefix:", sys.prefix)
print("exec:", sys.executable)
print("path0:", sys.path[0] if sys.path else "EMPTY")
print("path1:", sys.path[1] if len(sys.path) > 1 else "NONE")

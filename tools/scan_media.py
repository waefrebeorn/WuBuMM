#!/usr/bin/env python3
"""
scan_media.py — Scan ALL drives and build a searchable media index.
Outputs: media_index.json (full) + media_index.csv (summary)
Run: .venv_wubumm/Scripts/python.exe scan_media.py
"""
import os, json, csv, hashlib, time
from pathlib import Path
from datetime import datetime

ROOTS = ["C:/", "D:/", "E:/"]
EXCLUDE_DIRS = {
    '$RECYCLE.BIN', 'System Volume Information', 'Config.Msi', '$Extend',
    'WinSxs', 'assembly', 'Installer', 'Microsoft', 'NVIDIA Corporation',
    'NVIDIA', 'AMD', 'Intel', 'DeliveryOptimization', '.freedownloadmanager',
    '.GamingRoot', 'WindowsApps', 'ProgramData', 'AppData', 'Local Settings',
    'NetHood', 'PrintHood', 'Recent', 'SendTo', 'Templates', 'Cookies',
    'CrossDevice', 'Searches', 'Synccthing', 'Syncthing'
}

AUDIO_EXTS = {'.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac', '.wma', '.opus', '.aiff', '.aif'}
VIDEO_EXTS = {'.mp4', '.avi', '.mkv', '.mov', '.webm', '.flv', '.wmv', '.m4v', '.ts', '.vob'}
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp', '.tiff', '.tif', '.svg', '.ico', '.heic', '.heif'}
MODEL_EXTS = {'.pth', '.pt', '.safetensors', '.bin', '.gguf', '.onnx', '.h5', '.ckpt'}
CODE_EXTS = {'.py', '.c', '.h', '.cpp', '.cu', '.cuh', '.js', '.ts', '.html', '.css', '.rs', '.go', '.java'}

def fast_scan():
    """BFS directory tree, collecting media files."""
    entries = []
    seen = set()
    
    for root in ROOTS:
        print(f"Scanning {root}...")
        stack = [root]
        count = 0
        
        while stack:
            current = stack.pop()
            try:
                with os.scandir(current) as it:
                    for entry in it:
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                name = entry.name
                                if name in EXCLUDE_DIRS or name.startswith('.freedownloadmanager'):
                                    continue
                                if 'System Volume' in name:
                                    continue
                                stack.append(entry.path)
                            elif entry.is_file(follow_symlinks=False):
                                ext = os.path.splitext(entry.name)[1].lower()
                                if ext in AUDIO_EXTS or ext in VIDEO_EXTS or ext in IMAGE_EXTS or ext in MODEL_EXTS:
                                    stat = entry.stat()
                                    size_mb = stat.st_size / (1024 * 1024)
                                    entries.append({
                                        'path': entry.path,
                                        'name': entry.name,
                                        'ext': ext,
                                        'size_mb': round(size_mb, 2),
                                        'mtime': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M'),
                                        'drive': entry.path[0],
                                        'category': 'audio' if ext in AUDIO_EXTS else ('video' if ext in VIDEO_EXTS else ('image' if ext in IMAGE_EXTS else 'model'))
                                    })
                                    count += 1
                                    if count % 5000 == 0:
                                        print(f"  ... {count} media files found so far")
                        except (PermissionError, OSError):
                            continue
            except (PermissionError, OSError):
                continue
        
        print(f"  Done with {root}: {count} files")
    
    return entries

def main():
    print("=== WuBuDesk Media Scanner ===")
    print(f"Scanning drives: {', '.join(ROOTS)}")
    start = time.time()
    
    entries = fast_scan()
    
    elapsed = time.time() - start
    
    # Sort by size descending
    entries.sort(key=lambda x: x['size_mb'], reverse=True)
    
    # Write JSON index
    out_json = "C:/Users/eman5/WuBuMM/.hermes/knowledge/media_index.json"
    with open(out_json, 'w') as f:
        json.dump({
            'generated': datetime.now().isoformat(),
            'scan_time_sec': round(elapsed, 1),
            'total_files': len(entries),
            'drives': ROOTS,
            'entries': entries
        }, f, indent=2)
    
    # Write CSV summary
    out_csv = "C:/Users/eman5/WuBuMM/.hermes/knowledge/media_index.csv"
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['path', 'name', 'ext', 'size_mb', 'mtime', 'drive', 'category'])
        w.writeheader()
        w.writerows(entries)
    
    # Stats
    cats = {}
    drives = {}
    total_size = 0
    for e in entries:
        cats[e['category']] = cats.get(e['category'], 0) + 1
        drives[e['drive']] = drives.get(e['drive'], 0) + 1
        total_size += e['size_mb']
    
    print(f"\n=== SCAN COMPLETE ({elapsed:.1f}s) ===")
    print(f"Total media files: {len(entries)}")
    print(f"Total size: {total_size/1024:.1f} GB")
    print(f"\nBy category:")
    for c, n in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {c}: {n}")
    print(f"\nBy drive:")
    for d, n in sorted(drives.items(), key=lambda x: -x[1]):
        print(f"  {d}: {n}")
    print(f"\nIndex saved to: {out_json}")
    print(f"CSV saved to: {out_csv}")
    
    # Top 20 largest files
    print(f"\nTop 20 largest files:")
    for e in entries[:20]:
        print(f"  {e['size_mb']:>10.1f} MB  {e['path'][:80]}")

if __name__ == '__main__':
    main()

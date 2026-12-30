"""Report dataset class folders and image counts without assuming content."""
from pathlib import Path
import argparse
from PIL import Image
EXT={".jpg",".jpeg",".png",".bmp",".webp"}
def main():
 p=argparse.ArgumentParser(); p.add_argument("path",nargs="?",default="data/PlantVillage"); root=Path(p.parse_args().path)
 if not root.exists(): raise SystemExit(f"Dataset folder not found: {root}")
 total=0
 for d in sorted(x for x in root.iterdir() if x.is_dir()):
  n=0
  for f in d.iterdir():
   if f.suffix.lower() in EXT:
    try:
     with Image.open(f) as im: im.verify()
     n+=1
    except Exception: pass
  print(f"{d.name}: {n}"); total+=n
 print(f"Total readable images: {total}")
if __name__=="__main__":main()

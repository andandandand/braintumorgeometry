"""Encode private RTX day-56 views, plus five-day clips for one common lesion."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
import time

import numpy as np
from PIL import Image

from glioma_twin.anatomy_render import BRAINS, CASES, CUTOFFS, DAYS


def read(path):
    with Image.open(path) as im:
        if im.size != (1920,1080):
            raise ValueError("Invalid frame dimensions")
        return im.convert("RGB")


def header(image):
    # The upper band carries the brain, case and cutoff. Use luminance to
    # compare the RTX output to the intended caption despite tone mapping.
    strip = image.crop((490,18,1390,98)).convert("L").resize((450,40))
    vec = np.asarray(strip,dtype=np.float32).ravel()
    vec -= vec.mean()
    norm = np.linalg.norm(vec)
    if not norm:
        raise ValueError("Empty header")
    return vec / norm


def encode(cell, stem, video, wait):
    folder = cell/("frames-"+stem)
    target = cell/(stem+".webp")
    path = folder/"day-56.png"
    deadline = time.monotonic()+wait
    while not path.is_file() and time.monotonic() < deadline:
        time.sleep(2)
    if not path.is_file():
        raise FileNotFoundError("Missing day-56 capture")
    captured = read(path)
    source = read(cell/"omniverse"/(stem+"_assets")/"Caption56.png")
    observed, expected = header(captured),header(source)
    if float(observed@expected) < .88:
        raise ValueError(f"{cell.parent.name} {cell.name} {stem} caption mismatch")
    with NamedTemporaryFile(dir=cell,delete=False) as f:
        captured.save(f,format="WEBP",quality=86,method=4)
    Path(f.name).replace(target)
    if video:
        for day in DAYS:
            read(folder/f"day-{day:02d}.png")
        with NamedTemporaryFile(dir=cell,suffix=".mp4",delete=False) as f:
            movie = Path(f.name)
        subprocess.run(["ffmpeg","-y","-nostdin","-loglevel","error","-framerate","1/2",
                        "-pattern_type","glob","-i",str(folder/"day-*.png"),"-vf","fps=24,format=yuv420p",
                        "-c:v","libx264","-threads","3","-crf","15","-movflags","+faststart",str(movie)],
                       check=True)
        movie.replace(cell/(stem+".mp4"))
    return observed,expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--wait",type=int,default=0,help="Seconds to wait for each capture")
    parser.add_argument("--time-lapse-case",default="C01",choices=CASES)
    args = parser.parse_args()
    pairs = []
    for brain in BRAINS:
        for case in CASES:
            for stem in CUTOFFS.values():
                pairs.append(encode(args.root/brain/case,stem,case==args.time_lapse_case,args.wait))
            print(brain,case,"encoded",flush=True)
    observed,expected = map(np.stack,zip(*pairs))
    score = observed@expected.T
    if not np.array_equal(score.argmax(axis=1),np.arange(len(pairs))):
        raise ValueError("Duplicate or misdirected RTX header")
    print("All 200 headers matched their own USD captions",flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()

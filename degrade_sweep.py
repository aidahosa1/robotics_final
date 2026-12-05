#!/usr/bin/env python3
"""
Run the whole degradation sweep in one command.

  python degrade_sweep.py --video robolog.mov --truth truth.csv --lanes 3

For each preset it (1) crops the recording to the road and degrades it with
ffmpeg, (2) runs lane_detector.py on the result, and (3) scores it against the
game's ground truth with score_detector.py. Everything lands in sweep_out/,
and a summary table is printed at the end (and saved as sweep_out/results.csv).

Needs ffmpeg on the PATH (brew install ffmpeg) and lane_detector.py /
score_detector.py in the same folder as this script.

Presets are defined by the ROAD's width in pixels, because that is what the
detector actually has to work with, not the size of the whole screen.
"""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lane_detector import find_road_roi  # noqa: E402

# name: (road width in px or None for native, extra ffmpeg filters, x264 crf)
PRESETS = {
    "native":     (None, "", 18),
    "w480":       (480, "", 23),
    "w240":       (240, "", 23),
    "w120":       (120, "", 23),
    "w80":        (80, "", 23),
    "blur_240":   (240, "gblur=sigma=1.5", 23),
    "noise_240":  (240, "noise=alls=20:allf=t", 23),
    "washout_240": (240, "eq=contrast=0.7:saturation=0.5:brightness=0.08", 23),
    "crf40_240":  (240, "", 40),
    "drone_like": (160, "gblur=sigma=1,noise=alls=15:allf=t,"
                        "eq=contrast=0.8:saturation=0.6:brightness=0.05", 32),
}


def even(v):
    return max(2, int(v) // 2 * 2)


def find_roi(video, max_frames=600):
    """First frame (within max_frames) where the road can be found."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"could not open {video}")
    try:
        for _ in range(max_frames):
            ok, frame = cap.read()
            if not ok:
                break
            roi = find_road_roi(frame)
            if roi is not None:
                return roi
    finally:
        cap.release()
    raise SystemExit("could not find the road in the video; pass --roi x,y,w,h")


def video_size(path):
    cap = cv2.VideoCapture(str(path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def main():
    p = argparse.ArgumentParser(description="Degrade a recording and score the detector on each version")
    p.add_argument("--video", required=True, help="the clean screen recording")
    p.add_argument("--truth", required=True, help="truth.csv from lane_game.py --log")
    p.add_argument("--lanes", type=int, default=3)
    p.add_argument("--roi", help="x,y,w,h of the road in the original video (default: auto-detect)")
    p.add_argument("--presets", nargs="+", choices=list(PRESETS), help="run only these presets")
    p.add_argument("--out", default="sweep_out", help="output folder (default sweep_out)")
    p.add_argument("--s-min", type=int, help="pass --s-min to the detector")
    p.add_argument("--v-min", type=int, help="pass --v-min to the detector")
    p.add_argument("--list", action="store_true", help="list presets and exit")
    args = p.parse_args()

    if args.list:
        for name, (w, vf, crf) in PRESETS.items():
            print(f"{name:12s} road width {w or 'native':>6}  crf {crf}  {vf}")
        return
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found. Install it with: brew install ffmpeg")

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    results = out / "results.csv"
    if results.exists():
        results.unlink()

    if args.roi:
        x, y, w, h = (int(v) for v in args.roi.split(","))
    else:
        x, y, w, h = find_roi(args.video)
    print(f"road in original video (x,y,w,h): {x},{y},{w},{h}")
    w, h = even(w), even(h)

    names = args.presets or list(PRESETS)
    for name in names:
        road_w, extra, crf = PRESETS[name]
        degraded = out / f"{name}.mp4"
        det_csv = out / f"det_{name}.csv"
        print(f"\n== {name} ==")

        # 1. crop to the road, then degrade
        vf = f"crop={w}:{h}:{x}:{y}"
        if road_w:
            vf += f",scale={even(road_w)}:-2:flags=bicubic"
        if extra:
            vf += "," + extra
        r = run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(args.video), "-vf", vf,
                 "-an", "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(degraded)])
        if r.returncode != 0:
            print("  ffmpeg failed:", r.stderr.strip()[-300:])
            continue

        # 2. detector (the whole frame is road now, so pass it as the ROI)
        dw, dh = video_size(degraded)
        cmd = [sys.executable, str(HERE / "lane_detector.py"), "--video", str(degraded),
               "--lanes", str(args.lanes), "--roi", f"0,0,{dw},{dh}", "--csv", str(det_csv)]
        if args.s_min is not None:
            cmd += ["--s-min", str(args.s_min)]
        if args.v_min is not None:
            cmd += ["--v-min", str(args.v_min)]
        r = run(cmd)
        if r.returncode != 0:
            print("  detector failed:", r.stderr.strip()[-300:])
            continue
        print(f"  road is {dw}x{dh}px in this version")

        # 3. score
        r = run([sys.executable, str(HERE / "score_detector.py"), args.truth, str(det_csv),
                 "--label", name, "--append", str(results), "--show-errors", "0"])
        if r.returncode != 0:
            print("  scoring failed:", (r.stderr.strip() or r.stdout.strip())[-300:])
            continue
        for line in r.stdout.splitlines():
            if "WARNING" in line:
                print("  " + line.strip())

    # summary table
    if not results.exists():
        raise SystemExit("\nno results were produced")
    rows = list(csv.DictReader(open(results)))
    print("\n" + "=" * 86)
    print(f"{'preset':13s}{'offset(s)':>10s}{'frames':>8s}{'exact%':>8s}{'+-50ms%':>9s}"
          f"{'false-free%':>13s}{'missed-free%':>14s}{'safe%':>8s}")
    for r in rows:
        print(f"{r['label']:13s}{r['offset_s']:>10s}{r['frames']:>8s}{r['strict_pct']:>8s}"
              f"{r['tolerant_pct']:>9s}{r['false_free_pct']:>13s}{r['missed_free_pct']:>14s}"
              f"{r['safe_found_pct']:>8s}")
    print("=" * 86)
    print("The offset should be about the same on every row. If one differs, that run "
          "aligned wrongly and its numbers can't be trusted.")
    print(f"details: {results}")


if __name__ == "__main__":
    main()

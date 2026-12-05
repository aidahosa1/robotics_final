#!/usr/bin/env python3
"""
Score lane_detector.py output against the game's ground-truth log.

  python score_detector.py truth.csv detections.csv
  python score_detector.py truth.csv detections.csv --label low_res --append results.csv

The recording doesn't know when the game started, so the two logs are offset in
time. This script finds that offset automatically by sliding the detector's
timeline over the game's until the free-lane sets agree the most, then scores
every detector frame against the game's truth at the matching moment.

Alignment convention:  game_time = detector_time + offset
"""
import argparse
import csv
import os

import numpy as np


# ------------------------------------------------------------- loading ------
def lanes_to_mask(s):
    m = 0
    for tok in s.split():
        m |= 1 << int(tok)
    return m


def mask_to_lanes(m):
    return [i for i in range(16) if (m >> i) & 1]


def load_truth(path):
    t, ok, free, occ, safe = [], [], [], [], []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t.append(float(r["t"]))
            ok.append(r["alive"] == "1")
            free.append(lanes_to_mask(r["free_lanes"]))
            occ.append(lanes_to_mask(r["occupied_lanes"]))
            safe.append(int(r["safe_lane"]) if r["safe_lane"] != "" else -1)
    if not t:
        raise SystemExit(f"{path} has no rows")
    return dict(t=np.array(t), ok=np.array(ok), free=np.array(free),
                occ=np.array(occ), safe=np.array(safe))


def load_det(path):
    t, free = [], []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t.append(float(r["t"]))
            free.append(lanes_to_mask(r["free_lanes"]))
    if not t:
        raise SystemExit(f"{path} has no rows")
    return dict(t=np.array(t), free=np.array(free))


def subset(det, sl):
    return dict(t=det["t"][sl], free=det["free"][sl])


# ----------------------------------------------------------- alignment ------
def agreement_at(offset, det, tr, min_valid):
    """Fraction of detector frames whose free set equals the game's at that moment."""
    q = det["t"] + offset
    idx = np.searchsorted(tr["t"], q, side="right") - 1
    inside = (idx >= 0) & (q <= tr["t"][-1])
    idx_c = np.clip(idx, 0, len(tr["t"]) - 1)
    valid = inside & tr["ok"][idx_c]
    if int(valid.sum()) < min_valid:
        return -1.0
    return float(np.mean(det["free"][valid] == tr["free"][idx_c][valid]))


def find_offset(det, tr, lo, hi, step, min_valid):
    offsets = np.arange(lo, hi + step / 2, step)
    scores = np.array([agreement_at(o, det, tr, min_valid) for o in offsets])
    k = int(np.argmax(scores))
    i = j = k                       # centre of the plateau of equally good offsets
    while i > 0 and scores[i - 1] >= scores[k] - 1e-12:
        i -= 1
    while j < len(scores) - 1 and scores[j + 1] >= scores[k] - 1e-12:
        j += 1
    best = (offsets[i] + offsets[j]) / 2
    far = np.abs(offsets - best) > 1.0          # best score away from the peak
    runner_up = float(scores[far].max()) if far.any() else -1.0
    return best, float(scores[k]), runner_up


# ---------------------------------------------------------- evaluation ------
def evaluate(det, tr, offset, tol):
    q = det["t"] + offset
    idx = np.searchsorted(tr["t"], q, side="right") - 1
    lo_i = np.searchsorted(tr["t"], q - tol, side="left")
    hi_i = np.searchsorted(tr["t"], q + tol, side="right")

    n = strict = tolerant = safe_found = safe_total = false_free = missed_free = 0
    errors = []
    for k in range(len(q)):
        i = int(idx[k])
        if i < 0 or q[k] > tr["t"][-1] or not tr["ok"][i]:
            continue
        d = int(det["free"][k])
        n += 1
        if d == int(tr["free"][i]):
            strict += 1

        w = slice(int(lo_i[k]), max(int(hi_i[k]), int(lo_i[k]) + 1))
        w_ok = tr["ok"][w]
        w_free = tr["free"][w][w_ok]
        w_safe = tr["safe"][w][w_ok]
        if (d == w_free).any():
            tolerant += 1
        else:
            kind = "false-free" if d & int(tr["occ"][i]) else "missed-free"
            if kind == "false-free":
                false_free += 1
            else:
                missed_free += 1
            errors.append((det["t"][k], tr["t"][i], d, int(tr["free"][i]), kind))

        s_vals = [int(s) for s in w_safe if s >= 0]
        if s_vals:
            safe_total += 1
            if any((d >> s) & 1 for s in s_vals):
                safe_found += 1

    return dict(n=n, strict=strict, tolerant=tolerant, false_free=false_free,
                missed_free=missed_free, safe_found=safe_found,
                safe_total=safe_total, errors=errors)


def pct(a, b):
    return 100.0 * a / b if b else float("nan")


# ----------------------------------------------------------------- main -----
def main():
    p = argparse.ArgumentParser(description="Score lane detections against game ground truth")
    p.add_argument("truth", help="CSV written by lane_game.py --log")
    p.add_argument("detections", help="CSV written by lane_detector.py --csv")
    p.add_argument("--offset", type=float, help="skip the search and use this offset (s)")
    p.add_argument("--max-offset", type=float, default=30.0,
                   help="search offsets in +-this many seconds (default 30)")
    p.add_argument("--tol", type=float, default=0.05,
                   help="timing tolerance in seconds for the tolerant score (default 0.05)")
    p.add_argument("--show-errors", type=int, default=10,
                   help="print the first N hard errors with their video timestamps")
    p.add_argument("--label", default="", help="name for this run (used with --append)")
    p.add_argument("--append", help="append a one-line summary to this CSV")
    args = p.parse_args()

    tr = load_truth(args.truth)
    det = load_det(args.detections)

    det_dur = float(det["t"][-1] - det["t"][0])
    det_fps = (len(det["t"]) - 1) / det_dur if det_dur > 0 else 30.0
    tr_dur = float(tr["t"][-1] - tr["t"][0]) * float(tr["ok"].mean())
    min_valid = int(0.5 * min(det_dur, tr_dur) * det_fps)

    # ---- alignment
    if args.offset is not None:
        offset, best, runner_up = args.offset, None, None
        print(f"Using fixed offset: game_time = detector_time {offset:+.3f} s")
    else:
        offset, best, runner_up = find_offset(det, tr, -args.max_offset, args.max_offset,
                                              0.01, max(30, min_valid))
        if best < 0:
            raise SystemExit("Could not align: the logs barely overlap. Is --lanes the same "
                             "in the game and the detector, and is the recording of this run?")
        print(f"Alignment: game_time = detector_time {offset:+.3f} s")
        print(f"  free-lane agreement at that offset: {100 * best:.1f}%   "
              f"(best elsewhere: {100 * max(runner_up, 0):.1f}%)")
        if best - runner_up < 0.10:
            print("  WARNING: weak alignment peak. Check the offset, or pass --offset manually.")

        # drift check: does the offset hold for both halves of the recording?
        half = len(det["t"]) // 2
        offs = []
        for sl in (slice(0, half), slice(half, None)):
            part = subset(det, sl)
            o, sc, _ = find_offset(part, tr, offset - 2, offset + 2, 0.01,
                                   max(30, int(0.3 * len(part["t"]))))
            offs.append(o if sc >= 0 else None)
        if None not in offs and abs(offs[0] - offs[1]) > 0.1:
            print(f"  WARNING: offset drifts ({offs[0]:.2f} s -> {offs[1]:.2f} s). The video may "
                  "have a variable frame rate; convert it to constant fps with ffmpeg "
                  "(-vf fps=30) before running the detector.")

    # ---- scoring
    r = evaluate(det, tr, offset, args.tol)
    n = r["n"]
    if n == 0:
        raise SystemExit("No frames to compare after alignment.")
    hard = r["false_free"] + r["missed_free"]
    print(f"\nCompared {n} frames (game-over frames and frames outside the game log are skipped)")
    print(f"  Exact free-lane match, strict:        {pct(r['strict'], n):5.1f}%")
    print(f"  Exact free-lane match, +-{args.tol * 1000:.0f} ms:       {pct(r['tolerant'], n):5.1f}%")
    print(f"  Hard errors (not explained by timing): {pct(hard, n):5.1f}%")
    print(f"     false-free (says a lane is free but a car is there): {pct(r['false_free'], n):5.1f}%")
    print(f"     missed-free (says a free lane is occupied):          {pct(r['missed_free'], n):5.1f}%")
    print(f"  Safe lane in detected free set:       {pct(r['safe_found'], r['safe_total']):5.1f}%")

    if r["errors"] and args.show_errors > 0:
        print(f"\nFirst {min(args.show_errors, len(r['errors']))} hard errors "
              "(video time, game time, detected free vs true free):")
        for dt_, gt_, d, tf, kind in r["errors"][:args.show_errors]:
            print(f"  video {dt_:7.2f}s  game {gt_:7.2f}s  detected {mask_to_lanes(d)}  "
                  f"true {mask_to_lanes(tf)}  {kind}")

    if args.append:
        new = not os.path.exists(args.append)
        with open(args.append, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["label", "offset_s", "frames", "strict_pct", "tolerant_pct",
                            "false_free_pct", "missed_free_pct", "safe_found_pct"])
            w.writerow([args.label or os.path.basename(args.detections), f"{offset:.3f}", n,
                        f"{pct(r['strict'], n):.1f}", f"{pct(r['tolerant'], n):.1f}",
                        f"{pct(r['false_free'], n):.1f}", f"{pct(r['missed_free'], n):.1f}",
                        f"{pct(r['safe_found'], r['safe_total']):.1f}"])
        print(f"\nappended summary to {args.append}")


if __name__ == "__main__":
    main()

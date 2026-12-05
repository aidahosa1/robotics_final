#!/usr/bin/env python3
"""
Detect cars and free lanes in footage of the Lane Splitter game.

Works on a screen recording first; later the same detect() function can be fed
frames from the drone camera (after downscaling / perspective correction).

Usage:
  python lane_detector.py --video game.mp4 --lanes 3 --show
  python lane_detector.py --video game.mp4 --lanes 3 --out annotated.mp4 --csv detections.csv
  python lane_detector.py --video 0 --show            # live camera index 0

Keys while --show is on:  q / ESC quit,  SPACE pause
"""
import argparse
import csv
from dataclasses import dataclass

import cv2
import numpy as np

ROAD_BGR = (44, 32, 30)          # game's ROAD_COLOR (30, 32, 44) in BGR order
PLAYER_Y_FRAC = 0.85             # player_y = H * 0.85 in lane_game.py


@dataclass
class Car:
    lane: int
    cx: float
    cy: float
    bbox: tuple                  # x, y, w, h in ROI pixels


# ----------------------------------------------------------------- ROI ------
def find_road_roi(frame, tol=12):
    """Find the road rectangle (x, y, w, h) by its dark blue-grey color."""
    lo = np.array([max(0, c - tol) for c in ROAD_BGR], dtype=np.uint8)
    hi = np.array([min(255, c + tol) for c in ROAD_BGR], dtype=np.uint8)
    mask = cv2.inRange(frame, lo, hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    return cv2.boundingRect(max(cnts, key=cv2.contourArea))


# ----------------------------------------------------------- detection ------
def detect_cars(roi, n_lanes, s_min=120, v_min=150, min_area_frac=0.25):
    """Return a list of Car found in the road image (BGR)."""
    h, w = roi.shape[:2]
    lane_w = w / n_lanes
    exp_w = lane_w * 0.6
    exp_h = exp_w * 1.8
    min_area = min_area_frac * exp_w * exp_h

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # red-orange wraps around hue 0, so use two ranges. The yellow player
    # (hue ~20) and the cream lane lines (low saturation) fall outside both.
    mask = (cv2.inRange(hsv, (0, s_min, v_min), (10, 255, 255))
            | cv2.inRange(hsv, (170, s_min, v_min), (180, 255, 255)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # External contours only: windows/tires are holes inside the body, so each
    # car stays one blob without needing to close gaps.
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cars = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        cx, cy = x + bw / 2, y + bh / 2
        lane = int(min(n_lanes - 1, max(0, cx // lane_w)))
        cars.append(Car(lane, cx, cy, (x, y, bw, bh)))
    return cars


def group_rows(cars, tol):
    """Group cars into rows by y. Returns rows sorted nearest-to-player first."""
    rows = []
    for c in sorted(cars, key=lambda c: -c.cy):
        if rows and abs(rows[-1][0].cy - c.cy) <= tol:
            rows[-1].append(c)
        else:
            rows.append([c])
    return rows


def analyze(roi, n_lanes, **kw):
    """Detect cars, then work out the next row ahead of the player and its free lanes."""
    h, w = roi.shape[:2]
    lane_w = w / n_lanes
    car_h = lane_w * 0.6 * 1.8
    cars = detect_cars(roi, n_lanes, **kw)
    rows = group_rows(cars, tol=car_h * 0.5)
    decision_y = PLAYER_Y_FRAC * h
    ahead = [r for r in rows if r[0].cy <= decision_y]
    if ahead:
        occupied = sorted({c.lane for c in ahead[0]})
        free = [l for l in range(n_lanes) if l not in occupied]
        next_y = ahead[0][0].cy
    else:
        occupied, free, next_y = [], list(range(n_lanes)), None
    return cars, occupied, free, next_y


# ------------------------------------------------------------- drawing ------
def annotate(frame, roi_rect, cars, occupied, free, n_lanes):
    rx, ry, rw, rh = roi_rect
    out = frame.copy()
    cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 1)
    for i in range(1, n_lanes):
        x = int(rx + i * rw / n_lanes)
        cv2.line(out, (x, ry), (x, ry + rh), (0, 255, 255), 1)
    for c in cars:
        x, y, bw, bh = c.bbox
        cv2.rectangle(out, (rx + x, ry + y), (rx + x + bw, ry + y + bh), (255, 0, 255), 2)
        cv2.putText(out, f"L{c.lane}", (rx + x, ry + y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    py = int(ry + PLAYER_Y_FRAC * rh)
    cv2.line(out, (rx, py), (rx + rw, py), (255, 200, 0), 1)   # decision line
    cv2.putText(out, f"next row free: {free}", (rx + 8, ry + rh - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return out


# ----------------------------------------------------------------- main -----
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True, help="video file path, or camera index like 0")
    p.add_argument("--lanes", type=int, default=3)
    p.add_argument("--roi", help="x,y,w,h of the road in the frame (default: auto-detect)")
    p.add_argument("--s-min", type=int, default=120, help="min HSV saturation for car color")
    p.add_argument("--v-min", type=int, default=150, help="min HSV value for car color")
    p.add_argument("--show", action="store_true")
    p.add_argument("--out", help="write annotated video here")
    p.add_argument("--csv", help="write per-frame detections here")
    args = p.parse_args()

    src = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    roi_rect = tuple(int(v) for v in args.roi.split(",")) if args.roi else None
    writer = None
    log = None
    if args.csv:
        f = open(args.csv, "w", newline="")
        log = csv.writer(f)
        log.writerow(["frame", "t", "n_cars", "occupied_lanes", "free_lanes", "next_row_y"])

    frame_i, paused = 0, False
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            if roi_rect is None:
                roi_rect = find_road_roi(frame)
                if roi_rect is None:
                    print("road not found yet; skipping frame")
                    frame_i += 1
                    continue
                print(f"auto-detected road ROI (x,y,w,h): {roi_rect}")
            rx, ry, rw, rh = roi_rect
            roi = frame[ry:ry + rh, rx:rx + rw]
            cars, occupied, free, next_y = analyze(
                roi, args.lanes, s_min=args.s_min, v_min=args.v_min)

            if log:
                log.writerow([frame_i, f"{frame_i / fps:.3f}", len(cars),
                              " ".join(map(str, occupied)), " ".join(map(str, free)),
                              "" if next_y is None else f"{next_y:.1f}"])

            vis = annotate(frame, roi_rect, cars, occupied, free, args.lanes)
            if args.out:
                if writer is None:
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            frame_i += 1

        if args.show:
            cv2.imshow("lane detector", vis)
            key = cv2.waitKey(1 if not paused else 50) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"processed {frame_i} frames")


if __name__ == "__main__":
    main()

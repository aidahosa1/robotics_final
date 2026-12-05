#!/usr/bin/env python3
"""
Lane Splitter-style endless runner, built to be PROJECTED and filmed by a drone.

Controls:
  LEFT / RIGHT or A / D   move one lane
  R or SPACE              restart after crashing
  F                       toggle fullscreen (use this on the projector)
  H                       hide/show the on-screen player marker
  ESC                     quit

Remote control (for the drone / simulator), UDP on localhost by default:
  b"L"        move one lane left
  b"R"        move one lane right
  b"LANE 2"   go to lane index 2 (0 = leftmost)
  Test it with:  echo -n L | nc -u -w0 127.0.0.1 5005

Ground truth for scoring a detector (one CSV row per frame):
  python lane_game.py --lanes 3 --speed 250 --log truth.csv

Run:  source .venv/bin/activate
     python lane_game.py --lanes 3 --speed 250
"""
import argparse
import csv
import os
import random
import socket
import time

import pygame

# ------------------------------------------------------------------ look ----
W, H = 480, 800  # logical game space
ROAD_COLOR = (30, 32, 44)
LINE_COLOR = (244, 238, 226)
CAR_COLOR = (250, 92, 75) 
PLAYER_COLOR = (255, 195, 77)     
PLAYER_LIGHT_COLOR = (255, 223, 161) 
PLAYER_DARK_COLOR = (217, 151, 20) 
TIRE_COLOR = (18, 18, 26)
GLASS_COLOR = (28, 34, 56)     
HEADLIGHT_COLOR = (240, 236, 226)
HELMET_COLOR = (30, 32, 48)  
TEXT_COLOR = (244, 238, 226)

MAX_DT = 0.05                # clamp frame time (s) so hitches don't cause jumps
RESTART_DELAY_MS = 1200      # auto-restart delay after a crash

ROOT_FILEPATH = os.path.dirname(os.path.abspath(__file__))

LOG_COLUMNS = ["frame", "t", "epoch", "alive", "player_lane", "speed", "score",
               "n_cars", "occupied_lanes", "free_lanes", "safe_lane", "next_row_y_frac"]


class Game:
    def __init__(self, args):
        self.args = args
        self.n = args.lanes
        self.lane_w = W / self.n
        self.car_w = int(self.lane_w * 0.6)
        self.car_h = int(self.car_w * 1.8)
        self.row_gap = self.car_h * args.gap          # px between rows of cars
        self.player_y = int(H * 0.85)
        self.show_player = True
        self.fullscreen = args.fullscreen
        self.crashes = 0
        self.dead_at = 0

        pygame.init()
        pygame.display.set_caption("Lane Splitter (drone edition)")
        self.clock = pygame.time.Clock()
        self.make_window()

        # Non-blocking UDP socket so a drone/laptop can send commands.
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((args.host, args.port))
        self.sock.setblocking(False)

        # Ground-truth log (line-buffered so nothing is lost if the game is killed).
        self.frame = 0
        self.t0 = time.perf_counter()
        self.log_file = None
        self.log = None
        if args.log:
            self.log_file = open(args.log, "w", newline="", buffering=1)
            self.log = csv.writer(self.log_file)
            self.log.writerow(LOG_COLUMNS)

        self.reset()

    # ------------------------------------------------------------ window ----
    def make_window(self):
        """(Re)create the window at real pixel size and recompute the layout."""
        desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
        flags = pygame.SCALED
        if self.fullscreen:
            flags |= pygame.FULLSCREEN
            size = (desk_w, desk_h)
        else:
            h = min(H * self.args.scale, desk_h * 0.9)
            size = (round(W * h / H), round(h))
        try:
            self.screen = pygame.display.set_mode(size, flags, vsync=1)
        except pygame.error:
            self.screen = pygame.display.set_mode(size, flags)

        # Uniform scale from logical space to pixels; letterbox if aspect differs.
        pw, ph = self.screen.get_size()
        self.k = min(pw / W, ph / H)
        self.ox = (pw - W * self.k) / 2
        self.oy = (ph - H * self.k) / 2
        self.road_rect = pygame.Rect(round(self.ox), round(self.oy),
                                     round(W * self.k), round(H * self.k))
        self.load_fonts()

    def load_fonts(self):
        big, small = max(8, round(48 * self.k)), max(8, round(28 * self.k))
        try:
            self.font = pygame.font.Font(self.args.font, big)
            self.small = pygame.font.Font(self.args.font, small)
        except (FileNotFoundError, OSError, pygame.error):
            print(f"warning: could not load font '{self.args.font}', using default")
            self.font = pygame.font.Font(None, big)
            self.small = pygame.font.Font(None, small)

    # logical -> pixel helpers. Sizes are rounded independently of position so a
    # shape never changes size by +-1px as it scrolls.
    def P(self, x, y):
        return (self.ox + x * self.k, self.oy + y * self.k)

    def R(self, x, y, w, h):
        return pygame.Rect(round(self.ox + x * self.k), round(self.oy + y * self.k),
                           max(1, round(w * self.k)), max(1, round(h * self.k)))

    def rad(self, r):
        return max(1, round(r * self.k))

    # -------------------------------------------------------------- state ----
    def lane_x(self, lane):
        return (lane + 0.5) * self.lane_w

    def reset(self):
        self.lane = self.n // 2               # target lane
        self.px = self.lane_x(self.lane)      # smoothed x of the player
        self.cars = []                        # list of [center_x, top_y] (floats)
        self.rows = []                        # ground truth: {"top", "safe", "occupied"}
        self.distance = 0.0
        self.since_row = self.row_gap         # spawn the first row immediately
        self.safe_lane = self.lane
        self.dash = 0.0
        self.speed = self.args.speed
        self.alive = True

    def car_rect(self, c):
        """Integer Rect in logical space (used for collisions)."""
        r = pygame.Rect(0, 0, self.car_w, self.car_h)
        r.centerx = int(c[0])
        r.top = round(c[1])
        return r

    def move(self, delta=None, to=None):
        if not self.alive:
            return
        new = to if to is not None else self.lane + delta
        self.lane = max(0, min(self.n - 1, new))

    # ------------------------------------------------------------- input ----
    def handle_events(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return False
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return False
                if e.key in (pygame.K_LEFT, pygame.K_a):
                    self.move(-1)
                elif e.key in (pygame.K_RIGHT, pygame.K_d):
                    self.move(+1)
                elif e.key in (pygame.K_r, pygame.K_SPACE) and not self.alive:
                    self.reset()
                elif e.key == pygame.K_f:
                    self.fullscreen = not self.fullscreen
                    self.make_window()
                elif e.key == pygame.K_h:
                    self.show_player = not self.show_player
        # UDP commands
        while True:
            try:
                data, _ = self.sock.recvfrom(64)
            except BlockingIOError:
                break
            msg = data.decode(errors="ignore").strip().upper()
            if msg == "L":
                self.move(-1)
            elif msg == "R":
                self.move(+1)
            elif msg.startswith("LANE"):
                try:
                    self.move(to=int(msg.split()[1]))
                except (IndexError, ValueError):
                    pass
        return True

    # ------------------------------------------------------------ update ----
    def spawn_row(self):
        # Pick the next safe lane uniformly from lanes within `reach`, never repeating.
        reach = self.args.reach
        options = [l for l in range(self.n)
                   if l != self.safe_lane and abs(l - self.safe_lane) <= reach]
        if not options or random.random() < self.args.repeat:   # small chance to stay put
            options = [self.safe_lane]
        self.safe_lane = random.choice(options)
        occupied = []
        for lane in range(self.n):
            if lane != self.safe_lane and random.random() < self.args.density:
                self.cars.append([self.lane_x(lane), float(-self.car_h)])
                occupied.append(lane)
        self.rows.append({"top": float(-self.car_h), "safe": self.safe_lane,
                          "occupied": occupied})

    def update(self, dt):
        if not self.alive:
            return
        self.speed = min(self.args.max_speed, self.args.speed + self.distance * self.args.ramp)
        step = self.speed * dt
        self.distance += step
        self.since_row += step
        self.dash = (self.dash + step) % 80
        if self.since_row >= self.row_gap:
            self.since_row -= self.row_gap
            self.spawn_row()

        for c in self.cars:
            c[1] += step
        self.cars = [c for c in self.cars if c[1] < H]
        for r in self.rows:
            r["top"] += step
        self.rows = [r for r in self.rows if r["top"] < H]

        # Smooth lane change so the motion is visible to the drone/camera.
        target = self.lane_x(self.lane)
        self.px += (target - self.px) * min(1.0, dt * 10)

        hit = pygame.Rect(0, 0, int(self.car_w * 0.8), int(self.car_h * 0.8))
        hit.center = (int(self.px), self.player_y)
        if any(hit.colliderect(self.car_rect(c)) for c in self.cars):
            self.alive = False
            self.crashes += 1
            self.dead_at = pygame.time.get_ticks()
            print(f"CRASH  score={self.score()}  speed={self.speed:.0f}px/s")

    def score(self):
        return int(self.distance / 100)

    # ------------------------------------------------------- ground truth ----
    def truth(self):
        """Next row ahead of the player, defined the same way the detector does.

        "Ahead" = the row's car centers are at or above the player line. Rows
        with no cars are invisible to a camera, so they are skipped. Returns
        (row, free_lanes), or (None, all lanes) if no row is ahead.
        """
        # Rows still mostly above the top edge (top < -car_h/2) aren't visible yet.
        ahead = [r for r in self.rows
                 if r["occupied"] and r["top"] >= -self.car_h / 2
                 and r["top"] + self.car_h / 2 <= self.player_y]
        if not ahead:
            return None, list(range(self.n))
        row = max(ahead, key=lambda r: r["top"])
        free = [l for l in range(self.n) if l not in row["occupied"]]
        return row, free

    def log_frame(self):
        if not self.log:
            return
        row, free = self.truth()
        if row:
            occupied = " ".join(map(str, row["occupied"]))
            safe = row["safe"]
            y_frac = f"{(row['top'] + self.car_h / 2) / H:.4f}"
        else:
            occupied, safe, y_frac = "", "", ""
        self.log.writerow([
            self.frame, f"{time.perf_counter() - self.t0:.4f}", f"{time.time():.4f}",
            int(self.alive), self.lane, f"{self.speed:.1f}", self.score(),
            len(self.cars), occupied, " ".join(map(str, free)), safe, y_frac,
        ])

    # -------------------------------------------------------------- draw ----
    def draw_car(self, cx, top):
        """Top-down car facing up. Body is flat red-orange; every detail is dark/pale."""
        s, w, h = self.screen, self.car_w, self.car_h
        x0 = cx - w / 2
        P, R = self.P, self.R

        # tires, poking out slightly from the body
        tw, th = 0.16 * w, 0.20 * h
        for fy in (0.10, 0.68):
            for fx in (-0.06, 0.90):
                pygame.draw.rect(s, TIRE_COLOR, R(x0 + fx * w, top + fy * h, tw, th),
                                 border_radius=self.rad(3))
        # side mirrors (same color as the body)
        for fx in (-0.07, 1.0):
            pygame.draw.rect(s, CAR_COLOR, R(x0 + fx * w, top + 0.30 * h, 0.07 * w, 0.05 * h),
                             border_radius=self.rad(2))
        # body
        pygame.draw.rect(s, CAR_COLOR, R(x0, top, w, h), border_radius=self.rad(12))
        # windshield (front, top) and rear window
        pygame.draw.polygon(s, GLASS_COLOR, [P(x0 + .14 * w, top + .27 * h), P(x0 + .86 * w, top + .27 * h),
                                       P(x0 + .78 * w, top + .40 * h), P(x0 + .22 * w, top + .40 * h)])
        pygame.draw.polygon(s, GLASS_COLOR, [P(x0 + .22 * w, top + .62 * h), P(x0 + .78 * w, top + .62 * h),
                                       P(x0 + .86 * w, top + .73 * h), P(x0 + .14 * w, top + .73 * h)])
        # side windows
        for fx in (.10, .84):
            pygame.draw.rect(s, GLASS_COLOR, R(x0 + fx * w, top + .41 * h, .06 * w, .20 * h),
                             border_radius=self.rad(2))
        # headlights + rear bumper strip
        for fx in (.08, .72):
            pygame.draw.rect(s, HEADLIGHT_COLOR, R(x0 + fx * w, top + .02 * h, .20 * w, .05 * h),
                             border_radius=self.rad(3))
        pygame.draw.rect(s, TIRE_COLOR, R(x0 + .12 * w, top + .925 * h, .76 * w, .03 * h),
                         border_radius=self.rad(2))

    def draw_player(self):
        """Top-down motorcycle + rider, in the same footprint as the old rectangle."""
        s = self.screen
        pw, ph = self.car_w * 0.5, self.car_h * 0.7
        x0, y0 = self.px - pw / 2, self.player_y - ph / 2
        P, R = self.P, self.R

        # wheels
        pygame.draw.rect(s, TIRE_COLOR, R(x0 + .36 * pw, y0, .28 * pw, .26 * ph), border_radius=self.rad(4))
        pygame.draw.rect(s, TIRE_COLOR, R(x0 + .34 * pw, y0 + .74 * ph, .32 * pw, .26 * ph), border_radius=self.rad(4))
        # bike body + lighter tank
        pygame.draw.rect(s, PLAYER_COLOR, R(x0 + .20 * pw, y0 + .14 * ph, .60 * pw, .72 * ph), border_radius=self.rad(8))
        pygame.draw.rect(s, PLAYER_LIGHT_COLOR, R(x0 + .32 * pw, y0 + .20 * ph, .36 * pw, .20 * ph), border_radius=self.rad(5))
        # handlebars
        pygame.draw.rect(s, TIRE_COLOR, R(x0, y0 + .22 * ph, pw, .06 * ph), border_radius=self.rad(3))
        # rider: arms, torso, helmet
        aw = max(2, round(3 * self.k))
        pygame.draw.line(s, PLAYER_DARK_COLOR, P(x0 + .28 * pw, y0 + .46 * ph), P(x0 + .05 * pw, y0 + .26 * ph), aw)
        pygame.draw.line(s, PLAYER_DARK_COLOR, P(x0 + .72 * pw, y0 + .46 * ph), P(x0 + .95 * pw, y0 + .26 * ph), aw)
        pygame.draw.ellipse(s, PLAYER_DARK_COLOR, R(x0 + .18 * pw, y0 + .38 * ph, .64 * pw, .34 * ph))
        pygame.draw.circle(s, HELMET_COLOR, P(x0 + .5 * pw, y0 + .52 * ph), max(2, .17 * pw * self.k))

    def draw(self):
        s = self.screen
        s.fill((0, 0, 0))                      # letterbox (invisible if aspect matches)
        s.set_clip(self.road_rect)
        s.fill(ROAD_COLOR, self.road_rect)

        lw = self.lane_w
        for i in range(1, self.n):
            x = i * lw
            y = -80 + self.dash
            while y < H:
                pygame.draw.rect(s, LINE_COLOR, self.R(x - 3, y, 6, 40))
                y += 80
        pygame.draw.rect(s, LINE_COLOR, self.R(0, 0, 6, H))
        pygame.draw.rect(s, LINE_COLOR, self.R(W - 6, 0, 6, H))

        for c in self.cars:
            self.draw_car(c[0], c[1])
        if self.show_player:
            self.draw_player()

        s.blit(self.small.render(f"score   {self.score()}", True, TEXT_COLOR), self.P(14, 10))
        s.blit(self.small.render(f"crashes   {self.crashes}", True, TEXT_COLOR), self.P(14, 36))
        if not self.alive:
            msg = self.font.render("GAME OVER", True, TEXT_COLOR)
            s.blit(msg, msg.get_rect(center=self.P(W / 2, H / 2)))
        s.set_clip(None)
        pygame.display.flip()

    def run(self):
        running = True
        try:
            while running:
                dt = min(self.clock.tick(60) / 1000.0, MAX_DT)
                running = self.handle_events()
                # Auto-restart so a drone demo never needs a keyboard (non-blocking).
                if (not self.alive and self.args.auto_restart
                        and pygame.time.get_ticks() - self.dead_at >= RESTART_DELAY_MS):
                    self.reset()
                self.update(dt)
                self.log_frame()
                self.draw()
                self.frame += 1
        finally:
            if self.log_file:
                self.log_file.close()
            pygame.quit()


def main():
    p = argparse.ArgumentParser(description="Lane Splitter-style game for drone demos")
    p.add_argument("--lanes", type=int, default=3)
    p.add_argument("--speed", type=float, default=250, help="start speed in px/s (keep slow at first)")
    p.add_argument("--max-speed", type=float, default=700)
    p.add_argument("--ramp", type=float, default=0.02, help="px/s of extra speed per px travelled")
    p.add_argument("--density", type=float, default=0.8, help="chance each non-safe lane gets a car per row")
    p.add_argument("--gap", type=float, default=3.0, help="row spacing in car-lengths")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5005)
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--auto-restart", action="store_true")
    p.add_argument("--reach", type=int, default=2, help="max lanes the safe gap can jump per row")
    p.add_argument("--repeat", type=float, default=0.1, help="chance the safe lane stays the same")
    p.add_argument("--scale", type=float, default=1.25, help="windowed size multiplier (1.0 = 480x800)")
    p.add_argument("--font", default=os.path.join(ROOT_FILEPATH, "Pomidor.otf"), help="path to the UI font (.otf/.ttf)")
    p.add_argument("--log", help="write per-frame ground truth (next row's occupied/free lanes) to this CSV")
    Game(p.parse_args()).run()


if __name__ == "__main__":
    main()
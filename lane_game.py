#!/usr/bin/env python3
"""
Lane Splitter-style endless runner, built to be PROJECTED and filmed by a drone.

Controls:
  LEFT / RIGHT or A / D   move one lane
  R or SPACE              restart after crashing
  F                       toggle fullscreen (use this on the projector)
  H                       hide/show the on-screen drone marker
  ESC                     quit

Remote control (for the drone / simulator), UDP on localhost by default:
  b"L"        move one lane left
  b"R"        move one lane right
  b"LANE 2"   go to lane index 2 (0 = leftmost)
  Test it with:  echo -n L | nc -u -w0 127.0.0.1 5005

Ground truth for scoring a detector (one CSV row per frame):
  python lane_game.py --lanes 3 --speed 250 --log truth.csv

Screen shape (default matches a 1.8 m wide x 1.0 m tall projector screen):
  python lane_game.py --screen-size 1.8 1.0
  python lane_game.py --screen-size 0.6 1.0     # old portrait 480x800 layout

Constant speed (no ramp-up):
  python lane_game.py --speed 250 --constant-speed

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
# Logical game space. H is fixed; W is set in main() from --screen-size so the
# game has the same aspect ratio as the physical projector screen.
H = 800
W = round(H * 1.8)
ROAD_COLOR = (30, 32, 44)
LINE_COLOR = (244, 238, 226)
CAR_COLOR = (250, 92, 75)
PLAYER_COLOR = (255, 195, 77)
PLAYER_LIGHT_COLOR = (255, 223, 161)
PLAYER_DARK_COLOR = (217, 151, 20)
TIRE_COLOR = (18, 18, 26)
GLASS_COLOR = (28, 34, 56)
HEADLIGHT_COLOR = (240, 236, 226)
TEXT_COLOR = (244, 238, 226)
PROP_COLOR = (255, 223, 161)       # propeller blades
PROP_BLUR_COLOR = (244, 238, 226, 34)  # faint disc where the props spin

DRONE_SS = 4                 # supersampling factor for the drone sprite (smooth edges)
DRONE_FRAMES = 6             # propeller animation frames (2-blade props repeat every 180 deg)
DRONE_FRAME_MS = 33          # time per animation frame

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
        # Car size is capped by screen height (not just lane width), so wide lanes
        # don't produce cars so long that rows no longer fit on screen.
        # At H=800 the cap is 96 units, the same size as the original 480x800 layout.
        self.car_w = int(min(self.lane_w * 0.6, H * 0.12))
        self.car_h = int(self.car_w * 1.8)
        self.row_gap = self.car_h * args.gap          # px between rows of cars

        # Player = the real drone, drawn at its physical size on the projected screen.
        self.m_per_unit = args.screen_size[1] / H
        self.drone_size = args.drone_size / self.m_per_unit     # logical units
        # Keep the whole drone on screen (it's bigger than the old motorcycle).
        self.player_y = int(min(H * 0.85, H - self.drone_size / 2 - 4))
        if self.drone_size > self.lane_w:
            print(f"warning: drone ({args.drone_size * 100:.1f} cm) is wider than a lane "
                  f"({self.lane_w * self.m_per_unit * 100:.1f} cm); use fewer lanes")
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
            # Fit both dimensions: a wide game can run off the side of the monitor.
            h = min(H * self.args.scale, desk_h * 0.9, desk_w * 0.9 * H / W)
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
        self.build_drone_sprites()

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
        if self.args.constant_speed:
            self.speed = self.args.speed
        else:
            self.speed = min(self.args.max_speed,
                             self.args.speed + self.distance * self.args.ramp)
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

        hs = int(self.drone_size * self.args.drone_hitbox)
        hit = pygame.Rect(0, 0, hs, hs)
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

    def build_drone_sprites(self):
        """Pre-render the drone at its on-screen pixel size.

        Drawn DRONE_SS times larger and smooth-scaled down, which antialiases every
        edge (pygame.draw itself doesn't). One frame per propeller angle.
        """
        px = max(8, round(self.drone_size * self.k))
        big = px * DRONE_SS
        self.drone_frames = []
        for i in range(DRONE_FRAMES):
            surf = pygame.Surface((big, big), pygame.SRCALPHA)
            self.paint_drone(surf, big, i * 180 / DRONE_FRAMES)
            self.drone_frames.append(pygame.transform.smoothscale(surf, (px, px)))

    @staticmethod
    def paint_drone(surf, D, angle):
        """Paint a top-down quadcopter filling a D x D surface, front facing up."""
        def circle(color, x, y, rad, width=0):
            pygame.draw.circle(surf, color, (round(x), round(y)), max(1, round(rad)), round(width))

        c = D / 2
        r = 0.205 * D                          # prop guard radius
        off = c - r - 0.005 * D                # rotor center offset from the drone center
        rotors = [(c + dx * off, c + dy * off, dx * dy) for dy in (-1, 1) for dx in (-1, 1)]

        # translucent prop blur (lets the road show through)
        for x, y, _ in rotors:
            circle(PROP_BLUR_COLOR, x, y, r)
        # arms, with rounded ends
        aw = 0.06 * D
        for x, y, _ in rotors:
            pygame.draw.line(surf, PLAYER_DARK_COLOR, (c, c), (x, y), round(aw))
            circle(PLAYER_DARK_COLOR, x, y, aw / 2)
        # two-blade props; neighbouring rotors spin opposite ways like a real quad
        L, w = 0.84 * r, 0.11 * r
        blade = [(L, 0), (0.75 * L, w), (0.2 * L, 0.55 * w), (-0.2 * L, 0.55 * w), (-0.75 * L, w),
                 (-L, 0), (-0.75 * L, -w), (-0.2 * L, -0.55 * w), (0.2 * L, -0.55 * w), (0.75 * L, -w)]
        for x, y, spin in rotors:
            v = [pygame.math.Vector2(p).rotate(30 + spin * angle) for p in blade]
            pygame.draw.polygon(surf, PROP_COLOR, [(x + p.x, y + p.y) for p in v])
        # prop guards and motor hubs
        for x, y, _ in rotors:
            circle(PLAYER_DARK_COLOR, x, y, r, 0.016 * D)
            circle(TIRE_COLOR, x, y, 0.045 * D)
            circle(PLAYER_DARK_COLOR, x, y, 0.016 * D)

        # body
        bw, bh = 0.30 * D, 0.44 * D
        body = pygame.Rect(0, 0, round(bw), round(bh))
        body.center = (round(c), round(c))
        pygame.draw.rect(surf, PLAYER_COLOR, body, border_radius=round(0.1 * D))
        # lighter top plate and a slim battery
        plate = pygame.Rect(0, 0, round(0.2 * D), round(0.3 * D))
        plate.center = (round(c), round(c + 0.04 * D))
        pygame.draw.rect(surf, PLAYER_LIGHT_COLOR, plate, border_radius=round(0.06 * D))
        batt = pygame.Rect(0, 0, round(0.1 * D), round(0.18 * D))
        batt.center = (round(c), round(c + 0.06 * D))
        pygame.draw.rect(surf, PLAYER_DARK_COLOR, batt, border_radius=round(0.05 * D))
        # front camera (shows which way is forward)
        circle(TIRE_COLOR, c, c - 0.155 * D, 0.045 * D)
        circle(GLASS_COLOR, c, c - 0.155 * D, 0.028 * D)
        circle(HEADLIGHT_COLOR, c + 0.01 * D, c - 0.165 * D, 0.01 * D)

    def draw_player(self):
        """Blit the pre-rendered drone sprite, cycling frames to spin the props."""
        frame = self.drone_frames[(pygame.time.get_ticks() // DRONE_FRAME_MS) % DRONE_FRAMES]
        x, y = self.P(self.px, self.player_y)
        self.screen.blit(frame, frame.get_rect(center=(round(x), round(y))))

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
    global W
    p = argparse.ArgumentParser(description="Lane Splitter-style game for drone demos")
    p.add_argument("--lanes", type=int, default=3)
    p.add_argument("--speed", type=float, default=250, help="start speed in px/s (keep slow at first)")
    p.add_argument("--max-speed", type=float, default=700)
    p.add_argument("--ramp", type=float, default=0.02, help="px/s of extra speed per px travelled")
    p.add_argument("--constant-speed", action="store_true",
                   help="keep speed fixed at --speed for the whole run (ignores --ramp/--max-speed)")
    p.add_argument("--screen-size", type=float, nargs=2, default=[1.8, 1.0],
                   metavar=("WIDTH_M", "HEIGHT_M"),
                   help="physical projector screen size; the game uses the same aspect ratio")
    p.add_argument("--drone-size", type=float, default=0.272,
                   help="real drone footprint in meters (drawn at this size on the screen)")
    p.add_argument("--drone-hitbox", type=float, default=0.8,
                   help="fraction of the drone footprint that counts for collisions")
    p.add_argument("--density", type=float, default=0.8, help="chance each non-safe lane gets a car per row")
    p.add_argument("--gap", type=float, default=3.0, help="row spacing in car-lengths")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5005)
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--auto-restart", action="store_true")
    p.add_argument("--reach", type=int, default=2, help="max lanes the safe gap can jump per row")
    p.add_argument("--repeat", type=float, default=0.1, help="chance the safe lane stays the same")
    p.add_argument("--scale", type=float, default=1.25, help="windowed size multiplier (1.0 = H is 800 px)")
    p.add_argument("--font", default=os.path.join(ROOT_FILEPATH, "Pomidor.otf"), help="path to the UI font (.otf/.ttf)")
    p.add_argument("--log", help="write per-frame ground truth (next row's occupied/free lanes) to this CSV")
    args = p.parse_args()

    screen_w_m, screen_h_m = args.screen_size
    W = round(H * screen_w_m / screen_h_m)

    # Real-world scale, assuming the projected game exactly fills the screen.
    m_per_unit = screen_h_m / H
    speed_note = "constant" if args.constant_speed else f"ramping to {args.max_speed * m_per_unit:.2f} m/s"
    print(f"game space {W}x{H} units, 1 unit = {m_per_unit * 1000:.2f} mm, "
          f"lane width {W / args.lanes * m_per_unit:.2f} m, "
          f"speed {args.speed * m_per_unit:.2f} m/s ({speed_note}), "
          f"drone {args.drone_size / m_per_unit:.0f} units")

    Game(args).run()


if __name__ == "__main__":
    main()
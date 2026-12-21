"""Pygame viewer for the grid swarm (exploration and box delivery).

Controls
--------
SPACE  play / pause          N / RIGHT  single step
1-9    select bot            M          show selected bot's own map (exploration)
+ / -  speed                 R          restart scenario
TAB    next scenario         ESC        quit

For box delivery it shows what the selected bot believes: the goals, every push
job still to do (an arrow, labelled with the job and the bot holding it), and
where it thinks each box is.
"""

from __future__ import annotations

import math
from typing import Callable

import pygame

from .comms import MsgType
from .geometry import heading_angle
from .knowledge import Status
from .local_map import OCCUPIED, UNKNOWN
from .sim import SwarmSim

MIN_CELL, MAX_CELL = 24, 56   # pixels per grid cell (scaled to the arena)
MARGIN = 28
# Sizes of drawn objects as a fraction of one grid square (cells are intersections).
BOT_FRAC, BOX_FRAC, GOAL_FRAC = 0.6, 0.55, 0.8
SIDEBAR = 440
LOG_H = 210

BG = (245, 245, 240)
TRACK = (200, 200, 195)
WALL = (60, 60, 70)
TEXT = (30, 30, 35)
MUTED = (120, 120, 125)
BOT_COLORS = [(235, 140, 30), (140, 80, 200), (20, 160, 160), (200, 70, 120), (90, 140, 40)]
STATUS_COLORS = {
    Status.CONFIRMED: (40, 160, 70),
    Status.REPORTED: (220, 180, 20),
    Status.DISPUTED: (235, 120, 20),
    Status.REJECTED: (200, 40, 40),
    Status.UNKNOWN: (150, 150, 150),
}
MSG_COLORS = {
    MsgType.OBSERVATION: (40, 120, 220),
    MsgType.VERIFY_REQUEST: (200, 60, 200),
    MsgType.VERIFY_OFFER: (200, 60, 200),
    MsgType.VERIFY_ASSIGN: (200, 60, 200),
    MsgType.VERIFY_DONE: (200, 60, 200),
}


class Viewer:
    def __init__(self, scenarios: dict[str, Callable[[], SwarmSim]], start: str):
        pygame.init()
        self.scenarios = scenarios
        self.names = list(scenarios)
        self.idx = self.names.index(start)
        self.sim = scenarios[start]()
        w, h = self.sim.world.width, self.sim.world.height
        self.cs = max(MIN_CELL, min(MAX_CELL, 600 // max(w, h)))
        self.arena_w, self.arena_h = w * self.cs, h * self.cs
        self.screen = pygame.display.set_mode((self.arena_w + 2 * MARGIN + SIDEBAR,
                                               max(self.arena_h + 2 * MARGIN + LOG_H, 640)))
        pygame.display.set_caption("Grid swarm")
        self.font = pygame.font.SysFont("dejavusansmono,monospace", 14)
        self.small = pygame.font.SysFont("dejavusansmono,monospace", 12)
        self.big = pygame.font.SysFont("dejavusans,sans", 18, bold=True)
        self.clock = pygame.time.Clock()
        self.playing = True
        self.tps = 4.0
        self.selected = 0
        self.show_map = False
        self._acc = 0.0
        self._radio_sim = None

    # ------------------------------------------------------------ coords
    def px(self, cell) -> tuple[int, int]:
        x, y = cell
        return (MARGIN + x * self.cs + self.cs // 2, MARGIN + (self.sim.world.height - 1 - y) * self.cs + self.cs // 2)

    def rect(self, cell, frac=1.0) -> pygame.Rect:
        """A square centred on the grid intersection ``cell``, ``frac`` of one grid square wide."""
        cx, cy = self.px(cell)
        s = int(self.cs * frac)
        return pygame.Rect(cx - s // 2, cy - s // 2, s, s)

    # -------------------------------------------------------------- loop
    def run(self) -> None:
        running = True
        while running:
            dt = self.clock.tick(60) / 1000
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    running = self._key(ev)
            if self.playing:
                self._acc += dt * self.tps
                while self._acc >= 1:
                    self._acc -= 1
                    self.sim.step()
            self.draw()
        pygame.quit()

    def _key(self, ev) -> bool:
        k = ev.key
        if k == pygame.K_ESCAPE:
            return False
        if k == pygame.K_SPACE:
            self.playing = not self.playing
        elif k in (pygame.K_n, pygame.K_RIGHT):
            self.sim.step()
        elif k == pygame.K_m:
            self.show_map = not self.show_map
        elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.tps = min(self.tps * 1.5, 60)
        elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.tps = max(self.tps / 1.5, 0.5)
        elif k == pygame.K_r:
            self.sim = self.scenarios[self.names[self.idx]]()
        elif k == pygame.K_TAB:
            self.idx = (self.idx + 1) % len(self.names)
            self.sim = self.scenarios[self.names[self.idx]]()
            self.selected = 0
        elif pygame.K_1 <= k <= pygame.K_9 and k - pygame.K_1 < len(self.sim.bots):
            self.selected = k - pygame.K_1
        return True

    # -------------------------------------------------------------- draw
    @staticmethod
    def _is_delivery(bot) -> bool:
        return hasattr(bot, "alloc")

    def draw(self) -> None:
        s = self.screen
        s.fill(BG)
        world = self.sim.world
        sel = self.sim.bots[self.selected]
        delivery = self._is_delivery(sel)

        # Line-following tracks: every cell is an intersection of these lines.
        for x in range(world.width):
            pygame.draw.line(s, TRACK, self.px((x, 0)), self.px((x, world.height - 1)), 2)
        for y in range(world.height):
            pygame.draw.line(s, TRACK, self.px((0, y)), self.px((world.width - 1, y)), 2)
        # Coordinates: x counts columns left to right, y counts rows bottom to top.
        # A cell (x, y) is the crossing of column x and row y.
        edge = MARGIN // 2 + 2
        for x in range(world.width):
            cx = self.px((x, 0))[0]
            self._label(str(x), (cx, MARGIN + self.arena_h + edge), font=self.small, color=MUTED)
            self._label(str(x), (cx, MARGIN - edge), font=self.small, color=MUTED)
        for y in range(world.height):
            cy = self.px((0, y))[1]
            self._label(str(y), (MARGIN - edge, cy), font=self.small, color=MUTED)
            self._label(str(y), (MARGIN + self.arena_w + edge, cy), font=self.small, color=MUTED)
        self._label("x→", (MARGIN + self.arena_w + edge, MARGIN + self.arena_h + edge),
                    font=self.small, color=MUTED)
        self._label("y↑", (MARGIN - edge, MARGIN - edge), font=self.small, color=MUTED)

        if delivery:
            for box in world.boxes.values():
                if box.goal is not None:
                    r = self.rect(box.goal, GOAL_FRAC)
                    pygame.draw.rect(s, tuple(int(0.3 * c + 0.7 * 245) for c in box.color), r)
                    pygame.draw.rect(s, box.color, r, 2)
                    self._label(box.box_id, self.px(box.goal), dy=self.cs // 2, font=self.small, color=box.color)

        if self.show_map and not delivery:
            shade = pygame.Surface((self.cs, self.cs), pygame.SRCALPHA)
            shade.fill((0, 0, 0, 70))
            for x in range(world.width):
                for y in range(world.height):
                    v = sel.map.get((x, y))
                    if v == UNKNOWN:
                        s.blit(shade, self.rect((x, y)))
                    elif v == OCCUPIED:
                        pygame.draw.rect(s, (200, 60, 60), self.rect((x, y), 0.6), 2)

        for c in world.obstacles:
            pygame.draw.rect(s, WALL, self.rect(c, 0.8))
        for box in world.boxes.values():
            pygame.draw.rect(s, box.color, self.rect(box.cell, BOX_FRAC), border_radius=2)
            self._label(box.box_id, self.px(box.cell), font=self.small, color=(255, 255, 255))

        # Depth rays
        tl, br = self.px((0, world.height - 1)), self.px((world.width - 1, 0))
        s.set_clip(pygame.Rect(tl, (br[0] - tl[0] + 1, br[1] - tl[1] + 1)))
        for i, b in enumerate(self.sim.bots):
            frame = self.sim.frames.get(b.id)
            if frame is None:
                continue
            col = BOT_COLORS[i % len(BOT_COLORS)]
            alpha_col = col if b is sel else tuple(int(0.35 * c + 0.65 * 245) for c in col)
            origin = self.px(b.cell)
            for ray in frame.rays:
                th = heading_angle(frame.heading) + ray.bearing_rad
                L = ray.range_m / world.cell_size * self.cs
                end = (origin[0] + L * math.cos(th), origin[1] - L * math.sin(th))
                pygame.draw.line(s, alpha_col, origin, end, 1)
        s.set_clip(None)

        if delivery:
            self._draw_jobs(sel)

        # Selected bot's beliefs about objects
        for oid in ([] if delivery else sel.kb.known_objects()):
            bel = sel.kb.belief(oid)
            if bel.cell is None:
                continue
            col = STATUS_COLORS[bel.status]
            r = self.rect(bel.cell, 0.9)
            pygame.draw.rect(s, col, r, 3, border_radius=4)
            if bel.status == Status.REJECTED:
                pygame.draw.line(s, col, r.topleft, r.bottomright, 3)
                pygame.draw.line(s, col, r.topright, r.bottomleft, 3)

        if delivery:
            self._update_radio()
            self._draw_radio_lines()
        # Messages sent last tick
        last = [m for m in self.sim.bus.log if m.tick == self.sim.tick and m.type in MSG_COLORS]
        for m in last:
            src = self.sim.world.bodies[m.sender].cell
            targets = [m.recipient] if m.recipient else [b.id for b in self.sim.bots if b.id != m.sender]
            for t in targets:
                pygame.draw.line(s, MSG_COLORS[m.type], self.px(src), self.px(self.sim.world.bodies[t].cell), 2)

        # Bots
        for i, b in enumerate(self.sim.bots):
            body = world.bodies[b.id]
            c = self.px(body.cell)
            col = BOT_COLORS[i % len(BOT_COLORS)]
            r = int(self.cs * BOT_FRAC / 2)
            pygame.draw.circle(s, col, c, r)
            if b is sel:
                pygame.draw.circle(s, TEXT, c, r + 3, 2)
            th = heading_angle(body.heading)
            tip = (c[0] + (r + 5) * math.cos(th), c[1] - (r + 5) * math.sin(th))
            pygame.draw.line(s, TEXT, c, tip, 3)
            self._label(b.id, c, font=self.small, color=(255, 255, 255))
            if b.goal_id and b.goal_id in world.boxes:
                pygame.draw.line(s, col, c, self.px(world.boxes[b.goal_id].cell), 1)

        if delivery:
            self._sidebar_delivery(sel)
        else:
            self._sidebar(sel)
        self._log()
        pygame.display.flip()

    def _bot_color(self, bot_id: str):
        i = next((i for i, b in enumerate(self.sim.bots) if b.id == bot_id), None)
        return MUTED if i is None else BOT_COLORS[i % len(BOT_COLORS)]

    def _arrow(self, a, b, color, width=2) -> None:
        pa, pb = self.px(a), self.px(b)
        pygame.draw.line(self.screen, color, pa, pb, width)
        ang = math.atan2(pb[1] - pa[1], pb[0] - pa[0])
        for side in (2.6, -2.6):
            tip = (pb[0] + 7 * math.cos(ang + side), pb[1] + 7 * math.sin(ang + side))
            pygame.draw.line(self.screen, color, pb, tip, width)

    def _draw_jobs(self, sel) -> None:
        """The selected bot's view: remaining push jobs, who holds them, where it thinks boxes are."""
        world = self.sim.world
        jobs = sel.jobs()
        for job_id, seg in sorted(jobs.items()):
            box = world.boxes.get(seg.box_id)
            col = box.color if box else MUTED
            active = any(b.current == job_id for b in self.sim.bots)
            self._arrow(seg.start, seg.end, col, 4 if active else 2)
            owner = sel.alloc.owner(job_id)
            mid = self.px(seg.start)
            mid = ((mid[0] + self.px(seg.end)[0]) // 2, (mid[1] + self.px(seg.end)[1]) // 2)
            label = f"{job_id}:{owner or '?'}"
            surf = self.small.render(label, True, self._bot_color(owner) if owner else MUTED)
            bg = surf.get_rect(center=(mid[0], mid[1] - 9))
            pygame.draw.rect(self.screen, BG, bg.inflate(2, 0))
            self.screen.blit(surf, bg)
        # Cells a push jammed on: something nobody has identified yet.
        for cell in set().union(*(bot.unknown for bot in self.sim.bots)):
            r = self.rect(cell, BOX_FRAC)
            pygame.draw.rect(self.screen, MUTED, r, 2)
            self._label("?", self.px(cell), font=self.small, color=MUTED)
        # Any bot whose picture of a box is out of date: outline where it thinks the box is.
        wrong: dict[tuple, list[str]] = {}
        for bot in self.sim.bots:
            for b, cell in bot.box_cells.items():
                if b in world.boxes and world.boxes[b].cell != cell and not world.boxes[b].delivered:
                    wrong.setdefault((b, cell), []).append(bot.id)
        for (b, cell), who in wrong.items():
            col = world.boxes[b].color
            pygame.draw.rect(self.screen, col, self.rect(cell, BOX_FRAC), 2, border_radius=2)
            self._label(f"{b}?", self.px(cell), font=self.small, color=col)
            self._label("".join(who), self.px(cell), dy=self.cs // 2, font=self.small, color=col)

    # ------------------------------------------------------------ radio
    def _update_radio(self) -> None:
        """Turn new radio traffic into readable lines. Every message goes to every other bot."""
        if self._radio_sim is not self.sim:
            self._radio_sim, self._radio_i, self._radio, self._prev_claims = self.sim, 0, [], {}
            self._announced = set()
        log = self.sim.bus.log
        for m in log[self._radio_i:]:
            text = self._describe(m)
            if text:
                self._radio.append((m.tick, m.sender, m.type, text))
        self._radio_i = len(log)

    def _describe(self, m) -> str | None:
        p = m.payload
        if m.type == MsgType.BOX_MOVED:
            why, box, cell = p.get("why"), p["box"], tuple(p["cell"])
            if why == "push":
                return None                     # ordinary push progress, every push
            if why == "missing":
                return f"{box} is NOT at {cell}: help search"
            if why == "found":
                return f"found {box} at {cell}"
            if why == "accident":
                return f"I bumped {box} to {cell}"
            return f"camera: {box} is really at {cell}"
        if m.type == MsgType.ROUTE:
            return f"new route for {p['box']}: " + " ".join(f"{p['box']}{r[0]}" for r in p["route"])
        if m.type == MsgType.CLAIMS:
            unknown = {tuple(c) for c in p.get("unknown", ())}
            new_unknown = unknown - self._announced     # the first bot to report it felt the jam
            self._announced |= unknown
            if new_unknown:
                self._radio.append((m.tick, m.sender, MsgType.BOX_MOVED,
                                    "jammed: something unseen at " + " ".join(map(str, sorted(new_unknown)))))
            key = (tuple(p.get("order") or ()), tuple(p["done"]))
            prev = self._prev_claims.get(m.sender)
            self._prev_claims[m.sender] = key
            if prev == key:
                return None                     # unchanged heartbeat
            mine_done = [j for j in p["done"] if prev and j not in prev[1] and j in prev[0]]
            if mine_done:
                return "finished " + " ".join(mine_done)
            if prev and prev[0] == key[0]:
                return None                     # only learned what others finished
            return "my jobs: " + (" -> ".join(p.get("order") or ()) or "none")
        return None

    def _draw_radio_lines(self) -> None:
        """Lines from the sender to every other bot for news sent in the last few ticks."""
        world = self.sim.world
        for tick, sender, mtype, _ in self._radio[-12:]:
            age = self.sim.tick - tick
            if age > 2:
                continue
            col = self._bot_color(sender)
            width = 3 if mtype in (MsgType.BOX_MOVED, MsgType.ROUTE) else 1
            src = self.px(world.bodies[sender].cell)
            for b in self.sim.bots:
                if b.id != sender:
                    pygame.draw.line(self.screen, col, src, self.px(world.bodies[b.id].cell), width)

    def _sidebar_delivery(self, sel) -> None:
        x = self.arena_w + 2 * MARGIN
        y = MARGIN
        world = self.sim.world
        bots = self.sim.bots
        y = self._text(f"{self.names[self.idx]}   tick {self.sim.tick}", x, y, self.big)
        state = "playing" if self.playing else "paused"
        done = sum(b.delivered for b in world.boxes.values())
        y = self._text(f"{state}  {self.tps:.1f} ticks/s   bumps {world.bumps}", x, y, color=MUTED)
        y = self._text("SPACE play  N step  +/- speed  R restart  TAB scenario", x, y, self.small, MUTED) + 6
        y = self._text(f"energy {self.sim.total_energy:.1f}   delivered {done}/{len(world.boxes)}", x, y, self.big)
        e = sel.energy
        y = self._text(f"drive {e.drive:g}  push {e.push:g}  turn {e.turn:g}  wait {e.wait:g}", x, y,
                       self.small, MUTED) + 4
        for b in bots:
            pygame.draw.circle(self.screen, self._bot_color(b.id), (x + 7, y + 8), 6)
            y = self._text(f"  {b.id}  {world.energy[b.id]:5.1f}  {b.display_mode}", x + 6, y)
            plan = " -> ".join(b.alloc.path) or "-"
            y = self._text(f"      plan: {plan}", x + 6, y, self.small, MUTED)
        y += 6
        y = self._text("Where each bot thinks the boxes are", x, y, self.big)
        y = self._text("box  real    " + "".join(f"{b.id:<8s}" for b in bots), x, y, self.small, MUTED)
        for name in sorted(world.boxes):
            box = world.boxes[name]
            pygame.draw.rect(self.screen, box.color, (x, y + 3, 10, 10))
            real = "goal" if box.delivered else f"{box.cell[0]},{box.cell[1]}"
            self._text(f"  {name}  {real:<7s}", x, y, self.small)
            cx = x + self.small.size("box  real    ")[0]
            for b in bots:
                cell = b.box_cells.get(name)
                ok = box.delivered or (cell == box.cell and name not in b.missing)
                txt = "goal" if box.delivered else "lost" if name in b.missing else f"{cell[0]},{cell[1]}"
                self._text(txt + ("" if ok else " ?"), cx, y, self.small, TEXT if ok else (200, 40, 40))
                cx += self.small.size("x" * 8)[0]
            y += self.small.get_linesize()
        y += 6
        y = self._text("Radio (each message reaches all other bots)", x, y, self.big)
        y = self._text(f"sent {len(self.sim.bus.log)}  lost {self.sim.bus.dropped_count}   "
                       "+ a POSE from every bot every tick", x, y, self.small, MUTED)
        for tick, sender, mtype, text in self._radio[-9:]:
            pygame.draw.circle(self.screen, self._bot_color(sender), (x + 5, y + 8), 4)
            col = TEXT if self.sim.tick - tick <= 2 else MUTED
            y = self._text(f"  t{tick:<3d} {sender} -> all: {text}"[:58], x + 2, y, self.small, col)
        y += 6
        y = self._text("arrow = push job left, label = job:holder (thick = now)", x, y, self.small, MUTED)
        y = self._text("'X?' + ids = bots that still think box X is there", x, y, self.small, MUTED)
        y = self._text("lines between bots = radio news this tick", x, y, self.small, MUTED)

    def _label(self, text, center, dy=0, font=None, color=TEXT):
        surf = (font or self.font).render(text, True, color)
        self.screen.blit(surf, surf.get_rect(center=(center[0], center[1] + dy)))

    def _text(self, text, x, y, font=None, color=TEXT) -> int:
        f = font or self.font
        self.screen.blit(f.render(text, True, color), (x, y))
        return y + f.get_linesize()

    def _sidebar(self, sel) -> None:
        x = self.arena_w + 2 * MARGIN
        y = MARGIN
        y = self._text(f"{self.names[self.idx]}   tick {self.sim.tick}", x, y, self.big)
        state = "playing" if self.playing else "paused"
        y = self._text(f"{state}  {self.tps:.1f} ticks/s   bumps {self.sim.world.bumps}", x, y, color=MUTED)
        y = self._text("SPACE play  N step  1-9 bot  M map", x, y, self.small, MUTED)
        y = self._text("+/- speed  R restart  TAB scenario", x, y, self.small, MUTED) + 8

        for i, b in enumerate(self.sim.bots):
            col = BOT_COLORS[i % len(BOT_COLORS)]
            pygame.draw.circle(self.screen, col, (x + 7, y + 8), 6)
            goal = b.goal_id or "-"
            st = b.kb.belief(b.goal_id).status.value if b.goal_id else ""
            y = self._text(f"  {b.id}  goal:{goal:6s} {st:9s} {b.display_mode}", x + 6, y,
                           color=TEXT if b is sel else MUTED)
        y += 10
        y = self._text(f"What {sel.id} believes:", x, y, self.big)
        for oid in sel.kb.known_objects():
            bel = sel.kb.belief(oid)
            pygame.draw.rect(self.screen, STATUS_COLORS[bel.status], (x, y + 3, 10, 10))
            y = self._text(f"  {oid:6s} {bel.status.value:9s} @{bel.cell}", x + 4, y)
            who = []
            if bel.supporters:
                who.append("yes: " + ",".join(bel.supporters))
            if bel.opponents:
                who.append("no: " + ",".join(bel.opponents))
            y = self._text("      " + "   ".join(who), x + 4, y, self.small, MUTED)
        y += 10
        for st, col in STATUS_COLORS.items():
            if st == Status.UNKNOWN:
                continue
            pygame.draw.rect(self.screen, col, (x, y + 3, 10, 10))
            y = self._text(f"  {st.value}", x + 4, y, self.small, MUTED)
        y = self._text("lines: blue = observation shared, magenta = verification", x, y + 4, self.small, MUTED)

    def _log(self) -> None:
        x = MARGIN
        y = self.arena_h + 2 * MARGIN
        self._text("Events", x, y, self.big)
        y += 24
        width = self.arena_w + SIDEBAR
        events = self.sim.events[-11:]
        self.screen.set_clip(pygame.Rect(x, y, width, LOG_H))
        for tick, who, text in events:
            i = next(i for i, b in enumerate(self.sim.bots) if b.id == who)
            pygame.draw.circle(self.screen, BOT_COLORS[i % len(BOT_COLORS)], (x + 6, y + 8), 5)
            y = self._text(f"  t{tick:<4d}{who}: {text}", x + 4, y, self.small)
        self.screen.set_clip(None)

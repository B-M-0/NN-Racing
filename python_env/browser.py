"""Browse procedural circuits, keep the ones you like, and choose which track
training runs on.

    python python_env/browser.py

Two views, toggled with TAB:
  BROWSE   candidate circuits generated from consecutive seeds. Nothing is
           written to disk until you press S.
  LIBRARY  tracks you have saved, plus the hand-drawn `original`.

  arrows  move          TAB  switch view        ENTER  train on this track
  N / P   page seeds    S    save candidate     DEL    delete from library
  R       random page   [ ]  looser / tighter corners     ESC  quit
"""

import random
import sys

import pygame

import generate_track as gen
import render
import tracks as track_lib

COLS, ROWS = 3, 2
PER_PAGE = COLS * ROWS
CELL_W, CELL_H = 370, 208
LABEL_H = 30
PAD = 14
HEADER_H = 64
FOOTER_H = 62

WIDTH = COLS * CELL_W + (COLS + 1) * PAD
HEIGHT = HEADER_H + ROWS * (CELL_H + LABEL_H) + (ROWS + 1) * PAD + FOOTER_H

BG = (18, 18, 22)
PANEL = (32, 32, 38)
SELECT = (255, 190, 60)
ACTIVE = (0, 220, 120)
SAVED = (90, 150, 255)
DIM = (130, 130, 140)
FAILED = (200, 70, 70)

CACHE_LIMIT = 24


class Browser:
    def __init__(self):
        self.mode = "browse"
        self.base_seed = 1
        self.cursor = 0
        self.max_turn = 14.0
        self.cache = {}      # seed -> Circuit or "failed"
        self.thumbs = {}     # key -> scaled Surface
        self.order = []      # cache insertion order, for eviction
        self.status = "Generating..."
        self.confirm = None
        self.library = track_lib.list_tracks()
        self.active = track_lib.get_active()

    # ---------------------------------------------------------- data

    def page_seeds(self):
        return list(range(self.base_seed, self.base_seed + PER_PAGE))

    def pending_seed(self):
        """Next visible seed with no cache entry, or None when the page is full."""
        for seed in self.page_seeds():
            if (seed, self.max_turn) not in self.cache:
                return seed
        return None

    def generate_one(self, seed):
        key = (seed, self.max_turn)
        try:
            circuit = gen.generate(seed, max_turn=self.max_turn)
        except SystemExit:
            self.cache[key] = "failed"
        else:
            self.cache[key] = circuit
            self.thumbs[key] = self.make_thumb(circuit.surface, circuit.gates, circuit.spawn)
        self.order.append(key)
        while len(self.order) > CACHE_LIMIT:
            old = self.order.pop(0)
            self.cache.pop(old, None)
            self.thumbs.pop(old, None)

    def make_thumb(self, surface, gates, spawn):
        w, h = surface.get_size()
        scale = min(CELL_W / w, CELL_H / h)
        marked = surface.copy()
        for a, b in gates:
            pygame.draw.line(marked, render.GATE, a, b, 3)
        pygame.draw.circle(marked, ACTIVE, (int(spawn[0]), int(spawn[1])), 10, 3)
        return pygame.transform.smoothscale(marked, (int(w * scale), int(h * scale)))

    def library_thumb(self, files):
        key = ("lib", files.name)
        if key in self.thumbs:
            return self.thumbs[key]
        surface = pygame.image.load(str(files.png)).convert()
        try:
            spawn, gates = track_lib.read_data(files.data)
        except (OSError, ValueError, IndexError):
            spawn, gates = (0, 0), []
        thumb = self.make_thumb(surface, gates, spawn)
        self.thumbs[key] = thumb
        return thumb

    def cells(self):
        """(title, subtitle, thumb, badge, badge_colour) for each visible cell."""
        out = []
        if self.mode == "browse":
            for seed in self.page_seeds():
                key = (seed, self.max_turn)
                entry = self.cache.get(key)
                name = gen.name_for(seed)
                if entry is None:
                    out.append((name, "generating...", None, "", DIM))
                elif entry == "failed":
                    out.append((name, "no drivable layout", None, "FAILED", FAILED))
                else:
                    sub = f"{entry.length:.0f}px  {len(entry.gates)} gates"
                    if self.active == name:
                        badge, colour = "ACTIVE", ACTIVE
                    elif track_lib.exists(name):
                        badge, colour = "SAVED", SAVED
                    else:
                        badge, colour = "", DIM
                    out.append((name, sub, self.thumbs.get(key), badge, colour))
        else:
            page = self.library[self.page_start():self.page_start() + PER_PAGE]
            for files in page:
                try:
                    _, gates = track_lib.read_data(files.data)
                    sub = f"{len(gates)} gates"
                except (OSError, ValueError, IndexError):
                    sub = "unreadable"
                badge, colour = ("ACTIVE", ACTIVE) if files.name == self.active else ("", DIM)
                out.append((files.name, sub, self.library_thumb(files), badge, colour))
        return out

    def page_start(self):
        return (self.cursor // PER_PAGE) * PER_PAGE

    def selected_name(self):
        if self.mode == "browse":
            return gen.name_for(self.page_seeds()[self.cursor])
        if not self.library:
            return None
        return self.library[self.cursor].name

    def selected_circuit(self):
        seed = self.page_seeds()[self.cursor]
        entry = self.cache.get((seed, self.max_turn))
        return entry if entry not in (None, "failed") else None

    # ---------------------------------------------------------- actions

    def refresh_library(self):
        self.library = track_lib.list_tracks()
        self.active = track_lib.get_active()

    def save_selected(self):
        if self.mode != "browse":
            self.status = "Already saved - this is the library"
            return None
        circuit = self.selected_circuit()
        if circuit is None:
            self.status = "Nothing to save for this seed"
            return None
        name = gen.name_for(circuit.seed)
        files = track_lib.save(name, circuit.surface, circuit.spawn, circuit.gates)
        self.refresh_library()
        self.status = f"Saved {name}"
        return files

    def activate_selected(self):
        name = self.selected_name()
        if name is None:
            self.status = "Nothing selected"
            return
        if not track_lib.exists(name):
            if self.save_selected() is None:
                return
        track_lib.set_active(name)
        self.refresh_library()
        self.status = f"Training will use '{name}'  (train.py / watch.py, no --track needed)"

    def delete_selected(self):
        name = self.selected_name()
        if self.mode != "library" or name is None:
            self.status = "Switch to the library view to delete"
            return
        if name == track_lib.ORIGINAL:
            self.status = "'original' is hand-drawn and cannot be deleted"
            return
        if self.confirm != name:
            self.confirm = name
            self.status = f"Delete {name}? Press Y to confirm"
            return
        track_lib.delete(name)
        self.thumbs.pop(("lib", name), None)
        self.confirm = None
        self.refresh_library()
        self.cursor = min(self.cursor, max(0, len(self.library) - 1))
        self.status = f"Deleted {name}"

    def move(self, dx, dy):
        limit = PER_PAGE if self.mode == "browse" else max(1, len(self.library))
        if self.mode == "browse":
            self.cursor = (self.cursor + dx + dy * COLS) % limit
        else:
            self.cursor = max(0, min(limit - 1, self.cursor + dx + dy * COLS))
        self.confirm = None

    def page(self, delta):
        if self.mode == "browse":
            self.base_seed = max(1, self.base_seed + delta * PER_PAGE)
            self.status = f"Seeds {self.base_seed}-{self.base_seed + PER_PAGE - 1}"
        else:
            self.cursor = max(0, min(max(0, len(self.library) - 1),
                                     self.cursor + delta * PER_PAGE))
        self.confirm = None

    def set_max_turn(self, delta):
        self.max_turn = max(6.0, min(40.0, self.max_turn + delta))
        self.cursor = min(self.cursor, PER_PAGE - 1)
        self.status = f"max-turn {self.max_turn:.0f} deg - regenerating page"


# ---------------------------------------------------------------- drawing

def draw(screen, ui, fonts):
    screen.fill(BG)

    head = (f"BROWSE  seeds {ui.base_seed}-{ui.base_seed + PER_PAGE - 1}   "
            f"max-turn {ui.max_turn:.0f}deg"
            if ui.mode == "browse" else
            f"LIBRARY  {len(ui.library)} tracks")
    screen.blit(fonts["hud"].render(head, True, (235, 235, 240)), (PAD, 14))
    screen.blit(fonts["small"].render(f"active: {ui.active}", True, ACTIVE), (PAD, 40))

    for i, (title, sub, thumb, badge, badge_colour) in enumerate(ui.cells()):
        col, row = i % COLS, i // COLS
        x = PAD + col * (CELL_W + PAD)
        y = HEADER_H + PAD + row * (CELL_H + LABEL_H + PAD)
        cell = pygame.Rect(x, y, CELL_W, CELL_H + LABEL_H)

        pygame.draw.rect(screen, PANEL, cell, border_radius=6)
        if i == (ui.cursor if ui.mode == "browse" else ui.cursor - ui.page_start()):
            pygame.draw.rect(screen, SELECT, cell, 3, border_radius=6)

        if thumb is not None:
            tx = x + (CELL_W - thumb.get_width()) // 2
            ty = y + (CELL_H - thumb.get_height()) // 2
            screen.blit(thumb, (tx, ty))
        else:
            msg = fonts["small"].render(sub, True, badge_colour or DIM)
            screen.blit(msg, (x + (CELL_W - msg.get_width()) // 2, y + CELL_H // 2))

        label_y = y + CELL_H + 6
        screen.blit(fonts["label"].render(title, True, (235, 235, 240)), (x + 10, label_y))
        sub_surf = fonts["small"].render(sub, True, DIM)
        screen.blit(sub_surf, (x + 10 + fonts["label"].size(title)[0] + 12, label_y + 1))
        if badge:
            b = fonts["label"].render(badge, True, badge_colour)
            screen.blit(b, (x + CELL_W - b.get_width() - 10, label_y))

    foot_y = HEIGHT - FOOTER_H + 8
    screen.blit(fonts["small"].render(ui.status, True, SELECT), (PAD, foot_y))
    keys = ("arrows move   TAB view   N/P page   R random   [ ] corners   "
            "S save   ENTER train on this   DEL delete   ESC quit")
    screen.blit(fonts["small"].render(keys, True, DIM), (PAD, foot_y + 22))


# ---------------------------------------------------------------- driver

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("NN-Racing - track browser")
    clock = pygame.time.Clock()
    fonts = render.fonts()
    ui = Browser()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                key = event.key
                if key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif key == pygame.K_TAB:
                    ui.mode = "library" if ui.mode == "browse" else "browse"
                    ui.cursor, ui.confirm = 0, None
                    ui.refresh_library()
                elif key == pygame.K_LEFT:
                    ui.move(-1, 0)
                elif key == pygame.K_RIGHT:
                    ui.move(1, 0)
                elif key == pygame.K_UP:
                    ui.move(0, -1)
                elif key == pygame.K_DOWN:
                    ui.move(0, 1)
                elif key in (pygame.K_n, pygame.K_PAGEDOWN):
                    ui.page(1)
                elif key in (pygame.K_p, pygame.K_PAGEUP):
                    ui.page(-1)
                elif key == pygame.K_r:
                    ui.base_seed = random.randint(1, 900000)
                    ui.status = f"Seeds {ui.base_seed}-{ui.base_seed + PER_PAGE - 1}"
                elif key == pygame.K_LEFTBRACKET:
                    ui.set_max_turn(-4)
                elif key == pygame.K_RIGHTBRACKET:
                    ui.set_max_turn(4)
                elif key == pygame.K_s:
                    ui.save_selected()
                elif key == pygame.K_RETURN:
                    ui.activate_selected()
                elif key == pygame.K_DELETE:
                    ui.delete_selected()
                elif key == pygame.K_y and ui.confirm:
                    ui.delete_selected()

        # One circuit per frame keeps the window responsive while a page fills.
        if ui.mode == "browse":
            seed = ui.pending_seed()
            if seed is not None:
                ui.generate_one(seed)
            elif ui.status == "Generating...":
                ui.status = "Ready"

        draw(screen, ui, fonts)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()

"""Pygame drawing helpers. Visualisation only - no physics lives here."""

import pygame

ORANGE = (255, 165, 0)
CAR_BODY = (200, 0, 0)
CAR_BEST = (0, 220, 120)
CAR_DEAD = (90, 90, 90)
SENSOR = (60, 90, 255)
GATE = (255, 255, 0)
GATE_ACTIVE = (0, 255, 0)
TEXT = (255, 255, 255)


def fonts():
    return {
        "hud": pygame.font.SysFont("Consolas", 18, bold=True),
        "label": pygame.font.SysFont("Arial", 14, bold=True),
        "small": pygame.font.SysFont("Arial", 13),
    }


def draw_checkpoints(surface, track, active_index=None, font=None):
    gates = track.checkpoints
    for i, gate in enumerate(gates):
        colour = GATE_ACTIVE if i == active_index else GATE
        pygame.draw.line(surface, colour, (gate.a.x, gate.a.y), (gate.b.x, gate.b.y), 2)
        if font is not None:
            surface.blit(font.render(str(i + 1), True, colour), (gate.a.x, gate.a.y - 18))


def draw_car(surface, car, car_config, colour=CAR_BODY, sensors=False):
    if sensors:
        for point in car.sensor_points:
            pygame.draw.line(surface, SENSOR, (car.pos.x, car.pos.y), (point.x, point.y), 1)
            pygame.draw.circle(surface, CAR_BODY, (int(point.x), int(point.y)), 3)

    corners = car.corners(car_config)
    pygame.draw.polygon(surface, colour, corners)
    # Nose marker so the heading is readable at a glance.
    pygame.draw.line(surface, ORANGE, corners[0], corners[1], 3)


def draw_lines(surface, font, lines, origin=(15, 15), colour=TEXT, spacing=20):
    x, y = origin
    for i, line in enumerate(lines):
        surface.blit(font.render(line, True, colour), (x, y + i * spacing))

"""Draws the world around one snake. Reads the state and never changes it."""

import math

import numpy as np
import pygame

from sim import size
from sim.state import body_points

BACKGROUND = (18, 22, 30)
OUTSIDE = (58, 20, 28)
GRID = (30, 36, 47)
EDGE = (200, 60, 70)
FOOD = (255, 205, 90)
TEXT = (235, 238, 245)
SNAKES = [(88, 196, 160), (236, 122, 96), (120, 150, 245), (214, 130, 220), (150, 205, 90)]
GRID_SIZE = 100       # units between background lines
VIEW_HEIGHT = 700.0   # units visible from top to bottom for a new snake


class Renderer:
    def __init__(self, screen, cfg):
        self.screen = screen
        self.cfg = cfg
        self.centre = np.zeros(2)
        self.zoom = 1.0  # pixels per unit

    def draw(self, state, previous_head, follow=0, alpha=1.0):
        """Draw with the camera on snake `follow`.

        The screen refreshes more often than the game ticks, so heads are drawn
        `alpha` (0 to 1) of the way from their previous position to the current one.
        """
        heads = previous_head + alpha * (state.head - previous_head)
        self.centre = heads[follow]
        thickness = size.scale(self.cfg, state.length[follow])
        self.zoom = self.screen.get_height() / (VIEW_HEIGHT * thickness**0.5)

        self._draw_arena()
        self._draw_food(state)
        for i in range(len(state.alive)):
            behind = np.linalg.norm(state.head[i] - heads[i])
            self._draw_snake(state, i, heads[i], behind)
        self._draw_minimap(heads, follow)

    # --- Coordinates ---

    def to_screen(self, points):
        """World to pixels. World y points up, screen y points down."""
        middle = np.array(self.screen.get_size()) / 2
        return middle + (np.asarray(points) - self.centre) * self.zoom * [1, -1]

    def _visible(self, pixels, margin):
        size = np.array(self.screen.get_size())
        return np.all((pixels > -margin) & (pixels < size + margin), axis=-1)

    # --- Pieces ---

    def _draw_arena(self):
        self.screen.fill(OUTSIDE)
        middle = self.to_screen([0.0, 0.0])
        arena_px = self.cfg.arena_radius * self.zoom
        pygame.draw.circle(self.screen, BACKGROUND, middle, arena_px)
        self._draw_grid()
        pygame.draw.circle(self.screen, EDGE, middle, arena_px, width=4)

    def _draw_grid(self):
        limit = self.cfg.arena_radius
        for at in np.arange(-limit, limit + 1, GRID_SIZE):
            half = math.sqrt(max(0.0, limit**2 - at**2))  # stop the line at the edge
            for ends in ([(at, -half), (at, half)], [(-half, at), (half, at)]):
                start, end = self.to_screen(ends)
                pygame.draw.line(self.screen, GRID, start, end)

    def _draw_food(self, state):
        there = state.food_value > 0
        pixels = self.to_screen(state.food_pos[there])
        radii = self.cfg.food_radius * self.zoom * np.ones(len(pixels))
        radii[np.flatnonzero(there) >= self.cfg.n_food] *= 1.5  # food from dead snakes
        seen = self._visible(pixels, radii.max(initial=0.0))
        for p, r in zip(pixels[seen], radii[seen]):
            pygame.draw.circle(self.screen, FOOD, p, r)

    def _draw_snake(self, state, i, head, behind):
        """`behind` is how far the drawn head trails the true head, along the path."""
        points = body_points(state, i)
        from_true_head = state.since_point[i] + np.arange(len(points)) * self.cfg.point_spacing
        points = points[from_true_head >= behind]  # hide points the drawn head hasn't reached

        size_px = size.radius(self.cfg, state.length[i]) * self.zoom
        colour = SNAKES[i % len(SNAKES)] if state.alive[i] else (110, 110, 120)
        rim = tuple(c * 6 // 10 for c in colour)
        pixels = self.to_screen(np.vstack([head, points]))
        pixels = pixels[self._visible(pixels, size_px)][::-1]  # tail first, head on top
        if state.boosting[i] and state.alive[i]:
            for p in pixels:
                pygame.draw.circle(self.screen, (255, 250, 200), p, size_px * 1.25)
        for p in pixels:
            pygame.draw.circle(self.screen, rim, p, size_px)
        for p in pixels:
            pygame.draw.circle(self.screen, colour, p, size_px * 0.8)
        self._draw_eyes(self.to_screen(head), state.heading[i], size_px)

    def _draw_eyes(self, head_px, heading, size):
        for side in (-0.6, 0.6):
            angle = heading + side
            eye = head_px + 0.6 * size * np.array([math.cos(angle), -math.sin(angle)])
            pygame.draw.circle(self.screen, (255, 255, 255), eye, size * 0.3)
            pygame.draw.circle(self.screen, (20, 20, 30), eye, size * 0.15)

    def _draw_minimap(self, heads, follow):
        size = 50
        middle = np.array(self.screen.get_size()) - size - 15
        pygame.draw.circle(self.screen, BACKGROUND, middle, size)
        pygame.draw.circle(self.screen, EDGE, middle, size, width=1)
        for i, head in enumerate(heads):
            dot = middle + head / self.cfg.arena_radius * size * [1, -1]
            pygame.draw.circle(self.screen, SNAKES[i % len(SNAKES)], dot, 4 if i == follow else 2)

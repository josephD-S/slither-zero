"""Play the game yourself, or watch snakes play.

    python -m viz.app
    python -m viz.app --snakes 30 --random 0.2 --hunters 0.5
"""

import argparse
import time

import numpy as np
import pygame

from opponents.hunter_snake import HunterSnake
from opponents.mix import make_opponents
from sim.physics import BOOST, LEFT, RIGHT, STRAIGHT
from sim.world import World
from viz.renderer import BACKGROUND, SNAKES, TEXT, Renderer

FPS = 60
WATCH_SPEEDS = [1, 2, 4, 8]


class Keyboard:
    """A controller: left and right (or A and D) steer, up, W or Space boosts."""

    name = "you"

    def act(self, world, i):
        keys = pygame.key.get_pressed()
        left = keys[pygame.K_LEFT] or keys[pygame.K_a]
        right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
        boost = keys[pygame.K_UP] or keys[pygame.K_w] or keys[pygame.K_SPACE]
        steer = STRAIGHT if left == right else LEFT if left else RIGHT
        return steer + BOOST if boost else steer


class App:
    """mode is "menu", "play" or "watch"."""

    def __init__(self, seed, n_snakes=20, random_fraction=0.25, hunter_fraction=0.25):
        pygame.init()
        pygame.display.set_caption("Slither RL")
        self.screen = pygame.display.set_mode((1000, 700), pygame.RESIZABLE)
        self.small = pygame.font.Font(None, 26)
        self.big = pygame.font.Font(None, 72)
        self.world = World(n_snakes=n_snakes, seed=seed)
        self.fractions = (random_fraction, hunter_fraction)
        self.renderer = Renderer(self.screen, self.world.cfg)
        self.seed = seed
        self.mode = "menu"
        self.buttons = {}
        self.running = True

    # --- Game flow ---

    def start(self, mode):
        self.mode = mode
        self.controllers = self.make_controllers(mode)
        self.follow = 0  # the snake the camera is on
        self.world.reset(self.seed)
        self.seed += 1  # the next game is different
        self.best = 0.0
        self.paused = False
        self.speed = 1
        self.unspent = 0.0  # game seconds waiting to be simulated
        self.life_start = np.zeros(self.world.n_snakes, dtype=int)
        self.life_over = np.zeros(self.world.n_snakes, dtype=bool)
        self.begin_life()

    def make_controllers(self, mode):
        """Snake 0 is you, or a hunter. Then scripted snakes, hunters and random ones."""
        first = Keyboard() if mode == "play" else HunterSnake()
        return [first] + make_opponents(self.world.n_snakes - 1, self.seed, *self.fractions)

    def begin_life(self):
        """Respawn everyone who is dead, including the snake we are following."""
        self.world.respawn_dead()
        self.previous_head = self.world.state.head.copy()
        self.life_start[self.life_over] = self.world.tick
        self.life_over[:] = False

    @property
    def dead(self):
        return not self.world.state.alive[self.follow]

    def tick(self):
        self.begin_life()  # when you die in play mode, ticks stop until you press Enter
        self.world.step([c.act(self.world, i) for i, c in enumerate(self.controllers)])
        self.life_over = ~self.world.state.alive
        self.best = max(self.best, self.world.state.length[self.follow])

    def advance(self, seconds):
        """Run as many fixed-length ticks as fit in the time that has passed."""
        if self.paused or (self.dead and self.mode == "play"):
            return
        tick_seconds = 1 / self.world.cfg.ticks_per_second
        self.unspent += min(seconds, 0.1) * self.speed  # the cap avoids a jump after a stall
        while self.unspent >= tick_seconds:
            self.unspent -= tick_seconds
            self.tick()
            if self.dead and self.mode == "play":
                self.unspent = 0.0

    # --- Input ---

    def handle(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and self.mode == "menu":
            for name, box in self.buttons.items():
                if box.collidepoint(event.pos):
                    self.choose(name)
        elif event.type == pygame.KEYDOWN:
            self.handle_key(event.key)

    def handle_key(self, key):
        if self.mode == "menu":
            choices = {pygame.K_p: "Play", pygame.K_w: "Watch", pygame.K_ESCAPE: "Quit"}
            self.choose(choices.get(key))
        elif key == pygame.K_ESCAPE:
            self.mode = "menu"
        elif key == pygame.K_p:
            self.paused = not self.paused
        elif key == pygame.K_RETURN and self.mode == "play" and self.dead:
            self.begin_life()
        elif key == pygame.K_TAB and self.mode == "watch":
            self.follow = (self.follow + 1) % self.world.n_snakes
            self.best = self.world.state.length[self.follow]
        elif key in (pygame.K_UP, pygame.K_DOWN) and self.mode == "watch":
            change = 1 if key == pygame.K_UP else -1
            at = WATCH_SPEEDS.index(self.speed) + change
            self.speed = WATCH_SPEEDS[max(0, min(at, len(WATCH_SPEEDS) - 1))]

    def choose(self, name):
        if name == "Quit":
            self.running = False
        elif name in ("Play", "Watch"):
            self.start(name.lower())

    # --- Drawing ---

    def draw(self):
        if self.mode == "menu":
            self.draw_menu()
        else:
            self.draw_game()
        pygame.display.flip()

    def text(self, words, font, centre=None, topleft=None):
        image = font.render(words, True, TEXT)
        box = image.get_rect(center=centre) if centre else image.get_rect(topleft=topleft)
        self.screen.blit(image, box)

    def draw_menu(self):
        self.screen.fill(BACKGROUND)
        x, y = self.screen.get_rect().center
        self.text("Slither RL", self.big, centre=(x, y - 150))
        labels = {"Play": "Play  (P)", "Watch": "Watch a snake  (W)", "Quit": "Quit  (Esc)"}
        for row, (name, label) in enumerate(labels.items()):
            box = pygame.Rect(0, 0, 260, 52)
            box.center = (x, y - 40 + 70 * row)
            hover = box.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(self.screen, SNAKES[0], box, width=0 if hover else 2, border_radius=10)
            self.text(label, self.small, centre=box.center)
            self.buttons[name] = box

    def draw_game(self):
        alpha = 1.0 if self.dead else self.unspent * self.world.cfg.ticks_per_second
        self.renderer.draw(self.world.state, self.previous_head, follow=self.follow, alpha=alpha)
        self.draw_stats()
        x, y = self.screen.get_rect().center
        if self.paused:
            self.text("Paused", self.big, centre=(x, y - 120))
        elif self.dead and self.mode == "play":
            self.text("You died", self.big, centre=(x, y - 120))
            self.text("Enter to play again, Esc for menu", self.small, centre=(x, y - 70))

    def draw_stats(self):
        seconds = (self.world.tick - self.life_start[self.follow]) / self.world.cfg.ticks_per_second
        lengths = self.world.state.length
        rank = 1 + np.sum(lengths > lengths[self.follow])
        lines = [
            f"Length  {lengths[self.follow]:.0f}",
            f"Rank  {rank} of {len(lengths)}",
            f"Best  {self.best:.0f}",
            f"Time  {seconds:.0f}s",
        ]
        if self.mode == "watch":
            lines.append(f"Watching snake {self.follow} ({self.controllers[self.follow].name}), {self.speed}x speed")
        for row, line in enumerate(lines):
            self.text(line, self.small, topleft=(15, 15 + 24 * row))
        keys = "Left/Right steer   Up or Space boost" if self.mode == "play" else "Tab next snake   Up/Down speed"
        height = self.screen.get_height()
        self.text(f"{keys}   P pause   Esc menu", self.small, topleft=(15, height - 32))

    def run(self):
        clock = pygame.time.Clock()
        while self.running:
            seconds = clock.tick(FPS) / 1000
            for event in pygame.event.get():
                self.handle(event)
            if self.mode != "menu":
                self.advance(seconds)
            self.draw()
        pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=None, help="default: different every run")
    parser.add_argument("--snakes", type=int, default=20)
    parser.add_argument("--random", type=float, default=0.25, help="share that act randomly")
    parser.add_argument("--hunters", type=float, default=0.25, help="share that hunt others")
    args = parser.parse_args()
    if args.random + args.hunters > 1:
        parser.error("--random and --hunters can't add up to more than 1")
    seed = int(time.time()) if args.seed is None else args.seed
    App(seed, args.snakes, args.random, args.hunters).run()

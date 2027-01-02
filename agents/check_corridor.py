import matplotlib.pyplot as plt
import numpy as np

from agents.linear_agent import LinearREINFORCEAgent
from viz.learning_curves import plot_p_right
import matplotlib.pyplot as plt

class Corridor:
    def __init__(self):
        self.state = 0
        self.steps = 0
        self.max_steps = 1000

    def get_observation_size(self):
        return 1

    def get_action_size(self):
        return 2

    def step(self, action): 
        # actions: 0 (left), 1 (right)
        done = False 
        next_state = None
        truncated = False
        if action == 0: # Left
            if self.state == 0:
                next_state = 0 
            elif self.state == 1:
                next_state = 2 
            elif self.state == 2:
                next_state = 1
        else: # Right
            if self.state == 0: 
                next_state = 1
            elif self.state == 1:
                next_state = 0 
            elif self.state == 2:
                next_state = 3 
                done = True

        self.steps += 1
        if self.steps >= self.max_steps and not done:
            truncated = True


        self.state = next_state

        return np.array([1.0]), -1, done, truncated, None

    def reset(self, seed=0):
        self.steps = 0
        self.state = 0
        return np.array([1.0], dtype=np.float32), None # None for info

    def run_episode(self, p_right, rng):
        self.reset()
        done = False
        truncated = False
        total_reward = 0
        steps = 0
        while not done and not truncated: 
            # Pick action
            if p_right > rng.random():
                action = 1
            else:
                action = 0

            # Take action
            observation, reward, done, truncated, _ = self.step(action)

            # Record stats
            total_reward += reward 
            steps += 1


        return total_reward 

    def run_test_experiment(self):
        EPISODES = 10000
        p_rights = [0.5, 0.59, 0.95]


        for p_right in p_rights:
            ep_avg_return = 0
            rng = np.random.default_rng(0)
            for _ in range(EPISODES):
                ep_avg_return += self.run_episode(p_right, rng)
            avg_return = ep_avg_return / EPISODES 

            print(f"Average return for p_right: {p_right} = {avg_return}")


def train_one_seed(theta_start, seed, episodes):
    """Train one new agent and return p(right) after each episode."""
    rng = np.random.default_rng(seed)
    agent = LinearREINFORCEAgent(Corridor(), ALPHA_W, ALPHA_T, GAMMA, 1, rng)
    agent.theta = np.array(theta_start)  # (2 actions, 1 feature)

    p_right = []
    for _ in range(episodes):
        agent.learn()  # one episode: theta and w carry over to the next call
        p_right.append(agent.policy(np.array([1.0]))[1])
    return p_right


if __name__ == "__main__":
    GAMMA = 1
    ALPHA_T = 2**-12
    ALPHA_W = 2**-6
    EPISODES = 5000
    SEEDS = 5
    BEST = 2 - 2**0.5  # maximises J(p) = -2(2 - p) / (p(1 - p))

    # Each theta is [[left], [right]]
    starts = {"start 0.05": [[1.47], [-1.47]],
              "start 0.95": [[-1.47], [1.47]]}

    Corridor().run_test_experiment()

    results = {}
    for label, theta_start in starts.items():
        results[label] = np.array([train_one_seed(theta_start, seed, EPISODES)
                                   for seed in range(SEEDS)])
        # Average the last 1,000 episodes, since p(right) keeps jittering
        print(label, "final p(right) per seed:", results[label][:, -1000:].mean(axis=1).round(3))

    plot_p_right(results, best=BEST)
    plt.show()

from envs.single import SlitherEnv
import numpy as np
import time 
import matplotlib.pyplot as plt

class LinearREINFORCEAgent:
    # REINFORCE with Baseline
    def __init__(self, env, alpha_w, alpha_t, gamma, episodes, rng):
        self.env = env
        self.env.reset(seed=0) # first life: builds the whole arena
        self.rng = rng
        self.alpha_w = alpha_w
        self.alpha_t = alpha_t
        self.gamma = gamma 
        self.episodes = episodes
        self.state_size = self.env.get_observation_size()
        self.action_size = self.env.get_action_size()
        self.theta = np.zeros((self.action_size, self.state_size)) 
        self.w = np.zeros(self.state_size)

    def policy(self, obs):
        prefs = self.theta @ obs # Gives a row of (6,), the preferences for each action
        S = np.sum(np.e**prefs)

        pi = np.e**prefs / S

        return pi

    def episode(self):
        obs, info = self.env.reset()

        states, actions, rewards = [], [], []        
        truncated = False
        terminal = False
        final_obs = None

        while not terminal and not truncated:
            pi = self.policy(obs)
            action = self.rng.choice(self.action_size, p=pi)
            next_obs, reward, terminal, truncated, info = self.env.step(action)

            states.append(obs) # t
            actions.append(action) # t
            rewards.append(reward) # t+1
            obs = next_obs
        
        if truncated:
            final_obs = next_obs # T
    

        return states, actions, rewards, truncated, final_obs

    def compute_ln_pi(self, state, action):
        grads = np.zeros((self.action_size, self.state_size))
        pi = self.policy(state)
        for a in range(self.action_size):
            if a == action:
                grads[a] = (1 - pi[a]) * state
            else:
                grads[a] = (-pi[a]) * state

        return grads
        # Return (6, 23) matrix 


    def learn(self):
        total_rewards = []

        for ep in range(self.episodes):
            states, actions, rewards, truncated, final_obs = self.episode()

            total_rewards.append(sum(rewards))

            if truncated:
                G = self.w @ final_obs
            else:
                G = 0

            rewards = rewards[::-1]

            for t, (state, action) in enumerate(zip(states[::-1], actions[::-1])): # From t=T-1 to 0
                G = rewards[t] + self.gamma * G

                TD = G - self.w @ state # TD error

                self.w += self.alpha_w * TD * state # Linear so grads just the state vector
                self.theta += self.alpha_t * TD * self.compute_ln_pi(state, action) # No gamma^t 
            
        return total_rewards
    

if __name__ == "__main__":
    env = SlitherEnv()
    ALPHA_W = 1e-3
    ALPHA_T = 1e-5
    GAMMA = 0.99
    EPISODES = 1000
    SEED = 0
    rng = np.random.default_rng(SEED)

    learner = LinearREINFORCEAgent(env, ALPHA_W, ALPHA_T, GAMMA, EPISODES, rng)

    total_rewards = learner.learn()

    plt.plot(total_rewards)
    plt.show()
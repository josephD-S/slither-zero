from agents.linear_agent import LinearREINFORCEAgent 
from envs.single import SlitherEnv
import numpy as np

if __name__ == "__main__":
    env = SlitherEnv()
    ALPHA_W = 1e-3
    ALPHA_T = 1e-5
    GAMMA = 0.99
    EPISODES = 1
    SEED = 1
    rng = np.random.default_rng(SEED)

    agent = LinearREINFORCEAgent(env, ALPHA_W, ALPHA_T, GAMMA, EPISODES, rng)

    agent.theta = rng.normal(0, 1, (agent.action_size, agent.state_size))

    random_state = rng.uniform(-1, 1, agent.state_size)

    nudge = 1e-5

    slopes = np.zeros(agent.theta.shape)

    # ln pi(0|s)

    for a in range(agent.action_size):
        grads = agent.compute_ln_pi(random_state, a)
        for b, row in enumerate(agent.theta):
            for k, col in enumerate(row):
                agent.theta[b, k] += nudge 
                up = np.log(agent.policy(random_state)[a])
                agent.theta[b, k] -= 2 * nudge 
                down = np.log(agent.policy(random_state)[a])
                slopes[b, k] = (up - down) / (2*nudge)
                agent.theta[b, k] += nudge 

        print(np.abs(grads - slopes).max())
    


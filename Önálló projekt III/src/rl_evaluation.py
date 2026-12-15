import numpy as np

from rl_env import TradingEnv
from rl_agent import select_action

from tqdm.auto import tqdm


def evaluate_dqn(
    network,
    par,
    n_episodes=200,
    seed=10000,
):
    """
    Evaluate a trained DQN using its greedy policy.

    No exploration or network optimization is
    performed during evaluation.
    """

    if n_episodes < 2:
        raise ValueError("At least two episodes are required.")

    env = TradingEnv(par)
    rng = np.random.default_rng(seed)

    wealths = []
    rewards = []
    halts = []
    episode_lengths = []

    # Display Monte Carlo evaluation progress.
    for i in tqdm(
        range(n_episodes),
        desc="DQN evaluation",
        unit="episode",
    ):

        # Use reproducible evaluation seeds,
        # separate from the training episodes.
        obs, info = env.reset(seed=seed + i)

        done = False
        total_reward = 0.0
        steps = 0

        while not done:

            # Pure exploitation: no random exploration.
            action = select_action(
                network,
                obs,
                info["action_mask"],
                epsilon=0.0,
                rng=rng,
            )

            obs, reward, done, info = env.step(action)

            total_reward += reward
            steps += 1

        wealths.append(info["terminal_wealth"])
        rewards.append(total_reward)
        halts.append(info["halted"])
        episode_lengths.append(steps)

    wealths = np.asarray(wealths)
    rewards = np.asarray(rewards)

    # Original exponential utility of the HJB problem.
    utilities = -np.exp(-par.alpha * wealths)

    mean_utility = utilities.mean()

    # Monte Carlo standard error.
    utility_se = (
        utilities.std(ddof=1) / np.sqrt(n_episodes)
    )

    # Monetary certainty equivalent.
    ce = -np.log(-mean_utility) / par.alpha

    return {
        "mean_reward": rewards.mean(),
        "mean_utility": mean_utility,
        "utility_se": utility_se,
        "ci_low": mean_utility - 1.96 * utility_se,
        "ci_high": mean_utility + 1.96 * utility_se,
        "mean_wealth": wealths.mean(),
        "std_wealth": wealths.std(ddof=1),
        "certainty_equivalent": ce,
        "halt_rate": np.mean(halts),
        "mean_episode_length": np.mean(episode_lengths),
        "terminal_wealths": wealths,
    }
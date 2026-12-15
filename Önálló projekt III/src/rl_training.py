import numpy as np
import torch

from pathlib import Path
from rl_evaluation import evaluate_dqn

from tqdm.auto import tqdm

from copy import deepcopy

from rl_env import TradingEnv
from rl_agent import (
    QNetwork,
    select_action,
    train_step,
    sample_exploration_action,
)
from rl_replay import ReplayBuffer

from rl_reward import shaped_reward


def train_dqn(
    par,
    total_steps=1000,
    buffer_capacity=100_000,
    batch_size=64,
    warmup_steps=128,
    train_freq=4,
    target_update_freq=100,
    epsilon_decay_steps=800,
    epsilon_min=0.05,
    learning_rate=0.0003,
    gamma=1.0,
    seed=123,
    eval_freq=None,
    eval_episodes=200,
    eval_seed=20000,
    checkpoint_dir=None,
    reward_mode="sparse",
    double_dqn=False,
):
    """
    Train a DQN agent through interactions with
    the event-driven trading environment.
    """

    # Validate the selected reward formulation.
    if reward_mode not in ("sparse", "dense"):
        raise ValueError("Unknown reward mode.")

    # The current reward shaping is defined for gamma = 1.
    if reward_mode == "dense" and gamma != 1.0:
        raise ValueError("Dense reward requires gamma = 1.")

    # Initialize reproducible random number generators.
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Initialize the trading environment.
    env = TradingEnv(par)
    obs, info = env.reset(seed=seed)

    # Create online and target networks.
    network = QNetwork(
        obs_dim=len(obs),
        n_actions=env.n_actions,
    )

    # Initialize the output layer with a slight
    # preference for inactivity.
    #
    # This avoids arbitrary large trades before
    # the network has learned useful Q-values.
    with torch.no_grad():

        output_layer = network.network[-1]

        output_layer.weight.zero_()
        output_layer.bias.fill_(-0.01)

        zero_action = int(
            np.argmin(np.abs(env.actions))
        )

        output_layer.bias[zero_action] = 0.0

    target_network = deepcopy(network)
    target_network.eval()
    target_network.requires_grad_(False)

    # Initialize the optimizer.
    optimizer = torch.optim.Adam(
        network.parameters(),
        lr=learning_rate,
    )

    # Initialize experience replay.
    buffer = ReplayBuffer(
        capacity=buffer_capacity,
        obs_dim=len(obs),
        n_actions=env.n_actions,
    )

    # Store training statistics.
    history = {
        "episodes": [],
        "losses": [],
        "target_updates": 0,
    }

    episode_reward = 0.0
    episode_steps = 0
    n_updates = 0


    # Store periodic greedy policy evaluations.
    history["evaluations"] = []

    # Track the best validation performance.
    best_utility = -np.inf

    # Create the checkpoint directory if requested.
    if checkpoint_dir is not None:

        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
    

    # Display training progress, elapsed time
    # and estimated remaining computation time.
    for step in tqdm(
        range(1, total_steps + 1),
        desc="DQN training",
        unit="step",
    ):

        # Linearly decay epsilon after the warm-up phase.
        progress = np.clip(
            (step - warmup_steps) / epsilon_decay_steps,
            0.0,
            1.0,
        )

        epsilon = 1.0 - progress * (1.0 - epsilon_min)

        # Exploration: favor inactivity and small trades,
        # while retaining access to all admissible actions.
        if rng.random() < epsilon:

            action = sample_exploration_action(
                env.actions,
                info["action_mask"],
                rng,
            )

        # Exploitation: select the best admissible
        # action according to the current Q-network.
        else:

            action = select_action(
                network,
                obs,
                info["action_mask"],
                epsilon=0.0,
                rng=rng,
            )

        # Mark-to-market wealth before the transition.
        # Use the original state rather than the float32
        # observation to preserve numerical precision.
        s = env.state

        wealth_before = (
            s.x + s.q * s.p - env.initial_wealth
        )

        # Interact with the market.
        next_obs, raw_reward, done, next_info = env.step(action)

        # Mark-to-market wealth after the transition.
        s = env.state

        wealth_after = (
            s.x + s.q * s.p - env.initial_wealth
        )

        # Select the reward formulation used for learning.
        if reward_mode == "dense":

            reward = shaped_reward(
                raw_reward=raw_reward,
                wealth_change=wealth_before,
                next_wealth_change=wealth_after,
                alpha=par.alpha,
                done=done,
            )

        else:
            reward = raw_reward

        # Store the transition in the replay buffer.
        buffer.add(
            obs,
            action,
            reward,
            next_obs,
            done,
            next_info["action_mask"],
        )

        episode_reward += reward
        episode_steps += 1

        # Train only after collecting enough experience.
        if (
            step >= warmup_steps
            and len(buffer) >= batch_size
            and step % train_freq == 0
        ):

            batch = buffer.sample(batch_size, rng)

            loss = train_step(
                network,
                target_network,
                optimizer,
                batch,
                gamma,
                double_dqn=double_dqn,
            )

            if not np.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")

            history["losses"].append(loss)
            n_updates += 1

            # Periodically synchronize the target network.
            if n_updates % target_update_freq == 0:

                target_network.load_state_dict(
                    network.state_dict()
                )

                history["target_updates"] += 1

        # Move to the next decision state.
        obs = next_obs
        info = next_info

        # Record completed episodes and reset the market.
        if done:

            # Verify that reward shaping preserves
            # the original total episode return.
            if reward_mode == "dense":

                if not np.isclose(
                    episode_reward,
                    raw_reward,
                    rtol=0.0,
                    atol=1e-10,
                ):
                    raise RuntimeError(
                        "Reward equivalence violated."
                    )

            
            history["episodes"].append({
                "step": step,
                "reward": episode_reward,
                "wealth": info["terminal_wealth"],
                "halted": info["halted"],
                "episode_steps": episode_steps,
                "epsilon": epsilon,
            })

            obs, info = env.reset(
                seed=int(rng.integers(0, 2**32))
            )

            episode_reward = 0.0
            episode_steps = 0



        # Periodically evaluate the greedy policy
        # on a fixed set of validation seeds.
        if eval_freq is not None and (
            step % eval_freq == 0 or step == total_steps
        ):

            result = evaluate_dqn(
                network,
                par,
                n_episodes=eval_episodes,
                seed=eval_seed,
            )

            # Store evaluation statistics without
            # retaining all individual terminal wealths.
            evaluation = {
                k: v
                for k, v in result.items()
                if k != "terminal_wealths"
            }

            evaluation["step"] = step
            history["evaluations"].append(evaluation)

            # Check whether the current policy is the
            # best policy observed during validation.
            is_best = result["mean_utility"] > best_utility

            if is_best:
                best_utility = result["mean_utility"]

            # Save the current network parameters.
            if checkpoint_dir is not None:

                torch.save(
                    network.state_dict(),
                    checkpoint_dir / f"dqn_{step}.pt",
                )

                # Preserve the best-performing network.
                if is_best:
                    torch.save(
                        network.state_dict(),
                        checkpoint_dir / "best_dqn.pt",
                    )

            tqdm.write(
                f"Step {step:,}/{total_steps:,} | "
                f"Utility: {result['mean_utility']:.6f} | "
                f"CE: {result['certainty_equivalent']:.6f} | "
                f"Halt: {result['halt_rate']:.1%} | "
                f"Best: {is_best}"
            )

    return network, history
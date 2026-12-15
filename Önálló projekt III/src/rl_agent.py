import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    """
    Neural network approximation of the action-value function.

    Given a market observation, the network returns
    one Q-value for each action in the global action space.
    """

    def __init__(
        self,
        obs_dim=6,
        n_actions=81,
        hidden_dim=128,
    ):
        super().__init__()

        # Fully connected neural network.
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            # Linear output layer:
            # Q-values are not probabilities.
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, obs):
        """
        Compute Q-values for one observation
        or a batch of observations.
        """
        return self.network(obs)








@torch.no_grad()
def select_action(network, obs, action_mask, epsilon, rng):
    """
    Select an admissible action using an
    epsilon-greedy policy.
    """

    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("Epsilon must be between 0 and 1.")

    # Identify the indices of admissible actions.
    valid_actions = np.flatnonzero(action_mask)

    if len(valid_actions) == 0:
        raise ValueError("No admissible actions.")

    # Exploration: choose a random admissible action.
    if rng.random() < epsilon:
        return int(rng.choice(valid_actions))

    # Exploitation: evaluate the current Q-network.
    device = next(network.parameters()).device

    obs_tensor = torch.as_tensor(
        obs,
        dtype=torch.float32,
        device=device,
    )

    q_values = network(obs_tensor)

    mask_tensor = torch.as_tensor(
        action_mask,
        dtype=torch.bool,
        device=device,
    )

    # Exclude inadmissible actions from the maximization.
    masked_q_values = q_values.masked_fill(
        ~mask_tensor,
        -torch.inf,
    )

    return int(masked_q_values.argmax().item())




@torch.no_grad()
def compute_bellman_targets(
    target_network,
    rewards,
    next_obs,
    dones,
    next_masks,
    gamma=1.0,
    online_network=None,
):
    """
    Compute DQN Bellman targets with action masking
    and correct handling of terminal transitions.
    """

    # Terminal transitions have zero continuation value.
    targets = rewards.clone()

    nonterminal = ~dones

    # Only evaluate continuation values for
    # nonterminal states.
    if nonterminal.any():

        masks = next_masks[nonterminal]

        if not masks.any(dim=1).all():
            raise ValueError(
                "Nonterminal state without admissible actions."
            )

        next_q_values = target_network(
            next_obs[nonterminal]
        )

        # Exclude inadmissible actions.
        next_q_values = next_q_values.masked_fill(
            ~masks,
            -torch.inf,
        )

        if online_network is None:

            # Standard DQN:
            # use the target network for both
            # action selection and evaluation.
            next_values = next_q_values.max(dim=1).values

        else:

            # Double DQN:
            # select the best admissible action
            # using the online network.
            online_q_values = online_network(
                next_obs[nonterminal]
            )

            online_q_values = online_q_values.masked_fill(
                ~masks,
                -torch.inf,
            )

            best_actions = online_q_values.argmax(
                dim=1,
                keepdim=True,
            )

            # Evaluate the selected actions
            # using the target network.
            next_values = next_q_values.gather(
                dim=1,
                index=best_actions,
            ).squeeze(1)

        targets[nonterminal] += gamma * next_values

    return targets



def train_step(
    network,
    target_network,
    optimizer,
    batch,
    gamma=1.0,
    double_dqn=False,
):
    """
    Perform one DQN optimization step using
    a minibatch sampled from the replay buffer.
    """

    device = next(network.parameters()).device

    # Convert NumPy arrays into PyTorch tensors.
    obs = torch.as_tensor(
        batch["obs"], dtype=torch.float32, device=device
    )

    actions = torch.as_tensor(
        batch["actions"], dtype=torch.long, device=device
    )

    rewards = torch.as_tensor(
        batch["rewards"], dtype=torch.float32, device=device
    )

    next_obs = torch.as_tensor(
        batch["next_obs"], dtype=torch.float32, device=device
    )

    dones = torch.as_tensor(
        batch["dones"], dtype=torch.bool, device=device
    )

    next_masks = torch.as_tensor(
        batch["next_masks"], dtype=torch.bool, device=device
    )

    # Predict Q-values for all actions.
    q_values = network(obs)

    # Select the Q-value of the action actually taken.
    selected_q_values = q_values.gather(
        dim=1,
        index=actions.unsqueeze(1),
    ).squeeze(1)

    # Compute fixed Bellman targets.
    # Standard DQN uses only the target network.
    # Double DQN uses the online network for action
    # selection and the target network for evaluation.
    targets = compute_bellman_targets(
        target_network,
        rewards,
        next_obs,
        dones,
        next_masks,
        gamma,
        online_network=network if double_dqn else None,
    )

    # Mean squared temporal difference error.
    loss = nn.functional.mse_loss(
        selected_q_values,
        targets,
    )

    # Update the online network parameters.
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return float(loss.item())



def sample_exploration_action(actions, action_mask, rng):
    """
    Sample an admissible exploratory action.

    Favor small trades and inactivity to avoid
    excessive liquidity consumption during exploration.
    """

    valid = np.flatnonzero(action_mask)

    if len(valid) == 0:
        raise ValueError("No admissible actions.")

    # Identify the zero-trade action.
    zero_action = int(np.argmin(np.abs(actions)))

    u = rng.random()

    # 80%: do not trade.
    if u < 0.80 and action_mask[zero_action]:
        return zero_action

    # 18%: explore small nonzero trades.
    if u < 0.98:

        small_actions = valid[
            (np.abs(actions[valid]) <= 1.0)
            & (np.abs(actions[valid]) > 1e-12)
        ]

        if len(small_actions) > 0:
            return int(rng.choice(small_actions))

        if action_mask[zero_action]:
            return zero_action

    # 2%: explore the entire admissible action space.
    return int(rng.choice(valid))
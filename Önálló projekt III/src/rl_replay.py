import numpy as np


class ReplayBuffer:
    """
    Fixed-capacity replay buffer for Deep Q-Learning.

    Stores market transitions and allows random
    minibatch sampling during network training.
    """

    def __init__(
        self,
        capacity=100_000,
        obs_dim=6,
        n_actions=81,
    ):

        if capacity <= 0:
            raise ValueError("Capacity must be positive.")

        self.capacity = capacity
        self.size = 0
        self.position = 0

        # Preallocate memory for market observations.
        self.obs = np.zeros(
            (capacity, obs_dim), dtype=np.float32
        )

        self.next_obs = np.zeros(
            (capacity, obs_dim), dtype=np.float32
        )

        # Store action indices and rewards.
        self.actions = np.zeros(
            capacity, dtype=np.int64
        )

        self.rewards = np.zeros(
            capacity, dtype=np.float32
        )

        # Identify terminal transitions.
        self.dones = np.zeros(
            capacity, dtype=bool
        )

        # Store admissible actions in the next state.
        self.next_masks = np.zeros(
            (capacity, n_actions), dtype=bool
        )

    def __len__(self):
        return self.size

    def add(
        self,
        obs,
        action,
        reward,
        next_obs,
        done,
        next_mask,
    ):
        """
        Store one transition in the replay buffer.
        """

        i = self.position

        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = done
        self.next_masks[i] = next_mask

        # Circular buffer: overwrite the oldest transition
        # when the maximum capacity is reached.
        self.position = (i + 1) % self.capacity

        self.size = min(
            self.size + 1,
            self.capacity,
        )

    def sample(self, batch_size, rng):
        """
        Sample a random minibatch without replacement.
        """

        if not 0 < batch_size <= self.size:
            raise ValueError("Invalid batch size.")

        indices = rng.choice(
            self.size,
            size=batch_size,
            replace=False,
        )

        return {
            "obs": self.obs[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_obs": self.next_obs[indices],
            "dones": self.dones[indices],
            "next_masks": self.next_masks[indices],
        }
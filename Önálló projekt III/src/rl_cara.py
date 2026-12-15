"""CARA-reduced Double DQN for the existing event-driven trade model.

No expert actions, HJB solution, or heuristic policy are used in training.
The network estimates reduced utility relative to the analytic liquidation
cost, a positive state-dependent normalization (not an extra reward).
"""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from simulator import impact_cost, liquidation_value
from rl_env import TradingEnv
from rl_agent import select_action
from rl_replay import ReplayBuffer
from rl_evaluation import evaluate_dqn


def log_boundary(s, par):
    """Log of the positive terminal cost, relative to mark-to-market wealth."""
    available = max(s.lam - par.lambda_min, 0.0)
    residual = max(abs(s.q) - available, 0.0)
    cost = par.zeta * abs(s.q) + impact_cost(s.q, s.lam, par)
    # Integrate the Gaussian auction shock analytically.
    return par.alpha * cost + 0.5 * (par.alpha * par.auction_sigma * residual)**2


def step_factor(env, action):
    """One exact multiplicative transition; retain the original simulator."""
    s = env.state
    m_before = s.x + s.q * s.p
    b_before = log_boundary(s, env.par)
    obs, raw_reward, done, info = env.step(int(action))
    s = env.state
    m_after = s.x + s.q * s.p
    b_after = log_boundary(s, env.par)
    # Normalize by the analytic liquidation cost at both states.
    # At termination the normalized continuation cost is exactly one.
    factor = np.exp(-env.par.alpha * (m_after - m_before)
                    + b_after - b_before)
    return obs, float(factor), done, info


class CARAQNetwork(nn.Module):
    """Negative normalized exponential utility; accepts old 6-D observations."""
    def __init__(self, n_actions=81, hidden_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(4, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )
        # Neutral initialization with a small preference for inactivity.
        # The zero-trade action is the center of the symmetric action grid.
        with torch.no_grad():
            self.network[-1].weight.zero_()
            self.network[-1].bias.fill_(0.005)
            self.network[-1].bias[n_actions // 2] = 0.0

    def forward(self, obs):
        # First four features: remaining time, liquidity, inventory, signal.
        # Current wealth is not needed by CARA translation invariance.
        return -torch.exp(self.network(obs[..., :4]))


@torch.no_grad()
def cara_targets(online, target, factors, next_obs, dones, masks):
    """Double DQN selection/evaluation with a multiplicative Bellman target."""
    y = -factors.clone()  # terminal normalized continuation utility = -1
    live = ~dones
    if live.any():
        valid = masks[live]
        if not valid.any(dim=1).all():
            raise ValueError("Nonterminal state without admissible actions")
        # Select using online network, evaluate using the target network.
        a = online(next_obs[live]).masked_fill(~valid, -torch.inf).argmax(1, keepdim=True)
        q = target(next_obs[live]).gather(1, a).squeeze(1)
        y[live] = factors[live] * q
    return y


def cara_train_step(network, target, optimizer, batch):
    """Regress in utility space, not log space: expectation must precede log."""
    obs = torch.as_tensor(batch['obs'], dtype=torch.float32)
    next_obs = torch.as_tensor(batch['next_obs'], dtype=torch.float32)
    actions = torch.as_tensor(batch['actions'], dtype=torch.long)
    factors = torch.as_tensor(batch['rewards'], dtype=torch.float32)
    dones = torch.as_tensor(batch['dones'], dtype=torch.bool)
    masks = torch.as_tensor(batch['next_masks'], dtype=torch.bool)
    y = cara_targets(network, target, factors, next_obs, dones, masks)
    pred = network(obs).gather(1, actions[:, None]).squeeze(1)
    loss = nn.functional.mse_loss(pred, y)
    if not torch.isfinite(loss):
        raise RuntimeError('Non-finite CARA loss')
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(network.parameters(), 1.0)
    optimizer.step()
    return loss.item()


def new_episode(par, rng, random_start_prob):
    """Explore valid initial states and remaining horizons, without a teacher."""
    randomized = rng.random() < random_start_prob
    if randomized:
        q = float(rng.choice(np.arange(-par.q_max, par.q_max + par.dq/2, par.dq)))
        lam = float(rng.choice(np.arange(par.lambda_min, par.lambda_max_plot + par.dq/2, par.dq)))
        p = replace(par, q0=q, lambda0=lam, x0=-q * par.p0)
    else:
        p = par
    env = TradingEnv(p)
    obs, info = env.reset(seed=int(rng.integers(0, 2**32)))
    if randomized:
        # Start at a regular decision point. No hidden event is pending.
        # This increases coverage near the terminal boundary.
        j = int(rng.integers(0, len(env.decision_times)))
        env.state.t = float(env.decision_times[j])
        env.next_decision_idx = j + 1
        obs = env._get_obs()
    return env, obs, info


def exploration_action(env, mask, rng):
    """Sample from all legal actions; favor smaller orders and inactivity."""
    valid = np.flatnonzero(mask)
    u = rng.random()
    if u < 0.70:
        return int(np.argmin(np.abs(env.actions)))
    if u < 0.90:
        small = valid[(np.abs(env.actions[valid]) <= 2.0) & (env.actions[valid] != 0)]
        if len(small):
            return int(rng.choice(small))
    return int(rng.choice(valid))


def train_cara(par, total_steps=200_000, seed=123, learning_rate=0.0001,
               random_start_prob=0.75, eval_freq=20_000, eval_episodes=200,
               eval_seed=20000, checkpoint_dir='checkpoints/cara_ddqn',
               warmup_steps=2000, epsilon_decay_steps=150_000,
               epsilon_min=0.15, batch_size=256, target_update_freq=250,
               show_progress=True):
    """Train from scratch and evaluate the unchanged original terminal utility."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env, obs, info = new_episode(par, rng, random_start_prob)
    network = CARAQNetwork(env.n_actions)
    target = deepcopy(network).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    buffer = ReplayBuffer(capacity=max(total_steps, batch_size), obs_dim=4,
                          n_actions=env.n_actions)
    history = {'losses': [], 'evaluations': [], 'episodes': 0}
    folder = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    best = -np.inf
    updates = 0
    # Checkpoints are selected only on validation seeds, not final test seeds.
    for k in tqdm(range(1, total_steps+1), desc='CARA Double DQN', unit='step',
                  disable=not show_progress):
        epsilon = 1 - (1-epsilon_min)*np.clip((k-warmup_steps)/epsilon_decay_steps, 0, 1)
        if rng.random() < epsilon:
            action = exploration_action(env, info['action_mask'], rng)
        else:
            action = select_action(network, obs, info['action_mask'], 0.0, rng)
        next_obs, factor, done, next_info = step_factor(env, action)
        # Reuse the reward field to store the multiplicative factor.
        buffer.add(obs[:4], action, factor, next_obs[:4], done, next_info['action_mask'])
        if k >= warmup_steps and len(buffer) >= batch_size and k % 4 == 0:
            loss = cara_train_step(network, target, optimizer, buffer.sample(batch_size, rng))
            history['losses'].append(loss)
            updates += 1
            if updates % target_update_freq == 0:
                target.load_state_dict(network.state_dict())
        obs, info = next_obs, next_info
        if done:
            history['episodes'] += 1
            env, obs, info = new_episode(par, rng, random_start_prob)
        if eval_freq is not None and (k % eval_freq == 0 or k == total_steps):
            result = evaluate_dqn(network, par, n_episodes=eval_episodes, seed=eval_seed)
            result = {key: val for key, val in result.items() if key != 'terminal_wealths'}
            result['step'] = k
            # Compare normalized Q with the unnormalized reduced HJB value.
            result['predicted_utility'] = predict_reduced_value(network, par)
            history['evaluations'].append(result)
            if folder is not None:
                torch.save(network.state_dict(), folder / f'cara_{k}.pt')
            if result['mean_utility'] > best:
                best = result['mean_utility']
                if folder is not None:
                    torch.save(network.state_dict(), folder / 'best_cara.pt')
            tqdm.write(f"Step {k:,} | CE {result['certainty_equivalent']:.6f} | "
                       f"Halt {result['halt_rate']:.1%} | "
                       f"Predicted v {result['predicted_utility']:.6f}")
    return network, history


@torch.no_grad()
def predict_reduced_value(network, par):
    """Undo the liquidation normalization at the requested initial state."""
    env = TradingEnv(par)
    obs, info = env.reset(seed=0)
    q = network(torch.as_tensor(obs)).numpy()
    return float(np.exp(log_boundary(env.state, par)) * q[info['action_mask']].max())


def test_cara(par):
    """Test telescoping utility and Double DQN masking, including terminal rows."""
    rng = np.random.default_rng(42)
    halt_count = 0
    max_error = 0.0
    for seed in range(20):
        env = TradingEnv(par)
        obs, info = env.reset(seed=seed)
        m0 = env.initial_wealth
        product = np.exp(log_boundary(env.state, par))
        done = False
        while not done:
            # Include both regular trading and frequently halted paths.
            if seed % 4 == 0:
                action = int(np.argmin(np.abs(env.actions)))
            elif seed % 2 == 0:
                action = int(rng.choice(np.flatnonzero(info['action_mask'])))
            else:
                action = exploration_action(env, info['action_mask'], rng)
            obs, factor, done, info = step_factor(env, action)
            product *= factor
        s = env.state
        w = liquidation_value(s.x, s.q, s.p, s.lam, par)
        residual = max(abs(s.q)-max(s.lam-par.lambda_min,0),0)
        exact = np.exp(-par.alpha*(w-m0) + 0.5*(par.alpha*par.auction_sigma*residual)**2)
        max_error = max(max_error, abs(product-exact))
        np.testing.assert_allclose(product, exact, rtol=1e-10, atol=1e-12)
        halt_count += int(info['halted'])
    online, target = CARAQNetwork(3), CARAQNetwork(3)
    with torch.no_grad():
        online.network[-1].bias.copy_(torch.log(torch.tensor([0.8, 0.9, 0.1])))
        target.network[-1].bias.copy_(torch.log(torch.tensor([0.95, 0.7, 0.1])))
    y = cara_targets(online, target, torch.tensor([1.1, 1.2]), torch.zeros((2,4)),
                     torch.tensor([False, True]), torch.tensor([[True,True,False],[False,False,False]]))
    torch.testing.assert_close(y, torch.tensor([-1.045, -1.2]))
    print(f'CARA tests passed: 20 paths, {halt_count} halts, max error {max_error:.2e}')
    print('Double DQN targets:', y)

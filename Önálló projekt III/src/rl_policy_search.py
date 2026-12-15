"""Independent episodic policy search for the validated TradingEnv.

Cross-entropy method (CEM): improve a parameterized policy by sampling
parameters and evaluating complete episodes. No expert or HJB is used.
The symmetric policy family is intentionally restricted, so this is not
an unrestricted solution of the original control problem.
"""
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm
from simulator import liquidation_value
from rl_env import TradingEnv


def policy_action(theta, env, mask):
    """Learn trade proposal and inaction band from time, liquidity and signal."""
    s = env.state
    tau = (env.par.T - s.t) / env.par.T
    lam = s.lam / env.lambda_scale
    q = s.q
    z = env.signal
    # Symmetry: reversing both inventory and signal reverses the order.
    # All coefficients are learned, including the direction of the trade.
    proposal = (q * (theta[0] + theta[1]*tau + theta[2]*lam)
                + z * (theta[3] + theta[4]*tau + theta[5]*lam))
    band = max(0.0, theta[6] + theta[7]*tau + theta[8]*lam)
    requested = np.sign(proposal) * max(abs(proposal) - band, 0.0)
    # Project onto the original, state-dependent admissible action set.
    valid = np.flatnonzero(mask)
    return int(valid[np.argmin(np.abs(env.actions[valid] - requested))])


def evaluate_search(theta, par, n_episodes=200, seed=20000, show_progress=True):
    """Evaluate realized utility and its conditional (variance-reduced) estimate."""
    if n_episodes < 2:
        raise ValueError('At least two episodes required')
    env = TradingEnv(par)
    wealths, conditional, halts, volumes = [], [], [], []
    for i in tqdm(range(n_episodes), desc='Policy evaluation', leave=False,
                  disable=not show_progress):
        obs, info = env.reset(seed=seed+i)
        done = False
        volume = 0.0
        while not done:
            action = policy_action(theta, env, info['action_mask'])
            q = env.state.q
            obs, _, done, info = env.step(action)
            volume += abs(env.state.q - q)
        s = env.state
        w = liquidation_value(s.x, s.q, s.p, s.lam, par)
        residual = max(abs(s.q) - max(s.lam-par.lambda_min, 0.0), 0.0)
        # Integrate only the terminal Gaussian auction shock; keep market
        # events stochastic. The expectation of this utility is unchanged.
        conditional.append(-np.exp(-par.alpha*w +
                           0.5*(par.alpha*par.auction_sigma*residual)**2))
        wealths.append(info['terminal_wealth'])
        halts.append(info['halted'])
        volumes.append(volume)
    wealths = np.asarray(wealths)
    utility = -np.exp(-par.alpha*wealths)
    mu = utility.mean()
    se = utility.std(ddof=1)/np.sqrt(n_episodes)
    cond = np.asarray(conditional)
    return dict(mean_utility=float(mu), certainty_equivalent=float(-np.log(-mu)/par.alpha),
                utility_se=float(se), ci_low=float(mu-1.96*se), ci_high=float(mu+1.96*se),
                conditional_utility=float(cond.mean()),
                conditional_ce=float(-np.log(-cond.mean())/par.alpha),
                mean_wealth=float(wealths.mean()), std_wealth=float(wealths.std(ddof=1)),
                halt_rate=float(np.mean(halts)), mean_volume=float(np.mean(volumes)))


def train_policy_search(par, generations=8, population=16, train_episodes=32,
                        eval_episodes=200, eval_seed=20000, seed=123,
                        checkpoint_dir='checkpoints/policy_search'):
    """Fit policy parameters using only episodic utility, not expert actions.

    Use common seeds within each generation and fresh seeds across generations.
    Fixed validation seeds select checkpoints; use a separate test afterwards.
    """
    if population < 4 or generations < 1:
        raise ValueError('Invalid search budget')
    rng = np.random.default_rng(seed)
    mean = np.zeros(9)
    # Parameter scales specify exploration, not a prescribed trading direction.
    scale = np.array([0.6, 0.5, 0.5, 2.0, 2.0, 2.0, 2.0, 1.5, 1.5])
    std = scale.copy()
    incumbent = mean.copy()
    folder = Path(checkpoint_dir)
    folder.mkdir(parents=True, exist_ok=True)
    initial = evaluate_search(mean, par, eval_episodes, eval_seed, False)
    history = [dict(initial, generation=0, training_episodes=0)]
    best = initial['conditional_utility']
    best_theta = mean.copy()
    np.save(folder/'best_policy.npy', best_theta)
    for g in tqdm(range(1, generations+1), desc='Policy search', unit='generation'):
        # Antithetic parameter exploration, plus previous winner and mean.
        noise = rng.normal(size=((population-2+1)//2,9))*std
        candidates = np.vstack([incumbent, mean, mean+noise, mean-noise])[:population]
        seeds = int(rng.integers(100000, 2**30-train_episodes))
        scores = []
        for theta in tqdm(candidates, desc='Candidates', leave=False):
            result = evaluate_search(theta, par, train_episodes, seeds, False)
            scores.append(result['conditional_utility'])
        elite = candidates[np.argsort(scores)[-max(2,population//4):]]
        # Smoothed CEM update with minimum exploration scale.
        mean = 0.3*mean + 0.7*elite.mean(axis=0)
        std = np.maximum(0.3*std + 0.7*elite.std(axis=0), 0.10*scale)
        incumbent = candidates[int(np.argmax(scores))].copy()
        result = evaluate_search(incumbent, par, eval_episodes, eval_seed, False)
        history.append(dict(result, generation=g, training_episodes=g*population*train_episodes))
        np.save(folder/f'policy_{g}.npy', incumbent)
        if result['conditional_utility'] > best:
            best = result['conditional_utility']
            best_theta = incumbent.copy()
            np.save(folder/'best_policy.npy', best_theta)
        tqdm.write(f"Generation {g}: CE {result['certainty_equivalent']:.6f} | "
                   f"Conditional CE {result['conditional_ce']:.6f} | "
                   f"Halt {result['halt_rate']:.1%} | Volume {result['mean_volume']:.2f}")
    return best_theta, history

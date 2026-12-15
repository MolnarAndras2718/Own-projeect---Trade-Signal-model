"""Multi-start cross-entropy policy search using the original nine-parameter policy.

No HJB values or expert actions enter the training objective. Initial states
are equally weighted, and terminal Gaussian auction risk is integrated out
by the original evaluator. Validation and test seeds should be disjoint.
"""
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from rl_policy_search import evaluate_search


def evaluate_multistart(theta, par, scenarios, n_episodes=20, seed=80000):
    """Evaluate one unchanged policy in each specified initial state."""
    rows = []
    for i, (lam, q) in enumerate(scenarios):
        p = replace(par, lambda0=float(lam), q0=float(q), x0=-par.p0*float(q))
        result = evaluate_search(theta, p, n_episodes=n_episodes,
                                 seed=seed+i*n_episodes, show_progress=False)
        rows.append(dict(lambda0=lam, q0=q, **result))
    return pd.DataFrame(rows)


def train_cem_multistart(par, scenarios=None, generations=8, population=16,
                         states_per_generation=8, episodes_per_state=4,
                         validation_episodes=8, validation_seed=80000,
                         seed=123, checkpoint_dir='checkpoints/cem_multistart'):
    """Optimize the equal-weight mixture of initial-state expected utilities."""
    if scenarios is None:
        scenarios = [(l, q) for l in [-30,-20,0,20,40]
                     for q in [-10,-8,-4,0,4,8,10]]
    scenarios = list(scenarios)
    if not scenarios or population < 4 or generations < 1:
        raise ValueError('Invalid search configuration')
    if min(episodes_per_state, validation_episodes) < 2 or states_per_generation < 1:
        raise ValueError('Invalid episode budget')
    rng = np.random.default_rng(seed)
    mean = np.zeros(9)
    scale = np.array([.6,.5,.5,2.,2.,2.,2.,1.5,1.5])
    std = scale.copy()
    incumbent = mean.copy()
    folder = Path(checkpoint_dir)
    folder.mkdir(parents=True, exist_ok=True)

    def validate(theta, generation):
        df = evaluate_multistart(theta, par, scenarios, validation_episodes, validation_seed)
        # Aggregate utilities BEFORE taking the logarithm (not mean CE).
        utility = float(df['conditional_utility'].mean())
        return dict(generation=generation, conditional_utility=utility,
                    conditional_ce=-np.log(-utility)/par.alpha,
                    mean_utility=float(df['mean_utility'].mean()),
                    halt_rate=float(df['halt_rate'].mean()),
                    mean_volume=float(df['mean_volume'].mean()))

    history = [validate(mean, 0)]
    best_theta = mean.copy()
    best = history[0]['conditional_utility']
    np.save(folder/'best_policy.npy', best_theta)
    for g in tqdm(range(1, generations+1), desc='Multi-start CEM'):
        # All candidates see the same randomly sampled initial states and seeds.
        indices = rng.choice(len(scenarios), min(states_per_generation, len(scenarios)), replace=False)
        selected = [scenarios[i] for i in indices]
        episode_seed = int(rng.integers(1_000_000, 2**30))
        noise = rng.normal(size=((population-1)//2,9))*std
        candidates = np.vstack([incumbent, mean, mean+noise, mean-noise])[:population]
        scores = []
        for theta in tqdm(candidates, desc='Candidates', leave=False):
            df = evaluate_multistart(theta, par, selected, episodes_per_state, episode_seed)
            scores.append(df['conditional_utility'].mean())
        elite = candidates[np.argsort(scores)[-max(2,population//4):]]
        mean = .3*mean + .7*elite.mean(axis=0)
        std = np.maximum(.3*std + .7*elite.std(axis=0), .1*scale)
        incumbent = candidates[int(np.argmax(scores))].copy()
        result = validate(incumbent, g)
        history.append(result)
        np.save(folder/f'policy_{g}.npy', incumbent)
        if result['conditional_utility'] > best:
            best = result['conditional_utility']
            best_theta = incumbent.copy()
            np.save(folder/'best_policy.npy', best_theta)
        tqdm.write(f"Generation {g}: CE {result['conditional_ce']:.6f} | "
                   f"Halt {result['halt_rate']:.1%} | Volume {result['mean_volume']:.2f}")
    return best_theta, history

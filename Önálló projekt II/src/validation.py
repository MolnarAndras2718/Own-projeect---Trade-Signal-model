import math
import numpy as np

import pandas as pd
from simulator import ModelParams

from simulator import simulate_path
from hjb_policy import HJBBenchmarkPolicy


def U_terminal(W, alpha):
    return -math.exp(-alpha * W)


def nearest_index(grid, x):
    return int(np.argmin(np.abs(grid - x)))


def hjb_time_index_from_calendar_time(t, P):
    """
    Solver history index time-to-go alapján.

    t = calendar time
    tau = remaining horizon = T - t

    V_hist[0]  = terminal condition, tau=0
    V_hist[Nt] = full horizon, tau=T
    """
    tau = max(P.T - t, 0.0)
    idx = int(round(tau / P.dt))
    return max(0, min(P.Nt, idx))


def hjb_reduced_value_at(res, t, lam, q):
    P = res["params"]
    V_hist = res["V_hist"]
    lam_grid = res["lam_grid"]
    q_grid = res["q_grid"]

    it = hjb_time_index_from_calendar_time(t, P)

    lam_c = float(np.clip(lam, P.lam_halt, P.lam_max))
    q_c = float(np.clip(q, P.q_min, P.q_max))

    iL = nearest_index(lam_grid, lam_c)
    iQ = nearest_index(q_grid, q_c)

    return float(V_hist[it, iL, iQ])


def hjb_full_value_at(res, t, lam, q, p, x):
    """
    Full expected utility value:
        v(tau, lambda, q, p, x)
        = exp(-alpha * (x + p*q)) * v0(tau, lambda, q)
    """
    P = res["params"]
    v0 = hjb_reduced_value_at(res, t, lam, q)
    return float(math.exp(-P.alpha * (x + p * q)) * v0)


def validate_hjb_at_initial_state(
    res,
    par,
    n_paths=1000,
    seed=123,
    verbose_every=100,
):
    """
    Monte Carlo validation of the HJB value at one initial state.

    Simulates many paths under the HJB benchmark policy and compares
    the average terminal utility to the HJB value function.
    """
    P = res["params"]
    rng = np.random.default_rng(seed)

    utilities = []
    terminal_wealths = []
    halted = []

    for i in range(n_paths):
        path_seed = int(rng.integers(0, 2**31 - 1))

        policy = HJBBenchmarkPolicy(res, verbose=False)

        df, meta = simulate_path(
            par,
            policy,
            seed=path_seed,
            verbose=False,
        )

        W = meta["terminal_wealth"]

        utilities.append(U_terminal(W, P.alpha))
        terminal_wealths.append(W)
        halted.append(meta["halted"])

        if verbose_every is not None and (i + 1) % verbose_every == 0:
            print(f"{i + 1}/{n_paths} paths done")

    utilities = np.array(utilities, dtype=float)
    terminal_wealths = np.array(terminal_wealths, dtype=float)
    halted = np.array(halted, dtype=bool)

    mc_mean = utilities.mean()
    mc_std = utilities.std(ddof=1)
    mc_se = mc_std / np.sqrt(n_paths)

    hjb_val = hjb_full_value_at(
        res,
        t=0.0,
        lam=par.lambda0,
        q=par.q0,
        p=par.p0,
        x=par.x0,
    )

    z_score = (mc_mean - hjb_val) / mc_se if mc_se > 0 else np.nan

    return {
        "n_paths": n_paths,
        "hjb_value": hjb_val,
        "mc_mean_utility": mc_mean,
        "mc_std_utility": mc_std,
        "mc_se_utility": mc_se,
        "mc_95_low": mc_mean - 1.96 * mc_se,
        "mc_95_high": mc_mean + 1.96 * mc_se,
        "difference_mc_minus_hjb": mc_mean - hjb_val,
        "z_score": z_score,
        "mean_terminal_wealth": terminal_wealths.mean(),
        "std_terminal_wealth": terminal_wealths.std(ddof=1),
        "halt_rate": halted.mean(),
        "utilities": utilities,
        "terminal_wealths": terminal_wealths,
    }




def evaluate_policy_against_hjb(
    res,
    par,
    policy_factory,
    n_paths=5000,
    seed=123,
    policy_name="policy",
    verbose_every=1000,
):
    """
    Compare an arbitrary policy to the HJB benchmark value.

    If the policy is not optimal, then normally:
        mc_mean_utility < hjb_value

    Since utility is negative:
        more negative = worse.
    """
    P = res["params"]
    rng = np.random.default_rng(seed)

    utilities = []
    terminal_wealths = []
    halted = []

    for i in range(n_paths):
        path_seed = int(rng.integers(0, 2**31 - 1))

        policy = policy_factory()

        df, meta = simulate_path(
            par,
            policy,
            seed=path_seed,
            verbose=False,
        )

        W = meta["terminal_wealth"]
        U = -np.exp(-P.alpha * W)

        utilities.append(U)
        terminal_wealths.append(W)
        halted.append(meta["halted"])

        if verbose_every is not None and (i + 1) % verbose_every == 0:
            print(f"{policy_name}: {i + 1}/{n_paths} paths done")

    utilities = np.array(utilities, dtype=float)
    terminal_wealths = np.array(terminal_wealths, dtype=float)
    halted = np.array(halted, dtype=bool)

    mc_mean = utilities.mean()
    mc_std = utilities.std(ddof=1)
    mc_se = mc_std / np.sqrt(n_paths)

    hjb_val = hjb_full_value_at(
        res,
        t=0.0,
        lam=par.lambda0,
        q=par.q0,
        p=par.p0,
        x=par.x0,
    )

    diff = mc_mean - hjb_val
    z_vs_hjb = diff / mc_se if mc_se > 0 else np.nan

    return {
        "policy_name": policy_name,
        "n_paths": n_paths,
        "hjb_value": hjb_val,
        "mc_mean_utility": mc_mean,
        "mc_std_utility": mc_std,
        "mc_se_utility": mc_se,
        "mc_95_low": mc_mean - 1.96 * mc_se,
        "mc_95_high": mc_mean + 1.96 * mc_se,
        "difference_policy_minus_hjb": diff,
        "z_vs_hjb": z_vs_hjb,
        "mean_terminal_wealth": terminal_wealths.mean(),
        "std_terminal_wealth": terminal_wealths.std(ddof=1),
        "halt_rate": halted.mean(),
        "utilities": utilities,
        "terminal_wealths": terminal_wealths,
    }




def validate_hjb_grid_of_initial_states(
    res,
    base_par,
    lambda_list,
    q_list,
    n_paths=1000,
    seed=1234,
    shift_cash=True,
):
    """
    Validate the HJB value on a grid of initial states.

    If shift_cash=True, then for each q0 we set
        x0 = -p0*q0
    so the utility scale stays around -1 instead of 1e-35.
    """
    results = []
    rng = np.random.default_rng(seed)

    for lam0 in lambda_list:
        for q0 in q_list:
            x0 = -base_par.p0 * float(q0) if shift_cash else base_par.x0

            par = ModelParams(
                T=base_par.T,
                lambda0=float(lam0),
                q0=float(q0),
                p0=base_par.p0,
                x0=x0,

                q_max=base_par.q_max,
                zeta=base_par.zeta,

                lambda_min=base_par.lambda_min,
                lambda_max_plot=base_par.lambda_max_plot,

                theta_f=base_par.theta_f,
                theta_g=base_par.theta_g,
                kappa_f=base_par.kappa_f,
                kappa_g=base_par.kappa_g,

                theta_iota=base_par.theta_iota,
                kappa_iota=base_par.kappa_iota,

                p_signal=base_par.p_signal,
                auction_sigma=base_par.auction_sigma,
                n_decision_times=base_par.n_decision_times,

                seed=int(rng.integers(0, 2**31 - 1)),
            )

            print(f"Validating lambda0={lam0}, q0={q0}, x0={x0}")

            val = validate_hjb_at_initial_state(
                res,
                par,
                n_paths=n_paths,
                seed=int(rng.integers(0, 2**31 - 1)),
                verbose_every=None,
            )

            results.append({
                "lambda0": lam0,
                "q0": q0,
                "x0": x0,
                "hjb_value": val["hjb_value"],
                "mc_mean_utility": val["mc_mean_utility"],
                "mc_se_utility": val["mc_se_utility"],
                "mc_95_low": val["mc_95_low"],
                "mc_95_high": val["mc_95_high"],
                "difference": val["difference_mc_minus_hjb"],
                "z_score": val["z_score"],
                "inside_95_ci": val["mc_95_low"] <= val["hjb_value"] <= val["mc_95_high"],
                "mean_terminal_wealth": val["mean_terminal_wealth"],
                "std_terminal_wealth": val["std_terminal_wealth"],
                "halt_rate": val["halt_rate"],
            })

    return pd.DataFrame(results)
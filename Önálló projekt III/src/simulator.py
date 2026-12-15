from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Dict, Any, List, Tuple

import numpy as np
import pandas as pd

from action_space import (
    project_trade_to_grid,
    get_trade_bound,
)

# ============================================================
# 1. Parameters
# ============================================================


@dataclass
class ModelParams:
    # Horizon
    T: float = 1.0

    # Initial state
    lambda0: float = 10.0
    q0: float = 8.0
    p0: float = 100.0
    x0: float = 0.0

    # Inventory bound
    q_max: float = 10.0

    # Discrete trading action space.
    # All requested trades are multiples of dq.
    dq: float = 0.5

    # Maximum absolute size of a single requested trade.
    max_trade_size: float = 10.0

    # Optional liquidity-dependent action bound.
    #
    # None: use the original unrestricted action space,
    # subject to inventory and maximum trade size.
    #
    # Positive value: use the numerical action bound
    # from the paper, with this value representing dlam.
    action_liquidity_buffer: Optional[float] = None

    # Spread: total spread = 2*zeta
    zeta: float = 0.005

    # Risk aversion parameter of the exponential utility:
    # U(w) = -exp(-alpha * w).
    alpha: float = 0.1

    # Trading halt liquidity trigger
    lambda_min: float = -40.0
    lambda_max_plot: float = 40.0

    # Arrival intensity parameters
    theta_f: float = 40.0
    theta_g: float = 20.0
    kappa_f: float = 0.01
    kappa_g: float = 0.01

    # Price impact parameters
    theta_iota: float = 0.01
    kappa_iota: float = -0.0002

    # Optional custom functions
    f_fn: Optional[Callable[[float], float]] = None
    g_fn: Optional[Callable[[float], float]] = None
    iota_fn: Optional[Callable[[float], float]] = None

    # Signal probability
    p_signal: float = 0.2

    # Auction shock
    auction_sigma: float = 0.3

    # Numerical integration grid for custom iota
    impact_grid: int = 80

    # Random seed
    seed: Optional[int] = 123

    # Extra regular decision times
    n_decision_times: int = 50

    # Benchmark mark distributions
    market_sizes: np.ndarray = field(
        default_factory=lambda: np.array([-3, -2, -1, 1, 2, 3], dtype=float)
    )
    market_probs: np.ndarray = field(
        default_factory=lambda: np.array([0.15, 0.175, 0.175, 0.175, 0.175, 0.15], dtype=float)
    )

    limit_sizes: np.ndarray = field(
        default_factory=lambda: np.array([-3, -2, -1, 1, 2, 3], dtype=float)
    )
    limit_probs: np.ndarray = field(
        default_factory=lambda: np.array([0.10, 0.075, 0.075, 0.25, 0.25, 0.25], dtype=float)
    )


@dataclass
class State:
    t: float
    lam: float
    q: float
    p: float
    x: float
    halted: bool = False


# ============================================================
# 2. State and model functions
# ============================================================



def f_intensity(lam: float, par: ModelParams) -> float:
    if par.f_fn is not None:
        return max(0.0, float(par.f_fn(lam)))
    return max(0.0, par.theta_f * np.exp(-par.kappa_f * lam))


def g_intensity(lam: float, par: ModelParams) -> float:
    if par.g_fn is not None:
        return max(0.0, float(par.g_fn(lam)))
    return max(0.0, par.theta_g * np.exp(par.kappa_g * lam))


def iota(lam: float, par: ModelParams) -> float:
    if par.iota_fn is not None:
        return max(0.0, float(par.iota_fn(lam)))
    return max(0.0, par.theta_iota + par.kappa_iota * lam)


def price_impact(delta: float, lam: float, par: ModelParams) -> float:
    """
    I(delta, lambda) = sign(delta) * int_0^|delta| iota(lambda - z) dz.
    """
    delta = float(delta)
    if abs(delta) < 1e-14:
        return 0.0

    a = abs(delta)
    s = np.sign(delta)

    if par.iota_fn is None:
        val = par.theta_iota * a + par.kappa_iota * (lam * a - 0.5 * a * a)
        return float(s * max(0.0, val))

    z = np.linspace(0.0, a, par.impact_grid)
    vals = np.array([iota(lam - zz, par) for zz in z])
    return float(s * np.trapz(vals, z))


def impact_cost(delta: float, lam: float, par: ModelParams) -> float:
    """
    Xi(delta, lambda) = int_0^|delta| I(z, lambda) dz.
    """
    delta = float(delta)
    a = abs(delta)
    if a < 1e-14:
        return 0.0

    if par.iota_fn is None:
        val = (
            0.5 * par.theta_iota * a * a
            + par.kappa_iota * (0.5 * lam * a * a - (a ** 3) / 6.0)
        )
        return float(max(0.0, val))

    z = np.linspace(0.0, a, par.impact_grid)
    vals = np.array([price_impact(zz, lam, par) for zz in z])
    return float(max(0.0, np.trapz(vals, z)))


def cap_liquidity_taking(delta: float, lam: float, par: ModelParams) -> Tuple[float, bool]:
    """
    If a liquidity-taking order would push lambda below lambda_min,
    execute only the available part and trigger halt.
    """
    delta = float(delta)
    if abs(delta) < 1e-14:
        return 0.0, False

    available = max(lam - par.lambda_min, 0.0)

    if abs(delta) <= available + 1e-14:
        return delta, False

    eff = np.sign(delta) * available
    return float(eff), True


def clamp_inventory_trade(
    delta: float,
    q: float,
    par: ModelParams,
    lam: Optional[float] = None,
) -> float:
    """
    Project the requested trade onto the admissible
    discrete action space.

    The requested trade must satisfy:
        - delta is a multiple of dq
        - |q + delta| <= q_max
        - |delta| <= max_trade_size

    If a liquidity buffer is specified, the additional
    numerical action constraint from the paper is applied:

        |delta| <= lambda - lambda_min + dlam

    Actual execution and trading halts are handled
    separately by cap_liquidity_taking().
    """

    # Determine the maximum admissible requested trade size.
    trade_bound = get_trade_bound(
        max_trade_size=par.max_trade_size,
        lam=lam,
        lam_min=par.lambda_min,
        liquidity_buffer=par.action_liquidity_buffer,
    )

    # Project onto the admissible discrete action grid.
    return project_trade_to_grid(
        delta=delta,
        q=q,
        q_min=-par.q_max,
        q_max=par.q_max,
        dq=par.dq,
        max_trade_size=trade_bound,
    )


def liquidation_value(x: float, q: float, p: float, lam: float, par: ModelParams) -> float:
    """
    w(x,q,p,lambda) = x + q*p - (zeta*|q| + Xi(q,lambda)).
    """
    return float(x + q * p - (par.zeta * abs(q) + impact_cost(q, lam, par)))


def terminal_wealth(state: State, par: ModelParams, rng: np.random.Generator) -> float:
    """
    Terminal liquidation value with optional auction shock for residual quantity.
    """
    base = liquidation_value(state.x, state.q, state.p, state.lam, par)

    available = max(state.lam - par.lambda_min, 0.0)
    residual = max(abs(state.q) - available, 0.0)

    if state.halted or residual > 1e-14:
        y = rng.normal(0.0, par.auction_sigma)
        base += y * residual

    return float(base)


# ============================================================
# 3. Order execution mechanics
# ============================================================


def execute_trader_trade(
    state: State,
    delta_requested: float,
    par: ModelParams,
    trade_label: str,
) -> Tuple[State, Dict[str, Any]]:
    """
    Executes trader market order:
      lambda decreases by |delta|
      inventory changes by delta
      price changes by I(delta, lambda_pre)
      cash changes by -p_pre*delta - zeta*|delta| - Xi(delta, lambda_pre)
    """
    if state.halted:
        event = {
            "kind": trade_label,
            "requested": delta_requested,
            "executed": 0.0,
            "halt_triggered": False,
        }
        return state, event

    # Project the requested trade onto the admissible
    # action space using the current inventory and liquidity.
    delta_requested = clamp_inventory_trade(
        delta_requested,
        state.q,
        par,
        lam=state.lam,
    )
    delta_eff, halt = cap_liquidity_taking(delta_requested, state.lam, par)

    lam0, q0, p0, x0 = state.lam, state.q, state.p, state.x

    dp = price_impact(delta_eff, lam0, par)
    cost = p0 * delta_eff + par.zeta * abs(delta_eff) + impact_cost(delta_eff, lam0, par)

    new_state = State(
        t=state.t,
        lam=lam0 - abs(delta_eff),
        q=q0 + delta_eff,
        p=p0 + dp,
        x=x0 - cost,
        halted=state.halted or halt,
    )

    event = {
        "kind": trade_label,
        "requested": float(delta_requested),
        "executed": float(delta_eff),
        "halt_triggered": bool(halt),
        "dp": float(dp),
        "cash_change": float(-cost),
    }
    return new_state, event


def apply_external_market_order(
    state: State,
    eta_requested: float,
    par: ModelParams,
) -> Tuple[State, Dict[str, Any]]:
    """
    External market order:
      lambda decreases by |eta|
      price changes by I(eta, lambda_pre)
      trader cash/inventory unchanged.
    """
    if state.halted:
        event = {
            "kind": "external_market",
            "requested": eta_requested,
            "executed": 0.0,
            "halt_triggered": False,
        }
        return state, event

    eta_eff, halt = cap_liquidity_taking(eta_requested, state.lam, par)

    lam0, p0 = state.lam, state.p
    dp = price_impact(eta_eff, lam0, par)

    new_state = State(
        t=state.t,
        lam=lam0 - abs(eta_eff),
        q=state.q,
        p=p0 + dp,
        x=state.x,
        halted=state.halted or halt,
    )

    event = {
        "kind": "external_market",
        "requested": float(eta_requested),
        "executed": float(eta_eff),
        "halt_triggered": bool(halt),
        "dp": float(dp),
    }
    return new_state, event


def apply_external_limit_or_cancel(
    state: State,
    rho_requested: float,
    par: ModelParams,
) -> Tuple[State, Dict[str, Any]]:
    """
    External limit/cancellation order:
      rho > 0: liquidity provision
      rho < 0: liquidity cancellation
      no direct price impact.

    Positive limit orders are capped at the upper numerical
    liquidity boundary to ensure consistency with the HJB solver.
    """
    if state.halted:
        event = {
            "kind": "external_limit",
            "requested": rho_requested,
            "executed": 0.0,
            "halt_triggered": False,
        }
        return state, event

    rho_requested = float(rho_requested)
    halt = False

    if rho_requested >= 0:
        # Positive limit orders provide liquidity.

        # Determine how much additional liquidity can be
        # added without exceeding the upper numerical boundary.
        available_capacity = max(
            par.lambda_max_plot - state.lam, 0.0
        )

        # Cap the effective limit order size so that the
        # simulator and the HJB solver use the same domain.
        rho_eff = min(rho_requested, available_capacity)

        # Update liquidity using the effective order size.
        lam_new = state.lam + rho_eff

    else:
        # Cancellations consume liquidity.
        # If the requested cancellation exceeds the available
        # liquidity, execute it partially and trigger a halt.
        rho_eff, halt = cap_liquidity_taking(
            rho_requested, state.lam, par
        )

        lam_new = state.lam - abs(rho_eff)

    # Update the market state.
    # Limit orders and cancellations do not directly affect
    # price, trader inventory or cash.
    new_state = State(
        t=state.t,
        lam=lam_new,
        q=state.q,
        p=state.p,
        x=state.x,
        halted=state.halted or halt,
    )

    # Store information about the executed external event.
    event = {
        "kind": "external_limit",
        "requested": float(rho_requested),
        "executed": float(rho_eff),
        "halt_triggered": bool(halt),
        "dp": 0.0,
    }

    return new_state, event




# ============================================================
# 5. Simulation
# ============================================================



def make_obs(
    state: State,
    par: ModelParams,
    signal: int = 0,
    dt_decision: float = 0.0,
) -> Dict[str, Any]:
    return {
        "t": state.t,
        "T": par.T,
        "lambda": state.lam,
        "q": state.q,
        "p": state.p,
        "x": state.x,
        "wealth": liquidation_value(state.x, state.q, state.p, state.lam, par),
        "halted": state.halted,
        "signal": signal,
        "q_max": par.q_max,
        "lambda_min": par.lambda_min,
        "zeta": par.zeta,
        "dt_decision": dt_decision,
    }


def sample_external_event(
    state: State,
    par: ModelParams,
    rng: np.random.Generator,
) -> Tuple[float, str, float, int]:
    """
    Event-driven simulation:
      total rate = f(lambda) + g(lambda)

    Returns:
      wait_time, event_type, size, true_signal

    event_type:
      "market" or "limit"

    true_signal:
      +1 if liquidity provision
      -1 if liquidity taking
    """
    lam = state.lam
    rate_f = f_intensity(lam, par)
    rate_g = g_intensity(lam, par)
    rate_total = rate_f + rate_g

    if rate_total <= 0.0:
        return np.inf, "none", 0.0, 0

    wait = rng.exponential(1.0 / rate_total)

    if rng.random() < rate_g / rate_total:
        eta = float(rng.choice(par.market_sizes, p=par.market_probs))
        true_signal = -1
        return wait, "market", eta, true_signal

    rho = float(rng.choice(par.limit_sizes, p=par.limit_probs))
    true_signal = +1 if rho > 0 else -1
    return wait, "limit", rho, true_signal



def record_row(
    rows: List[Dict[str, Any]],
    state: State,
    par: ModelParams,
    event_kind: str,
    signal: int = 0,
    signal_trade: float = 0.0,
    state_trade: float = 0.0,
    external_market: float = 0.0,
    external_limit: float = 0.0,
    note: str = "",
):
    rows.append({
        "t": state.t,
        "lambda": state.lam,
        "q": state.q,
        "p": state.p,
        "x": state.x,
        "wealth": liquidation_value(state.x, state.q, state.p, state.lam, par),
        "halted": state.halted,
        "event_kind": event_kind,
        "signal": signal,
        "signal_trade": signal_trade,
        "state_trade": state_trade,
        "external_market": external_market,
        "external_limit": external_limit,
        "note": note,
    })




def simulate_path(
    par: ModelParams,
    policy,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rng = np.random.default_rng(par.seed if seed is None else seed)

    policy.reset()

    state = State(
        t=0.0,
        lam=par.lambda0,
        q=par.q0,
        p=par.p0,
        x=par.x0,
        halted=False,
    )

    rows: List[Dict[str, Any]] = []
    record_row(rows, state, par, event_kind="initial")

    # Regular decision grid.
    #
    # Include t = 0 so that the trader can make an immediate
    # state-based trading decision in the initial state.
    #
    # Exclude t = T because terminal liquidation is handled
    # separately by the terminal_wealth function.
    #
    # This produces n_decision_times regular decision points
    # on the interval [0, T).

    if par.n_decision_times > 0:
        decision_times = list(
            np.linspace(
                0.0, par.T, par.n_decision_times + 1
            )[:-1]
        )
    else:
        # No additional regular state-based decision times.
        decision_times = []

    next_decision_idx = 0
    dt_decision = par.T / max(par.n_decision_times, 1)

    n_events = 0
    halt_time = None

    while state.t < par.T - 1e-14 and not state.halted:

        # Determine the next regular decision time.
        t_decision = (
            decision_times[next_decision_idx]
            if next_decision_idx < len(decision_times)
            else np.inf
        )

        # If a regular decision is immediately due,
        # execute it before sampling any external event.
        #
        # In particular, the initial decision at t = 0
        # must not consume unnecessary random numbers.
        if t_decision <= state.t:

            t_external = np.inf

        else:

            # Sample the next external event using the
            # current liquidity-dependent intensities.
            wait, ext_type, ext_size, true_signal = (
                sample_external_event(state, par, rng)
            )

            t_external = state.t + wait

        # Next event is a regular state-based decision
        if t_decision <= min(t_external, par.T):
            state.t = float(t_decision)

            obs = make_obs(state, par, signal=0, dt_decision=dt_decision)
            d_state_req = policy.state_trade(obs)

            state, ev = execute_trader_trade(
                state,
                d_state_req,
                par,
                "state_trade_grid",
            )

            record_row(
                rows,
                state,
                par,
                event_kind="state_decision",
                state_trade=ev["executed"],
                note="regular grid decision",
            )

            if state.halted and halt_time is None:
                halt_time = state.t

            next_decision_idx += 1
            continue

        # No external event before terminal time
        if t_external > par.T:
            state.t = par.T
            break

        # External event time
        state.t = float(t_external)
        n_events += 1

        # Signal is observed with probability p_signal
        observed_signal = true_signal if rng.random() < par.p_signal else 0

        # 1. Signal-based trade before the external order
        signal_trade_executed = 0.0

        if observed_signal != 0:
            obs_pre = make_obs(
                state,
                par,
                signal=observed_signal,
                dt_decision=dt_decision,
            )
            d_signal_req = policy.signal_trade(obs_pre)

            state, ev_sig = execute_trader_trade(
                state,
                d_signal_req,
                par,
                "signal_trade",
            )
            signal_trade_executed = ev_sig["executed"]

            record_row(
                rows,
                state,
                par,
                event_kind="signal_trade",
                signal=observed_signal,
                signal_trade=signal_trade_executed,
                note=f"observed signal {observed_signal}",
            )

            if state.halted and halt_time is None:
                halt_time = state.t
                break

        # 2. External order
        external_market_executed = 0.0
        external_limit_executed = 0.0

        if ext_type == "market":
            state, ev_ext = apply_external_market_order(state, ext_size, par)
            external_market_executed = ev_ext["executed"]

        elif ext_type == "limit":
            state, ev_ext = apply_external_limit_or_cancel(state, ext_size, par)
            external_limit_executed = ev_ext["executed"]

        else:
            ev_ext = {"executed": 0.0, "halt_triggered": False}

        record_row(
            rows,
            state,
            par,
            event_kind=f"external_{ext_type}",
            signal=observed_signal,
            external_market=external_market_executed,
            external_limit=external_limit_executed,
            note=f"external requested {ext_size}",
        )

        if state.halted and halt_time is None:
            halt_time = state.t
            break

        # 3. State-based trade after the external order
        obs_post = make_obs(state, par, signal=0, dt_decision=dt_decision)
        d_state_req = policy.state_trade(obs_post)

        state, ev_state = execute_trader_trade(
            state,
            d_state_req,
            par,
            "state_trade_after_external",
        )

        record_row(
            rows,
            state,
            par,
            event_kind="state_trade",
            state_trade=ev_state["executed"],
            note="after external order",
        )

        if state.halted and halt_time is None:
            halt_time = state.t
            break

    # Terminal timestamp row
    state.t = par.T
    W_T = terminal_wealth(state, par, rng)

    record_row(
        rows,
        state,
        par,
        event_kind="terminal",
        note="terminal before/after liquidation value stored in meta",
    )

    df = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)

    meta = {
        "terminal_wealth": W_T,
        "terminal_liquidation_value_without_auction_draw": liquidation_value(
            state.x,
            state.q,
            state.p,
            state.lam,
            par,
        ),
        "halted": state.halted,
        "halt_time": halt_time,
        "n_events": n_events,
        "final_state": state,
    }

    if verbose:
        print(meta)

    return df, meta



# ============================================================
# 7. Monte Carlo helper
# ============================================================


def monte_carlo(
    par: ModelParams,
    policy_factory,
    n_paths: int = 200,
    seed: int = 1234,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    for i in range(n_paths):
        path_seed = int(rng.integers(0, 2**31 - 1))
        policy = policy_factory()
        df, meta = simulate_path(par, policy, seed=path_seed)

        rows.append({
            "path": i,
            "terminal_wealth": meta["terminal_wealth"],
            "halted": meta["halted"],
            "halt_time": meta["halt_time"],
            "n_events": meta["n_events"],
            "final_lambda": meta["final_state"].lam,
            "final_q": meta["final_state"].q,
            "final_p": meta["final_state"].p,
            "final_x": meta["final_state"].x,
        })

    return pd.DataFrame(rows)





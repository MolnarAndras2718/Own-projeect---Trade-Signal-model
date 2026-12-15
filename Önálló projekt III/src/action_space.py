import numpy as np


def get_feasible_actions(q, q_min, q_max, dq, max_trade_size):
    """
    Returns all admissible discrete trade sizes for
    a given inventory level q.

    A trade must satisfy:
        1. delta is an integer multiple of dq
        2. |delta| <= max_trade_size
        3. q_min <= q + delta <= q_max

    Positive trade sizes represent buy orders.
    Negative trade sizes represent sell orders.

    Liquidity constraints are handled separately by
    the market execution mechanism.
    """

    # Maximum number of discrete trade increments.
    max_steps = int(np.floor(max_trade_size / dq + 1e-12))

    # Construct the full discrete action space.
    actions = np.arange(
        -max_steps, max_steps + 1
    ) * dq

    # Calculate the inventory after each possible trade.
    q_after = q + actions

    # Keep only actions satisfying the inventory constraint.
    feasible_mask = (
        (q_after >= q_min - 1e-12)
        & (q_after <= q_max + 1e-12)
    )

    return actions[feasible_mask]


def project_trade_to_grid(
    delta, q, q_min, q_max, dq, max_trade_size
):
    """
    Projects a requested trade onto the nearest admissible
    discrete action.

    If two actions are equally close to the requested
    trade, choose the action with the smaller absolute size.

    This avoids an artificial directional bias between
    buy and sell orders.
    """

    # Construct the admissible action set.
    feasible_actions = get_feasible_actions(
        q, q_min, q_max, dq, max_trade_size
    )

    # Calculate the distance from the requested trade
    # to every admissible discrete action.
    distances = np.abs(feasible_actions - delta)

    # Determine the minimum distance.
    min_distance = distances.min()

    # Find all equally close actions.
    # A small numerical tolerance handles floating-point
    # rounding errors.
    candidates = feasible_actions[
        np.isclose(
            distances,
            min_distance,
            rtol=0.0,
            atol=1e-12
        )
    ]

    # Break ties by choosing the smallest absolute trade.
    # This corresponds to rounding towards zero
    # when the requested trade lies exactly halfway
    # between two admissible actions.
    idx = np.argmin(np.abs(candidates))

    return float(candidates[idx])



def get_trade_bound(
    max_trade_size,
    lam=None,
    lam_min=None,
    liquidity_buffer=None,
):
    """
    Returns the maximum absolute requested trade size.

    If liquidity_buffer is None, only the global trade
    size limit is applied.

    Otherwise, use the liquidity-dependent action bound
    from Section 4.2 of the original paper:

        |delta| <= lambda - lambda_min + delta_lambda

    The additional buffer allows the trader to trigger
    a trading halt without introducing unnecessarily
    large redundant orders.
    """

    # Legacy action space without a liquidity-dependent bound.
    if liquidity_buffer is None:
        return float(max_trade_size)

    # Liquidity information is required in paper mode.
    if lam is None or lam_min is None:
        raise ValueError(
            "Liquidity information is required."
        )

    if liquidity_buffer <= 0:
        raise ValueError(
            "Liquidity buffer must be positive."
        )

    # Available liquidity before executing the trade.
    available = max(lam - lam_min, 0.0)

    # Numerical action bound defined in the paper.
    paper_bound = available + liquidity_buffer

    # Combine the global and liquidity-dependent bounds.
    return float(min(max_trade_size, paper_bound))
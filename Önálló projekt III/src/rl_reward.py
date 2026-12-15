import numpy as np


def terminal_reward(
    terminal_wealth: float,
    initial_wealth: float,
    alpha: float,
) -> float:
    """
    Computes the normalized terminal reward
    corresponding to exponential CARA utility.

    R = 1 - exp(-alpha * (W_T - W_0))

    Maximizing the expected reward is equivalent
    to maximizing expected exponential utility
    for a fixed initial state.
    """

    if alpha <= 0:
        raise ValueError("Alpha must be positive.")

    # Terminal wealth relative to the initial
    # mark-to-market wealth.
    wealth_change = terminal_wealth - initial_wealth

    # expm1(x) computes exp(x) - 1 accurately,
    # even when x is very close to zero.
    reward = -np.expm1(-alpha * wealth_change)

    return float(reward)




def shaped_reward(
    raw_reward,
    wealth_change,
    next_wealth_change,
    alpha,
    done,
):
    """
    Potential-based reward shaping for gamma = 1.

    Redistributes the original terminal reward
    across the episode without changing the
    total undiscounted return.
    """

    # Potential of the current market state.
    phi_current = terminal_reward(
        wealth_change,
        0.0,
        alpha,
    )

    # Terminal states have zero potential.
    if done:
        phi_next = 0.0

    else:
        phi_next = terminal_reward(
            next_wealth_change,
            0.0,
            alpha,
        )

    # Add the potential difference to the original reward.
    return float(
        raw_reward + phi_next - phi_current
    )
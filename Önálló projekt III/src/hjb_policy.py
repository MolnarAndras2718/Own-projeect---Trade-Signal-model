import numpy as np

from policies import Policy

from action_space import (
    project_trade_to_grid,
    get_trade_bound,
)



def nearest_index(grid, x):
    """
    Nearest grid index.
    """
    idx = int(np.argmin(np.abs(grid - x)))
    return idx


def time_to_go_index(t, T, dt, Nt):
    """
    Solver history index from time-to-go:
        tau = T - t
        idx = round(tau / dt)

    V_hist[0] = terminal condition
    V_hist[Nt] = initial full horizon solution.
    """
    tau = max(T - t, 0.0)
    idx = int(round(tau / dt))
    idx = max(0, min(Nt, idx))
    return idx





class HJBBenchmarkPolicy(Policy):
    """
    Policy adapter for the Bank-Cartea-Körber HJBQVI solver output.

    It uses:
      - pol_state_hist[it, i_lambda, i_q]
      - pol_sig_minus_hist[it, i_lambda, i_q]
      - pol_sig_plus_hist[it, i_lambda, i_q]

    Signal convention:
      signal = -1  -> liquidity-taking signal
      signal = +1  -> liquidity-providing signal
      signal = 0   -> no signal
    """

    def __init__(self, hjb_res, q_round: bool = True, verbose: bool = False):
        self.res = hjb_res
        self.P = hjb_res["params"]

        self.lam_grid = hjb_res["lam_grid"]
        self.q_grid = hjb_res["q_grid"]

        self.pol_state_hist = hjb_res["pol_state_hist"]
        self.pol_sig_minus_hist = hjb_res["pol_sig_minus_hist"]
        self.pol_sig_plus_hist = hjb_res["pol_sig_plus_hist"]

        self.q_round = q_round
        self.verbose = verbose

    def reset(self):
        pass

    def _grid_indices(self, obs):
        t = obs["t"]
        lam = obs["lambda"]
        q = obs["q"]

        # Clamp lambda to numerical domain.
        lam_clamped = float(np.clip(lam, self.P.lam_halt, self.P.lam_max))

        # Clamp inventory to numerical domain.
        q_clamped = float(np.clip(q, self.P.q_min, self.P.q_max))

        # Round inventory to HJB q-grid.
        if self.q_round:
            q_clamped = round(q_clamped / self.P.dq) * self.P.dq
            q_clamped = float(np.clip(q_clamped, self.P.q_min, self.P.q_max))

        it = time_to_go_index(t, self.P.T, self.P.dt, self.P.Nt)
        iL = nearest_index(self.lam_grid, lam_clamped)
        iQ = nearest_index(self.q_grid, q_clamped)

        return it, iL, iQ

    def _sanitize_action(self, action, obs):
        """
        Project the HJB action onto the admissible
        discrete action space.

        Apply the same inventory, trade size and optional
        liquidity-dependent constraints as the simulator
        and HJB solver.
        """

        # Determine the maximum admissible trade size
        # in the current observed market state.
        trade_bound = get_trade_bound(
            max_trade_size=self.P.max_trade_size,
            lam=obs["lambda"],
            lam_min=self.P.lam_min,
            liquidity_buffer=self.P.action_liquidity_buffer,
        )

        # Project onto the admissible action grid.
        return project_trade_to_grid(
            delta=action,
            q=obs["q"],
            q_min=self.P.q_min,
            q_max=self.P.q_max,
            dq=self.P.dq,
            max_trade_size=trade_bound,
        )

    def signal_trade(self, obs):
        """
        Gamma: signal-based trade.
        This is called before the external order.
        """
        signal = obs.get("signal", 0)

        if signal == 0:
            return 0.0

        it, iL, iQ = self._grid_indices(obs)

        if signal == -1:
            gamma = self.pol_sig_minus_hist[it, iL, iQ]
        elif signal == +1:
            gamma = self.pol_sig_plus_hist[it, iL, iQ]
        else:
            gamma = 0.0

        gamma = self._sanitize_action(gamma, obs)

        if self.verbose and gamma != 0.0:
            print(
                f"[HJB signal] t={obs['t']:.4f}, tau={self.P.T - obs['t']:.4f}, "
                f"signal={signal}, lambda={obs['lambda']:.2f}, q={obs['q']:.2f}, "
                f"gamma={gamma:.2f}"
            )

        return gamma

    def state_trade(self, obs):
        """
        Delta: state-based trade.
        This is called after external orders and at regular decision times.
        """
        it, iL, iQ = self._grid_indices(obs)

        delta = self.pol_state_hist[it, iL, iQ]
        delta = self._sanitize_action(delta, obs)

        if self.verbose and delta != 0.0:
            print(
                f"[HJB state] t={obs['t']:.4f}, tau={self.P.T - obs['t']:.4f}, "
                f"lambda={obs['lambda']:.2f}, q={obs['q']:.2f}, "
                f"delta={delta:.2f}"
            )

        return delta
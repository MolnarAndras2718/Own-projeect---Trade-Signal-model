import time
import math
import numpy as np

from copy import deepcopy
from simulator import ModelParams

try:
    from numba import njit
    NUMBA_OK = True
except Exception:
    NUMBA_OK = False




class HJBParams:
    """
    Parameters of the numerical HJBQVI solver.

    Market parameters are inherited from a common ModelParams
    object to ensure consistency between the path simulator
    and the numerical HJB benchmark.

    Only the numerical discretization parameters are
    specified independently.
    """

    def __init__(self, par=None, Nt=500, dlam=0.5):

        # Use the default market model if no configuration
        # is provided explicitly.
        if par is None:
            par = ModelParams()

        # The current HJB solver implements the parametric
        # exponential intensities and linear marginal impact.
        # Arbitrary custom functions are not supported.
        if any(
            fn is not None
            for fn in (par.f_fn, par.g_fn, par.iota_fn)
        ):
            raise ValueError(
                "The HJB solver requires the parametric "
                "intensity and impact functions."
            )

        # ------------------------------------------------
        # Horizon and numerical time discretization
        # ------------------------------------------------

        self.T = par.T
        self.Nt = Nt

        # ------------------------------------------------
        # Liquidity grid
        # ------------------------------------------------

        self.lam_min = par.lambda_min
        self.lam_max = par.lambda_max_plot
        self.dlam = dlam

        # ------------------------------------------------
        # Inventory grid and discrete action space
        # ------------------------------------------------

        self.q_min = -par.q_max
        self.q_max = par.q_max
        self.dq = par.dq

        # Maximum absolute size of a requested trade.
        self.max_trade_size = par.max_trade_size

        # Optional liquidity-dependent action constraint.
        # When enabled, this must match the numerical
        # liquidity grid step dlam.
        self.action_liquidity_buffer = (
            par.action_liquidity_buffer
        )

        # ------------------------------------------------
        # Utility and transaction costs
        # ------------------------------------------------

        self.alpha = par.alpha
        self.sigma_Y = par.auction_sigma
        self.zeta = par.zeta

        # ------------------------------------------------
        # Arrival intensities
        # ------------------------------------------------

        self.theta_f = par.theta_f
        self.theta_g = par.theta_g
        self.kappa_f = par.kappa_f
        self.kappa_g = par.kappa_g

        # ------------------------------------------------
        # Price impact
        # iota(lambda) = theta_i + kappa_i * lambda
        # ------------------------------------------------

        self.theta_i = par.theta_iota
        self.kappa_i = par.kappa_iota

        # ------------------------------------------------
        # Signal probability
        # ------------------------------------------------

        self.p_signal = par.p_signal

        # ------------------------------------------------
        # External order distributions
        # ------------------------------------------------

        # Store independent copies of the arrays so that
        # later changes to ModelParams cannot silently
        # modify the HJB configuration.

        self.eta_sizes = np.array(
            par.market_sizes, dtype=float, copy=True
        )

        self.eta_probs = np.array(
            par.market_probs, dtype=float, copy=True
        )

        self.rho_sizes = np.array(
            par.limit_sizes, dtype=float, copy=True
        )

        self.rho_probs = np.array(
            par.limit_probs, dtype=float, copy=True
        )

        # Basic numerical parameter checks.
        if (
            self.T <= 0
            or self.Nt <= 0
            or self.dlam <= 0
            or self.dq <= 0
        ):
            raise ValueError(
                "Time horizon and grid parameters "
                "must be positive."
            )

    @property
    def dt(self):
        """
        Time step of the numerical HJB scheme.

        Automatically recalculated whenever T or Nt changes.
        """
        return self.T / self.Nt

    @property
    def lam_halt(self):
        """
        Numerical representation of the absorbing halt state.

        This is an artificial grid point below the physical
        minimum liquidity level.
        """
        return self.lam_min - self.dlam

    @property
    def max_abs_action(self):
        """
        Maximum number of discrete action increments.

        For example:
            max_trade_size = 10
            dq = 0.5

        gives 20 increments in each direction and
        41 possible actions including the zero trade.
        """
        return int(
            np.floor(self.max_trade_size / self.dq + 1e-12)
        )

    def assert_matches_model(self, par):
        """
        Check whether the simulator parameters are consistent
        with the parameters used by the HJB solver.

        Initial states, random seeds and simulation decision
        frequencies may differ without changing the
        underlying market model.
        """

        # Construct the corresponding HJB configuration
        # from the supplied simulator parameters.
        other = HJBParams(
            par,
            Nt=self.Nt,
            dlam=self.dlam
        )

        # Compare all stored scalar and array parameters.
        for name, value in vars(other).items():

            if not np.array_equal(
                getattr(self, name), value
            ):
                raise ValueError(
                    f"HJB and simulator parameter "
                    f"mismatch: {name}"
                )




# ============================================================
# External order distributions
# ============================================================



def build_event_arrays(P):
    """
    Builds the discrete event arrays used by the HJB solver.

    The external order sizes and probabilities are taken
    from the common market configuration.

    Event convention:
        kind = 0: market order eta
        kind = 1: limit order / cancellation rho
    """

    events_kind = []
    events_size = []
    events_prob = []

    # External market orders.
    for s, p in zip(P.eta_sizes, P.eta_probs):
        events_kind.append(0)
        events_size.append(s)
        events_prob.append(p)

    # External limit orders and cancellations.
    for s, p in zip(P.rho_sizes, P.rho_probs):
        events_kind.append(1)
        events_size.append(s)
        events_prob.append(p)

    # Convert lists into NumPy arrays for efficient
    # numerical computation with Numba.
    return (
        np.array(events_kind, dtype=np.int64),
        np.array(events_size, dtype=np.float64),
        np.array(events_prob, dtype=np.float64),
    )




if NUMBA_OK:

    @njit
    def f_rate(lam, theta_f, kappa_f):
        return theta_f * math.exp(-kappa_f * lam)


    @njit
    def g_rate(lam, theta_g, kappa_g):
        return theta_g * math.exp(kappa_g * lam)


    @njit
    def impact_I(delta, lam, theta_i, kappa_i):
        """
        I(delta, lambda) = sign(delta) int_0^|delta| iota(lambda - z) dz.
        """
        if delta == 0.0:
            return 0.0

        sgn = 1.0
        if delta < 0.0:
            sgn = -1.0

        a = abs(delta)
        return sgn * (theta_i * a + kappa_i * (lam * a - 0.5 * a * a))


    @njit
    def impact_Xi(delta, lam, theta_i, kappa_i):
        """
        Xi(delta, lambda) = int_0^|delta| I(z, lambda) dz.
        """
        a = abs(delta)
        return theta_i * 0.5 * a * a + kappa_i * (0.5 * lam * a * a - (a ** 3) / 6.0)


    @njit
    def w0(q, lam, zeta, theta_i, kappa_i):
        return -zeta * abs(q) - impact_Xi(q, lam, theta_i, kappa_i)


    @njit
    def r_auction(q, lam, lam_min):
        available = lam - lam_min
        if available < 0.0:
            available = 0.0

        rem = abs(q) - available
        if rem > 0.0:
            return rem

        return 0.0


    @njit
    def LY_normal(a, sigma_Y):
        return 0.5 * sigma_Y * sigma_Y * a * a


    @njit
    def U_abs(a, alpha):
        """
        |U(a)| for U(a) = -exp(-alpha a).
        """
        return math.exp(-alpha * a)


    @njit
    def U_val(a, alpha):
        return -math.exp(-alpha * a)



    @njit
    def clip_trade_to_liquidity(delta, lam, lam_min):
        """
        Upsilon(delta, lambda): if trade would breach lambda_min,
        only the available liquidity is executed.
        """
        avail = lam - lam_min
        if avail < 0.0:
            avail = 0.0

        a = abs(delta)

        if a <= avail:
            return delta

        if delta > 0.0:
            return avail
        elif delta < 0.0:
            return -avail
        else:
            return 0.0


    @njit
    def q_to_index(q, q_min, dq, nQ):
        idx = int(round((q - q_min) / dq))

        if idx < 0:
            idx = 0

        if idx >= nQ:
            idx = nQ - 1

        return idx


    @njit
    def lam_to_frac_index(lam, lam_halt, dlam, nL):
        """
        Fractional lambda index for linear interpolation.
        """
        x = (lam - lam_halt) / dlam

        if x <= 0.0:
            return 0, 0, 0.0

        if x >= nL - 1:
            return nL - 1, nL - 1, 0.0

        lo = int(math.floor(x))
        hi = lo + 1
        w = x - lo

        return lo, hi, w


    @njit
    def interp_V(V, lam, q, lam_halt, dlam, q_min, dq, nL, nQ):
        """
        Linear interpolation only in lambda.
        q is assumed to remain on the q-grid.
        """
        iq = q_to_index(q, q_min, dq, nQ)
        lo, hi, w = lam_to_frac_index(lam, lam_halt, dlam, nL)

        return (1.0 - w) * V[lo, iq] + w * V[hi, iq]


    @njit
    def apply_external_event(lam_after_gamma, event_kind, event_size, lam_min):
        """
        Applies one external order after the signal-based gamma trade.

        Returns:
            lam_new: liquidity after the external event
            eta_exec: executed external market order size
            halt: whether the external event triggered a trading halt

        eta_exec is nonzero only for market orders,
        because price changes only through market orders.

        A trading halt is triggered only if a liquidity-taking
        order would push liquidity strictly below lam_min.
        Reaching lam_min exactly does not trigger a halt.
        """
        eta_exec = 0.0

        # Available liquidity before the external event.
        available = max(lam_after_gamma - lam_min, 0.0)

        # Market orders and cancellations consume liquidity.
        # Positive limit orders provide liquidity.
        is_liquidity_taking = (
            event_kind == 0 or event_size < 0.0
        )

        # Check whether the originally requested order would
        # exceed the available liquidity before capping it.
        halt = (
            is_liquidity_taking
            and abs(event_size) > available + 1e-12
        )

        if event_kind == 0:
            # Market order eta, consumes liquidity.
            eta = event_size
            eta_exec = clip_trade_to_liquidity(
                eta, lam_after_gamma, lam_min
            )
            lam_new = lam_after_gamma - abs(eta_exec)

        else:
            # Limit order / cancellation rho.
            rho = event_size

            if rho >= 0.0:
                # Positive limit order provides liquidity.
                lam_new = lam_after_gamma + rho

            else:
                # Cancellation consumes liquidity.
                rho_exec = -clip_trade_to_liquidity(
                    -rho, lam_after_gamma, lam_min
                )
                lam_new = lam_after_gamma + rho_exec

        # Numerical safeguard: physical liquidity cannot
        # fall below the minimum liquidity threshold.
        if lam_new < lam_min:
            lam_new = lam_min

        return lam_new, eta_exec, halt


    @njit
    def next_after_gamma_and_event(
        V,
        lam, q, gamma_raw,
        event_kind, event_size,
        lam_halt, lam_min, lam_max, dlam,
        q_min, q_max, dq, nL, nQ,
        alpha, zeta, theta_i, kappa_i,
    ):
        """
        Computes continuation value after:
          1. signal-based trade gamma
          2. external event

        Includes the multiplicative exponential factor from the reduced HJB.
        """
        # Check the inventory constraint for the originally
        # requested signal-based trade.
        q_requested = q + gamma_raw

        if q_requested < q_min - 1e-12 or q_requested > q_max + 1e-12:
            # Inadmissible action: exclude it from maximization.
            return -1.0e100

        # Cap the requested trade by available liquidity.
        gamma = clip_trade_to_liquidity(
            gamma_raw, lam, lam_min
        )

        # Inventory after the effectively executed trade.
        q1 = q + gamma

        lam1 = lam - abs(gamma)

        I_gamma = impact_I(gamma, lam, theta_i, kappa_i)
        

        # Available liquidity before the signal-based trade.
        available = max(lam - lam_min, 0.0)

        # Check whether the originally requested signal-based
        # trade exceeds the available liquidity.
        #
        # gamma_raw: originally requested trade size
        # gamma: effectively executed (possibly capped) trade size
        signal_halt = abs(gamma_raw) > available + 1e-12

        # If the signal-based trade itself causes a halt,
        # no external event is applied afterwards.
        if signal_halt:
            lam2 = lam_halt
            eta_exec = 0.0
            I_eta = 0.0

        else:
            # Apply the external event after the signal-based trade.
            # The halt flag indicates whether the external order
            # exceeds the remaining available liquidity.
            lam2, eta_exec, external_halt = apply_external_event(
                lam1, event_kind, event_size, lam_min
            )

            # Price impact of the executed external market order.
            I_eta = impact_I(
                eta_exec, lam1, theta_i, kappa_i
            )

            if external_halt:
                # Move to the numerical absorbing halt state.
                lam2 = lam_halt

            elif lam2 > lam_max:
                # Enforce the upper numerical liquidity boundary.
                lam2 = lam_max

        
        A = w0(gamma, lam, zeta, theta_i, kappa_i) + (I_gamma + I_eta) * q1
        factor = U_abs(A, alpha)

        cont = interp_V(V, lam2, q1, lam_halt, dlam, q_min, dq, nL, nQ)
        return cont * factor


    @njit
    def next_after_state_trade(
        V,
        lam, q, delta_raw,
        lam_halt, lam_min, lam_max, dlam,
        q_min, q_max, dq, nL, nQ,
        alpha, zeta, theta_i, kappa_i,
    ):
        """
        State-based trade operator.
        """
        # Check the inventory constraint for the originally
        # requested state-based trade.
        q_requested = q + delta_raw

        if q_requested < q_min - 1e-12 or q_requested > q_max + 1e-12:
            # Inadmissible action: exclude it from maximization.
            return -1.0e100

        # Cap the requested trade by available liquidity.
        delta = clip_trade_to_liquidity(
            delta_raw, lam, lam_min
        )

        # Inventory after the effectively executed trade.
        q1 = q + delta

        
        # Physical liquidity after executing the capped trade.
        lam1 = lam - abs(delta)

        # Available liquidity before the state-based trade.
        available = max(lam - lam_min, 0.0)

        # A halt occurs only if the originally requested
        # trade exceeds the available liquidity.
        #
        # delta_raw: originally requested trade size
        # delta: effectively executed (possibly capped) trade size
        halt = abs(delta_raw) > available + 1e-12

        if halt:
            # Move to the numerical absorbing halt state.
            lam1 = lam_halt

        elif lam1 > lam_max:
            # Enforce the upper numerical liquidity boundary.
            lam1 = lam_max

        I_delta = impact_I(delta, lam, theta_i, kappa_i)
        A = w0(delta, lam, zeta, theta_i, kappa_i) + I_delta * q1
        factor = U_abs(A, alpha)

        cont = interp_V(V, lam1, q1, lam_halt, dlam, q_min, dq, nL, nQ)
        return cont * factor


    @njit
    def initialize_V0(
        lam_grid, q_grid,
        lam_min, lam_halt,
        alpha, sigma_Y, zeta, theta_i, kappa_i,
    ):
        nL = len(lam_grid)
        nQ = len(q_grid)
        V = np.empty((nL, nQ))

        for iL in range(nL):
            lam = lam_grid[iL]

            for iQ in range(nQ):
                q = q_grid[iQ]

                if lam <= lam_halt + 1e-12:
                    # Already halted bucket.
                    exponent = (
                        -alpha * w0(q, lam_min, zeta, theta_i, kappa_i)
                        + LY_normal(alpha * q, sigma_Y)
                    )
                    V[iL, iQ] = -math.exp(exponent)

                else:
                    r = r_auction(q, lam, lam_min)
                    exponent = (
                        -alpha * w0(q, lam, zeta, theta_i, kappa_i)
                        + LY_normal(alpha * r, sigma_Y)
                    )
                    V[iL, iQ] = -math.exp(exponent)

        return V


    @njit
    def solve_one_step(
        V_old,
        lam_grid, q_grid,
        events_kind, events_size, events_prob,
        dt,
        p_signal,
        lam_halt, lam_min, lam_max, dlam,
        q_min, q_max, dq,
        alpha, sigma_Y, zeta,
        theta_f, theta_g, kappa_f, kappa_g,
        theta_i, kappa_i,
        max_abs_action,
        use_paper_action_space,
    ):
        nL = len(lam_grid)
        nQ = len(q_grid)
        n_events = len(events_kind)

        V_prop = np.empty_like(V_old)
        pol_sig_minus = np.zeros((nL, nQ))
        pol_sig_plus = np.zeros((nL, nQ))
        pol_state = np.zeros((nL, nQ))

        # ----------------------------
        # Propagation L-operator
        # ----------------------------
        for iL in range(nL):
            lam = lam_grid[iL]

            for iQ in range(nQ):
                q = q_grid[iQ]

                # Halt bucket boundary remains fixed
                if lam <= lam_halt + 1e-12:
                    exponent = (
                        -alpha * w0(q, lam_min, zeta, theta_i, kappa_i)
                        + LY_normal(alpha * q, sigma_Y)
                    )
                    V_prop[iL, iQ] = -math.exp(exponent)
                    pol_sig_minus[iL, iQ] = 0.0
                    pol_sig_plus[iL, iQ] = 0.0
                    continue

                h0 = V_old[iL, iQ]
                drift = 0.0

                fr = f_rate(lam, theta_f, kappa_f)
                gr = g_rate(lam, theta_g, kappa_g)

                # 1) No-signal contribution:
                # with probability 1-p_signal, event arrives but trader cannot pre-trade.
                for ev in range(n_events):
                    kind = events_kind[ev]
                    size = events_size[ev]
                    prob = events_prob[ev]

                    if kind == 0:
                        rate = (1.0 - p_signal) * gr * prob
                    else:
                        rate = (1.0 - p_signal) * fr * prob

                    val = next_after_gamma_and_event(
                        V_old, lam, q, 0.0, kind, size,
                        lam_halt, lam_min, lam_max, dlam,
                        q_min, q_max, dq, nL, nQ,
                        alpha, zeta, theta_i, kappa_i,
                    )
                    drift += rate * (val - h0)

                # 2) Signal z = -1: liquidity-taking event.
                # market orders + cancellations
                best_minus = -1.0e100
                best_gamma_minus = 0.0

                for a_int in range(-max_abs_action, max_abs_action + 1):
                    gamma_raw = a_int * dq

                    # Numerical action constraint from the paper.
                    # Exclude redundant oversized requested trades.
                    if use_paper_action_space:
                        action_bound = (
                            max(lam - lam_min, 0.0) + dlam
                        )

                        if abs(gamma_raw) > action_bound + 1e-12:
                            continue

                    acc = 0.0
                    feasible_any = False

                    for ev in range(n_events):
                        kind = events_kind[ev]
                        size = events_size[ev]
                        prob = events_prob[ev]

                        is_liquidity_taking = False

                        if kind == 0:
                            is_liquidity_taking = True
                            rate = p_signal * gr * prob
                        else:
                            if size < 0.0:
                                is_liquidity_taking = True
                                rate = p_signal * fr * prob
                            else:
                                rate = 0.0

                        if is_liquidity_taking:
                            val = next_after_gamma_and_event(
                                V_old, lam, q, gamma_raw, kind, size,
                                lam_halt, lam_min, lam_max, dlam,
                                q_min, q_max, dq, nL, nQ,
                                alpha, zeta, theta_i, kappa_i,
                            )

                            if val > -1.0e90:
                                feasible_any = True

                            acc += rate * (val - h0)

                    if feasible_any and acc > best_minus:
                        best_minus = acc
                        best_gamma_minus = gamma_raw

                if best_minus > -1.0e90:
                    drift += best_minus

                pol_sig_minus[iL, iQ] = best_gamma_minus

                # 3) Signal z = +1: liquidity-providing event.
                # positive limit orders
                best_plus = -1.0e100
                best_gamma_plus = 0.0

                for a_int in range(-max_abs_action, max_abs_action + 1):
                    gamma_raw = a_int * dq

                    # Numerical action constraint from the paper.
                    # Exclude redundant oversized requested trades.
                    if use_paper_action_space:
                        action_bound = (
                            max(lam - lam_min, 0.0) + dlam
                        )

                        if abs(gamma_raw) > action_bound + 1e-12:
                            continue

                    acc = 0.0
                    feasible_any = False

                    for ev in range(n_events):
                        kind = events_kind[ev]
                        size = events_size[ev]
                        prob = events_prob[ev]

                        is_liquidity_providing = False

                        if kind == 1 and size > 0.0:
                            is_liquidity_providing = True
                            rate = p_signal * fr * prob
                        else:
                            rate = 0.0

                        if is_liquidity_providing:
                            val = next_after_gamma_and_event(
                                V_old, lam, q, gamma_raw, kind, size,
                                lam_halt, lam_min, lam_max, dlam,
                                q_min, q_max, dq, nL, nQ,
                                alpha, zeta, theta_i, kappa_i,
                            )

                            if val > -1.0e90:
                                feasible_any = True

                            acc += rate * (val - h0)

                    if feasible_any and acc > best_plus:
                        best_plus = acc
                        best_gamma_plus = gamma_raw

                if best_plus > -1.0e90:
                    drift += best_plus

                pol_sig_plus[iL, iQ] = best_gamma_plus

                V_prop[iL, iQ] = h0 + dt * drift

        # ----------------------------
        # State-based trade M-operator
        # ----------------------------
        V_new = np.empty_like(V_old)

        for iL in range(nL):
            lam = lam_grid[iL]

            for iQ in range(nQ):
                q = q_grid[iQ]

                if lam <= lam_halt + 1e-12:
                    V_new[iL, iQ] = V_prop[iL, iQ]
                    pol_state[iL, iQ] = 0.0
                    continue

                best_val = V_prop[iL, iQ]
                best_delta = 0.0

                for a_int in range(-max_abs_action, max_abs_action + 1):
                    delta_raw = a_int * dq

                    # Apply the same admissible action constraint
                    # to state-based and signal-based trades.
                    if use_paper_action_space:
                        action_bound = (
                            max(lam - lam_min, 0.0) + dlam
                        )

                        if abs(delta_raw) > action_bound + 1e-12:
                            continue

                    val = next_after_state_trade(
                        V_prop, lam, q, delta_raw,
                        lam_halt, lam_min, lam_max, dlam,
                        q_min, q_max, dq, nL, nQ,
                        alpha, zeta, theta_i, kappa_i,
                    )

                    if val > best_val:
                        best_val = val
                        best_delta = delta_raw

                V_new[iL, iQ] = best_val
                pol_state[iL, iQ] = best_delta

        return V_new, pol_state, pol_sig_minus, pol_sig_plus



def solve_hjb(P=None, store_history: bool = True, progress_every: int = 25):
    """
    Solve the HJBQVI benchmark problem.

    Parameters
    ----------
    P:
        HJBParams-like object. If None, the default HJBParams is used.
    store_history:
        If True, store value and policy arrays for all time steps.
    progress_every:
        Print progress every this many time steps.

    Returns
    -------
    dict with:
        V, V_hist, pol_state_hist, pol_sig_minus_hist, pol_sig_plus_hist,
        lam_grid, q_grid, params
    """
    if not NUMBA_OK:
        raise RuntimeError("Numba is not available. Install it with: pip install numba")

    if P is None:
        # Use the default market and numerical configuration.
        P = HJBParams()

    else:
        # Preserve the configuration used for this solution.
        # Later parameter changes must not modify the
        # parameters associated with an existing HJB result.
        P = deepcopy(P)


    # Determine whether the paper's numerical action
    # constraint should be applied.
    use_paper_action_space = (
        P.action_liquidity_buffer is not None
    )

    # The simulator's liquidity buffer must coincide
    # with the liquidity grid step of the HJB solver.
    if use_paper_action_space:

        if not np.isclose(
            P.action_liquidity_buffer,
            P.dlam,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(
                "The action liquidity buffer must "
                "equal the HJB liquidity grid step."
            )
    
    # Construct external events from the common
    # market configuration.
    events_kind, events_size, events_prob = build_event_arrays(P)

    lam_grid = np.arange(P.lam_halt, P.lam_max + 0.5 * P.dlam, P.dlam)
    q_grid = np.arange(P.q_min, P.q_max + 0.5 * P.dq, P.dq)

    V = initialize_V0(
        lam_grid,
        q_grid,
        P.lam_min,
        P.lam_halt,
        P.alpha,
        P.sigma_Y,
        P.zeta,
        P.theta_i,
        P.kappa_i,
    )

    nL, nQ = V.shape

    if store_history:
        V_hist = np.empty((P.Nt + 1, nL, nQ))
        pol_state_hist = np.zeros((P.Nt + 1, nL, nQ))
        pol_sig_minus_hist = np.zeros((P.Nt + 1, nL, nQ))
        pol_sig_plus_hist = np.zeros((P.Nt + 1, nL, nQ))

        V_hist[0] = V
    else:
        V_hist = None
        pol_state_hist = None
        pol_sig_minus_hist = None
        pol_sig_plus_hist = None

    start = time.time()

    for n in range(1, P.Nt + 1):
        V, pol_state, pol_sig_minus, pol_sig_plus = solve_one_step(
            V,
            lam_grid,
            q_grid,
            events_kind,
            events_size,
            events_prob,
            P.dt,
            P.p_signal,
            P.lam_halt,
            P.lam_min,
            P.lam_max,
            P.dlam,
            P.q_min,
            P.q_max,
            P.dq,
            P.alpha,
            P.sigma_Y,
            P.zeta,
            P.theta_f,
            P.theta_g,
            P.kappa_f,
            P.kappa_g,
            P.theta_i,
            P.kappa_i,
            P.max_abs_action,
            use_paper_action_space,
        )

        if store_history:
            V_hist[n] = V
            pol_state_hist[n] = pol_state
            pol_sig_minus_hist[n] = pol_sig_minus
            pol_sig_plus_hist[n] = pol_sig_plus

        if progress_every is not None and (
            n == 1 or n % progress_every == 0 or n == P.Nt
        ):
            elapsed = time.time() - start
            rate = n / max(elapsed, 1e-12)
            remaining = (P.Nt - n) / rate

            print(
                f"step {n:5d}/{P.Nt} | "
                f"{100 * n / P.Nt:6.2f}% | "
                f"elapsed {elapsed:7.1f}s | ETA {remaining:7.1f}s"
            )

    return {
        "V": V,
        "V_hist": V_hist,
        "pol_state_hist": pol_state_hist,
        "pol_sig_minus_hist": pol_sig_minus_hist,
        "pol_sig_plus_hist": pol_sig_plus_hist,
        "lam_grid": lam_grid,
        "q_grid": q_grid,
        "params": P,
    }

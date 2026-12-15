import numpy as np

from simulator import (
    ModelParams,
    State,
    sample_external_event,
    apply_external_market_order,
    apply_external_limit_or_cancel,
    execute_trader_trade,
    terminal_wealth,
)

from rl_reward import terminal_reward

from action_space import (
    get_feasible_actions,
    get_trade_bound,
)


class TradingEnv:
    """
    Event-driven reinforcement learning environment
    for the trade signal model.

    The environment reuses the original market simulator
    and its admissible trading constraints.
    """

    # Decision types.
    STATE_DECISION = 0
    SIGNAL_DECISION = 1

    def __init__(self, par: ModelParams):

        self.par = par

        # Construct the global discrete action space.
        # Each action index corresponds to a requested
        # trade size in lots.
        n = int(np.floor(
            par.max_trade_size / par.dq + 1e-12
        ))

        self.actions = np.arange(-n, n + 1) * par.dq
        self.n_actions = len(self.actions)

        # Scaling factor for liquidity observations.
        self.lambda_scale = max(
            abs(par.lambda_min),
            abs(par.lambda_max_plot),
            1.0,
        )

        self.state = None
        self.done = False

    def reset(self, seed=None):
        """
        Initialize a new trading episode.
        """

        # Random number generator for future market events.
        self.rng = np.random.default_rng(seed)

        # Initialize the original market state.
        self.state = State(
            t=0.0,
            lam=self.par.lambda0,
            q=self.par.q0,
            p=self.par.p0,
            x=self.par.x0,
        )

        # Initial mark-to-market wealth.
        self.initial_wealth = (
            self.state.x + self.state.q * self.state.p
        )

        # Every episode begins with a state-based decision.
        self.signal = 0
        self.decision_type = self.STATE_DECISION

        self.done = False

        # Regular decision grid on [0, T).
        # The initial decision at t = 0 is already
        # provided by reset().
        self.decision_times = np.linspace(
            0.0,
            self.par.T,
            self.par.n_decision_times + 1,
        )[:-1]

        # Start from the next regular decision time.
        self.next_decision_idx = 1

        # Store a pending external event internally
        # until the signal-based decision is executed.
        self._pending_event = None

        return self._get_obs(), {
            "action_mask": self.action_mask()
        }

    def _get_obs(self):
        """
        Construct the observation available to the agent.

        Time, liquidity and inventory are normalized.
        Wealth is expressed relative to initial wealth.
        """

        s = self.state

        # Current mark-to-market wealth.
        wealth = s.x + s.q * s.p

        return np.array([
            (self.par.T - s.t) / self.par.T,
            s.lam / self.lambda_scale,
            s.q / self.par.q_max,
            self.signal,
            self.decision_type,
            wealth - self.initial_wealth,
        ], dtype=np.float32)

    def action_mask(self):
        """
        Return a Boolean mask identifying the admissible
        actions in the current market state.
        """

        # No further actions are available after termination.
        if self.done or self.state.halted:
            return np.zeros(self.n_actions, dtype=bool)

        # Liquidity-dependent trade size constraint.
        trade_bound = get_trade_bound(
            max_trade_size=self.par.max_trade_size,
            lam=self.state.lam,
            lam_min=self.par.lambda_min,
            liquidity_buffer=self.par.action_liquidity_buffer,
        )

        # Reuse the previously validated action space.
        feasible_actions = get_feasible_actions(
            q=self.state.q,
            q_min=-self.par.q_max,
            q_max=self.par.q_max,
            dq=self.par.dq,
            max_trade_size=trade_bound,
        )

        # Match admissible trade sizes to global action indices.
        return np.any(
            np.isclose(
                self.actions[:, None],
                feasible_actions[None, :],
                rtol=0.0,
                atol=1e-12,
            ),
            axis=1,
        )

    def _advance_clock(self):
        """
        Advance time to the next regular decision,
        external market event or terminal time.

        This method does not execute any orders.
        """

        if self.done or self.state.halted:
            raise RuntimeError("Episode has terminated.")

        if self._pending_event is not None:
            raise RuntimeError("External event is still pending.")

        # Sample the next external event using the
        # original market simulator.
        wait, ext_type, ext_size, true_signal = (
            sample_external_event(
                self.state,
                self.par,
                self.rng,
            )
        )

        t_external = self.state.t + wait

        # Find the next regular decision time.
        if self.next_decision_idx < len(self.decision_times):
            t_regular = self.decision_times[
                self.next_decision_idx
            ]
        else:
            t_regular = np.inf

        # Case 1: a regular decision occurs first.
        if t_regular <= t_external and t_regular < self.par.T:

            self.state.t = float(t_regular)
            self.next_decision_idx += 1

            return "regular"

        # Case 2: the terminal time is reached.
        if t_external >= self.par.T:

            self.state.t = self.par.T

            return "terminal"

        # Case 3: an external market event occurs first.
        self.state.t = float(t_external)

        # The trader observes a private signal only
        # with probability p_signal.
        observed_signal = (
            true_signal
            if self.rng.random() < self.par.p_signal
            else 0
        )

        # Store the event privately.
        # Its exact type and size must not be exposed
        # to the agent before the signal-based trade.
        self._pending_event = (
            ext_type,
            ext_size,
            observed_signal,
        )

        return "external"


    def _apply_pending_event(self):
        """
        Execute the previously sampled external event
        using the original market simulator.
        """

        if self._pending_event is None:
            raise RuntimeError("No pending external event.")

        if self.state.halted:
            raise RuntimeError("Trading has been halted.")

        ext_type, ext_size, _ = self._pending_event

        # Market orders consume liquidity and move the price.
        if ext_type == "market":
            self.state, event = apply_external_market_order(
                self.state,
                ext_size,
                self.par,
            )

        # Limit orders and cancellations modify liquidity.
        elif ext_type == "limit":
            self.state, event = apply_external_limit_or_cancel(
                self.state,
                ext_size,
                self.par,
            )

        else:
            raise ValueError("Unknown external event type.")

        # The event has now been executed.
        self._pending_event = None

        # Any subsequent decision is state-based.
        self.signal = 0
        self.decision_type = self.STATE_DECISION

        return event


    def _advance_to_decision(self):
        """
        Advance the market to the next agent decision
        or to episode termination.
        """

        if self.state.halted:
            return "terminal"

        event_kind = self._advance_clock()

        # The trading horizon has ended.
        if event_kind == "terminal":
            return "terminal"

        # Regular state-based decision.
        if event_kind == "regular":
            self.signal = 0
            self.decision_type = self.STATE_DECISION

            return "state"

        # An external event has arrived.
        _, _, observed_signal = self._pending_event

        if observed_signal != 0:

            # Pause before executing the external order.
            # The agent observes the signal, but not the
            # exact type or size of the pending order.
            self.signal = observed_signal
            self.decision_type = self.SIGNAL_DECISION

            return "signal"

        # Without a private signal, execute the external
        # order immediately, before the agent can act.
        self._apply_pending_event()

        if self.state.halted:
            return "terminal"

        return "state"

    def _finish_episode(self):
        """
        Finalize the episode at the trading horizon
        or after a trading halt.

        Reuse the original terminal liquidation mechanism,
        including the random auction shock.
        """

        # Preserve the actual trading halt time.
        halt_time = (
            self.state.t if self.state.halted else None
        )

        # No further trading is possible after termination.
        self.done = True
        self._pending_event = None

        self.signal = 0
        self.decision_type = self.STATE_DECISION

        # Match the terminal timestamp of the simulator.
        self.state.t = self.par.T

        # Calculate terminal wealth including liquidation
        # costs and the possible Gaussian auction shock.
        wealth = terminal_wealth(
            self.state,
            self.par,
            self.rng,
        )

        # Transform exponential utility into RL reward.
        reward = terminal_reward(
            terminal_wealth=wealth,
            initial_wealth=self.initial_wealth,
            alpha=self.par.alpha,
        )

        info = {
            "action_mask": self.action_mask(),
            "terminal_wealth": wealth,
            "halted": self.state.halted,
            "halt_time": halt_time,
        }

        return self._get_obs(), reward, True, info


    def step(self, action):
        """
        Execute one agent action and advance the market
        to the next decision opportunity.

        The action is an integer index in self.actions.

        Returns:
            observation, reward, done, info
        """

        if self.state is None:
            raise RuntimeError("Call reset() first.")

        if self.done:
            raise RuntimeError("Episode has terminated.")

        # Validate the action index.
        if not isinstance(action, (int, np.integer)):
            raise ValueError("Action must be an integer index.")

        if not 0 <= action < self.n_actions:
            raise ValueError("Invalid action index.")

        # Reject actions outside the admissible action set.
        if not self.action_mask()[action]:
            raise ValueError("Action is not admissible.")

        # Convert the action index into a trade size.
        delta = float(self.actions[action])

        # Remember the current decision type.
        is_signal = (
            self.decision_type == self.SIGNAL_DECISION
        )

        trade_label = (
            "signal_trade" if is_signal else "state_trade"
        )

        # Execute the trader's requested order using
        # the original market simulator.
        self.state, trade_event = execute_trader_trade(
            self.state,
            delta,
            self.par,
            trade_label,
        )

        # Case 1: the trader's own order triggers a halt.
        if self.state.halted:
            return self._finish_episode()

        # Case 2: signal-based decision.
        if is_signal:

            # The trader has acted before the external order.
            # Now execute the previously sampled event.
            self._apply_pending_event()

            if self.state.halted:
                return self._finish_episode()

            # A state-based decision follows immediately
            # after the external order, at the same time.
            next_decision = "state"

        # Case 3: ordinary state-based decision.
        else:

            # Advance time until the next opportunity
            # to make a trading decision.
            next_decision = self._advance_to_decision()

            if next_decision == "terminal":
                return self._finish_episode()

        # Intermediate rewards are zero.
        # Utility is received only at episode termination.
        reward = 0.0

        info = {
            "action_mask": self.action_mask(),
            "executed_trade": trade_event["executed"],
            "decision": next_decision,
            "halted": False,
        }

        return self._get_obs(), reward, False, info
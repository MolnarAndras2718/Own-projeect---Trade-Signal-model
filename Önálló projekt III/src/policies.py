from typing import Dict, Any

import numpy as np




class Policy:
    """
    Base policy class.

    A policy receives the current observation and returns a trade size.

    Convention:
      trade > 0: buy
      trade < 0: sell
    """

    def reset(self):
        pass

    def signal_trade(self, obs: Dict[str, Any]) -> float:
        """
        Called before the external order arrives, if a signal is observed.

        obs["signal"]:
            +1: liquidity provision coming
            -1: liquidity taking coming
             0: no signal
        """
        return 0.0

    def state_trade(self, obs: Dict[str, Any]) -> float:
        """
        Called after the external order, and also on regular decision grid times.
        """
        return 0.0


class NoTradePolicy(Policy):
    """
    Benchmark policy that never trades.
    """
    pass


class TWAPPolicy(Policy):
    """
    Time-Weighted Average Price (TWAP) benchmark policy.

    Gradually moves the inventory from its initial value
    q0 to a target inventory over the time horizon [0,T].

    The policy follows a deterministic linear inventory
    schedule:

        q_target(t) = q0 + (t/T) * (target_q - q0)

    If q0 > target_q, the trader sells.
    If q0 < target_q, the trader buys.

    The market environment handles action discretization,
    inventory constraints and liquidity constraints.
    """

    def __init__(
        self,
        target_q: float = 0.0,
        max_child: float = 1.0,
    ):
        self.target_q = target_q
        self.max_child = max_child

        self.reset()

    def reset(self):
        """
        Reset the policy before starting a new episode.
        """
        self.initial_q = None

    def _remember_initial_inventory(self, obs):
        """
        Store the initial inventory at the first observation.
        """
        if self.initial_q is None:
            self.initial_q = float(obs["q"])

    def state_trade(self, obs: Dict[str, Any]) -> float:

        # Store the initial inventory if necessary.
        self._remember_initial_inventory(obs)

        t = obs["t"]
        T = obs["T"]
        q = obs["q"]

        # Fraction of the trading horizon already elapsed.
        fraction = np.clip(t / T, 0.0, 1.0)

        # Calculate the desired inventory at the current time.
        scheduled_q = (
            self.initial_q
            + fraction * (self.target_q - self.initial_q)
        )

        # Difference between scheduled and actual inventory.
        diff = scheduled_q - q

        # Overall direction of the execution strategy:
        # -1: sell, +1: buy, 0: no initial execution required.
        direction = np.sign(
            self.target_q - self.initial_q
        )

        # Do not reverse earlier execution.
        # If the trader is already ahead of the schedule,
        # wait until the target inventory catches up.
        if direction != 0 and direction * diff <= 0:
            return 0.0

        # Limit the size of an individual child order.
        return float(
            np.clip(diff, -self.max_child, self.max_child)
        )


class SignalAwareExecutionPolicy(TWAPPolicy):
    """
    Signal-aware extension of the TWAP benchmark.

    Without signals, the policy follows the same linear
    inventory schedule as the standard TWAP policy.

    When a liquidity-taking signal is observed, the trader
    may execute part of the remaining inventory before
    the external order reduces market liquidity.

    This is a heuristic benchmark, not an optimal policy.
    """

    def __init__(
        self,
        target_q: float = 0.0,
        signal_child: float = 2.0,
        state_child: float = 1.0,
        speculate_when_low_liquidity: bool = False,
        low_liquidity_threshold: float = -10.0,
    ):

        # Initialize the underlying TWAP strategy.
        super().__init__(
            target_q=target_q,
            max_child=state_child,
        )

        # Maximum requested signal-based child order size.
        self.signal_child = signal_child

        # Maximum requested state-based child order size.
        self.state_child = state_child

        # Optional speculative behavior.
        self.speculate_when_low_liquidity = (
            speculate_when_low_liquidity
        )

        self.low_liquidity_threshold = (
            low_liquidity_threshold
        )

    def signal_trade(self, obs: Dict[str, Any]) -> float:
        """
        Determine the signal-based trade before the
        external market event is executed.
        """

        # Store the initial inventory before executing
        # any signal-based trade.
        self._remember_initial_inventory(obs)

        q = obs["q"]
        lam = obs["lambda"]
        signal = obs["signal"]

        # Liquidity-taking signal:
        # accelerate execution before liquidity worsens.
        if signal == -1:

            # Sell if inventory is above the target.
            if q > self.target_q:
                return -min(
                    self.signal_child,
                    q - self.target_q
                )

            # Buy if inventory is below the target.
            if q < self.target_q:
                return min(
                    self.signal_child,
                    self.target_q - q
                )

        # Optional speculative toy behavior for
        # liquidity-providing signals.
        #
        # Disabled by default because the main purpose
        # of this benchmark is inventory execution.
        if (
            self.speculate_when_low_liquidity
            and signal == +1
            and lam < self.low_liquidity_threshold
        ):
            return min(1.0, obs["q_max"] - q)

        # Otherwise, no signal-based trade is executed.
        return 0.0
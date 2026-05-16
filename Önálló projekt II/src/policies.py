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
    Simple benchmark: gradually trade from current inventory to target_q over [0,T].
    If q > target_q, it sells.
    If q < target_q, it buys.
    """

    def __init__(self, target_q: float = 0.0, max_child: float = 1.0):
        self.target_q = target_q
        self.max_child = max_child

    def state_trade(self, obs: Dict[str, Any]) -> float:
        t = obs["t"]
        T = obs["T"]
        q = obs["q"]

        remaining_time = max(T - t, 1e-8)
        desired_speed = (self.target_q - q) / remaining_time

        dt = obs.get("dt_decision", 1.0 / 50.0)
        raw = desired_speed * dt

        return float(np.clip(raw, -self.max_child, self.max_child))


class SignalAwareExecutionPolicy(Policy):
    """
    Simple signal-aware benchmark policy.

    Intuition for liquidation q -> 0:
      - If q > target_q and signal says liquidity taking is coming, sell before it.
      - If q < target_q and signal says liquidity taking is coming, buy before it.
      - Otherwise use a slow state-based rule moving toward target_q.

    This is not the HJB-optimal policy. It is a simple heuristic benchmark.
    """

    def __init__(
        self,
        target_q: float = 0.0,
        signal_child: float = 2.0,
        state_child: float = 1.0,
        speculate_when_low_liquidity: bool = False,
        low_liquidity_threshold: float = -10.0,
    ):
        self.target_q = target_q
        self.signal_child = signal_child
        self.state_child = state_child
        self.speculate_when_low_liquidity = speculate_when_low_liquidity
        self.low_liquidity_threshold = low_liquidity_threshold

    def signal_trade(self, obs: Dict[str, Any]) -> float:
        q = obs["q"]
        lam = obs["lambda"]
        signal = obs["signal"]

        # Liquidity-taking signal: reduce current inventory before liquidity worsens.
        if signal == -1:
            if q > self.target_q:
                return -min(self.signal_child, q - self.target_q)
            if q < self.target_q:
                return min(self.signal_child, self.target_q - q)

        # Optional speculative toy behavior for liquidity-providing signals.
        if self.speculate_when_low_liquidity and signal == +1 and lam < self.low_liquidity_threshold:
            return min(1.0, obs["q_max"] - q)

        return 0.0

    def state_trade(self, obs: Dict[str, Any]) -> float:
        q = obs["q"]
        t = obs["t"]
        T = obs["T"]

        # Near terminal: finish more aggressively.
        if T - t < 0.10:
            return float(np.clip(self.target_q - q, -self.state_child, self.state_child))

        # Otherwise slowly move toward target.
        diff = self.target_q - q
        return float(np.clip(diff, -self.state_child, self.state_child))
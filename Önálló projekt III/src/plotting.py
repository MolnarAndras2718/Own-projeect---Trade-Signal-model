from typing import Optional, Dict, Any, Tuple

import pandas as pd
import matplotlib.pyplot as plt



def plot_compact_path(
    df: pd.DataFrame,
    title: str = "Compact path plot",
    figsize: Tuple[int, int] = (14, 8),
):
    """
    Compact 2x2 plot for quick inspection of one simulated path.
    """

    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True)
    axes = axes.ravel()

    axes[0].step(df["t"], df["lambda"], where="post", linewidth=2)
    axes[0].set_title("Liquidity")
    axes[0].set_ylabel(r"$\lambda_t$")
    axes[0].grid(True, alpha=0.3)

    axes[1].step(df["t"], df["q"], where="post", linewidth=2)
    axes[1].axhline(0.0, linestyle="--", linewidth=1)
    axes[1].set_title("Inventory")
    axes[1].set_ylabel(r"$Q_t$")
    axes[1].grid(True, alpha=0.3)

    axes[2].step(df["t"], df["p"], where="post", linewidth=2)
    axes[2].set_title("Price")
    axes[2].set_ylabel(r"$P_t$")
    axes[2].grid(True, alpha=0.3)

    axes[3].step(df["t"], df["wealth"], where="post", linewidth=2)
    axes[3].set_title("Liquidation wealth")
    axes[3].set_ylabel(r"$w_t$")
    axes[3].grid(True, alpha=0.3)

    for ax in axes:
        ax.set_xlabel("time")

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()
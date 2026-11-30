from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    seeds = (1, 2, 3)

    # Rainbow DQN
    rainbow_runs = [
        np.loadtxt(
            Path("runs") / f"s{seed}" / "training.csv",
            delimiter=",",
            skiprows=1,
            ndmin=2,
        )
        for seed in seeds
    ]

    # Nature CNN DQN (baseline)
    baseline_runs = [
        np.loadtxt(
            Path("runs") / f"s{seed}_base" / "training.csv",
            delimiter=",",
            skiprows=1,
            ndmin=2,
        )
        for seed in seeds
    ]

    steps = np.arange(10000, 100001, 10000)

    all_runs = rainbow_runs + baseline_runs
    if any(not np.array_equal(run[:, 0], steps) for run in all_runs):
        raise SystemExit("All six runs must reach 100,000 steps before plotting.")

    # Rainbow DQN statistics
    rainbow_values = np.stack([run[:, 1] for run in rainbow_runs])
    rainbow_mean = rainbow_values.mean(axis=0)
    rainbow_std = rainbow_values.std(axis=0, ddof=1)

    # Nature CNN DQN statistics
    baseline_values = np.stack([run[:, 1] for run in baseline_runs])
    baseline_mean = baseline_values.mean(axis=0)
    baseline_std = baseline_values.std(axis=0, ddof=1)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")

    # Baseline
    ax.plot(steps, baseline_mean, label="Nature CNN DQN (3 seeds)", color="#3453a0")
    ax.fill_between(
        steps,
        baseline_mean - baseline_std,
        baseline_mean + baseline_std,
        alpha=0.2,
        color="#3453a0",
    )

    # Rainbow
    ax.plot(steps, rainbow_mean, label="Rainbow DQN (3 seeds)", color="#d58a35")
    ax.fill_between(
        steps,
        rainbow_mean - rainbow_std,
        rainbow_mean + rainbow_std,
        alpha=0.2,
        color="#d58a35",
    )

    ax.set(
        xlabel="Training environment steps",
        ylabel="Mean evaluation return",
        ylim=(0, 100),
    )

    ax.spines["bottom"].set_zorder(0)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig("baseline.png", dpi=160)
    plt.close(fig)

import re
import tomllib
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from model import find_min_support, simulate
from model_classes import ModelParams

SCENARIOS_PATH = Path("scenarios.toml")
OUTPUTS_DIR = Path("plots")
COMBO_DIR = OUTPUTS_DIR / "combo"


def _build_shocks(T: int, entries: list[dict[str, float | int]]) -> np.ndarray:
    shocks = np.zeros((T, 5))
    for entry in entries:
        shocks[int(entry["month"]) - 1, int(entry["category"])] = float(entry["rate"])
    return shocks


def load_scenarios(path: Path) -> dict[str, ModelParams]:
    with path.open("rb") as f:
        raw = tomllib.load(f)

    scenarios: dict[str, ModelParams] = {}
    for name, cfg in raw["scenario"].items():
        cfg = dict(cfg)
        base_name = cfg.pop("base", None)
        shock_entries = cfg.pop("shocks", None)

        if base_name is not None:
            base = scenarios[base_name]
            T = int(cfg.get("T", base.T))
            if shock_entries is not None:
                cfg["shocks"] = _build_shocks(T, shock_entries)
            scenarios[name] = replace(base, **cfg)
        else:
            T = int(cfg.get("T", 12))
            if shock_entries is not None:
                cfg["shocks"] = _build_shocks(T, shock_entries)
            scenarios[name] = ModelParams(**cfg)

    return scenarios


def main() -> None:
    scenarios = load_scenarios(SCENARIOS_PATH)
    results = {name: simulate(sc) for name, sc in scenarios.items()}

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    COMBO_DIR.mkdir(parents=True, exist_ok=True)
    categories = ["Food", "Groceries", "Accomm.", "Transport", "Comms."]

    # Reserve balance over months (trajectory)
    fig, axes = plt.subplots(
        1, len(results), sharey=True, figsize=(4 * len(results), 4)
    )
    for ax, (name, out) in zip(axes, results.items()):
        months = range(out.R.size)
        ax.plot(months, out.R, marker="o", label="Reserve Balance")
        ax.axhline(0, color="red", linestyle="--", label="Ruin (R=0)")
        ax.set(xlabel="Month (t)", title=name)
    axes[0].set_ylabel("Reserve Balance (RM)")
    axes[0].legend()
    fig.suptitle("Reserve Trajectory", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "reserves.png", dpi=300)
    plt.close(fig)

    # Monthly cost vs income
    fig, axes = plt.subplots(
        1, len(results), sharey=True, figsize=(4 * len(results), 4)
    )
    for ax, (name, out) in zip(axes, results.items()):
        months = range(out.E_total.size)
        ax.plot(months, out.E_total, linestyle="--", label="Unadjusted")
        ax.plot(months, out.E_adj_total, marker="o", label="Adjusted")
        ax.axhline(scenarios[name].B, color="black", linestyle=":", label="Income (B)")
        ax.fill_between(
            months, out.E_adj_total, out.E_total, alpha=0.15, label="Spending cut"
        )
        ax.set(xlabel="Month (t)", title=name)
    axes[0].set_ylabel("Monthly Spending (RM)")
    axes[0].legend()
    fig.suptitle("Monthly cost vs Income", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "cost_vs_income.png", dpi=300)
    plt.close(fig)

    # Monthly cost vs income & adjustment intensity
    fig, axes = plt.subplots(
        2,
        len(results),
        sharex="col",
        sharey="row",
        figsize=(4.5 * len(results), 6.5),
        squeeze=False,
    )
    for col, (name, out) in enumerate(results.items()):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        months = range(out.E_total.size)
        ax_top.plot(months, out.E_total, linestyle="--", label="Unadjusted")
        ax_top.plot(months, out.E_adj_total, marker="o", label="Adjusted")
        ax_top.axhline(
            scenarios[name].B, color="black", linestyle=":", label="Income (B)"
        )
        ax_top.fill_between(
            months, out.E_adj_total, out.E_total, alpha=0.15, label="Spending cut"
        )
        ax_top.set_title(name)

        lam_months = range(1, out.lam.size)
        ax_bot.plot(
            lam_months,
            out.lam[1:] * 100,
            marker="o",
            label=r"Adjustment ($\lambda_t$)",
        )
        ax_bot.axhline(
            100,
            color="red",
            linestyle="--",
            label="Subsistence Floor (Max Cut)",
        )
        ax_bot.set(xlabel="Month (t)", ylim=(-5, 110))

    axes[0, 0].set_ylabel("Monthly Spending (RM)")
    axes[0, 0].legend()
    axes[1, 0].set_ylabel(r"Adjustment Intensity $\lambda_t$ (%)")
    axes[1, 0].legend()
    fig.suptitle("Monthly Cost vs Income & Adjustment Intensity", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "cost_and_adjustment.png", dpi=300)
    plt.close(fig)

    # Category cost drivers
    fig, axes = plt.subplots(
        1, len(results), sharey=True, figsize=(4.5 * len(results), 4)
    )
    for ax, (name, out) in zip(axes, results.items()):
        shares = out.C_T * 100
        bars = ax.barh(categories, shares)
        ax.bar_label(
            bars,
            labels=[f"+RM {d:.2f} ({s:.1f}%)" for d, s in zip(out.delta_E_T, shares)],
            padding=3,
        )
        ax.set(
            xlabel="Share of Expense Growth (%)",
            title=name,
            xlim=(
                min(0, float(np.min(shares)) * 1.2),
                max(0, float(np.max(shares)) * 1.3),
            ),
        )

    fig.suptitle("Category cost drivers", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "cost_drivers.png", dpi=300)
    plt.close(fig)

    # Per-scenario combo plots
    for name, out in results.items():
        sc = scenarios[name]
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        ax_res, ax_cost, ax_lam, ax_drv = axes.flat

        months = range(out.R.size)
        ax_res.plot(months, out.R, marker="o", label="Reserve Balance")
        ax_res.axhline(0, color="red", linestyle="--", label="Ruin (R=0)")
        ax_res.set(
            title="Reserve Trajectory",
            xlabel="Month (t)",
            ylabel="Reserve Balance (RM)",
        )
        ax_res.legend()

        ax_cost.plot(months, out.E_total, linestyle="--", label="Unadjusted")
        ax_cost.plot(months, out.E_adj_total, marker="o", label="Adjusted")
        ax_cost.axhline(sc.B, color="black", linestyle=":", label="Income (B)")
        ax_cost.fill_between(
            months, out.E_adj_total, out.E_total, alpha=0.15, label="Spending cut"
        )
        ax_cost.set(
            title="Monthly Cost vs Income",
            xlabel="Month (t)",
            ylabel="Monthly Spending (RM)",
        )
        ax_cost.legend()

        lam_months = range(1, out.lam.size)
        ax_lam.plot(
            lam_months,
            out.lam[1:] * 100,
            marker="o",
            label=r"Adjustment ($\lambda_t$)",
        )
        ax_lam.axhline(
            100,
            color="red",
            linestyle="--",
            label="Subsistence Floor (Max Cut)",
        )
        ax_lam.set(
            title="Adjustment Intensity",
            xlabel="Month (t)",
            ylabel=r"$\lambda_t$ (%)",
            ylim=(-5, 110),
        )
        ax_lam.legend()

        shares = out.C_T * 100
        bars = ax_drv.barh(categories, shares)
        ax_drv.axvline(0, color="black", linewidth=0.8)
        ax_drv.bar_label(
            bars,
            labels=[
                f"{'+' if d >= 0 else '-'}RM {abs(d):.2f} ({s:.1f}%)"
                for d, s in zip(out.delta_E_T, shares)
            ],
            padding=4,
            fontsize=9,
        )
        min_s = min(0.0, float(np.min(shares)))
        max_s = max(0.0, float(np.max(shares)))
        span = max(max_s - min_s, 1.0)
        left_pad = 0.70 * span if min_s < 0 else 0.0
        ax_drv.set(
            title="Category Cost Drivers",
            xlabel="Share of Expense Growth (%)",
            xlim=(min_s - left_pad, max_s + 0.65 * span),
        )

        fig.suptitle(name, fontsize=14)
        fig.tight_layout()
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        fig.savefig(COMBO_DIR / f"{slug}.png", dpi=300)
        plt.close(fig)

    # Monthly inflation rates for scenarios with shocks
    for name, shock_sc in scenarios.items():
        if not np.any(shock_sc.shocks):
            continue

        months = np.arange(1, shock_sc.T + 1)
        base_rates = (1.0 + shock_sc.delta) ** (1.0 / 12.0) - 1.0
        actual_rates = base_rates + shock_sc.shocks

        fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)
        for i, ax in enumerate(axes):
            ax.axhline(
                base_rates[i] * 100, color="gray", linestyle="--", label="Base model"
            )
            ax.plot(
                months, actual_rates[:, i] * 100, marker="o", label="With shocks"
            )
            ax.set_title(categories[i])
            ax.set_ylabel("Monthly rate (%)")
            ax.legend()

        axes[-1].set_xlabel("Month (t)")
        axes[-1].set_xticks(months)

        fig.suptitle(f"Monthly Inflation Rates: {name}")
        fig.tight_layout()
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        fig.savefig(OUTPUTS_DIR / f"monthly_inflation_shocks_{slug}.png", dpi=300)
        plt.close(fig)

    # Metrics
    for name, sc in scenarios.items():
        out = results[name]
        a_star, _ = find_min_support(sc)
        print(
            f"{name:35s} | "
            f"E_T=RM {out.E_total[-1]:7.2f} | "
            f"E_adj_T=RM {out.E_adj_total[-1]:7.2f} | "
            f"R_T=RM {out.R[-1]:6.2f} | "
            f"R_min=RM {out.R[1:].min():6.2f} | "
            f"lam_max={out.lam[1:].max() * 100:5.1f}% | "
            f"tau={out.tau!s:4s} | "
            f"A*=RM {a_star:5.2f}/mo"
        )

    for name, out in results.items():
        print(f"\n{name}:")
        for cat, d, g, c in zip(categories, out.delta_E_T, out.g_T, out.C_T):
            print(
                f"  {cat:10s} | +RM {d:6.2f} | +{g * 100:5.2f}% | share={c * 100:5.1f}%"
            )


if __name__ == "__main__":
    main()

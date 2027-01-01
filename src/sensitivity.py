import csv
import re
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from main import load_scenarios
from model import find_min_support, simulate

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


SCENARIOS_PATH = ROOT_DIR / "scenarios.toml"
OUTPUTS_DIR = ROOT_DIR / "plots" / "sensitivity"


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def evaluate_params(params) -> dict[str, float | int | None]:
    out = simulate(params)
    a_star, _ = find_min_support(params)
    return {
        "tau": out.tau,
        "R_min": float(out.R[1:].min()),
        "R_T": float(out.R[-1]),
        "A_star": float(a_star),
    }


def run_sweep(base_sc, param_name: str, cases: list[tuple[str, object]]) -> list[dict]:
    rows = []
    for case_label, updated_sc in cases:
        metrics = evaluate_params(updated_sc)
        rows.append(
            {
                "scenario": case_label,
                "parameter": param_name,
                "tau": metrics["tau"],
                "R_min": metrics["R_min"],
                "R_T": metrics["R_T"],
                "A_star": metrics["A_star"],
            }
        )
    return rows


def scaled_alpha_flexible(sc, factor: float) -> np.ndarray:
    alpha = sc.alpha.copy()
    alpha[:2] = np.clip(alpha[:2] * factor, 1e-3, 1.0)
    alpha[2:] = 1.0
    return alpha


def plot_spider(
    sc, name: str, base_metrics: dict, pct_range: float = 0.25, n_points: int = 11
) -> Path:
    factors = np.linspace(1.0 - pct_range, 1.0 + pct_range, n_points)
    pct_x = (factors - 1.0) * 100.0

    specs = [
        ("Allowance (B)", lambda s, f: replace(s, B=s.B * f)),
        ("Inflation (delta)", lambda s, f: replace(s, delta=s.delta * f)),
        (
            "Floor alpha (0..1)",
            lambda s, f: replace(s, alpha=scaled_alpha_flexible(s, f)),
        ),
        ("Reserve R0", lambda s, f: replace(s, R0=max(1e-3, s.R0 * f))),
    ]
    if np.any(sc.shocks):
        specs.append(("Shock scale", lambda s, f: replace(s, shocks=s.shocks * f)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for label, fn in specs:
        a_stars = [evaluate_params(fn(sc, f))["A_star"] for f in factors]
        r_mins = [evaluate_params(fn(sc, f))["R_min"] for f in factors]
        ax1.plot(pct_x, a_stars, marker="o", markersize=3, label=label)
        ax2.plot(pct_x, r_mins, marker="o", markersize=3, label=label)

    ax1.axhline(base_metrics["A_star"], color="black", linestyle=":", linewidth=0.8)
    ax1.axvline(0, color="gray", linestyle=":", linewidth=0.8)
    ax1.set(
        title="Required Top-Up (A*)",
        xlabel="Parameter Change (%)",
        ylabel="A* (RM / month)",
    )
    ax1.grid(alpha=0.25)

    ax2.axvline(0, color="gray", linestyle=":", linewidth=0.8)
    ax2.axhline(0, color="red", linestyle="--", linewidth=0.9, label="Ruin (R=0)")
    ax2.set(
        title="Trough Reserve (R_min)",
        xlabel="Parameter Change (%)",
        ylabel="R_min (RM)",
    )
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    fig.suptitle(f"Spider Plot (±{pct_range:.0%}): {name}", fontsize=13)
    fig.tight_layout()
    out_path = OUTPUTS_DIR / f"spider_{_slugify(name)}.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_heatmap(sc, name: str, grid_n: int = 21) -> Path:
    b_vals = np.linspace(sc.B * 0.75, sc.B * 1.25, grid_n)
    alpha_factors = np.linspace(0.75, 1.25, grid_n)

    r_min_grid = np.zeros((grid_n, grid_n))
    for i, af in enumerate(alpha_factors):
        a_arr = scaled_alpha_flexible(sc, af)
        for j, b in enumerate(b_vals):
            p = replace(sc, B=float(b), alpha=a_arr)
            r_min_grid[i, j] = evaluate_params(p)["R_min"]

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    im = ax.imshow(
        r_min_grid,
        origin="lower",
        aspect="auto",
        extent=[
            b_vals[0],
            b_vals[-1],
            alpha_factors[0] * 100,
            alpha_factors[-1] * 100,
        ],
        cmap="RdYlGn",
    )
    if r_min_grid.min() < 0 < r_min_grid.max():
        ax.contour(
            b_vals,
            alpha_factors * 100,
            r_min_grid,
            levels=[0.0],
            colors="black",
            linewidths=1.8,
            linestyles="--",
        )

    ax.scatter([sc.B], [100.0], color="black", marker="x", s=70, label="Baseline")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Trough Reserve R_min (RM)")

    ax.set(
        title=f"Ruin Boundary Heatmap (B vs Floor alpha): {name}",
        xlabel="Monthly Allowance B (RM)",
        ylabel="Flexible Floor Scale alpha (%)",
    )
    ax.legend(loc="upper right")
    fig.tight_layout()
    out_path = OUTPUTS_DIR / f"heatmap_{_slugify(name)}.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main(target_scenario: str | None = None, pct_delta: float = 0.25) -> None:
    scenarios = load_scenarios(SCENARIOS_PATH)
    if not scenarios:
        raise ValueError(f"No scenarios found in {SCENARIOS_PATH}")

    names = [target_scenario] if target_scenario is not None else list(scenarios.keys())
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    for name in names:
        if name not in scenarios:
            raise KeyError(f"Scenario '{name}' not found in {SCENARIOS_PATH}")
        sc = scenarios[name]
        base = evaluate_params(sc)
        slug = _slugify(name)

        rows: list[dict] = []
        rows.extend(
            run_sweep(
                sc,
                "B",
                [
                    (f"{m:.0%}", replace(sc, B=sc.B * m))
                    for m in (0.8, 0.9, 1.0, 1.1, 1.2)
                ],
            )
        )
        rows.extend(
            run_sweep(
                sc,
                "R0",
                [
                    (f"RM {r0:.0f}", replace(sc, R0=r0))
                    for r0 in (10.0, 50.0, 100.0, 200.0)
                ],
            )
        )
        rows.extend(
            run_sweep(
                sc,
                "delta",
                [
                    (f"{m:.0%}", replace(sc, delta=sc.delta * m))
                    for m in (0.75, 1.0, 1.25)
                ],
            )
        )
        rows.extend(
            run_sweep(
                sc,
                "alpha_flex",
                [
                    (f"{m:.0%}", replace(sc, alpha=scaled_alpha_flexible(sc, m)))
                    for m in (0.85, 1.0, 1.15)
                ],
            )
        )
        if np.any(sc.shocks):
            rows.extend(
                run_sweep(
                    sc,
                    "shocks",
                    [
                        (f"{m:.1f}x", replace(sc, shocks=sc.shocks * m))
                        for m in (0.0, 0.5, 1.0, 1.5, 2.0)
                    ],
                )
            )

        csv_path = OUTPUTS_DIR / f"sensitivity_{slug}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["scenario", "parameter", "tau", "R_min", "R_T", "A_star"]
            )
            writer.writeheader()
            for r in rows:
                out_row = dict(r)
                out_row["scenario"] = f"{name}:{r['scenario']}"
                writer.writerow(out_row)

        print(
            f"\nBase [{name}] -> tau={base['tau']}, R_min=RM {base['R_min']:.2f}, "
            f"R_T=RM {base['R_T']:.2f}, A*=RM {base['A_star']:.2f}/mo"
        )
        for r in rows:
            print(
                f"{r['parameter']:11s} | {r['scenario']:10s} | tau={r['tau']!s:4s} | "
                f"R_min=RM {r['R_min']:7.2f} | R_T=RM {r['R_T']:7.2f} | A*=RM {r['A_star']:6.2f}"
            )

        low_f = 1.0 - pct_delta
        high_f = 1.0 + pct_delta
        specs = [
            ("Allowance (B)", lambda s, f: replace(s, B=s.B * f)),
            ("Inflation (delta)", lambda s, f: replace(s, delta=s.delta * f)),
            (
                "Floor alpha (0..1)",
                lambda s, f: replace(s, alpha=scaled_alpha_flexible(s, f)),
            ),
            ("Reserve R0", lambda s, f: replace(s, R0=max(1e-3, s.R0 * f))),
        ]
        if np.any(sc.shocks):
            specs.append(("Shock scale", lambda s, f: replace(s, shocks=s.shocks * f)))

        labels, d_low, d_high = [], [], []
        for label, fn in specs:
            a_low = evaluate_params(fn(sc, low_f))["A_star"] - base["A_star"]
            a_high = evaluate_params(fn(sc, high_f))["A_star"] - base["A_star"]
            labels.append(label)
            d_low.append(a_low)
            d_high.append(a_high)

        order = np.argsort([max(abs(a), abs(b)) for a, b in zip(d_low, d_high)])
        labels = [labels[i] for i in order]
        d_low = [d_low[i] for i in order]
        d_high = [d_high[i] for i in order]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        y = np.arange(len(labels))
        ax.barh(y, d_low, label=f"{low_f:.0%}")
        ax.barh(y, d_high, label=f"{high_f:.0%}")
        ax.axvline(0.0, color="black", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel(r"$\Delta A^*$ (RM / month)")
        ax.set_title(f"OAT Sensitivity (±{pct_delta:.0%}): {name}")
        ax.legend()
        fig.tight_layout()
        tornado_path = OUTPUTS_DIR / f"tornado_{slug}.png"
        fig.savefig(tornado_path, dpi=300)
        plt.close(fig)

        spider_path = plot_spider(sc, name, base, pct_range=pct_delta)
        heatmap_path = plot_heatmap(sc, name)

        print(f"Saved CSV:     {csv_path}")
        print(f"Saved tornado: {tornado_path}")
        print(f"Saved spider:  {spider_path}")
        print(f"Saved heatmap: {heatmap_path}")


if __name__ == "__main__":
    main()

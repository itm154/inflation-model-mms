import csv
import sys
from dataclasses import replace
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib.pyplot as plt
import numpy as np

from main import load_scenarios
from model import find_min_support, simulate

SCENARIOS_PATH = ROOT_DIR / "scenarios.toml"
OUTPUTS_DIR = ROOT_DIR / "plots" / "sensitivity"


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


def main(target_scenario: str | None = None, pct_delta: float = 0.25) -> None:
    scenarios = load_scenarios(SCENARIOS_PATH)
    if not scenarios:
        raise ValueError(f"No scenarios found in {SCENARIOS_PATH}")

    name = target_scenario or list(scenarios.keys())[-1]
    sc = scenarios[name]
    base = evaluate_params(sc)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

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
            [(f"RM {r0:.0f}", replace(sc, R0=r0)) for r0 in (10.0, 50.0, 100.0, 200.0)],
        )
    )
    rows.extend(
        run_sweep(
            sc,
            "delta",
            [(f"{m:.0%}", replace(sc, delta=sc.delta * m)) for m in (0.75, 1.0, 1.25)],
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
                [(f"{m:.1f}x", replace(sc, shocks=sc.shocks * m)) for m in (0.0, 0.5, 1.0, 1.5, 2.0)],
            )
        )

    csv_path = OUTPUTS_DIR / f"sensitivity_{name}.csv"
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
        f"Base [{name}] -> tau={base['tau']}, R_min=RM {base['R_min']:.2f}, "
        f"R_T=RM {base['R_T']:.2f}, A*=RM {base['A_star']:.2f}/mo"
    )
    for r in rows:
        print(
            f"{r['parameter']:11s} | {r['scenario']:10s} | tau={str(r['tau']):4s} | "
            f"R_min=RM {r['R_min']:7.2f} | R_T=RM {r['R_T']:7.2f} | A*=RM {r['A_star']:6.2f}"
        )

    # Tornado chart on delta A* for +/- pct_delta
    low_f = 1.0 - pct_delta
    high_f = 1.0 + pct_delta
    specs = [
        ("Allowance (B)", lambda s, f: replace(s, B=s.B * f)),
        ("Inflation (delta)", lambda s, f: replace(s, delta=s.delta * f)),
        ("Floor alpha (0..1)", lambda s, f: replace(s, alpha=scaled_alpha_flexible(s, f))),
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
    plot_path = OUTPUTS_DIR / f"tornado_{name}.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)

    print(f"Saved CSV:  {csv_path}")
    print(f"Saved plot: {plot_path}")


if __name__ == "__main__":
    main()
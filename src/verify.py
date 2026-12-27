from dataclasses import replace
from pathlib import Path

import numpy as np

from main import load_scenarios
from model import simulate

SCENARIOS_PATH = Path("scenarios.toml")


def check(label: str, passed: bool, detail: str):
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {label}: {detail}")
    assert passed, f"{label} failed ({detail})"


def test_conservation(scenarios, results):
    for name, sc in scenarios.items():
        out = results[name]

        # 1. R_t - R_0 = sum(S_adj)
        lhs = out.R[1:] - sc.R0
        rhs = np.cumsum(out.S_adj[1:])
        max_diff = np.max(np.abs(lhs - rhs))
        check(
            f"[{name}] Conservation #1 (R_t - R_0 = sum(S_adj))",
            bool(np.allclose(lhs, rhs)),
            f"max |diff| = {max_diff:.3e}",
        )

        # 2. sum(C_T) = 1
        if out.E_total[-1] > out.E_total[0]:
            c_sum = float(out.C_T.sum())
            check(
                f"[{name}] Conservation #2 (sum(C_T) = 1)",
                bool(np.isclose(c_sum, 1.0)),
                f"sum(C_T) = {c_sum:.6f} (diff = {abs(c_sum - 1.0):.3e})",
            )
        else:
            print(
                f"[SKIP] [{name}] Conservation #2 (sum(C_T) = 1): "
                f"E_total[-1] ({out.E_total[-1]:.2f}) <= E_total[0] ({out.E_total[0]:.2f})"
            )


def test_degenerate(scenarios):
    for name, sc in scenarios.items():
        zeros = np.zeros(5)
        no_shocks = np.zeros((sc.T, 5))

        # 1. Zero inflation + zero shocks + balanced budget -> flat E and R
        p = replace(sc, B=float(sc.E0.sum()), delta=zeros, shocks=no_shocks)
        out = simulate(p)
        check(
            f"[{name}] Degenerate #1 (flat E)",
            bool(np.allclose(out.E, p.E0)),
            f"max |E - E0| = {np.max(np.abs(out.E - p.E0)):.3e}",
        )
        check(
            f"[{name}] Degenerate #1 (flat R)",
            bool(np.allclose(out.R, p.R0)),
            f"max |R - R0| = {np.max(np.abs(out.R - p.R0)):.3e}",
        )
        check(
            f"[{name}] Degenerate #1 (NaN C_T)",
            bool(np.all(np.isnan(out.C_T))),
            f"C_T = {out.C_T}",
        )

        # 2. All rigid (alpha=1) -> no adjustment possible (lam=0, E_adj=E)
        p = replace(sc, alpha=np.ones(5))
        out = simulate(p)
        check(
            f"[{name}] Degenerate #2 (lam = 0)",
            bool(np.allclose(out.lam, 0.0)),
            f"max |lam| = {np.max(np.abs(out.lam)):.3e}",
        )
        check(
            f"[{name}] Degenerate #2 (E_adj = E)",
            bool(np.allclose(out.E_adj, out.E)),
            f"max |E_adj - E| = {np.max(np.abs(out.E_adj - out.E)):.3e}",
        )


def verify():
    scenarios = load_scenarios(SCENARIOS_PATH)
    results = {name: simulate(sc) for name, sc in scenarios.items()}

    test_conservation(scenarios, results)
    test_degenerate(scenarios)


if __name__ == "__main__":
    verify()

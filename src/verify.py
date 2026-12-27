from dataclasses import replace
from pathlib import Path

import numpy as np

from main import load_scenarios
from model import simulate

SCENARIOS_PATH = Path("scenarios.toml")


def test_conservation(scenarios, results):
    for name, sc in scenarios.items():
        out = results[name]

        # Conservation checks
        # 1. R_t - R_0 = sum(S_adj)
        assert np.allclose(out.R[1:] - sc.R0, np.cumsum(out.S_adj[1:])), (
            f"[{name}] Conservation check #1 (R_t - R_0 = sum(S_adj)) failed"
        )

        # 2. sum(C_T) = 1
        if out.E_total[-1] > out.E_total[0]:
            assert np.isclose(out.C_T.sum(), 1.0), (
                f"[{name}] Conservation #2 (sum(C_T)=1) failed"
            )


def test_degenerate(scenarios):
    for name, sc in scenarios.items():
        zeros = np.zeros(5)
        no_shocks = np.zeros((sc.T, 5))

        # 1. Zero inflation + zero shocks + balanced budget -> flat E and R
        p = replace(sc, B=float(sc.E0.sum()), delta=zeros, shocks=no_shocks)
        out = simulate(p)
        assert np.allclose(out.E, p.E0), f"[{name}] Degenerate #1 (flat E) failed"
        assert np.allclose(out.R, p.R0), f"[{name}] Degenerate #1 (flat R) failed"
        assert np.all(np.isnan(out.C_T)), f"[{name}] Degenerate #1 (NaN C_T) failed"

        # 2. All rigid (alpha=1) -> no adjustment possible (lam=0, E_adj=E)
        p = replace(sc, alpha=np.ones(5))
        out = simulate(p)
        assert np.allclose(out.lam, 0.0), f"[{name}] Degenerate #2 (lam=0) failed"
        assert np.allclose(out.E_adj, out.E), f"[{name}] Degenerate #2 (E_adj=E) failed"


def verify():
    scenarios = load_scenarios(SCENARIOS_PATH)
    results = {name: simulate(sc) for name, sc in scenarios.items()}

    test_conservation(scenarios, results)
    test_degenerate(scenarios)


if __name__ == "__main__":
    verify()

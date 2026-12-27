import numpy as np

from inflation_model_mms.model_classes import ModelParams, SimulationResult

# Math follows what's in the document.
# For any variables that has _i they are represented as arrays which index
# follows what's in the document:
# 1. Food and beverages: Adjustable
# 2. Groceries and Personal Necessities: Adjustable
# 3. Accomodation amd Utilities: Rigid
# 4. Transportation: Rigid
# 5. Communication: Rigid


def simulate(params: ModelParams, top_up: float = 0.0) -> SimulationResult:
    assert params.shocks is not None
    T = params.T
    r_base = (1.0 + params.delta) ** (1.0 / 12.0) - 1.0
    income = params.B + top_up

    E = np.zeros((T + 1, 5))
    E_adj = np.zeros((T + 1, 5))
    S = np.zeros(T + 1)
    S_adj = np.zeros(T + 1)
    R = np.zeros(T + 1)
    lam = np.zeros(T + 1)

    E[0] = E_adj[0] = params.E0
    R[0] = params.R0

    for t in range(1, T + 1):
        r_t = r_base + params.shocks[t - 1]
        E[t] = E[t - 1] * (1.0 + r_t)
        S[t] = income - E[t].sum()

        D_t = max(0.0, -S[t])
        M_t = np.sum((1.0 - params.alpha) * E[t])
        lam[t] = min(1.0, D_t / M_t) if M_t > 0.0 else 0.0

        E_adj[t] = E[t] - lam[t] * (1.0 - params.alpha) * E[t]
        S_adj[t] = income - E_adj[t].sum()
        R[t] = R[t - 1] + S_adj[t]

    E_total = E.sum(axis=1)
    E_adj_total = E_adj.sum(axis=1)
    ruin_idx = np.where(R[1:] <= 0.0)[0]
    tau = int(ruin_idx[0] + 1) if ruin_idx.size > 0 else None

    delta_E_T = E[T] - E[0]
    g_T = np.where(E[0] > 0.0, delta_E_T / E[0], np.nan)
    total_growth = E_total[T] - E_total[0]
    C_T = delta_E_T / total_growth if total_growth > 0.0 else np.full(5, np.nan)

    return SimulationResult(
        E, E_adj, E_total, E_adj_total, S, S_adj, R, lam, tau, delta_E_T, g_T, C_T
    )


def find_min_support(
    params: ModelParams, tol: float = 1e-4, max_iter: int = 100
) -> tuple[float, list[float]]:
    def r_min(a: float) -> float:
        return float(simulate(params, top_up=a).R[1:].min())

    if r_min(0.0) > 0.0:
        return 0.0, []

    # Binary search
    # Never thought we'd use this for real
    lo = 0.0
    base = simulate(params, top_up=0.0)
    hi = max(1.0, float(np.max(base.E_total[1:] - params.B)))
    while r_min(hi) <= 0.0:
        hi *= 2.0

    widths: list[float] = []
    for _ in range(max_iter):
        widths.append(hi - lo)
        if hi - lo <= tol:
            break
        mid = 0.5 * (lo + hi)
        if r_min(mid) > 0.0:
            hi = mid
        else:
            lo = mid

    return hi, widths

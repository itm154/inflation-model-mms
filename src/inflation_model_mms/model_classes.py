from dataclasses import dataclass

import numpy as np


@dataclass
class ModelParams:
    """
    Attributes:
        B: Fixed monthly resource in RM/month.
        R0: Initial reserve in RM (must be greater than 0).
        E0: Initial expenses array ``E_{i,0}`` with shape ``(5,)``.
        delta: Effective annual inflation rate array ``delta_i`` with shape ``(5,)``.
        alpha: Subsistence fraction array ``alpha_i`` with shape ``(5,)``.
        T: Simulation duration in months.
        shocks: Monthly shocks array ``Delta r_{i,t}`` with shape ``(T, 5)``.
            Defaults to zeros when ``None``.
    """

    B: float
    R0: float
    E0: np.ndarray
    delta: np.ndarray
    alpha: np.ndarray
    T: int = 12
    shocks: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.E0 = np.asarray(self.E0, dtype=float)
        self.delta = np.asarray(self.delta, dtype=float)
        self.alpha = np.asarray(self.alpha, dtype=float)
        self.shocks = (
            np.zeros((self.T, 5), dtype=float)
            if self.shocks is None
            else np.asarray(self.shocks, dtype=float)
        )
        assert self.T >= 1 and self.R0 > 0 and self.B >= 0
        assert self.E0.shape == self.delta.shape == self.alpha.shape == (5,)
        assert self.shocks.shape == (self.T, 5)
        assert np.all(self.E0 >= 0) and np.all(self.delta > -1.0)
        assert np.all((self.alpha > 0.0) & (self.alpha <= 1.0))
        assert np.allclose(self.alpha[2:], 1.0), (
            "Categories 3-5 must be rigid (alpha=1)."
        )
        r_base = (1.0 + self.delta) ** (1.0 / 12.0) - 1.0
        assert np.all(r_base + self.shocks > -1.0), (
            "Realized monthly rate must exceed -1."
        )


@dataclass
class SimulationResult:
    """
    Attributes:
        E: Unadjusted category spending array with shape ``(T + 1, 5)``.
        E_adj: Adjusted category spending array with shape ``(T + 1, 5)``.
        E_total: Total unadjusted spending array with shape ``(T + 1,)``.
        E_adj_total: Total adjusted spending array with shape ``(T + 1,)``.
        S: Pre-adjustment surplus or shortfall array with shape ``(T + 1,)``;
            index ``0`` is unused.
        S_adj: Post-adjustment surplus or shortfall array with shape ``(T + 1,)``;
            index ``0`` is unused.
        R: Reserve trajectory array with shape ``(T + 1,)``.
        lam: Scaling factor ``lambda_t`` array with shape ``(T + 1,)``;
            index ``0`` is unused.
        tau: Time to ruin in ``1..T``, or ``None`` if ruin does not occur.
        delta_E_T: Absolute expense growth by month ``T`` with shape ``(5,)``.
        g_T: Relative expense growth by month ``T`` with shape ``(5,)``.
        C_T: Growth contribution share by month ``T`` with shape ``(5,)``.
    """

    E: np.ndarray
    E_adj: np.ndarray
    E_total: np.ndarray
    E_adj_total: np.ndarray
    S: np.ndarray
    S_adj: np.ndarray
    R: np.ndarray
    lam: np.ndarray
    tau: int | None
    delta_E_T: np.ndarray
    g_T: np.ndarray
    C_T: np.ndarray

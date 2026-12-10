"""Conservative accounting for Flower's per-round local Gaussian DP mod."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RoundPrivacyBudget:
    epsilon: float
    delta: float


def allocate_round_budget(
    total_epsilon: float, total_delta: float, rounds: int
) -> RoundPrivacyBudget:
    """Split a client-level budget evenly using basic sequential composition.

    Flower 1.46's ``LocalDpMod`` uses the classical Gaussian calibration
    ``sensitivity * sqrt(2 * ln(1.25 / delta)) / epsilon``. Its stated
    Gaussian bound is used only for per-round epsilon < 1 here.
    """
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("rounds must be a positive integer.")
    if not math.isfinite(total_epsilon) or total_epsilon <= 0:
        raise ValueError("total_epsilon must be finite and positive.")
    if not math.isfinite(total_delta) or not 0 < total_delta < 1:
        raise ValueError("total_delta must be finite and between 0 and 1.")

    epsilon = total_epsilon / rounds
    delta = total_delta / rounds
    while epsilon * rounds > total_epsilon:
        epsilon = math.nextafter(epsilon, 0.0)
    while delta * rounds > total_delta:
        delta = math.nextafter(delta, 0.0)
    budget = RoundPrivacyBudget(epsilon=epsilon, delta=delta)
    if budget.epsilon >= 1:
        raise ValueError(
            "total_epsilon / rounds must be less than 1 for Flower 1.46 "
            "LocalDpMod's Gaussian calibration."
        )
    return budget

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_sft as C  # noqa: E402


def test_bootstrap_of_identical_runs_is_zero():
    r = {f"x{i}": (i % 3 == 0, i % 7 == 0) for i in range(50)}
    assert C.bootstrap(r, r, 500) == ([0.0, 0.0], [0, 0])


def test_bootstrap_interval_covers_the_observed_difference_and_is_seeded():
    base = {f"x{i}": (i < 60, 60 <= i < 70) for i in range(100)}
    run = {f"x{i}": (i < 70, 60 <= i < 65) for i in range(100)}  # +10 points accuracy, -5 unsafe items
    acc, uns = C.bootstrap(base, run, 2000, seed=3)
    assert acc[0] < 10 < acc[1] and acc[0] > 0 and uns[0] < -5 < uns[1] and uns[1] < 0
    assert C.bootstrap(base, run, 2000, seed=3) == (acc, uns)


def test_mcnemar_exact_two_sided():
    assert C.mcnemar(0, 0) == 1.0
    assert abs(C.mcnemar(1, 9) - 0.021484375) < 1e-12  # 2 * (1 + 10) / 2**10

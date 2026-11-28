"""
core/__init__.py
Đăng ký toàn bộ 25 hàm giải cho 5 nhóm bài toán (A–E).
"""

from typing import Callable, Dict, Any

from .diff_fields import solve_prob_01, solve_prob_17, solve_prob_18
from .optimization import solve_prob_06, solve_prob_11, solve_prob_20
from .taylor_jacobian import solve_prob_03, solve_prob_15
from .multiple_integrals import (
    solve_prob_07,
    solve_prob_08,
    solve_prob_09,
    solve_prob_12,
    solve_prob_13,
    solve_prob_16,
)
from .line_green import solve_prob_02, solve_prob_10, solve_prob_14
from .surface_gauss import solve_prob_05, solve_prob_19
from .fourier_series import solve_prob_04
from .fem_solvers import (
    solve_prob_21,
    solve_prob_22,
    solve_prob_23,
    solve_prob_24,
    solve_prob_25,
)


SOLVER_REGISTRY: Dict[int, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    1: solve_prob_01,
    2: solve_prob_02,
    3: solve_prob_03,
    4: solve_prob_04,
    5: solve_prob_05,
    6: solve_prob_06,
    7: solve_prob_07,
    8: solve_prob_08,
    9: solve_prob_09,
    10: solve_prob_10,
    11: solve_prob_11,
    12: solve_prob_12,
    13: solve_prob_13,
    14: solve_prob_14,
    15: solve_prob_15,
    16: solve_prob_16,
    17: solve_prob_17,
    18: solve_prob_18,
    19: solve_prob_19,
    20: solve_prob_20,
    21: solve_prob_21,
    22: solve_prob_22,
    23: solve_prob_23,
    24: solve_prob_24,
    25: solve_prob_25,
}

__all__ = ["SOLVER_REGISTRY"]
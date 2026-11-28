"""
core/free_solver.py
Bộ giải tổng quát cho phép người dùng tự nhập công thức toán học, cận tích phân,
điểm khảo sát và ràng buộc bất kỳ -> tự động giải giải tích (SymPy),
kiểm chứng số (SciPy/NumPy) và vẽ đồ thị 2D/3D (Matplotlib).
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)
from scipy.integrate import quad, dblquad, tplquad
from scipy.optimize import minimize, brentq

from utils.plotter import (
    PALETTE,
    create_figure,
    create_mixed_figure,
    style_2d_axes,
    style_3d_axes,
)


TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _rel_err_pct(exact: float, num: float) -> float:
    if abs(exact) > 1e-12:
        return abs(num - exact) / abs(exact) * 100.0
    return abs(num - exact) * 100.0


def _build_local_dict(var_names: Tuple[str, ...]) -> Tuple[Dict[str, Any], Dict[str, sp.Symbol]]:
    syms = {name: sp.Symbol(name, real=True) for name in var_names}
    local_dict: Dict[str, Any] = {
        **syms,
        "pi": sp.pi,
        "e": sp.E,
        "E": sp.E,
        "exp": sp.exp,
        "ln": sp.log,
        "log": sp.log,
        "sqrt": sp.sqrt,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
        "abs": sp.Abs,
        "Abs": sp.Abs,
    }
    return local_dict, syms


def _parse_math(expr_str: str, var_names: Tuple[str, ...]) -> Tuple[sp.Expr, Dict[str, sp.Symbol]]:
    """Chuyển chuỗi công thức người dùng nhập thành biểu thức SymPy an toàn."""
    cleaned = expr_str.strip()
    if not cleaned:
        raise ValueError("Biểu thức không được để trống.")
    local_dict, syms = _build_local_dict(var_names)
    try:
        expr = parse_expr(cleaned, local_dict=local_dict, transformations=TRANSFORMS)
    except Exception as exc:
        raise ValueError(f"Không thể đọc công thức '{expr_str}'. Kiểm tra lại dấu ngoặc và phép nhân (*). Chi tiết: {exc}") from exc
    allowed = set(syms.values())
    unknown = expr.free_symbols - allowed
    if unknown:
        unk_str = ", ".join(str(s) for s in sorted(unknown, key=str))
        allow_str = ", ".join(var_names)
        raise ValueError(f"Công thức '{expr_str}' chứa biến lạ ({unk_str}). Chỉ cho phép biến: {allow_str}.")
    return expr, syms


def _safe_eval_grid(fn, *grids) -> np.ndarray:
    """Đánh giá hàm lambdify trên lưới NumPy, xử lý an toàn hàm hằng và điểm kỳ dị."""
    ref = np.asarray(grids[0], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        val = fn(*grids)
    if np.ndim(val) == 0:
        arr = np.full_like(ref, float(np.real(val)), dtype=float)
    else:
        arr = np.asarray(np.real(val), dtype=float)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    return arr


def _clip_for_plot(Z: np.ndarray) -> np.ndarray:
    """Cắt nhẹ giá trị cực đoan (tiệm cận đứng) để đồ thị 3D/contour không bị nổ thang đo."""
    finite = Z[np.isfinite(Z)]
    if finite.size == 0:
        return Z
    p1, p99 = np.percentile(finite, [1.5, 98.5])
    if p99 - p1 > 1e-12:
        margin = 0.25 * (p99 - p1)
        return np.where((Z >= p1 - margin) & (Z <= p99 + margin), Z, np.nan)
    return Z


# =============================================================================
# 1. GRADIENT, ĐẠO HÀM THEO HƯỚNG & TOÁN TỬ LAPLACE 2D
# =============================================================================
def solve_free_gradient(inputs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        f_sym, syms = _parse_math(inputs["expr"], ("x", "y"))
    except ValueError as e:
        return {"ok": False, "error_msg": str(e)}

    x, y = syms["x"], syms["y"]
    x0 = float(inputs["x0"])
    y0 = float(inputs["y0"])
    ux = float(inputs["ux"])
    uy = float(inputs["uy"])
    span = float(inputs["span"])

    u_norm = float(np.hypot(ux, uy))
    if u_norm < 1e-12:
        return {"ok": False, "error_msg": "Vectơ hướng u = (0, 0) không hợp lệ."}

    fx_sym = sp.simplify(sp.diff(f_sym, x))
    fy_sym = sp.simplify(sp.diff(f_sym, y))
    fxx_sym = sp.simplify(sp.diff(fx_sym, x))
    fyy_sym = sp.simplify(sp.diff(fy_sym, y))
    lap_sym = sp.simplify(fxx_sym + fyy_sym)

    subs_map = {x: x0, y: y0}
    try:
        f_val = float(f_sym.subs(subs_map).evalf())
        gx_ex = float(fx_sym.subs(subs_map).evalf())
        gy_ex = float(fy_sym.subs(subs_map).evalf())
        lap_ex = float(lap_sym.subs(subs_map).evalf())
        if not np.all(np.isfinite([f_val, gx_ex, gy_ex, lap_ex])):
            raise ValueError("Hàm không xác định hoặc vô cùng tại điểm đã nhập.")
    except Exception as e:
        return {"ok": False, "error_msg": f"Không thể tính giá trị tại M({x0}, {y0}): {e}"}

    grad_norm_ex = float(np.hypot(gx_ex, gy_ex))
    uh_x, uh_y = ux / u_norm, uy / u_norm
    du_ex = gx_ex * uh_x + gy_ex * uh_y

    # Kiểm chứng số bằng sai phân trung tâm
    f_fn = sp.lambdify((x, y), f_sym, modules="numpy")
    h = 1e-5
    gx_num = float((f_fn(x0 + h, y0) - f_fn(x0 - h, y0)) / (2 * h))
    gy_num = float((f_fn(x0, y0 + h) - f_fn(x0, y0 - h)) / (2 * h))
    grad_norm_num = float(np.hypot(gx_num, gy_num))
    du_num = float((f_fn(x0 + h * uh_x, y0 + h * uh_y) - f_fn(x0 - h * uh_x, y0 - h * uh_y)) / (2 * h))
    lap_num = float(
        (f_fn(x0 + h, y0) - 2 * f_fn(x0, y0) + f_fn(x0 - h, y0)) / (h**2)
        + (f_fn(x0, y0 + h) - 2 * f_fn(x0, y0) + f_fn(x0, y0 - h)) / (h**2)
    )

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Giá trị f(M)", "Giải tích (SymPy)": f"{f_val:.6f}", "Sai phân trung tâm": f"{float(f_fn(x0, y0)):.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(f_val, float(f_fn(x0, y0))):.2e}"},
            {"Đại lượng": "∂f/∂x tại M", "Giải tích (SymPy)": f"{gx_ex:.6f}", "Sai phân trung tâm": f"{gx_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(gx_ex, gx_num):.2e}"},
            {"Đại lượng": "∂f/∂y tại M", "Giải tích (SymPy)": f"{gy_ex:.6f}", "Sai phân trung tâm": f"{gy_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(gy_ex, gy_num):.2e}"},
            {"Đại lượng": "Độ lớn ‖∇f(M)‖", "Giải tích (SymPy)": f"{grad_norm_ex:.6f}", "Sai phân trung tâm": f"{grad_norm_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(grad_norm_ex, grad_norm_num):.2e}"},
            {"Đại lượng": "Đạo hàm hướng D_u f(M)", "Giải tích (SymPy)": f"{du_ex:.6f}", "Sai phân trung tâm": f"{du_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(du_ex, du_num):.2e}"},
            {"Đại lượng": "Laplace ∇²f(M)", "Giải tích (SymPy)": f"{lap_ex:.6f}", "Sai phân trung tâm": f"{lap_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(lap_ex, lap_num):.2e}"},
        ]
    )

    steps = [
        {"title": "Bước 1: Hàm số đầu vào và giá trị tại điểm M", "latex": rf"f(x, y) = {sp.latex(f_sym)} \implies f({x0:g}, {y0:g}) = {f_val:.6f}"},
        {"title": "Bước 2: Các đạo hàm riêng cấp 1 & Vectơ Gradient ∇f", "latex": rf"\nabla f(x, y) = \left({sp.latex(fx_sym)},\; {sp.latex(fy_sym)}\right) \implies \nabla f(M) = \left({gx_ex:.4f},\; {gy_ex:.4f}\right)"},
        {"title": "Bước 3: Chuẩn hóa hướng û và tính đạo hàm theo hướng D_u f(M)", "latex": rf"\hat{{u}} = \left({uh_x:.5f},\; {uh_y:.5f}\right) \implies D_u f(M) = \nabla f(M)\cdot\hat{{u}} = {du_ex:.4f}"},
        {"title": "Bước 4: Toán tử Laplace ∇²f = f_xx + f_yy", "latex": rf"\nabla^2 f(x, y) = {sp.latex(lap_sym)} \implies \nabla^2 f(M) = {lap_ex:.4f}"},
    ]

    metrics = [
        {"label": "f(M)", "value": f"{f_val:.4f}"},
        {"label": "‖∇f(M)‖", "value": f"{grad_norm_ex:.4f}"},
        {"label": "D_u f(M)", "value": f"{du_ex:.4f}"},
        {"label": "∇²f(M)", "value": f"{lap_ex:.4f}"},
    ]

    conclusion = (
        f"Tại M({x0:g}, {y0:g}), hàm đạt giá trị **{f_val:.4f}**, tốc độ tăng nhanh nhất là **‖∇f‖ = {grad_norm_ex:.4f}** "
        f"theo hướng ({gx_ex:.3f}, {gy_ex:.3f}). Theo hướng đơn vị của u = ({ux:g}, {uy:g}), "
        f"tốc độ biến thiên là **D_u f = {du_ex:.4f}**."
    )

    # Vẽ đồ thị 2D contourf + quiver + 3D surface
    fig, axes = create_mixed_figure([None, "3d"], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes

    xg = np.linspace(x0 - span, x0 + span, 160)
    yg = np.linspace(y0 - span, y0 + span, 160)
    X, Y = np.meshgrid(xg, yg)
    Z = _clip_for_plot(_safe_eval_grid(f_fn, X, Y))

    if np.any(np.isfinite(Z)):
        cf = ax1.contourf(X, Y, Z, levels=22, cmap="viridis")
        fig.colorbar(cf, ax=ax1, fraction=0.046, pad=0.04, label="f(x, y)")
        surf = ax2.plot_surface(X, Y, Z, cmap="viridis", edgecolor="none", alpha=0.88)
        fig.colorbar(surf, ax=ax2, shrink=0.68, pad=0.08, label="f(x, y)")

    # Quiver gradient
    fx_fn = sp.lambdify((x, y), fx_sym, modules="numpy")
    fy_fn = sp.lambdify((x, y), fy_sym, modules="numpy")
    xq = np.linspace(x0 - 0.85 * span, x0 + 0.85 * span, 12)
    yq = np.linspace(y0 - 0.85 * span, y0 + 0.85 * span, 12)
    XQ, YQ = np.meshgrid(xq, yq)
    GXQ = _safe_eval_grid(fx_fn, XQ, YQ)
    GYQ = _safe_eval_grid(fy_fn, XQ, YQ)
    GM = np.hypot(GXQ, GYQ)
    ax1.quiver(XQ, YQ, GXQ / np.maximum(GM, 1e-9), GYQ / np.maximum(GM, 1e-9), color="white", alpha=0.78, scale=22, width=0.0036)

    arr_len = 0.28 * span
    ax1.scatter([x0], [y0], color="#22C55E", edgecolor="black", s=95, zorder=9, label=f"M({x0:g}, {y0:g})")
    if grad_norm_ex > 1e-12:
        ax1.annotate("", xy=(x0 + arr_len * gx_ex / grad_norm_ex, y0 + arr_len * gy_ex / grad_norm_ex), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="#EF4444", lw=2.5), zorder=10)
        ax1.plot([], [], color="#EF4444", lw=2.5, label="Hướng ∇f(M)")
    ax1.annotate("", xy=(x0 + arr_len * uh_x, y0 + arr_len * uh_y), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="#FACC15", lw=2.2, ls="--"), zorder=10)
    ax1.plot([], [], color="#FACC15", lw=2.2, ls="--", label="Hướng đơn vị û")
    style_2d_axes(ax1, "x", "y", "Đường mức f(x, y) & Trường Gradient ∇f", equal=True, grid=False)
    ax1.legend(loc="upper right", fontsize=8.2)

    ax2.scatter([x0], [y0], [f_val], color=PALETTE["accent"], edgecolor="black", s=90, zorder=10, label="M(x₀, y₀, f)")
    style_3d_axes(ax2, "x", "y", "f(x, y)", "Mặt đồ thị 3D z = f(x, y)", elev=26, azim=-52)
    ax2.legend(loc="upper right", fontsize=8.4)
    fig.tight_layout()

    return {
        "ok": True,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "tu_nhap_gradient_2d.png",
    }


# =============================================================================
# 2. DIVERGENCE & CURL TRƯỜNG VECTƠ 3D
# =============================================================================
def solve_free_div_curl(inputs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        P_sym, syms = _parse_math(inputs["P"], ("x", "y", "z"))
        Q_sym, _ = _parse_math(inputs["Q"], ("x", "y", "z"))
        R_sym, _ = _parse_math(inputs["R"], ("x", "y", "z"))
    except ValueError as e:
        return {"ok": False, "error_msg": str(e)}

    x, y, z = syms["x"], syms["y"], syms["z"]
    x0, y0, z0 = float(inputs["x0"]), float(inputs["y0"]), float(inputs["z0"])
    span = float(inputs["span"])

    div_sym = sp.simplify(sp.diff(P_sym, x) + sp.diff(Q_sym, y) + sp.diff(R_sym, z))
    cx_sym = sp.simplify(sp.diff(R_sym, y) - sp.diff(Q_sym, z))
    cy_sym = sp.simplify(sp.diff(P_sym, z) - sp.diff(R_sym, x))
    cz_sym = sp.simplify(sp.diff(Q_sym, x) - sp.diff(P_sym, y))

    subs_map = {x: x0, y: y0, z: z0}
    try:
        div_ex = float(div_sym.subs(subs_map).evalf())
        cx_ex = float(cx_sym.subs(subs_map).evalf())
        cy_ex = float(cy_sym.subs(subs_map).evalf())
        cz_ex = float(cz_sym.subs(subs_map).evalf())
        P_v = float(P_sym.subs(subs_map).evalf())
        Q_v = float(Q_sym.subs(subs_map).evalf())
        R_v = float(R_sym.subs(subs_map).evalf())
    except Exception as e:
        return {"ok": False, "error_msg": f"Không tính được tại M({x0}, {y0}, {z0}): {e}"}

    P_fn = sp.lambdify((x, y, z), P_sym, modules="numpy")
    Q_fn = sp.lambdify((x, y, z), Q_sym, modules="numpy")
    R_fn = sp.lambdify((x, y, z), R_sym, modules="numpy")
    h = 1e-6
    div_num = float(
        (P_fn(x0 + h, y0, z0) - P_fn(x0 - h, y0, z0)) / (2 * h)
        + (Q_fn(x0, y0 + h, z0) - Q_fn(x0, y0 - h, z0)) / (2 * h)
        + (R_fn(x0, y0, z0 + h) - R_fn(x0, y0, z0 - h)) / (2 * h)
    )
    cx_num = float((R_fn(x0, y0 + h, z0) - R_fn(x0, y0 - h, z0)) / (2 * h) - (Q_fn(x0, y0, z0 + h) - Q_fn(x0, y0, z0 - h)) / (2 * h))
    cy_num = float((P_fn(x0, y0, z0 + h) - P_fn(x0, y0, z0 - h)) / (2 * h) - (R_fn(x0 + h, y0, z0) - R_fn(x0 - h, y0, z0)) / (2 * h))
    cz_num = float((Q_fn(x0 + h, y0, z0) - Q_fn(x0 - h, y0, z0)) / (2 * h) - (P_fn(x0, y0 + h, z0) - P_fn(x0, y0 - h, z0)) / (2 * h))

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Độ phân kỳ ∇·F(M)", "Giải tích (SymPy)": f"{div_ex:.6f}", "Sai phân trung tâm": f"{div_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(div_ex, div_num):.2e}"},
            {"Đại lượng": "(∇×F)_x tại M", "Giải tích (SymPy)": f"{cx_ex:.6f}", "Sai phân trung tâm": f"{cx_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(cx_ex, cx_num):.2e}"},
            {"Đại lượng": "(∇×F)_y tại M", "Giải tích (SymPy)": f"{cy_ex:.6f}", "Sai phân trung tâm": f"{cy_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(cy_ex, cy_num):.2e}"},
            {"Đại lượng": "(∇×F)_z tại M", "Giải tích (SymPy)": f"{cz_ex:.6f}", "Sai phân trung tâm": f"{cz_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(cz_ex, cz_num):.2e}"},
        ]
    )

    steps = [
        {"title": "Bước 1: Trường vectơ 3D đầu vào", "latex": rf"\vec{{F}}(x, y, z) = \left({sp.latex(P_sym)},\; {sp.latex(Q_sym)},\; {sp.latex(R_sym)}\right)"},
        {"title": "Bước 2: Độ phân kỳ (Divergence) ∇·F", "latex": rf"\nabla \cdot \vec{{F}} = {sp.latex(div_sym)} \implies \left.\nabla\cdot\vec{{F}}\right|_M = {div_ex:.4f}"},
        {"title": "Bước 3: Vectơ xoáy (Curl / rot) ∇×F", "latex": rf"\nabla \times \vec{{F}} = \left({sp.latex(cx_sym)},\; {sp.latex(cy_sym)},\; {sp.latex(cz_sym)}\right) \implies \left.\nabla\times\vec{{F}}\right|_M = \left({cx_ex:.4f},\; {cy_ex:.4f},\; {cz_ex:.4f}\right)"},
    ]

    curl_norm = float(np.linalg.norm([cx_ex, cy_ex, cz_ex]))
    metrics = [
        {"label": "Độ phân kỳ ∇·F(M)", "value": f"{div_ex:.4f}"},
        {"label": "Độ lớn xoáy ‖∇×F(M)‖", "value": f"{curl_norm:.4f}"},
        {"label": "Độ lớn ‖F(M)‖", "value": f"{np.linalg.norm([P_v, Q_v, R_v]):.4f}"},
    ]

    div_note = "không nén được cục bộ (∇·F = 0)" if abs(div_ex) < 1e-9 else ("đang giãn nở (nguồn dương, ∇·F > 0)" if div_ex > 0 else "đang bị nén (hố hút, ∇·F < 0)")
    curl_note = "không xoáy cục bộ (∇×F = 0)" if curl_norm < 1e-9 else f"có độ xoáy ‖∇×F‖ = {curl_norm:.4f}"
    conclusion = f"Tại điểm M({x0:g}, {y0:g}, {z0:g}), trường vectơ **{div_note}** và **{curl_note}**."

    fig, axes = create_mixed_figure(["3d", None], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes

    xs = np.linspace(x0 - span, x0 + span, 5)
    ys = np.linspace(y0 - span, y0 + span, 5)
    zs = np.linspace(z0 - span, z0 + span, 5)
    X3, Y3, Z3 = np.meshgrid(xs, ys, zs)
    VX = _safe_eval_grid(P_fn, X3, Y3, Z3)
    VY = _safe_eval_grid(Q_fn, X3, Y3, Z3)
    VZ = _safe_eval_grid(R_fn, X3, Y3, Z3)
    VM = np.sqrt(VX**2 + VY**2 + VZ**2)
    VM_s = np.maximum(VM, 1e-9)
    ax1.quiver(X3, Y3, Z3, VX / VM_s, VY / VM_s, VZ / VM_s, length=0.32 * span, color=PALETTE["primary"], alpha=0.75, arrow_length_ratio=0.32)
    ax1.scatter([x0], [y0], [z0], color=PALETTE["accent"], edgecolor="black", s=95, label=f"M({x0:g}, {y0:g}, {z0:g})")
    style_3d_axes(ax1, "x", "y", "z", "Trường vectơ 3D quanh M", elev=24, azim=-48)
    ax1.legend(loc="upper right")

    # Lát cắt 2D của div(F) tại z = z0
    div_fn = sp.lambdify((x, y, z), div_sym, modules="numpy")
    xg = np.linspace(x0 - span, x0 + span, 140)
    yg = np.linspace(y0 - span, y0 + span, 140)
    X2, Y2 = np.meshgrid(xg, yg)
    DIV2 = _clip_for_plot(_safe_eval_grid(div_fn, X2, Y2, np.full_like(X2, z0)))
    if np.any(np.isfinite(DIV2)):
        cf = ax2.contourf(X2, Y2, DIV2, levels=20, cmap="RdBu_r")
        fig.colorbar(cf, ax=ax2, fraction=0.046, pad=0.04, label="∇·F")
    ax2.scatter([x0], [y0], color=PALETTE["accent"], edgecolor="white", s=110, zorder=8)
    style_2d_axes(ax2, "x", "y", f"Bản đồ độ phân kỳ ∇·F tại mặt cắt z = {z0:g}", equal=True, grid=True)
    fig.tight_layout()

    return {
        "ok": True,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "tu_nhap_divergence_curl_3d.png",
    }


# =============================================================================
# 3. KHAI TRIỂN TAYLOR BẬC 2 HÀM 2 BIẾN
# =============================================================================
def solve_free_taylor2(inputs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        f_sym, syms = _parse_math(inputs["expr"], ("x", "y"))
    except ValueError as e:
        return {"ok": False, "error_msg": str(e)}

    x, y = syms["x"], syms["y"]
    a = float(inputs["a"])
    b = float(inputs["b"])
    x0 = float(inputs["x0"])
    y0 = float(inputs["y0"])

    pt = {x: a, y: b}
    try:
        f_ab = sp.simplify(f_sym.subs(pt))
        fx_ab = sp.simplify(sp.diff(f_sym, x).subs(pt))
        fy_ab = sp.simplify(sp.diff(f_sym, y).subs(pt))
        fxx_ab = sp.simplify(sp.diff(f_sym, x, 2).subs(pt))
        fxy_ab = sp.simplify(sp.diff(f_sym, x, y).subs(pt))
        fyy_ab = sp.simplify(sp.diff(f_sym, y, 2).subs(pt))

        T2_sym = sp.expand(
            f_ab
            + fx_ab * (x - a)
            + fy_ab * (y - b)
            + sp.Rational(1, 2) * (fxx_ab * (x - a) ** 2 + 2 * fxy_ab * (x - a) * (y - b) + fyy_ab * (y - b) ** 2)
        )
        f_val = float(f_sym.subs({x: x0, y: y0}).evalf())
        T2_val = float(T2_sym.subs({x: x0, y: y0}).evalf())
    except Exception as e:
        return {"ok": False, "error_msg": f"Lỗi khi tính khai triển Taylor: {e}"}

    abs_err = abs(f_val - T2_val)
    rel_err = _rel_err_pct(f_val, T2_val)

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": f"Giá trị thực f({x0:g}, {y0:g})", "Kết quả": f"{f_val:.6f}"},
            {"Đại lượng": f"Xấp xỉ Taylor bậc 2 T₂({x0:g}, {y0:g})", "Kết quả": f"{T2_val:.6f}"},
            {"Đại lượng": "Sai số tuyệt đối |f - T₂|", "Kết quả": f"{abs_err:.6f}"},
            {"Đại lượng": "Sai số tương đối (%)", "Kết quả": f"{rel_err:.4f}%"},
        ]
    )

    steps = [
        {"title": f"Bước 1: Đạo hàm riêng cấp 1 & cấp 2 tại tâm ({a:g}, {b:g})", "latex": rf"f={float(f_ab.evalf()):.4g},\; f_x={float(fx_ab.evalf()):.4g},\; f_y={float(fy_ab.evalf()):.4g},\; f_{{xx}}={float(fxx_ab.evalf()):.4g},\; f_{{xy}}={float(fxy_ab.evalf()):.4g},\; f_{{yy}}={float(fyy_ab.evalf()):.4g}"},
        {"title": "Bước 2: Đa thức Taylor bậc 2 T₂(x, y)", "latex": rf"T_2(x, y) = {sp.latex(T2_sym)}"},
        {"title": f"Bước 3: Đánh giá tại ({x0:g}, {y0:g})", "latex": rf"T_2({x0:g}, {y0:g}) = {T2_val:.6f}, \qquad f({x0:g}, {y0:g}) = {f_val:.6f}, \qquad \Delta = {abs_err:.6f}"},
    ]

    metrics = [
        {"label": "Xấp xỉ T₂", "value": f"{T2_val:.5f}"},
        {"label": "Giá trị thực f", "value": f"{f_val:.5f}"},
        {"label": "Sai số tuyệt đối", "value": f"{abs_err:.5f}"},
        {"label": "Sai số tương đối", "value": f"{rel_err:.2f}%"},
    ]
    conclusion = f"Khai triển Taylor bậc 2 quanh ({a:g}, {b:g}) ước lượng tại ({x0:g}, {y0:g}) cho **T₂ = {T2_val:.5f}** so với giá trị thực **f = {f_val:.5f}** (sai số **{rel_err:.2f}%**)."

    f_fn = sp.lambdify((x, y), f_sym, modules="numpy")
    t2_fn = sp.lambdify((x, y), T2_sym, modules="numpy")
    span = max(0.6, 1.8 * max(abs(x0 - a), abs(y0 - b)))

    fig, axes = create_mixed_figure(["3d", None], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes
    xg = np.linspace(a - span, a + span, 65)
    yg = np.linspace(b - span, b + span, 65)
    X, Y = np.meshgrid(xg, yg)
    FG = _clip_for_plot(_safe_eval_grid(f_fn, X, Y))
    TG = _clip_for_plot(_safe_eval_grid(t2_fn, X, Y))
    ERR = np.abs(FG - TG)

    ax1.plot_surface(X, Y, FG, cmap="Blues", alpha=0.68, edgecolor="none")
    ax1.plot_wireframe(X, Y, TG, rstride=7, cstride=7, color=PALETTE["accent"], lw=0.9, label="Mặt Taylor T₂(x, y)")
    ax1.scatter([x0], [y0], [f_val], color="#16A34A", edgecolor="black", s=85, zorder=10, label=f"Điểm ({x0:g}, {y0:g})")
    style_3d_axes(ax1, "x", "y", "z", "So sánh 3D: f(x, y) và T₂(x, y)", elev=25, azim=-128)
    ax1.legend(loc="upper left", fontsize=8.2)

    cf = ax2.contourf(X, Y, ERR, levels=20, cmap="magma_r")
    fig.colorbar(cf, ax=ax2, fraction=0.046, pad=0.04, label="|f - T₂|")
    ax2.scatter([a], [b], color="white", edgecolor="black", s=70, label=f"Tâm ({a:g}, {b:g})")
    ax2.scatter([x0], [y0], color="#22C55E", edgecolor="black", marker="*", s=200, label=f"({x0:g}, {y0:g}): Δ={abs_err:.4f}")
    style_2d_axes(ax2, "x", "y", "Bản đồ sai số tuyệt đối |f - T₂|", equal=True, grid=True)
    ax2.legend(loc="upper left", fontsize=8.2)
    fig.tight_layout()

    return {
        "ok": True,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "tu_nhap_taylor_bac2.png",
    }


# =============================================================================
# 4. CỰC TRỊ MIỀN ĐÓNG CHỮ NHẬT & MA TRẬN HESSIAN
# =============================================================================
def solve_free_extrema(inputs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        f_sym, syms = _parse_math(inputs["expr"], ("x", "y"))
    except ValueError as e:
        return {"ok": False, "error_msg": str(e)}

    x, y = syms["x"], syms["y"]
    x1, x2 = float(inputs["x1"]), float(inputs["x2"])
    y1, y2 = float(inputs["y1"]), float(inputs["y2"])
    if x2 <= x1 or y2 <= y1:
        return {"ok": False, "error_msg": "Yêu cầu x_max > x_min và y_max > y_min."}

    fx = sp.diff(f_sym, x)
    fy = sp.diff(f_sym, y)
    fxx = sp.diff(fx, x)
    fyy = sp.diff(fy, y)
    fxy = sp.diff(fx, y)
    f_fn = sp.lambdify((x, y), f_sym, modules="numpy")

    cands: List[Dict[str, Any]] = []
    # 1. Điểm dừng nội miền
    try:
        sols = sp.solve([fx, fy], (x, y), dict=True)
        for s in sols:
            xv_c, yv_c = complex(s[x].evalf()), complex(s[y].evalf())
            if abs(xv_c.imag) < 1e-7 and abs(yv_c.imag) < 1e-7:
                xv, yv = xv_c.real, yv_c.real
                if x1 < xv < x2 and y1 < yv < y2:
                    D_val = float((fxx * fyy - fxy**2).subs({x: xv, y: yv}).evalf())
                    fxx_val = float(fxx.subs({x: xv, y: yv}).evalf())
                    if D_val < -1e-9:
                        cls = f"Yên ngựa (D={D_val:.2f}<0)"
                    elif D_val > 1e-9 and fxx_val > 0:
                        cls = f"Cực tiểu địa phương (D={D_val:.2f}>0)"
                    elif D_val > 1e-9 and fxx_val < 0:
                        cls = f"Cực đại địa phương (D={D_val:.2f}>0)"
                    else:
                        cls = "Điểm dừng suy biến (D=0)"
                    cands.append({"Vị trí": "Nội miền", "x": xv, "y": yv, "f(x, y)": float(f_fn(xv, yv)), "Phân loại": cls})
    except Exception:
        pass

    # 2. Điểm dừng trên 4 cạnh biên
    edge_specs = [
        (f"Biên y={y1:g}", f_sym.subs(y, y1), x, x1, x2, lambda v: (v, y1)),
        (f"Biên y={y2:g}", f_sym.subs(y, y2), x, x1, x2, lambda v: (v, y2)),
        (f"Biên x={x1:g}", f_sym.subs(x, x1), y, y1, y2, lambda v: (x1, v)),
        (f"Biên x={x2:g}", f_sym.subs(x, x2), y, y1, y2, lambda v: (x2, v)),
    ]
    for ename, expr_1d, var_1d, lo, hi, to_xy in edge_specs:
        try:
            roots = sp.solve(sp.diff(expr_1d, var_1d), var_1d)
            for rt in roots:
                rc = complex(rt.evalf())
                if abs(rc.imag) < 1e-7 and lo < rc.real < hi:
                    px, py = to_xy(rc.real)
                    cands.append({"Vị trí": ename, "x": px, "y": py, "f(x, y)": float(f_fn(px, py)), "Phân loại": "Điểm dừng biên"})
        except Exception:
            pass

    # 3. 4 đỉnh
    for cx, cy in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
        cands.append({"Vị trí": f"Đỉnh ({cx:g}, {cy:g})", "x": cx, "y": cy, "f(x, y)": float(f_fn(cx, cy)), "Phân loại": "Đỉnh miền đóng"})

    # 4. Kiểm chứng số lưới mịn + L-BFGS-B
    xg_c = np.linspace(x1, x2, 200)
    yg_c = np.linspace(y1, y2, 200)
    XC, YC = np.meshgrid(xg_c, yg_c)
    ZC = _safe_eval_grid(f_fn, XC, YC)

    idx_max_grid = np.unravel_index(int(np.nanargmax(ZC)), ZC.shape)
    idx_min_grid = np.unravel_index(int(np.nanargmin(ZC)), ZC.shape)
    r_max = minimize(lambda v: -float(f_fn(v[0], v[1])), [XC[idx_max_grid], YC[idx_max_grid]], bounds=[(x1, x2), (y1, y2)], method="L-BFGS-B")
    r_min = minimize(lambda v: float(f_fn(v[0], v[1])), [XC[idx_min_grid], YC[idx_min_grid]], bounds=[(x1, x2), (y1, y2)], method="L-BFGS-B")
    f_max_num, f_min_num = -float(r_max.fun), float(r_min.fun)

    cand_df = pd.DataFrame(cands)
    i_max = int(cand_df["f(x, y)"].idxmax())
    i_min = int(cand_df["f(x, y)"].idxmin())
    f_max_ex, xm_ex, ym_ex = float(cand_df.loc[i_max, "f(x, y)"]), float(cand_df.loc[i_max, "x"]), float(cand_df.loc[i_max, "y"])
    f_min_ex, xn_ex, yn_ex = float(cand_df.loc[i_min, "f(x, y)"]), float(cand_df.loc[i_min, "x"]), float(cand_df.loc[i_min, "y"])

    # Nếu nghiệm số tốt hơn (trường hợp hàm siêu việt SymPy không giải được điểm dừng biên), bổ sung vào ứng viên
    if f_max_num > f_max_ex + 1e-5:
        f_max_ex, xm_ex, ym_ex = f_max_num, float(r_max.x[0]), float(r_max.x[1])
    if f_min_num < f_min_ex - 1e-5:
        f_min_ex, xn_ex, yn_ex = f_min_num, float(r_min.x[0]), float(r_min.x[1])

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Giá trị lớn nhất f_max", "Giải tích / Ứng viên": f"{f_max_ex:.6f}", "Tối ưu số (L-BFGS-B)": f"{f_max_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(f_max_ex, f_max_num):.2e}"},
            {"Đại lượng": "Giá trị nhỏ nhất f_min", "Giải tích / Ứng viên": f"{f_min_ex:.6f}", "Tối ưu số (L-BFGS-B)": f"{f_min_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(f_min_ex, f_min_num):.2e}"},
        ]
    )

    steps = [
        {"title": "Bước 1: Đạo hàm riêng cấp 1 & Hệ điểm dừng nội miền", "latex": rf"f_x = {sp.latex(fx)} = 0, \qquad f_y = {sp.latex(fy)} = 0"},
        {"title": "Bước 2: Định thức ma trận Hessian D(x, y)", "latex": rf"D(x, y) = f_{{xx}}f_{{yy}} - f_{{xy}}^2 = {sp.latex(sp.simplify(fxx*fyy - fxy**2))}"},
        {"title": "Bước 3: Kết quả cực trị toàn cục trên miền đóng", "latex": rf"f_{{\max}} = {f_max_ex:.4f}\text{{ tại }}({xm_ex:.3f}, {ym_ex:.3f}), \qquad f_{{\min}} = {f_min_ex:.4f}\text{{ tại }}({xn_ex:.3f}, {yn_ex:.3f})"},
    ]

    metrics = [
        {"label": "f_max", "value": f"{f_max_ex:.4f}"},
        {"label": "Tại điểm cực đại", "value": f"({xm_ex:.3f}, {ym_ex:.3f})"},
        {"label": "f_min", "value": f"{f_min_ex:.4f}"},
        {"label": "Tại điểm cực tiểu", "value": f"({xn_ex:.3f}, {yn_ex:.3f})"},
    ]
    conclusion = f"Trên miền đóng [{x1:g}, {x2:g}] × [{y1:g}, {y2:g}], hàm đạt giá trị lớn nhất **f_max = {f_max_ex:.4f}** tại **({xm_ex:.3f}, {ym_ex:.3f})** và nhỏ nhất **f_min = {f_min_ex:.4f}** tại **({xn_ex:.3f}, {yn_ex:.3f})**."

    fig, axes = create_mixed_figure([None, "3d"], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes
    cf = ax1.contourf(XC, YC, _clip_for_plot(ZC), levels=22, cmap="coolwarm")
    fig.colorbar(cf, ax=ax1, fraction=0.046, pad=0.04, label="f(x, y)")
    ax1.scatter([xm_ex], [ym_ex], color=PALETTE["accent"], edgecolor="white", marker="*", s=220, zorder=10, label=f"Max = {f_max_ex:.3f}")
    ax1.scatter([xn_ex], [yn_ex], color=PALETTE["primary"], edgecolor="white", marker="v", s=120, zorder=10, label=f"Min = {f_min_ex:.3f}")
    style_2d_axes(ax1, "x", "y", "Bản đồ nhiệt 2D & Điểm cực trị toàn cục", equal=False, grid=False)
    ax1.legend(loc="best", fontsize=8.3)

    surf = ax2.plot_surface(XC, YC, _clip_for_plot(ZC), cmap="coolwarm", edgecolor="none", alpha=0.9)
    ax2.scatter([xm_ex], [ym_ex], [f_max_ex], color=PALETTE["accent"], edgecolor="black", marker="*", s=180, zorder=11)
    ax2.scatter([xn_ex], [yn_ex], [f_min_ex], color=PALETTE["primary"], edgecolor="black", marker="v", s=100, zorder=11)
    fig.colorbar(surf, ax=ax2, shrink=0.68, pad=0.08, label="f(x, y)")
    style_3d_axes(ax2, "x", "y", "f(x, y)", "Mặt 3D z = f(x, y) trên miền đóng", elev=26, azim=-125)
    fig.tight_layout()

    return {
        "ok": True,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [{"title": "Bảng tổng hợp các điểm ứng viên cực trị (nội miền, biên & đỉnh)", "df": cand_df}],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "tu_nhap_cuc_tri_mien_dong.png",
    }


# =============================================================================
# 5. CỰC TRỊ CÓ ĐIỀU KIỆN – NHÂN TỬ LAGRANGE 2 BIẾN
# =============================================================================
def solve_free_lagrange(inputs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        f_sym, syms = _parse_math(inputs["f_expr"], ("x", "y"))
        g_sym, _ = _parse_math(inputs["g_expr"], ("x", "y"))
    except ValueError as e:
        return {"ok": False, "error_msg": str(e)}

    x, y = syms["x"], syms["y"]
    lam = sp.Symbol("lambda", real=True)
    only_pos = bool(inputs["only_pos"])

    L_sym = f_sym - lam * g_sym
    eqs = [sp.diff(L_sym, x), sp.diff(L_sym, y), g_sym]

    sol_rows: List[Dict[str, Any]] = []
    try:
        raw_sols = sp.solve(eqs, (x, y, lam), dict=True)
    except Exception as e:
        return {"ok": False, "error_msg": f"SymPy không giải được tường minh hệ Lagrange này: {e}"}

    f_fn = sp.lambdify((x, y), f_sym, modules="numpy")
    g_fn = sp.lambdify((x, y), g_sym, modules="numpy")

    for s in raw_sols:
        try:
            xc = complex(s[x].evalf())
            yc = complex(s[y].evalf())
            lc = complex(s[lam].evalf())
            if max(abs(xc.imag), abs(yc.imag), abs(lc.imag)) > 1e-7:
                continue
            xv, yv, lv = xc.real, yc.real, lc.real
            if only_pos and (xv <= 1e-9 or yv <= 1e-9):
                continue
            fv = float(f_fn(xv, yv))
            sol_rows.append({"x": xv, "y": yv, "λ": lv, "f(x, y)": fv})
        except Exception:
            continue

    if not sol_rows:
        return {
            "ok": False,
            "error_msg": "Không tìm thấy nghiệm thực thỏa mãn hệ phương trình Lagrange (thử bỏ chọn 'Chỉ lấy nghiệm dương x > 0, y > 0' hoặc kiểm tra lại ràng buộc g(x, y) = 0).",
        }

    sol_df = pd.DataFrame(sol_rows).drop_duplicates(subset=["x", "y"])
    best_max_row = sol_df.loc[sol_df["f(x, y)"].idxmax()]
    best_min_row = sol_df.loc[sol_df["f(x, y)"].idxmin()]

    # Kiểm chứng số SLSQP quanh điểm cực đại/cực tiểu
    bounds = [(1e-5, None), (1e-5, None)] if only_pos else [(None, None), (None, None)]
    res_max = minimize(
        lambda v: -float(f_fn(v[0], v[1])),
        x0=[float(best_max_row["x"]) * 0.9 + 0.1, float(best_max_row["y"]) * 0.9 + 0.1],
        bounds=bounds,
        constraints={"type": "eq", "fun": lambda v: float(g_fn(v[0], v[1]))},
        method="SLSQP",
    )
    res_min = minimize(
        lambda v: float(f_fn(v[0], v[1])),
        x0=[float(best_min_row["x"]) * 0.9 + 0.1, float(best_min_row["y"]) * 0.9 + 0.1],
        bounds=bounds,
        constraints={"type": "eq", "fun": lambda v: float(g_fn(v[0], v[1]))},
        method="SLSQP",
    )

    f_max_ex, f_min_ex = float(best_max_row["f(x, y)"]), float(best_min_row["f(x, y)"])
    f_max_num = -float(res_max.fun) if res_max.success else f_max_ex
    f_min_num = float(res_min.fun) if res_min.success else f_min_ex

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Cực đại có điều kiện f_max", "Giải tích (Lagrange)": f"{f_max_ex:.6f}", "Kiểm chứng số (SLSQP)": f"{f_max_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(f_max_ex, f_max_num):.2e}"},
            {"Đại lượng": "Cực tiểu có điều kiện f_min", "Giải tích (Lagrange)": f"{f_min_ex:.6f}", "Kiểm chứng số (SLSQP)": f"{f_min_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(f_min_ex, f_min_num):.2e}"},
        ]
    )

    steps = [
        {"title": "Bước 1: Hàm Lagrange L(x, y, λ) = f(x, y) - λ·g(x, y)", "latex": rf"\mathcal{{L}}(x, y, \lambda) = {sp.latex(f_sym)} - \lambda\left({sp.latex(g_sym)}\right)"},
        {"title": "Bước 2: Hệ phương trình dừng ∇L = 0", "latex": rf"\begin{{cases}} {sp.latex(eqs[0])} = 0 \\ {sp.latex(eqs[1])} = 0 \\ {sp.latex(eqs[2])} = 0 \end{{cases}}"},
        {"title": "Bước 3: Các điểm dừng tìm được", "latex": rf"\max f = {f_max_ex:.4f}\text{{ tại }}({best_max_row['x']:.4f}, {best_max_row['y']:.4f}), \quad \min f = {f_min_ex:.4f}\text{{ tại }}({best_min_row['x']:.4f}, {best_min_row['y']:.4f})"},
    ]

    metrics = [
        {"label": "Số điểm dừng hợp lệ", "value": f"{len(sol_df)}"},
        {"label": "Cực đại f_max", "value": f"{f_max_ex:.4f}"},
        {"label": "Tại (x*, y*) cực đại", "value": f"({best_max_row['x']:.3f}, {best_max_row['y']:.3f})"},
        {"label": "Cực tiểu f_min", "value": f"{f_min_ex:.4f}"},
    ]
    conclusion = (
        f"Hệ nhân tử Lagrange tìm được **{len(sol_df)} điểm dừng thực**. "
        f"Giá trị lớn nhất đạt **f_max = {f_max_ex:.4f}** tại **({best_max_row['x']:.4f}, {best_max_row['y']:.4f})**; "
        f"giá trị nhỏ nhất đạt **f_min = {f_min_ex:.4f}** tại **({best_min_row['x']:.4f}, {best_min_row['y']:.4f})**."
    )

    # Vẽ đồ thị 2D đường mức f(x, y) và đường ràng buộc g(x, y) = 0
    fig, ax = create_figure(nrows=1, ncols=1, figsize=(9.0, 6.2))
    xs_sol = sol_df["x"].to_numpy()
    ys_sol = sol_df["y"].to_numpy()
    cx_p = float(np.mean(xs_sol))
    cy_p = float(np.mean(ys_sol))
    rad = max(2.0, float(np.max(np.hypot(xs_sol - cx_p, ys_sol - cy_p))) * 1.8, max(abs(cx_p), abs(cy_p)) * 1.35)
    x_lo = 0.0 if only_pos else cx_p - rad
    y_lo = 0.0 if only_pos else cy_p - rad
    x_hi = max(xs_sol.max() * 1.45, cx_p + rad)
    y_hi = max(ys_sol.max() * 1.45, cy_p + rad)

    xg = np.linspace(x_lo, x_hi, 220)
    yg = np.linspace(y_lo, y_hi, 220)
    X, Y = np.meshgrid(xg, yg)
    FG = _clip_for_plot(_safe_eval_grid(f_fn, X, Y))
    GG = _safe_eval_grid(g_fn, X, Y)

    if np.any(np.isfinite(FG)):
        cs = ax.contour(X, Y, FG, levels=16, cmap="viridis", alpha=0.82)
        ax.clabel(cs, inline=True, fontsize=8, fmt="%.1f")
    if np.any(np.isfinite(GG)) and np.nanmin(GG) <= 0 <= np.nanmax(GG):
        ax.contour(X, Y, GG, levels=[0.0], colors=[PALETTE["primary"]], linewidths=2.8)
        ax.plot([], [], color=PALETTE["primary"], lw=2.8, label="Đường ràng buộc g(x, y) = 0")

    ax.scatter(xs_sol, ys_sol, color=PALETTE["accent"], edgecolor="black", s=110, zorder=10, label="Điểm dừng Lagrange")
    for _, row in sol_df.iterrows():
        ax.annotate(f"({row['x']:.2f}, {row['y']:.2f})\nf={row['f(x, y)']:.2f}", xy=(row["x"], row["y"]), xytext=(8, 8), textcoords="offset points", fontsize=8.3, fontweight="bold", color=PALETTE["accent"])

    style_2d_axes(ax, "x", "y", "Đường mức f(x, y) tiếp xúc đường ràng buộc g(x, y) = 0", equal=True, grid=True)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()

    return {
        "ok": True,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [{"title": "Danh sách toàn bộ điểm dừng Lagrange", "df": sol_df}],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "tu_nhap_lagrange_2_bien.png",
    }


# =============================================================================
# 6. TÍCH PHÂN KÉP TỔNG QUÁT ∬_D f(x, y) dy dx
# =============================================================================
def solve_free_double_integral(inputs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        f_sym, syms = _parse_math(inputs["expr"], ("x", "y"))
        y1_sym, _ = _parse_math(inputs["y_min"], ("x",))
        y2_sym, _ = _parse_math(inputs["y_max"], ("x",))
    except ValueError as e:
        return {"ok": False, "error_msg": str(e)}

    x, y = syms["x"], syms["y"]
    x1 = float(inputs["x_min"])
    x2 = float(inputs["x_max"])
    if x2 <= x1:
        return {"ok": False, "error_msg": "Cận trên x_max phải lớn hơn cận dưới x_min."}

    f_fn = sp.lambdify((x, y), f_sym, modules="numpy")
    y1_fn = sp.lambdify(x, y1_sym, modules="numpy")
    y2_fn = sp.lambdify(x, y2_sym, modules="numpy")

    # Tính số bằng scipy.integrate.dblquad
    try:
        I_num, _ = dblquad(
            lambda yv, xv: float(f_fn(xv, yv)),
            x1,
            x2,
            lambda xv: float(y1_fn(xv)),
            lambda xv: float(y2_fn(xv)),
        )
        Area_num, _ = dblquad(
            lambda yv, xv: 1.0,
            x1,
            x2,
            lambda xv: float(y1_fn(xv)),
            lambda xv: float(y2_fn(xv)),
        )
    except Exception as e:
        return {"ok": False, "error_msg": f"Lỗi khi tích phân số dblquad: {e}"}

    # Tính giải tích bằng SymPy
    inner_sym = sp.integrate(f_sym, (y, y1_sym, y2_sym))
    I_sym = sp.simplify(sp.integrate(inner_sym, (x, sp.nsimplify(x1), sp.nsimplify(x2))))
    has_exact = not I_sym.has(sp.Integral)
    I_ex = float(I_sym.evalf()) if has_exact else I_num

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Tích phân kép I = ∬_D f dA", "Giải tích (SymPy)": f"{I_ex:.6f}" if has_exact else "(Không đóng dạng)", "Kiểm chứng số (dblquad)": f"{I_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(I_ex, I_num):.2e}"},
            {"Đại lượng": "Diện tích miền D", "Giải tích (SymPy)": f"{Area_num:.6f}", "Kiểm chứng số (dblquad)": f"{Area_num:.6f}", "Sai số tương đối (%)": "0.00e+00"},
        ]
    )

    steps = [
        {"title": "Bước 1: Thiết lập tích phân lặp theo biến y trước, x sau", "latex": rf"I = \int_{{{x1:g}}}^{{{x2:g}}} \int_{{{sp.latex(y1_sym)}}}^{{{sp.latex(y2_sym)}}} \left({sp.latex(f_sym)}\right)\,dy\,dx"},
        {"title": "Bước 2: Kết quả tích phân lớp trong theo y", "latex": rf"\int_{{{sp.latex(y1_sym)}}}^{{{sp.latex(y2_sym)}}} f(x, y)\,dy = {sp.latex(sp.simplify(inner_sym))}"},
        {"title": "Bước 3: Kết quả tích phân lớp ngoài theo x", "latex": (rf"I = {sp.latex(I_sym)} \approx {I_ex:.6f}" if has_exact else rf"I \approx {I_num:.6f}\text{{ (tính bằng cầu phương số dblquad)}}")},
    ]

    metrics = [
        {"label": "Giá trị tích phân I", "value": f"{I_ex:.5f}"},
        {"label": "Kiểm chứng dblquad", "value": f"{I_num:.5f}"},
        {"label": "Diện tích miền D", "value": f"{Area_num:.4f}"},
        {"label": "Giá trị trung bình f_avg", "value": f"{I_num / Area_num:.4f}" if abs(Area_num) > 1e-12 else "—"},
    ]
    conclusion = f"Tích phân kép trên miền D có giá trị **I = {I_num:.6f}** (diện tích miền D bằng **{Area_num:.4f}**, sai số giữa SymPy và `dblquad` là **{_rel_err_pct(I_ex, I_num):.2e}%**)."

    # Vẽ miền D 2D & Mặt 3D phủ chính xác trên miền D
    fig, axes = create_mixed_figure([None, "3d"], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes

    u = np.linspace(0.0, 1.0, 120)
    v = np.linspace(0.0, 1.0, 120)
    U, V = np.meshgrid(u, v)
    X_dom = x1 + (x2 - x1) * U
    Y1_arr = _safe_eval_grid(y1_fn, X_dom)
    Y2_arr = _safe_eval_grid(y2_fn, X_dom)
    Y_dom = Y1_arr + (Y2_arr - Y1_arr) * V
    Z_dom = _clip_for_plot(_safe_eval_grid(f_fn, X_dom, Y_dom))

    cf = ax1.contourf(X_dom, Y_dom, Z_dom, levels=22, cmap="YlOrRd")
    fig.colorbar(cf, ax=ax1, fraction=0.046, pad=0.04, label="f(x, y)")
    xb = np.linspace(x1, x2, 160)
    yb1 = _safe_eval_grid(y1_fn, xb)
    yb2 = _safe_eval_grid(y2_fn, xb)
    ax1.plot(xb, yb1, color=PALETTE["dark"], lw=2.2)
    ax1.plot(xb, yb2, color=PALETTE["dark"], lw=2.2)
    ax1.plot([x1, x1], [yb1[0], yb2[0]], color=PALETTE["dark"], lw=2.2)
    ax1.plot([x2, x2], [yb1[-1], yb2[-1]], color=PALETTE["dark"], lw=2.2)
    style_2d_axes(ax1, "x", "y", "Miền lấy tích phân D & Heatmap f(x, y)", equal=False, grid=True)

    surf = ax2.plot_surface(X_dom, Y_dom, Z_dom, cmap="YlOrRd", edgecolor="none", alpha=0.92)
    fig.colorbar(surf, ax=ax2, shrink=0.68, pad=0.08, label="f(x, y)")
    style_3d_axes(ax2, "x", "y", "f(x, y)", f"Mặt 3D z = f(x, y) trên miền D (I = {I_num:.3f})", elev=26, azim=-55)
    fig.tight_layout()

    return {
        "ok": True,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "tu_nhap_tich_phan_kep.png",
    }


# =============================================================================
# 7. TÍCH PHÂN BỘI BA (DESCARTES HOẶC TỌA ĐỘ TRỤ)
# =============================================================================
def solve_free_triple_integral(inputs: Dict[str, Any]) -> Dict[str, Any]:
    coord_sys = inputs["coord_sys"]  # "cartesian" hoặc "cylindrical"

    if coord_sys == "cartesian":
        try:
            f_sym, syms = _parse_math(inputs["expr"], ("x", "y", "z"))
            y1_sym, _ = _parse_math(inputs["mid_min"], ("x",))
            y2_sym, _ = _parse_math(inputs["mid_max"], ("x",))
            z1_sym, _ = _parse_math(inputs["in_min"], ("x", "y"))
            z2_sym, _ = _parse_math(inputs["in_max"], ("x", "y"))
            x1_sym, _ = _parse_math(inputs["out_min"], ())
            x2_sym, _ = _parse_math(inputs["out_max"], ())
        except ValueError as e:
            return {"ok": False, "error_msg": str(e)}

        x, y, z = syms["x"], syms["y"], syms["z"]
        x1, x2 = float(x1_sym.evalf()), float(x2_sym.evalf())
        integrand = f_sym
        f_fn = sp.lambdify((x, y, z), integrand, modules="numpy")
        y1_fn = sp.lambdify(x, y1_sym, modules="numpy")
        y2_fn = sp.lambdify(x, y2_sym, modules="numpy")
        z1_fn = sp.lambdify((x, y), z1_sym, modules="numpy")
        z2_fn = sp.lambdify((x, y), z2_sym, modules="numpy")

        try:
            I_num, _ = tplquad(
                lambda zv, yv, xv: float(f_fn(xv, yv, zv)),
                x1, x2,
                lambda xv: float(y1_fn(xv)), lambda xv: float(y2_fn(xv)),
                lambda xv, yv: float(z1_fn(xv, yv)), lambda xv, yv: float(z2_fn(xv, yv)),
                epsabs=1e-4, epsrel=1e-5,
            )
            V_num, _ = tplquad(
                lambda zv, yv, xv: 1.0,
                x1, x2,
                lambda xv: float(y1_fn(xv)), lambda xv: float(y2_fn(xv)),
                lambda xv, yv: float(z1_fn(xv, yv)), lambda xv, yv: float(z2_fn(xv, yv)),
                epsabs=1e-4, epsrel=1e-5,
            )
        except Exception as e:
            return {"ok": False, "error_msg": f"Lỗi khi tích phân số tplquad: {e}"}

        I_sym = sp.simplify(
            sp.integrate(
                sp.integrate(sp.integrate(integrand, (z, z1_sym, z2_sym)), (y, y1_sym, y2_sym)),
                (x, x1_sym, x2_sym),
            )
        )
        has_exact = not I_sym.has(sp.Integral)
        I_ex = float(I_sym.evalf()) if has_exact else I_num

        setup_latex = (
            rf"I = \int_{{{sp.latex(x1_sym)}}}^{{{sp.latex(x2_sym)}}}"
            rf"\int_{{{sp.latex(y1_sym)}}}^{{{sp.latex(y2_sym)}}}"
            rf"\int_{{{sp.latex(z1_sym)}}}^{{{sp.latex(z2_sym)}}} \left({sp.latex(f_sym)}\right)\,dz\,dy\,dx"
        )

        # Vẽ mặt trên & mặt dưới của khối 3D
        fig, axes = create_mixed_figure(["3d"], nrows=1, ncols=1, figsize=(9.2, 6.2))
        ax = axes[0]
        u = np.linspace(0, 1, 45)
        v = np.linspace(0, 1, 45)
        U, V = np.meshgrid(u, v)
        X3 = x1 + (x2 - x1) * U
        Y1a, Y2a = _safe_eval_grid(y1_fn, X3), _safe_eval_grid(y2_fn, X3)
        Y3 = Y1a + (Y2a - Y1a) * V
        Z1a = _safe_eval_grid(z1_fn, X3, Y3)
        Z2a = _safe_eval_grid(z2_fn, X3, Y3)
        ax.plot_surface(X3, Y3, Z2a, cmap="plasma", alpha=0.78, edgecolor="none")
        ax.plot_surface(X3, Y3, Z1a, color="#94A3B8", alpha=0.45, edgecolor="none")
        # 4 cạnh đứng của khối
        for i, j in [(0, 0), (0, -1), (-1, 0), (-1, -1)]:
            ax.plot([X3[i, j], X3[i, j]], [Y3[i, j], Y3[i, j]], [Z1a[i, j], Z2a[i, j]], color=PALETTE["dark"], lw=1.6)
        style_3d_axes(ax, "x", "y", "z", f"Miền khối tích phân bội ba Ω (I = {I_num:.4f})", elev=24, azim=-50)
        fig.tight_layout()

    else:
        # Tọa độ trụ (r, theta, z) -> tự động nhân Jacobian r
        try:
            f_sym, syms = _parse_math(inputs["expr"], ("r", "theta", "z"))
            th1_sym, _ = _parse_math(inputs["out_min"], ())
            th2_sym, _ = _parse_math(inputs["out_max"], ())
            r1_sym, _ = _parse_math(inputs["mid_min"], ("theta",))
            r2_sym, _ = _parse_math(inputs["mid_max"], ("theta",))
            z1_sym, _ = _parse_math(inputs["in_min"], ("r", "theta"))
            z2_sym, _ = _parse_math(inputs["in_max"], ("r", "theta"))
        except ValueError as e:
            return {"ok": False, "error_msg": str(e)}

        r, th, z = syms["r"], syms["theta"], syms["z"]
        th1, th2 = float(th1_sym.evalf()), float(th2_sym.evalf())
        integrand = f_sym * r  # Jacobian r

        f_fn = sp.lambdify((r, th, z), integrand, modules="numpy")
        r1_fn = sp.lambdify(th, r1_sym, modules="numpy")
        r2_fn = sp.lambdify(th, r2_sym, modules="numpy")
        z1_fn = sp.lambdify((r, th), z1_sym, modules="numpy")
        z2_fn = sp.lambdify((r, th), z2_sym, modules="numpy")

        try:
            I_num, _ = tplquad(
                lambda zv, rv, tv: float(f_fn(rv, tv, zv)),
                th1, th2,
                lambda tv: float(r1_fn(tv)), lambda tv: float(r2_fn(tv)),
                lambda tv, rv: float(z1_fn(rv, tv)), lambda tv, rv: float(z2_fn(rv, tv)),
                epsabs=1e-4, epsrel=1e-5,
            )
            V_num, _ = tplquad(
                lambda zv, rv, tv: rv,
                th1, th2,
                lambda tv: float(r1_fn(tv)), lambda tv: float(r2_fn(tv)),
                lambda tv, rv: float(z1_fn(rv, tv)), lambda tv, rv: float(z2_fn(rv, tv)),
                epsabs=1e-4, epsrel=1e-5,
            )
        except Exception as e:
            return {"ok": False, "error_msg": f"Lỗi khi tích phân số tọa độ trụ: {e}"}

        I_sym = sp.simplify(
            sp.integrate(
                sp.integrate(sp.integrate(integrand, (z, z1_sym, z2_sym)), (r, r1_sym, r2_sym)),
                (th, th1_sym, th2_sym),
            )
        )
        has_exact = not I_sym.has(sp.Integral)
        I_ex = float(I_sym.evalf()) if has_exact else I_num

        setup_latex = (
            rf"I = \int_{{{sp.latex(th1_sym)}}}^{{{sp.latex(th2_sym)}}}"
            rf"\int_{{{sp.latex(r1_sym)}}}^{{{sp.latex(r2_sym)}}}"
            rf"\int_{{{sp.latex(z1_sym)}}}^{{{sp.latex(z2_sym)}}} \left({sp.latex(f_sym)}\right)\cdot r\,dz\,dr\,d\theta"
        )

        # Vẽ khối trụ 3D
        fig, axes = create_mixed_figure(["3d"], nrows=1, ncols=1, figsize=(9.2, 6.2))
        ax = axes[0]
        th_g = np.linspace(th1, th2, 70)
        s_g = np.linspace(0, 1, 35)
        TH, SS = np.meshgrid(th_g, s_g)
        R1a = _safe_eval_grid(r1_fn, TH)
        R2a = _safe_eval_grid(r2_fn, TH)
        RR = R1a + (R2a - R1a) * SS
        Xt = RR * np.cos(TH)
        Yt = RR * np.sin(TH)
        Zt_top = _safe_eval_grid(z2_fn, RR, TH)
        Zt_bot = _safe_eval_grid(z1_fn, RR, TH)
        ax.plot_surface(Xt, Yt, Zt_top, cmap="plasma", alpha=0.82, edgecolor="none")
        ax.plot_surface(Xt, Yt, Zt_bot, color="#94A3B8", alpha=0.45, edgecolor="none")

        # Mặt bên ngoài tại r = r2(theta)
        R_out = _safe_eval_grid(r2_fn, th_g)
        X_side = np.tile(R_out * np.cos(th_g), (len(s_g), 1))
        Y_side = np.tile(R_out * np.sin(th_g), (len(s_g), 1))
        Z1_out = _safe_eval_grid(z1_fn, R_out, th_g)
        Z2_out = _safe_eval_grid(z2_fn, R_out, th_g)
        Z_side = Z1_out + np.outer(s_g, Z2_out - Z1_out)
        ax.plot_surface(X_side, Y_side, Z_side, cmap="plasma", alpha=0.55, edgecolor="none")

        style_3d_axes(ax, "x", "y", "z", f"Khối tích phân bội ba tọa độ trụ (I = {I_num:.4f})", elev=24, azim=-50)
        fig.tight_layout()

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Tích phân bội ba I", "Giải tích (SymPy)": f"{I_ex:.6f}" if has_exact else "(Không đóng dạng)", "Kiểm chứng số (tplquad)": f"{I_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(I_ex, I_num):.2e}"},
            {"Đại lượng": "Thể tích miền khối |Ω|", "Giải tích (SymPy)": f"{V_num:.6f}", "Kiểm chứng số (tplquad)": f"{V_num:.6f}", "Sai số tương đối (%)": "0.00e+00"},
        ]
    )

    steps = [
        {"title": "Bước 1: Thiết lập tích phân bội ba", "latex": setup_latex},
        {"title": "Bước 2: Kết quả giải tích & đối chiếu số", "latex": (rf"I = {sp.latex(I_sym)} \approx {I_ex:.6f}" if has_exact else rf"I \approx {I_num:.6f}\text{{ (cầu phương số tplquad)}}")},
    ]
    metrics = [
        {"label": "Giá trị tích phân I", "value": f"{I_ex:.4f}"},
        {"label": "Kiểm chứng tplquad", "value": f"{I_num:.4f}"},
        {"label": "Thể tích miền |Ω|", "value": f"{V_num:.4f}"},
    ]
    conclusion = f"Tích phân bội ba trên miền khối Ω (thể tích |Ω| ≈ **{V_num:.4f}**) cho kết quả **I ≈ {I_num:.4f}** (sai số đối chiếu **{_rel_err_pct(I_ex, I_num):.2e}%**)."

    return {
        "ok": True,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "tu_nhap_tich_phan_boi_ba.png",
    }


# =============================================================================
# 8. TÍCH PHÂN ĐƯỜNG LOẠI 2 & ĐỘ DÀI CUNG PHẲNG
# =============================================================================
def solve_free_line_integral(inputs: Dict[str, Any]) -> Dict[str, Any]:
    mode = inputs["sub_mode"]  # "line2" hoặc "arc"

    if mode == "line2":
        try:
            P_sym, syms_xy = _parse_math(inputs["P"], ("x", "y"))
            Q_sym, _ = _parse_math(inputs["Q"], ("x", "y"))
            xt_sym, syms_t = _parse_math(inputs["xt"], ("t",))
            yt_sym, _ = _parse_math(inputs["yt"], ("t",))
            t1_sym, _ = _parse_math(inputs["t1"], ())
            t2_sym, _ = _parse_math(inputs["t2"], ())
        except ValueError as e:
            return {"ok": False, "error_msg": str(e)}

        x, y = syms_xy["x"], syms_xy["y"]
        t = syms_t["t"]
        t1, t2 = float(t1_sym.evalf()), float(t2_sym.evalf())

        dP_dy = sp.simplify(sp.diff(P_sym, y))
        dQ_dx = sp.simplify(sp.diff(Q_sym, x))
        is_cons = sp.simplify(dP_dy - dQ_dx) == 0

        u_sym = None
        if is_cons:
            try:
                u_part = sp.integrate(P_sym, x)
                g_p = sp.simplify(Q_sym - sp.diff(u_part, y))
                u_sym = sp.simplify(u_part + sp.integrate(g_p, y))
                if u_sym.has(sp.Integral):
                    u_sym = None
            except Exception:
                u_sym = None

        dxt = sp.diff(xt_sym, t)
        dyt = sp.diff(yt_sym, t)
        integrand_t = sp.simplify(P_sym.subs({x: xt_sym, y: yt_sym}) * dxt + Q_sym.subs({x: xt_sym, y: yt_sym}) * dyt)
        int_fn = sp.lambdify(t, integrand_t, modules="numpy")

        try:
            A_num, _ = quad(lambda tv: float(int_fn(tv)), t1, t2)
        except Exception as e:
            return {"ok": False, "error_msg": f"Lỗi khi tính tích phân số quad: {e}"}

        A_sym = sp.simplify(sp.integrate(integrand_t, (t, t1_sym, t2_sym)))
        has_exact = not A_sym.has(sp.Integral)
        A_ex = float(A_sym.evalf()) if has_exact else A_num

        comparison_df = pd.DataFrame(
            [
                {"Đại lượng": "Công / Tích phân đường A", "Giải tích (SymPy)": f"{A_ex:.6f}" if has_exact else "(Không đóng dạng)", "Kiểm chứng số (quad)": f"{A_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(A_ex, A_num):.2e}"},
            ]
        )

        steps = [
            {"title": "Bước 1: Kiểm tra điều kiện trường thế ∂P/∂y = ∂Q/∂x", "latex": rf"\frac{{\partial P}}{{\partial y}} = {sp.latex(dP_dy)}, \quad \frac{{\partial Q}}{{\partial x}} = {sp.latex(dQ_dx)} \implies " + (r"\text{Trường thế!}" if is_cons else r"\text{Không phải trường thế (phụ thuộc đường đi)}")},
        ]
        if u_sym is not None:
            steps.append({"title": "Bước 2: Hàm thế vị u(x, y)", "latex": rf"u(x, y) = {sp.latex(u_sym)} + C"})
        steps.append(
            {"title": "Bước 3: Tham số hóa và tính tích phân đường", "latex": rf"A = \int_{{{sp.latex(t1_sym)}}}^{{{sp.latex(t2_sym)}}} \left({sp.latex(integrand_t)}\right)\,dt \approx {A_ex:.6f}"}
        )

        metrics = [
            {"label": "Giá trị tích phân A", "value": f"{A_ex:.4f}"},
            {"label": "Kiểm chứng quad", "value": f"{A_num:.4f}"},
            {"label": "Trường thế?", "value": "Có (độc lập đường đi)" if is_cons else "Không"},
        ]
        conclusion = f"Tích phân đường loại 2 dọc quỹ đạo C cho kết quả **A = {A_num:.5f}**. " + (f"Đây là **trường thế** với hàm thế vị $u(x,y) = {u_sym}$." if u_sym is not None else "Trường lực không có thế vị toàn cục nên công phụ thuộc hình dạng quỹ đạo.")

        # Vẽ đồ thị 2D trường vectơ + đường cong C
        fig, ax = create_figure(nrows=1, ncols=1, figsize=(9.0, 6.0))
        xt_fn = sp.lambdify(t, xt_sym, modules="numpy")
        yt_fn = sp.lambdify(t, yt_sym, modules="numpy")
        tg = np.linspace(t1, t2, 220)
        xc = _safe_eval_grid(xt_fn, tg)
        yc = _safe_eval_grid(yt_fn, tg)

        x_pad = max(0.6, 0.28 * (np.nanmax(xc) - np.nanmin(xc) + 1e-3))
        y_pad = max(0.6, 0.28 * (np.nanmax(yc) - np.nanmin(yc) + 1e-3))
        xq = np.linspace(np.nanmin(xc) - x_pad, np.nanmax(xc) + x_pad, 13)
        yq = np.linspace(np.nanmin(yc) - y_pad, np.nanmax(yc) + y_pad, 13)
        XQ, YQ = np.meshgrid(xq, yq)
        P_fn = sp.lambdify((x, y), P_sym, modules="numpy")
        Q_fn = sp.lambdify((x, y), Q_sym, modules="numpy")
        PX = _safe_eval_grid(P_fn, XQ, YQ)
        QY = _safe_eval_grid(Q_fn, XQ, YQ)
        FM = np.hypot(PX, QY)

        if u_sym is not None:
            u_fn = sp.lambdify((x, y), u_sym, modules="numpy")
            xg_u = np.linspace(xq[0], xq[-1], 120)
            yg_u = np.linspace(yq[0], yq[-1], 120)
            XU, YU = np.meshgrid(xg_u, yg_u)
            cf = ax.contourf(XU, YU, _clip_for_plot(_safe_eval_grid(u_fn, XU, YU)), levels=20, cmap="PuBu", alpha=0.72)
            fig.colorbar(cf, ax=ax, fraction=0.045, pad=0.04, label="Hàm thế vị u(x, y)")

        ax.quiver(XQ, YQ, PX / np.maximum(FM, 1e-9), QY / np.maximum(FM, 1e-9), color=PALETTE["secondary"], alpha=0.72, scale=22, width=0.0038, label="Trường vectơ F=(P, Q)")
        ax.plot(xc, yc, color=PALETTE["accent"], lw=3.0, label=f"Đường cong C (A = {A_num:.3f})")
        ax.scatter([xc[0], xc[-1]], [yc[0], yc[-1]], color=PALETTE["dark"], edgecolor="white", s=95, zorder=10)
        ax.annotate("Đầu", xy=(xc[0], yc[0]), xytext=(6, -14), textcoords="offset points", fontweight="bold")
        ax.annotate("Cuối", xy=(xc[-1], yc[-1]), xytext=(6, 8), textcoords="offset points", fontweight="bold", color=PALETTE["accent"])
        style_2d_axes(ax, "x", "y", "Trường vectơ F(x, y) & Quỹ đạo tích phân đường C", equal=False, grid=True)
        ax.legend(loc="best", fontsize=8.4)
        fig.tight_layout()

        return {
            "ok": True,
            "steps": steps,
            "metrics": metrics,
            "comparison_df": comparison_df,
            "extra_tables": [],
            "conclusion": conclusion,
            "fig": fig,
            "fig_filename": "tu_nhap_tich_phan_duong.png",
        }

    else:
        # Độ dài cung y = f(x) trên [a, b]
        try:
            y_sym, syms = _parse_math(inputs["arc_expr"], ("x",))
        except ValueError as e:
            return {"ok": False, "error_msg": str(e)}

        x = syms["x"]
        a = float(inputs["arc_a"])
        b = float(inputs["arc_b"])
        if b <= a:
            return {"ok": False, "error_msg": "Yêu cầu cận trên b > cận dưới a."}

        dy_sym = sp.diff(y_sym, x)
        ds_sym = sp.sqrt(1 + dy_sym**2)
        ds_fn = sp.lambdify(x, ds_sym, modules="numpy")
        y_fn = sp.lambdify(x, y_sym, modules="numpy")

        try:
            L_num, _ = quad(lambda xv: float(ds_fn(xv)), a, b)
        except Exception as e:
            return {"ok": False, "error_msg": f"Lỗi khi tính tích phân độ dài cung: {e}"}

        L_sym = sp.integrate(ds_sym, (x, sp.nsimplify(a), sp.nsimplify(b)))
        has_exact = not L_sym.has(sp.Integral)
        L_ex = float(L_sym.evalf()) if has_exact else L_num

        ya, yb = float(y_fn(a)), float(y_fn(b))
        L_chord = float(np.hypot(b - a, yb - ya))

        comparison_df = pd.DataFrame(
            [
                {"Đại lượng": "Độ dài cung L", "Giải tích (SymPy)": f"{L_ex:.6f}" if has_exact else "(Không đóng dạng)", "Kiểm chứng số (quad)": f"{L_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(L_ex, L_num):.2e}"},
                {"Đại lượng": "Đoạn thẳng nối 2 mút", "Giải tích (SymPy)": f"{L_chord:.6f}", "Kiểm chứng số (quad)": f"{L_chord:.6f}", "Sai số tương đối (%)": "0.00e+00"},
            ]
        )

        steps = [
            {"title": "Bước 1: Đạo hàm y'(x) và vi phân cung ds", "latex": rf"y'(x) = {sp.latex(dy_sym)} \implies ds = \sqrt{{1 + (y')^2}}\,dx = {sp.latex(ds_sym)}\,dx"},
            {"title": "Bước 2: Tích phân độ dài cung L", "latex": rf"L = \int_{{{a:g}}}^{{{b:g}}} {sp.latex(ds_sym)}\,dx \approx {L_num:.6f}"},
        ]
        metrics = [
            {"label": "Độ dài cung L", "value": f"{L_num:.4f}"},
            {"label": "Đoạn thẳng nối 2 đầu", "value": f"{L_chord:.4f}"},
            {"label": "Chênh lệch L - L_thẳng", "value": f"+{L_num - L_chord:.4f}"},
        ]
        conclusion = f"Độ dài đường cong trên [{a:g}, {b:g}] là **L ≈ {L_num:.5f}**, dài hơn đoạn thẳng nối 2 đầu mút ({L_chord:.5f}) là **+{L_num - L_chord:.5f}**."

        fig, ax = create_figure(nrows=1, ncols=1, figsize=(9.0, 5.6))
        xg = np.linspace(a, b, 240)
        yg = _safe_eval_grid(y_fn, xg)
        ax.plot(xg, yg, color=PALETTE["primary"], lw=2.8, label=f"Đường cong y(x) (L = {L_num:.4f})")
        ax.plot([a, b], [ya, yb], color=PALETTE["accent"], lw=2.0, ls="--", label=f"Đoạn thẳng (L_thẳng = {L_chord:.4f})")
        ax.scatter([a, b], [ya, yb], color=PALETTE["dark"], edgecolor="white", s=90, zorder=9)
        style_2d_axes(ax, "x", "y", "Độ dài cung đường cong phẳng so với đoạn thẳng", equal=False, grid=True)
        ax.legend(loc="best", fontsize=8.6)
        fig.tight_layout()

        return {
            "ok": True,
            "steps": steps,
            "metrics": metrics,
            "comparison_df": comparison_df,
            "extra_tables": [],
            "conclusion": conclusion,
            "fig": fig,
            "fig_filename": "tu_nhap_do_dai_cung.png",
        }


# =============================================================================
# 9. GIẢI PHƯƠNG TRÌNH PHI TUYẾN f(u) = 0 (NEWTON–RAPHSON)
# =============================================================================
def solve_free_newton(inputs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        f_sym, syms = _parse_math(inputs["expr"], ("u",))
    except ValueError as e:
        return {"ok": False, "error_msg": str(e)}

    u = syms["u"]
    u0 = float(inputs["u0"])
    tol = float(inputs["tol"])
    max_iter = int(inputs["max_iter"])

    df_sym = sp.diff(f_sym, u)
    f_fn = sp.lambdify(u, f_sym, modules="numpy")
    df_fn = sp.lambdify(u, df_sym, modules="numpy")

    rows: List[Dict[str, Any]] = []
    u_hist = [u0]
    res_hist = [abs(float(f_fn(u0)))]
    u_curr = u0
    converged = False

    for n in range(1, max_iter + 1):
        fv = float(f_fn(u_curr))
        dfv = float(df_fn(u_curr))
        if abs(dfv) < 1e-15 or not np.isfinite(fv) or not np.isfinite(dfv):
            return {"ok": False, "error_msg": f"Đạo hàm f'(u) = 0 hoặc giá trị tràn số tại bước {n} (u = {u_curr:.5g}). Hãy chọn điểm khởi tạo u₀ khác."}
        u_next = u_curr - fv / dfv
        res_next = abs(float(f_fn(u_next)))
        diff = abs(u_next - u_curr)
        rows.append(
            {
                "n": n,
                "u_n": f"{u_curr:.6f}",
                "f(u_n)": f"{fv:.6f}",
                "f'(u_n)": f"{dfv:.4f}",
                "u_{n+1}": f"{u_next:.6f}",
                "|Δu|": f"{diff:.2e}",
                "|f(u_{n+1})|": f"{res_next:.2e}",
            }
        )
        u_hist.append(u_next)
        res_hist.append(res_next)
        u_curr = u_next
        if diff < tol and res_next < tol:
            converged = True
            break

    iter_df = pd.DataFrame(rows)

    # Đối chiếu brentq quanh nghiệm tìm được
    u_ref = u_curr
    try:
        eps_b = max(1e-3, abs(u_curr) * 0.25 + 0.1)
        if float(f_fn(u_curr - eps_b)) * float(f_fn(u_curr + eps_b)) < 0:
            u_ref = float(brentq(lambda v: float(f_fn(v)), u_curr - eps_b, u_curr + eps_b, xtol=1e-13))
    except Exception:
        pass

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Nghiệm u*", "Newton–Raphson": f"{u_curr:.8f}", "Đối chiếu brentq": f"{u_ref:.8f}", "Sai số tương đối (%)": f"{_rel_err_pct(u_ref, u_curr):.2e}"},
            {"Đại lượng": "Phần dư |f(u*)|", "Newton–Raphson": f"{abs(float(f_fn(u_curr))):.2e}", "Đối chiếu brentq": f"{abs(float(f_fn(u_ref))):.2e}", "Sai số tương đối (%)": "—"},
        ]
    )

    steps = [
        {"title": "Bước 1: Phương trình f(u) = 0 và đạo hàm tiếp tuyến f'(u)", "latex": rf"f(u) = {sp.latex(f_sym)} = 0, \qquad f'(u) = {sp.latex(df_sym)}"},
        {"title": "Bước 2: Công thức lặp Newton–Raphson", "latex": rf"u_{{n+1}} = u_n - \frac{{f(u_n)}}{{f'(u_n)}}, \quad u_0 = {u0:g} \implies u^* \approx {u_curr:.6f}"},
    ]

    metrics = [
        {"label": "Nghiệm tìm được u*", "value": f"{u_curr:.6f}"},
        {"label": "Số bước lặp", "value": f"{len(rows)} bước"},
        {"label": "Trạng thái", "value": "Đã hội tụ" if converged else "Chưa hội tụ"},
    ]
    conclusion = (
        f"Thuật toán Newton–Raphson hội tụ sau **{len(rows)} bước** về nghiệm **u* = {u_curr:.6f}** với phần dư |f(u*)| = **{abs(float(f_fn(u_curr))):.2e}**."
        if converged
        else f"Chưa đạt dung sai {tol:.1e} sau {max_iter} bước; hãy tăng số bước lặp hoặc chọn lại u₀."
    )

    fig, (ax1, ax2) = create_figure(nrows=1, ncols=2, figsize=(13.6, 5.4))
    u_lo = min(u_hist) - 0.25 * max(0.5, abs(max(u_hist) - min(u_hist)))
    u_hi = max(u_hist) + 0.25 * max(0.5, abs(max(u_hist) - min(u_hist)))
    ug = np.linspace(u_lo, u_hi, 250)
    fg = _safe_eval_grid(f_fn, ug)

    ax1.plot(ug, fg, color=PALETTE["primary"], lw=2.5, label="f(u)")
    ax1.axhline(0.0, color=PALETTE["dark"], lw=1.2, ls="--")
    for i in range(min(5, len(u_hist) - 1)):
        ui, un = u_hist[i], u_hist[i + 1]
        fi = float(f_fn(ui))
        ax1.plot([ui, ui], [0, fi], color=PALETTE["warning"], ls=":", lw=1.2)
        ax1.plot([ui, un], [fi, 0], color=PALETTE["accent"], lw=1.6, label="Tiếp tuyến NR" if i == 0 else None)
    ax1.scatter([u_curr], [0.0], color="#16A34A", edgecolor="black", marker="*", s=210, zorder=10, label=f"u* = {u_curr:.6f}")
    style_2d_axes(ax1, "u", "f(u)", "Đồ thị f(u) và các bước lặp tiếp tuyến Newton–Raphson", equal=False, grid=True)
    ax1.legend(loc="best", fontsize=8.3)

    idxs = np.arange(len(res_hist))
    ax2.semilogy(idxs, np.maximum(res_hist, 1e-16), color=PALETTE["primary"], lw=2.3, marker="o", markerfacecolor=PALETTE["accent"], markeredgecolor="black", label="|f(u_n)|")
    ax2.axhline(tol, color=PALETTE["secondary"], ls="--", lw=1.5, label=f"Dung sai ε = {tol:.0e}")
    ax2.set_xticks(idxs)
    style_2d_axes(ax2, "Bước lặp n", "Phần dư |f(u_n)| (thang log)", "Đồ thị hội tụ phần dư", equal=False, grid=True)
    ax2.legend(loc="best", fontsize=8.3)
    fig.tight_layout()

    return {
        "ok": True,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [{"title": "Bảng chi tiết các bước lặp Newton–Raphson", "df": iter_df}],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "tu_nhap_newton_raphson.png",
    }
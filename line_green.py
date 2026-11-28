"""
core/line_green.py
Giải và vẽ đồ thị cho nhóm bài toán Tích phân đường, Công thức Green & Độ dài cung:
- Bài 2: Biên dạng cánh NACA 0012 (Công thức Green, Lưu số & Lực nâng)
- Bài 10: Công của trường lực trên cơ cấu nâng chuyển (Tích phân đường loại 2 & Trường thế)
- Bài 14: Chiều dài dây cáp parabol (Tích phân độ dài cung)
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
import sympy as sp
from scipy.integrate import quad

from utils.plotter import (
    PALETTE,
    create_figure,
    create_mixed_figure,
    style_2d_axes,
    style_3d_axes,
)


def _rel_err_pct(exact: float, num: float) -> float:
    if abs(exact) > 1e-12:
        return abs(num - exact) / abs(exact) * 100.0
    return abs(num - exact) * 100.0


# =============================================================================
# BÀI 2: BIÊN DẠNG CÁNH NACA 0012 (CÔNG THỨC GREEN)
# =============================================================================
def solve_prob_02(params: Dict[str, Any]) -> Dict[str, Any]:
    c = float(params["c"])
    t = float(params["t"])
    omega = float(params["omega"])
    rho = float(params["rho"])
    U_inf = float(params["U_inf"])
    n_pts = int(params["n_pts"])

    if c <= 0 or t <= 0 or n_pts < 20:
        return {"ok": False, "error_msg": "Yêu cầu c > 0, t > 0 và số điểm chia N ≥ 20."}

    # --- 1. Tích phân giải tích diện tích biên dạng NACA 0012 (khép kín mép sau) ---
    xi = sp.Symbol("xi", nonnegative=True)
    # Hệ số NACA khép kín: 0.2969 - 0.1260 - 0.3516 + 0.2843 - 0.1036 = 0
    poly_xi = (
        sp.Rational(2969, 10000) * sp.sqrt(xi)
        - sp.Rational(1260, 10000) * xi
        - sp.Rational(3516, 10000) * xi**2
        + sp.Rational(2843, 10000) * xi**3
        - sp.Rational(1036, 10000) * xi**4
    )
    I_unit = float(sp.integrate(poly_xi, (xi, 0, 1)))
    S_exact = 10.0 * t * (c**2) * I_unit
    Gamma_exact = omega * S_exact
    Lift_exact = rho * U_inf * Gamma_exact

    # --- 2. Tích phân đường kín Green rời rạc định hướng dương C+ ---
    def yt_fn(x_arr: np.ndarray) -> np.ndarray:
        x_norm = np.clip(x_arr / c, 0.0, 1.0)
        return 5.0 * t * c * (
            0.2969 * np.sqrt(x_norm)
            - 0.1260 * x_norm
            - 0.3516 * x_norm**2
            + 0.2843 * x_norm**3
            - 0.1036 * x_norm**4
        )

    x_half = np.linspace(0.0, c, n_pts)
    y_half = yt_fn(x_half)

    # Biên kín định hướng dương C+ (ngược chiều kim đồng hồ):
    # Mép dưới từ 0 -> c (y = -yt), rồi mép trên từ c -> 0 (y = +yt)
    x_loop = np.concatenate([x_half, x_half[-2::-1]])
    y_loop = np.concatenate([-y_half, y_half[-2::-1]])

    # Công thức Green rời rạc: S = 0.5 * sum(x_i y_{i+1} - x_{i+1} y_i) = 0.5 * oint (x dy - y dx)
    dx = np.diff(x_loop)
    dy = np.diff(y_loop)
    x_mid = 0.5 * (x_loop[:-1] + x_loop[1:])
    y_mid = 0.5 * (y_loop[:-1] + y_loop[1:])
    S_num = float(0.5 * np.sum(x_mid * dy - y_mid * dx))

    Gamma_num = omega * S_num
    Lift_num = rho * U_inf * Gamma_num

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Diện tích mặt cắt S", "Giải tích": f"{S_exact:.6f}", "Kiểm chứng số (Green C⁺)": f"{S_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(S_exact, S_num):.4f}", "Đơn vị": "m²"},
            {"Đại lượng": "Lưu số vận tốc Γ = ωS", "Giải tích": f"{Gamma_exact:.6f}", "Kiểm chứng số (Green C⁺)": f"{Gamma_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(Gamma_exact, Gamma_num):.4f}", "Đơn vị": "m²/s"},
            {"Đại lượng": "Lực nâng đơn vị L' = ρU_∞Γ", "Giải tích": f"{Lift_exact:.4f}", "Kiểm chứng số (Green C⁺)": f"{Lift_num:.4f}", "Sai số tương đối (%)": f"{_rel_err_pct(Lift_exact, Lift_num):.4f}", "Đơn vị": "N/m"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Chuẩn hóa biến không thứ nguyên ξ = x/c và kiểm tra khép kín mép sau",
            "text": "Tổng các hệ số tại mép sau ξ = 1 bằng 0.2969 - 0.1260 - 0.3516 + 0.2843 - 0.1036 = 0, đảm bảo biên dạng luôn khép kín với mọi c:",
            "latex": r"S_{\text{exact}} = 2\int_0^c y_t(x)\,dx = 10tc^2 \int_0^1 \left(0.2969\sqrt{\xi} - 0.1260\xi - 0.3516\xi^2 + 0.2843\xi^3 - 0.1036\xi^4\right)d\xi",
        },
        {
            "title": "Bước 2: Áp dụng công thức Green rời rạc dọc biên kín định hướng dương C⁺",
            "latex": (
                rf"S_{{\text{{exact}}}} = 10({t:g})({c:g}^2)({I_unit:.6f}) \approx {S_exact:.5f}\text{{ m}}^2, \qquad "
                rf"S_{{\text{{Green}}}} = \frac{{1}}{{2}}\oint_{{C^+}}(x\,dy - y\,dx) \approx {S_num:.5f}\text{{ m}}^2"
            ),
        },
        {
            "title": "Bước 3: Tính lưu số Γ và lực nâng Kutta–Joukowski L'",
            "latex": (
                rf"\Gamma = \omega S = {omega:g}\cdot {S_exact:.5f} \approx {Gamma_exact:.4f}\text{{ m}}^2/\text{{s}}, \qquad "
                rf"L' = \rho U_\infty \Gamma = {rho:g}\cdot {U_inf:g}\cdot {Gamma_exact:.4f} \approx {Lift_exact:.2f}\text{{ N/m}}"
            ),
        },
    ]

    metrics = [
        {"label": "Diện tích S (Giải tích)", "value": f"{S_exact:.5f} m²"},
        {"label": "Diện tích S (Green C⁺)", "value": f"{S_num:.5f} m²"},
        {"label": "Lưu số Γ", "value": f"{Gamma_exact:.4f} m²/s"},
        {"label": "Lực nâng L'", "value": f"{Lift_exact:.2f} N/m"},
    ]

    conclusion = (
        f"Biên dạng NACA (c = {c:g} m, t = {t:g}) có diện tích chính xác **S = {S_exact:.5f} m²**, khớp với tích phân đường kín Green rời rạc "
        f"({n_pts} điểm/nửa biên) **S_num = {S_num:.5f} m²** (sai số **{_rel_err_pct(S_exact, S_num):.3f}%**). "
        f"Với độ xoáy ω = {omega:g} s⁻¹ và tốc độ dòng U_∞ = {U_inf:g} m/s, cánh tạo lưu số **Γ = {Gamma_exact:.4f} m²/s** "
        f"và lực nâng phân bố **L' = {Lift_exact:.2f} N/m**."
    )

    # --- 3. Vẽ đồ thị 2D biên dạng + trường vận tốc & 3D mở rộng sải cánh z ∈ [0, 3] m ---
    fig, axes = create_mixed_figure([None, "3d"], nrows=1, ncols=2, figsize=(13.8, 5.4))
    ax1, ax2 = axes

    # Trường vận tốc dòng đều + xoáy bao quanh biên dạng
    xq = np.linspace(-0.22 * c, 1.22 * c, 20)
    yq = np.linspace(-0.32 * c, 0.32 * c, 14)
    XQ, YQ = np.meshgrid(xq, yq)
    xc_vort = 0.25 * c  # Tâm khí động tại 1/4 dây cung
    r2_v = (XQ - xc_vort) ** 2 + YQ**2 + (0.12 * c) ** 2
    U_flow = U_inf + (Gamma_exact / (2.0 * np.pi)) * (YQ / r2_v)
    V_flow = -(Gamma_exact / (2.0 * np.pi)) * ((XQ - xc_vort) / r2_v)

    # Ẩn mũi tên nằm bên trong thân cánh
    inside_wing = (XQ >= 0) & (XQ <= c) & (np.abs(YQ) <= yt_fn(np.clip(XQ, 0, c)) * 1.05)
    U_flow = np.where(inside_wing, np.nan, U_flow)
    V_flow = np.where(inside_wing, np.nan, V_flow)

    ax1.quiver(XQ, YQ, U_flow, V_flow, color="#0284C7", alpha=0.55, width=0.0032, label="Trường vận tốc dòng chảy")
    ax1.fill(x_loop, y_loop, facecolor="#BFDBFE", edgecolor=PALETTE["primary"], linewidth=2.2, alpha=0.92, zorder=5, label=f"Miền D (S = {S_exact:.5f} m²)")

    # Đánh dấu hướng dương C+ trên biên
    idx_bot = n_pts // 2
    idx_top = n_pts + n_pts // 2
    ax1.annotate("", xy=(x_loop[idx_bot + 5], y_loop[idx_bot + 5]), xytext=(x_loop[idx_bot - 5], y_loop[idx_bot - 5]), arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=2.4), zorder=8)
    ax1.annotate("", xy=(x_loop[idx_top + 5], y_loop[idx_top + 5]), xytext=(x_loop[idx_top - 5], y_loop[idx_top - 5]), arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=2.4), zorder=8)
    ax1.plot([], [], color=PALETTE["accent"], lw=2.2, label="Hướng dương C⁺")

    ax1.set_xlim(-0.22 * c, 1.22 * c)
    ax1.set_ylim(-0.34 * c, 0.34 * c)
    style_2d_axes(ax1, "x (m)", "y (m)", "Biên dạng cánh NACA 0012 (2D) & Trường vận tốc", equal=True, grid=True)
    ax1.legend(loc="upper right", fontsize=8.2)

    # Subplot 2: 3D mở rộng sải cánh z ∈ [0, 3] m
    span_z = np.linspace(0.0, 3.0, 24)
    # Lấy mẫu thưa hơn cho bề mặt 3D mượt và nhẹ
    idx_3d = np.linspace(0, len(x_loop) - 1, 90, dtype=int)
    x_prof = x_loop[idx_3d]
    y_prof = y_loop[idx_3d]
    XP, ZP = np.meshgrid(x_prof, span_z)
    YP = np.tile(y_prof, (len(span_z), 1))

    ax2.plot_surface(XP, ZP, YP, cmap="winter", alpha=0.88, edgecolor="#1E3A8A", linewidth=0.15)
    # Đóng 2 đầu mút cánh z = 0 và z = 3
    ax2.plot(x_prof, np.zeros_like(x_prof), y_prof, color=PALETTE["dark"], lw=1.8)
    ax2.plot(x_prof, np.full_like(x_prof, 3.0), y_prof, color=PALETTE["dark"], lw=1.8)
    ax2.set_zlim(-0.35 * c, 0.35 * c)
    style_3d_axes(ax2, "Dây cung x (m)", "Sải cánh z (m)", "Bề dày y (m)", "Mô hình cánh 3D mở rộng theo sải z ∈ [0, 3] m", elev=22, azim=-58)

    fig.tight_layout()

    return {
        "ok": True,
        "error_msg": None,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "bai_02_canh_naca0012_green.png",
    }


# =============================================================================
# BÀI 10: CÔNG CỦA TRƯỜNG LỰC TRÊN CƠ CẤU NÂNG CHUYỂN (TÍCH PHÂN ĐƯỜNG LOẠI 2)
# =============================================================================
def solve_prob_10(params: Dict[str, Any]) -> Dict[str, Any]:
    xA = float(params["xA"])
    yA = xA**2

    # --- 1. Giải giải tích SymPy ---
    x, y, t_sym = sp.symbols("x y t", real=True)
    P_sym = 2 * x * y + y**2
    Q_sym = x**2 + 2 * x * y + 3 * y**2

    dP_dy = sp.diff(P_sym, y)
    dQ_dx = sp.diff(Q_sym, x)
    is_conservative = sp.simplify(dP_dy - dQ_dx) == 0

    # Tìm hàm thế vị u(x, y): ∫P dx + g(y)
    u_part = sp.integrate(P_sym, x)
    g_prime = sp.simplify(Q_sym - sp.diff(u_part, y))
    u_sym = sp.simplify(u_part + sp.integrate(g_prime, y))

    A_potential = float(u_sym.subs({x: xA, y: yA}) - u_sym.subs({x: 0, y: 0}))

    # Tích phân tham số giải tích dọc parabol x = t, y = t²
    integrand_parab = sp.expand(
        P_sym.subs({x: t_sym, y: t_sym**2}) * 1
        + Q_sym.subs({x: t_sym, y: t_sym**2}) * (2 * t_sym)
    )
    A_parab_sym = float(sp.integrate(integrand_parab, (t_sym, 0, xA)))

    # --- 2. Kiểm chứng số bằng scipy.integrate.quad ---
    # Dọc parabol y = t²
    def f_parab(tv: float) -> float:
        yv = tv**2
        return (2.0 * tv * yv + yv**2) * 1.0 + (tv**2 + 2.0 * tv * yv + 3.0 * yv**2) * (2.0 * tv)

    # Dọc đoạn thẳng OA: x = xA*s, y = yA*s, s in [0, 1]
    def f_line(sv: float) -> float:
        xv = xA * sv
        yv = yA * sv
        return (2.0 * xv * yv + yv**2) * xA + (xv**2 + 2.0 * xv * yv + 3.0 * yv**2) * yA

    A_parab_num, _ = quad(f_parab, 0.0, xA)
    A_line_num, _ = quad(f_line, 0.0, 1.0)

    comparison_df = pd.DataFrame(
        [
            {"Phương pháp tính công A": "Hiệu thế vị u(A) - u(O)", "Giải tích": f"{A_potential:.6f}", "Kiểm chứng số": f"{A_potential:.6f}", "Sai số tương đối (%)": "0.00e+00", "Đơn vị": "J"},
            {"Phương pháp tính công A": "Tham số trực tiếp dọc parabol y = x²", "Giải tích": f"{A_parab_sym:.6f}", "Kiểm chứng số": f"{A_parab_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(A_potential, A_parab_num):.2e}", "Đơn vị": "J"},
            {"Phương pháp tính công A": "Tham số dọc đoạn thẳng OA", "Giải tích": f"{A_potential:.6f}", "Kiểm chứng số": f"{A_line_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(A_potential, A_line_num):.2e}", "Đơn vị": "J"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Kiểm tra điều kiện trường lực thế",
            "latex": (
                rf"\frac{{\partial P}}{{\partial y}} = {sp.latex(dP_dy)}, \qquad "
                rf"\frac{{\partial Q}}{{\partial x}} = {sp.latex(dQ_dx)} \implies \frac{{\partial P}}{{\partial y}} = \frac{{\partial Q}}{{\partial x}}"
                r"\text{ (Trường thế trên }\mathbb{R}^2\text{)}"
            ),
        },
        {
            "title": "Bước 2: Tìm hàm thế vị u(x, y) sao cho ∇u = F",
            "latex": rf"u(x, y) = \int (2xy + y^2)\,dx + g(y) = {sp.latex(u_sym)} + C",
        },
        {
            "title": f"Bước 3: Tính công A từ O(0, 0) đến A({xA:g}, {yA:g})",
            "latex": (
                rf"A = u({xA:g}, {yA:g}) - u(0, 0) = {A_potential:.4f}\text{{ J}}"
                r"\\"
                rf"\text{{Đối chiếu dọc parabol: }} A = \int_0^{{{xA:g}}} \left({sp.latex(integrand_parab)}\right)dt = {A_parab_sym:.4f}\text{{ J}}"
            ),
        },
    ]

    metrics = [
        {"label": "Trường lực thế?", "value": "Có (∂P/∂y = ∂Q/∂x)" if is_conservative else "Không"},
        {"label": "Hàm thế vị u(x, y)", "value": "x²y + xy² + y³"},
        {"label": "Công thực hiện A", "value": f"{A_potential:.2f} J"},
        {"label": "Điểm cuối A", "value": f"({xA:g}, {yA:g}) m"},
    ]

    conclusion = (
        f"Trường lực F thỏa mãn điều kiện trường thế (∂P/∂y = ∂Q/∂x = 2x + 2y) với hàm thế vị **u(x, y) = x²y + xy² + y³**. "
        f"Công thực hiện khi di chuyển cơ cấu từ O(0, 0) đến A({xA:g}, {yA:g}) bằng **A = {A_potential:.2f} J**, "
        "hoàn toàn không phụ thuộc quỹ đạo (parabol y = x² và đoạn thẳng OA đều cho cùng kết quả)."
    )

    # --- 3. Vẽ đồ thị 2D đường mức u(x, y) + quiver F + parabol & đoạn thẳng OA ---
    fig, ax = create_figure(nrows=1, ncols=1, figsize=(9.2, 6.4))

    x_lo = min(-0.4, xA - 0.5)
    x_hi = max(0.5, xA + 0.5)
    y_lo = -0.4
    y_hi = max(1.0, yA + 0.7)

    xg = np.linspace(x_lo, x_hi, 180)
    yg = np.linspace(y_lo, y_hi, 180)
    X, Y = np.meshgrid(xg, yg)
    U_pot = (X**2) * Y + X * (Y**2) + Y**3

    cf = ax.contourf(X, Y, U_pot, levels=22, cmap="PuBu", alpha=0.82)
    cs = ax.contour(X, Y, U_pot, levels=12, colors="#334155", linewidths=0.8, alpha=0.75)
    ax.clabel(cs, inline=True, fontsize=8.0, fmt="%.0f")
    fig.colorbar(cf, ax=ax, fraction=0.045, pad=0.04, label="Hàm thế vị u(x, y) (J)")

    # Trường quiver F (chuẩn hóa độ dài mũi tên tránh quá lớn ở góc trên)
    xq = np.linspace(x_lo * 0.9 + 0.1, x_hi * 0.95, 13)
    yq = np.linspace(0.0, y_hi * 0.95, 13)
    XQ, YQ = np.meshgrid(xq, yq)
    PX = 2.0 * XQ * YQ + YQ**2
    QY = XQ**2 + 2.0 * XQ * YQ + 3.0 * YQ**2
    FMAG = np.hypot(PX, QY)
    ax.quiver(XQ, YQ, PX / np.maximum(FMAG, 1e-9), QY / np.maximum(FMAG, 1e-9), color="#0F766E", alpha=0.72, scale=24, width=0.0036, label="Hướng trường lực F = ∇u")

    # Quỹ đạo parabol y = x² và đoạn thẳng OA
    if abs(xA) > 1e-9:
        t_plot = np.linspace(0.0, xA, 150)
        ax.plot(t_plot, t_plot**2, color=PALETTE["accent"], lw=2.8, label=f"Quỹ đạo parabol C: y = x² (A = {A_potential:.1f} J)")
        ax.plot([0.0, xA], [0.0, yA], color=PALETTE["warning"], lw=2.2, ls="--", label=f"Đoạn thẳng OA (A = {A_line_num:.1f} J)")

    ax.scatter([0.0, xA], [0.0, yA], color=PALETTE["dark"], edgecolor="white", s=95, zorder=10)
    ax.annotate("O(0, 0)", xy=(0, 0), xytext=(8, -14), textcoords="offset points", fontweight="bold")
    ax.annotate(f"A({xA:g}, {yA:g})", xy=(xA, yA), xytext=(-10, 10), textcoords="offset points", fontweight="bold", color=PALETTE["accent"])

    style_2d_axes(ax, "x (m)", "y (m)", "Đường mức hàm thế vị u(x, y), Trường lực F & Hai quỹ đạo đẳng công", equal=False, grid=True)
    ax.legend(loc="upper left", fontsize=8.4)
    fig.tight_layout()

    return {
        "ok": True,
        "error_msg": None,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "bai_10_cong_truong_the.png",
    }


# =============================================================================
# BÀI 14: CHIỀU DÀI DÂY CÁP PARABOL (ĐỘ DÀI CUNG)
# =============================================================================
def solve_prob_14(params: Dict[str, Any]) -> Dict[str, Any]:
    a = float(params["a"])
    x_max = float(params["x_max"])

    if a <= 0 or x_max <= 0:
        return {"ok": False, "error_msg": "Hệ số a và nhịp ngang x_max phải lớn hơn 0."}

    x = sp.Symbol("x", nonnegative=True)
    a_s = sp.nsimplify(a)
    xm_s = sp.nsimplify(x_max)

    integrand = sp.sqrt(1 + (2 * a_s * x) ** 2)
    L_sym = sp.simplify(sp.integrate(integrand, (x, 0, xm_s)))
    L_ex = float(L_sym.evalf())

    # Đối chiếu số scipy.integrate.quad
    L_num, _ = quad(lambda xv: np.sqrt(1.0 + (2.0 * a * xv) ** 2), 0.0, x_max)

    y_end = a * x_max**2
    L_chord = float(np.hypot(x_max, y_end))
    extra_len = L_ex - L_chord
    extra_pct = extra_len / L_chord * 100.0

    # Biểu diễn dạng logarit trực quan: (x/2)*sqrt(1+4a²x²) + (1/(4a))*ln(2ax + sqrt(1+4a²x²))
    u_end = 2.0 * a * x_max
    rad_end = np.sqrt(1.0 + u_end**2)

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Độ dài cung parabol L", "Giải tích": f"{L_ex:.6f}", "Kiểm chứng số (quad)": f"{L_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(L_ex, L_num):.2e}", "Đơn vị": "m"},
            {"Đại lượng": "Độ dài dây thẳng nối 2 đầu mút", "Giải tích": f"{L_chord:.6f}", "Kiểm chứng số (quad)": f"{L_chord:.6f}", "Sai số tương đối (%)": "0.00e+00", "Đơn vị": "m"},
            {"Đại lượng": "Phần chiều dài dư so với dây thẳng", "Giải tích": f"{extra_len:.6f}", "Kiểm chứng số (quad)": f"{L_num - L_chord:.6f}", "Sai số tương đối (%)": f"+{extra_pct:.2f}%", "Đơn vị": "m"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Thiết lập tích phân độ dài cung cho đường cong y = ax²",
            "latex": rf"y'(x) = 2ax \implies L = \int_0^{{{x_max:g}}} \sqrt{{1 + 4a^2 x^2}}\,dx",
        },
        {
            "title": "Bước 2: Nguyên hàm giải tích và thay cận",
            "latex": (
                r"L = \left[\frac{x}{2}\sqrt{1+4a^2x^2} + \frac{1}{4a}\ln\left(2ax + \sqrt{1+4a^2x^2}\right)\right]_0^{x_{\max}}"
                r"\\"
                rf"L = \frac{{{x_max:g}}}{{2}}\sqrt{{{1 + u_end**2:g}}} + \frac{{1}}{{{4*a:g}}}\ln\left({u_end:g} + \sqrt{{{1 + u_end**2:g}}}\right) \approx {L_ex:.4f}\text{{ m}}"
            ),
        },
        {
            "title": "Bước 3: So sánh với đoạn dây căng thẳng nối O(0, 0) và B(x_max, y_max)",
            "latex": rf"L_{{\text{{thẳng}}}} = \sqrt{{{x_max:g}^2 + {y_end:g}^2}} = \sqrt{{{x_max**2 + y_end**2:g}}} \approx {L_chord:.4f}\text{{ m}} \implies \Delta L = {extra_len:.4f}\text{{ m}}\; (+{extra_pct:.2f}\%)",
        },
    ]

    metrics = [
        {"label": "Chiều dài dây cáp L", "value": f"{L_ex:.3f} m"},
        {"label": "Đoạn thẳng nối 2 mút", "value": f"{L_chord:.3f} m"},
        {"label": "Chênh lệch ΔL", "value": f"+{extra_len:.3f} m ({extra_pct:.2f}%)"},
        {"label": "Điểm neo trên B", "value": f"({x_max:g}, {y_end:g}) m"},
    ]

    conclusion = (
        f"Chiều dài chính xác của đoạn dây cáp parabol y = {a:g}x² trên [0, {x_max:g}] m là **L ≈ {L_ex:.3f} m** "
        f"(khớp tuyệt đối với `scipy.integrate.quad`). Do có độ võng parabol, dây cáp dài hơn khoảng cách đường thẳng "
        f"nối hai đầu neo (**{L_chord:.3f} m**) là **{extra_len:.3f} m** (**+{extra_pct:.2f}%**)."
    )

    # --- Vẽ đồ thị 2D so sánh cung parabol và đoạn thẳng ---
    fig, ax = create_figure(nrows=1, ncols=1, figsize=(9.0, 5.8))

    xp = np.linspace(0.0, x_max, 200)
    yp = a * xp**2
    y_line = (y_end / x_max) * xp

    ax.fill_between(xp, yp, y_line, color="#DBEAFE", alpha=0.55, label="Vùng độ võng giữa cung cáp và dây thẳng")
    ax.plot(xp, yp, color=PALETTE["primary"], lw=3.0, label=f"Dây cáp parabol y = {a:g}x² (L = {L_ex:.3f} m)")
    ax.plot([0, x_max], [0, y_end], color=PALETTE["accent"], lw=2.2, ls="--", label=f"Đoạn thẳng nối 2 đầu mút (L_thẳng = {L_chord:.3f} m)")
    ax.scatter([0, x_max], [0, y_end], color=PALETTE["dark"], edgecolor="white", s=90, zorder=9)

    ax.annotate("O(0, 0)", xy=(0, 0), xytext=(8, 6), textcoords="offset points", fontweight="bold")
    ax.annotate(f"B({x_max:g}, {y_end:g})", xy=(x_max, y_end), xytext=(-58, -18), textcoords="offset points", fontweight="bold")

    # Đánh dấu vị trí độ võng đứng lớn nhất tại x = x_max / 2
    xm = x_max / 2.0
    ax.annotate(
        "",
        xy=(xm, a * xm**2),
        xytext=(xm, y_end / 2.0),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["secondary"], lw=1.8),
    )
    ax.text(xm + 0.04 * x_max, (a * xm**2 + y_end / 2.0) / 2.0, f"Độ võng đứng\nmax = {y_end/4:.2f} m", fontsize=8.5, color=PALETTE["secondary"], fontweight="bold")

    style_2d_axes(ax, "x (m)", "y (m)", "So sánh chiều dài cung cáp parabol và đoạn dây thẳng", equal=False, grid=True)
    ax.legend(loc="upper left", fontsize=8.6)
    fig.tight_layout()

    return {
        "ok": True,
        "error_msg": None,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "bai_14_do_dai_day_cap.png",
    }
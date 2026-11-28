"""
core/optimization.py
Giải và vẽ đồ thị cho nhóm bài toán Cực trị & Tối ưu hóa:
- Bài 6: Dầm chữ nhật chịu uốn tối ưu từ phôi tròn (Lagrange 2 biến)
- Bài 11: Nhiệt độ cực đại trên chip điện tử (Cực trị miền đóng & Hessian)
- Bài 20: Tối ưu lượng thép bể chứa thủy lực không nắp (Lagrange 3 biến & AM-GM)
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import sympy as sp
from scipy.optimize import minimize
from matplotlib.patches import Circle, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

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
# BÀI 6: DẦM CHỮ NHẬT CHỊU UỐN TỐI ƯU TỪ PHÔI TRÒN (LAGRANGE 2 BIẾN)
# =============================================================================
def solve_prob_06(params: Dict[str, Any]) -> Dict[str, Any]:
    D = float(params["D"])
    if D <= 0:
        return {"ok": False, "error_msg": "Đường kính phôi D phải lớn hơn 0."}

    # --- 1. Giải giải tích bằng SymPy (Nhân tử Lagrange) ---
    b, h, lam, D_sym = sp.symbols("b h lambda D", positive=True, real=True)
    L_sym = b * h**2 - lam * (b**2 + h**2 - D_sym**2)
    eqs = [sp.diff(L_sym, b), sp.diff(L_sym, h), sp.diff(L_sym, lam)]
    sol_list = sp.solve(eqs, (b, h, lam), dict=True)
    sol = sol_list[0]

    b_sym_sol = sp.simplify(sol[b])
    h_sym_sol = sp.simplify(sol[h])
    lam_sym_sol = sp.simplify(sol[lam])

    b_exact = float(b_sym_sol.subs(D_sym, D))
    h_exact = float(h_sym_sol.subs(D_sym, D))
    S_exact = b_exact * h_exact**2
    Wx_exact = S_exact / 6.0
    ratio_exact = h_exact / b_exact

    # --- 2. Kiểm chứng số bằng scipy.optimize.minimize (SLSQP) ---
    res = minimize(
        lambda v: -(v[0] * (v[1] ** 2)),
        x0=np.array([0.6 * D, 0.8 * D]),
        bounds=[(1e-5, D), (1e-5, D)],
        constraints={"type": "eq", "fun": lambda v: v[0] ** 2 + v[1] ** 2 - D**2},
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    b_num, h_num = float(res.x[0]), float(res.x[1])
    S_num = b_num * h_num**2
    ratio_num = h_num / b_num

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Chiều rộng tối ưu b*", "Giải tích": f"{b_exact:.6f}", "Kiểm chứng số": f"{b_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(b_exact, b_num):.2e}", "Đơn vị": "cm"},
            {"Đại lượng": "Chiều cao tối ưu h*", "Giải tích": f"{h_exact:.6f}", "Kiểm chứng số": f"{h_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(h_exact, h_num):.2e}", "Đơn vị": "cm"},
            {"Đại lượng": "Tỷ lệ tối ưu h*/b*", "Giải tích": f"{ratio_exact:.6f}", "Kiểm chứng số": f"{ratio_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(ratio_exact, ratio_num):.2e}", "Đơn vị": "—"},
            {"Đại lượng": "Hàm mục tiêu S_max = b*h*²", "Giải tích": f"{S_exact:.4f}", "Kiểm chứng số": f"{S_num:.4f}", "Sai số tương đối (%)": f"{_rel_err_pct(S_exact, S_num):.2e}", "Đơn vị": "cm³"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Lập hàm Lagrange",
            "latex": r"\mathcal{L}(b, h, \lambda) = bh^2 - \lambda(b^2 + h^2 - D^2)",
        },
        {
            "title": "Bước 2: Giải hệ phương trình dừng ∇L = 0 (với b, h > 0)",
            "latex": (
                r"\begin{cases}"
                r"h^2 - 2\lambda b = 0 \\"
                r"2bh - 2\lambda h = 0 \implies \lambda = b \\"
                r"b^2 + h^2 = D^2"
                r"\end{cases}"
                r"\implies h^2 = 2b^2 \implies \frac{h}{b} = \sqrt{2}"
            ),
        },
        {
            "title": "Bước 3: Nghiệm giải tích tổng quát và thay số",
            "latex": (
                rf"b^* = {sp.latex(b_sym_sol)} = \frac{{{D:g}}}{{\sqrt{{3}}}} \approx {b_exact:.4f}\text{{ cm}}, \quad"
                rf"h^* = {sp.latex(h_sym_sol)} = \frac{{{D:g}\sqrt{{2}}}}{{\sqrt{{3}}}} \approx {h_exact:.4f}\text{{ cm}}"
            ),
        },
        {
            "title": "Bước 4: Kiểm tra cực đại toàn cục trên miền (0, D)",
            "text": "Thay h² = D² - b² vào S(b) = b(D² - b²): S''(b*) = -6b* < 0 nên nghiệm tìm được là cực đại duy nhất.",
            "latex": rf"S_{{\max}} = {S_exact:.2f}\text{{ cm}}^3, \quad W_{{x,\max}} = \frac{{1}}{{6}}b^*(h^*)^2 = {Wx_exact:.2f}\text{{ cm}}^3",
        },
    ]

    metrics = [
        {"label": "Chiều rộng b*", "value": f"{b_exact:.2f} cm"},
        {"label": "Chiều cao h*", "value": f"{h_exact:.2f} cm"},
        {"label": "Tỷ lệ h*/b*", "value": f"√2 ≈ {ratio_exact:.4f}"},
        {"label": "Mô-men kháng uốn W_x", "value": f"{Wx_exact:.1f} cm³"},
    ]

    conclusion = (
        f"Với phôi tròn đường kính D = {D:g} cm, tiết diện dầm chữ nhật chịu uốn tốt nhất có kích thước "
        f"**b = {b_exact:.2f} cm**, **h = {h_exact:.2f} cm** (tỷ lệ hình học bất biến **h/b = √2 ≈ 1.414**). "
        f"Tiết diện này đạt mô-men kháng uốn lớn nhất W_x = **{Wx_exact:.2f} cm³**."
    )

    # --- 3. Vẽ đồ thị 2D (2 subplot: Phôi tròn + Không gian đường mức Lagrange) ---
    fig, (ax1, ax2) = create_figure(nrows=1, ncols=2, figsize=(13.2, 5.6))

    # Subplot 1: Mặt cắt phôi tròn đường kính D & dầm chữ nhật nội tiếp
    rad = D / 2.0
    circ = Circle((0, 0), rad, facecolor="#FEF3C7", edgecolor=PALETTE["warning"], linewidth=2.2, label=f"Phôi tròn D = {D:g} cm")
    rect = Rectangle(
        (-b_exact / 2.0, -h_exact / 2.0),
        b_exact,
        h_exact,
        facecolor="#BFDBFE",
        edgecolor=PALETTE["primary"],
        linewidth=2.4,
        alpha=0.88,
        label=f"Dầm tối ưu ({b_exact:.2f} × {h_exact:.2f} cm)",
    )
    ax1.add_patch(circ)
    ax1.add_patch(rect)
    ax1.plot([-b_exact / 2.0, b_exact / 2.0], [-h_exact / 2.0, h_exact / 2.0], ls="--", color=PALETTE["accent"], lw=1.4, label="Đường chéo = D")
    ax1.annotate(f"b = {b_exact:.2f} cm", xy=(0, -h_exact / 2.0 - 0.08 * D), ha="center", va="top", fontweight="bold", color=PALETTE["primary"])
    ax1.annotate(f"h = {h_exact:.2f} cm", xy=(b_exact / 2.0 + 0.05 * D, 0), ha="left", va="center", rotation=90, fontweight="bold", color=PALETTE["primary"])

    lim = rad * 1.25
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    style_2d_axes(ax1, "x (cm)", "y (cm)", "Mặt cắt phôi tròn & tiết diện dầm tối ưu", equal=True, grid=True)
    ax1.legend(loc="upper right", fontsize=8.3)

    # Subplot 2: Ràng buộc b² + h² = D² và họ đường mức bh² = C tiếp xúc tại (b*, h*)
    b_grid = np.linspace(0.05 * D, 1.05 * D, 200)
    h_grid = np.linspace(0.05 * D, 1.05 * D, 200)
    BG, HG = np.meshgrid(b_grid, h_grid)
    SG = BG * (HG**2)

    levels = [0.25 * S_exact, 0.50 * S_exact, 0.75 * S_exact, S_exact, 1.30 * S_exact]
    cs = ax2.contour(BG, HG, SG, levels=levels, colors=[PALETTE["muted"], PALETTE["muted"], PALETTE["muted"], PALETTE["accent"], "#94A3B8"], linewidths=[1.0, 1.0, 1.1, 2.4, 1.0], linestyles=["--", "--", "--", "-", ":"])
    ax2.clabel(cs, fmt=lambda val: f"S={val:.0f}", fontsize=8)

    th_q = np.linspace(0, np.pi / 2, 200)
    ax2.plot(D * np.cos(th_q), D * np.sin(th_q), color=PALETTE["primary"], lw=2.5, label="Ràng buộc b² + h² = D²")
    ax2.scatter([b_exact], [h_exact], color=PALETTE["accent"], edgecolor="black", s=110, zorder=10, label=f"Điểm tiếp xúc ({b_exact:.2f}, {h_exact:.2f})")
    ax2.plot([], [], color=PALETTE["accent"], lw=2.4, label=f"Đường mức S_max = {S_exact:.0f}")

    ax2.set_xlim(0, 1.12 * D)
    ax2.set_ylim(0, 1.12 * D)
    style_2d_axes(ax2, "Chiều rộng b (cm)", "Chiều cao h (cm)", "Điều kiện tiếp xúc Lagrange: ∇S ∥ ∇g", equal=True, grid=True)
    ax2.legend(loc="upper right", fontsize=8.3)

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
        "fig_filename": "bai_06_dam_chu_nhat_toi_uu.png",
    }


# =============================================================================
# BÀI 11: NHIỆT ĐỘ CỰC ĐẠI TRÊN CHIP ĐIỆN TỬ (CỰC TRỊ MIỀN ĐÓNG)
# =============================================================================
def solve_prob_11(params: Dict[str, Any]) -> Dict[str, Any]:
    Lx = float(params["Lx"])
    Ly = float(params["Ly"])
    if Lx <= 0 or Ly <= 0:
        return {"ok": False, "error_msg": "Kích thước chip L_x và L_y phải lớn hơn 0."}

    x, y = sp.symbols("x y", real=True)
    T_sym = 40 + 2 * x + 3 * y**2 - 4 * x * y
    Tx = sp.diff(T_sym, x)
    Ty = sp.diff(T_sym, y)
    Txx = sp.diff(Tx, x)
    Tyy = sp.diff(Ty, y)
    Txy = sp.diff(Tx, y)
    D_hess = float(Txx * Tyy - Txy**2)

    def T_fn(xv: float, yv: float) -> float:
        return 40.0 + 2.0 * xv + 3.0 * yv**2 - 4.0 * xv * yv

    candidates: List[Dict[str, Any]] = []

    # 1. Điểm dừng nội
    stat_sol = sp.solve([Tx, Ty], (x, y), dict=True)
    saddle_pt = None
    for s in stat_sol:
        xs = float(s[x])
        ys = float(s[y])
        in_interior = (0.0 < xs < Lx) and (0.0 < ys < Ly)
        if D_hess < 0:
            cls = "Điểm yên ngựa (D < 0)"
        elif D_hess > 0 and float(Txx) > 0:
            cls = "Cực tiểu địa phương"
        elif D_hess > 0 and float(Txx) < 0:
            cls = "Cực đại địa phương"
        else:
            cls = "Điểm dừng suy biến"
        if in_interior:
            saddle_pt = (xs, ys, T_fn(xs, ys))
            candidates.append({"Vị trí": "Nội miền", "x (cm)": xs, "y (cm)": ys, "T (°C)": T_fn(xs, ys), "Phân loại": cls})

    # 2. Khảo sát 4 cạnh biên bằng SymPy
    # Cạnh y = 0: T(x, 0)
    for sol_x in sp.solve(sp.diff(T_sym.subs(y, 0), x), x):
        if sol_x.is_real and 0.0 < float(sol_x) < Lx:
            xv = float(sol_x)
            candidates.append({"Vị trí": "Biên dưới (y = 0)", "x (cm)": xv, "y (cm)": 0.0, "T (°C)": T_fn(xv, 0.0), "Phân loại": "Điểm dừng biên"})
    # Cạnh y = Ly
    for sol_x in sp.solve(sp.diff(T_sym.subs(y, Ly), x), x):
        if sol_x.is_real and 0.0 < float(sol_x) < Lx:
            xv = float(sol_x)
            candidates.append({"Vị trí": f"Biên trên (y = {Ly:g})", "x (cm)": xv, "y (cm)": Ly, "T (°C)": T_fn(xv, Ly), "Phân loại": "Điểm dừng biên"})
    # Cạnh x = 0
    for sol_y in sp.solve(sp.diff(T_sym.subs(x, 0), y), y):
        if sol_y.is_real and 0.0 < float(sol_y) < Ly:
            yv = float(sol_y)
            candidates.append({"Vị trí": "Biên trái (x = 0)", "x (cm)": 0.0, "y (cm)": yv, "T (°C)": T_fn(0.0, yv), "Phân loại": "Điểm dừng biên"})
    # Cạnh x = Lx
    for sol_y in sp.solve(sp.diff(T_sym.subs(x, Lx), y), y):
        if sol_y.is_real and 0.0 < float(sol_y) < Ly:
            yv = float(sol_y)
            candidates.append({"Vị trí": f"Biên phải (x = {Lx:g})", "x (cm)": Lx, "y (cm)": yv, "T (°C)": T_fn(Lx, yv), "Phân loại": "Điểm dừng biên"})

    # 3. 4 đỉnh miền chữ nhật
    corners = [
        ("Đỉnh (0, 0)", 0.0, 0.0),
        (f"Đỉnh ({Lx:g}, 0)", Lx, 0.0),
        (f"Đỉnh (0, {Ly:g})", 0.0, Ly),
        (f"Đỉnh ({Lx:g}, {Ly:g})", Lx, Ly),
    ]
    for name, cx, cy in corners:
        candidates.append({"Vị trí": name, "x (cm)": cx, "y (cm)": cy, "T (°C)": T_fn(cx, cy), "Phân loại": "Đỉnh miền đóng"})

    cand_df = pd.DataFrame(candidates)
    idx_max = int(cand_df["T (°C)"].idxmax())
    idx_min = int(cand_df["T (°C)"].idxmin())

    T_max_ex = float(cand_df.loc[idx_max, "T (°C)"])
    x_max_ex = float(cand_df.loc[idx_max, "x (cm)"])
    y_max_ex = float(cand_df.loc[idx_max, "y (cm)"])

    T_min_ex = float(cand_df.loc[idx_min, "T (°C)"])
    x_min_ex = float(cand_df.loc[idx_min, "x (cm)"])
    y_min_ex = float(cand_df.loc[idx_min, "y (cm)"])

    # Đánh dấu cột phân loại cực đại/cực tiểu
    cand_df.loc[idx_max, "Phân loại"] += " ★ T_max"
    cand_df.loc[idx_min, "Phân loại"] += " ▼ T_min"

    # --- 4. Kiểm chứng số (lưới mịn + L-BFGS-B đa khởi tạo) ---
    xg_chk = np.linspace(0, Lx, 301)
    yg_chk = np.linspace(0, Ly, 301)
    XG_chk, YG_chk = np.meshgrid(xg_chk, yg_chk)
    TG_chk = 40.0 + 2.0 * XG_chk + 3.0 * YG_chk**2 - 4.0 * XG_chk * YG_chk

    starts = [(0.0, 0.0), (Lx, 0.0), (0.0, Ly), (Lx, Ly), (Lx / 2, Ly / 2)]
    best_max = float(np.max(TG_chk))
    best_min = float(np.min(TG_chk))
    for st_pt in starts:
        r_max = minimize(lambda v: -T_fn(v[0], v[1]), st_pt, bounds=[(0, Lx), (0, Ly)], method="L-BFGS-B")
        r_min = minimize(lambda v: T_fn(v[0], v[1]), st_pt, bounds=[(0, Lx), (0, Ly)], method="L-BFGS-B")
        best_max = max(best_max, -float(r_max.fun))
        best_min = min(best_min, float(r_min.fun))

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Nhiệt độ cực đại T_max", "Giải tích": f"{T_max_ex:.6f}", "Kiểm chứng số": f"{best_max:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(T_max_ex, best_max):.2e}", "Đơn vị": "°C"},
            {"Đại lượng": "Nhiệt độ cực tiểu T_min", "Giải tích": f"{T_min_ex:.6f}", "Kiểm chứng số": f"{best_min:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(T_min_ex, best_min):.2e}", "Đơn vị": "°C"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Tìm điểm dừng nội và tính định thức Hessian D",
            "latex": (
                r"\begin{cases} T_x = 2 - 4y = 0 \\ T_y = 6y - 4x = 0 \end{cases}"
                r"\implies \left(x_0, y_0\right) = \left(\frac{3}{4},\; \frac{1}{2}\right) = (0.75,\; 0.50)"
            ),
        },
        {
            "title": "Bước 2: Phân loại điểm dừng bằng ma trận Hessian",
            "latex": (
                r"H = \begin{bmatrix} T_{xx} & T_{xy} \\ T_{xy} & T_{yy} \end{bmatrix}"
                r"= \begin{bmatrix} 0 & -4 \\ -4 & 6 \end{bmatrix}"
                rf"\implies D = \det(H) = 0\cdot 6 - (-4)^2 = {D_hess:.0f} < 0 \text{{ (Điểm yên ngựa)}}"
            ),
        },
        {
            "title": "Bước 3: Khảo sát 4 cạnh biên và 4 đỉnh miền đóng",
            "text": (
                f"Các cạnh y = 0 và y = {Ly:g} là hàm bậc nhất theo x. Cạnh x = 0 có dT/dy = 6y = 0 tại y = 0. "
                f"Cạnh x = {Lx:g} có dT/dy = 6y - 4({Lx:g}) = 0 tại y = {2*Lx/3:.4f} cm "
                f"({'nằm trong cạnh biên' if 0 < 2*Lx/3 < Ly else 'nằm ngoài đoạn [0, L_y]'}). "
                "So sánh tất cả các điểm ứng viên trong bảng chi tiết bên dưới:"
            ),
            "latex": (
                rf"T_{{\max}} = {T_max_ex:.4f}\,^\circ\text{{C}}\text{{ tại }}({x_max_ex:g},\; {y_max_ex:g}), \qquad"
                rf"T_{{\min}} = {T_min_ex:.4f}\,^\circ\text{{C}}\text{{ tại }}({x_min_ex:g},\; {y_min_ex:g})"
            ),
        },
    ]

    metrics = [
        {"label": "Nhiệt độ cực đại T_max", "value": f"{T_max_ex:.2f} °C"},
        {"label": "Vị trí điểm nóng nhất", "value": f"({x_max_ex:g}, {y_max_ex:g}) cm"},
        {"label": "Nhiệt độ cực tiểu T_min", "value": f"{T_min_ex:.2f} °C"},
        {"label": "Định thức Hessian D", "value": f"{D_hess:.0f} (Yên ngựa)"},
    ]

    conclusion = (
        f"Trên bề mặt chip [0, {Lx:g}] × [0, {Ly:g}] cm, điểm dừng nội (0.75, 0.50) là **điểm yên ngựa** (D = -16 < 0) "
        f"nên cực trị toàn cục bắt buộc rơi vào biên. Điểm nóng nhất đạt **T_max = {T_max_ex:.2f} °C** tại góc/biên **({x_max_ex:g}, {y_max_ex:g}) cm** "
        f"(cần ưu tiên bố trí tản nhiệt tại đây), còn điểm mát nhất đạt **T_min = {T_min_ex:.2f} °C** tại **({x_min_ex:g}, {y_min_ex:g}) cm**."
    )

    # --- 5. Vẽ đồ thị 2D heatmap & 3D surface ---
    fig, axes = create_mixed_figure([None, "3d"], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes

    xg = np.linspace(0, Lx, 160)
    yg = np.linspace(0, Ly, 160)
    X, Y = np.meshgrid(xg, yg)
    Z = 40.0 + 2.0 * X + 3.0 * Y**2 - 4.0 * X * Y

    cf = ax1.contourf(X, Y, Z, levels=22, cmap="coolwarm")
    cs = ax1.contour(X, Y, Z, levels=10, colors="#1E293B", linewidths=0.8, alpha=0.65)
    ax1.clabel(cs, inline=True, fontsize=8, fmt="%.1f")
    fig.colorbar(cf, ax=ax1, fraction=0.046, pad=0.04, label="Nhiệt độ T (°C)")

    if saddle_pt is not None:
        ax1.scatter([saddle_pt[0]], [saddle_pt[1]], color="#F59E0B", edgecolor="black", marker="D", s=95, zorder=9, label=f"Yên ngựa ({saddle_pt[0]:.2f}, {saddle_pt[1]:.2f})")
    ax1.scatter([x_max_ex], [y_max_ex], color=PALETTE["accent"], edgecolor="white", marker="*", s=220, zorder=10, label=f"T_max = {T_max_ex:.2f}°C ({x_max_ex:g}, {y_max_ex:g})")
    ax1.scatter([x_min_ex], [y_min_ex], color="#1D4ED8", edgecolor="white", marker="v", s=120, zorder=10, label=f"T_min = {T_min_ex:.2f}°C ({x_min_ex:g}, {y_min_ex:g})")

    style_2d_axes(ax1, "x (cm)", "y (cm)", "Bản đồ nhiệt 2D trên bề mặt chip", equal=False, grid=False)
    ax1.legend(loc="upper left", fontsize=8.1)

    surf = ax2.plot_surface(X, Y, Z, cmap="coolwarm", edgecolor="none", alpha=0.9)
    if saddle_pt is not None:
        ax2.scatter([saddle_pt[0]], [saddle_pt[1]], [saddle_pt[2]], color="#F59E0B", edgecolor="black", marker="D", s=70, zorder=10)
    ax2.scatter([x_max_ex], [y_max_ex], [T_max_ex], color=PALETTE["accent"], edgecolor="black", marker="*", s=180, zorder=11, label="T_max")
    ax2.scatter([x_min_ex], [y_min_ex], [T_min_ex], color="#1D4ED8", edgecolor="black", marker="v", s=90, zorder=11, label="T_min")
    fig.colorbar(surf, ax=ax2, shrink=0.68, pad=0.08, label="T (°C)")
    style_3d_axes(ax2, "x (cm)", "y (cm)", "T (°C)", "Mặt phân bố nhiệt độ 3D T(x, y)", elev=26, azim=-125)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()

    return {
        "ok": True,
        "error_msg": None,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [{"title": "Bảng tổng hợp toàn bộ các điểm ứng viên cực trị", "df": cand_df}],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "bai_11_cuc_tri_nhiet_chip.png",
    }


# =============================================================================
# BÀI 20: TỐI ƯU LƯỢNG THÉP BỂ CHỨA THỦY LỰC KHÔNG NẮP (LAGRANGE 3 BIẾN)
# =============================================================================
def solve_prob_20(params: Dict[str, Any]) -> Dict[str, Any]:
    V = float(params["V"])
    if V <= 0:
        return {"ok": False, "error_msg": "Thể tích bể chứa V phải lớn hơn 0."}

    # --- 1. Giải giải tích SymPy ---
    x, y, z, lam, V_sym = sp.symbols("x y z lambda V", positive=True, real=True)
    S_sym = x * y + 2 * x * z + 2 * y * z
    L_sym = S_sym - lam * (x * y * z - V_sym)
    sol = sp.solve(
        [sp.diff(L_sym, x), sp.diff(L_sym, y), sp.diff(L_sym, z), sp.diff(L_sym, lam)],
        (x, y, z, lam),
        dict=True,
    )[0]

    x_ex = float(sol[x].subs(V_sym, V))
    y_ex = float(sol[y].subs(V_sym, V))
    z_ex = float(sol[z].subs(V_sym, V))
    S_ex = x_ex * y_ex + 2.0 * x_ex * z_ex + 2.0 * y_ex * z_ex
    S_amgm = 3.0 * ((4.0 * V**2) ** (1.0 / 3.0))

    # --- 2. Kiểm chứng số bằng scipy.optimize.minimize (SLSQP) ---
    c0 = V ** (1.0 / 3.0)
    res = minimize(
        lambda v: v[0] * v[1] + 2.0 * v[0] * v[2] + 2.0 * v[1] * v[2],
        x0=np.array([c0, c0, c0]),
        bounds=[(1e-5, None), (1e-5, None), (1e-5, None)],
        constraints={"type": "eq", "fun": lambda v: v[0] * v[1] * v[2] - V},
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    x_num, y_num, z_num = [float(val) for val in res.x]
    S_num = float(res.fun)

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Chiều dài đáy x*", "Giải tích": f"{x_ex:.6f}", "Kiểm chứng số": f"{x_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(x_ex, x_num):.2e}", "Đơn vị": "m"},
            {"Đại lượng": "Chiều rộng đáy y*", "Giải tích": f"{y_ex:.6f}", "Kiểm chứng số": f"{y_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(y_ex, y_num):.2e}", "Đơn vị": "m"},
            {"Đại lượng": "Chiều cao bể z*", "Giải tích": f"{z_ex:.6f}", "Kiểm chứng số": f"{z_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(z_ex, z_num):.2e}", "Đơn vị": "m"},
            {"Đại lượng": "Diện tích thép S_min", "Giải tích": f"{S_ex:.6f}", "Kiểm chứng số": f"{S_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(S_ex, S_num):.2e}", "Đơn vị": "m²"},
            {"Đại lượng": "Cận dưới AM–GM", "Giải tích": f"{S_amgm:.6f}", "Kiểm chứng số": f"{S_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(S_amgm, S_num):.2e}", "Đơn vị": "m²"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Thiết lập hàm Lagrange 3 biến",
            "latex": r"\mathcal{L}(x, y, z, \lambda) = xy + 2xz + 2yz - \lambda(xyz - V)",
        },
        {
            "title": "Bước 2: Giải hệ phương trình dừng ∇L = 0",
            "latex": (
                r"\begin{cases}"
                r"y + 2z = \lambda yz \implies xy + 2xz = \lambda V \\"
                r"x + 2z = \lambda xz \implies xy + 2yz = \lambda V \\"
                r"2x + 2y = \lambda xy \implies 2xz + 2yz = \lambda V"
                r"\end{cases}"
                r"\implies xy = 2xz = 2yz \implies x = y = 2z"
            ),
        },
        {
            "title": "Bước 3: Suy ra kích thước tối ưu theo thể tích V",
            "latex": (
                rf"xyz = 4z^3 = V \implies z^* = \sqrt[3]{{\frac{{V}}{{4}}}} = {z_ex:.4f}\text{{ m}}, \quad"
                rf"x^* = y^* = 2z^* = \sqrt[3]{{2V}} = {x_ex:.4f}\text{{ m}}"
            ),
        },
        {
            "title": "Bước 4: Kiểm chứng bằng bất đẳng thức Cauchy (AM–GM)",
            "latex": (
                rf"S = xy + 2xz + 2yz \ge 3\sqrt[3]{{(xy)(2xz)(2yz)}} = 3\sqrt[3]{{4V^2}} = {S_amgm:.4f}\text{{ m}}^2"
            ),
        },
    ]

    metrics = [
        {"label": "Đáy tối ưu (x* × y*)", "value": f"{x_ex:.2f} × {y_ex:.2f} m"},
        {"label": "Chiều cao z*", "value": f"{z_ex:.2f} m"},
        {"label": "Diện tích thép S_min", "value": f"{S_ex:.2f} m²"},
        {"label": "Tỷ lệ hình học", "value": "x : y : z = 2 : 2 : 1"},
    ]

    conclusion = (
        f"Để chứa thể tích V = {V:g} m³ với lượng thép ít nhất, bể không nắp phải có đáy vuông **{x_ex:.2f} m × {y_ex:.2f} m** "
        f"và chiều cao bằng đúng một nửa cạnh đáy **z = {z_ex:.2f} m**, tốn tối thiểu **S_min = {S_ex:.2f} m²** thép "
        "(khớp tuyệt đối với cận dưới AM–GM)."
    )

    # --- 3. Vẽ đồ thị 3D (Mô hình bể không nắp + Mặt S(x, y)) ---
    fig, axes = create_mixed_figure(["3d", "3d"], nrows=1, ncols=2, figsize=(13.6, 5.8))
    ax1, ax2 = axes

    # Subplot 1: Mô hình 3D bể không nắp đúng tỷ lệ (x*, y*, z*)
    v0 = [0, 0, 0]
    v1 = [x_ex, 0, 0]
    v2 = [x_ex, y_ex, 0]
    v3 = [0, y_ex, 0]
    v4 = [0, 0, z_ex]
    v5 = [x_ex, 0, z_ex]
    v6 = [x_ex, y_ex, z_ex]
    v7 = [0, y_ex, z_ex]

    faces = [
        [v0, v1, v2, v3],  # Đáy
        [v0, v1, v5, v4],  # Mặt trước
        [v1, v2, v6, v5],  # Mặt phải
        [v2, v3, v7, v6],  # Mặt sau
        [v3, v0, v4, v7],  # Mặt trái
    ]
    face_colors = ["#60A5FA", "#93C5FD", "#3B82F6", "#93C5FD", "#3B82F6"]
    poly = Poly3DCollection(faces, facecolors=face_colors, edgecolors=PALETTE["dark"], linewidths=1.6, alpha=0.68)
    ax1.add_collection3d(poly)

    # Viền miệng bể mở bằng nét đứt đỏ
    rim = np.array([v4, v5, v6, v7, v4])
    ax1.plot(rim[:, 0], rim[:, 1], rim[:, 2], color=PALETTE["accent"], lw=2.2, ls="--", label="Miệng bể không nắp")

    max_dim = max(x_ex, y_ex, z_ex) * 1.15
    ax1.set_xlim(0, max_dim)
    ax1.set_ylim(0, max_dim)
    ax1.set_zlim(0, max_dim)
    ax1.set_box_aspect((1, 1, 1))
    ax1.text(x_ex / 2, -0.1 * max_dim, 0, f"x = {x_ex:.2f} m", ha="center", fontweight="bold", color=PALETTE["dark"])
    ax1.text(x_ex + 0.08 * max_dim, y_ex / 2, 0, f"y = {y_ex:.2f} m", ha="left", fontweight="bold", color=PALETTE["dark"])
    ax1.text(0, 0, z_ex + 0.07 * max_dim, f"z = {z_ex:.2f} m", ha="left", fontweight="bold", color=PALETTE["accent"])
    style_3d_axes(ax1, "x (m)", "y (m)", "z (m)", f"Mô hình 3D bể không nắp tối ưu (V = {V:g} m³)", elev=24, azim=-52)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Subplot 2: Mặt 3D S(x, y) = xy + 2V/x + 2V/y
    x_rng = np.linspace(0.5 * x_ex, 1.8 * x_ex, 80)
    y_rng = np.linspace(0.5 * y_ex, 1.8 * y_ex, 80)
    XS, YS = np.meshgrid(x_rng, y_rng)
    ZS = XS * YS + 2.0 * V / XS + 2.0 * V / YS

    surf = ax2.plot_surface(XS, YS, ZS, cmap="viridis", edgecolor="none", alpha=0.88)
    ax2.scatter([x_ex], [y_ex], [S_ex], color=PALETTE["accent"], edgecolor="white", marker="*", s=240, zorder=12, label=f"Cực tiểu ({x_ex:.2f}, {y_ex:.2f}, S={S_ex:.2f})")
    fig.colorbar(surf, ax=ax2, shrink=0.68, pad=0.08, label="Diện tích S (m²)")
    style_3d_axes(ax2, "x (m)", "y (m)", "S(x, y) (m²)", "Mặt diện tích S(x, y) = xy + 2V/x + 2V/y", elev=28, azim=-45)
    ax2.legend(loc="upper right", fontsize=8.2)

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
        "fig_filename": "bai_20_be_chua_khong_nap.png",
    }
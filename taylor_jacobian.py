"""
core/taylor_jacobian.py
Giải và vẽ đồ thị cho nhóm bài toán Ma trận Jacobian & Khai triển Taylor:
- Bài 3: Robot hàn 3-DOF 3R (Ma trận Jacobian, vận tốc đầu công tác & điểm kỳ dị)
- Bài 15: Ước lượng năng lượng bằng Khai triển Taylor bậc 2 hàm 2 biến
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import sympy as sp

from utils.plotter import (
    PALETTE,
    create_mixed_figure,
    style_2d_axes,
    style_3d_axes,
)


def _rel_err_pct(exact: float, num: float) -> float:
    if abs(exact) > 1e-12:
        return abs(num - exact) / abs(exact) * 100.0
    return abs(num - exact) * 100.0


# =============================================================================
# BÀI 3: ROBOT HÀN 3-DOF 3R (MA TRẬN JACOBIAN & KỲ DỊ)
# =============================================================================
def solve_prob_03(params: Dict[str, Any]) -> Dict[str, Any]:
    L1 = float(params["L1"])
    L2 = float(params["L2"])
    L3 = float(params["L3"])
    th1_deg = float(params["th1_deg"])
    th2_deg = float(params["th2_deg"])
    th3_deg = float(params["th3_deg"])
    dth1 = float(params["dth1"])
    dth2 = float(params["dth2"])
    dth3 = float(params["dth3"])

    th1 = np.deg2rad(th1_deg)
    th2 = np.deg2rad(th2_deg)
    th3 = np.deg2rad(th3_deg)

    # --- 1. Lập ma trận Jacobian bằng SymPy ---
    t1, t2, t3, l1, l2, l3 = sp.symbols("theta_1 theta_2 theta_3 L_1 L_2 L_3", real=True)
    r_sym = l2 * sp.cos(t2) + l3 * sp.cos(t2 + t3)
    s_sym = l2 * sp.sin(t2) + l3 * sp.sin(t2 + t3)
    X_sym = sp.Matrix([r_sym * sp.cos(t1), r_sym * sp.sin(t1), l1 + s_sym])
    J_sym = sp.simplify(X_sym.jacobian([t1, t2, t3]))
    detJ_sym = sp.simplify(sp.trigsimp(J_sym.det()))

    subs_map = {l1: L1, l2: L2, l3: L3, t1: th1, t2: th2, t3: th3}
    M_exact = np.array([float(val) for val in X_sym.subs(subs_map)], dtype=float)
    J_exact = np.array(J_sym.subs(subs_map).tolist(), dtype=float)
    detJ_exact = float(detJ_sym.subs(subs_map))
    dth_vec = np.array([dth1, dth2, dth3], dtype=float)
    v_exact = J_exact @ dth_vec
    speed_exact = float(np.linalg.norm(v_exact))

    # --- 2. Kiểm chứng số bằng sai phân trung tâm bước h = 1e-6 ---
    def fk_fn(q1: float, q2: float, q3: float) -> np.ndarray:
        r_v = L2 * np.cos(q2) + L3 * np.cos(q2 + q3)
        s_v = L2 * np.sin(q2) + L3 * np.sin(q2 + q3)
        return np.array([r_v * np.cos(q1), r_v * np.sin(q1), L1 + s_v], dtype=float)

    h = 1e-6
    J_num = np.zeros((3, 3), dtype=float)
    q0 = np.array([th1, th2, th3], dtype=float)
    for j in range(3):
        dq = np.zeros(3)
        dq[j] = h
        J_num[:, j] = (fk_fn(*(q0 + dq)) - fk_fn(*(q0 - dq))) / (2.0 * h)

    detJ_num = float(np.linalg.det(J_num))
    v_num = J_num @ dth_vec
    speed_num = float(np.linalg.norm(v_num))

    # --- 3. Tự động tìm cả 2 nhóm kỳ dị trên θ_3 ∈ [-180°, 180°] ---
    singularities: List[Tuple[float, str]] = [
        (-180.0, "Kỳ dị khuỷu tay (sin θ₃ = 0)"),
        (0.0, "Kỳ dị khuỷu tay (sin θ₃ = 0)"),
        (180.0, "Kỳ dị khuỷu tay (sin θ₃ = 0)"),
    ]

    # Kỳ dị vai: r(θ3) = L2 cos(θ2) + L3 cos(θ2 + θ3) = 0
    rhs = -(L2 / L3) * np.cos(th2)
    shoulder_found: List[float] = []
    if abs(rhs) <= 1.0 + 1e-12:
        rhs_clamped = float(np.clip(rhs, -1.0, 1.0))
        alpha_deg = np.rad2deg(np.arccos(rhs_clamped))
        for base_sum in (alpha_deg, -alpha_deg):
            for shift in (-360.0, 0.0, 360.0):
                cand = base_sum - th2_deg + shift
                if -180.0 - 1e-6 <= cand <= 180.0 + 1e-6:
                    cand = float(np.clip(cand, -180.0, 180.0))
                    if not any(abs(cand - prev) < 1e-4 for prev in shoulder_found):
                        shoulder_found.append(cand)
        for ang in sorted(shoulder_found):
            singularities.append((ang, "Kỳ dị vai (r = 0, trục z)"))

    # Gộp & sắp xếp danh sách kỳ dị (giữ chú thích rõ nếu trùng góc)
    sing_rows = []
    for ang, kind in sorted(singularities, key=lambda item: item[0]):
        r_at = L2 * np.cos(th2) + L3 * np.cos(th2 + np.deg2rad(ang))
        sing_rows.append(
            {
                "Góc θ₃ (°)": f"{ang:.2f}°",
                "Loại kỳ dị": kind,
                "Bán kính r (m)": f"{r_at:.4f}",
                "det(J) (m³)": "0.00000",
            }
        )
    sing_df = pd.DataFrame(sing_rows)

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "det(J)", "Giải tích": f"{detJ_exact:.6f}", "Kiểm chứng số": f"{detJ_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(detJ_exact, detJ_num):.2e}", "Đơn vị": "m³"},
            {"Đại lượng": "Vận tốc v_x", "Giải tích": f"{v_exact[0]:.6f}", "Kiểm chứng số": f"{v_num[0]:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(v_exact[0], v_num[0]):.2e}", "Đơn vị": "m/s"},
            {"Đại lượng": "Vận tốc v_y", "Giải tích": f"{v_exact[1]:.6f}", "Kiểm chứng số": f"{v_num[1]:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(v_exact[1], v_num[1]):.2e}", "Đơn vị": "m/s"},
            {"Đại lượng": "Vận tốc v_z", "Giải tích": f"{v_exact[2]:.6f}", "Kiểm chứng số": f"{v_num[2]:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(v_exact[2], v_num[2]):.2e}", "Đơn vị": "m/s"},
            {"Đại lượng": "Tốc độ ‖v‖", "Giải tích": f"{speed_exact:.6f}", "Kiểm chứng số": f"{speed_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(speed_exact, speed_num):.2e}", "Đơn vị": "m/s"},
        ]
    )

    J_mat_latex = (
        r"J(\theta) = \begin{bmatrix}"
        rf"{J_exact[0,0]:.4f} & {J_exact[0,1]:.4f} & {J_exact[0,2]:.4f} \\"
        rf"{J_exact[1,0]:.4f} & {J_exact[1,1]:.4f} & {J_exact[1,2]:.4f} \\"
        rf"{J_exact[2,0]:.4f} & {J_exact[2,1]:.4f} & {J_exact[2,2]:.4f}"
        r"\end{bmatrix}"
    )

    steps = [
        {
            "title": "Bước 1: Tọa độ đầu công tác M (Động học thuận)",
            "latex": rf"M(x, y, z) = \left({M_exact[0]:.4f},\; {M_exact[1]:.4f},\; {M_exact[2]:.4f}\right)\text{{ m}}",
        },
        {
            "title": "Bước 2: Ma trận Jacobian tại cấu hình hiện tại & định thức giải tích",
            "text": "Rút gọn định thức Jacobian bằng SymPy cho thấy kỳ dị chỉ xảy ra khi r = 0 (vai) hoặc sin(θ₃) = 0 (khuỷu tay):",
            "latex": (
                J_mat_latex
                + r", \quad \det(J) = -r L_2 L_3 \sin\theta_3 \approx "
                + rf"{detJ_exact:.5f}\text{{ m}}^3"
            ),
        },
        {
            "title": "Bước 3: Vận tốc dài đầu công tác v = J θ̇",
            "latex": (
                rf"\vec{{v}} = J\dot{{\theta}} = \left[{v_exact[0]:.4f},\; {v_exact[1]:.4f},\; {v_exact[2]:.4f}\right]^T\text{{ m/s}}, \quad"
                rf"\|\vec{{v}}\| = {speed_exact:.4f}\text{{ m/s}}"
            ),
        },
    ]

    metrics = [
        {"label": "Vị trí M (m)", "value": f"({M_exact[0]:.4f}, {M_exact[1]:.4f}, {M_exact[2]:.4f})"},
        {"label": "Định thức det(J)", "value": f"{detJ_exact:.5f} m³"},
        {"label": "Tốc độ ‖v‖", "value": f"{speed_exact:.4f} m/s"},
        {"label": "Số điểm kỳ dị phát hiện", "value": f"{len(sing_df)} điểm"},
    ]

    sing_status = (
        "Cấu hình hiện tại **nằm ngoài điểm kỳ dị** (det(J) ≠ 0), tay máy điều khiển ổn định."
        if abs(detJ_exact) > 1e-4
        else "CẢNH BÁO: Cấu hình hiện tại **rất gần hoặc trùng điểm kỳ dị** (det(J) ≈ 0), robot mất bậc tự do cục bộ!"
    )
    shoulder_note = (
        f"Tại θ₂ = {th2_deg:g}°, phát hiện thêm {len(shoulder_found)} điểm kỳ dị vai (r = 0)."
        if shoulder_found
        else f"Tại θ₂ = {th2_deg:g}°, |-(L₂/L₃)cos θ₂| = {abs(rhs):.3f} > 1 nên không xuất hiện kỳ dị vai."
    )
    conclusion = f"{sing_status} {shoulder_note} Tốc độ đầu hàn đạt **{speed_exact:.4f} m/s**."

    # --- 4. Vẽ đồ thị 3D khung tay máy & 2D det(J) theo θ3 ---
    fig, axes = create_mixed_figure(["3d", None], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes

    P0 = np.array([0.0, 0.0, 0.0])
    P1 = np.array([0.0, 0.0, L1])
    P2 = np.array([
        L2 * np.cos(th2) * np.cos(th1),
        L2 * np.cos(th2) * np.sin(th1),
        L1 + L2 * np.sin(th2),
    ])
    P3 = M_exact

    pts = np.vstack([P0, P1, P2, P3])
    ax1.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=PALETTE["primary"], lw=4.0, solid_capstyle="round", label="Khung tay máy 3R")
    ax1.scatter(pts[:3, 0], pts[:3, 1], pts[:3, 2], color=PALETTE["dark"], s=65, zorder=8, label="Các khớp xoay")
    ax1.scatter([P3[0]], [P3[1]], [P3[2]], color=PALETTE["accent"], edgecolor="black", s=110, zorder=10, label="Đầu công tác M")

    # Hình chiếu xuống mặt phẳng xy
    ax1.plot([0, P3[0]], [0, P3[1]], [0, 0], ls="--", color=PALETTE["muted"], lw=1.2)
    ax1.plot([P3[0], P3[0]], [P3[1], P3[1]], [0, P3[2]], ls=":", color=PALETTE["muted"], lw=1.2)

    # Vectơ vận tốc 3D tại P3
    v_scale = 0.35 * (L1 + L2 + L3) / max(speed_exact, 0.25)
    ax1.quiver(
        P3[0], P3[1], P3[2],
        v_exact[0] * v_scale, v_exact[1] * v_scale, v_exact[2] * v_scale,
        color=PALETTE["secondary"], lw=2.5, arrow_length_ratio=0.25, label="Vectơ vận tốc v",
    )

    reach = (L2 + L3) * 1.15
    ax1.set_xlim(-reach, reach)
    ax1.set_ylim(-reach, reach)
    ax1.set_zlim(0, L1 + L2 + L3 + 0.2)
    style_3d_axes(ax1, "x (m)", "y (m)", "z (m)", "Mô hình 3D Robot hàn 3-DOF & Vận tốc đầu hàn", elev=22, azim=-45)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Subplot 2: det(J) theo θ3 ∈ [-180°, 180°]
    th3_grid_deg = np.linspace(-180.0, 180.0, 400)
    th3_grid_rad = np.deg2rad(th3_grid_deg)
    r_grid = L2 * np.cos(th2) + L3 * np.cos(th2 + th3_grid_rad)
    det_grid = -r_grid * L2 * L3 * np.sin(th3_grid_rad)

    ax2.plot(th3_grid_deg, det_grid, color=PALETTE["primary"], lw=2.3, label="det(J) theo θ₃")
    ax2.axhline(0.0, color=PALETTE["dark"], lw=1.0, ls="--")

    # Đánh dấu tất cả điểm kỳ dị bằng chấm đỏ
    sing_angles = sorted(list({round(a, 4) for a, _ in singularities}))
    ax2.scatter(sing_angles, [0.0] * len(sing_angles), color=PALETTE["accent"], edgecolor="black", s=85, zorder=9, label="Điểm kỳ dị (det J = 0)")
    for ang in sing_angles:
        ax2.annotate(f"{ang:.1f}°", xy=(ang, 0.0), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.0, color=PALETTE["accent"], fontweight="bold")

    # Điểm làm việc hiện tại
    ax2.scatter([th3_deg], [detJ_exact], color="#16A34A", edgecolor="black", marker="D", s=95, zorder=10, label=f"Hiện tại: θ₃={th3_deg:g}°")

    ax2.set_xlim(-192, 192)
    style_2d_axes(ax2, "Góc khớp θ₃ (độ)", "det(J) (m³)", f"Phân tích kỳ dị det(J) theo θ₃ (cố định θ₂ = {th2_deg:g}°)", equal=False, grid=True)
    ax2.legend(loc="best", fontsize=8.2)

    fig.tight_layout()

    return {
        "ok": True,
        "error_msg": None,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [{"title": "Danh sách toàn bộ điểm kỳ dị phát hiện trên θ₃ ∈ [-180°, 180°]", "df": sing_df}],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "bai_03_robot_3dof_jacobian.png",
    }


# =============================================================================
# BÀI 15: ƯỚC LƯỢNG NĂNG LƯỢNG BẰNG KHAI TRIỂN TAYLOR BẬC 2
# =============================================================================
def solve_prob_15(params: Dict[str, Any]) -> Dict[str, Any]:
    x0 = float(params["x0"])
    y0 = float(params["y0"])

    # --- 1. Giải giải tích SymPy ---
    x, y = sp.symbols("x y", real=True)
    f_sym = sp.exp(x + 2 * y)

    f00 = f_sym.subs({x: 0, y: 0})
    fx00 = sp.diff(f_sym, x).subs({x: 0, y: 0})
    fy00 = sp.diff(f_sym, y).subs({x: 0, y: 0})
    fxx00 = sp.diff(f_sym, x, 2).subs({x: 0, y: 0})
    fxy00 = sp.diff(f_sym, x, y).subs({x: 0, y: 0})
    fyy00 = sp.diff(f_sym, y, 2).subs({x: 0, y: 0})

    T2_sym = sp.expand(
        f00
        + fx00 * x
        + fy00 * y
        + sp.Rational(1, 2) * (fxx00 * x**2 + 2 * fxy00 * x * y + fyy00 * y**2)
    )

    f_exact = float(f_sym.subs({x: x0, y: y0}))
    T2_val = float(T2_sym.subs({x: x0, y: y0}))
    abs_err = abs(f_exact - T2_val)
    rel_err = _rel_err_pct(f_exact, T2_val)

    # --- 2. Kiểm chứng số (tính đạo hàm tại gốc bằng sai phân trung tâm) ---
    h = 1e-4

    def f_fn(xv: float, yv: float) -> float:
        return float(np.exp(xv + 2.0 * yv))

    fx_num = (f_fn(h, 0) - f_fn(-h, 0)) / (2 * h)
    fy_num = (f_fn(0, h) - f_fn(0, -h)) / (2 * h)
    fxx_num = (f_fn(h, 0) - 2 * f_fn(0, 0) + f_fn(-h, 0)) / (h**2)
    fyy_num = (f_fn(0, h) - 2 * f_fn(0, 0) + f_fn(0, -h)) / (h**2)
    fxy_num = (f_fn(h, h) - f_fn(h, -h) - f_fn(-h, h) + f_fn(-h, -h)) / (4 * h**2)
    T2_num = 1.0 + fx_num * x0 + fy_num * y0 + 0.5 * (fxx_num * x0**2 + 2 * fxy_num * x0 * y0 + fyy_num * y0**2)

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Giá trị thực f(x₀, y₀)", "Giải tích": f"{f_exact:.6f}", "Kiểm chứng số": f"{f_fn(x0, y0):.6f}", "Sai số tương đối (%)": "0.00e+00", "Đơn vị": "—"},
            {"Đại lượng": "Xấp xỉ Taylor bậc 2 T₂(x₀, y₀)", "Giải tích": f"{T2_val:.6f}", "Kiểm chứng số": f"{T2_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(T2_val, T2_num):.2e}", "Đơn vị": "—"},
            {"Đại lượng": "Sai số cắt cụt |f - T₂|", "Giải tích": f"{abs_err:.6f}", "Kiểm chứng số": f"{abs(f_fn(x0, y0) - T2_num):.6f}", "Sai số tương đối (%)": f"{rel_err:.4f}% (so với f)", "Đơn vị": "—"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Tính các đạo hàm riêng đến cấp 2 tại tâm khai triển (0, 0)",
            "latex": (
                r"f(0,0)=1,\quad f_x(0,0)=1,\quad f_y(0,0)=2,\quad "
                r"f_{xx}(0,0)=1,\quad f_{xy}(0,0)=2,\quad f_{yy}(0,0)=4"
            ),
        },
        {
            "title": "Bước 2: Đa thức Taylor bậc 2 quanh gốc (0, 0)",
            "latex": r"T_2(x, y) = 1 + x + 2y + \frac{1}{2}\left(x^2 + 4xy + 4y^2\right)",
        },
        {
            "title": f"Bước 3: Ước lượng tại điểm ({x0:g}, {y0:g}) và đánh giá sai số",
            "latex": (
                rf"T_2({x0:g}, {y0:g}) = {T2_val:.6f}, \qquad "
                rf"f({x0:g}, {y0:g}) = e^{{{x0 + 2*y0:g}}} \approx {f_exact:.6f}, \qquad "
                rf"\Delta = |f - T_2| \approx {abs_err:.6f}\; ({rel_err:.2f}\%)"
            ),
        },
    ]

    metrics = [
        {"label": "Giá trị xấp xỉ T₂", "value": f"{T2_val:.5f}"},
        {"label": "Giá trị thực f(x₀, y₀)", "value": f"{f_exact:.5f}"},
        {"label": "Sai số tuyệt đối Δ", "value": f"{abs_err:.5f}"},
        {"label": "Sai số tương đối", "value": f"{rel_err:.2f}%"},
    ]

    conclusion = (
        f"Tại điểm ({x0:g}, {y0:g}), đa thức Taylor bậc 2 cho ước lượng **T₂ = {T2_val:.5f}** so với giá trị chính xác "
        f"**f = {f_exact:.5f}**, sai số tuyệt đối **Δ = {abs_err:.5f}** ({rel_err:.2f}%). "
        "Khai triển Taylor bậc 2 có độ chính xác cao khi điểm khảo sát ở lân cận gốc (0, 0) và sai số tăng theo bậc 3 của khoảng cách ‖(x, y)‖."
    )

    # --- 3. Vẽ đồ thị 3D chồng mặt & 2D bản đồ sai số ---
    fig, axes = create_mixed_figure(["3d", None], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes

    span_x = max(0.55, abs(x0) * 1.8)
    span_y = max(0.55, abs(y0) * 1.8)
    xg = np.linspace(-span_x, span_x, 70)
    yg = np.linspace(-span_y, span_y, 70)
    X, Y = np.meshgrid(xg, yg)
    F_grid = np.exp(X + 2.0 * Y)
    T2_grid = 1.0 + X + 2.0 * Y + 0.5 * (X**2 + 4.0 * X * Y + 4.0 * Y**2)
    ERR_grid = np.abs(F_grid - T2_grid)

    ax1.plot_surface(X, Y, F_grid, cmap="Blues", alpha=0.68, edgecolor="none")
    ax1.plot_wireframe(X, Y, T2_grid, rstride=7, cstride=7, color=PALETTE["accent"], linewidth=0.9, alpha=0.85, label="Mặt Taylor T₂(x, y)")
    ax1.scatter([0], [0], [1.0], color=PALETTE["dark"], s=65, label="Tâm khai triển (0, 0)")
    ax1.scatter([x0], [y0], [f_exact], color="#16A34A", edgecolor="black", s=85, zorder=10, label=f"Điểm ({x0:g}, {y0:g})")
    # Vẽ đoạn nối biểu thị sai số Δ
    ax1.plot([x0, x0], [y0, y0], [T2_val, f_exact], color=PALETTE["accent"], lw=2.5)
    style_3d_axes(ax1, "x", "y", "Giá trị hàm", "So sánh 3D: f(x, y) (mặt xanh) và T₂(x, y) (lưới đỏ)", elev=24, azim=-130)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Subplot 2: Bản đồ sai số tuyệt đối |f - T2|
    cf = ax2.contourf(X, Y, ERR_grid, levels=22, cmap="magma_r")
    cs = ax2.contour(X, Y, ERR_grid, levels=8, colors="#334155", linewidths=0.7, alpha=0.7)
    ax2.clabel(cs, inline=True, fontsize=8, fmt="%.3f")
    fig.colorbar(cf, ax=ax2, fraction=0.046, pad=0.04, label="Sai số tuyệt đối |f - T₂|")

    ax2.scatter([0], [0], color="white", edgecolor="black", s=70, zorder=8, label="Tâm (0, 0)")
    ax2.scatter([x0], [y0], color="#22C55E", edgecolor="black", marker="*", s=200, zorder=10, label=f"({x0:g}, {y0:g}): Δ={abs_err:.4f}")
    style_2d_axes(ax2, "x", "y", "Bản đồ sai số xấp xỉ |f(x, y) - T₂(x, y)|", equal=True, grid=True)
    ax2.legend(loc="upper left", fontsize=8.3)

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
        "fig_filename": "bai_15_khai_trien_taylor_bac2.png",
    }
"""
core/diff_fields.py
Giải và vẽ đồ thị cho nhóm bài toán Trường vô hướng & Trường vectơ vi phân:
- Bài 1: Tập trung ứng suất quanh lỗ chốt (Gradient & Đạo hàm hướng)
- Bài 17: Tính nén được của dòng lưu chất 3D (Divergence)
- Bài 18: Mật độ dòng nhiệt trên tấm kim loại (Gradient, Fourier & Laplace)
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
import sympy as sp
from matplotlib.patches import Circle

from utils.plotter import (
    PALETTE,
    create_figure,
    create_mixed_figure,
    style_2d_axes,
    style_3d_axes,
)


def _rel_err_pct(exact: float, num: float) -> float:
    """Tính sai số tương đối (%) an toàn khi giá trị giải tích gần 0."""
    if abs(exact) > 1e-12:
        return abs(num - exact) / abs(exact) * 100.0
    return abs(num - exact) * 100.0


# =============================================================================
# BÀI 1: TẬP TRUNG ỨNG SUẤT QUANH LỖ CHỐT
# =============================================================================
def solve_prob_01(params: Dict[str, Any]) -> Dict[str, Any]:
    sigma0 = float(params["sigma0"])
    R = float(params["R"])
    xM = float(params["xM"])
    yM = float(params["yM"])
    ux = float(params["ux"])
    uy = float(params["uy"])

    rM = float(np.hypot(xM, yM))
    u_norm = float(np.hypot(ux, uy))

    if rM < R - 1e-12:
        return {
            "ok": False,
            "error_msg": (
                f"Điểm khảo sát M({xM:.4f}, {yM:.4f}) có bán kính r = {rM:.4f} m < R = {R:.4f} m "
                "(nằm bên trong lỗ chốt, ngoài miền xác định x² + y² ≥ R²). "
                "Vui lòng điều chỉnh tọa độ M hoặc giảm bán kính R."
            ),
        }
    if u_norm < 1e-12:
        return {
            "ok": False,
            "error_msg": "Vectơ hướng u = (0, 0) không hợp lệ (độ dài bằng 0). Vui lòng nhập vectơ khác 0.",
        }

    # --- 1. Giải giải tích bằng SymPy ---
    x, y, s0_sym, R_sym = sp.symbols("x y sigma_0 R", real=True, positive=True)
    sigma_sym = s0_sym * (1 + R_sym**2 / (x**2 + y**2))
    dsig_dx_sym = sp.simplify(sp.diff(sigma_sym, x))
    dsig_dy_sym = sp.simplify(sp.diff(sigma_sym, y))

    subs_map = {s0_sym: sigma0, R_sym: R, x: xM, y: yM}
    sigma_val = float(sigma_sym.subs(subs_map))
    gx_exact = float(dsig_dx_sym.subs(subs_map))
    gy_exact = float(dsig_dy_sym.subs(subs_map))
    grad_norm_exact = float(np.hypot(gx_exact, gy_exact))

    u_hat_x = ux / u_norm
    u_hat_y = uy / u_norm
    du_exact = gx_exact * u_hat_x + gy_exact * u_hat_y
    sigma_max = 2.0 * sigma0

    # --- 2. Kiểm chứng số bằng sai phân trung tâm bước h = 1e-6 ---
    h = 1e-6

    def sigma_fn(xv: float, yv: float) -> float:
        return sigma0 * (1.0 + (R**2) / (xv**2 + yv**2))

    sigma_num = sigma_fn(xM, yM)
    gx_num = (sigma_fn(xM + h, yM) - sigma_fn(xM - h, yM)) / (2.0 * h)
    gy_num = (sigma_fn(xM, yM + h) - sigma_fn(xM, yM - h)) / (2.0 * h)
    grad_norm_num = float(np.hypot(gx_num, gy_num))
    du_num = (
        sigma_fn(xM + h * u_hat_x, yM + h * u_hat_y)
        - sigma_fn(xM - h * u_hat_x, yM - h * u_hat_y)
    ) / (2.0 * h)

    # --- 3. Bảng so sánh & các bước giải ---
    comparison_df = pd.DataFrame(
        [
            {
                "Đại lượng": "Ứng suất σ(M)",
                "Giải tích": f"{sigma_val:.6f}",
                "Kiểm chứng số": f"{sigma_num:.6f}",
                "Sai số tương đối (%)": f"{_rel_err_pct(sigma_val, sigma_num):.2e}",
                "Đơn vị": "MPa",
            },
            {
                "Đại lượng": "∂σ/∂x tại M",
                "Giải tích": f"{gx_exact:.6f}",
                "Kiểm chứng số": f"{gx_num:.6f}",
                "Sai số tương đối (%)": f"{_rel_err_pct(gx_exact, gx_num):.2e}",
                "Đơn vị": "MPa/m",
            },
            {
                "Đại lượng": "∂σ/∂y tại M",
                "Giải tích": f"{gy_exact:.6f}",
                "Kiểm chứng số": f"{gy_num:.6f}",
                "Sai số tương đối (%)": f"{_rel_err_pct(gy_exact, gy_num):.2e}",
                "Đơn vị": "MPa/m",
            },
            {
                "Đại lượng": "Độ lớn ‖∇σ(M)‖",
                "Giải tích": f"{grad_norm_exact:.6f}",
                "Kiểm chứng số": f"{grad_norm_num:.6f}",
                "Sai số tương đối (%)": f"{_rel_err_pct(grad_norm_exact, grad_norm_num):.2e}",
                "Đơn vị": "MPa/m",
            },
            {
                "Đại lượng": "Đạo hàm hướng D_u σ(M)",
                "Giải tích": f"{du_exact:.6f}",
                "Kiểm chứng số": f"{du_num:.6f}",
                "Sai số tương đối (%)": f"{_rel_err_pct(du_exact, du_num):.2e}",
                "Đơn vị": "MPa/m",
            },
        ]
    )

    steps = [
        {
            "title": "Bước 1: Kiểm tra miền xác định và giá trị ứng suất tại M",
            "text": f"Khoảng cách từ tâm lỗ đến điểm M là r = {rM:.4f} m ≥ R = {R:.4f} m (hợp lệ).",
            "latex": (
                rf"r_M = \sqrt{{{xM}^2 + {yM}^2}} = {rM:.4f}\text{{ m}} \ge R = {R:.4f}\text{{ m}}"
                rf" \implies \sigma(M) = {sigma0}\left(1 + \frac{{{R}^2}}{{{rM**2:.6f}}}\right) = {sigma_val:.4f}\text{{ MPa}}"
            ),
        },
        {
            "title": "Bước 2: Tính vectơ Gradient ∇σ(x, y) bằng SymPy",
            "text": "Đạo hàm riêng theo x và y hướng ngược chiều bán kính (chỉ thẳng về phía tâm lỗ chốt):",
            "latex": (
                rf"\nabla\sigma(x,y) = \left({sp.latex(dsig_dx_sym)},\; {sp.latex(dsig_dy_sym)}\right)"
                rf" \implies \nabla\sigma(M) = \left({gx_exact:.4f},\; {gy_exact:.4f}\right)\text{{ MPa/m}}"
            ),
        },
        {
            "title": "Bước 3: Chuẩn hóa vectơ hướng và tính đạo hàm theo hướng D_u σ(M)",
            "text": "Bắt buộc chuẩn hóa vectơ hướng thành vectơ đơn vị trước khi lấy tích vô hướng:",
            "latex": (
                rf"\hat{{u}} = \frac{{\vec{{u}}}}{{\|\vec{{u}}\|}} = \left({u_hat_x:.6f},\; {u_hat_y:.6f}\right), \quad"
                rf"D_u\sigma(M) = \nabla\sigma(M)\cdot\hat{{u}} = {du_exact:.4f}\text{{ MPa/m}}"
            ),
        },
        {
            "title": "Bước 4: Ứng suất cực đại tại biên lỗ chốt",
            "text": "Do σ(r) nghịch biến theo bán kính r, giá trị lớn nhất luôn đạt tại mép lỗ r = R:",
            "latex": rf"\sigma_{{\max}} = \sigma(r = R) = \sigma_0(1 + 1) = 2\sigma_0 = {sigma_max:.2f}\text{{ MPa}}",
        },
    ]

    metrics = [
        {"label": "Ứng suất σ(M)", "value": f"{sigma_val:.2f} MPa"},
        {"label": "Độ lớn ‖∇σ(M)‖", "value": f"{grad_norm_exact:.2f} MPa/m"},
        {"label": "Đạo hàm hướng D_u σ(M)", "value": f"{du_exact:.2f} MPa/m"},
        {"label": "Ứng suất cực đại σ_max", "value": f"{sigma_max:.2f} MPa"},
    ]

    conclusion = (
        f"Tại điểm M({xM:.3f}, {yM:.3f}) m, ứng suất đạt **{sigma_val:.2f} MPa** "
        f"(bằng {sigma_val / sigma0:.2f} lần ứng suất danh nghĩa). "
        f"Tốc độ biến thiên mạnh nhất là **{grad_norm_exact:.2f} MPa/m** hướng thẳng về tâm lỗ. "
        f"Theo hướng u = ({ux:g}, {uy:g}), tốc độ biến thiên ứng suất là **{du_exact:.2f} MPa/m**. "
        f"Mép lỗ chốt r = R là vùng nguy hiểm nhất với hệ số tập trung ứng suất bằng 2 (σ_max = **{sigma_max:.2f} MPa**)."
    )

    # --- 4. Vẽ đồ thị 2D & 3D ---
    fig, axes = create_mixed_figure([None, "3d"], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes

    L_plot = max(3.2 * R, 1.55 * max(abs(xM), abs(yM), R))
    xg = np.linspace(-L_plot, L_plot, 240)
    yg = np.linspace(-L_plot, L_plot, 240)
    X, Y = np.meshgrid(xg, yg)
    R2 = X**2 + Y**2
    Z = np.where(R2 >= R**2, sigma0 * (1.0 + R**2 / np.maximum(R2, 1e-12)), np.nan)

    cf = ax1.contourf(X, Y, Z, levels=24, cmap="inferno")
    cbar1 = fig.colorbar(cf, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label("Ứng suất σ (MPa)")

    # Lỗ chốt màu trắng
    hole = Circle((0.0, 0.0), R, facecolor="white", edgecolor=PALETTE["dark"], linewidth=1.8, zorder=5)
    ax1.add_patch(hole)
    ax1.text(0.0, 0.0, "Lỗ chốt\n(r < R)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["dark"], zorder=6)

    # Trường vectơ Gradient (chuẩn hóa độ dài hiển thị để dễ quan sát hướng)
    xq = np.linspace(-L_plot * 0.88, L_plot * 0.88, 13)
    yq = np.linspace(-L_plot * 0.88, L_plot * 0.88, 13)
    XQ, YQ = np.meshgrid(xq, yq)
    RQ2 = XQ**2 + YQ**2
    mask_q = RQ2 >= (1.18 * R) ** 2
    GXQ = np.where(mask_q, -2.0 * sigma0 * R**2 * XQ / np.maximum(RQ2**2, 1e-18), np.nan)
    GYQ = np.where(mask_q, -2.0 * sigma0 * R**2 * YQ / np.maximum(RQ2**2, 1e-18), np.nan)
    GNQ = np.hypot(GXQ, GYQ)
    ax1.quiver(
        XQ, YQ,
        GXQ / np.maximum(GNQ, 1e-12),
        GYQ / np.maximum(GNQ, 1e-12),
        color="white", alpha=0.82, scale=22, width=0.0038, zorder=4,
    )

    # Đánh dấu điểm M, hướng ∇σ(M) và hướng û
    arrow_len = 0.24 * L_plot
    ax1.scatter([xM], [yM], color="#22C55E", edgecolor="black", s=85, zorder=8, label=f"Điểm M({xM:.3f}, {yM:.3f})")
    if grad_norm_exact > 1e-12:
        ax1.annotate(
            "",
            xy=(xM + arrow_len * gx_exact / grad_norm_exact, yM + arrow_len * gy_exact / grad_norm_exact),
            xytext=(xM, yM),
            arrowprops=dict(arrowstyle="->", color="#38BDF8", lw=2.4),
            zorder=9,
        )
    ax1.annotate(
        "",
        xy=(xM + arrow_len * u_hat_x, yM + arrow_len * u_hat_y),
        xytext=(xM, yM),
        arrowprops=dict(arrowstyle="->", color="#FACC15", lw=2.2, ls="--"),
        zorder=9,
    )
    # Chú giải giả cho mũi tên
    ax1.plot([], [], color="#38BDF8", lw=2.4, label="Hướng ∇σ(M)")
    ax1.plot([], [], color="#FACC15", lw=2.2, ls="--", label="Hướng đơn vị û")

    style_2d_axes(ax1, "x (m)", "y (m)", "Bản đồ ứng suất 2D & trường Gradient ∇σ", equal=True, grid=False)
    ax1.set_xlim(-L_plot, L_plot)
    ax1.set_ylim(-L_plot, L_plot)
    ax1.legend(loc="upper right", fontsize=8.2)

    # Subplot 2: Mặt 3D dùng lưới tọa độ cực để biên lỗ tròn mượt
    r_3d = np.linspace(R, L_plot, 70)
    th_3d = np.linspace(0, 2 * np.pi, 100)
    RR, TT = np.meshgrid(r_3d, th_3d)
    X3 = RR * np.cos(TT)
    Y3 = RR * np.sin(TT)
    Z3 = sigma0 * (1.0 + (R**2) / (RR**2))

    surf = ax2.plot_surface(X3, Y3, Z3, cmap="inferno", edgecolor="none", alpha=0.92, antialiased=True)
    ax2.scatter([xM], [yM], [sigma_val], color="#22C55E", edgecolor="black", s=70, zorder=10, label="M(x_M, y_M, σ)")
    fig.colorbar(surf, ax=ax2, shrink=0.68, pad=0.08, label="σ (MPa)")
    style_3d_axes(ax2, "x (m)", "y (m)", "σ (MPa)", "Mặt phân bố ứng suất 3D quanh lỗ chốt", elev=28, azim=-50)
    ax2.legend(loc="upper right", fontsize=8.5)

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
        "fig_filename": "bai_01_tap_trung_ung_suat.png",
    }


# =============================================================================
# BÀI 17: TÍNH NÉN ĐƯỢC CỦA DÒNG LƯU CHẤT 3D (DIVERGENCE)
# =============================================================================
def solve_prob_17(params: Dict[str, Any]) -> Dict[str, Any]:
    xM = float(params["xM"])
    yM = float(params["yM"])
    zM = float(params["zM"])

    # --- 1. Giải giải tích SymPy ---
    x, y, z = sp.symbols("x y z", real=True)
    vx_sym = sp.exp(x)
    vy_sym = y * z
    vz_sym = -y * z**2

    dvx_dx = sp.diff(vx_sym, x)
    dvy_dy = sp.diff(vy_sym, y)
    dvz_dz = sp.diff(vz_sym, z)
    div_sym = sp.simplify(dvx_dx + dvy_dy + dvz_dz)

    subs_map = {x: xM, y: yM, z: zM}
    vx_val = float(vx_sym.subs(subs_map))
    vy_val = float(vy_sym.subs(subs_map))
    vz_val = float(vz_sym.subs(subs_map))

    t1_ex = float(dvx_dx.subs(subs_map))
    t2_ex = float(dvy_dy.subs(subs_map))
    t3_ex = float(dvz_dz.subs(subs_map))
    div_exact = float(div_sym.subs(subs_map))

    # --- 2. Kiểm chứng số bằng sai phân trung tâm h = 1e-6 ---
    h = 1e-6
    t1_num = (np.exp(xM + h) - np.exp(xM - h)) / (2.0 * h)
    t2_num = ((yM + h) * zM - (yM - h) * zM) / (2.0 * h)
    t3_num = (-yM * (zM + h) ** 2 - (-yM * (zM - h) ** 2)) / (2.0 * h)
    div_num = float(t1_num + t2_num + t3_num)

    # Phân loại vật lý
    if abs(div_exact) < 1e-9:
        flow_state = "Không nén được cục bộ (∇·v = 0)"
        vol_behavior = "thể tích phần tử lưu chất bảo toàn"
    elif div_exact > 0:
        flow_state = "Nén được – Đang giãn nở (∇·v > 0)"
        vol_behavior = "phần tử lưu chất đang giãn nở thể tích (nguồn dương cục bộ)"
    else:
        flow_state = "Nén được – Đang bị nén (∇·v < 0)"
        vol_behavior = "phần tử lưu chất đang bị nén co thể tích (hố hút cục bộ)"

    comparison_df = pd.DataFrame(
        [
            {
                "Đại lượng": "∂v_x/∂x = eˣ",
                "Giải tích": f"{t1_ex:.6f}",
                "Kiểm chứng số": f"{t1_num:.6f}",
                "Sai số tương đối (%)": f"{_rel_err_pct(t1_ex, t1_num):.2e}",
                "Đơn vị": "s⁻¹",
            },
            {
                "Đại lượng": "∂v_y/∂y = z",
                "Giải tích": f"{t2_ex:.6f}",
                "Kiểm chứng số": f"{t2_num:.6f}",
                "Sai số tương đối (%)": f"{_rel_err_pct(t2_ex, t2_num):.2e}",
                "Đơn vị": "s⁻¹",
            },
            {
                "Đại lượng": "∂v_z/∂z = -2yz",
                "Giải tích": f"{t3_ex:.6f}",
                "Kiểm chứng số": f"{t3_num:.6f}",
                "Sai số tương đối (%)": f"{_rel_err_pct(t3_ex, t3_num):.2e}",
                "Đơn vị": "s⁻¹",
            },
            {
                "Đại lượng": "Độ phân kỳ ∇·v(M)",
                "Giải tích": f"{div_exact:.6f}",
                "Kiểm chứng số": f"{div_num:.6f}",
                "Sai số tương đối (%)": f"{_rel_err_pct(div_exact, div_num):.2e}",
                "Đơn vị": "s⁻¹",
            },
        ]
    )

    steps = [
        {
            "title": "Bước 1: Tính các đạo hàm riêng theo định nghĩa toán tử Divergence",
            "latex": (
                r"\nabla \cdot \vec{v} = \frac{\partial v_x}{\partial x} + \frac{\partial v_y}{\partial y} + \frac{\partial v_z}{\partial z}"
                rf" = {sp.latex(dvx_dx)} + ({sp.latex(dvy_dy)}) + ({sp.latex(dvz_dz)}) = {sp.latex(div_sym)}"
            ),
        },
        {
            "title": f"Bước 2: Thay tọa độ điểm M({xM:g}, {yM:g}, {zM:g})",
            "latex": (
                rf"\left.\nabla \cdot \vec{{v}}\right|_M = e^{{{xM:g}}} + ({zM:g}) - 2({yM:g})({zM:g})"
                rf" = {t1_ex:.4f} + ({t2_ex:.4f}) + ({t3_ex:.4f}) = {div_exact:.4f}\text{{ s}}^{{-1}}"
            ),
        },
        {
            "title": "Bước 3: Vận tốc lưu chất tại M và tiêu chuẩn tính nén được",
            "text": "Dòng chảy không nén được đòi hỏi ∇·v ≡ 0 trên toàn miền. Vì ∇·v(M) xác định tốc độ biến dạng thể tích tương đối (1/V)(dV/dt):",
            "latex": rf"\vec{{v}}(M) = \left({vx_val:.4f},\; {vy_val:.4f},\; {vz_val:.4f}\right)\text{{ m/s}}, \quad \nabla\cdot\vec{{v}}(M) = {div_exact:.4f}\text{{ s}}^{{-1}}",
        },
    ]

    metrics = [
        {"label": "Độ phân kỳ ∇·v(M)", "value": f"{div_exact:.4f} s⁻¹"},
        {"label": "Tốc độ ‖v(M)‖", "value": f"{np.linalg.norm([vx_val, vy_val, vz_val]):.4f} m/s"},
        {"label": "Trạng thái dòng chảy", "value": "Giãn nở" if div_exact > 1e-9 else ("Bị nén" if div_exact < -1e-9 else "Bảo toàn")},
    ]

    conclusion = (
        f"Tại điểm M({xM:g}, {yM:g}, {zM:g}), độ phân kỳ đạt **∇·v = {div_exact:.4f} s⁻¹** → **{flow_state}**. "
        f"Về mặt vật lý, {vol_behavior} với suất biến dạng thể tích tương đối bằng {div_exact:.4f} s⁻¹."
    )

    # --- 3. Vẽ đồ thị 3D quiver & 2D lát cắt div(v) ---
    fig, axes = create_mixed_figure(["3d", None], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes

    span = 1.5
    xs = np.linspace(xM - span, xM + span, 5)
    ys = np.linspace(yM - span, yM + span, 5)
    zs = np.linspace(zM - span, zM + span, 5)
    X3, Y3, Z3 = np.meshgrid(xs, ys, zs)
    VX = np.exp(X3)
    VY = Y3 * Z3
    VZ = -Y3 * (Z3**2)
    VMAG = np.sqrt(VX**2 + VY**2 + VZ**2)
    VMAG_safe = np.maximum(VMAG, 1e-9)

    ax1.quiver(
        X3, Y3, Z3,
        VX / VMAG_safe, VY / VMAG_safe, VZ / VMAG_safe,
        length=0.45, color=PALETTE["primary"], alpha=0.72, arrow_length_ratio=0.32, linewidth=1.0,
    )
    ax1.scatter([xM], [yM], [zM], color=PALETTE["accent"], edgecolor="black", s=95, zorder=10, label=f"M({xM:g}, {yM:g}, {zM:g})")
    style_3d_axes(ax1, "x (m)", "y (m)", "z (m)", "Trường vectơ vận tốc 3D quanh điểm M", elev=24, azim=-48)
    ax1.legend(loc="upper right")

    # Subplot 2: 2D contourf của div(v) tại lát cắt z = zM
    span2 = 2.0
    xg = np.linspace(xM - span2, xM + span2, 160)
    yg = np.linspace(yM - span2, yM + span2, 160)
    X2, Y2 = np.meshgrid(xg, yg)
    DIV2 = np.exp(X2) + zM - 2.0 * Y2 * zM

    cf = ax2.contourf(X2, Y2, DIV2, levels=24, cmap="RdBu_r")
    cbar = fig.colorbar(cf, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("div(v) = ∇·v (s⁻¹)")

    if np.nanmin(DIV2) < 0 < np.nanmax(DIV2):
        cs0 = ax2.contour(X2, Y2, DIV2, levels=[0.0], colors=["black"], linewidths=1.8, linestyles="--")
        ax2.clabel(cs0, fmt="∇·v = 0", fontsize=8.5)

    ax2.scatter([xM], [yM], color=PALETTE["accent"], edgecolor="white", linewidth=1.5, s=110, zorder=8)
    ax2.annotate(
        f"M({xM:g}, {yM:g})\n∇·v = {div_exact:.2f} s⁻¹",
        xy=(xM, yM),
        xytext=(xM + 0.35, yM + 0.35),
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["accent"], alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=1.4),
    )
    style_2d_axes(ax2, "x (m)", "y (m)", f"Phân bố độ phân kỳ ∇·v tại lát cắt z = {zM:g} m", equal=True, grid=True)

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
        "fig_filename": "bai_17_divergence_luu_chat_3d.png",
    }


# =============================================================================
# BÀI 18: MẬT ĐỘ DÒNG NHIỆT TRÊN TẤM KIM LOẠI (GRADIENT & FOURIER)
# =============================================================================
def solve_prob_18(params: Dict[str, Any]) -> Dict[str, Any]:
    T0 = float(params["T0"])
    ax_c = float(params["ax"])
    ay_c = float(params["ay"])
    k = float(params["k"])
    xM = float(params["xM"])
    yM = float(params["yM"])

    # --- 1. Giải giải tích SymPy ---
    x, y = sp.symbols("x y", real=True)
    T_sym = T0 - ax_c * x**2 - ay_c * y**2
    Tx_sym = sp.diff(T_sym, x)
    Ty_sym = sp.diff(T_sym, y)
    Txx_sym = sp.diff(Tx_sym, x)
    Tyy_sym = sp.diff(Ty_sym, y)
    lap_sym = sp.simplify(Txx_sym + Tyy_sym)

    qx_sym = -k * Tx_sym
    qy_sym = -k * Ty_sym
    qgen_sym = -k * lap_sym

    subs_map = {x: xM, y: yM}
    TM = float(T_sym.subs(subs_map))
    Tx_ex = float(Tx_sym.subs(subs_map))
    Ty_ex = float(Ty_sym.subs(subs_map))
    qx_ex = float(qx_sym.subs(subs_map))
    qy_ex = float(qy_sym.subs(subs_map))
    qmag_ex = float(np.hypot(qx_ex, qy_ex))
    lap_ex = float(lap_sym.subs(subs_map))
    qgen_ex = float(qgen_sym.subs(subs_map))

    # --- 2. Kiểm chứng số bằng sai phân trung tâm ---
    h = 1e-5

    def T_fn(xv: float, yv: float) -> float:
        return T0 - ax_c * xv**2 - ay_c * yv**2

    Tx_num = (T_fn(xM + h, yM) - T_fn(xM - h, yM)) / (2.0 * h)
    Ty_num = (T_fn(xM, yM + h) - T_fn(xM, yM - h)) / (2.0 * h)
    qx_num = -k * Tx_num
    qy_num = -k * Ty_num
    qmag_num = float(np.hypot(qx_num, qy_num))
    Txx_num = (T_fn(xM + h, yM) - 2.0 * T_fn(xM, yM) + T_fn(xM - h, yM)) / (h**2)
    Tyy_num = (T_fn(xM, yM + h) - 2.0 * T_fn(xM, yM) + T_fn(xM, yM - h)) / (h**2)
    lap_num = float(Txx_num + Tyy_num)
    qgen_num = -k * lap_num

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "∂T/∂x tại M", "Giải tích": f"{Tx_ex:.4f}", "Kiểm chứng số": f"{Tx_num:.4f}", "Sai số tương đối (%)": f"{_rel_err_pct(Tx_ex, Tx_num):.2e}", "Đơn vị": "K/m"},
            {"Đại lượng": "∂T/∂y tại M", "Giải tích": f"{Ty_ex:.4f}", "Kiểm chứng số": f"{Ty_num:.4f}", "Sai số tương đối (%)": f"{_rel_err_pct(Ty_ex, Ty_num):.2e}", "Đơn vị": "K/m"},
            {"Đại lượng": "Dòng nhiệt q_x(M)", "Giải tích": f"{qx_ex:.4f}", "Kiểm chứng số": f"{qx_num:.4f}", "Sai số tương đối (%)": f"{_rel_err_pct(qx_ex, qx_num):.2e}", "Đơn vị": "W/m²"},
            {"Đại lượng": "Dòng nhiệt q_y(M)", "Giải tích": f"{qy_ex:.4f}", "Kiểm chứng số": f"{qy_num:.4f}", "Sai số tương đối (%)": f"{_rel_err_pct(qy_ex, qy_num):.2e}", "Đơn vị": "W/m²"},
            {"Đại lượng": "Độ lớn ‖q(M)‖", "Giải tích": f"{qmag_ex:.4f}", "Kiểm chứng số": f"{qmag_num:.4f}", "Sai số tương đối (%)": f"{_rel_err_pct(qmag_ex, qmag_num):.2e}", "Đơn vị": "W/m²"},
            {"Đại lượng": "Laplace ∇²T", "Giải tích": f"{lap_ex:.4f}", "Kiểm chứng số": f"{lap_num:.4f}", "Sai số tương đối (%)": f"{_rel_err_pct(lap_ex, lap_num):.2e}", "Đơn vị": "K/m²"},
            {"Đại lượng": "Nguồn nhiệt nội q'''", "Giải tích": f"{qgen_ex:.4f}", "Kiểm chứng số": f"{qgen_num:.4f}", "Sai số tương đối (%)": f"{_rel_err_pct(qgen_ex, qgen_num):.2e}", "Đơn vị": "W/m³"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Tính Gradient nhiệt độ ∇T(x, y)",
            "latex": (
                rf"\nabla T(x,y) = \left({sp.latex(Tx_sym)},\; {sp.latex(Ty_sym)}\right)"
                rf" \implies \nabla T(M) = \left({Tx_ex:.2f},\; {Ty_ex:.2f}\right)\text{{ K/m}}"
            ),
        },
        {
            "title": "Bước 2: Áp dụng định luật dẫn nhiệt Fourier",
            "text": "Nhiệt luôn truyền từ nơi nhiệt độ cao sang nơi nhiệt độ thấp (ngược hướng Gradient):",
            "latex": (
                rf"\vec{{q}} = -k\nabla T = \left({qx_ex:.2f},\; {qy_ex:.2f}\right)\text{{ W/m}}^2, \quad"
                rf"\|\vec{{q}}(M)\| = \sqrt{{{qx_ex:.2f}^2 + {qy_ex:.2f}^2}} \approx {qmag_ex:.2f}\text{{ W/m}}^2"
            ),
        },
        {
            "title": "Bước 3: Toán tử Laplace và mật độ nguồn nhiệt nội",
            "text": "Từ phương trình dẫn nhiệt dừng k∇²T + q''' = 0 suy ra nguồn nhiệt thể tích bên trong tấm:",
            "latex": (
                rf"\nabla^2 T = \frac{{\partial^2 T}}{{\partial x^2}} + \frac{{\partial^2 T}}{{\partial y^2}} = {lap_ex:.2f}\text{{ K/m}}^2"
                rf" \implies q''' = -k\nabla^2 T = {qgen_ex:.2f}\text{{ W/m}}^3"
            ),
        },
    ]

    metrics = [
        {"label": "Nhiệt độ T(M)", "value": f"{TM:.2f} °C"},
        {"label": "Độ lớn ‖q(M)‖", "value": f"{qmag_ex:.2f} W/m²"},
        {"label": "Toán tử Laplace ∇²T", "value": f"{lap_ex:.1f} K/m²"},
        {"label": "Nguồn nhiệt nội q'''", "value": f"{qgen_ex:.1f} W/m³"},
    ]

    conclusion = (
        f"Tại M({xM:g}, {yM:g}) m (nhiệt độ T = {TM:.2f} °C), dòng nhiệt có vectơ **q = ({qx_ex:.1f}, {qy_ex:.1f}) W/m²**, "
        f"độ lớn **{qmag_ex:.2f} W/m²**, hướng vuông góc với đường đẳng nhiệt và đi ra xa tâm nóng (0, 0). "
        f"Vì ∇²T = {lap_ex:.1f} K/m² < 0, để duy trì phân bố nhiệt dừng này, tấm kim loại phải có nguồn sinh nhiệt nội đồng đều **q''' = {qgen_ex:.1f} W/m³**."
    )

    # --- 3. Vẽ đồ thị 2D đường đẳng nhiệt + trường quiver q + nổi bật M ---
    fig, ax = create_figure(nrows=1, ncols=1, figsize=(9.6, 6.4))

    span_x = max(2.6, abs(xM) + 1.4)
    span_y = max(2.8, abs(yM) + 1.4)
    xg = np.linspace(-span_x, span_x, 200)
    yg = np.linspace(-span_y, span_y, 200)
    X, Y = np.meshgrid(xg, yg)
    T_grid = T0 - ax_c * X**2 - ay_c * Y**2

    cf = ax.contourf(X, Y, T_grid, levels=22, cmap="hot", alpha=0.82)
    cs = ax.contour(X, Y, T_grid, levels=10, colors="#1E293B", linewidths=0.9, alpha=0.75)
    ax.clabel(cs, inline=True, fontsize=8.5, fmt="%.0f °C")
    cbar = fig.colorbar(cf, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label("Nhiệt độ T (°C)")

    # Trường quiver dòng nhiệt q
    xq = np.linspace(-span_x * 0.88, span_x * 0.88, 13)
    yq = np.linspace(-span_y * 0.88, span_y * 0.88, 13)
    XQ, YQ = np.meshgrid(xq, yq)
    QX = 2.0 * k * ax_c * XQ
    QY = 2.0 * k * ay_c * YQ
    ax.quiver(XQ, YQ, QX, QY, color="#0EA5E9", alpha=0.85, width=0.0038, label="Trường dòng nhiệt q = -k∇T")

    # Nổi bật điểm M và vectơ q(M)
    ax.scatter([xM], [yM], color="#16A34A", edgecolor="black", s=110, zorder=9, label=f"Điểm M({xM:g}, {yM:g})")
    if qmag_ex > 1e-12:
        arrow_scale = 0.25 * min(span_x, span_y)
        dx_arr = arrow_scale * qx_ex / qmag_ex
        dy_arr = arrow_scale * qy_ex / qmag_ex
        ax.annotate(
            "",
            xy=(xM + dx_arr, yM + dy_arr),
            xytext=(xM, yM),
            arrowprops=dict(arrowstyle="->", color="#2563EB", lw=3.2),
            zorder=10,
        )
        ax.annotate(
            f"q(M) = ({qx_ex:.0f}, {qy_ex:.0f}) W/m²\n‖q‖ = {qmag_ex:.1f} W/m²",
            xy=(xM + dx_arr, yM + dy_arr),
            xytext=(xM + dx_arr + 0.15, yM + dy_arr - 0.25),
            fontsize=8.8,
            fontweight="bold",
            color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#2563EB", alpha=0.95),
            zorder=11,
        )

    style_2d_axes(ax, "x (m)", "y (m)", "Đường đẳng nhiệt & Trường mật độ dòng nhiệt Fourier q = -k∇T", equal=True, grid=True)
    ax.legend(loc="lower left")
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
        "fig_filename": "bai_18_dan_nhiet_fourier.png",
    }
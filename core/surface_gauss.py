"""
core/surface_gauss.py
Giải và vẽ đồ thị cho nhóm bài toán Định lý Gauss–Ostrogradsky (đối chiếu 6 mặt hộp):
- Bài 5: Thoát nhiệt mô-đun pin EV (Hộp đối xứng [-a,a]×[-b,b]×[-c,c])
- Bài 19: Lưu lượng khí thoát qua buồng phân phối (Lập phương [0,L]³)
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
import sympy as sp
from scipy.integrate import dblquad, tplquad
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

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


def _draw_box_faces(ax: Any, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, color: str = "#93C5FD", alpha: float = 0.22) -> None:
    """Vẽ 6 mặt hình hộp bán trong suốt trong không gian 3D."""
    v = [
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ]
    faces = [
        [v[0], v[1], v[2], v[3]],
        [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]],
        [v[2], v[3], v[7], v[6]],
        [v[1], v[2], v[6], v[5]],
        [v[0], v[3], v[7], v[4]],
    ]
    poly = Poly3DCollection(faces, facecolors=color, edgecolors=PALETTE["dark"], linewidths=1.3, alpha=alpha)
    ax.add_collection3d(poly)


# =============================================================================
# BÀI 5: THOÁT NHIỆT MÔ-ĐUN PIN EV (ĐỊNH LÝ GAUSS-OSTROGRADSKY)
# =============================================================================
def solve_prob_05(params: Dict[str, Any]) -> Dict[str, Any]:
    a = float(params["a"])
    b = float(params["b"])
    c = float(params["c"])
    k = float(params["k"])
    T0 = float(params["T0"])
    cx = float(params["cx"])
    cy = float(params["cy"])
    cz = float(params["cz"])

    if a <= 0 or b <= 0 or c <= 0 or k <= 0:
        return {"ok": False, "error_msg": "Các kích thước a, b, c và hệ số dẫn nhiệt k phải lớn hơn 0."}

    # --- 1. Giải giải tích SymPy ---
    x, y, z = sp.symbols("x y z", real=True)
    T_sym = T0 - cx * x**2 - cy * y**2 - cz * z**2
    qx_sym = -k * sp.diff(T_sym, x)
    qy_sym = -k * sp.diff(T_sym, y)
    qz_sym = -k * sp.diff(T_sym, z)
    div_q_sym = sp.simplify(sp.diff(qx_sym, x) + sp.diff(qy_sym, y) + sp.diff(qz_sym, z))

    div_q_val = float(div_q_sym)
    vol = 8.0 * a * b * c
    P_vol_ex = div_q_val * vol

    # Tính giải tích từng mặt trong 6 mặt hộp
    phi_xp_ex = float(sp.integrate(sp.integrate(qx_sym.subs(x, a), (y, -b, b)), (z, -c, c)))
    phi_xm_ex = float(sp.integrate(sp.integrate(-qx_sym.subs(x, -a), (y, -b, b)), (z, -c, c)))
    phi_yp_ex = float(sp.integrate(sp.integrate(qy_sym.subs(y, b), (x, -a, a)), (z, -c, c)))
    phi_ym_ex = float(sp.integrate(sp.integrate(-qy_sym.subs(y, -b), (x, -a, a)), (z, -c, c)))
    phi_zp_ex = float(sp.integrate(sp.integrate(qz_sym.subs(z, c), (x, -a, a)), (y, -b, b)))
    phi_zm_ex = float(sp.integrate(sp.integrate(-qz_sym.subs(z, -c), (x, -a, a)), (y, -b, b)))

    phi_x_ex = phi_xp_ex + phi_xm_ex
    phi_y_ex = phi_yp_ex + phi_ym_ex
    phi_z_ex = phi_zp_ex + phi_zm_ex
    P_surf_ex = phi_x_ex + phi_y_ex + phi_z_ex

    # --- 2. Kiểm chứng số bằng dblquad (6 mặt) & tplquad (khối) ---
    P_vol_num, _ = tplquad(
        lambda zv, yv, xv: div_q_val,
        -a, a,
        lambda xv: -b, lambda xv: b,
        lambda xv, yv: -c, lambda xv, yv: c,
    )
    phi_xp_num, _ = dblquad(lambda zv, yv: 2 * k * cx * a, -b, b, lambda yv: -c, lambda yv: c)
    phi_xm_num, _ = dblquad(lambda zv, yv: -2 * k * cx * (-a), -b, b, lambda yv: -c, lambda yv: c)
    phi_yp_num, _ = dblquad(lambda zv, xv: 2 * k * cy * b, -a, a, lambda xv: -c, lambda xv: c)
    phi_ym_num, _ = dblquad(lambda zv, xv: -2 * k * cy * (-b), -a, a, lambda xv: -c, lambda xv: c)
    phi_zp_num, _ = dblquad(lambda yv, xv: 2 * k * cz * c, -a, a, lambda xv: -b, lambda xv: b)
    phi_zm_num, _ = dblquad(lambda yv, xv: -2 * k * cz * (-c), -a, a, lambda xv: -b, lambda xv: b)
    P_surf_num = phi_xp_num + phi_xm_num + phi_yp_num + phi_ym_num + phi_zp_num + phi_zm_num

    pct_x = phi_x_ex / P_surf_ex * 100.0 if abs(P_surf_ex) > 1e-12 else 0.0
    pct_y = phi_y_ex / P_surf_ex * 100.0 if abs(P_surf_ex) > 1e-12 else 0.0
    pct_z = phi_z_ex / P_surf_ex * 100.0 if abs(P_surf_ex) > 1e-12 else 0.0

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "P_volume = ∭ div(q) dV", "Giải tích": f"{P_vol_ex:.6f}", "Kiểm chứng số": f"{P_vol_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(P_vol_ex, P_vol_num):.2e}", "Đơn vị": "W"},
            {"Đại lượng": "P_surface = ∑ 6 mặt", "Giải tích": f"{P_surf_ex:.6f}", "Kiểm chứng số": f"{P_surf_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(P_surf_ex, P_surf_num):.2e}", "Đơn vị": "W"},
            {"Đại lượng": "Cặp mặt X (x = ±a)", "Giải tích": f"{phi_x_ex:.6f}", "Kiểm chứng số": f"{phi_xp_num + phi_xm_num:.6f}", "Sai số tương đối (%)": f"{pct_x:.1f}% tổng nhiệt", "Đơn vị": "W"},
            {"Đại lượng": "Cặp mặt Y (y = ±b)", "Giải tích": f"{phi_y_ex:.6f}", "Kiểm chứng số": f"{phi_yp_num + phi_ym_num:.6f}", "Sai số tương đối (%)": f"{pct_y:.1f}% tổng nhiệt", "Đơn vị": "W"},
            {"Đại lượng": "Cặp mặt Z (z = ±c)", "Giải tích": f"{phi_z_ex:.6f}", "Kiểm chứng số": f"{phi_zp_num + phi_zm_num:.6f}", "Sai số tương đối (%)": f"{pct_z:.1f}% tổng nhiệt", "Đơn vị": "W"},
        ]
    )

    faces_df = pd.DataFrame(
        [
            {"Mặt biên": f"x = +{a:g} m (n = +i)", "Thông lượng giải tích (W)": f"{phi_xp_ex:.4f}", "Thông lượng số (W)": f"{phi_xp_num:.4f}", "Tỷ trọng (%)": f"{phi_xp_ex/P_surf_ex*100:.2f}%"},
            {"Mặt biên": f"x = -{a:g} m (n = -i)", "Thông lượng giải tích (W)": f"{phi_xm_ex:.4f}", "Thông lượng số (W)": f"{phi_xm_num:.4f}", "Tỷ trọng (%)": f"{phi_xm_ex/P_surf_ex*100:.2f}%"},
            {"Mặt biên": f"y = +{b:g} m (n = +j)", "Thông lượng giải tích (W)": f"{phi_yp_ex:.4f}", "Thông lượng số (W)": f"{phi_yp_num:.4f}", "Tỷ trọng (%)": f"{phi_yp_ex/P_surf_ex*100:.2f}%"},
            {"Mặt biên": f"y = -{b:g} m (n = -j)", "Thông lượng giải tích (W)": f"{phi_ym_ex:.4f}", "Thông lượng số (W)": f"{phi_ym_num:.4f}", "Tỷ trọng (%)": f"{phi_ym_ex/P_surf_ex*100:.2f}%"},
            {"Mặt biên": f"z = +{c:g} m (n = +k)", "Thông lượng giải tích (W)": f"{phi_zp_ex:.4f}", "Thông lượng số (W)": f"{phi_zp_num:.4f}", "Tỷ trọng (%)": f"{phi_zp_ex/P_surf_ex*100:.2f}%"},
            {"Mặt biên": f"z = -{c:g} m (n = -k)", "Thông lượng giải tích (W)": f"{phi_zm_ex:.4f}", "Thông lượng số (W)": f"{phi_zm_num:.4f}", "Tỷ trọng (%)": f"{phi_zm_ex/P_surf_ex*100:.2f}%"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Xác định trường mật độ dòng nhiệt Fourier q = -k∇T và div(q)",
            "latex": (
                rf"\vec{{q}} = -k\nabla T = \left({2*k*cx:g}x,\; {2*k*cy:g}y,\; {2*k*cz:g}z\right)\text{{ W/m}}^2"
                r"\\"
                rf"\operatorname{{div}}(\vec{{q}}) = {2*k*cx:g} + {2*k*cy:g} + {2*k*cz:g} = {div_q_val:g}\text{{ W/m}}^3"
            ),
        },
        {
            "title": "Bước 2: Tích phân thể tích theo định lý Gauss–Ostrogradsky",
            "latex": (
                rf"|V| = 8abc = {vol:.5f}\text{{ m}}^3 \implies "
                rf"P_{{\text{{volume}}}} = \iiint_V \operatorname{{div}}(\vec{{q}})\,dV = {div_q_val:g}\cdot {vol:.5f} = {P_vol_ex:.2f}\text{{ W}}"
            ),
        },
        {
            "title": "Bước 3: Đối chiếu trực tiếp bằng tổng thông lượng qua 3 cặp mặt hộp",
            "latex": (
                rf"\Phi_x = {phi_x_ex:.2f}\text{{ W}}\; ({pct_x:.1f}\%), \quad "
                rf"\Phi_y = {phi_y_ex:.2f}\text{{ W}}\; ({pct_y:.1f}\%), \quad "
                rf"\Phi_z = {phi_z_ex:.2f}\text{{ W}}\; ({pct_z:.1f}\%)"
                r"\\"
                rf"P_{{\text{{surface}}}} = \Phi_x + \Phi_y + \Phi_z = {P_surf_ex:.2f}\text{{ W}} \equiv P_{{\text{{volume}}}}"
            ),
        },
    ]

    metrics = [
        {"label": "Độ phân kỳ div(q)", "value": f"{div_q_val:,.0f} W/m³"},
        {"label": "Tổng nhiệt thoát P", "value": f"{P_vol_ex:.2f} W"},
        {"label": "Thoát qua cặp mặt Z", "value": f"{phi_z_ex:.2f} W ({pct_z:.1f}%)"},
        {"label": "Thể tích mô-đun |V|", "value": f"{vol:.4f} m³"},
    ]

    conclusion = (
        f"Định lý Gauss–Ostrogradsky được kiểm chứng chính xác tuyệt đối: **P_volume = P_surface = {P_vol_ex:.2f} W** "
        f"(với nguồn sinh nhiệt thể tích div(q) = **{div_q_val:,.0f} W/m³**). "
        f"Cặp mặt trên–dưới Z thoát tới **{pct_z:.1f}%** tổng lượng nhiệt ({phi_z_ex:.2f} W) nhờ diện tích lớn và gradient nhiệt theo z lớn nhất — "
        "vì vậy tấm làm mát lạnh (cooling plate) của pin xe điện cần đặt áp sát mặt đáy/nắp theo phương Z."
    )

    # --- 3. Vẽ đồ thị 3D khối pin + quiver3D & Biểu đồ cột % nhiệt thoát 3 cặp mặt ---
    fig, axes = create_mixed_figure(["3d", None], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes

    _draw_box_faces(ax1, -a, a, -b, b, -c, c, color="#60A5FA", alpha=0.22)

    xs = np.linspace(-a, a, 3)
    ys = np.linspace(-b, b, 3)
    zs = np.linspace(-c, c, 3)
    X3, Y3, Z3 = np.meshgrid(xs, ys, zs)
    QX = 2 * k * cx * X3
    QY = 2 * k * cy * Y3
    QZ = 2 * k * cz * Z3
    QMAG = np.sqrt(QX**2 + QY**2 + QZ**2)
    QMAG_safe = np.maximum(QMAG, 1e-9)

    arrow_len = 0.28 * min(a, b, c) * 2.2
    ax1.quiver(
        X3, Y3, Z3,
        QX / QMAG_safe, QY / QMAG_safe, QZ / QMAG_safe,
        length=arrow_len, color=PALETTE["accent"], alpha=0.88, arrow_length_ratio=0.35, linewidth=1.2,
    )
    pad_a, pad_b, pad_c = a * 1.45, b * 1.45, c * 1.65
    ax1.set_xlim(-pad_a, pad_a)
    ax1.set_ylim(-pad_b, pad_b)
    ax1.set_zlim(-pad_c, pad_c)
    style_3d_axes(ax1, "x (m)", "y (m)", "z (m)", "Khối mô-đun pin EV 3D & Vectơ dòng nhiệt q", elev=24, azim=-48)

    # Subplot 2: Biểu đồ cột % nhiệt thoát qua 3 cặp mặt X, Y, Z
    labels = ["Cặp mặt X\n(x = ±a)", "Cặp mặt Y\n(y = ±b)", "Cặp mặt Z\n(z = ±c)"]
    pcts = [pct_x, pct_y, pct_z]
    watts = [phi_x_ex, phi_y_ex, phi_z_ex]
    colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"]]

    bars = ax2.bar(labels, pcts, color=colors, width=0.52, edgecolor=PALETTE["dark"], linewidth=1.2)
    for bar, p_val, w_val in zip(bars, pcts, watts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.5,
            f"{p_val:.1f}%\n({w_val:.2f} W)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=PALETTE["dark"],
        )

    ax2.set_ylim(0, max(pcts) * 1.24 + 5)
    style_2d_axes(ax2, "Các cặp mặt biên mô-đun pin", "Tỷ trọng nhiệt thoát (%)", f"Phân bố công suất thoát nhiệt theo 3 phương (Tổng = {P_vol_ex:.2f} W)", equal=False, grid=True)

    fig.tight_layout()

    return {
        "ok": True,
        "error_msg": None,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [{"title": "Chi tiết thông lượng nhiệt qua từng mặt trong 6 mặt hộp", "df": faces_df}],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "bai_05_thoat_nhiet_pin_ev.png",
    }


# =============================================================================
# BÀI 19: LƯU LƯỢNG KHÍ THOÁT QUA BUỒNG PHÂN PHỐI (GAUSS-OSTROGRADSKY)
# =============================================================================
def solve_prob_19(params: Dict[str, Any]) -> Dict[str, Any]:
    L = float(params["L"])
    if L <= 0:
        return {"ok": False, "error_msg": "Cạnh khối lập phương L phải lớn hơn 0."}

    # --- 1. Giải giải tích SymPy ---
    x, y, z = sp.symbols("x y z", real=True)
    L_s = sp.nsimplify(L)
    Jx, Jy, Jz = 2 * x, 3 * y, z**2
    div_J = sp.simplify(sp.diff(Jx, x) + sp.diff(Jy, y) + sp.diff(Jz, z))

    Phi_vol_sym = sp.integrate(sp.integrate(sp.integrate(div_J, (z, 0, L_s)), (y, 0, L_s)), (x, 0, L_s))
    Phi_vol_ex = float(Phi_vol_sym)

    # 6 mặt của [0, L]³
    f_x0_ex = float(sp.integrate(sp.integrate(-Jx.subs(x, 0), (y, 0, L_s)), (z, 0, L_s)))
    f_xL_ex = float(sp.integrate(sp.integrate(Jx.subs(x, L_s), (y, 0, L_s)), (z, 0, L_s)))
    f_y0_ex = float(sp.integrate(sp.integrate(-Jy.subs(y, 0), (x, 0, L_s)), (z, 0, L_s)))
    f_yL_ex = float(sp.integrate(sp.integrate(Jy.subs(y, L_s), (x, 0, L_s)), (z, 0, L_s)))
    f_z0_ex = float(sp.integrate(sp.integrate(-Jz.subs(z, 0), (x, 0, L_s)), (y, 0, L_s)))
    f_zL_ex = float(sp.integrate(sp.integrate(Jz.subs(z, L_s), (x, 0, L_s)), (y, 0, L_s)))
    Phi_surf_ex = f_x0_ex + f_xL_ex + f_y0_ex + f_yL_ex + f_z0_ex + f_zL_ex

    # --- 2. Kiểm chứng số bằng tplquad & 6 dblquad ---
    Phi_vol_num, _ = tplquad(
        lambda zv, yv, xv: 5.0 + 2.0 * zv,
        0.0, L,
        lambda xv: 0.0, lambda xv: L,
        lambda xv, yv: 0.0, lambda xv, yv: L,
    )
    f_x0_num, _ = dblquad(lambda zv, yv: 0.0, 0.0, L, lambda yv: 0.0, lambda yv: L)
    f_xL_num, _ = dblquad(lambda zv, yv: 2.0 * L, 0.0, L, lambda yv: 0.0, lambda yv: L)
    f_y0_num, _ = dblquad(lambda zv, xv: 0.0, 0.0, L, lambda xv: 0.0, lambda xv: L)
    f_yL_num, _ = dblquad(lambda zv, xv: 3.0 * L, 0.0, L, lambda xv: 0.0, lambda xv: L)
    f_z0_num, _ = dblquad(lambda yv, xv: 0.0, 0.0, L, lambda xv: 0.0, lambda xv: L)
    f_zL_num, _ = dblquad(lambda yv, xv: L**2, 0.0, L, lambda xv: 0.0, lambda xv: L)
    Phi_surf_num = f_x0_num + f_xL_num + f_y0_num + f_yL_num + f_z0_num + f_zL_num

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Φ_volume = ∭ (∇·J) dV", "Giải tích": f"{Phi_vol_ex:.6f}", "Kiểm chứng số": f"{Phi_vol_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(Phi_vol_ex, Phi_vol_num):.2e}", "Đơn vị": "kg/s"},
            {"Đại lượng": "Φ_surface = ∑ 6 mặt", "Giải tích": f"{Phi_surf_ex:.6f}", "Kiểm chứng số": f"{Phi_surf_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(Phi_surf_ex, Phi_surf_num):.2e}", "Đơn vị": "kg/s"},
        ]
    )

    faces_df = pd.DataFrame(
        [
            {"Mặt biên": "x = 0 (n = -i)", "Thông lượng giải tích (kg/s)": f"{f_x0_ex:.4f}", "Thông lượng số (kg/s)": f"{f_x0_num:.4f}"},
            {"Mặt biên": f"x = {L:g} (n = +i)", "Thông lượng giải tích (kg/s)": f"{f_xL_ex:.4f}", "Thông lượng số (kg/s)": f"{f_xL_num:.4f}"},
            {"Mặt biên": "y = 0 (n = -j)", "Thông lượng giải tích (kg/s)": f"{f_y0_ex:.4f}", "Thông lượng số (kg/s)": f"{f_y0_num:.4f}"},
            {"Mặt biên": f"y = {L:g} (n = +j)", "Thông lượng giải tích (kg/s)": f"{f_yL_ex:.4f}", "Thông lượng số (kg/s)": f"{f_yL_num:.4f}"},
            {"Mặt biên": "z = 0 (n = -k)", "Thông lượng giải tích (kg/s)": f"{f_z0_ex:.4f}", "Thông lượng số (kg/s)": f"{f_z0_num:.4f}"},
            {"Mặt biên": f"z = {L:g} (n = +k)", "Thông lượng giải tích (kg/s)": f"{f_zL_ex:.4f}", "Thông lượng số (kg/s)": f"{f_zL_num:.4f}"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Tính độ phân kỳ của trường thông lượng khối lượng J",
            "latex": rf"\nabla \cdot \vec{{J}} = \frac{{\partial (2x)}}{{\partial x}} + \frac{{\partial (3y)}}{{\partial y}} + \frac{{\partial (z^2)}}{{\partial z}} = {sp.latex(div_J)}",
        },
        {
            "title": "Bước 2: Áp dụng định lý Gauss–Ostrogradsky trên khối lập phương [0, L]³",
            "latex": (
                rf"\Phi = \int_0^{{{L:g}}}\int_0^{{{L:g}}}\int_0^{{{L:g}}} (5 + 2z)\,dz\,dy\,dx"
                rf" = {L:g}^2\left[5z + z^2\right]_0^{{{L:g}}} = 5L^3 + L^4 = {Phi_vol_ex:.2f}\text{{ kg/s}}"
            ),
        },
        {
            "title": "Bước 3: Đối chiếu tổng 6 tích phân mặt",
            "latex": (
                rf"\Phi_{{x={L:g}}} = {f_xL_ex:g},\quad \Phi_{{y={L:g}}} = {f_yL_ex:g},\quad \Phi_{{z={L:g}}} = {f_zL_ex:g}, \quad "
                r"\Phi_{x=0}=\Phi_{y=0}=\Phi_{z=0}=0"
                r"\\"
                rf"\implies \Phi_{{\text{{6 mặt}}}} = {f_xL_ex:g} + {f_yL_ex:g} + {f_zL_ex:g} = {Phi_surf_ex:.2f}\text{{ kg/s}}"
            ),
        },
    ]

    metrics = [
        {"label": "Độ phân kỳ ∇·J", "value": "5 + 2z"},
        {"label": "Tổng lưu lượng Φ", "value": f"{Phi_vol_ex:.2f} kg/s"},
        {"label": "Mặt thoát mạnh nhất", "value": f"y = {L:g} ({f_yL_ex:.1f} kg/s)" if f_yL_ex >= max(f_xL_ex, f_zL_ex) else f"z = {L:g} ({f_zL_ex:.1f} kg/s)"},
        {"label": "3 mặt tại gốc tọa độ", "value": "0.00 kg/s"},
    ]

    conclusion = (
        f"Tổng lưu lượng khí thoát khỏi buồng phân phối lập phương cạnh L = {L:g} m là **Φ = {Phi_vol_ex:.2f} kg/s**, "
        f"khớp tuyệt đối giữa tích phân khối Gauss–Ostrogradsky và tổng 6 tích phân mặt "
        f"(x = {L:g}: **{f_xL_ex:g}**, y = {L:g}: **{f_yL_ex:g}**, z = {L:g}: **{f_zL_ex:g} kg/s**; ba mặt tại x, y, z = 0 đều bằng 0)."
    )

    # --- 3. Vẽ đồ thị 3D khối lập phương + quiver3D J & Biểu đồ cột từng mặt ---
    fig, axes = create_mixed_figure(["3d", None], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes

    _draw_box_faces(ax1, 0, L, 0, L, 0, L, color="#34D399", alpha=0.22)

    pts = np.linspace(0.2 * L, L, 4)
    X3, Y3, Z3 = np.meshgrid(pts, pts, pts)
    JX, JY, JZ = 2.0 * X3, 3.0 * Y3, Z3**2
    JMAG = np.sqrt(JX**2 + JY**2 + JZ**2)
    JMAG_safe = np.maximum(JMAG, 1e-9)

    ax1.quiver(
        X3, Y3, Z3,
        JX / JMAG_safe, JY / JMAG_safe, JZ / JMAG_safe,
        length=0.24 * L, color=PALETTE["primary"], alpha=0.85, arrow_length_ratio=0.34, linewidth=1.2,
    )
    ax1.set_xlim(-0.15 * L, 1.3 * L)
    ax1.set_ylim(-0.15 * L, 1.3 * L)
    ax1.set_zlim(-0.15 * L, 1.3 * L)
    style_3d_axes(ax1, "x (m)", "y (m)", "z (m)", f"Buồng phân phối [0, {L:g}]³ & Trường thông lượng J", elev=23, azim=-50)

    # Subplot 2: Biểu đồ cột thông lượng 6 mặt
    face_names = ["x=0", f"x={L:g}", "y=0", f"y={L:g}", "z=0", f"z={L:g}"]
    face_vals = [f_x0_ex, f_xL_ex, f_y0_ex, f_yL_ex, f_z0_ex, f_zL_ex]
    bar_colors = [PALETTE["muted"], PALETTE["primary"], PALETTE["muted"], PALETTE["secondary"], PALETTE["muted"], PALETTE["warning"]]

    bars = ax2.bar(face_names, face_vals, color=bar_colors, width=0.58, edgecolor=PALETTE["dark"], linewidth=1.1)
    for bar, val in zip(bars, face_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(face_vals) * 0.025,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=PALETTE["dark"],
        )

    ax2.set_ylim(0, max(face_vals) * 1.2 + 2)
    style_2d_axes(ax2, "6 mặt biên khối lập phương", "Lưu lượng khí Φ (kg/s)", f"Thông lượng khí thoát qua từng mặt (Tổng Φ = {Phi_vol_ex:.1f} kg/s)", equal=False, grid=True)

    fig.tight_layout()

    return {
        "ok": True,
        "error_msg": None,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [{"title": "Bảng chi tiết thông lượng qua 6 mặt lập phương", "df": faces_df}],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "bai_19_luu_luong_khi_gauss.png",
    }
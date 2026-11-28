"""
core/multiple_integrals.py
Giải và vẽ đồ thị cho nhóm bài toán Tích phân kép & Tích phân bội ba:
- Bài 7: Hợp lực & tâm áp lực bản móng tam giác (Tích phân kép Descartes)
- Bài 8: Mô-men quán tính tiết diện khoét rỗng lệch tâm (Tích phân kép Tọa độ cực)
- Bài 9: Trọng tâm khối bệ đỡ bê tông không đồng chất (Tích phân bội ba Tọa độ trụ)
- Bài 12: Tổng công suất nhiệt trên tấm pin mặt trời (Tích phân kép chữ nhật)
- Bài 13: Tổng điện tích trong hình trụ (Tích phân bội ba Tọa độ trụ)
- Bài 16: Trọng tâm bản mã tam giác không đồng chất (Tích phân kép)
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
import sympy as sp
from scipy.integrate import dblquad, tplquad
from matplotlib.patches import Circle, Polygon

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
# BÀI 7: HỢP LỰC & TÂM ÁP LỰC BẢN MÓNG TAM GIÁC (TÍCH PHÂN KÉP)
# =============================================================================
def solve_prob_07(params: Dict[str, Any]) -> Dict[str, Any]:
    a = float(params["a"])
    b = float(params["b"])
    q0 = float(params["q0"])
    qx = float(params["qx"])
    qy = float(params["qy"])

    if a <= 0 or b <= 0:
        return {"ok": False, "error_msg": "Các cạnh tam giác a và b phải lớn hơn 0."}

    # --- 1. Giải giải tích bằng SymPy ---
    x, y = sp.symbols("x y", real=True)
    a_s, b_s = sp.nsimplify(a), sp.nsimplify(b)
    q_sym = sp.nsimplify(q0) + sp.nsimplify(qx) * x + sp.nsimplify(qy) * y
    y_top = b_s * (1 - x / a_s)

    R_sym = sp.integrate(sp.integrate(q_sym, (y, 0, y_top)), (x, 0, a_s))
    My_sym = sp.integrate(sp.integrate(x * q_sym, (y, 0, y_top)), (x, 0, a_s))
    Mx_sym = sp.integrate(sp.integrate(y * q_sym, (y, 0, y_top)), (x, 0, a_s))

    R_ex = float(R_sym)
    My_ex = float(My_sym)
    Mx_ex = float(Mx_sym)

    if abs(R_ex) < 1e-12:
        return {"ok": False, "error_msg": "Hợp lực R = 0 nên không xác định được tâm áp lực."}

    xC_ex = My_ex / R_ex
    yC_ex = Mx_ex / R_ex
    xG_geom = a / 3.0
    yG_geom = b / 3.0
    ecc_dist = float(np.hypot(xC_ex - xG_geom, yC_ex - yG_geom))

    # --- 2. Kiểm chứng số bằng scipy.integrate.dblquad ---
    q_fn = lambda yv, xv: q0 + qx * xv + qy * yv
    R_num, _ = dblquad(q_fn, 0.0, a, lambda xv: 0.0, lambda xv: b * (1.0 - xv / a))
    My_num, _ = dblquad(lambda yv, xv: xv * q_fn(yv, xv), 0.0, a, lambda xv: 0.0, lambda xv: b * (1.0 - xv / a))
    Mx_num, _ = dblquad(lambda yv, xv: yv * q_fn(yv, xv), 0.0, a, lambda xv: 0.0, lambda xv: b * (1.0 - xv / a))
    xC_num = My_num / R_num
    yC_num = Mx_num / R_num

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Hợp lực nền R", "Giải tích": f"{R_ex:.6f}", "Kiểm chứng số": f"{R_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(R_ex, R_num):.2e}", "Đơn vị": "kN"},
            {"Đại lượng": "Mô-men tĩnh M_y", "Giải tích": f"{My_ex:.6f}", "Kiểm chứng số": f"{My_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(My_ex, My_num):.2e}", "Đơn vị": "kN·m"},
            {"Đại lượng": "Mô-men tĩnh M_x", "Giải tích": f"{Mx_ex:.6f}", "Kiểm chứng số": f"{Mx_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(Mx_ex, Mx_num):.2e}", "Đơn vị": "kN·m"},
            {"Đại lượng": "Hoành độ tâm áp lực x_C", "Giải tích": f"{xC_ex:.6f}", "Kiểm chứng số": f"{xC_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(xC_ex, xC_num):.2e}", "Đơn vị": "m"},
            {"Đại lượng": "Tung độ tâm áp lực y_C", "Giải tích": f"{yC_ex:.6f}", "Kiểm chứng số": f"{yC_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(yC_ex, yC_num):.2e}", "Đơn vị": "m"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Biểu diễn miền tam giác D",
            "latex": rf"D = \left\{{(x, y) : 0 \le x \le {a:g},\; 0 \le y \le {b:g}\left(1 - \frac{{x}}{{{a:g}}}\right)\right\}}",
        },
        {
            "title": "Bước 2: Tính hợp lực R và các mô-men tĩnh M_y, M_x",
            "latex": (
                rf"R = \int_0^{{{a:g}}}\int_0^{{{b:g}(1-x/{a:g})}} ({q0:g} + {qx:g}x + {qy:g}y)\,dy\,dx = {R_ex:.2f}\text{{ kN}}"
                r"\\"
                rf"M_y = \iint_D xq\,dA = {My_ex:.2f}\text{{ kN}}\cdot\text{{m}}, \qquad "
                rf"M_x = \iint_D yq\,dA = {Mx_ex:.2f}\text{{ kN}}\cdot\text{{m}}"
            ),
        },
        {
            "title": "Bước 3: Tọa độ tâm áp lực C và độ lệch so với tâm hình học G",
            "latex": (
                rf"C(x_C, y_C) = \left(\frac{{M_y}}{{R}}, \frac{{M_x}}{{R}}\right) = \left({xC_ex:.4f},\; {yC_ex:.4f}\right)\text{{ m}}"
                r", \quad "
                rf"G\left(\frac{{a}}{{3}}, \frac{{b}}{{3}}\right) = \left({xG_geom:.4f},\; {yG_geom:.4f}\right)\text{{ m}}"
            ),
        },
    ]

    metrics = [
        {"label": "Hợp lực R", "value": f"{R_ex:.2f} kN"},
        {"label": "Tâm áp lực C", "value": f"({xC_ex:.3f}, {yC_ex:.3f}) m"},
        {"label": "Tâm hình học G", "value": f"({xG_geom:.3f}, {yG_geom:.3f}) m"},
        {"label": "Độ lệch tâm |GC|", "value": f"{ecc_dist:.4f} m"},
    ]

    conclusion = (
        f"Tổng hợp lực phản lực đất nền tác dụng lên bản móng tam giác là **R = {R_ex:.2f} kN** "
        f"(M_y = {My_ex:.2f} kN·m, M_x = {Mx_ex:.2f} kN·m). Do áp lực tăng dần về phía cạnh huyền, "
        f"tâm áp lực **C({xC_ex:.3f}, {yC_ex:.3f}) m** dịch chuyển lệch khỏi trọng tâm hình học **G({xG_geom:.3f}, {yG_geom:.3f}) m** "
        f"một khoảng **{ecc_dist:.4f} m**, tạo mô-men uốn lệch tâm cần lưu ý khi đặt cột."
    )

    # --- 3. Vẽ đồ thị 2D & 3D ---
    fig, axes = create_mixed_figure([None, "3d"], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes

    # Lưới tham số (u, v) phủ chính xác miền tam giác không bị răng cưa biên
    u = np.linspace(0.0, 1.0, 120)
    v = np.linspace(0.0, 1.0, 120)
    U, V = np.meshgrid(u, v)
    X_tri = a * U
    Y_tri = b * (1.0 - U) * V
    Q_tri = q0 + qx * X_tri + qy * Y_tri

    cf = ax1.contourf(X_tri, Y_tri, Q_tri, levels=22, cmap="YlOrRd")
    fig.colorbar(cf, ax=ax1, fraction=0.046, pad=0.04, label="Áp lực nền q (kN/m²)")
    tri_patch = Polygon([[0, 0], [a, 0], [0, b]], closed=True, fill=False, edgecolor=PALETTE["dark"], linewidth=2.2, zorder=6)
    ax1.add_patch(tri_patch)

    ax1.scatter([xG_geom], [yG_geom], color=PALETTE["primary"], edgecolor="white", s=110, zorder=9, label=f"Tâm hình học G({xG_geom:.2f}, {yG_geom:.2f})")
    ax1.scatter([xC_ex], [yC_ex], color=PALETTE["accent"], edgecolor="white", marker="*", s=220, zorder=10, label=f"Tâm áp lực C({xC_ex:.2f}, {yC_ex:.2f})")
    ax1.annotate(
        "",
        xy=(xC_ex, yC_ex),
        xytext=(xG_geom, yG_geom),
        arrowprops=dict(arrowstyle="->", color="#0F172A", lw=2.2),
        zorder=11,
    )
    ax1.text((xG_geom + xC_ex) / 2 + 0.08 * a, (yG_geom + yC_ex) / 2, "GC", fontsize=9, fontweight="bold", color="#0F172A")

    ax1.set_xlim(-0.08 * a, 1.12 * a)
    ax1.set_ylim(-0.08 * b, 1.12 * b)
    style_2d_axes(ax1, "x (m)", "y (m)", "Bản đồ áp lực 2D & Vectơ lệch tâm GC", equal=False, grid=True)
    ax1.legend(loc="upper right", fontsize=8.3)

    surf = ax2.plot_surface(X_tri, Y_tri, Q_tri, cmap="YlOrRd", edgecolor="none", alpha=0.92)
    q_at_C = q0 + qx * xC_ex + qy * yC_ex
    ax2.scatter([xC_ex], [yC_ex], [q_at_C], color=PALETTE["accent"], edgecolor="black", marker="*", s=160, zorder=10, label="Tâm áp lực C")
    fig.colorbar(surf, ax=ax2, shrink=0.68, pad=0.08, label="q (kN/m²)")
    style_3d_axes(ax2, "x (m)", "y (m)", "q(x, y) (kN/m²)", "Mặt phân bố phản lực đất nền 3D", elev=25, azim=-55)
    ax2.legend(loc="upper right", fontsize=8.4)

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
        "fig_filename": "bai_07_ban_mong_tam_giac.png",
    }


# =============================================================================
# BÀI 8: MÔ-MEN QUÁN TÍNH TIẾT DIỆN KHOÉT RỖNG LỆCH TÂM (TỌA ĐỘ CỰC)
# =============================================================================
def solve_prob_08(params: Dict[str, Any]) -> Dict[str, Any]:
    R_val = float(params["R"])
    if R_val <= 0:
        return {"ok": False, "error_msg": "Bán kính R phải lớn hơn 0."}

    # --- 1. Giải giải tích SymPy giữ biến ký hiệu R ---
    r, th, R_sym = sp.symbols("r theta R", positive=True, real=True)
    Iy1_sym = sp.integrate(sp.integrate((r * sp.cos(th)) ** 2 * r, (r, 0, 2 * R_sym)), (th, 0, 2 * sp.pi))
    Iy2_sym = sp.integrate(sp.integrate((r * sp.cos(th)) ** 2 * r, (r, 0, 2 * R_sym * sp.cos(th))), (th, -sp.pi / 2, sp.pi / 2))
    Iy_sym = sp.simplify(Iy1_sym - Iy2_sym)
    Iy_conc_hole_sym = sp.integrate(sp.integrate((r * sp.cos(th)) ** 2 * r, (r, 0, R_sym)), (th, 0, 2 * sp.pi))

    Iy1_ex = float(Iy1_sym.subs(R_sym, R_val))
    Iy2_ex = float(Iy2_sym.subs(R_sym, R_val))
    Iy_ex = float(Iy_sym.subs(R_sym, R_val))
    loss_ecc_pct = Iy2_ex / Iy1_ex * 100.0
    loss_conc_pct = float(Iy_conc_hole_sym.subs(R_sym, R_val)) / Iy1_ex * 100.0

    # --- 2. Kiểm chứng số bằng scipy.integrate.dblquad (tọa độ cực) ---
    Iy1_num, _ = dblquad(
        lambda rv, tv: (rv**3) * (np.cos(tv) ** 2),
        0.0,
        2.0 * np.pi,
        lambda tv: 0.0,
        lambda tv: 2.0 * R_val,
    )
    Iy2_num, _ = dblquad(
        lambda rv, tv: (rv**3) * (np.cos(tv) ** 2),
        -np.pi / 2.0,
        np.pi / 2.0,
        lambda tv: 0.0,
        lambda tv: 2.0 * R_val * np.cos(tv),
    )
    Iy_num = Iy1_num - Iy2_num

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "I_y1 (hình tròn lớn r ≤ 2R)", "Giải tích": f"{Iy1_ex:.6f}", "Kiểm chứng số": f"{Iy1_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(Iy1_ex, Iy1_num):.2e}", "Đơn vị": "m⁴"},
            {"Đại lượng": "I_y2 (lỗ khoét lệch tâm)", "Giải tích": f"{Iy2_ex:.6f}", "Kiểm chứng số": f"{Iy2_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(Iy2_ex, Iy2_num):.2e}", "Đơn vị": "m⁴"},
            {"Đại lượng": "I_y (tiết diện còn lại)", "Giải tích": f"{Iy_ex:.6f}", "Kiểm chứng số": f"{Iy_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(Iy_ex, Iy_num):.2e}", "Đơn vị": "m⁴"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Đổi sang tọa độ cực x = r cos θ, y = r sin θ",
            "latex": (
                r"D_1: 0 \le r \le 2R,\; \theta \in [0, 2\pi]; \qquad "
                r"D_2\text{ (lỗ khoét)}: 0 \le r \le 2R\cos\theta,\; \theta \in \left[-\frac{\pi}{2}, \frac{\pi}{2}\right]"
            ),
        },
        {
            "title": "Bước 2: Tích phân mô-men quán tính I_y1 và I_y2 bằng SymPy",
            "latex": (
                rf"I_{{y1}} = \int_0^{{2\pi}}\int_0^{{2R}} r^3\cos^2\theta\,dr\,d\theta = {sp.latex(Iy1_sym)} \approx {Iy1_ex:.4f}\text{{ m}}^4"
                r"\\"
                rf"I_{{y2}} = \int_{{-\pi/2}}^{{\pi/2}}\int_0^{{2R\cos\theta}} r^3\cos^2\theta\,dr\,d\theta = {sp.latex(Iy2_sym)} \approx {Iy2_ex:.4f}\text{{ m}}^4"
            ),
        },
        {
            "title": "Bước 3: Hiệu mô-men quán tính và so sánh mức suy giảm độ cứng",
            "latex": (
                rf"I_y = I_{{y1}} - I_{{y2}} = {sp.latex(Iy_sym)} = 2.75\pi R^4 \approx {Iy_ex:.4f}\text{{ m}}^4"
                r"\\"
                rf"\Delta I_{{y,\text{{lệch tâm}}}} = \frac{{I_{{y2}}}}{{I_{{y1}}}} = {loss_ecc_pct:.2f}\% \quad \text{{vs}} \quad "
                rf"\Delta I_{{y,\text{{đồng tâm}}}} = \frac{{\frac{{1}}{{4}}\pi R^4}}{{4\pi R^4}} = {loss_conc_pct:.2f}\%"
            ),
        },
    ]

    metrics = [
        {"label": "I_y1 (đặc, R=" + f"{R_val:g})", "value": f"{Iy1_ex:.4f} m⁴"},
        {"label": "I_y2 (lỗ lệch tâm)", "value": f"{Iy2_ex:.4f} m⁴"},
        {"label": "I_y = 2.75πR⁴", "value": f"{Iy_ex:.4f} m⁴"},
        {"label": "Giảm độ cứng uốn", "value": f"{loss_ecc_pct:.2f}% (gấp 5× đồng tâm)"},
    ]

    conclusion = (
        f"Mô-men quán tính của tiết diện khoét rỗng lệch tâm bằng **I_y = (11/4)πR⁴ = 2.75πR⁴ ≈ {Iy_ex:.4f} m⁴** (với R = {R_val:g} m). "
        f"Việc khoét lỗ lệch tâm làm giảm **{loss_ecc_pct:.2f}%** độ cứng uốn quanh trục Oy — nặng gấp **5 lần** so với khoét lỗ đồng tâm cùng bán kính "
        f"(chỉ giảm **{loss_conc_pct:.2f}%**), vì phần vật liệu bị khoét nằm xa trục trung hòa Oy (định lý trục song song)."
    )

    # --- 3. Vẽ đồ thị 2D mặt cắt tô màu theo x² + trục Oy rõ nét ---
    fig, ax = create_figure(nrows=1, ncols=1, figsize=(8.2, 6.8))

    lim = 2.35 * R_val
    xg = np.linspace(-lim, lim, 320)
    yg = np.linspace(-lim, lim, 320)
    X, Y = np.meshgrid(xg, yg)
    in_big = (X**2 + Y**2) <= (2.0 * R_val) ** 2
    in_hole = ((X - R_val) ** 2 + Y**2) < (R_val**2)
    mask = in_big & (~in_hole)
    Z = np.where(mask, X**2, np.nan)

    cf = ax.contourf(X, Y, Z, levels=24, cmap="viridis")
    cbar = fig.colorbar(cf, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label("Hàm dưới dấu tích phân x² (m²)")

    c_big = Circle((0, 0), 2.0 * R_val, fill=False, edgecolor=PALETTE["dark"], linewidth=2.2, label=f"Biên ngoài r = 2R ({2*R_val:g} m)")
    c_hole = Circle((R_val, 0), R_val, facecolor="white", edgecolor=PALETTE["accent"], linewidth=2.2, linestyle="--", label=f"Lỗ khoét lệch tâm (R={R_val:g} m)")
    ax.add_patch(c_big)
    ax.add_patch(c_hole)
    ax.text(R_val, 0, "Lỗ khoét\nr = 2R cos θ", ha="center", va="center", fontsize=9.5, fontweight="bold", color=PALETTE["accent"])

    # Vẽ rõ trục Oy và Ox
    ax.axvline(0.0, color=PALETTE["accent"], lw=2.2, ls="-.", label="Trục uốn Oy (x = 0)")
    ax.axhline(0.0, color=PALETTE["muted"], lw=1.0, ls=":")

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    style_2d_axes(ax, "x (m)", "y (m)", f"Mặt cắt khoét rỗng lệch tâm tô màu theo x² (I_y = 2.75πR⁴)", equal=True, grid=True)
    ax.legend(loc="upper left", fontsize=8.5)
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
        "fig_filename": "bai_08_momen_quan_tinh_lech_tam.png",
    }


# =============================================================================
# BÀI 9: TRỌNG TÂM KHỐI BỆ ĐỠ BÊ TÔNG KHÔNG ĐỒNG CHẤT (TỌA ĐỘ TRỤ)
# =============================================================================
def solve_prob_09(params: Dict[str, Any]) -> Dict[str, Any]:
    R = float(params["R"])
    H = float(params["H"])
    rho0 = float(params["rho0"])
    rho_z = float(params["rho_z"])

    if R <= 0 or H <= 0:
        return {"ok": False, "error_msg": "Bán kính R và chiều cao H phải lớn hơn 0."}
    if H < R - 1e-12:
        return {
            "ok": False,
            "error_msg": (
                f"Điều kiện hình học không thỏa mãn: H = {H:g} m < R = {R:g} m. "
                "Mặt phẳng nghiêng z = H - x sẽ cắt xuống dưới mặt đáy z = 0. Vui lòng chọn H ≥ R."
            ),
        }

    # --- 1. Giải giải tích tọa độ trụ bằng SymPy ---
    r, th, z = sp.symbols("r theta z", real=True)
    R_s = sp.nsimplify(R)
    H_s = sp.nsimplify(H)
    r0_s = sp.nsimplify(rho0)
    rz_s = sp.nsimplify(rho_z)

    z_top = H_s - r * sp.cos(th)
    rho_s = r0_s + rz_s * z

    M_inner_z = sp.integrate(rho_s * r, (z, 0, z_top))
    M_inner_th = sp.simplify(sp.integrate(M_inner_z, (th, 0, 2 * sp.pi)))
    M_sym = sp.simplify(sp.integrate(M_inner_th, (r, 0, R_s)))

    Mxy_inner_z = sp.integrate(z * rho_s * r, (z, 0, z_top))
    Mxy_inner_th = sp.simplify(sp.integrate(Mxy_inner_z, (th, 0, 2 * sp.pi)))
    Mxy_sym = sp.simplify(sp.integrate(Mxy_inner_th, (r, 0, R_s)))

    # Tính thêm x_G để định vị chính xác điểm trọng tâm trong không gian 3D
    Myz_inner_z = sp.integrate((r * sp.cos(th)) * rho_s * r, (z, 0, z_top))
    Myz_inner_th = sp.simplify(sp.integrate(Myz_inner_z, (th, 0, 2 * sp.pi)))
    Myz_sym = sp.simplify(sp.integrate(Myz_inner_th, (r, 0, R_s)))

    zG_sym = sp.simplify(Mxy_sym / M_sym)
    xG_sym = sp.simplify(Myz_sym / M_sym)

    M_ex = float(M_sym)
    Mxy_ex = float(Mxy_sym)
    zG_ex = float(zG_sym)
    xG_ex = float(xG_sym)

    # --- 2. Kiểm chứng số bằng scipy.integrate.tplquad (tọa độ trụ) ---
    # Thứ tự biến của tplquad(func, a, b, gfun, hfun, qfun, rfun): func(z, r, th)
    M_num, _ = tplquad(
        lambda zv, rv, tv: (rho0 + rho_z * zv) * rv,
        0.0,
        2.0 * np.pi,
        lambda tv: 0.0,
        lambda tv: R,
        lambda tv, rv: 0.0,
        lambda tv, rv: H - rv * np.cos(tv),
        epsabs=1e-4,
        epsrel=1e-6,
    )
    Mxy_num, _ = tplquad(
        lambda zv, rv, tv: zv * (rho0 + rho_z * zv) * rv,
        0.0,
        2.0 * np.pi,
        lambda tv: 0.0,
        lambda tv: R,
        lambda tv, rv: 0.0,
        lambda tv, rv: H - rv * np.cos(tv),
        epsabs=1e-4,
        epsrel=1e-6,
    )
    zG_num = Mxy_num / M_num

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Khối lượng M", "Giải tích": f"{M_ex:.4f}", "Kiểm chứng số": f"{M_num:.4f}", "Sai số tương đối (%)": f"{_rel_err_pct(M_ex, M_num):.2e}", "Đơn vị": "kg"},
            {"Đại lượng": "Mô-men tĩnh M_xy", "Giải tích": f"{Mxy_ex:.4f}", "Kiểm chứng số": f"{Mxy_num:.4f}", "Sai số tương đối (%)": f"{_rel_err_pct(Mxy_ex, Mxy_num):.2e}", "Đơn vị": "kg·m"},
            {"Đại lượng": "Cao độ trọng tâm z_G", "Giải tích": f"{zG_ex:.6f}", "Kiểm chứng số": f"{zG_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(zG_ex, zG_num):.2e}", "Đơn vị": "m"},
        ]
    )

    M_over_pi = float(sp.simplify(M_sym / sp.pi))
    Mxy_over_pi = float(sp.simplify(Mxy_sym / sp.pi))

    steps = [
        {
            "title": "Bước 1: Thiết lập cận tích phân trong tọa độ trụ",
            "latex": rf"\Omega = \left\{{(r, \theta, z) : 0 \le r \le {R:g},\; 0 \le \theta \le 2\pi,\; 0 \le z \le {H:g} - r\cos\theta\right\}},\quad dV = r\,dz\,dr\,d\theta",
        },
        {
            "title": "Bước 2: Tích phân tính tổng khối lượng M",
            "latex": (
                rf"M = \int_0^{{{R:g}}} \left({sp.latex(M_inner_th)}\right)\,dr = {M_over_pi:g}\pi \approx {M_ex:.2f}\text{{ kg}}"
            ),
        },
        {
            "title": "Bước 3: Tích phân tính mô-men tĩnh M_xy",
            "latex": (
                rf"M_{{xy}} = \int_0^{{{R:g}}} \left({sp.latex(Mxy_inner_th)}\right)\,dr = {Mxy_over_pi:g}\pi \approx {Mxy_ex:.2f}\text{{ kg}}\cdot\text{{m}}"
            ),
        },
        {
            "title": "Bước 4: Cao độ trọng tâm z_G (và hoành độ x_G do mặt vát nghiêng)",
            "latex": (
                rf"z_G = \frac{{M_{{xy}}}}{{M}} = {sp.latex(zG_sym)} \approx {zG_ex:.3f}\text{{ m}}, \qquad "
                rf"x_G \approx {xG_ex:.3f}\text{{ m}},\quad y_G = 0\text{{ m}}"
            ),
        },
    ]

    metrics = [
        {"label": "Khối lượng M", "value": f"{M_ex:,.2f} kg"},
        {"label": "Mô-men tĩnh M_xy", "value": f"{Mxy_ex:,.2f} kg·m"},
        {"label": "Cao độ trọng tâm z_G", "value": f"{zG_ex:.3f} m"},
        {"label": "Dạng phân số z_G", "value": str(zG_sym)},
    ]

    conclusion = (
        f"Khối bệ đỡ bê tông không đồng chất có tổng khối lượng **M = {M_over_pi:g}π ≈ {M_ex:,.2f} kg** "
        f"(≈ {M_ex/1000:.2f} tấn) và mô-men tĩnh **M_xy = {Mxy_over_pi:g}π ≈ {Mxy_ex:,.2f} kg·m**. "
        f"Cao độ trọng tâm đạt **z_G = {zG_sym} ≈ {zG_ex:.3f} m** (cao hơn mức trung bình hình học H/2 = {H/2:.2f} m "
        f"nhờ cả mặt vát nghiêng và mật độ bê tông tăng theo z; đồng thời x_G ≈ {xG_ex:.3f} m lệch về phía vát cao x < 0)."
    )

    # --- 3. Vẽ đồ thị 3D khối trụ vát mặt nghiêng z = H - x ---
    fig, axes = create_mixed_figure(["3d"], nrows=1, ncols=1, figsize=(9.6, 6.6))
    ax = axes[0]

    # Mặt trụ xung quanh
    th_g = np.linspace(0, 2 * np.pi, 90)
    s_g = np.linspace(0, 1.0, 45)
    TH, SS = np.meshgrid(th_g, s_g)
    Xc = R * np.cos(TH)
    Yc = R * np.sin(TH)
    Zc = SS * (H - Xc)

    surf_side = ax.plot_surface(Xc, Yc, Zc, cmap="plasma", alpha=0.68, edgecolor="none", antialiased=True)

    # Mặt vát nghiêng phía trên z = H - x
    r_top = np.linspace(0, R, 35)
    RR, TT = np.meshgrid(r_top, th_g)
    Xt = RR * np.cos(TT)
    Yt = RR * np.sin(TT)
    Zt = H - Xt
    ax.plot_surface(Xt, Yt, Zt, cmap="plasma", alpha=0.85, edgecolor="none")

    # Đáy tròn z = 0
    ax.plot(R * np.cos(th_g), R * np.sin(th_g), np.zeros_like(th_g), color=PALETTE["dark"], lw=1.8)
    # Viền đỉnh vát
    ax.plot(R * np.cos(th_g), R * np.sin(th_g), H - R * np.cos(th_g), color=PALETTE["dark"], lw=1.8)

    # Vòng tròn nét đứt đánh dấu cao độ trọng tâm z = z_G và điểm trọng tâm đỏ
    ax.plot(
        R * np.cos(th_g),
        R * np.sin(th_g),
        np.full_like(th_g, zG_ex),
        color=PALETTE["accent"],
        lw=2.2,
        ls="--",
        label=f"Mức cao độ z_G = {zG_ex:.3f} m",
    )
    ax.scatter(
        [xG_ex],
        [0.0],
        [zG_ex],
        color=PALETTE["accent"],
        edgecolor="white",
        s=150,
        zorder=12,
        label=f"Trọng tâm G({xG_ex:.2f}, 0, {zG_ex:.3f})",
    )
    ax.plot([xG_ex, xG_ex], [0, 0], [0, zG_ex], color=PALETTE["accent"], lw=2.0, ls=":")

    fig.colorbar(surf_side, ax=ax, shrink=0.68, pad=0.08, label="Cao độ z (m)")
    style_3d_axes(ax, "x (m)", "y (m)", "z (m)", f"Khối bệ đỡ trụ vát nghiêng z = {H:g} - x (z_G = {zG_ex:.3f} m)", elev=22, azim=-52)
    ax.legend(loc="upper right", fontsize=8.6)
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
        "fig_filename": "bai_09_be_do_be_tong_tru.png",
    }


# =============================================================================
# BÀI 12: TỔNG CÔNG SUẤT NHIỆT TRÊN TẤM PIN MẶT TRỜI (TÍCH PHÂN KÉP CHỮ NHẬT)
# =============================================================================
def solve_prob_12(params: Dict[str, Any]) -> Dict[str, Any]:
    Lx = float(params["Lx"])
    Ly = float(params["Ly"])
    q0 = float(params["q0"])
    qx = float(params["qx"])
    qy = float(params["qy"])

    if Lx <= 0 or Ly <= 0:
        return {"ok": False, "error_msg": "Kích thước tấm pin L_x và L_y phải lớn hơn 0."}

    x, y = sp.symbols("x y", real=True)
    q_sym = sp.nsimplify(q0) + sp.nsimplify(qx) * x + sp.nsimplify(qy) * y
    inner_y = sp.integrate(q_sym, (y, 0, sp.nsimplify(Ly)))
    Q_sym = sp.integrate(inner_y, (x, 0, sp.nsimplify(Lx)))
    Q_ex = float(Q_sym)
    q_avg = Q_ex / (Lx * Ly)

    Q_num, _ = dblquad(lambda yv, xv: q0 + qx * xv + qy * yv, 0.0, Lx, lambda xv: 0.0, lambda xv: Ly)

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Tổng công suất nhiệt Q", "Giải tích": f"{Q_ex:.6f}", "Kiểm chứng số": f"{Q_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(Q_ex, Q_num):.2e}", "Đơn vị": "W"},
            {"Đại lượng": "Mật độ trung bình q_avg", "Giải tích": f"{q_avg:.6f}", "Kiểm chứng số": f"{Q_num/(Lx*Ly):.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(q_avg, Q_num/(Lx*Ly)):.2e}", "Đơn vị": "W/m²"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Áp dụng định lý Fubini tích phân theo biến y trước",
            "latex": rf"\int_0^{{{Ly:g}}} ({q0:g} + {qx:g}x + {qy:g}y)\,dy = {sp.latex(sp.expand(inner_y))}",
        },
        {
            "title": "Bước 2: Tích phân lớp ngoài theo biến x",
            "latex": rf"Q = \int_0^{{{Lx:g}}} \left({sp.latex(sp.expand(inner_y))}\right)\,dx = {Q_ex:.2f}\text{{ W}}",
        },
    ]

    metrics = [
        {"label": "Tổng công suất nhiệt Q", "value": f"{Q_ex:.2f} W"},
        {"label": "Diện tích tấm pin", "value": f"{Lx * Ly:.2f} m²"},
        {"label": "Mật độ trung bình", "value": f"{q_avg:.2f} W/m²"},
    ]

    conclusion = (
        f"Tổng công suất nhiệt thu nhận trên toàn bộ tấm pin mặt trời diện tích {Lx:g} × {Ly:g} = {Lx*Ly:.2f} m² là "
        f"**Q = {Q_ex:.2f} W** (mật độ trung bình **{q_avg:.2f} W/m²**), khớp tuyệt đối với phương pháp cầu phương `dblquad`."
    )

    fig, axes = create_mixed_figure([None, "3d"], nrows=1, ncols=2, figsize=(13.6, 5.5))
    ax1, ax2 = axes

    xg = np.linspace(0, Lx, 120)
    yg = np.linspace(0, Ly, 120)
    X, Y = np.meshgrid(xg, yg)
    Z = q0 + qx * X + qy * Y

    cf = ax1.contourf(X, Y, Z, levels=22, cmap="inferno")
    cs = ax1.contour(X, Y, Z, levels=8, colors="white", linewidths=0.8, alpha=0.8)
    ax1.clabel(cs, inline=True, fontsize=8.2, fmt="%.0f")
    fig.colorbar(cf, ax=ax1, fraction=0.046, pad=0.04, label="q(x, y) (W/m²)")
    style_2d_axes(ax1, "x (m)", "y (m)", "Heatmap mật độ công suất bức xạ q(x, y)", equal=False, grid=False)

    surf = ax2.plot_surface(X, Y, Z, cmap="inferno", edgecolor="none", alpha=0.92)
    fig.colorbar(surf, ax=ax2, shrink=0.68, pad=0.08, label="q (W/m²)")
    style_3d_axes(ax2, "x (m)", "y (m)", "q(x, y) (W/m²)", f"Mặt bức xạ 3D trên tấm pin (Q = {Q_ex:.1f} W)", elev=26, azim=-128)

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
        "fig_filename": "bai_12_cong_suat_tam_pin.png",
    }


# =============================================================================
# BÀI 13: TỔNG ĐIỆN TÍCH TRONG HÌNH TRỤ (TÍCH PHÂN BỘI BA TỌA ĐỘ TRỤ)
# =============================================================================
def solve_prob_13(params: Dict[str, Any]) -> Dict[str, Any]:
    R = float(params["R"])
    h = float(params["h"])
    rho0 = float(params["rho0"])

    if R <= 0 or h <= 0:
        return {"ok": False, "error_msg": "Bán kính R và chiều cao h phải lớn hơn 0."}

    r, th, z = sp.symbols("r theta z", real=True)
    R_s, h_s, r0_s = sp.nsimplify(R), sp.nsimplify(h), sp.nsimplify(rho0)
    Q_sym = sp.simplify(
        sp.integrate(
            sp.integrate(sp.integrate((r0_s + r**2) * r, (z, 0, h_s)), (r, 0, R_s)),
            (th, 0, 2 * sp.pi),
        )
    )
    Q_ex = float(Q_sym)
    Q_over_pi = float(sp.simplify(Q_sym / sp.pi))

    Q_num, _ = tplquad(
        lambda zv, rv, tv: (rho0 + rv**2) * rv,
        0.0,
        2.0 * np.pi,
        lambda tv: 0.0,
        lambda tv: R,
        lambda tv, rv: 0.0,
        lambda tv, rv: h,
    )

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Tổng điện tích Q", "Giải tích": f"{Q_ex:.6f}", "Kiểm chứng số": f"{Q_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(Q_ex, Q_num):.2e}", "Đơn vị": "C"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Biểu diễn mật độ điện tích trong tọa độ trụ",
            "latex": rf"\rho(r) = {rho0:g} + r^2, \quad dV = r\,dz\,dr\,d\theta, \quad r\in[0, {R:g}],\; \theta\in[0, 2\pi],\; z\in[0, {h:g}]",
        },
        {
            "title": "Bước 2: Tách tích phân độc lập và tính kết quả",
            "latex": (
                rf"Q = \int_0^{{2\pi}} d\theta \int_0^{{{h:g}}} dz \int_0^{{{R:g}}} \left({rho0:g}r + r^3\right)\,dr"
                rf" = 2\pi \cdot {h:g} \cdot \left[\frac{{{rho0:g}r^2}}{{2}} + \frac{{r^4}}{{4}}\right]_0^{{{R:g}}}"
                rf" = {Q_over_pi:g}\pi \approx {Q_ex:.4f}\text{{ C}}"
            ),
        },
    ]

    metrics = [
        {"label": "Tổng điện tích Q", "value": f"{Q_ex:.2f} C"},
        {"label": "Dạng chính xác", "value": f"{Q_over_pi:g}π C"},
        {"label": "Thể tích trụ V", "value": f"{np.pi * R**2 * h:.2f} m³"},
        {"label": "Mật độ cực đại (r=R)", "value": f"{rho0 + R**2:.2f} C/m³"},
    ]

    conclusion = (
        f"Tổng điện tích chứa trong khối trụ bán kính R = {R:g} m, cao h = {h:g} m bằng **Q = {Q_over_pi:g}π ≈ {Q_ex:.2f} C**. "
        f"Do mật độ ρ tăng bậc hai theo bán kính, vùng vỏ ngoài gần mặt trụ r = R đóng góp tỷ trọng điện tích lớn nhất."
    )

    # --- Vẽ đồ thị 3D hình trụ & 2D lát cắt ngang phân bố mật độ ---
    fig, axes = create_mixed_figure(["3d", None], nrows=1, ncols=2, figsize=(13.6, 5.6))
    ax1, ax2 = axes

    th_g = np.linspace(0, 2 * np.pi, 80)
    z_g = np.linspace(0, h, 35)
    TH, ZZ = np.meshgrid(th_g, z_g)
    Xc = R * np.cos(TH)
    Yc = R * np.sin(TH)

    ax1.plot_surface(Xc, Yc, ZZ, color="#60A5FA", alpha=0.38, edgecolor="none")
    # Nắp trên tô màu theo mật độ ρ(r)
    r_g = np.linspace(0, R, 40)
    RR, TT = np.meshgrid(r_g, th_g)
    Xt = RR * np.cos(TT)
    Yt = RR * np.sin(TT)
    Rho_t = rho0 + RR**2
    ax1.plot_surface(Xt, Yt, np.full_like(Xt, h), facecolors=plt.cm.plasma((Rho_t - rho0) / max(R**2, 1e-9)), alpha=0.88, edgecolor="none")
    ax1.plot(R * np.cos(th_g), R * np.sin(th_g), np.zeros_like(th_g), color=PALETTE["dark"], lw=1.6)
    ax1.plot(R * np.cos(th_g), R * np.sin(th_g), np.full_like(th_g, h), color=PALETTE["dark"], lw=1.6)
    style_3d_axes(ax1, "x (m)", "y (m)", "z (m)", f"Khối trụ mang điện 3D (R={R:g} m, h={h:g} m)", elev=24, azim=-48)

    # Subplot 2: Lát cắt ngang 2D tô màu ρ(r)
    cf = ax2.contourf(Xt, Yt, Rho_t, levels=22, cmap="plasma")
    cs = ax2.contour(Xt, Yt, Rho_t, levels=6, colors="white", linewidths=0.8, alpha=0.75)
    ax2.clabel(cs, inline=True, fontsize=8.2, fmt="%.1f")
    cbar = fig.colorbar(cf, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Mật độ điện tích ρ (C/m³)")
    ax2.add_patch(Circle((0, 0), R, fill=False, edgecolor=PALETTE["dark"], lw=2.0))
    style_2d_axes(ax2, "x (m)", "y (m)", "Lát cắt ngang 2D phân bố mật độ ρ(r) = ρ₀ + r²", equal=True, grid=True)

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
        "fig_filename": "bai_13_dien_tich_hinh_tru.png",
    }


# =============================================================================
# BÀI 16: TRỌNG TÂM BẢN MÃ TAM GIÁC KHÔNG ĐỒNG CHẤT (TÍCH PHÂN KÉP)
# =============================================================================
def solve_prob_16(params: Dict[str, Any]) -> Dict[str, Any]:
    a = float(params["a"])
    if a <= 0:
        return {"ok": False, "error_msg": "Cạnh bản mã a phải lớn hơn 0."}

    x, y = sp.symbols("x y", real=True)
    a_s = sp.nsimplify(a)
    rho_s = x * y

    m_sym = sp.integrate(sp.integrate(rho_s, (y, 0, a_s - x)), (x, 0, a_s))
    My_sym = sp.integrate(sp.integrate(x * rho_s, (y, 0, a_s - x)), (x, 0, a_s))
    Mx_sym = sp.integrate(sp.integrate(y * rho_s, (y, 0, a_s - x)), (x, 0, a_s))

    m_ex = float(m_sym)
    My_ex = float(My_sym)
    Mx_ex = float(Mx_sym)
    xG_ex = My_ex / m_ex
    yG_ex = Mx_ex / m_ex
    xG_geom = a / 3.0
    yG_geom = a / 3.0

    # Kiểm chứng số dblquad
    m_num, _ = dblquad(lambda yv, xv: xv * yv, 0.0, a, lambda xv: 0.0, lambda xv: a - xv)
    My_num, _ = dblquad(lambda yv, xv: (xv**2) * yv, 0.0, a, lambda xv: 0.0, lambda xv: a - xv)
    Mx_num, _ = dblquad(lambda yv, xv: xv * (yv**2), 0.0, a, lambda xv: 0.0, lambda xv: a - xv)
    xG_num = My_num / m_num
    yG_num = Mx_num / m_num

    comparison_df = pd.DataFrame(
        [
            {"Đại lượng": "Khối lượng m", "Giải tích": f"{m_ex:.6f}", "Kiểm chứng số": f"{m_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(m_ex, m_num):.2e}", "Đơn vị": "kg"},
            {"Đại lượng": "Mô-men tĩnh M_y", "Giải tích": f"{My_ex:.6f}", "Kiểm chứng số": f"{My_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(My_ex, My_num):.2e}", "Đơn vị": "kg·m"},
            {"Đại lượng": "Mô-men tĩnh M_x", "Giải tích": f"{Mx_ex:.6f}", "Kiểm chứng số": f"{Mx_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(Mx_ex, Mx_num):.2e}", "Đơn vị": "kg·m"},
            {"Đại lượng": "Trọng tâm x_G", "Giải tích": f"{xG_ex:.6f}", "Kiểm chứng số": f"{xG_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(xG_ex, xG_num):.2e}", "Đơn vị": "m"},
            {"Đại lượng": "Trọng tâm y_G", "Giải tích": f"{yG_ex:.6f}", "Kiểm chứng số": f"{yG_num:.6f}", "Sai số tương đối (%)": f"{_rel_err_pct(yG_ex, yG_num):.2e}", "Đơn vị": "m"},
        ]
    )

    steps = [
        {
            "title": "Bước 1: Tính tổng khối lượng m trên miền tam giác D",
            "latex": rf"m = \int_0^{{{a:g}}}\int_0^{{{a:g}-x}} xy\,dy\,dx = \frac{{a^4}}{{24}} = {sp.latex(m_sym)} = {m_ex:.4f}\text{{ kg}}",
        },
        {
            "title": "Bước 2: Tính mô-men tĩnh M_x, M_y (đối xứng qua y = x)",
            "latex": rf"M_y = M_x = \int_0^{{{a:g}}}\int_0^{{{a:g}-x}} x^2 y\,dy\,dx = \frac{{a^5}}{{60}} = {sp.latex(My_sym)} = {My_ex:.4f}\text{{ kg}}\cdot\text{{m}}",
        },
        {
            "title": "Bước 3: So sánh trọng tâm vật lý và trọng tâm hình học",
            "latex": (
                rf"G_{{\text{{vật lý}}}} = \left(\frac{{2a}}{{5}},\; \frac{{2a}}{{5}}\right) = \left({xG_ex:.4f},\; {yG_ex:.4f}\right)\text{{ m}}"
                r" \quad \text{vs} \quad "
                rf"G_{{\text{{hình học}}}} = \left(\frac{{a}}{{3}},\; \frac{{a}}{{3}}\right) = \left({xG_geom:.4f},\; {yG_geom:.4f}\right)\text{{ m}}"
            ),
        },
    ]

    metrics = [
        {"label": "Khối lượng m", "value": f"{m_ex:.3f} kg"},
        {"label": "M_x = M_y", "value": f"{Mx_ex:.2f} kg·m"},
        {"label": "Trọng tâm vật lý", "value": f"({xG_ex:.2f}, {yG_ex:.2f}) m"},
        {"label": "Tâm hình học", "value": f"({xG_geom:.2f}, {yG_geom:.2f}) m"},
    ]

    conclusion = (
        f"Bản mã tam giác không đồng chất cạnh a = {a:g} m có khối lượng **m = {m_ex:.3f} kg** và mô-men tĩnh "
        f"**M_x = M_y = {Mx_ex:.2f} kg·m**. Do mật độ ρ = xy bằng 0 dọc hai cạnh góc vuông và lớn nhất ở giữa cạnh huyền, "
        f"trọng tâm vật lý **({xG_ex:.2f}, {yG_ex:.2f}) m** bị kéo dịch ra xa góc vuông so với tâm hình học **({xG_geom:.2f}, {yG_geom:.2f}) m**."
    )

    # --- Vẽ đồ thị 2D bản mã tô màu mật độ ρ ---
    fig, ax = create_figure(nrows=1, ncols=1, figsize=(8.4, 6.6))

    u = np.linspace(0, 1, 140)
    v = np.linspace(0, 1, 140)
    U, V = np.meshgrid(u, v)
    X_tri = a * U
    Y_tri = a * (1.0 - U) * V
    RHO = X_tri * Y_tri

    cf = ax.contourf(X_tri, Y_tri, RHO, levels=24, cmap="YlGnBu")
    fig.colorbar(cf, ax=ax, fraction=0.045, pad=0.04, label="Mật độ bề mặt ρ = xy (kg/m²)")
    ax.add_patch(Polygon([[0, 0], [a, 0], [0, a]], closed=True, fill=False, edgecolor=PALETTE["dark"], linewidth=2.3, zorder=6))
    ax.plot([0, a / 2], [0, a / 2], ls=":", color=PALETTE["muted"], lw=1.2, label="Trục đối xứng y = x")

    ax.scatter([xG_geom], [yG_geom], color=PALETTE["warning"], edgecolor="black", s=110, zorder=9, label=f"Tâm hình học ({xG_geom:.2f}, {yG_geom:.2f})")
    ax.scatter([xG_ex], [yG_ex], color=PALETTE["accent"], edgecolor="white", marker="*", s=240, zorder=10, label=f"Trọng tâm vật lý ({xG_ex:.2f}, {yG_ex:.2f})")
    ax.annotate("", xy=(xG_ex, yG_ex), xytext=(xG_geom, yG_geom), arrowprops=dict(arrowstyle="->", color="black", lw=2.0), zorder=11)

    ax.set_xlim(-0.08 * a, 1.1 * a)
    ax.set_ylim(-0.08 * a, 1.1 * a)
    style_2d_axes(ax, "x (m)", "y (m)", f"Phân bố mật độ ρ = xy & Trọng tâm bản mã tam giác (a = {a:g} m)", equal=True, grid=True)
    ax.legend(loc="upper right", fontsize=8.6)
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
        "fig_filename": "bai_16_trong_tam_ban_ma.png",
    }


# Import bổ sung cho cmap trong Bài 13
import matplotlib.pyplot as plt  # noqa: E402
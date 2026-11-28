"""
core/fourier_series.py
Giải và vẽ đồ thị cho bài toán Chuỗi Fourier & Phổ cộng hưởng:
- Bài 4: Dao động & cộng hưởng khung nhà 3 tầng chịu kích thích sóng vuông lẻ
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd
from scipy.integrate import quad

from utils.plotter import (
    PALETTE,
    create_figure,
    style_2d_axes,
)


def _rel_err_pct(exact: float, num: float) -> float:
    if abs(exact) > 1e-12:
        return abs(num - exact) / abs(exact) * 100.0
    return abs(num - exact) * 100.0


def solve_prob_04(params: Dict[str, Any]) -> Dict[str, Any]:
    F0 = float(params["F0"])
    omega0 = float(params["omega0"])
    omega_n = float(params["omega_n"])
    n_harmonics = int(params["n_harmonics"])

    if F0 <= 0 or omega0 <= 0 or omega_n <= 0:
        return {"ok": False, "error_msg": "Các tham số F₀, ω₀ và ω_n phải lớn hơn 0."}

    T = 2.0 * np.pi / omega0

    # --- 1. Hệ số Fourier giải tích & kiểm chứng số bằng quad (tách điểm gián đoạn t = 0) ---
    # Sóng vuông lẻ: F(t) = -F0 trên (-T/2, 0), +F0 trên (0, T/2)
    def num_a0() -> float:
        i1, _ = quad(lambda tv: -F0, -T / 2.0, 0.0)
        i2, _ = quad(lambda tv: F0, 0.0, T / 2.0)
        return (2.0 / T) * (i1 + i2)

    def num_an(k: int) -> float:
        i1, _ = quad(lambda tv: -F0 * np.cos(k * omega0 * tv), -T / 2.0, 0.0)
        i2, _ = quad(lambda tv: F0 * np.cos(k * omega0 * tv), 0.0, T / 2.0)
        return (2.0 / T) * (i1 + i2)

    def num_bn(k: int) -> float:
        i1, _ = quad(lambda tv: -F0 * np.sin(k * omega0 * tv), -T / 2.0, 0.0)
        i2, _ = quad(lambda tv: F0 * np.sin(k * omega0 * tv), 0.0, T / 2.0)
        return (2.0 / T) * (i1 + i2)

    a0_num = num_a0()
    check_ks = [1, 2, 3, 4, 5, 7]
    comp_rows = [
        {
            "Hệ số Fourier": "a₀ (thành phần một chiều)",
            "Giải tích": "0.000000",
            "Kiểm chứng số (quad)": f"{a0_num:.6f}",
            "Sai số tương đối (%)": f"{_rel_err_pct(0.0, a0_num):.2e}",
            "Đơn vị": "N",
        }
    ]
    for k in check_ks:
        bn_ex = (4.0 * F0 / (k * np.pi)) if (k % 2 == 1) else 0.0
        bn_nu = num_bn(k)
        an_nu = num_an(k)
        comp_rows.append(
            {
                "Hệ số Fourier": f"b_{k} (tần số ω_{k} = {k*omega0:g} rad/s)",
                "Giải tích": f"{bn_ex:.6f}",
                "Kiểm chứng số (quad)": f"{bn_nu:.6f}",
                "Sai số tương đối (%)": f"{_rel_err_pct(bn_ex, bn_nu):.2e}",
                "Đơn vị": "N",
            }
        )
        if k in (1, 2):
            comp_rows.append(
                {
                    "Hệ số Fourier": f"a_{k} (hàm lẻ ⇒ bằng 0)",
                    "Giải tích": "0.000000",
                    "Kiểm chứng số (quad)": f"{an_nu:.6f}",
                    "Sai số tương đối (%)": f"{_rel_err_pct(0.0, an_nu):.2e}",
                    "Đơn vị": "N",
                }
            )
    comparison_df = pd.DataFrame(comp_rows)

    # --- 2. Quét phổ hài & kiểm tra cộng hưởng an toàn với sai số 1e-6 ---
    max_k_scan = max(n_harmonics, int(np.ceil(omega_n / omega0)) + 4)
    ks_plot = np.arange(1, n_harmonics + 1)
    omegas_plot = ks_plot * omega0
    amps_plot = np.array([(4.0 * F0 / (k * np.pi)) if (k % 2 == 1) else 0.0 for k in ks_plot])

    resonant_odd_k = None
    resonant_even_k = None
    for k in range(1, max_k_scan + 1):
        if abs(k * omega0 - omega_n) < 1e-6:
            if k % 2 == 1:
                resonant_odd_k = k
            else:
                resonant_even_k = k
            break

    # Bảng phổ các hài lẻ đầu tiên
    spec_rows: List[Dict[str, Any]] = []
    for k in range(1, n_harmonics + 1, 2):
        wk = k * omega0
        bk = 4.0 * F0 / (k * np.pi)
        is_res = abs(wk - omega_n) < 1e-6
        spec_rows.append(
            {
                "Bậc hài k": k,
                "Tần số ω_k (rad/s)": f"{wk:.2f}",
                "Biên độ b_k (N)": f"{bk:.2f}",
                "Tỷ lệ b_k / b_1 (%)": f"{100.0 / k:.2f}%",
                "Trạng thái cộng hưởng": "CỘNG HƯỞNG NGUY HIỂM!" if is_res else "An toàn",
            }
        )
    spectrum_df = pd.DataFrame(spec_rows)

    b1 = 4.0 * F0 / np.pi
    b3 = 4.0 * F0 / (3.0 * np.pi)
    b5 = 4.0 * F0 / (5.0 * np.pi)
    b7 = 4.0 * F0 / (7.0 * np.pi)

    steps = [
        {
            "title": "Bước 1: Khai thác tính chất hàm lẻ của xung lực vuông F(t)",
            "text": f"Chu kỳ T = 2π/ω₀ = {T:.4f} s. Do F(-t) = -F(t), mọi hệ số cosin triệt tiêu:",
            "latex": r"a_0 = 0, \qquad a_n = 0 \quad (\forall n \ge 1)",
        },
        {
            "title": "Bước 2: Tính hệ số sin b_n",
            "latex": (
                r"b_n = \frac{4}{T}\int_0^{T/2} F_0 \sin(n\omega_0 t)\,dt = \frac{2F_0}{n\pi}\left(1 - (-1)^n\right)"
                r"= \begin{cases} 0, & n = 2k \\ \dfrac{4F_0}{n\pi}, & n = 2k - 1 \end{cases}"
            ),
        },
        {
            "title": "Bước 3: Khai triển chuỗi Fourier và các hài lẻ đầu tiên",
            "latex": (
                rf"F(t) = \frac{{4F_0}}{{\pi}}\sum_{{k=1}}^{{\infty}} \frac{{\sin\big((2k-1)\omega_0 t\big)}}{{2k-1}}"
                r"\\"
                rf"b_1 \approx {b1:.2f}\text{{ N}},\quad b_3 \approx {b3:.2f}\text{{ N}},\quad "
                rf"b_5 \approx {b5:.2f}\text{{ N}},\quad b_7 \approx {b7:.2f}\text{{ N}}"
            ),
        },
        {
            "title": "Bước 4: Kiểm tra điều kiện cộng hưởng |kω₀ - ω_n| < 10⁻⁶",
            "latex": (
                rf"\frac{{\omega_n}}{{\omega_0}} = \frac{{{omega_n:g}}}{{{omega0:g}}} = {omega_n / omega0:.4f}"
                + (
                    rf" \implies \text{{Trùng hài lẻ bậc }} k = {resonant_odd_k}\; (\omega_{{{resonant_odd_k}}} = {resonant_odd_k*omega0:g}\text{{ rad/s}}, \; b_{{{resonant_odd_k}}} \approx {4*F0/(resonant_odd_k*np.pi):.2f}\text{{ N}})"
                    if resonant_odd_k is not None
                    else (
                        rf" \implies \text{{Trùng hài chẵn bậc }} k = {resonant_even_k}\; (\text{{biên độ }} b_{{{resonant_even_k}}} = 0 \Rightarrow \text{{không kích thích cộng hưởng}})"
                        if resonant_even_k is not None
                        else r" \implies \text{Không trùng hài lẻ nào trong phổ (không xảy ra cộng hưởng)}"
                    )
                )
            ),
        },
    ]

    if resonant_odd_k is not None:
        res_badge = f"Cộng hưởng bậc {resonant_odd_k} (ω={resonant_odd_k*omega0:g})"
        conclusion = (
            f"CẢNH BÁO CỘNG HƯỞNG: Tần số riêng khung nhà **ω_n = {omega_n:g} rad/s** trùng khít với **hài lẻ bậc {resonant_odd_k}** "
            f"(ω_{resonant_odd_k} = {resonant_odd_k*omega0:g} rad/s) có biên độ lực kích thích **b_{resonant_odd_k} ≈ {4*F0/(resonant_odd_k*np.pi):.2f} N** "
            f"(bằng {100.0/resonant_odd_k:.1f}% hài cơ bản b₁ ≈ {b1:.2f} N). "
            "Cần thay đổi độ cứng khung (dịch ω_n), bổ sung bộ giảm chấn hoặc điều chỉnh tốc độ thiết bị nguồn (ω₀) để tránh phá hủy kết cấu."
        )
    elif resonant_even_k is not None:
        res_badge = f"An toàn (trùng hài chẵn k={resonant_even_k}, b_k=0)"
        conclusion = (
            f"Mặc dù ω_n = {omega_n:g} rad/s bằng {resonant_even_k}ω₀, nhưng sóng vuông lẻ **không chứa hài chẵn** (b_{resonant_even_k} = 0 N), "
            "nên về mặt lý thuyết không kích thích cộng hưởng trực tiếp. Tuy nhiên trong thực tế nếu xung lực mất đối xứng nhẹ, cần lưu ý biên độ an toàn."
        )
    else:
        nearest_odd = max(1, int(round((omega_n / omega0 - 1) / 2)) * 2 + 1)
        res_badge = "Không cộng hưởng"
        conclusion = (
            f"Tần số riêng kết cấu ω_n = {omega_n:g} rad/s không trùng với bất kỳ hài lẻ nào của lực kích thích "
            f"(hài lẻ gần nhất là k = {nearest_odd} tại ω = {nearest_odd*omega0:g} rad/s). "
            f"Hệ kết cấu làm việc ngoài vùng cộng hưởng với b₁ ≈ {b1:.2f} N, b₃ ≈ {b3:.2f} N."
        )

    metrics = [
        {"label": "Chu kỳ T = 2π/ω₀", "value": f"{T:.4f} s"},
        {"label": "Hài cơ bản b₁", "value": f"{b1:.2f} N"},
        {"label": "Hài bậc 3: b₃", "value": f"{b3:.2f} N"},
        {"label": "Kiểm tra cộng hưởng", "value": res_badge},
    ]

    # --- 3. Vẽ đồ thị: Subplot 1 (Xung vuông + tổng riêng N=1,3,9,25), Subplot 2 (Phổ stem + ω_n) ---
    fig, (ax1, ax2) = create_figure(nrows=1, ncols=2, figsize=(13.8, 5.5))

    t_grid = np.linspace(-T / 2.0, 1.5 * T, 1200)
    # Sóng vuông gốc: sign(sin(omega0 * t))
    s_raw = np.sin(omega0 * t_grid)
    F_square = np.where(s_raw >= 0, F0, -F0)

    ax1.plot(t_grid, F_square, color=PALETTE["dark"], lw=2.0, ls="--", alpha=0.85, label="Sóng vuông gốc F(t)")

    partial_orders = [
        (1, PALETTE["warning"], 1.5),
        (3, PALETTE["secondary"], 1.6),
        (9, PALETTE["purple"], 1.7),
        (25, PALETTE["primary"], 2.0),
    ]
    for N_ord, col, lw in partial_orders:
        s_N = np.zeros_like(t_grid)
        for k in range(1, N_ord + 1, 2):
            s_N += (4.0 * F0 / (k * np.pi)) * np.sin(k * omega0 * t_grid)
        ax1.plot(t_grid, s_N, color=col, lw=lw, label=f"Tổng riêng N = {N_ord}")

    style_2d_axes(ax1, "Thời gian t (s)", "Lực kích thích F(t) (N)", "Xấp xỉ xung vuông bằng chuỗi Fourier (hiệu ứng Gibbs)", equal=False, grid=True)
    ax1.legend(loc="upper right", fontsize=8.3)

    # Subplot 2: Phổ biên độ stem + đường thẳng đứng nét đứt tại ω = ω_n
    markerline, stemlines, baseline = ax2.stem(omegas_plot, amps_plot, linefmt="-", markerfmt="o", basefmt=" ")
    plt.setp(stemlines, color=PALETTE["primary"], linewidth=1.8)
    plt.setp(markerline, color=PALETTE["primary"], markersize=6.5)

    # Luôn vẽ đường thẳng đứng nét đứt tại ω = ω_n
    ax2.axvline(omega_n, color=PALETTE["accent"], lw=2.2, ls="--", label=f"Tần số riêng ω_n = {omega_n:g} rad/s")

    # Khoanh tròn đỏ nếu trùng hài lẻ
    if resonant_odd_k is not None:
        w_res = resonant_odd_k * omega0
        amp_res = 4.0 * F0 / (resonant_odd_k * np.pi)
        ax2.scatter(
            [w_res],
            [amp_res],
            s=280,
            facecolors="none",
            edgecolors=PALETTE["accent"],
            linewidths=2.6,
            zorder=10,
            label=f"Cộng hưởng tại k={resonant_odd_k} (b={amp_res:.1f} N)",
        )
        ax2.annotate(
            f"CỘNG HƯỞNG!\nk = {resonant_odd_k}, ω = {w_res:g}\nb = {amp_res:.1f} N",
            xy=(w_res, amp_res),
            xytext=(w_res + 0.12 * max(omegas_plot[-1], omega_n), amp_res + 0.18 * b1),
            fontsize=8.6,
            fontweight="bold",
            color=PALETTE["accent"],
            bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=PALETTE["accent"]),
            arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=1.6),
        )

    # Ghi nhãn nhanh 3 hài lẻ đầu
    for k_lbl in (1, 3, 5):
        if k_lbl <= n_harmonics:
            wk_lbl = k_lbl * omega0
            bk_lbl = 4.0 * F0 / (k_lbl * np.pi)
            ax2.text(wk_lbl, bk_lbl + 0.03 * b1, f"k={k_lbl}\n{bk_lbl:.0f}N", ha="center", va="bottom", fontsize=7.8, color=PALETTE["dark"])

    x_upper = max(float(omegas_plot[-1]), omega_n) * 1.12
    ax2.set_xlim(0, x_upper)
    ax2.set_ylim(0, b1 * 1.22)
    style_2d_axes(ax2, "Tần số góc ω (rad/s)", "Biên độ hài b_k (N)", "Phổ biên độ Fourier & Kiểm tra cộng hưởng", equal=False, grid=True)
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout()

    return {
        "ok": True,
        "error_msg": None,
        "steps": steps,
        "metrics": metrics,
        "comparison_df": comparison_df,
        "extra_tables": [{"title": "Phổ các hài lẻ và trạng thái cộng hưởng", "df": spectrum_df}],
        "conclusion": conclusion,
        "fig": fig,
        "fig_filename": "bai_04_chuoi_fourier_cong_huong.png",
    }


import matplotlib.pyplot as plt  # noqa: E402
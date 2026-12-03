"""
presets.py
Cấu hình nhóm bài toán, đề bài, tham số mặc định (để sinh UI động trên Sidebar)
và đáp án kiểm chứng chuẩn cho toàn bộ 25 bài toán Giải tích 2 & Mô phỏng FEM.
"""

from typing import Dict, Any, List


GROUPS: Dict[str, Dict[str, Any]] = {
    "A": {
        "name": "Bảo",
        "problems": [1, 2, 3, 4, 5],
    },
    "B": {
        "name": "Phú",
        "problems": [6, 7, 8, 9, 10],
    },
    "C": {
        "name": "Kỳ",
        "problems": [11, 12, 13, 14, 15],
    },
    "D": {
        "name": "Trí",
        "problems": [16, 17, 18, 19, 20],
    },
    "E": {
        "name": "Sơn",
        "problems": [21, 22, 23, 24, 25],
    },
}


PROBLEMS: Dict[int, Dict[str, Any]] = {
    # =========================================================================
    # NHÓM A: CƠ KỸ THUẬT ĐỊNH HƯỚNG NHẬT BẢN
    # =========================================================================
    1: {
        "id": 1,
        "group": "A",
        "title": "Bài 1 – Tập trung ứng suất quanh lỗ chốt (Gradient & Đạo hàm hướng)",
        "short_title": "Bài 1: Tập trung ứng suất quanh lỗ chốt",
        "topic": "Gradient, Đạo hàm theo hướng & Sai phân trung tâm",
        "module": "diff_fields",
        "solver": "solve_prob_01",
        "statement_md": (
            r"Trường ứng suất quanh lỗ chốt bán kính $R$ trên tấm chịu kéo được mô hình hóa bởi:"
            "\n\n"
            r"$$\sigma(x, y) = \sigma_0 \left(1 + \frac{R^2}{x^2 + y^2}\right), \quad x^2 + y^2 \ge R^2$$"
            "\n\n"
            r"1. Tính ứng suất $\sigma(M)$, vectơ gradient $\nabla\sigma(M)$ và độ lớn $\|\nabla\sigma(M)\|$ tại điểm $M(x_M, y_M)$."
            "\n"
            r"2. Tính đạo hàm theo hướng vectơ $\vec{u} = (u_x, u_y)$ (sau khi chuẩn hóa $\hat{u} = \vec{u}/\|\vec{u}\|$)."
            "\n"
            r"3. Đối chiếu bằng sai phân trung tâm ($h = 10^{-6}$) và xác định ứng suất cực đại $\sigma_{\max}$ tại mép lỗ $r = R$."
        ),
        "reference_summary": (
            "Mặc định: σ(M) = 153.75 MPa | ∇σ(M) = (-843.75, -843.75) MPa/m | "
            "‖∇σ(M)‖ ≈ 1193.24 MPa/m | D_u σ(M) ≈ -1193.24 MPa/m | σ_max = 240.00 MPa."
        ),
        "params": [
            {"key": "sigma0", "label": "Ứng suất danh nghĩa σ₀ (MPa)", "widget": "number", "default": 120.0, "min": 1.0, "max": 2000.0, "step": 10.0, "format": "%.2f"},
            {"key": "R", "label": "Bán kính lỗ chốt R (m)", "widget": "number", "default": 0.03, "min": 0.005, "max": 0.5, "step": 0.005, "format": "%.4f"},
            {"key": "xM", "label": "Tọa độ x_M (m)", "widget": "number", "default": 0.04, "min": -0.5, "max": 0.5, "step": 0.005, "format": "%.4f"},
            {"key": "yM", "label": "Tọa độ y_M (m)", "widget": "number", "default": 0.04, "min": -0.5, "max": 0.5, "step": 0.005, "format": "%.4f"},
            {"key": "ux", "label": "Thành phần hướng u_x", "widget": "number", "default": 1.0, "min": -10.0, "max": 10.0, "step": 0.5, "format": "%.2f"},
            {"key": "uy", "label": "Thành phần hướng u_y", "widget": "number", "default": 1.0, "min": -10.0, "max": 10.0, "step": 0.5, "format": "%.2f"},
        ],
    },
    2: {
        "id": 2,
        "group": "A",
        "title": "Bài 2 – Biên dạng cánh NACA 0012 (Công thức Green)",
        "short_title": "Bài 2: Biên dạng cánh NACA 0012 (Green)",
        "topic": "Công thức Green, Lưu số & Lực nâng Kutta–Joukowski",
        "module": "line_green",
        "solver": "solve_prob_02",
        "statement_md": (
            r"Biên dạng cánh đối xứng NACA 0012 với biến không thứ nguyên $\xi = x/c \in [0, 1]$ (mép sau khép kín):"
            "\n\n"
            r"$$y_t(x) = 5tc\left(0.2969\sqrt{\xi} - 0.1260\xi - 0.3516\xi^2 + 0.2843\xi^3 - 0.1036\xi^4\right)$$"
            "\n\n"
            r"1. Tính diện tích mặt cắt $S$ bằng tích phân giải tích và kiểm chứng bằng tích phân đường kín Green rời rạc định hướng dương $C^+$:"
            r" $S = \frac{1}{2}\oint_{C^+}(x\,dy - y\,dx)$."
            "\n"
            r"2. Tính lưu số $\Gamma = \omega S$ và lực nâng trên đơn vị chiều dài sải cánh $L' = \rho U_\infty \Gamma$."
        ),
        "reference_summary": (
            "Mặc định: S_exact ≈ 0.08171 m² (S_num ≈ 0.08169 m², sai số ≈ 0.02%) | "
            "Γ ≈ 4.0853 m²/s | L' ≈ 250.22 N/m."
        ),
        "params": [
            {"key": "c", "label": "Dây cung cánh c (m)", "widget": "number", "default": 1.0, "min": 0.1, "max": 10.0, "step": 0.1, "format": "%.2f"},
            {"key": "t", "label": "Tỷ số bề dày tương đối t", "widget": "slider", "default": 0.12, "min": 0.04, "max": 0.30, "step": 0.01, "format": "%.2f"},
            {"key": "omega", "label": "Độ xoáy ω (s⁻¹)", "widget": "number", "default": 50.0, "min": 1.0, "max": 500.0, "step": 5.0, "format": "%.2f"},
            {"key": "rho", "label": "Khối lượng riêng không khí ρ (kg/m³)", "widget": "number", "default": 1.225, "min": 0.1, "max": 5.0, "step": 0.025, "format": "%.3f"},
            {"key": "U_inf", "label": "Vận tốc dòng tự do U_∞ (m/s)", "widget": "number", "default": 50.0, "min": 1.0, "max": 300.0, "step": 5.0, "format": "%.2f"},
            {"key": "n_pts", "label": "Số điểm chia nửa biên dạng N", "widget": "slider", "default": 250, "min": 50, "max": 1000, "step": 50},
        ],
    },
    3: {
        "id": 3,
        "group": "A",
        "title": "Bài 3 – Robot hàn 3-DOF 3R (Ma trận Jacobian & Kỳ dị)",
        "short_title": "Bài 3: Robot hàn 3-DOF 3R (Jacobian)",
        "topic": "Ma trận Jacobian, Động học vận tốc & Phân tích kỳ dị",
        "module": "taylor_jacobian",
        "solver": "solve_prob_03",
        "statement_md": (
            r"Tay máy robot hàn 3 bậc tự do 3R có động học thuận:"
            "\n\n"
            r"$$r = L_2\cos\theta_2 + L_3\cos(\theta_2+\theta_3), \quad s = L_2\sin\theta_2 + L_3\sin(\theta_2+\theta_3)$$"
            r"$$x = r\cos\theta_1, \quad y = r\sin\theta_1, \quad z = L_1 + s$$"
            "\n\n"
            r"1. Lập ma trận Jacobian $J(\theta)$ và chứng minh $\det(J) = -r L_2 L_3 \sin\theta_3$."
            "\n"
            r"2. Tính tọa độ đầu công tác $M$, định thức $\det(J)$, vectơ vận tốc $v = J\dot{\theta}$ và tốc độ $\|v\|$."
            "\n"
            r"3. Tự động tìm mọi cấu hình kỳ dị khuỷu tay ($\sin\theta_3=0$) và kỳ dị vai ($r(\theta_3)=0$) trên $\theta_3 \in [-180^\circ, 180^\circ]$."
        ),
        "reference_summary": (
            "Mặc định: M(0.2389, 0.1380, 1.0433) m | det(J) ≈ -0.03584 m³ | "
            "v = [-0.0130, 0.2474, -0.1492]ᵀ m/s | ‖v‖ ≈ 0.2892 m/s."
        ),
        "params": [
            {"key": "L1", "label": "Chiều dài khâu L₁ (m)", "widget": "number", "default": 0.4, "min": 0.05, "max": 3.0, "step": 0.05, "format": "%.2f"},
            {"key": "L2", "label": "Chiều dài khâu L₂ (m)", "widget": "number", "default": 0.5, "min": 0.05, "max": 3.0, "step": 0.05, "format": "%.2f"},
            {"key": "L3", "label": "Chiều dài khâu L₃ (m)", "widget": "number", "default": 0.3, "min": 0.05, "max": 3.0, "step": 0.05, "format": "%.2f"},
            {"key": "th1_deg", "label": "Góc khớp θ₁ (độ)", "widget": "slider", "default": 30.0, "min": -180.0, "max": 180.0, "step": 5.0, "format": "%.1f"},
            {"key": "th2_deg", "label": "Góc khớp θ₂ (độ)", "widget": "slider", "default": 45.0, "min": -180.0, "max": 180.0, "step": 5.0, "format": "%.1f"},
            {"key": "th3_deg", "label": "Góc khớp θ₃ (độ)", "widget": "slider", "default": 60.0, "min": -180.0, "max": 180.0, "step": 5.0, "format": "%.1f"},
            {"key": "dth1", "label": "Vận tốc góc θ̇₁ (rad/s)", "widget": "number", "default": 0.8, "min": -10.0, "max": 10.0, "step": 0.1, "format": "%.2f"},
            {"key": "dth2", "label": "Vận tốc góc θ̇₂ (rad/s)", "widget": "number", "default": -0.4, "min": -10.0, "max": 10.0, "step": 0.1, "format": "%.2f"},
            {"key": "dth3", "label": "Vận tốc góc θ̇₃ (rad/s)", "widget": "number", "default": 0.5, "min": -10.0, "max": 10.0, "step": 0.1, "format": "%.2f"},
        ],
    },
    4: {
        "id": 4,
        "group": "A",
        "title": "Bài 4 – Dao động & cộng hưởng khung nhà 3 tầng (Chuỗi Fourier)",
        "short_title": "Bài 4: Dao động khung nhà (Chuỗi Fourier)",
        "topic": "Chuỗi Fourier sóng vuông & Phân tích phổ cộng hưởng",
        "module": "fourier_series",
        "solver": "solve_prob_04",
        "statement_md": (
            r"Khung nhà 3 tầng có tần số dao động riêng $\omega_n$ chịu kích thích tuần hoàn dạng sóng vuông lẻ biên độ $F_0$, tần số góc cơ bản $\omega_0$ (chu kỳ $T = 2\pi/\omega_0$):"
            "\n\n"
            r"$$F(t) = \begin{cases} +F_0, & 0 < t < T/2 \\ -F_0, & -T/2 < t < 0 \end{cases}$$"
            "\n\n"
            r"1. Khai triển chuỗi Fourier xác định $a_0, a_n, b_n$ và dựng các tổng riêng $N = 1, 3, 9, 25$."
            "\n"
            r"2. Kiểm tra điều kiện cộng hưởng $|k\omega_0 - \omega_n| < 10^{-6}$ với các hài lẻ hiện hữu trong phổ biên độ."
        ),
        "reference_summary": (
            "Mặc định: a₀ = a_n = b_{2k} = 0 | b₁ ≈ 1018.59 N, b₃ ≈ 339.53 N, b₅ ≈ 203.72 N, b₇ ≈ 145.51 N | "
            "Cộng hưởng tại hài bậc 3 (ω₃ = 12 rad/s)."
        ),
        "params": [
            {"key": "F0", "label": "Biên độ lực kích thích F₀ (N)", "widget": "number", "default": 800.0, "min": 10.0, "max": 20000.0, "step": 50.0, "format": "%.1f"},
            {"key": "omega0", "label": "Tần số cơ bản ω₀ (rad/s)", "widget": "number", "default": 4.0, "min": 0.5, "max": 50.0, "step": 0.5, "format": "%.2f"},
            {"key": "omega_n", "label": "Tần số riêng kết cấu ω_n (rad/s)", "widget": "number", "default": 12.0, "min": 0.5, "max": 100.0, "step": 0.5, "format": "%.2f"},
            {"key": "n_harmonics", "label": "Số hài tối đa trên phổ", "widget": "slider", "default": 15, "min": 7, "max": 35, "step": 2},
        ],
    },
    5: {
        "id": 5,
        "group": "A",
        "title": "Bài 5 – Thoát nhiệt mô-đun pin EV (Định lý Gauss-Ostrogradsky)",
        "short_title": "Bài 5: Thoát nhiệt pin EV (Gauss-Ostrogradsky)",
        "topic": "Định luật Fourier & Định lý Gauss-Ostrogradsky (6 mặt hộp)",
        "module": "surface_gauss",
        "solver": "solve_prob_05",
        "statement_md": (
            r"Mô-đun pin xe điện dạng hộp $V = [-a, a] \times [-b, b] \times [-c, c]$ có hệ số dẫn nhiệt $k$ và trường nhiệt độ:"
            "\n\n"
            r"$$T(x, y, z) = T_0 - c_x x^2 - c_y y^2 - c_z z^2 \quad (^\circ\text{C})$$"
            "\n\n"
            r"1. Xác định mật độ dòng nhiệt $\vec{q} = -k\nabla T$ và độ phân kỳ $\operatorname{div}(\vec{q})$."
            "\n"
            r"2. Tính tổng công suất nhiệt thoát ra bằng tích phân khối $P_{\text{volume}} = \iiint_V \operatorname{div}(\vec{q})\,dV$ "
            r"và đối chiếu trực tiếp với tổng 6 tích phân mặt $P_{\text{surface}} = \Phi_x + \Phi_y + \Phi_z$."
        ),
        "reference_summary": (
            "Mặc định: div(q) = 7000 W/m³ | P_volume = P_surface = 56.00 W | "
            "Φ_x = 8 W (14.3%), Φ_y = 16 W (28.6%), Φ_z = 32 W (57.1%)."
        ),
        "params": [
            {"key": "a", "label": "Nửa chiều dài a (m)", "widget": "number", "default": 0.20, "min": 0.01, "max": 2.0, "step": 0.01, "format": "%.3f"},
            {"key": "b", "label": "Nửa chiều rộng b (m)", "widget": "number", "default": 0.10, "min": 0.01, "max": 2.0, "step": 0.01, "format": "%.3f"},
            {"key": "c", "label": "Nửa chiều cao c (m)", "widget": "number", "default": 0.05, "min": 0.01, "max": 2.0, "step": 0.01, "format": "%.3f"},
            {"key": "k", "label": "Hệ số dẫn nhiệt k (W/(m·K))", "widget": "number", "default": 2.5, "min": 0.1, "max": 500.0, "step": 0.5, "format": "%.2f"},
            {"key": "T0", "label": "Nhiệt độ tâm T₀ (°C)", "widget": "number", "default": 60.0, "min": 20.0, "max": 200.0, "step": 5.0, "format": "%.1f"},
            {"key": "cx", "label": "Hệ số suy giảm nhiệt c_x (°C/m²)", "widget": "number", "default": 200.0, "min": 10.0, "max": 5000.0, "step": 20.0, "format": "%.1f"},
            {"key": "cy", "label": "Hệ số suy giảm nhiệt c_y (°C/m²)", "widget": "number", "default": 400.0, "min": 10.0, "max": 5000.0, "step": 20.0, "format": "%.1f"},
            {"key": "cz", "label": "Hệ số suy giảm nhiệt c_z (°C/m²)", "widget": "number", "default": 800.0, "min": 10.0, "max": 5000.0, "step": 50.0, "format": "%.1f"},
        ],
    },

    # =========================================================================
    # NHÓM B: CƠ KỸ THUẬT & KẾT CẤU XÂY DỰNG
    # =========================================================================
    6: {
        "id": 6,
        "group": "B",
        "title": "Bài 6 – Dầm chữ nhật chịu uốn tối ưu từ phôi tròn (Lagrange 2 biến)",
        "short_title": "Bài 6: Dầm chữ nhật tối ưu (Lagrange 2 biến)",
        "topic": "Cực trị có điều kiện – Nhân tử Lagrange 2 biến",
        "module": "optimization",
        "solver": "solve_prob_06",
        "statement_md": (
            r"Từ một phôi gỗ/thép tiết diện tròn đường kính $D$, cần gia công dầm tiết diện chữ nhật kích thước $b \times h$ ($b, h > 0$) "
            r"sao cho khả năng chịu uốn (tỷ lệ với mô-men kháng uốn $W_x = \frac{1}{6}bh^2$) đạt cực đại:"
            "\n\n"
            r"$$\max \; S(b, h) = b h^2 \quad \text{với ràng buộc} \quad b^2 + h^2 = D^2$$"
            "\n\n"
            r"Giải bằng phương pháp nhân tử Lagrange, kiểm tra điều kiện đủ và đối chiếu bằng tối ưu số `scipy.optimize`."
        ),
        "reference_summary": (
            "Mặc định (D = 40 cm): b = 40/√3 ≈ 23.09 cm | h = 40√2/√3 ≈ 32.66 cm | "
            "Tỷ lệ tối ưu h/b = √2 ≈ 1.4142."
        ),
        "params": [
            {"key": "D", "label": "Đường kính phôi tròn D (cm)", "widget": "number", "default": 40.0, "min": 5.0, "max": 300.0, "step": 2.0, "format": "%.2f"},
        ],
    },
    7: {
        "id": 7,
        "group": "B",
        "title": "Bài 7 – Hợp lực & tâm áp lực bản móng tam giác (Tích phân kép)",
        "short_title": "Bài 7: Bản móng tam giác (Tích phân kép)",
        "topic": "Tích phân kép trên miền tam giác & Độ lệch tâm áp lực",
        "module": "multiple_integrals",
        "solver": "solve_prob_07",
        "statement_md": (
            r"Bản móng hình tam giác có các đỉnh $(0, 0), (a, 0), (0, b)$ chịu phản lực nền phân bố bậc nhất:"
            "\n\n"
            r"$$q(x, y) = q_0 + q_x x + q_y y \quad (\text{kN/m}^2)$$"
            "\n\n"
            r"Tính hợp lực $R = \iint_D q\,dx\,dy$, các mô-men tĩnh $M_y = \iint_D xq\,dx\,dy$, $M_x = \iint_D yq\,dx\,dy$, "
            r"tọa độ tâm áp lực $C(x_C, y_C)$ và so sánh với trọng tâm hình học $G(a/3, b/3)$."
        ),
        "reference_summary": (
            "Mặc định: R = 240 kN | M_y = 336 kN·m | M_x = 504 kN·m | "
            "Tâm áp lực C(1.40, 2.10) m so với G(1.333, 2.000) m."
        ),
        "params": [
            {"key": "a", "label": "Cạnh đáy theo trục Ox: a (m)", "widget": "number", "default": 4.0, "min": 0.5, "max": 30.0, "step": 0.5, "format": "%.2f"},
            {"key": "b", "label": "Cạnh đứng theo trục Oy: b (m)", "widget": "number", "default": 6.0, "min": 0.5, "max": 30.0, "step": 0.5, "format": "%.2f"},
            {"key": "q0", "label": "Áp lực gốc q₀ (kN/m²)", "widget": "number", "default": 12.0, "min": 0.0, "max": 500.0, "step": 1.0, "format": "%.2f"},
            {"key": "qx", "label": "Hệ số gradient q_x (kN/m³)", "widget": "number", "default": 3.0, "min": 0.0, "max": 100.0, "step": 0.5, "format": "%.2f"},
            {"key": "qy", "label": "Hệ số gradient q_y (kN/m³)", "widget": "number", "default": 2.0, "min": 0.0, "max": 100.0, "step": 0.5, "format": "%.2f"},
        ],
    },
    8: {
        "id": 8,
        "group": "B",
        "title": "Bài 8 – Mô-men quán tính tiết diện khoét rỗng lệch tâm (Tọa độ cực)",
        "short_title": "Bài 8: Mô-men quán tính khoét rỗng (Cực)",
        "topic": "Tích phân kép trong tọa độ cực & Định lý trục song song",
        "module": "multiple_integrals",
        "solver": "solve_prob_08",
        "statement_md": (
            r"Xét tiết diện phẳng $D$ gồm hình tròn lớn $x^2 + y^2 \le 4R^2$ khoét bỏ lỗ tròn lệch tâm $x^2 + y^2 \le 2Rx$."
            "\n\n"
            r"1. Tính mô-men quán tính $I_y = \iint_D x^2\,dx\,dy$ bằng tọa độ cực (giữ dạng ký hiệu theo $R$)."
            "\n"
            r"2. Tính phần trăm suy giảm độ cứng uốn quanh trục $Oy$ và so sánh với trường hợp khoét lỗ đồng tâm cùng bán kính $R$."
        ),
        "reference_summary": (
            "Mặc định (R = 1): I_y1 = 4πR⁴ | I_y2 = (5/4)πR⁴ ⇒ I_y = (11/4)πR⁴ = 2.75πR⁴ "
            "(giảm 31.25% so với 6.25% nếu khoét đồng tâm)."
        ),
        "params": [
            {"key": "R", "label": "Tham số bán kính R (m)", "widget": "number", "default": 1.0, "min": 0.1, "max": 20.0, "step": 0.1, "format": "%.2f"},
        ],
    },
    9: {
        "id": 9,
        "group": "B",
        "title": "Bài 9 – Trọng tâm khối bệ đỡ bê tông không đồng chất (Tọa độ trụ)",
        "short_title": "Bài 9: Bệ đỡ bê tông không đồng chất (Trụ)",
        "topic": "Tích phân bội ba trong tọa độ trụ",
        "module": "multiple_integrals",
        "solver": "solve_prob_09",
        "statement_md": (
            r"Khối bệ đỡ bê tông $\Omega$ giới hạn bởi hình trụ $x^2 + y^2 \le R^2$ và mặt cắt nghiêng $0 \le z \le H - x$ ($H \ge R$), "
            r"với khối lượng riêng thay đổi theo chiều cao $\rho(x, y, z) = \rho_0 + \rho_z z\text{ (kg/m}^3\text{)}$."
            "\n\n"
            r"Sử dụng tọa độ trụ tính khối lượng $M = \iiint_\Omega \rho\,dV$, mô-men tĩnh $M_{xy} = \iiint_\Omega z\rho\,dV$, "
            r"cao độ trọng tâm $z_G = M_{xy}/M$ và đối chiếu bằng tích phân số `scipy.integrate.tplquad`."
        ),
        "reference_summary": (
            "Mặc định (R=3, H=4): M = 90506.25π ≈ 284333.77 kg | "
            "M_xy = 210750π ≈ 662090.65 kg·m | z_G = 11240/4827 ≈ 2.329 m."
        ),
        "params": [
            {"key": "R", "label": "Bán kính trụ R (m)", "widget": "number", "default": 3.0, "min": 0.5, "max": 15.0, "step": 0.5, "format": "%.2f"},
            {"key": "H", "label": "Chiều cao tâm H (m, yêu cầu H ≥ R)", "widget": "number", "default": 4.0, "min": 0.5, "max": 25.0, "step": 0.5, "format": "%.2f"},
            {"key": "rho0", "label": "Mật độ đáy ρ₀ (kg/m³)", "widget": "number", "default": 2400.0, "min": 500.0, "max": 8000.0, "step": 50.0, "format": "%.1f"},
            {"key": "rho_z", "label": "Gradient mật độ ρ_z (kg/m⁴)", "widget": "number", "default": 50.0, "min": 0.0, "max": 1000.0, "step": 10.0, "format": "%.1f"},
        ],
    },
    10: {
        "id": 10,
        "group": "B",
        "title": "Bài 10 – Công của trường lực trên cơ cấu nâng chuyển (Tích phân đường loại 2)",
        "short_title": "Bài 10: Công trường lực (Tích phân đường)",
        "topic": "Tích phân đường loại 2 & Trường lực thế",
        "module": "line_green",
        "solver": "solve_prob_10",
        "statement_md": (
            r"Tính công $A = \int_C \vec{F}\cdot d\vec{r}$ của trường lực phẳng:"
            "\n\n"
            r"$$\vec{F}(x, y) = \left(2xy + y^2,\; x^2 + 2xy + 3y^2\right) \text{ (N)}$$"
            "\n\n"
            r"khi dịch chuyển dọc cung parabol $C: y = x^2$ từ $O(0,0)$ đến $A(x_A, x_A^2)$."
            "\n"
            r"1. Kiểm tra điều kiện trường thế $\frac{\partial P}{\partial y} = \frac{\partial Q}{\partial x}$ và tìm hàm thế vị $u(x, y)$."
            "\n"
            r"2. Tính $A = u(A) - u(O)$ và đối chiếu bằng tích phân tham số trực tiếp dọc parabol và dọc đoạn thẳng $OA$."
        ),
        "reference_summary": (
            "Mặc định (x_A = 2 ⇒ A(2,4)): u(x,y) = x²y + xy² + y³ | Công A = 112.00 J."
        ),
        "params": [
            {"key": "xA", "label": "Hoành độ điểm cuối x_A (m)", "widget": "number", "default": 2.0, "min": -5.0, "max": 5.0, "step": 0.25, "format": "%.2f"},
        ],
    },

    # =========================================================================
    # NHÓM C: 5 VÍ DỤ ỨNG DỤNG THỰC TẾ GIẢI TÍCH 2
    # =========================================================================
    11: {
        "id": 11,
        "group": "C",
        "title": "Bài 11 – Nhiệt độ cực đại trên chip điện tử (Cực trị miền đóng)",
        "short_title": "Bài 11: Nhiệt độ cực đại chip điện tử",
        "topic": "Cực trị trên miền đóng, Ma trận Hessian & Khảo sát biên",
        "module": "optimization",
        "solver": "solve_prob_11",
        "statement_md": (
            r"Phân bố nhiệt độ trên bề mặt chip điện tử hình chữ nhật $[0, L_x] \times [0, L_y]$ (cm):"
            "\n\n"
            r"$$T(x, y) = 40 + 2x + 3y^2 - 4xy \quad (^\circ\text{C})$$"
            "\n\n"
            r"Tìm điểm dừng nội, phân loại bằng định thức Hessian $D = T_{xx}T_{yy} - T_{xy}^2$, khảo sát toàn bộ 4 cạnh biên và 4 đỉnh "
            r"để xác định $T_{\max}$ và $T_{\min}$ trên miền đóng."
        ),
        "reference_summary": (
            "Mặc định (L_x=2, L_y=1): Điểm dừng nội (3/4, 1/2) là yên ngựa (D = -16 < 0) | "
            "T_max = 44°C tại (2, 0) | T_min = 39°C tại (2, 1)."
        ),
        "params": [
            {"key": "Lx", "label": "Chiều dài chip L_x (cm)", "widget": "number", "default": 2.0, "min": 0.5, "max": 10.0, "step": 0.25, "format": "%.2f"},
            {"key": "Ly", "label": "Chiều rộng chip L_y (cm)", "widget": "number", "default": 1.0, "min": 0.5, "max": 10.0, "step": 0.25, "format": "%.2f"},
        ],
    },
    12: {
        "id": 12,
        "group": "C",
        "title": "Bài 12 – Tổng công suất nhiệt trên tấm pin mặt trời (Tích phân kép chữ nhật)",
        "short_title": "Bài 12: Công suất nhiệt tấm pin mặt trời",
        "topic": "Tích phân kép trên miền chữ nhật",
        "module": "multiple_integrals",
        "solver": "solve_prob_12",
        "statement_md": (
            r"Mật độ công suất bức xạ nhiệt trên tấm pin mặt trời miền chữ nhật $[0, L_x] \times [0, L_y]$ (m):"
            "\n\n"
            r"$$q(x, y) = q_0 + q_x x + q_y y \quad (\text{W/m}^2)$$"
            "\n\n"
            r"Tính tổng công suất nhiệt $Q = \int_0^{L_x}\int_0^{L_y} q(x, y)\,dy\,dx$ bằng giải tích (SymPy) và đối chiếu số (`scipy.integrate.dblquad`)."
        ),
        "reference_summary": "Mặc định (2m × 3m): Tổng công suất nhiệt Q = 810.00 W.",
        "params": [
            {"key": "Lx", "label": "Chiều rộng L_x (m)", "widget": "number", "default": 2.0, "min": 0.5, "max": 20.0, "step": 0.5, "format": "%.2f"},
            {"key": "Ly", "label": "Chiều dài L_y (m)", "widget": "number", "default": 3.0, "min": 0.5, "max": 20.0, "step": 0.5, "format": "%.2f"},
            {"key": "q0", "label": "Mật độ nền q₀ (W/m²)", "widget": "number", "default": 100.0, "min": 0.0, "max": 1500.0, "step": 10.0, "format": "%.1f"},
            {"key": "qx", "label": "Hệ số q_x (W/m³)", "widget": "number", "default": 20.0, "min": 0.0, "max": 200.0, "step": 5.0, "format": "%.1f"},
            {"key": "qy", "label": "Hệ số q_y (W/m³)", "widget": "number", "default": 10.0, "min": 0.0, "max": 200.0, "step": 5.0, "format": "%.1f"},
        ],
    },
    13: {
        "id": 13,
        "group": "C",
        "title": "Bài 13 – Tổng điện tích trong hình trụ (Tích phân bội ba tọa độ trụ)",
        "short_title": "Bài 13: Tổng điện tích trong hình trụ",
        "topic": "Tích phân bội ba trong hệ tọa độ trụ",
        "module": "multiple_integrals",
        "solver": "solve_prob_13",
        "statement_md": (
            r"Một khối trụ đặc bán kính $R$, chiều cao $h$ ($x^2 + y^2 \le R^2,\; 0 \le z \le h$) có mật độ điện tích khối:"
            "\n\n"
            r"$$\rho(x, y, z) = \rho_0 + x^2 + y^2 \quad (\text{C/m}^3)$$"
            "\n\n"
            r"Tính tổng điện tích $Q = \iiint_\Omega \rho\,dV$ bằng tọa độ trụ và kiểm chứng bằng tích phân số."
        ),
        "reference_summary": "Mặc định (R=2, h=3, ρ₀=2): Q = 48π ≈ 150.80 C.",
        "params": [
            {"key": "R", "label": "Bán kính hình trụ R (m)", "widget": "number", "default": 2.0, "min": 0.2, "max": 15.0, "step": 0.2, "format": "%.2f"},
            {"key": "h", "label": "Chiều cao hình trụ h (m)", "widget": "number", "default": 3.0, "min": 0.2, "max": 20.0, "step": 0.5, "format": "%.2f"},
            {"key": "rho0", "label": "Mật độ điện tích tâm ρ₀ (C/m³)", "widget": "number", "default": 2.0, "min": 0.0, "max": 100.0, "step": 0.5, "format": "%.2f"},
        ],
    },
    14: {
        "id": 14,
        "group": "C",
        "title": "Bài 14 – Chiều dài dây cáp parabol (Độ dài cung)",
        "short_title": "Bài 14: Chiều dài dây cáp parabol",
        "topic": "Tích phân độ dài cung đường cong phẳng",
        "module": "line_green",
        "solver": "solve_prob_14",
        "statement_md": (
            r"Một đoạn dây cáp treo có dạng đường cong parabol $y = a x^2$ trên đoạn $x \in [0, x_{\max}]$."
            "\n\n"
            r"1. Tính chiều dài chính xác của dây cáp: $L = \int_0^{x_{\max}} \sqrt{1 + (y'(x))^2}\,dx$."
            "\n"
            r"2. Đối chiếu với tích phân số `scipy.integrate.quad` và so sánh với khoảng cách đường thẳng nối hai đầu mút."
        ),
        "reference_summary": (
            "Mặc định (a=1, x_max=2): L = √17 + (1/4)ln(4 + √17) ≈ 4.647 m "
            "(so với dây thẳng √20 ≈ 4.472 m)."
        ),
        "params": [
            {"key": "a", "label": "Hệ số độ võng parabol a (1/m)", "widget": "number", "default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1, "format": "%.2f"},
            {"key": "x_max", "label": "Nhịp ngang x_max (m)", "widget": "number", "default": 2.0, "min": 0.2, "max": 10.0, "step": 0.2, "format": "%.2f"},
        ],
    },
    15: {
        "id": 15,
        "group": "C",
        "title": "Bài 15 – Ước lượng năng lượng bằng Khai triển Taylor bậc 2",
        "short_title": "Bài 15: Khai triển Taylor bậc 2 hàm 2 biến",
        "topic": "Công thức Taylor bậc 2 & Đánh giá sai số xấp xỉ",
        "module": "taylor_jacobian",
        "solver": "solve_prob_15",
        "statement_md": (
            r"Cho hàm năng lượng hai biến $f(x, y) = e^{x + 2y}$."
            "\n\n"
            r"1. Xây dựng đa thức Taylor bậc 2 $T_2(x, y)$ quanh gốc tọa độ $(0, 0)$."
            "\n"
            r"2. Ước lượng giá trị tại điểm $(x_0, y_0)$, so sánh với giá trị chính xác $f(x_0, y_0)$ và đánh giá sai số tuyệt đối/tương đối."
        ),
        "reference_summary": (
            "Mặc định tại (0.1, 0.2): T₂(x,y) = 1 + x + 2y + 0.5(x² + 4xy + 4y²) | "
            "T₂ = 1.62500 | Thực tế e^0.5 ≈ 1.64872 | Δ ≈ 0.02372."
        ),
        "params": [
            {"key": "x0", "label": "Tọa độ ước lượng x₀", "widget": "number", "default": 0.1, "min": -1.0, "max": 1.0, "step": 0.05, "format": "%.3f"},
            {"key": "y0", "label": "Tọa độ ước lượng y₀", "widget": "number", "default": 0.2, "min": -1.0, "max": 1.0, "step": 0.05, "format": "%.3f"},
        ],
    },

    # =========================================================================
    # NHÓM D: 5 BÀI TOÁN THỰC TẾ NGÀNH CƠ KỸ THUẬT
    # =========================================================================
    16: {
        "id": 16,
        "group": "D",
        "title": "Bài 16 – Trọng tâm bản mã tam giác không đồng chất (Tích phân kép)",
        "short_title": "Bài 16: Trọng tâm bản mã không đồng chất",
        "topic": "Tích phân kép tính khối lượng & trọng tâm vật lý",
        "module": "multiple_integrals",
        "solver": "solve_prob_16",
        "statement_md": (
            r"Bản mã thép dạng tam giác vuông cân có các đỉnh $(0, 0), (a, 0), (0, a)$ với khối lượng riêng bề mặt không đồng chất:"
            "\n\n"
            r"$$\rho(x, y) = x y \quad (\text{kg/m}^2)$$"
            "\n\n"
            r"Tính tổng khối lượng $m$, các mô-men tĩnh $M_x, M_y$, tọa độ trọng tâm vật lý $G_{\text{phys}}(x_G, y_G)$ "
            r"và đánh giá độ lệch so với trọng tâm hình học $G_{\text{geom}}(a/3, a/3)$."
        ),
        "reference_summary": (
            "Mặc định (a = 3 m): m = 27/8 = 3.375 kg | M_x = M_y = 81/20 = 4.05 kg·m | "
            "Trọng tâm vật lý (1.2, 1.2) m vs hình học (1.0, 1.0) m."
        ),
        "params": [
            {"key": "a", "label": "Cạnh góc vuông bản mã a (m)", "widget": "number", "default": 3.0, "min": 0.5, "max": 20.0, "step": 0.5, "format": "%.2f"},
        ],
    },
    17: {
        "id": 17,
        "group": "D",
        "title": "Bài 17 – Tính nén được của dòng lưu chất 3D (Divergence)",
        "short_title": "Bài 17: Tính nén được dòng lưu chất 3D",
        "topic": "Toán tử Divergence (Độ phân kỳ) trong Cơ học chất lỏng",
        "module": "diff_fields",
        "solver": "solve_prob_17",
        "statement_md": (
            r"Cho trường vận tốc dòng lưu chất 3D:"
            "\n\n"
            r"$$\vec{v}(x, y, z) = \left(e^x,\; yz,\; -yz^2\right) \text{ (m/s)}$$"
            "\n\n"
            r"Tính độ phân kỳ $\operatorname{div}(\vec{v}) = \nabla \cdot \vec{v}$ tại điểm $M(x_M, y_M, z_M)$, "
            r"đối chiếu bằng sai phân trung tâm và kết luận dòng lưu chất là nén được hay không nén được (đang giãn nở hay bị nén)."
        ),
        "reference_summary": (
            "Mặc định tại M(0, 2, -1): ∇·v = e^x + z - 2yz = 4.00 s⁻¹ ≠ 0 "
            "(dòng nén được, phần tử lưu chất đang giãn nở thể tích)."
        ),
        "params": [
            {"key": "xM", "label": "Tọa độ x_M (m)", "widget": "number", "default": 0.0, "min": -5.0, "max": 5.0, "step": 0.5, "format": "%.2f"},
            {"key": "yM", "label": "Tọa độ y_M (m)", "widget": "number", "default": 2.0, "min": -5.0, "max": 5.0, "step": 0.5, "format": "%.2f"},
            {"key": "zM", "label": "Tọa độ z_M (m)", "widget": "number", "default": -1.0, "min": -5.0, "max": 5.0, "step": 0.5, "format": "%.2f"},
        ],
    },
    18: {
        "id": 18,
        "group": "D",
        "title": "Bài 18 – Mật độ dòng nhiệt trên tấm kim loại (Gradient & Fourier)",
        "short_title": "Bài 18: Mật độ dòng nhiệt tấm kim loại",
        "topic": "Gradient, Định luật Fourier & Toán tử Laplace",
        "module": "diff_fields",
        "solver": "solve_prob_18",
        "statement_md": (
            r"Trường nhiệt độ dừng trên tấm kim loại có hệ số dẫn nhiệt $k$:"
            "\n\n"
            r"$$T(x, y) = T_0 - a_x x^2 - a_y y^2 \quad (^\circ\text{C})$$"
            "\n\n"
            r"Tại điểm $M(x_M, y_M)$: tính $\nabla T(M)$, mật độ dòng nhiệt $\vec{q} = -k\nabla T$, độ lớn $\|\vec{q}\|$, "
            r"toán tử Laplace $\nabla^2 T$ và suy ra mật độ nguồn nhiệt nội $q''' = -k\nabla^2 T$."
        ),
        "reference_summary": (
            "Mặc định tại M(1, 2): ∇T = (-20, -20) K/m | q = (1000, 1000) W/m² | "
            "‖q‖ = 1000√2 ≈ 1414.21 W/m² | ∇²T = -30 K/m² ⇒ q''' = 1500 W/m³."
        ),
        "params": [
            {"key": "T0", "label": "Nhiệt độ tâm T₀ (°C)", "widget": "number", "default": 200.0, "min": 20.0, "max": 1000.0, "step": 10.0, "format": "%.1f"},
            {"key": "ax", "label": "Hệ số a_x (°C/m²)", "widget": "number", "default": 10.0, "min": 0.5, "max": 200.0, "step": 1.0, "format": "%.1f"},
            {"key": "ay", "label": "Hệ số a_y (°C/m²)", "widget": "number", "default": 5.0, "min": 0.5, "max": 200.0, "step": 1.0, "format": "%.1f"},
            {"key": "k", "label": "Hệ số dẫn nhiệt k (W/(m·K))", "widget": "number", "default": 50.0, "min": 1.0, "max": 500.0, "step": 5.0, "format": "%.1f"},
            {"key": "xM", "label": "Tọa độ x_M (m)", "widget": "number", "default": 1.0, "min": -5.0, "max": 5.0, "step": 0.25, "format": "%.2f"},
            {"key": "yM", "label": "Tọa độ y_M (m)", "widget": "number", "default": 2.0, "min": -5.0, "max": 5.0, "step": 0.25, "format": "%.2f"},
        ],
    },
    19: {
        "id": 19,
        "group": "D",
        "title": "Bài 19 – Lưu lượng khí thoát qua buồng phân phối (Gauss-Ostrogradsky)",
        "short_title": "Bài 19: Lưu lượng khí buồng phân phối",
        "topic": "Định lý Gauss-Ostrogradsky kiểm chứng 6 mặt lập phương",
        "module": "surface_gauss",
        "solver": "solve_prob_19",
        "statement_md": (
            r"Buồng phân phối khí dạng khối lập phương $V = [0, L]^3$ có trường mật độ thông lượng khối lượng:"
            "\n\n"
            r"$$\vec{J}(x, y, z) = \left(2x,\; 3y,\; z^2\right) \text{ kg/(m}^2\cdot\text{s)}$$"
            "\n\n"
            r"Tính tổng lưu lượng khối lượng khí thoát ra khỏi mặt biên kín $\Phi = \iiint_V (\nabla\cdot\vec{J})\,dV$ "
            r"và kiểm chứng trực tiếp bằng tổng tích phân thông lượng qua từng mặt trong 6 mặt của khối lập phương."
        ),
        "reference_summary": (
            "Mặc định (L = 2 m): ∇·J = 5 + 2z | Φ = 56.00 kg/s "
            "(mặt x=2: 16, y=2: 24, z=2: 16; ba mặt tại 0 bằng 0)."
        ),
        "params": [
            {"key": "L", "label": "Cạnh khối lập phương L (m)", "widget": "number", "default": 2.0, "min": 0.5, "max": 10.0, "step": 0.5, "format": "%.2f"},
        ],
    },
    20: {
        "id": 20,
        "group": "D",
        "title": "Bài 20 – Tối ưu lượng thép bể chứa thủy lực không nắp (Lagrange 3 biến)",
        "short_title": "Bài 20: Bể chứa không nắp (Lagrange 3 biến)",
        "topic": "Nhân tử Lagrange 3 biến & Đối chiếu AM–GM",
        "module": "optimization",
        "solver": "solve_prob_20",
        "statement_md": (
            r"Thiết kế bể chứa thủy lực hình hộp chữ nhật không nắp kích thước đáy $x \times y$, chiều cao $z$ ($x, y, z > 0$) "
            r"có thể tích cho trước $V$ sao cho diện tích thép chế tạo đạt cực tiểu:"
            "\n\n"
            r"$$\min \; S(x, y, z) = xy + 2xz + 2yz \quad \text{với ràng buộc} \quad xyz = V$$"
            "\n\n"
            r"Giải bằng nhân tử Lagrange 3 biến, kiểm chứng bằng bất đẳng thức Cauchy (AM–GM) và tối ưu số."
        ),
        "reference_summary": (
            "Mặc định (V = 32 m³): x = 4 m, y = 4 m, z = 2 m | S_min = 48.00 m²."
        ),
        "params": [
            {"key": "V", "label": "Thể tích bể chứa V (m³)", "widget": "number", "default": 32.0, "min": 1.0, "max": 1000.0, "step": 2.0, "format": "%.2f"},
        ],
    },

    # =========================================================================
    # NHÓM E: ỨNG DỤNG TRONG MÔ PHỎNG FEM
    # =========================================================================
    21: {
        "id": 21,
        "group": "E",
        "title": "Bài 21 – Ma trận độ cứng phần tử thanh 2 nút (Tích phân xác định)",
        "short_title": "Bài 21: Ma trận độ cứng phần tử thanh 1D",
        "topic": "Hàm dạng tuyến tính & Tích phân ma trận độ cứng FEM",
        "module": "fem_solvers",
        "solver": "solve_prob_21",
        "statement_md": (
            r"Xét phần tử thanh 1D 2 nút chiều dài $L$, mô-đun đàn hồi $E$, diện tích mặt cắt $A$, "
            r"với các hàm dạng tuyến tính $N_1(x) = 1 - \frac{x}{L},\; N_2(x) = \frac{x}{L}$ và ma trận biến dạng $B = \left[-\frac{1}{L},\; \frac{1}{L}\right]$."
            "\n\n"
            r"Tính chính xác ma trận độ cứng phần tử $K_e = \int_0^L B^T E A B\,dx$ bằng SymPy và đối chiếu bằng cầu phương số."
        ),
        "reference_summary": (
            "Mặc định (E=200 GPa, A=100 mm², L=1 m): K_e = 20×10⁶ [[1, -1], [-1, 1]] N/m."
        ),
        "params": [
            {"key": "E_GPa", "label": "Mô-đun đàn hồi E (GPa)", "widget": "number", "default": 200.0, "min": 1.0, "max": 1000.0, "step": 10.0, "format": "%.1f"},
            {"key": "A_mm2", "label": "Diện tích tiết diện A (mm²)", "widget": "number", "default": 100.0, "min": 1.0, "max": 50000.0, "step": 10.0, "format": "%.1f"},
            {"key": "L", "label": "Chiều dài phần tử L (m)", "widget": "number", "default": 1.0, "min": 0.1, "max": 20.0, "step": 0.1, "format": "%.2f"},
        ],
    },
    22: {
        "id": 22,
        "group": "E",
        "title": "Bài 22 – Quy đổi tải phân bố thành tải nút (Tích phân Gauss 2 điểm)",
        "short_title": "Bài 22: Quy đổi tải phân bố (Gauss 2 điểm)",
        "topic": "Tích phân cầu phương Gauss–Legendre 2 điểm trong FEM",
        "module": "fem_solvers",
        "solver": "solve_prob_22",
        "statement_md": (
            r"Phần tử thanh chiều dài $L$ chịu tải phân bố dọc trục hình thang $q(x) = q_0\left(1 + \frac{x}{L}\right)$ (N/m)."
            "\n\n"
            r"Tính vectơ tải nút tương đương $f_e = \int_0^L N^T(x)\,q(x)\,dx$ bằng cầu phương Gauss 2 điểm "
            r"($\xi_{1,2} = \pm 1/\sqrt{3},\; w_1 = w_2 = 1$) trên tọa độ tự nhiên $\xi \in [-1, 1]$ và đối chiếu với tích phân giải tích."
        ),
        "reference_summary": (
            "Mặc định (L=2 m, q₀=1000 N/m): f_e = [1333.33, 1666.67]ᵀ N | Tổng lực = 3000.00 N (sai số 0%)."
        ),
        "params": [
            {"key": "L", "label": "Chiều dài phần tử L (m)", "widget": "number", "default": 2.0, "min": 0.2, "max": 20.0, "step": 0.2, "format": "%.2f"},
            {"key": "q0", "label": "Cường độ tải gốc q₀ (N/m)", "widget": "number", "default": 1000.0, "min": 10.0, "max": 50000.0, "step": 100.0, "format": "%.1f"},
        ],
    },
    23: {
        "id": 23,
        "group": "E",
        "title": "Bài 23 – Giải hệ Ku = F tìm chuyển vị (Khử Gauss)",
        "short_title": "Bài 23: Giải hệ FEM Ku=F (Khử Gauss)",
        "topic": "Lắp ráp ma trận độ cứng toàn cục & Khử Gauss từng bước",
        "module": "fem_solvers",
        "solver": "solve_prob_23",
        "statement_md": (
            r"Thanh chịu kéo dọc trục chia thành 2 phần tử bằng nhau (mỗi phần tử dài $L_e$, mô-đun $E$, tiết diện $A$), "
            r"ngàm cố định tại nút 1 ($u_1 = 0$) và chịu lực kéo tập trung $F_3$ tại nút 3."
            "\n\n"
            r"Lắp ráp ma trận độ cứng toàn cục $K_{3\times 3}$, áp điều kiện biên, giải hệ thu gọn bằng thuật toán khử Gauss tự viết "
            r"(hiển thị chi tiết từng bước biến đổi ma trận mở rộng) và đối chiếu `np.linalg.solve`."
        ),
        "reference_summary": (
            "Mặc định (L_e=0.5 m, E=200 GPa, A=100 mm², F₃=1000 N): u₂ = 0.025 mm | u₃ = 0.050 mm."
        ),
        "params": [
            {"key": "Le", "label": "Chiều dài mỗi phần tử L_e (m)", "widget": "number", "default": 0.5, "min": 0.1, "max": 10.0, "step": 0.1, "format": "%.2f"},
            {"key": "E_GPa", "label": "Mô-đun đàn hồi E (GPa)", "widget": "number", "default": 200.0, "min": 1.0, "max": 1000.0, "step": 10.0, "format": "%.1f"},
            {"key": "A_mm2", "label": "Diện tích tiết diện A (mm²)", "widget": "number", "default": 100.0, "min": 1.0, "max": 50000.0, "step": 10.0, "format": "%.1f"},
            {"key": "F3", "label": "Lực kéo tại nút 3: F₃ (N)", "widget": "number", "default": 1000.0, "min": -50000.0, "max": 50000.0, "step": 100.0, "format": "%.1f"},
        ],
    },
    24: {
        "id": 24,
        "group": "E",
        "title": "Bài 24 – FEM phi tuyến lò xo cứng (Newton-Raphson)",
        "short_title": "Bài 24: FEM phi tuyến (Newton-Raphson)",
        "topic": "Phương pháp lặp Newton–Raphson cho cân bằng phi tuyến",
        "module": "fem_solvers",
        "solver": "solve_prob_24",
        "statement_md": (
            r"Phần tử lò xo phi tuyến cứng (Duffing tĩnh) có nội lực $F_{\text{int}}(u) = k u + \beta u^3$ chịu ngoại lực tĩnh $P$."
            "\n\n"
            r"Giải phương trình cân bằng phần dư $g(u) = F_{\text{int}}(u) - P = 0$ bằng phương pháp Newton–Raphson xuất phát từ $u_0$ "
            r"với dung sai $\varepsilon$, xuất bảng lặp chi tiết và đối chiếu bằng nghiệm chính xác / `scipy.optimize.brentq`."
        ),
        "reference_summary": (
            "Mặc định (k=1000, β=10⁶, P=100, u₀=0.1): Hội tụ sau 5 bước về u* ≈ 0.039300 m (39.30 mm)."
        ),
        "params": [
            {"key": "k", "label": "Độ cứng tuyến tính k (N/m)", "widget": "number", "default": 1000.0, "min": 1.0, "max": 100000.0, "step": 100.0, "format": "%.1f"},
            {"key": "beta", "label": "Hệ số phi tuyến β (N/m³)", "widget": "number", "default": 1000000.0, "min": 0.0, "max": 50000000.0, "step": 100000.0, "format": "%.1f"},
            {"key": "P", "label": "Ngoại lực tĩnh P (N)", "widget": "number", "default": 100.0, "min": 1.0, "max": 10000.0, "step": 10.0, "format": "%.1f"},
            {"key": "u0", "label": "Giá trị khởi tạo u₀ (m)", "widget": "number", "default": 0.1, "min": -0.5, "max": 1.0, "step": 0.01, "format": "%.4f"},
            {"key": "tol", "label": "Dung sai hội tụ ε", "widget": "number", "default": 1e-6, "min": 1e-12, "max": 1e-2, "step": 1e-6, "format": "%.1e"},
        ],
    },
    25: {
        "id": 25,
        "group": "E",
        "title": "Bài 25 – Đáp ứng động theo thời gian (Newmark-β)",
        "short_title": "Bài 25: Đáp ứng động SDOF (Newmark-β)",
        "topic": "Tích phân trực tiếp phương trình động lực học Newmark-β",
        "module": "fem_solvers",
        "solver": "solve_prob_25",
        "statement_md": (
            r"Hệ dao động 1 bậc tự do (SDOF): $m\ddot{u} + c\dot{u} + k u = F(t)$ chịu tải bậc thang $F(t) = F_0$ ($t > 0$), "
            r"với điều kiện ban đầu $(u_0, v_0, a_0)$ (giữ nguyên giá trị $a_0$ nhập vào để đối chiếu chính xác bước 1 theo đề bài)."
            "\n\n"
            r"Tích phân số theo lược đồ **Newmark-$\beta$** ($\beta = 1/4,\; \gamma = 1/2$ – gia tốc trung bình không đổi) "
            r"và đối chiếu với nghiệm giải tích tổng quát của hệ SDOF (hỗ trợ cả không cản, dưới cản, tới hạn và quá cản)."
        ),
        "reference_summary": (
            "Mặc định bước 1 (t₁=0.1 s, a₀=0): K_eff = 500 N/m | u₁ = 0.020 m | v₁ = 0.40 m/s | a₁ = 8.0 m/s²."
        ),
        "params": [
            {"key": "m", "label": "Khối lượng m (kg)", "widget": "number", "default": 1.0, "min": 0.1, "max": 100.0, "step": 0.5, "format": "%.2f"},
            {"key": "c", "label": "Hệ số cản nhớt c (N·s/m)", "widget": "number", "default": 0.0, "min": 0.0, "max": 100.0, "step": 0.5, "format": "%.2f"},
            {"key": "k", "label": "Độ cứng k (N/m)", "widget": "number", "default": 100.0, "min": 1.0, "max": 10000.0, "step": 10.0, "format": "%.1f"},
            {"key": "F0", "label": "Tải bậc thang F₀ (N)", "widget": "number", "default": 10.0, "min": -1000.0, "max": 1000.0, "step": 2.0, "format": "%.2f"},
            {"key": "dt", "label": "Bước thời gian Δt (s)", "widget": "number", "default": 0.1, "min": 0.005, "max": 0.5, "step": 0.01, "format": "%.3f"},
            {"key": "t_end", "label": "Thời gian mô phỏng t_end (s)", "widget": "number", "default": 2.0, "min": 0.2, "max": 10.0, "step": 0.2, "format": "%.2f"},
            {"key": "beta", "label": "Tham số Newmark β", "widget": "number", "default": 0.25, "min": 0.0, "max": 0.5, "step": 0.05, "format": "%.3f"},
            {"key": "gamma", "label": "Tham số Newmark γ", "widget": "number", "default": 0.5, "min": 0.5, "max": 1.0, "step": 0.05, "format": "%.3f"},
            {"key": "u0", "label": "Chuyển vị đầu u₀ (m)", "widget": "number", "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01, "format": "%.3f"},
            {"key": "v0", "label": "Vận tốc đầu v₀ (m/s)", "widget": "number", "default": 0.0, "min": -10.0, "max": 10.0, "step": 0.1, "format": "%.3f"},
            {"key": "a0", "label": "Gia tốc đầu a₀ (m/s²)", "widget": "number", "default": 0.0, "min": -50.0, "max": 50.0, "step": 0.5, "format": "%.3f", "help": "Giữ mặc định a₀ = 0 để khớp chính xác bước 1 theo đề bài."},
        ],
    },
}


def get_default_params(problem_id: int) -> Dict[str, Any]:
    """Trả về dictionary các giá trị tham số mặc định cho bài toán `problem_id`."""
    return {p["key"]: p["default"] for p in PROBLEMS[problem_id]["params"]}


def get_group_problems(group_key: str) -> List[Dict[str, Any]]:
    """Trả về danh sách cấu hình bài toán thuộc nhóm `group_key` (A–E)."""
    return [PROBLEMS[pid] for pid in GROUPS[group_key]["problems"]]
    # ==============================================================================
# CẬP NHẬT LẠI NHÓM VÀ THỨ TỰ BÀI TOÁN 1-25 THEO MỤC LỤC TIỂU LUẬN
# ==============================================================================
GROUPS = {
    "A": {
        "name": "1. Ứng dụng tiêu biểu",
        "problems": [16, 18, 11, 21],
    },
    "B": {
        "name": "2. Ứng dụng trong thiết kế cơ khí và cơ học kết cấu",
        "problems": [1, 20, 22],
    },
    "C": {
        "name": "3. Ứng dụng trong truyền nhiệt và năng lượng",
        "problems": [12, 5, 15],
    },
    "D": {
        "name": "4. Ứng dụng trong hình học kỹ thuật, cơ học chất lưu và trường vật lý",
        "problems": [2, 13, 14, 17, 19],
    },
    "E": {
        "name": "5. Ứng dụng trong robot, dao động và mô phỏng tính toán",
        "problems": [3, 4, 23, 24, 25, 6, 7, 8, 9, 10],
    },
}

# ==============================================================================
# CẬP NHẬT 6 NHÓM (3.1 - 3.6) VÀ THỨ TỰ 25 BÀI TOÁN THEO MỤC LỤC MỚI
# ==============================================================================
GROUPS = {
    "3.1": {
        "name": "3.1 Các ứng dụng tiêu biểu",
        "problems": [20, 12, 5, 9],
    },
    "3.2": {
        "name": "3.2 Các bài toán thiết kế cơ khí và cơ học kết cấu",
        "problems": [16, 21, 1, 22],
    },
    "3.3": {
        "name": "3.3 Các bài toán truyền nhiệt và năng lượng",
        "problems": [18, 11, 15],
    },
    "3.4": {
        "name": "3.4 Các bài toán hình học kỹ thuật, cơ học chất lưu và trường vật lý",
        "problems": [2, 13, 14, 17, 19],
    },
    "3.5": {
        "name": "3.5 Các bài toán phân tích Robot, dao động và mô phỏng tính toán",
        "problems": [3, 4, 23, 24, 25],
    },
    "3.6": {
        "name": "3.6 Các bài toán tối ưu hóa kết cấu, đặc trưng hình học và công của trường lực",
        "problems": [6, 7, 8, 10],
    },
}

_NEW_TITLES = {
    # 3.1 Các ứng dụng tiêu biểu
    20: ("3.1", "3.1.1 Bài toán 1: Tối ưu hóa lượng thép chế tạo bể chứa thủy lực (Nhân tử Lagrange)"),
    12: ("3.1", "3.1.2 Bài toán 2: Tính tổng công suất nhiệt trên bề mặt tấm pin năng lượng (Tích phân kép)"),
    5:  ("3.1", "3.1.3 Bài toán 3: Phân tích cân bằng thoát nhiệt mô-đun pin xe điện hình hộp chữ nhật (Định lý Gauss-Ostrogradsky)"),
    9:  ("3.1", "3.1.4 Bài toán 4: Xác định trọng tâm khối kết cấu không đồng chất (Tích phân bội ba trong tọa độ trụ)"),

    # 3.2 Các bài toán thiết kế cơ khí và cơ học kết cấu
    16: ("3.2", "3.2.1 Bài toán 1: Xác định trọng tâm bản mã có mật độ vật liệu không đồng đều (Tích phân kép)"),
    21: ("3.2", "3.2.2 Bài toán 2: Thiết lập ma trận độ cứng phần tử thanh (Tích phân xác định trong FEM)"),
    1:  ("3.2", "3.2.3 Bài toán 3: Phân tích tập trung ứng suất quanh lỗ chốt bản mã tay cần máy xúc thủy lực (Gradient và Đạo hàm theo hướng)"),
    22: ("3.2", "3.2.4 Bài toán 4: Quy đổi tải trọng phân bố thành tải nút tương đương (Cầu phương Gauss-Legendre)"),

    # 3.3 Các bài toán truyền nhiệt và năng lượng
    18: ("3.3", "3.3.1 Bài toán 1: Xác định mật độ dòng nhiệt trên tấm kim loại (Gradient và Định luật Fourier)"),
    11: ("3.3", "3.3.2 Bài toán 2: Xác định nhiệt độ cực đại trên bề mặt chip điện tử (Cực trị hàm nhiều biến trên miền đóng)"),
    15: ("3.3", "3.3.3 Bài toán 3: Ước lượng mức tiêu thụ năng lượng (Khai triển Taylor nhiều biến)"),

    # 3.4 Các bài toán hình học kỹ thuật, cơ học chất lưu và trường vật lý
    2:  ("3.4", "3.4.1 Bài toán 1: Tính diện tích tiết diện và lưu tải khí động biên dạng cánh NACA 0012 (Công thức Green)"),
    13: ("3.4", "3.4.2 Bài toán 2: Tính tổng điện tích trong vật thể hình trụ (Tích phân bội ba trong tọa độ trụ)"),
    14: ("3.4", "3.4.3 Bài toán 3: Tính chiều dài dây cáp dạng parabol (Độ dài cung đường cong)"),
    17: ("3.4", "3.4.4 Bài toán 4: Kiểm tra tính nén được của dòng lưu chất (Độ phân kỳ – Divergence)"),
    19: ("3.4", "3.4.5 Bài toán 5: Tính lưu lượng khối lượng qua buồng phân phối khí (Định lý Gauss-Ostrogradsky)"),

    # 3.5 Các bài toán phân tích Robot, dao động và mô phỏng tính toán
    3:  ("3.5", "3.5.1 Bài toán 1: Kiểm soát vận tốc 3D và điểm kỳ dị của tay máy Robot hàn 3-DOF (Ma trận Jacobian)"),
    4:  ("3.5", "3.5.2 Bài toán 2: Phân tích dao động và cộng hưởng khung nhà 3 tầng chịu sóng địa chấn (Chuỗi Fourier)"),
    23: ("3.5", "3.5.3 Bài toán 3: Xác định chuyển vị từ hệ phương trình FEM tuyến tính (Phương pháp khử Gauss)"),
    24: ("3.5", "3.5.4 Bài toán 4: Xác định chuyển vị cân bằng trong bài toán FEM phi tuyến (Phương pháp Newton-Raphson)"),
    25: ("3.5", "3.5.5 Bài toán 5: Mô phỏng đáp ứng động của hệ kết cấu theo thời gian (Phương pháp Newmark-beta)"),

    # 3.6 Các bài toán tối ưu hóa kết cấu, đặc trưng hình học và công của trường lực
    6:  ("3.6", "3.6.1 Bài toán 1: Thiết kế tiết diện dầm chữ nhật chịu uốn tối ưu (Nhân tử Lagrange)"),
    7:  ("3.6", "3.6.2 Bài toán 2: Tính hợp lực và tâm áp lực nền dưới bản móng (Tích phân kép)"),
    8:  ("3.6", "3.6.3 Bài toán 3: Xác định mô-men quán tính tiết diện mặt cắt ngang khoét rỗng (Tích phân kép trong tọa độ cực)"),
    10: ("3.6", "3.6.4 Bài toán 4: Tính công của trường lực tác dụng lên cơ cấu nâng chuyển (Tích phân đường loại 2)"),
}

for _pid, (_grp, _new_title) in _NEW_TITLES.items():
    if _pid in PROBLEMS:
        PROBLEMS[_pid]["group"] = _grp
        PROBLEMS[_pid]["title"] = _new_title
        PROBLEMS[_pid]["short_title"] = _new_title

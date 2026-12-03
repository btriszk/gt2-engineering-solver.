"""
app.py
Giao diện web local chạy bằng Streamlit gồm 2 chế độ song song:
1. Tự nhập đề & Giải tự do (9 công cụ Giải tích 2 & FEM tổng quát).
2. Thư viện 25 bài toán ứng dụng Cơ Kỹ thuật & Mô phỏng FEM (3.1–3.6).
"""

from typing import Dict, Any
import streamlit as st

from presets import GROUPS, PROBLEMS, get_default_params
from core import SOLVER_REGISTRY
from core.free_solver import (
    solve_free_gradient,
    solve_free_div_curl,
    solve_free_taylor2,
    solve_free_extrema,
    solve_free_lagrange,
    solve_free_double_integral,
    solve_free_triple_integral,
    solve_free_line_integral,
    solve_free_newton,
)
from utils.plotter import fig_to_png_bytes, safe_close


st.set_page_config(
    page_title="Giải tích 2 & FEM Solver",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)


FREE_TOOLS = {
    "grad": "1. Gradient, Đạo hàm hướng & Laplace 2D",
    "div_curl": "2. Divergence (Độ phân kỳ) & Curl (Xoáy) 3D",
    "taylor2": "3. Khai triển Taylor bậc 2 hàm 2 biến",
    "extrema": "4. Cực trị trên miền đóng chữ nhật (Hessian)",
    "lagrange": "5. Cực trị có điều kiện (Nhân tử Lagrange 2 biến)",
    "double_int": "6. Tích phân kép tổng quát ∬ f(x, y) dy dx",
    "triple_int": "7. Tích phân bội ba (Descartes / Tọa độ trụ)",
    "line_arc": "8. Tích phân đường loại 2 & Độ dài cung",
    "newton": "9. Giải phương trình phi tuyến (Newton–Raphson)",
}


def _state_key(problem_id: int, param_key: str) -> str:
    return f"prob_{problem_id}_{param_key}"


def _reset_problem_params(problem_id: int) -> None:
    defaults = get_default_params(problem_id)
    for k, val in defaults.items():
        st.session_state[_state_key(problem_id, k)] = val


def _render_result_tabs(
    result: Dict[str, Any],
    statement_md: str = "",
    reference_summary: str = "",
    default_filename: str = "do_thi_gt2.png",
) -> None:
    """Hiển thị đồng nhất 2 Tab kết quả cho cả chế độ Tự nhập và Thư viện 25 bài."""
    if not result.get("ok", False):
        st.error(result.get("error_msg", "Đã xảy ra lỗi khi giải bài toán."))
        return

    fig = result.get("fig")
    tab1, tab2 = st.tabs(["📘 Tab 1 – Lời giải & Kiểm chứng", "📊 Tab 2 – Đồ thị 2D/3D"])

    with tab1:
        if statement_md:
            with st.container(border=True):
                st.markdown("#### Đề bài")
                st.markdown(statement_md)

        metrics = result.get("metrics", [])
        if metrics:
            cols = st.columns(len(metrics))
            for col, m_item in zip(cols, metrics):
                col.metric(label=m_item["label"], value=m_item["value"])

        st.markdown("#### Các bước giải giải tích")
        for step in result.get("steps", []):
            st.markdown(f"**{step['title']}**")
            if step.get("text"):
                st.write(step["text"])
            if step.get("latex"):
                st.latex(step["latex"])

        comp_df = result.get("comparison_df")
        if comp_df is not None and not comp_df.empty:
            st.markdown("#### Bảng đối chiếu Giải tích vs Kiểm chứng số")
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

        for tbl in result.get("extra_tables", []):
            st.markdown(f"#### {tbl['title']}")
            st.dataframe(tbl["df"], use_container_width=True, hide_index=True)

        if result.get("conclusion"):
            st.markdown("#### Kết luận kỹ thuật")
            st.success(result["conclusion"])

        if reference_summary:
            st.info(f"**Đáp án chuẩn kiểm chứng (tham số mặc định):** {reference_summary}")

    with tab2:
        if fig is not None:
            png_bytes = fig_to_png_bytes(fig, dpi=300)
            st.pyplot(fig, use_container_width=True)
            col_dl, col_note = st.columns([1, 2])
            with col_dl:
                st.download_button(
                    label="⬇️ Tải ảnh đồ thị PNG (300 dpi)",
                    data=png_bytes,
                    file_name=result.get("fig_filename", default_filename),
                    mime="image/png",
                    use_container_width=True,
                )
            with col_note:
                st.caption("Ảnh xuất trực tiếp từ bộ nhớ đệm (`io.BytesIO`) ở độ phân giải 300 dpi.")
            safe_close(fig)
        else:
            st.warning("Bài toán này chưa có đồ thị để hiển thị.")


def _run_free_mode() -> None:
    """Chế độ Tự nhập công thức bất kỳ & Giải ngay."""
    with st.sidebar:
        st.divider()
        tool_key = st.selectbox(
            "Chọn dạng toán muốn nhập đề",
            options=list(FREE_TOOLS.keys()),
            format_func=lambda k: FREE_TOOLS[k],
        )
        st.divider()
        st.markdown("**Mẹo nhập công thức nhanh:**")
        st.caption(
            "- Lũy thừa: `x^2` hoặc `x**2`\n"
            "- Nhân: `2*x*y` (hoặc `2x`)\n"
            "- Hàm: `exp(x)`, `sin(x)`, `cos(x)`, `sqrt(x)`, `ln(x)`\n"
            "- Hằng số: `pi`, `e`"
        )

    st.header(f"✍️ Tự nhập đề: {FREE_TOOLS[tool_key]}")
    st.caption("Gõ thẳng công thức đề bài bất kỳ (kể cả đề mới hoặc đề trong bộ 25 bài) rồi bấm nút Giải & Vẽ.")

    result = None

    with st.form(key=f"free_form_{tool_key}"):
        if tool_key == "grad":
            expr = st.text_input("Hàm hai biến f(x, y)", value="120*(1 + 0.03^2/(x^2 + y^2))")
            c1, c2, c3, c4, c5 = st.columns(5)
            x0 = c1.number_input("x₀", value=0.04, format="%.4f")
            y0 = c2.number_input("y₀", value=0.04, format="%.4f")
            ux = c3.number_input("Hướng u_x", value=1.0, format="%.2f")
            uy = c4.number_input("Hướng u_y", value=1.0, format="%.2f")
            span = c5.number_input("Phạm vi vẽ (±)", value=0.08, min_value=0.01, format="%.3f")
            submitted = st.form_submit_button("🚀 Giải & Vẽ đồ thị 2D/3D", use_container_width=True, type="primary")
            inputs = {"expr": expr, "x0": x0, "y0": y0, "ux": ux, "uy": uy, "span": span}
            solver_fn = solve_free_gradient

        elif tool_key == "div_curl":
            c1, c2, c3 = st.columns(3)
            P = c1.text_input("Thành phần P(x, y, z)", value="exp(x)")
            Q = c2.text_input("Thành phần Q(x, y, z)", value="y*z")
            R = c3.text_input("Thành phần R(x, y, z)", value="-y*z^2")
            d1, d2, d3, d4 = st.columns(4)
            x0 = d1.number_input("x₀", value=0.0, format="%.3f")
            y0 = d2.number_input("y₀", value=2.0, format="%.3f")
            z0 = d3.number_input("z₀", value=-1.0, format="%.3f")
            span = d4.number_input("Phạm vi vẽ (±)", value=1.5, min_value=0.2, format="%.2f")
            submitted = st.form_submit_button("🚀 Giải & Vẽ đồ thị 3D/2D", use_container_width=True, type="primary")
            inputs = {"P": P, "Q": Q, "R": R, "x0": x0, "y0": y0, "z0": z0, "span": span}
            solver_fn = solve_free_div_curl

        elif tool_key == "taylor2":
            expr = st.text_input("Hàm hai biến f(x, y)", value="exp(x + 2*y)")
            c1, c2, c3, c4 = st.columns(4)
            a = c1.number_input("Tâm khai triển a", value=0.0, format="%.3f")
            b = c2.number_input("Tâm khai triển b", value=0.0, format="%.3f")
            x0 = c3.number_input("Điểm ước lượng x₀", value=0.1, format="%.3f")
            y0 = c4.number_input("Điểm ước lượng y₀", value=0.2, format="%.3f")
            submitted = st.form_submit_button("🚀 Khai triển & Vẽ đồ thị", use_container_width=True, type="primary")
            inputs = {"expr": expr, "a": a, "b": b, "x0": x0, "y0": y0}
            solver_fn = solve_free_taylor2

        elif tool_key == "extrema":
            expr = st.text_input("Hàm hai biến f(x, y)", value="40 + 2*x + 3*y^2 - 4*x*y")
            c1, c2, c3, c4 = st.columns(4)
            x1 = c1.number_input("x_min", value=0.0, format="%.3f")
            x2 = c2.number_input("x_max", value=2.0, format="%.3f")
            y1 = c3.number_input("y_min", value=0.0, format="%.3f")
            y2 = c4.number_input("y_max", value=1.0, format="%.3f")
            submitted = st.form_submit_button("🚀 Tìm cực trị & Vẽ đồ thị", use_container_width=True, type="primary")
            inputs = {"expr": expr, "x1": x1, "x2": x2, "y1": y1, "y2": y2}
            solver_fn = solve_free_extrema

        elif tool_key == "lagrange":
            c1, c2 = st.columns(2)
            f_expr = c1.text_input("Hàm mục tiêu f(x, y)", value="x*y^2")
            g_expr = c2.text_input("Phương trình ràng buộc g(x, y) = 0 (chỉ nhập vế trái)", value="x^2 + y^2 - 40^2")
            only_pos = st.checkbox("Chỉ xét nghiệm dương (x > 0, y > 0)", value=True)
            submitted = st.form_submit_button("🚀 Giải Lagrange & Vẽ đường mức", use_container_width=True, type="primary")
            inputs = {"f_expr": f_expr, "g_expr": g_expr, "only_pos": only_pos}
            solver_fn = solve_free_lagrange

        elif tool_key == "double_int":
            expr = st.text_input("Hàm dưới dấu tích phân f(x, y)", value="12 + 3*x + 2*y")
            c1, c2, c3, c4 = st.columns(4)
            x_min = c1.number_input("Cận dưới x_min", value=0.0, format="%.3f")
            x_max = c2.number_input("Cận trên x_max", value=4.0, format="%.3f")
            y_min = c3.text_input("Cận dưới y_min(x)", value="0")
            y_max = c4.text_input("Cận trên y_max(x)", value="6*(1 - x/4)")
            submitted = st.form_submit_button("🚀 Tính tích phân kép & Vẽ 2D/3D", use_container_width=True, type="primary")
            inputs = {"expr": expr, "x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max}
            solver_fn = solve_free_double_integral

        elif tool_key == "triple_int":
            coord_label = st.radio(
                "Chọn hệ tọa độ",
                options=["cylindrical", "cartesian"],
                format_func=lambda c: "Tọa độ trụ (r, theta, z) — tự nhân Jacobian r" if c == "cylindrical" else "Tọa độ Descartes (x, y, z)",
                horizontal=True,
            )
            if coord_label == "cylindrical":
                expr = st.text_input("Hàm f(r, theta, z) (KHÔNG cần tự nhân thêm r)", value="2400 + 50*z")
                c1, c2 = st.columns(2)
                out_min = c1.text_input("Cận dưới theta", value="0")
                out_max = c2.text_input("Cận trên theta", value="2*pi")
                d1, d2 = st.columns(2)
                mid_min = d1.text_input("Cận dưới r(theta)", value="0")
                mid_max = d2.text_input("Cận trên r(theta)", value="3")
                e1, e2 = st.columns(2)
                in_min = e1.text_input("Cận dưới z(r, theta)", value="0")
                in_max = e2.text_input("Cận trên z(r, theta)", value="4 - r*cos(theta)")
            else:
                expr = st.text_input("Hàm f(x, y, z)", value="5 + 2*z")
                c1, c2 = st.columns(2)
                out_min = c1.text_input("Cận dưới x", value="0")
                out_max = c2.text_input("Cận trên x", value="2")
                d1, d2 = st.columns(2)
                mid_min = d1.text_input("Cận dưới y(x)", value="0")
                mid_max = d2.text_input("Cận trên y(x)", value="2")
                e1, e2 = st.columns(2)
                in_min = e1.text_input("Cận dưới z(x, y)", value="0")
                in_max = e2.text_input("Cận trên z(x, y)", value="2")
            submitted = st.form_submit_button("🚀 Tính tích phân bội ba & Vẽ khối 3D", use_container_width=True, type="primary")
            inputs = {
                "coord_sys": coord_label,
                "expr": expr,
                "out_min": out_min,
                "out_max": out_max,
                "mid_min": mid_min,
                "mid_max": mid_max,
                "in_min": in_min,
                "in_max": in_max,
            }
            solver_fn = solve_free_triple_integral

        elif tool_key == "line_arc":
            sub_mode = st.radio(
                "Chọn dạng bài",
                options=["line2", "arc"],
                format_func=lambda m: "Tích phân đường loại 2: ∫ P dx + Q dy" if m == "line2" else "Độ dài cung phẳng y = f(x)",
                horizontal=True,
            )
            if sub_mode == "line2":
                c1, c2 = st.columns(2)
                P = c1.text_input("Thành phần P(x, y)", value="2*x*y + y^2")
                Q = c2.text_input("Thành phần Q(x, y)", value="x^2 + 2*x*y + 3*y^2")
                d1, d2, d3, d4 = st.columns(4)
                xt = d1.text_input("Tham số x(t)", value="t")
                yt = d2.text_input("Tham số y(t)", value="t^2")
                t1 = d3.text_input("t_đầu", value="0")
                t2 = d4.text_input("t_cuối", value="2")
                inputs = {"sub_mode": "line2", "P": P, "Q": Q, "xt": xt, "yt": yt, "t1": t1, "t2": t2}
            else:
                arc_expr = st.text_input("Đường cong y = f(x)", value="x^2")
                c1, c2 = st.columns(2)
                arc_a = c1.number_input("Cận dưới a", value=0.0, format="%.3f")
                arc_b = c2.number_input("Cận trên b", value=2.0, format="%.3f")
                inputs = {"sub_mode": "arc", "arc_expr": arc_expr, "arc_a": arc_a, "arc_b": arc_b}
            submitted = st.form_submit_button("🚀 Tính toán & Vẽ đồ thị", use_container_width=True, type="primary")
            solver_fn = solve_free_line_integral

        else:  # newton
            expr = st.text_input("Phương trình f(u) = 0 (nhập vế trái theo biến u)", value="1000*u + 1000000*u^3 - 100")
            c1, c2, c3 = st.columns(3)
            u0 = c1.number_input("Điểm khởi tạo u₀", value=0.1, format="%.4f")
            tol = c2.number_input("Dung sai ε", value=1e-6, min_value=1e-12, max_value=1e-1, format="%.1e")
            max_iter = c3.number_input("Số bước lặp tối đa", value=30, min_value=5, max_value=100, step=5)
            submitted = st.form_submit_button("🚀 Chạy Newton–Raphson & Vẽ hội tụ", use_container_width=True, type="primary")
            inputs = {"expr": expr, "u0": u0, "tol": tol, "max_iter": int(max_iter)}
            solver_fn = solve_free_newton

    # Tự động chạy ngay lần đầu mở hoặc mỗi khi người dùng bấm nút Giải
    if submitted or True:
        result = solver_fn(inputs)
        _render_result_tabs(result)


def _run_preset_25_mode() -> None:
    """Chế độ Thư viện 25 bài toán ứng dụng Cơ Kỹ thuật & FEM."""
    with st.sidebar:
        st.divider()
        group_keys = list(GROUPS.keys())
        selected_group = st.selectbox(
            "1. Chọn thành viên phụ trách",
            options=group_keys,
            format_func=lambda g: GROUPS[g]["name"],
        )

        prob_ids = GROUPS[selected_group]["problems"]
        selected_pid = st.selectbox(
            "2. Chọn bài toán (1–25)",
            options=prob_ids,
            format_func=lambda pid: PROBLEMS[pid]["short_title"],
        )

        prob_cfg = PROBLEMS[selected_pid]
        st.divider()
        st.subheader("3. Tham số đầu vào")

        for p in prob_cfg["params"]:
            sk = _state_key(selected_pid, p["key"])
            if sk not in st.session_state:
                st.session_state[sk] = p["default"]

        current_params: Dict[str, Any] = {}
        for p in prob_cfg["params"]:
            sk = _state_key(selected_pid, p["key"])
            help_txt = p.get("help", None)
            is_int = isinstance(p["default"], int)

            if p["widget"] == "slider":
                if is_int:
                    val = st.slider(p["label"], min_value=int(p["min"]), max_value=int(p["max"]), step=int(p["step"]), key=sk, help=help_txt)
                else:
                    val = st.slider(p["label"], min_value=float(p["min"]), max_value=float(p["max"]), step=float(p["step"]), format=p.get("format", "%.2f"), key=sk, help=help_txt)
            else:
                if is_int:
                    val = st.number_input(p["label"], min_value=int(p["min"]), max_value=int(p["max"]), step=int(p["step"]), key=sk, help=help_txt)
                else:
                    val = st.number_input(p["label"], min_value=float(p["min"]), max_value=float(p["max"]), step=float(p["step"]), format=p.get("format", "%.4f"), key=sk, help=help_txt)
            current_params[p["key"]] = val

        st.button("↺ Khôi phục mặc định", on_click=_reset_problem_params, args=(selected_pid,), use_container_width=True)
        st.divider()
        st.caption(f"**Chủ đề:** {prob_cfg['topic']}")

    st.header(prob_cfg["title"])
    st.caption(f"{GROUPS[prob_cfg['group']]['name']}  •  {prob_cfg['topic']}")

    result = SOLVER_REGISTRY[selected_pid](current_params)
    _render_result_tabs(
        result,
        statement_md=prob_cfg["statement_md"],
        reference_summary=prob_cfg["reference_summary"],
        default_filename=f"bai_{selected_pid:02d}.png",
    )


def main() -> None:
    with st.sidebar:
        st.title("📐 Giải tích 2 & FEM")
        mode = st.radio(
            "Chế độ làm việc",
            options=["free", "preset25"],
            format_func=lambda m: "✍️ Tự nhập đề & Giải tự do" if m == "free" else "📚 Thư viện 25 bài mẫu (3.1–3.6)",
        )

    if mode == "free":
        _run_free_mode()
    else:
        _run_preset_25_mode()


if __name__ == "__main__":
    main()

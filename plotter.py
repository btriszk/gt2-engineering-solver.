"""
utils/plotter.py
Chuẩn hóa giao diện Matplotlib hỗ trợ đầy đủ tiếng Việt có dấu (DejaVu Sans)
và xuất ảnh PNG độ phân giải 300 dpi trực tiếp qua bộ nhớ đệm io.BytesIO.
"""

import io
from typing import List, Tuple, Optional, Dict, Any

import matplotlib
matplotlib.use("Agg")  # Đảm bảo hoạt động ổn định trong môi trường Streamlit headless

import matplotlib.pyplot as plt
from matplotlib.figure import Figure


# Bảng màu kỹ thuật hài hòa, tương phản tốt trên nền trắng
PALETTE: Dict[str, str] = {
    "primary": "#1D4ED8",      # Xanh dương đậm kỹ thuật
    "secondary": "#0F766E",    # Xanh lục lam
    "accent": "#DC2626",       # Đỏ nổi bật (điểm cực trị, kỳ dị, cảnh báo)
    "warning": "#D97706",      # Cam hổ phách
    "purple": "#7C3AED",       # Tím
    "dark": "#1E293B",         # Xám than
    "muted": "#64748B",        # Xám trung tính
    "light_bg": "#F8FAFC",     # Nền phụ dịu mắt
    "grid": "#CBD5E1",         # Lưới mảnh
}


def setup_matplotlib_style() -> None:
    """Thiết lập cấu hình đồ thị thống nhất và font Unicode hỗ trợ tiếng Việt."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.8,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.92,
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.75,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
    })


def create_figure(
    nrows: int = 1,
    ncols: int = 1,
    figsize: Tuple[float, float] = (12.0, 5.2),
    subplot_kw: Optional[Dict[str, Any]] = None,
):
    """Tạo Figure và Axes với style chuẩn hóa."""
    setup_matplotlib_style()
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=figsize,
        subplot_kw=subplot_kw or {},
    )
    return fig, axes


def create_mixed_figure(
    projections: List[Optional[str]],
    nrows: int = 1,
    ncols: int = 2,
    figsize: Tuple[float, float] = (13.2, 5.4),
) -> Tuple[Figure, List[Any]]:
    """
    Tạo Figure chứa hỗn hợp các subplot 2D (None) và 3D ('3d').
    Ví dụ: projections=[None, '3d'] tạo subplot trái 2D, subplot phải 3D.
    """
    setup_matplotlib_style()
    fig = plt.figure(figsize=figsize)
    axes = []
    for idx, proj in enumerate(projections, start=1):
        if proj == "3d":
            ax = fig.add_subplot(nrows, ncols, idx, projection="3d")
        else:
            ax = fig.add_subplot(nrows, ncols, idx)
        axes.append(ax)
    return fig, axes


def style_2d_axes(
    ax: Any,
    xlabel: str,
    ylabel: str,
    title: str,
    equal: bool = False,
    grid: bool = True,
) -> None:
    """Định dạng chuẩn cho trục tọa độ 2D."""
    ax.set_xlabel(xlabel, labelpad=5)
    ax.set_ylabel(ylabel, labelpad=5)
    ax.set_title(title, pad=10, color=PALETTE["dark"])
    if grid:
        ax.grid(True, linestyle="--", alpha=0.65)
    if equal:
        ax.set_aspect("equal", adjustable="box")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def style_3d_axes(
    ax: Any,
    xlabel: str,
    ylabel: str,
    zlabel: str,
    title: str,
    elev: float = 26.0,
    azim: float = -55.0,
) -> None:
    """Định dạng chuẩn cho trục tọa độ 3D."""
    ax.set_xlabel(xlabel, labelpad=6)
    ax.set_ylabel(ylabel, labelpad=6)
    ax.set_zlabel(zlabel, labelpad=6)
    ax.set_title(title, pad=12, color=PALETTE["dark"])
    ax.view_init(elev=elev, azim=azim)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#E2E8F0")
    ax.yaxis.pane.set_edgecolor("#E2E8F0")
    ax.zaxis.pane.set_edgecolor("#E2E8F0")


def fig_to_png_bytes(fig: Figure, dpi: int = 300) -> bytes:
    """
    Xuất Figure sang luồng byte PNG độ phân giải cao (mặc định 300 dpi)
    dùng io.BytesIO, không tạo tệp tạm trên đĩa.
    """
    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.18,
        facecolor="white",
    )
    buf.seek(0)
    return buf.getvalue()


def safe_close(fig: Optional[Figure]) -> None:
    """Đóng Figure để tránh rò rỉ bộ nhớ khi người dùng đổi tham số nhiều lần."""
    if fig is not None:
        plt.close(fig)
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
本文件属于 Alpamayo 项目。
主要功能：实现结果的 BEV (鸟瞰图) 轨迹可视化工具 (`viz_utils.py`)，绘制包含多路摄像机输入与最终预测分布的效果图。
数据流与模块关系说明：
1. 【输入来源】：接受由 `inference.py` 输出的模型预测 3D/2D 坐标（预测的自车历史或未来推断轨迹点）和原始的多视角图片阵列。
2. 【核心处理】：利用 `matplotlib` 和 `seaborn` 将环境视觉场景张量渲染为图像格子（Camera Grid），同时将实数格式的轨迹位姿点云用颜色和线条覆写到俯视图板上。
3. 【输出去向】：最终绘制并保存出结果图像（Image/Figure 对象）于执行环境中供保存或者直接进行结果 Review 等目的，本模块不输出数据返回给任何核心模型网络。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch


def get_trajectories_xy(pred_xyz: torch.Tensor) -> np.ndarray:
    """Extract XY trajectories from prediction tensor.

    Args:
        pred_xyz: Shape ``[B, n_traj_group, K, T, 3]`` or ``[1, 1, K, T, 3]``.

    Returns:
        Array of shape ``[K, T, 2]``.
    """
    return pred_xyz[0, 0, :, :, :2].detach().float().cpu().numpy()


MIN_AXIS_RANGE_M = 2.0
MIN_Y_RANGE_RATIO = 0.3


def _truncate(text: str, maxlen: int = 40) -> str:
    return text if len(text) <= maxlen else text[: maxlen - 1] + "\u2026"


def _enforce_readable_axes(ax: plt.Axes) -> None:
    """Ensure both axes have a minimum range and the plot isn't too flat."""
    for getter, setter in [(ax.get_xlim, ax.set_xlim), (ax.get_ylim, ax.set_ylim)]:
        lo, hi = getter()
        if hi - lo < MIN_AXIS_RANGE_M:
            mid = (lo + hi) / 2
            setter(mid - MIN_AXIS_RANGE_M / 2, mid + MIN_AXIS_RANGE_M / 2)

    xlo, xhi = ax.get_xlim()
    ylo, yhi = ax.get_ylim()
    x_range = xhi - xlo
    y_range = yhi - ylo
    if y_range < MIN_Y_RANGE_RATIO * x_range:
        ymid = (ylo + yhi) / 2
        half = MIN_Y_RANGE_RATIO * x_range / 2
        ax.set_ylim(ymid - half, ymid + half)


def plot_condition(ax: plt.Axes, trajs: np.ndarray, color: str, label: str) -> None:
    """Draw faint samples, bold median, and 2D KDE on trajectory endpoints.

    Args:
        ax: Matplotlib axes.
        trajs: Trajectories, shape ``[K, T, 2]``.
        color: Color for this condition.
        label: Legend label.
    """
    for k in range(trajs.shape[0]):
        ax.plot(trajs[k, :, 0], trajs[k, :, 1], color=color, alpha=0.15, linewidth=0.7)

    median = np.median(trajs, axis=0)
    ax.plot(median[:, 0], median[:, 1], color=color, linewidth=2.5, label=label)

    endpoints = trajs[:, -1, :]
    if np.std(endpoints[:, 0]) > 1e-4 and np.std(endpoints[:, 1]) > 1e-4:
        sns.kdeplot(
            x=endpoints[:, 0],
            y=endpoints[:, 1],
            fill=True,
            levels=3,
            alpha=0.2,
            color=color,
            ax=ax,
            warn_singular=False,
        )


def plot_bev_comparison(
    pred_with_nav: torch.Tensor | None,
    pred_no_nav: torch.Tensor,
    pred_counterfactual: torch.Tensor | None,
    nav_text: str | None,
    nav_text_swapped: str | None,
    gt_future_xyz: torch.Tensor | None = None,
    camera_images: np.ndarray | None = None,
    title: str = "",
    figsize: tuple = (12, 10),
) -> plt.Figure:
    """Two-panel figure: camera grid (top) + BEV trajectory comparison (bottom).

    Args:
        pred_with_nav: Predictions conditioned on nav, ``[1, 1, K, T, 3]``.
        pred_no_nav: Predictions without nav, ``[1, 1, K, T, 3]``.
        pred_counterfactual: Predictions with swapped nav, ``[1, 1, K, T, 3]``.
        nav_text: Original navigation instruction.
        nav_text_swapped: Direction-swapped navigation instruction.
        gt_future_xyz: Ground-truth trajectory, ``[1, 1, T, 3]`` or ``[1, T, 3]``.
        camera_images: Optional camera image grid as numpy array for the top panel.
        title: Plot title for the BEV panel.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.
    """
    has_cam = camera_images is not None
    nrows = 2 if has_cam else 1
    height_ratios = [1, 1.3] if has_cam else [1]
    fig, axes = plt.subplots(
        nrows,
        1,
        figsize=figsize,
        gridspec_kw={"height_ratios": height_ratios},
    )
    if nrows == 1:
        axes = [axes]

    if has_cam:
        ax_cam = axes[0]
        ax_cam.imshow(np.clip(camera_images / 255.0, 0, 1))
        ax_cam.set_title("Camera view at t0", fontsize=9)
        ax_cam.axis("off")

    ax = axes[-1]

    conditions = [
        (pred_with_nav, "tab:blue", f'p(traj|nav="{_truncate(nav_text or "")}")'),
        (pred_no_nav, "tab:red", "p(traj)"),
        (pred_counterfactual, "tab:green", f'p(traj|opposite nav="{_truncate(nav_text_swapped or "")}")'),
    ]
    for prediction, color, label in conditions:
        if prediction is not None:
            plot_condition(ax, get_trajectories_xy(prediction), color, label)

    if gt_future_xyz is not None:
        gt = gt_future_xyz.detach().float().cpu()
        if gt.dim() == 4:
            g = gt[0, 0, :, :2].numpy()
        else:
            g = gt[0, :, :2].numpy()
        ax.plot(g[:, 0], g[:, 1], color="black", linewidth=2.5, label="GT")

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    _enforce_readable_axes(ax)
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(True, alpha=0.3)

    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


CAMERA_GRID_LAYOUT = {
    # Row 0: [pad, front_tele, pad]
    # Row 1: [cross_left, front_wide, cross_right]
    0: (1, 0),  # cross_left -> row 1, col 0
    1: (1, 1),  # front_wide -> row 1, col 1
    2: (1, 2),  # cross_right -> row 1, col 2
    3: (2, 0),  # rear_left
    4: (2, 1),  # rear_tele
    5: (2, 2),  # rear_right
    6: (0, 1),  # front_tele -> row 0, col 1
}


def make_camera_grid(
    image_frames: torch.Tensor,
    camera_indices: torch.Tensor | None = None,
    ncols: int = 3,
) -> np.ndarray:
    """Arrange the last observed frame from each camera into a grid.

    When ``camera_indices`` is provided, cameras are placed in a
    semantically meaningful layout::

        Row 0: [      pad       ] [  front_tele  ] [      pad       ]
        Row 1: [  cross_left    ] [  front_wide  ] [  cross_right   ]
        Row 2: [  rear_left     ] [  rear_tele   ] [  rear_right    ] (when present)

    Other column counts and unrecognized sensor sets use a row-major layout.

    Args:
        image_frames: Shape ``[N_cameras, num_frames, C, H, W]`` uint8 tensors.
        camera_indices: Optional camera index tensor from ``data["camera_indices"]``.
        ncols: Number of columns in the grid.

    Returns:
        Numpy array of the grid image, shape ``[grid_H, grid_W, 3]``, uint8.
    """
    last_frames = image_frames[:, -1]  # [N_cameras, C, H, W]
    frames = last_frames.permute(0, 2, 3, 1).numpy()  # [N, H, W, C]
    h, w = frames.shape[1], frames.shape[2]

    cam_ids = camera_indices.tolist() if camera_indices is not None else []
    if ncols == 3 and cam_ids and all(cam_id in CAMERA_GRID_LAYOUT for cam_id in cam_ids):
        nrows = max(2, 1 + max(CAMERA_GRID_LAYOUT[cam_id][0] for cam_id in cam_ids))
        grid = np.zeros((nrows, ncols, h, w, 3), dtype=frames.dtype)
        for i, cam_id in enumerate(cam_ids):
            r, c = CAMERA_GRID_LAYOUT[cam_id]
            grid[r, c] = frames[i]
        rows = [np.concatenate(grid[r], axis=1) for r in range(nrows)]
        return np.concatenate(rows, axis=0)

    n = frames.shape[0]
    nrows = (n + ncols - 1) // ncols
    while len(frames) < nrows * ncols:
        frames = np.concatenate([frames, np.zeros_like(frames[:1])], axis=0)
    rows = []
    for r in range(nrows):
        row = np.concatenate(frames[r * ncols : (r + 1) * ncols], axis=1)
        rows.append(row)
    return np.concatenate(rows, axis=0)

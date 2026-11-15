"""Тестовый сценарий: релятивистские световые петли и гравитационное зеркало."""

from pathlib import Path
import time
import os
import sys
from typing import List, Tuple
import matplotlib.patches as patches
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
for rel_path in ("../..", "../../src", "../src", "..", "."):
    candidate = os.path.abspath(os.path.join(current_dir, rel_path))
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from config import (
    STYLE_CONFIG,
    VISUALIZER_CONFIG,
    TEXT_CONFIG,
    MSG_CONFIG,
    BlackHoleSimError,
)
from simulation import PhotonSimulation
from visualizer import Visualizer
from utils import save_input_to_json, load_input_from_json, save_output_to_json


def find_b_for_exit_angle(
    rs: float,
    target_phi: float,
    iterations: int = 24
) -> float:
    """Находит прицельный параметр b для заданного конечного угла вылета методом бисекции.

    Args:
        rs (float): Радиус Шварцшильда черной дыры.
        target_phi (float): Целевой угол вылета фотона (рад).
        iterations (int, optional): Число итераций бисекции. По умолчанию 24.

    Returns:
        float: Найденное значение прицельного параметра b.
    """
    b_crit = np.sqrt(27.0) / 2.0 * rs
    low = b_crit + 1e-7
    high = 4.5

    for _ in range(iterations):
        mid = (low + high) / 2.0
        sim = PhotonSimulation(r_s=rs, b=mid, phi_0=1e-3, phi_max=8.0 * np.pi)
        try:
            sim.run(rtol=1e-8, atol=1e-10, max_step=0.03)
            if sim.status == TEXT_CONFIG["stat_capture"]:
                low = mid
            else:
                phi_exit = float(sim.phi[-1])
                if phi_exit > target_phi:
                    low = mid
                else:
                    high = mid
        except (BlackHoleSimError, AssertionError, ValueError):
            low = mid

    return (low + high) / 2.0


def calculate_loop_targets(rs: float, b_list: List[float]) -> List[Tuple[PhotonSimulation, str]]:
    """Вычисляет серию характерных траекторий для списка откалиброванных параметров b.

    Args:
        rs (float): Радиус Шварцшильда черной дыры.
        b_list (List[float]): Список прицельных параметров b.

    Returns:
        List[Tuple[PhotonSimulation, str]]: Список кортежей (симуляция, подпись для легенды).
    """
    base_labels = [
        TEXT_CONFIG["loop_90"],
        TEXT_CONFIG["loop_180"],
        TEXT_CONFIG["loop_360"],
        TEXT_CONFIG["loop_540"],
    ]

    results: List[Tuple[PhotonSimulation, str]] = []
    for idx, b_val in enumerate(b_list):
        label = base_labels[idx] if idx < len(base_labels) else TEXT_CONFIG["loop_default"]
        sim = PhotonSimulation(r_s=rs, b=b_val, phi_0=1e-3, phi_max=8.0 * np.pi)
        sim.run(rtol=1e-9, atol=1e-11, max_step=0.02)
        print(MSG_CONFIG["loop_result"].format(label=label, b=b_val, phi_exit=sim.phi[-1] / np.pi))
        results.append((sim, f"{label} (b={b_val:.4f})"))

    return results


def main() -> None:
    """Визуализация дискретных порядков намотки траекторий вокруг фотонной сферы через JSON."""
    output_dir = Path(current_dir)
    input_json = output_dir / "relativistic_loops_input.json"
    output_json = output_dir / "relativistic_loops_output.json"

    if not input_json.exists():
        print(MSG_CONFIG["calc_loop_calib"])
        rs_default = 1.0
        targets = [np.pi * 1.5, np.pi * 2.0, np.pi * 3.0, np.pi * 4.0]
        calibrated_b = [find_b_for_exit_angle(rs_default, t_phi) for t_phi in targets]
        save_input_to_json(
            filepath=input_json,
            r_s=rs_default,
            b_list=calibrated_b,
            phi_0=1e-3,
            phi_max=8.0 * np.pi,
            x_limit=(-6.0, 6.0),
            y_limit=(-3.375, 3.375),
            crop_box=8.0
        )

    cfg = load_input_from_json(input_json)
    bh_cfg = cfg["black_hole"]
    rs_val = float(bh_cfg["r_s"])

    classified_rays = calculate_loop_targets(rs=rs_val, b_list=cfg["impact_parameters"])
    sim_objects = [item[0] for item in classified_rays]
    labels = [item[1] for item in classified_rays]

    save_output_to_json(simulations=sim_objects, filepath=output_json, scale_info=bh_cfg)

    vis = Visualizer(fig_size=VISUALIZER_CONFIG["default_fig_size"])
    vis.draw_black_hole(rs=rs_val)

    photon_sphere = patches.Circle(
        (0, 0),
        1.5 * rs_val,
        fill=False,
        edgecolor=STYLE_CONFIG["photon_sphere"],
        linestyle=":",
        linewidth=1.2,
        alpha=0.75,
        zorder=VISUALIZER_CONFIG["photon_sphere_zorder"],
        label=TEXT_CONFIG["photon_sphere"]
    )
    vis.ax.add_patch(photon_sphere)

    vis.plot_trajectories(sim_objects, labels=labels, crop_box=float(bh_cfg.get("crop_box", 8.0)))
    vis.set_limits(tuple(bh_cfg["x_limit"]), tuple(bh_cfg["y_limit"]))

    img_path = output_dir / "relativistic_loops.png"
    vis.save(img_path, dpi=300)
    print(MSG_CONFIG["save_pic"].format(path=img_path.resolve()))

    video_path = output_dir / "relativistic_loops.mp4"
    start_time = time.time()
    try:
        vis.save(video_path, fps=30, duration=10.0)
        print(
            MSG_CONFIG["save_vid"].format(
                path=video_path.resolve(),
                time=time.time() - start_time
            )
        )
    except FileNotFoundError as err:
        print(MSG_CONFIG["err_save_mp4"].format(err=err))
        gif_path = output_dir / "relativistic_loops.gif"
        vis.save(gif_path, fps=25, duration=10.0)
        print(MSG_CONFIG["save_gif"].format(path=gif_path.resolve()))


if __name__ == "__main__":
    main()
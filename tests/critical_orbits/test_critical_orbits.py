"""Тестовый сценарий: поведение лучей в критической зоне около фотонной сферы."""

from pathlib import Path
import time
import os
import sys
from typing import List
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
for rel_path in ("../..", "../../src", "../src", "..", "."):
    candidate = os.path.abspath(os.path.join(current_dir, rel_path))
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from config import MSG_CONFIG, VISUALIZER_CONFIG, BlackHoleSimError
from simulation import PhotonSimulation
from visualizer import Visualizer
from utils import save_input_to_json, load_input_from_json, save_output_to_json


class MirroredPhoton:
    """Зеркальная копия фотона относительно оси X."""

    def __init__(self, sim: PhotonSimulation) -> None:
        """Инициализирует зеркальную копию параметров фотона.

        Args:
            sim (PhotonSimulation): Исходный объект симуляции.
        """
        self.x = sim.x
        self.y = -sim.y if sim.y is not None else None
        self.phi = sim.phi
        self.status = sim.status
        self.b = sim.b
        self.r_s = sim.r_s
        self.r_min = sim.r_min


def run_critical_batch(rs: float, impact_params: List[float]) -> List[PhotonSimulation]:
    """Рассчитывает плотный пучок фотонов в окрестности b_crit.

    Args:
        rs (float): Радиус Шварцшильда черной дыры.
        impact_params (List[float]): Список прицельных параметров b.

    Returns:
        List[PhotonSimulation]: Список рассчитанных симуляций.
    """
    b_crit = np.sqrt(27.0) / 2.0 * rs
    completed: List[PhotonSimulation] = []
    print(MSG_CONFIG["calc_critical_start"].format(b_crit=b_crit))

    for b in impact_params:
        sim = PhotonSimulation(r_s=rs, b=b, phi_0=1e-3, phi_max=12.0 * np.pi)
        try:
            sim.run(rtol=1e-9, atol=1e-11, max_step=0.02)
            completed.append(sim)
            print(MSG_CONFIG["sim_result"].format(b=b, status=sim.status, r_min=sim.r_min))
        except (BlackHoleSimError, AssertionError, ValueError) as err:
            print(MSG_CONFIG["sim_error"].format(b=b, err=err))

    return completed


def main() -> None:
    """Генерация детальной макро-визуализации фотонной сферы с JSON вводом/выводом."""
    output_dir = Path(current_dir)
    input_json = output_dir / "critical_orbits_input.json"
    output_json = output_dir / "critical_orbits_output.json"

    if not input_json.exists():
        rs_default = 1.0
        b_crit = np.sqrt(27.0) / 2.0 * rs_default
        offsets = np.concatenate([
            np.linspace(-0.25, -0.005, 12),
            np.linspace(-0.003, -0.0002, 6),
            np.linspace(0.0002, 0.003, 6),
            np.linspace(0.005, 0.25, 12),
        ])
        default_b = sorted([float(b_crit + delta) for delta in offsets])
        save_input_to_json(
            filepath=input_json,
            r_s=rs_default,
            b_list=default_b,
            phi_0=1e-3,
            phi_max=12.0 * np.pi,
            x_limit=(-4.5, 4.5),
            y_limit=(-2.53, 2.53),
            crop_box=6.0
        )

    cfg = load_input_from_json(input_json)
    bh_cfg = cfg["black_hole"]
    rs_val = float(bh_cfg["r_s"])
    sims = run_critical_batch(rs=rs_val, impact_params=cfg["impact_parameters"])
    save_output_to_json(simulations=sims, filepath=output_json, scale_info=bh_cfg)

    full_beam = []
    for sim in sims:
        full_beam.append(sim)
        full_beam.append(MirroredPhoton(sim))

    vis = Visualizer(fig_size=VISUALIZER_CONFIG["default_fig_size"])
    vis.draw_black_hole(rs=rs_val)
    vis.plot_trajectories(full_beam, crop_box=float(bh_cfg.get("crop_box", 6.0)))
    vis.set_limits(tuple(bh_cfg["x_limit"]), tuple(bh_cfg["y_limit"]))

    img_path = output_dir / "critical_orbits_zoom.png"
    vis.save(img_path, dpi=300)
    print(MSG_CONFIG["save_pic"].format(path=img_path.resolve()))

    video_path = output_dir / "critical_orbits_zoom.mp4"
    start_time = time.time()
    try:
        vis.save(video_path, fps=30, duration=8.0)
        print(
            MSG_CONFIG["save_vid"].format(
                path=video_path.resolve(),
                time=time.time() - start_time
            )
        )
    except FileNotFoundError as err:
        print(MSG_CONFIG["err_save_mp4"].format(err=err))
        gif_path = output_dir / "critical_orbits_zoom.gif"
        vis.save(gif_path, fps=25, duration=8.0)
        print(MSG_CONFIG["save_gif"].format(path=gif_path.resolve()))


if __name__ == "__main__":
    main()
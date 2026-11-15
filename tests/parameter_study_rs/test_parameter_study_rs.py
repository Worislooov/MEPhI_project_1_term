"""Тестовый сценарий: исследование влияния радиуса Шварцшильда rs на кривизну лучей."""

from pathlib import Path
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


def simulate_for_rs(rs: float, b_values: List[float]) -> List[PhotonSimulation]:
    """Рассчитывает пучок для конкретного радиуса Шварцшильда.

    Args:
        rs (float): Радиус Шварцшильда черной дыры.
        b_values (List[float]): Список прицельных параметров b.

    Returns:
        List[PhotonSimulation]: Список рассчитанных симуляций.
    """
    beam: List[PhotonSimulation] = []
    for b in b_values:
        sim = PhotonSimulation(r_s=rs, b=b, phi_0=1e-3, phi_max=6.0 * np.pi)
        try:
            sim.run(rtol=1e-8, atol=1e-10, max_step=0.04)
            beam.append(sim)
        except (BlackHoleSimError, AssertionError, ValueError):
            pass
    return beam


def main() -> None:
    """Сравнительное моделирование трех черных дыр с rs = 0.5, 1.0, 2.0 через JSON."""
    output_dir = Path(current_dir)
    rs_variants = [0.5, 1.0, 2.0]
    default_test_b = [float(val) for val in np.linspace(1.0, 8.0, 22)]

    for rs in rs_variants:
        print(MSG_CONFIG["study_rs_start"].format(rs=rs))
        input_json = output_dir / f"study_rs_{rs:.1f}_input.json"
        output_json = output_dir / f"study_rs_{rs:.1f}_output.json"

        if not input_json.exists():
            save_input_to_json(
                filepath=input_json,
                r_s=rs,
                b_list=default_test_b,
                phi_0=1e-3,
                phi_max=6.0 * np.pi,
                x_limit=(-14.0, 14.0),
                y_limit=(-7.875, 7.875),
                crop_box=16.0
            )

        cfg = load_input_from_json(input_json)
        bh_cfg = cfg["black_hole"]
        rs_val = float(bh_cfg["r_s"])
        base_beam = simulate_for_rs(rs=rs_val, b_values=cfg["impact_parameters"])
        save_output_to_json(simulations=base_beam, filepath=output_json, scale_info=bh_cfg)

        full_beam = []
        for sim in base_beam:
            full_beam.append(sim)
            full_beam.append(MirroredPhoton(sim))

        vis = Visualizer(fig_size=VISUALIZER_CONFIG["default_fig_size"])
        vis.draw_black_hole(rs=rs_val)
        vis.plot_trajectories(full_beam, crop_box=float(bh_cfg.get("crop_box", 16.0)))
        vis.set_limits(tuple(bh_cfg["x_limit"]), tuple(bh_cfg["y_limit"]))

        out_file = output_dir / f"study_rs_{rs:.1f}.png"
        vis.save(out_file, dpi=300)
        print(MSG_CONFIG["save_pic"].format(path=out_file.resolve()))


if __name__ == "__main__":
    main()
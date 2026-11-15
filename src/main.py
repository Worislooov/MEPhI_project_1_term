"""Главный исполнительный модуль симуляции и визуализации траекторий фотонов."""

from pathlib import Path
import sys
import time
from typing import List, Tuple
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import TEXT_CONFIG, MSG_CONFIG, VISUALIZER_CONFIG, BlackHoleSimError
from simulation import PhotonSimulation
from visualizer import Visualizer
from utils import (
    save_input_to_json,
    load_input_from_json,
    save_output_to_json,
)


class MirroredPhoton:
    """Зеркальная копия фотона относительно оси X для построения симметричного пучка."""

    def __init__(self, sim: PhotonSimulation) -> None:
        """Инициализирует зеркальную копию параметров фотона.

        Args:
            sim (PhotonSimulation): Исходный объект симуляции фотона.
        """
        self.x = sim.x
        self.y = -sim.y if sim.y is not None else None
        self.phi = sim.phi
        self.status = sim.status
        self.b = sim.b
        self.r_s = sim.r_s
        self.r_min = sim.r_min


def run_photon_batch(
    rs: float,
    impact_parameters: List[float],
    phi_0: float = 1e-3,
    phi_max: float = 6.0 * np.pi
) -> List[PhotonSimulation]:
    """Запускает численное моделирование для списка прицельных параметров.

    Args:
        rs (float): Радиус Шварцшильда черной дыры.
        impact_parameters (List[float]): Список прицельных параметров b.
        phi_0 (float, optional): Начальный угол. По умолчанию 1e-3.
        phi_max (float, optional): Максимальный угол. По умолчанию 6 * pi.

    Returns:
        List[PhotonSimulation]: Список рассчитанных объектов симуляции.
    """
    completed_sims: List[PhotonSimulation] = []
    print(MSG_CONFIG["calc_start"].format(count=len(impact_parameters), rs=rs))

    for b in impact_parameters:
        sim = PhotonSimulation(r_s=rs, b=b, phi_0=phi_0, phi_max=phi_max)
        try:
            sim.run(rtol=1e-8, atol=1e-10, max_step=0.04)
            completed_sims.append(sim)
            print(MSG_CONFIG["sim_result"].format(b=b, status=sim.status, r_min=sim.r_min))
        except (BlackHoleSimError, AssertionError, ValueError) as err:
            sim.status = TEXT_CONFIG["stat_error"]
            print(MSG_CONFIG["sim_error"].format(b=b, err=err))

    return completed_sims


def build_symmetric_beam(simulations: List[PhotonSimulation]) -> List[object]:
    """Объединяет исходные и зеркальные лучи в единый симметричный фронт.

    Args:
        simulations (List[PhotonSimulation]): Список рассчитанных объектов симуляции.

    Returns:
        List[object]: Список прямых и зеркальных лучей.
    """
    full_beam: List[object] = []
    for sim in simulations:
        full_beam.append(sim)
        full_beam.append(MirroredPhoton(sim))
    return full_beam


def extract_deflection_data(
    simulations: List[PhotonSimulation]
) -> Tuple[np.ndarray, np.ndarray]:
    """Извлекает угол гравитационного отклонения (alpha = phi_exit - pi) для пролетных лучей.

    Args:
        simulations (List[PhotonSimulation]): Список рассчитанных фотонов.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Кортеж массивов (прицельные параметры b, углы alpha).
    """
    b_vals: List[float] = []
    alpha_vals: List[float] = []

    for sim in simulations:
        if sim.status != TEXT_CONFIG["stat_capture"] and sim.phi is not None and len(sim.phi) > 0:
            phi_exit = float(sim.phi[-1])
            if phi_exit > np.pi:
                b_vals.append(sim.b)
                alpha_vals.append(phi_exit - np.pi)

    return np.array(b_vals), np.array(alpha_vals)


def main() -> None:
    """Точка входа: загрузка входного JSON, расчет, выгрузка координат в JSON и визуализация."""
    data_dir = PROJECT_ROOT / "data"
    results_dir = PROJECT_ROOT / "results"
    input_json = data_dir / "main_input.json"
    output_json = data_dir / "main_output.json"

    if not input_json.exists():
        default_b = [float(val) for val in np.linspace(0.00001, 9.0, 100)]
        save_input_to_json(
            filepath=input_json,
            r_s=1.0,
            b_list=default_b,
            phi_0=1e-3,
            phi_max=6.0 * np.pi,
            x_limit=(-16.0, 16.0),
            y_limit=(-9.125, 9.125),
            crop_box=20.0
        )

    cfg = load_input_from_json(input_json)
    bh_cfg = cfg["black_hole"]
    rs_val = float(bh_cfg["r_s"])
    b_params = cfg["impact_parameters"]
    x_lim = tuple(bh_cfg.get("x_limit", [-16.0, 16.0]))
    y_lim = tuple(bh_cfg.get("y_limit", [-9.125, 9.125]))
    crop_box = float(bh_cfg.get("crop_box", 20.0))

    start_calc = time.time()
    successful_sims = run_photon_batch(
        rs=rs_val,
        impact_parameters=b_params,
        phi_0=float(bh_cfg.get("phi_0", 1e-3)),
        phi_max=float(bh_cfg.get("phi_max", 6.0 * np.pi))
    )
    print(MSG_CONFIG["calc_done"].format(time=time.time() - start_calc))

    save_output_to_json(
        simulations=successful_sims,
        filepath=output_json,
        scale_info={"x_limit": list(x_lim), "y_limit": list(y_lim), "crop_box": crop_box}
    )

    all_rays = build_symmetric_beam(successful_sims)
    print(MSG_CONFIG["beam_formed"].format(count=len(all_rays)))

    vis_scene = Visualizer(fig_size=VISUALIZER_CONFIG["default_fig_size"])
    vis_scene.draw_black_hole(rs=rs_val)
    vis_scene.plot_trajectories(all_rays, crop_box=crop_box)
    vis_scene.set_limits(x_lim, y_lim)

    img_output = results_dir / "main_pic.png"
    vis_scene.save(img_output, dpi=300)
    print(MSG_CONFIG["save_pic"].format(path=img_output.resolve()))

    video_output = results_dir / "main_vid.mp4"
    start_anim = time.time()
    try:
        vis_scene.save(video_output, fps=30, duration=10.0)
        print(
            MSG_CONFIG["save_vid"].format(
                path=video_output.resolve(),
                time=time.time() - start_anim
            )
        )
    except FileNotFoundError as err:
        print(MSG_CONFIG["err_save_mp4"].format(err=err))
        fallback_gif = results_dir / "main_gif.gif"
        vis_scene.save(fallback_gif, fps=25, duration=4.0)
        print(MSG_CONFIG["save_gif"].format(path=fallback_gif.resolve()))

    b_num, alpha_num = extract_deflection_data(successful_sims)
    if len(b_num) > 0:
        vis_comparison = Visualizer(fig_size=VISUALIZER_CONFIG["comparison_fig_size"])
        vis_comparison.plot_comparison(
            b_numerical=b_num,
            alpha_numerical=alpha_num,
            rs=rs_val
        )
        comp_output = results_dir / "deflection_angle.png"
        vis_comparison.save(comp_output, dpi=300)
        print(MSG_CONFIG["save_pic"].format(path=comp_output.resolve()))


if __name__ == "__main__":
    main()
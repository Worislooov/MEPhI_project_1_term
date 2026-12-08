"""Модуль вспомогательных утилит, стилизации и ввода/вывода данных в формате JSON."""

import json
from pathlib import Path
from typing import Union, Tuple, List, Dict, Any, Optional
import matplotlib.pyplot as plt
import numpy as np

from config import (
    STYLE_CONFIG,
    VISUALIZER_CONFIG,
    TEXT_CONFIG,
    MSG_CONFIG,
    DataStorageError,
)
from simulation import PhotonSimulation


def _round_number(value: Any, ndigits: int = 4) -> Any:
    """Рекурсивно округляет float-значения в структуре данных до заданной точности.

    Args:
        value: Значение любого типа (float, dict, list, str, None, etc.).
        ndigits (int, optional): Количество знаков после запятой. По умолчанию 4.

    Returns:
        То же значение, но с округленными float до ndigits знаков.
    """
    if isinstance(value, float):
        return round(value, ndigits)
    if isinstance(value, dict):
        return {k: _round_number(v, ndigits) for k, v in value.items()}
    if isinstance(value, list):
        return [_round_number(item, ndigits) for item in value]
    return value

TrajectoryData = Union[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray, np.ndarray]
]


def apply_space_style() -> None:
    """Устанавливает глобальные параметры matplotlib rcParams для темной космической темы."""
    plt.rcParams.update({
        "figure.facecolor": STYLE_CONFIG["bg_dark"],
        "axes.facecolor": STYLE_CONFIG["bg_axes"],
        "axes.edgecolor": STYLE_CONFIG["grid_color"],
        "axes.labelcolor": STYLE_CONFIG["text_color"],
        "xtick.color": STYLE_CONFIG["text_color"],
        "ytick.color": STYLE_CONFIG["text_color"],
        "grid.color": STYLE_CONFIG["grid_color"],
        "grid.linestyle": VISUALIZER_CONFIG["grid_linestyle"],
        "grid.alpha": VISUALIZER_CONFIG["grid_alpha"],
        "font.family": VISUALIZER_CONFIG["font_family"],
        "font.size": VISUALIZER_CONFIG["font_size"],
        "figure.autolayout": True,
    })


def ensure_output_dir(dir_path: Union[str, Path]) -> Path:
    """Проверяет существование директории для сохранения и создает её при отсутствии.

    Args:
        dir_path (Union[str, Path]): Путь к целевой директории.

    Returns:
        Path: Объект Path созданной или существующей директории.
    """
    path = Path(dir_path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_input_to_json(
    filepath: Union[str, Path],
    r_s: float,
    b_list: List[float],
    phi_0: float = 1e-3,
    phi_max: float = 6.0 * np.pi,
    x_limit: Tuple[float, float] = (-16.0, 16.0),
    y_limit: Tuple[float, float] = (-9.125, 9.125),
    crop_box: float = 20.0
) -> Path:
    """Сохраняет входные параметры черной дыры (масштаб, радиус) и список b в JSON.

    Args:
        filepath (Union[str, Path]): Путь к сохраняемому входному JSON-файлу.
        r_s (float): Радиус Шварцшильда черной дыры.
        b_list (List[float]): Список прицельных параметров b.
        phi_0 (float, optional): Начальный угол. По умолчанию 1e-3.
        phi_max (float, optional): Максимальный угол. По умолчанию 6 * pi.
        x_limit (Tuple[float, float], optional): Границы сцены по X. По умолчанию (-16.0, 16.0).
        y_limit (Tuple[float, float], optional): Границы сцены по Y. По умолчанию (-9.125, 9.125).
        crop_box (float, optional): Коробка обрезки лучей. По умолчанию 20.0.

    Returns:
        Path: Путь к созданному файлу.
    """
    out_path = Path(filepath)
    ensure_output_dir(out_path.parent)

    data = {
        "black_hole": {
            "r_s": float(r_s),
            "phi_0": float(phi_0),
            "phi_max": float(phi_max),
            "x_limit": list(x_limit),
            "y_limit": list(y_limit),
            "crop_box": float(crop_box),
        },
        "impact_parameters": [float(b) for b in b_list],
    }

    out_path = Path(filepath)
    ensure_output_dir(out_path.parent)

    payload = _round_number(data, ndigits=4)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)

    print(MSG_CONFIG["input_created"].format(path=out_path.resolve()))
    return out_path


def load_input_from_json(filepath: Union[str, Path]) -> Dict[str, Any]:
    """Загружает входные параметры черной дыры и список b из JSON-файла.

    Args:
        filepath (Union[str, Path]): Путь к входному JSON-файлу.

    Returns:
        Dict[str, Any]: Словарь с параметрами 'black_hole' и списком 'impact_parameters'.

    Raises:
        DataStorageError: Если файл отсутствует или поврежден.
    """
    in_path = Path(filepath)
    if not in_path.exists():
        raise DataStorageError(MSG_CONFIG["err_file_not_found"].format(path=in_path))

    try:
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "black_hole" not in data or "impact_parameters" not in data:
            raise KeyError("black_hole / impact_parameters")
    except (json.JSONDecodeError, KeyError) as err:
        raise DataStorageError(
            MSG_CONFIG["err_json_format"].format(path=in_path, details=str(err))
        ) from err

    print(
        MSG_CONFIG["input_loaded"].format(
            path=in_path.resolve(),
            count=len(data["impact_parameters"])
        )
    )
    return data


def save_output_to_json(
    simulations: List[PhotonSimulation],
    filepath: Union[str, Path],
    scale_info: Optional[Dict[str, Any]] = None
) -> Path:
    """Выгружает координаты каждого фотона в каждый момент времени в выходной JSON.

    Args:
        simulations (List[PhotonSimulation]): Список рассчитанных симуляций.
        filepath (Union[str, Path]): Путь к выходному JSON-файлу.
        scale_info (Optional[Dict[str, Any]], optional): Информация о масштабе сцены.

    Returns:
        Path: Путь к созданному файлу.
    """
    out_path = Path(filepath)
    ensure_output_dir(out_path.parent)

    base_rs = simulations[0].r_s if simulations else 1.0
    base_phi_0 = simulations[0].phi_0 if simulations else 1e-3
    base_phi_max = simulations[0].phi_max if simulations else 8.0 * np.pi

    rays_output = []
    for sim in simulations:
        timeline = []
        if sim.phi is not None and sim.x is not None and sim.y is not None and sim.r is not None:
            for step_idx in range(len(sim.phi)):
                timeline.append({
                    "step": step_idx,
                    "t_phi": float(sim.phi[step_idx]),
                    "r": float(sim.r[step_idx]),
                    "x": float(sim.x[step_idx]),
                    "y": float(sim.y[step_idx]),
                })

        rays_output.append({
            "b": float(sim.b),
            "status": sim.status,
            "r_min": float(sim.r_min) if sim.r_min is not None else None,
            "coordinates": timeline,
        })

    payload = {
        "black_hole": {
            "r_s": float(base_rs),
            "phi_0": float(base_phi_0),
            "phi_max": float(base_phi_max),
            "scale": scale_info or {},
        },
        "impact_parameters": [float(sim.b) for sim in simulations],
        "trajectories": rays_output,
    }

    payload = _round_number(payload, ndigits=4)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(MSG_CONFIG["output_saved"].format(path=out_path.resolve()))
    return out_path


def load_output_from_json(filepath: Union[str, Path]) -> List[PhotonSimulation]:
    """Загружает рассчитанные координаты из выходного JSON и восстанавливает объекты.

    Args:
        filepath (Union[str, Path]): Путь к выходному JSON-файлу.

    Returns:
        List[PhotonSimulation]: Список объектов PhotonSimulation с заполненными координатами.

    Raises:
        DataStorageError: Если файл не найден или имеет неверный формат.
    """
    in_path = Path(filepath)
    if not in_path.exists():
        raise DataStorageError(MSG_CONFIG["err_file_not_found"].format(path=in_path))

    try:
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        bh = data["black_hole"]
        r_s = float(bh.get("r_s", 1.0))
        phi_0 = float(bh.get("phi_0", 1e-3))
        phi_max = float(bh.get("phi_max", 8.0 * np.pi))

        sims: List[PhotonSimulation] = []
        for item in data["trajectories"]:
            sim = PhotonSimulation(r_s=r_s, b=float(item["b"]), phi_0=phi_0, phi_max=phi_max)
            sim.status = item.get("status", TEXT_CONFIG["stat_init"])
            sim.r_min = item.get("r_min")

            coords = item.get("coordinates", [])
            if coords:
                sim.phi = np.array([pt["t_phi"] for pt in coords], dtype=float)
                sim.r = np.array([pt["r"] for pt in coords], dtype=float)
                sim.x = np.array([pt["x"] for pt in coords], dtype=float)
                sim.y = np.array([pt["y"] for pt in coords], dtype=float)
                sim.u = 1.0 / sim.r

            sims.append(sim)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as err:
        raise DataStorageError(
            MSG_CONFIG["err_json_format"].format(path=in_path, details=str(err))
        ) from err

    print(MSG_CONFIG["output_loaded"].format(path=in_path.resolve(), count=len(sims)))
    return sims
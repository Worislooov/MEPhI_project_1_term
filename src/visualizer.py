"""Модуль визуализации черной дыры, траекторий фотонов и анимации."""

from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, Union
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from matplotlib.lines import Line2D
import numpy as np

from config import (
    STYLE_CONFIG,
    VISUALIZER_CONFIG,
    TEXT_CONFIG,
    MSG_CONFIG,
    InvalidRayTypeError,
    AnimationExportError,
    SimulationParameterError,
)
from utils import apply_space_style, ensure_output_dir


class Visualizer:
    """Класс для построения графиков и сохранения результатов моделирования.

    Attributes:
        fig (plt.Figure): Объект фигуры matplotlib.
        ax (plt.Axes): Объект координатных осей matplotlib.
    """

    def __init__(self, fig_size: Optional[Tuple[int, int]] = None) -> None:
        """Инициализирует полотно визуализации с заданными пропорциями.

        Args:
            fig_size (Optional[Tuple[int, int]], optional): Размеры фигуры (ширина, высота)
                в дюймах. Если не указано, берется значение из VISUALIZER_CONFIG.
        """
        apply_space_style()
        f_size = fig_size if fig_size is not None else VISUALIZER_CONFIG["default_fig_size"]
        self.fig, self.ax = plt.subplots(figsize=f_size)
        self._trajectories: List[Dict[str, Any]] = []
        self._static_lines: List[Line2D] = []
        self._setup_canvas()

    def _setup_canvas(self) -> None:
        """Настраивает сетку, равный масштаб осей и базовую разметку графика."""
        ax_label_fs = VISUALIZER_CONFIG["axis_label_fontsize"]
        tick_label_fs = VISUALIZER_CONFIG["tick_label_fontsize"]
        axis_lw = VISUALIZER_CONFIG["axis_linewidth"]

        self.ax.set_aspect("equal")
        self.ax.set_axisbelow(True)
        self.ax.grid(True)
        self.ax.set_xlabel(TEXT_CONFIG["axis_x"], fontsize=ax_label_fs, labelpad=8)
        self.ax.set_ylabel(TEXT_CONFIG["axis_y"], fontsize=ax_label_fs, labelpad=8)
        self.ax.tick_params(axis="both", labelsize=tick_label_fs)
        self.ax.spines["bottom"].set_linewidth(axis_lw)
        self.ax.spines["top"].set_linewidth(axis_lw)
        self.ax.spines["left"].set_linewidth(axis_lw)
        self.ax.spines["right"].set_linewidth(axis_lw)

    def draw_black_hole(self, rs: float = 1.0) -> None:
        """Отрисовывает черную дыру как сплошной черный диск радиуса Шварцшильда.

        Args:
            rs (float, optional): Радиус Шварцшильда (> 0). По умолчанию 1.0.

        Raises:
            SimulationParameterError: Если радиус rs <= 0.
        """
        if rs <= 0:
            raise SimulationParameterError(
                MSG_CONFIG["err_invalid_params"].format(rs=rs, b=1.0, phi_0=0.1)
            )

        black_hole = patches.Circle(
            (0, 0),
            rs,
            facecolor=STYLE_CONFIG["horizon_color"],
            edgecolor="none",
            zorder=VISUALIZER_CONFIG["black_hole_zorder"],
            label=TEXT_CONFIG["legend_bh"].format(rs=rs)
        )
        self.ax.add_patch(black_hole)

    def _resolve_ray_colors(self, ray_type: str) -> Tuple[str, str]:
        """Определяет цветовую схему луча в зависимости от характера траектории.

        Args:
            ray_type (str): Тип траектории ('capture', 'critical' или 'escape').

        Returns:
            Tuple[str, str]: Кортеж (цвет ядра луча, цвет свечения шлейфа).

        Raises:
            InvalidRayTypeError: Если передан неизвестный тип луча.
        """
        allowed_types = ("capture", "critical", "escape")
        if ray_type not in allowed_types:
            raise InvalidRayTypeError(
                MSG_CONFIG["err_invalid_ray"].format(ray_type=ray_type, allowed=allowed_types)
            )

        if ray_type == "capture":
            return STYLE_CONFIG["ray_capture_core"], STYLE_CONFIG["ray_capture_glow"]
        if ray_type == "critical":
            return STYLE_CONFIG["ray_critical_core"], STYLE_CONFIG["ray_critical_glow"]
        return STYLE_CONFIG["ray_escape_core"], STYLE_CONFIG["ray_escape_glow"]

    def _extract_trajectory_data(
        self,
        item: Any,
        crop_box: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], str]:
        """Извлекает и валидирует координаты, время и тип луча из входного объекта.

        Args:
            item (Any): Объект симуляции с атрибутами (x, y) или кортеж массивов.
            crop_box (Optional[float], optional): Граница обрезки координат по модулю.

        Returns:
            Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], str]:
                Кортеж (x_arr, y_arr, t_arr, ray_type).

        Raises:
            SimulationParameterError: Если входной элемент не содержит валидных координат.
        """
        ray_type = "escape"
        t_arr: Optional[np.ndarray] = None

        if hasattr(item, "x") and hasattr(item, "y"):
            if item.x is None or item.y is None:
                raise SimulationParameterError(
                    MSG_CONFIG["err_invalid_traj_item"].format(item_type=type(item).__name__)
                )
            x_arr = np.asarray(item.x, dtype=float)
            y_arr = np.asarray(item.y, dtype=float)
            status = getattr(item, "status", "")
            if status == TEXT_CONFIG["stat_capture"]:
                ray_type = "capture"
            elif hasattr(item, "b") and hasattr(item, "r_s"):
                b_crit = np.sqrt(27.0) / 2.0 * item.r_s
                if abs(abs(item.b) - b_crit) < VISUALIZER_CONFIG["critical_b_tolerance"]:
                    ray_type = "critical"
        elif isinstance(item, (tuple, list)) and len(item) in (2, 3):
            x_arr = np.asarray(item[0], dtype=float)
            y_arr = np.asarray(item[1], dtype=float)
            if len(item) == 3:
                t_arr = np.asarray(item[2], dtype=float)
        else:
            raise SimulationParameterError(
                MSG_CONFIG["err_invalid_traj_item"].format(item_type=type(item).__name__)
            )

        if x_arr.ndim != 1 or y_arr.ndim != 1 or len(x_arr) != len(y_arr):
            raise SimulationParameterError(
                MSG_CONFIG["err_invalid_traj_item"].format(item_type="Несовпадение размерностей X и Y")
            )

        if crop_box is not None and len(x_arr) > 0:
            mask = (np.abs(x_arr) <= crop_box) & (np.abs(y_arr) <= crop_box)
            if np.any(mask):
                first_idx = int(np.argmax(mask))
                last_idx = len(mask) - int(np.argmax(mask[::-1]))
                x_arr = x_arr[first_idx:last_idx]
                y_arr = y_arr[first_idx:last_idx]
                if t_arr is not None:
                    t_arr = t_arr[first_idx:last_idx]

        return x_arr, y_arr, t_arr, ray_type

    def plot_trajectories(
        self,
        trajectories: List[Any],
        ray_types: Optional[List[str]] = None,
        labels: Optional[List[str]] = None,
        crop_box: Optional[float] = None
    ) -> None:
        """Отображает набор переданных траекторий фотонов с неоновым свечением.

        Args:
            trajectories (List[Any]): Список объектов симуляций или кортежей координат.
            ray_types (Optional[List[str]], optional): Список принудительно заданных типов лучей.
            labels (Optional[List[str]], optional): Список подписей лучей для легенды.
            crop_box (Optional[float], optional): Размер области обрезки координат.
        """
        self._trajectories = []
        c_box = crop_box if crop_box is not None else VISUALIZER_CONFIG["default_crop_box"]

        for idx, item in enumerate(trajectories):
            x_arr, y_arr, t_arr, inferred_type = self._extract_trajectory_data(item, c_box)

            if len(x_arr) == 0 or len(y_arr) == 0:
                continue

            r_type = ray_types[idx] if ray_types and idx < len(ray_types) else inferred_type
            c_core, c_glow = self._resolve_ray_colors(r_type)

            self._trajectories.append({
                "x": x_arr,
                "y": y_arr,
                "t": t_arr,
                "type": r_type,
                "c_core": c_core,
                "c_glow": c_glow,
            })

            label = labels[idx] if labels and idx < len(labels) else None

            g_line, = self.ax.plot(
                x_arr,
                y_arr,
                color=c_glow,
                linewidth=VISUALIZER_CONFIG["glow_linewidth"],
                alpha=VISUALIZER_CONFIG["glow_alpha"],
                zorder=VISUALIZER_CONFIG["glow_zorder"]
            )
            c_line, = self.ax.plot(
                x_arr,
                y_arr,
                color=c_core,
                linewidth=VISUALIZER_CONFIG["core_linewidth"],
                alpha=VISUALIZER_CONFIG["core_alpha"],
                zorder=VISUALIZER_CONFIG["core_zorder"],
                label=label
            )
            self._static_lines.extend([g_line, c_line])

    def plot_comparison(
        self,
        b_numerical: np.ndarray,
        alpha_numerical: np.ndarray,
        rs: float = 1.0,
        b_theory_min: Optional[float] = None,
        b_theory_max: Optional[float] = None
    ) -> None:
        """Строит график сопоставления численного расчета с формулой Эйнштейна alpha = 2*rs/b.

        Args:
            b_numerical (np.ndarray): Массив прицельных параметров численного решения.
            alpha_numerical (np.ndarray): Массив углов отклонения численного решения.
            rs (float, optional): Радиус Шварцшильда. По умолчанию 1.0.
            b_theory_min (Optional[float], optional): Нижняя граница b для кривой теории.
            b_theory_max (Optional[float], optional): Верхняя граница b для кривой теории.
        """
        self.ax.clear()
        self.ax.set_facecolor(STYLE_CONFIG["comparison_bg"])
        self.fig.patch.set_facecolor(STYLE_CONFIG["comparison_bg"])
        self.ax.set_aspect("auto")
        self.ax.grid(True, color=STYLE_CONFIG["comparison_grid_color"], linestyle="--", alpha=0.6)

        b_num = np.asarray(b_numerical, dtype=float)
        alpha_num = np.asarray(alpha_numerical, dtype=float)

        min_b = b_theory_min if b_theory_min is not None else max(float(np.min(b_num)), 2.6 * rs)
        max_b = b_theory_max if b_theory_max is not None else float(np.max(b_num))

        b_theory = np.linspace(min_b, max_b, 200)
        alpha_theory = (2.0 * rs) / b_theory

        self.ax.plot(
            b_theory,
            alpha_theory,
            color=STYLE_CONFIG["comparison_theory_line"],
            linewidth=2.0,
            linestyle="--",
            label=TEXT_CONFIG["legend_theory"]
        )
        self.ax.scatter(
            b_num,
            alpha_num,
            color=STYLE_CONFIG["comparison_numerical_points"],
            s=60,
            edgecolors=STYLE_CONFIG["lensing_point_edge"],
            linewidths=1.2,
            zorder=VISUALIZER_CONFIG["black_hole_zorder"],
            label=TEXT_CONFIG["legend_numerical"]
        )
        self.ax.plot(
            b_num,
            alpha_num,
            color=STYLE_CONFIG["comparison_numeric_line"],
            linewidth=1.0
        )

        ax_label_fs = VISUALIZER_CONFIG["axis_label_fontsize"]
        tick_label_fs = VISUALIZER_CONFIG["tick_label_fontsize"]
        axis_lw = VISUALIZER_CONFIG["axis_linewidth"]
        self.ax.set_xlabel(TEXT_CONFIG["label_b"], fontsize=ax_label_fs, labelpad=8, color=STYLE_CONFIG["comparison_text_color"])
        self.ax.set_ylabel(TEXT_CONFIG["label_alpha"], fontsize=ax_label_fs, labelpad=8, color=STYLE_CONFIG["comparison_text_color"])
        self.ax.tick_params(axis="both", labelsize=tick_label_fs, labelcolor=STYLE_CONFIG["comparison_text_color"])
        self.ax.spines["bottom"].set_linewidth(axis_lw)
        self.ax.spines["top"].set_linewidth(axis_lw)
        self.ax.spines["left"].set_linewidth(axis_lw)
        self.ax.spines["right"].set_linewidth(axis_lw)

    def set_limits(self, x_limit: Tuple[float, float], y_limit: Tuple[float, float]) -> None:
        """Задает видимые границы координатной сетки графика.

        Args:
            x_limit (Tuple[float, float]): Диапазон оси X (min, max).
            y_limit (Tuple[float, float]): Диапазон оси Y (min, max).
        """
        self.ax.set_xlim(x_limit)
        self.ax.set_ylim(y_limit)

    def finalize(self) -> None:
        """Оформляет легенду графика, если на полотне присутствуют именованные элементы."""
        handles, _ = self.ax.get_legend_handles_labels()
        if handles:
            legend_fontsize = VISUALIZER_CONFIG["legend_fontsize"]
            legend = self.ax.legend(
                loc="upper right",
                facecolor=STYLE_CONFIG["bg_axes"],
                edgecolor=STYLE_CONFIG["grid_color"],
                labelcolor=STYLE_CONFIG["text_color"],
                fontsize=legend_fontsize,
                framealpha=VISUALIZER_CONFIG["legend_framealpha"]
            )
            legend.get_frame().set_linewidth(VISUALIZER_CONFIG["legend_linewidth"])

    def _prepare_animation_data(self) -> Tuple[List[Dict[str, Any]], float]:
        """Формирует данные параметризации по времени или по длине дуги для анимации.

        Returns:
            Tuple[List[Dict[str, Any]], float]:
                Список словарей с параметризованными траекториями и глобальный максимум параметра.
        """
        has_time = all(tr["t"] is not None for tr in self._trajectories)
        prepared: List[Dict[str, Any]] = []

        if has_time:
            global_max_param = max(float(tr["t"][-1]) for tr in self._trajectories)
            for tr in self._trajectories:
                prepared.append({
                    "x": tr["x"],
                    "y": tr["y"],
                    "param": tr["t"],
                    "max_param": float(tr["t"][-1]),
                    "c_core": tr["c_core"],
                    "c_glow": tr["c_glow"],
                })
        else:
            for tr in self._trajectories:
                dx = np.diff(tr["x"])
                dy = np.diff(tr["y"])
                dists = np.hypot(dx, dy)
                s = np.concatenate(([0.0], np.cumsum(dists)))
                prepared.append({
                    "x": tr["x"],
                    "y": tr["y"],
                    "param": s,
                    "max_param": float(s[-1]),
                    "c_core": tr["c_core"],
                    "c_glow": tr["c_glow"],
                })
            global_max_param = max((p["max_param"] for p in prepared), default=1.0)

        if global_max_param == 0.0:
            global_max_param = 1.0

        return prepared, global_max_param

    def _save_animation(
        self,
        out_path: Path,
        dpi: int,
        fps: int,
        duration: float
    ) -> None:
        """Создает и сохраняет анимацию движения фотонов с использованием blitting.

        Args:
            out_path (Path): Путь к выходному видео/GIF файлу.
            dpi (int): Разрешение кадра (точек на дюйм).
            fps (int): Частота кадров в секунду.
            duration (float): Длительность анимации в секундах.

        Raises:
            AnimationExportError: Если нет траекторий или формат файла не поддерживается.
            FileNotFoundError: Если для записи MP4 не найден FFmpeg.
        """
        if not self._trajectories:
            raise AnimationExportError(MSG_CONFIG["err_no_data_anim"])

        ext = out_path.suffix.lower()
        if ext == ".mp4" and not animation.FFMpegWriter.isAvailable():
            raise FileNotFoundError(MSG_CONFIG["err_ffmpeg"])

        for line in self._static_lines:
            line.set_visible(False)

        path_data, max_param_val = self._prepare_animation_data()
        actual_fps = min(fps, 25) if ext == ".gif" else fps
        num_frames = max(int(actual_fps * duration), 25)

        anim_artists: List[Dict[str, Line2D]] = []
        flat_artists: List[Line2D] = []

        for p in path_data:
            glow_trail, = self.ax.plot(
                [], [],
                color=p["c_glow"],
                linewidth=VISUALIZER_CONFIG["glow_linewidth"],
                alpha=VISUALIZER_CONFIG["glow_alpha"],
                zorder=VISUALIZER_CONFIG["glow_zorder"],
                animated=True
            )
            core_trail, = self.ax.plot(
                [], [],
                color=p["c_core"],
                linewidth=VISUALIZER_CONFIG["core_linewidth"],
                alpha=VISUALIZER_CONFIG["core_alpha"],
                zorder=VISUALIZER_CONFIG["core_zorder"],
                animated=True
            )
            head_glow, = self.ax.plot(
                [], [],
                marker="o",
                markersize=VISUALIZER_CONFIG["head_glow_size"],
                color=p["c_glow"],
                alpha=VISUALIZER_CONFIG["head_glow_alpha"],
                zorder=VISUALIZER_CONFIG["head_glow_zorder"],
                animated=True
            )
            head_core, = self.ax.plot(
                [], [],
                marker="o",
                markersize=VISUALIZER_CONFIG["head_core_size"],
                color=STYLE_CONFIG["head_core"],
                alpha=VISUALIZER_CONFIG["head_core_alpha"],
                zorder=VISUALIZER_CONFIG["head_core_zorder"],
                animated=True
            )
            entry = {
                "glow": glow_trail,
                "core": core_trail,
                "h_glow": head_glow,
                "h_core": head_core,
            }
            anim_artists.append(entry)
            flat_artists.extend(entry.values())

        def init() -> List[Line2D]:
            """Очищает данные линий перед стартом анимации."""
            for art in flat_artists:
                art.set_data([], [])
            return flat_artists

        def update(frame_idx: int) -> List[Line2D]:
            """Обновляет координаты шлейфа и головной точки каждого луча на кадре frame_idx."""
            progress = frame_idx / max(1, num_frames - 1)
            current_val = progress * max_param_val

            for p, arts in zip(path_data, anim_artists):
                param_arr = p["param"]
                x = p["x"]
                y = p["y"]
                max_val = p["max_param"]

                if max_val == 0.0:
                    continue

                if current_val <= max_val:
                    curr_x = float(np.interp(current_val, param_arr, x))
                    curr_y = float(np.interp(current_val, param_arr, y))

                    idx = int(np.searchsorted(param_arr, current_val, side="right"))
                    sub_x = np.append(x[:idx], curr_x)
                    sub_y = np.append(y[:idx], curr_y)

                    arts["glow"].set_data(sub_x, sub_y)
                    arts["core"].set_data(sub_x, sub_y)
                    arts["h_glow"].set_data([curr_x], [curr_y])
                    arts["h_core"].set_data([curr_x], [curr_y])
                else:
                    arts["glow"].set_data(x, y)
                    arts["core"].set_data(x, y)
                    arts["h_glow"].set_data([], [])
                    arts["h_core"].set_data([], [])

            return flat_artists

        anim = animation.FuncAnimation(
            self.fig,
            update,
            init_func=init,
            frames=num_frames,
            interval=1000 // actual_fps,
            blit=True
        )

        if ext == ".gif":
            writer = animation.PillowWriter(fps=actual_fps)
            anim.save(out_path, writer=writer, dpi=dpi)
        elif ext == ".mp4":
            writer = animation.FFMpegWriter(fps=actual_fps, codec="h264")
            anim.save(out_path, writer=writer, dpi=dpi)
        else:
            raise AnimationExportError(MSG_CONFIG["err_anim_format"].format(ext=ext))

        for art in flat_artists:
            art.remove()
        for line in self._static_lines:
            line.set_visible(True)

    def save(
        self,
        filepath: Union[str, Path],
        dpi: Optional[int] = None,
        fps: int = VISUALIZER_CONFIG["default_fps"],
        duration: float = VISUALIZER_CONFIG["default_duration"]
    ) -> None:
        """Сохраняет статичное изображение или анимацию в зависимости от расширения файла.

        Args:
            filepath (Union[str, Path]): Путь к сохраняемому файлу (.png, .mp4, .gif).
            dpi (Optional[int], optional): Разрешение сохранения.
            fps (int, optional): Частота кадров для анимации.
            duration (float, optional): Длительность анимации в секундах.
        """
        out_path = Path(filepath)
        ensure_output_dir(out_path.parent)
        self.finalize()

        ext = out_path.suffix.lower()
        if ext in (".gif", ".mp4"):
            target_dpi = dpi if dpi is not None else VISUALIZER_CONFIG["default_anim_dpi"]
            self._save_animation(out_path, dpi=target_dpi, fps=fps, duration=duration)
        else:
            target_dpi = dpi if dpi is not None else VISUALIZER_CONFIG["default_static_dpi"]
            self.fig.savefig(out_path, dpi=target_dpi, facecolor=self.fig.get_facecolor())

    def show(self) -> None:
        """Отображает интерактивное окно с графиком."""
        self.finalize()
        plt.show()
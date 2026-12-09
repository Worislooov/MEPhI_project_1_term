"""Модуль конфигурации параметров визуализации, стилей, текстов и кастомных исключений."""

from typing import Dict, Any


class BlackHoleSimError(Exception):
    """Базовое исключение для проекта симуляции черной дыры."""


class SimulationParameterError(BlackHoleSimError):
    """Исключение при передаче некорректных физических или численных параметров."""


class NegativeRadialCoordError(BlackHoleSimError):
    """Исключение, возникающее если обратная радиальная координата u = 1/r стала <= 0."""


class InvalidRayTypeError(BlackHoleSimError):
    """Исключение при передаче неизвестного типа луча в визуализатор."""


class AnimationExportError(BlackHoleSimError):
    """Исключение при ошибке создания или сохранения анимации."""


class DataStorageError(BlackHoleSimError):
    """Исключение при ошибке чтения или записи JSON-файлов данных."""


STYLE_CONFIG: Dict[str, Any] = {
    "bg_dark": "#050814",
    "bg_axes": "#080e21",
    "grid_color": "#16203d",
    "text_color": "#d6e2f0",
    "horizon_color": "#000000",
    "photon_sphere": "#f59e0b",
    "shadow_color": "#2563eb",
    "ray_color": "#f0f9ff",
    "ray_glow": "#38bdf8",
    "ray_escape_core": "#f0f9ff",
    "ray_escape_glow": "#38bdf8",
    "ray_capture_core": "#fffbeb",
    "ray_capture_glow": "#fde68a",
    "ray_critical_core": "#ffffff",
    "ray_critical_glow": "#93c5fd",
    "theory_line": "#c084fc",
    "numeric_points": "#38bdf8",
    "lensing_point_core": "#ffffff",
    "lensing_point_edge": "#94a3b8",
    "lensing_line_alpha": 0.4,
    "head_core": "#ffffff",
    # Цвета графика угла отклонения (deflection angle comparison plot)
    "comparison_bg": "#ffffff",
    "comparison_grid_color": "#d3d3d3",
    "comparison_text_color": "#1a1a1a",
    "comparison_title_color": "#1a1a1a",
    "comparison_theory_line": "#1a1a1a",
    "comparison_numerical_points": "#1a1a1a",
    "comparison_numeric_line": (0.1, 0.1, 0.1, 0.5),
}

VISUALIZER_CONFIG: Dict[str, Any] = {
    "default_fig_size": (16, 9),
    "comparison_fig_size": (10, 6),
    "default_crop_box": 12.0,
    "black_hole_zorder": 5,
    "photon_sphere_zorder": 4,
    "glow_zorder": 3,
    "core_zorder": 4,
    "head_glow_zorder": 6,
    "head_core_zorder": 7,
    "glow_linewidth": 3.5,
    "core_linewidth": 1.2,
    "glow_alpha": 0.4,
    "core_alpha": 0.95,
    "head_glow_size": 6,
    "head_core_size": 3,
    "head_glow_alpha": 0.6,
    "head_core_alpha": 1.0,
    "grid_alpha": 0.4,
    "grid_linestyle": "--",
    "font_family": "sans-serif",
    "font_size": 10,
    "axis_label_fontsize": 16,
    "tick_label_fontsize": 16,
    "axis_linewidth": 2.0,
    "legend_fontsize": 16,
    "title_pad": 18,
    "legend_framealpha": 0.85,
    "legend_linewidth": 0.8,
    "critical_b_tolerance": 0.05,
    "default_static_dpi": 300,
    "default_anim_dpi": 65,
    "default_fps": 25,
    "default_duration": 3.0,
}

TEXT_CONFIG: Dict[str, str] = {
    "axis_x": "X [$r_s$]",
    "axis_y": "Y [$r_s$]",
    "title_main": "Траектории фотонов вблизи горизонта событий",
    "title_comparison": "Зависимость угла отклонения фотона от прицельного параметра",
    "legend_bh": "Черная дыра ($r_s$ = {rs})",
    "legend_theory": r"Теория ($\alpha = 2r_s / b$)",
    "legend_numerical": "Численное решение",
    "label_b": "Прицельный параметр $b$ [$r_s$]",
    "label_alpha": "Угол отклонения $\\alpha$ [рад]",
    "photon_sphere": "Фотонная сфера (1.5 $r_s$)",
    "stat_init": "Старта еще не было",
    "stat_capture": "В черной дыре",
    "stat_far": "Далеко от черной дыры",
    "stat_escape": "Обогнул и вылетел",
    "stat_error": "Ошибка расчета",
    "loop_90": "Поворот на 90°",
    "loop_180": "Зеркало 180° (разворот назад)",
    "loop_360": "1 полный виток (360°)",
    "loop_540": "1.5 витка (540°)",
    "loop_default": "Траектория",
}

MSG_CONFIG: Dict[str, str] = {
    "calc_start": "Запуск численного расчета для {count} фотонов (r_s = {rs})...",
    "calc_critical_start": "Запуск расчета критической зоны (b_crit ≈ {b_crit:.5f} rs)...",
    "calc_lensing_start": "Расчет гравитационного линзирования для {count} лучей...",
    "calc_loop_calib": "Калибровка прицельных параметров для целочисленных порядков отклонения...",
    "sim_result": "b = {b:8.5f} rs | Исход: {status:<22} | r_min = {r_min:.4f} rs",
    "sim_error": "b = {b:8.5f} rs | Исход: Ошибка ({err}) — луч пропущен",
    "loop_result": "{label:<30} | b = {b:8.6f} rs | Выходной phi = {phi_exit:5.2f} π",
    "calc_done": "Расчет завершен за {time:.2f} сек.",
    "beam_formed": "Сформирован симметричный пучок из {count} лучей.\n",
    "input_created": "Входной JSON сохранен: {path}",
    "input_loaded": "Входной JSON загружен: {path} (лучей: {count})",
    "output_saved": "Координаты по времени сохранены в JSON: {path}",
    "output_loaded": "Координаты загружены из JSON: {path} (лучей: {count})",
    "save_pic": "Статичный график сохранен: {path}",
    "save_vid": "MP4-анимация сохранена: {path} ({time:.2f} сек)",
    "save_gif": "GIF-анимация сохранена: {path}",
    "err_save_mp4": "Предупреждение MP4: {err}. Переключение на GIF...",
    "study_rs_start": "Моделирование для радиуса Шварцшильда rs = {rs:.1f}...",
    "err_invalid_params": "Некорректные параметры симуляции: r_s={rs}, b={b}, phi_0={phi_0}.",
    "err_u_neg": "Численная нестабильность: координата u = 1/r стала неположительной!",
    "err_invalid_ray": "Недопустимый тип луча: '{ray_type}'. Допустимые значения: {allowed}",
    "err_invalid_traj_item": "Некорректный формат элемента траектории: {item_type}.",
    "err_no_data_anim": "Нет данных траекторий для анимации. Сначала вызовите plot_trajectories().",
    "err_ffmpeg": "Утилита FFmpeg не найдена в системе.",
    "err_anim_format": "Неподдерживаемый формат анимации: '{ext}'. Используйте .mp4 или .gif.",
    "err_file_not_found": "JSON-файл не найден: {path}",
    "err_json_format": "Ошибка структуры JSON в файле {path}: {details}",
}
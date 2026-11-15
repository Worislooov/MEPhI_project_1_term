"""Модуль численного моделирования траектории фотона в метрике Шварцшильда."""

from typing import List, Tuple, Optional
from scipy.integrate import solve_ivp
import numpy as np

from config import (
    TEXT_CONFIG,
    MSG_CONFIG,
    SimulationParameterError,
    NegativeRadialCoordError,
)


class PhotonSimulation:
    """Класс для численного расчета траектории фотона вблизи черной дыры.

    Attributes:
        r_s (float): Радиус Шварцшильда черной дыры.
        b (float): Прицельный параметр фотона.
        phi_0 (float): Начальный азимутальный угол (рад).
        phi_max (float): Максимальный предел интегрирования по углу (рад).
        u (Optional[np.ndarray]): Массив значений обратной радиальной координаты 1/r.
        phi (Optional[np.ndarray]): Массив значений угла phi.
        r (Optional[np.ndarray]): Массив радиальных расстояний до центра черной дыры.
        x (Optional[np.ndarray]): Массив декартовых координат X.
        y (Optional[np.ndarray]): Массив декартовых координат Y.
        status (str): Текстовый статус завершения траектории.
        r_min (Optional[float]): Минимальное расстояние сближения с центром.
    """

    def __init__(
        self,
        r_s: float = 1.0,
        b: float = 5.0,
        phi_0: float = 1e-3,
        phi_max: float = 8.0 * np.pi
    ) -> None:
        """Инициализирует начальные параметры симуляции фотона.

        Args:
            r_s (float, optional): Радиус Шварцшильда (> 0). По умолчанию 1.0.
            b (float, optional): Прицельный параметр фотона (> 0). По умолчанию 5.0.
            phi_0 (float, optional): Начальный угол в интервале (0, pi). По умолчанию 1e-3.
            phi_max (float, optional): Максимальный угол интегрирования. По умолчанию 8 * pi.

        Raises:
            SimulationParameterError: Если входные физические параметры некорректны.
        """
        if r_s <= 0 or b <= 0 or not (0 < phi_0 < np.pi):
            raise SimulationParameterError(
                MSG_CONFIG["err_invalid_params"].format(rs=r_s, b=b, phi_0=phi_0)
            )

        self.r_s: float = float(r_s)
        self.b: float = float(b)
        self.phi_0: float = float(phi_0)
        self.phi_max: float = float(phi_max)

        self.u: Optional[np.ndarray] = None
        self.phi: Optional[np.ndarray] = None
        self.r: Optional[np.ndarray] = None
        self.x: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None

        self.status: str = TEXT_CONFIG["stat_init"]
        self.r_min: Optional[float] = None

    def _ode_systemus(self, phi: float, state: List[float]) -> List[float]:
        """Определяет правую часть системы ОДУ для релятивистского уравнения Бинэ.

        Args:
            phi (float): Текущий полярный угол (независимая переменная).
            state (List[float]): Вектор состояния [u, du/dphi].

        Returns:
            List[float]: Вектор производных [du/dphi, d^2u/dphi^2].
        """
        u, du_dphi = state
        d2u_dphi2 = 1.5 * self.r_s * (u ** 2) - u
        return [du_dphi, d2u_dphi2]

    def _event_horizont(self, phi: float, state: List[float]) -> float:
        """Функция-событие: фиксация пересечения фотоном горизонта событий (r = r_s).

        Args:
            phi (float): Текущий полярный угол.
            state (List[float]): Вектор состояния [u, du/dphi].

        Returns:
            float: Разность (1 / r_s) - u. Обращается в 0 на горизонте событий.
        """
        u = state[0]
        return (1.0 / self.r_s) - u

    _event_horizont.terminal = True
    _event_horizont.direction = -1

    def _event_esc(self, phi: float, state: List[float]) -> float:
        """Функция-событие: уход фотона на большое расстояние от черной дыры.

        Args:
            phi (float): Текущий полярный угол.
            state (List[float]): Вектор состояния [u, du/dphi].

        Returns:
            float: Разность текущего u и половины начального u_0.
        """
        u = state[0]
        initial_u = np.sin(self.phi_0) / self.b
        return u - initial_u * 0.5

    _event_esc.terminal = True
    _event_esc.direction = -1

    def run(
        self,
        rtol: float = 1e-8,
        atol: float = 1e-10,
        max_step: float = 0.05
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Запускает численное интегрирование траектории методом Рунге-Кутты RK45.

        Args:
            rtol (float, optional): Относительная точность интегрирования. По умолчанию 1e-8.
            atol (float, optional): Абсолютная точность интегрирования. По умолчанию 1e-10.
            max_step (float, optional): Максимальный шаг по углу phi. По умолчанию 0.05.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                Кортеж рассчитанных массивов (phi, u, r, x, y).

        Raises:
            NegativeRadialCoordError: Если в ходе интегрирования координата u <= 0.
        """
        u_0 = np.sin(self.phi_0) / self.b
        du_dphi_0 = np.cos(self.phi_0) / self.b
        initial_state = [u_0, du_dphi_0]

        sol = solve_ivp(
            fun=self._ode_systemus,
            t_span=(self.phi_0, self.phi_max),
            y0=initial_state,
            method="RK45",
            events=[self._event_horizont, self._event_esc],
            rtol=rtol,
            atol=atol,
            max_step=max_step
        )

        self.phi = sol.t
        self.u = sol.y[0]

        if not np.all(self.u > 0):
            raise NegativeRadialCoordError(MSG_CONFIG["err_u_neg"])

        self.r = 1.0 / self.u
        self.x = self.r * np.cos(self.phi)
        self.y = self.r * np.sin(self.phi)
        self.r_min = float(np.min(self.r))

        if len(sol.t_events[0]) > 0:
            self.status = TEXT_CONFIG["stat_capture"]
        elif len(sol.t_events[1]) > 0 or self.phi[-1] >= self.phi_max:
            self.status = TEXT_CONFIG["stat_far"]
        else:
            self.status = TEXT_CONFIG["stat_escape"]

        return self.phi, self.u, self.r, self.x, self.y
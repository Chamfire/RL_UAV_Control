"""Utilidades compartidas por los controladores clásicos (geométrico, PID en cascada, ...).

Todos los baselines usan:
  - la misma matriz de asignación que la física de env.py,
  - la misma asignación con prioridades (empuje > roll/pitch > yaw) respetando los
    límites reales de los rotores,
  - la misma referencia de yaw.
Así la comparación con PPO es justa y las diferencias se deben solo a la ley de control.
"""

import math
import torch
import isaaclab.utils.math as math_utils


# --------------------------------------------------------------------------------------
# Geometría y coeficientes (idénticos a env.py)
# --------------------------------------------------------------------------------------
ROTOR_X = [0.5, 0.5, -2.5, -2.5]
ROTOR_Y = [1.95, -1.95, 1.55, -1.55]
KFT = [4.6544, 4.6544, 0.9309, 0.9309]
# Signos de MDR[:, 2] en process_actions: NE - NW - SE + SW
KMDR = [-5.9683, 5.9683, 1.4921, -1.4921]
THRUST_CLAMP_N = 14000.0          # clamp por rotor en env.py (thrust_z)
INERTIA_DIAG = [2080.01, 7590.91, 7417.58]


def nominal_mass(env) -> torch.Tensor:
    """Masa nominal (sin aleatorizar) leída del USD, por entorno. Forma (N, 1)."""
    asset = env.scene["aerotaxi"]
    return asset.data.default_mass.sum(dim=1, keepdim=True).to(env.device)


def wrap_to_pi(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def just_reset_mask(env) -> torch.Tensor:
    """True en los entornos que acaban de reiniciarse (para resetear integradores)."""
    return env.episode_length_buf == 0


# --------------------------------------------------------------------------------------
# Asignación de rotores con prioridades
# --------------------------------------------------------------------------------------
class RotorAllocator:
    """wrench = [T, tau_x, tau_y, tau_z] (cuerpo)  ->  acciones en [-1, 1].

    Prioridades: el empuje se asigna primero, después roll/pitch y por último yaw, cada
    uno escalado para no salir de los límites de los rotores. Es lo habitual en
    autopilotos reales (p. ej. PX4) y evita que una demanda grande de yaw deje sin empuje
    a un rotor y provoque la pérdida de actitud.
    """

    def __init__(self, env):
        dev = env.device
        x = torch.tensor(ROTOR_X, device=dev)
        y = torch.tensor(ROTOR_Y, device=dev)
        self.kFT = torch.tensor(KFT, device=dev)
        kMDR = torch.tensor(KMDR, device=dev)
        A = torch.stack([self.kFT, y * self.kFT, -x * self.kFT, kMDR], dim=0)  # (4, 4)
        self.A_inv = torch.linalg.inv(A)

        term = env.action_manager.get_term("rotors_vel")
        self.omega_hover = term.omega_hover            # (N, 4)
        self.thrust_scale = term.thrust_scale          # acción en [-1,1] -> omega_h*(1 +- s)
        s = self.thrust_scale
        self.u_lo = (self.omega_hover * (1.0 - s)) ** 2
        self.u_hi = torch.minimum((self.omega_hover * (1.0 + s)) ** 2,
                                  (THRUST_CLAMP_N / self.kFT).expand_as(self.omega_hover))

    @staticmethod
    def _max_scale(base, delta, lo, hi, eps=1e-9):
        """Mayor k en [0,1] tal que lo <= base + k*delta <= hi en todos los rotores."""
        safe = torch.where(delta.abs() > eps, delta, torch.ones_like(delta))
        k = torch.full_like(delta, float("inf"))
        k = torch.where(delta > eps, (hi - base) / safe, k)
        k = torch.where(delta < -eps, (lo - base) / safe, k)
        return k.min(dim=-1, keepdim=True).values.clamp(0.0, 1.0)

    def __call__(self, wrench: torch.Tensor) -> torch.Tensor:
        T, tau_rp, tau_y = wrench[:, 0:1], wrench[:, 1:3], wrench[:, 3:4]
        u_T = T * self.A_inv[:, 0]                       # (N, 4)
        u_rp = tau_rp @ self.A_inv[:, 1:3].T             # (N, 4)
        u_y = tau_y * self.A_inv[:, 3]                   # (N, 4)

        u = u_T.clamp(self.u_lo, self.u_hi)
        u = u + self._max_scale(u, u_rp, self.u_lo, self.u_hi) * u_rp
        u = u + self._max_scale(u, u_y, self.u_lo, self.u_hi) * u_y
        u = u.clamp(self.u_lo, self.u_hi)

        omega = torch.sqrt(u)
        actions = (omega / self.omega_hover - 1.0) / self.thrust_scale
        return actions.clamp(-1.0, 1.0)


# --------------------------------------------------------------------------------------
# Referencia de yaw
# --------------------------------------------------------------------------------------
class YawReference:
    """Yaw alineado con la velocidad del objetivo, como en la recompensa de PPO.

    - Por debajo de `v_min` (m/s) mantiene el último yaw válido: atan2 de una velocidad
      casi nula salta de forma arbitraria.
    - Limita la velocidad de cambio a `rate_max` (rad/s) para no pedir giros instantáneos.
    """

    def __init__(self, env, v_min: float = 1.0, rate_max: float = 0.3):
        self.dt = env.step_dt
        self.v_min, self.rate_max = v_min, rate_max
        self.ref = torch.zeros(env.num_envs, device=env.device)

    def __call__(self, env, target_vel_w: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        reset = just_reset_mask(env)
        self.ref = torch.where(reset, yaw, self.ref)

        v_xy = target_vel_w[:, :2]
        raw = torch.atan2(v_xy[:, 1], v_xy[:, 0])
        valid = v_xy.norm(dim=-1) > self.v_min
        step = wrap_to_pi(raw - self.ref).clamp(-self.rate_max * self.dt, self.rate_max * self.dt)
        self.ref = wrap_to_pi(torch.where(valid, self.ref + step, self.ref))
        return self.ref


def current_yaw(quat_w: torch.Tensor) -> torch.Tensor:
    _, _, yaw = math_utils.euler_xyz_from_quat(quat_w)
    return wrap_to_pi(yaw)

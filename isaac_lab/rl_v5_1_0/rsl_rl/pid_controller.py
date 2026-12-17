import os
import json
import torch
import isaaclab.utils.math as math_utils

from baseline_utils import (INERTIA_DIAG, RotorAllocator, YawReference, just_reset_mask,
                            nominal_mass, wrap_to_pi)


class CascadedPIDController:
    """PID en cascada con la estructura de PX4:

        posición (P) -> velocidad (PI + feedforward) -> ángulos (P) -> velocidades angulares (PI)

    Es la arquitectura "clásica" a la que se refiere la introducción (lazo externo de
    posición, lazo interno de actitud). Usa la misma asignación con prioridades y la
    misma referencia de yaw que el controlador geométrico.
    """

    def __init__(self, env):
        dev = env.device
        self.device, self.dt, self.g = dev, env.step_dt, 9.81
        self.mass = nominal_mass(env)                                       # (N, 1)
        self.inertia = torch.tensor(INERTIA_DIAG, device=dev)

        # Lazo de posición / velocidad (mundo)
        self.kp_pos = torch.tensor([1.0, 1.0, 1.5], device=dev)
        self.kp_vel = torch.tensor([1.8, 1.8, 2.5], device=dev)
        self.ki_vel = torch.tensor([0.3, 0.3, 0.6], device=dev)
        self.i_vel_max = 3.0                                                # m/s^2 aportados por el integrador
        self.max_tilt = 0.5                                                 # rad (~29 grados, como el geométrico)

        # Lazo de actitud (P) y de velocidad angular (PI)
        self.k_att = torch.tensor([2.5, 2.5, 1.5], device=dev)              # (rad/s) / rad
        self.rate_max = torch.tensor([0.8, 0.8, 0.3], device=dev)           # rad/s
        self.kp_rate = torch.tensor([3.5, 3.5, 2.0], device=dev)
        self.ki_rate = torch.tensor([0.5, 0.5, 0.2], device=dev)
        self.i_rate_max = 0.5                                               # rad/s^2

        # Sobrescritura de ganancias para la búsqueda aleatoria (variable de entorno PID_GAINS, JSON)
        overrides = os.environ.get("PID_GAINS")
        if overrides:
            for k, v in json.loads(overrides).items():
                setattr(self, k, torch.tensor(v, device=dev, dtype=torch.float32))
            print(f"[PID-GAINS] {overrides}", flush=True)

        # Feedforward de aceleración de referencia
        self.prev_vref = None
        self.a_ff_max = 5.0                                                 # m/s^2

        n = env.num_envs
        self.i_vel = torch.zeros(n, 3, device=dev)
        self.i_rate = torch.zeros(n, 3, device=dev)

        self.alloc = RotorAllocator(env)
        self.yaw_ref = YawReference(env)

    def _reference_acceleration(self, env, v_ref: torch.Tensor) -> torch.Tensor:
        """Aceleración de referencia por diferencias finitas de la velocidad de referencia."""
        if self.prev_vref is None:
            a_ref = torch.zeros_like(v_ref)
        else:
            a_ref = (v_ref - self.prev_vref) / self.dt
        a_ref[env.episode_length_buf <= 1] = 0.0          # primeros pasos de cada episodio
        n = a_ref.norm(dim=-1, keepdim=True)
        a_ref = a_ref * torch.clamp(self.a_ff_max / (n + 1e-6), max=1.0)
        self.prev_vref = v_ref.clone()
        return a_ref

    def compute_actions(self, env) -> torch.Tensor:
        asset = env.scene["aerotaxi"]
        cmd = env.command_manager.get_term("vel_command")

        reset = just_reset_mask(env).unsqueeze(-1)
        self.i_vel = torch.where(reset, torch.zeros_like(self.i_vel), self.i_vel)
        self.i_rate = torch.where(reset, torch.zeros_like(self.i_rate), self.i_rate)

        pos = asset.data.root_com_pos_w - env.scene.env_origins
        vel = asset.data.root_com_lin_vel_w
        quat = asset.data.root_com_quat_w
        omega_b = asset.data.root_com_ang_vel_b
        roll, pitch, yaw = (wrap_to_pi(a) for a in math_utils.euler_xyz_from_quat(quat))

        # 1. Posición (P) -> consigna de velocidad, con feedforward de la referencia
        v_sp = cmd.target_vel + self.kp_pos * (cmd.target_pos - pos)

        # 2. Velocidad (PI) -> aceleración deseada (mundo)
        e_v = v_sp - vel
        self.i_vel = (self.i_vel + self.ki_vel * e_v * self.dt).clamp(-self.i_vel_max, self.i_vel_max)
        a = self.kp_vel * e_v + self.i_vel + self._reference_acceleration(env, cmd.target_vel)

        a_max_xy = self.g * torch.tan(torch.tensor(self.max_tilt, device=self.device))
        a_xy = a[:, :2]
        a_xy = a_xy * torch.clamp(a_max_xy / a_xy.norm(dim=-1, keepdim=True).clamp(min=1e-6), max=1.0)
        a_z = a[:, 2:3].clamp(min=-0.8 * self.g)

        # 3. Aceleración -> ángulos deseados (convención XYZ extrínseca de Isaac Lab, z arriba)
        psi_des = self.yaw_ref(env, cmd.target_vel, yaw)
        c, s = torch.cos(yaw), torch.sin(yaw)
        ax_h = c * a_xy[:, 0] + s * a_xy[:, 1]          # ejes con el yaw actual
        ay_h = -s * a_xy[:, 0] + c * a_xy[:, 1]
        h = torch.nn.functional.normalize(torch.stack([ax_h, ay_h, self.g + a_z[:, 0]], dim=-1), dim=-1)
        roll_des = torch.asin((-h[:, 1]).clamp(-1.0, 1.0))
        pitch_des = torch.atan2(h[:, 0], h[:, 2])

        # Empuje: fuerza deseada proyectada sobre el eje z del cuerpo
        F_des = self.mass * torch.cat([a_xy, self.g + a_z], dim=-1)
        b3 = math_utils.matrix_from_quat(quat)[:, :, 2]
        T = (F_des * b3).sum(dim=-1, keepdim=True).clamp(min=0.0)

        # 4. Actitud (P) -> consigna de velocidad angular
        e_att = torch.stack([roll_des - roll, pitch_des - pitch, wrap_to_pi(psi_des - yaw)], dim=-1)
        rate_sp = torch.maximum(torch.minimum(self.k_att * e_att, self.rate_max), -self.rate_max)

        # 5. Velocidad angular (PI) -> momentos
        e_w = rate_sp - omega_b
        self.i_rate = (self.i_rate + self.ki_rate * e_w * self.dt).clamp(-self.i_rate_max, self.i_rate_max)
        tau = self.inertia * (self.kp_rate * e_w + self.i_rate)

        return self.alloc(torch.cat([T, tau], dim=-1))

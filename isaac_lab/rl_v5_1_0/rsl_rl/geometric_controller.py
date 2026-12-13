import torch
import isaaclab.utils.math as math_utils


class GeometricController:
    """Controlador geométrico en cascada (Lee/Mellinger) con asignación asimétrica 5:1."""

    def __init__(self, env):
        self.device = env.device
        self.num_envs = env.num_envs
        self.mass = 2000.0
        self.g = 9.81
        self.inertia = torch.tensor([2080.01, 7590.91, 7417.58], device=self.device)

        # Ganancias PD (valores iniciales razonables para 2000 kg; ajustables en 5 min)
        self.kp_pos = torch.tensor([1.5, 1.5, 2.0], device=self.device)
        self.kd_vel = torch.tensor([2.2, 2.2, 2.8], device=self.device)
        self.kp_att = torch.tensor([8.0, 8.0, 4.0], device=self.device)
        self.kd_ang = torch.tensor([4.5, 4.5, 2.5], device=self.device)

        # Matriz de asignación A (4x4) idéntica a la física de env.py
        x = torch.tensor([0.5, 0.5, -2.5, -2.5], device=self.device)
        y = torch.tensor([1.95, -1.95, 1.55, -1.55], device=self.device)
        kFT = torch.tensor([4.6544, 4.6544, 0.9309, 0.9309], device=self.device)
        # Signos de MDR[:, 2] en process_actions: NE - NW - SE + SW
        kMDR = torch.tensor([-5.9683, 5.9683, 1.4921, -1.4921], device=self.device)

        A = torch.stack([kFT, y * kFT, -x * kFT, kMDR], dim=0)  # (4, 4)
        self.A_inv = torch.linalg.inv(A)

        action_term = env.action_manager.get_term("rotors_vel")
        self.omega_hover = action_term.omega_hover
        self.thrust_scale = action_term.thrust_scale

    def compute_actions(self, env) -> torch.Tensor:
        asset = env.scene["aerotaxi"]
        cmd = env.command_manager.get_term("vel_command")

        # 1. Estado actual y referencia
        pos = asset.data.root_com_pos_w - env.scene.env_origins
        vel = asset.data.root_com_lin_vel_w
        quat = asset.data.root_com_quat_w
        ang_vel = asset.data.root_com_ang_vel_b

        e_pos = cmd.target_pos - pos
        e_vel = cmd.target_vel - vel

        # 2. Bucle de posición -> Fuerza deseada en mundo
        a_des = self.kp_pos * e_pos + self.kd_vel * e_vel
        a_des[:, 2] += self.g
        F_des = self.mass * a_des

        # Limitar inclinación deseada (~45 deg) para evitar bad_attitude
        f_xy = torch.norm(F_des[:, :2], dim=-1, keepdim=True).clamp(min=1e-6)
        f_z = F_des[:, 2:3].clamp(min=0.2 * self.mass * self.g)
        max_xy = f_z * 0.55  # Limita la inclinación deseada a ~29° en lugar de 45°
        F_des = torch.cat([F_des[:, :2] * torch.clamp(max_xy / f_xy, max=1.0), f_z], dim=-1)

        # 3. Matriz de rotación actual y deseada (SO(3))
        R = math_utils.matrix_from_quat(quat)  # (N, 3, 3)
        b3_des = torch.nn.functional.normalize(F_des, dim=-1)

        # Yaw deseado alineado con la velocidad del objetivo
        tgt_yaw = torch.atan2(cmd.target_vel[:, 1], cmd.target_vel[:, 0])
        b1_c = torch.stack([torch.cos(tgt_yaw), torch.sin(tgt_yaw), torch.zeros_like(tgt_yaw)], dim=-1)
        b2_des = torch.nn.functional.normalize(torch.cross(b3_des, b1_c, dim=-1), dim=-1)
        b1_des = torch.cross(b2_des, b3_des, dim=-1)
        R_des = torch.stack([b1_des, b2_des, b3_des], dim=-1)

        # Error de actitud en SO(3): 0.5 * vee(R_des^T R - R^T R_des)
        err_mat = 0.5 * (torch.bmm(R_des.transpose(1, 2), R) - torch.bmm(R.transpose(1, 2), R_des))
        e_R = torch.stack([err_mat[:, 2, 1], err_mat[:, 0, 2], err_mat[:, 1, 0]], dim=-1)

        # 4. Bucle de actitud -> Empuje total y momentos
        T_des = (F_des * R[:, :, 2]).sum(dim=-1, keepdim=True).clamp(min=0.0)
        tau_des = self.inertia * (-self.kp_att * e_R - self.kd_ang * ang_vel)

        # 5. Asignación de rotores y conversión al espacio de acciones [-1, 1]
        wrench = torch.cat([T_des, tau_des], dim=-1)  # (N, 4)
        u = torch.matmul(wrench, self.A_inv.T).clamp(min=0.0)
        omega_cmd = torch.sqrt(u)

        actions = (omega_cmd / self.omega_hover - 1.0) / self.thrust_scale
        return torch.clamp(actions, -1.0, 1.0)
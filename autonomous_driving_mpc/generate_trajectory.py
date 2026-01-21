import os
# 设置环境变量解决OpenMP冲突问题
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from pathlib import Path
import matplotlib
# 使用非交互式后端，避免显示问题
matplotlib.use('Agg')

# 导入自行车模型
import sys
sys.path.insert(0, r"C:\Users\huangjiangyu\Desktop\pypose\pypose")
import pypose as pp
import pypose.module.bicycle_model as bike_model
BicycleModel = bike_model.BicycleModel
LearnableBicycleModel = bike_model.LearnableBicycleModel
ApolloVehicleDynamics = bike_model.ApolloVehicleDynamics


@dataclass
class MPCConfig:
    """MPC控制器配置，支持Apollo controller_conf.pb参数"""
    # 预测时域
    T: int = 10
    # 时间步长，对应Apollo的ts，与生成数据的dt匹配
    dt: float = 0.1
    # 最大迭代次数，对应Apollo的max_iteration
    max_iterations: int = 15  # 增加迭代次数，让优化更充分
    # Apollo扩展参数
    control_horizon: int = 2
    steering_weight: float = 1.0
    acceleration_weight: float = 0.1
    
    # 初始状态权重，对应Apollo的matrix_q
    state_weights: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    # 初始控制权重，对应Apollo的matrix_r
    control_weights: List[float] = field(default_factory=lambda: [0.1, 0.1])
    # 状态维度（固定为6，误差状态）
    n_states: int = 6
    
    # ====== Apollo controller_conf.pb参数 ======
    # 车辆动力学参数
    ts: float = 0.01              # 控制周期
    cf: float = 155494.663         # 前轮胎刚度
    cr: float = 155494.663         # 后轮胎刚度
    mass_fl: float = 643.5           # 前左车轮质量
    mass_fr: float = 643.5           # 前右车轮质量
    mass_rl: float = 643.5           # 后左车轮质量
    mass_rr: float = 643.5           # 后右车轮质量
    eps: float = 0.01              # 数值稳定性参数
    
    # 滤波器参数
    cutoff_freq: float = 10        # 截止频率
    mean_filter_window_size: int = 10  # 均值滤波器窗口大小
    
    # 约束参数
    max_lateral_acceleration: float = 5.0  # 最大横向加速度
    standstill_acceleration: float = -0.3  # 静止加速度
    brake_minimum_action: float = 0.0      # 最小制动动作
    throttle_minimum_action: float = 0.0    # 最小油门动作
    
    # 车辆物理参数（计算值）
    wheelbase: float = 2.948
    mass: float = 2574.0  # 默认为四个车轮质量之和
    front_tire_stiffness: float = 155494.663
    rear_tire_stiffness: float = 155494.663
    center_of_mass_front: float = 1.2
    center_of_mass_rear: float = 1.3
    inertia: float = 2500.0
    max_steering: float = 9.42  # 最大转向角（弧度）
    steer_ratio: float = 1.0  # 转向比（已移除实际使用，保持为1.0）
    max_acceleration: float = 1.5  # 最大纵向加速度
    max_deceleration: float = -3.5  # 最大纵向减速度
    # 增益调度（预留）
    lat_err_gain_scheduler: List[Dict[str, float]] = field(default_factory=list)
    heading_err_gain_scheduler: List[Dict[str, float]] = field(default_factory=list)
    
    # 兼容旧字段名
    @property
    def n_preview(self):
        return self.T
    
    @property
    def n_controls(self):
        return 2  # 控制输入：加速度和转向角
    
    @property
    def u_min(self):
        return [self.max_deceleration, -self.max_steering]
    
    @property
    def u_max(self):
        return [self.max_acceleration, self.max_steering]


class AutonomousDrivingMPC(nn.Module):
    """
    自动驾驶MPC控制器
    """
    
    def __init__(self, config: MPCConfig, model_type: str = 'bicycle'):
        super().__init__()
        self.config = config
        self.model_type = model_type
        
        # 初始化车辆动力学模型
        if model_type == 'bicycle':
            self.system = BicycleModel(
                wheelbase=config.wheelbase,
                dt=config.dt
            )
        elif model_type == 'apollo':
            self.system = ApolloVehicleDynamics(
                wheelbase=config.wheelbase,
                dt=config.dt,
                max_steering=config.max_steering,
                learn_params=False
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def forward(self, x: torch.Tensor, ref_trajectory: torch.Tensor):
        """
        实现真正的MPC轨迹跟踪控制（确保轨迹收敛）
        使用PyTorch自动微分替代数值梯度，实现向量化操作
        
        Args:
            x: 当前状态 [n_states]
            ref_trajectory: 参考轨迹 [1, n_preview+1, n_states]
        
        Returns:
            x_pred: 预测轨迹 [1, n_preview+1, n_states]
            u_pred: 预测控制序列 [1, n_preview, n_controls]
            cost: 预测轨迹成本
        """
        # 确定实际状态维度
        actual_n_states = x.shape[0]
        n_controls = self.config.n_controls
        # 动态调整预测时域以匹配参考轨迹长度
        ref_traj_len = ref_trajectory.shape[1]
        n_preview = min(self.config.T, ref_traj_len - 1)
        
        # 调试信息
        # print(f"Debug: ref_trajectory shape = {ref_trajectory.shape}, n_preview = {n_preview}")
        
        # 使用配置中的权重，对应Apollo controller_conf.pb.txt
        # 恢复到最初水平，使用配置中的state_weights和control_weights
        Q = torch.diag(torch.tensor(self.config.state_weights))
        R = torch.diag(torch.tensor(self.config.control_weights))
        
        # 初始化控制序列 - 包含完整的控制输入 [acceleration, steering]
        u_opt = torch.zeros(1, n_preview, 2)
        
        # MPC优化循环（使用数值梯度替代自动微分，避免原地修改问题）
        learning_rate = 0.1
        # 使用配置中的迭代次数
        max_iterations = self.config.max_iterations
        
        # 定义成本计算函数
        def compute_cost(u):
            # 计算预测轨迹
            x_pred = torch.zeros(1, n_preview + 1, actual_n_states)
            x_pred[:, 0, :] = x.clone()
            
            for t in range(n_preview):
                current_state = x_pred[:, t, :]
                current_control = u[:, t, :]
                next_state = self.system.state_transition(current_state, current_control)
                
                # 数值稳定性检查
                if torch.isnan(next_state).any() or torch.isinf(next_state).any():
                    next_state = current_state.clone()
                
                x_pred[:, t+1, :] = next_state
            
            # 计算成本函数
            # 1. 计算误差状态（6维：[横向误差, 横向误差变化率, 航向误差, 航向误差变化率, 纵向位置误差, 纵向速度误差]）
            error_states = []
            
            for t in range(n_preview + 1):
                current_state = x_pred[:, t, :]
                ref_state = ref_trajectory[:, t, :]
                
                # 计算基本误差
                lateral_error = current_state[:, 1] - ref_state[:, 1]  # y方向误差
                heading_error = current_state[:, 2] - ref_state[:, 2]  # 航向角误差
                longitudinal_error = current_state[:, 0] - ref_state[:, 0]  # x方向误差
                speed_error = current_state[:, 3] - ref_state[:, 3]  # 速度误差
                
                # 计算误差变化率
                if t == 0:
                    lateral_error_rate = torch.tensor([0.0], device=x.device)
                    heading_error_rate = torch.tensor([0.0], device=x.device)
                else:
                    prev_state = x_pred[:, t-1, :]
                    prev_ref_state = ref_trajectory[:, t-1, :]
                    
                    prev_lateral_error = prev_state[:, 1] - prev_ref_state[:, 1]
                    lateral_error_rate = (lateral_error - prev_lateral_error) / self.config.dt
                    
                    prev_heading_error = prev_state[:, 2] - prev_ref_state[:, 2]
                    heading_error_rate = (heading_error - prev_heading_error) / self.config.dt
                
                # 组装6维误差状态向量
                error_state = torch.cat([
                    lateral_error.unsqueeze(1),
                    lateral_error_rate.unsqueeze(1),
                    heading_error.unsqueeze(1),
                    heading_error_rate.unsqueeze(1),
                    longitudinal_error.unsqueeze(1),
                    speed_error.unsqueeze(1)
                ], dim=1)
                
                error_states.append(error_state)
            
            # 转换为张量 [1, n_preview+1, 6]
            error_states = torch.stack(error_states, dim=1)
            
            # 2. 计算成本（只包含状态成本和控制成本，删除R_diff）
            error_cost = torch.sum(error_states @ Q * error_states)
            control_cost = torch.sum(u @ R * u)
            total_cost = error_cost + control_cost
            
            return total_cost
        
        # 数值梯度计算函数
        def compute_gradient(u, epsilon=1e-6):
            grad = torch.zeros_like(u)
            for i in range(u.shape[1]):
                for j in range(u.shape[2]):
                    # 正向扰动
                    u_plus = u.clone()
                    u_plus[0, i, j] += epsilon
                    cost_plus = compute_cost(u_plus)
                    
                    # 反向扰动
                    u_minus = u.clone()
                    u_minus[0, i, j] -= epsilon
                    cost_minus = compute_cost(u_minus)
                    
                    # 中心差分
                    grad[0, i, j] = (cost_plus - cost_minus) / (2 * epsilon)
            return grad
        
        # MPC优化循环
        for iteration in range(max_iterations):
            # 计算数值梯度
            grad = compute_gradient(u_opt)
            
            # 更新控制序列
            u_opt -= learning_rate * grad
            
            # 确保控制输入在合理范围内
            u_opt[:, :, 0] = torch.clamp(u_opt[:, :, 0], -2.0, 1.0)
            u_opt[:, :, 1] = torch.clamp(u_opt[:, :, 1], -0.5, 0.5)
        
        # 最终控制序列（直接返回优化后的控制序列）
        u = u_opt
        
        # 生成最终的预测轨迹
        with torch.no_grad():
            # 生成最终预测轨迹
            x_pred = torch.zeros(1, n_preview + 1, actual_n_states)
            x_pred[:, 0, :] = x.clone()
            
            for t in range(n_preview):
                next_state = self.system.state_transition(x_pred[:, t, :], u[:, t, :])
                # 使用clone避免inplace操作
                x_pred[:, t+1, :] = next_state.clone()
            
            # 计算最终成本 - 使用6维误差状态
            # 1. 计算误差状态
            final_error_states = torch.zeros(1, n_preview + 1, 6, device=x.device)
            
            for t in range(n_preview + 1):
                current_state = x_pred[:, t, :]
                ref_state = ref_trajectory[:, t, :]
                
                # 计算基本误差
                lateral_error = current_state[:, 1] - ref_state[:, 1]  # y方向误差
                heading_error = current_state[:, 2] - ref_state[:, 2]  # 航向角误差
                longitudinal_error = current_state[:, 0] - ref_state[:, 0]  # x方向误差
                speed_error = current_state[:, 3] - ref_state[:, 3]  # 速度误差
                
                # 计算误差变化率
                if t == 0:
                    lateral_error_rate = torch.tensor([0.0], device=x.device)
                    heading_error_rate = torch.tensor([0.0], device=x.device)
                else:
                    prev_state = x_pred[:, t-1, :]
                    prev_ref_state = ref_trajectory[:, t-1, :]
                    
                    prev_lateral_error = prev_state[:, 1] - prev_ref_state[:, 1]
                    lateral_error_rate = (lateral_error - prev_lateral_error) / self.config.dt
                    
                    prev_heading_error = prev_state[:, 2] - prev_ref_state[:, 2]
                    heading_error_rate = (heading_error - prev_heading_error) / self.config.dt
                
                # 填充误差状态向量
                final_error_states[0, t, 0] = lateral_error
                final_error_states[0, t, 1] = lateral_error_rate
                final_error_states[0, t, 2] = heading_error
                final_error_states[0, t, 3] = heading_error_rate
                final_error_states[0, t, 4] = longitudinal_error
                final_error_states[0, t, 5] = speed_error
            
            # 2. 计算成本
            error_cost = torch.sum(final_error_states @ Q * final_error_states)
            control_cost = torch.sum(u @ R * u)
            
            # 只包含状态成本和控制成本，删除控制变化率成本
            final_cost = error_cost + control_cost
        
        return x_pred, u, final_cost


def generate_synthetic_data(n_samples: int = 1,
                            T: int = 100,  # 100个时间步
                            dt: float = 0.1,  # 每步0.1s
                            model_type: str = 'bicycle',  # 使用bicycle模型（绝对状态）
                            use_error_state: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r'''
    生成合成训练数据（使用MPC仿真控车）

    Args:
        n_samples: 样本数量
        T: 轨迹长度
        dt: 时间步长
        model_type: 模型类型 ('bicycle' 或 'apollo')
        use_error_state: 是否返回误差状态数据

    Returns:
        trajectories: 轨迹数据 [N, T+1, n_state] 或 [N, T+1, 6]（误差状态）
        controls: 控制数据 [N, T, 2]
        ref_trajectories: 参考轨迹数据 [N, T+1, n_state]（仅当use_error_state=True时返回）
    '''
    trajectories = []
    controls = []
    ref_trajectories = []
    
    # 根据模型类型确定状态维度
    n_state_abs = 6 if model_type == 'apollo' else 5
    n_state_error = 6  # 误差状态始终为6维

    for _ in range(n_samples):
        # 生成参考轨迹（正弦曲线轨迹）
        ref_trajectory = []
        ref_velocity = 1.0  # 参考速度
        amplitude = 0.5  # 正弦曲线振幅（米）
        frequency = 0.5  # 正弦曲线频率，调整为合适的值
        
        # 生成固定100个时间步的参考轨迹
        for t in range(T + 1):
            # 计算参考位置
            ref_x = ref_velocity * dt * t  # 纵向位置线性增加
            ref_x_tensor = torch.tensor(ref_x)  # 转换为Tensor
            ref_y = amplitude * torch.sin(frequency * ref_x_tensor)  # 横向位置为正弦曲线
            
            # 计算参考航向角（正弦曲线的切线方向）
            dy_dx = amplitude * frequency * torch.cos(frequency * ref_x_tensor)
            ref_theta = torch.atan(dy_dx).item()  # 航向角为切线方向
            
            if model_type == 'apollo':
                # Apollo模型参考状态: [x, y, theta, velocity, steering_angle, yaw_rate]
                ref_state = torch.tensor([ref_x, ref_y, ref_theta, ref_velocity, 0.0, 0.0])
            else:
                # 自行车模型参考状态: [x, y, theta, velocity, steering_angle]
                ref_state = torch.tensor([ref_x, ref_y, ref_theta, ref_velocity, 0.0])
            ref_trajectory.append(ref_state)
        ref_trajectory = torch.stack(ref_trajectory)
        
        # 生成实际轨迹
        # 先获取参考轨迹的第一个状态作为基准
        ref_initial = ref_trajectory[0]
        
        if model_type == 'apollo':
            # Apollo模型初始状态（误差状态）：[横向误差, 横向误差变化速率, 航向角误差, 航向角误差变化率, 纵向位置误差, 纵向速度误差]
            # 设置初始绝对状态用于轨迹生成（仅用于可视化）
            x = torch.zeros(n_state_abs)  # 使用零初始化
            x[0] = ref_initial[0].item() + torch.randn(1).item() * 0.1  # x位置接近参考轨迹
            x[1] = ref_initial[1].item() + torch.randn(1).item() * 0.2  # y位置接近参考轨迹
            x[2] = ref_initial[2].item() + torch.randn(1).item() * 0.05  # 航向角接近参考轨迹（正向）
            x[3] = ref_initial[3].item() + torch.randn(1).item() * 0.1  # 速度接近参考速度
            x[4] = 0.0  # 转向角
            x[5] = 0.0  # 横摆角速度
        else:
            # 自行车模型初始状态: [x, y, theta, velocity, steering_angle]
            # 从参考轨迹的初始状态开始，航向角正确指向正方向
            x = torch.zeros(n_state_abs)  # 使用零初始化
            x[0] = ref_initial[0].item() + torch.randn(1).item() * 0.1  # x位置接近参考轨迹起点
            x[1] = ref_initial[1].item() + torch.randn(1).item() * 0.2  # y位置接近参考轨迹
            x[2] = ref_initial[2].item() + torch.randn(1).item() * 0.05  # 航向角接近参考轨迹（正向）
            x[3] = ref_initial[3].item() + torch.randn(1).item() * 0.1  # 速度接近参考速度
            x[4] = torch.randn(1).item() * 0.05  # 随机初始转向角（较小）

        trajectory = [x.clone()]
        control_sequence = []

        # 创建MPC控制器，使用初始MPC参数（仅负责横向控制）
        mpc_config = MPCConfig()
        mpc = AutonomousDrivingMPC(mpc_config, model_type=model_type)
        

        # 保存预测时域长度，用于参考轨迹裁剪
        prediction_horizon = mpc.config.T

        # 生成固定100个时间步的实际轨迹
        for t in range(T):
            # 使用MPC生成完整的控制输入
            current_state = x.clone()
            ref_state = ref_trajectory[t]
            
            # 生成当前时间步的局部参考轨迹（预测时域）
            local_ref_len = min(prediction_horizon + 1, len(ref_trajectory) - t)
            local_ref_trajectory = ref_trajectory[t:t+local_ref_len].unsqueeze(0)
            
            # 调用MPC，传入当前状态和局部参考轨迹
            x_pred, u_pred, _ = mpc.forward(current_state, local_ref_trajectory)
            
            # 直接使用MPC输出的完整控制输入 [acceleration, steering]
            control_tensor = u_pred[0, 0]
            control_sequence.append(control_tensor)

            # 使用与MPC内部相同的车辆动力学模型更新状态，确保一致性
            current_state = x.clone().unsqueeze(0)
            current_control = control_tensor.unsqueeze(0)
            
            # 使用车辆动力学模型的state_transition方法更新状态
            next_state = mpc.system.state_transition(current_state, current_control)
            x = next_state[0].clone()
                
            trajectory.append(x.clone())

        # 堆叠轨迹和控制序列
        trajectory = torch.stack(trajectory)
        control_sequence = torch.stack(control_sequence)
        
        if use_error_state:
            # 计算误差状态
            error_trajectory = []
            for t in range(T + 1):
                current_state = trajectory[t]
                ref_state = ref_trajectory[t]
                
                # 计算横向误差和航向角误差
                lateral_error = current_state[1] - ref_state[1]
                heading_error = current_state[2] - ref_state[2]
                
                # 计算纵向误差和速度误差
                longitudinal_error = current_state[0] - ref_state[0]
                longitudinal_speed_error = current_state[3] - ref_state[3]
                
                # 计算误差变化率
                if t == 0:
                    lateral_error_rate = 0.0
                    heading_error_rate = 0.0
                else:
                    lateral_error_prev = trajectory[t-1][1] - ref_trajectory[t-1][1]
                    lateral_error_rate = (lateral_error - lateral_error_prev) / dt
                    
                    heading_error_prev = trajectory[t-1][2] - ref_trajectory[t-1][2]
                    heading_error_rate = (heading_error - heading_error_prev) / dt
                
                # 组装误差状态向量
                error_state = torch.tensor([
                    lateral_error,
                    lateral_error_rate,
                    heading_error,
                    heading_error_rate,
                    longitudinal_error,
                    longitudinal_speed_error
                ])
                error_trajectory.append(error_state)
            error_trajectory = torch.stack(error_trajectory)
            trajectories.append(error_trajectory)
        else:
            trajectories.append(trajectory)
            
        controls.append(control_sequence)
        ref_trajectories.append(ref_trajectory)

    if use_error_state:
        return torch.stack(trajectories), torch.stack(controls), torch.stack(ref_trajectories)
    else:
        return torch.stack(trajectories), torch.stack(controls), torch.stack(ref_trajectories)


def visualize_trajectories(trajectories: torch.Tensor,
                          num_samples: int = 5,
                          title: str = "Trajectories",
                          save_path: Optional[str] = None,
                          ref_trajectories: Optional[torch.Tensor] = None,
                          is_error_state: bool = False):
    r'''
    可视化轨迹数据

    Args:
        trajectories: 轨迹数据 [N, T+1, 5] 或 [N, T+1, 6]
        num_samples: 要可视化的样本数量
        title: 图标题
        save_path: 保存路径，如果为None则不保存
        ref_trajectories: 参考轨迹数据 [N, T+1, 5] 或 [N, T+1, 6]（可选）
        is_error_state: 是否为误差状态数据（True表示误差状态，False表示绝对状态）
    '''
    plt.figure(figsize=(10, 8))
    
    # 限制显示的样本数量
    num_samples = min(num_samples, trajectories.shape[0])
    
    # 绘制参考轨迹（如果提供且不是误差状态）
    if ref_trajectories is not None and not is_error_state:
        # 只绘制第一条参考轨迹作为代表
        ref_traj = ref_trajectories[0].cpu().numpy()
        plt.plot(ref_traj[:, 0], ref_traj[:, 1], 'k--', linewidth=2, label="Reference Trajectory")
    
    for i in range(num_samples):
        traj = trajectories[i].cpu().numpy()
        
        if is_error_state:
            # 误差状态：绘制横向误差和纵向误差随时间的变化
            time_steps = range(traj.shape[0])
            plt.plot(time_steps, traj[:, 0], label=f"Sample {i+1} - Lateral Error")
            plt.plot(time_steps, traj[:, 4], label=f"Sample {i+1} - Longitudinal Error")
        else:
            # 绝对状态：绘制x-y轨迹        
            plt.scatter(traj[0, 0], traj[0, 1], c='green', marker='s', s=100, label=f"Sample {i+1} - Start" if i == 0 else "")
            plt.scatter(traj[-1, 0], traj[-1, 1], c='red', marker='*', s=100, label=f"Sample {i+1} - End" if i == 0 else "")
            plt.plot(traj[:, 0], traj[:, 1], marker='o', markersize=4, label=f"Sample {i+1} - Trajectory")
    
    if is_error_state:
        plt.xlabel("Time Step")
        plt.ylabel("Error (m)")
    else:
        plt.xlabel("x (m)")
        plt.ylabel("y (m)")
    
    plt.title(title)
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


if __name__ == "__main__":
    import os
    
    # 创建数据保存目录
    data_dir = "/autonomous_driving_mpc/data"
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    
    # 1. 首先生成绝对状态轨迹（包含MPC轨迹跟踪控制）
    print("Generating absolute trajectory data with MPC tracking...")
    # 使用use_error_state=False，生成绝对状态轨迹，这里会调用MPC控制器进行轨迹跟踪
    abs_trajectories, controls, ref_trajectories = generate_synthetic_data(use_error_state=False)
    
    # 2. 从绝对状态轨迹计算误差状态轨迹
    print("Calculating error trajectories from absolute trajectories...")
    n_samples = abs_trajectories.shape[0]
    T = abs_trajectories.shape[1] - 1
    
    error_trajectories = []
    for sample_idx in range(n_samples):
        abs_traj = abs_trajectories[sample_idx]
        ref_traj = ref_trajectories[sample_idx]
        
        error_traj = []
        for t in range(T + 1):
            current_state = abs_traj[t]
            ref_state = ref_traj[t]
            
            # 计算误差状态
            lateral_error = current_state[1] - ref_state[1]
            heading_error = current_state[2] - ref_state[2]
            longitudinal_error = current_state[0] - ref_state[0]
            speed_error = current_state[3] - ref_state[3]
            
            # 计算误差变化率（简化处理）
            if t == 0:
                lateral_error_rate = 0.0
                heading_error_rate = 0.0
            else:
                prev_state = abs_traj[t-1]
                prev_ref_state = ref_traj[t-1]
                
                lateral_error_rate = (lateral_error - (prev_state[1] - prev_ref_state[1])) / 0.1
                heading_error_rate = (heading_error - (prev_state[2] - prev_ref_state[2])) / 0.1
            
            # 组装误差状态向量（Apollo模型格式）
            error_state = torch.tensor([
                lateral_error,
                lateral_error_rate,
                heading_error,
                heading_error_rate,
                longitudinal_error,
                speed_error
            ])
            error_traj.append(error_state)
        
        error_trajectories.append(torch.stack(error_traj))
    
    trajectories = torch.stack(error_trajectories)
    
    print(f"Generated data shapes:")
    print(f"Absolute trajectories: {abs_trajectories.shape}")
    print(f"Error trajectories: {trajectories.shape}")
    print(f"Controls: {controls.shape}")
    print(f"Reference trajectories: {ref_trajectories.shape}")
    
    # 3. 保存轨迹数据到指定目录
    print(f"Saving trajectory data to {data_dir}...")
    save_path = os.path.join(data_dir, "trajectory_data.pt")
    torch.save({
        'trajectories': trajectories,
        'controls': controls,
        'ref_trajectories': ref_trajectories,
        'abs_trajectories': abs_trajectories  # 保存绝对轨迹，便于调试
    }, save_path)
    print(f"Trajectory data saved to: {save_path}")
    
    # 4. 可视化1：参考线轨迹图
    print("Visualizing and saving reference trajectory...")
    ref_traj = ref_trajectories[0].cpu().numpy()
    plt.figure(figsize=(10, 6))
    plt.plot(ref_traj[:, 0], ref_traj[:, 1], 'b-', linewidth=2, label="Reference Trajectory")
    plt.scatter(ref_traj[0, 0], ref_traj[0, 1], c='g', marker='s', s=100, label='Start')
    plt.scatter(ref_traj[-1, 0], ref_traj[-1, 1], c='r', marker='*', s=100, label='End')
    plt.xlabel('x (m)')
    plt.ylabel('y (m)')
    plt.title('Reference Trajectory (Sine Curve)')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.savefig('visulization/reference_trajectory.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. 可视化2：MPC轨迹跟踪结果（实际轨迹 vs 参考轨迹）
    print("Visualizing and saving MPC trajectory tracking results...")
    plt.figure(figsize=(12, 8))
    
    # 绘制参考轨迹
    ref_traj = ref_trajectories[0].cpu().numpy()
    plt.plot(ref_traj[:, 0], ref_traj[:, 1], 'k--', linewidth=3, label="Reference Trajectory (Sine Curve)")
    
    # 绘制MPC生成的实际轨迹
    actual_traj = abs_trajectories[0].cpu().numpy()
    plt.plot(actual_traj[:, 0], actual_traj[:, 1], 'b-', linewidth=2, label="Actual Trajectory (MPC Tracking)")
    
    # 标记起点和终点
    plt.scatter(ref_traj[0, 0], ref_traj[0, 1], c='g', marker='s', s=150, label='Start Point')
    plt.scatter(ref_traj[-1, 0], ref_traj[-1, 1], c='r', marker='*', s=150, label='End Point')
    plt.scatter(actual_traj[-1, 0], actual_traj[-1, 1], c='r', marker='o', s=150, label='Actual End Point')
    
    plt.xlabel('x (m)', fontsize=12)
    plt.ylabel('y (m)', fontsize=12)
    plt.title('MPC Trajectory Tracking Results', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True)
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig('visulization/mpc_trajectory_tracking.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. 可视化3：误差随时间变化
    print("Visualizing and saving error trajectories...")
    visualize_trajectories(trajectories, num_samples=1, title="Error Trajectories Over Time", 
                          save_path="visulization/error_trajectories.png", is_error_state=True)
    
    print("Trajectory generation and visualization completed.")
    print("Images saved as:")
    print("  - visulization/reference_trajectory.png: 参考线轨迹图")
    print("  - visulization/mpc_trajectory_tracking.png: MPC轨迹跟踪结果（实际轨迹 vs 参考轨迹）")
    print("  - visulization/error_trajectories.png: 误差随时间变化图")
    print("MPC轨迹跟踪控制已完成，轨迹数据已保存。")

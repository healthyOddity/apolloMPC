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
import re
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


class ApolloConfigParser:
    r'''
    Apollo配置文件解析器
    支持解析Apollo的controller_conf.pb.txt格式
    '''
    
    @staticmethod
    def parse_controller_conf(conf_path: str) -> Dict[str, any]:
        r'''
        解析Apollo控制器配置文件
        
        Args:
            conf_path: 配置文件路径
            
        Returns:
            解析后的配置字典
        '''
        config = {
            'matrix_q': [],
            'matrix_r': [],
            'lat_err_gain_scheduler': [],
            'heading_err_gain_scheduler': []
        }
        
        try:
            with open(conf_path, 'r') as f:
                lines = f.readlines()
                
            current_scheduler = None
            current_scheduler_type = None
            
            for line in lines:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                # 处理增益调度器开始
                if 'lat_err_gain_scheduler {' in line:
                    current_scheduler_type = 'lat_err_gain_scheduler'
                    continue
                elif 'heading_err_gain_scheduler {' in line:
                    current_scheduler_type = 'heading_err_gain_scheduler'
                    continue
                elif 'scheduler {' in line:
                    current_scheduler = {}
                    continue
                elif '}' in line:
                    if current_scheduler is not None:
                        config[current_scheduler_type].append(current_scheduler)
                        current_scheduler = None
                    continue
                
                # 处理简单键值对
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip()
                    value = value.strip()
                    
                    # 转换数值类型
                    if value.isdigit():
                        value = int(value)
                    elif '.' in value and any(c.isdigit() for c in value):
                        try:
                            value = float(value)
                        except ValueError:
                            pass
                    
                    # 处理重复键
                    if key == 'matrix_q':
                        config['matrix_q'].append(value)
                    elif key == 'matrix_r':
                        config['matrix_r'].append(value)
                    # 处理调度器内部参数
                    elif current_scheduler is not None:
                        current_scheduler[key] = value
                    # 普通键值对
                    else:
                        config[key] = value
                    
        except Exception as e:
            print(f"解析配置文件失败: {e}")
            import traceback
            traceback.print_exc()
        
        return config
    
    @staticmethod
    def to_mpc_config(apollo_config: Dict[str, any]) -> 'MPCConfig':
        r'''
        将Apollo配置转换为MPCConfig对象
        
        Args:
            apollo_config: Apollo配置字典
            
        Returns:
            MPCConfig对象
        '''
        # 计算总质量
        total_mass = sum([
            apollo_config.get('mass_fl', 520),
            apollo_config.get('mass_fr', 520),
            apollo_config.get('mass_rl', 520),
            apollo_config.get('mass_rr', 520)
        ])
        
        # 使用默认值处理可能为空的列表
        matrix_q = apollo_config.get('matrix_q', [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        matrix_r = apollo_config.get('matrix_r', [0.1, 0.1])
        
        return MPCConfig(
            T=10,  # 默认预测时域
            dt=apollo_config.get('ts', 0.1),  # 使用Apollo的ts作为dt
            max_iterations=apollo_config.get('max_iteration', 15),
            control_horizon=2,  # 默认控制时域
            
            # 使用Apollo的matrix_q作为状态权重
            state_weights=matrix_q,
            # 使用Apollo的matrix_r作为控制权重
            control_weights=matrix_r,
            
            # Apollo特有参数
            ts=apollo_config.get('ts', 0.01),
            cf=apollo_config.get('cf', 155494.663),
            cr=apollo_config.get('cr', 155494.663),
            mass_fl=apollo_config.get('mass_fl', 643.5),
            mass_fr=apollo_config.get('mass_fr', 643.5),
            mass_rl=apollo_config.get('mass_rl', 643.5),
            mass_rr=apollo_config.get('mass_rr', 643.5),
            eps=apollo_config.get('eps', 0.01),
            cutoff_freq=apollo_config.get('cutoff_freq', 10),
            mean_filter_window_size=apollo_config.get('mean_filter_window_size', 10),
            max_lateral_acceleration=apollo_config.get('max_lateral_acceleration', 5.0),
            standstill_acceleration=apollo_config.get('standstill_acceleration', -0.3),
            brake_minimum_action=apollo_config.get('brake_minimum_action', 0.0),
            throttle_minimum_action=apollo_config.get('throttle_minimum_action', 0.0),
            max_steering=apollo_config.get('max_steering', 9.42),
            max_acceleration=apollo_config.get('max_acceleration', 1.5),
            max_deceleration=apollo_config.get('max_deceleration', -3.5),
            
            # 计算值
            mass=total_mass,
            front_tire_stiffness=apollo_config.get('cf', 155494.663),
            rear_tire_stiffness=apollo_config.get('cr', 155494.663),
            
            # 增益调度
            lat_err_gain_scheduler=apollo_config.get('lat_err_gain_scheduler', []),
            heading_err_gain_scheduler=apollo_config.get('heading_err_gain_scheduler', [])
        )


@dataclass
class MPCConfig:
    """MPC控制器配置，支持Apollo controller_conf.pb参数"""
    # 预测时域
    T: int = 10
    # 时间步长，对应Apollo的ts
    dt: float = 0.1
    # 最大迭代次数，对应Apollo的max_iteration
    max_iterations: int = 15
    # Apollo扩展参数
    control_horizon: int = 2
    steering_weight: float = 1.0
    acceleration_weight: float = 0.1
    
    # 初始状态权重，对应Apollo的matrix_q
    state_weights: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    # 初始控制权重，对应Apollo的matrix_r
    control_weights: List[float] = field(default_factory=lambda: [0.1, 0.1])
    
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
    max_acceleration: float = 1.5  # 最大纵向加速度
    max_deceleration: float = -3.5  # 最大纵向减速度
    # 增益调度（预留）
    lat_err_gain_scheduler: List[Dict[str, float]] = field(default_factory=list)
    heading_err_gain_scheduler: List[Dict[str, float]] = field(default_factory=list)


@dataclass
class TrainingConfig:
    """训练配置"""
    # 学习率 - 增大学习率以加快收敛
    learning_rate: float = 1e-3
    # 训练轮数
    epochs: int = 100
    # 批次大小
    batch_size: int = 32
    # 训练数据路径
    data_path: str = "./data/trajectory_data.npz"
    # 模型保存路径
    save_path: str = "./checkpoints/"
    # 打印频率
    print_freq: int = 50


class AutonomousDrivingMPC(nn.Module):
    r'''
    自动驾驶MPC控制器

    整合了自行车动力学模型和MPC控制器
    支持参数自动整定和系统辨识
    支持多种动力学模型：自行车模型、Apollo二自由度模型
    '''

    def __init__(self, config: MPCConfig, model_type: str = 'bicycle', learn_mpc_params: bool = True):
        super().__init__()
        self.config = config
        self.device = torch.device('cpu')  # 使用CPU运行，避免设备不匹配问题
        self.model_type = model_type
        self.learn_mpc_params = learn_mpc_params

        # 根据模型类型创建动力学模型
        # 固定车辆物理参数，不进行学习
        if model_type == 'apollo':
            # 创建Apollo二自由度车辆动力学模型
            self.system = ApolloVehicleDynamics(
                wheelbase=config.wheelbase,
                dt=config.dt,
                max_steering=config.max_steering,
                learn_params=False  # 固定车辆物理参数
            ).to(self.device)
        else:
            # 创建固定参数的自行车模型
            self.system = LearnableBicycleModel(
                wheelbase=config.wheelbase,
                dt=config.dt,
                max_steering=config.max_steering,
                learn_wheelbase=False,  # 固定车辆物理参数
                learn_friction=False     # 固定车辆物理参数
            ).to(self.device)

        # 根据模型类型确定状态数量
        if self.model_type == 'apollo':
            self.n_state = 6  # Apollo二自由度模型: [lateral_error, lateral_error_rate, heading_error, heading_error_rate, longitudinal_error, longitudinal_speed_error]
        else:
            self.n_state = 5  # 自行车模型: [x, y, theta, velocity, steering]
        
        self.n_ctrl = 2   # [acceleration, steering_angle]
        self.n_sc = self.n_state + self.n_ctrl
        self.n_batch = 1

        # 初始化可学习的MPC参数
        self._init_learnable_mpc_params()

        # 创建MPC控制器
        self._create_mpc_controller()

    def _init_learnable_mpc_params(self):
        '''初始化可学习的MPC参数（Q矩阵系数）'''
        # 状态权重系数：使用Apollo配置的matrix_q作为初始值
        self.state_weights = nn.Parameter(
            torch.tensor(self.config.state_weights, dtype=torch.float32, device=self.device),
            requires_grad=self.learn_mpc_params
        )
        
        # 控制权重系数：使用Apollo配置的matrix_r作为初始值
        self.control_weights = nn.Parameter(
            torch.tensor(self.config.control_weights, dtype=torch.float32, device=self.device),
            requires_grad=self.learn_mpc_params
        )
        
        # p向量系数（可选）
        self.p_coeffs = nn.Parameter(
            torch.zeros(self.n_sc, device=self.device),
            requires_grad=self.learn_mpc_params
        )

    def _create_mpc_controller(self):
        '''创建MPC控制器 - 自定义实现，避免vmap错误''' 
        # 不需要创建stepper，自定义实现不使用PyPose的MPC模块
        pass

    def update_mpc_params(self):
        '''更新MPC参数 - 自定义实现不需要此方法''' 
        # 自定义MPC直接使用self.state_weights和self.control_weights
        pass

    def set_reference_trajectory(self, ref_traj: torch.Tensor):
        r'''
        设置参考轨迹

        Args:
            ref_traj: 参考轨迹 [T+1, n_state] 或 [batch, T+1, n_state]
        '''
        self.ref_traj = ref_traj

    def set_cost_weights(self,
                         state_weights: Optional[torch.Tensor] = None,
                         control_weights: Optional[torch.Tensor] = None):
        r'''
        设置代价权重

        Args:
            state_weights: 状态权重 [n_state]
            control_weights: 控制权重 [n_ctrl]
        '''
        # 根据模型类型确定状态数量
        n_state = 6 if self.model_type == 'apollo' else 5
        n_ctrl = 2
        n_sc = n_state + n_ctrl

        if state_weights is None:
            state_weights = torch.ones(n_state) * self.config.state_weight
        if control_weights is None:
            control_weights = torch.ones(n_ctrl) * self.config.control_weight

        weights = torch.cat([state_weights, control_weights])
        Q = torch.diag(weights).unsqueeze(0).unsqueeze(0)
        Q = Q.repeat(1, self.config.T, 1, 1)

        # 更新MPC的Q矩阵
        with torch.no_grad():
            for module in self.mpc.modules():
                if hasattr(module, 'lqr'):
                    module.lqr.Q = Q

    def compute_error_state(self, current_state: torch.Tensor, ref_state: torch.Tensor) -> torch.Tensor:
        r'''
        计算当前状态与参考状态之间的误差状态
        
        Args:
            current_state: 当前绝对状态 [batch, n_state] 或 [n_state]
            ref_state: 参考绝对状态 [batch, n_state] 或 [n_state]
            
        Returns:
            error_state: 误差状态 [batch, 6] 或 [6]
        '''
        batch_mode = current_state.dim() > 1
        
        if batch_mode:
            # 批次模式
            # 假设current_state和ref_state的形状为 [batch, n_state_abs]
            # n_state_abs = 5 或 6（取决于模型类型）
            
            # 计算横向误差和航向角误差
            # 这里简化处理，假设车辆坐标系与世界坐标系对齐
            lateral_error = current_state[:, 1] - ref_state[:, 1]
            heading_error = current_state[:, 2] - ref_state[:, 2]
            
            # 计算纵向误差和速度误差
            longitudinal_error = current_state[:, 0] - ref_state[:, 0]
            longitudinal_speed_error = current_state[:, 3] - ref_state[:, 3]
            
            # 计算误差变化率（简化处理，假设当前状态包含速度信息）
            lateral_error_rate = current_state[:, 3] * torch.sin(current_state[:, 2])
            heading_error_rate = current_state[:, 5] if current_state.shape[1] >= 6 else torch.zeros_like(heading_error)
            
            # 组装误差状态向量
            error_state = torch.stack([
                lateral_error,
                lateral_error_rate,
                heading_error,
                heading_error_rate,
                longitudinal_error,
                longitudinal_speed_error
            ], dim=1)
        else:
            # 单样本模式
            lateral_error = current_state[1] - ref_state[1]
            heading_error = current_state[2] - ref_state[2]
            longitudinal_error = current_state[0] - ref_state[0]
            longitudinal_speed_error = current_state[3] - ref_state[3]
            
            lateral_error_rate = current_state[3] * torch.sin(current_state[2])
            heading_error_rate = current_state[5] if len(current_state) >= 6 else 0.0
            
            error_state = torch.tensor([
                lateral_error,
                lateral_error_rate,
                heading_error,
                heading_error_rate,
                longitudinal_error,
                longitudinal_speed_error
            ])
        
        return error_state

    def forward(self, x_init: torch.Tensor, 
                ref_trajectory: Optional[torch.Tensor] = None, 
                u_init: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r'''MPC前向传播 - 可微的MPC优化过程

        Args:
            x_init: 初始状态 [batch, n_state] 或 [n_state]
            ref_trajectory: 参考轨迹 [batch, T+1, n_state] 或 [T+1, n_state]
            u_init: 初始控制序列 [batch, T, n_ctrl] 或 [T, n_ctrl]

        Returns:
            x_pred: 预测状态序列 [batch, T+1, n_state]
            u_pred: 优化后的控制序列 [batch, T, n_ctrl]
            cost: 代价
        '''
        # 处理批次维度
        if x_init.dim() == 1:
            x_init = x_init.unsqueeze(0)
        
        # 实际状态维度
        actual_n_states = 6 if self.model_type == 'apollo' else 5
        batch_size = x_init.shape[0]
        n_preview = self.config.T
        n_controls = 2  # acceleration, steering_angle
        
        # 处理参考轨迹
        if ref_trajectory is not None:
            if ref_trajectory.dim() == 2:
                ref_trajectory = ref_trajectory.unsqueeze(0)
            # 确保参考轨迹长度足够
            if ref_trajectory.shape[1] < n_preview + 1:
                # 如果参考轨迹太短，使用线性插值或重复扩展
                ref_trajectory = self._extend_ref_trajectory(ref_trajectory, n_preview + 1)
        
        # 初始化控制序列 - 使用requires_grad_()创建需要梯度的张量
        if u_init is not None:
            u_seq = u_init[:, :n_preview, :].clone().detach().requires_grad_(True)
        else:
            # 使用小随机值初始化，避免零梯度问题
            u_seq = 0.01 * torch.randn(batch_size, n_preview, n_controls, device=x_init.device)
            u_seq = u_seq.requires_grad_(True)
        
        # 预测轨迹 - 一次性计算，确保权重参数梯度正确传播
        x_pred = [x_init]
        for t in range(n_preview):
            u_t = u_seq[:, t, :]
            next_state = self.system.state_transition(x_pred[t], u_t)
            x_pred.append(next_state)
        x_pred = torch.stack(x_pred, dim=1)  # [batch, T+1, n_state]
        
        # 计算成本，确保权重参数能影响成本计算
        cost = torch.tensor(0.0, device=x_init.device)
        
        # 1. 状态误差成本 - 使用权重参数
        if ref_trajectory is not None:
            for t in range(n_preview + 1):
                # 计算误差状态
                error_state = self.compute_error_state(x_pred[:, t, :], ref_trajectory[:, t, :])
                # 对误差状态进行归一化，减少初始误差的影响
                error_state = error_state / (torch.std(error_state, dim=1, keepdim=True) + 1e-8)
                # 使用可学习权重计算加权误差成本
                state_cost = torch.sum(self.state_weights * (error_state ** 2), dim=1)
                cost = cost + torch.mean(state_cost)
        else:
            for t in range(n_preview + 1):
                error_state = self.compute_error_state(x_pred[:, t, :], x_init)
                # 对误差状态进行归一化，减少初始误差的影响
                error_state = error_state / (torch.std(error_state, dim=1, keepdim=True) + 1e-8)
                state_cost = torch.sum(self.state_weights * (error_state ** 2), dim=1)
                cost = cost + torch.mean(state_cost)
        
        # 2. 控制成本 - 使用权重参数
        accel_cost = self.control_weights[0] * torch.mean(u_seq[:, :, 0] ** 2)
        steering_cost = self.control_weights[1] * torch.mean(u_seq[:, :, 1] ** 2)
        cost = cost + accel_cost + steering_cost
        
        # 3. 控制变化率成本（平滑性）- 使用权重参数
        if n_preview > 1:
            control_diff = u_seq[:, 1:, :] - u_seq[:, :-1, :]
            accel_diff_cost = self.control_weights[0] * torch.mean(control_diff[:, :, 0] ** 2)
            steer_diff_cost = self.control_weights[1] * torch.mean(control_diff[:, :, 1] ** 2)
            control_diff_cost = accel_diff_cost + steer_diff_cost
            cost = cost + 0.1 * control_diff_cost
        
        # 对cost进行归一化，减少初始cost值的影响
        cost = cost / (n_preview + 1)
        
        # 应用控制约束 - 确保控制序列在合理范围内
        with torch.no_grad():
            u_seq_clamped = u_seq.clone()
            u_seq_clamped[:, :, 0] = torch.clamp(u_seq_clamped[:, :, 0], 
                                              self.config.max_deceleration, 
                                              self.config.max_acceleration)
            u_seq_clamped[:, :, 1] = torch.clamp(u_seq_clamped[:, :, 1], 
                                              -self.config.max_steering, 
                                              self.config.max_steering)
        
        # 使用clamped的控制序列重新计算成本，确保梯度传播
        x_pred_clamped = [x_init]
        for t in range(n_preview):
            u_t = u_seq_clamped[:, t, :]
            next_state = self.system.state_transition(x_pred_clamped[t], u_t)
            x_pred_clamped.append(next_state)
        x_pred_clamped = torch.stack(x_pred_clamped, dim=1)
        
        # 重新计算成本以确保梯度传播到权重参数
        clamped_cost = torch.tensor(0.0, device=x_init.device)
        if ref_trajectory is not None:
            for t in range(n_preview + 1):
                error_state = self.compute_error_state(x_pred_clamped[:, t, :], ref_trajectory[:, t, :])
                error_state = error_state / (torch.std(error_state, dim=1, keepdim=True) + 1e-8)
                state_cost = torch.sum(self.state_weights * (error_state ** 2), dim=1)
                clamped_cost = clamped_cost + torch.mean(state_cost)
        else:
            for t in range(n_preview + 1):
                error_state = self.compute_error_state(x_pred_clamped[:, t, :], x_init)
                error_state = error_state / (torch.std(error_state, dim=1, keepdim=True) + 1e-8)
                state_cost = torch.sum(self.state_weights * (error_state ** 2), dim=1)
                clamped_cost = clamped_cost + torch.mean(state_cost)
        
        accel_cost_clamped = self.control_weights[0] * torch.mean(u_seq_clamped[:, :, 0] ** 2)
        steering_cost_clamped = self.control_weights[1] * torch.mean(u_seq_clamped[:, :, 1] ** 2)
        clamped_cost = clamped_cost + accel_cost_clamped + steering_cost_clamped
        
        if n_preview > 1:
            control_diff_clamped = u_seq_clamped[:, 1:, :] - u_seq_clamped[:, :-1, :]
            accel_diff_cost_clamped = self.control_weights[0] * torch.mean(control_diff_clamped[:, :, 0] ** 2)
            steer_diff_cost_clamped = self.control_weights[1] * torch.mean(control_diff_clamped[:, :, 1] ** 2)
            control_diff_cost_clamped = accel_diff_cost_clamped + steer_diff_cost_clamped
            clamped_cost = clamped_cost + 0.1 * control_diff_cost_clamped
        
        clamped_cost = clamped_cost / (n_preview + 1)
        
        return x_pred_clamped, u_seq_clamped, clamped_cost
    
    def _extend_ref_trajectory(self, ref_trajectory: torch.Tensor, target_length: int) -> torch.Tensor:
        r'''扩展参考轨迹到目标长度
        
        Args:
            ref_trajectory: 原始参考轨迹 [batch, current_len, n_state]
            target_length: 目标长度
            
        Returns:
            扩展后的参考轨迹 [batch, target_length, n_state]
        '''
        batch_size, current_len, n_state = ref_trajectory.shape
        if current_len >= target_length:
            return ref_trajectory
        
        extended = torch.zeros(batch_size, target_length, n_state, device=ref_trajectory.device)
        extended[:, :current_len, :] = ref_trajectory
        
        # 使用最后一个点扩展剩余部分
        for b in range(batch_size):
            last_point = ref_trajectory[b, -1, :]
            extended[b, current_len:, :] = last_point.unsqueeze(0).repeat(target_length - current_len, 1)
        
        return extended

    def get_parameters(self) -> Dict[str, torch.Tensor]:
        '''获取可学习参数''' 
        # 返回MPC控制器的可学习参数，而不是系统物理参数
        return {
            'state_weights': self.state_weights,
            'control_weights': self.control_weights,
            'p_coeffs': self.p_coeffs
        }

    def freeze_parameters(self, freeze_wheelbase=True, freeze_friction=True, **kwargs):
        '''冻结参数（用于不同阶段的训练）''' 
        for param in self.system.parameters():
            param.requires_grad = False

        if self.model_type == 'apollo':
            # Apollo模型参数冻结
            if not kwargs.get('freeze_wheelbase', True):
                self.system.wheelbase.requires_grad_(True)
            if not kwargs.get('freeze_mass', True):
                self.system.mass.requires_grad_(True)
            if not kwargs.get('freeze_front_tire_stiffness', True):
                self.system.front_tire_stiffness.requires_grad_(True)
            if not kwargs.get('freeze_rear_tire_stiffness', True):
                self.system.rear_tire_stiffness.requires_grad_(True)
            if not kwargs.get('freeze_center_of_mass_front', True):
                self.system.center_of_mass_front.requires_grad_(True)
            if not kwargs.get('freeze_center_of_mass_rear', True):
                self.system.center_of_mass_rear.requires_grad_(True)
            if not kwargs.get('freeze_inertia', True):
                self.system.inertia.requires_grad_(True)
        else:
            # 自行车模型参数冻结
            if not freeze_wheelbase:
                self.system.wheelbase.requires_grad_(True)
            if not freeze_friction:
                self.system.friction.requires_grad_(True)


class MPCParameterTuner:
    r'''
    MPC参数自动整定器

    支持多种整定策略：
    1. 模仿学习：从专家轨迹学习
    2. MPC参数优化：优化MPC的Q矩阵和p向量系数
    3. 强化学习：在线优化参数
    '''

    def __init__(self,
                 mpc_controller: AutonomousDrivingMPC,
                 config: TrainingConfig):
        self.mpc = mpc_controller
        self.config = config
        self.device = mpc_controller.device

        # 优化器：优化整个MPC控制器的参数（包括Q矩阵系数）
        self.optimizer = optim.Adam(
            mpc_controller.parameters(),
            lr=config.learning_rate,
            weight_decay=0.001  # 添加权重衰减，防止过拟合
        )
        
        # 学习率调度器：随着训练进行逐渐降低学习率
        self.scheduler = optim.lr_scheduler.ExponentialLR(
            self.optimizer,
            gamma=0.95  # 每轮学习率乘以0.95
        )

        # 损失记录
        self.train_losses = []
        self.val_losses = []

    def train_imitation_learning(self,
                                  expert_trajectories: torch.Tensor,
                                  expert_controls: torch.Tensor) -> Dict[str, List[float]]:
        r'''
        模仿学习：从专家（人类驾驶员或有规则的控制器）轨迹学习

        Args:
            expert_trajectories: 专家轨迹数据 [N, T+1, n_state]
            expert_controls: 专家控制数据 [N, T, n_ctrl]

        Returns:
            训练历史记录
        '''
        n_samples = expert_trajectories.shape[0]
        indices = torch.randperm(n_samples)

        history = {'total_loss': [], 'traj_loss': [], 'param_loss': []}

        for epoch in range(self.config.epochs):
            epoch_losses = {'total': 0.0, 'traj': 0.0, 'param': 0.0}
            n_batches = 0

            for i in range(0, n_samples, self.config.batch_size):
                batch_indices = indices[i:i+self.config.batch_size]
                batch_size = len(batch_indices)

                # 获取批次数据
                x_init = expert_trajectories[batch_indices, 0]  # 初始状态
                ref_traj = expert_trajectories[batch_indices]   # 参考轨迹
                expert_u = expert_controls[batch_indices]       # 专家控制

                # 前向传播
                self.optimizer.zero_grad()

                x_pred, u_pred, cost = self.mpc.forward(x_init)

                # 计算损失
                # 1. 轨迹损失
                traj_loss = torch.mean((x_pred - ref_traj)**2)

                # 2. 控制损失
                ctrl_loss = torch.mean((u_pred - expert_u)**2)

                # 3. 正则化损失（防止参数过大）
                params = self.mpc.get_parameters()
                param_loss = 0.01 * (torch.mean(params['state_weights'] ** 2) + torch.mean(params['control_weights'] ** 2))

                # 总损失
                total_loss = traj_loss + 0.1 * ctrl_loss + 0.01 * param_loss

                # 反向传播
                total_loss.backward()
                self.optimizer.step()

                # 记录损失
                epoch_losses['total'] += total_loss.item()
                epoch_losses['traj'] += traj_loss.item()
                epoch_losses['param'] += param_loss.item()
                n_batches += 1

            # 计算平均损失
            avg_losses = {k: v / n_batches for k, v in epoch_losses.items()}
            history['total_loss'].append(avg_losses['total'])
            history['traj_loss'].append(avg_losses['traj'])
            history['param_loss'].append(avg_losses['param'])

            # 打印进度
            if (epoch + 1) % self.config.print_freq == 0:
                params = self.mpc.get_parameters()
                print(f"Epoch {epoch+1}/{self.config.epochs}")
                print(f"  Total Loss: {avg_losses['total']:.4f}")
                print(f"  Traj Loss: {avg_losses['traj']:.4f}")
                print(f"  Param Loss: {avg_losses['param']:.4f}")
                print(f"  State Weights: {params['state_weights'].detach().cpu().numpy()}")
                print(f"  Control Weights: {params['control_weights'].detach().cpu().numpy()}")

        return history

    def train_mpc_params(self,
                         state_data: torch.Tensor,
                         control_data: torch.Tensor,
                         ref_trajectories: Optional[torch.Tensor] = None) -> Dict[str, List[float]]:
        r'''
        MPC参数优化：优化MPC的Q矩阵系数

        Args:
            state_data: 状态数据 [N, T+1, n_state]（绝对状态或误差状态）
            control_data: 控制数据 [N, T, n_ctrl]
            ref_trajectories: 参考轨迹数据 [N, T+1, n_state]（可选，用于绝对状态转误差状态）

        Returns:
            训练历史记录
        '''
        n_samples = state_data.shape[0]
        indices = torch.randperm(n_samples)

        history = {'prediction_loss': [], 'parameter_values': []}

        for epoch in range(self.config.epochs):
            pred_loss = 0.0
            n_batches = 0

            for i in range(0, n_samples, self.config.batch_size):
                batch_indices = indices[i:i+self.config.batch_size]
                batch_size = len(batch_indices)

                self.optimizer.zero_grad()

                # 批次处理 - 一次性处理整个批次
                x_init_batch = state_data[batch_indices, 0]  # [batch, n_state]
                
                # 获取参考轨迹批次
                if ref_trajectories is not None:
                    ref_traj_batch = ref_trajectories[batch_indices]  # [batch, T+1, n_state]
                else:
                    ref_traj_batch = None

                # 使用MPC控制器预测轨迹 - 批次处理
                x_pred, u_pred, cost = self.mpc.forward(x_init_batch, ref_trajectory=ref_traj_batch)

                # 确保预测状态和参考轨迹的形状匹配
                if ref_traj_batch is not None and x_pred.shape != ref_traj_batch.shape:
                    min_len = min(x_pred.shape[1], ref_traj_batch.shape[1])
                    x_pred = x_pred[:, :min_len]
                    ref_traj_cropped = ref_traj_batch[:, :min_len]
                else:
                    ref_traj_cropped = ref_traj_batch
                
                # 计算轨迹预测损失 - 使用参考轨迹作为优化目标
                if ref_traj_cropped is not None:
                    traj_loss = torch.mean((x_pred - ref_traj_cropped)**2)
                else:
                    traj_loss = torch.tensor(0.0, device=x_pred.device)
                
                # 总损失 - 同时使用MPC cost和轨迹预测损失
                batch_loss = cost + traj_loss

                # 添加权重正则化项，防止权重过大
                # L2正则化，惩罚过大的权重值
                reg_loss = 0.01 * (torch.mean(self.mpc.state_weights ** 2) + torch.mean(self.mpc.control_weights ** 2))
                batch_loss += reg_loss

                # 反向传播
                batch_loss.backward()
                
                # 梯度检查 - 确保权重参数有梯度
                if (epoch + 1) % (self.config.print_freq * 2) == 0:
                    print(f"\n梯度检查 (Epoch {epoch+1}):")
                    print(f"  state_weights梯度: {self.mpc.state_weights.grad}")
                    print(f"  control_weights梯度: {self.mpc.control_weights.grad}")
                    print(f"  state_weights值: {self.mpc.state_weights.data}")
                    print(f"  control_weights值: {self.mpc.control_weights.data}")
                
                # 梯度裁剪，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(self.mpc.parameters(), max_norm=1.0)
                
                # 优化器步进
                self.optimizer.step()

                pred_loss += batch_loss.item()
                n_batches += 1

            avg_loss = pred_loss / n_batches
            history['prediction_loss'].append(avg_loss)

            # 学习率调度器步进
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']

            # 保存MPC参数
            params = self.mpc.get_parameters()
            history['parameter_values'].append({
                'state_weights': params['state_weights'].detach().cpu().numpy().tolist(),
                'control_weights': params['control_weights'].detach().cpu().numpy().tolist(),
                'p_coeffs': params['p_coeffs'].detach().cpu().numpy().tolist()
            })

            if (epoch + 1) % self.config.print_freq == 0:
                print(f"Epoch {epoch+1}/{self.config.epochs}")
                print(f"  Prediction Loss: {avg_loss:.6f}")
                print(f"  当前学习率: {current_lr:.6f}")
                print(f"  状态权重: {params['state_weights'].detach().cpu().numpy()}")
                print(f"  控制权重: {params['control_weights'].detach().cpu().numpy()}")

        return history

    def evaluate(self,
                 test_trajectories: torch.Tensor,
                 test_controls: torch.Tensor) -> Dict[str, float]:
        r'''
        评估模型性能

        Args:
            test_trajectories: 测试轨迹 [N, T+1, n_state]
            test_controls: 测试控制 [N, T, n_ctrl]

        Returns:
            评估指标
        '''
        n_samples = test_trajectories.shape[0]
        
        traj_rmse_list = []
        ctrl_rmse_list = []
        final_pos_error_list = []

        with torch.no_grad():
            # 单样本循环评估，避免MPC内部批次处理问题
            for i in range(n_samples):
                # 只处理一个样本
                x_init = test_trajectories[i:i+1, 0]
                x_true = test_trajectories[i:i+1]
                u_true = test_controls[i:i+1]

                # MPC求解
                x_pred, u_pred, cost = self.mpc.forward(x_init)

                # 确保预测状态和真实状态的形状匹配
                if x_pred.shape != x_true.shape:
                    min_len = min(x_pred.shape[1], x_true.shape[1])
                    x_pred = x_pred[:, :min_len]
                    x_true = x_true[:, :min_len]
                    if u_pred.shape[1] > min_len - 1:
                        u_pred = u_pred[:, :min_len-1]
                    if u_true.shape[1] > min_len - 1:
                        u_true = u_true[:, :min_len-1]

                # 计算指标
                traj_rmse = torch.sqrt(torch.mean((x_pred - x_true)**2))
                ctrl_rmse = torch.sqrt(torch.mean((u_pred - u_true)**2))

                # 计算最终位置误差
                final_pos_error = torch.sqrt(
                    (x_pred[0, -1, 0] - x_true[0, -1, 0])**2 +
                    (x_pred[0, -1, 1] - x_true[0, -1, 1])**2
                )

                traj_rmse_list.append(traj_rmse.item())
                ctrl_rmse_list.append(ctrl_rmse.item())
                final_pos_error_list.append(final_pos_error.item())

        # 计算平均指标
        return {
            'trajectory_rmse': sum(traj_rmse_list) / len(traj_rmse_list),
            'control_rmse': sum(ctrl_rmse_list) / len(ctrl_rmse_list),
            'final_position_error': sum(final_pos_error_list) / len(final_pos_error_list)
        }

    def save_checkpoint(self, path: str):
        '''保存检查点''' 
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'system_state_dict': self.mpc.system.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str):
        '''加载检查点''' 
        checkpoint = torch.load(path, map_location=self.device)
        self.mpc.system.load_state_dict(checkpoint['system_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        print(f"Checkpoint loaded from {path}")



def visualize_trajectories(trajectories: torch.Tensor,
                          num_samples: int = 5,
                          title: str = "Trajectories",
                          save_path: Optional[str] = None):
    r'''
    可视化轨迹数据

    Args:
        trajectories: 轨迹数据 [N, T+1, 5] 或 [N, T+1, 6]（误差状态）
        num_samples: 要可视化的样本数量
        title: 图标题
        save_path: 保存路径，如果为None则不保存
    '''
    plt.figure(figsize=(10, 8))
    
    # 限制显示的样本数量
    num_samples = min(num_samples, trajectories.shape[0])
    
    for i in range(num_samples):
        traj = trajectories[i].cpu().numpy()
        
        if traj.shape[1] == 6:
            # 误差状态：绘制横向误差和纵向误差随时间的变化
            plt.plot(traj[:, 0], label=f"Sample {i+1} - Lateral Error")
            plt.plot(traj[:, 4], label=f"Sample {i+1} - Longitudinal Error")
        else:
            # 绝对状态：绘制x-y轨迹        
            plt.scatter(traj[0, 0], traj[0, 1], c='green', marker='s', s=100)
            plt.scatter(traj[-1, 0], traj[-1, 1], c='red', marker='*', s=100)
            plt.plot(traj[:, 0], traj[:, 1], marker='o', markersize=4, label=f"Sample {i+1}")
    
    if trajectories.shape[2] == 6:
        plt.xlabel('Time Step')
        plt.ylabel('Error (m)')
    else:
        plt.xlabel('x (m)')
        plt.ylabel('y (m)')
        plt.axis('equal')
    
    plt.title(title)
    plt.grid(True)
    plt.legend()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.close()


def visualize_controls(controls: torch.Tensor,
                       trajectories: Optional[torch.Tensor] = None,
                       num_samples: int = 3,
                       title: str = "Controls",
                       save_path: Optional[str] = None):
    r'''
    可视化控制数据

    Args:
        controls: 控制数据 [N, T, 2]
        trajectories: 可选，轨迹数据，用于获取速度信息（仅适用于绝对状态）
        num_samples: 要可视化的样本数量
        title: 图标题
        save_path: 保存路径，如果为None则不保存
    '''
    num_samples = min(num_samples, controls.shape[0])
    T = controls.shape[1]
    time = np.arange(T) * 0.1  # 假设dt=0.1
    
    fig, axes = plt.subplots(num_samples, 2, figsize=(12, 2*num_samples))
    
    if num_samples == 1:
        axes = [axes]
    
    for i in range(num_samples):
        ctrl = controls[i].cpu().numpy()
        
        # 绘制加速度
        axes[i][0].plot(time, ctrl[:, 0], 'b-', label='Acceleration')
        axes[i][0].set_ylabel('Acceleration (m/s²)')
        axes[i][0].grid(True)
        axes[i][0].legend()
        
        # 绘制转向角
        axes[i][1].plot(time, ctrl[:, 1], 'r-', label='Steering Angle (rad)')
        axes[i][1].set_ylabel('Steering Angle (rad)')
        axes[i][1].grid(True)
        axes[i][1].legend()
        
        # 如果有轨迹数据且不是误差状态，绘制速度
        if trajectories is not None and trajectories.shape[2] != 6:
            vel = trajectories[i, :-1, 3].cpu().numpy()  # 速度数据
            ax3 = axes[i][0].twinx()
            ax3.plot(time, vel, 'g--', label='Velocity')
            ax3.set_ylabel('Velocity (m/s)')
            ax3.legend(loc='upper right')
    
    for ax in axes[-1]:
        ax.set_xlabel('Time (s)')
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.close()


def visualize_training_progress(history: Dict[str, List[float]],
                               save_path: Optional[str] = None):
    r'''
    可视化训练进度

    Args:
        history: 训练历史记录
        save_path: 保存路径，如果为None则不保存
    '''
    plt.figure(figsize=(10, 6))
    
    # 绘制预测损失
    if 'prediction_loss' in history:
        plt.plot(history['prediction_loss'], 'b-', label='Prediction Loss')
    
    # 只绘制数值型列表，跳过字典列表
    for key, value in history.items():
        if key != 'prediction_loss' and value and isinstance(value[0], (int, float)):
            plt.plot(value, label=key)
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Progress')
    plt.grid(True)
    plt.legend()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.close()


def visualize_learned_params(params_history: List[Dict[str, float]],
                             save_path: Optional[str] = None):
    r'''
    可视化学习到的参数

    Args:
        params_history: 参数历史记录
        save_path: 保存路径，如果为None则不保存
    '''
    wheelbase = [p['wheelbase'] for p in params_history]
    friction = [p['friction'] for p in params_history]
    
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    
    # 绘制轴距
    axes[0].plot(wheelbase, 'b-')
    axes[0].axhline(y=2.5, color='r', linestyle='--', label='True Wheelbase (2.5 m)')
    axes[0].set_ylabel('Wheelbase (m)')
    axes[0].grid(True)
    axes[0].legend()
    
    # 绘制摩擦系数
    axes[1].plot(friction, 'g-')
    axes[1].axhline(y=0.9, color='r', linestyle='--', label='True Friction (0.9)')
    axes[1].set_ylabel('Friction Coefficient')
    axes[1].set_xlabel('Epoch')
    axes[1].grid(True)
    axes[1].legend()
    
    plt.suptitle('Learned Parameters')
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.close()


if __name__ == '__main__':
    print("=" * 60)
    print("自动驾驶MPC参数自动整定框架演示")
    print("=" * 60)

    # 创建保存目录
    import os
    save_dir = "visualizations"
    os.makedirs(save_dir, exist_ok=True)

    # 配置文件路径
    config_path = "autonomous_driving_mpc/conf/controller_conf.pb.txt"
    
    # 解析Apollo配置文件
    print("\n1. 解析Apollo控制器配置文件...")
    apollo_config = ApolloConfigParser.parse_controller_conf(config_path)
    print(f"   配置文件: {config_path}")
    print(f"   解析成功！")
    print(f"   Matrix Q: {apollo_config.get('matrix_q')}")
    print(f"   Matrix R: {apollo_config.get('matrix_r')}")
    print(f"   控制周期(ts): {apollo_config.get('ts')} s")
    print(f"   最大迭代次数: {apollo_config.get('max_iteration')}")
    
    # 转换为MPCConfig对象
    mpc_config = ApolloConfigParser.to_mpc_config(apollo_config)
    training_config = TrainingConfig(
            learning_rate=1e-2,  # 进一步提高学习率，让权重更新更加明显
            epochs=150,  # 增加训练轮数
            batch_size=8,  # 增加批次大小
            print_freq=20
        )

    # 选择模型类型: 'bicycle' 或 'apollo'
    model_type = 'apollo'  # 可以切换为 'apollo' 测试Apollo模型
    
    # 创建MPC控制器
    print("\n2. 创建MPC控制器...")
    mpc = AutonomousDrivingMPC(mpc_config, model_type=model_type)
    print(f"   设备: {mpc.device}")
    print(f"   预测时域: {mpc_config.T}")
    print(f"   时间步长: {mpc_config.dt}")
    print(f"   模型类型: {model_type}")
    print(f"   状态权重: {mpc_config.state_weights}")
    print(f"   控制权重: {mpc_config.control_weights}")

    # 加载生成的轨迹数据
    print("\n2. 加载训练数据...")
    trajec_dir = "autonomous_driving_mpc/trajec"
    
    # 检查目录是否存在
    if not os.path.exists(trajec_dir):
        print(f"   错误: 轨迹数据目录不存在: {trajec_dir}")
        print(f"   请确保在 {trajec_dir} 目录下有预生成的轨迹数据文件")
        exit(1)
    
    # 获取目录下所有.pt文件
    import glob
    pt_files = glob.glob(os.path.join(trajec_dir, "*.pt"))
    
    if not pt_files:
        print(f"   错误: 在 {trajec_dir} 目录下没有找到.pt轨迹数据文件")
        exit(1)
    
    print(f"   找到 {len(pt_files)} 个轨迹数据文件")
    print(f"   文件列表: {pt_files}")
    
    # 初始化数据列表
    all_trajectories = []
    all_controls = []
    all_ref_trajectories = []
    
    # 加载所有.pt文件
    for file_path in pt_files:
        print(f"   加载文件: {file_path}")
        data = torch.load(file_path)
        
        # 检查数据是否包含必要的键
        if 'trajectories' in data and 'controls' in data and 'ref_trajectories' in data:
            all_trajectories.append(data['trajectories'])
            all_controls.append(data['controls'])
            all_ref_trajectories.append(data['ref_trajectories'])
        else:
            print(f"   警告: 文件 {file_path} 缺少必要的数据键，跳过该文件")
    
    if not all_trajectories:
        print(f"   错误: 没有成功加载任何有效的轨迹数据文件")
        exit(1)
    
    # 合并所有数据
    trajectories = torch.cat(all_trajectories, dim=0)
    controls = torch.cat(all_controls, dim=0)
    ref_trajectories = torch.cat(all_ref_trajectories, dim=0)
    
    print(f"   合并后轨迹数据形状: {trajectories.shape}")
    print(f"   合并后控制数据形状: {controls.shape}")
    print(f"   合并后参考轨迹形状: {ref_trajectories.shape}")
    
    # 可视化生成的数据
    print("\n3. 可视化生成的数据...")
    visualize_trajectories(trajectories, num_samples=5, title="Generated Trajectories",
                          save_path=os.path.join(save_dir, "generated_trajectories.png"))
    visualize_controls(controls, trajectories, num_samples=3, title="Generated Controls",
                      save_path=os.path.join(save_dir, "generated_controls.png"))
    print("   轨迹可视化已保存到: visualizations/generated_trajectories.png")
    print("   控制可视化已保存到: visualizations/generated_controls.png")

    # 创建参数整定器
    print("\n4. 创建参数整定器...")
    tuner = MPCParameterTuner(mpc, training_config)

    # 训练前MPC参数
    print("\n5. 训练前的MPC参数...")
    initial_params = mpc.get_parameters()
    print(f"   初始状态权重: {initial_params['state_weights'].detach().cpu().numpy()}")
    print(f"   初始控制权重: {initial_params['control_weights'].detach().cpu().numpy()}")
    print(f"   初始p向量系数: {initial_params['p_coeffs'].detach().cpu().numpy()}")

    # 训练MPC参数
    print("\n6. 开始MPC参数优化训练...")
    history = tuner.train_mpc_params(trajectories, controls, ref_trajectories=ref_trajectories)

    # 可视化训练进度
    print("\n7. 可视化训练进度...")
    if hasattr(history, 'get'):
        visualize_training_progress(history, save_path=os.path.join(save_dir, "training_progress.png"))
        print("   训练进度可视化已保存到: visualizations/training_progress.png")

    # 评估
    print("\n8. 评估模型...")
    metrics = tuner.evaluate(trajectories, controls)
    print(f"   轨迹RMSE: {metrics['trajectory_rmse']:.4f}")
    print(f"   控制RMSE: {metrics['control_rmse']:.4f}")
    print(f"   最终位置误差: {metrics['final_position_error']:.4f}")

    # 显示学习到的MPC参数
    print("\n9. 学习到的MPC参数:")
    params = mpc.get_parameters()
    print(f"   初始状态权重: {initial_params['state_weights'].detach().cpu().numpy()}")
    print(f"   最终状态权重: {params['state_weights'].detach().cpu().numpy()}")
    print(f"   初始控制权重: {initial_params['control_weights'].detach().cpu().numpy()}")
    print(f"   最终控制权重: {params['control_weights'].detach().cpu().numpy()}")
    print(f"   初始p向量系数: {initial_params['p_coeffs'].detach().cpu().numpy()}")
    print(f"   最终p向量系数: {params['p_coeffs'].detach().cpu().numpy()}")

    # 可视化学习到的MPC参数
    print("\n10. 可视化学习到的MPC参数...")
    
    # 保存初始参数
    initial_params = {
        'state_weights': mpc.state_weights.detach().clone(),
        'control_weights': mpc.control_weights.detach().clone(),
        'p_coeffs': mpc.p_coeffs.detach().clone()
    }
    
    # 可视化状态权重和控制权重
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    
    # 绘制状态权重
    state_weights = params['state_weights'].detach().cpu().numpy()
    axes[0].bar(range(len(state_weights)), state_weights)
    axes[0].set_xticks(range(len(state_weights)))
    axes[0].set_xticklabels([f'state_{i+1}' for i in range(len(state_weights))])
    axes[0].set_ylabel('State Weights')
    axes[0].set_title('Learned MPC State Weights')
    axes[0].grid(True)
    
    # 绘制控制权重
    control_weights = params['control_weights'].detach().cpu().numpy()
    axes[1].bar(range(len(control_weights)), control_weights)
    axes[1].set_xticks(range(len(control_weights)))
    axes[1].set_xticklabels(['acceleration', 'steering_angle'])
    axes[1].set_ylabel('Control Weights')
    axes[1].set_title('Learned MPC Control Weights')
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "learned_mpc_params.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 绘制参数学习曲线
    if 'parameter_values' in history:
        # 获取状态权重历史
        state_weights_history = [p['state_weights'] for p in history['parameter_values']]
        control_weights_history = [p['control_weights'] for p in history['parameter_values']]
        
        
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
            steer_ratio=apollo_config.get('steer_ratio', 16.5),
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
    steer_ratio: float = 16.5  # 转向比
    max_acceleration: float = 1.5  # 最大纵向加速度
    max_deceleration: float = -3.5  # 最大纵向减速度
    # 增益调度（预留）
    lat_err_gain_scheduler: List[Dict[str, float]] = field(default_factory=list)
    heading_err_gain_scheduler: List[Dict[str, float]] = field(default_factory=list)


@dataclass
class TrainingConfig:
    """训练配置"""
    # 学习率
    learning_rate: float = 1e-3
    # 训练轮数
    epochs: int = 1000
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
        '''创建MPC控制器'''
        # 创建stepper
        self.stepper = pp.utils.ReduceToBason(
            steps=self.config.max_iterations,
            verbose=False
        )

    def update_mpc_params(self):
        '''更新MPC的Q和p参数'''        
        # 构建权重矩阵Q
        # 状态权重部分
        state_weights = torch.diag(self.state_weights)
        # 控制权重部分
        control_weights = torch.diag(self.control_weights)
        # 组合成完整的Q矩阵
        Q_block = torch.block_diag(state_weights, control_weights)
        # 扩展到预测时域T
        Q = Q_block.unsqueeze(0).unsqueeze(0).repeat(self.n_batch, self.config.T, 1, 1)
        
        # 构建p向量
        p = self.p_coeffs.unsqueeze(0).unsqueeze(0).repeat(self.n_batch, self.config.T, 1)
        
        # 创建MPC模块
        self.mpc = pp.module.MPC(
            self.system,
            Q, p,
            self.config.T,
            stepper=self.stepper
        ).to(self.device)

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
                u_init: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r'''
        MPC前向传播

        Args:
            x_init: 初始状态 [batch, n_state] 或 [n_state]
            u_init: 初始控制序列 [batch, T, n_ctrl] 或 [T, n_ctrl]

        Returns:
            x_pred: 预测状态序列 [batch, T+1, n_state]
            u_pred: 优化后的控制序列 [batch, T, n_ctrl]
            cost: 代价
        '''
        # 更新MPC参数，使用最新的可学习权重
        self.update_mpc_params()
        
        if x_init.dim() == 1:
            x_init = x_init.unsqueeze(0)
        # 只有当u_init不是None时才检查维度
        if u_init is not None and u_init.dim() == 2:
            u_init = u_init.unsqueeze(0)
        
        # 准备硬约束参数
        # 控制输入: [acceleration, steering_angle]
        # 加速度是纵向加速度，使用合理的默认值
        # 转向角是方向盘转角，使用max_steering作为约束
        u_lower = torch.tensor([self.config.max_deceleration, -self.config.max_steering], 
                              device=self.device)
        u_upper = torch.tensor([self.config.max_acceleration, self.config.max_steering], 
                              device=self.device)  # 使用3.0作为纵向加速度上限，转向角使用max_steering约束
        
        # 应用硬约束
        x_pred, u_pred, cost = self.mpc(self.config.dt, x_init, u_init=u_init, 
                                       u_lower=u_lower, u_upper=u_upper)

        return x_pred, u_pred, cost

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
            lr=config.learning_rate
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
                param_loss = (params['wheelbase'] - 2.5)**2 + (params['friction'] - 0.9)**2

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
                print(f"  Wheelbase: {params['wheelbase'].item():.3f}")
                print(f"  Friction: {params['friction'].item():.3f}")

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

                batch_loss = 0.0
                for idx in batch_indices:
                    # 单样本处理，避免MPC批次问题
                    x_init = state_data[idx:idx+1, 0]
                    x_true = state_data[idx:idx+1]
                    u_true = control_data[idx:idx+1]

                    # 使用MPC控制器预测轨迹
                    x_pred, u_pred, cost = self.mpc.forward(x_init)

                    # 确保预测状态和真实状态的形状匹配
                    if x_pred.shape != x_true.shape:
                        min_len = min(x_pred.shape[1], x_true.shape[1])
                        x_pred = x_pred[:, :min_len]
                        x_true = x_true[:, :min_len]
                        u_pred = u_pred[:, :min_len-1]
                        u_true = u_true[:, :min_len-1]
                    
                    # 计算轨迹预测损失和控制预测损失
                    traj_loss = torch.mean((x_pred - x_true)**2)
                    ctrl_loss = torch.mean((u_pred - u_true)**2)
                    
                    # 总损失
                    batch_loss += traj_loss + 0.1 * ctrl_loss

                # 计算平均批次损失
                batch_loss = batch_loss / batch_size

                # 反向传播
                batch_loss.backward()
                self.optimizer.step()

                pred_loss += batch_loss.item()
                n_batches += 1

            avg_loss = pred_loss / n_batches
            history['prediction_loss'].append(avg_loss)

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


def generate_synthetic_data(n_samples: int = 100,
                            T: int = 10,
                            dt: float = 0.01,  # 默认使用Apollo的ts=0.01
                            model_type: str = 'bicycle',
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
        # 生成参考轨迹（直线轨迹）
        ref_trajectory = []
        ref_x = 0.0
        ref_y = 0.0
        ref_theta = 0.0
        ref_velocity = 5.0  # 恒定参考速度
        
        for t in range(T + 1):
            if model_type == 'apollo':
                # Apollo模型参考状态: [x, y, theta, velocity, steering_angle, yaw_rate]
                ref_state = torch.tensor([ref_x, ref_y, ref_theta, ref_velocity, 0.0, 0.0])
            else:
                # 自行车模型参考状态: [x, y, theta, velocity, steering_angle]
                ref_state = torch.tensor([ref_x, ref_y, ref_theta, ref_velocity, 0.0])
            ref_trajectory.append(ref_state)
            
            # 更新参考轨迹（直线前进）
            ref_x += ref_velocity * dt
        ref_trajectory = torch.stack(ref_trajectory)
        
        # 生成实际轨迹
        if model_type == 'apollo':
            # Apollo模型初始状态: [x, y, theta, velocity, steering_angle, yaw_rate]
            x = torch.randn(n_state_abs) * 0.1
            x[0] = 0.0  # 初始x位置与参考轨迹一致
            x[1] = torch.randn(1).item() * 0.5  # 初始横向偏差
            x[2] = torch.randn(1).item() * 0.1  # 初始航向角偏差
            x[3] = ref_velocity + torch.randn(1).item() * 0.5  # 初始速度与参考速度有偏差
            x[4] = torch.randn(1).item() * 0.1  # 随机初始转向角
            x[5] = 0.0  # 初始横摆角速度为0
        else:
            # 自行车模型初始状态: [x, y, theta, velocity, steering_angle]
            x = torch.randn(n_state_abs) * 0.1
            x[0] = 0.0  # 初始x位置与参考轨迹一致
            x[1] = torch.randn(1).item() * 0.5  # 初始横向偏差
            x[2] = torch.randn(1).item() * 0.1  # 初始航向角偏差
            x[3] = ref_velocity + torch.randn(1).item() * 0.5  # 初始速度与参考速度有偏差
            x[4] = torch.randn(1).item() * 0.1  # 随机初始转向角

        trajectory = [x.clone()]
        control_sequence = []

        # 创建MPC控制器，使用初始MPC参数
        mpc_config = MPCConfig()
        mpc = AutonomousDrivingMPC(mpc_config, model_type=model_type)

        for t in range(T):
            # 使用MPC生成控制输入，而不是随机生成
            current_state = x.clone()
            ref_state = ref_trajectory[t]
            
            # 直接使用当前绝对状态作为输入，让MPC内部处理误差计算
            x_pred, u_pred, _ = mpc.forward(current_state)
            control = u_pred[0, 0]
            
            # 提取控制输入
            acceleration = control[0].item()
            steering = control[1].item()
            control_tensor = torch.tensor([acceleration, steering])
            control_sequence.append(control_tensor)

            # 使用车辆动力学模型更新状态
            theta = x[2].item()
            v = x[3].item()

            dx = v * torch.cos(torch.tensor(theta)).item()
            dy = v * torch.sin(torch.tensor(theta)).item()
            dtheta = (v / mpc_config.wheelbase) * torch.tan(torch.tensor(steering)).item() / mpc_config.steer_ratio  # 考虑转向传动比
            dvelocity = acceleration
            
            # 直接使用输入的方向盘转角作为下一时刻的转向角
            if model_type == 'apollo':
                # Apollo模型还需要横摆角速度
                yaw_rate = dtheta  # 简化处理，横摆角速度等于航向角变化率
                delta = torch.tensor([dx, dy, dtheta, dvelocity, 0.0, yaw_rate])  # 方向盘转角直接设置
                x = x + delta * dt
                x[4] = steering  # 直接设置方向盘转角
            else:
                delta = torch.tensor([dx, dy, dtheta, dvelocity, 0.0])  # 方向盘转角直接设置
                x = x + delta * dt
                x[4] = steering  # 直接设置方向盘转角
                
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
        learning_rate=1e-3,
        epochs=100,
        batch_size=32,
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
    data_path = "autonomous_driving_mpc/data/trajectory_data.pt"
    if os.path.exists(data_path):
        # 加载数据
        data = torch.load(data_path)
        trajectories = data['trajectories']
        controls = data['controls']
        ref_trajectories = data['ref_trajectories']
        print(f"   成功加载轨迹数据!")
    else:
        # 如果数据不存在，生成新数据
        print(f"   轨迹数据文件不存在: {data_path}")
        print("   正在生成新的训练数据...")
        trajectories, controls, ref_trajectories = generate_synthetic_data(n_samples=100, T=10, model_type=model_type, use_error_state=True)
        
        # 保存生成的数据
        os.makedirs("autonomous_driving_mpc/data", exist_ok=True)
        torch.save({
            'trajectories': trajectories,
            'controls': controls,
            'ref_trajectories': ref_trajectories
        }, data_path)
        print(f"   新数据已生成并保存到: {data_path}")
    
    print(f"   轨迹数据形状: {trajectories.shape}")
    print(f"   控制数据形状: {controls.shape}")
    print(f"   参考轨迹形状: {ref_trajectories.shape}")
    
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
    history = tuner.train_mpc_params(trajectories, controls)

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
        
        # 转换为numpy数组
        state_weights_history = np.array(state_weights_history)
        control_weights_history = np.array(control_weights_history)
        
        # 可视化状态权重学习曲线
        fig, axes = plt.subplots(2, 1, figsize=(10, 8))
        
        for i in range(state_weights_history.shape[1]):
            axes[0].plot(state_weights_history[:, i], label=f'state_{i+1}')
        axes[0].set_ylabel('State Weights')
        axes[0].set_title('State Weights Learning Curve')
        axes[0].grid(True)
        axes[0].legend()
        
        for i in range(control_weights_history.shape[1]):
            axes[1].plot(control_weights_history[:, i], label=['acceleration', 'steering_angle'][i])
        axes[1].set_ylabel('Control Weights')
        axes[1].set_xlabel('Epoch')
        axes[1].set_title('Control Weights Learning Curve')
        axes[1].grid(True)
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "mpc_params_learning_curve.png"), dpi=300, bbox_inches='tight')
        plt.close()
    
    print("   MPC参数可视化已保存到: visualizations/learned_mpc_params.png")
    print("   参数学习曲线已保存到: visualizations/mpc_params_learning_curve.png")

    print("\n=" * 60)
    print("演示完成！")
    print(f"可视化结果已保存到 {save_dir} 目录")
    print("=" * 60)

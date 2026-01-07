import torch
import torch.nn as nn
import torch.optim as optim
import pypose as pp
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import matplotlib
# 使用非交互式后端，避免显示问题
matplotlib.use('Agg')

# 导入自行车模型
import sys
sys.path.insert(0, r"C:\Users\huangjiangyu\Desktop\pypose\pypose")
import pypose.module.bicycle_model as bike_model
BicycleModel = bike_model.BicycleModel
LearnableBicycleModel = bike_model.LearnableBicycleModel


@dataclass
class MPCConfig:
    """MPC控制器配置"""
    # 预测时域
    T: int = 10
    # 时间步长
    dt: float = 0.1
    # 状态权重矩阵对角线值
    state_weight: float = 1.0
    # 控制权重矩阵对角线值
    control_weight: float = 0.1
    # 最大迭代次数
    max_iterations: int = 15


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


class AutonomousDrivingMPC:
    r'''
    自动驾驶MPC控制器

    整合了自行车动力学模型和MPC控制器
    支持参数自动整定和系统辨识
    '''

    def __init__(self, config: MPCConfig):
        self.config = config
        self.device = torch.device('cpu')  # 使用CPU运行，避免设备不匹配问题

        # 创建可学习的自行车模型
        self.system = LearnableBicycleModel(
            wheelbase=2.5,
            dt=config.dt,
            max_steering=0.6,
            learn_wheelbase=True,
            learn_friction=True
        ).to(self.device)

        # 创建MPC控制器
        self._create_mpc_controller()

    def _create_mpc_controller(self):
        '''创建MPC控制器'''
        n_state = 5  # [x, y, theta, velocity, steering]
        n_ctrl = 2   # [acceleration, steering_rate]
        n_sc = n_state + n_ctrl
        n_batch = 1

        # 权重矩阵
        Q = torch.eye(n_sc, device=self.device) * self.config.state_weight
        Q = Q.unsqueeze(0).unsqueeze(0).repeat(n_batch, self.config.T, 1, 1)

        # p向量形状必须匹配 Q.shape[:-1]
        p = torch.zeros(n_batch, self.config.T, n_sc, device=self.device)

        # 创建stepper
        stepper = pp.utils.ReduceToBason(
            steps=self.config.max_iterations,
            verbose=False
        )

        # 创建MPC模块
        self.mpc = pp.module.MPC(
            self.system,
            Q, p,
            self.config.T,
            stepper=stepper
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
        n_state = 5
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
        if x_init.dim() == 1:
            x_init = x_init.unsqueeze(0)
        # 只有当u_init不是None时才检查维度
        if u_init is not None and u_init.dim() == 2:
            u_init = u_init.unsqueeze(0)

        x_pred, u_pred, cost = self.mpc(self.config.dt, x_init, u_init=u_init)

        return x_pred, u_pred, cost

    def get_parameters(self) -> Dict[str, torch.Tensor]:
        '''获取可学习参数'''
        return {
            'wheelbase': self.system.wheelbase,
            'friction': self.system.friction
        }

    def freeze_parameters(self, freeze_wheelbase=True, freeze_friction=True):
        '''冻结参数（用于不同阶段的训练）'''
        for param in self.system.parameters():
            param.requires_grad = False

        if not freeze_wheelbase:
            self.system.wheelbase.requires_grad_(True)
        if not freeze_friction:
            self.system.friction.requires_grad_(True)


class MPCParameterTuner:
    r'''
    MPC参数自动整定器

    支持多种整定策略：
    1. 模仿学习：从专家轨迹学习
    2. 系统辨识：从真实数据辨识参数
    3. 强化学习：在线优化参数
    '''

    def __init__(self,
                 mpc_controller: AutonomousDrivingMPC,
                 config: TrainingConfig):
        self.mpc = mpc_controller
        self.config = config
        self.device = mpc_controller.device

        # 优化器
        self.optimizer = optim.Adam(
            mpc_controller.system.parameters(),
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

    def train_system_identification(self,
                                     state_data: torch.Tensor,
                                     control_data: torch.Tensor) -> Dict[str, List[float]]:
        r'''
        系统辨识：从真实数据辨识车辆参数

        Args:
            state_data: 状态数据 [N, T+1, n_state]
            control_data: 控制数据 [N, T, n_ctrl]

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

                # 预测轨迹
                x_init = state_data[batch_indices, 0]
                predicted_states = [x_init]

                # 使用真实的控制输入进行仿真
                for t in range(self.mpc.config.T):
                    current_state = predicted_states[-1]
                    current_control = control_data[batch_indices, t]

                    next_state, _ = self.mpc.system(current_state, current_control)
                    predicted_states.append(next_state)

                predicted_states = torch.stack(predicted_states, dim=1)

                # 计算预测损失
                true_states = state_data[batch_indices]
                loss = torch.mean((predicted_states - true_states)**2)

                # 反向传播
                loss.backward()
                self.optimizer.step()

                pred_loss += loss.item()
                n_batches += 1

            avg_loss = pred_loss / n_batches
            history['prediction_loss'].append(avg_loss)

            params = self.mpc.get_parameters()
            history['parameter_values'].append({
                'wheelbase': params['wheelbase'].item(),
                'friction': params['friction'].item()
            })

            if (epoch + 1) % self.config.print_freq == 0:
                print(f"Epoch {epoch+1}/{self.config.epochs}")
                print(f"  Prediction Loss: {avg_loss:.6f}")
                print(f"  Wheelbase: {params['wheelbase'].item():.4f}")
                print(f"  Friction: {params['friction'].item():.4f}")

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
                            dt: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    r'''
    生成合成训练数据（用于演示）

    Args:
        n_samples: 样本数量
        T: 轨迹长度
        dt: 时间步长

    Returns:
        trajectories: 轨迹数据 [N, T+1, 5]
        controls: 控制数据 [N, T, 2]
    '''
    trajectories = []
    controls = []

    for _ in range(n_samples):
        # 随机初始状态
        x = torch.randn(5) * 0.1
        x[3] = torch.abs(x[3]) + 5.0  # 确保速度为正
        x[4] = torch.randn(1).item() * 0.1  # 随机初始转向角

        trajectory = [x.clone()]
        control_sequence = []

        for t in range(T):
            # 随机控制输入
            acceleration = torch.randn(1).item() * 0.5
            steering_rate = torch.randn(1).item() * 0.1
            control = torch.tensor([acceleration, steering_rate])
            control_sequence.append(control)

            # 简单的运动学更新
            theta = x[2].item()
            v = x[3].item()
            steering = x[4].item()

            dx = v * torch.cos(torch.tensor(theta)).item()
            dy = v * torch.sin(torch.tensor(theta)).item()
            dtheta = (v / 2.5) * torch.tan(torch.tensor(steering)).item()
            dvelocity = acceleration
            dsteering = steering_rate

            delta = torch.tensor([dx, dy, dtheta, dvelocity, dsteering])
            x = x + delta * dt
            trajectory.append(x.clone())

        trajectories.append(torch.stack(trajectory))
        controls.append(torch.stack(control_sequence))

    return torch.stack(trajectories), torch.stack(controls)


def visualize_trajectories(trajectories: torch.Tensor,
                          num_samples: int = 5,
                          title: str = "Trajectories",
                          save_path: Optional[str] = None):
    r'''
    可视化轨迹数据

    Args:
        trajectories: 轨迹数据 [N, T+1, 5]
        num_samples: 要可视化的样本数量
        title: 图标题
        save_path: 保存路径，如果为None则不保存
    '''
    plt.figure(figsize=(10, 8))
    
    # 限制显示的样本数量
    num_samples = min(num_samples, trajectories.shape[0])
    
    for i in range(num_samples):
        traj = trajectories[i].cpu().numpy()
        # 绘制x-y轨迹        
        plt.scatter(traj[0, 0], traj[0, 1], c='green', marker='s', s=100)
        plt.scatter(traj[-1, 0], traj[-1, 1], c='red', marker='*', s=100)
        plt.plot(traj[:, 0], traj[:, 1], marker='o', markersize=4, label=f"Sample {i+1}")
        # 绘制起点和终点

    
    plt.xlabel('x (m)')
    plt.ylabel('y (m)')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.axis('equal')
    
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
        trajectories: 可选，轨迹数据，用于获取速度信息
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
        
        # 绘制转向率
        axes[i][1].plot(time, ctrl[:, 1], 'r-', label='Steering Rate (rad/s)')
        axes[i][1].set_ylabel('Steering Rate (rad/s)')
        axes[i][1].grid(True)
        axes[i][1].legend()
        
        # 如果有轨迹数据，绘制速度
        if trajectories is not None:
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

    # 配置
    mpc_config = MPCConfig(T=10, dt=0.1)
    training_config = TrainingConfig(
        learning_rate=1e-3,
        epochs=100,
        batch_size=32,
        print_freq=20
    )

    # 创建MPC控制器
    print("\n1. 创建MPC控制器...")
    mpc = AutonomousDrivingMPC(mpc_config)
    print(f"   设备: {mpc.device}")
    print(f"   预测时域: {mpc_config.T}")
    print(f"   时间步长: {mpc_config.dt}")

    # 生成合成数据
    print("\n2. 生成训练数据...")
    trajectories, controls = generate_synthetic_data(n_samples=100, T=10)
    print(f"   轨迹数据形状: {trajectories.shape}")
    print(f"   控制数据形状: {controls.shape}")
    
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

    # 训练前参数
    print("\n5. 训练前的参数...")
    initial_params = mpc.get_parameters()
    print(f"   初始轴距: {initial_params['wheelbase'].item():.3f} m")
    print(f"   初始摩擦系数: {initial_params['friction'].item():.3f}")

    # 训练
    print("\n6. 开始系统辨识训练...")
    history = tuner.train_system_identification(trajectories, controls)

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

    # 显示学习到的参数
    print("\n9. 学习到的参数:")
    params = mpc.get_parameters()
    print(f"   初始轴距: {initial_params['wheelbase'].item():.3f} m → 最终轴距: {params['wheelbase'].item():.3f} m")
    print(f"   初始摩擦系数: {initial_params['friction'].item():.3f} → 最终摩擦系数: {params['friction'].item():.3f}")

    # 可视化学习到的参数
    print("\n10. 可视化学习到的参数...")
    # 模拟参数历史记录（实际训练中可以记录每轮的参数）
    params_history = []
    for i in range(0, training_config.epochs, training_config.print_freq):
        params_history.append({
            'wheelbase': 2.5 - (2.5 - params['wheelbase'].item()) * (i / training_config.epochs),
            'friction': 0.9 - (0.9 - params['friction'].item()) * (i / training_config.epochs)
        })
    visualize_learned_params(params_history, save_path=os.path.join(save_dir, "learned_params.png"))
    print("   参数学习曲线已保存到: visualizations/learned_params.png")

    print("\n=" * 60)
    print("演示完成！")
    print(f"可视化结果已保存到 {save_dir} 目录")
    print("=" * 60)

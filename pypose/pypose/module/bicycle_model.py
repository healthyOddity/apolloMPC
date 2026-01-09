import torch
import pypose as pp
from torch import nn


class BicycleModel(pp.module.NLS):
    r'''
    离散时间自行车动力学模型（适用于自动驾驶）

    状态向量: [x, y, theta, velocity, steering_angle]
    - x: 车辆x位置 (m)
    - y: 车辆y位置 (m)
    - theta: 车辆航向角 (rad)
    - velocity: 车辆纵向速度 (m/s)
    - steering_angle: 前轮转向角 (rad)

    控制向量: [acceleration, steering_rate]
    - acceleration: 纵向加速度 (m/s^2)
    - steering_rate: 转向角变化率 (rad/s)

    物理参数:
    - wheelbase: 车辆轴距 (m), 通常2.5-3m
    - max_steering: 最大转向角 (rad), 通常约0.5-0.7 rad

    状态方程:
        x_{t+1} = x_t + velocity_t * cos(theta_t) * dt
        y_{t+1} = y_t + velocity_t * sin(theta_t) * dt
        theta_{t+1} = theta_t + (velocity_t / wheelbase) * tan(steering_t) * dt
        velocity_{t+1} = velocity_t + acceleration_t * dt
        steering_{t+1} = steering_t + steering_rate_t * dt

    观测方程:
        直接观测所有状态
    '''

    def __init__(self, wheelbase=2.5, dt=0.1, max_steering=0.6):
        super().__init__()
        self.wheelbase = wheelbase
        self.dt = dt
        self.max_steering = max_steering

    def state_transition(self, state, input, t=None):
        r'''
        自行车模型状态转移

        Args:
            state: 当前状态 [batch, 5] 或 [5]
            input: 控制输入 [batch, 2] 或 [2]
            t: 时间步

        Returns:
            下一时刻状态 [batch, 5] 或 [5]
        '''
        # 处理输入形状
        batch_mode = state.dim() > 1
        
        if batch_mode:
            # 批次模式: [batch, 5]
            x, y, theta, velocity, steering = state[:, 0], state[:, 1], state[:, 2], state[:, 3], state[:, 4]
            acceleration, steering_rate = input[:, 0], input[:, 1]
        else:
            # 单样本模式: [5]
            x, y, theta, velocity, steering = state
            acceleration, steering_rate = input

        # 限制转向角范围
        steering = torch.clamp(steering, -self.max_steering, self.max_steering)

        # 自行车模型运动学方程
        # 位置更新
        dx = velocity * torch.cos(theta)
        dy = velocity * torch.sin(theta)

        # 航向角更新 (自行车模型核心公式)
        dtheta = (velocity / self.wheelbase) * torch.tan(steering)

        # 速度和转向角更新
        dvelocity = acceleration
        dsteering = steering_rate

        # 计算状态变化量
        if batch_mode:
            delta_state = torch.stack([dx, dy, dtheta, dvelocity, dsteering], dim=1)
            next_state = state + delta_state * self.dt
        else:
            delta_state = torch.stack([dx, dy, dtheta, dvelocity, dsteering])
            next_state = state + delta_state * self.dt

        return next_state

    def observation(self, state, input, t=None):
        r'''
        观测函数：直接观测所有状态

        Returns:
            当前状态
        '''
        return state


class LearnableBicycleModel(pp.module.NLS):
    r'''
    可学习的自行车动力学模型
    某些物理参数可以设置为可学习，用于系统辨识
    '''

    def __init__(self, wheelbase=2.5, dt=0.1, max_steering=0.6,
                 learn_wheelbase=True, learn_friction=True):
        super().__init__()
        self.dt = dt
        self.max_steering = max_steering

        # 可学习的物理参数
        if learn_wheelbase:
            # 轴距通常在2.5-3.0之间，设置合适的初始值和约束
            self.wheelbase = nn.Parameter(
                torch.tensor(wheelbase, dtype=torch.float32)
            )
        else:
            self.register_buffer('wheelbase', torch.tensor(wheelbase, dtype=torch.float32))

        if learn_friction:
            # 轮胎摩擦系数，用于模拟侧向滑移
            self.friction = nn.Parameter(
                torch.tensor(0.9, dtype=torch.float32)  # 干燥路面约0.9
            )
        else:
            self.register_buffer('friction', torch.tensor(0.9, dtype=torch.float32))

    def state_transition(self, state, input, t=None):
        r'''
        带侧向滑移的自行车模型（更接近真实车辆动力学）
        '''
        # 处理输入形状
        batch_mode = state.dim() > 1
        
        if batch_mode:
            # 批次模式: [batch, 5]
            batch_size = state.shape[0]
            
            # 分解状态向量
            x = state[:, 0]
            y = state[:, 1]
            theta = state[:, 2]
            velocity = state[:, 3]
            steering = state[:, 4]
            
            # 确保输入形状正确
            if input.dim() == 2 and input.shape[1] == 2:
                acceleration = input[:, 0]
                steering_rate = input[:, 1]
            else:
                # 如果输入形状异常，使用默认值
                acceleration = torch.zeros(batch_size, device=state.device)
                steering_rate = torch.zeros(batch_size, device=state.device)
        else:
            # 单样本模式: [5]
            x, y, theta, velocity, steering = state
            acceleration, steering_rate = input

        # 限制转向角范围
        steering = torch.clamp(steering, -self.max_steering, self.max_steering)

        # 限制速度范围（防止反向和过大速度）
        velocity = torch.clamp(velocity, -10.0, 30.0)

        # 考虑摩擦力的修正（简化版）
        friction_effect = torch.clamp(self.friction, 0.1, 1.0)
        wheelbase_effect = self.wheelbase
        
        # 确保可学习参数的形状与批次大小匹配
        if batch_mode:
            # 扩展标量参数到批次大小
            if friction_effect.dim() == 0:
                friction_effect = friction_effect.expand(batch_size)
            elif friction_effect.shape[0] == 1:
                friction_effect = friction_effect.repeat(batch_size)
            
            if wheelbase_effect.dim() == 0:
                wheelbase_effect = wheelbase_effect.expand(batch_size)
            elif wheelbase_effect.shape[0] == 1:
                wheelbase_effect = wheelbase_effect.repeat(batch_size)
            
            # 确保加速和转向率的形状完全匹配批次大小
            if acceleration.dim() == 0:
                acceleration = acceleration.expand(batch_size)
            if steering_rate.dim() == 0:
                steering_rate = steering_rate.expand(batch_size)
                
            # 强制形状匹配
            acceleration = acceleration.expand_as(velocity)
            steering_rate = steering_rate.expand_as(velocity)
        else:
            # 单样本模式：确保参数是标量
            if friction_effect.shape:  # 如果是张量，取第一个元素
                friction_effect = friction_effect[0]
            if wheelbase_effect.shape:  # 如果是张量，取第一个元素
                wheelbase_effect = wheelbase_effect[0]

        # 基本运动学
        dx = velocity * torch.cos(theta) * friction_effect
        dy = velocity * torch.sin(theta) * friction_effect
        dtheta = (velocity / wheelbase_effect) * torch.tan(steering) * friction_effect

        dvelocity = acceleration
        dsteering = steering_rate

        # 确保所有导数项形状匹配
        if batch_mode:
            # 强制所有导数项形状一致
            dx = dx.expand_as(velocity)
            dy = dy.expand_as(velocity)
            dtheta = dtheta.expand_as(velocity)
            dvelocity = dvelocity.expand_as(velocity)
            dsteering = dsteering.expand_as(velocity)

            # 添加形状检查断言
            assert dx.shape == dy.shape == dtheta.shape == dvelocity.shape == dsteering.shape, \
                f"导数项形状不匹配: dx={dx.shape}, dy={dy.shape}, dtheta={dtheta.shape}, " \
                f"dvelocity={dvelocity.shape}, dsteering={dsteering.shape}"

        # 计算状态变化量
        if batch_mode:
            delta_state = torch.stack([dx, dy, dtheta, dvelocity, dsteering], dim=1)
            next_state = state + delta_state * self.dt
        else:
            delta_state = torch.stack([dx, dy, dtheta, dvelocity, dsteering])
            next_state = state + delta_state * self.dt

        return next_state

    def observation(self, state, input, t=None):
        return state


class ApolloVehicleDynamics(pp.module.NLS):
    r'''
    Apollo风格的二自由度车辆动力学模型（基于误差状态）
    基于Apollo自动驾驶平台的车辆动力学模型实现
    
    状态向量: [横向误差, 横向误差变化速率, 航向角误差, 航向角误差变化率, 纵向位置误差, 纵向速度误差]
    - lateral_error: 车辆横向位置误差 (m)
    - lateral_error_rate: 横向位置误差变化率 (m/s)
    - heading_error: 车辆航向角误差 (rad)
    - heading_error_rate: 航向角误差变化率 (rad/s)
    - longitudinal_error: 车辆纵向位置误差 (m)
    - longitudinal_speed_error: 纵向速度误差 (m/s)
    
    控制向量: [acceleration, steering_rate]
    - acceleration: 纵向加速度 (m/s^2)
    - steering_rate: 转向角变化率 (rad/s)
    
    物理参数:
    - wheelbase: 车辆轴距 (m)
    - mass: 车辆质量 (kg)
    - front_tire_stiffness: 前轮胎刚度 (N/rad)
    - rear_tire_stiffness: 后轮胎刚度 (N/rad)
    - center_of_mass_front: 质心到前轴距离 (m)
    - center_of_mass_rear: 质心到后轴距离 (m)
    - inertia: 车辆转动惯量 (kg·m^2)
    '''

    def __init__(self, wheelbase=2.5, dt=0.1, max_steering=0.6,
                 learn_params=True):
        super().__init__()
        self.dt = dt
        self.max_steering = max_steering
        
        # 车辆物理参数（Apollo典型值）
        self.mass = nn.Parameter(torch.tensor(1500.0, dtype=torch.float32)) if learn_params else torch.tensor(1500.0, dtype=torch.float32)
        self.front_tire_stiffness = nn.Parameter(torch.tensor(180000.0, dtype=torch.float32)) if learn_params else torch.tensor(180000.0, dtype=torch.float32)
        self.rear_tire_stiffness = nn.Parameter(torch.tensor(180000.0, dtype=torch.float32)) if learn_params else torch.tensor(180000.0, dtype=torch.float32)
        self.center_of_mass_front = nn.Parameter(torch.tensor(1.2, dtype=torch.float32)) if learn_params else torch.tensor(1.2, dtype=torch.float32)
        self.center_of_mass_rear = nn.Parameter(torch.tensor(1.3, dtype=torch.float32)) if learn_params else torch.tensor(1.3, dtype=torch.float32)
        self.inertia = nn.Parameter(torch.tensor(2500.0, dtype=torch.float32)) if learn_params else torch.tensor(2500.0, dtype=torch.float32)
        self.wheelbase = nn.Parameter(torch.tensor(wheelbase, dtype=torch.float32)) if learn_params else torch.tensor(wheelbase, dtype=torch.float32)

    def state_transition(self, state, input, t=None):
        r'''
        基于误差状态的二自由度车辆动力学模型状态转移
        考虑了轮胎侧偏角、车辆质量、转动惯量等因素
        
        状态向量: [lateral_error, lateral_error_rate, heading_error, heading_error_rate, longitudinal_error, longitudinal_speed_error]
        '''
        # 处理输入形状
        batch_mode = state.dim() > 1
        
        if batch_mode:
            # 批次模式: [batch, 6]
            batch_size = state.shape[0]
            
            # 分解误差状态向量
            lateral_error = state[:, 0]
            lateral_error_rate = state[:, 1]
            heading_error = state[:, 2]
            heading_error_rate = state[:, 3]
            longitudinal_error = state[:, 4]
            longitudinal_speed_error = state[:, 5]
            
            # 确保输入形状正确
            if input.dim() == 2 and input.shape[1] == 2:
                acceleration = input[:, 0]
                steering_rate = input[:, 1]
            else:
                # 如果输入形状异常，使用默认值
                acceleration = torch.zeros(batch_size, device=state.device)
                steering_rate = torch.zeros(batch_size, device=state.device)
        else:
            # 单样本模式: [6]
            lateral_error, lateral_error_rate, heading_error, heading_error_rate, longitudinal_error, longitudinal_speed_error = state
            acceleration, steering_rate = input

        # 车辆物理参数
        wheelbase = self.wheelbase
        mass = self.mass
        front_tire_stiffness = self.front_tire_stiffness
        rear_tire_stiffness = self.rear_tire_stiffness
        center_of_mass_front = self.center_of_mass_front
        center_of_mass_rear = self.center_of_mass_rear
        inertia = self.inertia

        # 简化的车辆动力学模型，基于误差状态
        # 假设参考轨迹的曲率为0，速度恒定
        
        # 横向动力学模型
        # 横向误差的二阶导数与横向力相关
        # 横向力与轮胎侧偏角相关
        # 轮胎侧偏角与转向角相关
        
        # 航向角误差的二阶导数与横摆力矩相关
        # 横摆力矩与前后轮侧偏力差相关
        # 前后轮侧偏力与转向角相关
        
        # 简化的状态转移方程（基于Apollo MPC控制器设计）
        # 横向误差动力学
        d_lateral_error = lateral_error_rate
        d_lateral_error_rate = (-front_tire_stiffness - rear_tire_stiffness) / (mass * wheelbase) * heading_error + \
                            (front_tire_stiffness * center_of_mass_front - rear_tire_stiffness * center_of_mass_rear) / (mass * wheelbase) * heading_error_rate + \
                            front_tire_stiffness / (mass * wheelbase) * input[:, 1] if batch_mode else front_tire_stiffness / (mass * wheelbase) * steering_rate
        
        # 航向角误差动力学
        d_heading_error = heading_error_rate
        d_heading_error_rate = (front_tire_stiffness * center_of_mass_front - rear_tire_stiffness * center_of_mass_rear) / (inertia * wheelbase) * heading_error + \
                              (-front_tire_stiffness * center_of_mass_front**2 - rear_tire_stiffness * center_of_mass_rear**2) / (inertia * wheelbase) * heading_error_rate + \
                              front_tire_stiffness * center_of_mass_front / (inertia * wheelbase) * input[:, 1] if batch_mode else front_tire_stiffness * center_of_mass_front / (inertia * wheelbase) * steering_rate
        
        # 纵向误差动力学
        d_longitudinal_error = longitudinal_speed_error
        d_longitudinal_speed_error = acceleration

        # 确保所有导数项形状匹配
        if batch_mode:
            # 扩展标量参数到批次大小
            if isinstance(d_lateral_error_rate, torch.Tensor) and d_lateral_error_rate.dim() == 0:
                d_lateral_error_rate = d_lateral_error_rate.expand(batch_size)
            if isinstance(d_heading_error_rate, torch.Tensor) and d_heading_error_rate.dim() == 0:
                d_heading_error_rate = d_heading_error_rate.expand(batch_size)
            if isinstance(d_longitudinal_speed_error, torch.Tensor) and d_longitudinal_speed_error.dim() == 0:
                d_longitudinal_speed_error = d_longitudinal_speed_error.expand(batch_size)
        
        # 计算状态变化量
        if batch_mode:
            delta_state = torch.stack([
                d_lateral_error,  # 横向误差变化率
                d_lateral_error_rate,  # 横向误差加速度
                d_heading_error,  # 航向角误差变化率
                d_heading_error_rate,  # 航向角误差加速度
                d_longitudinal_error,  # 纵向位置误差变化率
                d_longitudinal_speed_error  # 纵向速度误差变化率
            ], dim=1)
            next_state = state + delta_state * self.dt
        else:
            delta_state = torch.stack([
                d_lateral_error,  # 横向误差变化率
                d_lateral_error_rate,  # 横向误差加速度
                d_heading_error,  # 航向角误差变化率
                d_heading_error_rate,  # 航向角误差加速度
                d_longitudinal_error,  # 纵向位置误差变化率
                d_longitudinal_speed_error  # 纵向速度误差变化率
            ])
            next_state = state + delta_state * self.dt

        return next_state

    def observation(self, state, input, t=None):
        return state


if __name__ == '__main__':
    # 测试自行车模型
    print("测试自行车模型...")

    # 创建模型
    bike = BicycleModel(wheelbase=2.5, dt=0.1)

    # 测试状态
    state = torch.tensor([[0.0, 0.0, 0.0, 5.0, 0.0]])  # [x, y, theta, v, steering]
    control = torch.tensor([[0.5, 0.0]])  # [acceleration, steering_rate]

    # 前进5步
    for i in range(5):
        state, _ = bike(state, control)
        print(f"Step {i+1}: x={state[0,0].item():.2f}, y={state[0,1].item():.2f}, "
              f"theta={state[0,2].item():.2f}, v={state[0,3].item():.2f}")

    print("\n测试可学习模型...")
    learnable_bike = LearnableBicycleModel(learn_wheelbase=True, learn_friction=True)
    print(f"初始轴距: {learnable_bike.wheelbase.item():.3f}")
    print(f"初始摩擦系数: {learnable_bike.friction.item():.3f}")

    # 检查参数是否可学习
    state = torch.tensor([[0.0, 0.0, 0.0, 5.0, 0.0]])
    control = torch.tensor([[0.5, 0.0]])
    next_state, _ = learnable_bike(state, control)

    loss = next_state.sum()
    loss.backward()

    print(f"轴距梯度: {learnable_bike.wheelbase.grad}")
    print(f"摩擦系数梯度: {learnable_bike.friction.grad}")

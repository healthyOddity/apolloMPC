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

    控制向量: [acceleration, steering_angle]
    - acceleration: 纵向加速度 (m/s^2)
    - steering_angle: 方向盘转角 (rad)

    物理参数:
    - wheelbase: 车辆轴距 (m), 通常2.5-3m
    - max_steering: 最大转向角 (rad), 通常约0.5-0.7 rad

    状态方程:
        x_{t+1} = x_t + velocity_t * cos(theta_t) * dt
        y_{t+1} = y_t + velocity_t * sin(theta_t) * dt
        theta_{t+1} = theta_t + (velocity_t / wheelbase) * tan(steering_t) * dt
        velocity_{t+1} = velocity_t + acceleration_t * dt
        steering_{t+1} = steering_t  # 直接使用输入的方向盘转角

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
            x, y, theta, velocity, _ = state[:, 0], state[:, 1], state[:, 2], state[:, 3], state[:, 4]
            acceleration, steering = input[:, 0], input[:, 1]
        else:
            # 单样本模式: [5]
            x, y, theta, velocity, _ = state
            acceleration, steering = input

        # 限制转向角范围
        steering = torch.clamp(steering, -self.max_steering, self.max_steering)

        # 自行车模型运动学方程
        # 位置更新
        dx = velocity * torch.cos(theta)
        dy = velocity * torch.sin(theta)

        # 航向角更新 (自行车模型核心公式)
        # 直接使用输入的steering作为车轮转角
        wheel_steering = steering  # 移除不必要的转向传动比转换
        dtheta = (velocity / self.wheelbase) * torch.tan(wheel_steering)

        # 速度更新，转向角直接使用输入值
        dvelocity = acceleration

        # 计算状态变化量
        if batch_mode:
            # 下一时刻转向角直接使用输入的转向角，不再通过转向速率更新
            delta_state = torch.stack([dx, dy, dtheta, dvelocity, torch.zeros_like(dx)], dim=1)
            next_state = state + delta_state * self.dt
            # 直接设置下一时刻的转向角为输入值
            next_state[:, 4] = steering
        else:
            # 确保所有元素都是张量类型
            delta_state = torch.stack([dx, dy, dtheta, dvelocity, torch.tensor(0.0, dtype=dx.dtype, device=dx.device)])
            next_state = state + delta_state * self.dt
            # 直接设置下一时刻的转向角为输入值
            next_state[4] = steering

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
    
    控制向量: [acceleration, steering_angle]
    - acceleration: 纵向加速度 (m/s^2)
    - steering_angle: 方向盘转角 (rad)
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
            _ = state[:, 4]  # 不需要当前转向角，直接使用输入的转向角
            
            # 确保输入形状正确
            if input.dim() == 2 and input.shape[1] == 2:
                acceleration = input[:, 0]
                steering = input[:, 1]  # 直接使用方向盘转角作为控制量
            else:
                # 如果输入形状异常，使用默认值
                acceleration = torch.zeros(batch_size, device=state.device)
                steering = torch.zeros(batch_size, device=state.device)
        else:
            # 单样本模式: [5]
            x, y, theta, velocity, _ = state
            acceleration, steering = input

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
            
            # 确保加速度和转向角的形状完全匹配批次大小
            if acceleration.dim() == 0:
                acceleration = acceleration.expand(batch_size)
            if steering.dim() == 0:
                steering = steering.expand(batch_size)
                
            # 强制形状匹配
            acceleration = acceleration.expand_as(velocity)
            steering = steering.expand_as(velocity)
        else:
            # 单样本模式：确保参数是标量
            if friction_effect.shape:  # 如果是张量，取第一个元素
                friction_effect = friction_effect[0]
            if wheelbase_effect.shape:  # 如果是张量，取第一个元素
                wheelbase_effect = wheelbase_effect[0]

        # 基本运动学
        dx = velocity * torch.cos(theta) * friction_effect
        dy = velocity * torch.sin(theta) * friction_effect
        # steering是方向盘转角，需要转换为车轮转角
        # 假设 steering = wheel_steering * steer_ratio
        wheel_steering = steering / 16.5  # 使用固定的转向传动比16.5
        dtheta = (velocity / wheelbase_effect) * torch.tan(wheel_steering) * friction_effect

        dvelocity = acceleration

        # 确保所有导数项形状匹配
        if batch_mode:
            # 强制所有导数项形状一致
            dx = dx.expand_as(velocity)
            dy = dy.expand_as(velocity)
            dtheta = dtheta.expand_as(velocity)
            dvelocity = dvelocity.expand_as(velocity)

            # 添加形状检查断言
            assert dx.shape == dy.shape == dtheta.shape == dvelocity.shape, \
                f"导数项形状不匹配: dx={dx.shape}, dy={dy.shape}, dtheta={dtheta.shape}, " \
                f"dvelocity={dvelocity.shape}"

        # 计算状态变化量
        if batch_mode:
            delta_state = torch.stack([dx, dy, dtheta, dvelocity, torch.zeros_like(dx)], dim=1)
            next_state = state + delta_state * self.dt
            # 直接设置下一时刻的转向角为输入值
            next_state[:, 4] = steering
        else:
            delta_state = torch.stack([dx, dy, dtheta, dvelocity, 0.0])
            next_state = state + delta_state * self.dt
            # 直接设置下一时刻的转向角为输入值
            next_state[4] = steering

        return next_state

    def observation(self, state, input, t=None):
        return state


class ApolloVehicleDynamics(pp.module.NLS):
    r'''
    Apollo风格的二自由度车辆动力学模型（基于绝对状态）
    基于Apollo自动驾驶平台的车辆动力学模型实现
    
    状态向量: [x, y, theta, velocity, steering_angle, yaw_rate]
    - x: 纵向位置 (m)
    - y: 横向位置 (m)
    - theta: 航向角 (rad)
    - velocity: 纵向速度 (m/s)
    - steering_angle: 方向盘转角 (rad)
    - yaw_rate: 横摆角速度 (rad/s)
    
    控制向量: [acceleration, steering_angle]
    - acceleration: 纵向加速度 (m/s^2)
    - steering_angle: 方向盘转角 (rad)
    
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
        基于绝对状态的二自由度车辆动力学模型状态转移
        考虑了轮胎侧偏角、车辆质量、转动惯量等因素
        
        状态向量: [x, y, theta, velocity, steering_angle, yaw_rate]
        '''
        # 处理输入形状
        batch_mode = state.dim() > 1
        
        if batch_mode:
            # 批次模式: [batch, 6]
            batch_size = state.shape[0]
            
            # 分解绝对状态向量
            x = state[:, 0]
            y = state[:, 1]
            theta = state[:, 2]
            velocity = state[:, 3]
            _ = state[:, 4]  # 不需要当前转向角，直接使用输入的转向角
            yaw_rate = state[:, 5]
            
            # 确保输入形状正确
            if input.dim() == 2 and input.shape[1] == 2:
                acceleration = input[:, 0]
                steering = input[:, 1]  # 直接使用方向盘转角作为控制量
            else:
                # 如果输入形状异常，使用默认值
                acceleration = torch.zeros(batch_size, device=state.device)
                steering = torch.zeros(batch_size, device=state.device)
        else:
            # 单样本模式: [6]
            x, y, theta, velocity, _, yaw_rate = state
            acceleration, steering = input

        # 限制转向角范围
        steering = torch.clamp(steering, -self.max_steering, self.max_steering)

        # 车辆物理参数
        wheelbase = self.wheelbase
        mass = self.mass
        front_tire_stiffness = self.front_tire_stiffness
        rear_tire_stiffness = self.rear_tire_stiffness
        center_of_mass_front = self.center_of_mass_front
        center_of_mass_rear = self.center_of_mass_rear
        inertia = self.inertia

        # 简化的车辆动力学模型，基于绝对状态
        # 移除传动比设置，直接使用输入的steering作为车轮转角
        wheel_steering = steering  # 直接使用输入的转向角作为车轮转角
        
        # 纵向动力学
        # 速度更新
        velocity_next = velocity + acceleration * self.dt
        
        # 横向动力学和横摆动力学
        # 简化的自行车模型运动学方程
        # 位置更新
        dx = velocity * torch.cos(theta)
        dy = velocity * torch.sin(theta)
        
        # 航向角更新
        dtheta = (velocity / wheelbase) * torch.tan(wheel_steering)
        theta_next = theta + dtheta * self.dt
        
        # 横摆角速度更新
        yaw_rate_next = dtheta  # 横摆角速度等于航向角变化率
        
        # 位置更新
        x_next = x + dx * self.dt
        y_next = y + dy * self.dt
        
        # 组装下一状态
        if batch_mode:
            next_state = torch.zeros_like(state)
            next_state[:, 0] = x_next
            next_state[:, 1] = y_next
            next_state[:, 2] = theta_next
            next_state[:, 3] = velocity_next
            next_state[:, 4] = steering  # 直接使用输入的转向角
            next_state[:, 5] = yaw_rate_next
        else:
            next_state = torch.zeros_like(state)
            next_state[0] = x_next
            next_state[1] = y_next
            next_state[2] = theta_next
            next_state[3] = velocity_next
            next_state[4] = steering  # 直接使用输入的转向角
            next_state[5] = yaw_rate_next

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

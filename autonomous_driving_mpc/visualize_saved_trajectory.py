import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import matplotlib.pyplot as plt

# 加载保存的轨迹数据
data_path = "autonomous_driving_mpc/trajec/trajectory_data2sin.pt"
print(f"Loading trajectory data from: {data_path}")
data = torch.load(data_path)
print(f"Data keys: {data.keys()}")

# 提取数据
abs_trajectories = data['abs_trajectories']
ref_trajectories = data['ref_trajectories']
trajectories = data['trajectories']
controls = data['controls']

print(f"\nData shapes:")
print(f"  abs_trajectories: {abs_trajectories.shape}")
print(f"  ref_trajectories: {ref_trajectories.shape}")
print(f"  trajectories (error): {trajectories.shape}")
print(f"  controls: {controls.shape}")

# 绘制实际轨迹与参考轨迹的对比图
plt.figure(figsize=(14, 10))

# 提取第一条轨迹
ref_traj = ref_trajectories[0].cpu().numpy()
actual_traj = abs_trajectories[0].cpu().numpy()

# 绘制参考轨迹
plt.subplot(2, 2, 1)
plt.plot(ref_traj[:, 0], ref_traj[:, 1], 'k--', linewidth=2, label="Reference Trajectory")
plt.scatter(ref_traj[0, 0], ref_traj[0, 1], c='g', marker='s', s=100, label='Start')
plt.scatter(ref_traj[-1, 0], ref_traj[-1, 1], c='r', marker='*', s=100, label='End')
plt.xlabel('x (m)')
plt.ylabel('y (m)')
plt.title('Reference Trajectory Only')
plt.legend()
plt.grid(True)
plt.axis('equal')

# 绘制实际轨迹
plt.subplot(2, 2, 2)
plt.plot(actual_traj[:, 0], actual_traj[:, 1], 'b-', linewidth=2, label="Actual Trajectory")
plt.scatter(actual_traj[0, 0], actual_traj[0, 1], c='g', marker='s', s=100, label='Start')
plt.scatter(actual_traj[-1, 0], actual_traj[-1, 1], c='r', marker='*', s=100, label='End')
plt.xlabel('x (m)')
plt.ylabel('y (m)')
plt.title('Actual Trajectory Only')
plt.legend()
plt.grid(True)
plt.axis('equal')

# 绘制对比图
plt.subplot(2, 2, 3)
plt.plot(ref_traj[:, 0], ref_traj[:, 1], 'k--', linewidth=3, label="Reference (Sine)")
plt.plot(actual_traj[:, 0], actual_traj[:, 1], 'b-', linewidth=2, label="Actual (MPC)")
plt.scatter(ref_traj[0, 0], ref_traj[0, 1], c='g', marker='s', s=100, label='Start')
plt.scatter(ref_traj[-1, 0], ref_traj[-1, 1], c='r', marker='*', s=100, label='End')
plt.xlabel('x (m)')
plt.ylabel('y (m)')
plt.title('Reference vs Actual (Overlay)')
plt.legend()
plt.grid(True)
plt.axis('equal')

# 绘制误差随时间变化
plt.subplot(2, 2, 4)
error_traj = trajectories[0].cpu().numpy()
time_steps = range(error_traj.shape[0])
plt.plot(time_steps, error_traj[:, 0], 'b-', linewidth=2, label="Lateral Error")
plt.plot(time_steps, error_traj[:, 2], 'r-', linewidth=2, label="Heading Error")
plt.xlabel('Time Step')
plt.ylabel('Error')
plt.title('Tracking Error Over Time')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('loaded_trajectory_analysis.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n" + "="*60)
print("TRAJECTORY ANALYSIS RESULTS")
print("="*60)
print(f"\n1. Reference Trajectory:")
print(f"   - Start point: ({ref_traj[0, 0]:.2f}, {ref_traj[0, 1]:.2f})")
print(f"   - End point: ({ref_traj[-1, 0]:.2f}, {ref_traj[-1, 1]:.2f})")
print(f"   - Total length: {ref_traj[-1, 0]:.2f} m")
print(f"   - Max y (amplitude): {ref_traj[:, 1].max():.2f} m")
print(f"   - Min y: {ref_traj[:, 1].min():.2f} m")

print(f"\n2. Actual Trajectory:")
print(f"   - Start point: ({actual_traj[0, 0]:.2f}, {actual_traj[0, 1]:.2f})")
print(f"   - End point: ({actual_traj[-1, 0]:.2f}, {actual_traj[-1, 1]:.2f})")
print(f"   - Total length: {actual_traj[-1, 0]:.2f} m")
print(f"   - Max y: {actual_traj[:, 1].max():.2f} m")
print(f"   - Min y: {actual_traj[:, 1].min():.2f} m")

print(f"\n3. Tracking Error:")
print(f"   - Final lateral error: {error_traj[-1, 0]:.4f} m")
print(f"   - Final heading error: {error_traj[-1, 2]:.4f} rad")
print(f"   - Max lateral error: {error_traj[:, 0].max():.4f} m")
print(f"   - Mean lateral error: {error_traj[:, 0].mean():.4f} m")

print(f"\n4. Control Inputs:")
print(f"   - Control sequence shape: {controls.shape}")
print(f"   - Acceleration range: [{controls[0, :, 0].min():.2f}, {controls[0, :, 0].max():.2f}]")
print(f"   - Steering range: [{controls[0, :, 1].min():.2f}, {controls[0, :, 1].max():.2f}]")

print("\n" + "="*60)
print(f"Image saved as: loaded_trajectory_analysis.png")
print("="*60)

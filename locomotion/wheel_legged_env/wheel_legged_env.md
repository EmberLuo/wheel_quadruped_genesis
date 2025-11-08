# wheel_legged_env.md

## WheelLeggedEnv

WheelLeggedEnv（轮腿式四足机器人环境）是整个强化学习训练系统的核心类。它整合了之前我们讲解的所有管理器类，形成了一个完整的强化学习环境，遵循 OpenAI Gym 的接口规范。

## 基础概念解释

WheelLeggedEnv 实现了强化学习环境的标准接口：

1. **初始化（```__init__```）**：创建环境并设置参数
2. **步进（step）**：执行一个时间步的仿真和控制
3. **重置（reset）**：将环境恢复到初始状态
4. **观测（get_observations）**：获取当前状态观测值

## 整体架构

### 新的分层结构

自本次重构起，`wheel_legged_env` 按功能拆分为四个层次的子包：

- `core`：负责场景构建、机器人属性初始化以及仿真状态同步等底层设施。
- `controllers`：封装机器人执行器控制逻辑（例如 `RobotController`）。
- `managers`：管理训练循环中的高层状态，如观测、指令和终止条件。
- `services`：提供奖励计算、课程学习、域随机化等增益服务。

这种分层让训练主循环只依赖稳定的接口，便于在不影响其余组件的情况下独立演化各层功能。

```python
class WheelLeggedEnv:
    def __init__(self, ...):     # 环境初始化
    def step(self, actions):     # 执行动作并返回结果
    def reset(self):            # 重置环境
    def reset_idx(self, envs_idx):  # 重置指定环境
```

## 详细功能解析

### 1. 初始化方法 [```__init__```](file:///home/ember/GitHub/wheel_quadruped_genesis/locomotion/wheel_legged_env/wheel_legged_env.py#L65-L131)

```python
def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg,
             curriculum_cfg, domain_rand_cfg, terrain_cfg, robot_morphs="urdf",
             show_viewer=False, num_view=1, device="cuda", train_mode=True):
```

**功能**：创建并配置整个训练环境

**主要步骤**：

```python
# 1. 设置基本参数
self.num_envs = num_envs        # 并行环境数量
self.device = torch.device(device)  # 计算设备
self.mode = train_mode          # 训练/评估模式

# 2. 初始化各个管理器
self.scene_manager = SceneManager(self)
self.robot_properties_manager = RobotPropertiesManager(self)
self.command_manager = CommandManager(self)

# 3. 创建场景和机器人
self.scene_manager.create_scene(show_viewer, num_view)
self.scene_manager.add_terrain()
self.scene_manager.add_robot(robot_morphs)
self.scene_manager.build_scene()

# 4. 初始化机器人属性
self.robot_properties_manager.init_robot_properties()
self.robot_properties_manager.init_dof_limits()
self.robot_properties_manager.init_force_limits()

# 5. 初始化其他组件
self._init_reward_functions()
self.command_manager.init_command_ranges()
self._init_buffers()
self._init_terrain_data()
self._init_symmetry_indices()

# 6. 初始化功能模块
self.curriculum_learning = CurriculumLearning(self)
self.domain_randomization = DomainRandomization(self)
self.observation_manager = ObservationManager(self)
self.robot_controller = RobotController(self)
self.simulation_manager = SimulationManager(self)
self.termination_manager = TerminationManager(self)

# 7. 重置环境
self.reset()
```

### 2. 步进方法 [step](file:///home/ember/GitHub/wheel_quadruped_genesis/locomotion/wheel_legged_env/wheel_legged_env.py#L346-L470)

```python
def step(self, actions):
    """
    Execute one simulation step.
    Returns: (observations, privileged_observations, rewards, resets, extras)
    """
```

**功能**：执行一个完整的控制循环

**主要步骤**：

```python
# 1. 动作处理和控制
# 应用动作滤波，增加控制平滑性
self.filtered_actions = (
    self.action_filter_alpha * actions + 
    (1 - self.action_filter_alpha) * self.filtered_actions
)
# 执行滤波后的动作
self.robot_controller.apply_actions(self.filtered_actions)

# 2. 物理仿真步进
self.scene.step()

# 3. 更新仿真状态
self.simulation_manager.update_simulation_state()

# 4. 更新时序变量
self.episode_length_buf += 1
# 更新步态相位
self.gait_phase = (
    self.gait_phase + 
    2.0 * math.pi * self.gait_freq * self.dt
) % (2.0 * math.pi)

# 5. 更新接触状态
contact_force = self.robot.get_links_net_contact_force()
feet_contact = contact_force[:, self.feet_indices, :].norm(dim=-1) > 1.0
# 更新接触时间统计
self.feet_air_time += self.dt
self.feet_contact_time += self.dt
self.feet_air_time *= ~feet_contact
self.feet_contact_time *= feet_contact
self.last_contacts = feet_contact

# 6. 状态监控和诊断信息
self.extras.update({
    "curriculum": {  # 课程学习监控
        "progress": self.curriculum_progress,
        "mean_lin_vel_error": self.lin_vel_error.mean(),
        "mean_ang_vel_error": self.ang_vel_error.mean(),
    },
    "reward": {      # 奖励分解
        "gate_g": r_dict["gate_g"].mean(),
        "sinusoid_foot_height": r_dict["sinusoid_foot_height"].mean(),
        "anti_phase_diagonal": r_dict["anti_phase_diagonal"].mean(),
    },
    "episode": {     # 回合统计
        "survive_ratio": self.step_survive_ma,
        "linx_range_up_threshold": self.linx_range_up_threshold,
        "angv_range_up_threshold": self.angv_range_up_threshold,
    }
})

# 6. 添加噪声（如果启用）
if self.noise["use"]:
    self.base_ang_vel[:] += torch.randn_like(self.base_ang_vel) * self.noise["ang_vel"][0] + ...

# 7. 检查终止条件
if self.mode:
    self.termination_manager.check_termination()

# 8. 重置需要重置的环境
if self.mode:
    self.reset_idx(self.reset_buf.nonzero(as_tuple=False).flatten())

# 9. 计算奖励
if self.mode:
    # 使用新的门控奖励组合系统
    self.rew_buf[:] = self.reward_functions.compute_total_reward()

# 10. 课程学习更新
if self.mode:
    self.curriculum_learning.update_commands()
    # 更新课程学习进度
    self.curriculum_learning.update_curriculum_progress()
    # 每100个step更新一次控制参数和终止条件
    if self.episode_length_buf[0] % 100 == 0:
        self.curriculum_learning.update_termination_conditions()
        self.curriculum_learning.update_control_parameters()
        self.curriculum_learning.update_obstacle_gate()

# 11. 计算观测值
slice_obs = self.observation_manager.compute_observations()
self.obs_buf = self.observation_manager.update_history(slice_obs)

# 12. 返回结果
return self.obs_buf, None, self.rew_buf, self.reset_buf, self.extras
```

### 3. 重置方法 `reset` 和 `reset_idx`

```python
def reset(self):
    """Reset all environments."""
    self.reset_buf[:] = True
    self.reset_idx(torch.arange(self.num_envs, device=self.device))
    self.reset_buf[:] = 0
    return self.obs_buf, None

def reset_idx(self, envs_idx):
    """Reset specified environments with detailed state tracking.
    
    重置原因跟踪：
    - reset_cause = 0: 正常运行
    - reset_cause = 1: 回合超时
    - reset_cause = 2: 失败条件（如姿态异常、碰撞等）
    """
    # 重置状态变量
    self.base_pos[envs_idx] = 0
    self.base_quat[envs_idx] = self.initial_quat
    self.base_lin_vel[envs_idx] = 0
    self.base_ang_vel[envs_idx] = 0
    
    # 重置机器人关节
    self.robot.zero_all_dofs_velocity(envs_idx)
    
    # 重置控制缓存
    self.last_actions[envs_idx] = 0.0
    self.last_dof_vel[envs_idx] = 0.0
    
    # 重置步态参数
    self.feet_air_time[envs_idx] = 0.0
    self.feet_contact_time[envs_idx] = 0.0
    self.last_contacts[envs_idx] = False
    self.gait_phase[envs_idx] = 0.0  # 确保步态相位一致性
    
    # 重置性能统计
    if hasattr(self, 'reset_cause'):
        timeout_only = self.reset_buf.bool() & ~self.failure_mask
        self.reset_cause[timeout_only] = 1  # 超时重置
        self.reset_cause[self.failure_mask] = 2  # 失败重置
```

## 数据缓冲区初始化

```python
def _init_buffers(self):
    """Initialize observation and state buffers."""
    # 基座状态缓冲区
    self.base_lin_vel = torch.zeros((num_envs, 3))    # 线速度
    self.base_ang_vel = torch.zeros((num_envs, 3))    # 角速度
    self.base_pos = torch.zeros((num_envs, 3))        # 位置
    self.base_quat = torch.zeros((num_envs, 4))       # 姿态（四元数）

    # 关节状态缓冲区
    self.dof_pos = torch.zeros_like(self.actions)     # 关节位置
    self.dof_vel = torch.zeros_like(self.actions)     # 关节速度
    self.dof_force = torch.zeros_like(self.actions)   # 关节力

    # 观测缓冲区
    self.obs_buf = torch.zeros((num_envs, num_obs))   # 最终观测值
    self.history_obs_buf = torch.zeros((num_envs, history_length, slice_obs))  # 历史观测

    # 奖励和重置缓冲区
    self.rew_buf = torch.zeros((num_envs,))           # 奖励
    self.reset_buf = torch.ones((num_envs,))          # 重置标志
    self.episode_length_buf = torch.zeros((num_envs,)) # 回合长度

    # 命令缓冲区
    self.commands = torch.zeros((num_envs, num_commands))  # 命令
```

## 实际工作流程

```python
# 1. 创建环境
env = WheelLeggedEnv(
    num_envs=1024,           # 1024个并行环境
    env_cfg=env_cfg,         # 环境配置
    obs_cfg=obs_cfg,         # 观测配置
    reward_cfg=reward_cfg,   # 奖励配置
    # ... 其他配置
)

# 2. 训练循环
obs, _ = env.reset()  # 重置环境，获取初始观测
for epoch in range(num_epochs):
    for step in range(steps_per_epoch):
        # 获取动作（来自强化学习算法）
        actions = policy(obs)
        
        # 执行动作并获取结果
        obs, privileged_obs, rewards, resets, extras = env.step(actions)
        
        # 存储经验用于训练
        buffer.store(obs, actions, rewards, resets)
        
        # 如果有环境需要重置
        if resets.any():
            # 处理回合结束统计
            pass

# 3. 评估模式
obs, _ = env.reset()
while True:
    actions = trained_policy(obs)
    obs, _, rewards, resets, _ = env.step(actions)
    # 评估性能
```

## 设计优势

### 1. 模块化架构

```python
# 每个功能由专门的管理器负责
self.scene_manager           # 场景管理
self.robot_controller        # 机器人控制
self.simulation_manager      # 仿真状态更新
self.observation_manager     # 观测值生成
self.termination_manager     # 终止条件检查
self.reward_functions        # 奖励计算
self.command_manager         # 命令管理
self.curriculum_learning     # 课程学习
self.domain_randomization    # 域随机化
```

### 2. 批量并行处理

```python
# 同时处理1024个环境
self.base_pos = torch.zeros((1024, 3))  # 1024个机器人的位置
self.dof_pos = torch.zeros((1024, 16))  # 1024个机器人的16个关节角度
```

### 3. 标准化接口

```python
# 遵循Gym标准接口
obs, reward, done, info = env.step(action)
obs = env.reset()
```

### 4. 灵活配置

```python
# 通过多级配置字典控制所有参数
env_cfg = {
    "num_actions": 16,
    "episode_length_s": 20.0,  # 回合最大时长
    "simulate_action_latency": False,  # 动作延迟仿真开关
    "foot_link": ["FL_FOOT", "FR_FOOT", "RL_FOOT", "RR_FOOT"],
    "joint_kp": 30.0,
    "joint_kv": 0.8,
}

obs_cfg = {
    "num_obs": 48,
    "num_slice_obs": 32,
    "history_length": 5,
    "obs_scales": {
        "ang_vel": 0.25,
        "dof_pos": 1.0,
        "dof_vel": 0.05,
    },
    "noise": {
        "use": True,
        "ang_vel": [0.1, 0.05],  # [高斯噪声, 均匀噪声]
        "gravity": [0.05, 0.02],
        "dof_pos": [0.02, 0.01],
        "dof_vel": [0.1, 0.05],
    }
}

reward_cfg = {
    "gait_freq": 2.0,     # 步态频率(Hz)
    "gravity_gate_ceil": 0.7,  # 重力门控阈值
    "gait_cmd_speed_thr": 0.05,  # 步态触发速度阈值
}
```

## 工作流程图

```mermaid
graph TD
    A[WheelLeggedEnv初始化] --> B[创建场景和机器人]
    B --> C[初始化所有管理器]
    C --> D[重置环境]
    
    D --> E[训练循环开始]
    E --> F[获取策略动作]
    F --> G[应用动作控制]
    G --> H[物理仿真步进]
    H --> I[更新仿真状态]
    I --> J[检查终止条件]
    J --> K{有环境需要重置?}
    K -->|是| L[重置环境]
    K -->|否| M[继续]
    L --> M
    M --> N[计算奖励]
    N --> O[课程学习更新]
    O --> P[计算观测值]
    P --> Q[返回结果]
    Q --> R{训练继续?}
    R -->|是| E
    R -->|否| S[训练结束]
```

通过 WheelLeggedEnv，所有组件协调工作，形成了一个完整的强化学习训练环境，可以高效地训练轮腿式四足机器人的行走策略。

"""Apply leg positions and wheel speeds in the configured policy order."""


class RobotController:
    def __init__(self, env):
        self.env = env

    def apply_actions(self, actions):
        position, velocity = self.env.io.targets(actions)
        self.env.robot.control_dofs_position(position, self.env.joint_dof_idx)
        self.env.robot.control_dofs_velocity(velocity, self.env.wheel_dof_idx)

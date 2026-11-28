"""
ROS2 deployment sketch for the trained L1_RL_CBF architecture. This file is
a REFERENCE architecture, not part of the training/eval notebook -- it is
never imported or executed on Kaggle. It depends on `rclpy` and a real ROS2
install, deliberately kept out of the training loop so that training and
evaluation remain fully independent of ROS2.

Pipeline, and which component is which kind of artifact:

    perception / tracking      [ROS2 node(s), not part of this project]
            |
    state construction         [DETERMINISTIC -- this file]
            |
    nominal controller (L1)    [DETERMINISTIC -- nominal.py, ported as-is]
            |
    ONNX residual policy       [NEURAL NETWORK -- exported by rl_utils2.export_onnx();
            |                    outputs delta_u ONLY, never u_final and never the CBF]
    u_input = u_nom + delta_u  [DETERMINISTIC fusion]
            |
    CBF-QP                     [OPTIMIZATION-BASED safety filter -- cbf.py, ported as-is;
            |                    NOT baked into the ONNX graph]
    /cmd_vel                   [ROS2 publisher]

Run `pip install onnxruntime rclpy cvxpy` (or `qpsolvers`) in the ROS2
workspace before use. This node assumes a holonomic/omnidirectional base
publishing geometry_msgs/Twist(linear.x, linear.y) on /cmd_vel; adapt the
publisher for a differential-drive base if needed (out of scope here -- the
project brief is explicit that the robot stays holonomic).
"""
import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist, PoseStamped
    from nav_msgs.msg import Odometry
    HAVE_ROS2 = True
except Exception:
    HAVE_ROS2 = False
    Node = object    # allows this file to be imported/lint-checked without ROS2 installed

import onnxruntime as ort

from nominal import nominal_controller, NominalConfig
from cbf import cbf_filter, CBFConfig


class ResidualCBFNavNode(Node):
    """One control-loop tick == one call to `self.control_step()`. Everything
    physical (robot/pedestrian tracking) is expected to arrive via ROS2
    topics; everything below is exactly the same math as control.py's
    "L1_RL_CBF" branch, just without the training-time Gym plumbing."""

    def __init__(self, onnx_path: str, residual_limit: float = 0.5,
                 nominal_cfg: NominalConfig = None, cbf_cfg: CBFConfig = None,
                 control_hz: float = 4.0):
        super().__init__("residual_cbf_nav_node")
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.residual_limit = residual_limit
        self.nominal_cfg = nominal_cfg or NominalConfig()
        self.cbf_cfg = cbf_cfg or CBFConfig()

        # --- latest tracked state (filled in by perception-side callbacks) ---
        self.robot_pos = np.zeros(2); self.robot_vel = np.zeros(2); self.robot_radius = 0.3
        self.goal_pos = np.zeros(2)
        self.peds_pos = np.zeros((0, 2)); self.peds_vel = np.zeros((0, 2)); self.peds_radius = np.zeros(0)
        self.have_state = False

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.odom_sub = self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.goal_sub = self.create_subscription(PoseStamped, "/goal_pose", self._on_goal, 10)
        # self.people_sub = self.create_subscription(<tracked-people msg>, "/tracked_people", self._on_people, 10)
        self.timer = self.create_timer(1.0 / control_hz, self.control_step)

    # ---- perception callbacks (project-specific message types go here) -----
    def _on_odom(self, msg):
        self.robot_pos = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
        self.robot_vel = np.array([msg.twist.twist.linear.x, msg.twist.twist.linear.y])
        self.have_state = True

    def _on_goal(self, msg):
        self.goal_pos = np.array([msg.pose.position.x, msg.pose.position.y])

    def _build_observation(self):
        """MUST mirror crowd_env2.CrowdNavCBFEnv._observe() exactly (same
        goal-aligned rotation, same pos/vel scaling, same padding to
        max_humans, same optional u_nom append) -- any mismatch here silently
        invalidates the trained policy."""
        raise NotImplementedError("Port crowd_env2._observe() here 1:1; omitted, this file is a skeleton.")

    # ---- the control loop itself -------------------------------------------
    def control_step(self):
        if not self.have_state:
            return
        u_nom = nominal_controller(self.robot_pos, self.goal_pos, self.nominal_cfg)

        obs = self._build_observation().astype(np.float32)[None, :]
        raw = self.session.run(["raw_action"], {"obs": obs})[0][0]     # [-1,1]^2
        delta_u = np.clip(raw, -1.0, 1.0) * self.residual_limit

        u_input = u_nom + delta_u

        res = cbf_filter(u_input, self.robot_pos, self.robot_vel, self.robot_radius,
                          self.peds_pos, self.peds_vel, self.peds_radius, self.cbf_cfg)
        if res.status in ("infeasible", "solver_error"):
            self.get_logger().warn(f"CBF-QP {res.status} -- publishing zero velocity (fail safe, not silent).")
        u_safe = res.u_safe

        msg = Twist()
        msg.linear.x, msg.linear.y = float(u_safe[0]), float(u_safe[1])
        self.cmd_pub.publish(msg)


def main():
    if not HAVE_ROS2:
        raise RuntimeError("rclpy not installed -- this node is a deployment-time reference only.")
    rclpy.init()
    node = ResidualCBFNavNode(onnx_path="model_L1_RL_CBF_residual.onnx")
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

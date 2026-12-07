#!/usr/bin/env python3
"""Send one apartment Nav2 goal, then save the next head-camera frame.

Run inside the upstream Docker image after `pixi run -e ci nav rviz:=false` is
running. Uses wall-clock deadlines because simulated time may pause at startup.
"""

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose, NavigateThroughPoses
from nav_msgs.msg import Odometry
from PIL import Image as PILImage
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, JointState
from std_msgs.msg import Float64MultiArray


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def pose_dict(msg):
    p = msg.pose.pose.position
    q = msg.pose.pose.orientation
    return {"x": p.x, "y": p.y, "yaw": 2.0 * math.atan2(q.z, q.w)}


def save_rgb_png(msg, path):
    if msg.encoding != "rgb8" or msg.width <= 0 or msg.height <= 0:
        raise ValueError(f"expected nonempty rgb8 image, got {msg.encoding} {msg.width}x{msg.height}")
    raw = bytes(msg.data)
    row_bytes = msg.width * 3
    if msg.step < row_bytes or len(raw) < msg.step * msg.height:
        raise ValueError("camera image buffer is shorter than its declared shape")
    packed = b"".join(raw[y * msg.step:y * msg.step + row_bytes] for y in range(msg.height))
    PILImage.frombytes("RGB", (msg.width, msg.height), packed).save(path)


class GoalCapture(Node):
    def __init__(self, save_qpos=False, through_poses=False):
        super().__init__(
            "pre73_goal_capture",
            parameter_overrides=[Parameter("use_sim_time", value=True)],
            automatically_declare_parameters_from_overrides=True,
        )
        action_type = NavigateThroughPoses if through_poses else NavigateToPose
        action_name = "/navigate_through_poses" if through_poses else "/navigate_to_pose"
        self.client = ActionClient(self, action_type, action_name)
        self.latest_odom = None
        self.path = []
        self.record_path = False
        self.last_path_stamp = -1
        self.capture_after_ns = None
        self.post_goal_image = None
        self.image_seen = False
        self.min_up_z = 1.0
        self.latest_joints = {}
        self.save_qpos = save_qpos
        self.qpos_path = []
        self.last_qpos_time = -1.0
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(Image, "/camera/image_raw", self.on_image, qos_profile_sensor_data)
        self.create_subscription(Imu, "/imu/data", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(JointState, "/joint_states", self.on_joints, 10)
        if save_qpos:
            self.create_subscription(Float64MultiArray, "/microduck/sim_qpos", self.on_qpos, 1)

    def on_qpos(self, msg):
        if not msg.data:
            return
        sim_time = float(msg.data[0])
        if self.last_qpos_time < 0 or sim_time - self.last_qpos_time > 1e-6:
            self.qpos_path.append([sim_time, *msg.data[1:]])
            self.last_qpos_time = sim_time

    def on_odom(self, msg):
        self.latest_odom = msg
        ts = stamp_ns(msg.header.stamp)
        if self.record_path and (self.last_path_stamp < 0 or ts - self.last_path_stamp >= 100_000_000):
            self.path.append({"sim_time_ns": ts, **pose_dict(msg)})
            self.last_path_stamp = ts

    def on_image(self, msg):
        self.image_seen = True
        if self.capture_after_ns is not None and stamp_ns(msg.header.stamp) > self.capture_after_ns:
            self.post_goal_image = msg

    def on_imu(self, msg):
        q = msg.orientation
        self.min_up_z = min(self.min_up_z, 1.0 - 2.0 * (q.x * q.x + q.y * q.y))

    def on_joints(self, msg):
        self.latest_joints = dict(zip(msg.name, msg.position))


def spin_until(node, predicate, timeout_s):
    deadline = time.monotonic() + timeout_s
    while rclpy.ok() and time.monotonic() < deadline:
        if predicate():
            return True
        rclpy.spin_once(node, timeout_sec=0.2)
    return predicate()


def send_when_active(node, goal, timeout_s):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        if not node.client.wait_for_server(timeout_sec=min(1.0, remaining)):
            continue
        future = node.client.send_goal_async(goal)
        if not spin_until(node, future.done, min(10.0, remaining)):
            continue
        handle = future.result()
        if handle is not None and handle.accepted:
            return handle
        node.get_logger().info("Nav2 goal rejected during startup; retrying")
        spin_until(node, lambda: False, min(2.0, deadline - time.monotonic()))
    raise TimeoutError("Nav2 did not accept a goal before the startup deadline")


def path_length(path):
    return sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"])
               for a, b in zip(path, path[1:]))


def yaw_error(actual, target):
    return abs(math.atan2(math.sin(actual - target), math.cos(actual - target)))


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "goal": {"frame": "map", "x": args.goal_x, "y": args.goal_y, "yaw": args.goal_yaw},
        "scene": args.scene_name,
        "target_id": args.target_id,
        "policy_type": "real_policy_from_upstream_image",
        "xy_tolerance_m": args.xy_tolerance,
        "yaw_tolerance_rad": args.yaw_tolerance,
        "result": "not_started",
    }
    if args.local_inflation_radius is not None:
        record["local_inflation_radius_m"] = args.local_inflation_radius
    if args.global_inflation_radius is not None:
        record["global_inflation_radius_m"] = args.global_inflation_radius
    rclpy.init()
    node = GoalCapture(save_qpos=args.save_qpos, through_poses=bool(args.via))
    handle = None
    try:
        if not spin_until(node, lambda: node.latest_odom is not None, args.startup_timeout):
            raise TimeoutError("no /odom data")
        record["start_pose"] = pose_dict(node.latest_odom)
        if not spin_until(node, lambda: node.image_seen, args.camera_timeout):
            raise TimeoutError("no /camera/image_raw frame before navigation")
        def pose(x, y, yaw):
            msg = PoseStamped()
            msg.header.frame_id = "map"
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.pose.position.x = x
            msg.pose.position.y = y
            msg.pose.orientation.z = math.sin(yaw / 2)
            msg.pose.orientation.w = math.cos(yaw / 2)
            return msg

        if args.via:
            goal = NavigateThroughPoses.Goal()
            goal.poses = [pose(*point) for point in args.via]
            goal.poses.append(pose(args.goal_x, args.goal_y, args.goal_yaw))
            record["via"] = [{"x": x, "y": y, "yaw": yaw} for x, y, yaw in args.via]
        else:
            goal = NavigateToPose.Goal()
            goal.pose = pose(args.goal_x, args.goal_y, args.goal_yaw)
        handle = send_when_active(node, goal, args.startup_timeout)
        node.record_path = True
        node.path.append({"sim_time_ns": stamp_ns(node.latest_odom.header.stamp), **pose_dict(node.latest_odom)})
        node.last_path_stamp = node.path[-1]["sim_time_ns"]
        record["goal_accepted"] = True
        result_future = handle.get_result_async()
        if not spin_until(node, result_future.done, args.goal_timeout):
            handle.cancel_goal_async()
            raise TimeoutError("Nav2 goal result timed out; cancel requested")
        result = result_future.result()
        record["action_status"] = result.status
        record["action_result"] = str(result.result)
        record["action_succeeded"] = result.status == GoalStatus.STATUS_SUCCEEDED
        record["final_pose"] = pose_dict(node.latest_odom)
        record["final_xy_error_m"] = math.hypot(
            record["final_pose"]["x"] - args.goal_x,
            record["final_pose"]["y"] - args.goal_y,
        )
        record["final_yaw_error_rad"] = yaw_error(record["final_pose"]["yaw"], args.goal_yaw)
        node.record_path = False
        node.post_goal_image = None
        node.capture_after_ns = node.get_clock().now().nanoseconds
        if not spin_until(node, lambda: node.post_goal_image is not None, args.camera_timeout):
            raise TimeoutError("no new camera frame after Nav2 result")
        img_path = out / "head_camera_after_goal.png"
        save_rgb_png(node.post_goal_image, img_path)
        record["image"] = {
            "path": img_path.name,
            "width": node.post_goal_image.width,
            "height": node.post_goal_image.height,
            "encoding": node.post_goal_image.encoding,
            "sim_time_ns": stamp_ns(node.post_goal_image.header.stamp),
            "frame_id": node.post_goal_image.header.frame_id,
        }
        if args.head_yaw_after is not None:
            pub_head = node.create_publisher(Float64MultiArray, "/microduck/head_cmd", 10)
            if not spin_until(node, lambda: pub_head.get_subscription_count() > 0, 5.0):
                raise TimeoutError("no subscriber for /microduck/head_cmd")
            record["head_pan"] = {
                "command_rad": [0.0, args.head_pitch_after, args.head_yaw_after, 0.0],
                "head_yaw_before_rad": node.latest_joints.get("head_yaw"),
            }
            start_sim_ns = node.get_clock().now().nanoseconds
            deadline = time.monotonic() + max(20.0, args.head_settle_s * 5.0)
            cmd = Float64MultiArray(data=[0.0, args.head_pitch_after, args.head_yaw_after, 0.0])
            while rclpy.ok() and time.monotonic() < deadline:
                pub_head.publish(cmd)
                rclpy.spin_once(node, timeout_sec=0.1)
                if node.get_clock().now().nanoseconds - start_sim_ns >= args.head_settle_s * 1e9:
                    break
            else:
                raise TimeoutError("head command settling time not reached")
            record["head_pan"]["head_yaw_after_rad"] = node.latest_joints.get("head_yaw")
            node.post_goal_image = None
            node.capture_after_ns = node.get_clock().now().nanoseconds
            if not spin_until(node, lambda: node.post_goal_image is not None, args.camera_timeout):
                raise TimeoutError("no camera frame after head pan")
            pan_path = out / "head_camera_after_head_pan.png"
            save_rgb_png(node.post_goal_image, pan_path)
            record["head_pan"]["image"] = {
                "path": pan_path.name,
                "width": node.post_goal_image.width,
                "height": node.post_goal_image.height,
                "sim_time_ns": stamp_ns(node.post_goal_image.header.stamp),
            }
        record["result"] = "passed" if (
            record["action_succeeded"]
            and record["final_xy_error_m"] <= args.xy_tolerance
            and record["final_yaw_error_rad"] <= args.yaw_tolerance
        ) else "failed"
    except KeyboardInterrupt:
        record["result"] = "cancelled"
        if handle is not None:
            try:
                cancel_future = handle.cancel_goal_async()
                if spin_until(node, cancel_future.done, 5.0):
                    record["cancel_accepted"] = bool(cancel_future.result().goals_canceling)
                else:
                    record["cancel_error"] = "Nav2 cancel response timed out"
            except Exception as exc:
                record["cancel_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        record["result"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        node.get_logger().error(record["error"])
    finally:
        if node.latest_odom is not None and "final_pose" not in record:
            record["final_pose"] = pose_dict(node.latest_odom)
        record["path_length_m"] = path_length(node.path)
        record["path_sample_count"] = len(node.path)
        record["min_imu_up_z"] = node.min_up_z
        record["possible_fall_by_imu"] = node.min_up_z < 0.5
        record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        with (out / "odom_path.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["sim_time_ns", "x", "y", "yaw"])
            writer.writeheader()
            writer.writerows(node.path)
        if args.save_qpos and node.qpos_path:
            with (out / "qpos_trace.csv").open("w", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["sim_time_s", *[f"q{i}" for i in range(len(node.qpos_path[0]) - 1)]])
                writer.writerows(node.qpos_path)
            record["qpos_sample_count"] = len(node.qpos_path)
        (out / "result.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
        node.destroy_node()
        rclpy.shutdown()
    print(json.dumps(record, indent=2, ensure_ascii=False), flush=True)
    return 0 if record["result"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal-x", type=float, required=True)
    parser.add_argument("--goal-y", type=float, required=True)
    parser.add_argument("--goal-yaw", type=float, default=0.0)
    parser.add_argument("--via", action="append", default=[], type=lambda text: tuple(float(v) for v in text.split(",")),
                        help="Intermediate x,y,yaw pose; may be repeated. Uses NavigateThroughPoses.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--goal-timeout", type=float, default=300.0)
    parser.add_argument("--camera-timeout", type=float, default=90.0)
    parser.add_argument("--xy-tolerance", type=float, default=0.25)
    parser.add_argument("--yaw-tolerance", type=float, default=0.6)
    parser.add_argument("--local-inflation-radius", type=float, default=None)
    parser.add_argument("--global-inflation-radius", type=float, default=None)
    parser.add_argument("--scene-name", default="apartment")
    parser.add_argument("--target-id", default="")
    parser.add_argument("--save-qpos", action="store_true")
    parser.add_argument("--head-yaw-after", type=float, default=None,
                        help="Optional official /microduck/head_cmd yaw after the goal result")
    parser.add_argument("--head-pitch-after", type=float, default=0.0)
    parser.add_argument("--head-settle-s", type=float, default=3.0)
    args = parser.parse_args()
    if any(len(p) != 3 for p in args.via):
        parser.error("each --via must contain x,y,yaw")
    sys.exit(run(args))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Mobile B acquisition: navigate, aim, save RGB and pose evidence, return home.

Classification is intentionally offline. Navigation/capture behavior is retained
from the final experiment runner; no coordinate-derived ROI classifier is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import copy
import time
from datetime import datetime, timezone
from pathlib import Path
from ufad_scaled_route import load_points, plan_route, select_targets, select_viewpoint_rank


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def angle_error(actual, expected):
    return abs(math.atan2(math.sin(actual - expected), math.cos(actual - expected)))


def choose_order(ids, costs):
    raise RuntimeError("Use plan_route from ufad_scaled_route")


def validate_targets(requested, points):
    return select_targets(points, requested=requested)


def reached(actual, expected, xy_tolerance, yaw_tolerance):
    xy = math.hypot(actual["x"] - expected["x"], actual["y"] - expected["y"])
    yaw = angle_error(actual["yaw"], expected["yaw"])
    return xy <= xy_tolerance and yaw <= yaw_tolerance, xy, yaw


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_config(path):
    return load_points(path)[1]




class MissionBudget:
    """Wall-clock mission budget with return and cancellation reserves."""
    def __init__(self, total_s, return_s, clock=time.monotonic):
        if total_s <= return_s + 15:
            raise ValueError("mission timeout must exceed return timeout plus 15s cancellation reserve")
        self.clock = clock
        self.deadline = clock() + total_s
        self.work_deadline = self.deadline - return_s - 15.0
        self.return_deadline = self.deadline - 15.0

    def remaining(self, returning=False):
        return max(0.0, (self.return_deadline if returning else self.work_deadline) - self.clock())

    def bounded(self, requested, returning=False):
        return min(float(requested), self.remaining(returning))


def run(args):
    # ROS imports are delayed so route/validation helpers can be checked on the
    # host without the simulator or a second ROS installation.
    import rclpy
    from action_msgs.msg import GoalStatus
    from geometry_msgs.msg import PoseStamped
    from nav2_msgs.action import NavigateToPose
    from std_msgs.msg import Float64MultiArray
    from pre73_goal_capture import (
        GoalCapture, pose_dict, save_rgb_png, send_when_active, spin_until,
        stamp_ns, path_length,
    )

    manifest, points = load_points(args.config)
    selection = args.selection_mode or ("distributed_subset" if args.distributed_count else
                                        "full_scene" if args.count or not args.targets else "explicit")
    args.targets = select_targets(points, args.count, args.targets, args.distributed_count)
    select_viewpoint_rank({name: points[name] for name in args.targets}, args.viewpoint_rank)
    args.scene = args.scene or manifest.get("scene_id", "scaled_ufad")
    home = manifest.get("home", {"x": 0.0, "y": 0.0, "yaw": 0.0})
    manifest_sha256 = hashlib.sha256(Path(args.config).read_bytes()).hexdigest()
    route = plan_route(points, args.targets, home,
                       zone_order=[zone["id"] for zone in manifest.get("zones", [])])
    if args.preserve_input_order:
        if selection != "explicit":
            raise ValueError("--preserve-input-order requires explicit target IDs")
        ordered = list(args.targets)
        poses = [home, *[points[name]["body_goal"] for name in ordered], home]
        route["planned_order"] = ordered
        route["planned_round_trip_euclidean_m"] = sum(
            math.hypot(float(b["x"]) - float(a["x"]), float(b["y"]) - float(a["y"]))
            for a, b in zip(poses, poses[1:]))
        route["route_method"] = "explicit_input_order_diagnostic"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    meta = json.loads(Path(args.metadata).read_text()) if args.metadata else {}
    record = {
        "schema_version": 1,
        "started_at_utc": utc_now(),
        "scene": args.scene,
        "scene_id": manifest.get("scene_id", args.scene),
        "appearance_profile": args.appearance,
        "manifest_sha256": manifest_sha256,
        "requested_targets": args.targets,
        "target_selection": selection,
        "viewpoint_rank": args.viewpoint_rank,
        "retry_source_assessment_sha256": args.retry_source_assessment_sha256,
        "planned_order": route["planned_order"],
        "planned_round_trip_euclidean_m": route["planned_round_trip_euclidean_m"],
        "plan_compute_s": route["plan_compute_s"],
        "route_method": route["route_method"],
        "route_cost_basis": route["cost_basis"],
        "zone_order": route["zone_order"],
        "home_pose": home,
        "visited_targets": [],
        "captured_targets": [],
        "goal_tolerances": {"xy_m": args.xy_tolerance, "yaw_rad": args.yaw_tolerance},
        "capture_pose_tolerances": {"xy_m": args.capture_xy_tolerance,
                                    "yaw_rad": args.capture_yaw_tolerance},
        "max_attempts_per_target": args.max_attempts,
        "status": "starting",
        "targets": {name: {"status": "pending", "goal": points[name]["body_goal"]} for name in args.targets},
        "return_home": {"status": "not_attempted"},
        "provenance": meta,
    }
    record["method"] = args.method
    record["target_selection"] = "reproduction_subset_smoke" if args.subset_smoke else "frozen_manifest_inspection_set"
    record["inference_wall_s"] = 0.0
    mission_started_monotonic = time.monotonic()
    budget = MissionBudget(args.mission_timeout, args.return_timeout)
    record["time_budget"] = {"basis": "wall_clock", "total_s": args.mission_timeout,
                           "return_reserve_s": args.return_timeout, "cancellation_reserve_s": 15.0}
    record["segment_started_at_utc"] = record["started_at_utc"]
    if args.resume and (out / "mission.json").exists():
        prior = json.loads((out / "mission.json").read_text())
        if (prior.get("manifest_sha256") != manifest_sha256 or
            prior.get("requested_targets") != args.targets or
            prior.get("appearance_profile") != args.appearance or
            prior.get("viewpoint_rank", 1) != args.viewpoint_rank or
            prior.get("retry_source_assessment_sha256") != args.retry_source_assessment_sha256):
            raise ValueError("resume manifest, target set, viewpoint, or assessment differs from saved mission")
        record = prior
        record["resumed_at_utc"] = utc_now()
        record["segment_started_at_utc"] = record["resumed_at_utc"]
        record["return_home"] = {"status": "not_attempted"}
        record.setdefault("visited_targets", [])
        record.setdefault("captured_targets", [])
        for name in args.targets:
            entry = record["targets"][name]
            if entry.get("status") == "captured_for_human_review":
                relative_image = entry.get("image", {}).get("path")
                if not relative_image or not (out / relative_image).is_file():
                    entry["status"] = "capture_evidence_missing_retry"
                    record["captured_targets"] = [value for value in record["captured_targets"]
                                                  if value != name]
    save_json(out / "mission.json", record)

    rclpy.init()
    node = GoalCapture(save_qpos=True)
    head_pub = node.create_publisher(Float64MultiArray, "/microduck/head_cmd", 10)
    active_handle = None
    cancelled = False
    camera_model = camera_data = mujoco = None
    camera_id = -1
    if args.scene_xml:
        try:
            import mujoco
            # Match camera_node.py: the official engine corrects head-camera
            # mounting orientation in the spec before compilation.
            from microduck_sim.engine import load_scene_spec
            camera_model = load_scene_spec(args.scene_xml).compile()
            camera_data = mujoco.MjData(camera_model)
            camera_id = mujoco.mj_name2id(camera_model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
            if camera_id < 0:
                raise ValueError("head_camera is absent from MJCF")
        except Exception as exc:
            record["camera_model_error"] = f"{type(exc).__name__}: {exc}"
            camera_model = camera_data = None

    def pose(x, y, yaw):
        msg = PoseStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.orientation.z = math.sin(float(yaw) / 2)
        msg.pose.orientation.w = math.cos(float(yaw) / 2)
        return msg

    def pose_from_dict(p):
        return pose(p["x"], p["y"], p["yaw"])

    def navigate(goal_dict, timeout_s, returning=False):
        nonlocal active_handle
        operation_deadline = time.monotonic() + budget.bounded(timeout_s, returning)
        if operation_deadline <= time.monotonic():
            return {"status": "not_attempted_mission_time_limit", "goal": goal_dict}
        entry = {"started_at_utc": utc_now(), "goal": goal_dict}
        entry["started_sim_time_ns"] = (
            stamp_ns(node.latest_odom.header.stamp) if node.latest_odom is not None else None
        )
        goal = NavigateToPose.Goal()
        goal.pose = pose_from_dict(goal_dict)
        active_handle = send_when_active(node, goal, min(args.startup_timeout, max(0, operation_deadline - time.monotonic())))
        entry["goal_accepted"] = True
        result_future = active_handle.get_result_async()
        if not spin_until(node, result_future.done, max(0, operation_deadline - time.monotonic())):
            cancel_future = active_handle.cancel_goal_async()
            entry["cancel_requested"] = True
            if spin_until(node, cancel_future.done, min(5.0, max(0, budget.deadline - time.monotonic()))):
                entry["cancel_accepted"] = bool(cancel_future.result().goals_canceling)
            cancel_finished = spin_until(node, result_future.done, min(10.0, max(0, budget.deadline - time.monotonic())))
            if cancel_finished:
                response = result_future.result()
                entry["action_status"] = response.status
                entry["action_result"] = str(response.result)
            entry["status"] = "timeout" if cancel_finished else "cancel_unconfirmed"
        else:
            response = result_future.result()
            entry["action_status"] = response.status
            entry["action_result"] = str(response.result)
            entry["status"] = "succeeded" if response.status == GoalStatus.STATUS_SUCCEEDED else "failed"
        entry["final_pose"] = pose_dict(node.latest_odom)
        ok, xy, yaw = reached(entry["final_pose"], goal_dict,
                              args.xy_tolerance, args.yaw_tolerance)
        entry["final_xy_error_m"] = xy
        entry["final_yaw_error_rad"] = yaw
        if entry["status"] == "succeeded" and not ok:
            entry["status"] = "pose_outside_tolerance"
        entry["finished_at_utc"] = utc_now()
        entry["finished_sim_time_ns"] = (
            stamp_ns(node.latest_odom.header.stamp) if node.latest_odom is not None else None
        )
        entry["wall_elapsed_s"] = (
            datetime.fromisoformat(entry["finished_at_utc"])
            - datetime.fromisoformat(entry["started_at_utc"])
        ).total_seconds()
        if entry["started_sim_time_ns"] is not None and entry["finished_sim_time_ns"] is not None:
            entry["sim_elapsed_s"] = (
                entry["finished_sim_time_ns"] - entry["started_sim_time_ns"]
            ) / 1e9
        active_handle = None
        return entry

    def aim_and_capture(name, info):
        actual = pose_dict(node.latest_odom)
        target_x, target_y = (float(v) for v in info["target_xy"])
        world_yaw = math.atan2(target_y - actual["y"], target_x - actual["x"])
        head_yaw = math.atan2(math.sin(world_yaw - actual["yaw"]),
                              math.cos(world_yaw - actual["yaw"]))
        if abs(head_yaw) > 1.5:
            raise ValueError(f"{name}: required head yaw {head_yaw:.3f} rad exceeds 1.5 rad")
        if not spin_until(node, lambda: head_pub.get_subscription_count() > 0, budget.bounded(5.0)):
            raise TimeoutError("no /microduck/head_cmd subscriber")
        command = Float64MultiArray(data=[0.0, float(info.get("head_pitch", 0.0)), head_yaw, 0.0])
        start_sim_ns = node.get_clock().now().nanoseconds
        deadline = time.monotonic() + budget.bounded(args.head_timeout)
        while rclpy.ok() and time.monotonic() < deadline:
            head_pub.publish(command)
            rclpy.spin_once(node, timeout_sec=0.1)
            measured = node.latest_joints.get("head_yaw")
            enough_time = node.get_clock().now().nanoseconds - start_sim_ns >= args.head_settle_sim_s * 1e9
            if enough_time and measured is not None and angle_error(measured, head_yaw) <= args.head_tolerance:
                break
        else:
            raise TimeoutError(f"{name}: head failed to settle at requested yaw")
        after_head_pose = pose_dict(node.latest_odom)
        ok, xy, yaw = reached(after_head_pose, info["body_goal"],
                              args.xy_tolerance, args.yaw_tolerance)
        capture_pose_ok = xy <= args.capture_xy_tolerance and yaw <= args.capture_yaw_tolerance
        if node.min_up_z < 0.5:
            raise RuntimeError(f"{name}: possible fall while aiming; photograph withheld")
        node.post_goal_image = None
        node.capture_after_ns = node.get_clock().now().nanoseconds
        if not spin_until(node, lambda: node.post_goal_image is not None, budget.bounded(args.camera_timeout)):
            raise TimeoutError(f"{name}: no fresh camera frame after head settled")
        image = node.post_goal_image
        path = out / "images" / f"{name}.png"
        save_rgb_png(image, path)
        capture_time_s = stamp_ns(image.header.stamp) / 1e9
        qpos_sample = min(node.qpos_path[-30:], key=lambda row: abs(row[0] - capture_time_s)) if node.qpos_path else None
        camera_geometry = {"status": "unavailable"}
        if camera_model is not None and qpos_sample is not None:
            try:
                if len(qpos_sample) - 1 != camera_model.nq:
                    raise ValueError(f"qpos count {len(qpos_sample)-1} != MJCF nq {camera_model.nq}")
                camera_data.qpos[:] = qpos_sample[1:]
                mujoco.mj_forward(camera_model, camera_data)
                camera_geometry = {
                    "status": "projected_from_nearest_sim_qpos",
                    "position_map_m": [float(v) for v in camera_data.cam_xpos[camera_id]],
                    "rotation_map_rowmajor": [float(v) for v in camera_data.cam_xmat[camera_id]],
                    "fovy_deg": float(camera_model.cam_fovy[camera_id]),
                    "qpos_sim_time_s": qpos_sample[0],
                    "image_qpos_time_gap_s": abs(qpos_sample[0] - capture_time_s),
                }
            except Exception as exc:
                camera_geometry = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        return {
            "path": str(path.relative_to(out)),
            "width": image.width, "height": image.height,
            "encoding": image.encoding,
            "sim_time_ns": stamp_ns(image.header.stamp),
            "frame_id": image.header.frame_id,
            "capture_after_sim_time_ns": node.capture_after_ns,
            "body_pose_at_capture": after_head_pose,
            "head_command_yaw_rad": head_yaw,
            "head_measured_yaw_rad": node.latest_joints.get("head_yaw"),
            "head_measured_pitch_rad": node.latest_joints.get("head_pitch"),
            "qpos_nearest_sample": qpos_sample,
            "camera_geometry": camera_geometry,
            "host_position_map_m": info.get("host_position_map_m"),
            "viewpoint_id": info.get("selected_viewpoint", {}).get("id"),
            "target_world_yaw_rad": world_yaw,
            "body_goal_xy_error_m": xy,
            "body_goal_yaw_error_rad": yaw,
            "within_nav2_goal_tolerance_at_capture": ok,
            "capture_pose_within_original_tolerance": ok,
            "inspection_pose_deviation": {
                "xy_m": xy, "yaw_rad": yaw,
                "exceeds_original_navigation_tolerance": not ok,
                "exceeds_capture_pose_tolerance": not capture_pose_ok,
            },
            "within_capture_pose_tolerance": capture_pose_ok,
        }

    def attempt_capture(target_name, info, index):
        suffix = f"{target_name}_attempt{index}"
        capture_start = time.monotonic()
        capture_start_sim_ns = node.get_clock().now().nanoseconds
        photo = aim_and_capture(suffix, info)
        capture_wall_s = time.monotonic() - capture_start
        prediction = {"prediction": None, "confidence": None,
                      "reason": "offline_rgb_assessment_pending", "wall_s": 0.0}
        return {"attempt_index": index,
                "viewpoint_id": info.get("selected_viewpoint", {}).get("id"),
                "image": photo, "assessment": prediction,
                "capture_timing": {"capture_wall_s": capture_wall_s,
                    "capture_and_assessment_wall_s": time.monotonic() - capture_start,
                    "capture_and_assessment_sim_s": (node.get_clock().now().nanoseconds - capture_start_sim_ns)/1e9},
                "image_sha256": hashlib.sha256((out / photo["path"]).read_bytes()).hexdigest()}

    try:
        if not spin_until(node, lambda: node.latest_odom is not None, budget.bounded(args.startup_timeout)):
            raise TimeoutError("no /odom before mission")
        if not spin_until(node, lambda: node.image_seen, budget.bounded(args.camera_timeout)):
            raise TimeoutError("no /camera/image_raw before mission")
        start_pose = pose_dict(node.latest_odom)
        record["start_pose"] = start_pose
        order = record["planned_order"]
        record["status"] = "navigating"
        save_json(out / "mission.json", record)

        node.record_path = True
        node.path.append({"sim_time_ns": stamp_ns(node.latest_odom.header.stamp), **start_pose})
        node.last_path_stamp = node.path[-1]["sim_time_ns"]
        for name in order:
            if budget.remaining() <= 0:
                record["stop_reason"] = "mission_time_limit"
                break
            if node.min_up_z < 0.5:
                record["status"] = "safety_stop_possible_fall"
                record["stopped_after_target"] = name
                record["return_home"] = {"status": "not_attempted_safety_stop"}
                save_json(out / "mission.json", record)
                break
            entry = record["targets"][name]
            if entry["status"] == "captured_for_human_review":
                continue  # An interrupted run can resume without duplicate captures.
            entry["attempts"] = []
            for attempt_number in range(1, args.max_attempts + 1):
                before_samples = len(node.path)
                entry["status"] = "navigating"
                entry["navigation_goal_result"] = "in_progress"
                entry["attempts"].append({"status": "in_progress", "goal": points[name]["body_goal"],
                    "attempt_number": attempt_number, "started_at_utc": utc_now()})
                record["active_target"] = name
                save_json(out / "mission.json", record)
                attempt = navigate(points[name]["body_goal"], args.goal_timeout)
                attempt["attempt_number"] = attempt_number
                attempt["path_length_m"] = path_length(node.path[max(before_samples - 1, 0):])
                entry["attempts"][-1] = attempt
                entry["navigation_goal_result"] = attempt["status"]
                save_json(out / "mission.json", record)
                if attempt["status"] == "succeeded":
                    if name not in record["visited_targets"]:
                        record["visited_targets"].append(name)
                    break
                if attempt["status"] == "cancel_unconfirmed":
                    break
            else:
                entry["status"] = "navigation_failed"
                save_json(out / "mission.json", record)
                continue  # Confirmed goal completion/cancellation allows the next target.
            if attempt["status"] == "cancel_unconfirmed":
                entry["status"] = "navigation_failed_cancel_unconfirmed"
                record["stopped_after_target"] = name
                record["return_home"] = {"status": "not_attempted_active_goal_unconfirmed"}
                save_json(out / "mission.json", record)
                break
            try:
                first = attempt_capture(name, points[name], 0)
                first["navigation"] = copy.deepcopy(attempt)
                entry["view_attempts"] = [first]
                entry["image"] = first["image"]
                entry["assessment"] = first["assessment"]

                entry["status"] = "captured_for_human_review"
                if name not in record["captured_targets"]:
                    record["captured_targets"].append(name)
            except Exception as exc:
                entry["status"] = "capture_failed"
                entry["capture_error"] = f"{type(exc).__name__}: {exc}"
                if node.latest_odom is not None:
                    observed = pose_dict(node.latest_odom)
                    _ok, _xy, _yaw = reached(observed, points[name]["body_goal"],
                                             args.xy_tolerance, args.yaw_tolerance)
                    entry["capture_failure_pose"] = observed
                    entry["inspection_pose_deviation"] = {
                        "xy_m": _xy, "yaw_rad": _yaw,
                        "exceeds_original_navigation_tolerance": not _ok,
                    }
                save_json(out / "mission.json", record)
                if record["return_home"]["status"] == "not_attempted_active_goal_unconfirmed":
                    break
                continue  # A single unusable photograph does not censor the full N.
            save_json(out / "mission.json", record)
        for name in args.targets:
            if record["targets"][name]["status"] == "pending":
                record["targets"][name]["status"] = "not_visited_after_failure"
        if record["return_home"]["status"] == "not_attempted":
            record["return_home"] = {"status": "in_progress", "started_at_utc": utc_now()}
            record["status"] = "returning_home"
            record["active_target"] = None
            save_json(out / "mission.json", record)
            try:
                record["return_home"] = navigate(home, args.return_timeout, returning=True)
            except Exception as exc:
                record["return_home"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        node.record_path = False
        record["status"] = "complete" if (
            all(item["status"] == "captured_for_human_review" for item in record["targets"].values())
            and record["return_home"]["status"] == "succeeded"
        ) else "partial_or_failed"
    except KeyboardInterrupt:
        cancelled = True
        record["status"] = "cancelled_by_operator"
        if active_handle is not None:
            try:
                pending = active_handle.cancel_goal_async()
                if spin_until(node, pending.done, 5.0):
                    record["cancel_accepted"] = bool(pending.result().goals_canceling)
            except Exception as exc:
                record["cancel_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        record["status"] = "infrastructure_or_planning_failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        node.get_logger().error(record["error"])
    finally:
        record["finished_at_utc"] = utc_now()
        record["wall_elapsed_s"] = (
            datetime.fromisoformat(record["finished_at_utc"])
            - datetime.fromisoformat(record["segment_started_at_utc"])
        ).total_seconds()
        if record["segment_started_at_utc"] != record["started_at_utc"]:
            record["wall_span_since_first_start_s"] = (
                datetime.fromisoformat(record["finished_at_utc"])
                - datetime.fromisoformat(record["started_at_utc"])
            ).total_seconds()
        if len(node.path) >= 2:
            record["sim_elapsed_s"] = (
                node.path[-1]["sim_time_ns"] - node.path[0]["sim_time_ns"]
            ) / 1e9
        record["final_pose"] = pose_dict(node.latest_odom) if node.latest_odom else None
        record["actual_path_length_m"] = path_length(node.path)
        record["min_imu_up_z"] = node.min_up_z
        record["possible_fall_by_imu"] = node.min_up_z < 0.5
        save_json(out / "mission.json", record)
        import csv
        with (out / "odom_path.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["sim_time_ns", "x", "y", "yaw"])
            writer.writeheader()
            writer.writerows(node.path)
        if node.qpos_path:
            with (out / "qpos_trace.csv").open("w", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["sim_time_s", *[f"q{i}" for i in range(len(node.qpos_path[0]) - 1)]])
                writer.writerows(node.qpos_path)
        node.destroy_node()
        rclpy.shutdown()
    print(json.dumps(record, indent=2, ensure_ascii=False), flush=True)
    return 130 if cancelled else (0 if record["status"] == "complete" else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*", help="Optional target IDs; defaults to all in the scene")
    parser.add_argument("--count", type=int, choices=(25, 50, 100),
                        help="Require and inspect all N targets in this scene")
    parser.add_argument("--distributed-count", type=int, choices=(25, 50, 100),
                        help="Nested, zone-balanced subset within a larger scene")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--scene")
    parser.add_argument("--appearance", choices=("realistic",),
                        default="realistic")
    parser.add_argument("--viewpoint-rank", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--preserve-input-order", action="store_true",
                        help="Diagnostic run: visit explicit IDs in the typed order")
    parser.add_argument("--retry-source-assessment-sha256")
    parser.add_argument("--selection-mode", choices=("retry_unassessable",))
    parser.add_argument("--resume", action="store_true", help="Skip targets already photographed in mission.json")
    parser.add_argument("--metadata")
    parser.add_argument("--method", choices=("B",), required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--subset-smoke", action="store_true")
    parser.add_argument("--inference-timeout", type=float, default=45.0)
    parser.add_argument("--mission-timeout", type=float, default=7200.0)
    parser.add_argument("--scene-xml", help="MJCF path used for camera projection metadata")
    parser.add_argument("--xy-tolerance", type=float, default=0.1)
    parser.add_argument("--yaw-tolerance", type=float, default=0.6)
    parser.add_argument("--capture-xy-tolerance", type=float, default=0.15,
                        help="Maximum body drift for a photograph; actual pose is logged")
    parser.add_argument("--capture-yaw-tolerance", type=float, default=0.8)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--goal-timeout", type=float, default=180.0)
    parser.add_argument("--return-timeout", type=float, default=180.0)
    parser.add_argument("--camera-timeout", type=float, default=30.0)
    parser.add_argument("--head-timeout", type=float, default=20.0)
    parser.add_argument("--head-settle-sim-s", type=float, default=1.0)
    parser.add_argument("--head-tolerance", type=float, default=0.2)
    args = parser.parse_args()
    if args.max_attempts < 1 or args.goal_timeout <= 0 or args.return_timeout <= 0:
        parser.error("attempts and timeouts must be positive")
    try:
        _manifest, _points = load_points(args.config)
        select_targets(_points, args.count, args.targets, args.distributed_count)
    except ValueError as exc:
        parser.error(str(exc))
    sys.exit(run(args))


if __name__ == "__main__":
    main()

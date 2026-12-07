#!/usr/bin/env python3
"""Read-only RViz markers for scaled UFAD mission progress.

The node reads a run-local scene snapshot and the atomic mission checkpoint.
It never sends motion commands or changes simulation state.
"""

import json
import os
from pathlib import Path

import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import Path as NavPath
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray


COLORS = {
    "not_selected": (0.35, 0.35, 0.35),
    "pending": (0.70, 0.70, 0.70),
    "captured_for_human_review": (0.18, 0.78, 0.40),
    "capture_failed": (1.0, 0.58, 0.12),
    "navigation_failed": (0.90, 0.22, 0.23),
    "navigation_failed_cancel_unconfirmed": (0.90, 0.15, 0.60),
    "not_visited_after_failure": (0.65, 0.45, 0.45),
}


class MissionMarkers(Node):
    def __init__(self):
        super().__init__("ufad_scaled_mission_markers")
        self.run_dir = Path(os.environ.get("UFAD_SCALED_RUN_DIR", "/results"))
        scene = json.loads((self.run_dir / "inspection_manifest.json").read_text())
        self.targets = scene["targets"]
        self.home = scene.get("home", {"x": 0.0, "y": 0.0})
        self.plan_points = []
        self.pub = self.create_publisher(MarkerArray, "/scaled_ufad/mission_status", 1)
        self.create_subscription(NavPath, "/plan", self.on_plan, 10)
        self.create_timer(0.5, self.publish_status)

    def on_plan(self, path):
        # Raise the route above the concrete floor so it remains visible in 3D.
        self.plan_points = [Point(x=pose.pose.position.x,
                                  y=pose.pose.position.y, z=0.11)
                            for pose in path.poses]

    def marker(self, namespace, identifier, kind, x, y, z, color, text=""):
        m = Marker()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = namespace
        m.id = identifier
        m.type = kind
        m.action = Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, z
        m.pose.orientation.w = 1.0
        m.color.r, m.color.g, m.color.b = color
        m.color.a = 1.0
        m.text = text
        if kind == Marker.TEXT_VIEW_FACING:
            m.scale.z = 0.32
        elif kind == Marker.SPHERE:
            m.scale.x = m.scale.y = 0.22
            m.scale.z = 0.08
        return m

    def publish_status(self):
        path = self.run_dir / "mission.json"
        if not path.is_file():
            return
        try:
            mission = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return
        entries = mission.get("targets", {})
        requested = set(mission.get("requested_targets", []))
        markers = MarkerArray()
        processed = captured = failed = 0
        for index, target in enumerate(self.targets):
            name = target["id"]
            if name in requested:
                status = entries.get(name, {}).get("status", "pending")
                if status not in ("pending", "not_visited_after_failure"):
                    processed += 1
                if status == "captured_for_human_review":
                    captured += 1
                elif status not in ("pending", "not_visited_after_failure"):
                    failed += 1
            else:
                status = "not_selected"
            view = entries.get(name, {}).get("goal") or target["viewpoints"][0]["body_goal"]
            x, y = float(view["x"]), float(view["y"])
            color = COLORS.get(status, COLORS["navigation_failed"])
            markers.markers.append(self.marker("target_status", index, Marker.SPHERE,
                                               x, y, 0.09, color))
            if name in requested:
                label = f"{name} photo" if status == "captured_for_human_review" else (
                    f"{name} hold" if status not in ("pending", "not_visited_after_failure") else name)
                markers.markers.append(self.marker("target_ids", index, Marker.TEXT_VIEW_FACING,
                                                   x, y, 0.36, color, label))
        home_x, home_y = float(self.home["x"]), float(self.home["y"])
        total = len(requested)
        label = (f"{mission.get('scene_id', '?')} {processed}/{total}"
                 f" | photos {captured} | hold {failed} | left {total - processed}")
        markers.markers.append(self.marker("mission_summary", 0, Marker.TEXT_VIEW_FACING,
                                           home_x, home_y, 0.75, (1.0, 1.0, 1.0), label))
        route = self.marker("route_preview", 0, Marker.LINE_STRIP, 0, 0, 0,
                            (0.10, 1.0, 0.20))
        if mission.get("status") == "navigating" and len(self.plan_points) > 1:
            route.scale.x = 0.055
            route.points = self.plan_points
        else:
            route.action = Marker.DELETE
        markers.markers.append(route)
        self.pub.publish(markers)


def main():
    rclpy.init()
    node = MissionMarkers()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

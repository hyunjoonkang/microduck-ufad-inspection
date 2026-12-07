#!/usr/bin/env python3
"""Publish a 3D RViz view without raised-floor panels hiding the robot.

Only visualization markers are filtered. MuJoCo contacts and Nav2 maps are
unchanged. The topic matches the established PRE-77 3D RViz configuration.
"""

import os
import time

import mujoco
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from visualization_msgs.msg import MarkerArray


class Cutaway(Node):
    def __init__(self):
        super().__init__("ufad_scaled_cutaway")
        model = mujoco.MjModel.from_xml_path(os.environ["PRE77_SCENE"])
        self.hidden = {
            geom_id for geom_id in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "")
            .startswith(("panel_", "diffuser_slot_", "roof_"))
        }
        self.pub = self.create_publisher(MarkerArray, "/pre77/visual_cutaway", 1)
        static_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.static_pub = self.create_publisher(
            MarkerArray, "/pre77/visual_cutaway_static", static_qos)
        self.create_subscription(MarkerArray, "/microduck/visual_static",
                                 self.on_static_visual, static_qos)
        self.create_subscription(MarkerArray, "/microduck/visual", self.on_visual,
                                 qos_profile_sensor_data)
        self.last_publish_wall = -1e9
        self.first = True
        self.get_logger().info(f"3D cutaway hides {len(self.hidden)} raised-floor visual geoms")

    def filter_visual(self, incoming):
        outgoing = MarkerArray()
        outgoing.markers = [marker for marker in incoming.markers
                            if not (marker.ns == "scene" and marker.id in self.hidden)]
        return outgoing

    def on_static_visual(self, incoming):
        # Keep the full snapshot retained for RViz started/reconnected later.
        # DELETEALL from a new scene/reset passes through with the snapshot.
        outgoing = self.filter_visual(incoming)
        self.static_pub.publish(outgoing)
        if self.first:
            self.get_logger().info(f"first cutaway frame: {len(outgoing.markers)} static markers")
            self.first = False

    def on_visual(self, incoming):
        now = time.monotonic()
        if now - self.last_publish_wall < 0.5:
            return
        self.last_publish_wall = now
        outgoing = self.filter_visual(incoming)
        self.pub.publish(outgoing)
        if self.first:
            self.get_logger().info(f"first cutaway frame: {len(outgoing.markers)} markers")
            self.first = False


def main():
    rclpy.init()
    node = Cutaway()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Install the pinned simulator's visualization-only overlay in a run container.

The image is immutable; this patches its disposable writable layer. Static
world markers use a retained topic, while only moving geoms use the control
loop's existing visual stream. Headless runs disable both visual streams.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

BASE_SIM_SHA = "7948d3bd2ecde9d98e09308851287a806ef294d7da4895df22647d1ad66f544e"
BASE_CONFIG_SHA = "05931e3545ac684372c75aad798ec0ebbea15a2738ab4b6fe406ce2a97049b40"
OVERLAY_VERSION = "static_markers_v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Simulator patch anchor is not unique: {before[:90]}")
    return source.replace(before, after, 1)


def patched_source(source):
    source = replace_once(source,
        "from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data",
        "from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data")
    source = replace_once(source,
        '        self.pub_vis = self.create_publisher(MarkerArray, "/microduck/visual", 1)',
        '''        self.pub_vis = self.create_publisher(MarkerArray, "/microduck/visual", 1)
        static_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_static_vis = self.create_publisher(
            MarkerArray, "/microduck/visual_static", static_qos)''')
    source = replace_once(source,
        '        self._world_geoms = self._collect_world_geoms() if gp("publish_visual") else []',
        '''        world_geoms = self._collect_world_geoms() if gp("publish_visual") else []
        self._static_world_geoms = [(g, shape) for g, shape in world_geoms
                                    if self.sim.model.geom_bodyid[g] == 0]
        self._world_geoms = [(g, shape) for g, shape in world_geoms
                            if self.sim.model.geom_bodyid[g] != 0]
        self._static_visual_dirty = bool(self._static_world_geoms)
        self.get_logger().info(
            f"Marker mode: static={len(self._static_world_geoms)} retained, "
            f"dynamic={len(self._world_geoms)}, enabled={gp('publish_visual')}")''')
    source = replace_once(source,
        '                    self._last_visual = self._last_scan = self._last_qpos = -1e9',
        '''                    self._last_visual = self._last_scan = self._last_qpos = -1e9
                    self._static_visual_dirty = bool(self._static_world_geoms)''')
    source = replace_once(source,
        '    def _publish_state(self):\n        with self._lock:\n            st = self.sim.state()',
        '''    def _publish_state(self):
        static_vis = None
        with self._lock:
            if self._static_visual_dirty:
                static_vis = self._make_static_visual()
                self._static_visual_dirty = False
            st = self.sim.state()''')
    source = replace_once(source,
        '        self.pub_clock.publish(Clock(clock=stamp))',
        '''        if static_vis is not None:
            self.pub_static_vis.publish(static_vis)
        self.pub_clock.publish(Clock(clock=stamp))''')
    helper = '''    def _make_static_visual(self):
        """Build once per scene/reset; transient-local QoS serves late viewers.

        Zero stamps use the latest transform. DELETEALL clears a prior scene
        when RViz stays open across simulator restarts. Camera and collision
        geometry are untouched; this only serializes RViz's drawing data.
        """
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        for g, shape in self._static_world_geoms:
            mk = Marker()
            mk.header.frame_id = self.odom_frame
            mk.ns = "scene"
            mk.id = int(g)
            mk.type = shape
            mk.action = Marker.ADD
            _set_pose(mk, self.sim.geom_pose(g))
            size = self.sim.model.geom_size[g]
            if shape == Marker.CUBE:
                mk.scale.x, mk.scale.y, mk.scale.z = (2 * float(v) for v in size[:3])
            elif shape == Marker.CYLINDER:
                mk.scale.x = mk.scale.y = 2 * float(size[0])
                mk.scale.z = 2 * float(size[1])
            else:
                mk.scale.x = mk.scale.y = mk.scale.z = 2 * float(size[0])
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = (
                float(v) for v in self.sim.model.geom_rgba[g])
            arr.markers.append(mk)
        return arr

'''
    source = replace_once(source, '    def _publish_visual(self, stamp, robot_poses, world):',
                          helper + '    def _publish_visual(self, stamp, robot_poses, world):')
    compile(source, "sim_node.py", "exec")
    return source


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("gui", "headless"), required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    from ament_index_python.packages import get_package_share_directory
    sim_path = Path(importlib.util.find_spec("microduck_sim.sim_node").origin)
    config_path = Path(get_package_share_directory("microduck_bringup"))/"config/sim.yaml"
    source, config = sim_path.read_bytes(), config_path.read_bytes()
    if sha(source) != BASE_SIM_SHA or sha(config) != BASE_CONFIG_SHA:
        raise ValueError("Pinned simulator/config differs; refusing to apply visualization overlay")
    patched = patched_source(source.decode()).encode()
    mode_config = config.decode()
    if args.mode == "headless":
        mode_config = replace_once(mode_config, "publish_visual: true", "publish_visual: false")
    sim_path.write_bytes(patched)
    config_path.write_text(mode_config)
    report = {"version": OVERLAY_VERSION, "mode": args.mode,
              "base_sim_sha256": sha(source), "patched_sim_sha256": sha(patched),
              "base_config_sha256": sha(config), "runtime_config_sha256": sha(mode_config.encode()),
              "overlay_sha256": sha(Path(__file__).read_bytes()),
              "static_topic": "/microduck/visual_static", "static_qos": "reliable transient_local depth=1",
              "dynamic_topic": "/microduck/visual", "static_refresh": "scene load and reset",
              "camera_physics_policy_nav_changed": False}
    args.report.write_text(json.dumps(report, indent=2)+"\n")
    args.report.with_name("runtime_sim_node.py").write_bytes(patched)
    args.report.with_name("runtime_sim.yaml").write_text(mode_config)
    print(json.dumps(report))


if __name__ == "__main__":
    main()

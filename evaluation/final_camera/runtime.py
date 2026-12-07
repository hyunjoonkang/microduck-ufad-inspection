"""Pinned static scene construction in the official Microduck runtime image."""
from __future__ import annotations
from pathlib import Path
import shutil
import sys
import tempfile

ROBOT_DIR = Path('/opt/microduck_rl/src/mjlab_microduck/robot/microduck')

class SceneRuntime:
    def __init__(self, root, manifest):
        import mujoco
        import numpy as np
        sys.path.insert(0, '/microduck_ros2/microduck_sim')
        from microduck_sim.engine import load_scene_spec
        self.root, self.manifest = Path(root), manifest
        self.assets = manifest['assets']['profiles']['realistic']
        self.tmp = tempfile.TemporaryDirectory(prefix='ufad-final-camera-')
        self.folder = Path(self.tmp.name)
        for path in ROBOT_DIR.iterdir():
            (self.folder/path.name).symlink_to(path)
        scene_folder = (self.root/self.assets['mjcf']).parent
        for path in scene_folder.iterdir():
            if path.is_file():
                dest = self.folder/path.name
                if dest.is_symlink() or dest.exists(): dest.unlink()
                shutil.copyfile(path, dest)
        self.spec = load_scene_spec(str(self.folder/'scene.xml'))
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = self.model.key_qpos[self.model.key('STAND').id]
        home = manifest['home']
        self.data.qpos[0:2] = [home['x'], home['y']]
        yaw = float(home['yaw'])
        self.data.qpos[3:7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        mujoco.mj_forward(self.model, self.data)
        head = self.model.camera('head_camera').id
        self.home_camera_origin = self.data.cam_xpos[head].copy()
        self.fovy = float(self.model.cam_fovy[head])
        self.set_optics()

    def set_optics(self):
        self.model.vis.map.znear = 0.02 / float(self.model.stat.extent)
        self.model.vis.map.zfar = 15.0 / float(self.model.stat.extent)
        self.model.vis.global_.offwidth = 640
        self.model.vis.global_.offheight = 360

    def close(self): self.tmp.cleanup()

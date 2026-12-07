#!/usr/bin/env python3
"""Require advancing real sensor streams before starting a final-evaluation mission."""
import argparse
import json
from pathlib import Path
import time


def main():
    import rclpy
    from pre73_goal_capture import GoalCapture,pose_dict,stamp_ns,save_rgb_png
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--timeout',type=float,default=120)
    args=p.parse_args();out=Path(args.out)
    rclpy.init();node=GoalCapture(save_qpos=True);node.capture_after_ns=0
    started=time.monotonic();odom_stamps=[];image_stamps=[]
    try:
        while time.monotonic()-started<args.timeout:
            rclpy.spin_once(node,timeout_sec=.1)
            if node.latest_odom:
                ts=stamp_ns(node.latest_odom.header.stamp)
                if not odom_stamps or ts!=odom_stamps[-1]:odom_stamps.append(ts)
            if node.post_goal_image:
                ts=stamp_ns(node.post_goal_image.header.stamp)
                if not image_stamps or ts!=image_stamps[-1]:image_stamps.append(ts)
            checks={'odom_advancing':len(odom_stamps)>=2 and odom_stamps[-1]-odom_stamps[0]>=200000000,
                    'camera_advancing':len(image_stamps)>=2 and image_stamps[-1]-image_stamps[0]>=50000000,
                    'qpos_advancing':len(node.qpos_path)>=2 and node.qpos_path[-1][0]-node.qpos_path[0][0]>=.2,
                    'camera_shape':node.post_goal_image is not None and (node.post_goal_image.width,node.post_goal_image.height,node.post_goal_image.encoding)==(640,360,'rgb8'),
                    'upright':node.min_up_z>.5}
            if all(checks.values()):break
        image_meta=None
        if node.post_goal_image:
            png=out.parent/'sensor_preflight.png';save_rgb_png(node.post_goal_image,png)
            image_meta={'path':png.name,'sim_time_ns':stamp_ns(node.post_goal_image.header.stamp)}
        result={'passed':all(checks.values()),'checks':checks,'wall_s':time.monotonic()-started,
                'odom_distinct_stamps':len(odom_stamps),'camera_distinct_stamps':len(image_stamps),
                'qpos_samples':len(node.qpos_path),'latest_pose':pose_dict(node.latest_odom) if node.latest_odom else None,
                'odom_first_ns':odom_stamps[0] if odom_stamps else None,'odom_last_ns':odom_stamps[-1] if odom_stamps else None,
                'qpos_first_s':node.qpos_path[0][0] if node.qpos_path else None,'qpos_last_s':node.qpos_path[-1][0] if node.qpos_path else None,
                'camera':image_meta,'min_imu_up_z':node.min_up_z,'read_only':True}
        out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
        if not result['passed']:raise SystemExit('Sensor streams are not advancing; mission not started')
    finally:node.destroy_node();rclpy.shutdown()
if __name__=='__main__':main()

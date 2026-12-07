#!/usr/bin/env python3
"""Read-only comparison of live controller/costmap settings to frozen PRE-75 YAML."""
import argparse
import json
import time
from pathlib import Path


def main():
    import yaml
    import rclpy
    from rcl_interfaces.srv import GetParameters
    from rclpy.parameter import parameter_value_to_python
    p=argparse.ArgumentParser();p.add_argument('--config',default='/results/nav2_used.yaml');p.add_argument('--out',required=True)
    args=p.parse_args();config=yaml.safe_load(Path(args.config).read_text())
    groups={
      '/controller_server': (config['controller_server']['ros__parameters'], [
        'general_goal_checker.xy_goal_tolerance','general_goal_checker.yaw_goal_tolerance',
        'FollowPath.plugin','FollowPath.desired_linear_vel','FollowPath.lookahead_dist',
        'FollowPath.use_rotate_to_heading','FollowPath.max_angular_accel',
        'FollowPath.use_velocity_scaled_lookahead_dist','FollowPath.use_collision_detection']),
      '/local_costmap/local_costmap': (config['local_costmap']['local_costmap']['ros__parameters'],[
        'robot_radius','inflation_layer.inflation_radius','inflation_layer.cost_scaling_factor']),
      '/global_costmap/global_costmap': (config['global_costmap']['global_costmap']['ros__parameters'],[
        'robot_radius','inflation_layer.inflation_radius','inflation_layer.cost_scaling_factor']),
      '/velocity_smoother':(config['velocity_smoother']['ros__parameters'],['max_velocity','max_accel','max_decel']),
    }
    rclpy.init();node=rclpy.create_node('ufad_final_readonly_parameters');checks={}
    try:
        for name,(params,keys) in groups.items():
            client=node.create_client(GetParameters,name+'/get_parameters')
            if not client.wait_for_service(timeout_sec=30): raise TimeoutError(name+' unavailable')
            future=client.call_async(GetParameters.Request(names=keys))
            rclpy.spin_until_future_complete(node,future,timeout_sec=10)
            if not future.done():raise TimeoutError(name+' parameter read timed out')
            for key,value in zip(keys,future.result().values):
                expected=params
                for part in key.split('.'): expected=expected[part]
                actual=parameter_value_to_python(value)
                checks[name+':'+key]={'expected':expected,'actual':actual,'matches':actual==expected}
        result={'passed':all(row['matches'] for row in checks.values()),'checks':checks,'read_only':True}
        Path(args.out).write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({'passed':result['passed'],'parameter_count':len(checks)}))
        if not result['passed']: raise SystemExit('Live parameters differ from PRE-75 source')
    finally:
        node.destroy_node();rclpy.shutdown()

if __name__=='__main__':main()

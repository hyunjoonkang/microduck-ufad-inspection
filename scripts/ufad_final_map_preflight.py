#!/usr/bin/env python3
"""Validate published occupancy, origin, dimensions and immutable source maps."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path


def expected_grid(yaml_path):
    import yaml
    from PIL import Image
    path = Path(yaml_path)
    config = yaml.safe_load(path.read_text())
    image = Image.open(path.parent / config['image']).convert('L')
    width, height = image.size
    pixels = list(image.getdata())
    result = []
    for y in range(height-1, -1, -1):
        for x in range(width):
            value = pixels[y*width+x] / 255.0
            occupancy = value if config.get('negate', 0) else 1.0-value
            result.append(100 if occupancy > config['occupied_thresh'] else
                          0 if occupancy < config['free_thresh'] else -1)
    return config, width, height, result


def main():
    import rclpy
    from nav_msgs.msg import OccupancyGrid
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    parser = argparse.ArgumentParser()
    parser.add_argument('--map', default='/results/map.yaml')
    parser.add_argument('--source-dir', default='/scaled_scene')
    parser.add_argument('--out', required=True)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    config, w, h, grid = expected_grid(args.map)
    rclpy.init()
    node = rclpy.create_node('ufad_final_map_preflight')
    received = []
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(OccupancyGrid, '/map', received.append, qos)
    deadline = time.monotonic() + args.timeout
    while not received and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.5)
    if not received:
        raise RuntimeError('map not published')
    msg = received[-1]
    q = msg.info.origin.orientation
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    origin = [msg.info.origin.position.x, msg.info.origin.position.y, yaw]
    mismatches = sum(a != b for a,b in zip(grid, msg.data)) + abs(len(grid)-len(msg.data))
    files = {}
    for name in ('map.yaml', 'map.pgm'):
        source = hashlib.sha256((Path(args.source_dir)/name).read_bytes()).hexdigest()
        actual = hashlib.sha256((Path(args.map).parent/name).read_bytes()).hexdigest()
        files[name] = {'source_sha256':source, 'runtime_sha256':actual, 'preserved':source == actual}
    checks = {'resolution':abs(msg.info.resolution-config['resolution']) < 1e-8,
              'expected_resolution_002':abs(config['resolution']-0.02) < 1e-9,
              'origin':all(abs(float(a)-float(b)) < 1e-7 for a,b in zip(origin,config['origin'])),
              'dimensions':[msg.info.width,msg.info.height] == [w,h],
              'occupancy':mismatches == 0, 'frame':msg.header.frame_id == 'map',
              'source_files':all(f['preserved'] for f in files.values())}
    report = {'topic':'/map', 'checks':checks, 'passed':all(checks.values()),
              'published_resolution_m':msg.info.resolution, 'origin':origin,
              'width_cells':msg.info.width, 'height_cells':msg.info.height,
              'mismatched_cells':mismatches, 'files':files,
              'occupancy_sha256':hashlib.sha256(bytes(v+1 for v in msg.data)).hexdigest()}
    Path(args.out).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    node.destroy_node(); rclpy.shutdown()
    if not report['passed']:
        raise SystemExit('Published map differs from frozen source')


if __name__ == '__main__':
    main()

# How the inspection system works

![Architecture: scene inputs, mission planning, robot simulation, RGB assessment and evidence](assets/architecture.png)

The system connects a known facility model to mobile image acquisition and offline visual assessment. A target is a wall penetration where a conduit passes through the enclosure. The two visual states are **sealed** (finishing material present) and **missing** (finishing material absent). These labels describe visible appearance, not measured airtightness or fire resistance.

## From a facility model to a mission

| Component | Input | Work performed | Output |
|---|---|---|---|
| Scene generation | Facility geometry, equipment layout, target specification | Creates the floor, walls, internal enclosed obstacles, supports, trays, cables and penetration assemblies | MuJoCo MJCF, occupancy map, target manifest |
| Visit order | Selected targets, capture poses, home pose | Nearest-neighbor initialization and up to three 2-opt passes, using straight-line distances | Ordered target IDs and capture goals |
| Mission runner | Ordered goals and per-goal time limit | Sends a goal, checks arrival, aims the camera, saves a photo, logs failure if necessary, and proceeds to the next target | Capture records, trajectory, timing and return status |
| Nav2 | Goal, map, virtual laser scan, simulation pose | Builds costmaps, plans an obstacle-aware route with NavFn A*, and follows it using Regulated Pure Pursuit and a velocity smoother | Linear and angular velocity commands |
| Locomotion and simulation | Velocity command, IMU and joint state | The Pollen v8 ONNX policy generates joint targets at 50 Hz; MuJoCo and BAM calculate motion, contact and actuation | Robot motion, sensors and camera images |
| RGB assessment | Saved RGB, frozen detector/classifier and decision policy | Detects penetration candidates, selects a candidate or withholds a decision, crops the predicted box and classifies its state | Bounding box, crop, probabilities, state or hold reason |
| Evaluation | Predictions, target IDs, capture metadata and separate ground truth | Checks both target identity and state; counts uncaptured and withheld cases | Per-target evidence and condition-level tables |

The visit-order polyline is **not** the path followed by the robot. It connects capture poses to define sequence. Nav2 plans the route for each segment around obstacles. The order heuristic does not guarantee the globally shortest tour.

## Sensor and control connections

| Signal | Source → destination | Purpose |
|---|---|---|
| `/cmd_vel` | Nav2 → walking policy | Desired forward and turning velocity |
| Joint-angle targets | Walking policy → MuJoCo/BAM | Actuate the robot model |
| IMU and joint state | Simulation → walking policy | Feedback for balance and locomotion |
| `/scan` | Simulation → Nav2 | Virtual planar LiDAR for obstacle updates |
| Odometry and TF | Simulation → Nav2 | Ground-truth position and orientation; no AMCL/SLAM is used in this release |
| RGB and camera state | Simulation → capture logger | Save a fresh image after stopping and aiming |
| `/clock` | Simulation → ROS nodes | Simulation-time synchronization |

The virtual LiDAR is a simulation sensor; it should not be read as a claim that the physical Microduck has this sensor. A cable below the scan plane may affect foot contact without appearing as an obstacle in the planar scan.

## Fixed cameras and mobile observation

The fixed-camera renderer uses the same target geometry and camera optics. A0 is at the entrance. A1, A2 and A4 use one, two or four installed camera positions. Candidate locations are assessed geometrically using distance, angle, expected target size, occlusion and rotation range. A greedy coverage procedure adds cameras; A1 is a subset of A2, which is a subset of A4. Each target is assigned one camera and one directed view.

Mobile B travels to the predefined capture poses. Fixed A and mobile B save full RGB images and use the **same detector, classifier and decision policy**. The fixed camera is allowed to aim at its assigned target; it does not move between installations.

## What information enters the image model?

```mermaid
flowchart LR
    A[Saved full RGB image] --> B[YOLO26n: penetration boxes]
    B --> C{Candidate and quality checks}
    C -->|valid candidate| D[Predicted box + margin]
    D --> E[224 × 224 crop]
    E --> F[YOLO26n-cls]
    F --> G{Confidence check}
    G -->|accepted| H[sealed / missing]
    C -->|ambiguous or insufficient| I[hold]
    G -->|insufficient confidence| I
```

Inference receives RGB, model weights and the frozen policy. It does not receive target coordinates, camera pose, simulator joint configuration, or the ground-truth label. A target ID links a prediction to its capture record outside the inference function.

The independent evaluation can reconstruct the visible target from segmentation and saved camera state. This is how it checks whether the selected box belongs to the intended penetration. A correct state on the wrong penetration does not count as a correct inspection.

Image analysis is performed **after acquisition** on saved photos. The final experiments do not establish an online detector-controlled navigation or active-viewpoint policy.

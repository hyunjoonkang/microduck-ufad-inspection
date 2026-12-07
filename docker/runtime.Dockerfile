# Build locally. Robot meshes and policy assets have their own distribution terms.
# This recipe intentionally fetches them from the original publishers.
FROM ubuntu:24.04
ARG PIXI_VERSION=v0.84.2
ARG ROS_PORT_COMMIT=c967f5cc6616de1efa507108306164747f05597b
ARG ROBOT_COMMIT=bae39f5900b318f7e87fc485c30a31213cfa14eb
ARG POLICY_REVISION=665ae4eb20bfe13bca1ef4ea6d4bb6b4a096e448
ENV DEBIAN_FRONTEND=noninteractive PIXI_HOME=/opt/pixi PATH=/opt/pixi/bin:$PATH \
    MICRODUCK_RL_PATH=/opt/microduck_rl MICRODUCK_POLICIES_PATH=/opt/microduck-policies \
    PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git python3 libgl1 libegl1 libxkbcommon-x11-0 libxcb-cursor0 \
    libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 \
    libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/pixi/bin \
    && curl -fLsS "https://github.com/prefix-dev/pixi/releases/download/${PIXI_VERSION}/pixi-x86_64-unknown-linux-musl.tar.gz" | tar -xz -C /opt/pixi/bin
RUN git clone https://github.com/Arjunros/microduck_ros2.git /microduck_ros2 \
    && git -C /microduck_ros2 checkout --detach "$ROS_PORT_COMMIT" \
    && git clone https://github.com/pollen-robotics/microduck_rl.git /opt/microduck_rl \
    && git -C /opt/microduck_rl checkout --detach "$ROBOT_COMMIT"
WORKDIR /microduck_ros2
COPY docker/pixi.toml docker/pixi.lock ./
RUN pixi install -e ci --locked
RUN pixi run -e ci python -c "from huggingface_hub import snapshot_download; snapshot_download('pollen-robotics/microduck-policies',revision='$POLICY_REVISION',local_dir='/opt/microduck-policies')"
COPY simulation/pre75_overlay/engine.py microduck_sim/microduck_sim/engine.py
COPY simulation/pre75_overlay/sim_node.py microduck_sim/microduck_sim/sim_node.py
RUN sed -i 's/publish_debug: false/publish_debug: true/' microduck_bringup/config/sim.yaml \
    && pixi run -e ci build && pixi run -e ci map
CMD ["pixi", "run", "-e", "ci", "sim"]

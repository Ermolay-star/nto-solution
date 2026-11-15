FROM osrf/ros:jazzy-desktop-full-noble@sha256:4b7472825d2789f67435d401b6e0fe247b1bf1a5b6182b357f0c967a00f38185

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ros-jazzy-ros-gz \
      ros-jazzy-robot-state-publisher \
      ros-jazzy-nav2-map-server \
      ros-jazzy-nav2-msgs \
      ros-jazzy-nav2-lifecycle-manager \
      python3-opencv \
      python3-gtsam \
      python3-yaml \
      tmux \
    && rm -rf /var/lib/apt/lists/*

RUN echo "source /opt/ros/jazzy/setup.bash" >> /etc/bash.bashrc
RUN echo 'if [ -f /workspace/install/local_setup.bash ]; then source /workspace/install/local_setup.bash; fi' >> /etc/bash.bashrc

WORKDIR /workspace


RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ros-jazzy-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

FROM osrf/ros:jazzy-desktop-full-noble@sha256:4b7472825d2789f67435d401b6e0fe247b1bf1a5b6182b357f0c967a00f38185

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=jazzy \
    ROS_DOMAIN_ID=42 \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    HOME=/tmp/solution-home

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3-colcon-common-extensions=0.3.0-100 \
      python3-numpy=1:1.26.4+ds-6ubuntu1 \
      python3-opencv=4.6.0+dfsg-13.1ubuntu1 \
      python3-scipy=1.11.4-6build1 \
      python3-yaml=6.0.1-2build2 \
      ros-jazzy-cv-bridge=4.1.0-1noble.20260911.143610 \
      ros-jazzy-nav2-msgs \
      ros-jazzy-rmw-cyclonedds-cpp=2.2.4-1noble.20260911.095700 \
      ros-jazzy-tf2-ros \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /workspace /tmp/solution-home \
    && chown 1000:1000 /tmp/solution-home

COPY --chown=1000:1000 src/ /workspace/src/

USER 1000:1000
WORKDIR /workspace
ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["bash", "-lc", "exec sleep infinity"]

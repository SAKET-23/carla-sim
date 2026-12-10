"""RTAB-Map stereo: stereo_sync -> stereo_odometry -> rtabmap (KITTI gray pairs are already rectified). Parameters follow rtabmap_demos/stereo_outdoor_demo."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    p = {
        "frame_id": "cam0",
        "subscribe_rgbd": True,
        "approx_sync": False,
        "use_sim_time": True,
        "map_negative_poses_ignored": True,
        "subscribe_odom_info": True,
        "OdomF2M/MaxSize": "1000",
        "GFTT/MinDistance": "10",
        "GFTT/QualityLevel": "0.00001",
    }
    rm = [("rgbd_image", "/stereo/rgbd_image"), ("odom", "/vo")]
    return LaunchDescription(
        [
            Node(
                package="rtabmap_sync",
                executable="stereo_sync",
                namespace="stereo",
                parameters=[{"use_sim_time": True, "approx_sync": False}],
                remappings=[
                    ("left/image_rect", "/left/image_raw"),
                    ("right/image_rect", "/right/image_raw"),
                    ("left/camera_info", "/left/camera_info"),
                    ("right/camera_info", "/right/camera_info"),
                ],
            ),
            Node(package="rtabmap_odom", executable="stereo_odometry", parameters=[p], remappings=rm),
            Node(
                package="rtabmap_slam", executable="rtabmap", parameters=[p], remappings=rm, arguments=["-d"]
            ),
        ]
    )

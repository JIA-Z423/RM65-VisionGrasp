from setuptools import find_packages, setup

package_name = "rm65_visiongrasp_ros2"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="RM65 VisionGrasp Maintainer",
    maintainer_email="todo@example.com",
    description="ROS2 wrapper package for gradually integrating the RM65 VisionGrasp prototype.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "pose_mock_publisher = rm65_visiongrasp_ros2.pose_mock_publisher:main",
        ],
    },
)

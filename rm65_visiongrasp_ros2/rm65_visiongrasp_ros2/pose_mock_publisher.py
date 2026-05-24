from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node


class PoseMockPublisher(Node):
    def __init__(self) -> None:
        super().__init__("pose_mock_publisher")
        self.publisher = self.create_publisher(PoseStamped, "/detected_object_pose", 10)
        self.timer = self.create_timer(1.0, self.publish_pose)
        self.tick = 0
        self.get_logger().info("Publishing mock PoseStamped on /detected_object_pose")

    def publish_pose(self) -> None:
        now = self.get_clock().now().to_msg()
        angle = 0.1 * float(self.tick)

        msg = PoseStamped()
        msg.header.stamp = now
        msg.header.frame_id = "camera_link"
        msg.pose.position.x = 0.30 + 0.02 * math.sin(angle)
        msg.pose.position.y = 0.05
        msg.pose.position.z = 0.45
        msg.pose.orientation.x = 0.0
        msg.pose.orientation.y = 0.0
        msg.pose.orientation.z = 0.0
        msg.pose.orientation.w = 1.0

        self.publisher.publish(msg)
        self.tick += 1


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = PoseMockPublisher()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

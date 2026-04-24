import argparse
import os

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import BetaFlightStates, PositionCommand, TRPYCommand
from rclpy.node import Node
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from scipy.io import savemat
from sensor_msgs.msg import Imu


class OdomPointSynchronizer(Node):
    def __init__(
        self,
        rosbag_path: str,
        odom_topic: str,
        control_topic: str,
        position_topic: str,
        rpm_topic: str,
        imu_topic: str,
    ):
        super().__init__("odom_point_synchronizer")

        self.odom_data = []
        self.control_F_data = []
        self.control_M_data = []
        self.rpm_data = []
        self.imu_linear_acc_data = []
        self.imu_angular_velocity_data = []
        self.position_cmd_data = []
        self.translation_cost_data = []
        self.orientation_cost_data = []
        self.timestamps = []

        self.rosbag_path = rosbag_path
        self.odom_topic = odom_topic
        self.control_topic = control_topic
        self.position_topic = position_topic
        self.rpm_topic = rpm_topic
        self.imu_topic = imu_topic

        self.start_reading_rosbag()

    def start_reading_rosbag(self) -> None:
        storage_options = StorageOptions(uri=self.rosbag_path, storage_id="sqlite3")
        converter_options = ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        )

        reader = SequentialReader()
        reader.open(storage_options, converter_options)

        self.cached_odom = None
        self.cached_control = None
        self.cached_desired = None
        self.cached_rpm = None
        self.cached_imu = None

        while reader.has_next():
            topic, data, _ = reader.read_next()

            if topic == self.odom_topic:
                self.cached_odom = deserialize_message(data, Odometry)
            elif topic == self.control_topic:
                self.cached_control = deserialize_message(data, TRPYCommand)
            elif topic == self.position_topic:
                self.cached_desired = deserialize_message(data, PositionCommand)
            elif topic == self.rpm_topic:
                self.cached_rpm = deserialize_message(data, BetaFlightStates)
            elif topic == self.imu_topic:
                self.cached_imu = deserialize_message(data, Imu)
            else:
                continue

            if (
                self.cached_odom
                and self.cached_control
                and self.cached_desired
                and self.cached_rpm
                and self.cached_imu
            ):
                self.sync_callback(
                    self.cached_odom,
                    self.cached_control,
                    self.cached_desired,
                    self.cached_rpm,
                    self.cached_imu,
                )
                self.cached_odom = None
                self.cached_control = None
                self.cached_desired = None
                self.cached_rpm = None
                self.cached_imu = None

        self.save_data_to_mat()
        self.get_logger().info("Finished reading bag and saving data.")
        self.destroy_node()
        rclpy.shutdown()

    def sync_callback(
        self,
        odom_msg: Odometry,
        control_msg: TRPYCommand,
        desired_msg: PositionCommand,
        rpm_msg: BetaFlightStates,
        imu_msg: Imu,
    ) -> None:
        if not desired_msg.points:
            self.get_logger().warn("Received PositionCommand with no points.")
            return

        pose = np.array(
            [
                odom_msg.pose.pose.position.x,
                odom_msg.pose.pose.position.y,
                odom_msg.pose.pose.position.z,
                odom_msg.twist.twist.linear.x,
                odom_msg.twist.twist.linear.y,
                odom_msg.twist.twist.linear.z,
                odom_msg.pose.pose.orientation.w,
                odom_msg.pose.pose.orientation.x,
                odom_msg.pose.pose.orientation.y,
                odom_msg.pose.pose.orientation.z,
                odom_msg.twist.twist.angular.x,
                odom_msg.twist.twist.angular.y,
                odom_msg.twist.twist.angular.z,
            ]
        )

        control_F = np.array([control_msg.thrust])
        control_M = np.array(
            [
                control_msg.angular_velocity.x,
                control_msg.angular_velocity.y,
                control_msg.angular_velocity.z,
            ]
        )
        rpm = np.array(rpm_msg.motor)
        imu_linear_acc = np.array(
            [
                imu_msg.linear_acceleration.x,
                imu_msg.linear_acceleration.y,
                imu_msg.linear_acceleration.z,
            ]
        )
        imu_angular_velocity = np.array(
            [
                imu_msg.angular_velocity.x,
                imu_msg.angular_velocity.y,
                imu_msg.angular_velocity.z,
            ]
        )

        desired = np.array(
            [
                desired_msg.position.x,
                desired_msg.position.y,
                desired_msg.position.z,
                desired_msg.velocity.x,
                desired_msg.velocity.y,
                desired_msg.velocity.z,
                desired_msg.points[0].quaternion.w,
                desired_msg.points[0].quaternion.x,
                desired_msg.points[0].quaternion.y,
                desired_msg.points[0].quaternion.z,
                desired_msg.points[0].angular_velocity.x,
                desired_msg.points[0].angular_velocity.y,
                desired_msg.points[0].angular_velocity.z,
            ]
        )

        self.odom_data.append(pose)
        self.control_F_data.append(control_F)
        self.control_M_data.append(control_M)
        self.rpm_data.append(rpm)
        self.imu_linear_acc_data.append(imu_linear_acc)
        self.imu_angular_velocity_data.append(imu_angular_velocity)
        self.position_cmd_data.append(desired)
        self.timestamps.append(
            odom_msg.header.stamp.sec + odom_msg.header.stamp.nanosec * 1e-9
        )

    def save_data_to_mat(self) -> None:
        if not self.timestamps:
            self.get_logger().info("No data to save.")
            return

        data_dict = {
            "x": np.array(self.odom_data).T,
            "F": np.array(self.control_F_data).T,
            "M": np.array(self.control_M_data).T,
            "rpm": np.array(self.rpm_data).T,
            "imu_linear_acc": np.array(self.imu_linear_acc_data).T,
            "imu_angular_velocity": np.array(self.imu_angular_velocity_data).T,
            "xref": np.array(self.position_cmd_data).T,
            "translation_cost": np.array(self.translation_cost_data).T,
            "orientation_cost": np.array(self.orientation_cost_data).T,
            "timestamps": self.timestamps,
        }

        folder_name = os.path.basename(os.path.normpath(self.rosbag_path))
        filename = f"{folder_name}.mat"
        savemat(filename, data_dict)
        self.get_logger().info(f"Data saved to {filename}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract synchronized data from a ROS 2 bag."
    )
    parser.add_argument(
        "--bag-path",
        default="/home/fer/ws",
        help="Absolute path to the ROS 2 bag directory (default: %(default)s).",
    )
    parser.add_argument(
        "--robot-name",
        default="eagle11",
        help="Robot namespace name used to build default topics (default: %(default)s).",
    )
    parser.add_argument("--odom-topic", default=None, help="Override odometry topic.")
    parser.add_argument(
        "--control-topic", default=None, help="Override TRPY command topic."
    )
    parser.add_argument(
        "--position-topic", default=None, help="Override position command topic."
    )
    parser.add_argument(
        "--rpm-topic",
        default=None,
        help="Override BetaFlightStates topic used to extract motor RPM.",
    )
    parser.add_argument(
        "--imu-topic",
        default=None,
        help="Override sensor_msgs/Imu topic used for linear acceleration and angular velocity.",
    )
    return parser.parse_args()


def main(args=None) -> None:
    parsed_args = parse_args()

    ns = f"/{parsed_args.robot_name}"
    odom_topic = parsed_args.odom_topic or f"{ns}/odom"
    control_topic = parsed_args.control_topic or f"{ns}/trpy_cmd"
    position_topic = parsed_args.position_topic or f"{ns}/position_cmd"
    rpm_topic = parsed_args.rpm_topic or f"{ns}/betaflight"
    imu_topic = parsed_args.imu_topic or f"{ns}/imu"

    rclpy.init(args=args)
    OdomPointSynchronizer(
        rosbag_path=parsed_args.bag_path,
        odom_topic=odom_topic,
        control_topic=control_topic,
        position_topic=position_topic,
        rpm_topic=rpm_topic,
        imu_topic=imu_topic,
    )


if __name__ == "__main__":
    main()

import argparse
import os

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import AcroActuatorTelemetry, TRPYCommand
from rclpy.node import Node
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from scipy.io import savemat
from sensor_msgs.msg import Imu


class SimulationBagSynchronizer(Node):
    def __init__(
        self,
        rosbag_path: str,
        odom_topic: str,
        control_topic: str,
        imu_topic: str,
        actuator_topic: str,
        output_file: str | None,
    ):
        super().__init__("simulation_bag_synchronizer")

        self.odom_pose_data = []
        self.odom_twist_data = []
        self.odom_state_data = []
        self.trpy_thrust_data = []
        self.trpy_angular_velocity_data = []
        self.imu_linear_acc_data = []
        self.imu_angular_velocity_data = []
        self.desired_force_z_data = []
        self.ctrl_force_z_data = []
        self.act_force_z_data = []
        self.applied_force_z_data = []
        self.desired_torque_data = []
        self.ctrl_torque_data = []
        self.act_torque_data = []
        self.applied_torque_data = []
        self.desired_motor_thrust_data = []
        self.ctrl_motor_thrust_data = []
        self.act_motor_thrust_data = []
        self.applied_motor_thrust_data = []
        self.ctrl_motor_omega_data = []
        self.act_motor_omega_data = []
        self.timestamps = []

        self.rosbag_path = rosbag_path
        self.odom_topic = odom_topic
        self.control_topic = control_topic
        self.imu_topic = imu_topic
        self.actuator_topic = actuator_topic
        self.output_file = output_file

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
        self.cached_imu = None
        self.cached_actuator = None

        while reader.has_next():
            topic, data, _ = reader.read_next()

            if topic == self.odom_topic:
                self.cached_odom = deserialize_message(data, Odometry)
            elif topic == self.control_topic:
                self.cached_control = deserialize_message(data, TRPYCommand)
            elif topic == self.imu_topic:
                self.cached_imu = deserialize_message(data, Imu)
            elif topic == self.actuator_topic:
                self.cached_actuator = deserialize_message(data, AcroActuatorTelemetry)
            else:
                continue

            if (
                self.cached_odom
                and self.cached_control
                and self.cached_imu
                and self.cached_actuator
            ):
                self.sync_callback(
                    self.cached_odom,
                    self.cached_control,
                    self.cached_imu,
                    self.cached_actuator,
                )
                self.cached_odom = None
                self.cached_control = None
                self.cached_imu = None
                self.cached_actuator = None

        self.save_data_to_mat()
        self.get_logger().info("Finished reading bag and saving simulation data.")
        self.destroy_node()
        rclpy.shutdown()

    def sync_callback(
        self,
        odom_msg: Odometry,
        control_msg: TRPYCommand,
        imu_msg: Imu,
        actuator_msg: AcroActuatorTelemetry,
    ) -> None:
        odom_pose = np.array(
            [
                odom_msg.pose.pose.position.x,
                odom_msg.pose.pose.position.y,
                odom_msg.pose.pose.position.z,
                odom_msg.pose.pose.orientation.w,
                odom_msg.pose.pose.orientation.x,
                odom_msg.pose.pose.orientation.y,
                odom_msg.pose.pose.orientation.z,
            ]
        )

        odom_twist = np.array(
            [
                odom_msg.twist.twist.linear.x,
                odom_msg.twist.twist.linear.y,
                odom_msg.twist.twist.linear.z,
                odom_msg.twist.twist.angular.x,
                odom_msg.twist.twist.angular.y,
                odom_msg.twist.twist.angular.z,
            ]
        )

        odom_state = np.array(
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

        trpy_thrust = np.array([control_msg.thrust])
        trpy_angular_velocity = np.array(
            [
                control_msg.angular_velocity.x,
                control_msg.angular_velocity.y,
                control_msg.angular_velocity.z,
            ]
        )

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

        desired_force_z = np.array([actuator_msg.desired_force_z])
        ctrl_force_z = np.array([actuator_msg.ctrl_force_z])
        act_force_z = np.array([actuator_msg.act_force_z])
        applied_force_z = np.array([actuator_msg.applied_force_z])
        desired_torque = np.array(
            [
                actuator_msg.desired_torque.x,
                actuator_msg.desired_torque.y,
                actuator_msg.desired_torque.z,
            ]
        )
        ctrl_torque = np.array(
            [
                actuator_msg.ctrl_torque.x,
                actuator_msg.ctrl_torque.y,
                actuator_msg.ctrl_torque.z,
            ]
        )
        act_torque = np.array(
            [
                actuator_msg.act_torque.x,
                actuator_msg.act_torque.y,
                actuator_msg.act_torque.z,
            ]
        )
        applied_torque = np.array(
            [
                actuator_msg.applied_torque.x,
                actuator_msg.applied_torque.y,
                actuator_msg.applied_torque.z,
            ]
        )
        desired_motor_thrust = np.array(actuator_msg.desired_motor_thrust)
        ctrl_motor_thrust = np.array(actuator_msg.ctrl_motor_thrust)
        act_motor_thrust = np.array(actuator_msg.act_motor_thrust)
        applied_motor_thrust = np.array(actuator_msg.applied_motor_thrust)
        ctrl_motor_omega = np.array(actuator_msg.ctrl_motor_omega)
        act_motor_omega = np.array(actuator_msg.act_motor_omega)

        self.odom_pose_data.append(odom_pose)
        self.odom_twist_data.append(odom_twist)
        self.odom_state_data.append(odom_state)
        self.trpy_thrust_data.append(trpy_thrust)
        self.trpy_angular_velocity_data.append(trpy_angular_velocity)
        self.imu_linear_acc_data.append(imu_linear_acc)
        self.imu_angular_velocity_data.append(imu_angular_velocity)
        self.desired_force_z_data.append(desired_force_z)
        self.ctrl_force_z_data.append(ctrl_force_z)
        self.act_force_z_data.append(act_force_z)
        self.applied_force_z_data.append(applied_force_z)
        self.desired_torque_data.append(desired_torque)
        self.ctrl_torque_data.append(ctrl_torque)
        self.act_torque_data.append(act_torque)
        self.applied_torque_data.append(applied_torque)
        self.desired_motor_thrust_data.append(desired_motor_thrust)
        self.ctrl_motor_thrust_data.append(ctrl_motor_thrust)
        self.act_motor_thrust_data.append(act_motor_thrust)
        self.applied_motor_thrust_data.append(applied_motor_thrust)
        self.ctrl_motor_omega_data.append(ctrl_motor_omega)
        self.act_motor_omega_data.append(act_motor_omega)
        self.timestamps.append(
            odom_msg.header.stamp.sec + odom_msg.header.stamp.nanosec * 1e-9
        )

    def save_data_to_mat(self) -> None:
        if not self.timestamps:
            self.get_logger().info("No data to save.")
            return

        data_dict = {
            "odom_pose": np.array(self.odom_pose_data).T,
            "odom_twist": np.array(self.odom_twist_data).T,
            "x": np.array(self.odom_state_data).T,
            "trpy_thrust": np.array(self.trpy_thrust_data).T,
            "trpy_angular_velocity": np.array(self.trpy_angular_velocity_data).T,
            "F": np.array(self.trpy_thrust_data).T,
            "wd": np.array(self.trpy_angular_velocity_data).T,
            "imu_linear_acc": np.array(self.imu_linear_acc_data).T,
            "imu_angular_velocity": np.array(self.imu_angular_velocity_data).T,
            "desired_force_z": np.array(self.desired_force_z_data).T,
            "ctrl_force_z": np.array(self.ctrl_force_z_data).T,
            "act_force_z": np.array(self.act_force_z_data).T,
            "applied_force_z": np.array(self.applied_force_z_data).T,
            "desired_torque": np.array(self.desired_torque_data).T,
            "ctrl_torque": np.array(self.ctrl_torque_data).T,
            "act_torque": np.array(self.act_torque_data).T,
            "applied_torque": np.array(self.applied_torque_data).T,
            "desired_motor_thrust": np.array(self.desired_motor_thrust_data).T,
            "ctrl_motor_thrust": np.array(self.ctrl_motor_thrust_data).T,
            "act_motor_thrust": np.array(self.act_motor_thrust_data).T,
            "applied_motor_thrust": np.array(self.applied_motor_thrust_data).T,
            "ctrl_motor_omega": np.array(self.ctrl_motor_omega_data).T,
            "act_motor_omega": np.array(self.act_motor_omega_data).T,
            "timestamps": np.array(self.timestamps),
        }

        filename = self.output_file
        if not filename:
            folder_name = os.path.basename(os.path.normpath(self.rosbag_path))
            filename = f"{folder_name}_simulation.mat"

        savemat(filename, data_dict)
        self.get_logger().info(f"Simulation data saved to {filename}")


def normalize_namespace(robot_name: str) -> str:
    ns = robot_name.strip("/")
    return f"/{ns}" if ns else ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract synchronized simulation data from a ROS 2 bag."
    )
    parser.add_argument(
        "--bag-path",
        default="/home/fer/payload_transportation_ws/delay_verification_actuator_18ms_fast",
        help="Absolute path to the ROS 2 bag directory (default: %(default)s).",
    )
    parser.add_argument(
        "--robot-name",
        default="eagle11",
        help="Robot namespace used to build default topics (default: %(default)s).",
    )
    parser.add_argument("--odom-topic", default=None, help="Override odometry topic.")
    parser.add_argument(
        "--control-topic", default=None, help="Override TRPY command topic."
    )
    parser.add_argument(
        "--imu-topic",
        default=None,
        help="Override sensor_msgs/Imu topic.",
    )
    parser.add_argument(
        "--actuator-topic",
        default=None,
        help="Override AcroActuatorTelemetry topic.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Output .mat filename (default: <bag_folder>_simulation.mat).",
    )
    return parser.parse_args()


def main(args=None) -> None:
    parsed_args = parse_args()

    ns = normalize_namespace(parsed_args.robot_name)
    odom_topic = parsed_args.odom_topic or f"{ns}/odom"
    control_topic = parsed_args.control_topic or f"{ns}/trpy_cmd"
    imu_topic = parsed_args.imu_topic or f"{ns}/imu"
    actuator_topic = parsed_args.actuator_topic or f"{ns}/actuator_wrench"

    rclpy.init(args=args)
    SimulationBagSynchronizer(
        rosbag_path=parsed_args.bag_path,
        odom_topic=odom_topic,
        control_topic=control_topic,
        imu_topic=imu_topic,
        actuator_topic=actuator_topic,
        output_file=parsed_args.output_file,
    )


if __name__ == "__main__":
    main()

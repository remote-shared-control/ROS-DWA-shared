#!/usr/bin/env python

"""DWA with midpoint-vw transition detection followed by constant-speed TTC.

For each candidate, t_constant = max(t_v, t_w). Keep the midpoint substeps
through that instant for collision detection, then solve the circular/linear
motion equations from that pose with obstacles advanced to the same time.
TTC checks start at the first future static-trajectory sample, skipping the
current pose and the motion before that sample.
"""

# Author: Connor McGuile
# Feel free to use in any way.

# A custom Dynamic Window Approach implementation for use with Turtlebot.
# Obstacles are registered by a front-mounted laser and stored in a set.
# If, for testing purposes or otherwise, you do not want the laser to be used,
# disable the laserscan subscriber and create your own obstacle set in main(),
# before beginning the loop. If you do not want obstacles, create an empty set.
# Implentation based off Fox et al.'s paper, The Dynamic Window Approach to 
# Collision Avoidance (1997).
from __future__ import annotations
import rospy
from experiment_sync import ExperimentClient
import math
from bisect import bisect_left
from geometry_msgs.msg import Twist, Point
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from tf.transformations import euler_from_quaternion
from std_msgs.msg import Float32, Int32
from visualization_msgs.msg import Marker
from cal_ctime import CubeReader
from cal_ctime_midpoint import cal_time, prepare_obstacles
import numpy as np
import signal
import sys
from pynput import keyboard  # for keyboard input detect
import simpleaudio as sa
import threading
import json
from gazebo_msgs.srv import SetModelState
from gazebo_msgs.msg import ModelState
from distancetime import *
from lidar3d import *
# import argparse
# parser = argparse.ArgumentParser(description="设置参数")

# 添加参数
# parser.add_argument("--param", type=int, required=True, help="参数值")

# # 解析参数
# args = parser.parse_args()
import csv

RECORDER = True  # Enable rosbag recording.
RECORDER_CSV = False  # Set to True to enable CSV logging, False to disable
if RECORDER_CSV:
    log_dir = "/home/frienkie/rosbagpaper"
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "new_cost_log.csv")
    log_file = open(log_path, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow([
        "TIME", "v", "w",
        "to_human_cost", "speed_cost",
        "ob_cost", "final_cost"
    ])
    print("✅ CSV logging enabled")
else:
    log_writer = None
    log_file = None
    print("❌ CSV logging disabled")


class RuntimeState:
    """Keep the simulation's shared runtime state in one place."""

    def __init__(self):
        self.control_mode = 0  # 0: human control, 1: shared control
        self.save_requested = False
        self.rosbag_id = 0
        self.result_pending = True  # Handle the result only once.
        self.enable_experiment_finish = True
        self.experiment_finished = False
        self.experiment = None
        self._experiment_finish_lock = threading.Lock()

    def experiment_finish_callback(self, msg):
        with self._experiment_finish_lock:
            if (self.enable_experiment_finish and msg.data == 1
                    and not self.experiment_finished):
                self.experiment_finished = True
                print('experiment finished')

    def publish_velocity(self, publisher, velocity):
        # A finish received during DWA must also override its pending command.
        with self._experiment_finish_lock:
            if self.enable_experiment_finish and self.experiment_finished:
                velocity = Twist()
            if self.experiment is not None:
                if not self.experiment.allow_motion():
                    velocity = Twist()
                else:
                    self.experiment.note_command(velocity)
            publisher.publish(velocity)


runtime_state = RuntimeState()


class Config():
    # simulation parameters

    def __init__(self):
        # robot parameter
        #NOTE good params:
        #NOTE 0.55,0.1,1.0,1.6,3.2,0.15,0.05,0.1,1.7,2.4,0.1,3.2,0.18
        self.max_speed = 1.0  # [m/s]
        self.min_speed = -1.0  # [m/s]
        # self.max_yawrate = 1.2  # [rad/s]
        self.max_yawrate = 1.0 # [rad/s]
        self.max_accel = 2.5  # [m/ss]
        self.max_dyawrate = 3.2  # [rad/ss]
        ##################################################33
        self.v_reso = 0.1  # [m/s]
        # self.yawrate_reso = 0.1  # [rad/s]
        self.yawrate_reso = 0.1  # [rad/s]
        #######################################################
        self.dt = 0.4  # [s]
        self.dtsys = 0.1  # [s]
        self.predict_time_static = 2.4  # [s]
        # Fixed sampling intervals are prepared only once per configuration.
        times = np.append(
            np.arange(0.0, self.predict_time_static, self.dt),
            self.predict_time_static
        )
        self.trajectory_times = tuple(times.tolist())
        self.trajectory_steps = tuple(
            (t1, t1 - t0, t0 + 0.5 * (t1 - t0), True)
            for t0, t1 in zip(
                self.trajectory_times, self.trajectory_times[1:]
            )
        )
        self.predict_time = 2.4  # [s]
        self.movetimemin = 2.4  # [s]
        self.goal_radius=0.4
        #########################################
        # self.speed_cost_gain = 1.5 
        # self.obs_cost_gain = 1.0
        # self.to_human_cost_gain =0.5
        # if args.param == 1:
        #     self.to_human_cost_gain = 1.0 #lower = detour
        #     self.speed_cost_gain = 2.0 #lower = faster
        #     self.obs_cost_gain = 1.0 #lower z= fearless

        self.to_human_cost_gain = 1.0 #lower = detour
        self.speed_cost_gain = 1.5 #lower = faster
        self.obs_cost_gain = 1.0 #lower z= fearless
        self.move_obs_gain = 1.0
        # if args.param == 3:
        #     self.to_human_cost_gain = 2.0 #lower = detour
        #     self.speed_cost_gain = 1.0 #lower = faster
        #     self.obs_cost_gain = 1.0 #lower z= fearless
        # #############################
        self.robot_radius = 0.225  # [m]

        self.cube_half_size=0.15

        
        self.x = 0.0
        self.y = 0.0
        self.th = 0.0
        self.goalX = 9.0
        self.goalY = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.distance = 0.0
        self.first_time=True
        self.mindect=0.12
        self.maxdect=1.2
        self.prev_x0= 0.0
        self.prev_y0= 0.0
        self.distance0=0.0
        self.human=Twist()
        self.human.linear.x=0.0
        self.human.angular.z=0.0
        self.v=0.0
        self.w=0.0
        self.xy = []
        self._experiment_tracking = False
        self.r = rospy.Rate(20)

    # Callback for Odometry
    def assignOdomCoords(self, msg):
        # X- and Y- coords and pose of robot fed back into the robot config
        
        # 保留三位小数精度
        self.x = round(msg.pose.pose.position.x, 3)
        self.y = round(msg.pose.pose.position.y, 3)
        rot_q = msg.pose.pose.orientation
        (roll,pitch,theta) = \
            euler_from_quaternion ([rot_q.x,rot_q.y,rot_q.z,rot_q.w])
        # 保留三位小数精度
        self.th = round(theta, 3)
        self.v = msg.twist.twist.linear.x
        self.w = msg.twist.twist.angular.z
        record_robot_position(self)

    def share1(self,vel_msg):# human command get 获取人类指令

        self.human.linear.x=vel_msg.linear.x
        self.human.angular.z=vel_msg.angular.z

        # if human.linear.x<-0.08:
        #     human.linear.x=-0.08

        if self.human.linear.x<self.min_speed:
            self.human.linear.x=self.min_speed
        
        if self.human.linear.x<=0.001 and self.human.linear.x>=-0.001:
            self.human.linear.x = 0.0
        # human_angle=cal_angle(human.linear.x,human.angular.z)
        # human_r=math.atan2(human.angular.z,human.linear.x)


    # Callback for attaining goal co-ordinates from Rviz Publish Point #rviz中设置目标点
    def goalCB(self,msg):
        self.goalX = msg.point.x
        self.goalY = msg.point.y

# class Obstacles():
#     def __init__(self):
#         # Set of coordinates of obstacles in view
#         self.obst = set()
#         self.obs1 = set()
#         self.obs_last=set()
#         self.minx = 3.5
#         self.deltx = 0.15
#         self.index = 0
#         self.pattern = 0


#     def assignObs(self, msg, config):

#         deg = len(msg.ranges)   # Number of degrees - varies in Sim vs real world
#         # print("Laser degree length {}".format(deg))
#         self.obst = set()   # reset the obstacle set to only keep visible objects

#         for i in range(len(msg.ranges)):
#             if msg.ranges[i]>config.maxdect or msg.ranges[i] == float('Inf'):
#                 continue
#             elif np.isnan(msg.ranges[i]):
#                 distance = config.mindect
#             elif msg.ranges[i]<config.mindect:
#                 continue
#             else:
#                 distance = msg.ranges[i]

#             #degree and rad
#             deg = (360)/len(msg.ranges)
#             rad = (2*math.pi)/len(msg.ranges)
#             objTheta_rad = rad * i
#             objTheta_deg = deg * i

#             #local(robot)
#             obsX_robo = distance * math.cos(abs(objTheta_rad))
#             obsY_robo = distance * math.sin(abs(objTheta_rad))

#             #global
#             obsX = obsX_robo * math.cos(config.th) - obsY_robo * math.sin(config.th) + config.x
#             obsY = obsX_robo * math.sin(config.th) + obsY_robo * math.cos(config.th) + config.y

#             # all obastacle data
#             self.obst.add((obsX,obsY))
#         if config.distance0>self.deltx:
#             if self.index == 0:
#                 self.obs1 = self.obst.copy()
#             # elif self.index == 1:
#             #     self.obs2 = self.obst.copy()
#             self.index = (self.index + 1) % 1
#             config.prev_x0=config.x
#             config.prev_y0=config.y
#         if self.pattern==1:
#             self.obst= self.obs1 | self.obst

#         # if len(self.obs_last) - len(self.obst)>50:
#         #     self.obst=self.obs_last | self.obst
#         # else:
#         #     self.obs_last=self.obst.copy()

#################################################################### lidar plot
# import time
# import numpy as np
# import matplotlib.pyplot as plt

# plt.ion()

# def plot_loop(ob):

#     if not hasattr(plot_loop, "initialized"):

#         plot_loop.fig, plot_loop.ax = plt.subplots()

#         plot_loop.scatter = plot_loop.ax.scatter([], [], s=1)

#         plot_loop.ax.set_xlim(-10, 10)
#         plot_loop.ax.set_ylim(-10, 10)
#         plot_loop.ax.set_aspect('equal')

#         plot_loop.initialized = True

#     xs, ys = ob

#     if xs.size > 0:
#         offsets = np.column_stack((xs, ys))
#     else:
#         offsets = np.empty((0, 2))

#     plot_loop.scatter.set_offsets(offsets)

#     plot_loop.fig.canvas.draw_idle()
#     plot_loop.fig.canvas.flush_events()
##########################################################
# Model to determine the expected position of the robot after moving along trajectory
def motion(x, u, dt):
    # motion model
    # x = [x(m), y(m), theta(rad), v(m/s), omega(rad/s)]
    x[0] += u[0] * math.cos(x[2]) * dt
    x[1] += u[0] * math.sin(x[2]) * dt
    x[2] += u[1] * dt

    return x

# Determine the dynamic window from robot configurations
def calc_dynamic_window(x, config):

    # -----------------------------
    # Dynamic window limits
    # -----------------------------
    v_min = max(
        config.min_speed,
        x[3] - config.max_accel * config.predict_time 
    )

    v_max = min(
        config.max_speed,
        x[3] + config.max_accel * config.predict_time 
    )

    w_min = max(
        -config.max_yawrate,
        x[4] - config.max_dyawrate * config.predict_time 
    )

    w_max = min(
        config.max_yawrate,
        x[4] + config.max_dyawrate * config.predict_time 
    )

    # -----------------------------
    # Sampling number
    # -----------------------------
    num_v = max(
        2,
        int((v_max - v_min) / config.v_reso) + 1
    )

    num_w = max(
        2,
        int((w_max - w_min) / config.yawrate_reso) + 1
    )

    # -----------------------------
    # Velocity sampling
    # -----------------------------
    vs = np.linspace(v_min, v_max, num_v)
    ws = np.linspace(w_min, w_max, num_w)

    # -----------------------------
    # Ensure exact zero exists
    # -----------------------------
    EPS = 1e-6

    # linear velocity
    if v_min <= 0.0 <= v_max:
        if not np.any(np.abs(vs) < EPS):
            vs = np.concatenate((vs, [0.0]))

    # angular velocity
    if w_min <= 0.0 <= w_max:
        if not np.any(np.abs(ws) < EPS):
            ws = np.concatenate((ws, [0.0]))

    # -----------------------------
    # Angular velocity filtering
    # -----------------------------
    MIN_W = 0.05

    # floating-point correction
    ws[np.abs(ws) < EPS] = 0.0

    # keep:
    #   1. effective yawrate
    #   2. exact zero
    mask = (np.abs(ws) > MIN_W) | (ws == 0.0)

    ws = ws[mask]

    # -----------------------------
    # Sort after concatenate
    # -----------------------------
    vs.sort()
    ws.sort()

    return vs, ws

class TrajectoryPreview:
    """Keep a calculated trajectory and coordinate views for display."""

    def __init__(self):
        self.trajectory = None
        self.x_points = []
        self.y_points = []

    @property
    def point_count(self):
        return len(self.x_points)

    def set_trajectory(self, traj):
        """Retain the trajectory without copying or integrating it again."""
        self.trajectory = traj
        if traj is None:
            self.x_points = []
            self.y_points = []
        else:
            self.x_points = traj[:, 0]
            self.y_points = traj[:, 1]

    def update(self, xinit, v, w, config):
        self.set_trajectory(calc_trajectory_midpoint_vw(xinit, v, w, config))


robot_trajectory = TrajectoryPreview()
human_trajectory = TrajectoryPreview()

# Calculate a trajectory sampled across a prediction time
def motion_midpoint(x, u, dt):
    """Integrate using midpoint speeds and the interval's initial yaw rate."""
    v_mid, w_mid = u
    theta_mid = x[2] + 0.5 * dt * x[4]

    x[0] += v_mid * math.cos(theta_mid) * dt
    x[1] += v_mid * math.sin(theta_mid) * dt
    x[2] += w_mid * dt
    return x


def prepare_linear_motion(v0, v, config):
    """Prepare once per linear candidate for reuse by all yaw-rate candidates."""
    v0, v = float(v0), float(v)
    dv = v - v0
    a_max = config.max_accel
    a = a_max if dv > 0 else (-a_max if dv < 0 else 0.0)
    t_v = abs(dv) / a_max

    times = config.trajectory_times
    steps = config.trajectory_steps
    index = bisect_left(times, t_v)

    if 0 < index < len(times):
        t0, t1 = times[index - 1], times[index]
        # Treat floating-point neighbors as the same base sampling instant.
        if t_v - t0 > 1e-12 and t1 - t_v > 1e-12:
            steps = (
                steps[:index - 1]
                + (
                    (t_v, t_v - t0, t0 + 0.5 * (t_v - t0), False),
                    (t1, t1 - t_v, t_v + 0.5 * (t1 - t_v), True),
                )
                + steps[index:]
            )

    return v, t_v, a, steps


def calc_trajectory_midpoint(xinit, v, w, config, linear_plan=None):
    """Integrate through t_v, returning states only at the base sampling times."""
    x = [float(value) for value in xinit]
    v0, w0 = x[3], x[4]

    if linear_plan is None:
        linear_plan = prepare_linear_motion(v0, v, config)
    v, t_v, a, steps = linear_plan

    w = float(w)
    dw = w - w0
    alpha_max = config.max_dyawrate
    alpha = (
        alpha_max if dw > 0
        else (-alpha_max if dw < 0 else 0.0)
    )
    t_w = abs(dw) / alpha_max

    traj = np.empty((len(config.trajectory_times), len(x)), dtype=float)
    traj[0] = x
    row = 1

    for t1, h, t_mid, save_point in steps:
        v_mid = v0 + a * t_mid if t_mid < t_v else v
        w_mid = w0 + alpha * t_mid if t_mid < t_w else w
        x = motion_midpoint(x, (v_mid, w_mid), h)

        # Keep endpoint speeds even at the internal, unsaved t_v state.
        x[3] = v0 + a * t1 if t1 < t_v else v
        x[4] = w0 + alpha * t1 if t1 < t_w else w

        if save_point:
            traj[row] = x
            row += 1

    return traj


def calc_trajectory_midpoint_vw(xinit, v, w, config, linear_plan=None,
                                ttc_motion=None):
    """Return the base trajectory and optionally retain the TTC transition.

    ttc_motion receives times/states at every internal midpoint boundary up
    to min(max(t_v, t_w), movetimemin). These include the exact switch pose,
    even when it is absent from the static-obstacle/RViz sampling grid.
    """
    x = [float(value) for value in xinit]
    v0, w0 = x[3], x[4]

    if linear_plan is None:
        linear_plan = prepare_linear_motion(v0, v, config)
    v, t_v, a, steps = linear_plan

    w = float(w)
    dw = w - w0
    alpha_max = config.max_dyawrate
    alpha = (
        alpha_max if dw > 0
        else (-alpha_max if dw < 0 else 0.0)
    )
    t_w = abs(dw) / alpha_max

    if ttc_motion is not None:
        t_constant = max(t_v, t_w)
        transition_end = min(t_constant, config.movetimemin)
        ttc_motion.update(times=[0.0], states=[x[:]], t_constant=t_constant)

        # Static and dynamic horizons are independent. Extend only the TTC
        # integration if acceleration lasts longer than the static horizon.
        t0 = config.trajectory_times[-1]
        extra_steps = []
        while t0 < transition_end:
            t1 = min(t0 + config.dt, transition_end)
            if t0 < t_v < t1:
                extra_steps.append((t_v, t_v - t0, 0.5 * (t0 + t_v), False))
                t0 = t_v
            extra_steps.append((t1, t1 - t0, 0.5 * (t0 + t1), False))
            t0 = t1
        steps = steps + tuple(extra_steps)

    # Locate t_w in the intervals already split at t_v.
    index = bisect_left(steps, (t_w,))
    if index < len(steps):
        t1, h, _, save_point = steps[index]
        t0 = t1 - h
        # Avoid duplicate boundaries and near-zero intervals.
        if t_w - t0 > 1e-12 and t1 - t_w > 1e-12:
            steps = (
                steps[:index]
                + (
                    (t_w, t_w - t0, t0 + 0.5 * (t_w - t0), False),
                    (t1, t1 - t_w, t_w + 0.5 * (t1 - t_w), save_point),
                )
                + steps[index + 1:]
            )

    traj = np.empty((len(config.trajectory_times), len(x)), dtype=float)
    traj[0] = x
    row = 1

    previous_time = 0.0
    for t1, h, t_mid, save_point in steps:
        # A TTC horizon can end inside a base interval. Integrate the shorter
        # interval separately so the static trajectory keeps its usual grid.
        # Reuse the preceding endpoint: t1-h can round below a switch that
        # was already saved and accidentally append that switch twice.
        t0 = previous_time
        previous_time = t1
        partial_state = None
        if ttc_motion is not None and t0 < transition_end < t1:
            partial_h = transition_end - t0
            partial_mid = t0 + 0.5 * partial_h
            partial_v = v0 + a * partial_mid if partial_mid < t_v else v
            partial_w = w0 + alpha * partial_mid if partial_mid < t_w else w
            partial_state = motion_midpoint(x[:], (partial_v, partial_w), partial_h)
            partial_state[3] = v0 + a * transition_end if transition_end < t_v else v
            partial_state[4] = w0 + alpha * transition_end if transition_end < t_w else w

        v_mid = v0 + a * t_mid if t_mid < t_v else v
        w_mid = w0 + alpha * t_mid if t_mid < t_w else w
        x = motion_midpoint(x, (v_mid, w_mid), h)

        # Keep endpoint speeds at both internal, unsaved switch states.
        x[3] = v0 + a * t1 if t1 < t_v else v
        x[4] = w0 + alpha * t1 if t1 < t_w else w

        if ttc_motion is not None:
            if partial_state is not None:
                ttc_motion["times"].append(transition_end)
                ttc_motion["states"].append(partial_state)
            elif t1 <= transition_end:
                ttc_motion["times"].append(t1)
                ttc_motion["states"].append(x[:])

        if save_point:
            traj[row] = x
            row += 1

    return traj


################################################################################



# Calculate trajectory, costings, and return velocities to apply to robot
def calc_final_input(x, u, vs, ws, config, ob,cube,step=None, log_writer=None):
    xinit = x[:]
    max_cost = 0.0
    best_traj = None
    max_u = u
    max_u[0] = 0.0 #no way can be chosen
    max_u[1] = config.human.angular.z
    obstacles = prepare_obstacles(cube)
    check_from = config.trajectory_times[0]
    if (check_from == 0.0 and config.movetimemin >= 0.0
            and hasattr(obstacles, "has_initial_overlap")
            and obstacles.has_initial_overlap(xinit[0], xinit[1], False)
            and obstacles.has_initial_overlap(xinit[0], xinit[1], True)):
        robot_trajectory.set_trajectory(None)
        human_trajectory.update(
            xinit, config.human.linear.x, config.human.angular.z, config
        )
        return max_u
    yaw_costs = [
        (w, (1-calc_to_human_cost(w, config)) * config.to_human_cost_gain)
        for w in ws
    ]
    for v in vs:
        linear_plan = prepare_linear_motion(xinit[3], v, config)
        speed_cost = config.speed_cost_gain *(1-abs(config.human.linear.x - v)/(config.max_speed-config.min_speed))
        for w, to_human_cost in yaw_costs:

            # Match traj[1:] in the static check: start at the first future sample.
            ttc_motion = {"check_from": check_from}
            traj = calc_trajectory_midpoint_vw(
                xinit, v, w, config, linear_plan, ttc_motion
            )

            ob_cost = calc_obstacle_cost(traj, ob, config) * config.obs_cost_gain

            if np.isinf(ob_cost):
                continue
            # Check every statically feasible candidate, including lower scores.
            if cal_time(obstacles, ttc_motion, v, w, config.movetimemin) <= config.movetimemin:
                continue
            final_cost = to_human_cost + speed_cost +ob_cost
            if max_cost <= final_cost:
                max_cost = final_cost
                max_u = [v, w]
                best_traj = traj

    robot_trajectory.set_trajectory(best_traj)
    human_trajectory.update(xinit, config.human.linear.x, config.human.angular.z, config)
    return max_u
#################################################################################



# Calculate obstacle cost inf: collision, 0:free
def calc_obstacle_cost(traj: np.ndarray, ob: tuple[np.ndarray, np.ndarray], config) -> float:
    ox_arr, oy_arr = ob

    if ox_arr.size == 0 or oy_arr.size == 0:
        return 1.0
    tx = traj[1:, 0:1]   # (T, 1)
    ty = traj[1:, 1:2]   # (T, 1)

    dist2 = (tx - ox_arr)**2 + (ty - oy_arr)**2   # (T, N)

    min_dist2 = dist2.min()
    # A NaN point must not hide a collision with another, valid point.
    if (min_dist2 <= config.robot_radius**2
            or (np.isnan(min_dist2) and np.any(dist2 <= config.robot_radius**2))):
        return float("-Inf")

    # 截断：超过 maxdect 的距离不参与计算，等价于原来 minr = config.maxdect 的初始值
    minr = min(math.sqrt(min_dist2), config.maxdect)

    return (minr - config.robot_radius) / (config.maxdect - config.robot_radius)

############################################################################
def calc_to_human_cost( w,config):

    cost = abs(config.human.angular.z-w)/(config.max_yawrate*2)

    return cost
##################################################################################

# Begin DWA calculations
def dwa_control(x, u, config, ob,cube,step, log_writer):
    # Dynamic Window control
    # ob = remove_near_points(ob,cube.pose_data,threshold=1.0)
    # plot_loop(ob)
    vs,ws = calc_dynamic_window(x, config)

    u = calc_final_input(x, u, vs,ws, config, ob,cube,step, log_writer)

    return u

class TrajectoryMarkers:
    """Initialize the robot and human trajectory markers for RViz."""

    def __init__(self):
        self.marker = self._create_marker(0.0, 1.0, 0.0)
        self.h_marker = self._create_marker(0.0, 0.0, 1.0)

    @staticmethod
    def _create_marker(red, green, blue):
        marker = Marker()
        marker.header.frame_id = "odom"
        marker.type = marker.LINE_STRIP
        marker.action = marker.ADD

        marker.scale.x = 0.1
        marker.scale.y = 0.1
        marker.scale.z = 0.1

        marker.color.a = 1.0
        marker.color.r = red
        marker.color.g = green
        marker.color.b = blue

        marker.pose.orientation.x = 0.0
        marker.pose.orientation.y = 0.0
        marker.pose.orientation.z = 0.0
        marker.pose.orientation.w = 1.0

        marker.pose.position.x = 0.0
        marker.pose.position.y = 0.0
        marker.pose.position.z = 0.0
        return marker


trajectory_markers = TrajectoryMarkers()
marker = trajectory_markers.marker
h_marker = trajectory_markers.h_marker

def line(num, target_marker, x_points, y_points):
    """Replace a trajectory marker's points with the requested samples."""
    target_marker.points = []

    for i in range(num):
        p = Point()
        p.x = x_points[i]
        p.y = y_points[i]
        p.z = 0.0
        target_marker.points.append(p)

def remove_near_points(xy_set, pose_data, threshold=0.4):

    x_points, y_points = xy_set

    # 没有点云
    if len(x_points) == 0:
        return xy_set

    # 没有障碍物
    if pose_data is None or len(pose_data) == 0:
        return xy_set

    # 拼接为 (N,2)
    points = np.column_stack((x_points, y_points))

    # 初始全部保留
    keep_mask = np.ones(len(points), dtype=bool)

    for pose in pose_data:

        obs_x = pose[1]
        obs_y = pose[2]

        # 计算距离平方
        dist_sq = (
            (points[:, 0] - obs_x) ** 2 +
            (points[:, 1] - obs_y) ** 2
        )

        # 删除 <= threshold 的点
        keep_mask &= (dist_sq > threshold ** 2)

    # 过滤
    filtered_points = points[keep_mask]

    # 重新拆成 tuple[np.ndarray, np.ndarray]
    return (
        filtered_points[:, 0].astype(np.float32),
        filtered_points[:, 1].astype(np.float32)
    )


def signal_handler(signal, frame):
    print("\nCtrl + C  is pressed,exit sys")
    if runtime_state.result_pending:
        delete_rosbag(runtime_state.rosbag_id)
        print("You have not arrive the goal point,rosbag deleted")
    if log_file is not None:
        log_file.close()
    sys.exit(0)  # 退出程序
# 绑定 SIGINT 信号（Ctrl + C）到 signal_handler
signal.signal(signal.SIGINT, signal_handler)

def listen_key():
    def on_press(key):
        try:
            if key.char == 'y':  # 检测键盘输入 y
                runtime_state.save_requested = True
                print("Key 'y' detected. Save requested.")
        except AttributeError:
            pass

    # 启动监听器
    with keyboard.Listener(on_press=on_press) as listener:
        listener.join()


def main():
    runtime_state.enable_experiment_finish = rospy.get_param("~enable_experiment_finish", True)
    print(__file__ + " start!!")
    print("human is 0,share is 1,have been 1 yet")
    runtime_state.control_mode = 1
    # inputs=input()
    # if inputs=="0":
    #         runtime_state.control_mode = 0
    # elif inputs=="1":
    #         runtime_state.control_mode = 1
    # else:
    #         rospy.loginfo("input error,run as human")
    #         runtime_state.control_mode = 0

    # robot specification
    # rand=RandomNumberGenerator()
    config = Config()
    # position of obstacles
    # obs = Obstacles()
    cube=CubeReader(config)
    # if chizu=="4":
    #     config.robot_radius=0.106
    #     obs.pattern=1
    #     print("changed OK")

    threading.Thread(target=listen_key, daemon=True).start()
    # model_name = "turtlebot3_waffle_pi_addvio"
    model_name = "limo"
    # 指定目标位置和方向 (四元数)
    target_position = [0.0, 0.0, 0.148]  # x, y, z
    target_orientation = [0.0, 0.0, 0.0, 1.0]  # x, y, z, w
    set_robot_position(model_name, target_position, target_orientation)
    counter = StringMessageCounter()

    
    # Run-scoped completion is handled by ExperimentClient.
    subOdom = rospy.Subscriber("/odom", Odometry, config.assignOdomCoords)
    # subLaser = rospy.Subscriber("/filtered_scan", LaserScan, obs.assignObs, config)
    # subLaser = rospy.Subscriber("/scan", LaserScan, obs.assignObs, config)
    sub_hum = rospy.Subscriber("/cmd_vel_human",Twist,config.share1,queue_size=1)

    pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
    experiment = ExperimentClient(pub, runtime_state)
    processor = Mid360Processor(config.robot_radius)
    
    # sub_obs = rospy.Subscriber("/gazebo/base_collision",Contact,StringMessageCounter.callbackobs,queue_size=10)
    pub_line = rospy.Publisher('~line_list', Marker, queue_size=10)
    pub_line_human = rospy.Publisher('~line_list_human', Marker, queue_size=10)
    marker_pub = rospy.Publisher('visualization_marker', Marker, queue_size=10)
    
    speed = Twist()
    # change_goal(config,rand.get_next())
    # goal_sphere(config)
    # initial state [x(m), y(m), theta(rad), v(m/s), omega(rad/s)]
    x = np.array([config.x, config.y, config.th, 0.0, 0.0])
    # initial linear and angular velocities
    u = np.array([0.0, 0.0])
    print("You can press y to stop and save rosbag when you need.")
    if RECORDER==True:
        runtime_state.rosbag_id = start_rosbag()
    start_time = experiment.wait_for_start(config, counter)
    # runs until terminated externally
    while not rospy.is_shutdown():
        if runtime_state.enable_experiment_finish and runtime_state.experiment_finished:
            runtime_state.publish_velocity(pub, Twist())
            config.r.sleep()
            continue

        current_time = rospy.get_time() - start_time

        if runtime_state.control_mode == 1:
            x[0] = config.x
            x[1] = config.y
            x[2] = config.th
            x[3] = config.v
            x[4] = config.w

            # u = dwa_control(x, u, config, obs.obst,cube,step=current_time,log_writer=log_writer)
            u = dwa_control(x, u, config, processor.xy_set,cube,step=current_time,log_writer=log_writer)
            speed.linear.x = u[0]
            speed.angular.z = u[1]
            line(robot_trajectory.point_count, marker,
                 robot_trajectory.x_points, robot_trajectory.y_points)
            pub_line.publish(marker)
            line(human_trajectory.point_count, h_marker,
                 human_trajectory.x_points, human_trajectory.y_points)
            pub_line_human.publish(h_marker)
        
        else:
            # if 0 then do directly
            speed.linear.x = config.human.linear.x
            speed.angular.z = config.human.angular.z
        # if runtime_state.result_pending:
        #     marker_pub.publish(markers)
        runtime_state.publish_velocity(pub, speed)

        if atGoal(config) == 1 or runtime_state.save_requested:
            if runtime_state.result_pending:
                print("Goal reached or save requested. Writing trial results.")
                if RECORDER:
                    save_result(
                        runtime_state.rosbag_id, round(counter.count_time - start_time, 2), 3.1,
                        start_time=start_time, distance=config.distance, coordinates=config.xy,
                    )
                    stop_rosbag()
                play_celebration_sound()
                runtime_state.result_pending = False
        if counter.send_count >= 1:
            if runtime_state.result_pending:
                print("Collision detected. Writing trial results.")
                if RECORDER:
                    save_result(
                        runtime_state.rosbag_id, round(counter.count_time - start_time, 2), 3.1,
                        start_time=start_time, distance=config.distance, coordinates=config.xy,
                    )
                    stop_rosbag()
                runtime_state.result_pending = False

        config.r.sleep()


if __name__ == '__main__':
    rospy.init_node('shared_dwa')
    try:
        main()
    finally:
        if runtime_state.experiment is not None:
            runtime_state.experiment.close()
        stop_rosbag()

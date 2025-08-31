#!/usr/bin/env python

#!/usr/bin/env python3

import time
import os
import random
import threading
import argparse
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from robot import Robot
from trainer import Trainer
from logger import Logger
import utils




def main(args):


    # --------------- Setup options ---------------
    is_sim = True # Run in simulation?
    obj_mesh_dir = os.path.abspath('objects/blocks') # Directory containing 3D mesh files (.obj) of objects to be added to simulation
    if args.num_obj == -1:
        num_obj = np.random.randint(2, args.max_num_obj+1)
    else:
        num_obj = args.num_obj
    num_ep = args.num_ep
    max_iter = args.max_iter
    tcp_host_ip = None # IP and port to robot arm as TCP client (UR5)
    tcp_port = None
    rtc_host_ip =  None # IP and port to robot arm as real-time client (UR5)
    rtc_port =  None
    workspace_limits = np.asarray([[-0.724, -0.276], [-0.224, 0.224], [-0.0001, 0.4]]) # Cols: min max, Rows: x y z (define workspace limits in robot coordinates)
    heightmap_resolution = 0.002 # Meters per pixel of heightmap

    # ------------- Algorithm options -------------
    random_actions = args.rand 

    # ------ Pre-loading and logging options ------
    load_snapshot = args.load_snapshot # Load pre-trained snapshot of model?
    snapshot_file = os.path.abspath(args.snapshot_file)  if load_snapshot else None
    continue_logging = args.continue_logging # Continue logging from previous session
    logging_directory = os.path.abspath(args.logging_directory) if continue_logging else os.path.abspath('logs')
    
    # Set random seed
    #np.random.seed(random_seed)
    push_cnt = 0
    # Initialize pick-and-place system (camera and robot)
    logger = Logger(continue_logging, logging_directory) # contains save functions
    robot = Robot(is_sim, obj_mesh_dir, num_obj, workspace_limits, heightmap_resolution,
                  tcp_host_ip, tcp_port, rtc_host_ip, rtc_port, logger)

    # Initialize trainer
    
    trainer = Trainer() # trains models for rl, contains log list of actions taken, push_heuristic method
    # Initialize data logger
    logger.save_camera_info(robot.cam_intrinsics, robot.cam_pose, robot.cam_depth_scale) # Save camera intrinsics and pose
    logger.save_heightmap_info(workspace_limits, heightmap_resolution) # Save heightmap parameters

    # Find last executed iteration of pre-loaded log, and load execution info and RL variables
    # NOT IMPLEMENTED
    if continue_logging:
        trainer.preload(logger.transitions_directory)


    # Quick hack for nonlocal memory between threads
    @dataclass
    class SharedState:
        executing_action: bool = False
        primitive_action: Optional[str] = None
        best_pix_ind: Optional[Tuple[int, int, int]] = None  # (rot, y, x)
        push_success: bool = False
        grasp_success: bool = False
        step: int = 0     

    shared = SharedState()
    action_event = threading.Event()
    stop_event = threading.Event()


    ep = 0
    # Parallel thread to process network output and execute actions
    # -------------------------------------------------------------
    def process_actions():
        while not stop_event.is_set():
            # Wait until there is something to do
            if not action_event.wait(timeout=0.1):
                continue
            if not shared.executing_action:
                action_event.clear()
                continue

            try:

                # Decide primitive (only push is actually used here)
                best_push_conf = float(np.max(push_predictions))
                shared.primitive_action = 'push'

                if shared.primitive_action == 'push':
                    if not random_actions:
                        shared.best_pix_ind = trainer.push_heuristic(valid_depth_heightmap)
                    else:
                        shared.best_pix_ind = (
                            random.randint(0, 15),
                            random.randint(0, 223),
                            random.randint(0, 223),
                        )

                #else: code for train main
                
                
                # Compute 3D position of pixel
                # Compute 3D position of pixel
                rot_idx, py, px = shared.best_pix_ind
                print(f'Action: {shared.primitive_action} at (rot={rot_idx}, y={py}, x={px})')
                best_rotation_angle = np.deg2rad(rot_idx * (360.0 / 16))

                # Note: workspace_limits: [x_minmax, y_minmax, z_minmax]
                primitive_position = [
                    px * heightmap_resolution + workspace_limits[0][0],
                    py * heightmap_resolution + workspace_limits[1][0],
                    valid_depth_heightmap[py][px] + workspace_limits[2][0],
                ]
                
                # If pushing: adjust Z to be safe in a small local region
                finger_width = 0.02
                safe_kernel_width = int(np.round((finger_width / 2) / heightmap_resolution))
                y0, y1 = max(py - safe_kernel_width, 0), min(py + safe_kernel_width + 1, valid_depth_heightmap.shape[0])
                x0, x1 = max(px - safe_kernel_width, 0), min(px + safe_kernel_width + 1, valid_depth_heightmap.shape[1])
                local_region = valid_depth_heightmap[y0:y1, x0:x1]
                safe_z_position = (np.max(local_region) if local_region.size else 0.0) + workspace_limits[2][0]
                primitive_position[2] = safe_z_position

                # Save executed primitive
                if shared.primitive_action == 'push':
                    trainer.executed_action_log.append(
                        [1000 * ep + 100 * shared.step, rot_idx, py, px, num_obj]
                    )
                logger.write_to_log('executed-action', trainer.executed_action_log)

                
                # Initialize variables that influence reward
                shared.push_success = False
                shared.grasp_success = False

                if shared.primitive_action == 'push':
                    shared.push_success = robot.push(
                        primitive_position, best_rotation_angle, workspace_limits, 1000 * ep + 100 * shared.step
                    )
                    print(f'Push successful: {shared.push_success}')
                else:
                    shared.grasp_success = robot.grasp(primitive_position, best_rotation_angle, workspace_limits)
                    print(f'Grasp successful: {shared.grasp_success}')

            except Exception as e:
                print(f'[process_actions] Error while executing action: {e}')

            shared.executing_action = False
            action_event.clear()

            time.sleep(0.01)

    action_thread = threading.Thread(target=process_actions, daemon=True)
    action_thread.start()
    # -------------------------------------------------------------
    # -------------------------------------------------------------

    # Start main training/testing loop
    ep = 0
    while ep < num_ep:
        if shared.step == 0:
                print(f'\n=== Starting episode {ep+1}/{num_ep} with {num_obj} objects ===')

        print('\n{} iteration: {}'.format('Testing' if False else 'Training', shared.step))
        iteration_time_0 = time.time()

        # Get latest RGB-D image
        color_img, depth_img = robot.get_camera_data()
        depth_img = depth_img * robot.cam_depth_scale

        # Get heightmaps
        color_heightmap, depth_heightmap = utils.get_heightmap(
            color_img, depth_img, robot.cam_intrinsics, robot.cam_pose, workspace_limits, heightmap_resolution
        )

        valid_depth_heightmap = depth_heightmap.copy()
        valid_depth_heightmap[np.isnan(valid_depth_heightmap)] = 0

        # Save images & heightmaps
        logger.save_images(1000 * ep + 100 * shared.step, color_img, depth_img, '0')
        logger.save_heightmaps(1000 * ep + 100 * shared.step, color_heightmap, valid_depth_heightmap, '0')

               
    
        

        # Check if table is empty -> restart episode
        stuff_count = np.count_nonzero(valid_depth_heightmap > 0.02)
        empty_threshold = 10 if (is_sim and False) else 200
        if stuff_count < empty_threshold:
            print(f'Not enough objects in view ({stuff_count}) — restarting episode.')
            # Recreate robot for a fresh placement
            if args.num_obj == -1:
                num_obj = np.random.randint(2, args.max_num_obj + 1)
            else:
                num_obj = args.num_obj
            if shared.step > 0:
                    trainer.executed_action_log = trainer.executed_action_log[:-shared.step]
            robot = Robot(
                is_sim, obj_mesh_dir, num_obj, workspace_limits, heightmap_resolution,
                tcp_host_ip, tcp_port, rtc_host_ip, rtc_port, logger, first=False
            )
            shared.step = 0
            # Continue same ep index 
            continue


        # Run forward pass with network to get affordances
        push_predictions = np.random.random((16, 224,224))
        grasp_predictions = np.random.random((16, 224,224))
        # Execute best primitive action on robot in another thread
        shared.executing_action = True
        action_event.set()



        # Sync both action thread and training thread
        while shared.executing_action:
            time.sleep(0.01)

        shared.step += 1
        iteration_time_1 = time.time()
        print('Time elapsed: %f' % (iteration_time_1-iteration_time_0))

        # Episode end?
        if shared.step >= max_iter:
            # Save one last frame
            color_img, depth_img = robot.get_camera_data()
            depth_img = depth_img * robot.cam_depth_scale
            color_heightmap, depth_heightmap = utils.get_heightmap(
                color_img, depth_img, robot.cam_intrinsics, robot.cam_pose, workspace_limits, heightmap_resolution
            )
            valid_depth_heightmap = depth_heightmap.copy()
            valid_depth_heightmap[np.isnan(valid_depth_heightmap)] = 0
            logger.save_images(1000 * ep + 100 * shared.step, color_img, depth_img, '0')
            logger.save_heightmaps(1000 * ep + 100 * shared.step, color_heightmap, valid_depth_heightmap, '0')

            ep += 1
            # New episode → optionally change obj count
            if args.num_obj == -1:
                num_obj = np.random.randint(2, args.max_num_obj + 1)
            else:
                num_obj = args.num_obj

            robot = Robot(
                is_sim, obj_mesh_dir, num_obj, workspace_limits, heightmap_resolution,
                tcp_host_ip, tcp_port, rtc_host_ip, rtc_port, logger, first=False
            )
            shared.step = 0


# This scrip collects trajectories randomly or via heuristics
# e.g. main.py --rand True --max_num_obj 5 --num_ep 40
if __name__ == '__main__':

    # Parse arguments
    parser = argparse.ArgumentParser(description='Train robotic agents to learn how to plan complementary pushing and grasping actions for manipulation with deep reinforcement learning in PyTorch.')

    # --------------- Setup options ---------------
    parser.add_argument('--rand', dest='rand', action='store_true', default=True,
                        help='Use random pushing actions instead of the trainer heuristic.')
    parser.add_argument('--max_num_obj', dest='max_num_obj', type=int, default=5,
                        help='Maximum number of objects to add to simulation when --num_obj == -1.')
    parser.add_argument('--num_obj', dest='num_obj', type=int, default=-1,
                        help='Number of objects to add to simulation (use -1 for random in [2, max_num_obj]).')
    parser.add_argument('--num_ep', dest='num_ep', type=int, default=40,
                        help='Number of episodes to collect.')
    parser.add_argument('--max_iter', dest='max_iter', type=int, default=10,
                        help='Max steps per episode.')


    
    
    # ------ Pre-loading and logging options ------ (NOT USED)
    parser.add_argument('--load_snapshot', dest='load_snapshot', action='store_true', default=False,    
                                          help='load pre-trained snapshot of model?')
    parser.add_argument('--snapshot_file', dest='snapshot_file', action='store')
    parser.add_argument('--continue_logging', dest='continue_logging', action='store_true', default=False,    
                                    help='continue logging from previous session?')
    parser.add_argument('--logging_directory', dest='logging_directory', action='store')


    # Run main program with specified arguments
    args = parser.parse_args()
    main(args)

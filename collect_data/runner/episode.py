import time
import numpy as np
import threading
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any
from agents.dqn import DQNAgent
import cv2
import torch
from logger import Logger
from robot import Robot
import utils

@dataclass
class Shared:
    executing_action: bool = False
    primitive_action: Optional[str] = None  # 'push' (only)
    best_pix_ind: Optional[Tuple[int, int, int]] = None  # (rot, y, x)
    push_success: bool = False
    step: int = 0

def run_episodes(
    *,
    num_ep: int,
    max_iter: int,
    is_sim: bool,
    obj_mesh_dir: str,
    num_obj: int,
    max_num_obj: int = 5,  # only used if num_obj == -1
    workspace_limits: np.ndarray,
    heightmap_resolution: float,
    logger: Logger,
    trainer,                # to use trainer.get_prediction_vis(), trainer.push_heuristic() if agent needs it
    agent,                  # implements Agent API
):
    """Main loop used by both main.py (CollectorAgent) and train_main.py (DQNAgent)."""
    obj = np.random.randint(2, max_num_obj + 1) if num_obj == -1 else num_obj
    # Robot
    robot = Robot(
        is_sim, obj_mesh_dir, obj, workspace_limits, heightmap_resolution,
        None, None, None, None, logger
    )

    if isinstance(agent, DQNAgent):
        # Build feasibility mask from robot camera params
        feasibility_mask = utils.get_feasibility(robot.cam_intrinsics, robot.cam_pose, workspace_limits, heightmap_resolution).to(device)
        agent.feasibility_mask = feasibility_mask
        trainer.model.feasibility_mask = feasibility_mask

    # Save camera/heightmap info
    logger.save_camera_info(robot.cam_intrinsics, robot.cam_pose, robot.cam_depth_scale)
    logger.save_heightmap_info(workspace_limits, heightmap_resolution)

    shared = Shared()
    action_event = threading.Event()
    stop_event = threading.Event()

    def action_worker():
        nonlocal robot, shared, workspace_limits, heightmap_resolution
        while not stop_event.is_set():
            if not action_event.wait(timeout=0.1):
                continue
            if not shared.executing_action:
                action_event.clear()
                continue
            try:
                # Compute 3D from (rot,y,x)
                rot, y, x = shared.best_pix_ind
                angle = np.deg2rad(rot * (360.0 / 16))
                z = max(0.0, valid_depth_heightmap[y, x]) + workspace_limits[2][0]

                # safer local Z
                finger_width = 0.02
                safe_kernel_width = int(np.round((finger_width / 2) / heightmap_resolution))
                y0, y1 = max(y - safe_kernel_width, 0), min(y + safe_kernel_width + 1, valid_depth_heightmap.shape[0])
                x0, x1 = max(x - safe_kernel_width, 0), min(x + safe_kernel_width + 1, valid_depth_heightmap.shape[1])
                local = valid_depth_heightmap[y0:y1, x0:x1]
                if local.size:
                    z = float(np.max(local) + workspace_limits[2][0])

                #z = min(z, 0.11)

                pos = [
                    x * heightmap_resolution + workspace_limits[0][0],
                    y * heightmap_resolution + workspace_limits[1][0],
                    z,
                ]
                # Save executed primitive
                if shared.primitive_action == 'push':
                    logger.executed_action_log.append(
                        [1000 * ep + 100 * shared.step, rot, y, x, num_obj]
                    )
                logger.write_to_log('executed-action', logger.executed_action_log)

                shared.primitive_action = 'push'
                shared.push_success = robot.push(pos, angle, workspace_limits, 1000 * ep + 100 * shared.step)

            except Exception as e:
                print(f'[action_worker] error: {e}')
                shared.push_success = False

            shared.executing_action = False
            action_event.clear()
            time.sleep(0.01)

    worker = threading.Thread(target=action_worker, daemon=True)
    worker.start()

    try:
        ep = 0
        while ep < num_ep:
            # start of episode
            agent.reset_episode()
            shared.step = 0
            print(f'\n=== Episode {ep+1}/{num_ep} with {obj} objects ===')

            while shared.step < max_iter:
                t0 = time.time()

                # Camera & heightmaps
                color_img, depth_img = robot.get_camera_data()
                depth_img = depth_img * robot.cam_depth_scale
                color_hm, depth_hm = utils.get_heightmap(color_img, depth_img, robot.cam_intrinsics, 
                                                         robot.cam_pose, workspace_limits, heightmap_resolution)
                valid_depth_heightmap = depth_hm.copy()
                valid_depth_heightmap[np.isnan(valid_depth_heightmap)] = 0

                # Save frames
                logger.save_images(1000 * ep + 100 * shared.step, color_img, depth_img, '0')
                logger.save_heightmaps(1000 * ep + 100 * shared.step, color_hm, valid_depth_heightmap, '0')

                # table empty? -> restart same episode
                stuff = np.count_nonzero(valid_depth_heightmap > 0.02)
                empty_threshold = 10 if (is_sim and False) else 200
                if stuff < empty_threshold:
                    print(f'Not enough objects ({stuff}). Repositioning.')
                    if shared.step > 0:
                        logger.executed_action_log = logger.executed_action_log[:-shared.step]
                    ep-=1
                    break  #retry

                # Agent picks action (rot, y, x) using its own logic
                aux = {'rgb': color_img, 'depth_image': depth_img, 
                       'cam_in': robot.cam_intrinsics, 'cam_pose': robot.cam_pose, 
                       'wl': workspace_limits, 'h_r': heightmap_resolution}
                rot, y, x = agent.act(color_hm, valid_depth_heightmap, aux)
                action = torch.tensor([rot, y, x], dtype=torch.int64)
                shared.best_pix_ind = (rot, y, x)
                shared.executing_action = True
                action_event.set()


                # Wait for execution to finish
                while shared.executing_action:
                    time.sleep(0.01)

                # Reward & learning hook (if the agent cares)
                transition = {
                    'train_now': True,            # let the DQNAgent call trainer.train()
                    'logs': [],                   # the agent can append (name,value)
                }
                agent.learn(transition)
                agent.memory_push(robot, logger, action, aux)
                shared.step += 1
                print('Step {} time: {:.3f}s'.format(shared.step, time.time() - t0))

            # end of episode
            ep += 1
            # fresh placement for next episode
            obj = np.random.randint(2, max_num_obj + 1) if num_obj == -1 else num_obj
            robot = Robot(
                is_sim, obj_mesh_dir, obj, workspace_limits, heightmap_resolution,
                None, None, None, None,
                logger, first=False
            )

    except KeyboardInterrupt:
        print('Interrupted. Shutting down...')
    finally:
        stop_event.set()
        action_event.set()
        time.sleep(0.1)

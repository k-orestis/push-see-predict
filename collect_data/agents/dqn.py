import math
import torch
import torch.nn.functional as F
from typing import Tuple
from torchvision import transforms
from PIL import Image
from .base import Agent
import utils
import pickle

class DQNAgent(Agent):
    def __init__(self, trainer, device, feasibility_mask = None, eps_start=0.9, eps_end=0.05, eps_decay=1000, k_sample=10):
        self.trainer = trainer
        self.device = device
        self.feasibility_mask = feasibility_mask  # (1, 1, 224, 224) or (R, H, W)
        self.EPS_START = eps_start
        self.EPS_END = eps_end
        self.EPS_DECAY = eps_decay
        self.k_sample = k_sample
        self.steps_done = 0

        self.proc224 = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
        self.proc128 = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])

        self.frame_buffer = []  # store raw RGB images for state stacking

    def reset_episode(self) -> None:
        self.frame_buffer.clear()

    def _stack_state(self, raw_img, T=5):
        """Return (state_224: [1,T,3,224,224], state_128: [1,T,3,128,128])."""
        self.frame_buffer.append(raw_img)
        if len(self.frame_buffer) < T:
            imgs = self.frame_buffer + [self.frame_buffer[-1]] * (T - len(self.frame_buffer))
        else:
            imgs = self.frame_buffer[-T:]

        s224 = torch.stack([self.proc224(Image.fromarray(img)) for img in imgs], dim=0)  # [T,3,224,224]
        s128 = torch.stack([self.proc128(Image.fromarray(img)) for img in imgs], dim=0)
        return s224.unsqueeze(0), s128.unsqueeze(0)

    def act(self, aux) -> Tuple[int, int, int]:
        """
        Uses Q-network to pick an action on the latest camera RGB (aux['rgb']).
        Falls back to epsilon exploration.
        returns (rot, y, x) in heightmap coords
        """
        self.steps_done += 1
        self.eps = self.EPS_END + (self.EPS_START - self.EPS_END) * math.exp(-1.0 * self.steps_done / self.EPS_DECAY)

        rgb = aux['rgb']  # raw RGB image from camera
        state224 = self.proc224(Image.fromarray(rgb)).unsqueeze(0)  # [1,3,224,224]

        with torch.no_grad():
            q_map = self.trainer.model.forward(state224.to(self.device))[1]  # assume returns logits map
            q_map = q_map * self.feasibility_mask  # mask infeasible pixels
            # q_map shape: [R, H, W] or [1,R,H,W]; normalize to [R,H,W]
            if q_map.dim() == 4:
                q_map = q_map[0]

        H, W = q_map.shape[-2], q_map.shape[-1]
        self.random_action = torch.rand(1).item() < self.eps
        if not self.random_action:
            # sample from top-k to add a bit of diversity
            vals, idxs = torch.topk(q_map.flatten(0), k=min(self.k_sample, q_map.numel()))
            pick = idxs[torch.randint(0, vals.numel(), (1,))].item()
            if q_map.shape[0] == 1:
                rot = 8  # fixed orientation if single-rotation model
                x, y = divmod(pick, W)
            else:
                rot = pick // (H * W)
                yx = pick % (H * W)
                x, y = divmod(yx, W)
            x, y = utils.project_to_heightmap(x, y, aux['depth_image'], aux['cam_in'], 
                                              aux['cam_pose'], aux['wl'], aux['h_r'])
            return int(rot), int(y), int(x)
        else:
            rot = 8 if q_map.shape[0] == 1 else torch.randint(0, q_map.shape[0], (1,)).item()
            y = torch.randint(0, H, (1,)).item()
            x = torch.randint(0, W, (1,)).item()
            return int(rot), int(y), int(x)

    def learn(self, transition, logger):
        """Use your existing trainer.train()/memory push based on transition."""
        # Example: you already call trainer.train() once per step:
        if 'train_now' in transition and transition['train_now']:
            reward, label = self.trainer.train()
            transition['logs'].append(('reward', float(reward.item())))
            transition['logs'].append(('label', float(label.item())))
        if self.steps_done % 50 == 20:
            logger.save_backup_model(self.trainer.model, 'dqn' + str(self.steps_done))
            
        # Push into replay if provided
        mem = transition.get('replay')
        if mem:
            self.trainer.model.memory.push(
                mem['state'].cpu(), mem['action'].cpu(), mem['next_state'].cpu(), mem['reward'].cpu()
            )


    def memory_push(self, robot, logger, action, aux):
        """Prepare and push transition to replay memory."""
        image_now = robot.get_camera_data()[0]
        if not robot.imaginas:
            robot.imaginas.append(image_now)
        imgs = robot.imaginas[-5:]

        t224_list = [self.proc224(Image.fromarray(img)) for img in imgs]
        state = torch.stack(t224_list, dim=0).unsqueeze(0)     # [1,T,3,224,224]
        if state.shape[1] < 5:
            pad = state[:, -1:].repeat(1, 5 - state.shape[1], 1, 1, 1)
            state = torch.cat([state, pad], dim=1)

        state_small = F.interpolate(
            state.view(-1, 3, 224, 224), size=(128, 128),
            mode='bilinear', align_corners=False
        ).view(1, 5, 3, 128, 128)

        next_state       = state[:, -1]
        next_state_small = state_small[:, -1]
        state, state_small = state[:, :-1], state_small[:, :-1]
        robot.imaginas = []

        # Prepare action tensors
        x, y = utils.project_to_camera_view(action[2], action[1], aux['depth_image'], aux['cam_in'], 
                                              aux['cam_pose'], aux['wl'], aux['h_r'])
            
        action_camera = torch.tensor([action[0], x, y]).unsqueeze(0)
        action_heightmap = action.unsqueeze(0) / torch.tensor([16, 223, 223])

        # Calculate reward
        reward, reward2 = self.trainer.get_reward(state, state_small, action_heightmap, next_state_small, action_camera[0])

        # Update data dictionary
        logger.data['rew'].append(reward.item())
        logger.data['rand'].append(self.random_action)
        logger.data['eps'].append(self.eps)
        # Save data periodically
        if self.steps_done % 50 == 0:
            with open('rew.pkl', 'wb') as f:
                pickle.dump(logger.data, f)

        # Print statistics
        if len(logger.data['rew']) >= 100:
            print('Last 100 rewards:', sum(logger.data['rew'][-100:]) / 100)

        # Store transition in memory if reward is valid
        if reward.item() < 9.99:
            self.trainer.model.memory.push(state.detach().cpu(), action_camera.detach().cpu(), next_state.detach().cpu(), reward.unsqueeze(0).detach().cpu())

        # Optionally print memory usage
        if self.steps_done % 50 == 0:
            print(f"Memory usage: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

#!/usr/bin/env python

import os
import sys
import math
import random
from collections import namedtuple, deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(1, '../slot_attention/')
# Local imports
from model import ContSlotAttentionAutoEncoder, TransitionGNN

# Constants
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
GAMMA: float = 0.1  # Discount factor for pushing actions


# This file containts the different models that can be used as Q Networks
# The Q-network is a resnet or a u-net. It may take as input:
# a) the extracted slots of the current image
# b) the extracted segmentation masks of the current image
# c) the current image


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

GAMMA = 0.1 # low gamma since for pushing actions the future actions do not affect much the reward




# UTILITY FUNCTIONS
# build_grid and SoftPositionEmbed() are for the case when slots are the input
def build_grid(resolution):
    ranges = [np.linspace(0., 1., num=res) for res in resolution]
    grid = np.meshgrid(*ranges, sparse=False, indexing="ij")
    grid = np.stack(grid, axis=-1)
    grid = np.reshape(grid, [resolution[0], resolution[1], -1])
    grid = np.expand_dims(grid, axis=0)
    grid = grid.astype(np.float32)
    return torch.from_numpy(np.concatenate([grid, 1.0 - grid], axis=-1)).to(device)

class SoftPositionEmbed(nn.Module):
    def __init__(self, hidden_size, resolution):
        """Builds the soft position embedding layer."""
        super().__init__()
        self.embedding = nn.Linear(4, hidden_size, bias=True)
        self.grid = build_grid(resolution)

    def forward(self, inputs):
        grid = self.embedding(self.grid)
        return inputs + grid

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2. This block is used to extract features."""
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.01, inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)

# takes as input slots and outputs one score mask that indictates where to push
class DQN_v2(nn.Module):
    def __init__(self, hid_dim = 128, resolution = (224, 224), out_dim = 1, init_res = 8, start_dim = 32):
        super().__init__()
        self.fc = nn.Linear(hid_dim, start_dim)
        self.conv1 = nn.ConvTranspose2d(start_dim, start_dim, 5, stride=(2, 2), padding=2, output_padding=0)
        self.conv2 = nn.ConvTranspose2d(start_dim, start_dim//2, 5, stride=(2, 2), padding=2, output_padding=0)
        self.conv3 = nn.ConvTranspose2d(start_dim//2, start_dim//4, 5, stride=(2, 2), padding=2, output_padding=0)
        self.conv4 = nn.ConvTranspose2d(start_dim//4, start_dim//8, 5, stride=(2, 2), padding=2, output_padding=0)
        self.conv5 = nn.ConvTranspose2d(start_dim//8, out_dim, 3, stride=(2, 2), padding=2, output_padding=1)
        #self.conv6 = nn.ConvTranspose2d(hid_dim//32, out_dim, 3, stride=(1, 1), padding=2, output_padding=0)
        self.decoder_initial_size = (init_res, init_res)
        self.decoder_pos = SoftPositionEmbed(start_dim, self.decoder_initial_size)
        self.resolution = resolution

    def forward(self, x):
        x = F.relu(self.fc(x))
        bs, ns = x.shape[:2]
        x = x.reshape((-1, x.shape[-1])).unsqueeze(1).unsqueeze(2)
        x = x.repeat((1, 8, 8, 1))
        x = self.decoder_pos(x)
        x = x.permute(0,3,1,2)
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.conv3(x)
        x = F.relu(x)
        x = self.conv4(x)
        x = F.relu(x)
        x = self.conv5(x)
        print(x.shape)
        #x = F.relu(x)
        #x = self.conv6(x)
        x = x.permute(0,2,3,1)
        return x.reshape(bs, ns, self.resolution[0], -1)



# takes as input K segmentation masks and outputs score mask that indictates where to push
class DQN_v4(nn.Module):
    def __init__(self, in_channels=10, out_channels=1, base_channels=16, H = 480,W = 640):
        """
        A smaller U-Net with two levels of downsampling.
        
        Parameters:
          - in_channels: number of input channels (10 segmentation masks).
          - out_channels: number of output channels (1 reward prediction map).
          - base_channels: number of channels in the first layer.
        """
        super(DQN_v4, self).__init__()
        # Encoder (Downsampling)
        self.down1 = DoubleConv(in_channels, base_channels)        # 128x128 -> 128x128
        self.pool1 = nn.MaxPool2d(2)                                # 128x128 -> 64x64
        
        self.down2 = DoubleConv(base_channels, base_channels * 2)    # 64x64 -> 64x64
        self.pool2 = nn.MaxPool2d(2)                                # 64x64 -> 32x32
        
        # Bottleneck
        self.bottleneck = DoubleConv(base_channels * 2, base_channels * 4)  # 32x32
        
        # Decoder (Upsampling)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)  # 32x32 -> 64x64
        self.conv_up2 = DoubleConv(base_channels * 4, base_channels * 2)  # after concatenation
        
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)  # 64x64 -> 128x128
        self.conv_up1 = DoubleConv(base_channels * 2, base_channels)  # after concatenation
        
        # Final output layer (still 128x128)
        self.conv_last = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        self.H, self.W = (H,W)
    
    def forward(self, x):
        # Encoder
        conv1 = self.down1(x)        # -> (batch, base_channels, 128, 128)
        x = self.pool1(conv1)        # -> (batch, base_channels, 64, 64)
        
        conv2 = self.down2(x)        # -> (batch, base_channels*2, 64, 64)
        x = self.pool2(conv2)        # -> (batch, base_channels*2, 32, 32)
        
        # Bottleneck
        x = self.bottleneck(x)       # -> (batch, base_channels*4, 32, 32)
        
        # Decoder
        x = self.up2(x)              # -> (batch, base_channels*2, 64, 64)
        x = torch.cat([x, conv2], dim=1)  # Concatenate along the channel dimension
        x = self.conv_up2(x)         # -> (batch, base_channels*2, 64, 64)
        
        x = self.up1(x)              # -> (batch, base_channels, 128, 128)
        x = torch.cat([x, conv1], dim=1)
        x = self.conv_up1(x)         # -> (batch, base_channels, 128, 128)
        
        x = self.conv_last(x)        # -> (batch, out_channels, 128, 128)
        
        # Upsample to the desired 224x224 output
        x = F.interpolate(x, size=(self.H, self.W), mode='bilinear', align_corners=False)
        return x


#  A memory buffer to store state, action, next state, reward tuples
Transition = namedtuple('Transition',
                        ('state', 'action', 'next_state', 'reward'))

class ReplayMemory(object):

    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

 
# If the network takes as input slots use this model
# Not trained yet
class DQN_slots(nn.Module):
    def __init__(self, num_slots = 10, hid_dim = 128, pretrained = '../slot_attention/cont1.ckpt', bs=4):
        super(DQN_slots, self).__init__()
        self.bs = bs
        self.num_slots =  num_slots
        self.slot_encoder = ContSlotAttentionAutoEncoder((224,224), encoder_pre = True, mae = False, num_slots = num_slots, num_iterations = 5, 
                                     hid_dim = 128, action = False, wm = False, mask_= False, clust= False).to(device)
        #self.slot_encoder.load_my_state_dict(torch.load(pretrained, map_location='cpu')['model_state_dict'])
        self.slot_encoder.load_my_state_dict(torch.load(pretrained)['model_state_dict'])
        for param in self.slot_encoder.encoder_cnn.parameters():
                    param.requires_grad = False
        self.policy_net = DQN_v2(hid_dim, (224,224), init_res=8).to(device)
        self.target_net = DQN_v2(hid_dim, (224,224), init_res=8).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.memory = ReplayMemory(10000)
    
    def forward(self, image):
        with torch.no_grad():
            slots = self.slot_encoder.extract_slots(image)
        values = self.policy_net(slots, )
        return slots, values

    
    def get_values_action(self, image, net):
        with torch.no_grad():
            # t.max(1) will return the largest column value of each row.
            # second column on max result is index of where max element was
            # found, so we pick action with the larger expected reward.
            slots = self.slot_encoder.extract_slots(image)
            maxes = net(slots).flatten(1).max(1)
            ind  = maxes.indices
        return maxes.values, torch.tensor([torch.unravel_index(idx, (10, 224, 224)) for idx in ind])


    def optimize_model(self, optimizer):
        if len(self.memory) < self.bs:
            return (torch.zeros(1).to(device), torch.zeros(1).to(device))
        transitions = self.memory.sample(self.bs)
        # Transpose the batch (see https://stackoverflow.com/a/19343/3343043 for
        # detailed explanation). This converts batch-array of Transitions
        # to Transition of batch-arrays.
        batch = Transition(*zip(*transitions))

        # Compute a mask of non-final states and concatenate the batch elements
        # (a final state would've been the one after which simulation ended)
        #non_final_mask = torch.tensor(tuple(map(lambda s: s is not None,
        #                                    batch.next_state)), device=device, dtype=torch.bool)
        #non_final_next_states = torch.cat([s for s in batch.next_state
        #                                            if s is not None])
        state_batch = torch.cat(batch.state).to(device)
        next_state_batch = torch.cat(batch.next_state).to(device)
        action_batch = torch.cat(batch.action).to(device)
        print('re', batch.reward)
        reward_batch = torch.cat(batch.reward).to(device)
        print('train with st, act, rew', state_batch.shape, action_batch.shape, reward_batch.shape)
        # Compute Q(s_t, a) - the model computes Q(s_t), then we select the
        # columns of actions taken. These are the actions which would've been taken
        # for each batch state according to policy_net
        with torch.no_grad():
            slot_batch = self.slot_encoder.extract_slots(state_batch[:,0])
        state_action_values = self.policy_net(slot_batch) #[torch.arange(self.bs),action_batch[:,0], action_batch[:,1], action_batch[:,2]]
        print('got act val', state_action_values.shape)
        # Compute V(s_{t+1}) for all next states.
        # Expected values of actions for non_final_next_states are computed based
        # on the "older" target_net; selecting their best reward with max(1).values
        # This is merged based on the mask, such that we'll have either the expected
        # state value or 0 in case the state was final.
        next_state_values = torch.zeros(self.bs, device=device)
        next_state_values = self.get_values_action(next_state_batch, self.target_net)[0]
        # Compute the expected Q values
        expected_state_action_values = (next_state_values * GAMMA) + reward_batch
        print('exp values', expected_state_action_values)
        # make them as policy net output
        expected_state_a_v = torch.zeros_like(state_action_values).to(device)
        expected_state_a_v[torch.arange(self.bs),action_batch[:,0], action_batch[:,1], action_batch[:,2]] = expected_state_action_values
        # Compute Huber loss
        criterion = nn.SmoothL1Loss()
        #loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))
        loss = criterion(state_action_values, expected_state_a_v)

        # Optimize the model
        optimizer.zero_grad()
        loss.backward()
        # In-place gradient clipping
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        optimizer.step()
        return reward_batch[0], expected_state_action_values[0]


# This is the one USED IN PAPER
# If the network takes as input segmentation masks use this model
class DQN_masks(nn.Module):
    def __init__(self, feasibility_mask = None, num_slots = 10, hid_dim = 128, pretrained = '../slot_attention/res_wm.ckpt', bs=32):
        super(DQN_masks, self).__init__()
        self.bs = bs
        self.num_slots =  num_slots
        self.slot_encoder = ContSlotAttentionAutoEncoder((224,224), encoder_pre = False, mae = False, num_slots = num_slots, num_iterations = 5, 
                                     hid_dim = 128, action = False, wm = False, mask_= False, clust= False).to(device)
        #self.slot_encoder.load_my_state_dict(torch.load(pretrained, map_location='cpu')['model_state_dict'])
        self.slot_encoder.load_my_state_dict(torch.load(pretrained)['model_state_dict'])
        for param in self.slot_encoder.parameters():
                    param.requires_grad = False
        self.policy_net = DQN_v4().to(device)
        self.target_net = DQN_v4().to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.memory = ReplayMemory(10000)
        self.loss = []
        self.feasibility_mask = feasibility_mask
    
    def forward(self, image):
        with torch.no_grad():
            masks = self.slot_encoder.extract_masks(image)
        #print('masks', masks.shape)
        values = self.policy_net(masks )
        return masks, values
    
    def get_values_action(self, image, net):
        with torch.no_grad():
            # t.max(1) will return the largest column value of each row.
            # second column on max result is index of where max element was
            # found, so we pick action with the larger expected reward.
            masks = self.slot_encoder.extract_masks(image)
            maxes = (self.feasibility_mask*net(masks)).flatten(1).max(1)
            ind  = maxes.indices
        return maxes.values, torch.tensor([torch.unravel_index(idx, (1, 224, 224)) for idx in ind])


    def optimize_model(self, optimizer: torch.optim.Optimizer) -> tuple:
        """
        Optimize the policy network using a batch of transitions from replay memory.
        Returns the first reward and target Q-value for logging/monitoring.
        """
        if len(self.memory) < self.bs:
            # Not enough samples to train
            return torch.zeros(1, device=DEVICE), torch.zeros(1, device=DEVICE)

        self.policy_net.train()
        transitions = self.memory.sample(self.bs)
        batch = Transition(*zip(*transitions))

        # Prepare batches
        state_batch = torch.cat(batch.state).detach().to(DEVICE)
        next_state_batch = torch.cat(batch.next_state).detach().to(DEVICE)
        action_batch = torch.cat(batch.action).detach().to(DEVICE)
        reward_batch = torch.cat(batch.reward).detach().to(DEVICE)

        # Compute Q(s_t, a) for current states
        with torch.no_grad():
            mask_batch = self.slot_encoder.extract_masks(state_batch[:, 0]).detach()
        state_action_values = self.policy_net(mask_batch)

        # Compute V(s_{t+1}) for next states using target network
        next_state_values = self.get_values_action(next_state_batch, self.target_net)[0]
        target_state_action_values = (next_state_values * GAMMA) + reward_batch

        # Gather predicted Q-values for taken actions
        predicted_q = state_action_values[torch.arange(self.bs), 0, action_batch[:, 1], action_batch[:, 2]]

        # Compute loss (Huber)
        criterion = nn.SmoothL1Loss()
        loss = criterion(target_state_action_values.detach(), predicted_q)
        self.loss.append(loss.item())
        if len(self.loss) > 100:
            self.loss = []

        # Optimize
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 50)
        optimizer.step()

        return reward_batch[0], target_state_action_values[0]


# If the network takes as input segmentation masks and the actions can have several orientations
# use this model.
# I havent manage to train this effectivenly
class DQN_masks_orientation(nn.Module):
    def __init__(self, num_slots = 10, hid_dim = 128, orientations = 4, pretrained = '../slot_attention/res_wm.ckpt', bs=32):
        super(DQN_masks_orientation, self).__init__()
        self.bs = bs
        self.num_slots =  num_slots
        self.slot_encoder = ContSlotAttentionAutoEncoder((224,224), encoder_pre = False, mae = False, num_slots = num_slots, num_iterations = 5, 
                                     hid_dim = 128, action = False, wm = False, mask_= False, clust= False).to(device)
        #self.slot_encoder.load_my_state_dict(torch.load(pretrained, map_location='cpu')['model_state_dict'])
        self.slot_encoder.load_my_state_dict(torch.load(pretrained)['model_state_dict'])
        for param in self.slot_encoder.parameters():
                    param.requires_grad = False
        self.policy_net = DQN_v4(out_channels = orientations).to(device)
        self.target_net = DQN_v4(out_channels = orientations).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.memory = ReplayMemory(10000)
        self.loss = []
        self.orientations = orientations
    
    def forward(self, image):
        with torch.no_grad():
            masks = self.slot_encoder.extract_masks(image)
        #print('masks', masks.shape)
        values = self.policy_net(masks )
        return masks, values

    
    def get_values_action(self, image, net):
        with torch.no_grad():
            # t.max(1) will return the largest column value of each row.
            # second column on max result is index of where max element was
            # found, so we pick action with the larger expected reward.
            masks = self.slot_encoder.extract_masks(image)
            maxes = net(masks).flatten(1).max(1)
            ind  = maxes.indices
        return maxes.values, torch.tensor([torch.unravel_index(idx, (1, 224, 224)) for idx in ind])

    def dqn_get_values_action(self, image, net):
        H, W = 480, 640
        with torch.no_grad():
            # t.max(1) will return the largest column value of each row.
            # second column on max result is index of where max element was
            # found, so we pick action with the larger expected reward.
            masks = self.slot_encoder.extract_masks(image)
            best_next_actions = self.policy_net(masks)  # Get best actions
            print(best_next_actions.shape)
            argmax_indices = torch.argmax(best_next_actions.view(self.bs, -1), dim=1)

            # Convert to (channel, height, width) indices
            c_idx, hw_idx = (argmax_indices// (H * W)), (argmax_indices% (H * W))
            h_idx, w_idx = (hw_idx // W), (hw_idx % W)
            #print('idx', c_idx, h_idx, w_idx.shape)
            next_val =  self.target_net(masks)[
                torch.arange(self.bs), c_idx, h_idx, w_idx 
            ]
            #print('n val', next_val)
        return next_val, None

    def optimize_model(self, optimizer):
        if len(self.memory) < self.bs:
            return (torch.zeros(1).to(device), torch.zeros(1).to(device))
        self.policy_net.train()
        transitions = self.memory.sample(self.bs)
        # Transpose the batch (see https://stackoverflow.com/a/19343/3343043 for
        # detailed explanation). This converts batch-array of Transitions
        # to Transition of batch-arrays.
        batch = Transition(*zip(*transitions))


        state_batch = torch.cat(batch.state).detach().to(device)
        next_state_batch = torch.cat(batch.next_state).detach().to(device)
        action_batch = torch.cat(batch.action).detach().to(device)
        reward_batch = torch.cat(batch.reward).detach().to(device)
        print('training reward', reward_batch.detach().cpu().numpy())
        print('train with st, act, rew', state_batch.shape, action_batch.shape, reward_batch.shape)
        # Compute Q(s_t, a) - the model computes Q(s_t), then we select the
        # columns of actions taken. These are the actions which would've been taken
        # for each batch state according to policy_net
        with torch.no_grad():
            mask_batch = self.slot_encoder.extract_masks(state_batch[:,0]).detach()
        state_action_values = self.policy_net(mask_batch) 
        # Compute V(s_{t+1}) for all next states.
        # Expected values of actions for non_final_next_states are computed based
        # on the "older" target_net; selecting their best reward with max(1).values
        # This is merged based on the mask, such that we'll have either the expected
        # state value or 0 in case the state was final.
        next_state_values = self.dqn_get_values_action(next_state_batch, self.target_net)[0]
        #print('n state v', next_state_values.shape)
        # Compute the expected Q values
        target_state_action_values = (next_state_values * GAMMA) + reward_batch.long()
        print('target values', target_state_action_values)
        # make them as policy net output
        #expected_state_a_v = torch.zeros_like(state_action_values).to(device)
        #expected_state_a_v[torch.arange(self.bs),0,action_batch[:,1], action_batch[:,2]] = expected_state_action_values
        expected_state_a_v = state_action_values[torch.arange(self.bs), action_batch[:, 0], action_batch[:, 1], action_batch[:, 2]]
        print('got pred act val', expected_state_a_v.cpu().detach())
        # Compute Huber loss
        criterion = nn.SmoothL1Loss()
        #loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))
        loss = criterion(target_state_action_values.detach(), expected_state_a_v)
        self.loss.append(loss.item())
        print('model losses: ', sum(self.loss)/len(self.loss))
        if len(self.loss) > 100:
            self.loss = []

        # Optimize the model
        optimizer.zero_grad()
        loss.backward()
        # In-place gradient clipping
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 5)
        optimizer.step()
        return reward_batch[0], target_state_action_values[0]




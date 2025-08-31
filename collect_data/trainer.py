import os
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from utils import CrossEntropyLoss2d
from scipy import ndimage
from collect_data.rl_models import *
import torch.optim as optim
#import matplotlib.pyplot as plt
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

COLOR_REF = torch.tensor([0.4, 0.6, 0.7])     # reference color for coarse mask
COLOR_EPS = 0.4                                # L1 distance threshold to COLOR_REF
CH_DIFF_EPS = 0.05                             # |R-G| threshold
REWARD_SCALE = 500.0                           # final reward multiplier
SMALL_H = 128
SMALL_W = 128
CAM_H = 480
CAM_W = 640

# only get_reward(), recv2() and train() are used
class Trainer(object):
    def __init__(self, orientations = 1, l_r = 1e-4, feasibility_mask = None,
                 load_snapshot = False, snapshot_file= None):
        self.t = 0
        self.TAU = 0.005 # hyperparamter for soft update of target q netwrok
        if orientations == 1:
            self.model =  DQN_masks(feasibility_mask).to(device)
        else:
            self.model =  DQN_masks_orientation(orientations = orientations).to(device)
        self.reward_model = ContSlotAttentionAutoEncoder((224,224), encoder_pre = False, mae = False, num_slots = 10, num_iterations = 5, 
                                     hid_dim = 128, action = False, wm = False, mask_= False, clust= False).to(device)
        #self.slot_encoder.load_my_state_dict(torch.load(pretrained, map_location='cpu')['model_state_dict'])
        self.reward_model.load_my_state_dict(torch.load('../slot_attention/res_rand_wm.ckpt')['model_state_dict'])
        self.reward_wm = TransitionGNN(batch_size=1).to(device)
        self.reward_wm.load_state_dict(torch.load('../slot_attention/res_rand_wm.ckpt')['nps'])
        
        for param in self.reward_model.parameters():
                    param.requires_grad = False
        for param in self.reward_wm.parameters():
                    param.requires_grad = False

        # Initialize Huber loss
        self.criterion = torch.nn.SmoothL1Loss(reduce=False) # Huber loss

        # Load pre-trained model
        if load_snapshot:
            self.model.load_state_dict(torch.load(snapshot_file))
            print('Pre-trained model snapshot loaded from: %s' % (snapshot_file))


        # Set model to training mode
        self.model.train()
        self.reward_model.eval()
        self.reward_wm.eval()
        # Initialize optimizer
        #self.optimizer = torch.optim.SGD(self.model.parameters(), lr=1e-4, momentum=0.9, weight_decay=2e-5)
        self.optimizer = optim.AdamW(self.model.policy_net.parameters(), lr=l_r, amsgrad=True)
        self.iteration = 0

        # Initialize lists to save execution info and RL variables
        #self.executed_action_log = []
        self.label_value_log = []
        self.reward_value_log = []
        self.predicted_value_log = []
        self.use_heuristic_log = []
        self.is_exploit_log = []
        self.clearance_log = []

        self.rec_loss = nn.MSELoss()


    # Pre-load execution info and RL variables
    def preload(self, transitions_directory):
        self.executed_action_log = np.loadtxt(os.path.join(transitions_directory, 'executed-action.log.txt'), delimiter=' ')
        self.iteration = self.executed_action_log.shape[0] - 2
        self.executed_action_log = self.executed_action_log[0:self.iteration,:]
        self.executed_action_log = self.executed_action_log.tolist()
        self.label_value_log = np.loadtxt(os.path.join(transitions_directory, 'label-value.log.txt'), delimiter=' ')
        self.label_value_log = self.label_value_log[0:self.iteration]
        self.label_value_log.shape = (self.iteration,1)
        self.label_value_log = self.label_value_log.tolist()
        self.predicted_value_log = np.loadtxt(os.path.join(transitions_directory, 'predicted-value.log.txt'), delimiter=' ')
        self.predicted_value_log = self.predicted_value_log[0:self.iteration]
        self.predicted_value_log.shape = (self.iteration,1)
        self.predicted_value_log = self.predicted_value_log.tolist()
        self.reward_value_log = np.loadtxt(os.path.join(transitions_directory, 'reward-value.log.txt'), delimiter=' ')
        self.reward_value_log = self.reward_value_log[0:self.iteration]
        self.reward_value_log.shape = (self.iteration,1)
        self.reward_value_log = self.reward_value_log.tolist()
        self.use_heuristic_log = np.loadtxt(os.path.join(transitions_directory, 'use-heuristic.log.txt'), delimiter=' ')
        self.use_heuristic_log = self.use_heuristic_log[0:self.iteration]
        self.use_heuristic_log.shape = (self.iteration,1)
        self.use_heuristic_log = self.use_heuristic_log.tolist()
        self.is_exploit_log = np.loadtxt(os.path.join(transitions_directory, 'is-exploit.log.txt'), delimiter=' ')
        self.is_exploit_log = self.is_exploit_log[0:self.iteration]
        self.is_exploit_log.shape = (self.iteration,1)
        self.is_exploit_log = self.is_exploit_log.tolist()
        self.clearance_log = np.loadtxt(os.path.join(transitions_directory, 'clearance.log.txt'), delimiter=' ')
        self.clearance_log.shape = (self.clearance_log.shape[0],1)
        self.clearance_log = self.clearance_log.tolist()

    # Compute forward pass through model to compute affordances/Q
    def old_forward(self, color_heightmap, depth_heightmap, is_volatile=False, specific_rotation=-1):

        # Apply 2x scale to input heightmaps
        color_heightmap_2x = ndimage.zoom(color_heightmap, zoom=[2,2,1], order=0)
        depth_heightmap_2x = ndimage.zoom(depth_heightmap, zoom=[2,2], order=0)
        assert(color_heightmap_2x.shape[0:2] == depth_heightmap_2x.shape[0:2])

        # Add extra padding (to handle rotations inside network)
        diag_length = float(color_heightmap_2x.shape[0]) * np.sqrt(2)
        diag_length = np.ceil(diag_length/32)*32
        padding_width = int((diag_length - color_heightmap_2x.shape[0])/2)
        color_heightmap_2x_r =  np.pad(color_heightmap_2x[:,:,0], padding_width, 'constant', constant_values=0)
        color_heightmap_2x_r.shape = (color_heightmap_2x_r.shape[0], color_heightmap_2x_r.shape[1], 1)
        color_heightmap_2x_g =  np.pad(color_heightmap_2x[:,:,1], padding_width, 'constant', constant_values=0)
        color_heightmap_2x_g.shape = (color_heightmap_2x_g.shape[0], color_heightmap_2x_g.shape[1], 1)
        color_heightmap_2x_b =  np.pad(color_heightmap_2x[:,:,2], padding_width, 'constant', constant_values=0)
        color_heightmap_2x_b.shape = (color_heightmap_2x_b.shape[0], color_heightmap_2x_b.shape[1], 1)
        color_heightmap_2x = np.concatenate((color_heightmap_2x_r, color_heightmap_2x_g, color_heightmap_2x_b), axis=2)
        depth_heightmap_2x =  np.pad(depth_heightmap_2x, padding_width, 'constant', constant_values=0)

        # Pre-process color image (scale and normalize)
        image_mean = [0.485, 0.456, 0.406]
        image_std = [0.229, 0.224, 0.225]
        input_color_image = color_heightmap_2x.astype(float)/255
        for c in range(3):
            input_color_image[:,:,c] = (input_color_image[:,:,c] - image_mean[c])/image_std[c]

        # Pre-process depth image (normalize)
        image_mean = [0.01, 0.01, 0.01]
        image_std = [0.03, 0.03, 0.03]
        depth_heightmap_2x.shape = (depth_heightmap_2x.shape[0], depth_heightmap_2x.shape[1], 1)
        input_depth_image = np.concatenate((depth_heightmap_2x, depth_heightmap_2x, depth_heightmap_2x), axis=2)
        for c in range(3):
            input_depth_image[:,:,c] = (input_depth_image[:,:,c] - image_mean[c])/image_std[c]

        # Construct minibatch of size 1 (b,c,h,w)
        input_color_image.shape = (input_color_image.shape[0], input_color_image.shape[1], input_color_image.shape[2], 1)
        input_depth_image.shape = (input_depth_image.shape[0], input_depth_image.shape[1], input_depth_image.shape[2], 1)
        input_color_data = torch.from_numpy(input_color_image.astype(np.float32)).permute(3,2,0,1)
        input_depth_data = torch.from_numpy(input_depth_image.astype(np.float32)).permute(3,2,0,1)

        # Pass input data through model
        output_prob, state_feat = self.model.forward(input_color_data, input_depth_data, is_volatile, specific_rotation)

        

        # Return Q values (and remove extra padding)
        for rotate_idx in range(len(output_prob)):
            if rotate_idx == 0:
                push_predictions = output_prob[rotate_idx][0].cpu().data.numpy()[:,0,int(padding_width/2):int(color_heightmap_2x.shape[0]/2 - padding_width/2),int(padding_width/2):int(color_heightmap_2x.shape[0]/2 - padding_width/2)]
                grasp_predictions = output_prob[rotate_idx][1].cpu().data.numpy()[:,0,int(padding_width/2):int(color_heightmap_2x.shape[0]/2 - padding_width/2),int(padding_width/2):int(color_heightmap_2x.shape[0]/2 - padding_width/2)]
            else:
                push_predictions = np.concatenate((push_predictions, output_prob[rotate_idx][0].cpu().data.numpy()[:,0,int(padding_width/2):int(color_heightmap_2x.shape[0]/2 - padding_width/2),int(padding_width/2):int(color_heightmap_2x.shape[0]/2 - padding_width/2)]), axis=0)
                grasp_predictions = np.concatenate((grasp_predictions, output_prob[rotate_idx][1].cpu().data.numpy()[:,0,int(padding_width/2):int(color_heightmap_2x.shape[0]/2 - padding_width/2),int(padding_width/2):int(color_heightmap_2x.shape[0]/2 - padding_width/2)]), axis=0)

        return push_predictions, grasp_predictions, state_feat


    def get_label_value(self, primitive_action, next_state, grasp_success, change_detected, prev_push_predictions, prev_grasp_predictions, next_color_heightmap, next_depth_heightmap):

            current_reward = torch.randn(1)

            # Compute future reward
            future_reward, f_act = self.model(next_state)
            if not change_detected and not grasp_success:
                future_reward = 0
            else:
                next_push_predictions, next_grasp_predictions, next_state_feat = self.forward(next_color_heightmap, next_depth_heightmap, is_volatile=True)
                future_reward = max(np.max(next_push_predictions), np.max(next_grasp_predictions))

                # # Experiment: use Q differences
                # push_predictions_difference = next_push_predictions - prev_push_predictions
                # grasp_predictions_difference = next_grasp_predictions - prev_grasp_predictions
                # future_reward = max(np.max(push_predictions_difference), np.max(grasp_predictions_difference))
            future_reward, f_act = self.model(next_state)

            print('Current reward: %f' % (current_reward))
            print('Future reward: %f' % (future_reward))
            if primitive_action == 'push' and not self.push_rewards:
                expected_reward = self.future_reward_discount * future_reward
                print('Expected reward: %f + %f x %f = %f' % (0.0, self.future_reward_discount, future_reward, expected_reward))
            else:
                expected_reward = current_reward + self.future_reward_discount * future_reward
                print('Expected reward: %f + %f x %f = %f' % (current_reward, self.future_reward_discount, future_reward, expected_reward))
            return expected_reward, current_reward
    
    def energy(self, state,next_state, sigma=0.5):
        """Energy function based on normalized squared L2 norm."""
        norm = 0.5 / (sigma**2)
        diff = state - next_state

        return norm * diff.pow(2).sum(2) #.mean(1)

    def rect(self, y, x, img_size=(128, 128), rect_size=(50, 30)):
        # Create an empty binary mask
        mask = torch.zeros(img_size, dtype=torch.uint8)

        # Compute rectangle bounds
        x_min = max(0, x - rect_size[1] // 2)
        x_max = min(img_size[1], x + rect_size[1] // 2)
        y_min = max(0, y - rect_size[0] // 2)
        y_max = min(img_size[0], y + rect_size[0] // 2)

        # Fill the mask with ones inside the rectangle
        mask[y_min:y_max, x_min:x_max] = 1

        return mask
    
    def recv2(self, y, x, img_size=(128, 128), rect_size=(40, 30), angle=0):
        """
        Generates a binary mask of size `img_size` with a rotated rectangle of size `rect_size`
        centered at (x, y), using PyTorch.

        Parameters:
            x (int): X-coordinate of the rectangle center.
            y (int): Y-coordinate of the rectangle center.
            img_size (tuple): Size of the output mask (height, width).
            rect_size (tuple): Size of the rectangle (height, width).
            angle (float): Rotation angle in degrees (0 to 360).

        Returns:
            torch.Tensor: Binary mask of shape (224, 224), dtype=torch.uint8.
        """
        # Create an empty binary mask
        mask = torch.zeros(img_size, dtype=torch.uint8)

        # Convert angle to radians
        theta = math.radians(180 - angle)

        # Compute half-dimensions
        h_half, w_half = rect_size[0] / 2, rect_size[1] / 2

        # Define rectangle corners before rotation
        corners = torch.tensor([
            [-w_half, -h_half],  # Top-left
            [w_half, -h_half],   # Top-right
            [w_half, h_half],    # Bottom-right
            [-w_half, h_half]    # Bottom-left
        ], dtype=torch.float32)

        # Rotation matrix
        rotation_matrix = torch.tensor([
            [math.cos(theta), -math.sin(theta)],
            [math.sin(theta), math.cos(theta)]
        ], dtype=torch.float32)

        # Rotate the corners
        rotated_corners = (rotation_matrix @ corners.T).T  # Shape: (4,2)

        # Translate to center position (x, y)
        rotated_corners[:, 0] += x
        rotated_corners[:, 1] += y + 10

        # Convert to integer pixel coordinates
        rotated_corners = rotated_corners.round().int()

        # Ensure corners stay within bounds
        rotated_corners[:, 0] = torch.clamp(rotated_corners[:, 0], 0, img_size[1] - 1)
        rotated_corners[:, 1] = torch.clamp(rotated_corners[:, 1], 0, img_size[0] - 1)

        # Get x and y coordinates of the mask
        y_grid, x_grid = torch.meshgrid(torch.arange(img_size[0]), torch.arange(img_size[1]), indexing='ij')

        # Convert grid points to shape (num_pixels, 2)
        grid_points = torch.stack([x_grid.flatten(), y_grid.flatten()], dim=1).float()

        # Function to check if points are inside a polygon
        def is_inside_polygon(points, polygon):
            """
            Uses the ray-casting algorithm to determine if a point is inside a polygon.
            """
            num_vertices = polygon.shape[0]
            inside = torch.zeros(points.shape[0], dtype=torch.bool)

            j = num_vertices - 1
            for i in range(num_vertices):
                xi, yi = polygon[i]
                xj, yj = polygon[j]
                j = i

                is_below = ((yi > points[:, 1]) != (yj > points[:, 1]))
                intersect = (points[:, 0] < (xj - xi) * (points[:, 1] - yi) / (yj - yi + 1e-10) + xi)

                inside ^= is_below & intersect  # XOR to toggle inside/outside state

            return inside

        # Check which pixels fall inside the rotated rectangle
        inside_mask = is_inside_polygon(grid_points, rotated_corners)

        # Apply the mask
        mask.view(-1)[inside_mask] = 1

        return mask
    
    def rew_enc(self, pred, gt, before, before_gt):
        pred = F.interpolate(pred, size=(224, 224), mode='bilinear', align_corners=False)
        before = F.interpolate(before, size=(224, 224), mode='bilinear', align_corners=False)
        with torch.no_grad():
            #self.reward_model.encoder_cnn.poss = False
            gt_feat = self.reward_model.encoder_cnn(gt.to(device))
            gt_feat = self.reward_model.first_norm(gt_feat)
            gt_feat = self.reward_model.fc1(gt_feat)
            gt_feat = F.relu(gt_feat)
            gt_feat = self.reward_model.fc2(gt_feat).flatten(1)
            
            feat = self.reward_model.encoder_cnn(pred.to(device))
            feat = self.reward_model.first_norm(feat)
            feat = self.reward_model.fc1(feat)
            feat = F.relu(feat)
            feat = self.reward_model.fc2(feat).flatten(1)

            before_gt = self.reward_model.encoder_cnn(before_gt.to(device))
            before_gt = self.reward_model.first_norm(before_gt)
            before_gt = self.reward_model.fc1(before_gt)
            before_gt = F.relu(before_gt)
            before_gt = self.reward_model.fc2(before_gt).flatten(1)
            
            before = self.reward_model.encoder_cnn(before.to(device))
            before = self.reward_model.first_norm(before)
            before = self.reward_model.fc1(before)
            before = F.relu(before)
            before = self.reward_model.fc2(before).flatten(1)

            self.reward_model.encoder_cnn.poss = True
        loss = nn.functional.cosine_similarity(gt_feat, feat) 
        loss2 = nn.functional.cosine_similarity(before_gt, before) 
        return loss.item(), loss2.item()


    def plot(self, strs, r, r_, image_tr, masks_, masks_gt_, masks_gtb_, recons_, recons_gt_, state, action, state_small):
        import matplotlib.pyplot as plt
        immm = [r[0], image_tr[0,0], r_[0], image_tr[0,-1]]
        print('action', action)
        # Create a large figure with multiple subplots
        fig, axes = plt.subplots(12, 5, figsize=(30, 30))  # Adjust grid size based on number of plots
        fig.suptitle('All Visualizations', fontsize=40)  # Global title

        # Row 1: Original & Reconstructed Image
        axes[0, 0].imshow(immm[0].permute(1,2,0).cpu().detach())
        axes[0, 0].set_title('Original Image', fontsize=20)

        axes[0, 1].imshow(immm[1].permute(1,2,0).cpu().detach())
        axes[0, 1].set_title('Predicted Reconstructed Image', fontsize=20)
        axes[0, 2].imshow(immm[2].permute(1,2,0).cpu().detach())
        axes[0, 2].set_title('Predicted Reconstructed Image', fontsize=20)
        axes[0, 3].imshow(immm[3].permute(1,2,0).cpu().detach())
        axes[0, 3].set_title('Predicted Reconstructed Image', fontsize=20)
        timi = ((state_small[0,-1].permute(1,2,0).cpu().detach() - immm[2].permute(1,2,0).cpu().detach())**2)
        axes[0, 4].imshow( timi  )
        axes[0, 4].set_title(f"{(timi[:,25:,:].mean()):.5f}", fontsize=25)

        # Row 2: Masks
        for i in range(10):
            row, col = divmod(i, 5)
            axes[1+row, col].imshow(masks_[i]*recons_[i], cmap='gray')
            axes[1+row, col].axis('off')
        axes[1, 0].set_title('Predicted Masks', fontsize=20)
        rec = self.recv2(int(128*action[1].item()/480), int(128*action[2].item()/640), angle = int(360*action[0].item()))
        timi = ((state_small[0,-1].permute(1,2,0).cpu().detach() - immm[2].permute(1,2,0).cpu().detach())**2)*rec.unsqueeze(-1)
        axes[1, 4].imshow(timi )
        axes[1, 4].set_title(f"{(timi[:,25:,:].mean()):.5f}", fontsize=25)
        axes[2, 4].imshow(rec )

        # Row 3: Ground Truth Masks
        for i in range(10):
            row, col = divmod(i, 5)
            axes[3+row, col].imshow(masks_gt_[i]*recons_gt_[i], cmap='gray')
            axes[3+row, col].axis('off')
        axes[3, 0].set_title('Ground Truth Masks', fontsize=20)

        # Row 4: Before Action Masks
        for i in range(10):
            row, col = divmod(i, 5)
            axes[5+row, col].imshow(masks_gtb_[i], cmap='gray')
            axes[5+row, col].axis('off')
        axes[5, 0].set_title('GT Masks Before Action', fontsize=20)

        # Row 5: Masked Reconstructions
        for i in range(10):
            row, col = divmod(i, 5)
            axes[7+row, col].imshow(self.dilate(masks_gtb_[i]) * self.dilate(masks_gt_[i]), cmap='gray')
            axes[7+row, col].axis('off')
        axes[7, 0].set_title('MASKS', fontsize=20)
        print(int(128*action[1].item()/480), int(128*action[2].item()/640))
        #rec = self.rect(int(128*action[1].item()/480), int(128*action[2].item()/640)) #.numpy()
        # Row 6: Reconstruction Errors
        for i in range(10):
            row, col = divmod(i, 5)
            val = 50 * np.abs((masks_[i]- masks_gt_[i])) #*rec.unsqueeze(-1).numpy() #   *self.dilate(masks_gt_[i])*self.dilate(masks_gtb_[i])
            axes[9+row, col].imshow(val, cmap='gray')
            axes[9+row, col].axis('off')
            axes[9+row, col].set_title(f"{(val[25:,:].mean()):.5f}", fontsize=25)
        #axes[9, 0].set_title('Predicted Recon Error with Masks dil', fontsize=20)
        for i in range(5):
            axes[11, i].imshow(state[0][i].permute(1,2,0).detach(), cmap='gray')
            axes[11, i].axis('off')
        axes[11, 0].set_title('state', fontsize=20)
        # Adjust layout for better visibility
        #plt.tight_layout(rect=[0, 0, 1, 0.97])  # Leave space for suptitle
        plt.savefig(strs+'.png')

    def plotv2(self, strs, r, r_, image_tr, masks_, masks_gt_, masks_gtb_, recons_, recons_gt_, state, action, state_small):
        import matplotlib.pyplot as plt
        immm = [r[0], image_tr[0,0], r_[0], image_tr[0,-1]]
        print('action', action)
        # Create a large figure with multiple subplots
        fig, axes = plt.subplots(3, 5, figsize=(30, 30))  # Adjust grid size based on number of plots
        fig.suptitle('All Visualizations', fontsize=40)  # Global title

        # Row 1: Original & Reconstructed Image
        axes[0, 0].imshow(immm[0].permute(1,2,0))
        axes[0, 0].set_title('Original Image', fontsize=20)

        axes[0, 1].imshow(immm[1].permute(1,2,0))
        axes[0, 1].set_title('Predicted Reconstructed Image', fontsize=20)
        axes[0, 2].imshow(immm[2].permute(1,2,0))
        axes[0, 2].set_title('Predicted Reconstructed Image', fontsize=20)
        axes[0, 3].imshow(immm[3].permute(1,2,0))
        axes[0, 3].set_title('Predicted Reconstructed Image', fontsize=20)
        timi = ((state_small[0,-1].permute(1,2,0).cpu().detach() - immm[2].permute(1,2,0).cpu().detach())**2)
        axes[0, 4].imshow( timi  )
        axes[0, 4].set_title(f"{(timi[:,25:,:].mean()):.5f}", fontsize=25)

        # Row 2: Masks
        for i in range(10):
            row, col = divmod(i, 5)
            axes[1+row, col].imshow(masks_[i]*recons_[i], cmap='gray')
            axes[1+row, col].axis('off')
        axes[1, 0].set_title('Predicted Masks', fontsize=20)
        rec = self.recv2(int(128*action[1].item()/480), int(128*action[2].item()/640), angle = int(360*action[0].item()))
        prin, meta = state_small[0,-1].permute(1,2,0).cpu().detach(), immm[2].permute(1,2,0).cpu().detach()
        mask_prin = ((prin[:,:,0] - prin[:,:,1]).abs() > 0.05).unsqueeze(-1)
        mask_meta = ((meta[:,:,0] - meta[:,:,1]).abs() > 0.05).unsqueeze(-1)
        mask_prin2 = ((prin -  torch.tensor([0.4, 0.6, 0.7])).abs().sum(dim = -1) > 0.4).unsqueeze(-1)
        mask_meta2 = ((meta -  torch.tensor([0.4, 0.6, 0.7])).abs().sum(dim = -1) > 0.4).unsqueeze(-1)
        timi = (((prin*mask_prin*mask_prin2 -meta*mask_meta*mask_meta2)*rec.unsqueeze(-1)).abs())
        axes[1, 4].imshow(timi )
        axes[1, 4].set_title(f"{(timi[:,:,:].mean()):.5f}", fontsize=25)
        axes[2, 2].imshow(prin*mask_prin*mask_prin2 )
        axes[2, 3].imshow(meta*mask_meta*mask_meta2 )
        axes[2, 4].imshow(rec )
        rewd = self.rew_enc(r_, state[:,-1], r, state[:,0])
        axes[2, 4].set_title(f"{(1 - rewd[0]):.5f}", fontsize=25)
        axes[2, 3].set_title(f"{(-rewd[0] + rewd[1] ):.5f}", fontsize=25)
        prin, meta = state_small[0,0].permute(1,2,0).cpu().detach(), immm[0].permute(1,2,0).cpu().detach()
        mask_prin = ((prin[:,:,0] - prin[:,:,1]).abs() > 0.05).unsqueeze(-1)
        mask_meta = ((meta[:,:,0] - meta[:,:,1]).abs() > 0.05).unsqueeze(-1)
        mask_prin2 = ((prin -  torch.tensor([0.4, 0.6, 0.7])).abs().sum(dim = -1) > 0.4).unsqueeze(-1)
        mask_meta2 = ((meta -  torch.tensor([0.4, 0.6, 0.7])).abs().sum(dim = -1) > 0.4).unsqueeze(-1)
        timi_ = (((prin*mask_prin*mask_prin2 -meta*mask_meta*mask_meta2)*rec.unsqueeze(-1)).abs())
        axes[1, 0].imshow(F.relu(timi - timi_) )
        axes[1, 0].set_title(f"{(F.relu(timi - timi_).mean()):.5f}", fontsize=25)
        axes[1, 1].imshow(timi_ )
        axes[1, 2].imshow(prin*mask_prin*mask_prin2 )
        axes[1, 3].imshow(meta*mask_meta*mask_meta2 )

        plt.savefig('plt/' +strs+'.png')



   
    def dilate(self, mask):
        import cv2
        # Define a kernel (structuring element)
        kernel1 = np.ones((5, 5), np.uint8)  # Adjust size for stronger dilation
        kernel2 = np.ones((5, 5), np.uint8)
        # Apply morphological opening (removes noise)
        cleaned_mask = cv2.morphologyEx(mask[:,:,0], cv2.MORPH_OPEN, kernel1)

        # Apply dilation to expand the main mask without noise
        dilated_mask = cv2.dilate(cleaned_mask, kernel2, iterations=1)

        return np.expand_dims(dilated_mask, axis=-1)

    def get_reward_old(self, state, state_small, action , next_state, global_action):
        # recon loss
        #with torch.no_grad():
        #    pred_state = self.reward_model(state.to(device))[0]
        #print('pred', pred_state.shape)
        #loss = self.rec_loss(pred_state, state_small.to(device))
        #print('state shape', state.shape)
        # mask diff
        #with torch.no_grad():
        #    mask1 = self.model.slot_encoder.extract_masks(state[:,0].to(device))
        #    mask2 = self.model.slot_encoder.extract_masks(state[:,-1].to(device))
        #loss = self.rec_loss(mask1, mask2)
        # pred error
        with torch.no_grad():
            recon_combined, recons, masks, slots1, s2, s_u = self.reward_model(state.to(device))
            slots2 = (slots1[:1] + self.reward_wm(slots1[:1], action.to(torch.float32).to(device))).detach()
            print('pred slots shape', slots1[:1].shape, slots2.shape)
            pred_obs, pred_recs, pred_masks = self.reward_model.from_slots(slots2)
            obs, _, masks_gtb = self.reward_model.from_slots(slots1[:1])
            _, recons_gt, masks_gt = self.reward_model.from_slots(slots1[-1:])
        loss = self.rec_loss(pred_obs.detach().cpu(), next_state).detach() # bs
        #rew2 = torch.topk(self.energy(slots2, slots1[-1:]), k = 3, dim = 1)[0][:,].mean().detach().cpu()
        #rew2 = self.energy(slots2, slots1[-1:])
        recons_, recons_gt_ = pred_recs[0].detach().cpu().numpy(), recons_gt[0].detach().cpu().numpy()
        masks_gtb_, masks_gt_ = masks_gtb[0].detach().cpu().numpy(), masks_gt[0].detach().cpu().numpy()
        #for k in range(10):
        #    en+=(10*(np.abs(recons_[k] - recons_gt_[k])*self.dilate(masks_gtb_[k])*self.dilate(masks_gt_[k])).mean())
        #print(en)
        rec = self.recv2(int(128*global_action[1].item()/480), int(128*global_action[2].item()/640), angle = int(360*global_action[0].item()))
        prin, meta = state_small[0,-1].permute(1,2,0).cpu().detach(), pred_obs[0].permute(1,2,0).cpu().detach()
        mask_prin = ((prin[:,:,0] - prin[:,:,1]).abs() > 0.05).unsqueeze(-1)
        mask_meta = ((meta[:,:,0] - meta[:,:,1]).abs() > 0.05).unsqueeze(-1)
        mask_prin2 = ((prin -  torch.tensor([0.4, 0.6, 0.7])).abs().sum(dim = -1) > 0.4).unsqueeze(-1)
        mask_meta2 = ((meta -  torch.tensor([0.4, 0.6, 0.7])).abs().sum(dim = -1) > 0.4).unsqueeze(-1)
        timi = ((prin*mask_prin*mask_prin2 -meta*mask_meta*mask_meta2).abs())*rec.unsqueeze(-1)
        
        prin, meta = state_small[0,0].permute(1,2,0).cpu().detach(), obs[0].permute(1,2,0).cpu().detach()
        mask_prin = ((prin[:,:,0] - prin[:,:,1]).abs() > 0.05).unsqueeze(-1)
        mask_meta = ((meta[:,:,0] - meta[:,:,1]).abs() > 0.05).unsqueeze(-1)
        mask_prin2 = ((prin -  torch.tensor([0.4, 0.6, 0.7])).abs().sum(dim = -1) > 0.4).unsqueeze(-1)
        mask_meta2 = ((meta -  torch.tensor([0.4, 0.6, 0.7])).abs().sum(dim = -1) > 0.4).unsqueeze(-1)
        timi_ = (((prin*mask_prin*mask_prin2 -meta*mask_meta*mask_meta2)*rec.unsqueeze(-1)).abs())
        timi = (F.relu(timi - timi_) )        
        
        rew2 = timi[:, :,].mean().detach()
        
        
        #self.plotv2(str(self.t), obs.detach().cpu(), pred_obs.detach().cpu(), state.detach().cpu(),pred_masks[0].detach().cpu().numpy(), masks_gt_, masks_gtb_, recons_, recons_gt_, state.detach().cpu(), global_action, state_small )
        self.t+=1
        #rew2 = rew2[rew2<10].mean().detach().cpu()
        return (500)*rew2, loss.cpu() #self.rec_loss(slots2, slots1[-1:]).detach().cpu()
        #return torch.randn(1)
    
    def get_reward(self,
               state: torch.Tensor,         # [B(=1), T, 3, H_big, W_big]  (your reward_model expects this)
               state_small: torch.Tensor,   # [B(=1), T, 3, 128, 128]
               action: torch.Tensor,        # [3] or [B,3] (rot_idx, y, x) in heightmap space OR normalized (see mapping below)
               next_state: torch.Tensor,    # [B(=1), 3, 128, 128]  (target small frame)
               global_action: torch.Tensor, # [3] with (rot(0..1 or idx), y_cam(0..CAM_H-1), x_cam(0..CAM_W-1))
               debug: bool = False):
        """
        Returns:
            reward: torch.Tensor scalar on CPU
            loss:   torch.Tensor scalar on CPU  (MSE between predicted obs and provided next_state)
        """
        B = state.shape[0]
        assert B == 1, "Code assumes batch size 1 for now."

        # --- 0) prepare constants on device
        color_ref  = COLOR_REF.to(device=device, dtype=state.dtype)
        color_eps  = COLOR_EPS
        ch_diff_eps = CH_DIFF_EPS

        # helper to build channel-difference + color-reference masks
        def salient_mask(img_3ch: torch.Tensor) -> torch.Tensor:
            """
            img_3ch: [H,W,3], float in [0,1]
            returns  : [H,W,1] boolean mask (as float)
            """
            # |R - G| > eps
            ch_diff = (img_3ch[..., 0] - img_3ch[..., 1]).abs() > ch_diff_eps
            # |img - color_ref|_1 > color_eps
            col_far = (img_3ch - color_ref).abs().sum(dim=-1) > color_eps
            return (ch_diff & col_far).unsqueeze(-1).float()

        # --- 1) world prediction in slots space, decode to small obs ---
        with torch.no_grad():
            # reward_model returns slots for full sequence; we’ll use first for conditioning & last as baseline
            # expected: recon_combined, recons, masks, slots_seq, *_unused
            _, _, _, slots_seq, _, _ = self.reward_model(state.to(device))   # slots_seq: [T, K, D] or [B,T,K,D] depending on impl

            # normalize slots_seq to [B,T,K,D]
            if slots_seq.dim() == 3:
                slots_seq = slots_seq.unsqueeze(0)  # [1,T,K,D]

            slots_t0  = slots_seq[:, 0:1]   # [1,1,K,D]  (start)
            slots_tn  = slots_seq[:, -1:]   # [1,1,K,D]  (end / baseline)

            # apply action via world model: T(slots_t0, a) -> predicted next slots
            # ensure action is float32 on device
            act = action.to(device=device, dtype=torch.float32)
            if act.dim() == 1:
                act = act.unsqueeze(0)      # [1,3]

            slots_pred = slots_t0 + self.reward_wm(slots_t0, act)  # [1,1,K,D]

            # decode both predicted slots and baselines to small obs (assumed 128x128)
            pred_obs, pred_recs, pred_masks = self.reward_model.from_slots(slots_pred)  # pred_obs: [1,3,128,128]
            obs_t0, _, _   = self.reward_model.from_slots(slots_t0)                     # [1,3,128,128]
            obs_tn, _, _   = self.reward_model.from_slots(slots_tn)                     # [1,3,128,128]

        # --- 2) pixel prediction loss in small space ---
        # next_state is small frame target (128x128); ensure same dtype/device
        loss = F.mse_loss(pred_obs, next_state.to(device=device, dtype=pred_obs.dtype))
        loss_cpu = loss.detach().cpu()

        # --- 3) localized intrinsic reward (ReLU(diff(t+1) - diff(t))) in ROI around action ---
        # Build ROI mask from global_action (camera coords) mapped to 128x128
        # global_action: (rot, y_cam, x_cam); map y_cam/x_cam -> small grid
        with torch.no_grad():
            gact = global_action.to(device=device, dtype=torch.float32)
            y_small = torch.clamp((gact[1] * SMALL_H / CAM_H).long(), 0, SMALL_H - 1)
            x_small = torch.clamp((gact[2] * SMALL_W / CAM_W).long(), 0, SMALL_W - 1)
            angle_deg = int((gact[0].item() if gact[0].numel() == 1 else gact[0]) * 360) if gact[0] <= 1 else int(gact[0].item() * (360.0 / 16))

            # self.recv2 should return [H,W] mask in [0,1] on device ideally; convert if needed
            rec = self.recv2(int(y_small.item()), int(x_small.item()), angle=angle_deg)
            if not torch.is_tensor(rec):
                rec = torch.tensor(rec)
            rec = rec.to(device=device, dtype=pred_obs.dtype)  # [128,128]
            rec = rec.clamp(0, 1).unsqueeze(-1)                # [128,128,1]

            # extract final and initial frames from state_small
            # state_small: [1,T,3,128,128] → [H,W,3]
            prin_tn = state_small[:, -1].to(device=pred_obs.device).squeeze(0).permute(1, 2, 0)  # [128,128,3]
            prin_t0 = state_small[:, 0].to(device=pred_obs.device).squeeze(0).permute(1, 2, 0)   # [128,128,3]

            meta_tn = pred_obs.squeeze(0).permute(1, 2, 0)  # [128,128,3] predicted next
            meta_t0 = obs_t0.squeeze(0).permute(1, 2, 0)    # [128,128,3] decoded from slots_t0

            # salient masks
            m_prin_tn = salient_mask(prin_tn)
            m_meta_tn = salient_mask(meta_tn)
            m_prin_t0 = salient_mask(prin_t0)
            m_meta_t0 = salient_mask(meta_t0)

            # localized per-pixel diffs at t+1 and t
            diff_tn = (prin_tn * m_prin_tn - meta_tn * m_meta_tn).abs() * rec   # [128,128,3]
            diff_t0 = (prin_t0 * m_prin_t0 - meta_t0 * m_meta_t0).abs() * rec   # [128,128,3]

            # reward is the *increase* in localized discrepancy (epistemic novelty)
            # ReLU(diff_tn - diff_t0), then mean
            delta = F.relu(diff_tn - diff_t0)            # [128,128,3]
            rew = delta.mean()                           # scalar tensor on device

        reward_cpu = (REWARD_SCALE * rew).detach().cpu()

        if debug:
            print(f"[reward] mse={loss_cpu.item():.4f}  rew={reward_cpu.item():.4f}")

        return reward_cpu, loss_cpu


    def train(self):
        r1, r2 =  self.model.optimize_model(self.optimizer)
        target_net_state_dict = self.model.target_net.state_dict()
        policy_net_state_dict = self.model.policy_net.state_dict()
        
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*self.TAU + target_net_state_dict[key]*(1-self.TAU)
        self.model.target_net.load_state_dict(target_net_state_dict)
        return r1, r2

    # NOT USED
    def backprop(self, color_heightmap, depth_heightmap, primitive_action, best_pix_ind, label_value):

        if self.method == 'reactive':

            # Compute fill value
            fill_value = 2

            # Compute labels
            label = np.zeros((1,320,320)) + fill_value
            action_area = np.zeros((224,224))
            action_area[best_pix_ind[1]][best_pix_ind[2]] = 1
            # blur_kernel = np.ones((5,5),np.float32)/25
            # action_area = cv2.filter2D(action_area, -1, blur_kernel)
            tmp_label = np.zeros((224,224)) + fill_value
            tmp_label[action_area > 0] = label_value
            label[0,48:(320-48),48:(320-48)] = tmp_label

            # Compute loss and backward pass
            self.optimizer.zero_grad()
            loss_value = 0
            if primitive_action == 'push':
                # loss = self.push_criterion(self.model.output_prob[best_pix_ind[0]][0], Variable(torch.from_numpy(label).long().cuda()))

                # Do forward pass with specified rotation (to save gradients)
                push_predictions, grasp_predictions, state_feat = self.forward(color_heightmap, depth_heightmap, is_volatile=False, specific_rotation=best_pix_ind[0])

                if self.use_cuda:
                    loss = self.push_criterion(self.model.output_prob[0][0], Variable(torch.from_numpy(label).long().cuda()))
                else:
                    loss = self.push_criterion(self.model.output_prob[0][0], Variable(torch.from_numpy(label).long()))
                loss.backward()
                loss_value = loss.cpu().data.numpy()

            elif primitive_action == 'grasp':
                # loss = self.grasp_criterion(self.model.output_prob[best_pix_ind[0]][1], Variable(torch.from_numpy(label).long().cuda()))
                # loss += self.grasp_criterion(self.model.output_prob[(best_pix_ind[0] + self.model.num_rotations/2) % self.model.num_rotations][1], Variable(torch.from_numpy(label).long().cuda()))

                # Do forward pass with specified rotation (to save gradients)
                push_predictions, grasp_predictions, state_feat = self.forward(color_heightmap, depth_heightmap, is_volatile=False, specific_rotation=best_pix_ind[0])

                if self.use_cuda:
                    loss = self.grasp_criterion(self.model.output_prob[0][1], Variable(torch.from_numpy(label).long().cuda()))
                else:
                    loss = self.grasp_criterion(self.model.output_prob[0][1], Variable(torch.from_numpy(label).long()))
                loss.backward()
                loss_value += loss.cpu().data.numpy()

                # Since grasping is symmetric, train with another forward pass of opposite rotation angle
                opposite_rotate_idx = (best_pix_ind[0] + self.model.num_rotations/2) % self.model.num_rotations

                push_predictions, grasp_predictions, state_feat = self.forward(color_heightmap, depth_heightmap, is_volatile=False, specific_rotation=opposite_rotate_idx)

                if self.use_cuda:
                    loss = self.grasp_criterion(self.model.output_prob[0][1], Variable(torch.from_numpy(label).long().cuda()))
                else:
                    loss = self.grasp_criterion(self.model.output_prob[0][1], Variable(torch.from_numpy(label).long()))
                loss.backward()
                loss_value += loss.cpu().data.numpy()

                loss_value = loss_value/2

            print('Training loss: %f' % (loss_value))
            self.optimizer.step()

        elif self.method == 'reinforcement':

            # Compute labels
            label = np.zeros((1,320,320))
            action_area = np.zeros((224,224))
            action_area[best_pix_ind[1]][best_pix_ind[2]] = 1
            # blur_kernel = np.ones((5,5),np.float32)/25
            # action_area = cv2.filter2D(action_area, -1, blur_kernel)
            tmp_label = np.zeros((224,224))
            tmp_label[action_area > 0] = label_value
            label[0,48:(320-48),48:(320-48)] = tmp_label

            # Compute label mask
            label_weights = np.zeros(label.shape)
            tmp_label_weights = np.zeros((224,224))
            tmp_label_weights[action_area > 0] = 1
            label_weights[0,48:(320-48),48:(320-48)] = tmp_label_weights

            # Compute loss and backward pass
            self.optimizer.zero_grad()
            loss_value = 0
            if primitive_action == 'push':

                # Do forward pass with specified rotation (to save gradients)
                push_predictions, grasp_predictions, state_feat = self.forward(color_heightmap, depth_heightmap, is_volatile=False, specific_rotation=best_pix_ind[0])

                if self.use_cuda:
                    loss = self.criterion(self.model.output_prob[0][0].view(1,320,320), Variable(torch.from_numpy(label).float().cuda())) * Variable(torch.from_numpy(label_weights).float().cuda(),requires_grad=False)
                else:
                    loss = self.criterion(self.model.output_prob[0][0].view(1,320,320), Variable(torch.from_numpy(label).float())) * Variable(torch.from_numpy(label_weights).float(),requires_grad=False)
                loss = loss.sum()
                loss.backward()
                loss_value = loss.cpu().data.numpy()

            elif primitive_action == 'grasp':

                # Do forward pass with specified rotation (to save gradients)
                push_predictions, grasp_predictions, state_feat = self.forward(color_heightmap, depth_heightmap, is_volatile=False, specific_rotation=best_pix_ind[0])

                if self.use_cuda:
                    loss = self.criterion(self.model.output_prob[0][1].view(1,320,320), Variable(torch.from_numpy(label).float().cuda())) * Variable(torch.from_numpy(label_weights).float().cuda(),requires_grad=False)
                else:
                    loss = self.criterion(self.model.output_prob[0][1].view(1,320,320), Variable(torch.from_numpy(label).float())) * Variable(torch.from_numpy(label_weights).float(),requires_grad=False)
                loss = loss.sum()
                loss.backward()
                loss_value = loss.cpu().data.numpy()

                opposite_rotate_idx = (best_pix_ind[0] + self.model.num_rotations/2) % self.model.num_rotations

                push_predictions, grasp_predictions, state_feat = self.forward(color_heightmap, depth_heightmap, is_volatile=False, specific_rotation=opposite_rotate_idx)

                if self.use_cuda:
                    loss = self.criterion(self.model.output_prob[0][1].view(1,320,320), Variable(torch.from_numpy(label).float().cuda())) * Variable(torch.from_numpy(label_weights).float().cuda(),requires_grad=False)
                else:
                    loss = self.criterion(self.model.output_prob[0][1].view(1,320,320), Variable(torch.from_numpy(label).float())) * Variable(torch.from_numpy(label_weights).float(),requires_grad=False)

                loss = loss.sum()
                loss.backward()
                loss_value = loss.cpu().data.numpy()

                loss_value = loss_value/2

            print('Training loss: %f' % (loss_value))
            self.optimizer.step()


    def get_prediction_vis(self, predictions, color_heightmap, best_pix_ind):

        canvas = None
        num_rotations = predictions.shape[0]
        for canvas_row in range(int(num_rotations/4)):
            tmp_row_canvas = None
            for canvas_col in range(4):
                rotate_idx = canvas_row*4+canvas_col
                prediction_vis = predictions[rotate_idx,:,:].copy()
                # prediction_vis[prediction_vis < 0] = 0 # assume probability
                # prediction_vis[prediction_vis > 1] = 1 # assume probability
                prediction_vis = np.clip(prediction_vis, 0, 1)
                prediction_vis.shape = (predictions.shape[1], predictions.shape[2])
                prediction_vis = cv2.applyColorMap((prediction_vis*255).astype(np.uint8), cv2.COLORMAP_JET)
                if rotate_idx == best_pix_ind[0]:
                    prediction_vis = cv2.circle(prediction_vis, (int(best_pix_ind[2]), int(best_pix_ind[1])), 7, (0,0,255), 2)
                prediction_vis = ndimage.rotate(prediction_vis, rotate_idx*(360.0/num_rotations), reshape=False, order=0)
                background_image = ndimage.rotate(color_heightmap, rotate_idx*(360.0/num_rotations), reshape=False, order=0)
                prediction_vis = (0.5*cv2.cvtColor(background_image, cv2.COLOR_RGB2BGR) + 0.5*prediction_vis).astype(np.uint8)
                if tmp_row_canvas is None:
                    tmp_row_canvas = prediction_vis
                else:
                    tmp_row_canvas = np.concatenate((tmp_row_canvas,prediction_vis), axis=1)
            if canvas is None:
                canvas = tmp_row_canvas
            else:
                canvas = np.concatenate((canvas,tmp_row_canvas), axis=0)

        return canvas


    
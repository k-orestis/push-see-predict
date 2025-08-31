import numpy as np
from torch import nn
import torch
import torch.nn.functional as F
from transformers import ViTModel
from resnet import *
import utils
import merger
from typing import Optional, Tuple

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class SlotAttentionGit(nn.Module):
    def __init__(self, num_slots, dim, iters = 3, eps = 1e-8, hidden_dim = 128):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.iters = iters
        self.eps = eps
        self.scale = dim ** -0.5
        self.slots_mu = nn.Parameter(torch.randn(1, 1, dim))

        self.slots_logsigma = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.xavier_uniform_(self.slots_logsigma)

        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)

        self.gru = nn.GRUCell(dim, dim)

        hidden_dim = max(dim, hidden_dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(inplace = True),
            nn.Linear(hidden_dim, dim)
        )

        self.norm_input  = nn.LayerNorm(dim)
        self.norm_slots  = nn.LayerNorm(dim)
        self.norm_pre_ff = nn.LayerNorm(dim)

    def forward(self, inputs, slots = None, num_slots = None):
        b, n, d, device, dtype = *inputs.shape, inputs.device, inputs.dtype
        n_s = num_slots if num_slots is not None else self.num_slots
        
        mu = self.slots_mu.expand(b, n_s, -1)
        sigma = self.slots_logsigma.exp().expand(b, n_s, -1)
        if slots is None:
            slots = mu + sigma * torch.randn(mu.shape, device = device, dtype = dtype)
        else:
            #slots = mu + sigma * ((slots - slots.mean(dim=2, keepdim=True)) / slots.std(dim=2, keepdim=True))
            slots = slots

        inputs = self.norm_input(inputs)        
        k, v = self.to_k(inputs), self.to_v(inputs)

        for _ in range(self.iters):
            slots_prev = slots

            slots = self.norm_slots(slots)
            q = self.to_q(slots)

            dots = torch.einsum('bid,bjd->bij', q, k) * self.scale
            attn = dots.softmax(dim=1) + self.eps

            attn = attn / attn.sum(dim=-1, keepdim=True)

            updates = torch.einsum('bjd,bij->bid', v, attn)

            slots = self.gru(
                updates.reshape(-1, d),
                slots_prev.reshape(-1, d)
            )

            slots = slots.reshape(b, -1, d)
            slots = slots + self.mlp(self.norm_pre_ff(slots))

        return slots
    



class Encoder(nn.Module):
    def __init__(self, resolution, hid_dim, pos = True):
        super().__init__() #ola hid_dim xwris conv4
        self.conv1 = nn.Conv2d(3, 16, 5, padding = 2)
        self.conv2 = nn.Conv2d(16, 32, 5, padding = 2)
        self.conv3 = nn.Conv2d(32, 64, 5, padding = 2)
        self.conv4 = nn.Conv2d(64, hid_dim, 5, padding = 2)
        self.encoder_pos = utils.SoftPositionEmbed(hid_dim, resolution)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.conv3(x)
        x = F.relu(x)
        x = self.conv4(x)
        x = F.relu(x)
        x = x.permute(0,2,3,1)
        x = self.encoder_pos(x)
        x = torch.flatten(x, 1, 2)
        return x

class Decoder(nn.Module):
    def __init__(self, hid_dim, resolution, out_dim = 4, init_res = 8):
        super().__init__()
        self.conv1 = nn.ConvTranspose2d(hid_dim, hid_dim, 5, stride=(2, 2), padding=2, output_padding=1).to(device)
        self.conv2 = nn.ConvTranspose2d(hid_dim, hid_dim, 5, stride=(2, 2), padding=2, output_padding=1).to(device)
        self.conv3 = nn.ConvTranspose2d(hid_dim, hid_dim, 5, stride=(2, 2), padding=2, output_padding=1).to(device)
        self.conv4 = nn.ConvTranspose2d(hid_dim, hid_dim, 5, stride=(2, 2), padding=2, output_padding=1).to(device)
        #self.conv5 = nn.ConvTranspose2d(hid_dim, hid_dim, 5, stride=(1, 1), padding=2).to(device)
        self.conv6 = nn.ConvTranspose2d(hid_dim, out_dim, 3, stride=(1, 1), padding=1)
        self.decoder_initial_size = (init_res, init_res)
        self.decoder_pos = utils.SoftPositionEmbed(hid_dim, self.decoder_initial_size)
        self.resolution = resolution

    def forward(self, x):
        x = self.decoder_pos(x)
        x = x.permute(0,3,1,2)
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
#         x = F.pad(x, (4,4,4,4)) # no longer needed
        x = self.conv3(x)
        x = F.relu(x)
        x = self.conv4(x)
        #x = F.relu(x)
        #x = self.conv5(x)
        x = F.relu(x)
        x = self.conv6(x)
        x = x.permute(0,2,3,1)
        return x


"""Slot Attention-based auto-encoder for object discovery."""
class SlotAttentionAutoEncoder(nn.Module):
    def __init__(self, resolution, encoder_dino, num_slots, num_iterations, hid_dim = 64, init_res = 8, freeze_enc = False):
        """Builds the Slot Attention-based auto-encoder.
        Args:
        resolution: Tuple of integers specifying width and height of input image.
        num_slots: Number of slots in Slot Attention.
        num_iterations: Number of iterations in Slot Attention.
        """
        super().__init__()
        self.hid_dim = hid_dim
        self.resolution = resolution
        self.num_slots = num_slots
        self.num_iterations = num_iterations
        self.encoder_dino = encoder_dino
        self.init_res = init_res
        
        if encoder_dino:
            self.encoder_cnn = ViTModel.from_pretrained('facebook/dino-vits16').to(device)
            self.fc1 = nn.Linear(384, hid_dim) 
            self.fc2 = nn.Linear(hid_dim, hid_dim)
            self.first_norm = nn.LayerNorm((196,384)).to(device)
            if freeze_enc:
                for name, param in self.encoder_cnn.named_parameters():
                    if name == 'pooler.dense.weight' or name == 'pooler.dense.bias':
                        continue
                    param.requires_grad = False
        else:
            self.encoder_cnn = ResNet(block = BasicBlock,layers = [2,2,2,2]) #Encoder(self.resolution, self.hid_dim)
            #self.first_norm = nn.LayerNorm((128*128,) +(hid_dim,)).to(device)
            self.first_norm = nn.LayerNorm((14*14,) +(2*hid_dim,)).to(device)
            #self.fc1 = nn.Linear(hid_dim, hid_dim) 
            self.fc1 = nn.Linear(2*hid_dim, hid_dim) 
            self.fc2 = nn.Linear(hid_dim, hid_dim)
            
        self.decoder_cnn = Decoder(self.hid_dim, self.resolution, init_res=self.init_res)
        
        self.slot_attention = SlotAttentionGit(
            num_slots=self.num_slots,
            dim=hid_dim,
            iters = self.num_iterations,
            eps = 1e-8, 
            hidden_dim = hid_dim)

    def forward(self, image):
        # `image` has shape: [batch_size, num_channels, width, height].

        # Convolutional encoder with position embedding.
        #with torch.no_grad():
        x = self.encoder_cnn(image)  # CNN Backbone.
        if self.encoder_dino:
            x = x.last_hidden_state[:,1:]
        x = self.first_norm(x)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)  # Feedforward network on set.
        # `x` has shape: [batch_size, width*height, input_size].

        # Slot Attention module.
        slots = self.slot_attention(x)
        slots_init = slots
        # `slots` has shape: [batch_size, num_slots, slot_size].

        # """Broadcast slot features to a 2D grid and collapse slot dimension.""".
        slots = slots.reshape((-1, slots.shape[-1])).unsqueeze(1).unsqueeze(2)
        slots = slots.repeat((1, self.init_res, self.init_res, 1))
        
        # `slots` has shape: [batch_size*num_slots, width_init, height_init, slot_size].
        x = self.decoder_cnn(slots)
        # `x` has shape: [batch_size*num_slots, width, height, num_channels+1].

        # Undo combination of slot and batch dimension; split alpha masks.
        recons, masks = x.reshape(image.shape[0], -1, x.shape[1], x.shape[2], x.shape[3]).split([3,1], dim=-1)
        # `recons` has shape: [batch_size, num_slots, width, height, num_channels].
        # `masks` has shape: [batch_size, num_slots, width, height, 1].

        # Normalize alpha masks over slots.
        temp = 1
        masks = nn.Softmax(dim=1)(masks/temp)
        recon_combined = torch.sum(recons * masks, dim=1)  # Recombine image.
        recon_combined = recon_combined.permute(0,3,1,2)
        # `recon_combined` has shape: [batch_size, width, height, num_channels].


        return recon_combined, recons, masks, slots_init
    
    def load_my_state_dict(self, state_dict):
 
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name not in own_state:
                 continue
            if isinstance(param, nn.Parameter):
                # backwards compatibility for serialized parameters
                param = param.data
            own_state[name].copy_(param)
    
    def load_encoder(self, state_dict):
 
        own_state = self.encoder_cnn.state_dict()
        for name, param in state_dict.items():
            if 'encoder_cnn' in name:
                n = '.'.join(name.split('.')[1:])
                print(n, name)
                param = param.data
                own_state[n].copy_(param)


class ContSlotAttentionAutoEncoder(nn.Module):
    def __init__(self, resolution, encoder_dino, num_slots, num_iterations = 5, hid_dim = 128, 
                 wm=False, clust = False):
        """Builds the Slot Attention-based auto-encoder.
        Args:
        resolution: Tuple of integers specifying width and height of input image.
        num_slots: Number of slots in Slot Attention.
        num_iterations: Number of iterations in Slot Attention.
        wm: whether it used for world model training (transition model)
        clust: whether to use slot merging (clustering)
        """
        super().__init__()
        self.hid_dim = hid_dim
        self.resolution = resolution
        self.num_slots = num_slots
        self.num_iterations = num_iterations
        self.encoder_dino = encoder_dino
        self.wm = wm
        self.clust = clust 
        self.decoder_init_hw = (8, 8)
        if self.clust:
            self.merger = merger.Slot_Merger()
        if encoder_dino:
            self.encoder_cnn = ViTModel.from_pretrained('facebook/dino-vits16').to(device)
            self.fc1 = nn.Linear(384, hid_dim) 
            self.fc2 = nn.Linear(hid_dim, hid_dim)
            self.first_norm = nn.LayerNorm((196,384)).to(device)
            for name, param in self.encoder_cnn.named_parameters():
                if name == 'pooler.dense.weight' or name == 'pooler.dense.bias':
                    continue
                param.requires_grad = False
        else:
            self.encoder_cnn = ResNet(block = BasicBlock,layers = [2,2,2,2]) #Encoder(self.resolution, self.hid_dim)
            #self.first_norm = nn.LayerNorm((128*128,) +(hid_dim,)).to(device)
            self.first_norm = nn.LayerNorm((14*14,) +(2*hid_dim,)).to(device)
            self.fc1 = nn.Linear(2*hid_dim, hid_dim) 
            self.fc2 = nn.Linear(hid_dim, hid_dim)

        self.decoder_cnn = Decoder(self.hid_dim, self.resolution)


        self.slot_attention = SlotAttentionGit(
            num_slots=self.num_slots,
            dim=hid_dim,
            iters = self.num_iterations,
            eps = 1e-8, 
            hidden_dim = hid_dim)

        self.transition = nn.TransformerEncoderLayer(hid_dim, 4, 2*hid_dim, batch_first=True)

    def _encode_frames(self, image: torch.Tensor) -> torch.Tensor:
        """
        image: [B, T, 3, H, W] -> tokens: [B, T, N, D_enc] then projected to [B, T, N, hid_dim]
        """
        B, T, C, H, W = image.shape
        self.batch_size = B
        self.T = T
        x = image.view(B * T, C, H, W)

        x = self.encoder_cnn(image)  # CNN Backbone.
        if self.encoder_dino:
            x = x.last_hidden_state[:,1:]           
        x = self.first_norm(x)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)  # Feedforward network on set.
        return x.view(B, T, -1, self.hid_dim)           # [B, T, N, hid_dim]

    def _broadcast_slots(self, slots: torch.Tensor) -> torch.Tensor:
        """
        slots: [B, S, D] -> [B*S, H0, W0, D] for decoding
        """
        B, S, D = slots.shape
        H0, W0 = self.decoder_init_hw
        x = slots.reshape(B * S, 1, 1, D).expand(B * S, H0, W0, D)
        return x

    def _decode_slots(self, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        slots: [B, S, D]
        returns:
            recons [B, S, 3, H, W], masks [B, S, 1, H, W]
        """
        B, S, D = slots.shape
        x = self._broadcast_slots(slots)                  # [B*S, H0, W0, D]
        dec = self.decoder_cnn(x)                             # [B*S, H, W, 4]
        rgb, alpha = dec.split([3, 1], dim=-1)            # channels-last
        H, W = rgb.shape[1], rgb.shape[2]
        rgb   = rgb.view(B, S, H, W, 3).permute(0, 1, 4, 2, 3)   # [B, S, 3, H, W]
        alpha = alpha.view(B, S, H, W, 1).permute(0, 1, 4, 2, 3) # [B, S, 1, H, W]
        masks = F.softmax(alpha, dim=1)                   # normalize over slot dim
        return rgb, masks

    def forward(self, image):
        # `image` has shape: [batch_size, frames, num_channels, width, height].
        filters = []
        slots_used = 0

        x = self._encode_frames(image)

        slots = self.slot_attention(x[:,0]) # B, S, D

        if self.clust:
            slots, ns = self.merger(slots)
            slots_used+=ns.float().mean()
            #print('after merging', ns, slots.shape)
        
       # time sequence collector
        slots_seq = [slots]

        # decode optionally (skip if wm)
        if not self.wm:
            recons_t, masks_t = self._decode_slots(slots)                     # [B,S,3,Hd,Wd], [B,S,1,Hd,Wd]
            recons_list = [recons_t]
            masks_list  = [masks_t]
        
        for t in range(1, self.T):
            # `slots` has shape: [B, S, D]. temporal transition
            slots = self.transition(slots)

            # slot attention refinement with current tokens
            slots = self.slot_attention(x[:, t], slots=slots) 
            
            # optional clustering
            if self.clust:
                slots, ns = self.merger(slots)
                slots_used+=ns.float().mean()

            slots_seq.append(slots)

            if not self.wm:
                rt, mt = self._decode_slots(slots)
                recons_list.append(rt)
                masks_list.append(mt)

        # concat time
        slots_seq = torch.stack(slots_seq, dim=1)                              # [B, T, S, D]

        # outputs (recons/masks) or None if wm
        if not self.wm:
            recons = torch.stack(recons_list, dim=1)                           # [B, T, S, 3, H, W]
            masks  = torch.stack(masks_list,  dim=1)                           # [B, T, S, 1, H, W]

            # composite
            recon_combined = (recons * masks).sum(dim=2)                       # [B, T, 3, H, W]
        else:
            recon_combined, recons, masks = None, None, None
        return recon_combined, recons, masks, slots_seq, filters, slots_used
           
    
    
        # ----------------------------- utilities -----------------------------

    @torch.no_grad()
    def from_slots(self, slots: torch.Tensor, batch_size: Optional[int] = None):
        """
        Decode a single set of slots.
        slots: [B, S, D]  or [S, D] (in which case batch_size must be provided)
        Returns:
            recon_combined: [B, 3, H, W]
            recons        : [B, S, 3, H, W]
            masks         : [B, S, 1, H, W]
        """
        if slots.dim() == 2:
            if batch_size is None:
                raise ValueError("batch_size required when decoding slots of shape [S, D].")
            slots = slots.unsqueeze(0).expand(batch_size, -1, -1)  # [B,S,D]

        recons, masks = self._decode_slots(slots)                  # [B,S,3,H,W], [B,S,1,H,W]
        recon_combined = (recons * masks).sum(dim=1)               # [B,3,H,W]
        return recon_combined, recons, masks

    @torch.no_grad()
    def extract_slots(self, image: torch.Tensor, apply_clustering: bool = False) -> torch.Tensor:
        """
        image: [B, 3, H, W] (single frame) or [B, T, 3, H, W] (if T provided uses first frame)
        returns slots: [B, S, D]
        """
        if image.dim() == 5:
            image = image[:, 0]                                    # use first frame
        # encode one frame as [B, N, D]
        B, C, H, W = image.shape
        tokens = self._encode_frames(image.unsqueeze(1))[:, 0]     # [B,N,D]
        slots = self.slot_attention(tokens)                        # [B,S,D]
        if apply_clustering and self.clust:
            slots, _ = self.merger(slots)
        return slots

    @torch.no_grad()
    def extract_masks(self, image: torch.Tensor) -> torch.Tensor:
        """
        image: [B, 3, H, W] or [B, T, 3, H, W] (uses first frame)
        returns masks: [B, S, H_dec, W_dec]
        """
        slots = self.extract_slots(image, apply_clustering=self.clust)          # [B,S,D]
        recons, masks = self._decode_slots(slots)                               # [B,S,3,H,W], [B,S,1,H,W]
        return masks.squeeze(2)                                                 # [B,S,H,W]
    

    def load_my_state_dict(self, state_dict):
 
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name not in own_state:
                 continue
            if isinstance(param, nn.Parameter):
                # backwards compatibility for serialized parameters
                param = param.data
            own_state[name].copy_(param)




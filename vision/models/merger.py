import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from torch_geometric.nn import GCNConv

class GNNMerger(torch.nn.Module):
    def __init__(self, in_channels= 128, hidden_channels = 32, out_channels = 2, batch_size = 8, num_slots = 10):
        super(GNNMerger, self).__init__()
        
        # Define the GNN layers
        self.conv1 = GCNConv(in_channels, hidden_channels, normalize=False)
        self.conv2 = GCNConv(hidden_channels, out_channels, normalize=False)
        self.edge_list = self._get_edge_list_fully_connected(batch_size, num_slots)
    
    def _get_edge_list_fully_connected(self, batch_size, num_objects):
        # Only re-evaluate if necessary (e.g. if batch size changed).
        # Create fully-connected adjacency matrix for single sample.
        adj_full = torch.ones(num_objects, num_objects)

        # Remove diagonal.
        adj_full -= torch.eye(num_objects)
        self.edge_list = adj_full.nonzero()

        # Copy `batch_size` times and add offset.
        self.edge_list = self.edge_list.repeat(batch_size, 1)
        offset = torch.arange(
            0, batch_size * num_objects, num_objects).unsqueeze(-1)
        offset = offset.expand(batch_size, num_objects * (num_objects - 1))
        offset = offset.contiguous().view(-1)
        self.edge_list += offset.unsqueeze(-1)

        # Transpose to COO format -> Shape: [2, num_edges].
        self.edge_list = self.edge_list.transpose(0, 1).to(device)

        return self.edge_list

    def forward(self, x):
        # First message-passing layer with ReLU activation
        x = self.conv1(x, self.edge_list)
        x = F.relu(x)
        
        # Second message-passing layer (outputs directly to out_channels)
        x = self.conv2(x, self.edge_list)
        
        return x

class Slot_Merger(nn.Module):
    def __init__(self, num_slots = 10, slot_dim = 128, slot_merge_coeff = 0.12):
        super().__init__()
        
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.cluster_drop_p = 0.1
        self.slot_merge_coeff = slot_merge_coeff
        self.epsilon = 1e-4

    def forward(self, slots):
        # :arg slots: (B, S, D_slot)
        # :arg patch_attn: (B, S, N')
        #
        # :return new_slots: (B, S, D_slot)
        # :return new_patch_attn: (B, S, N')
        # :return slot_nums: (B)

        assert torch.sum(torch.isnan(slots)) == 0

        B, S = slots.shape[:2]
        slots_np = slots.detach().cpu().numpy()     # (B, S, D_slot)

        clusters = np.zeros((B, S))
        
        for i in range(B):
            # do not cluster
            if random.random() < self.cluster_drop_p:
                clusters[i] = np.arange(self.num_slots)
            else:
                AC = AgglomerativeClustering(n_clusters=None, metric="cosine", compute_full_tree=True, distance_threshold=self.slot_merge_coeff, linkage="complete")
                AC.fit(slots_np[i])
                old_labs = AC.labels_
                ordered_lab = {old_label.item(): new_label for new_label, old_label in reversed(list(enumerate(old_labs)))}
                clusters[i] = np.array([ordered_lab[label.item()] for label in old_labs])
                if clusters[i].max() <= 1:
                    clusters[i] = np.arange(self.num_slots)

        clusters = torch.from_numpy(clusters).long().to(slots.device)               # (B, S)

        I = torch.eye(self.num_slots).to(slots.device)                                               # (S, S)
        clusters = I[clusters].transpose(1, 2).to(slots.device).float()             # (B, S, S); such as [[0, 1, 0, 1], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
        slot_assignment_nums = torch.sum(clusters, dim=-1, keepdim=True)            # (B, S, 1); how many slot assigned to each, such as [[2], [1], [1], [0]]
        slot_nums = (slot_assignment_nums[:, :, 0] > 0).sum(dim=-1)                 # (B); number of reduced slots for each item, such as [2, 3, 1, 2]

        new_slots = torch.einsum('bij,bjd->bid', clusters, slots)                   # (B, S, D)
        new_slots = new_slots / (slot_assignment_nums + 1e-8)                       # (B, S, D)


        return new_slots, slot_nums

import torch
import torch.nn as nn
import numpy as np


class TransitionGNN(torch.nn.Module):
    """GNN-based transition function."""
    def __init__(self, input_dim = 128, hidden_dim = 128, action_dim = 3, num_objects = 10,
                 ignore_action=False, copy_action=False, act_fn='relu', act_hid_dim = 16, batch_size = 8):
        super(TransitionGNN, self).__init__()
        self.action_mlp = nn.Sequential(
                nn.Linear(action_dim, 64),
                nn.ReLU(),
                nn.Linear(64, act_hid_dim),
            )

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_objects = num_objects
        self.ignore_action = ignore_action
        self.copy_action = copy_action
        self.batch_size = batch_size

        if self.ignore_action:
            self.action_dim = 0
        else:
            self.action_dim = act_hid_dim

        self.edge_mlp = nn.Sequential(
            nn.Linear(input_dim*2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim))

        node_input_dim = hidden_dim + input_dim + self.action_dim

        self.node_mlp = nn.Sequential(
            nn.Linear(node_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim))

        self.edge_list = None
        self.batch_size = 0

    def unsorted_segment_sum(self, tensor, segment_ids, num_segments):
        """Custom PyTorch op to replicate TensorFlow's `unsorted_segment_sum`."""
        result_shape = (num_segments, tensor.size(1))
        result = tensor.new_full(result_shape, 0)  # Init empty result tensor.
        segment_ids = segment_ids.unsqueeze(-1).expand(-1, tensor.size(1))
        result.scatter_add_(0, segment_ids, tensor)
        return result
    def _edge_model(self, source, target, edge_attr):
        del edge_attr  # Unused.
        out = torch.cat([source, target], dim=1)
        return self.edge_mlp(out)

    def _node_model(self, node_attr, edge_index, edge_attr):
        if edge_attr is not None:
            row, col = edge_index
            agg = self.unsorted_segment_sum(
                edge_attr, row, num_segments=node_attr.size(0))
            out = torch.cat([node_attr, agg], dim=1)
        else:
            out = node_attr
        return self.node_mlp(out)

    def _get_edge_list_fully_connected(self, batch_size, num_objects, cuda):
        # Only re-evaluate if necessary (e.g. if batch size changed).
        if self.edge_list is None or self.batch_size != batch_size:
            self.batch_size = batch_size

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
            self.edge_list = self.edge_list.transpose(0, 1)

            if cuda:
                self.edge_list = self.edge_list.cuda()

        return self.edge_list
    
    def energy(self, state,next_state, sigma=0.5):
        """Energy function based on normalized squared L2 norm."""
        norm = 0.5 / (sigma**2)
        diff = state - next_state

        return norm * diff.pow(2).sum(2).mean(1)

    def contrastive_loss(self, slots, pred_slots, hinge = 1.0):

        # Sample negative state across episodes at random
        #perm = np.random.permutation(self.batch_size)
        #neg_slots = slots[-self.batch_size:][perm]
        perm = np.random.permutation(slots.size(0))
        neg_slots = slots[perm]

        #self.pos_loss = self.energy(slots[-self.batch_size:], pred_slots)
        self.pos_loss = self.energy(slots, pred_slots)
        zeros = torch.zeros_like(self.pos_loss)
        
        self.pos_loss = self.pos_loss.mean()
        self.neg_loss = torch.max(
            zeros, hinge - self.energy(
               pred_slots, neg_slots)).mean()
        #print('p, n:', self.pos_loss, self.neg_loss)

        loss = self.pos_loss + self.neg_loss

        return loss

    def forward(self, states, action):
        #print('bika', states.shape, action.shape)

        cuda = states.is_cuda
        batch_size = states.size(0)
        num_nodes = states.size(1)

        # states: [batch_size (B), num_objects, embedding_dim]
        # node_attr: Flatten states tensor to [B * num_objects, embedding_dim]
        node_attr = states.view(-1, self.input_dim)

        edge_attr = None
        edge_index = None

        if num_nodes > 1:
            # edge_index: [B * (num_objects*[num_objects-1]), 2] edge list
            edge_index = self._get_edge_list_fully_connected(
                batch_size, num_nodes, cuda)

            row, col = edge_index
            edge_attr = self._edge_model(
                node_attr[row], node_attr[col], edge_attr)

        if not self.ignore_action:
            act = self.action_mlp(action)
            #print('mlp', act.shape)
            action_vec = act.repeat(1, self.num_objects)
            action_vec = action_vec.view(-1, self.action_dim)

            # Attach action to each state
            node_attr = torch.cat([node_attr, action_vec], dim=-1)

        node_attr = self._node_model(
            node_attr, edge_index, edge_attr)

        # [batch_size, num_nodes, hidden_dim]
        return node_attr.view(batch_size, num_nodes, -1)
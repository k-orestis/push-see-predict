#!/usr/bin/env python3
import argparse, os, numpy as np, torch
from logger import Logger
from trainer import Trainer
from agents.dqn import DQNAgent
from runner.episode import run_episodes
import utils

def cli():
    p = argparse.ArgumentParser('Train Q-network while acting.')
    p.add_argument('--num_obj', dest='num_obj', type=int, default=-1,
                        help='Number of objects to add to simulation '
                        '(use -1 for random in [2, max_num_obj]).')
    p.add_argument('--max_num_obj', dest='max_num_obj', type=int, default=5,
                        help='Maximum number of objects to add to simulation when --num_obj == -1.')
    p.add_argument('--orientations', dest='orientations', type=int, default=1,
                        help='orientations to consider (default 1).')
    p.add_argument('--num_ep', type=int, default=100)
    p.add_argument('--max_iter', type=int, default=10)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--logging_directory', default='logs')
    p.add_argument('--snapshot', default='', help='optional path to model weights')
    return p.parse_args()

if __name__ == '__main__':
    args = cli()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    logger = Logger(False, os.path.abspath(args.logging_directory))
    workspace_limits = np.asarray([[-0.724,-0.276],[-0.224,0.224],[-0.0001,0.4]])
    trainer = Trainer(orientations=args.orientations, l_r=args.lr)  # adapt to your API

    # If loading snapshot:
    if args.snapshot:
        sd = torch.load(args.snapshot, map_location=device)
        trainer.model.load_state_dict(sd)


    agent = DQNAgent(trainer=trainer, device=device)
    run_episodes(
        num_ep=args.num_ep, max_iter=args.max_iter, is_sim=True,
        obj_mesh_dir=os.path.abspath('objects/blocks'), num_obj=args.num_obj,
        max_num_obj=args.max_num_obj,
        workspace_limits=workspace_limits, heightmap_resolution=0.002,
        logger=logger, trainer=trainer, agent=agent
    )

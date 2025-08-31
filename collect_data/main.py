#!/usr/bin/env python3
import argparse, os, numpy as np
from logger import Logger
from trainer import Trainer
from agents.collector import CollectorAgent
from runner.episode import run_episodes

def cli():
    p = argparse.ArgumentParser('Collect trajectories for pushing.')
    p.add_argument('--rand', action='store_true', default=False)
    p.add_argument('--num_obj', dest='num_obj', type=int, default=-1,
                        help='Number of objects to add to simulation '
                        '(use -1 for random in [2, max_num_obj]).')
    p.add_argument('--max_num_obj', dest='max_num_obj', type=int, default=5,
                        help='Maximum number of objects to add to simulation when --num_obj == -1.')
    p.add_argument('--num_ep', type=int, default=40)
    p.add_argument('--max_iter', type=int, default=10)
    p.add_argument('--logging_directory', default='logs')
    return p.parse_args()

# script entry point to collect data randomly or with heuristic
# call it as `python collect_data/main_v2.py --rand True --max_num_obj 5 --num_ep 40` 
# to use random actions

if __name__ == '__main__':
    args = cli()
    logger = Logger(False, os.path.abspath(args.logging_directory)) 
    workspace_limits = np.asarray([[-0.724,-0.276],[-0.224,0.224],[-0.0001,0.4]])
    agent = CollectorAgent(use_random=args.rand, )
    run_episodes(
        num_ep=args.num_ep, max_iter=args.max_iter, is_sim=True,
        obj_mesh_dir=os.path.abspath('objects/blocks'), num_obj=args.num_obj,
        max_num_obj=args.max_num_obj,
        workspace_limits=workspace_limits, heightmap_resolution=0.002,
        logger=logger, trainer=None, agent=agent
    )

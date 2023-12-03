from __future__ import print_function
from __future__ import division
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torchvision
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
import time
import os
import copy
import pandas as pd
from torchvision.io import read_image

from torch_geometric.utils import degree

from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import torch

from torch_geometric.nn.models.node2vec import Node2Vec
from torch_geometric.datasets import Planetoid, Amazon, Reddit, Flickr, GitHub, Twitch, Actor

from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from torch_geometric.utils import to_networkx, from_networkx
from torch_geometric.data import Data

import sys
import argparse
import optparse

import random

import warnings

# import splitfolders


warnings.filterwarnings("ignore")

def main():
    parser = optparse.OptionParser()
    parser.add_option('-p', '--path', type=str,
                      action="store", dest="path",
                      help="path for outputs of finetuner.py", default='/home/anonymous/Paper2/idea5/ablation_node_classification/')
    parser.add_option('-i', '--image_path', type=str,
                      action="store", dest="image_path",
                      help="path to actual nx_images", default='')
    parser.add_option('-d', '--dataset', type=str,
                      action="store", dest="dataset",
                      help="which dataset to use", default='Cora')

    options, args = parser.parse_args()

    folders = os.listdir(options.path)
    folders.sort()
    initial_train_nodes = torch.load(options.path + '$/train_nodes')
    total_test_nodes = torch.load(options.path + '$/test_nodes')

    base_path = '/home/anonymous/Paper2/idea5/generated_data/data/'
    dataset_g = Planetoid(root=base_path + 'Planetoid', name=options.dataset, transform=NormalizeFeatures())
    data = dataset_g[0]
    g = to_networkx(data)

    print("Initial Train nodes are {} and Total test nodes are {}".format(len(initial_train_nodes), len(total_test_nodes)))
    all_train_images = os.listdir(options.image_path)

    for item in folders:
        #print(item)
        if item == '$':
            step = -1
        else:
            step = int(item)
        if step == (len(folders) - 2):
            break

        train_nodes = torch.load(options.path + item + '/' + 'train_nodes')
        test_nodes = torch.load(options.path + str(step+1) + '/' + 'new_train_nodes')
        print("item: {} Length of train nodes {} and test nodes {} ".format(item, len(train_nodes), len(test_nodes)))

        combined_nodes = torch.cat((torch.Tensor(train_nodes), torch.Tensor(test_nodes))).to(int)
        combined_nodes = combined_nodes.tolist()

        g_sub = g.subgraph(combined_nodes)
        mapper = {i:j for i, j in zip(combined_nodes, torch.arange(len(combined_nodes)).tolist())}
        rev_mapper = {j:i for i, j in zip(combined_nodes, torch.arange(len(combined_nodes)).tolist())}

        g_sub = nx.relabel_nodes(g_sub, mapper)

        train_mask = [False if rev_mapper[i] in test_nodes else True for i in range(len(combined_nodes))]
        test_mask = [True if rev_mapper[i] in test_nodes else False for i in range(len(combined_nodes))]

        d = Data(x = torch.index_select(data.x, 0, torch.Tensor(combined_nodes).to(int)), y = torch.index_select(data.y, 0, torch.Tensor(combined_nodes).to(int)), edge_index=from_networkx(g_sub).edge_index, train_mask = train_mask, test_mask = test_mask)
        train_image_names = [i for i in all_train_images if int(i.split('.')[0].split('_')[0]) in train_nodes]
        test_image_names = [i for i in all_train_images if int(i.split('.')[0].split('_')[0]) in test_nodes]

        torch.save(d, options.path + '/' + item + '/data')
        torch.save(train_image_names, options.path + '/' + item + '/train_image_names')
        torch.save(test_image_names, options.path + '/' + item + '/test_image_names')
        torch.save(mapper, options.path + '/' + item + '/mapper')
    
if __name__ == '__main__':
    main()

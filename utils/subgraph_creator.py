import sys
import os

import networkx as nx

import numpy as np

from torch_geometric.nn.models.node2vec import Node2Vec
from torch_geometric.datasets import Planetoid, Amazon, Reddit, Flickr, Actor, GitHub, Twitch, PolBlogs
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import to_networkx, from_networkx

import torch

def main():
    '''

    This python file creates n random walks for every node of a graph and saves the nodes in each
    walk as a subgraph. The title of each subgraph is of the format <node_number>_<subgraph_number>

    The code saves the graphs in a folder with title <random_walk_length>

    Requirements:
    # Requires the main graph in a .gexf format
    :return:
    '''
    path = sys.argv[1]
    dimension = int(sys.argv[2])
    save_path = sys.argv[3] # Must be of the form /.../
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    #graphs_per_node = int(sys.argv[3])

    # Default values of the other arguments unless specified otherwise
    walk_length = dimension
    context_size = dimension
    walks_per_node = dimension
    p = 0.8
    q = 1.0 - p
    num_negative_samples = 1

    if len(sys.argv) > 4:
        walk_length = int(sys.argv[4])
    if len(sys.argv) > 5:
        context_size = int(sys.argv[5])
    if len(sys.argv) > 6:
        walks_per_node = int(sys.argv[6])
    if len(sys.argv) > 7:
        p = float(sys.argv[7])
        q = 1.0 - p
    if len(sys.argv) > 8:
        q = float(sys.argv[8])
        if not (p+q == 1):
            print("p and q should sum to 1")
            return
    if len(sys.argv) > 9:
        num_negative_samples = int(sys.argv[9])

    g = nx.Graph()
    # Load the location of the graph in the .gexf format or pytorch data format
    edge_index = torch.Tensor()
    if len(sys.argv) > 10:
        dataset = sys.argv[10]
        if (dataset == 'Cora' or dataset == 'CiteSeer' or dataset == 'PubMed'):
            dataset_g = Planetoid(root='/home/anonymous/Paper2/data/Planetoid', name=dataset, transform=NormalizeFeatures())
            data = dataset_g[0]
            edge_index = data.edge_index
            g = to_networkx(data)
        elif (dataset == 'Computers' or dataset == 'Photo'):
            dataset_g = Amazon(root='/home/anonymous/Paper2/data/Amazon', name=dataset, transform=NormalizeFeatures())
            data = dataset_g[0]
            edge_index = data.edge_index
            g = to_networkx(data)
        elif (dataset == 'Reddit'):
            dataset_g = Reddit(root='/home/anonymous/Paper2/data/Reddit', transform=NormalizeFeatures())
            data = dataset_g[0]
            edge_index = data.edge_index
            g = to_networkx(data) # Takes long time and memory for big graphs like Reddit
        elif (dataset == 'Flickr'):
            dataset_g = Flickr(root='/home/anonymous/Paper2/data/Flickr', transform=NormalizeFeatures())
            data = dataset_g[0]
            edge_index = data.edge_index
            g = to_networkx(data) # Takes long time and memory for big graphs like Reddit
        elif (dataset == 'Actor'):
            dataset_g = Actor(root='/home/anonymous/Paper2/data/Actor', transform=NormalizeFeatures())
            data = dataset_g[0]
            edge_index = data.edge_index
            g = to_networkx(data) # Takes long time and memory for big graphs like Reddit
        elif (dataset == 'GitHub'):
            dataset_g = GitHub(root='/home/anonymous/Paper2/data/GitHub', transform=NormalizeFeatures())
            data = dataset_g[0]
            edge_index = data.edge_index
            g = to_networkx(data) # Takes long time and memory for big graphs like Reddit
        elif (dataset in ['DE', 'EN', 'ES', 'FR', 'PT', 'RU']):
            dataset_g = Twitch(root='/home/anonymous/Paper2/data/Twitch', name=dataset, transform=NormalizeFeatures())
            data = dataset_g[0]
            edge_index = data.edge_index
            g = to_networkx(data) # Takes long time and memory for big graphs like Reddit
        else:
            print("Wrong dataset name. Please load from some graph format.")
            return
    else:
        # Reading from graph
        g = nx.read_gexf(path)
        # Convert g to pytorch accepted format having edge index
        edges = np.array(g.edges)
        edge_index = np.array([edges[:,0], edges[:,1]])
        edge_index = torch.tensor(edge_index.astype(np.int64)).to(int)

    graphs_per_node = walks_per_node
    if len(sys.argv) > 11:
        graphs_per_node = int(sys.argv[11])

    counter = 0
    for t in range(graphs_per_node):
        print("...Saving graphs for iteration 1...")
        n2v = Node2Vec(edge_index, embedding_dim=dimension, walk_length=walk_length, context_size=context_size, walks_per_node=walks_per_node, p = p, q = q, num_negative_samples = num_negative_samples)
        for node in g.nodes():
            samples = n2v.pos_sample(torch.tensor([int(node)]).to(int)).to(int)
            all_nodes_in_all_walk = samples.flatten().tolist() # Take all the nodes in each of these random walks

            # Create a subgraph out of all these walks
            sub_g = nx.subgraph(g, all_nodes_in_all_walk)
            print("Number of nodes and edges in subgraph: {}, {}".format(nx.number_of_nodes(sub_g), nx.number_of_edges(sub_g)))
            nx.write_gexf(sub_g, save_path + str(node) + '_' + str(counter) + '.gexf')
            counter+=1

            del samples
            del sub_g
            del all_nodes_in_all_walk
            print("Node {} done".format(node))
        del n2v
    print("..........Graphs Saved...........")

if __name__ == "__main__":
    main()


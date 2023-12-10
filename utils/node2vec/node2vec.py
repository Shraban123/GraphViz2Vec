from torch_geometric.nn import Node2Vec
import os.path as osp
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from torch_geometric.datasets import Planetoid, Amazon, Reddit, Flickr, GitHub, Twitch, Actor
from tqdm.notebook import tqdm
from torch_geometric.datasets import TUDataset
from torch_geometric.transforms import NormalizeFeatures

import numpy as np
import networkx as nx

def main():
    base_path = '/home/anonymous/Paper2/idea5/generated_data/data/'
    dataset_name = 'Cora'
    dataset_g = Planetoid(root=base_path + 'Planetoid', name=dataset_name, transform=NormalizeFeatures())
    data = dataset_g[0]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    print(data)
    print("number of classes: ",dataset_g.num_classes,"\t\t(active),(inactive)")
    print("number of features: ",data.num_features)

    # extract edge list
    edge_list = data.edge_index.t().numpy()

    # extract edge attributes
    #edge_attr = data1.edge_attr.numpy()

    # build the graph
    graph1 = nx.from_edgelist(list(zip(data.edge_index[0].to(int).tolist(), data.edge_index[1].to(int).tolist())))

    nodes = data.num_nodes
    nodes_list = torch.arange(nodes,dtype=int)

    # get train test and val sizes: (70% - 15% - 15%)
    train_size = int(nodes*0.7)
    test_size = int(nodes*0.85) - train_size
    val_size = nodes - train_size - test_size

    # get train test and validation set of nodes
    train_set = nodes_list[0:train_size]
    test_set = nodes_list[train_size:train_size+test_size]
    val_set = nodes_list[train_size+test_size:]


    print(len(train_set),len(test_set),len(val_set))
    print(len(train_set)+len(test_set)+len(val_set) == nodes)

    print("train set\t",train_set[:10])
    print("test set \t",test_set[:10])
    print("val set  \t",val_set[:10])


    model = Node2Vec(data.edge_index, embedding_dim=128, walk_length=20,
                context_size=10, walks_per_node=10,
                num_negative_samples=1, p=1, q=1, sparse=True).to(device)

    loader = model.loader(batch_size=128, shuffle=True, num_workers=4)
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)


    def train():
        model.train()
        total_loss = 0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        return total_loss / len(loader)


    @torch.no_grad()
    def test():
        model.eval()
        z = model()
        acc = model.test(z[data.train_mask], data.y[data.train_mask],
                        z[data.test_mask], data.y[data.test_mask],
                        max_iter=100)
        return acc


    for epoch in range(1, 501):
        loss = train()
        acc = test()
        if epoch % 10 == 0:
            print(f'Epoch: {epoch:02d}, Loss: {loss:.4f}, Acc: {acc:.4f}')
if __name__ == "__main__":
    main()

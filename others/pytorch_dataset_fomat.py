import sys
import os
import torch

from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures

import shutil

def main():
    path = sys.argv[1]
    new_path = sys.argv[2]

    print("Source: ", path)
    print("Destination: ", new_path)

    if not os.path.exists(path):
        print("Source path does not exist")
        return

    dataset_g = Planetoid(root='/home/paper2/data/Planetoid', name='Cora', transform=NormalizeFeatures())
    data = dataset_g[0]

    if not os.path.exists(new_path):
        os.makedirs(new_path)

    per_node_limit = 2
    node_counter = torch.zeros(len(data.y)).to(int).tolist()

    for i in os.listdir(path):
        node = int(i.split('_')[0])
        node_counter[node] += 1
        label = data.y[node]
        if node_counter[node] > per_node_limit:
            continue
        else:
            if not os.path.exists(new_path + str(label) + '/'):
                os.makedirs(new_path + str(label) + '/')

            source = path + i
            destination = new_path + str(label) + '/' + i
            shutil.copy2(source, destination)

if __name__ == "__main__":
    main()
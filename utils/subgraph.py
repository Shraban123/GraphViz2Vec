import torch
from torch_geometric.datasets import Planetoid, Amazon, Reddit, Flickr, GitHub, Twitch, Actor
from torch_geometric.transforms import NormalizeFeatures

import os
from torch_geometric.data import Data, DataLoader
import networkx as nx
from torch.nn import Linear
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.nn import global_mean_pool
from torch_geometric.loader import DataLoader

from tqdm.auto import trange

def main():
    # Hyperparameters

    base_path = '/home/anonymous/Paper2/idea5/generated_data/data/'
    dataset_name = 'Cora'
    subgraph_path = '/home/anonymous/Paper2/idea5/generated_data/subgraphs/Cora/Cora_128_1_10/'
    feature_dimension = 128
    split_ratio = 0.8
    torch.manual_seed(12345)
    device = 'cuda:0'

    dataset_g = Planetoid(root=base_path + 'Planetoid', name=dataset_name, transform=NormalizeFeatures())
    data = dataset_g[0]

    

    items = os.listdir(subgraph_path)
    
    test_items = torch.load('/home/anonymous/Paper2/idea5/generated_data/test_masks/Cora_densenet_32_60_34')
    test_items = [i.split('.')[0] + '.gexf' for i in test_items]

    data_list_train = []
    data_list_test = []
    for i in items:
        
        node = int(i.split('_')[0])
        
        nx_graph = nx.read_gexf(subgraph_path+i)
        
        node_mapping = {str(node): i for i, node in enumerate(nx_graph.nodes)}
        edge_index = torch.tensor([[node_mapping[edge[0]], node_mapping[edge[1]]] for edge in nx_graph.edges]).t().contiguous()
        
        x = torch.rand(nx_graph.number_of_nodes(), feature_dimension)
        y = torch.tensor([data.y[node]]).to(int)
        
        subgraph_data = Data(x=x, edge_index=edge_index, y=y, node_num=node)
        
        if i not in test_items:
            data_list_train.append(subgraph_data)
        else:
            data_list_test.append(subgraph_data)
    
    # Create a PyTorch Geometric dataset
    class GraphDataset(torch.utils.data.Dataset):
        def __init__(self, data_list):
            self.data_list = data_list

        def __len__(self):
            return len(self.data_list)

        def __getitem__(self, idx):
            return self.data_list[idx]

    # Instantiate the dataset and use a DataLoader for batching
    '''
    dataset = GraphDataset(data_list)

    train_items = int(split_ratio * len(dataset))

    train_dataset = dataset[:train_items]
    test_dataset = dataset[train_items:]
    '''
    train_dataset = GraphDataset(data_list_train)
    test_dataset = GraphDataset(data_list_test)


    print(f'Number of training graphs: {len(train_dataset)}')
    print(f'Number of test graphs: {len(test_dataset)}')
    

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    '''
    for step, data2 in enumerate(train_loader):
        print(f'Step {step + 1}:')
        print('=======')
        print(f'Number of graphs in the current batch: {data2.num_graphs}')
        print(data2)
        print()
    '''

    class GCN(torch.nn.Module):
        def __init__(self, hidden_channels):
            super(GCN, self).__init__()
            torch.manual_seed(12345)
            self.conv1 = GCNConv(feature_dimension, hidden_channels)
            self.conv2 = GCNConv(hidden_channels, hidden_channels)
            self.conv3 = GCNConv(hidden_channels, hidden_channels)
            self.lin = Linear(hidden_channels, dataset_g.num_classes)

        def forward(self, x, edge_index, batch):
            # 1. Obtain node embeddings 
            x = self.conv1(x, edge_index)
            x = x.relu()
            x = self.conv2(x, edge_index)
            x = x.relu()
            x = self.conv3(x, edge_index)

            # 2. Readout layer
            x = global_mean_pool(x, batch)  # [batch_size, hidden_channels]

            # 3. Apply a final classifier
            x = F.dropout(x, p=0.5, training=self.training)
            x = self.lin(x)
            
            return x

    model = GCN(hidden_channels=64)
    model.to(device)
    print(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()

    def train():
        model.train()

        for data in train_loader:  # Iterate in batches over the training dataset.
            data.to(device)
            out = model(data.x, data.edge_index, data.batch)  # Perform a single forward pass.
            loss = criterion(out, data.y)  # Compute the loss.
            loss.backward()  # Derive gradients.
            optimizer.step()  # Update parameters based on gradients.
            optimizer.zero_grad()  # Clear gradients.

    def test(loader):
        model.eval()
        correct = 0
        loss_ = 0
        for data in loader:  # Iterate in batches over the training/test dataset.
            data.to(device)
            out = model(data.x, data.edge_index, data.batch)  
            loss = criterion(out, data.y)
            loss_ += loss.item()
            pred = out.argmax(dim=1)  # Use the class with highest probability.
            correct += int((pred == data.y).sum())  # Check against ground-truth labels.
        return correct / len(loader.dataset), loss_ / len(loader.dataset)  # Derive ratio of correct predictions.

    all_train_acc = []
    all_train_loss = []
    all_test_acc = []
    all_test_loss = []

    for epoch in trange(1, 2):
        train()
        train_acc, train_loss= test(train_loader)
        test_acc, test_loss = test(test_loader)

        all_train_acc.append(train_acc)
        all_train_loss.append(train_loss)
        all_test_acc.append(test_acc)
        all_test_loss.append(test_loss)

        #torch.save(model, "/home/anonymous/Paper2/rebuttal/graph_classification_model_"+str(epoch)+".pt")
        #model.to(device)

    torch.save(all_train_acc, '/home/anonymous/Paper2/rebuttal/all_train_acc.pkl')
    torch.save(all_train_acc, '/home/anonymous/Paper2/rebuttal/all_train_loss.pkl')
    torch.save(all_train_acc, '/home/anonymous/Paper2/rebuttal/all_test_acc.pkl')
    torch.save(all_train_acc, '/home/anonymous/Paper2/rebuttal/all_test_loss.pkl')

    model.eval()

    for data in train_loader:  # Iterate in batches over the training/test dataset.
        data.to(device)
        out = model(data.x, data.edge_index, data.batch)
        for i,j in zip(data.node_num,out):
            torch.save(j,'/home/anonymous/Paper2/idea5/node_features/rebuttal/subgraph/cora/'+str(i.item())+'.pt')
    for data in test_loader:  # Iterate in batches over the training/test dataset.
        data.to(device)
        out = model(data.x, data.edge_index, data.batch)
        for i,j in zip(data.node_num,out):
            torch.save(j,'/home/anonymous/Paper2/idea5/node_features/rebuttal/subgraph/cora/'+str(i.item())+'.pt')

if __name__ == "__main__":
    main()

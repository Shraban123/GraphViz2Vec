# Imports 
import torch
from torchvision import datasets, models, transforms
from torch_geometric.datasets import Planetoid, PPI, NELL, Amazon, Reddit, Flickr, Twitch, GitHub, Actor
from torch_geometric.transforms import NormalizeFeatures
import torch.nn as nn
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.io import read_image

from torch_geometric.nn import SAGEConv, to_hetero, GCNConv, GraphConv, GATConv, ResGatedGraphConv, GATv2Conv, TransformerConv, MFConv, SplineConv, GENConv, GINConv, GeneralConv, FiLMConv

import torch.nn.functional as F

# from tqdm import tqdm
import os
from functools import partial
import time

import sys

import pandas as pd

class GCN0(torch.nn.Module):
    def __init__(self, hidden_channels, out_classes, linear_in_features, linear_out_features, actual_features, version, data, data2, moduleList, module_number):
        super().__init__()
        torch.manual_seed(1234567)
        self.version = version
        
        if self.version == 'my': # Either full or intermediate features
            device = 'cuda'
            self.w0 = torch.zeros(data.num_nodes,data.num_nodes)
            self.w1 = torch.zeros(data.num_nodes,data.num_nodes)
            for i in range(len(data.train_mask)):
                if data.train_mask[i] == True:
                    self.w0[i][i] = 1
                else:
                    self.w1[i][i] = 1
            self.w0 = self.w0.to(device)
            self.w1 = self.w1.to(device)
            self.linear = nn.Linear(in_features=1024, out_features=hidden_channels, bias=True)
            self.emb = nn.Embedding.from_pretrained(F.normalize(data2, dim=1, p=1), freeze=False)
            self.conv1 = moduleList[module_number]
            self.conv2 = moduleList[module_number+1]
        
        if self.version == 'my2': # Only intermediate features accepted here, feature = interm feature + actual feature
            self.linear = nn.Linear(in_features=linear_in_features, out_features=linear_out_features, bias=True)
            self.norm = torch.nn.BatchNorm2d(1024, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
            self.conv1 = moduleList[module_number]
            self.conv2 = moduleList[module_number+1]
        
        if self.version == 'my3': # Only intermediate features accepted here, feature = interm feature
            self.linear = nn.Linear(in_features=linear_in_features, out_features=linear_out_features, bias=True)
            self.norm = torch.nn.BatchNorm2d(1024, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
            self.conv1 = moduleList[module_number]
            self.conv2 = moduleList[module_number+1]
        
        if self.version == 'my4': # Fixed Feature = Actual Feature + Generated Feature
            self.conv1 = moduleList[module_number]
            self.conv2 = moduleList[module_number+1]
            self.conv3 = moduleList[module_number+2]
            self.conv4 = moduleList[module_number+3]
        
        if self.version == 'my5': # # Fixed Feature = Generated Feature
            self.conv1 = moduleList[module_number]
            self.conv2 = moduleList[module_number+1]
            self.conv3 = moduleList[module_number+2]
            self.conv4 = moduleList[module_number+3]

        if self.version == 'random_embed': # Randomly generated feature
            self.emb = torch.nn.Embedding(data.num_nodes, linear_out_features, max_norm=True)
            self.conv1 = moduleList[module_number]
            self.conv2 = moduleList[module_number+1]
        
        else:
            self.conv1 = moduleList[module_number]
            self.conv2 = moduleList[module_number+1]
    
    def forward(self, x, x2, edge_index):
        device = 'cuda'
        if self.version == 'my':
            #print("w1 device {}, w0 device {}, weight {}, x2 {}".format(self.w1.device, self.w0.device, self.emb.weight.device, x2.device))
            #d = (self.w1 @ self.emb.weight + self.w0 @ x2)
            #self.emb = nn.Embedding.from_pretrained(d, freeze=False)
            #self.emb.weight = self.emb.weight.to(torch.nn.Parameter)
            #x2 = F.normalize(x2, dim=1, p=1)
            #x = self.linear(self.emb.weight)
            #x = self.conv2(x, edge_index)
            x = self.conv1(x2, edge_index)
            #x = self.conv1(self.emb.weight, edge_index)
            x = x.relu()
            #print(x.shape)
            #x = self.linear(x)
            x = F.dropout(x, p=0.5, training=self.training)
            x = self.conv2(x, edge_index)
            x = x.relu()
            x = self.linear(x)
            return x
        if self.version == 'my4':
            #x2 = F.normalize(x2, dim=1, p=1)
            x = torch.cat((x,x2), dim=1)
            x = self.conv1(x2, edge_index)
            x = x.relu()
            x = F.dropout(x, p=0.5, training=self.training)
            x = self.conv2(x, edge_index)
            x = x.relu()
            x = F.dropout(x, p=0.5, training=self.training)
            x = self.conv3(x, edge_index)
            x = x.relu()
            x = F.dropout(x, p=0.5, training=self.training)
            x = self.conv4(x, edge_index)
            return x
        if self.version == 'my5':
            #x2 = F.normalize(x2, dim=1, p=1)
            x = self.conv1(x2, edge_index)
            x = x.relu()
            x = F.dropout(x, p=0.5, training=self.training)
            x = self.conv2(x, edge_index)
            x = x.relu()
            x = F.dropout(x, p=0.5, training=self.training)
            x = self.conv3(x, edge_index)
            x = x.relu()
            x = F.dropout(x, p=0.5, training=self.training)
            x = self.conv4(x, edge_index)
            #x = F.softmax(x)
            return x
        elif self.version =='my2':
            #x2 = x2.reshape(shape=(len(x),1024, 7, 7))
            #norm = torch.nn.BatchNorm2d(1024, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True).to(device)
            #x2 = self.norm(x2)
            #x2 = F.relu(x2, inplace=True)
            #x2 = F.adaptive_avg_pool2d(x2, (1, 1))
            #x2 = torch.flatten(x2, 1)
            ## x2 = torch.nn.functional.normalize(x2, dim=1, p=1)
            x2 = F.normalize(x2, dim=1, p=1)
            x2 = self.linear(x2)
            x2 = F.relu(x2, inplace=True)

            x = torch.cat((x,x2), dim=1)

            x = self.conv1(x, edge_index)
            x = x.relu()
            x = F.dropout(x, p=0.5, training=self.training)
            x = self.conv2(x, edge_index)
            return x
        elif self.version =='my3':
            #x2 = x2.reshape(shape=(len(x),1024, 7, 7))
            #norm = torch.nn.BatchNorm2d(1024, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
            #x2 = self.norm(x2)
            #x2 = F.relu(x2, inplace=True)
            #x2 = F.adaptive_avg_pool2d(x2, (1, 1))
            #x2 = torch.flatten(x2, 1)
            ## x2 = torch.nn.functional.normalize(x2, dim=1, p=1)
            x2 = F.normalize(x2, dim=1, p=1)
            x2 = self.linear(x2)
            x2 = F.relu(x2, inplace=True)

            x = self.conv1(x2, edge_index)
            x = x.relu()
            x = F.dropout(x, p=0.5, training=self.training)
            x = self.conv2(x, edge_index)
            return x
        elif self.version == 'random_embed':
            x = self.conv1(self.emb.weight, edge_index)
            x = x.relu()
            x = F.dropout(x, p=0.5, training=self.training)
            x = self.conv2(x, edge_index)
            return x
        else:
            x = self.conv1(x, edge_index)
            x = x.relu()
            x = F.dropout(x, p=0.5, training=self.training)
            x = self.conv2(x, edge_index)
            return x
def main():
    epochs = int(sys.argv[1])
    hidden_channels = int(sys.argv[2])
    version = sys.argv[3]
    model_name = sys.argv[4]
    heads = sys.argv[5]
    test_nodes_path = sys.argv[6]
    dataset = sys.argv[7]
    feature_path = sys.argv[8]
    identifier = sys.argv[9]
    identifier2 = ''
    if len(sys.argv) > 10:
        identifier2 = sys.argv[10]
    

    def training(model, optimizer, criterion, epoch, device, p):
        epoch_acc = []
        epoch_loss = []
        epoch_time = []

        def train():
            model.train()
            optimizer.zero_grad()
            out = model(data.x.to(device), data2.to(device), data.edge_index.to(device)).to(device)
            #out = model(data2, data2, data.edge_index)
            loss = criterion(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            optimizer.step()
            return loss

        def test():
            model.eval()
            #out = model(data2, data2, data.edge_index)
            out = model(data.x, data2, data.edge_index)
            pred = out.argmax(dim=1)
            test_correct = pred[data.test_mask] == data.y[data.test_mask]
            test_acc = int(test_correct.sum()) / int(data.test_mask.sum())
            return test_acc
        loss = 0
        start_time = time.time()
        #print("Start Time:",start_time)
        for epoch in range(1, epoch):
            loss = train()
            acc = test()
            if p == 1:
                print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}')
            epoch_loss.append(loss.item())
            epoch_acc.append(acc)
            #print("Time diff: ",time.time()-start_time)
            epoch_time.append(time.time()-start_time)
        test_acc = test()
        if p == 1:
            print("Test acc: ",test_acc)
        return loss, test_acc, epoch_loss, epoch_acc, epoch_time

    device = 'cuda'
    
    data = []
    if (dataset == 'Cora' or dataset == 'CiteSeer' or dataset == 'PubMed'):
        dataset = Planetoid(root='/home/anonymous/Paper2/idea5/generated_data/data/Planetoid', name=dataset, transform=NormalizeFeatures())
        data = dataset[0].to(device)
    elif (dataset == 'Computers' or dataset == 'Photo'):
        dataset = Amazon(root='/home/anonymous/Paper2/idea5/generated_data/data/Amazon', name=dataset, transform=NormalizeFeatures())
        data = dataset[0].to(device)
    elif dataset == 'Reddit':
        dataset = Reddit(root='/home/anonymous/Paper2/idea5/generated_data/data/Reddit', transform=NormalizeFeatures())
        data = dataset[0].to(device)
    elif dataset == 'Flickr':
        dataset = Flickr(root='/home/anonymous/Paper2/idea5/generated_data/data/Flickr', transform=NormalizeFeatures())
        data = dataset[0].to(device)
    elif dataset == 'GitHub':
        dataset = GitHub(root='/home/anonymous/Paper2/idea5/generated_data/data/GitHub', transform=NormalizeFeatures())
        data = dataset[0].to(device)
    elif dataset in ['DE', 'EN', 'ES', 'FR', 'PT', 'RU']:
        dataset = Twitch(root='/home/anonymous/Paper2/idea5/generated_data/data/Twitch', name=dataset, transform=NormalizeFeatures())
        data = dataset[0].to(device)
    elif dataset == 'Actor':
        dataset = Actor(root='/home/anonymous/Paper2/idea5/generated_data/data/Actor', transform=NormalizeFeatures())
        data = dataset[0].to(device)
    elif dataset == 'ablation_Cora':
        dataset = Planetoid(root='/home/anonymous/Paper2/idea5/generated_data/data/Planetoid', name='Cora', transform=NormalizeFeatures())
        data = torch.load('/home/anonymous/Paper2/idea5/ablation_node_classification/4/data')
        data.test_mask = torch.tensor(data.test_mask)
        data = data.to(device)
        print(data)
    else:
        print("Wrong dataset name. Please load from some graph format.")
        return
    
    # Creation of Train and Test Mask
    
    if test_nodes_path == 'random':
        test_nodes = random.sample(np.arange(data.num_nodes).tolist(),int(0.2*data.num_nodes))
        train_mask = torch.ones(data.num_nodes, dtype=torch.bool)
        for i in test_nodes:
            train_mask[i] = 0
        test_mask = ~train_mask
        data.train_mask = train_mask
        data.test_mask = test_mask
    
    elif test_nodes_path == 'present':
        print("Mask is present")
    
    else: 
        test_indices = torch.load(test_nodes_path)# random.sample(a.tolist(), int(0.2*len(a)))
        test_indices = [int(i.split('.')[0].split('_')[0]) for i in test_indices]
        test_indices = list(set(test_indices))

        train_mask = torch.ones(data.num_nodes, dtype=torch.bool)
        for i in test_indices:
            train_mask[i] = 0
        #test_mask = torch.tensor([i in indices for i in a],dtype=torch.bool)
        test_mask = ~train_mask
        data.train_mask = train_mask
        data.test_mask = test_mask
    
    # ------------------------Load Features-------------------------
    data2 = []
    if identifier == 'intermediate':
        modified_feature_shape = 7*7*1024
        data2 = torch.zeros(data.x.shape[0], modified_feature_shape)
        for i in range(len(data.y)):
            f = torch.load(feature_path+str(i)+'.pt').flatten()
            #print(f.shape)
            # data2[i] = torch.cat((data.x[i], f))
            data2[i] = f
    
    if identifier == 'full' or identifier == '1024' or identifier == '2048':
        f = torch.load(feature_path+str(0)+'.pt').flatten()
        modified_feature_shape = f.shape[0]
        data2 = torch.zeros(data.x.shape[0], modified_feature_shape)
        for i in range(len(data.y)):
            f = torch.load(feature_path+str(i)+'.pt').flatten()
            #print(f.shape)
            # data2[i] = torch.cat((data.x[i], f))
            data2[i] = f
    
    if identifier == 'No_features':
        data2 = torch.Tensor([])
            
    data2 = data2.to(device)
    #------------------------------------------------------
    hidden = hidden_channels
    classes = dataset.num_classes

    linear_in_features = 0
    linear_out_features = 0
    actual_features = 0
    
    if dataset == 'GitHub':
        actual_features = 0
    else:
        actual_features = data.x.shape[1]
    
    if version == 'random_embed':
        conv_input = 128
        linear_out_features = conv_input
    if version == 'my':
        conv_input = data2.shape[1]
    if version == 'my2':
        linear_in_features = 1024
        linear_out_features = 1024
        conv_input = linear_out_features + actual_features
    if version == 'my3':
        linear_in_features = 1024
        linear_out_features = 1024
        conv_input = linear_out_features
    if version == 'my4':
        conv_input = data2.shape[1] + actual_features
    if version == 'my5':
        conv_input = data2.shape[1]
    if version == 'actual':
        conv_input = actual_features
    
    
    #modules = torch.nn.ModuleList([GCNConv(conv_input,hidden), GCNConv(hidden, classes), SAGEConv(conv_input, hidden), SAGEConv(hidden, classes), GraphConv(conv_input, hidden), GraphConv(hidden, classes), GATConv(conv_input, hidden), GATConv(hidden, classes), ResGatedGraphConv(conv_input, hidden), ResGatedGraphConv(hidden, classes), GATv2Conv(conv_input, hidden), GATv2Conv(hidden, classes), TransformerConv(conv_input, hidden), TransformerConv(hidden, classes), GENConv(conv_input, hidden), GENConv(hidden, classes), GINConv(conv_input, hidden), GINConv(hidden, classes), GeneralConv(conv_input, hidden), GeneralConv(hidden, classes), FiLMConv(conv_input, hidden), FiLMConv(hidden, classes)])
    #module_mapper = {'GCNConv': 0, 'SAGEConv': 2, 'GraphConv': 4, 'GATConv': 6, 'ResGatedGraphConv': 8, 'GATv2Conv': 10, 'TransformerConv': 12,'GENConv': 14, 'GINConv': 16, 'GeneralConv': 18 , 'FiLMConv': 20, "Trans+SAGE": 22}
    #module_mapper = {'GCNConv': 0, 'SAGEConv': 1, 'GraphConv': 2, 'GATConv': 3, 'ResGatedGraphConv': 4, 'GATv2Conv': 5, 'TransformerConv': 6,'GENConv': 7, 'GINConv': 8, 'GeneralConv': 9 , 'FiLMConv': 10}
    #module_mapper = {'GCNConv': 0, 'SAGEConv': 3, 'GraphConv': 6, 'GATConv': 9, 'ResGatedGraphConv': 12, 'GATv2Conv': 15, 'TransformerConv': 18,'GENConv': 21, 'GINConv': 24, 'GeneralConv': 27 , 'FiLMConv': 30}
    module_mapper = {'GCNConv': 0, 'SAGEConv': 4, 'GraphConv': 8, 'GATConv': 12, 'ResGatedGraphConv': 16, 'GATv2Conv': 20, 'TransformerConv': 24,'GENConv': 28, 'GINConv': 32, 'GeneralConv': 36 , 'FiLMConv': 40}
    if model_name == 'all':
        stats = {}
        stats['Epoch']= []
        stats['hidden_state']= []
        stats['Model']= []
        stats['Loss'] = []
        stats['Acc'] = []
        stats['Time'] = []
        stats['Features'] = []

        h_states = [16, 32, 64, 128, 256, 512, 1024]
        epochs = [600]
        for i in module_mapper.keys():
            for k in h_states:
                for j in epochs:
                    if i == 'GINConv':
                        continue
                    else:
                        epoch = j
                        state = k
                        conv_name = i
                        item = [epoch] * (j-1)
                        stats['Epoch'].append(item)
                        item = [state] * (j-1)
                        stats['hidden_state'].append(item)
                        item = [i] * (j-1)
                        stats['Model'].append(item)
                        item = [identifier] * (j-1)
                        stats['Features'].append(item)
                        
                        hidden = k
                        hidden2 = classes
                        #modules = torch.nn.ModuleList([TransformerConv(conv_input, hidden), SAGEConv(hidden, classes)])
                        #modules = torch.nn.ModuleList([GCNConv(conv_input, hidden2), SAGEConv(conv_input, hidden2), GraphConv(conv_input, hidden2), GATConv(conv_input, hidden2), ResGatedGraphConv(conv_input, hidden2), GATv2Conv(conv_input, hidden2), TransformerConv(conv_input, hidden2), GENConv(conv_input, hidden2), GINConv(conv_input, hidden2), GeneralConv(conv_input, hidden2), FiLMConv(conv_input, hidden2)])
                        #modules = torch.nn.ModuleList([GCNConv(conv_input, hidden), GCNConv(hidden, hidden2), SAGEConv(conv_input, hidden), SAGEConv(hidden, hidden2), GraphConv(conv_input, hidden), GraphConv(hidden, hidden2), GATConv(conv_input, hidden), GATConv(hidden, hidden2), ResGatedGraphConv(conv_input, hidden), ResGatedGraphConv(hidden, hidden2), GATv2Conv(conv_input, hidden), GATv2Conv(hidden, hidden2), TransformerConv(conv_input, hidden), TransformerConv(hidden, hidden2), GENConv(conv_input, hidden), GENConv(hidden, hidden2), GINConv(conv_input, hidden), GINConv(hidden, hidden2), GeneralConv(conv_input, hidden), GeneralConv(hidden, hidden2), FiLMConv(conv_input, hidden), FiLMConv(hidden, hidden2), TransformerConv(conv_input, hidden), SAGEConv(hidden, hidden2)])
                        #modules = torch.nn.ModuleList([GCNConv(conv_input, hidden), GCNConv(hidden, hidden), GCNConv(hidden, hidden2), SAGEConv(conv_input, hidden), SAGEConv(hidden, hidden), SAGEConv(hidden, hidden2), GraphConv(conv_input, hidden), GraphConv(hidden, hidden), GraphConv(hidden, hidden2), GATConv(conv_input, hidden), GATConv(hidden, hidden), GATConv(hidden, hidden2), ResGatedGraphConv(conv_input, hidden), ResGatedGraphConv(hidden, hidden), ResGatedGraphConv(hidden, hidden2), GATv2Conv(conv_input, hidden), GATv2Conv(hidden, hidden), GATv2Conv(hidden, hidden2), TransformerConv(conv_input, hidden), TransformerConv(hidden, hidden), TransformerConv(hidden, hidden2), GENConv(conv_input, hidden), GENConv(hidden, hidden), GENConv(hidden, hidden2), GINConv(conv_input, hidden), GINConv(hidden, hidden), GINConv(hidden, hidden2), GeneralConv(conv_input, hidden), GeneralConv(hidden, hidden), GeneralConv(hidden, hidden2), FiLMConv(conv_input, hidden), FiLMConv(hidden, hidden), FiLMConv(hidden, hidden2)])                      
                        modules = torch.nn.ModuleList([GCNConv(conv_input, hidden), GCNConv(hidden, hidden), GCNConv(hidden, hidden), GCNConv(hidden, hidden2), SAGEConv(conv_input, hidden), SAGEConv(hidden, hidden), SAGEConv(hidden, hidden), SAGEConv(hidden, hidden2), GraphConv(conv_input, hidden), GraphConv(hidden, hidden), GraphConv(hidden, hidden), GraphConv(hidden, hidden2), GATConv(conv_input, hidden), GATConv(hidden, hidden), GATConv(hidden, hidden), GATConv(hidden, hidden2), ResGatedGraphConv(conv_input, hidden), ResGatedGraphConv(hidden, hidden), ResGatedGraphConv(hidden, hidden), ResGatedGraphConv(hidden, hidden2), GATv2Conv(conv_input, hidden), GATv2Conv(hidden, hidden), GATv2Conv(hidden, hidden), GATv2Conv(hidden, hidden2), TransformerConv(conv_input, hidden), TransformerConv(hidden, hidden), TransformerConv(hidden, hidden), TransformerConv(hidden, hidden2), GENConv(conv_input, hidden), GENConv(hidden, hidden), GENConv(hidden, hidden), GENConv(hidden, hidden2), GINConv(conv_input, hidden), GINConv(hidden, hidden), GINConv(hidden, hidden), GINConv(hidden, hidden2), GeneralConv(conv_input, hidden), GeneralConv(hidden, hidden), GeneralConv(hidden, hidden), GeneralConv(hidden, hidden2), FiLMConv(conv_input, hidden), FiLMConv(hidden, hidden), FiLMConv(hidden, hidden), FiLMConv(hidden, hidden2)])
                        model = GCN0(hidden_channels=state, out_classes=dataset.num_classes, linear_in_features=linear_in_features, linear_out_features=linear_out_features, actual_features=actual_features, version=version,data=data, data2=data2, moduleList = modules, module_number = module_mapper[conv_name]).to(device)
                        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
                        criterion = torch.nn.CrossEntropyLoss()

                        start=time.time()
                        final_loss, test_acc, epoch_loss, epoch_acc, epoch_time = training(model, optimizer, criterion, epoch=epoch, device=device, p=0)
                        end = time.time()

                        '''
                        stats['Time'].append(end-start)
                        stats['Loss'].append(final_loss.item())
                        stats['Acc'].append(test_acc)
                        '''

                        stats['Time'].append(epoch_time)
                        #stats['Time'] = torch.Tensor(stats['Time']).flatten().tolist()
                        stats['Loss'].append(epoch_loss)
                        #stats['Loss'] = torch.Tensor(stats['Loss']).flatten().tolist()
                        stats['Acc'].append(epoch_acc)
                        #stats['Acc'] = torch.Tensor(stats['Acc']).flatten().tolist()

                        print("Dataset {}, with model {}, for hidden state {}  with {} epochs has test accuracy {} with final loss {}".format(sys.argv[7], conv_name, state, epoch, test_acc, final_loss))

                        del model
                        del optimizer
                        del criterion
                        #break
                    #break
                #break
            #break
            '''
            for key in stats.keys():
                stats[key].append('-')
            '''
                        #print("Time = ",end-start)
        stats['Epoch'] = [j for sub_list in stats['Epoch'] for j in sub_list]
        stats['Model'] = [j for sub_list in stats['Model'] for j in sub_list]
        stats['Features'] = [j for sub_list in stats['Features'] for j in sub_list]
        stats['hidden_state'] = [j for sub_list in stats['hidden_state'] for j in sub_list]

        stats['Time'] = torch.Tensor(stats['Time']).flatten().tolist()
        stats['Loss'] = torch.Tensor(stats['Loss']).flatten().tolist()
        stats['Acc'] = torch.Tensor(stats['Acc']).flatten().tolist()
        for key in stats.keys():
            print(key, len(stats[key]))
        df = pd.DataFrame.from_dict(stats)

        #df.to_pickle('/home/anonymous/Paper2/demo/stats.pkl')
        df.to_csv("/home/anonymous/Paper2/demo/" + sys.argv[7] + "_" + version + "_" + identifier + "_" + identifier2 + ".csv")
    else:
        model = GCN0(hidden_channels=hidden_channels, out_classes=dataset.num_classes, linear_in_features=linear_in_features, linear_out_features=linear_out_features, actual_features=actual_features, version=version,data=data, data2=data2, moduleList = modules, module_number = module_mapper[model_name]).to(device)
        print(model)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        criterion = torch.nn.CrossEntropyLoss()

        start=time.time()
        training(model, optimizer, criterion, epoch=epochs, device=device, p=1)
        end = time.time()
        print("Time = ",end-start)


if __name__ == "__main__":
    main()


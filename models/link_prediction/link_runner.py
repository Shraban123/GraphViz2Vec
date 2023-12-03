#---------------------------------------Imports--------------------------------------
import torch
from torchvision import datasets, models, transforms
from torch_geometric.datasets import Planetoid, PPI, NELL, Amazon, Reddit, Flickr, GitHub, Twitch, Actor
from torch_geometric.transforms import NormalizeFeatures
import torch.nn as nn
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.io import read_image

from torch_geometric.nn import SAGEConv, to_hetero, GCNConv, GraphConv, GATConv, ResGatedGraphConv, GATv2Conv, TransformerConv, MFConv, SplineConv, GENConv, GINConv, GeneralConv, FiLMConv

import torch.nn.functional as F
import torch_geometric.transforms as T

from torch_geometric.loader import LinkNeighborLoader
import numpy as np
import networkx as nx
from sklearn.metrics import roc_auc_score

import tqdm
import os
from functools import partial
import time
import optparse
import sys

import pandas as pd

def main():
    # Instantiate the parser
    # parser = argparse.ArgumentParser(description='Optional app description')
    parser = optparse.OptionParser()

    parser.add_option('-d', '--dataset', type=str,
                      action="store", dest="dataset",
                      help="name of  dataset", default='Cora')
    # modes: actual, random_embed, full, intermediate, actual_intermediate, actual_full
    parser.add_option('-m', '--mode', type=str,
                      action="store", dest="mode",
                      help="which feature to use", default='actual')
    # In case the mode is full or intermediate requires the feature path
    parser.add_option('-p', '--feature_path', type=str,
                      action="store", dest="feature_path",
                      help="feature path", default='')
    # Link prediction task can be done with or without convolution
    parser.add_option('-c', '--convolution', type=str,
                      action="store", dest="convolution",
                      help="whether to use convolution", default='True')
    # In case we need to train existing features we need this. By default, the feature of each node is fixed.
    parser.add_option('-t', '--train', type=str,
                      action="store", dest="train",
                      help="whether to train existing features", default='False')
    # The following option either takes the model name or takes 'all' to denote all models
    parser.add_option('-n', '--model_name', type=str,
                      action="store", dest="model_name",
                      help="which model to use", default='all')
    # In case the model_name is 'all' we DO NOT require the hidden and epoch option
    parser.add_option('-u', '--hidden', type=int,
                      action="store", dest="hidden",
                      help="hidden state", default=16)
    parser.add_option('-e', '--epoch', type=int,
                      action="store", dest="epoch",
                      help="number of epochs", default=100)
    # The following option is added to add text of users choice to the filename
    parser.add_option('-i', '--identifier', type=str,
                      action="store", dest="identifier",
                      help="string identifier for saving files", default='no_identifier')
    # Path to save the link prediction results
    parser.add_option('-s', '--save_path', type=str,
                      action="store", dest="save_path",
                      help="path to save the link prediction results", default='/home/anonymous/Paper2/idea5/generated_data/link_prediction2/results/')
    options, args = parser.parse_args()
    train_loader_path = '/home/anonymous/Paper2/idea5/generated_data/link_prediction2/loaders/' + options.dataset+'/' + 'train_loader_' + options.dataset + '.pt'
    val_loader_path = '/home/anonymous/Paper2/idea5/generated_data/link_prediction2/loaders/' + options.dataset+'/' + 'val_loader_' + options.dataset + '.pt'

    # Task 0: Data selection
    data = []
    if (options.dataset == 'Cora' or options.dataset == 'CiteSeer' or options.dataset == 'PubMed'):
        dataset_g = Planetoid(root='/home/anonymous/Paper2/idea5/generated_data/data/Planetoid', name=options.dataset, transform=NormalizeFeatures())
        data = dataset_g[0]
    elif (options.dataset == 'Computers' or options.dataset == 'Photo'):
        dataset_g = Amazon(root='/home/anonymous/Paper2/idea5/generated_data/data/Amazon', name=options.dataset, transform=NormalizeFeatures())
        data = dataset_g[0]
    elif options.dataset == 'Reddit':
        dataset_g = Reddit(root='/home/anonymous/Paper2/idea5/generated_data/data/Reddit', transform=NormalizeFeatures())
        data = dataset_g[0]
    elif options.dataset == 'Flickr':
        dataset_g = Flickr(root='/home/anonymous/Paper2/idea5/generated_data/data/Flickr', transform=NormalizeFeatures())
        data = dataset_g[0]
    elif options.dataset == 'GitHub':
        dataset_g = GitHub(root='/home/anonymous/Paper2/idea5/generated_data/data/GitHub', transform=NormalizeFeatures())
        data = dataset_g[0]
    elif options.dataset in ['DE', 'EN', 'ES', 'FR', 'PT', 'RU']:
        dataset_g = Twitch(root='/home/anonymous/Paper2/idea5/generated_data/data/Twitch', name=options.dataset, transform=NormalizeFeatures())
        data = dataset_g[0]
    elif options.dataset == 'Actor':
        dataset_g = Actor(root='/home/anonymous/Paper2/idea5/generated_data/data/Actor', transform=NormalizeFeatures())
        data = dataset_g[0]
    else:
        print("Wrong dataset name. Please load from some graph format.")
        return
    print("Dataset Loaded")
    # Task 1.1
    # Select data features according to input options - For now use actual and embed
    convolution = options.convolution
    train_features = options.train
    mode = options.mode
    model_name = options.model_name
    identifier = options.identifier
    feature_path = options.feature_path

    if mode == 'intermediate':
        conv_input = 1024
    if mode == 'actual':
        conv_input = data.x.shape[1]
    if mode == 'random_embed':
        conv_input = 128
    if mode == 'full':
        # Load feature of node 0 to check feature size
        f = torch.load(feature_path + '0.pt')
        conv_input = f.shape[1]
    if mode == 'actual_intermediate':
        conv_input = 1024 + data.x.shape[1]
    if mode == 'actual_full':
        f = torch.load(feature_path + '0.pt')
        conv_input = data.x.shape[1] + f.shape[1]

    if mode == 'intermediate' or mode == 'full':
        data2 = torch.Tensor(size=(data.num_nodes, conv_input))
        for i in range(len(data.y)):
            f = torch.load(feature_path+str(i)+'.pt').flatten()
            data2[i] = f
        data.x = data2
    if mode == 'actual_intermediate' or mode == 'actual_full':
        data2 = torch.Tensor(size=(data.num_nodes, conv_input))
        for i in range(len(data.y)):
            f = torch.load(feature_path+str(i)+'.pt').flatten()
            data2[i] = torch.concat((data.x[i], f), dim=0)
        data.x = data2

    print("{} mode selected".format(mode))
    classes = 128 # dataset_g.num_classes
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_path = options.save_path
    hidden = options.hidden
    epoch = options.epoch
    # Task 1.2:
    generator = torch.Generator().manual_seed(42)   # For no shuffling
    '''
     For this, we first split the set of edges into training (80%), validation (10%), and testing edges (10%).
     Across the training edges, we use 70% of edges for message passing, and 30% of edges for supervision.
     We further want to generate fixed negative edges for evaluation with a ratio of 2:1. Negative edges during 
     training will be generated on-the-fly. We can leverage the `RandomLinkSplit()` transform for this from PyG:
    '''
    transform = T.RandomLinkSplit(
        num_val=0.1,
        num_test=0.1,
        disjoint_train_ratio=0.3,
        neg_sampling_ratio=2.0,
        add_negative_train_samples=True,
        edge_types='1',
        # generator=generator,
    )
    # transform.generator.set_state(generator.get_state())
    train_data, val_data, test_data = transform(data)
    # Task 2: Train Loader
    edge_label_index = train_data.edge_label_index
    edge_label = train_data.edge_label
    train_loader = LinkNeighborLoader(
        data=train_data,
        num_neighbors=[20, 10],
        neg_sampling_ratio=2.0,
        edge_label_index=edge_label_index,
        edge_label=edge_label,
        batch_size=128,
        shuffle=False,
        generator=generator,
    )
    train_loader.generator.set_state(generator.get_state())

    # Define the validation seed edges:
    edge_label_index = val_data.edge_label_index
    edge_label = val_data.edge_label
    val_loader = LinkNeighborLoader(
        data=val_data,
        num_neighbors=[20, 10],
        edge_label_index=edge_label_index,
        edge_label=edge_label,
        batch_size=128,
        shuffle=False,
        generator=generator,
    )
    val_loader.generator.set_state(generator.get_state())
    
    #train_loader = torch.load(train_loader_path)
    #val_loader = torch.load(val_loader_path)
    print("Links Loaded")
    # Task 3: Model
    class GCN(torch.nn.Module):
        def __init__(self, hidden_channels, feature_increment, moduleList, module_number):
            super().__init__()
            torch.manual_seed(42)
            self.conv1 = moduleList[module_number]
            self.conv2 = moduleList[module_number+1]
            # self.conv1 = TransformerConv(dataset_g.num_features+feature_increment, hidden_channels)
            # self.conv2 = SAGEConv(hidden_channels, dataset_g.num_classes)
            if mode == 'random_embed':
                self.emb = torch.nn.Embedding(data.num_nodes, hidden_channels, _freeze=False)
            else:
                if train_features == 'True':
                    self.emb = nn.Embedding.from_pretrained(data.x, freeze=False)
                else:
                    self.emb = nn.Embedding.from_pretrained(data.x, freeze=True)

        def forward(self, x, edge_index, mode, convolution):
            if convolution == 'False':
                edge_feat_user = self.emb(edge_index[0])
                edge_feat_movie = self.emb(edge_index[1])
                '''
                if mode == 'actual':
                    edge_feat_user = x[edge_index[0]]
                    edge_feat_movie = x[edge_index[1]]
                if mode == 'random_embed':
                    edge_feat_user = self.emb(edge_index[0])
                    edge_feat_movie = self.emb(edge_index[1])
                '''
            else:
                x = self.conv1(self.emb.weight, edge_index)
                ''''
                if mode == 'actual':
                    x = self.conv1(x, edge_index)
                if mode == 'random_embed':
                    x = self.conv1(self.emb.weight, edge_index)
                '''
                x = x.relu()
                x = F.dropout(x, p=0.5, training=self.training)
                x = self.conv2(x, edge_index)

                edge_feat_user = x[edge_index[0]]
                edge_feat_movie = x[edge_index[1]]

            # Apply dot-product to get a prediction per supervision edge:
            return (edge_feat_user * edge_feat_movie).sum(dim=-1)

        # return x

    # Task 4: Training
    def training(model, optimizer, criterion, epoch, device):
        print(f"Device: '{device}'")
        total_loss = 0
        for epoch in tqdm.tqdm(range(1, epoch+1)):
            total_loss = total_examples = 0
            for sampled_data in train_loader:
                optimizer.zero_grad()
                sampled_data.to(device)
                pred = model(sampled_data.x, sampled_data.edge_label_index, mode, convolution)
                ground_truth = sampled_data.edge_label
                loss = criterion(pred, ground_truth)
                loss.backward()
                optimizer.step()
                total_loss += float(loss) * pred.numel()
                total_examples += pred.numel()
            print(f"Epoch: {epoch:03d}, Loss: {total_loss / total_examples:.4f}")

        preds = []
        ground_truths = []
        for sampled_data in val_loader:
            with torch.no_grad():
                sampled_data.to(device)
                preds.append(model(sampled_data.x, sampled_data.edge_label_index, mode, convolution))
                ground_truths.append(sampled_data.edge_label)
        pred = torch.cat(preds, dim=0).cpu().numpy()
        ground_truth = torch.cat(ground_truths, dim=0).cpu().numpy()
        auc = roc_auc_score(ground_truth, pred)
        # print()
        # print(f"Validation AUC: {auc:.4f}")

        return total_loss, auc
    print("Starting to train")
    module_mapper = {'GCNConv': 0, 'SAGEConv': 2, 'GraphConv': 4, 'GATConv': 6, 'ResGatedGraphConv': 8, 'GATv2Conv': 10, 'TransformerConv': 12,'GENConv': 14, 'GINConv': 16, 'GeneralConv': 18 , 'FiLMConv': 20, "Trans+SAGE": 22}
    if model_name == 'all':
        stats = {}
        stats['Epoch']= []
        stats['hidden_state']= []
        stats['Model']= []
        stats['Loss'] = []
        stats['Acc'] = []
        stats['Time'] = []
        stats['Features'] = []

        h_states = [128]
        epochs = [100]
        for i in module_mapper.keys():
            for k in h_states:
                for j in epochs:
                    if i == 'GINConv':
                        continue
                    else:
                        epoch = j
                        state = k
                        conv_name = i

                        stats['Epoch'].append(j)
                        stats['hidden_state'].append(k)
                        stats['Model'].append(i)
                        stats['Features'].append(identifier)
                        hidden = k
                        #modules = torch.nn.ModuleList([TransformerConv(conv_input, hidden), SAGEConv(hidden, classes)])
                        modules = torch.nn.ModuleList([GCNConv(conv_input, hidden), GCNConv(hidden, classes), SAGEConv(conv_input, hidden), SAGEConv(hidden, classes), GraphConv(conv_input, hidden), GraphConv(hidden, classes), GATConv(conv_input, hidden), GATConv(hidden, classes), ResGatedGraphConv(conv_input, hidden), ResGatedGraphConv(hidden, classes), GATv2Conv(conv_input, hidden), GATv2Conv(hidden, classes), TransformerConv(conv_input, hidden), TransformerConv(hidden, classes), GENConv(conv_input, hidden), GENConv(hidden, classes), GINConv(conv_input, hidden), GINConv(hidden, classes), GeneralConv(conv_input, hidden), GeneralConv(hidden, classes), FiLMConv(conv_input, hidden), FiLMConv(hidden, classes), TransformerConv(conv_input, hidden), SAGEConv(hidden, classes)])
                        #model = GCN(hidden_channels=state, out_classes=dataset_g.num_classes, linear_in_features=linear_in_features, linear_out_features=linear_out_features, actual_features=actual_features, version=version,data=data, data2=data2, moduleList = modules, module_number = module_mapper[conv_name]).to(device)
                        model = GCN(hidden_channels=conv_input, feature_increment=0, moduleList=modules, module_number = module_mapper[conv_name]).to(device)
                        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
                        criterion = F.binary_cross_entropy_with_logits

                        start=time.time()
                        final_loss, test_acc = training(model, optimizer, criterion, epoch=epoch, device=device)
                        end = time.time()

                        stats['Time'].append(end-start)
                        stats['Loss'].append(final_loss)
                        stats['Acc'].append(test_acc)

                        print("Dataset {}, with model {}, for hidden state {}  with {} epochs has test accuracy {} with final loss {}".format(sys.argv[7], conv_name, state, epoch, test_acc, final_loss))

                        del model
                        del optimizer
                        del criterion
                        #break
                    #break
                #break
            #break
            for key in stats.keys():
                stats[key].append('-')

                #print("Time = ",end-start)
        #print(stats)
        df = pd.DataFrame.from_dict(stats)
        df.to_csv(save_path + options.dataset + '_' + model_name + '_' + identifier + "_" + mode + ".csv")
    else:
        modules = torch.nn.ModuleList([GCNConv(conv_input,hidden), GCNConv(hidden, classes), SAGEConv(conv_input, hidden), SAGEConv(hidden, classes), GraphConv(conv_input, hidden), GraphConv(hidden, classes), GATConv(conv_input, hidden), GATConv(hidden, classes), ResGatedGraphConv(conv_input, hidden), ResGatedGraphConv(hidden, classes), GATv2Conv(conv_input, hidden), GATv2Conv(hidden, classes), TransformerConv(conv_input, hidden), TransformerConv(hidden, classes), GENConv(conv_input, hidden), GENConv(hidden, classes), GINConv(conv_input, hidden), GINConv(hidden, classes), GeneralConv(conv_input, hidden), GeneralConv(hidden, classes), FiLMConv(conv_input, hidden), FiLMConv(hidden, classes)])
        model = GCN(hidden_channels=conv_input, feature_increment=0, moduleList=modules, module_number = module_mapper[model_name]).to(device)
        print(model)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        criterion = F.binary_cross_entropy_with_logits

        start=time.time()
        training(model, optimizer, criterion, epoch=epoch, device=device)
        end = time.time()

        print("Time = ", end-start)



if __name__ == "__main__":
    main()

import networkx as nx
import torch
from torchvision import datasets, models, transforms
from torch_geometric.datasets import Planetoid, PPI, NELL, Amazon, Reddit, Twitch, GitHub, Flickr
from torch_geometric.transforms import NormalizeFeatures
import torch.nn as nn
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.io import read_image

from torch_geometric.nn import SAGEConv, to_hetero, GCNConv, GraphConv, GATConv, ResGatedGraphConv, GATv2Conv, TransformerConv, MFConv, SplineConv, GENConv, GINConv, GeneralConv, FiLMConv
from torch_geometric.utils import to_networkx, from_networkx
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

# from tqdm import tqdm
import os
from functools import partial
import time

def main():
    #dataset = GitHub(root='/home/paper2/data/Github', transform=NormalizeFeatures())
    #dataset = Amazon(root='/home/paper2/data/Amazon', name= 'Photo', transform=NormalizeFeatures())
    #dataset = Amazon(root='/home/paper2/data/Amazon', name= 'Computers', transform=NormalizeFeatures())
    dataset = Planetoid(root='/home/anonymous/Paper2/idea5/generated_data/data/Planetoid', name= 'Cora', transform=NormalizeFeatures())
    #dataset = Planetoid(root='/home/paper2/data/Planetoid', name= 'PubMed', transform=NormalizeFeatures())
    #dataset = Twitch(root='/home/paper2/data/Twitch', name= 'PT', transform=NormalizeFeatures())
    #dataset = Flickr(root='/home/paper2/data/Flickr', transform=NormalizeFeatures())
    data = dataset[0]
    #dataset = Twitch(root='/home/paper2/data/Twitch', name= 'PT', transform=NormalizeFeatures())
    g = to_networkx(data)
    '''
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_128_1_10'
    model_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/$/Cora_32_10'
    train_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/$/train_image_names'
    test_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/$/test_image_names'
    feature_save_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/$/model_features/'
    mapper_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/$/mapper'
    
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_128_1_10'
    model_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/0/Cora_32_10_0'
    train_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/0/train_image_names'
    test_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/0/test_image_names'
    feature_save_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/0/model_features/'
    mapper_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/0/mapper'
    
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_128_1_10'
    model_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/1/Cora_32_10_1'
    train_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/1/train_image_names'
    test_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/1/test_image_names'
    feature_save_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/1/model_features/'
    mapper_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/1/mapper'
    
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_128_1_10'
    model_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/2/Cora_32_10_2'
    train_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/2/train_image_names'
    test_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/2/test_image_names'
    feature_save_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/2/model_features/'
    mapper_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/2/mapper' 
    
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_128_1_10'
    model_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/3/Cora_32_10_3'
    train_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/3/train_image_names'
    test_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/3/test_image_names'
    feature_save_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/3/model_features/'
    mapper_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/3/mapper'
    '''
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_128_1_10'
    model_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/4/Cora_32_10_4'
    train_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/4/train_image_names'
    test_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/4/test_image_names'
    feature_save_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/4/model_features/'
    mapper_path = '/home/anonymous/Paper2/idea5/ablation_node_classification/4/mapper'
    
    resize_size = 224
    ground_truths = []
    count = 0
    preds = []
    batch_size = 32
    shuffle_dataset = False
    num_workers = 16
    per_node_limit = 1000
    device = 'cuda'

    model = models.densenet121(pretrained=False)
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Linear(num_ftrs, dataset.num_classes)

    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])

    model = model.to(device)
    
    return_nodes = {
        "features": "feature_extractor"
    }
    model2 = create_feature_extractor(model, return_nodes=return_nodes)

    #model.eval()

    items = os.listdir(train_dataset_path)
    test_items = torch.load(test_path)
    train_items = torch.load(train_path)

    class CoraDataset(Dataset):
        def __init__(self, y, items, img_dir, transform1=None, transform2=None, target_transform=None):
            self.img_labels = y
            self.items = items
            self.img_dir = img_dir
            self.transform1 = transform1
            self.transform2 = transform2
            self.target_transform = target_transform

        def __len__(self):
            return len(self.img_labels)

        def __getitem__(self, idx):
            # print("Index: ", idx," ...")
            # img_path = os.path.join(self.img_dir, str(self.img_labels[idx].item())+".png")
            # image_number = int(self.items[idx].split('.')[0])
            img_path = os.path.join(self.img_dir, self.items[idx])

            try:
                image = read_image(img_path)
            except:
                print("Corrupt Image", img_path)
                return None
            label = self.img_labels[idx]
            if self.transform1:
                image = self.transform1(image)
                image = image.convert('RGB')
            if self.transform2:
                image = self.transform2(image)
            if self.target_transform:
                label = self.target_transform(label)
            # print("--------------------------------")
            return image, label, self.items[idx]

    def collate_fn(batch):
        batch = list(filter(lambda x: x is not None, batch))
        return torch.utils.data.dataloader.default_collate(batch)

    y_train = [data.y[int(i.split('.')[0].split('_')[0])].item() for i in train_items]

    train_set = CoraDataset(y=y_train, items=train_items, img_dir=train_dataset_path,
                            transform1=transforms.Compose(
                                [transforms.Resize((resize_size, resize_size)), transforms.ToPILImage()]),
                            transform2=transforms.Compose([transforms.ToTensor()]))
    train_loader = DataLoader(train_set, collate_fn=collate_fn, batch_size=batch_size, shuffle=shuffle_dataset, num_workers=num_workers)

    y_test = [data.y[int(i.split('.')[0].split('_')[0])].item() for i in test_items]
    test_set = CoraDataset(y=y_test, items=test_items, img_dir=train_dataset_path,
                           transform1=transforms.Compose(
                               [transforms.Resize((resize_size, resize_size)), transforms.ToPILImage()]),
                           transform2=transforms.Compose([transforms.ToTensor()]))
    test_loader = DataLoader(test_set, collate_fn=collate_fn, batch_size=batch_size, shuffle=shuffle_dataset, num_workers=num_workers)

    running_corrects = 0
    count = 0
    node_counter = torch.zeros(data.num_nodes).to(int).tolist()

    for inputs, labels, image in train_loader:
        print("Processing batch ",count)
        inputs = inputs.to(device)
        labels = labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        running_corrects += torch.sum(preds == labels.data)

        outputs = outputs.detach()
        extracted_feature = model2(inputs)['feature_extractor']
        out = F.relu(extracted_feature, inplace=True)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        extracted_feature = torch.flatten(out, 1).detach()

        i = 0
        for name in image:
            node = int(name.split('_')[0])
            if node_counter[node] > per_node_limit:
                continue
            if node_counter[node] == 0:
                torch.save(extracted_feature[i], feature_save_path + 'intermediate3/' + str(node) + '.pt')
                torch.save(outputs[i], feature_save_path + 'full2/' + str(node) + '.pt')
            else:
                feature_node = torch.load(feature_save_path + 'intermediate3/' + str(node) + '.pt')
                feature_node += extracted_feature[i]
                torch.save(feature_node, feature_save_path + 'intermediate3/' + str(node) + '.pt')

                feature_node = torch.load(feature_save_path + 'full2/' + str(node) + '.pt')
                #feature_node = torch.cat((feature_node, outputs[i]), dim=0)
                feature_node = feature_node + outputs[i]
                torch.save(feature_node, feature_save_path + 'full2/' + str(node) + '.pt')

            node_counter[node] +=1
            i += 1
        count +=1

    train_acc = running_corrects.double() / len(train_loader.dataset)
    #print("Train Accuracy: ",acc)

    count = 0
    running_corrects = 0
    for inputs, labels, image in test_loader:
        print("Processing testing batch ",count)
        inputs = inputs.to(device)
        labels = labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        running_corrects += torch.sum(preds == labels.data)

        outputs = outputs.detach()
        extracted_feature = model2(inputs)['feature_extractor']
        out = F.relu(extracted_feature, inplace=True)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        extracted_feature = torch.flatten(out, 1).detach()

        #nodes_test = list(set([int(i.split('_')[0]) for i in test_items]))
        i = 0
        for name in image:
            node = int(name.split('_')[0])
            if node_counter[node] > per_node_limit:
                continue
            if node_counter[node] == 0:
                neighbors = list(g.neighbors(node))
                # Sum the features of its neighbors
                available_nodes = []
                for n in neighbors:
                    if node_counter[n] > 0:
                        available_nodes.append(n)
                if (len(available_nodes)) > 0:
                    flag = 0
                    for n in available_nodes:
                        feature_neighbor = torch.load(feature_save_path + 'intermediate3/' + str(n) + '.pt')
                        feature_neighbor2 = torch.load(feature_save_path + 'full2/' + str(n) + '.pt')
                        if flag == 0:
                            feature_node = feature_neighbor
                            feature_node2 = feature_neighbor2
                            flag = 1
                        else:
                            feature_node += feature_neighbor
                            feature_node2 += feature_neighbor2
                            #feature_node2 = torch.cat((feature_node, feature_neighbor2), dim=0)

                    torch.save(feature_node, feature_save_path + 'intermediate3/' + str(node) + '.pt')
                    torch.save(feature_node2, feature_save_path + 'full2/' + str(node) + '.pt')
                    node_counter[node] = -1
                else:
                    torch.save(extracted_feature[i], feature_save_path + 'intermediate3/' + str(node) + '.pt')
                    torch.save(outputs[i], feature_save_path + 'full2/' + str(node) + '.pt')

            else:
                if node_counter[node] > 0:
                    feature_node = torch.load(feature_save_path + 'intermediate3/' + str(node) + '.pt')
                    feature_node += extracted_feature[i]
                    torch.save(feature_node, feature_save_path + 'intermediate3/' + str(node) + '.pt')

                    feature_node = torch.load(feature_save_path + 'full2/' + str(node) + '.pt')
                    #feature_node = torch.cat((feature_node, outputs[i]), dim=0)
                    feature_node = feature_node + outputs[i]
                    torch.save(feature_node, feature_save_path + 'full2/' + str(node) + '.pt')

            if node_counter[node] != -1:
                node_counter[node] +=1
            i += 1
        count+=1

    test_acc = running_corrects.double() / len(test_loader.dataset)
    print("Train accuracy: {}, Test Accuracy: {}".format(train_acc, test_acc))
    
    if not os.path.exists(feature_save_path + 'mapped_intermediate3/'):
        os.makedirs(feature_save_path + 'mapped_intermediate3/')
    if not os.path.exists(feature_save_path + 'mapped_full2/'):
        os.makedirs(feature_save_path + 'mapped_full2/')
    mapper = torch.load(mapper_path)
    for item in os.listdir(feature_save_path + 'intermediate3/'):
        node = int(item.split('.')[0])
        mapped_node = mapper[node]
        f = torch.load(feature_save_path + 'intermediate3/' + item)
        torch.save(f, feature_save_path + 'mapped_intermediate3/' + str(mapped_node) + '.pt')
        print("Mapping node {} to {}".format(node, mapped_node))
if __name__ == "__main__":
    main()

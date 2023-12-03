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
    #dataset = GitHub(root='/home/anonymous/Paper2/data/Github', transform=NormalizeFeatures())
    dataset = Amazon(root='/home/anonymous/Paper2/data/Amazon', name= 'Photo', transform=NormalizeFeatures())
    #dataset = Amazon(root='/home/anonymous/Paper2/data/Amazon', name= 'Computers', transform=NormalizeFeatures())
    #dataset = Planetoid(root='/home/anonymous/Paper2/data/Planetoid', name= 'Cora', transform=NormalizeFeatures())
    #dataset = Planetoid(root='/home/anonymous/Paper2/data/Planetoid', name= 'PubMed', transform=NormalizeFeatures())
    #dataset = Twitch(root='/home/anonymous/Paper2/data/Twitch', name= 'PT', transform=NormalizeFeatures())
    #dataset = Flickr(root='/home/anonymous/Paper2/data/Flickr', transform=NormalizeFeatures())
    data = dataset[0]
    #dataset = Twitch(root='/home/anonymous/Paper2/data/Twitch', name= 'PT', transform=NormalizeFeatures())
    g = to_networkx(data)
    #train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Twitch/PT/PT_32_1_5/'
    #model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/PT_densenet_16_60_34'
    #test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/PT_densenet_16_60_34'
    '''
    train_dataset_path = '/home/paper2/idea5/generated_data/nx_graphs/Photo/Photo_32_1_2'
    model_path = '/home/paper2/idea5/generated_data/model_checkpoints/Photo_densenet_16_50_15'
    test_path = '/home/paper2/idea5/generated_data/test_masks/Photo_densenet_16_50_20'
    feature_save_path = '/home/paper2/idea5/node_features/new/Photo_densenet_16_50_15/'
    
    train_dataset_path = '/home/paper2/idea5/generated_data/nx_graphs/CiteSeer/CiteSeer_128_1_10'
    model_path = '/home/paper2/idea5/generated_data/model_checkpoints/CiteSeer_densenet_8_100_13'
    test_path = '/home/paper2/idea5/generated_data/test_masks/CiteSeer_densenet_16_50_19'
    feature_save_path = '/home/paper2/idea5/node_features/new/CiteSeer_densenet_8_100_13_2/'
    
    train_dataset_path = '/home/paper2/idea5/generated_data/nx_graphs/Twitch/ES/ES_32_1_5'
    model_path = '/home/paper2/idea5/generated_data/model_checkpoints/ES_densenet_16_60_30'
    test_path = '/home/paper2/idea5/generated_data/test_masks/ES_densenet_16_60_30'
    feature_save_path = '/home/paper2/idea5/node_features/new/ES_densenet_16_60_30/'
    
    train_dataset_path = '/home/paper2/idea5/generated_data/nx_graphs/Twitch/FR/FR_32_1_5'
    model_path = '/home/paper2/idea5/generated_data/model_checkpoints/FR_densenet_16_60_33'
    test_path = '/home/paper2/idea5/generated_data/test_masks/FR_densenet_16_60_33'
    feature_save_path = '/home/paper2/idea5/node_features/new/FR_densenet_16_60_33/'
    
    train_dataset_path = '/home/paper2/idea5/generated_data/nx_graphs/PubMed/PubMed_32_1_5'
    model_path = '/home/paper2/idea5/generated_data/model_checkpoints/PubMed_densenet_16_50_14'
    test_path = '/home/paper2/idea5/generated_data/test_masks/PubMed_densenet_16_50_21'
    feature_save_path = '/home/paper2/idea5/node_features/new/PubMed_densenet_16_50_14/'
    
    train_dataset_path = '/home/paper2/idea5/generated_data/nx_graphs/Twitch/PT/PT_32_1_5'
    model_path = '/home/paper2/idea5/generated_data/model_checkpoints/PT_densenet_16_60_34'
    test_path = '/home/paper2/idea5/generated_data/test_masks/PT_densenet_16_60_34'
    feature_save_path = '/home/paper2/idea5/node_features/new/PT_densenet_16_60_34/'
    
    train_dataset_path = '/home/paper2/idea5/generated_data/nx_graphs/GitHub/GitHub_64_1_3'
    model_path = '/home/paper2/idea5/generated_data/model_checkpoints/GitHub_densenet_16_50_31'
    test_path = '/home/paper2/idea5/generated_data/test_masks/GitHub_densenet_16_50_31'
    feature_save_path = '/home/paper2/idea5/node_features/new/GitHub_densenet_16_50_31/'
    
    train_dataset_path = '/home/paper2/idea5/generated_data/nx_graphs/Cora/Cora_128_1_10'
    model_path = '/home/paper2/idea5/generated_data/model_checkpoints/Cora_densenet_32_60_34'
    test_path = '/home/paper2/idea5/generated_data/test_masks/Cora_densenet_32_60_34'
    feature_save_path = '/home/paper2/idea5/node_features/new/Cora_densenet_32_60_34/'
    
    train_dataset_path = '/home/paper2/idea5/generated_data/nx_graphs/Cora/Cora_128_1_10'
    model_path = '/home/paper2/idea5/generated_data/model_checkpoints/Cora_densenet_32_70_40'
    test_path = '/home/paper2/idea5/generated_data/test_masks/Cora_densenet_32_70_40'
    feature_save_path = '/home/paper2/idea5/node_features/new/Cora_densenet_32_70_40/'
    
    train_dataset_path = '/home/paper2/idea5/generated_data/nx_graphs/Computers/Computers_32_1_4'
    model_path = '/home/paper2/idea5/generated_data/model_checkpoints/Computers_densenet_32_60_39'
    test_path = '/home/paper2/idea5/generated_data/test_masks/Computers_densenet_32_60_39'
    feature_save_path = '/home/paper2/idea5/node_features/new/Computers_densenet_32_60_39/'
    
    train_dataset_path = '/home/paper2/idea5/generated_data/nx_graphs/PubMed/PubMed_32_1_5'
    model_path = '/home/paper2/idea5/generated_data/model_checkpoints/PubMed_densenet_16_50_14'
    test_path = '/home/paper2/idea5/generated_data/test_masks/PubMed_densenet_16_50_21'
    feature_save_path = '/home/paper2/idea5/node_features/new/PubMed_densenet_16_50_14_2/'

    train_dataset_path = '/home/paper2/idea5/generated_data/nx_graphs/Flickr/Flickr_64_1_2'
    model_path = '/home/paper2/idea5/generated_data/model_checkpoints/Flickr_densenet_32_90_38'
    test_path = '/home/paper2/idea5/generated_data/test_masks/Flickr_densenet_32_90_38'
    feature_save_path = '/home/paper2/idea5/node_features/new/Flickr_densenet_32_90_38/'
    
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_16_1_10'
    model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/Cora_densenet_32_70_46'
    test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/Cora_densenet_32_70_46'
    feature_save_path = '/home/anonymous/Paper2/idea5/node_features/new/Cora_densenet_32_70_46/'
    
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_128_1_10'
    model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/Cora_densenet_32_70_44'
    test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/Cora_densenet_32_70_44'
    feature_save_path = '/home/anonymous/Paper2/idea5/node_features/new/Cora_densenet_32_70_44/'
    
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/PubMed/PubMed_32_1_5'
    model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/full/PubMed_densenet_32_50_58'
    test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/PubMed_densenet_16_50_21'
    feature_save_path = '/home/anonymous/Paper2/idea5/node_features/new/PubMed_densenet_32_50_58_trial/'
    
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_16_1_10'
    model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/Cora_densenet_32_60_37'
    test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/Cora_densenet_32_60_37'
    feature_save_path = '/home/anonymous/Paper2/idea5/node_features/new/Cora_densenet_32_60_37/'
    
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_64_1_10'
    model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/Cora_densenet_32_70_59'
    test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/Cora_densenet_32_70_59'
    feature_save_path = '/home/anonymous/Paper2/idea5/node_features/new/Cora_densenet_32_70_59/'
    
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_32_1_10'
    model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/Cora_densenet_32_70_60'
    test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/Cora_densenet_32_70_60'
    feature_save_path = '/home/anonymous/Paper2/idea5/node_features/new/Cora_densenet_32_70_60/'
    
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_32_1_10'
    model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/Cora_densenet_32_70_62'
    test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/Cora_densenet_32_70_62'
    feature_save_path = '/home/anonymous/Paper2/idea5/node_features/new/Cora_densenet_32_70_62/'

    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_64_1_10'
    model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/Cora_densenet_32_70_61'
    test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/Cora_densenet_32_70_61'
    feature_save_path = '/home/anonymous/Paper2/idea5/node_features/new/Cora_densenet_32_70_61/'

    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_16_1_10'
    model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/Cora_densenet_32_70_63'
    test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/Cora_densenet_32_70_63'
    feature_save_path = '/home/anonymous/Paper2/idea5/node_features/new/Cora_densenet_32_70_63/'

    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Cora/Cora_128_1_10'
    model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/Cora_densenet_32_70_64'
    test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/Cora_densenet_32_70_64'
    feature_save_path = '/home/anonymous/Paper2/idea5/node_features/new/Cora_densenet_32_70_64/'
    
    
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/PubMed/PubMed_16_1_2'
    model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/full/PubMed_densenet_32_70_65'
    test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/PubMed_densenet_32_70_65'
    feature_save_path = '/home/anonymous/Paper2/idea5/node_features/new/PubMed_densenet_32_70_65/'

    
    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/PubMed/PubMed_16_1_2'
    model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/full/PubMed_densenet_32_70_65'
    test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/PubMed_densenet_32_70_65_balanced'
    feature_save_path = '/home/anonymous/Paper2/idea5/node_features/new/PubMed_densenet_32_70_65/'
    '''

    train_dataset_path = '/home/anonymous/Paper2/idea5/generated_data/nx_graphs/Photo/Photo_32_1_2'
    model_path = '/home/anonymous/Paper2/idea5/generated_data/model_checkpoints/full/Photo_densenet_32_60_51'
    test_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/Photo_densenet_16_50_20'
    feature_save_path = '/home/anonymous/Paper2/idea5/node_features/new/Photo_densenet_32_60_51_Photo_densenet_16_50_20/'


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

    train_items = []
    for image_name in items:
        if image_name not in test_items:
            train_items.append(image_name)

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

    acc = running_corrects.double() / len(train_loader.dataset)
    #print("Train Accuracy: ",acc)
    train_acc = acc
    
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

    acc = running_corrects.double() / len(test_loader.dataset)
    print("Train Accuracy: {} Test Accuracy: {}".format(train_acc,acc))

if __name__ == "__main__":
    main()

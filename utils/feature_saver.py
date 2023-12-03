import torch
from torchvision import datasets, models, transforms
from torch_geometric.datasets import Planetoid, PPI, NELL, Amazon, Reddit
from torch_geometric.transforms import NormalizeFeatures
import torch.nn as nn
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.io import read_image

from torch_geometric.nn import SAGEConv, to_hetero, GCNConv, GraphConv, GATConv, ResGatedGraphConv, GATv2Conv, TransformerConv, MFConv, SplineConv, GENConv, GINConv, GeneralConv, FiLMConv

import torch.nn.functional as F

# from tqdm import tqdm
import os
from functools import partial
import sys

def save_features(train_path, model, feature_size, feature_save_path, per_node_limit, num_nodes, size=224, channels=3, layer_name='feature_extractor',flag=0):

    files_train = os.listdir(train_path)
    prediction = []
    ground = []
    resize_size = size

    transform1=transforms.Compose([transforms.Resize((resize_size, resize_size)), transforms.ToPILImage()])
    transform2=transforms.Compose([transforms.ToTensor()])

    # per_node_limit = 2
    node_counter = torch.zeros(num_nodes).to(int).tolist()
    for item in files_train:
        node = int(item.split('_')[0])
        node_counter[node] += 1
        if node_counter[node] > per_node_limit:
            continue
        img_path = train_path + item
        image = read_image(img_path)
        image = transform1(image)
        image = image.convert('RGB')
        image = transform2(image)

        imageBatch = torch.Tensor(size=(1,channels,size,size))
        imageBatch[0] = image

        # extracted_feature = model(imageBatch)[layer_name].flatten().detach() # reshape(1,feature_size).detach()
        extracted_feature = model(imageBatch).flatten().detach()
        # print(extracted_feature.shape)
        # return

        if flag == 0:
            print("Feature shape of model output: ",extracted_feature.shape)
            flag = 1
        if node_counter[node] == 1:
            # Save feature
            torch.save(extracted_feature, feature_save_path + str(node) + '.pt')
        else:
            feature_node = torch.load(feature_save_path + str(node) + '.pt')
            # feature_node += extracted_feature
            feature_node = torch.cat((feature_node, extracted_feature), dim=0)
            torch.save(feature_node, feature_save_path + str(node) + '.pt')

            del feature_node

        del extracted_feature
        del imageBatch
        del image

        # pred = torch.argmax(model(imageBatch)).item()

        # prediction.append(pred)
        # ground.append(data.y[node])
def main():
    train_dataset_path = sys.argv[1]
    feature_save_path = sys.argv[2]
    model_path = sys.argv[3]
    num_nodes = int(sys.argv[4])
    num_classes = int(sys.argv[5])
    unique_identifier = sys.argv[6]

    model = models.densenet121(pretrained=False)
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Linear(num_ftrs, num_classes)

    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    '''
    return_nodes = {
        "features": "feature_extractor"
    }
    model2 = create_feature_extractor(model, return_nodes=return_nodes)
    '''
    model_name = model_path.split('/')[-1]
    feature_save_path = feature_save_path + model_name + '_' + unique_identifier + '/'
    print('Features will be saved in path: ',feature_save_path)
    if not os.path.exists(feature_save_path):
        os.makedirs(feature_save_path)

    save_features(train_dataset_path, model, 1024, feature_save_path, 1000, num_nodes, size=224, channels=3, layer_name='classifier')
if __name__ == "__main__":
    main()

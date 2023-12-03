# ---------------------------Import statements---------------------------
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

import sys
import argparse
import optparse

import random

import warnings

# import splitfolders


warnings.filterwarnings("ignore")


# ---------------------------Set the parameters to be used for training---------------------------
def set_parameter_requires_grad(model, feature_extracting):
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False


# ---------------------------MODELS---------------------------
def initialize_model(model_name, num_classes, feature_extract, use_pretrained=True):
    """
    :param model_name: str - Name of the model to be selected
    :param num_classes: int - Number of classes in the dataset
    :param feature_extract: Boolean - Whether to fully train or extract features
    :param use_pretrained: Boolean - Whether to use pretrained weights or not
    :return:
    """

    model_ft = None
    input_size = 0

    if model_name == "resnet":
        """ Resnet18
        """
        model_ft = models.resnet18(pretrained=use_pretrained)
        set_parameter_requires_grad(model_ft, feature_extract)
        num_ftrs = model_ft.fc.in_features
        model_ft.fc = nn.Linear(num_ftrs, num_classes)
        input_size = 224

    elif model_name == 'resnet152':
        """ Resnet152
        """
        model_ft = models.resnet152(pretrained=use_pretrained)
        set_parameter_requires_grad(model_ft, feature_extract)
        num_ftrs = model_ft.fc.in_features
        model_ft.fc = nn.Linear(num_ftrs, num_classes)
        input_size = 224

    elif model_name == "alexnet":
        """ Alexnet
        """
        model_ft = models.alexnet(pretrained=use_pretrained)
        set_parameter_requires_grad(model_ft, feature_extract)
        num_ftrs = model_ft.classifier[6].in_features
        model_ft.classifier[6] = nn.Linear(num_ftrs, num_classes)
        input_size = 224

    elif model_name == "vgg":
        """ VGG11_bn
        """
        model_ft = models.vgg11_bn(pretrained=use_pretrained)
        set_parameter_requires_grad(model_ft, feature_extract)
        num_ftrs = model_ft.classifier[6].in_features
        model_ft.classifier[6] = nn.Linear(num_ftrs, num_classes)
        input_size = 224

    elif model_name == "squeezenet":
        """ Squeezenet
        """
        model_ft = models.squeezenet1_0(pretrained=use_pretrained)
        set_parameter_requires_grad(model_ft, feature_extract)
        model_ft.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=(1, 1), stride=(1, 1))
        model_ft.num_classes = num_classes
        input_size = 224

    elif model_name == "densenet":
        """ Densenet
        """
        model_ft = models.densenet121(pretrained=use_pretrained)
        set_parameter_requires_grad(model_ft, feature_extract)
        num_ftrs = model_ft.classifier.in_features
        model_ft.classifier = nn.Linear(num_ftrs, num_classes)
        input_size = 224

    elif model_name == "inception":
        """ Inception v3
        Be careful, expects (299,299) sized images and has auxiliary output
        """
        model_ft = models.inception_v3(pretrained=use_pretrained)
        set_parameter_requires_grad(model_ft, feature_extract)
        # Handle the auxilary net
        num_ftrs = model_ft.AuxLogits.fc.in_features
        model_ft.AuxLogits.fc = nn.Linear(num_ftrs, num_classes)
        # Handle the primary net
        num_ftrs = model_ft.fc.in_features
        model_ft.fc = nn.Linear(num_ftrs, num_classes)
        input_size = 299

    else:
        print("Invalid model name, exiting...")
        exit()

    return model_ft, input_size


# ---------------------------Model Train---------------------------
def train_model(model, model_path, dataloaders, combined, criterion, optimizer, device, num_epochs=25, is_inception=False):
    since = time.time()

    val_acc_history = []

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    optimizer_state = copy.deepcopy(optimizer.state_dict())
    epoch_loss_info = 0
    epoch_acc_info = 0
    epoch_info = 0

    for epoch in range(num_epochs):
        print('Epoch {}/{}'.format(epoch, num_epochs - 1))
        print('-' * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train' or combined == True:
                model.train()  # Set model to training mode
            else:
                model.eval()  # Set model to evaluate mode

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data.
            for inputs, labels in dataloaders[phase]:
                #print('phase 1 done')
                inputs = inputs.to(device)
                labels = labels.to(device)

                # zero the parameter gradients
                optimizer.zero_grad()

                # forward
                # track history if only in train
                with torch.set_grad_enabled(phase == 'train' or combined == True):
                    # Get model outputs and calculate loss
                    # Special case for inception because in training it has an auxiliary output. In train
                    #   mode we calculate the loss by summing the final output and the auxiliary output
                    #   but in testing we only consider the final output.
                    if is_inception and (phase == 'train' or combined == True):
                        # From https://discuss.pytorch.org/t/how-to-optimize-inception-model-with-auxiliary-classifiers/7958
                        outputs, aux_outputs = model(inputs)
                        loss1 = criterion(outputs, labels)
                        loss2 = criterion(aux_outputs, labels)
                        loss = loss1 + 0.4 * loss2
                    else:
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)

                    _, preds = torch.max(outputs, 1)
                    # print("Ground: ", pred)
                    # print("Predic: ", labels)

                    # backward + optimize only if in training phase
                    if phase == 'train' or combined == True:
                        loss.backward()
                        optimizer.step()

                # statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

            print('{} Loss: {:.4f} Acc: {:.4f}'.format(phase, epoch_loss, epoch_acc))

            # deep copy the model
            if phase == 'val' : # and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                optimizer_state = copy.deepcopy(optimizer.state_dict())
                epoch_loss_info = epoch_loss
                epoch_acc_info = epoch_acc
                epoch_info = epoch
            if phase == 'val':
                val_acc_history.append(epoch_acc)

        print()

    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    print('Best val Acc: {:4f}'.format(best_acc))
    # Save the model
    torch.save({'epoch': epoch_info, 'epoch_loss': epoch_loss_info, 'epoch_acc': epoch_acc_info,
                'model_state_dict': best_model_wts, 'optimizer_state_dict': optimizer_state}, model_path)
    # load best model weights
    model.load_state_dict(best_model_wts)
    return model, val_acc_history


def main():
    base_path = '/home/anonymous/Paper2/idea5/generated_data/data/'
    test_mask_path = '/home/anonymous/Paper2/idea5/generated_data/test_masks/'
    test_percentage = 0.2
    # Instantiate the parser
    # parser = argparse.ArgumentParser(description='Optional app description')
    parser = optparse.OptionParser()

    parser.add_option('-b', '--batch', type=int,
                      action="store", dest="batch",
                      help="batch size", default=16)
    parser.add_option('-r', '--resize', type=int,
                      action="store", dest="resize",
                      help="Will resize the image to a square image of given dimension", default=224)
    parser.add_option('-s', '--shuffle',
                      action="store_true", dest="shuffle",
                      help="Shuffle the image in both the train and the test datasets", default=True)
    parser.add_option('-n', '--noshuffle',
                      action="store_false", dest="shuffle",
                      help="Shuffle the image in both the train and the test datasets")
    parser.add_option('-m', '--model', type=str,
                      action="store", dest="model",
                      help="Model Name", default='vgg')
    parser.add_option('-e', '--epochs', type=int,
                      action="store", dest="epochs",
                      help="Number of epochs", default=10)
    parser.add_option('-i', '--identifier', type=int,
                      action="store", dest="identifier",
                      help="Unique Identifier for Model checkpoint", default=10)
    parser.add_option('-p', '--train', type=str,
                      action="store", dest="trainpath",
                      help="Path to the train dataset", default='/home/paper2/tsne_idea/train_cora2/')
    parser.add_option('-v', '--test', type=str,
                      action="store", dest="testpath",
                      help="Path to the validation dataset", default='/home/paper2/tsne_idea/test_cora2/')
    parser.add_option('-w', '--workers', type=int,
                      action="store", dest="workers",
                      help="Number of workers", default=4)
    parser.add_option('-c', '--combined', type=str,
                      action="store", dest="combined",
                      help="Should we use both train and test for training", default='False')
    parser.add_option('-d', '--dataset', type=str,
                      action="store", dest="dataset",
                      help="Dataset to be used", default='Cora')
    parser.add_option('-f', '--model_checkpoint', type=str,
                      action="store", dest="model_checkpoint_path",
                      help="Path to the model checkpoint", default='/home/paper2/idea5/generated_data/model_checkpoints/')
    parser.add_option('-t', '--test_nodes', type=str,
                      action="store", dest="test_nodes",
                      help="Path to the test nodes", default='Null')
    options, args = parser.parse_args()

    print("PyTorch Version: ", torch.__version__)
    print("Torchvision Version: ", torchvision.__version__)
    # ------------------------------------------------Graph Dataset------------------------------------------------
    '''
    PLEASE NOTE: THIS WILL ONLY WORK IF THE NODE NUMBERS START FROM 0 AND ARE CONTIGUOUS
    '''
    data = []
    if (options.dataset == 'Cora' or options.dataset == 'CiteSeer' or options.dataset == 'PubMed'):
        dataset_g = Planetoid(root=base_path + 'Planetoid', name=options.dataset, transform=NormalizeFeatures())
        data = dataset_g[0]
    elif (options.dataset == 'Computers' or options.dataset == 'Photo'):
        dataset_g = Amazon(root=base_path + 'Amazon', name=options.dataset, transform=NormalizeFeatures())
        data = dataset_g[0]
    elif options.dataset == 'Reddit':
        dataset_g = Reddit(root=base_path + 'Reddit', transform=NormalizeFeatures())
        data = dataset_g[0]
    elif options.dataset == 'Flickr':
        dataset_g = Flickr(root=base_path + 'Flickr', transform=NormalizeFeatures())
        data = dataset_g[0]
    elif options.dataset == 'GitHub':
        dataset_g = GitHub(root=base_path + 'GitHub', transform=NormalizeFeatures())
        data = dataset_g[0]
    elif options.dataset in ['DE', 'EN', 'ES', 'FR', 'PT', 'RU']:
        dataset_g = Twitch(root=base_path + 'Twitch', name=options.dataset, transform=NormalizeFeatures())
        data = dataset_g[0]
    elif options.dataset == 'Actor':
        dataset_g = Actor(root=base_path + 'Actor', transform=NormalizeFeatures())
        data = dataset_g[0]
    else:
        print("Wrong dataset name. Please load from some graph format.")
        return

    # ------------------------------------------------Hyperparameters------------------------------------------------
    resize_size = options.resize  # 224
    batch_size = options.batch  # 16
    validation_split = .2
    shuffle_dataset = options.shuffle  # True
    random_seed = 42
    model_name = options.model  # "resnet50"  # Models to choose from [resnet, alexnet, vgg, squeezenet, densenet, inception]
    num_classes = dataset_g.num_classes  # Number of classes in the dataset
    num_epochs = options.epochs  # 15  # Number of epochs to train for
    identifier = options.identifier

    combined = False
    if options.combined == 'True':
        combined = True

    '''
    Flag for feature extracting. When False, we finetune the whole model,
    when True we only update the reshaped layer params
    '''
    feature_extract = False

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------Path Variables------------------------------------------------
    path_train = options.trainpath
    path_test = options.testpath
    print("Train path: ", path_train)
    print("Test path: ", path_test)
        # ------------------------------------------------DataLoader------------------------------------------------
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
            return image, label

    def collate_fn(batch):
        batch = list(filter(lambda x: x is not None, batch))
        return torch.utils.data.dataloader.default_collate(batch)

    train_items = os.listdir(path_train)  # Load items in the train folder
    test_items = os.listdir(path_test)  # Load items in the test folder
    #-------------------------------------------------------------------------------------
    if options.trainpath == options.testpath:
        # This part is only required if train and test folders are the same
        # Skip a few nodes for testing - 20% testing
        print("Found train_path == test_path")
        nodes_all = torch.arange(len(data.x)).tolist()
        nodes_test = []
        if options.combined == 'True':
            print("Training on all images")
            nodes_test = []
        elif hasattr(data, 'test_mask') and options.test_nodes == 'mask':
            print("Mask Present")
            nodes_test = [i for i in nodes_all if data.test_mask[i] == True]
        elif options.test_nodes == 'Null':
            nodes_test = random.sample(nodes_all, int(test_percentage * len(data.x)))
        else:
            print("Test mask present at: ",options.test_nodes)
            nodes_test = torch.load(options.test_nodes)
            nodes_test = list(set([int(i.split('.')[0].split('_')[0]) for i in nodes_test]))

        print("{} nodes are used for testing.".format(len(nodes_test)))
        for i in nodes_test:
            nodes_all[i] = -1 # Stores -1 in the test node indexes

        train_items = [i for i in train_items if nodes_all[int(i.split('.')[0].split('_')[0])] > -1]
        if options.combined == 'True':
            test_items = train_items
        else:
            test_items = [i for i in test_items if nodes_all[int(i.split('.')[0].split('_')[0])] == -1]
    if options.combined != 'True':
        print("Keeping aside ", test_percentage * 100, " nodes for testing")
        # Save nodes test
        if not os.path.exists(test_mask_path):
            os.makedirs(test_mask_path)
        torch.save(test_items, test_mask_path + options.dataset + '_' + str(model_name) + '_' + str(batch_size) + '_' + str(num_epochs) + '_' + str(identifier))
        print('Test mask saved at: ', test_mask_path + options.dataset + '_' + str(model_name) + '_' + str(batch_size) + '_' + str(num_epochs) + '_' + str(identifier))

    y_train = [data.y[int(i.split('.')[0].split('_')[0])].item() for i in train_items]
    y_test = [data.y[int(i.split('.')[0].split('_')[0])].item() for i in test_items]
    #-------------------------------------------------------------------------------------
    train_set = CoraDataset(y=y_train, items=train_items, img_dir=path_train,
                            transform1=transforms.Compose(
                                [transforms.Resize((resize_size, resize_size)), transforms.ToPILImage()]),
                            transform2=transforms.Compose([transforms.ToTensor()]))
    train_loader = DataLoader(train_set, collate_fn=collate_fn, batch_size=batch_size, shuffle=shuffle_dataset, num_workers=options.workers)

    test_set = CoraDataset(y=y_test, items=test_items, img_dir=path_test,
                           transform1=transforms.Compose(
                               [transforms.Resize((resize_size, resize_size)), transforms.ToPILImage()]),
                           transform2=transforms.Compose([transforms.ToTensor()]))

    test_loader = DataLoader(test_set, collate_fn=collate_fn, batch_size=batch_size, shuffle=shuffle_dataset, num_workers=options.workers)
    dataloaders_dict = {'train': train_loader, 'val': test_loader}

    # Initialize the model for this run
    model_ft, input_size = initialize_model(model_name, num_classes, feature_extract=False, use_pretrained=False)
    model_ft = model_ft.to(device)
    # Select which features to learn
    params_to_update = model_ft.parameters()
    # print("Params to learn:")
    if feature_extract:
        params_to_update = []
        for name, param in model_ft.named_parameters():
            if param.requires_grad == True:
                params_to_update.append(param)
                #print("\t", name)
    else:
        for name, param in model_ft.named_parameters():
            if param.requires_grad == True:
                k = 1 # dummy line
                #print("\t", name)

    # We update only those parameters that need update
    # optimizer_ft = optim.SGD(params_to_update, lr=0.001, momentum=0.9)
    optimizer_ft = optim.Adam(params_to_update, lr=0.001)

    # Print the model we just instantiated
    #print(model_ft)
    # Loss type
    criterion = nn.CrossEntropyLoss()

    # Train and evaluate
    if not os.path.exists(options.model_checkpoint_path): # For docker
        os.makedirs(options.model_checkpoint_path)
    model_path = options.model_checkpoint_path + options.dataset + '_' + str(model_name) + '_' + str(batch_size) + '_' + str(num_epochs) + '_' + str(identifier)
    model_ft, hist = train_model(model_ft, model_path, dataloaders_dict, combined, criterion, optimizer_ft, device, num_epochs=num_epochs,
                                 is_inception=(model_name == "inception"))
    print("Best Model Checkpoint saved at {}".format(model_path))
if __name__ == "__main__":
    main()



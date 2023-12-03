# Add dependencies
import sys

import random

import numpy as np

import networkx as nx
from sklearn.manifold import TSNE
#from MulticoreTSNE import MulticoreTSNE as TSNE
from cuml.manifold import TSNE as TSNE2

from torch_geometric.nn.models.node2vec import Node2Vec
import torch

import matplotlib.pyplot as plt
import seaborn as sns

import os

from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import torch

from torch_geometric.nn.models.node2vec import Node2Vec
from torch_geometric.datasets import Planetoid

from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from torch_geometric.utils import to_networkx, from_networkx

from sklearn.preprocessing import normalize



# Function
class Jobs:
    def __init__(self):
        print("Initializing Job Pool")
    def job1(self, skip=0, no=4, size=16, per_node=100):

        datasetG = Planetoid(root='/home/paper2/data/Planetoid', name='Cora', transform=NormalizeFeatures())
        data = datasetG[0]  # Get the first graph object.
        print("Stage 1")
        g = to_networkx(data, to_undirected=True)

        rw = torch.load('/home/paper2/trial/cora_walk.pt') # Cora Random Walk


        # Parameters
        depth = 2
        breadth = 8
        nodes = g.number_of_nodes()
        #size = 16       # Random Walk size
        channels = 1    # Not used in this case
        #per_node = 100
        #-----------Graphs Save Path-------------------
        save_path = '/home/paper2/tsne_idea/Cora/save_graphs_' + str(size) + '_' + str(per_node) + '_' + str(no) + '/'
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        print("Stage 2")

        if skip == 0:
            print("Stage 3")
            # Create a subgraph out of the traversed nodes
            subgraphs_per_node = []
            subgraphs_node_index = []
            counter = 0
            for node in g.nodes():
                for looper in range(per_node):
                    node_pool = []
                    for i in range(size): # extract say n subgraphs for a node
                        for j in range(size):
                            node_pool.append(int(rw[node][0][i][j]))
                    node_pool = set(node_pool)
                    if len(node_pool) == 1:
                        if list(node_pool)[0] == node:
                            node_pool.add(random.sample(g.nodes(), 1)[0])
                        else:
                            node_pool.add(node)
                    graph = nx.subgraph(g, node_pool)
                    # subgraphs_per_node.append(graph)
                    nx.write_gexf(graph, save_path+str(node)+"_"+str(counter)+ ".gexf")
                    counter += 1
                    # subgraphs_node_index.append(node)
            print("--------Graphs Saved---------")
            print("Total subgraphs created = ",counter)
        else:
            print("Stage 3 skipped")
        print("Stage 4")
        path = '/home/paper2/tsne_idea/cora_rw' + str(size) + '_' + str(per_node) + '_' + 'f' + str(no) + '/' # TSNE save path
        nodes = list(g.nodes())
        node = 0
        isolated_node_counter = 0

        
        for c in os.listdir(save_path):
            graph = nx.read_gexf(save_path+c) # subgraphs_per_node[c]
            #------Relabel nodes---------
            map = dict(zip(graph.nodes(), np.arange(len(graph.nodes()))))
            graph = nx.relabel_nodes(graph, map)
            label = c.split("_")[0]
            if(graph.number_of_nodes() < 2):
                isolated_node_counter += 1
            else:
                if graph.number_of_nodes() <= 3:
                    p  = 1
                else:
                    p = 3
                image_counter = 0
                new_path = path + label + "/"
                #print("Stage 4.1")
                if not os.path.exists(new_path):
                    os.makedirs(new_path)
                    print("Working on node {}".format(label))
                '''
                else:
                    node += 1
                    continue
                '''
                '''Calculate some graph features'''
                A = np.array(nx.adjacency_matrix(graph).todense())
                f1 = nx.clustering(graph)
                f2 = nx.degree_centrality(graph)
                f3 = nx.closeness_centrality(graph)
                f4 = nx.betweenness_centrality(graph)
                try:
                    f5 = nx.eigenvector_centrality(graph)
                except nx.exception.PowerIterationFailedConvergence:
                    f5 = f4
                print("Done1")

                f6 = nx.average_neighbor_degree(graph)
                #f7 = nx.average_degree_connectivity(graph)
                f7 = nx.degree(graph)
                f8 = nx.harmonic_centrality(graph)
                # m1 = nx.degree_mixing_matrix(graph) # matrix
                m2 = nx.laplacian_matrix(graph).todense()
                print("Done2")

                for i in range(A.shape[0]):
                    for j in range(A.shape[1]):
                        if A[i][j] == 1 or j == int(label):
                            A[i][j] = f1[j] + f2[j] + f3[j] + f4[j] + f5[j] + f6[j] + f7[j] + f8[j]
                #Add matrices
                A = A + m2
                # Normalize
                A = np.asmatrix(normalize(np.asarray(A), axis=0, norm='l1'))
                print("Done3")
                #X_embedded = TSNE(n_components=2, perplexity=p).fit_transform(A)
                if not np.any(A):
                    print("ALL Zero encountered on node {}".format(label))
                    X_embedded = TSNE(n_components=2, perplexity=p).fit_transform(A)
                else:
                    #X_embedded = TSNE(n_components=2, perplexity=p, n_jobs=4).fit_transform(A)
                    X_embedded = TSNE2(n_components = 2, method = 'fft', perplexity=p, random_state=23, verbose=0).fit_transform(A)
                print("Done4")
                plt.figure(figsize=(16,10))
                scatter_plot = sns.scatterplot(x=X_embedded[:,0], y=X_embedded[:,1], s=100)
                fig = scatter_plot.get_figure()
                #fig.savefig(new_path + str(node))
                fig.savefig(new_path + label + "_" + str(node), bbox_inches = 'tight')
                plt.close(fig)  # Save plot
                node += 1
        print("Done :)")

    def job2(self):
        print('job2')





# Main
def main():
    job = sys.argv[1]
    skip = sys.argv[2]
    no = sys.argv[3]
    size = sys.argv[4]
    per_node = sys.argv[5]
    obj = Jobs()
    try:
        getattr(obj, job)(int(skip), int(no), int(size), int(per_node))
    except AttributeError:
        print('function not found')



if __name__ == "__main__":
    main()
#%%

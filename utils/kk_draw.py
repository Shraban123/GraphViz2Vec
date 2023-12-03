import os
import networkx as nx # requires new networkx
import matplotlib.pyplot as plt
import sys

def main():
    source = sys.argv[1]
    dest = sys.argv[2]
    print("Starting...")
    graph_names = os.listdir(source[:-1])

    if not os.path.exists(source):
        print("Source does not exist")
        return
    if not os.path.exists(dest):
        print("Creating destination path")
        os.makedirs(dest)

    # created = os.listdir(dest[:-1])

    for g_name in graph_names:
        '''
        if g_name.split('.')[0] + '.png' in created:
            print("{} already exists".format(g_name.split('.')[0] + '.png'))
            continue
        '''
        print("Working on graph {}".format(g_name))
        g = nx.read_gexf(source + g_name)
        node_number = int(g_name.split('_')[0])
        color = {}
        for i in g.nodes():
            color[i] = '#FF000000' # '#A0CBE2'
        color[str(node_number)] = 'red'
        color_list = list(color.values())
        # Process nodes
        plt.figure(figsize=(22.4,22.4))
        nx.draw_kamada_kawai(g, node_color=color_list, edge_color='#BB0000', width=0.2, edge_cmap=plt.cm.Blues, with_labels=True, node_size=200)
        plt.savefig(dest + g_name.split('.')[0])
        # nx.draw_shell(g, node_color=color_list, edge_color='#BB0000', width=0.2, edge_cmap=plt.cm.Blues, with_labels=True, node_size=200)
        # nx.draw_spectral(g, node_color=color_list, edge_color='#BB0000', width=0.2, edge_cmap=plt.cm.Blues, with_labels=True, node_size=200)
        plt.clf()
        plt.close()
        del g
if __name__ == '__main__':
    main()

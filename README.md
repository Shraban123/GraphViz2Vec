# GraphViz2Vec
Code for paper GraphViz2Vec
/home/paper2/idea5/generated_data# 
### Subgraph Creation
python rw_subgraph_creator.py none 10 <path> 32 32 1 0.6 0.4 0 Photo 4
### KK plots
python networkx_graph_creator.py <path to subgraph> <path to save networkx plots> plot_size dpi
### Train image model
python scripts/model1_2.py --batch <> --resize <> --shuffle <> --model <> --epochs <> --identifier <> --train <train_image_path> --test <test_image_path> --workers <> --combined False --dataset <> --model_checkpoint <>
### Feature Extraction
python feature_saver_batch.py
### Train GNN
python flickr_new.py <iterations> <hidden size> <modeltype> <number of models> <mode> <path> <dataset> <feature_path> <feature_length> <save_name>
### Node Classification
python 
Link Classification

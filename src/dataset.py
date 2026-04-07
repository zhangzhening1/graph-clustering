import scipy.io as sio
import numpy as np
import torch
def load_flickr():
    """加载Flickr数据"""
    path = '../data/flickr/flickr.mat'
    data = sio.loadmat(path)
    label = np.asarray(data['Label'])
    feature = data['Attributes'].toarray().astype(np.float32)
    
    # 确保标签是一维的
    if label.ndim > 1:
        label = label.flatten()
    
    adj = data['Network'].toarray().astype(np.float32)
    
    return adj, label, feature
def load_texas():
    path = '../data/texas/'

    l = np.loadtxt(path + 'texas.label', dtype=int)
    feature = np.loadtxt(path + 'texas.feature', dtype=float)
    label = np.asarray(l)
    n = len(label)
    struct_edges = np.genfromtxt(path + 'texas.edge', dtype=np.int32).T
    adj = np.zeros((n,n),dtype = np.float32)
    adj[struct_edges[0],struct_edges[1]]=1.0
    adj[struct_edges[1],struct_edges[0]]=1.0

    return adj,label,feature

def load_chameleon():
    path = '../data/chameleon/'

    l = np.loadtxt(path + 'chameleon.label', dtype=int)
    feature = np.loadtxt(path + 'chameleon.feature', dtype=float)

    
    label = np.asarray(l)
    n = len(label)
    struct_edges = np.genfromtxt(path + 'chameleon.edge', dtype=np.int32).T
    adj = np.zeros((n,n),dtype = np.float32)
    adj[struct_edges[0],struct_edges[1]]=1.0
    adj[struct_edges[1],struct_edges[0]]=1.0

    return adj,label,feature


def load_squirrel():
    path = '../data/squirrel/squirrel_filtered.npz'
    data = np.load(path)
    label = data['node_labels']
    edges = data['edges'].T  #变成两行的向量
    n = len(label)
    adj = np.zeros((n,n),dtype = np.float32)
    adj[edges[0],edges[1]]=1
    adj[edges[1],edges[0]] =1
    feature = data['node_features']
    return adj,label,feature


def load_dataset(dataset):
    if(dataset == 'flickr'):
        return load_flickr()
    elif(dataset == 'texas'):
        return load_texas()
    elif(dataset == 'chameleon'):
        return load_chameleon()
    elif(dataset =='squirrel'):
        return  load_squirrel()
    else:
        pass
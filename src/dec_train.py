from model import *
import torch
import argparse

from dataset import *

def run_on_your_data(X, n_clusters, y_true=None, **kwargs):
    """
    在你的数据上运行 DEC（整图训练）
    
    参数:
        X: 节点特征 [n_nodes, input_dim]
        n_clusters: 聚类数量
        y_true: 真实标签（可选，用于评估）
        **kwargs: 其他参数
            - hidden_dims: 隐藏层维度，默认 [128, 64]
            - embedding_dim: 嵌入维度，默认 10
            - pretrain_epochs: 预训练轮数，默认 100
            - train_epochs: 训练轮数，默认 200
            - device: 设备，默认 auto
    """
    from sklearn.preprocessing import StandardScaler
    
    print(f"\n数据信息:")
    print(f"  样本数: {X.shape[0]}")
    print(f"  特征数: {X.shape[1]}")
    print(f"  聚类数: {n_clusters}")
    
    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 创建 DEC
    dec = DEC(
        input_dim=X_scaled.shape[1],
        n_clusters=n_clusters,
    )
    
    # 训练（整图）
    dec.pretrain(X_scaled, 
                
                 verbose=True)
    
    dec.init_cluster_centers(X_scaled)
    
    dec.train(X_scaled,
              verbose=True)
    
    # 预测
    y_pred = dec.predict(X_scaled)
    
    # 评估（如果有真实标签）
    if y_true is not None:
        print(evaluate_clustering(y_true, y_pred))

    
    return {
        'dec_model': dec,
        'labels': y_pred,
        'embeddings': dec.get_embeddings(X_scaled)
    }


if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    parse.add_argument('--dataset','-d',type = str)
    args = parse.parse_args()
    adj,y_true,X = load_dataset(args.dataset)

    #保证所有的标签都是从零开始
    if(min(y_true) != 0):
        y_true = y_true -1

    n_clusters = len(np.unique(y_true))


    #首先进行一下kmeans 计算一下kmeans
    print("=====Kmeans====")

    kmeans = KMeans(n_clusters =n_clusters, random_state= 10 , n_init=10)
    kmeans.fit(X)
    y_pred = kmeans.predict(X)

    print( evaluate_clustering(y_true ,y_pred)) 
    results = run_on_your_data(X, n_clusters, y_true=y_true)
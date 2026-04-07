from model import *
import torch
import argparse

from dataset import *
def main():
    """主函数"""
    #加载数据
    parse = argparse.ArgumentParser()
    parse.add_argument('--dataset','-d',type = str)
    args = parse.parse_args()
    adj,y_true,X = load_dataset(args.dataset)
    

    #保证所有的标签都是从零开始
    if(min(y_true) != 0):
        y_true = y_true -1

    n_clusters = len(np.unique(y_true))
    from sklearn.preprocessing import StandardScaler
    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"节点数: {X.shape[0]}")
    print(f"特征维度: {X.shape[1]}")
    print(f"聚类数: {len(np.unique(y_true))}")
    print(f"边数: {np.sum(adj) // 2}")
    adj = torch.tensor(adj)

    # 创建模型
    model = HomophilyAwareGraphClustering(
        input_dim=X.shape[1],
        n_clusters=n_clusters,
        use_mlp=False,  # 使用MLP预测边同配率
        neighbor_weight=0.5,  # 邻居影响程度
    ).to(DEVICE)
    
    # 训练
    losses = model.fit(
        X_scaled, adj,                 #这里必须要标准化？？？？？？
        lr=1e-3,
        lambda_recon=0.1,
        lambda_edge=0.01,
        verbose=True
    )
    
    # 预测
    y_pred, embeddings, gate = model.predict(X_scaled, adj)
    
    # 评估
    print(evaluate_clustering(y_true, y_pred))
    
    
    return model, y_pred


if __name__ == "__main__":
    main()
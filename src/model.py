import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from tqdm import tqdm
from config import *
import torch.nn.functional as F
# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)


# ==================== 1. 自动编码器 ====================

class Autoencoder(nn.Module):
    """自动编码器，用于学习数据的低维表示"""
    
    def __init__(self, input_dim):
        super(Autoencoder, self).__init__()
        
        # 编码器
        encoder_layers = []
        prev_dim = input_dim
        # for h_dim in hidden_dims:
        #     encoder_layers.append(nn.Linear(prev_dim, h_dim))
        #     encoder_layers.append(nn.BatchNorm1d(h_dim))
        #     encoder_layers.append(nn.ReLU(True))
        #     prev_dim = h_dim
        
        encoder_layers.append(nn.Linear(prev_dim, EMBEDDING_DIM))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # 解码器
        decoder_layers = []
        prev_dim = EMBEDDING_DIM
        # for h_dim in reversed(hidden_dims):
        #     decoder_layers.append(nn.Linear(prev_dim, h_dim))
        #     decoder_layers.append(nn.BatchNorm1d(h_dim))
        #     decoder_layers.append(nn.ReLU(True))
        #     prev_dim = h_dim
        #不能用太复杂的线性层，训练不好参数
        
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z
    
    def encode(self, x):
        return self.encoder(x)


# ==================== 2. DEC 模型（整图训练）====================

class DEC:
    """
    Deep Embedded Clustering
    整图训练，不分批，不破坏图的完整性
    """
    
    def __init__(self, input_dim, n_clusters, alpha=1.0):
        
        self.n_clusters = n_clusters
        self.alpha = alpha
        
        # 创建自动编码器
        self.autoencoder = Autoencoder(input_dim).to(DEVICE)
        self.cluster_centers = None
    
    def pretrain(self, X,  lr=1e-3, verbose=True):
        """
        预训练自动编码器
        整图训练，不分批
        
        X: 节点特征 [n_nodes, input_dim]
        """
        print("\n=== 预训练自动编码器 ===")
        
        # 一次性将整张图放到设备上
        X_tensor = torch.FloatTensor(X).to(DEVICE)
        
        optimizer = optim.Adam(self.autoencoder.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        self.autoencoder.train()
        losses = []
        
        pbar = tqdm(range(PRE_EPOCHS), desc="Pretrain", disable=not verbose)
        
        for epoch in pbar:
            optimizer.zero_grad()
            
            # 整张图一次前向传播
            x_recon, _ = self.autoencoder(X_tensor)
            loss = criterion(x_recon, X_tensor)
            
            loss.backward()
            optimizer.step()
            
            loss_value = loss.item()
            losses.append(loss_value)
            
            if verbose:
                pbar.set_postfix({"loss": f"{loss_value:.6f}"}) 
                #是 tqdm 进度条 的一个方法，用于动态更新进度条右侧显示的信息。
        
        print(f"预训练完成，最终损失: {losses[-1]:.6f}")
        
        return losses
    
    def init_cluster_centers(self, X, n_init=10):
        """使用K-Means初始化聚类中心"""
        print("\n=== 初始化聚类中心 ===")
        
        # 获取嵌入特征（整图）       
        # 这里不能用原始feature 因为得到的聚类向量应该是嵌入向量一个维度，因为后续计算需要和嵌入向量计算
        self.autoencoder.eval()  #切换到评估模式
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(DEVICE)
            _, z = self.autoencoder(X_tensor)
            features = z.cpu().numpy()
        
        # K-Means初始化
        kmeans = KMeans(n_clusters=self.n_clusters, n_init=n_init, random_state=42)
        y_pred = kmeans.fit_predict(features)  #这里还是在cpu上面
        self.cluster_centers = torch.FloatTensor(kmeans.cluster_centers_).to(DEVICE)
        
        print(f"聚类中心初始化完成，形状: {self.cluster_centers.shape}")
        
        return y_pred
    
    def target_distribution(self, q):
        """计算目标分布 p"""
        p = q ** 2 / q.sum(axis=0)
        p = p / p.sum(axis=1, keepdims=True)
        return p
    
    def compute_q(self, z):
        """计算软分配概率 q"""
        z = z.unsqueeze(1)  # [n_samples, 1, embedding_dim]
        centers = self.cluster_centers.unsqueeze(0)  # [1, n_clusters, embedding_dim]
        
        dist_sq = torch.sum((z - centers) ** 2, dim=2)  # [n_samples, n_clusters]
        
        q = (1 + dist_sq / self.alpha) ** (-(self.alpha + 1) / 2)
        q = q / q.sum(dim=1, keepdim=True)
        
        return q
    
    def train(self, X, lr=1e-3, update_interval=140, tol=0.001, verbose=True):
        """
        训练 DEC 模型
        
        X: 节点特征 [n_nodes, input_dim]
        """
        print("\n=== 训练 DEC 模型 ===")
        
        # 一次性将整张图放到设备上
        X_tensor = torch.FloatTensor(X).to(DEVICE)
        n_samples = len(X)
        
        # 优化器（同时优化编码器和聚类中心）
        optimizer = optim.Adam(list(self.autoencoder.encoder.parameters()) + 
                              [self.cluster_centers], lr=lr)
        
        self.autoencoder.train()    
        
        losses = []
        y_pred_prev = None
        
        pbar = tqdm(range(TRAIN_EPOCHS), desc="DEC Training", disable=not verbose)
        
        for epoch in pbar:
            # 定期更新目标分布
            if epoch % update_interval == 0:
                self.autoencoder.eval()
                with torch.no_grad():
                    _, z = self.autoencoder(X_tensor)
                    q = self.compute_q(z)
                    p = self.target_distribution(q)
                    y_pred = q.argmax(dim=1).cpu().numpy()  
                
                # 检查收敛
                # if y_pred_prev is not None:
                #     delta = np.sum(y_pred != y_pred_prev) / len(y_pred)
                #     if delta < tol:
                #         print(f"\n第 {epoch} 轮，模型收敛 (delta={delta:.4f} < {tol})")
                #         break
                y_pred_prev = y_pred.copy()
                
                if verbose:
                    pbar.set_postfix({"status": "update p"})
                
                self.autoencoder.train()
            
            optimizer.zero_grad()
            
            _, z = self.autoencoder(X_tensor)
            q = self.compute_q(z)
            
            # KL 散度损失
            loss = (p * torch.log(p / (q + 1e-10))).sum(dim=1).mean()
            
            loss.backward()
            optimizer.step()
            
            loss_value = loss.item()
            losses.append(loss_value)
            
            if verbose:
                pbar.set_postfix({"loss": f"{loss_value:.6f}"})
        
        print(f"DEC 训练完成")
        return losses
    
    def predict(self, X):
        """预测聚类标签"""
        self.autoencoder.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(DEVICE)
            _, z = self.autoencoder(X_tensor)
            q = self.compute_q(z)
            labels = q.argmax(dim=1).cpu().numpy()
        return labels
    
    def get_embeddings(self, X):
        """获取嵌入特征"""
        self.autoencoder.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(DEVICE)
            _, z = self.autoencoder(X_tensor)
        return z.cpu().numpy()

# ==================== 2.5. DEC 预训练模块 ====================
#我发现和上面重复了，
# class DECPretrainer:
#     """DEC预训练器：获取节点特征和初步聚类中心"""
    
#     def __init__(self, input_dim, n_clusters,
#                   alpha=1.0):
        
#         self.n_clusters = n_clusters
#         self.alpha = alpha
        
#         self.autoencoder = Autoencoder(input_dim).to(DEVICE)
#         self.cluster_centers = None
    
#     def pretrain(self, X, lr=1e-3, verbose=True):
#         """预训练自动编码器"""
#         print("\n=== DEC 预训练 ===")
        
#         X_tensor = torch.FloatTensor(X).to(DEVICE)
        
#         optimizer = optim.Adam(self.autoencoder.parameters(), lr=lr)
#         criterion = nn.MSELoss()
        
#         self.autoencoder.train()
#         losses = []
        
#         pbar = tqdm(range(PRE_EPOCHS), desc="Pretrain", disable=not verbose)
#         for epoch in pbar:
#             optimizer.zero_grad()
#             x_recon, _ = self.autoencoder(X_tensor)
#             loss = criterion(x_recon, X_tensor)
#             loss.backward()
#             optimizer.step()
            
#             losses.append(loss.item())
#             if verbose:
#                 pbar.set_postfix({"loss": f"{loss.item():.6f}"})
        
#         print(f"预训练完成，最终损失: {losses[-1]:.6f}")
#         return losses
    
#     def init_cluster_centers(self, X):
#         """K-Means初始化聚类中心"""
#         print("\n=== 初始化聚类中心 ===")
        
#         self.autoencoder.eval()
#         with torch.no_grad():
#             X_tensor = torch.FloatTensor(X).to(DEVICE)
#             _, z = self.autoencoder(X_tensor)
#             features = z.cpu().numpy()
        
#         kmeans = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=42)
#         y_pred = kmeans.fit_predict(features)
#         self.cluster_centers = torch.FloatTensor(kmeans.cluster_centers_).to(DEVICE)
        
#         print(f"聚类中心初始化完成，形状: {self.cluster_centers.shape}")
#         return y_pred
    
#     def get_embeddings(self, X):
#         """获取节点嵌入"""
#         self.autoencoder.eval()
#         with torch.no_grad():
#             X_tensor = torch.FloatTensor(X).to(DEVICE)
#             _, z = self.autoencoder(X_tensor)
#         return z.cpu().numpy()
    
#     def compute_q(self, z):
#         """计算软分配概率"""
#         z = z.unsqueeze(1)
#         centers = self.cluster_centers.unsqueeze(0)
#         dist_sq = torch.sum((z - centers) ** 2, dim=2)
#         q = (1 + dist_sq / self.alpha) ** (-(self.alpha + 1) / 2)
#         q = q / q.sum(dim=1, keepdim=True)
#         return q
    
#     def target_distribution(self, q):
#         """计算目标分布"""
#         p = q ** 2 / q.sum(axis=0)
#         p = p / p.sum(axis=1, keepdim=True)
#         return p

# ==================== 3. 辅助函数 ====================

def cluster_accuracy(y_true, y_pred):
    """使用匈牙利算法计算聚类准确率"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    n_classes = len(np.unique(y_true))
    n_clusters = len(np.unique(y_pred))
    
    cost_matrix = np.zeros((n_classes, n_clusters))
    for i in range(n_classes):
        for j in range(n_clusters):
            cost_matrix[i, j] = np.sum((y_true == i) & (y_pred == j))
    
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    mapping = {col_ind[i]: row_ind[i] for i in range(len(row_ind))}
    
    y_pred_aligned = np.array([mapping.get(label, -1) for label in y_pred])
    accuracy = np.mean(y_true == y_pred_aligned)
    
    return accuracy, y_pred_aligned, mapping


def evaluate_clustering(y_true, y_pred):
    """评估聚类效果"""
    ari = adjusted_rand_score(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred)
    acc, _, _ = cluster_accuracy(y_true, y_pred)
    
    print("\n=== 聚类评估结果 ===")
    print(f"准确率 (Accuracy): {acc:.4f}")
    print(f"调整兰德指数 (ARI): {ari:.4f}")
    print(f"归一化互信息 (NMI): {nmi:.4f}")
    
    return {'accuracy': acc, 'ari': ari, 'nmi': nmi}





# ==================== 4. 边同配率计算模块 ====================
class EdgeHomophilyEstimator(nn.Module):
    """边同配率估计器 - 优化版（无稀疏矩阵）"""
    
    def __init__(self, use_mlp=True):
        super().__init__()
        self.use_mlp = use_mlp
        
        if use_mlp:
            # 简化 MLP，减少计算量
            self.mlp = nn.Linear(EMBEDDING_DIM * 2, 1)
    
    def forward(self, z, adj):
        """
        参数:
            z: 节点特征 [n_nodes, EMBEDDING_DIM]
            adj: 邻接矩阵 [n_nodes, n_nodes] (已经在 GPU 上)
        
        返回:
            h_probs: 边同配率 [n_edges]
            A_homo: 同配加权邻接矩阵 [n_nodes, n_nodes]
            A_heter: 异配加权邻接矩阵 [n_nodes, n_nodes]
        """
        # 获取边的索引
        edges = torch.nonzero(adj, as_tuple=False)  # [n_edges, 2]
        n_edges = edges.shape[0]
        
        if n_edges == 0:
            return adj, adj, adj
        
        # 提取边的节点特征
        h_i = z[edges[:, 0]]
        h_j = z[edges[:, 1]]
        
        if self.use_mlp:
            # 方案1：MLP预测
            edge_features = torch.cat([h_i, h_j], dim=-1)
            h_probs = self.mlp(edge_features).squeeze()  # [n_edges]
        else:
            # 方案2：节点相似度
            sim = F.cosine_similarity(h_i, h_j, dim=1)  #[-1,1]
            h_probs = (sim + 1) / 2  # 归一化到 [0, 1]
        
        # 初始化邻接矩阵（全零）
        n_nodes = z.shape[0]
        A_homo = torch.zeros(n_nodes, n_nodes, device=z.device)
        A_heter = torch.zeros(n_nodes, n_nodes, device=z.device)
        
        # 向量化赋值（使用索引）
        A_homo[edges[:, 0], edges[:, 1]] = h_probs
        A_homo[edges[:, 1], edges[:, 0]] = h_probs  # 对称
        
        A_heter[edges[:, 0], edges[:, 1]] = 1 - h_probs
        A_heter[edges[:, 1], edges[:, 0]] = 1 - h_probs  # 对称
        
        return h_probs, A_homo, A_heter


# ==================== 5. 双分支特征提取模块 ====================

class HomophilicGNN(nn.Module):  
    """同配图消息传递GNN"""
    
    def __init__(self):
        super().__init__()
        self.gcn = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM)
    
    def forward(self, z, A_homo):  #返回节点特征
        """同配图消息传递"""
        # A_homo @ z: 加权邻居聚合
        z_homo = self.gcn(A_homo @ z)
        return z_homo


class HeterophilicMLP(nn.Module):
    """异配图MLP：concat(自己, 一阶邻居, 二阶邻居)"""
    
    def __init__(self,  neighbor_weight=0.5):
        super().__init__()
        self.neighbor_weight = neighbor_weight  # 控制邻居影响程度的参数
        
        input_dim = EMBEDDING_DIM * 3  # 自己 + 一阶 + 二阶
        # self.mlp = nn.Sequential(
        #     nn.Linear(input_dim, EMBEDDING_DIM),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM)
        # )
        self.mlp = nn.Linear(input_dim,EMBEDDING_DIM)
    
    def forward(self, z, A_heter):
        """异配图特征提取"""
        # 一阶邻居聚合
        z_1hop = A_heter @ z
        
        # 二阶邻居聚合
        z_2hop = A_heter @ z_1hop
        
        # 可调节的邻居影响
        z_1hop = self.neighbor_weight * z_1hop
        z_2hop = self.neighbor_weight ** 2 * z_2hop
        
        # 拼接
        z_concat = torch.cat([z, z_1hop, z_2hop], dim=-1)
        
        # MLP
        z_heter = self.mlp(z_concat)
        
        return z_heter



# ==================== 6. 自适应融合模块 ====================

class AdaptiveFusion(nn.Module):
    """自适应融合：gate * z_homo + (1-gate) * z_heter"""
    
    def __init__(self):
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(EMBEDDING_DIM * 2, EMBEDDING_DIM),
            nn.ReLU(),
            nn.Linear(EMBEDDING_DIM, 1),
            nn.Sigmoid()
        )
    
    def forward(self, z_homo, z_heter):
        """
        参数:
            z_homo: 同配分支输出 [n_nodes, hidden_dim]
            z_heter: 异配分支输出 [n_nodes, hidden_dim]
        
        返回:
            z_final: 融合后的特征
            gate: 门控值（可解释）
        """
        gate_input = torch.cat([z_homo, z_heter], dim=-1)
        gate = self.gate_mlp(gate_input)  # [n_nodes, 1]
        z_final = gate * z_homo + (1 - gate) * z_heter
        return z_final, gate



# ==================== 5. 完整模型 ====================

class HomophilyAwareGraphClustering(nn.Module):
    """
    同配性感知的图聚类模型
    
    流程：
    1. DEC预训练获取节点特征和初步聚类中心
    2. 边同配率计算（MLP或节点相似度）
    3. 双分支特征提取（同配GNN + 异配MLP）
    4. 自适应融合
    5. 联合优化
    """
    
    def __init__(self, input_dim, n_clusters, alpha=1.0, use_mlp=True, 
                 neighbor_weight=0.5):
        super().__init__()
        self.n_clusters = n_clusters
        self.alpha = alpha
        
        # 1. DEC预训练模块
        self.dec = DEC(input_dim, n_clusters,alpha)
        
        # 2. 边同配率估计器
        self.edge_estimator = EdgeHomophilyEstimator( use_mlp=use_mlp).to(DEVICE)
        
        # 3. 同配分支
        self.homo_gnn = HomophilicGNN().to(DEVICE)
        
        # 4. 异配分支
        self.heter_mlp = HeterophilicMLP( neighbor_weight).to(DEVICE)
        
        # 5. 自适应融合
        self.fusion = AdaptiveFusion().to(DEVICE)
        
        # 6. 解码器（用于重建损失）
        self.decoder = nn.Linear(EMBEDDING_DIM, input_dim)
        
        # 聚类中心（可学习）
        self.cluster_centers = None
    
    def compute_q(self, z):
        """计算软分配概率"""
        if self.cluster_centers is None:
            return None
        z = z.unsqueeze(1)
        centers = self.cluster_centers.unsqueeze(0)
        dist_sq = torch.sum((z - centers) ** 2, dim=2)
        q = (1 + dist_sq / self.alpha) ** (-(self.alpha + 1) / 2)
        q = q / q.sum(dim=1, keepdim=True)
        return q
    
    def target_distribution(self, q):
        """计算目标分布"""
        p = q ** 2 / q.sum(axis=0)
        p = p / p.sum(axis=1, keepdim=True)
        return p
    
    def forward(self, X, adj):
        """
        前向传播
        
        参数:
            X: 节点特征 [n_nodes, input_dim]
            adj: 邻接矩阵 [n_nodes, n_nodes]
        
        返回:
            z_final: 最终嵌入
            gate: 门控值
            h_probs: 边同配率
            x_recon: 重建特征
            q: 软分配
        """
        # 1. 获取DEC预训练的特征
        X_tensor = torch.FloatTensor(X).to(DEVICE)
        _, z_dec = self.dec.autoencoder(X_tensor)                       #这里是已经训练好的autoencoder吗?
        # 2. 计算边同配率
        h_probs, A_homo, A_heter = self.edge_estimator(z_dec, adj)
        A_homo = A_homo.to(DEVICE)
        A_heter = A_heter.to(DEVICE)
        
        # 3. 同配分支
        z_homo = self.homo_gnn(z_dec, A_homo)
        
        # 4. 异配分支
        z_heter = self.heter_mlp(z_dec, A_heter)
        
        # 5. 自适应融合
        z_final, gate = self.fusion(z_homo, z_heter)
    
        # 6. 重建
        x_recon = self.decoder(z_final)
        
        # 7. 软分配
        q = self.compute_q(z_final)
        
        return z_final, gate, h_probs, x_recon, q
    
    def compute_loss(self, X, adj, lambda_recon=0.1, lambda_edge=0.01):
        """
        计算总损失
        
        损失函数：
        1. L_cluster: DEC聚类损失（KL散度）
        2. L_recon: 特征重建损失（MSE）
        3. L_edge_reg: 边类型正则化损失（熵正则化）
        """
        z_final, gate, h_probs, x_recon, q = self.forward(X, adj)
        
        # 1. 聚类损失
        p = self.target_distribution(q)
        L_cluster = (p * torch.log(p / (q + 1e-10))).sum(dim=1).mean()
        
        # 2. 重建损失
        X_tensor = torch.FloatTensor(X).to(DEVICE)
        L_recon = F.mse_loss(x_recon, X_tensor)
        
        # 3. 边类型正则化损失（鼓励预测确定）
        # L_edge_reg = -torch.mean(h_probs * torch.log(h_probs + 1e-8) + 
        #                           (1 - h_probs) * torch.log(1 - h_probs + 1e-8))
        
        # 总损失
        total_loss = L_cluster + lambda_recon * L_recon #+ lambda_edge * L_edge_reg
        
        loss_dict = {
            'total': total_loss,
            'cluster': L_cluster.item(),
            'recon': L_recon.item(),
          #  'edge_reg': L_edge_reg.item(),
            'gate_mean': gate.mean().item()
        }
        
        return total_loss, loss_dict
    
    def fit(self, X, adj, 
            lr=1e-3, lambda_recon=0.1, lambda_edge=0.01, verbose=True):
        """
        训练模型
        """
        print("\n" + "=" * 60)
        print("训练开始")
        print("=" * 60)
        
        # 阶段1: DEC预训练
        self.dec.pretrain(X, verbose=verbose)
        init_labels = self.dec.init_cluster_centers(X)
        
        # 设置聚类中心
        self.cluster_centers = self.dec.cluster_centers
        
        # 阶段2: 联合训练
        print("\n=== 联合训练 ===")
        
        X_tensor = torch.FloatTensor(X).to(DEVICE)
        adj_tensor = torch.FloatTensor(adj).to(DEVICE)
        
        # 优化器
        params = list(self.edge_estimator.parameters()) + \
                 list(self.homo_gnn.parameters()) + \
                 list(self.heter_mlp.parameters()) + \
                 list(self.fusion.parameters()) + \
                 list(self.decoder.parameters())+ \
                 [self.cluster_centers]  
        
        if self.edge_estimator.use_mlp:
            params += list(self.edge_estimator.parameters())
        
        optimizer = optim.Adam(params, lr=lr)
        
        losses = []
        
        pbar = tqdm(range(TRAIN_EPOCHS), desc="Training", disable=not verbose)
        
        for epoch in pbar:
            optimizer.zero_grad()
            
            total_loss, loss_dict = self.compute_loss(X, adj, lambda_recon, lambda_edge)
            
            total_loss.backward()
            optimizer.step()
            
            losses.append(loss_dict)
            
            if verbose:
                pbar.set_postfix({
                    "loss": f"{loss_dict['total']:.4f}",
                    "gate": f"{loss_dict['gate_mean']:.3f}"
                })
            
            if (epoch + 1) % 50 == 0 and verbose:
                print(f"\nEpoch {epoch+1}: total={loss_dict['total']:.4f}, "
                      f"cluster={loss_dict['cluster']:.4f}, "
                      f"recon={loss_dict['recon']:.4f}, "
                      f"gate={loss_dict['gate_mean']:.3f}")
        
        return losses
    
    def predict(self, X, adj):
        """预测聚类标签"""
        z_final, gate, h_probs, x_recon, q = self.forward(X, adj)
        labels = q.argmax(dim=1).cpu().numpy()
        return labels, z_final.detach().cpu().numpy(), gate.detach().cpu().numpy()


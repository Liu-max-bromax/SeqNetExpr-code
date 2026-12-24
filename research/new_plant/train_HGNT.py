"""
HG-NT 植物版 - PPI、TF、GCN三路可学习Softmax权重融合
- 适配植物物种：玉米(zea)、番茄(sol)、拟南芥(ara)、高粱(sor)
- 网络文件已对齐: {species}_ppi_aligned.pt, {species}_tf_aligned.pt, {species}_gcn_aligned.pt
- 表达量从TPM文件读取并进行log2转换
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr, pearsonr
import pandas as pd
import warnings
import json
from datetime import datetime
from tqdm import tqdm
import random
from collections import defaultdict
from plant_paths import data_path
from plant_expression_labels import TARGET_COLUMN, prepare_expression_targets, resolve_expression_file
from chromosome_split import parse_gtf_gene_chromosomes, normalize_chromosome, is_nuclear_chromosome, split_chromosomes

# PyTorch Geometric
try:
    from torch_geometric.utils import subgraph, coalesce
    from torch_geometric.nn import GCNConv

    print("✅ PyTorch Geometric loaded successfully")
except ImportError:
    print("❌ Error: PyTorch Geometric not installed.")
    print("请安装: pip install torch-geometric")
    exit(1)

warnings.filterwarnings('ignore')

# =================================================================
# 固定参数
# =================================================================
MAX_NEIGHBORS = 32
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# 植物物种配置
SPECIES_LIST = ['zea', 'sol', 'ara', 'sor']
TISSUE_LIST = ['leaf', 'root']

# 文件路径配置
EMBEDDING_DIR = "Results_Plant_AgroNT/embeddings"
TPM_DIR = "tpm_counts"
PPI_PATH_TEMPLATE = "processed_ppi/{species}_ppi_aligned.pt"
TF_PATH_TEMPLATE = "processed_tf/{species}_tf_aligned.pt"
GCN_PATH_TEMPLATE = "processed_gcn/{species}_gcn_aligned.pt"

# 物种名称映射（用于TPM文件）
SPECIES_TPM_MAP = {
    'zea': 'zea_counts.csv',
    'sol': 'solanum_counts.csv',
    'ara': 'arabidopsis_counts.csv',
    'sor': 'sbicolor_counts.csv'
}
SPECIES_ROOT_TPM_MAP = {
    'zea': 'zea_root_counts.csv',
    'sol': 'solanum_root_counts.csv',
    'ara': 'arabidopsis_root_counts.csv',
    'sor': 'sbicolor_root_counts.csv',
}

SPECIES_GTF_MAP = {
    'zea': 'gene_models/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.52.gtf',
    'sol': 'gene_models/Solanum_lycopersicum.SL3.0.52.gtf',
    'ara': 'gene_models/Arabidopsis_thaliana.TAIR10.52.gtf',
    'sor': 'gene_models/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.52.gtf',
}


# =================================================================
# 表达量预处理函数
# =================================================================
def preprocess_expression_data_like_cnn(tpm_df):
    return prepare_expression_targets(tpm_df)


# =================================================================
# 加载表达量数据 - 从TPM文件读取
# =================================================================
def load_expression_data(species, tissue='leaf'):
    """
    加载植物表达量标签
    从tpm_counts目录读取CSV文件，进行log2转换后平均
    """
    # 获取TPM文件名
    tpm_filename = SPECIES_TPM_MAP.get(species)
    if tpm_filename is None:
        print(f"❌ 未知物种: {species}")
        return None, None

    # 根据组织选择文件
    if tissue == 'root':
        root_filename = SPECIES_ROOT_TPM_MAP.get(species)
        if root_filename is None:
            print(f"❌ 未配置 {species} 的root表达量文件")
            return None, None
        tpm_file = resolve_expression_file(data_path(os.path.join(TPM_DIR, root_filename)), species, tissue)
        print(f"   ✅ 使用root文件: {tpm_file}")
    else:
        tpm_file = resolve_expression_file(data_path(os.path.join(TPM_DIR, tpm_filename)), species, tissue)

    if not os.path.exists(tpm_file):
        print(f"❌ TPM文件不存在: {tpm_file}")
        return None, None

    try:
        # 读取TPM数据
        tpm_df = pd.read_csv(tpm_file)
        print(f"✅ 成功加载TPM文件: {tpm_file}")
        print(f"   原始数据形状: {tpm_df.shape}")

        # 确保有gene_id列
        if 'gene_id' not in tpm_df.columns:
            if tpm_df.columns[0] == 'Unnamed: 0':
                tpm_df = tpm_df.rename(columns={tpm_df.columns[0]: 'gene_id'})
            else:
                tpm_df = tpm_df.rename(columns={tpm_df.columns[0]: 'gene_id'})

        # 预处理表达量数据
        expression_df = preprocess_expression_data_like_cnn(tpm_df)
        expression_df.set_index('gene_id', inplace=True)

        print(f"✅ 成功预处理表达量数据")
        print(f"   表达量样本数: {len(expression_df)}")
        print(f"   {TARGET_COLUMN}范围: {expression_df[TARGET_COLUMN].min():.2f} to {expression_df[TARGET_COLUMN].max():.2f}")
        print(f"   {TARGET_COLUMN}均值: {expression_df[TARGET_COLUMN].mean():.2f}")

        # 返回字典和基因ID集合
        expr_dict = expression_df[TARGET_COLUMN].to_dict()
        return expr_dict, set(expression_df.index)

    except Exception as e:
        print(f"❌ 加载表达量数据失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None


# =================================================================
# 深度回归头
# =================================================================

class DeepRegressor(nn.Module):
    """通用深度回归头 (in -> 512 -> 256 -> 128 -> 1)"""

    def __init__(self, in_dim, dropout=0.3):
        super(DeepRegressor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x)


# =================================================================
# HG-NT: PPI、TF、GCN三路可学习Softmax权重融合
# =================================================================

class ModelHGNT(nn.Module):
    """HG-NT: PPI、TF、GCN三路图卷积，使用可学习Softmax权重融合。"""

    def __init__(self, input_dim=1500, hidden_dim=512, dropout=0.3):
        super().__init__()
        self.seq_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.ppi_conv = GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
        self.tf_conv = GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
        self.gcn_conv = GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
        self.fusion_logits = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        self.regressor = DeepRegressor(hidden_dim, dropout)
        self.ppi_sub = self.tf_sub = self.gcn_sub = None
        self.ppi_weight = self.tf_weight = self.gcn_weight = None

    def set_subgraphs(self, ppi_sub, tf_sub, gcn_sub):
        def prepare(edge_index):
            if edge_index is not None and edge_index.numel() > 0:
                return coalesce(edge_index, None, reduce="mean")
            return torch.zeros((2, 0), dtype=torch.long), None

        self.ppi_sub, self.ppi_weight = prepare(ppi_sub)
        self.tf_sub, self.tf_weight = prepare(tf_sub)
        self.gcn_sub, self.gcn_weight = prepare(gcn_sub)

    def forward(self, x, edge_index=None):
        s_feat = self.seq_proj(x)

        if self.ppi_sub is not None and self.ppi_sub.numel() > 0:
            p_info = F.elu(self.ppi_conv(s_feat, self.ppi_sub, self.ppi_weight))
        else:
            p_info = s_feat
        if self.tf_sub is not None and self.tf_sub.numel() > 0:
            t_info = F.elu(self.tf_conv(s_feat, self.tf_sub, self.tf_weight))
        else:
            t_info = s_feat
        if self.gcn_sub is not None and self.gcn_sub.numel() > 0:
            g_info = F.elu(self.gcn_conv(s_feat, self.gcn_sub, self.gcn_weight))
        else:
            g_info = s_feat

        fusion_weights = F.softmax(self.fusion_logits, dim=0)
        graph_feat = (
            fusion_weights[0] * p_info
            + fusion_weights[1] * t_info
            + fusion_weights[2] * g_info
        )
        final_feat = s_feat + graph_feat
        weights = {
            "fusion_type": "learnable_weighted_sum_softmax",
            "ppi_weight": float(fusion_weights[0].detach().cpu()),
            "tf_weight": float(fusion_weights[1].detach().cpu()),
            "gcn_weight": float(fusion_weights[2].detach().cpu()),
        }
        return self.regressor(final_feat).squeeze(-1), weights


# =================================================================
# 模型工厂函数
# =================================================================

def build_model(input_dim=1500, dropout=0.3, **kwargs):
    """返回三路可学习权重HG-NT模型"""
    return ModelHGNT(input_dim=input_dim, dropout=dropout)


# =================================================================
# 固定随机种子函数
# =================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"✅ 随机种子已设置为: {seed}")


# =================================================================
# 加载AgroNT embeddings（植物版）
# =================================================================
def load_nt_embeddings(species):
    """
    加载植物AgroNT embeddings
    文件名格式: {species}_agro_embeddings.pt
    """
    filename = f"{species}_agro_embeddings.pt"
    file_path = data_path(os.path.join(EMBEDDING_DIR, filename))

    if not os.path.exists(file_path):
        print(f"❌ AgroNT embeddings文件不存在: {file_path}")
        return None

    try:
        data = torch.load(file_path, map_location='cpu', weights_only=False)
        embedding_type = data.get('embedding_type')
        if embedding_type != 'AgroNT':
            raise ValueError(f"特征类型应为AgroNT，实际为: {embedding_type or '未标注'}")
        print(f"✅ 成功加载AgroNT embeddings: {file_path}")
        print(f"   embeddings形状: {data['x'].shape}")
        print(f"   基因数: {len(data['gene_ids'])}")

        return {
            'embeddings': data['x'],
            'gene_ids': data['gene_ids'],
            'species': data['species']
        }
    except Exception as e:
        print(f"❌ 加载AgroNT embeddings失败: {e}")
        return None


# =================================================================
# 加载网络文件
# =================================================================
def load_network(species, network_type, num_nodes=None, expected_gene_ids=None):
    """
    加载对齐后的网络文件
    文件格式: dict with 'edge_index' and 'gene_ids'
    """
    if network_type == 'ppi':
        path = data_path(PPI_PATH_TEMPLATE.format(species=species))
    elif network_type == 'tf':
        path = data_path(TF_PATH_TEMPLATE.format(species=species))
    elif network_type == 'gcn':
        path = data_path(GCN_PATH_TEMPLATE.format(species=species))
    else:
        return None

    if not os.path.exists(path):
        print(f"⚠️ {network_type.upper()}网络不存在: {path}")
        return None

    try:
        data = torch.load(path, map_location='cpu', weights_only=False)

        if isinstance(data, dict) and expected_gene_ids is not None and 'gene_ids' in data:
            if list(data['gene_ids']) != list(expected_gene_ids):
                raise ValueError(f"{network_type.upper()}网络节点顺序与AgroNT embeddings不一致，禁止继续训练")

        # 从字典中提取 edge_index
        if isinstance(data, dict):
            if 'edge_index' in data:
                edge_index = data['edge_index']
            elif 'edges' in data:
                edge_index = data['edges']
            else:
                print(f"⚠️ {network_type.upper()}网络字典格式不支持，缺少 edge_index 键")
                return None
        else:
            edge_index = data

        # 确保 edge_index 是 2 x E 格式
        if edge_index.dim() == 2 and edge_index.shape[0] != 2:
            edge_index = edge_index.t().contiguous()

        # 根据 num_nodes 过滤非法索引
        if num_nodes is not None and edge_index.numel() > 0:
            max_idx = edge_index.max().item()
            if max_idx >= num_nodes:
                print(f"   ⚠️ {network_type.upper()}网络包含超出范围的索引: {max_idx} >= {num_nodes}")
                valid_mask = (edge_index[0] < num_nodes) & (edge_index[1] < num_nodes)
                original_edges = edge_index.shape[1]
                edge_index = edge_index[:, valid_mask]
                print(f"     过滤了 {original_edges - edge_index.shape[1]} 条非法边，剩余 {edge_index.shape[1]} 条边")
            else:
                print(f"   ✅ {network_type.upper()}网络索引验证通过")

        print(f"   {network_type.upper()}网络: {edge_index.shape[1] if edge_index is not None else 0} 条边")
        return edge_index

    except Exception as e:
        print(f"❌ 加载{network_type}网络失败: {e}")
        return None


# =================================================================
# 构建表达值字典
# =================================================================
def build_expression_dict(gene_ids, expr_dict):
    """
    构建表达量字典，用于快速查找
    """
    expression_dict = {}
    missing_count = 0
    for gene_id in gene_ids:
        val = expr_dict.get(gene_id, float('nan'))
        if np.isnan(val):
            missing_count += 1
        expression_dict[gene_id] = val

    print(f"   表达量字典构建完成: {len(gene_ids)} 个基因, {missing_count} 个缺失值")
    return expression_dict


# =================================================================
# 数据集类
# =================================================================
class GATDeepCREDataset(Dataset):
    def __init__(self, embeddings, ppi_edge_index, tf_edge_index, gcn_edge_index,
                 expression_dict, gene_ids, target_genes, seed=42):
        """
        Args:
            expression_dict: 基因ID到表达值的字典
        """
        self.seed = seed
        self.embeddings = embeddings
        self.ppi_edge_index = ppi_edge_index
        self.tf_edge_index = tf_edge_index
        self.gcn_edge_index = gcn_edge_index
        self.gene_ids = gene_ids
        self.expression_dict = expression_dict
        self.num_nodes = len(gene_ids)

        # 构建基因到索引的映射
        self.gene_to_idx = {gene_id: idx for idx, gene_id in enumerate(gene_ids)}

        # 提取有效基因
        self.valid_genes = []
        self.valid_gene_indices = []
        self.valid_expression_mask = []

        for gene_id in target_genes:
            if gene_id in self.gene_to_idx:
                idx = self.gene_to_idx[gene_id]
                self.valid_genes.append(gene_id)
                self.valid_gene_indices.append(idx)
                expr_val = self.expression_dict.get(gene_id, float('nan'))
                has_expr = not np.isnan(expr_val)
                self.valid_expression_mask.append(has_expr)

        print(f"\n📊 数据集构建统计:")
        print(f"   有效基因数量: {len(self.valid_genes)}/{len(target_genes)}")
        print(f"   有表达值的有效基因: {sum(self.valid_expression_mask)}")

        self.all_neighbors = self._precompute_all_neighbors()

    def _precompute_all_neighbors(self):
        print("\n   🔍 预计算所有节点的多网络邻居...")

        adj_dict = {
            'ppi': defaultdict(list),
            'tf': defaultdict(list),
            'gcn': defaultdict(list)
        }

        if self.ppi_edge_index is not None and self.ppi_edge_index.numel() > 0:
            for i in range(self.ppi_edge_index.shape[1]):
                src = self.ppi_edge_index[0, i].item()
                tgt = self.ppi_edge_index[1, i].item()
                if src < self.num_nodes and tgt < self.num_nodes:
                    adj_dict['ppi'][src].append(tgt)

        if self.tf_edge_index is not None and self.tf_edge_index.numel() > 0:
            for i in range(self.tf_edge_index.shape[1]):
                src = self.tf_edge_index[0, i].item()
                tgt = self.tf_edge_index[1, i].item()
                if src < self.num_nodes and tgt < self.num_nodes:
                    adj_dict['tf'][src].append(tgt)

        if self.gcn_edge_index is not None and self.gcn_edge_index.numel() > 0:
            for i in range(self.gcn_edge_index.shape[1]):
                src = self.gcn_edge_index[0, i].item()
                tgt = self.gcn_edge_index[1, i].item()
                if src < self.num_nodes and tgt < self.num_nodes:
                    adj_dict['gcn'][src].append(tgt)

        all_neighbors = {}

        for node_idx in range(self.num_nodes):
            neighbors_dict = {}

            for net_name in ['ppi', 'tf', 'gcn']:
                neighbors = adj_dict[net_name].get(node_idx, [])
                if neighbors:
                    if len(neighbors) > MAX_NEIGHBORS:
                        random.seed(self.seed + node_idx)
                        neighbors = random.sample(neighbors, MAX_NEIGHBORS)
                    neighbors_dict[net_name] = torch.tensor(neighbors, dtype=torch.long)
                else:
                    neighbors_dict[net_name] = torch.tensor([node_idx], dtype=torch.long)

            all_neighbors[node_idx] = neighbors_dict

        return all_neighbors

    def __len__(self):
        return len(self.valid_genes)

    def __getitem__(self, idx):
        gene_id = self.valid_genes[idx]
        gene_idx = self.valid_gene_indices[idx]
        expression = self.expression_dict.get(gene_id, float('nan'))

        neighbor_dict = self.all_neighbors[gene_idx]

        return {
            'gene_id': gene_id,
            'gene_idx': gene_idx,
            'neighbor_indices': neighbor_dict,
            'expression': torch.tensor(expression, dtype=torch.float32),
            'has_expression': not np.isnan(expression)
        }


def gat_collate_fn(batch):
    gene_ids = [item['gene_id'] for item in batch]
    gene_indices = torch.LongTensor([item['gene_idx'] for item in batch])
    has_expression = torch.BoolTensor([item['has_expression'] for item in batch])

    neighbor_indices = [item['neighbor_indices'] for item in batch]
    expressions = torch.stack([item['expression'] for item in batch])

    return {
        'gene_ids': gene_ids,
        'gene_indices': gene_indices,
        'neighbor_indices': neighbor_indices,
        'expressions': expressions,
        'has_expression': has_expression
    }


# =================================================================
# GAT训练器
# =================================================================
class GATDeepCRETrainer:
    def __init__(self, model, model_name, device='cpu', learning_rate=1e-4,
                 patience=15, min_lr=1e-6, seed=42):
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device
        self.seed = seed

        self.all_embeddings = None
        self.ppi_edge_index = None
        self.tf_edge_index = None
        self.gcn_edge_index = None
        self.num_nodes = 0

        set_seed(seed)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=1e-3,
            betas=(0.9, 0.999)
        )

        self.criterion = nn.HuberLoss(reduction='none', delta=1.0)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            min_lr=min_lr
        )

        self.patience = patience
        self.best_loss = float('inf')
        self.counter = 0
        self.best_model_state = None
        self.best_epoch = 0

        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []

        self.scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    def set_graph_data(self, all_embeddings, ppi_edge_index=None, tf_edge_index=None, gcn_edge_index=None):
        self.all_embeddings = all_embeddings
        self.num_nodes = len(all_embeddings) if all_embeddings is not None else 0

        # 过滤非法索引
        if ppi_edge_index is not None and self.num_nodes > 0 and ppi_edge_index.numel() > 0:
            valid_mask = (ppi_edge_index[0] < self.num_nodes) & (ppi_edge_index[1] < self.num_nodes)
            if (~valid_mask).sum().item() > 0:
                print(f"   ⚠️ PPI 网络过滤了 {(~valid_mask).sum().item()} 条非法边")
            self.ppi_edge_index = ppi_edge_index[:, valid_mask]
        else:
            self.ppi_edge_index = ppi_edge_index

        if tf_edge_index is not None and self.num_nodes > 0 and tf_edge_index.numel() > 0:
            valid_mask = (tf_edge_index[0] < self.num_nodes) & (tf_edge_index[1] < self.num_nodes)
            if (~valid_mask).sum().item() > 0:
                print(f"   ⚠️ TF 网络过滤了 {(~valid_mask).sum().item()} 条非法边")
            self.tf_edge_index = tf_edge_index[:, valid_mask]
        else:
            self.tf_edge_index = tf_edge_index

        if gcn_edge_index is not None and self.num_nodes > 0 and gcn_edge_index.numel() > 0:
            valid_mask = (gcn_edge_index[0] < self.num_nodes) & (gcn_edge_index[1] < self.num_nodes)
            if (~valid_mask).sum().item() > 0:
                print(f"   ⚠️ GCN 网络过滤了 {(~valid_mask).sum().item()} 条非法边")
            self.gcn_edge_index = gcn_edge_index[:, valid_mask]
        else:
            self.gcn_edge_index = gcn_edge_index

        print(f"   📊 最终图数据状态:")
        print(f"      PPI 边数: {self.ppi_edge_index.shape[1] if self.ppi_edge_index is not None else 0}")
        print(f"      TF 边数: {self.tf_edge_index.shape[1] if self.tf_edge_index is not None else 0}")
        print(f"      GCN 边数: {self.gcn_edge_index.shape[1] if self.gcn_edge_index is not None else 0}")

    def _extract_subgraphs(self, unique_nodes, device):
        unique_nodes_cpu = unique_nodes.cpu()

        if self.ppi_edge_index is not None and self.ppi_edge_index.numel() > 0:
            ppi_sub, _ = subgraph(
                unique_nodes_cpu,
                self.ppi_edge_index.cpu(),
                relabel_nodes=True,
                num_nodes=self.num_nodes
            )
            ppi_sub = ppi_sub.to(device)
        else:
            ppi_sub = torch.zeros((2, 0), device=device, dtype=torch.long)

        if self.tf_edge_index is not None and self.tf_edge_index.numel() > 0:
            tf_sub, _ = subgraph(
                unique_nodes_cpu,
                self.tf_edge_index.cpu(),
                relabel_nodes=True,
                num_nodes=self.num_nodes
            )
            tf_sub = tf_sub.to(device)
        else:
            tf_sub = torch.zeros((2, 0), device=device, dtype=torch.long)

        if self.gcn_edge_index is not None and self.gcn_edge_index.numel() > 0:
            gcn_sub, _ = subgraph(
                unique_nodes_cpu,
                self.gcn_edge_index.cpu(),
                relabel_nodes=True,
                num_nodes=self.num_nodes
            )
            gcn_sub = gcn_sub.to(device)
        else:
            gcn_sub = torch.zeros((2, 0), device=device, dtype=torch.long)

        return ppi_sub, tf_sub, gcn_sub

    def _prepare_batch_for_model(self, batch):
        gene_indices = batch['gene_indices'].to(self.device)
        neighbor_indices = batch['neighbor_indices']
        expressions = batch['expressions'].to(self.device)
        has_expression = batch['has_expression'].to(self.device)

        all_nodes = gene_indices.clone()
        for n_dict in neighbor_indices:
            for net_name in ['ppi', 'tf', 'gcn']:
                if net_name in n_dict:
                    all_nodes = torch.cat([all_nodes, n_dict[net_name].to(self.device)])

        unique_nodes = torch.unique(all_nodes)
        valid_mask = unique_nodes < self.num_nodes
        unique_nodes = unique_nodes[valid_mask]

        if len(unique_nodes) == 0:
            return {
                'x': torch.zeros((1, self.all_embeddings.size(1)), device=self.device),
                'target_local_indices': torch.tensor([], device=self.device, dtype=torch.long),
                'expressions': expressions,
                'has_expression': torch.zeros_like(has_expression)
            }

        x = self.all_embeddings[unique_nodes.cpu()].to(self.device)
        node_mapping = {node.item(): i for i, node in enumerate(unique_nodes)}

        ppi_sub, tf_sub, gcn_sub = self._extract_subgraphs(unique_nodes, self.device)

        if hasattr(self.model, 'set_subgraphs'):
            self.model.set_subgraphs(ppi_sub, tf_sub, gcn_sub)

        target_local_indices = []
        valid_indices_mask = []
        for idx in gene_indices:
            idx_item = idx.item()
            if idx_item in node_mapping:
                target_local_indices.append(node_mapping[idx_item])
                valid_indices_mask.append(True)
            else:
                target_local_indices.append(0)
                valid_indices_mask.append(False)

        target_local_indices = torch.tensor(target_local_indices, device=self.device)
        valid_indices_mask = torch.tensor(valid_indices_mask, device=self.device)

        return {
            'x': x,
            'target_local_indices': target_local_indices,
            'expressions': expressions,
            'has_expression': has_expression & valid_indices_mask
        }

    def train_epoch(self, train_loader, epoch):
        self.model.train()
        total_loss = 0
        num_valid_samples = 0
        all_preds = []
        all_targets = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1} Training", leave=False)
        for batch_idx, batch in enumerate(pbar):
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                prepared = self._prepare_batch_for_model(batch)

                x = prepared['x']
                target_local_indices = prepared['target_local_indices']
                expressions = prepared['expressions']
                has_expression = prepared['has_expression']

                if not has_expression.any():
                    continue

                self.optimizer.zero_grad()

                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    outputs, _ = self.model(x)

                    if target_local_indices.numel() > 0:
                        outputs = outputs[target_local_indices]
                    outputs = outputs.reshape(-1)

                    valid_outputs = outputs[has_expression]
                    valid_targets = expressions[has_expression]

                    loss_values = self.criterion(valid_outputs, valid_targets)
                    loss = loss_values.mean()

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                total_loss += loss.item() * has_expression.sum().item()
                num_valid_samples += has_expression.sum().item()

                all_preds.extend(valid_outputs.detach().cpu().numpy())
                all_targets.extend(valid_targets.cpu().numpy())

                pbar.set_postfix({'loss': loss.item(), 'valid': has_expression.sum().item()})

            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"    GPU OOM at batch {batch_idx}, skipping...")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    raise e

        avg_loss = total_loss / num_valid_samples if num_valid_samples > 0 else float('inf')
        train_pearson = pearsonr(all_preds, all_targets)[0] if len(all_preds) > 1 else 0.0

        return avg_loss, train_pearson

    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0
        num_valid_samples = 0
        all_preds = []
        all_targets = []
        all_gene_ids = []

        val_stats = {
            'total_genes': 0,
            'genes_with_prediction': 0,
            'genes_without_prediction': 0,
        }

        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Validation", leave=False)
            for batch in pbar:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                prepared = self._prepare_batch_for_model(batch)

                x = prepared['x']
                target_local_indices = prepared['target_local_indices']
                expressions = prepared['expressions']
                has_expression = prepared['has_expression']

                if not has_expression.any():
                    val_stats['genes_without_prediction'] += len(has_expression)
                    continue

                outputs, _ = self.model(x)

                if target_local_indices.numel() > 0:
                    outputs = outputs[target_local_indices]
                outputs = outputs.reshape(-1)

                valid_outputs = outputs[has_expression]
                valid_targets = expressions[has_expression]

                loss_values = self.criterion(valid_outputs, valid_targets)
                loss = loss_values.mean()

                total_loss += loss.item() * has_expression.sum().item()
                num_valid_samples += has_expression.sum().item()
                val_stats['genes_with_prediction'] += has_expression.sum().item()
                val_stats['total_genes'] += len(has_expression)

                all_preds.extend(valid_outputs.cpu().numpy())
                all_targets.extend(valid_targets.cpu().numpy())

                batch_gene_ids = batch['gene_ids']
                for i, valid in enumerate(has_expression.cpu().numpy()):
                    if valid:
                        all_gene_ids.append(batch_gene_ids[i])

        avg_loss = total_loss / num_valid_samples if num_valid_samples > 0 else float('inf')

        return avg_loss, np.array(all_preds), np.array(all_targets), all_gene_ids, val_stats

    def train(self, train_loader, val_loader, epochs=100):
        for epoch in range(epochs):
            train_loss, train_pearson = self.train_epoch(train_loader, epoch)
            self.train_losses.append(train_loss)

            val_loss, val_preds, val_targets, val_gene_ids, val_stats = self.validate(val_loader)
            self.val_losses.append(val_loss)

            current_lr = self.optimizer.param_groups[0]['lr']
            self.learning_rates.append(current_lr)

            self.scheduler.step(val_loss)

            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.best_epoch = epoch
                self.counter = 0
                self.best_model_state = self.model.state_dict().copy()
                print(f"  ✅ Epoch {epoch + 1}: 新的最佳验证损失 {val_loss:.6f}")
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    print(f"  🚨 Early stopping at epoch {epoch + 1}")
                    print(f"     Best val loss: {self.best_loss:.6f} at epoch {self.best_epoch + 1}")
                    break

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  📊 Epoch {epoch + 1}/{epochs}: "
                      f"Train Loss: {train_loss:.6f}, "
                      f"Val Loss: {val_loss:.6f}, "
                      f"LR: {current_lr:.6f}, "
                      f"Train Pearson: {train_pearson:.4f}")

        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)

        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates,
            'best_epoch': self.best_epoch,
            'best_val_loss': self.best_loss,
            'seed': self.seed,
        }


# =================================================================
# 评估函数
# =================================================================
def evaluate_regression(y_true, y_pred):
    results = {}

    mse = mean_squared_error(y_true, y_pred)
    results['mse'] = float(mse)
    results['rmse'] = float(np.sqrt(mse))
    results['mae'] = float(mean_absolute_error(y_true, y_pred))
    results['r2'] = float(r2_score(y_true, y_pred))

    if len(y_true) > 1:
        try:
            pearson_corr, pearson_p = pearsonr(y_true, y_pred)
            results['pearson_corr'] = float(pearson_corr)
            results['pearson_p'] = float(pearson_p)
        except:
            results['pearson_corr'] = 0.0
            results['pearson_p'] = 1.0

        try:
            spearman_corr, spearman_p = spearmanr(y_true, y_pred)
            results['spearman_corr'] = float(spearman_corr)
            results['spearman_p'] = float(spearman_p)
        except:
            results['spearman_corr'] = 0.0
            results['spearman_p'] = 1.0

        residuals = y_pred - y_true
        results['residual_mean'] = float(np.mean(residuals))
        results['residual_std'] = float(np.std(residuals))

        residual_var = float(np.var(residuals))
        y_var = float(np.var(y_true))
        results['explained_variance'] = float(1 - residual_var / y_var) if y_var > 0 else 0.0
    else:
        results['pearson_corr'] = 0.0
        results['spearman_corr'] = 0.0

    results['num_samples'] = int(len(y_true))
    return results


# =================================================================
# 主训练类
# =================================================================
class HGNTExperiment:
    def __init__(self,
                 output_dir='Results_HGNT_Plant_AgroNT',
                 batch_size=32,
                 epochs=100,
                 learning_rate=1e-4,
                 patience=15,
                 seed=42,
                 analyze_only=False,
                 train_ratio=0.7,
                 val_ratio=0.15,
                 test_ratio=0.15,
                 tissue='leaf'):

        self.output_dir = output_dir
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.patience = patience
        self.seed = seed
        self.analyze_only = analyze_only
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.tissue = tissue

        set_seed(seed)

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'models'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'predictions'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'logs'), exist_ok=True)

        self.all_results = []

    def convert_for_json(self, obj):
        if isinstance(obj, dict):
            return {k: self.convert_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self.convert_for_json(item) for item in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        else:
            return obj

    def load_species_data(self, species):
        print(f"\n🔍 加载 {species} 数据 (组织: {self.tissue})...")

        embed_data = load_nt_embeddings(species)
        if embed_data is None:
            return None

        num_nodes = len(embed_data['gene_ids'])

        # 加载表达量数据
        expr_dict, _ = load_expression_data(species, self.tissue)
        if expr_dict is None:
            return None

        # 加载网络文件
        ppi_edge_index = load_network(species, 'ppi', num_nodes, embed_data['gene_ids'])
        tf_edge_index = load_network(species, 'tf', num_nodes, embed_data['gene_ids'])
        gcn_edge_index = load_network(species, 'gcn', num_nodes, embed_data['gene_ids'])

        # 构建表达量字典
        expression_dict = build_expression_dict(embed_data['gene_ids'], expr_dict)

        gtf_path = data_path(SPECIES_GTF_MAP[species])
        gene_to_chrom = parse_gtf_gene_chromosomes(gtf_path)
        gene_chromosomes = []
        nuclear_targets = 0
        missing_chrom = 0
        for gene_id in embed_data['gene_ids']:
            chrom = gene_to_chrom.get(gene_id, gene_to_chrom.get(str(gene_id).split('.')[0]))
            norm = normalize_chromosome(chrom)
            if norm and is_nuclear_chromosome(norm, species):
                nuclear_targets += 1
                gene_chromosomes.append(norm)
            else:
                if chrom is None:
                    missing_chrom += 1
                gene_chromosomes.append(None)
        print(f"   GTF染色体映射: 核染色体基因 {nuclear_targets}, 缺失染色体信息 {missing_chrom}")

        data_dict = {
            'embeddings': embed_data['embeddings'],
            'expression_dict': expression_dict,
            'gene_ids': embed_data['gene_ids'],
            'gene_chromosomes': gene_chromosomes,
            'ppi_edge_index': ppi_edge_index,
            'tf_edge_index': tf_edge_index,
            'gcn_edge_index': gcn_edge_index,
            'num_genes': num_nodes,
            'num_genes_with_expression': sum(1 for v in expression_dict.values() if not np.isnan(v))
        }

        print(f"\n📊 数据统计:")
        print(f"   embeddings形状: {data_dict['embeddings'].shape}")
        print(f"   基因总数: {data_dict['num_genes']}")
        print(f"   有表达值基因: {data_dict['num_genes_with_expression']}")

        return data_dict

    def prepare_datasets(self, data_dict, species):
        print(f"\n  准备训练/验证/测试数据集（按整条染色体划分）...")

        gene_ids = data_dict['gene_ids']
        gene_chromosomes = data_dict.get('gene_chromosomes', [None] * len(gene_ids))
        expression_dict = data_dict['expression_dict']

        target_indices = []
        target_chromosomes = []
        for idx, (gene_id, chrom) in enumerate(zip(gene_ids, gene_chromosomes)):
            expr = expression_dict.get(gene_id, float('nan'))
            if chrom is not None and not np.isnan(expr):
                target_indices.append(idx)
                target_chromosomes.append(chrom)

        train_chroms, val_chroms, test_chroms = split_chromosomes(
            target_chromosomes, seed=self.seed,
            train_ratio=self.train_ratio, val_ratio=self.val_ratio, test_ratio=self.test_ratio
        )
        train_set, val_set, test_set = set(train_chroms), set(val_chroms), set(test_chroms)
        train_indices = [i for i in target_indices if gene_chromosomes[i] in train_set]
        val_indices = [i for i in target_indices if gene_chromosomes[i] in val_set]
        test_indices = [i for i in target_indices if gene_chromosomes[i] in test_set]

        train_genes = [gene_ids[i] for i in train_indices]
        val_genes = [gene_ids[i] for i in val_indices]
        test_genes = [gene_ids[i] for i in test_indices]

        total_targets = len(target_indices)
        print(f"    训练染色体: {train_chroms}")
        print(f"    验证染色体: {val_chroms}")
        print(f"    测试染色体: {test_chroms}")
        print(f"    可用核染色体监督基因: {total_targets}")
        print(f"    训练集: {len(train_genes)} 个基因 ({len(train_genes) / total_targets:.1%})")
        print(f"    验证集: {len(val_genes)} 个基因 ({len(val_genes) / total_targets:.1%})")
        print(f"    测试集: {len(test_genes)} 个基因 ({len(test_genes) / total_targets:.1%})")

        if len(train_genes) == 0 or len(val_genes) == 0 or len(test_genes) == 0:
            return None, None, None

        self.current_split_info = {
            'train_chromosomes': train_chroms,
            'val_chromosomes': val_chroms,
            'test_chromosomes': test_chroms,
        }

        train_dataset = GATDeepCREDataset(
            data_dict['embeddings'],
            data_dict['ppi_edge_index'], data_dict['tf_edge_index'], data_dict['gcn_edge_index'],
            data_dict['expression_dict'],
            data_dict['gene_ids'],
            train_genes, seed=self.seed
        )

        val_dataset = GATDeepCREDataset(
            data_dict['embeddings'],
            data_dict['ppi_edge_index'], data_dict['tf_edge_index'], data_dict['gcn_edge_index'],
            data_dict['expression_dict'],
            data_dict['gene_ids'],
            val_genes, seed=self.seed + 1
        )

        test_dataset = GATDeepCREDataset(
            data_dict['embeddings'],
            data_dict['ppi_edge_index'], data_dict['tf_edge_index'], data_dict['gcn_edge_index'],
            data_dict['expression_dict'],
            data_dict['gene_ids'],
            test_genes, seed=self.seed + 2
        )

        return train_dataset, val_dataset, test_dataset

    def train_model(self, species, train_dataset, val_dataset, test_dataset, data_dict, model_name='m3'):
        print(f"\n  🔬 训练 {species.upper()} ({self.tissue}) - 模型 {model_name}")
        print(f"  {'-' * 50}")

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=False,
            drop_last=True,
            collate_fn=gat_collate_fn,
            generator=torch.Generator().manual_seed(self.seed)
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size * 2,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            collate_fn=gat_collate_fn
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size * 2,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            collate_fn=gat_collate_fn
        )

        input_dim = data_dict['embeddings'].size(1)
        model = build_model(input_dim=input_dim)
        print(f"  ✅ 成功构建模型: HG-NT（三路可学习权重融合）, 输入维度: {input_dim}")

        total_params = sum(p.numel() for p in model.parameters())
        print(f"  📊 模型参数: {total_params:,}")

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"  🔧 使用设备: {device}")

        trainer = GATDeepCRETrainer(
            model, model_name, device=device,
            learning_rate=self.learning_rate,
            patience=self.patience,
            seed=self.seed
        )

        trainer.set_graph_data(
            all_embeddings=data_dict['embeddings'],
            ppi_edge_index=data_dict['ppi_edge_index'],
            tf_edge_index=data_dict['tf_edge_index'],
            gcn_edge_index=data_dict['gcn_edge_index']
        )

        print(f"  🚀 开始训练...")

        training_history = trainer.train(
            train_loader, val_loader,
            epochs=self.epochs
        )

        val_loss, val_preds, val_targets, val_gene_ids, val_stats = trainer.validate(val_loader)
        test_loss, test_preds, test_targets, test_gene_ids, test_stats = trainer.validate(test_loader)

        val_evaluation = evaluate_regression(val_targets, val_preds)
        test_evaluation = evaluate_regression(test_targets, test_preds)
        fusion_weights = F.softmax(model.fusion_logits.detach(), dim=0).cpu().tolist()

        results = {
            'species': species,
            'tissue': self.tissue,
            'model_name': 'HGNT',
            'best_epoch': training_history['best_epoch'] + 1,
            'best_val_loss': float(training_history['best_val_loss']),
            'num_train_genes': len(train_dataset),
            'num_val_genes': len(val_dataset),
            'num_test_genes': len(test_dataset),
            'model_params': total_params,
            'max_neighbors': MAX_NEIGHBORS,
            'random_seed': self.seed,
            'split_mode': 'chromosome_split',
            'train_chromosomes': self.current_split_info.get('train_chromosomes', []),
            'val_chromosomes': self.current_split_info.get('val_chromosomes', []),
            'test_chromosomes': self.current_split_info.get('test_chromosomes', []),
            'validation': val_evaluation,
            'test': test_evaluation,
            'fusion_type': 'learnable_weighted_sum_softmax',
            'ppi_weight': float(fusion_weights[0]),
            'tf_weight': float(fusion_weights[1]),
            'gcn_weight': float(fusion_weights[2]),
        }

        self._print_evaluation_summary(results)
        self._save_predictions(species, model_name, val_gene_ids, val_targets, val_preds,
                               test_gene_ids, test_targets, test_preds, results)
        self._save_model(species, model_name, model, trainer, results)
        self._save_training_history(species, model_name, training_history)

        return results

    def _print_evaluation_summary(self, results):
        print("\n" + "=" * 70)
        print(f"📈 模型性能评估 - {results['model_name']} ({results['tissue']})")
        print("=" * 70)

        print("\n📊 验证集性能:")
        val = results['validation']
        print(f"  R²: {val['r2']:.6f}")
        print(f"  Pearson: {val['pearson_corr']:.6f}")
        print(f"  Spearman: {val['spearman_corr']:.6f}")
        print(f"  RMSE: {val['rmse']:.6f}")

        print("\n📊 测试集性能:")
        test = results['test']
        print(f"  R²: {test['r2']:.6f}")
        print(f"  Pearson: {test['pearson_corr']:.6f}")
        print(f"  Spearman: {test['spearman_corr']:.6f}")
        print(f"  RMSE: {test['rmse']:.6f}")

    def _save_predictions(self, species, model_name,
                          val_gene_ids, val_targets, val_preds,
                          test_gene_ids, test_targets, test_preds, metrics):
        pred_dir = os.path.join(self.output_dir, 'predictions')
        os.makedirs(pred_dir, exist_ok=True)

        val_pred_df = pd.DataFrame({
            'gene_id': val_gene_ids,
            'true_expression': val_targets,
            'predicted_expression': val_preds,
            'set': 'validation'
        })

        test_pred_df = pd.DataFrame({
            'gene_id': test_gene_ids,
            'true_expression': test_targets,
            'predicted_expression': test_preds,
            'set': 'test'
        })

        all_pred_df = pd.concat([val_pred_df, test_pred_df], ignore_index=True)

        pred_file = os.path.join(pred_dir, f'{species}_{self.tissue}_{model_name}_seed{self.seed}_predictions.csv')
        all_pred_df.to_csv(pred_file, index=False)

        metrics_file = os.path.join(pred_dir, f'{species}_{self.tissue}_{model_name}_seed{self.seed}_metrics.json')
        with open(metrics_file, 'w') as f:
            json.dump(self.convert_for_json(metrics), f, indent=2)

        print(f"  💾 预测结果已保存: {pred_file}")

    def _save_model(self, species, model_name, model, trainer, metrics):
        model_dir = os.path.join(self.output_dir, 'models')
        os.makedirs(model_dir, exist_ok=True)

        model_file = os.path.join(model_dir, f'{species}_{self.tissue}_{model_name}_seed{self.seed}_best.pth')

        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'metrics': metrics,
            'species': species,
            'tissue': self.tissue,
            'model_name': 'HGNT',
        }, model_file)

        print(f"  💾 模型已保存: {model_file}")

    def _save_training_history(self, species, model_name, history):
        log_dir = os.path.join(self.output_dir, 'logs')
        os.makedirs(log_dir, exist_ok=True)

        history_file = os.path.join(log_dir, f'{species}_{self.tissue}_{model_name}_seed{self.seed}_history.json')

        with open(history_file, 'w') as f:
            json.dump(self.convert_for_json(history), f, indent=2)

    def train_species(self, species):
        print(f"\n{'=' * 60}")
        print(f"🌿 处理物种: {species.upper()} (组织: {self.tissue})")
        print(f"{'=' * 60}")

        data_dict = self.load_species_data(species)
        if data_dict is None:
            print(f"⚠️ 跳过 {species}: 数据加载失败")
            return False

        if self.analyze_only:
            return True

        print(f"\n{'=' * 50}")
        print(f"🤖 训练模型: HG-NT（三路可学习权重融合）")
        print(f"{'=' * 50}")

        train_dataset, val_dataset, test_dataset = self.prepare_datasets(data_dict, species)

        if train_dataset is None:
            return False

        result = self.train_model(
            species, train_dataset, val_dataset, test_dataset, data_dict, 'hgnt'
        )

        if result is not None:
            self.all_results.append(result)

        return True

    def train_all_species(self):
        print(f"\n{'=' * 80}")
        print(f"🌱 开始训练 - 植物版 HG-NT（三路可学习权重融合）")
        print(f"种子: {self.seed}")
        print(f"组织: {self.tissue}")
        print(f"输出目录: {self.output_dir}")
        print(f"{'=' * 80}")
        print(f"\n📋 模型架构说明:")
        print(f"  HG-NT: PPI、TF、GCN三路可学习Softmax权重融合")
        print(f"  三路GCN分别处理PPI、TF、GCN网络，然后按可学习权重加权融合")
        print(f"{'=' * 80}")

        config = {
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'learning_rate': self.learning_rate,
            'patience': self.patience,
            'max_neighbors': MAX_NEIGHBORS,
            'random_seed': self.seed,
            'tissue': self.tissue,
            'model': 'HGNT',
            'train_val_test_split': {
                'train_ratio': self.train_ratio,
                'val_ratio': self.val_ratio,
                'test_ratio': self.test_ratio
            },
            'timestamp': datetime.now().isoformat()
        }

        config_file = os.path.join(self.output_dir, 'logs', f'experiment_config_{self.tissue}.json')
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)

        species_list = SPECIES_LIST
        for species in species_list:
            self.train_species(species)

        if not self.analyze_only and self.all_results:
            self._generate_final_report()

    def _generate_final_report(self):
        if not self.all_results:
            return

        print(f"\n{'=' * 80}")
        print(f"📊 最终实验报告 - 植物版 HG-NT (组织: {self.tissue})")
        print(f"{'=' * 80}")

        report_data = []
        for result in self.all_results:
            report_data.append({
                'species': result['species'],
                'tissue': result.get('tissue', self.tissue),
                'model_name': result['model_name'],
                'test_r2': result['test']['r2'],
                'test_pearson': result['test']['pearson_corr'],
                'test_spearman': result['test']['spearman_corr'],
                'test_rmse': result['test']['rmse'],
                'ppi_weight': result['ppi_weight'],
                'tf_weight': result['tf_weight'],
                'gcn_weight': result['gcn_weight'],
                'train_chromosomes': ','.join(result.get('train_chromosomes', [])),
                'val_chromosomes': ','.join(result.get('val_chromosomes', [])),
                'test_chromosomes': ','.join(result.get('test_chromosomes', [])),
            })

        summary_df = pd.DataFrame(report_data)

        print(f"\n📈 模型 HG-NT 性能对比:")
        for _, row in summary_df.iterrows():
            print(f"  {row['species'].upper()}: "
                  f"R²={row['test_r2']:.4f}, "
                  f"Pearson={row['test_pearson']:.4f}, "
                  f"Spearman={row['test_spearman']:.4f}, "
                  f"RMSE={row['test_rmse']:.4f}")

        report_file = os.path.join(self.output_dir, f'final_report_{self.tissue}_seed{self.seed}.csv')
        summary_df.to_csv(report_file, index=False)
        print(f"\n📄 完整报告已保存: {report_file}")


# =================================================================
# 主函数
# =================================================================
def main():
    parser = argparse.ArgumentParser(description='HG-NT - 植物版三路可学习权重融合')

    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=None, help='只跑一个随机种子；不指定则使用 --seeds')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 456, 1024], help='随机种子列表，默认: 42 456 1024')
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--output_dir', type=str, default='Results_LabelMeanLog2/HGNT_Plant_AgroNT')
    parser.add_argument('--analyze_only', action='store_true')
    parser.add_argument('--species', type=str, default='all',
                        choices=['zea', 'sol', 'ara', 'sor', 'all'])
    parser.add_argument('--tissue', type=str, default='leaf',
                        choices=['leaf', 'root'], help='组织类型: leaf 或 root')
    parser.add_argument('--train_ratio', type=float, default=0.7, help='训练集比例')
    parser.add_argument('--val_ratio', type=float, default=0.15, help='验证集比例')
    parser.add_argument('--test_ratio', type=float, default=0.15, help='测试集比例')

    args = parser.parse_args()

    # 验证比例之和为1
    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-6:
        print(f"❌ 错误: 训练/验证/测试集比例之和必须为1，当前和为 {args.train_ratio + args.val_ratio + args.test_ratio}")
        return

    print("🔧 训练配置:")
    print(f"  模型: HG-NT（三路可学习权重融合）")
    print(f"  种子: {args.seed if args.seed is not None else args.seeds}")
    print(f"  组织: {args.tissue}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  数据划分: 训练 {args.train_ratio:.0%} / 验证 {args.val_ratio:.0%} / 测试 {args.test_ratio:.0%}")
    print(f"\n🎯 模型架构说明:")
    print(f"  HG-NT: PPI、TF、GCN三路可学习Softmax权重融合")
    print(f"  三路GCN分别处理PPI、TF、GCN网络，然后按可学习权重加权融合")

    if not os.path.exists(EMBEDDING_DIR):
        print(f"❌ embeddings目录不存在: {EMBEDDING_DIR}")
        return

    if not os.path.exists(TPM_DIR):
        print(f"❌ TPM目录不存在: {TPM_DIR}")
        return

    seeds = [args.seed] if args.seed is not None else args.seeds
    for seed in seeds:
        print(f"\n{'#' * 80}")
        print(f"🎲 开始 HG-NT 训练 seed={seed}")
        print(f"{'#' * 80}")
        trainer = HGNTExperiment(
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            patience=args.patience,
            seed=seed,
            analyze_only=args.analyze_only,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            tissue=args.tissue
        )

        if args.species == 'all':
            trainer.train_all_species()
        else:
            trainer.train_species(args.species)



if __name__ == "__main__":
    main()

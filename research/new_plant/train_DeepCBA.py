"""
DeepCBA模型训练 - 基于DeepCRE框架，只替换模型，其他全保留
完全保持 train_DeepCRE.py 的训练策略、过滤逻辑、验证方法

关键修改点：
1. 模型替换为 DeepCBAExactReproduction
2. 序列长度从3000改为6000（PPI配对）
3. 只过滤基因A是否为核染色体，不管基因B
4. 使用留一染色体验证
5. 适配所有PPI模式（strict/loose/all）

新增：
- 支持指定物种训练 (--species)
- 详细的文件加载错误反馈
- 支持自我复制基因（all模式）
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
from plant_expression_labels import TARGET_COLUMN, prepare_expression_targets, resolve_expression_file
import warnings
import json
from datetime import datetime
from tqdm import tqdm
import re
from chromosome_split import split_chromosomes
import random

warnings.filterwarnings('ignore')


# =================================================================
# 固定随机种子函数 (完全保留)
# =================================================================
def set_seed(seed=42):
    """设置随机种子以确保结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"✅ 随机种子已设置为: {seed}")


# =================================================================
# 物种配置 (完全保留)
# =================================================================
SPECIES_CONFIG = {
    'zea': {
        'name': 'zea',
        'full_name': 'zea_mays',
        'gene_model': 'gene_models/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.52.gtf',
        'genome': 'genomes/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/zea_counts.csv',
        'expression_root': 'tpm_counts/zea_root_counts.csv',
        'max_nuclear_chrom': 10,
    },
    'sol': {
        'name': 'solanum',
        'full_name': 'solanum_lycopersicum',
        'gene_model': 'gene_models/Solanum_lycopersicum.SL3.0.52.gtf',
        'genome': 'genomes/Solanum_lycopersicum.SL3.0.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/solanum_counts.csv',
        'expression_root': 'tpm_counts/solanum_root_counts.csv',
        'max_nuclear_chrom': 12,
    },
    'ara': {
        'name': 'arabidopsis',
        'full_name': 'arabidopsis_thaliana',
        'gene_model': 'gene_models/Arabidopsis_thaliana.TAIR10.52.gtf',
        'genome': 'genomes/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/arabidopsis_counts.csv',
        'expression_root': 'tpm_counts/arabidopsis_root_counts.csv',
        'max_nuclear_chrom': 5,
    },
    'sor': {
        'name': 'sbicolor',
        'full_name': 'sorghum_bicolor',
        'gene_model': 'gene_models/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.52.gtf',
        'genome': 'genomes/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/sbicolor_counts.csv',
        'expression_root': 'tpm_counts/sbicolor_root_counts.csv',
        'max_nuclear_chrom': 10,
    }
}


# =================================================================
# 染色体处理函数 (完全保留，只过滤基因A)
# =================================================================
def normalize_chromosome(chromosome):
    """标准化染色体格式"""
    if pd.isna(chromosome):
        return None
    chrom_str = str(chromosome).strip()

    if chrom_str.lower().startswith('chr'):
        chrom_str = chrom_str[3:].strip()

    if chrom_str.isdigit():
        return str(int(chrom_str))

    match = re.match(r'^\d+$', chrom_str)
    if match:
        return match.group()

    roman_to_num = {
        'i': '1', 'ii': '2', 'iii': '3', 'iv': '4', 'v': '5',
        'vi': '6', 'vii': '7', 'viii': '8', 'ix': '9', 'x': '10',
        'xi': '11', 'xii': '12'
    }
    chrom_lower = chrom_str.lower()
    if chrom_lower in roman_to_num:
        return roman_to_num[chrom_lower]

    chrom_match = re.match(r'^chromosome\s*(\d+)$', chrom_str, re.IGNORECASE)
    if chrom_match:
        return chrom_match.group(1)

    invalid_patterns = ['sc', 'ctg', 'scaffold', 'contig', 'random', 'un', 'supercontig']
    if any(pattern in chrom_str.lower() for pattern in invalid_patterns):
        return None

    return None


def is_nuclear_chromosome(chromosome, species_name):
    """判断是否为核染色体"""
    chrom_str = str(chromosome).strip()
    chrom_normalized = normalize_chromosome(chrom_str)

    if not chrom_normalized:
        return False

    try:
        chrom_num = int(chrom_normalized)
        if species_name in ['arabidopsis', 'ara']:
            return 1 <= chrom_num <= 5
        elif species_name in ['zea', 'zea_mays']:
            return 1 <= chrom_num <= 10
        elif species_name in ['solanum', 'sol']:
            return 1 <= chrom_num <= 12
        elif species_name in ['sbicolor', 'sor', 'sorghum']:
            return 1 <= chrom_num <= 10
        else:
            return 1 <= chrom_num <= 20
    except:
        return False


def preprocess_expression_data(tpm_df):
    return prepare_expression_targets(tpm_df).set_index('gene_id')


def parse_gtf_for_gene_info(gtf_file, target_genes):
    """从GTF解析基因位置信息（只解析目标基因）"""
    gene_info = {}
    target_set = set(target_genes)

    with open(gtf_file, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) < 9:
                continue

            feature = parts[2]
            if feature != 'gene':
                continue

            attributes = parts[8]
            gene_id = None
            for attr in attributes.split(';'):
                attr = attr.strip()
                if attr.startswith('gene_id'):
                    if '"' in attr:
                        gene_id = attr.split('"')[1]
                    else:
                        gene_id = attr.split(' ')[1]
                    break

            if gene_id and gene_id in target_set:
                gene_info[gene_id] = {
                    'chromosome': parts[0],
                    'start': int(parts[3]),
                    'end': int(parts[4]),
                    'strand': parts[6],
                    'gene_id': gene_id
                }

    return gene_info


# =================================================================
# DeepCBA模型 - 精确移植自原始ppi_model.py
# 输入: [batch, 4, 6000] -> 内部转换为 [batch, 1, 4, 6000]
# =================================================================
class DeepCBAExactReproduction(nn.Module):
    """
    DeepCBA模型 v5.3 生产环境版
    策略：
    1. 恢复独立分支 (Independent Branches): 分别定义 branch_a/b，保证特征提取容量。
    2. 锁定 BN 稳定性 (affine=True): 解决番茄等物种量程漂移导致的 R² 为负问题。
    3. 维持池化对齐 (ceil_mode=True): 完美复现 6 时间步。
    """

    def __init__(self):
        super(DeepCBAExactReproduction, self).__init__()

        # 恢复为独立分支以确保足够的模型容量
        self.branch_a = self._make_branch()
        self.branch_b = self._make_branch()

        self.lstm_hidden_size = 128
        # 恢复独立 LSTM 以学习基因 A 和 B 不同的时序依赖
        self.lstm_a = nn.LSTM(64, 128, num_layers=1, bidirectional=True, batch_first=True)
        self.lstm_b = nn.LSTM(64, 128, num_layers=1, bidirectional=True, batch_first=True)

        self.flatten = nn.Flatten()
        self.dropout_fc = nn.Dropout(0.3)
        self.dense1 = nn.Linear(1536, 64)
        self.dense2 = nn.Linear(64, 1)

        self._initialize_weights()

    def _make_branch(self):
        """构建独立的分支块"""
        return nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(4, 8), padding=0),
            nn.BatchNorm2d(64, momentum=0.01, eps=0.001, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=(1, 8), padding=(0, 3)),
            nn.BatchNorm2d(64, momentum=0.01, eps=0.001, affine=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 8), stride=(1, 8), padding=0, ceil_mode=True),
            nn.Dropout(0.3),

            nn.Conv2d(64, 128, kernel_size=(1, 8), padding=(0, 3)),
            nn.BatchNorm2d(128, momentum=0.01, eps=0.001, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=(1, 8), padding=(0, 3)),
            nn.BatchNorm2d(128, momentum=0.01, eps=0.001, affine=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 8), stride=(1, 8), padding=0, ceil_mode=True),
            nn.Dropout(0.3),

            nn.Conv2d(128, 64, kernel_size=(1, 8), padding=(0, 3)),
            nn.BatchNorm2d(64, momentum=0.01, eps=0.001, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=(1, 8), padding=(0, 3)),
            nn.BatchNorm2d(64, momentum=0.01, eps=0.001, affine=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 8), stride=(1, 8), padding=0, ceil_mode=True),
            nn.Dropout(0.3),
        )

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                if m.affine:
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)

    def forward(self, x):
        if x.dim() == 3: x = x.unsqueeze(1)
        dna_a, dna_b = torch.split(x, 3000, dim=3)

        # 使用独立的分支处理 A 和 B
        conv_a = self.branch_a(dna_a)
        conv_b = self.branch_b(dna_b)

        batch_size = conv_a.size(0)
        feat_a, _ = self.lstm_a(conv_a.view(batch_size, 6, 64))
        feat_b, _ = self.lstm_b(conv_b.view(batch_size, 6, 64))

        # Attention - 保持 A 关注 B 的调控逻辑
        scores = torch.matmul(feat_a, feat_b.transpose(-2, -1)) / 16.0
        attn_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, feat_b)

        out = self.flatten(context)
        out = self.dropout_fc(out)
        out = F.relu(self.dense1(out))
        return self.dense2(out)


# =================================================================
# PPI配对数据集 - 增强版，支持所有PPI模式
# =================================================================
class PPIPairDataset(Dataset):
    """
    PPI配对序列数据集
    输入: [N, 4, 6000] - 预处理输出的序列张量
    标签: 基因A的表达量
    支持：strict/loose/all 模式，包括自我复制
    """

    def __init__(self, sequences_tensor, gene_ids, expression_values,
                 transform=None, augment=False, seed=42):
        """
        Args:
            sequences_tensor: [N, 4, 6000] - PPI配对序列
            gene_ids: 基因A的ID列表
            expression_values: 基因A的表达量值
            transform: 数据变换
            augment: 是否数据增强
            seed: 随机种子
        """
        self.sequences = sequences_tensor
        self.gene_ids = gene_ids
        self.expressions = torch.FloatTensor(expression_values)
        self.transform = transform
        self.augment = augment
        self.seed = seed

        if self.augment:
            self.rng = np.random.RandomState(seed)
            self.torch_rng = torch.Generator()
            self.torch_rng.manual_seed(seed)

    def __len__(self):
        return len(self.sequences)

    def reverse_complement(self, sequence):
        """对one-hot编码的序列进行反向互补"""
        reversed_seq = torch.flip(sequence, dims=[-1])
        complemented = torch.zeros_like(reversed_seq)
        complemented[0] = reversed_seq[1]  # A <-> T
        complemented[1] = reversed_seq[0]  # T <-> A
        complemented[2] = reversed_seq[3]  # G <-> C
        complemented[3] = reversed_seq[2]  # C <-> G
        return complemented

    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        expression = self.expressions[idx]
        gene_id = self.gene_ids[idx]

        # 数据增强
        if self.augment and self.transform:
            sample_seed = self.seed + idx
            sequence = self.transform(sequence, sample_seed)
        elif self.augment:
            # 默认50%概率反向互补
            sample_seed = self.seed + idx
            local_rng = np.random.RandomState(sample_seed)
            if local_rng.rand() < 0.5:
                sequence = self.reverse_complement(sequence)

        return {
            'sequence': sequence,  # [4, 6000]
            'expression': expression,  # scalar
            'gene_id': gene_id  # 基因A的ID
        }


class SequenceAugmentation:
    """序列数据增强 - 完全保持DeepCRE实现"""

    def __init__(self, augment_prob=0.3, seed=42):
        self.augment_prob = augment_prob
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def __call__(self, sequence, sample_seed=None):
        if sample_seed is not None:
            local_rng = np.random.RandomState(sample_seed)
            augment_decision = local_rng.rand() < self.augment_prob
        else:
            augment_decision = self.rng.rand() < self.augment_prob

        if not augment_decision:
            return sequence

        augmented = sequence.clone()

        if sample_seed is not None:
            local_rng = np.random.RandomState(sample_seed)
            if local_rng.rand() < 0.2:
                shuffle_mask = torch.rand(augmented.shape[-1],
                                          generator=torch.Generator().manual_seed(sample_seed)) < 0.01
                if shuffle_mask.any():
                    shuffle_indices = torch.randperm(shuffle_mask.sum(),
                                                     generator=torch.Generator().manual_seed(sample_seed))
                    augmented[:, shuffle_mask] = augmented[:, shuffle_mask][:, shuffle_indices]

            if local_rng.rand() < 0.2:
                zero_mask = torch.rand(augmented.shape[-1],
                                       generator=torch.Generator().manual_seed(sample_seed)) < 0.005
                augmented[:, zero_mask] = 0
        else:
            if self.rng.rand() < 0.2:
                shuffle_mask = torch.rand(augmented.shape[-1]) < 0.01
                if shuffle_mask.any():
                    shuffle_indices = torch.randperm(shuffle_mask.sum())
                    augmented[:, shuffle_mask] = augmented[:, shuffle_mask][:, shuffle_indices]

            if self.rng.rand() < 0.2:
                zero_mask = torch.rand(augmented.shape[-1]) < 0.005
                augmented[:, zero_mask] = 0

        return augmented


# =================================================================
# 训练器类 - 完全保留DeepCRE的CNNTrainer
# =================================================================
class DeepCBATrainer:
    """DeepCBA模型训练器 - 完全保留DeepCRE的训练逻辑"""

    def __init__(self, model, device='cpu',
                 learning_rate=1e-4,
                 patience=15,
                 min_lr=1e-6,
                 seed=42):

        self.model = model.to(device)
        self.device = device
        self.seed = seed

        set_seed(seed)

        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=1e-3,
            betas=(0.9, 0.999)
        )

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

    def train_epoch(self, train_loader, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1} Training", leave=False)
        for batch in pbar:
            sequences = batch['sequence'].to(self.device)
            expressions = batch['expression'].to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(sequences).squeeze(-1)

            loss = self.criterion(outputs, expressions)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({'loss': loss.item()})

        return total_loss / num_batches

    def validate(self, val_loader):
        """验证"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []
        all_gene_ids = []
        num_batches = 0

        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Validation", leave=False)
            for batch in pbar:
                sequences = batch['sequence'].to(self.device)
                expressions = batch['expression'].to(self.device)
                gene_ids = batch['gene_id']

                outputs = self.model(sequences).squeeze(-1)
                loss = self.criterion(outputs, expressions)

                total_loss += loss.item()
                num_batches += 1

                all_preds.extend(outputs.cpu().numpy())
                all_targets.extend(expressions.cpu().numpy())
                all_gene_ids.extend(gene_ids)

        avg_loss = total_loss / num_batches
        return avg_loss, np.array(all_preds), np.array(all_targets), all_gene_ids

    def train(self, train_loader, val_loader, epochs=100):
        """完整训练过程"""
        train_losses = []
        val_losses = []
        learning_rates = []

        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader, epoch)
            train_losses.append(train_loss)

            val_loss, val_preds, val_targets, _ = self.validate(val_loader)
            val_losses.append(val_loss)

            current_lr = self.optimizer.param_groups[0]['lr']
            learning_rates.append(current_lr)

            old_lr = current_lr
            self.scheduler.step(val_loss)
            new_lr = self.optimizer.param_groups[0]['lr']
            if new_lr < old_lr and epoch >= 5:
                print(f"  📉 学习率从 {old_lr:.6f} 降低到 {new_lr:.6f}")

            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.best_epoch = epoch
                self.counter = 0
                self.best_model_state = self.model.state_dict().copy()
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
                      f"Patience: {self.counter}/{self.patience}")

        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print(f"  ✅ Restored best model from epoch {self.best_epoch + 1}")

        return {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'learning_rates': learning_rates,
            'best_epoch': self.best_epoch,
            'best_val_loss': self.best_loss,
            'seed': self.seed
        }


# =================================================================
# 评估函数 - 完全保留
# =================================================================
def evaluate_regression(y_true, y_pred):
    """完整评估回归性能"""
    results = {}

    mse = mean_squared_error(y_true, y_pred)
    results['mse'] = float(mse)
    results['rmse'] = float(np.sqrt(mse))
    results['mae'] = float(mean_absolute_error(y_true, y_pred))
    results['r2'] = float(r2_score(y_true, y_pred))

    if len(y_true) > 1:
        pearson_corr, pearson_p = pearsonr(y_true, y_pred)
        results['pearson_corr'] = float(pearson_corr)
        results['pearson_p'] = float(pearson_p)
        results['pearson_significant'] = bool(pearson_p < 0.05)

        spearman_corr, spearman_p = spearmanr(y_true, y_pred)
        results['spearman_corr'] = float(spearman_corr)
        results['spearman_p'] = float(spearman_p)
        results['spearman_significant'] = bool(spearman_p < 0.05)

        residuals = y_pred - y_true
        results['residual_mean'] = float(np.mean(residuals))
        results['residual_std'] = float(np.std(residuals))

        residual_var = float(np.var(residuals))
        y_var = float(np.var(y_true))
        results['explained_variance'] = float(1 - residual_var / y_var) if y_var > 0 else 0.0

        try:
            y_true_q = pd.qcut(y_true, 10, labels=False, duplicates='drop')
            y_pred_q = pd.qcut(y_pred, 10, labels=False, duplicates='drop')
            results['quantile_accuracy'] = float(np.mean(y_true_q == y_pred_q))
        except:
            results['quantile_accuracy'] = 0.0
    else:
        results['pearson_corr'] = 0.0
        results['spearman_corr'] = 0.0
        results['quantile_accuracy'] = 0.0

    results['num_samples'] = int(len(y_true))

    return results


def print_evaluation_summary(results):
    """打印评估摘要"""
    print("\n" + "=" * 80)
    print("📈 DeepCBA模型性能评估摘要")
    print("=" * 80)

    print(f"📊 样本数量: {results['num_samples']}")
    print(f"📊 回归指标:")
    print(f"  • R²: {results['r2']:.6f}")
    print(f"  • RMSE: {results['rmse']:.6f}")
    print(f"  • MAE: {results['mae']:.6f}")

    print(f"\n📊 相关性指标:")
    print(f"  • Pearson: {results['pearson_corr']:.6f} (p={results['pearson_p']:.4e})")
    print(f"  • Spearman: {results['spearman_corr']:.6f} (p={results['spearman_p']:.4e})")

    print("=" * 80)


# =================================================================
# 主训练类 - 完全保留DeepCRE的训练策略，适配所有PPI模式
# =================================================================
class DeepCBA_DeepCRE_Framework:
    """
    DeepCBA模型训练 - 完全保留DeepCRE的训练策略
    包括：留一染色体验证、核染色体过滤、数据增强等
    适配：strict/loose/all 三种PPI模式
    """

    def __init__(self,
                 sequences_dir='./Results_DeepCBA/preprocessed',
                 output_dir='./Results_LabelMeanLog2/DeepCBA',
                 tissue='leaf',
                 augment=True,
                 batch_size=32,
                 epochs=100,
                 learning_rate=1e-4,
                 patience=15,
                 seed=42,
                 ppi_mode='strict'):

        self.sequences_dir = sequences_dir
        self.output_dir = output_dir
        self.tissue = tissue
        self.augment = augment
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.patience = patience
        self.seed = seed
        self.ppi_mode = ppi_mode

        # 新增：从序列文件读取的元数据
        self.separator = '_'  # 默认分隔符
        self.self_copy_tag = 'SELF'  # 默认自我复制标签

        set_seed(self.seed)

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'models'), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'predictions'), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'logs'), exist_ok=True)

        self.all_results = []

    def convert_for_json(self, obj):
        """JSON序列化辅助函数"""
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
        elif isinstance(obj, bool):
            return bool(obj)
        elif isinstance(obj, (int, float, str)):
            return obj
        else:
            try:
                return str(obj)
            except:
                return None

    def parse_pair_id(self, pair_id):
        """
        解析pair_id，支持所有格式
        返回: (gene_a, gene_b, is_self_copy)
        """
        # 检查自我复制（all模式）
        if self.self_copy_tag in pair_id:
            parts = pair_id.split(self.separator)
            if len(parts) >= 3 and parts[2] == self.self_copy_tag:
                return parts[0], parts[0], True  # gene_a, gene_a, is_self_copy

        # 正常PPI对（strict/loose模式）
        parts = pair_id.split(self.separator)
        if len(parts) >= 2:
            return parts[0], parts[1], False

        # 失败
        return None, None, False

    def load_ppi_sequences(self, species):
        """加载PPI配对序列文件，支持所有模式"""
        # 根据ppi_mode确定可能的文件名
        if self.ppi_mode == 'all':
            possible_files = [
                f"{species}_all_genes.pt",  # leaf/root 共享缓存
                f"{species}_all_pairs.pt",
                f"{species}_{self.tissue}_all_genes.pt",  # 兼容旧缓存
                f"{species}_{self.tissue}_all_pairs.pt",
                f"{species}_leaf_all_genes.pt",
                f"{species}_root_all_genes.pt"
            ]
        else:
            possible_files = [
                f"{species}_pairs_{self.ppi_mode}.pt",
                f"{species}_all_pairs_{self.ppi_mode}.pt",
                f"{species}_{self.tissue}_pairs_{self.ppi_mode}.pt",
                f"{species}_{self.tissue}_all_pairs_{self.ppi_mode}.pt",
                f"{species}_{self.tissue}_pairs.pt",
                f"{species}_{self.tissue}_all_pairs.pt"
            ]

        loaded = False
        for filename in possible_files:
            filepath = os.path.join(self.sequences_dir, filename)
            if os.path.exists(filepath):
                print(f"  ✅ 找到PPI序列文件: {filename}")
                try:
                    data = torch.load(filepath, map_location='cpu')

                    # 读取元数据（如果存在）
                    if 'separator' in data:
                        self.separator = data['separator']
                        print(f"     - 分隔符: '{self.separator}'")
                    if 'self_copy_tag' in data:
                        self.self_copy_tag = data['self_copy_tag']
                        print(f"     - 自我复制标签: '{self.self_copy_tag}'")

                    # 获取序列数据
                    if 'sequences' in data:
                        sequences = data['sequences']
                    elif 'sequence' in data:
                        sequences = data['sequence']
                    else:
                        print(f"  ❌ 文件 {filename} 中未找到 'sequences' 或 'sequence' 键")
                        continue

                    # 获取pair_ids
                    if 'pair_ids' in data:
                        pair_ids = data['pair_ids']
                    else:
                        print(f"  ❌ 文件 {filename} 中未找到 'pair_ids' 键")
                        continue

                    print(f"     - 序列形状: {sequences.shape}")
                    print(f"     - 配对数: {len(pair_ids)}")

                    # 确保序列是 [N, 4, 6000] 格式
                    if sequences.dim() == 4 and sequences.shape[-1] == 1:
                        sequences = sequences.squeeze(-1)
                        print(f"     - 已将序列从 [N,4,6000,1] 调整为 [N,4,6000]")

                    loaded = True
                    return sequences, pair_ids

                except Exception as e:
                    print(f"  ❌ 加载文件 {filename} 时出错: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

        if not loaded:
            print(f"  ❌ 在目录 '{self.sequences_dir}' 中未找到任何有效的PPI序列文件。")
            print(f"     尝试过的文件名: {possible_files}")
        return None, None

    def load_and_filter_data(self, species):
        """
        加载并过滤数据 - 适配所有PPI模式
        """
        print(f"\n🔍 加载 {species} 数据...")

        # 1. 加载PPI序列
        sequences, pair_ids = self.load_ppi_sequences(species)
        if sequences is None:
            return None, None

        # 2. 从pair_ids中提取基因A列表
        gene_a_list = []
        valid_indices = []
        self_copy_count = 0

        # 打印第一个 ID 辅助调试
        if len(pair_ids) > 0:
            print(f"  DEBUG: 第一个 pair_id 样例: '{pair_ids[0]}'")

        for idx, pair_id in enumerate(pair_ids):
            gene_a, gene_b, is_self_copy = self.parse_pair_id(pair_id)
            if gene_a is not None:
                gene_a_list.append(gene_a)
                valid_indices.append(idx)
                if is_self_copy:
                    self_copy_count += 1

        if not valid_indices:
            print(f"  ❌ 没有有效的pair_id格式")
            return None, None

        # 3. 使用有效索引过滤序列
        sequences = sequences[valid_indices]

        print(f"  📊 pair_id统计:")
        print(f"    - 总配对数: {len(pair_ids)}")
        print(f"    - 有效配对数: {len(valid_indices)}")
        if self_copy_count > 0:
            print(f"    - 其中自我复制: {self_copy_count}")

        # 4. 加载表达量数据
        config = SPECIES_CONFIG[species]
        expression_file = resolve_expression_file(config[f'expression_{self.tissue}'], species, self.tissue)

        if not os.path.exists(expression_file):
            print(f"  ❌ 表达量文件不存在: {expression_file}")
            return None, None

        expression_df = preprocess_expression_data(pd.read_csv(expression_file))
        print(f"  ✅ 加载表达量: {len(expression_df)} 个基因")

        # 5. 从GTF获取基因位置信息（用于染色体过滤）
        if not os.path.exists(config['gene_model']):
            print(f"  ⚠️ GTF文件不存在，跳过染色体过滤")
            # 不过滤，直接返回所有基因A有表达量的数据
            valid_sequences = []
            valid_gene_ids = []
            valid_expressions = []

            for idx, gene_a in enumerate(gene_a_list):
                if gene_a in expression_df.index:
                    valid_sequences.append(sequences[idx])
                    valid_gene_ids.append(gene_a)
                    valid_expressions.append(expression_df.loc[gene_a, TARGET_COLUMN])

            if not valid_sequences:
                print(f"  ❌ 没有基因A有表达量数据")
                return None, None

            sequences_data = {
                'sequences': torch.stack(valid_sequences) if valid_sequences else torch.tensor([]),
                'target_genes': valid_gene_ids,
                'expressions': valid_expressions,
                'gene_info': []  # 空列表，因为没有染色体信息
            }

            print(f"  ✅ 有效数据: {len(valid_gene_ids)} 个基因A")
            return sequences_data, expression_df

        # 6. 获取基因位置信息
        gene_info = parse_gtf_for_gene_info(config['gene_model'], gene_a_list)
        print(f"  ✅ 从GTF获取到 {len(gene_info)} 个基因的位置信息")

        # 7. 过滤核染色体基因（只过滤基因A！）
        valid_sequences = []
        valid_gene_ids = []
        valid_expressions = []
        valid_gene_info = []

        nuclear_count = 0
        non_nuclear_count = 0
        missing_expression_count = 0
        missing_gtf_count = 0

        for idx, gene_a in enumerate(gene_a_list):
            # 检查是否有表达量
            if gene_a not in expression_df.index:
                missing_expression_count += 1
                continue

            # 检查是否在GTF中
            if gene_a not in gene_info:
                missing_gtf_count += 1
                continue

            # 检查是否为核染色体
            chrom = gene_info[gene_a]['chromosome']
            if is_nuclear_chromosome(chrom, species):
                valid_sequences.append(sequences[idx])
                valid_gene_ids.append(gene_a)
                valid_expressions.append(expression_df.loc[gene_a, TARGET_COLUMN])
                valid_gene_info.append(gene_info[gene_a])
                nuclear_count += 1
            else:
                non_nuclear_count += 1

        print(f"\n  📊 过滤统计 ({species}):")
        print(f"    - 总有效配对数: {len(valid_indices)}")
        print(f"    - 基因A有表达量: {len(gene_a_list) - missing_expression_count}")
        print(f"    - 基因A在GTF中: {len(gene_a_list) - missing_gtf_count}")
        print(f"    - 核染色体基因A: {nuclear_count}")
        print(f"    - 非核染色体基因A: {non_nuclear_count}")
        print(f"    - 跳过(无表达量): {missing_expression_count}")
        print(f"    - 跳过(不在GTF): {missing_gtf_count}")

        if missing_expression_count > 0:
            print(f"      → 可能原因: 表达量文件中缺少这些基因ID，或基因ID格式不匹配。")
        if missing_gtf_count > 0:
            print(f"      → 可能原因: GTF文件中缺少这些基因的位置信息，或基因ID格式不匹配。")
        if non_nuclear_count > 0:
            print(f"      → 可能原因: 这些基因位于非核染色体（如线粒体、叶绿体、scaffold等）。")

        if nuclear_count == 0:
            print(f"  ❌ 过滤后没有核染色体基因A")
            return None, None

        # 8. 构建返回数据
        sequences_data = {
            'sequences': torch.stack(valid_sequences) if valid_sequences else torch.tensor([]),
            'gene_info': valid_gene_info,
            'target_genes': valid_gene_ids,
            'expressions': valid_expressions,
            'filter_stats': {
                'total_pairs': len(valid_indices),
                'nuclear_genes': nuclear_count,
                'non_nuclear_genes': non_nuclear_count,
                'missing_expression': missing_expression_count,
                'missing_gtf': missing_gtf_count
            }
        }

        print(f"  ✅ 过滤后保留: {nuclear_count} 个基因A")
        return sequences_data, expression_df

    def get_nuclear_chromosomes(self, sequences_data, species):
        """获取核染色体列表 - 完全保留DeepCRE逻辑"""
        if not sequences_data.get('gene_info'):
            print(f"  ⚠️ 没有基因位置信息，使用默认染色体列表")
            if species in ['zea', 'zea_mays']:
                return [str(i) for i in range(1, 11)]
            elif species in ['sol', 'solanum']:
                return [str(i) for i in range(1, 13)]
            elif species in ['ara', 'arabidopsis']:
                return [str(i) for i in range(1, 6)]
            elif species in ['sor', 'sbicolor']:
                return [str(i) for i in range(1, 11)]
            else:
                return [str(i) for i in range(1, 11)]

        gene_info = sequences_data['gene_info']
        chromosomes = []

        for info in gene_info:
            chrom = str(info['chromosome']).strip()
            if is_nuclear_chromosome(chrom, species):
                chrom_normalized = normalize_chromosome(chrom)
                if chrom_normalized:
                    chromosomes.append(chrom_normalized)

        unique_chromosomes = sorted(set(chromosomes), key=lambda x: int(x))
        print(f"  📊 检测到的核染色体: {unique_chromosomes}")

        return unique_chromosomes

    def prepare_split_datasets(self, sequences_data, expression_df, split_info):
        """按整条染色体准备训练/验证/测试数据集，只根据基因A的染色体划分。"""
        gene_info = sequences_data['gene_info']
        sequences = sequences_data['sequences']
        target_genes = sequences_data['target_genes']
        expressions = sequences_data['expressions']
        split_sets = {name: set(chroms) for name, chroms in split_info.items()}
        buckets = {
            'train': {'sequences': [], 'expressions': [], 'gene_ids': []},
            'val': {'sequences': [], 'expressions': [], 'gene_ids': []},
            'test': {'sequences': [], 'expressions': [], 'gene_ids': []},
        }
        skipped_genes = 0
        for idx, gene_id in enumerate(target_genes):
            if idx >= len(gene_info) or gene_id not in expression_df.index:
                skipped_genes += 1
                continue
            chrom = normalize_chromosome(str(gene_info[idx]['chromosome']).strip())
            split_name = None
            for name, chroms in split_sets.items():
                if chrom in chroms:
                    split_name = name
                    break
            if split_name is None:
                skipped_genes += 1
                continue
            buckets[split_name]['sequences'].append(sequences[idx])
            buckets[split_name]['expressions'].append(expressions[idx])
            buckets[split_name]['gene_ids'].append(gene_id)

        if skipped_genes > 0:
            print(f"   跳过 {skipped_genes} 个无法分配到数据集的基因")
        for name in ['train', 'val', 'test']:
            print(f"   {name}: {len(buckets[name]['gene_ids'])} 个基因，染色体 {split_info[name]}")
        if any(len(buckets[name]['gene_ids']) == 0 for name in ['train', 'val', 'test']):
            print("   ⚠️ 数据集为空")
            return None, None, None

        transform = SequenceAugmentation(augment_prob=0.3, seed=self.seed) if self.augment else None
        train_dataset = PPIPairDataset(torch.stack(buckets['train']['sequences']), buckets['train']['gene_ids'], buckets['train']['expressions'], transform=transform, augment=self.augment, seed=self.seed)
        val_dataset = PPIPairDataset(torch.stack(buckets['val']['sequences']), buckets['val']['gene_ids'], buckets['val']['expressions'], augment=False)
        test_dataset = PPIPairDataset(torch.stack(buckets['test']['sequences']), buckets['test']['gene_ids'], buckets['test']['expressions'], augment=False)
        return train_dataset, val_dataset, test_dataset

    def train_for_split(self, species, split_info, sequences_data, expression_df):
        """按染色体 70/15/15 划分训练一次，并在测试集评估。"""
        print(f"\n  🔬 训练 {species.upper()} - 按染色体划分 (DeepCBA, {self.ppi_mode}模式)")
        print(f"  训练染色体: {split_info['train']}")
        print(f"  验证染色体: {split_info['val']}")
        print(f"  测试染色体: {split_info['test']}")
        print(f"  {'-' * 40}")
        train_dataset, val_dataset, test_dataset = self.prepare_split_datasets(sequences_data, expression_df, split_info)
        if train_dataset is None:
            return None

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True, generator=torch.Generator().manual_seed(self.seed))
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = DeepCBAExactReproduction()
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  📊 DeepCBA模型参数: {total_params:,}")
        print(f"  🔧 设备: {device}")
        trainer = DeepCBATrainer(model, device=device, learning_rate=self.learning_rate, patience=self.patience, seed=self.seed)
        print(f"  🚀 开始训练...")
        history = trainer.train(train_loader, val_loader, epochs=self.epochs)
        val_loss, val_preds, val_targets, val_gene_ids = trainer.validate(val_loader)
        test_loss, test_preds, test_targets, test_gene_ids = trainer.validate(test_loader)
        val_metrics = evaluate_regression(val_targets, val_preds)
        test_metrics = evaluate_regression(test_targets, test_preds)
        print("\n📊 验证集指标:")
        print_evaluation_summary(val_metrics)
        print("\n📊 测试集指标:")
        print_evaluation_summary(test_metrics)
        results = {
            'species': species,
            'tissue': self.tissue,
            'ppi_mode': self.ppi_mode,
            'split_mode': 'chromosome_split',
            'train_chromosomes': split_info['train'],
            'val_chromosomes': split_info['val'],
            'test_chromosomes': split_info['test'],
            'num_train_genes': len(train_dataset),
            'num_val_genes': len(val_dataset),
            'num_test_genes': len(test_dataset),
            'model_params': total_params,
            'best_epoch': int(history['best_epoch'] + 1),
            'best_val_loss': float(history['best_val_loss']),
            'validation': val_metrics,
            'test': test_metrics,
        }
        self.save_results(species, 'chromosome_split_val', model, trainer, val_metrics, history, val_gene_ids, val_targets, val_preds)
        self.save_results(species, 'chromosome_split_test', model, trainer, test_metrics, history, test_gene_ids, test_targets, test_preds)
        return results

    def save_results(self, species, chromosome, model, trainer, metrics, history,
                     gene_ids, y_true, y_pred):
        """保存训练结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 保存模型
        model_path = os.path.join(
            self.output_dir, 'models',
            f'{species}_{self.tissue}_chrom{chromosome}_deepcba_{self.ppi_mode}_seed{self.seed}.pth'
        )

        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'metrics': metrics,
            'history': history,
            'species': species,
            'tissue': self.tissue,
            'chromosome': chromosome,
            'ppi_mode': self.ppi_mode,
            'seed': self.seed,
            'timestamp': timestamp
        }, model_path)

        # 保存预测结果
        pred_df = pd.DataFrame({
            'gene_id': gene_ids,
            'true_expression': y_true,
            'predicted_expression': y_pred,
            'residual': y_pred - y_true
        })

        pred_path = os.path.join(
            self.output_dir, 'predictions',
            f'{species}_{self.tissue}_chrom{chromosome}_deepcba_{self.ppi_mode}_seed{self.seed}.csv'
        )
        pred_df.to_csv(pred_path, index=False)

        # 保存指标
        metrics_path = os.path.join(
            self.output_dir, 'logs',
            f'{species}_{self.tissue}_chrom{chromosome}_deepcba_{self.ppi_mode}_seed{self.seed}.json'
        )

        with open(metrics_path, 'w') as f:
            json.dump(self.convert_for_json(metrics), f, indent=2)

    def train_all_species(self, species_list=None):
        """
        训练指定物种 - 完全保留DeepCRE的训练策略
        Args:
            species_list: 物种列表，如果为None，则使用所有物种
        """
        if species_list is None:
            species_list = list(SPECIES_CONFIG.keys())

        print(f"\n{'=' * 80}")
        print(f"🌱 DeepCBA模型训练 (基于DeepCRE框架)")
        print(f"组织类型: {self.tissue}")
        print(f"PPI模式: {self.ppi_mode}")
        print(f"训练策略: 按染色体 70/15/15 划分")
        print(f"过滤规则: 只过滤基因A是否为核染色体")
        print(f"序列长度: 6000bp (基因A 3000bp + 基因B 3000bp)")
        print(f"要训练的物种: {species_list}")
        print(f"{'=' * 80}")

        for species in species_list:
            print(f"\n{'=' * 60}")
            print(f"🌿 处理物种: {species.upper()}")
            print(f"{'=' * 60}")

            sequences_data, expression_df = self.load_and_filter_data(species)
            if sequences_data is None:
                print(f"❌ 数据加载失败，跳过 {species}")
                continue

            chromosomes = self.get_nuclear_chromosomes(sequences_data, species)
            train_chroms, val_chroms, test_chroms = split_chromosomes(
                chromosomes, seed=self.seed, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15
            )
            split_info = {'train': train_chroms, 'val': val_chroms, 'test': test_chroms}
            result = self.train_for_split(species, split_info, sequences_data, expression_df)
            species_results = [result] if result else []

            if species_results:
                result = species_results[0]
                test = result['test']
                self.all_results.append({
                    'species': species,
                    'tissue': self.tissue,
                    'ppi_mode': self.ppi_mode,
                    'split_mode': 'chromosome_split',
                    'train_chromosomes': ','.join(result['train_chromosomes']),
                    'val_chromosomes': ','.join(result['val_chromosomes']),
                    'test_chromosomes': ','.join(result['test_chromosomes']),
                    'num_train_genes': int(result['num_train_genes']),
                    'num_val_genes': int(result['num_val_genes']),
                    'num_test_genes': int(result['num_test_genes']),
                    'test_r2': float(test['r2']),
                    'test_mse': float(test['mse']),
                    'test_rmse': float(test['rmse']),
                    'test_mae': float(test['mae']),
                    'test_pearson': float(test['pearson_corr']),
                    'test_spearman': float(test['spearman_corr']),
                })

        if self.all_results:
            summary_df = pd.DataFrame([self.convert_for_json(r) for r in self.all_results])
            report_path = os.path.join(self.output_dir, f'final_report_{self.tissue}_{self.ppi_mode}_seed{self.seed}.csv')
            summary_df.to_csv(report_path, index=False)
            print(f"\n📊 DeepCBA测试集性能汇总:")
            for _, row in summary_df.iterrows():
                print(f"  {row['species'].upper()}: R²={row['test_r2']:.4f}, Pearson={row['test_pearson']:.4f}, Spearman={row['test_spearman']:.4f}, RMSE={row['test_rmse']:.4f}")
            print(f"📄 完整报告已保存: {report_path}")

        print(f"\n{'=' * 80}")
        print(f"🎉 DeepCBA模型训练完成!")
        print(f"结果保存在: {self.output_dir}")
        print(f"{'=' * 80}")


# =================================================================
# 主函数
# =================================================================
def main():
    parser = argparse.ArgumentParser(description='DeepCBA模型训练 - 基于DeepCRE框架')

    parser.add_argument('--tissue', type=str, default='leaf',
                        choices=['leaf', 'root'],
                        help='组织类型')
    parser.add_argument('--ppi_mode', type=str, default='strict',
                        choices=['strict', 'loose', 'all'],
                        help='PPI匹配模式 (支持strict/loose/all)')
    parser.add_argument('--species', type=str, default='all',
                        help='物种，可选: all, 或逗号分隔列表 (zea,sol,ara,sor)')

    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='初始学习率')
    parser.add_argument('--patience', type=int, default=15,
                        help='早停耐心值')
    parser.add_argument('--seed', type=int, default=None,
                        help='只跑一个随机种子；不指定则使用 --seeds')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 456, 1024],
                        help='随机种子列表，默认: 42 456 1024')
    parser.add_argument('--no_augment', action='store_true',
                        help='禁用数据增强')

    parser.add_argument('--sequences_dir', type=str,
                        default='./Results_DeepCBA/preprocessed',
                        help='PPI序列目录')
    parser.add_argument('--output_dir', type=str,
                        default='./Results_LabelMeanLog2/DeepCBA',
                        help='输出目录')
    parser.add_argument('--cpu', action='store_true',
                        help='强制使用CPU')

    args = parser.parse_args()

    if args.cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''

    # 解析物种列表
    if args.species.lower() == 'all':
        species_list = list(SPECIES_CONFIG.keys())
    else:
        species_list = [s.strip() for s in args.species.split(',') if s.strip() in SPECIES_CONFIG]
        if not species_list:
            print("❌ 错误: 未指定有效的物种。可用的物种: {}".format(list(SPECIES_CONFIG.keys())))
            return 1
        print(f"✅ 选择的物种: {species_list}")

    print(f"\n{'=' * 80}")
    print(f"🔧 DeepCBA训练配置 (DeepCRE框架)")
    print(f"{'=' * 80}")
    print(f"  组织: {args.tissue}")
    print(f"  PPI模式: {args.ppi_mode}")
    print(f"  数据增强: {'禁用' if args.no_augment else '启用'}")
    print(f"  训练策略: 按染色体 70/15/15 划分")
    print(f"  过滤规则: 只过滤基因A的核染色体")
    print(f"  模型: DeepCBA (精确移植自ppi_model.py)")
    print(f"{'=' * 80}\n")

    seeds = [args.seed] if args.seed is not None else args.seeds
    for seed in seeds:
        print(f"\n{'#' * 80}")
        print(f"🎲 开始 DeepCBA 训练 seed={seed}")
        print(f"{'#' * 80}")
        trainer = DeepCBA_DeepCRE_Framework(
            sequences_dir=args.sequences_dir,
            output_dir=args.output_dir,
            tissue=args.tissue,
            augment=not args.no_augment,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            patience=args.patience,
            seed=seed,
            ppi_mode=args.ppi_mode
        )
        trainer.train_all_species(species_list)


    return 0


if __name__ == "__main__":
    sys.exit(main())

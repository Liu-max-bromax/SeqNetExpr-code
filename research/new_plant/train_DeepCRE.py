"""
CNN回归网络实现 - 完整版，包含非核染色体基因过滤，预处理与机器学习代码完全一致
支持多物种、多染色体、多组织的完整训练
用法: python cnn_regression_final.py --tissue leaf --epochs 100 --batch_size 64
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
import re
import random
from chromosome_split import split_chromosomes
from plant_expression_labels import TARGET_COLUMN, prepare_expression_targets, resolve_expression_file

warnings.filterwarnings('ignore')


# =================================================================
# 固定随机种子函数
# =================================================================
def set_seed(seed=42):
    """设置随机种子以确保结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多GPU

    # 设置CuDNN确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"✅ 随机种子已设置为: {seed}")
    print(f"   确定性设置: PyTorch={torch.backends.cudnn.deterministic}, "
          f"Benchmark={torch.backends.cudnn.benchmark}")


# =================================================================
# 物种配置
# =================================================================

SPECIES_CONFIG = {
    'zea': {
        'name': 'zea',
        'full_name': 'zea_mays',
        'gene_model': 'gene_models/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.52.gtf',
        'genome': 'genomes/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/zea_counts.csv',
        'expression_root': 'tpm_counts/zea_root_counts.csv',
        'max_nuclear_chrom': 10,  # 最大核染色体编号
    },
    'sol': {
        'name': 'solanum',
        'full_name': 'solanum_lycopersicum',
        'gene_model': 'gene_models/Solanum_lycopersicum.SL3.0.52.gtf',
        'genome': 'genomes/Solanum_lycopersicum.SL3.0.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/solanum_counts.csv',
        'expression_root': 'tpm_counts/solanum_root_counts.csv',
        'max_nuclear_chrom': 12,  # 最大核染色体编号
    },
    'ara': {
        'name': 'arabidopsis',
        'full_name': 'arabidopsis_thaliana',
        'gene_model': 'gene_models/Arabidopsis_thaliana.TAIR10.52.gtf',
        'genome': 'genomes/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/arabidopsis_counts.csv',
        'expression_root': 'tpm_counts/arabidopsis_root_counts.csv',
        'max_nuclear_chrom': 5,  # 最大核染色体编号
    },
    'sor': {
        'name': 'sbicolor',
        'full_name': 'sorghum_bicolor',
        'gene_model': 'gene_models/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.52.gtf',
        'genome': 'genomes/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/sbicolor_counts.csv',
        'expression_root': 'tpm_counts/sbicolor_root_counts.csv',
        'max_nuclear_chrom': 10,  # 最大核染色体编号
    }
}


# =================================================================
# 染色体处理函数 - 与机器学习代码完全一致
# =================================================================

# =================================================================
# 简化的染色体处理函数
# =================================================================

def normalize_chromosome(chromosome):
    """
    标准化染色体格式 - 严格版本，只识别纯数字染色体
    """
    if pd.isna(chromosome):
        return None

    chrom_str = str(chromosome).strip()

    # 去除可能的"chr"前缀
    if chrom_str.lower().startswith('chr'):
        chrom_str = chrom_str[3:].strip()

    # 1. 直接检查是否为纯数字
    if chrom_str.isdigit():
        # 去除前导零，比如"001" -> "1"
        return str(int(chrom_str))

    # 2. 如果是简单的数字字符串，比如"1", "2", "12"等
    # 使用严格的正则表达式：字符串开头和结尾都是数字，中间只有数字
    match = re.match(r'^\d+$', chrom_str)
    if match:
        return match.group()

    # 3. 如果是罗马数字，转换为阿拉伯数字
    roman_to_num = {
        'i': '1', 'ii': '2', 'iii': '3', 'iv': '4', 'v': '5',
        'vi': '6', 'vii': '7', 'viii': '8', 'ix': '9', 'x': '10',
        'xi': '11', 'xii': '12'
    }
    chrom_lower = chrom_str.lower()
    if chrom_lower in roman_to_num:
        return roman_to_num[chrom_lower]

    # 4. 如果是像"chromosome1"这样的格式
    chrom_match = re.match(r'^chromosome\s*(\d+)$', chrom_str, re.IGNORECASE)
    if chrom_match:
        return chrom_match.group(1)

    # 5. 其他情况一律视为非核染色体
    # 特别排除包含'sc'、'ctg'、'scaffold'等字符串的
    invalid_patterns = ['sc', 'ctg', 'scaffold', 'contig', 'random', 'un', 'supercontig']
    if any(pattern in chrom_str.lower() for pattern in invalid_patterns):
        return None

    return None


def is_nuclear_chromosome(chromosome, species_name):
    """
    判断是否为核染色体 - 严格版本
    """
    chrom_str = str(chromosome).strip()

    # 标准化染色体格式
    chrom_normalized = normalize_chromosome(chrom_str)

    # 如果标准化后返回None，则不是数字染色体
    if not chrom_normalized:
        return False

    try:
        chrom_num = int(chrom_normalized)

        # 根据物种判断是否为核染色体
        if species_name in ['arabidopsis', 'ara']:
            return 1 <= chrom_num <= 5
        elif species_name in ['zea', 'zea_mays']:
            return 1 <= chrom_num <= 10
        elif species_name in ['solanum', 'sol']:
            return 1 <= chrom_num <= 12
        elif species_name in ['sbicolor', 'sor', 'sorghum']:
            return 1 <= chrom_num <= 10
        else:
            # 默认接受1-20的数字染色体
            return 1 <= chrom_num <= 20
    except:
        return False


def preprocess_expression_data_like_ml(tpm_df):
    return prepare_expression_targets(tpm_df)


def filter_nuclear_genes(sequences_data, expression_df, species_name):
    """
    过滤非核染色体基因

    Args:
        sequences_data: 从sequence_extractor加载的数据
        expression_df: 表达量DataFrame
        species_name: 物种名称

    Returns:
        过滤后的数据
    """
    gene_info = sequences_data['gene_info']
    sequences = sequences_data['sequences']
    target_genes = sequences_data['target_genes']

    # 收集过滤后的数据
    filtered_sequences = []
    filtered_gene_info = []
    filtered_target_genes = []
    filtered_gene_ids = []

    # 基因计数
    total_genes = len(target_genes)
    nuclear_genes = 0
    non_nuclear_genes = 0
    missing_expression = 0

    for idx, gene_id in enumerate(target_genes):
        if idx < len(gene_info):
            info = gene_info[idx]
            chrom = info['chromosome']

            # 检查是否为核染色体
            if is_nuclear_chromosome(chrom, species_name):
                # 检查基因是否在表达量数据中
                if gene_id in expression_df.index:
                    filtered_sequences.append(sequences[idx])
                    filtered_gene_info.append(info)
                    filtered_target_genes.append(gene_id)
                    filtered_gene_ids.append(gene_id)
                    nuclear_genes += 1
                else:
                    missing_expression += 1
            else:
                non_nuclear_genes += 1

    # 打印过滤统计
    print(f"\n📊 染色体过滤统计 ({species_name}):")
    print(f"  原始基因总数: {total_genes}")
    print(f"  核染色体基因: {nuclear_genes}")
    print(f"  非核染色体基因: {non_nuclear_genes}")
    print(f"  缺少表达量的核染色体基因: {missing_expression}")

    if non_nuclear_genes > 0:
        # 显示部分被过滤的染色体
        filtered_chroms = []
        for idx, gene_id in enumerate(target_genes[:min(50, len(target_genes))]):
            if idx < len(gene_info):
                info = gene_info[idx]
                chrom = info['chromosome']
                if not is_nuclear_chromosome(chrom, species_name):
                    filtered_chroms.append(str(chrom))

        if filtered_chroms:
            unique_chroms = list(set(filtered_chroms))[:10]
            print(f"  过滤的非核染色体示例: {unique_chroms}")

    if nuclear_genes == 0:
        print(f"⚠️  过滤后没有核染色体基因")
        return None

    # 更新数据
    filtered_data = sequences_data.copy()
    if filtered_sequences:
        filtered_data['sequences'] = torch.stack(filtered_sequences)
    else:
        filtered_data['sequences'] = torch.tensor([])

    filtered_data['gene_info'] = filtered_gene_info
    filtered_data['target_genes'] = filtered_target_genes
    filtered_data['filtered_gene_ids'] = filtered_gene_ids
    filtered_data['filter_stats'] = {
        'total_genes': total_genes,
        'nuclear_genes': nuclear_genes,
        'non_nuclear_genes': non_nuclear_genes,
        'missing_expression': missing_expression
    }

    print(f"  过滤后保留基因: {nuclear_genes}")

    return filtered_data


# =================================================================
# PyTorch CNN模型定义
# =================================================================

class Conv1DRegression(nn.Module):
    """用于回归的1D CNN模型"""

    def __init__(self, input_channels=4, seq_length=3000):
        super(Conv1DRegression, self).__init__()

        # Conv Block 1
        self.conv1 = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel_size=8, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=8, padding=4),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=8, stride=8, padding=0),
            nn.Dropout(0.25)
        )

        # Conv Block 2
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=8, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=8, padding=4),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=8, stride=8, padding=0),
            nn.Dropout(0.25)
        )

        # Conv Block 3
        self.conv3 = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=8, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=8, padding=4),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=8, stride=8, padding=0),
            nn.Dropout(0.25)
        )

        # 计算展平后的尺寸
        self._to_linear = None
        self._calculate_flatten_size(input_channels, seq_length)

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(self._to_linear, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1)  # 回归输出
        )

    def _calculate_flatten_size(self, channels, length):
        """计算卷积层后的展平尺寸"""
        with torch.no_grad():
            x = torch.randn(1, channels, length)
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)
            self._to_linear = x.view(1, -1).size(1)

    def forward(self, x):
        # 输入x形状: [batch_size, 4, seq_length]
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)  # 展平
        x = self.fc(x)
        return x


# =================================================================
# 数据集类
# =================================================================

class GeneSequenceDataset(Dataset):
    """基因序列数据集"""

    def __init__(self, sequences_tensor, gene_ids, expression_values,
                 transform=None, augment=False, seed=42):
        """
        Args:
            sequences_tensor: torch.Tensor, shape [num_genes, 4, seq_length]
            gene_ids: 基因ID列表
            expression_values: 表达量值列表/数组
            transform: 数据变换
            augment: 是否数据增强
            seed: 随机种子（用于数据增强的可复现性）
        """
        self.sequences = sequences_tensor
        self.gene_ids = gene_ids
        self.expressions = torch.FloatTensor(expression_values)
        self.transform = transform
        self.augment = augment
        self.seed = seed

        # 为数据增强设置随机状态
        if self.augment:
            self.rng = np.random.RandomState(seed)
            self.torch_rng = torch.Generator()
            self.torch_rng.manual_seed(seed)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        expression = self.expressions[idx]
        gene_id = self.gene_ids[idx]

        # 数据增强
        if self.augment and self.transform:
            # 为每个样本创建独立的随机状态
            sample_seed = self.seed + idx
            sequence = self.transform(sequence, sample_seed)

        return {
            'sequence': sequence,
            'expression': expression,
            'gene_id': gene_id
        }


# =================================================================
# 序列数据增强
# =================================================================

class SequenceAugmentation:
    """序列数据增强"""

    def __init__(self, augment_prob=0.3, seed=42):
        self.augment_prob = augment_prob
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def __call__(self, sequence, sample_seed=None):
        """对one-hot编码的序列进行增强"""
        # 使用样本特定的种子
        if sample_seed is not None:
            local_rng = np.random.RandomState(sample_seed)
            augment_decision = local_rng.rand() < self.augment_prob
        else:
            augment_decision = self.rng.rand() < self.augment_prob

        if not augment_decision:
            return sequence

        augmented = sequence.clone()
        seq_len = augmented.shape[-1]

        # 使用样本特定的种子
        if sample_seed is not None:
            local_rng = np.random.RandomState(sample_seed)
            # 1. 随机打乱部分位置 (模拟突变)
            if local_rng.rand() < 0.2:
                shuffle_mask = torch.rand(augmented.shape[-1],
                                          generator=torch.Generator().manual_seed(sample_seed)) < 0.01
                if shuffle_mask.any():
                    shuffle_indices = torch.randperm(shuffle_mask.sum(),
                                                     generator=torch.Generator().manual_seed(sample_seed))
                    augmented[:, shuffle_mask] = augmented[:, shuffle_mask][:, shuffle_indices]

            # 2. 随机置零 (模拟缺失)
            if local_rng.rand() < 0.2:
                zero_mask = torch.rand(augmented.shape[-1],
                                       generator=torch.Generator().manual_seed(sample_seed)) < 0.005
                augmented[:, zero_mask] = 0
        else:
            # 1. 随机打乱部分位置 (模拟突变)
            if self.rng.rand() < 0.2:
                shuffle_mask = torch.rand(augmented.shape[-1]) < 0.01
                if shuffle_mask.any():
                    shuffle_indices = torch.randperm(shuffle_mask.sum())
                    augmented[:, shuffle_mask] = augmented[:, shuffle_mask][:, shuffle_indices]

            # 2. 随机置零 (模拟缺失)
            if self.rng.rand() < 0.2:
                zero_mask = torch.rand(augmented.shape[-1]) < 0.005
                augmented[:, zero_mask] = 0

        return augmented


# =================================================================
# 训练器类
# =================================================================

class CNNTrainer:
    """CNN训练器"""

    def __init__(self, model, device='cpu', learning_rate=1e-4,
                 patience=15, min_lr=1e-6, seed=42):
        self.model = model.to(device)
        self.device = device
        self.seed = seed

        # 设置模型初始化的随机种子
        set_seed(seed)

        # 损失函数和优化器
        self.criterion = nn.MSELoss()  # 回归任务使用MSE损失
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=1e-3,
            betas=(0.9, 0.999)
        )

        # 学习率调度器
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            min_lr=min_lr
        )

        # 早停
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
        for batch_idx, batch in enumerate(pbar):
            sequences = batch['sequence'].to(self.device)
            expressions = batch['expression'].to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(sequences)

            # 回归任务，输出形状需要调整
            outputs = outputs.squeeze()

            loss = self.criterion(outputs, expressions)
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({'loss': loss.item()})

        return total_loss / num_batches if num_batches > 0 else float('inf')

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

                outputs = self.model(sequences)
                outputs = outputs.squeeze()

                loss = self.criterion(outputs, expressions)
                total_loss += loss.item()
                num_batches += 1

                all_preds.extend(outputs.cpu().numpy().flatten())
                all_targets.extend(expressions.cpu().numpy().flatten())
                all_gene_ids.extend(gene_ids)

        avg_loss = total_loss / num_batches if num_batches > 0 else float('inf')
        return avg_loss, np.array(all_preds), np.array(all_targets), all_gene_ids

    def train(self, train_loader, val_loader, epochs=100):
        """完整训练过程"""
        train_losses = []
        val_losses = []
        learning_rates = []

        for epoch in range(epochs):
            # 训练
            train_loss = self.train_epoch(train_loader, epoch)
            train_losses.append(train_loss)

            # 验证
            val_loss, val_preds, val_targets, val_gene_ids = self.validate(val_loader)
            val_losses.append(val_loss)

            # 记录学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            learning_rates.append(current_lr)

            # 学习率调度 - 添加调试信息
            old_lr = current_lr
            self.scheduler.step(val_loss)
            new_lr = self.optimizer.param_groups[0]['lr']
            if new_lr < old_lr and epoch >= 5:  # 至少5个epoch后才显示学习率变化
                print(f"  📉 学习率从 {old_lr:.6f} 降低到 {new_lr:.6f}")

            # 早停检查
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.best_epoch = epoch
                self.counter = 0
                self.best_model_state = self.model.state_dict().copy()
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    print(f"  🚨 Early stopping triggered at epoch {epoch + 1}")
                    print(f"     Best validation loss: {self.best_loss:.6f} at epoch {self.best_epoch + 1}")
                    break

            # 打印进度
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  📊 Epoch {epoch + 1}/{epochs}: "
                      f"Train Loss: {train_loss:.6f}, "
                      f"Val Loss: {val_loss:.6f}, "
                      f"LR: {current_lr:.6f}, "
                      f"Patience: {self.counter}/{self.patience}")

        # 恢复最佳模型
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
# 评估函数 - 修复JSON序列化问题
# =================================================================

def evaluate_regression(y_true, y_pred, gene_ids=None):
    """完整评估回归性能 - 修复：确保所有返回值都是Python原生类型"""
    results = {}

    # 基本回归指标 - 转换为float
    mse = mean_squared_error(y_true, y_pred)
    results['mse'] = float(mse)
    results['rmse'] = float(np.sqrt(mse))
    results['mae'] = float(mean_absolute_error(y_true, y_pred))
    results['r2'] = float(r2_score(y_true, y_pred))

    # 相关系数
    if len(y_true) > 1:
        # Pearson相关系数 - 转换为float
        pearson_corr, pearson_p = pearsonr(y_true, y_pred)
        results['pearson_corr'] = float(pearson_corr)
        results['pearson_p'] = float(pearson_p)
        results['pearson_significant'] = bool(pearson_p < 0.05)

        # Spearman相关系数 - 转换为float
        spearman_corr, spearman_p = spearmanr(y_true, y_pred)
        results['spearman_corr'] = float(spearman_corr)
        results['spearman_p'] = float(spearman_p)
        results['spearman_significant'] = bool(spearman_p < 0.05)

        # 额外统计 - 转换为float
        residuals = y_pred - y_true
        results['residual_mean'] = float(np.mean(residuals))
        results['residual_std'] = float(np.std(residuals))

        # 计算解释方差
        residual_var = float(np.var(residuals))
        y_var = float(np.var(y_true))
        if y_var > 0:
            results['explained_variance'] = float(1 - residual_var / y_var)
        else:
            results['explained_variance'] = 0.0

        # 分位数分析 - 转换为float
        y_true_q = pd.qcut(y_true, 10, labels=False, duplicates='drop')
        y_pred_q = pd.qcut(y_pred, 10, labels=False, duplicates='drop')
        results['quantile_accuracy'] = float(np.mean(y_true_q == y_pred_q))
    else:
        # 样本太少的情况
        results['pearson_corr'] = 0.0
        results['pearson_p'] = 1.0
        results['pearson_significant'] = False
        results['spearman_corr'] = 0.0
        results['spearman_p'] = 1.0
        results['spearman_significant'] = False
        results['residual_mean'] = 0.0
        results['residual_std'] = 0.0
        results['explained_variance'] = 0.0
        results['quantile_accuracy'] = 0.0

    # 样本数量 - 转换为int
    results['num_samples'] = int(len(y_true))

    return results


def print_evaluation_summary(results):
    """打印评估摘要"""
    print("\n" + "=" * 80)
    print("📈 模型性能评估摘要")
    print("=" * 80)

    print(f"📊 样本数量: {results['num_samples']}")
    print(f"📊 回归指标:")
    print(f"  • R² (决定系数): {results['r2']:.6f}")
    print(f"  • MSE (均方误差): {results['mse']:.6f}")
    print(f"  • RMSE (均方根误差): {results['rmse']:.6f}")
    print(f"  • MAE (平均绝对误差): {results['mae']:.6f}")
    print(f"  • 解释方差: {results['explained_variance']:.6f}")

    print(f"\n📊 相关性指标:")
    print(f"  • Pearson相关系数: {results['pearson_corr']:.6f} (p={results['pearson_p']:.4e})")
    if results['pearson_significant']:
        print(f"    Pearson相关性显著 (p < 0.05)")
    print(f"  • Spearman相关系数: {results['spearman_corr']:.6f} (p={results['spearman_p']:.4e})")
    if results['spearman_significant']:
        print(f"    Spearman相关性显著 (p < 0.05)")

    print(f"\n📊 残差分析:")
    print(f"  • 残差均值: {results['residual_mean']:.6f}")
    print(f"  • 残差标准差: {results['residual_std']:.6f}")
    print(f"  • 分位数准确率: {results['quantile_accuracy']:.4f}")

    print("=" * 80)


# =================================================================
# 主训练类
# =================================================================

class ConvNetworkRegressionFinal:
    """最终版CNN回归训练器 - 预处理与机器学习代码完全一致"""

    def __init__(self, sequences_dir='../Results_CNN_SSR/precomputed_sequences',
                 output_dir='./Results_LabelMeanLog2/DeepCRE',
                 tissue='leaf', augment=True, batch_size=64,
                 epochs=100, learning_rate=1e-4, patience=15,
                 seed=42):
        """
        Args:
            sequences_dir: 预处理序列目录
            output_dir: 输出目录
            tissue: 组织类型 ('leaf' 或 'root')
            augment: 是否数据增强
            batch_size: 批次大小
            epochs: 训练轮数
            learning_rate: 学习率
            patience: 早停耐心值
            seed: 随机种子
        """
        self.sequences_dir = sequences_dir
        self.output_dir = output_dir
        self.tissue = tissue
        self.augment = augment
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.patience = patience
        self.seed = seed

        # 设置全局随机种子
        set_seed(self.seed)

        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'models'), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'predictions'), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'logs'), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'plots'), exist_ok=True)

        # 存储所有结果
        self.all_results = []

    def convert_for_json(self, obj):
        """将对象转换为JSON可序列化的格式"""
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
        elif isinstance(obj, bool):  # 普通bool类型
            return bool(obj)
        elif isinstance(obj, (int, float, str)):  # 基本类型直接返回
            return obj
        else:
            # 尝试转换为字符串
            try:
                return str(obj)
            except:
                return None

    def load_and_filter_data(self, species):
        """加载并过滤数据（包括非核染色体过滤）"""
        print(f"\n🔍 加载 {species} 数据...")

        # 1. 加载预处理序列数据
        possible_sequence_files = [
            os.path.join(self.sequences_dir, f"{species}_sequences.pt"),
            os.path.join(self.sequences_dir, f"{species}_{self.tissue}_sequences.pt"),
        ]
        sequences_file = next((path for path in possible_sequence_files if os.path.exists(path)), None)

        if sequences_file is None:
            print(f"❌ 序列文件不存在，已尝试:")
            for path in possible_sequence_files:
                print(f"  - {path}")
            print(f"请先运行 sequence_extractor.py 提取共享序列缓存")
            return None, None
        print(f"📂 使用序列缓存: {sequences_file}")

        try:
            sequences_data = torch.load(sequences_file, map_location='cpu')
            print(f"✅ 成功加载 {species} 序列数据")
            print(f"   原始基因数量: {len(sequences_data['target_genes'])}")
            print(f"   序列形状: {sequences_data['sequences'].shape}")
        except Exception as e:
            print(f"❌ 加载序列数据失败: {e}")
            return None, None

        # 2. 加载表达量数据 - 完全仿照机器学习代码
        config = SPECIES_CONFIG[species]
        expression_file = resolve_expression_file(config[f'expression_{self.tissue}'], species, self.tissue)

        if not os.path.exists(expression_file):
            print(f"❌ 表达量文件不存在: {expression_file}")
            return None, None

        try:
            # 读取表达量数据
            tpm_df = pd.read_csv(expression_file)

            # 完全仿照机器学习代码的预处理
            expression_df = preprocess_expression_data_like_ml(tpm_df)
            expression_df.set_index('gene_id', inplace=True)

            print(f"✅ 成功预处理 {species} 表达量数据")
            print(f"   表达量样本数: {len(expression_df)}")
            print(f"   {TARGET_COLUMN}范围: {expression_df[TARGET_COLUMN].min():.2f} to {expression_df[TARGET_COLUMN].max():.2f}")
            print(f"   {TARGET_COLUMN}均值: {expression_df[TARGET_COLUMN].mean():.2f}")

        except Exception as e:
            print(f"❌ 加载表达量数据失败: {e}")
            import traceback
            traceback.print_exc()
            return None, None

        # 3. 过滤非核染色体基因
        print(f"\n🧬 过滤非核染色体基因...")
        sequences_data = filter_nuclear_genes(sequences_data, expression_df, species)

        if sequences_data is None:
            print(f"❌ 过滤后没有有效数据")
            return None, None

        return sequences_data, expression_df

    def get_nuclear_chromosomes(self, sequences_data, species):
        """获取核染色体列表 - 简化版本"""
        gene_info = sequences_data['gene_info']
        chromosomes = []

        print(f"\n🔍 分析染色体分布...")

        # 收集所有染色体
        all_chroms = []
        for info in gene_info:
            chrom = str(info['chromosome']).strip()
            all_chroms.append(chrom)

        # 显示染色体类型统计
        unique_chroms = list(set(all_chroms))
        print(f"  原始染色体类型: {len(unique_chroms)} 种")
        print(f"  示例染色体: {unique_chroms[:10]}")

        # 过滤出真正的核染色体
        for chrom in all_chroms:
            if is_nuclear_chromosome(chrom, species):
                chrom_normalized = normalize_chromosome(chrom)
                if chrom_normalized:
                    chromosomes.append(chrom_normalized)

        unique_chromosomes = sorted(set(chromosomes), key=lambda x: int(x))

        # 只保留真正的核染色体
        valid_chromosomes = []
        for chrom in unique_chromosomes:
            try:
                chrom_num = int(chrom)
                if species in ['sol', 'solanum']:
                    if 1 <= chrom_num <= 12:  # 番茄只有12条核染色体
                        valid_chromosomes.append(chrom)
                elif species in ['ara', 'arabidopsis']:
                    if 1 <= chrom_num <= 5:  # 拟南芥只有5条核染色体
                        valid_chromosomes.append(chrom)
                elif species in ['zea', 'zea_mays']:
                    if 1 <= chrom_num <= 10:  # 玉米只有10条核染色体
                        valid_chromosomes.append(chrom)
                elif species in ['sor', 'sbicolor']:
                    if 1 <= chrom_num <= 10:  # 高粱只有10条核染色体
                        valid_chromosomes.append(chrom)
            except:
                continue

        print(f"📊 检测到的核染色体: {valid_chromosomes}")
        print(f"📊 染色体数量: {len(valid_chromosomes)}")

        return valid_chromosomes

    def prepare_split_datasets(self, sequences_data, expression_df, split_info):
        """按整条染色体准备训练/验证/测试数据集。"""
        gene_info = sequences_data['gene_info']
        sequences = sequences_data['sequences']
        target_genes = sequences_data['target_genes']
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
            if not chrom:
                skipped_genes += 1
                continue
            split_name = None
            for name, chroms in split_sets.items():
                if chrom in chroms:
                    split_name = name
                    break
            if split_name is None:
                skipped_genes += 1
                continue
            buckets[split_name]['sequences'].append(sequences[idx])
            buckets[split_name]['expressions'].append(expression_df.loc[gene_id, TARGET_COLUMN])
            buckets[split_name]['gene_ids'].append(gene_id)

        if skipped_genes > 0:
            print(f"  跳过 {skipped_genes} 个无法分配到数据集的基因")
        for name in ['train', 'val', 'test']:
            print(f"  {name}: {len(buckets[name]['gene_ids'])} 个基因，染色体 {split_info[name]}")
        if any(len(buckets[name]['gene_ids']) == 0 for name in ['train', 'val', 'test']):
            print("  ⚠️  训练/验证/测试集中有空集，跳过")
            return None, None, None

        transform = SequenceAugmentation(augment_prob=0.3, seed=self.seed) if self.augment else None
        train_dataset = GeneSequenceDataset(
            torch.stack(buckets['train']['sequences']),
            buckets['train']['gene_ids'],
            buckets['train']['expressions'],
            transform=transform,
            augment=self.augment,
            seed=self.seed
        )
        val_dataset = GeneSequenceDataset(
            torch.stack(buckets['val']['sequences']),
            buckets['val']['gene_ids'],
            buckets['val']['expressions'],
            augment=False
        )
        test_dataset = GeneSequenceDataset(
            torch.stack(buckets['test']['sequences']),
            buckets['test']['gene_ids'],
            buckets['test']['expressions'],
            augment=False
        )
        return train_dataset, val_dataset, test_dataset

    def train_for_split(self, species, split_info, sequences_data, expression_df):
        """按染色体 70/15/15 划分训练一次，并在测试集评估。"""
        print(f"\n  🔬 训练 {species.upper()} - 按染色体划分")
        print(f"  训练染色体: {split_info['train']}")
        print(f"  验证染色体: {split_info['val']}")
        print(f"  测试染色体: {split_info['test']}")
        print(f"  {'-' * 40}")

        train_dataset, val_dataset, test_dataset = self.prepare_split_datasets(
            sequences_data, expression_df, split_info
        )
        if train_dataset is None:
            return None

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            drop_last=True,
            generator=torch.Generator().manual_seed(self.seed)
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size * 2,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size * 2,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

        seq_length = sequences_data['sequences'].shape[-1]
        model = Conv1DRegression(input_channels=4, seq_length=seq_length)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  📊 模型参数: {total_params:,} 总参数, {trainable_params:,} 可训练参数")

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"  🔧 使用设备: {device}")
        trainer = CNNTrainer(
            model,
            device=device,
            learning_rate=self.learning_rate,
            patience=self.patience,
            seed=self.seed
        )

        print(f"  🚀 开始训练，共 {self.epochs} 个epoch...")
        training_history = trainer.train(train_loader, val_loader, epochs=self.epochs)
        val_loss, val_preds, val_targets, val_gene_ids = trainer.validate(val_loader)
        test_loss, test_preds, test_targets, test_gene_ids = trainer.validate(test_loader)
        val_metrics = evaluate_regression(val_targets, val_preds, val_gene_ids)
        test_metrics = evaluate_regression(test_targets, test_preds, test_gene_ids)

        evaluation_results = {
            'species': str(species),
            'full_species': str(SPECIES_CONFIG[species]['full_name']),
            'tissue': str(self.tissue),
            'split_mode': 'chromosome_split',
            'train_chromosomes': split_info['train'],
            'val_chromosomes': split_info['val'],
            'test_chromosomes': split_info['test'],
            'model_type': 'CNN',
            'best_epoch': int(training_history['best_epoch'] + 1),
            'best_val_loss': float(training_history['best_val_loss']),
            'num_train_genes': int(len(train_dataset)),
            'num_val_genes': int(len(val_dataset)),
            'num_test_genes': int(len(test_dataset)),
            'model_params': int(total_params),
            'trainable_params': int(trainable_params),
            'random_seed': int(self.seed),
            'validation': val_metrics,
            'test': test_metrics,
        }

        print("\n📊 验证集指标:")
        print_evaluation_summary(val_metrics)
        print("\n📊 测试集指标:")
        print_evaluation_summary(test_metrics)

        split_label = 'chromosome_split'
        self.save_predictions(species, split_label + '_val', val_gene_ids, val_targets, val_preds, val_metrics)
        self.save_predictions(species, split_label + '_test', test_gene_ids, test_targets, test_preds, test_metrics)
        self.save_model(species, split_label, model, trainer, evaluation_results)
        self.save_training_history(species, split_label, training_history)
        return evaluation_results

    def save_predictions(self, species, chromosome, gene_ids, y_true, y_pred, metrics):
        """保存预测结果"""
        predictions_dir = os.path.join(self.output_dir, 'predictions')
        os.makedirs(predictions_dir, exist_ok=True)

        # 创建预测结果DataFrame
        pred_df = pd.DataFrame({
            'gene_id': gene_ids,
            'true_expression': y_true,
            'predicted_expression': y_pred,
            'residual': y_pred - y_true,
            'absolute_error': np.abs(y_pred - y_true)
        })

        # 按表达量分位数
        pred_df['true_quantile'] = pd.qcut(pred_df['true_expression'], 10, labels=False, duplicates='drop')
        pred_df['pred_quantile'] = pd.qcut(pred_df['predicted_expression'], 10, labels=False, duplicates='drop')
        pred_df['quantile_match'] = pred_df['true_quantile'] == pred_df['pred_quantile']

        # 保存预测结果
        pred_file = os.path.join(
            predictions_dir,
            f'{species}_{self.tissue}_chrom{chromosome}_seed{self.seed}_predictions.csv'
        )
        pred_df.to_csv(pred_file, index=False)

        # 保存指标 - 确保所有值都是可序列化的
        safe_metrics = self.convert_for_json(metrics)

        metrics_file = os.path.join(
            predictions_dir,
            f'{species}_{self.tissue}_chrom{chromosome}_seed{self.seed}_metrics.json'
        )
        with open(metrics_file, 'w') as f:
            json.dump(safe_metrics, f, indent=2)

        print(f"  💾 预测结果已保存: {pred_file}")
        print(f"  📈 评估指标已保存: {metrics_file}")

    def save_model(self, species, chromosome, model, trainer, metrics):
        """保存模型"""
        models_dir = os.path.join(self.output_dir, 'models')
        os.makedirs(models_dir, exist_ok=True)

        model_file = os.path.join(
            models_dir,
            f'{species}_{self.tissue}_chrom{chromosome}_seed{self.seed}_best.pth'
        )

        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'metrics': metrics,
            'species': species,
            'tissue': self.tissue,
            'chromosome': chromosome,
            'random_seed': self.seed,
            'timestamp': datetime.now().isoformat()
        }, model_file)

        print(f"  💾 模型已保存: {model_file}")

    def save_training_history(self, species, chromosome, history):
        """保存训练历史"""
        logs_dir = os.path.join(self.output_dir, 'logs')
        os.makedirs(logs_dir, exist_ok=True)

        history_file = os.path.join(
            logs_dir,
            f'{species}_{self.tissue}_chrom{chromosome}_seed{self.seed}_history.json'
        )

        # 确保history也是可序列化的
        safe_history = self.convert_for_json(history)

        with open(history_file, 'w') as f:
            json.dump(safe_history, f, indent=2)

    def train_all_species(self):
        """训练所有物种"""
        print(f"\n{'=' * 80}")
        print(f"🌱 开始训练CNN回归模型 (种子: {self.seed})")
        print(f"组织类型: {self.tissue}")
        print(f"训练轮数: {self.epochs}")
        print(f"批次大小: {self.batch_size}")
        print(f"处理逻辑: 只处理核染色体基因")
        print(f"表达量处理: log2转换后平均 (与机器学习代码完全一致)")
        print(f"数据划分: 按染色体 70/15/15")
        print(f"随机种子: {self.seed} (确保结果可复现)")
        print(f"{'=' * 80}")

        # 保存实验配置
        config = {
            'tissue': self.tissue,
            'augment': self.augment,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'learning_rate': self.learning_rate,
            'patience': self.patience,
            'sequences_dir': self.sequences_dir,
            'output_dir': self.output_dir,
            'random_seed': self.seed,
            'timestamp': datetime.now().isoformat(),
            'filter_non_nuclear': True,
            'split_mode': 'chromosome_split_70_15_15',
            'expression_preprocessing': 'log2_mean_identical_to_ml',
            'reproducible': True,
            'deterministic': torch.backends.cudnn.deterministic,
            'cuda_available': torch.cuda.is_available()
        }

        config_file = os.path.join(self.output_dir, 'logs', f'experiment_config_seed{self.seed}.json')
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"⚙️  实验配置已保存: {config_file}")

        # 对每个物种进行训练
        for species in SPECIES_CONFIG.keys():
            print(f"\n{'=' * 60}")
            print(f"🌿 处理物种: {species.upper()} ({SPECIES_CONFIG[species]['full_name']})")
            print(f"{'=' * 60}")

            # 加载并过滤数据
            sequences_data, expression_df = self.load_and_filter_data(species)
            if sequences_data is None or expression_df is None:
                print(f"❌ 数据加载失败，跳过 {species}")
                continue

            chromosomes = self.get_nuclear_chromosomes(sequences_data, species)
            train_chroms, val_chroms, test_chroms = split_chromosomes(
                chromosomes, seed=self.seed, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15
            )
            split_info = {'train': train_chroms, 'val': val_chroms, 'test': test_chroms}
            result = self.train_for_split(species, split_info, sequences_data, expression_df)

            if result is not None:
                test = result['test']
                val = result['validation']
                avg_results = {
                    'species': str(species),
                    'full_species': str(SPECIES_CONFIG[species]['full_name']),
                    'tissue': str(self.tissue),
                    'model_type': 'CNN',
                    'split_mode': 'chromosome_split',
                    'train_chromosomes': ','.join(train_chroms),
                    'val_chromosomes': ','.join(val_chroms),
                    'test_chromosomes': ','.join(test_chroms),
                    'test_r2': float(test['r2']),
                    'test_mse': float(test['mse']),
                    'test_rmse': float(test['rmse']),
                    'test_mae': float(test['mae']),
                    'test_pearson': float(test['pearson_corr']),
                    'test_spearman': float(test['spearman_corr']),
                    'val_r2': float(val['r2']),
                    'val_pearson': float(val['pearson_corr']),
                    'val_spearman': float(val['spearman_corr']),
                    'num_train_genes': int(result['num_train_genes']),
                    'num_val_genes': int(result['num_val_genes']),
                    'num_test_genes': int(result['num_test_genes']),
                    'random_seed': int(self.seed),
                }
                # 保存物种总结
                summary_file = os.path.join(
                    self.output_dir, 'predictions',
                    f'{species}_{self.tissue}_seed{self.seed}_summary.json'
                )

                summary_data = {
                    'summary_results': avg_results,
                    'split_result': result,
                }

                # 转换整个数据结构
                safe_summary_data = self.convert_for_json(summary_data)

                with open(summary_file, 'w') as f:
                    json.dump(safe_summary_data, f, indent=2)

                print(f"\n📋 {species.upper()} 物种总结:")
                print(f"  • 测试R²: {avg_results['test_r2']:.4f}")
                print(f"  • 测试Pearson: {avg_results['test_pearson']:.4f}")
                print(f"  • 测试Spearman: {avg_results['test_spearman']:.4f}")
                print(f"  • 测试RMSE: {avg_results['test_rmse']:.4f}")
                print(f"  • 测试基因数: {avg_results['num_test_genes']}")
                print(f"  • 随机种子: {self.seed}")

                self.all_results.append(avg_results)

        # 生成最终报告
        self.generate_final_report()

        print(f"\n{'=' * 80}")
        print(f"🎉 所有物种训练完成!")
        print(f"结果保存在: {self.output_dir}")
        print(f"随机种子: {self.seed} (结果可复现)")
        print(f"提示: 使用相同种子重新运行将得到相同结果")
        print(f"{'=' * 80}")

    def generate_final_report(self):
        """生成最终实验报告。"""
        if not self.all_results:
            print("⚠️ 没有训练结果可报告")
            return

        print(f"\n{'=' * 80}")
        print(f"📊 最终实验报告 (种子: {self.seed})")
        print(f"{'=' * 80}")

        summary_df = pd.DataFrame([self.convert_for_json(r) for r in self.all_results])
        print(f"\n📈 CNN模型测试集性能对比 (组织: {self.tissue}, 种子: {self.seed})")
        print("-" * 80)
        for _, row in summary_df.iterrows():
            print(f"\n物种: {row['species'].upper()}")
            print(f"  R²:       {row['test_r2']:.4f}")
            print(f"  Pearson:  {row['test_pearson']:.4f}")
            print(f"  Spearman: {row['test_spearman']:.4f}")
            print(f"  RMSE:     {row['test_rmse']:.4f}")
            print(f"  染色体: train={row['train_chromosomes']} val={row['val_chromosomes']} test={row['test_chromosomes']}")

        report_file = os.path.join(
            self.output_dir,
            f'final_report_{self.tissue}_seed{self.seed}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        )
        summary_df.to_csv(report_file, index=False)
        print(f"\n📄 最终报告已保存: {report_file}")


# =================================================================
# 主函数
# =================================================================

def main():
    parser = argparse.ArgumentParser(description='训练CNN回归模型进行基因表达预测（可复现版本）')

    # 主要参数
    parser.add_argument('--tissue', type=str, default='leaf',
                        choices=['leaf', 'root'],
                        help='组织类型 (叶片或根)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批次大小')

    # 随机种子参数
    parser.add_argument('--seed', type=int, default=None,
                        help='只跑一个随机种子；不指定则使用 --seeds')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 456, 1024],
                        help='随机种子列表，默认: 42 456 1024')

    # 可选参数
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='学习率')
    parser.add_argument('--patience', type=int, default=15,
                        help='早停耐心值')
    parser.add_argument('--no_augment', action='store_true',
                        help='禁用数据增强')
    parser.add_argument('--sequences_dir', type=str,
                        default='../Results_CNN_SSR/precomputed_sequences',
                        help='预处理序列目录')
    parser.add_argument('--output_dir', type=str,
                        default='./Results_LabelMeanLog2/DeepCRE',
                        help='输出目录')
    parser.add_argument('--cpu', action='store_true',
                        help='强制使用CPU (默认为GPU可用时使用GPU)')

    args = parser.parse_args()

    # 打印配置
    print("🔧 训练配置:")
    print(f"  组织类型: {args.tissue}")
    print(f"  训练轮数: {args.epochs}")
    print(f"  批次大小: {args.batch_size}")
    print(f"  随机种子: {args.seed if args.seed is not None else args.seeds}")
    print(f"  学习率: {args.learning_rate}")
    print(f"  早停耐心: {args.patience}")
    print(f"  数据增强: {not args.no_augment}")
    print(f"  序列目录: {args.sequences_dir}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  染色体处理: 只处理核染色体")
    print(f"  表达量处理: log2转换后平均 (与机器学习代码完全一致)")
    print(f"  可复现性: 启用 (使用固定随机种子)")

    # 设置设备
    if args.cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        print("  强制使用CPU")

    seeds = [args.seed] if args.seed is not None else args.seeds
    for seed in seeds:
        print(f"\n{'#' * 80}")
        print(f"🎲 开始 DeepCRE 训练 seed={seed}")
        print(f"{'#' * 80}")
        trainer = ConvNetworkRegressionFinal(
            sequences_dir=args.sequences_dir,
            output_dir=args.output_dir,
            tissue=args.tissue,
            augment=not args.no_augment,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            patience=args.patience,
            seed=seed
        )
        trainer.train_all_species()


if __name__ == "__main__":
    main()

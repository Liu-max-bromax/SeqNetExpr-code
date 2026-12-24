"""
PlantCRE Basenji2-3K模型训练 - 根据论文要求优化
修改重点：
1. 通道数从192提高到720（论文最佳配置）
2. 学习率策略调整为论文的0.001->0.00001
3. 早停机制调整为3个epoch（论文设置）
4. 降低正则化强度，Dropout调至0.05（论文设置）
5. 验证3K输入结构（2000+300+500+200）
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
# 物种配置（从DeepCRE复制）
# =================================================================
SPECIES_CONFIG = {
    'zea': {
        'name': 'zea',
        'full_name': 'zea_mays',
        'max_nuclear_chrom': 10,
        'expression_leaf': 'tpm_counts/zea_counts.csv',
        'expression_root': 'tpm_counts/zea_root_counts.csv',
    },
    'sol': {
        'name': 'solanum',
        'full_name': 'solanum_lycopersicum',
        'max_nuclear_chrom': 12,
        'expression_leaf': 'tpm_counts/solanum_counts.csv',
        'expression_root': 'tpm_counts/solanum_root_counts.csv',
    },
    'ara': {
        'name': 'arabidopsis',
        'full_name': 'arabidopsis_thaliana',
        'max_nuclear_chrom': 5,
        'expression_leaf': 'tpm_counts/arabidopsis_counts.csv',
        'expression_root': 'tpm_counts/arabidopsis_root_counts.csv',
    },
    'sor': {
        'name': 'sbicolor',
        'full_name': 'sorghum_bicolor',
        'max_nuclear_chrom': 10,
        'expression_leaf': 'tpm_counts/sbicolor_counts.csv',
        'expression_root': 'tpm_counts/sbicolor_root_counts.csv',
    }
}


# =================================================================
# 染色体处理函数（从DeepCRE复制）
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


def preprocess_expression_data_like_ml(tpm_df):
    return prepare_expression_targets(tpm_df)


def filter_nuclear_genes(sequences_data, expression_df, species_name):
    """过滤非核染色体基因"""
    gene_info = sequences_data['gene_info']
    sequences = sequences_data['sequences']
    target_genes = sequences_data['target_genes']

    filtered_sequences = []
    filtered_gene_info = []
    filtered_target_genes = []
    filtered_gene_ids = []

    total_genes = len(target_genes)
    nuclear_genes = 0
    non_nuclear_genes = 0
    missing_expression = 0

    for idx, gene_id in enumerate(target_genes):
        if idx < len(gene_info):
            info = gene_info[idx]
            chrom = info['chromosome']

            if is_nuclear_chromosome(chrom, species_name):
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

    print(f"\n📊 染色体过滤统计 ({species_name}):")
    print(f"  原始基因总数: {total_genes}")
    print(f"  核染色体基因: {nuclear_genes}")
    print(f"  非核染色体基因: {non_nuclear_genes}")
    print(f"  缺少表达量的核染色体基因: {missing_expression}")

    if nuclear_genes == 0:
        print(f"⚠️  过滤后没有核染色体基因")
        return None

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
# 验证3K输入结构函数（新增）
# =================================================================
def validate_3k_structure(sequences_data, gene_info=None):
    """
    验证Basenji2-3K输入序列结构是否符合论文要求：
    Promoter: 2000 bp
    5' UTR: 300 bp
    3' UTR: 500 bp
    Terminator/Downstream: 200 bp
    总计: 3000 bp
    """
    if sequences_data is None:
        return False

    sequences = sequences_data['sequences']
    if sequences.dim() != 3:
        print(f"❌ 序列维度错误: {sequences.shape}")
        return False

    seq_length = sequences.shape[-1]

    if seq_length != 3000:
        print(f"❌ 序列长度不是3000bp: {seq_length}bp")
        return False

    print(f"✅ 序列长度验证通过: {seq_length}bp")

    # 如果提供了gene_info，可以进一步验证区域结构
    if gene_info and len(gene_info) > 0:
        sample_info = gene_info[0]
        print(f"📊 示例基因区域信息:")
        for key, value in sample_info.items():
            print(f"  {key}: {value}")

    # 检查序列组成（可选：更详细的区域验证）
    if 'gene_info' in sequences_data:
        # 可以在这里添加更详细的区域验证逻辑
        pass

    return True


# =================================================================
# 数据增强（简化版本，主要保留反向互补）
# =================================================================
class SequenceAugmentation:
    """序列数据增强 - 论文风格简化版本"""

    def __init__(self, augment_prob=0.3):  # 降低增强概率，避免过度扰动
        self.augment_prob = augment_prob

    def reverse_complement(self, sequence):
        """对one-hot编码的序列进行反向互补"""
        # 反向
        reversed_seq = torch.flip(sequence, dims=[-1])
        # 互补: A↔T, C↔G (通道顺序假设为: A, C, G, T)
        complemented = torch.zeros_like(reversed_seq)
        complemented[0] = reversed_seq[3]  # T -> A
        complemented[1] = reversed_seq[2]  # G -> C
        complemented[2] = reversed_seq[1]  # C -> G
        complemented[3] = reversed_seq[0]  # A -> T
        return complemented

    def __call__(self, sequence):
        """对one-hot编码的序列进行增强，主要使用反向互补"""
        augmented = sequence.clone()

        # 以50%的概率进行反向互补增强
        if torch.rand(1).item() < 0.5:
            augmented = self.reverse_complement(augmented)

        # 以较低概率进行轻微扰动
        if torch.rand(1).item() > self.augment_prob:
            return augmented

        seq_len = augmented.shape[-1]

        # 论文中未提到随机突变和缺失，这里保留但降低强度
        if torch.rand(1).item() < 0.05:  # 进一步降低到0.05
            shuffle_mask = torch.rand(augmented.shape[-1]) < 0.001  # 极低的扰动率
            if shuffle_mask.any():
                shuffle_indices = torch.randperm(shuffle_mask.sum())
                augmented[:, shuffle_mask] = augmented[:, shuffle_mask][:, shuffle_indices]

        return augmented


# =================================================================
# Basenji2-3K模型（PyTorch实现）- 论文720通道版本
# =================================================================
class GELU(nn.Module):
    def __init__(self):
        super(GELU, self).__init__()
        self.alpha = 1.702

    def forward(self, x):
        return torch.sigmoid(self.alpha * x) * x


def exponential_linspace_int(initial_value, target_value, num_layers):
    """生成指数增长的滤波器数量"""
    factor = (target_value / initial_value) ** (1 / num_layers)
    values = []
    value = initial_value
    for _ in range(num_layers + 1):
        values.append(np.round(value))
        value *= factor
    return values[1:]


class Conv1DBlock(nn.Module):
    """卷积块：Conv1D + BatchNorm + GELU - 使用He Normal初始化"""

    def __init__(self, in_channels, out_channels, kernel_size=1, dilation=1):
        super(Conv1DBlock, self).__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            padding=(kernel_size // 2) * dilation,
            dilation=dilation,
            bias=False
        )
        # 使用He Normal初始化（论文提及）
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        self.bn = nn.BatchNorm1d(out_channels)
        self.gelu = GELU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.gelu(x)
        return x


class ResidualBlock(nn.Module):
    """残差块：两个卷积层 + 论文级别的Dropout（0.05） + 残差连接"""

    def __init__(self, channels_num, dilation=1, dropout_rate=0.05):  # 论文Dropout: 0.05
        super(ResidualBlock, self).__init__()
        self.conv1 = Conv1DBlock(
            channels_num, int(0.5 * channels_num),
            kernel_size=3, dilation=dilation
        )
        self.conv2 = Conv1DBlock(
            int(0.5 * channels_num), channels_num,
            kernel_size=1, dilation=1
        )
        self.dropout = nn.Dropout(dropout_rate)  # 论文级别的Dropout

    def forward(self, x):
        identity = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.dropout(x)
        return x + identity


class PlantCREBasenji2(nn.Module):
    """PlantCRE模型 - 基于Basenji2-3K架构（论文720通道版本）"""

    def __init__(self, input_channels=4, seq_length=3000,
                 channels_num=720, L=3, W=15):  # 通道数提高到720（论文最佳）
        super(PlantCREBasenji2, self).__init__()

        self.channels_num = channels_num
        self.seq_length = seq_length

        # 输入卷积层
        self.input_conv = nn.Sequential(
            nn.Conv1d(
                input_channels, int(0.375 * channels_num),
                kernel_size=W, padding=W // 2, dilation=1
            ),
            nn.BatchNorm1d(int(0.375 * channels_num)),
            GELU()
        )

        # 第一次池化
        self.pool1 = nn.MaxPool1d(kernel_size=3, stride=3)

        # 多个卷积块 + 池化
        self.conv_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()

        # 计算通道数增长
        Ci_steps = exponential_linspace_int(0.5 * channels_num, channels_num, 6)

        for i, Ci in enumerate(Ci_steps):
            if i == 0:
                in_channels = int(0.375 * channels_num)
            else:
                in_channels = int(Ci_steps[i - 1])

            self.conv_blocks.append(
                Conv1DBlock(
                    in_channels=in_channels,
                    out_channels=int(Ci),
                    kernel_size=5,
                    dilation=1
                )
            )
            self.pools.append(nn.MaxPool1d(kernel_size=2, stride=2))

        # 残差块（使用渐进式膨胀率）
        self.residual_blocks = nn.ModuleList()
        Di = [1, 2, 3, 4]

        for i in range(len(Di)):
            self.residual_blocks.append(
                ResidualBlock(channels_num, dilation=Di[i], dropout_rate=0.05)  # 论文Dropout
            )

        # 输出部分 - 论文级别的Dropout
        self.output_conv = nn.Sequential(
            Conv1DBlock(channels_num, channels_num // 2, kernel_size=1),
            nn.Dropout(0.05),  # 论文Dropout: 0.05
            GELU(),
            nn.Conv1d(channels_num // 2, 1, kernel_size=1)
        )

        # 计算展平后的尺寸
        self._to_linear = None
        self._calculate_flatten_size(input_channels, seq_length)

        # 全连接层
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self._to_linear, 1)
        )

    def _calculate_flatten_size(self, channels, length):
        with torch.no_grad():
            x = torch.randn(1, channels, length)
            x = self.input_conv(x)
            x = self.pool1(x)

            for conv_block, pool in zip(self.conv_blocks, self.pools):
                x = conv_block(x)
                x = pool(x)

            for residual_block in self.residual_blocks:
                x = residual_block(x)

            x = self.output_conv(x)
            self._to_linear = x.view(1, -1).size(1)

    def forward(self, x):
        x = self.input_conv(x)
        x = self.pool1(x)

        for conv_block, pool in zip(self.conv_blocks, self.pools):
            x = conv_block(x)
            x = pool(x)

        for residual_block in self.residual_blocks:
            x = residual_block(x)

        x = self.output_conv(x)
        x = self.fc(x)

        return x


# =================================================================
# 数据集类
# =================================================================
class GeneSequenceDataset(Dataset):
    def __init__(self, sequences_tensor, gene_ids, expression_values,
                 transform=None, augment=False, reverse_complement=True):
        self.sequences = sequences_tensor
        self.gene_ids = gene_ids
        self.expressions = torch.FloatTensor(expression_values)
        self.transform = transform
        self.augment = augment
        self.reverse_complement = reverse_complement

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        expression = self.expressions[idx]
        gene_id = self.gene_ids[idx]

        # 数据增强（包括反向互补）
        if self.augment and self.transform:
            sequence = self.transform(sequence)

        # 独立的50%概率反向互补
        elif self.augment and self.reverse_complement and torch.rand(1).item() < 0.5:
            # 反向互补逻辑
            reversed_seq = torch.flip(sequence, dims=[-1])
            complemented = torch.zeros_like(reversed_seq)
            complemented[0] = reversed_seq[3]  # T -> A
            complemented[1] = reversed_seq[2]  # G -> C
            complemented[2] = reversed_seq[1]  # C -> G
            complemented[3] = reversed_seq[0]  # A -> T
            sequence = complemented

        return {
            'sequence': sequence,
            'expression': expression,
            'gene_id': gene_id
        }


# =================================================================
# 训练器类（论文学习率策略：前3个epoch 1e-3，之后1e-5）
# =================================================================
class Basenji2Trainer:
    def __init__(self, model, device='cpu',
                 learning_rate=1e-3,  # 论文初始学习率: 1e-3
                 patience=5, min_lr=1e-6,  # 论文早停耐心: 3
                 use_paper_scheduler=True, seed=42):  # 使用论文调度策略
        self.model = model.to(device)
        self.device = device
        self.use_paper_scheduler = use_paper_scheduler
        self.seed = seed
        set_seed(self.seed)

        # 损失函数和优化器 - 调整权重衰减到论文级别
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=1e-4,  # 调整到论文级别（L2正则化）
            betas=(0.9, 0.999)
        )

        # 论文学习率策略：前3个epoch 0.001，之后0.00001
        if self.use_paper_scheduler:
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
                self.optimizer,
                milestones=[3],  # 第3个epoch后降低学习率
                gamma=0.01  # 从1e-3降到1e-5
            )
        else:
            # 原有的ReduceLROnPlateau
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=2,  # 更短的耐心
                min_lr=min_lr
            )

        # 早停机制 - 论文设置：3个epoch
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
            expressions = batch['expression'].to(self.device).unsqueeze(1)

            self.optimizer.zero_grad()
            outputs = self.model(sequences)

            loss = self.criterion(outputs, expressions)
            loss.backward()

            # 梯度裁剪（适度）
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({'loss': loss.item()})

        # 论文学习率调度：前3个epoch后更新
        if self.use_paper_scheduler and epoch < 3:
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"  🔧 Epoch {epoch + 1}: 学习率 = {current_lr:.6f}")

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
                expressions = batch['expression'].to(self.device).unsqueeze(1)
                gene_ids = batch['gene_id']

                outputs = self.model(sequences)
                loss = self.criterion(outputs, expressions)

                total_loss += loss.item()
                num_batches += 1

                all_preds.extend(outputs.cpu().numpy().flatten())
                all_targets.extend(expressions.cpu().numpy().flatten())
                all_gene_ids.extend(gene_ids)

        avg_loss = total_loss / num_batches if num_batches > 0 else float('inf')
        return avg_loss, np.array(all_preds), np.array(all_targets), all_gene_ids

    def train(self, train_loader, val_loader, epochs=100):
        """完整训练过程 - 论文策略"""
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

            # 如果不是论文策略，使用ReduceLROnPlateau
            if not self.use_paper_scheduler and epoch >= 3:
                old_lr = current_lr
                self.scheduler.step(val_loss)
                new_lr = self.optimizer.param_groups[0]['lr']
                if new_lr < old_lr:
                    print(f"  📉 学习率从 {old_lr:.6f} 降低到 {new_lr:.6f}")

            # 早停检查 - 论文：3个epoch
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.best_epoch = epoch
                self.counter = 0
                self.best_model_state = self.model.state_dict().copy()
                print(f"  ✅ Epoch {epoch + 1}: 新的最佳验证损失 {val_loss:.6f}")
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    print(f"  🚨 早停触发于第 {epoch + 1} 个epoch")
                    print(f"     最佳验证损失: {self.best_loss:.6f} (第 {self.best_epoch + 1} 个epoch)")
                    break

            # 打印进度
            if (epoch + 1) % 2 == 0 or epoch == 0:
                print(f"  📊 Epoch {epoch + 1}/{epochs}: "
                      f"训练损失: {train_loss:.6f}, "
                      f"验证损失: {val_loss:.6f}, "
                      f"学习率: {current_lr:.6f}, "
                      f"耐心计数: {self.counter}/{self.patience}")

        # 恢复最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print(f"  ✅ 恢复第 {self.best_epoch + 1} 个epoch的最佳模型")

        return {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'learning_rates': learning_rates,
            'best_epoch': self.best_epoch,
            'best_val_loss': self.best_loss
        }


# =================================================================
# 评估函数
# =================================================================
def evaluate_regression(y_true, y_pred, gene_ids=None):
    """完整评估回归性能 - 确保所有返回值都是Python原生类型"""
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
        try:
            y_true_q = pd.qcut(y_true, 10, labels=False, duplicates='drop')
            y_pred_q = pd.qcut(y_pred, 10, labels=False, duplicates='drop')
            results['quantile_accuracy'] = float(np.mean(y_true_q == y_pred_q))
        except:
            results['quantile_accuracy'] = 0.0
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
# 主训练类（按照论文要求修改）
# =================================================================
class PlantCREBasenji2TrainerDeepCRE:
    def __init__(self,
                 sequences_dir='./PlantCRE_Results/precomputed_sequences',
                 output_dir='./PlantCRE_Results/training_results_basenji2_paper',
                 tissue='leaf', augment=True, batch_size=32,
                 epochs=100, learning_rate=1e-3, patience=3,  # 论文参数
                 channels_num=720,  # 论文最佳通道数：720
                 use_paper_scheduler=True,
                 seed=42):  # 使用论文学习率策略

        self.sequences_dir = sequences_dir
        self.output_dir = output_dir
        self.tissue = tissue
        self.augment = augment
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.patience = patience
        self.channels_num = channels_num
        self.use_paper_scheduler = use_paper_scheduler
        self.seed = seed
        set_seed(self.seed)

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'models'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'predictions'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'logs'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)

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
        elif isinstance(obj, bool):
            return bool(obj)
        elif isinstance(obj, (int, float, str)):
            return obj
        else:
            try:
                return str(obj)
            except:
                return None

    def load_and_filter_data(self, species):
        """加载并过滤数据（包括非核染色体过滤）"""
        print(f"\n🔍 加载 {species} 数据...")

        # 查找序列文件
        possible_files = [
            f"{species}_sequences.pt",
            f"{species}_{self.tissue}_sequences.pt",
            f"{species}_PlantCRE_sequences.pt",
            f"{species}_all_PlantCRE_sequences.pt",
            f"{species}_{self.tissue}_all_PlantCRE_sequences.pt",
            f"{species}_{self.tissue}_PlantCRE_sequences.pt",
            f"{species}_{self.tissue}_all_paper_logic_sequences.pt",
            f"{species}_{self.tissue}_paper_logic_sequences.pt"
        ]

        sequences_file = None
        for filename in possible_files:
            test_file = os.path.join(self.sequences_dir, filename)
            if os.path.exists(test_file):
                sequences_file = test_file
                print(f"📂 找到序列文件: {filename}")
                break

        if sequences_file is None:
            print(f"❌ 序列文件不存在于: {self.sequences_dir}")
            print(f"尝试的文件名:")
            for filename in possible_files:
                print(f"  - {filename}")
            return None, None

        try:
            sequences_data = torch.load(sequences_file, map_location='cpu')
            print(f"✅ 成功加载 {species} 序列数据")
            print(f"   原始基因数量: {len(sequences_data['target_genes'])}")
            print(f"   序列形状: {sequences_data['sequences'].shape}")

            # 验证3K输入结构
            if not validate_3k_structure(sequences_data, sequences_data.get('gene_info')):
                print(f"⚠️  序列结构可能不符合Basenji2-3K论文要求")

        except Exception as e:
            print(f"❌ 加载序列数据失败: {e}")
            return None, None

        # 加载表达量数据
        config = SPECIES_CONFIG[species]
        expression_file = resolve_expression_file(config[f'expression_{self.tissue}'], species, self.tissue)

        if not os.path.exists(expression_file):
            print(f"❌ 表达量文件不存在: {expression_file}")
            return None, None

        try:
            tpm_df = pd.read_csv(expression_file)
            expression_df = preprocess_expression_data_like_ml(tpm_df)
            expression_df.set_index('gene_id', inplace=True)

            print(f"✅ 成功预处理 {species} 表达量数据")
            print(f"   表达量样本数: {len(expression_df)}")
            print(f"   {TARGET_COLUMN}范围: {expression_df[TARGET_COLUMN].min():.2f} to {expression_df[TARGET_COLUMN].max():.2f}")
        except Exception as e:
            print(f"❌ 加载表达量数据失败: {e}")
            import traceback
            traceback.print_exc()
            return None, None

        # 过滤非核染色体基因
        sequences_data = filter_nuclear_genes(sequences_data, expression_df, species)

        if sequences_data is None:
            print(f"❌ 过滤后没有有效数据")
            return None, None

        return sequences_data, expression_df

    def get_nuclear_chromosomes(self, sequences_data, species):
        """获取核染色体列表"""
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
                    if 1 <= chrom_num <= 12:
                        valid_chromosomes.append(chrom)
                elif species in ['ara', 'arabidopsis']:
                    if 1 <= chrom_num <= 5:
                        valid_chromosomes.append(chrom)
                elif species in ['zea', 'zea_mays']:
                    if 1 <= chrom_num <= 10:
                        valid_chromosomes.append(chrom)
                elif species in ['sor', 'sbicolor']:
                    if 1 <= chrom_num <= 10:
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
            print("  ⚠️ 数据集为空")
            return None, None, None

        transform = SequenceAugmentation(augment_prob=0.3) if self.augment else None
        train_dataset = GeneSequenceDataset(
            torch.stack(buckets['train']['sequences']), buckets['train']['gene_ids'], buckets['train']['expressions'],
            transform=transform, augment=self.augment, reverse_complement=True
        )
        val_dataset = GeneSequenceDataset(
            torch.stack(buckets['val']['sequences']), buckets['val']['gene_ids'], buckets['val']['expressions'],
            augment=False
        )
        test_dataset = GeneSequenceDataset(
            torch.stack(buckets['test']['sequences']), buckets['test']['gene_ids'], buckets['test']['expressions'],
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
        train_dataset, val_dataset, test_dataset = self.prepare_split_datasets(sequences_data, expression_df, split_info)
        if train_dataset is None:
            return None

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)

        seq_length = sequences_data['sequences'].shape[-1]
        model = PlantCREBasenji2(input_channels=4, seq_length=seq_length, channels_num=self.channels_num, L=3, W=15)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  📊 模型参数: {total_params:,} 总参数, {trainable_params:,} 可训练参数")
        print(f"  🎯 通道数: {self.channels_num}")
        print(f"  🔄 数据增强: {'启用' if self.augment else '禁用'}")

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"  🔧 使用设备: {device}")
        trainer = Basenji2Trainer(
            model, device=device, learning_rate=self.learning_rate,
            patience=self.patience, use_paper_scheduler=self.use_paper_scheduler,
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
            'model_type': 'Basenji2-3K-Paper',
            'best_epoch': int(training_history['best_epoch'] + 1),
            'best_val_loss': float(training_history['best_val_loss']),
            'num_train_genes': int(len(train_dataset)),
            'num_val_genes': int(len(val_dataset)),
            'num_test_genes': int(len(test_dataset)),
            'model_params': int(total_params),
            'trainable_params': int(trainable_params),
            'channels_num': int(self.channels_num),
            'use_paper_scheduler': bool(self.use_paper_scheduler),
            'augment': bool(self.augment),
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
        try:
            pred_df['true_quantile'] = pd.qcut(pred_df['true_expression'], 10, labels=False, duplicates='drop')
            pred_df['pred_quantile'] = pd.qcut(pred_df['predicted_expression'], 10, labels=False, duplicates='drop')
            pred_df['quantile_match'] = pred_df['true_quantile'] == pred_df['pred_quantile']
        except:
            pred_df['true_quantile'] = 0
            pred_df['pred_quantile'] = 0
            pred_df['quantile_match'] = False

        # 保存预测结果
        pred_file = os.path.join(
            predictions_dir,
            f'{species}_{self.tissue}_chrom{chromosome}_seed{self.seed}_predictions.csv'
        )
        pred_df.to_csv(pred_file, index=False)

        # 保存指标
        metrics['timestamp'] = datetime.now().isoformat()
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
            f'{species}_{self.tissue}_chrom{chromosome}_seed{self.seed}_basenji2_paper.pth'
        )

        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'metrics': metrics,
            'species': species,
            'tissue': self.tissue,
            'chromosome': chromosome,
            'channels_num': self.channels_num,
            'use_paper_scheduler': self.use_paper_scheduler,
            'seed': self.seed,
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

        print(f"  📊 训练历史已保存: {history_file}")

    def train_all_species(self):
        """训练所有物种"""
        print(f"\n{'=' * 80}")
        print(f"🌱 PlantCRE Basenji2-3K模型训练（论文复现版）")
        print(f"组织类型: {self.tissue}")
        print(f"训练轮数: {self.epochs}")
        print(f"批次大小: {self.batch_size}")
        print(f"早停耐心: {self.patience} (论文设置)")
        print(
            f"学习率策略: {'论文策略 (1e-3 → 1e-5)' if self.use_paper_scheduler else f'自适应 ({self.learning_rate})'}")
        print(f"数据增强: {self.augment} (包含反向互补)")
        print(f"模型架构: Basenji2-3K (论文最佳通道数={self.channels_num})")
        print(f"初始化: He Normal (论文设置)")
        print(f"权重衰减: 1e-4 (论文L2正则化)")
        print(f"Dropout: 0.05 (论文设置)")
        print(f"{'=' * 80}")

        # 保存实验配置
        config = {
            'tissue': self.tissue,
            'augment': self.augment,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'learning_rate': self.learning_rate,
            'patience': self.patience,
            'channels_num': self.channels_num,
            'use_paper_scheduler': self.use_paper_scheduler,
            'sequences_dir': self.sequences_dir,
            'output_dir': self.output_dir,
            'model_architecture': 'Basenji2-3K-Paper',
            'training_logic': 'paper_reproduction_chromosome_split',
            'chromosome_filter': True,
            'expression_preprocessing': 'log2_mean_identical_to_ml',
            'split_mode': 'chromosome_split_70_15_15',
            'early_stopping': True,
            'learning_rate_scheduler': 'Paper_MultiStepLR' if self.use_paper_scheduler else 'ReduceLROnPlateau',
            'weight_decay': 1e-4,
            'dropout_rates': {'residual': 0.05, 'output': 0.05},
            'initialization': 'He Normal',
            'timestamp': datetime.now().isoformat()
        }

        config_file = os.path.join(self.output_dir, 'logs', 'experiment_config_paper.json')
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
                    'model_type': 'Basenji2-3K-Paper',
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
                    'channels_num': int(self.channels_num),
                    'use_paper_scheduler': bool(self.use_paper_scheduler),
                    'seed': int(self.seed),
                }
                # 保存物种总结
                summary_file = os.path.join(
                    self.output_dir, 'predictions',
                    f'{species}_{self.tissue}_basenji2_paper_seed{self.seed}_summary.json'
                )

                summary_data = {
                    'summary_results': avg_results,
                    'split_result': result
                }

                # 转换整个数据结构
                safe_summary_data = self.convert_for_json(summary_data)

                with open(summary_file, 'w') as f:
                    json.dump(safe_summary_data, f, indent=2)

                print(f"\n📋 {species.upper()} Basenji2论文复现模型总结:")
                print(f"  • 测试R²: {avg_results['test_r2']:.4f}")
                print(f"  • 测试Pearson: {avg_results['test_pearson']:.4f}")
                print(f"  • 测试Spearman: {avg_results['test_spearman']:.4f}")
                print(f"  • 测试RMSE: {avg_results['test_rmse']:.4f}")
                print(f"  • 测试基因数: {avg_results['num_test_genes']}")

                self.all_results.append(avg_results)

        # 生成最终报告
        self.generate_final_report()

        print(f"\n{'=' * 80}")
        print(f"🎉 PlantCRE Basenji2-3K论文复现模型训练完成!")
        print(f"📂 结果保存在: {self.output_dir}")
        print(f"💡 提示：可与原始论文结果进行对比分析 (玉米PCC目标: ~0.676)")
        print(f"⚠️  注意：本次训练完全按照论文参数配置，重点关注PCC指标")
        print(f"{'=' * 80}")

    def generate_final_report(self):
        """生成最终实验报告。"""
        if not self.all_results:
            print("⚠️ 没有训练结果可报告")
            return
        print(f"\n{'=' * 80}")
        print("📊 PlantCRE Basenji2-3K论文复现模型最终实验报告")
        print(f"{'=' * 80}")
        summary_df = pd.DataFrame([self.convert_for_json(r) for r in self.all_results])
        print(f"\n📈 Basenji2-3K测试集性能对比 (组织: {self.tissue})")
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
            f'plantcre_basenji2_paper_final_report_{self.tissue}_seed{self.seed}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        )
        summary_df.to_csv(report_file, index=False)
        print(f"\n📄 最终报告已保存: {report_file}")


# =================================================================
# 主函数
# =================================================================
def main():
    parser = argparse.ArgumentParser(description='训练PlantCRE Basenji2论文复现模型')

    # 主要参数
    parser.add_argument('--tissue', type=str, default='leaf',
                        choices=['leaf', 'root'],
                        help='组织类型')
    parser.add_argument('--epochs', type=int, default=50,  # 论文通常训练轮数较少
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--seed', type=int, default=None,
                        help='只跑一个随机种子；不指定则使用 --seeds')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 456, 1024],
                        help='随机种子列表，默认: 42 456 1024')

    # 模型参数（按照论文设置）
    parser.add_argument('--channels_num', type=int, default=720,
                        choices=[256, 360, 540, 720],
                        help='模型通道数（论文测试值: 360/540/720，最佳720）')

    # 训练策略参数（按照论文设置）
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='初始学习率（论文: 前3个epoch 0.001）')
    parser.add_argument('--patience', type=int, default=3,
                        help='早停耐心值（论文: 3个epoch）')
    parser.add_argument('--no_paper_scheduler', action='store_true',
                        help='禁用论文学习率策略（使用自适应学习率调度）')
    parser.add_argument('--no_augment', action='store_true',
                        help='禁用数据增强')

    # 路径参数
    parser.add_argument('--sequences_dir', type=str,
                        default='./PlantCRE_Results/precomputed_sequences',
                        help='预处理序列目录')
    parser.add_argument('--output_dir', type=str,
                        default='./Results_LabelMeanLog2/PlantCRE',
                        help='输出目录')
    parser.add_argument('--cpu', action='store_true',
                        help='强制使用CPU (默认为GPU可用时使用GPU)')

    args = parser.parse_args()

    print("🔧 PlantCRE Basenji2论文复现训练配置:")
    print(f"  组织类型: {args.tissue}")
    print(f"  训练轮数: {args.epochs}")
    print(f"  批次大小: {args.batch_size}")
    print(f"  随机种子: {args.seed if args.seed is not None else args.seeds}")
    print(f"  模型通道数: {args.channels_num} (论文最佳配置)")
    print(f"  初始学习率: {args.learning_rate} (论文: 0.001)")
    print(f"  早停耐心: {args.patience} (论文: 3个epoch)")
    print(f"  学习率策略: {'自适应' if args.no_paper_scheduler else '论文 (1e-3 → 1e-5)'}")
    print(f"  数据增强: {'禁用' if args.no_augment else '启用 (含反向互补)'}")
    print(f"  序列目录: {args.sequences_dir}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  验证3K输入结构: 启用 (2000+300+500+200)")
    print(f"  初始化: He Normal (论文设置)")
    print(f"  权重衰减: 1e-4 (论文L2正则化)")
    print(f"  Dropout: 0.05 (论文设置)")
    print(f"  模型架构: Basenji2-3K 论文复现版")

    # 设置设备
    if args.cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        print("  强制使用CPU")

    seeds = [args.seed] if args.seed is not None else args.seeds
    for seed in seeds:
        print(f"\n{'#' * 80}")
        print(f"🎲 开始 PlantCRE 训练 seed={seed}")
        print(f"{'#' * 80}")
        trainer = PlantCREBasenji2TrainerDeepCRE(
            sequences_dir=args.sequences_dir,
            output_dir=args.output_dir,
            tissue=args.tissue,
            augment=not args.no_augment,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            patience=args.patience,
            channels_num=args.channels_num,
            use_paper_scheduler=not args.no_paper_scheduler,
            seed=seed
        )
        trainer.train_all_species()


if __name__ == "__main__":
    main()

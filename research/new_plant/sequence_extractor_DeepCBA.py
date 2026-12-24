# -*- coding: utf-8 -*-
"""
DeepCBA序列提取工具 - 固定为ALL模式
功能:
1. 自动处理leaf和root两个组织（共享相同的基因数据）
2. 所有基因都处理（包括有PPI和无PPI）
3. 无PPI基因自我复制拼接
4. 固定使用all模式，不保留strict/loose选项
5. 检查预处理文件是否已存在，避免重复提取

用法: python sequence_extractor_DeepCBA.py --species zea
"""

import os
import gzip
import argparse
import json
import warnings
import sys
import re
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# ========== 强制使用pyfaidx，禁用Bio.SeqIO的to_dict ==========
try:
    from pyfaidx import Fasta

    PYFAIDX_AVAILABLE = True
except ImportError:
    PYFAIDX_AVAILABLE = False
    print("❌ 错误: pyfaidx未安装，这是必须的依赖")
    print("   大型基因组必须使用pyfaidx的索引模式，不能加载到内存")
    print("   请运行: pip install pyfaidx")
    sys.exit(1)

warnings.filterwarnings('ignore')

# =====================================================================
#  物种配置
# =====================================================================
SPECIES_CONFIG = {
    'zea': {
        'code': '4577',
        'name': 'zea',
        'full_name': 'Zea_mays',
        'genome': 'genomes/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa',
        'gtf': 'gene_models/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.52.gtf',
        'expression_leaf': 'tpm_counts/zea_counts.csv',
        'expression_root': 'tpm_counts/zea_root_counts.csv',
        'v4_v5_mapping': '../plant/ppi_data/gene_mapping.json',
        'chrom_sizes': None,  # 将在运行时获取
    },
    'sol': {
        'code': '4081',
        'name': 'solanum',
        'full_name': 'Solanum_lycopersicum',
        'genome': 'genomes/Solanum_lycopersicum.SL3.0.dna.toplevel.fa',
        'gtf': 'gene_models/Solanum_lycopersicum.SL3.0.52.gtf',
        'expression_leaf': 'tpm_counts/solanum_counts.csv',
        'expression_root': 'tpm_counts/solanum_root_counts.csv',
        'mart_export': '../plant/ppi_data/mart_export.txt',
    },
    'ara': {
        'code': '3702',
        'name': 'arabidopsis',
        'full_name': 'Arabidopsis_thaliana',
        'genome': 'genomes/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa',
        'gtf': 'gene_models/Arabidopsis_thaliana.TAIR10.52.gtf',
        'expression_leaf': 'tpm_counts/arabidopsis_counts.csv',
        'expression_root': 'tpm_counts/arabidopsis_root_counts.csv',
    },
    'sor': {
        'code': '4558',
        'name': 'sbicolor',
        'full_name': 'Sorghum_bicolor',
        'genome': 'genomes/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa',
        'gtf': 'gene_models/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.52.gtf',
        'expression_leaf': 'tpm_counts/sbicolor_counts.csv',
        'expression_root': 'tpm_counts/sbicolor_root_counts.csv',
    }
}

# =====================================================================
#  序列长度配置
# =====================================================================
UPSTREAM_LENGTH = 1000  # 基因起始点上游长度
DOWNSTREAM_LENGTH = 500  # 基因起始点下游/终止点上游长度
GENE_LENGTH = UPSTREAM_LENGTH + DOWNSTREAM_LENGTH + UPSTREAM_LENGTH + DOWNSTREAM_LENGTH  # 3000bp
PAIR_LENGTH = GENE_LENGTH * 2  # 6000bp

# PPI数据目录
PPI_DIR = 'ppi_data'
OUTPUT_BASE = 'Results_DeepCBA'
BASE_SEQUENCES_DIR = "Results_CNN_SSR/precomputed_sequences"


# =====================================================================
#  ID标准化工具函数
# =====================================================================
def standardize_id(gene_id, species_code=None):
    """
    统一ID标准化函数
    """
    if pd.isna(gene_id) or gene_id is None:
        return None

    gene_id = str(gene_id).strip()

    # 去除引号和空格
    gene_id = gene_id.strip('"\' ')

    # 去除版本号后缀（如 .1, .2 等）
    gene_id = re.sub(r'\.[0-9]+$', '', gene_id)

    # 物种特定规则
    if species_code == '4558':  # 高粱
        gene_id = re.sub(r'^4558\.', '', gene_id)
        gene_id = re.sub(r'^(SORBI_|Sobic\.)', '', gene_id, flags=re.IGNORECASE)
    elif species_code == '4577':  # 玉米
        gene_id = re.sub(r'^4577\.', '', gene_id)
        gene_id = re.sub(r'^ZEAMMB73_', '', gene_id)
    elif species_code == '4081':  # 番茄
        gene_id = re.sub(r'^4081\.', '', gene_id)
    elif species_code == '3702':  # 拟南芥
        gene_id = re.sub(r'^3702\.', '', gene_id)

    return gene_id


# =====================================================================
#  GTF解析函数
# =====================================================================
def parse_gtf_for_genes(gtf_file, target_genes, species_code=None):
    """只解析GTF文件中指定的目标基因，支持ID标准化匹配"""
    gene_data = {}
    target_genes_set = set(target_genes)

    # 创建目标基因的标准化版本用于匹配
    target_genes_std = {}
    for gene in target_genes_set:
        std_gene = standardize_id(gene, species_code)
        target_genes_std[std_gene] = gene
        target_genes_std[gene] = gene  # 也保留原始版本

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

            if gene_id:
                # 标准化GTF中的gene_id
                gene_id_std = standardize_id(gene_id, species_code)

                # 检查是否匹配任何目标基因
                matched_orig = None
                if gene_id in target_genes_set:
                    matched_orig = gene_id
                elif gene_id_std in target_genes_std:
                    matched_orig = target_genes_std[gene_id_std]

                if matched_orig:
                    gene_data[matched_orig] = {
                        'chromosome': parts[0],
                        'start': int(parts[3]),
                        'end': int(parts[4]),
                        'strand': parts[6],
                        'gene_id': matched_orig
                    }

    print(f"  从GTF中找到 {len(gene_data)}/{len(target_genes_set)} 个基因")
    return gene_data


# =====================================================================
#  ID解析工具函数
# =====================================================================
def extract_id(protein_id):
    """解析STRING蛋白质ID，去除物种前缀"""
    s = str(protein_id).strip()
    return s.split('.')[-1] if '.' in s else s


# =====================================================================
#  预处理文件检查函数
# =====================================================================
def get_shared_preprocessed_path(species, target_category='all'):
    """DeepCBA 序列只依赖基因和 PPI，不依赖 leaf/root 表达值，因此 all 类别按物种共享。"""
    output_dir = os.path.join(OUTPUT_BASE, 'preprocessed')
    filename = f"{species}"
    if target_category != 'all':
        filename += f"_{target_category}"
    filename += "_all_genes.pt"
    return os.path.join(output_dir, filename)


def check_preprocessed_files(species, target_category='all'):
    """
    检查物种的共享预处理文件是否已存在。

    为兼容旧调用，仍返回四元组；leaf/root 两个 path 都指向同一个共享缓存。
    """
    shared_path = get_shared_preprocessed_path(species, target_category)
    exists = os.path.exists(shared_path)
    return exists, exists, shared_path, shared_path


def load_preprocessed_file(file_path):
    """
    加载预处理文件并显示基本信息
    """
    try:
        data = torch.load(file_path)
        print(f"      ✅ 已加载: {os.path.basename(file_path)}")
        print(f"         序列张量形状: {data['sequences'].shape}")
        print(f"         序列对数: {data.get('num_pairs', 'N/A')}")
        print(f"         PPI真实对: {data.get('num_ppi_pairs', 'N/A')}")
        print(f"         自我复制: {data.get('num_self_copies', 'N/A')}")
        print(f"         组织: {data.get('tissue', 'N/A')}")
        print(f"         时间戳: {data.get('timestamp', 'N/A')}")
        return data
    except Exception as e:
        print(f"      ⚠️ 无法加载文件 {file_path}: {e}")
        return None


# =====================================================================
#  DeepCBA序列提取器 - 固定为ALL模式
# =====================================================================
class DeepCBAFixedExtractor:
    """
    固定为ALL模式:
    1. 强制使用pyfaidx
    2. 完整的边界保护
    3. 修正负链生物学逻辑
    4. 所有基因处理，无PPI自我复制
    5. 支持预处理文件检查
    """

    def __init__(self, force_reextract=False):
        """
        固定为all模式，不再需要ppi_mode参数

        参数:
            force_reextract: 是否强制重新提取，忽略已存在的文件
        """
        self.ppi_dir = PPI_DIR
        self.output_dir = os.path.join(OUTPUT_BASE, 'preprocessed')
        self.force_reextract = force_reextract
        os.makedirs(self.output_dir, exist_ok=True)

        # 安全分隔符
        self.sep = 'SEP'
        self.self_copy_tag = 'SELF'

        print(f"🚀 DeepCBA序列提取器 - ALL模式 (固定)")
        print(f"📁 输出目录: {self.output_dir}")
        print(f"📏 单基因长度: {GENE_LENGTH}bp, 配对长度: {PAIR_LENGTH}bp")
        print(f"🔧 处理策略: 所有基因 - 有PPI的用伙伴，无PPI的自我复制")
        if self.force_reextract:
            print(f"⚡ 强制重新提取模式: 将覆盖已有文件")
        else:
            print(f"🔍 检查模式: 将跳过已存在的预处理文件")
        print(f"✅ pyfaidx已加载，使用索引模式，内存安全")

    # -------------------------------------------------------------
    # 1. PPI伙伴匹配模块
    # -------------------------------------------------------------
    def build_protein_translator(self, species_code, target_genes, config):
        """构建蛋白质ID到基因ID的翻译字典"""
        translator = {}

        # 创建目标基因的标准化版本
        target_genes_std = {standardize_id(g, species_code): g for g in target_genes}
        target_genes_std.update({g: g for g in target_genes})

        # 番茄特殊处理
        if species_code == '4081' and 'mart_export' in config:
            mart_file = config['mart_export']
            if os.path.exists(mart_file):
                try:
                    df = pd.read_csv(mart_file, sep='\t', dtype=str).fillna('')
                    for _, row in df.iterrows():
                        gid = row.get('Gene stable ID', '')
                        pid = extract_id(row.get('STRING ID', ''))
                        gid_std = standardize_id(gid, species_code)
                        if gid_std in target_genes_std and pid:
                            translator[pid] = target_genes_std[gid_std]
                except Exception as e:
                    print(f"    警告: mart_export加载失败: {e}")

        # 玉米特殊处理
        zea_v4_to_v5 = {}
        if species_code == '4577' and 'v4_v5_mapping' in config:
            mapping_file = config['v4_v5_mapping']
            if os.path.exists(mapping_file):
                try:
                    with open(mapping_file, 'r') as f:
                        zea_v4_to_v5 = json.load(f).get('v4_to_v5', {})
                except Exception as e:
                    print(f"    警告: 玉米映射加载失败: {e}")

        # 从STRING别名文件补充
        alias_path = os.path.join(self.ppi_dir, f"{species_code}.protein.aliases.v12.0.txt.gz")
        if os.path.exists(alias_path):
            try:
                with gzip.open(alias_path, 'rt', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        if line.startswith('#'):
                            continue
                        parts = line.strip().split('\t')
                        if len(parts) < 2:
                            continue
                        pid = extract_id(parts[0])
                        alias = parts[1].strip()

                        # 标准化别名
                        alias_std = standardize_id(alias, species_code)

                        if pid in translator:
                            continue

                        if alias_std in target_genes_std:
                            translator[pid] = target_genes_std[alias_std]
                        elif species_code == '4577' and 'ZEAMMB73_' in alias:
                            v4_id = alias.replace('ZEAMMB73_', '')
                            v4_id_std = standardize_id(v4_id, species_code)
                            if v4_id in zea_v4_to_v5:
                                v5_ids = zea_v4_to_v5[v4_id]
                                for v5_id in v5_ids:
                                    v5_id_std = standardize_id(v5_id, species_code)
                                    if v5_id_std in target_genes_std:
                                        translator[pid] = target_genes_std[v5_id_std]
                                        break
            except Exception as e:
                print(f"    警告: 别名文件加载失败: {e}")

        return translator

    def build_ppi_partners(self, species_code, target_genes, translator):
        """
        构建PPI伙伴关系 - 为all模式准备
        返回所有能找到伙伴的基因
        """
        links_path = os.path.join(self.ppi_dir, f"{species_code}.protein.links.v12.0.min700.onlyAB.txt.gz")

        if not os.path.exists(links_path):
            print(f"  ⚠️ PPI文件不存在: {links_path}")
            return {}

        partner_dict = {}
        with gzip.open(links_path, 'rt') as f:
            next(f)
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                p1, p2, score = parts[0], parts[1], parts[2]

                pid1 = extract_id(p1)
                pid2 = extract_id(p2)

                g1 = translator.get(pid1)
                g2 = translator.get(pid2)

                if g1 and g2 and g1 in target_genes and g2 in target_genes and g1 != g2:
                    if g1 not in partner_dict:
                        partner_dict[g1] = g2
                    if g2 not in partner_dict:
                        partner_dict[g2] = g1

        print(f"  ✅ 找到 {len(partner_dict)} 个有PPI伙伴的基因")
        return partner_dict

    # -------------------------------------------------------------
    # 2. 序列提取模块
    # -------------------------------------------------------------
    def reverse_complement(self, seq):
        """反向互补序列"""
        complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G', 'N': 'N'}
        return ''.join(complement.get(base, 'N') for base in reversed(seq))

    def get_chromosome_size(self, genome, chrom):
        """获取染色体长度"""
        try:
            return len(genome[chrom])
        except:
            return float('inf')

    def extract_gene_sequence(self, genome, gene_info):
        """
        修正版序列提取
        """
        chrom = gene_info['chromosome']
        start = gene_info['start']
        end = gene_info['end']
        strand = gene_info['strand']

        # 获取染色体长度用于边界检查
        chrom_len = self.get_chromosome_size(genome, chrom)

        try:
            if strand == '+':
                # ========== 正链基因 ==========
                # 启动子区域: [TSS-1000, TSS+500)
                prom_start = start - UPSTREAM_LENGTH
                prom_end = start + DOWNSTREAM_LENGTH

                # 终止子区域: [TTS-500, TTS+1000)
                term_start = end - DOWNSTREAM_LENGTH
                term_end = end + UPSTREAM_LENGTH

                # 启动子提取与填充
                if prom_start < 0:
                    left_n_count = -prom_start
                    actual_start = 0
                    actual_seq = str(genome[chrom][actual_start:prom_end])
                    promoter_seq = 'N' * left_n_count + actual_seq
                elif prom_end > chrom_len:
                    right_n_count = prom_end - chrom_len
                    actual_end = chrom_len
                    actual_seq = str(genome[chrom][prom_start:actual_end])
                    promoter_seq = actual_seq + 'N' * right_n_count
                else:
                    promoter_seq = str(genome[chrom][prom_start:prom_end])

                # 终止子提取与填充
                if term_start < 0:
                    left_n_count = -term_start
                    actual_start = 0
                    actual_seq = str(genome[chrom][actual_start:term_end])
                    terminator_seq = 'N' * left_n_count + actual_seq
                elif term_end > chrom_len:
                    right_n_count = term_end - chrom_len
                    actual_end = chrom_len
                    actual_seq = str(genome[chrom][term_start:actual_end])
                    terminator_seq = actual_seq + 'N' * right_n_count
                else:
                    terminator_seq = str(genome[chrom][term_start:term_end])

                # 拼接
                sequence = promoter_seq + terminator_seq

            else:
                # ========== 负链基因 ==========
                # 启动子区域
                prom_start = end - DOWNSTREAM_LENGTH
                prom_end = end + UPSTREAM_LENGTH

                # 终止子区域
                term_start = start - UPSTREAM_LENGTH
                term_end = start + DOWNSTREAM_LENGTH

                # 启动子提取与填充
                if prom_start < 0:
                    left_n_count = -prom_start
                    actual_start = 0
                    actual_seq = str(genome[chrom][actual_start:prom_end])
                    raw_promoter = 'N' * left_n_count + actual_seq
                elif prom_end > chrom_len:
                    right_n_count = prom_end - chrom_len
                    actual_end = chrom_len
                    actual_seq = str(genome[chrom][prom_start:actual_end])
                    raw_promoter = actual_seq + 'N' * right_n_count
                else:
                    raw_promoter = str(genome[chrom][prom_start:prom_end])

                # 反向互补得到生物学方向的启动子序列
                promoter_seq = self.reverse_complement(raw_promoter)

                # 终止子提取与填充
                if term_start < 0:
                    left_n_count = -term_start
                    actual_start = 0
                    actual_seq = str(genome[chrom][actual_start:term_end])
                    raw_terminator = 'N' * left_n_count + actual_seq
                elif term_end > chrom_len:
                    right_n_count = term_end - chrom_len
                    actual_end = chrom_len
                    actual_seq = str(genome[chrom][term_start:actual_end])
                    raw_terminator = actual_seq + 'N' * right_n_count
                else:
                    raw_terminator = str(genome[chrom][term_start:term_end])

                # 反向互补得到生物学方向的终止子序列
                terminator_seq = self.reverse_complement(raw_terminator)

                # 拼接
                sequence = promoter_seq + terminator_seq

            # 最终长度检查
            if len(sequence) != GENE_LENGTH:
                if len(sequence) < GENE_LENGTH:
                    sequence = sequence.ljust(GENE_LENGTH, 'N')
                else:
                    sequence = sequence[:GENE_LENGTH]

            return sequence.upper()

        except Exception as e:
            print(f"    错误: 提取 {gene_info['gene_id']} 失败: {e}")
            return 'N' * GENE_LENGTH

    def sequence_to_tensor(self, sequence):
        """序列转one-hot编码 (4, L)"""
        sequence = sequence.upper()
        seq_len = len(sequence)

        tensor = torch.zeros(4, seq_len, dtype=torch.float32)
        base_mapping = {'A': 0, 'T': 1, 'G': 2, 'C': 3}

        for i, base in enumerate(sequence):
            if base in base_mapping:
                tensor[base_mapping[base], i] = 1.0

        return tensor

    def load_genome(self, genome_file):
        """强制使用pyfaidx，仅加载索引"""
        if not os.path.exists(genome_file):
            raise FileNotFoundError(f"基因组文件不存在: {genome_file}")

        if not os.path.exists(genome_file + '.fai'):
            print(f"  ⚠️ 未找到.fai索引文件，pyfaidx将自动创建")

        genome = Fasta(genome_file, as_raw=True, sequence_always_upper=True)
        print(f"  ✅ pyfaidx加载成功: {genome_file}")
        return genome

    # -------------------------------------------------------------
    # 3. 主流程 - ALL模式 (带文件检查)
    # -------------------------------------------------------------
    def process_species_from_cache(self, species, target_category="all"):
        """复用DeepCRE的3kb one-hot缓存，组装DeepCBA的6kb输入。"""
        print("\n" + "=" * 70)
        print(f"处理物种: {species} ({SPECIES_CONFIG[species][chr(102)+chr(117)+chr(108)+chr(108)+chr(95)+chr(110)+chr(97)+chr(109)+chr(101)]})")
        print("=" * 70)

        exists, _, shared_path, _ = check_preprocessed_files(species, target_category)
        if exists and not self.force_reextract:
            cached = load_preprocessed_file(shared_path)
            return {"shared": cached.get("num_pairs", 0)} if cached else None

        config = SPECIES_CONFIG[species]
        species_code = config["code"]
        base_file = os.path.join(BASE_SEQUENCES_DIR, f"{species}_sequences.pt")
        if not os.path.exists(base_file):
            print(f"❌ 基础3kb序列缓存不存在: {base_file}")
            return None

        print(f"  📂 读取基础序列缓存: {base_file}")
        base_data = torch.load(base_file, map_location="cpu", weights_only=False)
        base_sequences = base_data["sequences"]
        base_genes = list(base_data["target_genes"])
        if base_sequences.ndim != 3 or tuple(base_sequences.shape[1:]) != (4, GENE_LENGTH):
            print(f"❌ 基础序列形状不正确: {tuple(base_sequences.shape)}")
            return None

        if target_category != "all":
            exp_df = pd.read_csv(config["expression_leaf"])
            if "category" in exp_df.columns:
                allowed = set(exp_df.loc[exp_df["category"] == target_category, "gene_id"].astype(str))
                keep = [i for i, gene in enumerate(base_genes) if gene in allowed]
                base_sequences = base_sequences[keep]
                base_genes = [base_genes[i] for i in keep]

        available_genes = set(base_genes)
        translator = self.build_protein_translator(species_code, available_genes, config)
        partners = self.build_ppi_partners(species_code, available_genes, translator)
        gene_to_idx = {gene: idx for idx, gene in enumerate(base_genes)}
        paired_sequences = torch.empty((len(base_genes), 4, PAIR_LENGTH), dtype=base_sequences.dtype)
        pair_ids = []
        ppi_count = 0
        self_copy_count = 0

        for idx, gene in tqdm(enumerate(base_genes), total=len(base_genes), desc=f"组装 {species} PPI序列"):
            neighbor = partners.get(gene)
            neighbor_idx = gene_to_idx.get(neighbor) if neighbor is not None else None
            if neighbor_idx is None:
                neighbor = gene
                neighbor_idx = idx
                self_copy_count += 1
                pair_ids.append(f"{gene}{self.sep}{gene}{self.sep}{self.self_copy_tag}")
            else:
                ppi_count += 1
                pair_ids.append(f"{gene}{self.sep}{neighbor}")
            paired_sequences[idx, :, :GENE_LENGTH] = base_sequences[idx]
            paired_sequences[idx, :, GENE_LENGTH:] = base_sequences[neighbor_idx]

        save_data = {
            "sequences": paired_sequences, "pair_ids": pair_ids,
            "separator": self.sep, "self_copy_tag": self.self_copy_tag,
            "species": species, "tissue": "shared", "target_category": target_category,
            "ppi_mode": "all", "num_pairs": len(base_genes),
            "num_ppi_pairs": ppi_count, "num_self_copies": self_copy_count,
            "seq_length": PAIR_LENGTH, "gene_length": GENE_LENGTH,
            "shared_for_tissues": ["leaf", "root"],
            "source": "precomputed_3kb_sequences", "base_sequences_file": base_file,
            "timestamp": datetime.now().isoformat()
        }
        torch.save(save_data, shared_path)
        print(f"  ✅ 保存共享DeepCBA缓存: {shared_path}")
        print(f"     总基因: {len(base_genes)}, PPI邻居: {ppi_count}, 自我复制: {self_copy_count}")
        print(f"     张量形状: {tuple(paired_sequences.shape)}")
        return {"shared": len(base_genes)}

    def process_species(self, species, target_category="all"):
        return self.process_species_from_cache(species, target_category)

    def process_species_from_fasta_legacy(self, species, target_category="all"):
        """
        处理单个物种，同时生成leaf和root的输出
        固定使用ALL模式，支持预处理文件检查
        """
        print(f"\n{'=' * 70}")
        print(f"处理物种: {species} ({SPECIES_CONFIG[species]['full_name']})")
        print(f"{'=' * 70}")

        # 检查预处理文件是否已存在
        leaf_exists, root_exists, leaf_path, root_path = check_preprocessed_files(species, target_category)

        if leaf_exists and root_exists and not self.force_reextract:
            print(f"  ✅ 预处理文件已存在，跳过提取")
            print(f"     leaf: {leaf_path}")
            print(f"     root: {root_path}")

            # 可选：加载并显示文件信息
            leaf_data = load_preprocessed_file(leaf_path)
            root_data = load_preprocessed_file(root_path)

            if leaf_data and root_data:
                return {'leaf': leaf_data.get('num_pairs', 0),
                        'root': root_data.get('num_pairs', 0)}
            else:
                # 如果文件损坏但存在，询问或自动重新提取
                print(f"  ⚠️ 文件可能已损坏，建议使用 --force 重新提取")
                return {'leaf': 0, 'root': 0}

        if leaf_exists and not self.force_reextract:
            print(f"  ⚠️ leaf文件已存在但root文件缺失: {leaf_path}")
            print(f"     将重新提取两个文件以保持一致性")

        if root_exists and not self.force_reextract:
            print(f"  ⚠️ root文件已存在但leaf文件缺失: {root_path}")
            print(f"     将重新提取两个文件以保持一致性")

        if self.force_reextract:
            print(f"  ⚡ 强制重新提取模式，将覆盖现有文件")

        config = SPECIES_CONFIG[species]
        species_code = config['code']

        # ========== 1. 加载表达量基因 ==========
        expression_file = config['expression_leaf']
        if not os.path.exists(expression_file):
            print(f"❌ 表达量文件不存在: {expression_file}")
            return None

        exp_df = pd.read_csv(expression_file)

        # 过滤类别
        if 'category' in exp_df.columns and target_category != 'all':
            exp_df = exp_df[exp_df['category'] == target_category]

        target_genes = set(exp_df['gene_id'].astype(str).tolist())
        print(f"  📊 目标基因数: {len(target_genes)}")

        # ========== 2. 获取基因位置信息 ==========
        if not os.path.exists(config['gtf']):
            print(f"❌ GTF文件不存在: {config['gtf']}")
            return None

        gene_info = parse_gtf_for_genes(config['gtf'], target_genes, species_code)

        if len(gene_info) == 0:
            print(f"❌ GTF中未找到任何基因")
            return None

        print(f"  📍 成功定位 {len(gene_info)} 个基因")

        # ========== 3. 加载基因组 ==========
        if not os.path.exists(config['genome']):
            print(f"❌ 基因组文件不存在: {config['genome']}")
            return None

        genome = self.load_genome(config['genome'])

        # ========== 4. 处理所有基因（ALL模式） ==========
        result = self._process_all_genes(species, target_category,
                                         species_code, target_genes, gene_info, genome, config)

        # 保存共享文件：leaf/root 的基因列表一致，序列和 PPI 配对不依赖组织表达值
        if result:
            stacked_tensors, pair_ids, success_count, ppi_count, self_copy_count = result

            shared_path = get_shared_preprocessed_path(species, target_category)
            shared_save_data = {
                'sequences': stacked_tensors,
                'pair_ids': pair_ids,
                'separator': self.sep,
                'self_copy_tag': self.self_copy_tag,
                'species': species,
                'tissue': 'shared',
                'target_category': target_category,
                'ppi_mode': 'all',
                'num_pairs': success_count,
                'num_ppi_pairs': ppi_count,
                'num_self_copies': self_copy_count,
                'seq_length': PAIR_LENGTH,
                'gene_length': GENE_LENGTH,
                'shared_for_tissues': ['leaf', 'root'],
                'timestamp': datetime.now().isoformat()
            }
            torch.save(shared_save_data, shared_path)
            print(f"  💾 保存共享DeepCBA文件至: {shared_path}")
            print(f"     序列张量形状: {stacked_tensors.shape}")
            print(f"     总序列对数: {success_count}")
            print(f"     PPI真实对: {ppi_count}")
            print(f"     自我复制: {self_copy_count}")

            return {'shared': success_count}

        return None

    def _process_all_genes(self, species, target_category,
                           species_code, target_genes, gene_info, genome, config):
        """处理所有基因：有PPI的用伙伴，无PPI的自我复制"""
        print(f"\n  🔍 处理所有基因模式...")

        # 构建翻译器和PPI伙伴
        translator = self.build_protein_translator(species_code, target_genes, config)
        print(f"  🔍 蛋白质映射字典大小: {len(translator)}")

        # 获取有PPI伙伴的基因
        partners = self.build_ppi_partners(species_code, target_genes, translator)
        genes_with_ppi = set(partners.keys())
        print(f"  🤝 有PPI伙伴的基因数: {len(genes_with_ppi)}")

        # 分类：有PPI的基因 和 无PPI的基因
        ppi_genes = [g for g in gene_info.keys() if g in genes_with_ppi]
        non_ppi_genes = [g for g in gene_info.keys() if g not in genes_with_ppi]

        print(f"  📊 分类统计:")
        print(f"     - 有PPI伙伴的基因: {len(ppi_genes)}")
        print(f"     - 无PPI伙伴的基因: {len(non_ppi_genes)}")

        pair_tensors = []
        pair_ids = []
        success_count = 0
        ppi_count = 0
        self_copy_count = 0
        fail_reasons = defaultdict(int)

        # ========== 处理有PPI的基因 ==========
        if ppi_genes:
            print(f"  🧬 处理 {len(ppi_genes)} 个有PPI伙伴的基因...")
            processed_pairs = set()

            for gene in tqdm(ppi_genes, desc="提取PPI基因对"):
                partner = partners[gene]

                if partner not in gene_info:
                    fail_reasons['partner_not_in_gtf'] += 1
                    continue

                pair_key = tuple(sorted([gene, partner]))
                if pair_key in processed_pairs:
                    continue
                processed_pairs.add(pair_key)

                seq1 = self.extract_gene_sequence(genome, gene_info[gene])
                seq2 = self.extract_gene_sequence(genome, gene_info[partner])

                if len(seq1) == GENE_LENGTH and len(seq2) == GENE_LENGTH:
                    combined_seq = seq1 + seq2
                    tensor = self.sequence_to_tensor(combined_seq)

                    pair_tensors.append(tensor)
                    pair_ids.append(f"{gene}{self.sep}{partner}")
                    success_count += 1
                    ppi_count += 1
                else:
                    fail_reasons['ppi_length_mismatch'] += 1

        # ========== 处理无PPI的基因（自我复制） ==========
        if non_ppi_genes:
            print(f"  🧬 处理 {len(non_ppi_genes)} 个无PPI伙伴的基因...")

            for gene in tqdm(non_ppi_genes, desc="处理自我复制"):
                seq = self.extract_gene_sequence(genome, gene_info[gene])

                if len(seq) == GENE_LENGTH:
                    combined_seq = seq + seq
                    tensor = self.sequence_to_tensor(combined_seq)

                    pair_tensors.append(tensor)
                    pair_ids.append(f"{gene}{self.sep}{gene}{self.sep}{self.self_copy_tag}")
                    success_count += 1
                    self_copy_count += 1
                else:
                    fail_reasons['self_copy_length_mismatch'] += 1

        print(f"  ✅ 成功提取: {success_count} 个序列对")
        print(f"     - PPI真实对: {ppi_count}")
        print(f"     - 自我复制: {self_copy_count}")

        if fail_reasons:
            print(f"  ⚠️ 失败原因统计: {dict(fail_reasons)}")

        if success_count == 0:
            print(f"❌ 未成功提取任何序列对")
            return None

        stacked_tensors = torch.stack(pair_tensors)
        return stacked_tensors, pair_ids, success_count, ppi_count, self_copy_count

    def run_all(self, target_category='all', species_list=None):
        """处理所有物种"""
        if species_list is None:
            species_list = list(SPECIES_CONFIG.keys())
        elif isinstance(species_list, str):
            species_list = [species_list]

        results = {}
        skipped_count = 0
        extracted_count = 0

        for species in species_list:
            if species not in SPECIES_CONFIG:
                print(f"⚠️ 未知物种: {species}，跳过")
                continue

            try:
                # 检查文件是否存在
                leaf_exists, root_exists, _, _ = check_preprocessed_files(species, target_category)

                if leaf_exists and root_exists and not self.force_reextract:
                    print(f"\n⏭️  跳过 {species}: 预处理文件已存在")
                    skipped_count += 1

                    # 仍然记录结果用于总结
                    leaf_data = load_preprocessed_file(
                        os.path.join(self.output_dir,
                                     f"{species}_leaf" +
                                     (f"_{target_category}" if target_category != 'all' else "") +
                                     f"_all_genes.pt")
                    )
                    if leaf_data:
                        results[species] = {'leaf': leaf_data.get('num_pairs', 0),
                                            'root': leaf_data.get('num_pairs', 0)}
                    continue

                species_result = self.process_species(species, target_category)
                if species_result:
                    results[species] = species_result
                    extracted_count += 1
            except Exception as e:
                print(f"❌ 处理物种 {species} 时出错: {e}")
                import traceback
                traceback.print_exc()
                continue

        print(f"\n📊 处理统计: 跳过 {skipped_count} 个已存在的物种，提取 {extracted_count} 个物种")
        return results


# =====================================================================
#  命令行入口
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description='DeepCBA序列提取器 - ALL模式固定版')
    parser.add_argument('--species', type=str, default='all',
                        choices=['zea', 'sol', 'ara', 'sor', 'all'],
                        help='要处理的物种')
    parser.add_argument('--target_category', type=str, default='all',
                        choices=['all', 'highly-expressed', 'expressed', 'unexpressed'],
                        help='目标基因类别')
    parser.add_argument('--ppi_dir', type=str, default='ppi_data',
                        help='PPI数据目录')
    parser.add_argument('--list_species', action='store_true',
                        help='列出支持的物种')
    parser.add_argument('--force', action='store_true',
                        help='强制重新提取，即使文件已存在也会覆盖')
    parser.add_argument('--check_only', action='store_true',
                        help='仅检查文件是否存在，不进行提取')
    parser.add_argument('--show_info', action='store_true',
                        help='显示已存在文件的信息')

    args = parser.parse_args()

    if args.list_species:
        print("支持的物种:")
        for species, config in SPECIES_CONFIG.items():
            print(f"  {species}: {config['full_name']} (STRING code: {config['code']})")
        return

    # 更新全局PPI目录
    global PPI_DIR
    PPI_DIR = args.ppi_dir

    print(f"\n{'=' * 70}")
    print(f"DeepCBA序列提取器 - ALL模式固定版启动")
    print(f"{'=' * 70}")
    print(f"📋 配置:")
    print(f"   - 物种: {args.species}")
    print(f"   - 类别: {args.target_category}")
    print(f"   - PPI模式: ALL (固定)")
    print(f"   - PPI目录: {args.ppi_dir}")
    print(f"   - 输出目录: {os.path.join(OUTPUT_BASE, 'preprocessed')}")
    if args.force:
        print(f"   - 模式: 强制重新提取 (将覆盖已有文件)")
    elif args.check_only:
        print(f"   - 模式: 仅检查文件是否存在")
    else:
        print(f"   - 模式: 跳过已存在的文件")
    print(f"📏 序列参数:")
    print(f"   - 启动子: {UPSTREAM_LENGTH}+{DOWNSTREAM_LENGTH}bp")
    print(f"   - 终止子: {DOWNSTREAM_LENGTH}+{UPSTREAM_LENGTH}bp")
    print(f"   - 单基因长度: {GENE_LENGTH}bp")
    print(f"   - 配对长度: {PAIR_LENGTH}bp")
    print(f"{'=' * 70}\n")

    # 确定要处理的物种
    species_to_process = []
    if args.species == 'all':
        species_to_process = list(SPECIES_CONFIG.keys())
    else:
        species_to_process = [args.species]

    # 仅检查模式
    if args.check_only:
        print(f"\n🔍 检查模式 - 查看已存在的预处理文件:")
        print(f"{'=' * 70}")

        all_exist = True
        for species in species_to_process:
            leaf_exists, root_exists, leaf_path, root_path = check_preprocessed_files(species, args.target_category)

            print(f"\n📌 {species}:")
            print(f"   shared: {'✅ 存在' if leaf_exists else '❌ 不存在'} - {leaf_path}")

            if leaf_exists and args.show_info:
                print(f"\n   📊 文件信息:")
                if leaf_exists:
                    load_preprocessed_file(leaf_path)

            if not leaf_exists:
                all_exist = False

        if all_exist and species_to_process:
            print(f"\n🎉 所有物种的共享预处理文件均已存在!")
        elif not all_exist:
            print(f"\n⚠️ 部分物种的预处理文件缺失，可使用相同命令（不加 --check_only）进行提取")

        return

    # 初始化提取器
    extractor = DeepCBAFixedExtractor(force_reextract=args.force)
    results = extractor.run_all(
        target_category=args.target_category,
        species_list=species_to_process
    )

    # 输出总结
    print(f"\n{'=' * 70}")
    print(f"📋 处理总结")
    print(f"{'=' * 70}")

    if results:
        total_pairs = 0
        for species, tissue_results in results.items():
            print(f"\n  📌 {species}:")
            for tissue, count in tissue_results.items():
                total_pairs += count
                print(f"     - {tissue}: {count} 对序列")

        print(f"\n🎉 总计: {total_pairs} 对, 6000bp/对")
        print(f"📁 输出目录: {os.path.join(OUTPUT_BASE, 'preprocessed')}")
    else:
        print(f"❌ 未成功提取任何序列")

    print(f"\n{'=' * 70}")
    print(f"处理完成!")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
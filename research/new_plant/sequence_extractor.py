# -*- coding: utf-8 -*-
"""
序列提取工具 - 从表达量文件中读取目标基因，提取对应的基因组序列
修改为按照原始逻辑提取，但不加中间的20bp间隔区
用法：python sequence_extractor.py --species zea --tissue leaf --target_category all
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from datetime import datetime
import json
import warnings
import sys

# 尝试导入pyfaidx
try:
    from pyfaidx import Fasta

    PYFAIDX_AVAILABLE = True
except ImportError:
    PYFAIDX_AVAILABLE = False
    print("警告: pyfaidx未安装，无法读取FASTA文件")
    print("请安装: pip install pyfaidx")

warnings.filterwarnings('ignore')

# =============================================================================================
#  物种和数据集配置
# =============================================================================================

SPECIES_CONFIG = {
    'zea': {
        'name': 'zea',
        'gene_model': 'gene_models/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.52.gtf',
        'genome': 'genomes/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/zea_counts.csv',
        'expression_root': 'tpm_counts/zea_root_counts.csv',
        'chromosomes': 10,
    },
    'sol': {
        'name': 'solanum',
        'gene_model': 'gene_models/Solanum_lycopersicum.SL3.0.52.gtf',
        'genome': 'genomes/Solanum_lycopersicum.SL3.0.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/solanum_counts.csv',
        'expression_root': 'tpm_counts/solanum_root_counts.csv',
        'chromosomes': 12,
    },
    'ara': {
        'name': 'arabidopsis',
        'gene_model': 'gene_models/Arabidopsis_thaliana.TAIR10.52.gtf',
        'genome': 'genomes/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/arabidopsis_counts.csv',
        'expression_root': 'tpm_counts/arabidopsis_root_counts.csv',
        'chromosomes': 5,
    },
    'sor': {
        'name': 'sbicolor',
        'gene_model': 'gene_models/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.52.gtf',
        'genome': 'genomes/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/sbicolor_counts.csv',
        'expression_root': 'tpm_counts/sbicolor_root_counts.csv',
        'chromosomes': 10,
    }
}

# 序列长度配置（按照原始逻辑但不加20bp间隔）
UPSTREAM_LENGTH = 1000  # 基因起始点上游长度
DOWNSTREAM_LENGTH = 500  # 基因起始点下游/终止点上游长度
TOTAL_LENGTH = UPSTREAM_LENGTH + DOWNSTREAM_LENGTH + UPSTREAM_LENGTH + DOWNSTREAM_LENGTH  # 3000bp


# =============================================================================================
#  GTF解析函数
# =============================================================================================

def parse_gtf_simple(gtf_file):
    """简化版GTF解析，只提取基因位置信息"""
    print(f"解析GTF文件: {gtf_file}")
    gene_data = []

    with open(gtf_file, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) < 9:
                continue

            chrom = parts[0]
            feature = parts[2]
            start = int(parts[3])
            end = int(parts[4])
            strand = parts[6]

            # 提取gene_id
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

            if feature == 'gene' and gene_id:
                gene_data.append({
                    'chromosome': chrom,
                    'start': start,
                    'end': end,
                    'strand': strand,
                    'gene_id': gene_id
                })

    gene_df = pd.DataFrame(gene_data)
    print(f"从 {gtf_file} 提取到 {len(gene_df)} 个基因")
    return gene_df


def parse_gtf_for_genes(gtf_file, target_genes):
    """只解析GTF文件中指定的目标基因"""
    print(f"解析GTF文件 (只提取目标基因): {gtf_file}")
    print(f"目标基因数量: {len(target_genes)}")

    gene_data = []
    target_genes_set = set(target_genes)
    found_genes = set()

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

            # 提取gene_id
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

            if gene_id and gene_id in target_genes_set:
                chrom = parts[0]
                start = int(parts[3])
                end = int(parts[4])
                strand = parts[6]

                gene_data.append({
                    'chromosome': chrom,
                    'start': start,
                    'end': end,
                    'strand': strand,
                    'gene_id': gene_id
                })
                found_genes.add(gene_id)

                # 如果已经找到所有目标基因，提前退出
                if len(found_genes) == len(target_genes_set):
                    break

    gene_df = pd.DataFrame(gene_data)
    print(f"从GTF中找到 {len(gene_df)}/{len(target_genes)} 个目标基因的位置信息")

    # 检查未找到的基因
    not_found = target_genes_set - found_genes
    if not_found:
        print(f"⚠️ 未在GTF中找到 {len(not_found)} 个基因: {list(not_found)[:10]}...")

    return gene_df


def load_target_genes_from_expression(expression_file, target_category='all'):
    """从表达量文件中加载目标基因列表"""
    print(f"加载表达量文件: {expression_file}")
    expression_df = pd.read_csv(expression_file)

    # 过滤目标类别（如果有category列）
    if 'category' in expression_df.columns and target_category != 'all':
        original_count = len(expression_df)
        expression_df = expression_df[
            expression_df['category'] == target_category
            ]
        print(f"过滤到 {target_category}: {len(expression_df)} 个基因")

    # 获取所有基因ID
    target_genes = expression_df['gene_id'].tolist()
    print(f"从表达量文件中获取到 {len(target_genes)} 个目标基因")

    return target_genes


# =============================================================================================
#  序列预处理管理器
# =============================================================================================

class SequencePreprocessor:
    """按需预处理目标基因序列，只处理有表达数据的基因"""

    def __init__(self, output_dir='../Results_CNN_SSR/precomputed_sequences'):
        self.cache_dir = output_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        print(f"序列输出目录: {self.cache_dir}")

    def get_cache_filename(self, species, tissue, target_category):
        """生成缓存文件名。
        leaf/root 的目标基因相同，因此 all 类别的 DNA 序列缓存按物种共享；
        非 all 类别可能依赖组织表达分组，仍保留 tissue 以避免误用。
        """
        if target_category == 'all':
            filename = f"{species}_sequences.pt"
        else:
            filename = f"{species}_{tissue}_{target_category}_sequences.pt"
        return os.path.join(self.cache_dir, filename)

    def extract_gene_sequence_original_logic(self, genome, gene_info):
        """
        修正后的提取方法 - 修复负链逻辑
        """
        chrom = gene_info['chromosome']
        start = gene_info['start']
        end = gene_info['end']
        strand = gene_info['strand']

        try:
            if strand == '+':
                # ==================== 正链基因 (保持不变) ====================
                # TSS 在 start, TTS 在 end
                # 启动子: start前1000 + start后500
                promoter_seq = str(genome[chrom][start - UPSTREAM_LENGTH: start + DOWNSTREAM_LENGTH])
                # 终止子: end前500 + end后1000
                terminator_seq = str(genome[chrom][end - DOWNSTREAM_LENGTH: end + UPSTREAM_LENGTH])

                sequence = promoter_seq + terminator_seq

            else:
                # ==================== 负链基因 (逻辑修复) ====================
                # 负链: TSS 在 end, TTS 在 start
                # 必须分别提取并反向互补，最后再拼接，以保证 Promoter 在前

                # 1. 启动子区域 (围绕 TSS/end)
                # 基因组物理位置: [end-500 : end+1000]
                # 注意: 负链的"上游"是基因组坐标增加的方向(右)，"下游"是减小的方向(左)
                # 我们提取原始序列，然后反向互补
                promoter_raw = str(genome[chrom][end - DOWNSTREAM_LENGTH: end + UPSTREAM_LENGTH])
                promoter_seq = self.reverse_complement(promoter_raw)

                # 2. 终止子区域 (围绕 TTS/start)
                # 基因组物理位置: [start-1000 : start+500]
                terminator_raw = str(genome[chrom][start - UPSTREAM_LENGTH: start + DOWNSTREAM_LENGTH])
                terminator_seq = self.reverse_complement(terminator_raw)

                # 3. 按生物学顺序拼接: [启动子] + [终止子]
                sequence = promoter_seq + terminator_seq

            # 检查序列长度并填充/截断
            expected_length = TOTAL_LENGTH
            if len(sequence) < expected_length:
                sequence = sequence.ljust(expected_length, 'N')
            elif len(sequence) > expected_length:
                sequence = sequence[:expected_length]

            return sequence.upper()

        except Exception as e:
            print(f"提取序列失败: {gene_info['gene_id']}, 染色体: {chrom}, 链: {strand}, 错误: {str(e)}")
            return 'N' * TOTAL_LENGTH

    def reverse_complement(self, seq):
        """反向互补序列"""
        complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G', 'N': 'N',
                      'a': 't', 't': 'a', 'g': 'c', 'c': 'g'}
        return ''.join(complement.get(base, 'N') for base in reversed(seq))

    def sequence_to_tensor(self, sequence):
        """序列转one-hot编码张量"""
        sequence = sequence.upper()
        seq_length = len(sequence)

        tensor = torch.zeros(4, seq_length, dtype=torch.float32)
        base_mapping = {'A': 0, 'T': 1, 'G': 2, 'C': 3}

        for i, base in enumerate(sequence):
            if base in base_mapping:
                tensor[base_mapping[base], i] = 1.0

        return tensor

    def preprocess_target_genes(self, species, genome_file, gene_model_file, expression_file,
                                tissue='leaf', target_category='all', overwrite=False):
        """
        预处理有表达数据的目标基因序列

        Args:
            species: 物种名称
            genome_file: 基因组FASTA文件路径
            gene_model_file: GTF文件路径
            expression_file: 表达量CSV文件路径
            tissue: 组织类型
            target_category: 目标基因类别
            overwrite: 是否覆盖已存在的缓存文件
        """
        cache_file = self.get_cache_filename(species, tissue, target_category)

        # 检查是否已经预处理过
        if os.path.exists(cache_file) and not overwrite:
            print(f"📁 检查已预处理的序列: {cache_file}")
            try:
                data = torch.load(cache_file, map_location='cpu')
                # 验证缓存文件是否包含必要信息
                if all(key in data for key in ['sequences', 'gene_info', 'target_genes']):
                    print(f"✅ 成功加载预处理序列，包含 {len(data['target_genes'])} 个基因")
                    print(f"序列形状: {data['sequences'].shape}")
                    return data['sequences'], data['gene_info'], data['target_genes']
                else:
                    print(f"⚠️ 缓存文件格式不完整，重新预处理")
            except Exception as e:
                print(f"❌ 加载预处理文件失败: {e}，重新预处理")

        print(f"🔄 预处理物种 {species} 的目标基因序列...")
        print(f"组织: {tissue}, 目标类别: {target_category}")
        print(
            f"序列提取逻辑: 启动子({UPSTREAM_LENGTH}+{DOWNSTREAM_LENGTH}bp) + 终止子({DOWNSTREAM_LENGTH}+{UPSTREAM_LENGTH}bp)")
        print(f"总长度: {TOTAL_LENGTH}bp (不加20bp间隔区)")

        # 1. 首先从表达量文件中加载目标基因
        target_genes = load_target_genes_from_expression(expression_file, target_category)
        print(f"目标基因数量: {len(target_genes)}")

        # 2. 从GTF中只提取目标基因的位置信息
        gene_df = parse_gtf_for_genes(gene_model_file, target_genes)

        if len(gene_df) == 0:
            print(f"❌ 错误: 在GTF中未找到任何目标基因")
            return None, None, None

        # 3. 加载基因组
        print(f"加载基因组: {genome_file}")
        genome = Fasta(genome_file, as_raw=True, sequence_always_upper=True, read_ahead=10000)

        # 4. 提取目标基因序列
        sequences = []
        gene_info_list = []
        success_count = 0
        failed_count = 0
        failed_genes = []

        # 创建基因ID到行的映射
        gene_id_to_row = {row['gene_id']: row for _, row in gene_df.iterrows()}

        for gene_id in tqdm(target_genes, desc=f"提取 {species} 序列"):
            if gene_id in gene_id_to_row:
                row = gene_id_to_row[gene_id]
                try:
                    # 使用原始逻辑提取序列（不加20bp间隔）
                    sequence = self.extract_gene_sequence_original_logic(genome, row)

                    # 检查序列长度
                    if sequence and len(sequence) == TOTAL_LENGTH:
                        tensor = self.sequence_to_tensor(sequence)
                        sequences.append(tensor)
                        gene_info_list.append({
                            'gene_id': gene_id,
                            'chromosome': row['chromosome'],
                            'start': row['start'],
                            'end': row['end'],
                            'strand': row['strand'],
                            'promoter_start': row['start'] - UPSTREAM_LENGTH,
                            'promoter_end': row['start'] + DOWNSTREAM_LENGTH,
                            'terminator_start': row['end'] - DOWNSTREAM_LENGTH,
                            'terminator_end': row['end'] + UPSTREAM_LENGTH
                        })
                        success_count += 1
                    else:
                        failed_count += 1
                        failed_genes.append(gene_id)
                        print(
                            f"序列长度错误: {gene_id}, 期望 {TOTAL_LENGTH}bp, 实际 {len(sequence) if sequence else 0}bp")
                except Exception as e:
                    failed_count += 1
                    failed_genes.append(gene_id)
                    print(f"提取序列异常: {gene_id}, 错误: {str(e)}")
                    continue
            else:
                failed_count += 1
                failed_genes.append(gene_id)

        print(f"✅ 成功提取 {success_count} 个基因序列")
        print(f"❌ 失败 {failed_count} 个基因序列")

        if failed_genes and len(failed_genes) <= 20:
            print(f"失败基因示例: {failed_genes[:10]}")

        # 5. 堆叠所有序列张量
        if sequences:
            all_sequences = torch.stack(sequences)
            print(f"✅ 成功预处理 {len(sequences)} 个基因序列")
            print(f"序列张量形状: {all_sequences.shape}")

            # 6. 保存统计信息
            stats = {
                'species': species,
                'tissue': tissue,
                'target_category': target_category,
                'total_target_genes': len(target_genes),
                'success_count': success_count,
                'failed_count': failed_count,
                'failed_genes': failed_genes[:50] if failed_genes else [],
                'upstream_length': UPSTREAM_LENGTH,
                'downstream_length': DOWNSTREAM_LENGTH,
                'total_length': TOTAL_LENGTH,
                'extraction_logic': 'original_without_20bp_gap',
                'timestamp': datetime.now().isoformat()
            }

            stats_file = cache_file.replace('.pt', '_stats.json')
            with open(stats_file, 'w') as f:
                json.dump(stats, f, indent=2)
            print(f"📊 统计信息已保存至: {stats_file}")

            # 7. 保存到文件
            data_to_save = {
                'sequences': all_sequences,
                'gene_info': gene_info_list,
                'target_genes': [info['gene_id'] for info in gene_info_list],
                'species': species,
                'tissue': tissue,
                'target_category': target_category,
                'upstream_length': UPSTREAM_LENGTH,
                'downstream_length': DOWNSTREAM_LENGTH,
                'total_length': TOTAL_LENGTH,
                'extraction_logic': 'original_without_20bp_gap',
                'success_count': success_count,
                'failed_count': failed_count,
                'timestamp': datetime.now().isoformat()
            }

            torch.save(data_to_save, cache_file)
            print(f"💾 预处理序列已保存至: {cache_file}")

            return all_sequences, gene_info_list, data_to_save['target_genes']

        return None, None, None

    def preprocess_all_species(self, tissue='leaf', target_category='all', overwrite=False):
        """预处理所有物种的目标基因序列"""
        all_data = {}

        for species, config in SPECIES_CONFIG.items():
            print(f"\n{'=' * 50}")
            print(f"预处理物种: {species}")
            print(f"{'=' * 50}")

            # 获取表达量文件路径
            expression_file = config[f'expression_{tissue}']

            # 检查文件是否存在
            if not os.path.exists(expression_file):
                print(f"❌ 表达量文件不存在: {expression_file}")
                continue

            # 预处理该物种的目标基因序列
            sequences, gene_info, target_genes = self.preprocess_target_genes(
                species,
                config['genome'],
                config['gene_model'],
                expression_file,
                tissue,
                target_category,
                overwrite
            )

            if sequences is not None:
                all_data[species] = {
                    'sequences': sequences,
                    'gene_info': gene_info,
                    'target_genes': target_genes
                }
                print(f"✅ 物种 {species} 预处理完成")

        return all_data


# =============================================================================================
#  主函数
# =============================================================================================

def main():
    parser = argparse.ArgumentParser(description='提取目标基因序列（原始逻辑，不加20bp间隔）')
    parser.add_argument('--species', type=str, default='all',
                        choices=['zea', 'sol', 'ara', 'sor', 'all'],
                        help='要处理的物种')
    parser.add_argument('--tissue', type=str, default='leaf',
                        choices=['leaf', 'root'],
                        help='组织类型')
    parser.add_argument('--target_category', type=str, default='all',
                        choices=['all', 'highly-expressed', 'expressed', 'unexpressed'],
                        help='目标基因类别')
    parser.add_argument('--output_dir', type=str, default='../Results_CNN_SSR/precomputed_sequences',
                        help='输出目录')
    parser.add_argument('--overwrite', action='store_true',
                        help='覆盖已存在的缓存文件')
    parser.add_argument('--list_species', action='store_true',
                        help='列出支持的物种')

    args = parser.parse_args()

    # 列出支持的物种
    if args.list_species:
        print("支持的物种:")
        for species, config in SPECIES_CONFIG.items():
            print(f"  {species}: {config['name']}")
            print(f"    染色体数: {config['chromosomes']}")
            print(f"    基因组: {config['genome']}")
            print(f"    基因模型: {config['gene_model']}")
            print(f"    表达量文件 (leaf): {config['expression_leaf']}")
            print(f"    表达量文件 (root): {config['expression_root']}")
            print()
        return

    # 检查pyfaidx是否可用
    if not PYFAIDX_AVAILABLE:
        print("错误: pyfaidx未安装，无法读取FASTA文件")
        print("请运行: pip install pyfaidx")
        sys.exit(1)

    print(f"🚀 开始提取序列 at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"配置: {vars(args)}")
    print(f"📏 序列提取配置:")
    print(f"  - 上游长度: {UPSTREAM_LENGTH}bp")
    print(f"  - 下游长度: {DOWNSTREAM_LENGTH}bp")
    print(f"  - 总长度: {TOTAL_LENGTH}bp (不加20bp间隔区)")
    print(
        f"  - 序列结构: 启动子({UPSTREAM_LENGTH}+{DOWNSTREAM_LENGTH}bp) + 终止子({DOWNSTREAM_LENGTH}+{UPSTREAM_LENGTH}bp)")

    # 保存配置
    config_file = os.path.join(args.output_dir, f'extraction_config_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
    os.makedirs(args.output_dir, exist_ok=True)
    with open(config_file, 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f"⚙️  配置已保存至: {config_file}")

    # 创建预处理器
    preprocessor = SequencePreprocessor(args.output_dir)

    # 确定要处理的物种
    species_to_process = []
    if args.species == 'all':
        species_to_process = ['zea', 'sol', 'ara', 'sor']
    else:
        species_to_process = [args.species]

    # 预处理所有物种的序列
    preprocessed_data = {}
    for species in species_to_process:
        print(f"\n{'=' * 50}")
        print(f"处理物种: {species}")
        print(f"{'=' * 50}")

        species_config = SPECIES_CONFIG[species]

        # 检查文件是否存在
        expression_file = species_config[f'expression_{args.tissue}']
        if not os.path.exists(expression_file):
            print(f"❌ 表达量文件不存在: {expression_file}")
            continue

        if not os.path.exists(species_config['genome']):
            print(f"❌ 基因组文件不存在: {species_config['genome']}")
            continue

        if not os.path.exists(species_config['gene_model']):
            print(f"❌ 基因模型文件不存在: {species_config['gene_model']}")
            continue

        # 预处理该物种的目标基因序列
        sequences, gene_info, target_genes = preprocessor.preprocess_target_genes(
            species,
            species_config['genome'],
            species_config['gene_model'],
            expression_file,
            args.tissue,
            args.target_category,
            args.overwrite
        )

        if sequences is not None:
            preprocessed_data[species] = {
                'sequences': sequences,
                'gene_info': gene_info,
                'target_genes': target_genes
            }

    # 生成总结报告
    print(f"\n{'=' * 80}")
    print(f"📋 序列提取总结")
    print(f"{'=' * 80}")

    if preprocessed_data:
        for species, data in preprocessed_data.items():
            print(f"\n物种: {species}")
            print(f"  成功提取基因数: {len(data['target_genes'])}")
            print(f"  序列张量形状: {data['sequences'].shape}")
            print(f"  缓存文件: {preprocessor.get_cache_filename(species, args.tissue, args.target_category)}")
    else:
        print("❌ 未成功提取任何序列")

    print(f"\n🎉 序列提取完成!")
    print(f"输出目录: {args.output_dir}")


if __name__ == "__main__":
    main()
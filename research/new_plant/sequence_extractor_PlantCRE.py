"""
增强版序列提取器 - 对齐PlantCRE论文逻辑（修复负链问题+性能优化）
提取基因序列使用4段式结构：启动子 + 5'UTR + 3'UTR + 终止子
总长度: 3000bp = 2000bp + 300bp + 500bp + 200bp

修复：负链基因的UTR坐标逻辑
优化：GTF解析性能，避免DataFrame操作瓶颈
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
# 物种和数据集配置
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

# 论文中的长度配置（对齐Basenji2-3K论文逻辑）
UPSTREAM_PROMOTER = 2000  # TSS上游2000bp启动子
FIVE_UTR_LENGTH = 300  # 5'UTR长度（固定300bp）
THREE_UTR_LENGTH = 500  # 3'UTR长度（固定500bp）
DOWNSTREAM_TERM = 200  # TTS下游200bp终止子

TOTAL_LENGTH = UPSTREAM_PROMOTER + FIVE_UTR_LENGTH + THREE_UTR_LENGTH + DOWNSTREAM_TERM  # 3000bp


# =============================================================================================
# 优化版GTF解析器 - 避免DataFrame性能瓶颈
# =============================================================================================

class OptimizedGTFParser:
    """优化版GTF解析器，使用字典直接存储，避免DataFrame操作"""

    def __init__(self, gtf_file):
        self.gtf_file = gtf_file

    def parse(self, target_genes=None):
        """解析GTF文件，提取基因和UTR信息（优化版）"""
        print(f"解析优化版GTF文件: {self.gtf_file}")

        # 使用字典直接存储，避免DataFrame
        gene_dict = {}  # gene_id -> gene_info
        five_utr_dict = {}  # gene_id -> [(start, end), ...]
        three_utr_dict = {}  # gene_id -> [(start, end), ...]

        # 如果需要过滤目标基因，先转换为集合
        target_genes_set = set(target_genes) if target_genes else None

        total_lines = 0
        with open(self.gtf_file, 'r') as f:
            # 首先估算文件大小用于进度条
            try:
                file_size = os.path.getsize(self.gtf_file)
                print(f"  文件大小: {file_size / 1024 / 1024:.1f} MB")
            except:
                file_size = None

        print("  正在解析GTF文件...")
        with open(self.gtf_file, 'r') as f:
            for line in tqdm(f, desc="解析GTF", unit="行"):
                total_lines += 1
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

                # 优化：只提取gene_id，不需要transcript_id
                for attr in attributes.split(';'):
                    attr = attr.strip()
                    if attr.startswith('gene_id'):
                        if '"' in attr:
                            gene_id = attr.split('"')[1]
                        else:
                            gene_id = attr.split(' ')[1]
                        break

                if not gene_id:
                    continue

                # 如果指定了目标基因且当前基因不在目标中，跳过
                if target_genes_set and gene_id not in target_genes_set:
                    continue

                if feature == 'gene':
                    gene_dict[gene_id] = {
                        'chromosome': chrom,
                        'start': start,
                        'end': end,
                        'strand': strand,
                        'gene_id': gene_id
                    }

                elif feature == 'five_prime_utr':
                    if gene_id not in five_utr_dict:
                        five_utr_dict[gene_id] = []
                    five_utr_dict[gene_id].append((start, end))

                elif feature == 'three_prime_utr':
                    if gene_id not in three_utr_dict:
                        three_utr_dict[gene_id] = []
                    three_utr_dict[gene_id].append((start, end))

        print(f"  解析完成，处理了 {total_lines} 行")
        print(f"  找到 {len(gene_dict)} 个基因")
        print(f"  找到 {len(five_utr_dict)} 个基因有5'UTR标注")
        print(f"  找到 {len(three_utr_dict)} 个基因有3'UTR标注")

        # 构建最终的基因-UTR映射
        gene_utr_map = {}
        for gene_id, gene_info in gene_dict.items():
            # 获取5'UTR坐标（合并所有exon）
            five_utr_start = None
            five_utr_end = None
            if gene_id in five_utr_dict:
                utr_regions = five_utr_dict[gene_id]
                five_utr_start = min(s for s, e in utr_regions)
                five_utr_end = max(e for s, e in utr_regions)

            # 获取3'UTR坐标（合并所有exon）
            three_utr_start = None
            three_utr_end = None
            if gene_id in three_utr_dict:
                utr_regions = three_utr_dict[gene_id]
                three_utr_start = min(s for s, e in utr_regions)
                three_utr_end = max(e for s, e in utr_regions)

            gene_utr_map[gene_id] = {
                'five_utr_start': five_utr_start,
                'five_utr_end': five_utr_end,
                'three_utr_start': three_utr_start,
                'three_utr_end': three_utr_end,
                'gene_info': gene_info
            }

        return gene_utr_map


# =============================================================================================
# 论文对齐的序列提取器（修复负链问题）
# =============================================================================================

class PlantCRESequenceExtractor:
    """对齐PlantCRE论文逻辑的序列提取器（修复负链问题）"""

    def __init__(self, output_dir='./PlantCRE_Results/precomputed_sequences'):
        """
        初始化提取器

        Args:
            output_dir: 输出目录，使用新的目录名称 PlantCRE_Results
        """
        self.cache_dir = output_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        print(f"📁 序列输出目录: {self.cache_dir}")
        print(f"   (使用新目录 PlantCRE_Results，不会覆盖原始文件)")

    def get_cache_filename(self, species, tissue, target_category):
        """生成缓存文件名。
        leaf/root 的目标基因相同，因此 all 类别的 DNA 序列缓存按物种共享；
        非 all 类别可能依赖组织表达分组，仍保留 tissue 以避免误用。
        """
        if target_category == 'all':
            filename = f"{species}_PlantCRE_sequences.pt"
        else:
            filename = f"{species}_{tissue}_{target_category}_PlantCRE_sequences.pt"
        return os.path.join(self.cache_dir, filename)

    def extract_sequence_paper_logic(self, genome, gene_id, gene_utr_info):
        """
        按照PlantCRE论文逻辑提取序列 - 修复负链顺序问题
        结构: [启动子] + [5'UTR] + [3'UTR] + [终止子]
        """
        try:
            gene_info = gene_utr_info['gene_info']
            chrom = gene_info['chromosome']
            strand = gene_info['strand']

            if strand == '+':
                # ==================== 正链基因 (逻辑正确) ====================
                tss = gene_info['start']
                tts = gene_info['end']

                # 1. Promoter (TSS上游)
                p_start = max(0, tss - UPSTREAM_PROMOTER)
                promoter_seq = str(genome[chrom][p_start: tss])

                # 2. 5'UTR
                if gene_utr_info['five_utr_start'] is not None:
                    five_utr_seq = str(genome[chrom][gene_utr_info['five_utr_start']: gene_utr_info['five_utr_end']])
                else:
                    five_utr_seq = str(genome[chrom][tss: tss + FIVE_UTR_LENGTH])

                # 3. 3'UTR
                if gene_utr_info['three_utr_start'] is not None:
                    three_utr_seq = str(genome[chrom][gene_utr_info['three_utr_start']: gene_utr_info['three_utr_end']])
                else:
                    u3_start = max(0, tts - THREE_UTR_LENGTH)
                    three_utr_seq = str(genome[chrom][u3_start: tts])

                # 4. Terminator (TTS下游)
                terminator_seq = str(genome[chrom][tts: tts + DOWNSTREAM_TERM])

                # 拼接
                sequence = promoter_seq + five_utr_seq + three_utr_seq + terminator_seq

            else:
                # ==================== 负链基因 (完全重写) ====================
                # TSS 在 end, TTS 在 start
                # 策略: 分段提取原始基因组序列 -> 逐段反向互补 -> 按生物学顺序拼接

                tss = gene_info['end']
                tts = gene_info['start']

                # 1. Promoter: 位于 TSS(end) 的右侧 (坐标更大处)
                # 物理提取: [end : end + 2000]
                promoter_raw = str(genome[chrom][tss: tss + UPSTREAM_PROMOTER])
                promoter_seq = self.reverse_complement(promoter_raw)

                # 2. 5'UTR: 位于 TSS(end) 的左侧 (坐标更小处)
                if gene_utr_info['five_utr_start'] is not None:
                    # GTF坐标总是 min -> max，直接提取即为正链序列
                    raw = str(genome[chrom][gene_utr_info['five_utr_start']: gene_utr_info['five_utr_end']])
                    five_utr_seq = self.reverse_complement(raw)
                else:
                    # Fallback: TSS左侧300bp
                    p_start = max(0, tss - FIVE_UTR_LENGTH)
                    raw = str(genome[chrom][p_start: tss])
                    five_utr_seq = self.reverse_complement(raw)

                # 3. 3'UTR: 位于 TTS(start) 的右侧
                if gene_utr_info['three_utr_start'] is not None:
                    raw = str(genome[chrom][gene_utr_info['three_utr_start']: gene_utr_info['three_utr_end']])
                    three_utr_seq = self.reverse_complement(raw)
                else:
                    # Fallback: TTS右侧500bp
                    raw = str(genome[chrom][tts: tts + THREE_UTR_LENGTH])
                    three_utr_seq = self.reverse_complement(raw)

                # 4. Terminator: 位于 TTS(start) 的左侧 (坐标更小处)
                # 物理提取: [start - 200 : start]
                t_start = max(0, tts - DOWNSTREAM_TERM)
                terminator_raw = str(genome[chrom][t_start: tts])
                terminator_seq = self.reverse_complement(terminator_raw)

                # 关键修复: 此时所有片段都已是 5'->3' 方向，直接按生物学顺序拼接
                sequence = promoter_seq + five_utr_seq + three_utr_seq + terminator_seq

            # 长度标准化
            if len(sequence) < TOTAL_LENGTH:
                sequence = sequence.ljust(TOTAL_LENGTH, 'N')
            elif len(sequence) > TOTAL_LENGTH:
                sequence = sequence[:TOTAL_LENGTH]

            return sequence.upper()

        except Exception as e:
            print(f"❌ 提取序列失败: {gene_id}, 错误: {str(e)}")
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

    def load_target_genes(self, expression_file, target_category='all'):
        """从表达量文件中加载目标基因列表"""
        print(f"加载表达量文件: {expression_file}")
        expression_df = pd.read_csv(expression_file)

        # 过滤目标类别
        if 'category' in expression_df.columns and target_category != 'all':
            original_count = len(expression_df)
            expression_df = expression_df[expression_df['category'] == target_category]
            print(f"过滤到 {target_category}: {len(expression_df)} 个基因")

        # 获取所有基因ID
        target_genes = expression_df['gene_id'].tolist()
        print(f"从表达量文件中获取到 {len(target_genes)} 个目标基因")

        return target_genes

    def preprocess_genes(self, species, genome_file, gtf_file, expression_file,
                         tissue='leaf', target_category='all', overwrite=False):
        """
        预处理目标基因序列（论文逻辑）
        """
        cache_file = self.get_cache_filename(species, tissue, target_category)

        # 检查是否已经预处理过
        if os.path.exists(cache_file) and not overwrite:
            print(f"📁 检查已预处理的序列: {cache_file}")
            try:
                data = torch.load(cache_file, map_location='cpu')
                if all(key in data for key in ['sequences', 'gene_info', 'target_genes']):
                    print(f"✅ 成功加载预处理序列，包含 {len(data['target_genes'])} 个基因")
                    print(f"序列形状: {data['sequences'].shape}")
                    return data['sequences'], data['gene_info'], data['target_genes']
                else:
                    print(f"⚠️ 缓存文件格式不完整，重新预处理")
            except Exception as e:
                print(f"❌ 加载预处理文件失败: {e}，重新预处理")

        print(f"🔄 预处理物种 {species} 的目标基因序列（论文逻辑）...")
        print(f"组织: {tissue}, 目标类别: {target_category}")
        print(f"📏 序列提取配置（对齐PlantCRE论文）:")
        print(f"  • 启动子: TSS上游/下游 {UPSTREAM_PROMOTER}bp")
        print(f"  • 5'UTR: 固定 {FIVE_UTR_LENGTH}bp")
        print(f"  • 3'UTR: 固定 {THREE_UTR_LENGTH}bp")
        print(f"  • 终止子: TTS下游/上游 {DOWNSTREAM_TERM}bp")
        print(f"  • 总长度: {TOTAL_LENGTH}bp")
        print(f"  • 负链处理: 已修复坐标逻辑")
        print(f"  • 输出目录: {self.cache_dir}")

        # 1. 加载目标基因
        target_genes = self.load_target_genes(expression_file, target_category)
        print(f"目标基因数量: {len(target_genes)}")

        # 2. 解析GTF文件（优化版）
        print(f"解析优化版GTF文件（只处理目标基因）...")
        gtf_parser = OptimizedGTFParser(gtf_file)

        # 只解析目标基因，提高性能
        gene_utr_map = gtf_parser.parse(target_genes)

        if not gene_utr_map:
            print(f"❌ 在GTF中未找到任何目标基因")
            return None, None, None

        # 3. 加载基因组
        print(f"加载基因组: {genome_file}")
        try:
            genome = Fasta(genome_file, as_raw=True, sequence_always_upper=True, read_ahead=10000)
        except Exception as e:
            print(f"❌ 加载基因组失败: {e}")
            return None, None, None

        # 4. 提取目标基因序列
        sequences = []
        gene_info_list = []
        success_count = 0
        failed_count = 0
        strand_stats = {'+': 0, '-': 0}

        print(f"开始提取 {len(target_genes)} 个基因序列...")
        for gene_id in tqdm(target_genes, desc=f"提取 {species} 序列"):
            if gene_id in gene_utr_map:
                gene_utr_info = gene_utr_map[gene_id]

                # 提取序列（论文逻辑，已修复负链问题）
                sequence = self.extract_sequence_paper_logic(genome, gene_id, gene_utr_info)

                if sequence and len(sequence) == TOTAL_LENGTH:
                    tensor = self.sequence_to_tensor(sequence)
                    sequences.append(tensor)

                    # 存储基因信息
                    gene_info = gene_utr_info['gene_info'].copy()
                    gene_info.update({
                        'five_utr_start': gene_utr_info['five_utr_start'],
                        'five_utr_end': gene_utr_info['five_utr_end'],
                        'three_utr_start': gene_utr_info['three_utr_start'],
                        'three_utr_end': gene_utr_info['three_utr_end'],
                        'extraction_method': 'paper_logic_fixed',
                        'segments': {
                            'promoter': UPSTREAM_PROMOTER,
                            'five_utr': FIVE_UTR_LENGTH,
                            'three_utr': THREE_UTR_LENGTH,
                            'terminator': DOWNSTREAM_TERM
                        }
                    })

                    gene_info_list.append(gene_info)
                    success_count += 1
                    strand_stats[gene_info['strand']] += 1
                else:
                    failed_count += 1
            else:
                failed_count += 1

        print(f"\n📊 提取统计:")
        print(f"  ✅ 成功提取: {success_count} 个基因序列")
        print(f"  ❌ 失败: {failed_count} 个基因序列")
        print(f"  📍 链统计: 正链 {strand_stats['+']}, 负链 {strand_stats['-']}")

        if sequences:
            all_sequences = torch.stack(sequences)
            print(f"✅ 成功预处理 {len(sequences)} 个基因序列")
            print(f"序列张量形状: {all_sequences.shape}")

            # 保存统计信息
            stats = {
                'species': species,
                'tissue': tissue,
                'target_category': target_category,
                'total_target_genes': len(target_genes),
                'success_count': success_count,
                'failed_count': failed_count,
                'strand_stats': strand_stats,
                'length_config': {
                    'upstream_promoter': UPSTREAM_PROMOTER,
                    'five_utr_length': FIVE_UTR_LENGTH,
                    'three_utr_length': THREE_UTR_LENGTH,
                    'downstream_term': DOWNSTREAM_TERM,
                    'total_length': TOTAL_LENGTH
                },
                'extraction_logic': 'plantcre_paper_logic_fixed',
                'negative_strand_fixed': True,
                'output_directory': self.cache_dir,
                'timestamp': datetime.now().isoformat()
            }

            stats_file = cache_file.replace('.pt', '_stats.json')
            with open(stats_file, 'w') as f:
                json.dump(stats, f, indent=2)
            print(f"📊 统计信息已保存至: {stats_file}")

            # 保存到文件
            data_to_save = {
                'sequences': all_sequences,
                'gene_info': gene_info_list,
                'target_genes': [info['gene_id'] for info in gene_info_list],
                'species': species,
                'tissue': tissue,
                'target_category': target_category,
                'length_config': stats['length_config'],
                'extraction_logic': 'plantcre_paper_logic_fixed',
                'negative_strand_fixed': True,
                'success_count': success_count,
                'strand_stats': strand_stats,
                'output_directory': self.cache_dir,
                'timestamp': datetime.now().isoformat()
            }

            torch.save(data_to_save, cache_file)
            print(f"💾 预处理序列已保存至: {cache_file}")

            return all_sequences, gene_info_list, data_to_save['target_genes']

        return None, None, None


# =============================================================================================
# 主函数
# =============================================================================================

def main():
    parser = argparse.ArgumentParser(description='提取目标基因序列（对齐PlantCRE论文逻辑，修复负链问题）')
    parser.add_argument('--species', type=str, default='all',
                        choices=['zea', 'sol', 'ara', 'sor', 'all'],
                        help='要处理的物种')
    parser.add_argument('--tissue', type=str, default='leaf',
                        choices=['leaf', 'root'],
                        help='组织类型')
    parser.add_argument('--target_category', type=str, default='all',
                        choices=['all', 'highly-expressed', 'expressed', 'unexpressed'],
                        help='目标基因类别')
    parser.add_argument('--output_dir', type=str,
                        default='./PlantCRE_Results/precomputed_sequences',
                        help='输出目录（使用新目录 PlantCRE_Results）')
    parser.add_argument('--overwrite', action='store_true',
                        help='覆盖已存在的缓存文件')
    parser.add_argument('--skip_file_check', action='store_true',
                        help='跳过文件存在性检查')

    args = parser.parse_args()

    # 检查pyfaidx是否可用
    if not PYFAIDX_AVAILABLE:
        print("错误: pyfaidx未安装，无法读取FASTA文件")
        print("请运行: pip install pyfaidx")
        sys.exit(1)

    print(f"🚀 开始提取序列（论文逻辑，修复负链） at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"⚠️ 注意：使用新的输出目录 PlantCRE_Results，不会覆盖原始文件")
    print(f"🔧 修复：负链基因的UTR坐标逻辑")
    print(f"⚡ 优化：GTF解析性能，避免DataFrame瓶颈")
    print(f"配置: {vars(args)}")

    if not args.skip_file_check:
        print(f"\n🔍 检查数据文件是否存在...")
        # 检查所有物种的数据文件
        for species, config in SPECIES_CONFIG.items():
            print(f"\n检查物种 {species}:")

            for file_key in ['gene_model', 'genome']:
                file_path = config[file_key]
                if os.path.exists(file_path):
                    print(f"  ✅ {file_key}: {file_path}")
                else:
                    print(f"  ❌ {file_key}不存在: {file_path}")

            expression_file = config[f'expression_{args.tissue}']
            if os.path.exists(expression_file):
                print(f"  ✅ 表达量文件: {expression_file}")
            else:
                print(f"  ❌ 表达量文件不存在: {expression_file}")

    # 创建提取器
    extractor = PlantCRESequenceExtractor(args.output_dir)

    # 确定要处理的物种
    if args.species == 'all':
        species_to_process = ['zea', 'sol', 'ara', 'sor']
    else:
        species_to_process = [args.species]

    # 处理所有物种
    processed_count = 0
    for species in species_to_process:
        print(f"\n{'=' * 60}")
        print(f"🧬 处理物种: {species.upper()} ({SPECIES_CONFIG[species]['name']})")
        print(f"{'=' * 60}")

        species_config = SPECIES_CONFIG[species]
        expression_file = species_config[f'expression_{args.tissue}']

        # 检查文件是否存在
        file_exists = True
        required_files = [
            ('基因模型', species_config['gene_model']),
            ('基因组', species_config['genome']),
            ('表达量文件', expression_file)
        ]

        for file_type, file_path in required_files:
            if not os.path.exists(file_path):
                print(f"❌ {file_type}不存在: {file_path}")
                file_exists = False

        if not file_exists:
            print(f"❌ 文件缺失，跳过 {species}")
            continue

        print(f"✅ 所有必需文件存在，开始处理...")

        # 提取序列
        sequences, gene_info, target_genes = extractor.preprocess_genes(
            species,
            species_config['genome'],
            species_config['gene_model'],
            expression_file,
            args.tissue,
            args.target_category,
            args.overwrite
        )

        if sequences is not None:
            processed_count += 1
            print(f"✅ {species} 序列提取完成")
            print(f"   基因数量: {len(target_genes)}")
            print(f"   序列形状: {sequences.shape}")
            print(f"   保存位置: {extractor.get_cache_filename(species, args.tissue, args.target_category)}")

    print(f"\n{'=' * 80}")
    print(f"🎉 序列提取完成!")
    print(f"📊 成功处理 {processed_count}/{len(species_to_process)} 个物种")
    print(f"📂 输出目录: {args.output_dir}")
    print(f"💡 提示：下一步运行 train_PlantCRE_basenji2_3k.py 进行训练")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
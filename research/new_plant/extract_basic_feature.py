import pandas as pd
import pyranges as pr
from pyfaidx import Fasta
import warnings
import os
import argparse
from tqdm import tqdm

# 抑制警告
warnings.filterwarnings("ignore", category=FutureWarning)
pd.options.display.width = 0

# 物种配置（包含两个部位）
SPECIES_CONFIG = {
    'zea': {
        'name': 'Zea_mays',
        'gene_model': 'gene_models/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.52.gtf',
        'genome': 'genomes/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/zea_counts.csv',
        'expression_root': 'tpm_counts/zea_root_counts.csv',
    },
    'sol': {
        'name': 'Solanum_lycopersicum',
        'gene_model': 'gene_models/Solanum_lycopersicum.SL3.0.52.gtf',
        'genome': 'genomes/Solanum_lycopersicum.SL3.0.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/solanum_counts.csv',
        'expression_root': 'tpm_counts/solanum_root_counts.csv',
    },
    'ara': {
        'name': 'Arabidopsis_thaliana',
        'gene_model': 'gene_models/Arabidopsis_thaliana.TAIR10.52.gtf',
        'genome': 'genomes/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/arabidopsis_counts.csv',
        'expression_root': 'tpm_counts/arabidopsis_root_counts.csv',
    },
    'sor': {
        'name': 'Sorghum_bicolor',
        'gene_model': 'gene_models/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.52.gtf',
        'genome': 'genomes/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/sbicolor_counts.csv',
        'expression_root': 'tpm_counts/sbicolor_root_counts.csv',
    }
}


def gc(seq):
    """计算GC含量"""
    if not seq or len(seq) == 0:
        return 0.0
    seq = str(seq)
    gc_count = seq.count('G') + seq.count('C')
    return gc_count / len(seq)


def cpg_perc(seq):
    """计算CpG百分比"""
    if not seq or len(seq) == 0:
        return 0.0
    seq = str(seq)
    cpg_counts = seq.count('CG')
    return cpg_counts / len(seq) * 100


def load_target_genes(expression_files):
    """从多个表达量文件中加载目标基因（取并集）"""
    all_genes = set()

    for file_path in expression_files:
        if not os.path.exists(file_path):
            print(f"❌ 文件不存在: {file_path}")
            continue

        print(f"加载: {file_path}")
        df = pd.read_csv(file_path)

        if 'gene_id' not in df.columns:
            print(f"❌ 缺少gene_id列: {file_path}")
            continue

        genes = set(df['gene_id'].unique())
        all_genes.update(genes)
        print(f"  获取到 {len(genes)} 个基因，累计 {len(all_genes)} 个")

    genes_list = list(all_genes)
    print(f"总计获取到 {len(genes_list)} 个目标基因")
    return genes_list


def extract_gene_features(genome_file, gtf_file, target_genes, protein_coding_only=True):
    """提取目标基因的特征"""

    if not target_genes:
        print("❌ 无目标基因")
        return pd.DataFrame()

    # 解析GTF，只获取目标基因
    print("解析GTF文件...")
    df = pr.read_gtf(gtf_file, as_df=True)

    # 过滤目标基因
    target_set = set(target_genes)
    biotype_mask = df['gene_biotype'].eq('protein_coding') if protein_coding_only else True
    gene_df = df[
        (df['gene_id'].isin(target_set)) &
        biotype_mask &
        (df['Feature'] == 'gene')
        ][['Chromosome', 'Start', 'End', 'Strand', 'gene_id']].copy()

    utr_df = df[
        (df['gene_id'].isin(target_set)) &
        biotype_mask &
        (df['Feature'].isin(['five_prime_utr', 'three_prime_utr']))
        ][['Chromosome', 'Feature', 'Start', 'End', 'Strand', 'gene_id']].copy()

    print(f"找到 {len(gene_df)} 个基因，{len(utr_df)} 个UTR")

    # 加载基因组
    print("加载基因组...")
    fasta = Fasta(genome_file, as_raw=False, sequence_always_upper=True, read_ahead=10000)

    results = []

    # 处理每个基因
    for _, gene_row in tqdm(gene_df.iterrows(), total=len(gene_df), desc="提取特征"):
        gene_id = gene_row['gene_id']
        chrom = gene_row['Chromosome']
        start = gene_row['Start']
        end = gene_row['End']
        strand = gene_row['Strand']

        # 初始化结果
        result = {
            'gene_id': gene_id,
            'Chromosome': chrom,
            'Strand': strand,
            # 启动子和终止子特征
            'GC_promoter': 0.0,
            'CpG_promoter': 0.0,
            'GC_terminator': 0.0,
            'CpG_terminator': 0.0,
            # UTR特征
            'UTR5_length': 0,
            'UTR5_GC': 0.0,
            'UTR5_CpG': 0.0,
            'UTR3_length': 0,
            'UTR3_GC': 0.0,
            'UTR3_CpG': 0.0
        }

        try:
            # 提取启动子序列（基因起始点上游1000bp到下游500bp）
            if strand == '-':
                prom_start, prom_end = end, end + 1500
                term_start, term_end = start - 1500, start
            else:
                prom_start, prom_end = start - 1000, start + 500
                term_start, term_end = end - 500, end + 1000

            prom_start = max(0, prom_start)
            term_start = max(0, term_start)

            # 启动子特征
            promoter_seq = fasta[chrom][prom_start:prom_end]
            if strand == '-':
                promoter_seq = promoter_seq.reverse.complement.seq
            else:
                promoter_seq = promoter_seq.seq

            result['GC_promoter'] = gc(promoter_seq)
            result['CpG_promoter'] = cpg_perc(promoter_seq)

            # 终止子特征
            terminator_seq = fasta[chrom][term_start:term_end]
            if strand == '-':
                terminator_seq = terminator_seq.reverse.complement.seq
            else:
                terminator_seq = terminator_seq.seq

            result['GC_terminator'] = gc(terminator_seq)
            result['CpG_terminator'] = cpg_perc(terminator_seq)

        except Exception as e:
            print(f"❌ 基因 {gene_id} 序列提取失败: {e}")

        # 提取UTR特征
        gene_utrs = utr_df[utr_df['gene_id'] == gene_id]
        for _, utr_row in gene_utrs.iterrows():
            try:
                utr_seq = fasta[utr_row['Chromosome']][utr_row['Start']:utr_row['End']]
                if utr_row['Strand'] == '-':
                    utr_seq = utr_seq.reverse.complement.seq
                else:
                    utr_seq = utr_seq.seq

                length = utr_row['End'] - utr_row['Start']

                if utr_row['Feature'] == 'five_prime_utr':
                    if length > result['UTR5_length']:  # 取最长的UTR
                        result['UTR5_length'] = length
                        result['UTR5_GC'] = gc(utr_seq)
                        result['UTR5_CpG'] = cpg_perc(utr_seq)
                elif utr_row['Feature'] == 'three_prime_utr':
                    if length > result['UTR3_length']:  # 取最长的UTR
                        result['UTR3_length'] = length
                        result['UTR3_GC'] = gc(utr_seq)
                        result['UTR3_CpG'] = cpg_perc(utr_seq)

            except Exception as e:
                print(f"❌ 基因 {gene_id} UTR提取失败: {e}")

        results.append(result)

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description='提取目标基因的基础特征（两个部位）')
    parser.add_argument('--species', type=str, required=True,
                        choices=['zea', 'sol', 'ara', 'sor', 'all'],
                        help='要处理的物种')
    parser.add_argument('--tissue', type=str, default='both',
                        choices=['leaf', 'root', 'both'],
                        help='组织类型：leaf(叶), root(根), both(两者)')
    parser.add_argument('--output_dir', type=str, default='generated_features',
                        help='输出目录')

    args = parser.parse_args()

    print(f"开始提取基础特征...")
    print(f"物种: {args.species}")
    print(f"组织: {args.tissue}")

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 确定要处理的物种
    if args.species == 'all':
        species_list = ['zea', 'sol', 'ara', 'sor']
    else:
        species_list = [args.species]

    # 处理每个物种
    for species in species_list:
        print(f"\n{'=' * 50}")
        print(f"处理物种: {species}")
        print(f"{'=' * 50}")

        config = SPECIES_CONFIG[species]

        # 根据组织类型确定使用哪些表达量文件
        if args.tissue == 'leaf':
            expression_files = [config['expression_leaf']]
        elif args.tissue == 'root':
            expression_files = [config['expression_root']]
        else:  # both
            expression_files = [config['expression_leaf'], config['expression_root']]

        # 检查文件是否存在
        files_ok = True
        for file_path in [config['gene_model'], config['genome']] + expression_files:
            if not os.path.exists(file_path):
                print(f"❌ 文件不存在: {file_path}")
                files_ok = False

        if not files_ok:
            print(f"跳过物种 {species}")
            continue

        # 加载目标基因（从所有指定的表达量文件）
        target_genes = load_target_genes(expression_files)

        if not target_genes:
            print(f"❌ 未找到目标基因，跳过物种 {species}")
            continue

        # 提取特征
        features_df = extract_gene_features(
            config['genome'],
            config['gene_model'],
            target_genes
        )

        if not features_df.empty:
            # 根据组织类型生成文件名
            if args.tissue == 'both':
                output_file = os.path.join(args.output_dir, f"{species}_leaf_root_features.csv")
            else:
                output_file = os.path.join(args.output_dir, f"{species}_{args.tissue}_features.csv")

            features_df.to_csv(output_file, index=False)

            print(f"✅ 成功提取 {len(features_df)} 个基因的特征")
            print(f"💾 保存至: {output_file}")

            # 显示前几行
            print("\n特征预览:")
            print(features_df.head())
        else:
            print(f"❌ 未提取到特征")

    print(f"\n🎉 特征提取完成!")


if __name__ == "__main__":
    main()

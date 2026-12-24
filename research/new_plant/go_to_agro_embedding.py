import torch
import os
import gc
import re
import gzip
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForMaskedLM
from tqdm import tqdm
from datetime import datetime
import json
from pyfaidx import Fasta

# ===================== 配置区 =====================
SPECIES_LIST = ['zea', 'sol', 'ara', 'sor']  # 植物物种

# 文件路径配置
DATA_CONFIG = {
    'zea': {
        'gene_model': 'gene_models/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.52.gtf',
        'genome': 'genomes/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/zea_counts.csv',
        'expression_root': 'tpm_counts/zea_root_counts.csv',
    },
    'sol': {
        'gene_model': 'gene_models/Solanum_lycopersicum.SL3.0.52.gtf',
        'genome': 'genomes/Solanum_lycopersicum.SL3.0.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/solanum_counts.csv',
        'expression_root': 'tpm_counts/solanum_root_counts.csv',
    },
    'ara': {
        'gene_model': 'gene_models/Arabidopsis_thaliana.TAIR10.52.gtf',
        'genome': 'genomes/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/arabidopsis_counts.csv',
        'expression_root': 'tpm_counts/arabidopsis_root_counts.csv',
    },
    'sor': {
        'gene_model': 'gene_models/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.52.gtf',
        'genome': 'genomes/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa',
        'expression_leaf': 'tpm_counts/sbicolor_counts.csv',
        'expression_root': 'tpm_counts/sbicolor_root_counts.csv',
    }
}

# NT优化版序列配置 (6000bp)
UPSTREAM_TSS = 2000
DOWNSTREAM_TSS = 1000
UPSTREAM_TTS = 1000
DOWNSTREAM_TTS = 2000
SEQ_LENGTH = 6000
MAX_TOKENS = 1024  # AgroNT官方tokenizer上限；ESM位置ID 2..1025

# 模型和输出配置
MODEL_PATH = "../pretrain_model/agro-nucleotide-transformer-1b"
OUTPUT_DIR = "Results_Plant_AgroNT/embeddings"
BATCH_SIZE = 1
CHECKPOINT_INTERVAL = 1000
TOKENIZATION_STRATEGY = "official_6mer_balanced_head_tail_v1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOKENIZER = None
MODEL = None

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =================================================
# 序列提取函数（修正版）
# =================================================

def load_target_genes(expression_file):
    """从表达量文件加载目标基因"""
    print(f"📖 加载表达量文件: {expression_file}")
    df = pd.read_csv(expression_file)
    target_genes = df['gene_id'].tolist()
    print(f"✅ 找到 {len(target_genes)} 个目标基因")
    return target_genes, df


def parse_gtf_for_genes(gtf_file, target_genes):
    """解析GTF，提取目标基因的位置信息"""
    print(f"📖 解析GTF文件: {gtf_file}")
    target_set = set(target_genes)
    gene_data = []

    with open(gtf_file, 'r') as f:
        for line in tqdm(f, desc="解析GTF"):
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) < 9 or parts[2] != 'gene':
                continue

            # 提取gene_id
            attr = parts[8]
            match = re.search(r'gene_id "([^"]+)"', attr)
            if not match:
                match = re.search(r'gene_id\s+([^;]+)', attr)
            if not match:
                continue

            gene_id = match.group(1).strip()

            if gene_id in target_set:
                gene_data.append({
                    'gene_id': gene_id,
                    'chromosome': parts[0],
                    'start': int(parts[3]),
                    'end': int(parts[4]),
                    'strand': parts[6]
                })

                # 如果找到了所有基因，提前退出
                if len(gene_data) == len(target_set):
                    break

    print(f"✅ 在GTF中找到 {len(gene_data)}/{len(target_set)} 个基因")
    return pd.DataFrame(gene_data)


def reverse_complement(seq):
    """反向互补（优化版）"""
    comp_table = str.maketrans('ATGCatgcNn', 'TACGtacgNn')
    return seq[::-1].translate(comp_table)


def extract_sequence(genome, gene_info):
    """提取6000bp序列 - 修正坐标越界问题"""
    chrom = gene_info['chromosome']
    start = gene_info['start']
    end = gene_info['end']
    strand = gene_info['strand']

    try:
        if strand == '+':
            # 正链：使用 max(0, ...) 确保起始点不为负数
            # 注意：pyfaidx 切片是 0-indexed
            tss_start = max(0, start - UPSTREAM_TSS)
            tss_seq = str(genome[chrom][tss_start:start + DOWNSTREAM_TSS])

            tts_start = max(0, end - UPSTREAM_TTS)
            tts_seq = str(genome[chrom][tts_start:end + DOWNSTREAM_TTS])
            seq = tss_seq + tts_seq

        else:
            # 负链
            tss_start = max(0, end - DOWNSTREAM_TSS)
            tss_raw = str(genome[chrom][tss_start:end + UPSTREAM_TSS])
            tss_seq = reverse_complement(tss_raw)

            tts_start = max(0, start - DOWNSTREAM_TTS)
            tts_raw = str(genome[chrom][tts_start:start + UPSTREAM_TTS])
            tts_seq = reverse_complement(tts_raw)
            seq = tss_seq + tts_seq

        # 填充或截断（保持6000bp）
        if len(seq) < SEQ_LENGTH:
            seq = seq.ljust(SEQ_LENGTH, 'N')
        elif len(seq) > SEQ_LENGTH:
            seq = seq[:SEQ_LENGTH]

        return seq.upper()

    except Exception as e:
        # 如果依然失败（如染色体长度不足），返回全N
        print(f"⚠️ 提取失败 {gene_info['gene_id']}: {e}")
        return 'N' * SEQ_LENGTH


# =================================================
# AgroNT分词：正常序列保持官方结果，超长序列平衡保留首尾
# =================================================

def tokenize_agro_batch(tokenizer, sequences, max_length):
    encoded = tokenizer(
        sequences,
        add_special_tokens=True,
        padding=False,
        truncation=False,
        verbose=False,
    )['input_ids']
    input_ids = []
    attention_masks = []
    truncated_count = 0
    left_tokens = max_length // 2
    right_tokens = max_length - left_tokens

    for token_ids in encoded:
        if len(token_ids) > max_length:
            token_ids = token_ids[:left_tokens] + token_ids[-right_tokens:]
            truncated_count += 1
        attention = [1] * len(token_ids)
        padding = max_length - len(token_ids)
        token_ids = token_ids + [tokenizer.pad_token_id] * padding
        attention = attention + [0] * padding
        input_ids.append(token_ids)
        attention_masks.append(attention)

    return {
        'input_ids': torch.tensor(input_ids, dtype=torch.long, device=DEVICE),
        'attention_mask': torch.tensor(
            attention_masks, dtype=torch.long, device=DEVICE
        ),
    }, truncated_count


# =================================================
# 主函数：一步到位（带跳过检查）
# =================================================

def extract_and_embed(species):
    """
    一步完成：序列提取 + 特征提取
    增加：如果输出文件已存在，自动跳过
    """

    # ========== 新增：检查输出文件是否已存在 ==========
    output_file = f"{OUTPUT_DIR}/{species}_agro_embeddings.pt"
    partial_file = f"{output_file}.partial.pt"
    partial_tmp_file = f"{partial_file}.tmp"
    output_tmp_file = f"{output_file}.tmp"
    if os.path.exists(output_file):
        print(f"⏩ 发现已存在文件: {output_file}，正在跳过 {species.upper()}（leaf/root共享）...")
        # 返回一个简单的字典以维持总结报告
        return {
            'num_sequences': '已存在（跳过）',
            'embedding_dim': '已存在',
            'tissue': 'shared',
            'skipped': True
        }
    for stale_tmp in (partial_tmp_file, output_tmp_file):
        if os.path.exists(stale_tmp):
            os.remove(stale_tmp)

    print(f"\n{'=' * 70}")
    print(f"🌱 处理物种: {species.upper()}（leaf/root共享）")
    print(f"{'=' * 70}")

    # 获取配置
    config = DATA_CONFIG[species]
    expression_file = config['expression_leaf']
    genome_file = config['genome']
    gtf_file = config['gene_model']

    # 检查文件
    for f, name in [(expression_file, "表达量"), (genome_file, "基因组"), (gtf_file, "GTF")]:
        if not os.path.exists(f):
            print(f"❌ {name}文件不存在: {f}")
            return None

    # ========== 步骤1: 加载目标基因 ==========
    target_genes, expr_df = load_target_genes(expression_file)

    # ========== 步骤2: 解析GTF获取位置 ==========
    gene_df = parse_gtf_for_genes(gtf_file, target_genes)
    if len(gene_df) == 0:
        print(f"❌ 未找到任何基因的位置信息")
        return None

    # ========== 步骤3: 加载基因组 ==========
    print(f"📖 加载基因组: {genome_file}")
    genome = Fasta(genome_file, as_raw=True, sequence_always_upper=True)

    # ========== 步骤4: 提取序列 ==========
    print(f"🧬 提取序列 (长度: {SEQ_LENGTH}bp)...")
    sequences = []
    gene_ids = []
    gene_info_list = []

    gene_id_to_row = {row['gene_id']: row for _, row in gene_df.iterrows()}

    # 统计失败情况
    failed_count = 0

    for gene_id in tqdm(target_genes, desc="提取序列"):
        if gene_id in gene_id_to_row:
            seq = extract_sequence(genome, gene_id_to_row[gene_id])
            sequences.append(seq)
            gene_ids.append(gene_id)
            gene_info_list.append(gene_id_to_row[gene_id])

            # 检查是否为全N序列（提取失败的标志）
            if seq.count('N') > SEQ_LENGTH * 0.5:  # 如果超过50%是N
                failed_count += 1
        else:
            failed_count += 1

    print(f"✅ 成功提取 {len(sequences)}/{len(target_genes)} 条序列")
    if failed_count > 0:
        print(f"⚠️ 其中 {failed_count} 个基因提取可能有问题（序列含较多N）")

    if len(sequences) == 0:
        return None

    # ========== 步骤5: 加载AgroNT模型（所有物种共享一次） ==========
    global TOKENIZER, MODEL
    if TOKENIZER is None or MODEL is None:
        print(f"🤖 加载AgroNT模型: {MODEL_PATH}")
        TOKENIZER = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=False)
        model_dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        MODEL = AutoModelForMaskedLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=model_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False
        ).to(DEVICE).eval()
    tokenizer = TOKENIZER
    model = MODEL

    # ========== 步骤6: 提取特征 ==========
    print(f"🎯 提取特征 (批次大小: {BATCH_SIZE})...")
    all_embeddings = []
    start_index = 0
    truncated_count = 0
    if os.path.exists(partial_file):
        partial = torch.load(partial_file, map_location='cpu', weights_only=False)
        partial_next = int(partial.get('next_index', -1))
        partial_x = partial.get('x')
        if (partial.get('gene_ids') == gene_ids
                and partial.get('model') == MODEL_PATH
                and partial.get('max_tokens') == MAX_TOKENS
                and partial.get('tokenization_strategy') == TOKENIZATION_STRATEGY
                and isinstance(partial_x, torch.Tensor)
                and partial_x.size(0) == partial_next
                and 0 <= partial_next <= len(sequences)):
            start_index = partial_next
            all_embeddings = [partial_x.float().cpu()]
            truncated_count = int(partial.get('truncated_count', 0))
            print(f"🔄 从断点继续: 已完成 {start_index}/{len(sequences)} 条序列")
        else:
            print("⚠️ 旧断点与当前基因、模型或token设置不一致，将从头计算")
        del partial

    with torch.no_grad():
        for i in tqdm(range(start_index, len(sequences), BATCH_SIZE), desc="提取特征"):
            batch_seqs = sequences[i:i + BATCH_SIZE]

            inputs, batch_truncated = tokenize_agro_batch(
                tokenizer, batch_seqs, MAX_TOKENS
            )
            truncated_count += batch_truncated

            max_token_id = int(inputs['input_ids'].max())
            if max_token_id >= model.config.vocab_size:
                raise ValueError(
                    f"token ID {max_token_id} 超出AgroNT词表大小 "
                    f"{model.config.vocab_size}"
                )
            max_nonpad = int(inputs['attention_mask'].sum(dim=1).max())
            position_limit = (
                model.config.max_position_embeddings
                - model.config.pad_token_id - 1
            )
            if max_nonpad > position_limit:
                raise ValueError(
                    f"有效token数 {max_nonpad} 超出AgroNT上限 {position_limit}"
                )

            outputs = model.base_model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask']
            )

            # 对真实6-mer做均值池化，排除CLS、EOS和PAD。
            last_hidden = outputs.last_hidden_state
            token_mask = inputs['attention_mask'].bool()
            for token_id in tokenizer.all_special_ids:
                token_mask &= inputs['input_ids'].ne(token_id)
            mask = token_mask.unsqueeze(-1)
            sum_embeddings = torch.sum(last_hidden * mask, dim=1)
            sum_mask = torch.clamp(mask.sum(dim=1), min=1)
            mean_embeds = (sum_embeddings / sum_mask).to(torch.float32).cpu()

            all_embeddings.append(mean_embeds)

            next_index = min(i + BATCH_SIZE, len(sequences))
            batch_number = (i - start_index) // BATCH_SIZE + 1
            if (batch_number % CHECKPOINT_INTERVAL == 0
                    or next_index == len(sequences)):
                checkpoint_x = torch.cat(all_embeddings, dim=0)
                torch.save({
                    'x': checkpoint_x,
                    'next_index': next_index,
                    'gene_ids': gene_ids,
                    'model': MODEL_PATH,
                    'max_tokens': MAX_TOKENS,
                    'tokenization_strategy': TOKENIZATION_STRATEGY,
                    'truncated_count': truncated_count,
                }, partial_tmp_file)
                os.replace(partial_tmp_file, partial_file)
                all_embeddings = [checkpoint_x]

            # 清理显存
            if i % (BATCH_SIZE * 100) == 0:
                torch.cuda.empty_cache()

    # ========== 步骤7: 保存结果 ==========
    final_embeddings = torch.cat(all_embeddings, dim=0)

    save_dict = {
        'x': final_embeddings,
        'gene_ids': gene_ids,
        'gene_info': gene_info_list,
        'species': species,
        'tissue': 'shared',
        'model': MODEL_PATH,
        'embedding_type': 'AgroNT',
        'pooling': 'mean_without_special_tokens',
        'embedding_dim': final_embeddings.shape[1],
        'num_sequences': len(gene_ids),
        'seq_length': SEQ_LENGTH,
        'max_tokens': MAX_TOKENS,
        'tokenization_strategy': TOKENIZATION_STRATEGY,
        'truncated_count': truncated_count,
        'failed_count': failed_count,
        'timestamp': datetime.now().isoformat()
    }

    torch.save(save_dict, output_tmp_file)
    os.replace(output_tmp_file, output_file)
    if os.path.exists(partial_file):
        os.remove(partial_file)
    print(f"✅ 保存完成: {output_file}")
    print(f"📊 特征形状: {final_embeddings.shape}")
    print(f"📏 超过{MAX_TOKENS} token并首尾平衡截断: {truncated_count} 条")

    # 清理内存
    del sequences, all_embeddings, final_embeddings
    gc.collect()
    torch.cuda.empty_cache()

    return save_dict


# =================================================
# 主程序
# =================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description='植物AgroNT一步到位：序列提取+特征提取')
    parser.add_argument('--species', type=str, default='all',
                        choices=['zea', 'sol', 'ara', 'sor', 'all'],
                        help='要处理的物种')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='批次大小（1B模型建议从1开始）')
    parser.add_argument('--model_path', type=str, default=MODEL_PATH,
                        help='Hugging Face模型名或本地AgroNT目录')
    parser.add_argument('--force_reload', action='store_true',
                        help='强制重新提取（忽略已存在的文件）')
    parser.add_argument('--list_species', action='store_true',
                        help='列出支持的物种')

    args = parser.parse_args()

    globals()['MODEL_PATH'] = args.model_path

    if args.list_species:
        print("支持的植物物种:")
        for s in SPECIES_LIST:
            print(f"  {s}")
        return

    # 更新批次大小
    global BATCH_SIZE
    BATCH_SIZE = args.batch_size

    print(f"🌱 植物AgroNT一步到位工具")
    print(f"🔧 设备: {DEVICE}")
    print(f"📦 批次大小: {BATCH_SIZE}")
    print(f"📏 序列长度: {SEQ_LENGTH}bp → {MAX_TOKENS} tokens")
    if args.force_reload:
        print(f"🔄 强制重新加载模式: 将覆盖已存在的文件")
    print()

    # 如果强制重新加载，删除已存在的文件
    if args.force_reload:
        for species in (SPECIES_LIST if args.species == 'all' else [args.species]):
            output_file = f"{OUTPUT_DIR}/{species}_agro_embeddings.pt"
            if os.path.exists(output_file):
                print(f"🗑️ 删除已存在文件: {output_file}")
                os.remove(output_file)
            partial_file = f"{output_file}.partial.pt"
            if os.path.exists(partial_file):
                print(f"🗑️ 删除旧断点: {partial_file}")
                os.remove(partial_file)

    # 处理物种
    if args.species == 'all':
        species_list = SPECIES_LIST
    else:
        species_list = [args.species]

    results = {}
    for species in species_list:
        result = extract_and_embed(species)
        if result:
            results[species] = result

    # 总结
    print(f"\n{'=' * 70}")
    print(f"📋 处理总结")
    print(f"{'=' * 70}")
    for species, data in results.items():
        if data.get('skipped', False):
            print(f"\n🌱 {species.upper()} (leaf/root共享):")
            print(f"   ⏩ 状态: {data['num_sequences']}")
            print(f"   📁 输出文件已存在: {OUTPUT_DIR}/{species}_agro_embeddings.pt")
        else:
            print(f"\n🌱 {species.upper()} (leaf/root共享):")
            print(f"   ✅ 成功: {data['num_sequences']} 个基因")
            if 'failed_count' in data:
                print(f"   ⚠️ 失败: {data['failed_count']} 个基因")
            print(f"   📊 Embedding维度: {data['embedding_dim']}")
            print(f"   📁 输出: {OUTPUT_DIR}/{species}_agro_embeddings.pt")

    print(f"\n✨ 完成！")


if __name__ == "__main__":
    main()
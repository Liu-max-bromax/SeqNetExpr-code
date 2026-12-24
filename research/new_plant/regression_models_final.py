"""
植物物种机器学习回归模型完整实现
支持多种回归模型：随机森林、SVM、岭回归、LightGBM、XGBoost
只处理核染色体，优化训练效率
适配植物数据（玉米、番茄、拟南芥、高粱）
支持leaf和root两个组织，支持单次划分或留一染色体法
"""

import pandas as pd
import numpy as np
import torch
import argparse
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr, pearsonr
import warnings
import os
import glob
from tqdm import tqdm
from chromosome_split import normalize_chromosome, split_chromosomes
from plant_expression_labels import TARGET_COLUMN, prepare_expression_targets, resolve_expression_file

# 添加LightGBM导入
try:
    import lightgbm as lgb

    LIGHTGBM_AVAILABLE = True
    print("✅ LightGBM已安装")
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("⚠️ LightGBM未安装，跳过LightGBM模型")

# 添加XGBoost导入
try:
    import xgboost as xgb

    XGBOOST_AVAILABLE = True
    print("✅ XGBoost已安装")
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️ XGBoost未安装，跳过XGBoost模型")

warnings.filterwarnings('ignore')
pd.options.display.width = 0

# =============================================================================================
#  物种配置
# =============================================================================================

SPECIES_CONFIG = {
    'ara': {
        'full_name': 'arabidopsis',
        'name': '拟南芥',
        'chromosomes': 5,
        'expression_leaf': 'tpm_counts/arabidopsis_counts.csv',
        'expression_root': 'tpm_counts/arabidopsis_root_counts.csv',
        'features_leaf': 'generated_features/ara_leaf_features.csv',
        'features_root': 'generated_features/ara_root_features.csv',
        'chromosomes_range': (1, 5)
    },
    'zea': {
        'full_name': 'zea',
        'name': '玉米',
        'chromosomes': 10,
        'expression_leaf': 'tpm_counts/zea_counts.csv',
        'expression_root': 'tpm_counts/zea_root_counts.csv',
        'features_leaf': 'generated_features/zea_leaf_features.csv',
        'features_root': 'generated_features/zea_root_features.csv',
        'chromosomes_range': (1, 10)
    },
    'sol': {
        'full_name': 'solanum',
        'name': '番茄',
        'chromosomes': 12,
        'expression_leaf': 'tpm_counts/solanum_counts.csv',
        'expression_root': 'tpm_counts/solanum_root_counts.csv',
        'features_leaf': 'generated_features/sol_leaf_features.csv',
        'features_root': 'generated_features/sol_root_features.csv',
        'chromosomes_range': (1, 12)
    },
    'sor': {
        'full_name': 'sbicolor',
        'name': '高粱',
        'chromosomes': 10,
        'expression_leaf': 'tpm_counts/sbicolor_counts.csv',
        'expression_root': 'tpm_counts/sbicolor_root_counts.csv',
        'features_leaf': 'generated_features/sor_leaf_features.csv',
        'features_root': 'generated_features/sor_root_features.csv',
        'chromosomes_range': (1, 10)
    }
}


# =============================================================================================
#  核染色体判断函数
# =============================================================================================

def is_nuclear_chromosome(chromosome, species_code):
    """
    判断是否为核染色体
    根据物种返回对应的核染色体范围
    """
    chrom_str = str(chromosome).strip()

    # 去除可能的"chr"前缀
    if chrom_str.lower().startswith('chr'):
        chrom_str = chrom_str[3:]

    # 获取该物种的染色体配置
    config = SPECIES_CONFIG.get(species_code, SPECIES_CONFIG['zea'])
    start, end = config['chromosomes_range']

    try:
        # 尝试转换为整数
        chrom_num = int(chrom_str)
        return start <= chrom_num <= end
    except:
        # 不能转换为整数的视为非核染色体
        return False


# =============================================================================================
#  表达量预处理函数
# =============================================================================================

def preprocess_expression_data(tpm_df):
    """
    预处理表达量数据：对每个样本进行log2(x+1)转换，然后求平均
    """
    print("📊 预处理表达量数据 (log2转换后平均)...")
    if TARGET_COLUMN in tpm_df.columns:
        return prepare_expression_targets(tpm_df)

    # 识别样本列（排除元数据列）
    meta_cols = ['gene_id', 'MaxTPM', 'logMaxTPM', 'category', 'label']
    sample_cols = [col for col in tpm_df.columns if col not in meta_cols]

    print(f"  找到 {len(sample_cols)} 个样本列")

    if len(sample_cols) == 0:
        print("⚠️ 未找到样本列，检查数据格式")
        sample_cols = [col for col in tpm_df.columns if col != 'gene_id']
        print(f"  尝试使用所有列作为样本: {len(sample_cols)} 列")

    if len(sample_cols) == 0:
        raise ValueError("未找到任何样本列数据")

    # 显示样本统计信息
    print("\n  原始TPM值统计（前3个样本）:")
    for col in sample_cols[:3]:
        print(f"    {col}: min={tpm_df[col].min():.2f}, "
              f"max={tpm_df[col].max():.2f}, "
              f"mean={tpm_df[col].mean():.2f}")

    # 对每个样本进行log2(x+1)转换
    log_transformed = pd.DataFrame()
    for col in sample_cols:
        log_transformed[f"log2_{col}"] = np.log2(tpm_df[col] + 1)

    # 计算每个基因在所有样本中的平均值
    tpm_df['log2_mean_expression'] = log_transformed.mean(axis=1)

    # 验证转换效果
    print("\n  log2转换后统计:")
    print(f"    转换后平均值: min={tpm_df['log2_mean_expression'].min():.2f}, "
          f"max={tpm_df['log2_mean_expression'].max():.2f}, "
          f"mean={tpm_df['log2_mean_expression'].mean():.2f}")

    # 返回简化的DataFrame
    result = tpm_df[['gene_id', 'log2_mean_expression']].copy()
    result = result.rename(columns={'log2_mean_expression': 'log2_mean_expression'})

    print(f"  预处理后数据形状: {result.shape}")
    return result


# =============================================================================================
#  加载标签数据
# =============================================================================================

def load_label_data(species_code, tissue, use_preprocessed=False):
    """
    加载标签数据（表达量）

    Parameters:
    -----------
    species_code: 物种代码 (ara, zea, sol, sor)
    tissue: 组织类型 (leaf, root)
    use_preprocessed: 是否使用预处理的标签文件
    """
    config = SPECIES_CONFIG[species_code]

    if use_preprocessed and os.environ.get("PLANT_EXPRESSION_SOURCE", "original") == "original":
        # 尝试加载预处理的标签文件
        label_file = f"processed_labels/{species_code}_{tissue}_labels.pt"
        if os.path.exists(label_file):
            print(f"📂 加载预处理的标签文件: {label_file}")
            data = torch.load(label_file, map_location='cpu')
            label_df = pd.DataFrame({
                'gene_id': data['gene_id'],
                'log2_mean_expression': data['labels'].numpy().flatten()
            })
            return label_df, label_df['gene_id'].tolist()

    # 直接加载原始表达量文件
    expression_file = resolve_expression_file(config[f'expression_{tissue}'], species_code, tissue)
    print(f"📖 加载原始表达量文件: {expression_file}")

    if not os.path.exists(expression_file):
        print(f"❌ 表达量文件不存在: {expression_file}")
        return None, None

    tpm_df = pd.read_csv(expression_file)
    print(f"  表达量数据形状: {tpm_df.shape}")

    # 预处理表达数据
    label_df = preprocess_expression_data(tpm_df)

    return label_df, label_df['gene_id'].tolist()


# =============================================================================================
#  查找特征文件
# =============================================================================================

def find_feature_files():
    """
    在generated_features目录下查找特征文件
    """
    feature_dir = os.environ.get('PLANT_ML_FEATURES_DIR', 'generated_features')
    if not os.path.exists(feature_dir):
        print(f"❌ 特征目录不存在: {feature_dir}")
        return {}

    # 查找所有特征文件
    feature_files = glob.glob(os.path.join(feature_dir, "*_features.csv"))

    # 按物种分类
    files_by_species = {}

    for file_path in feature_files:
        filename = os.path.basename(file_path)

        # 解析文件名格式: {species}_{tissue}_features.csv
        parts = filename.split('_')
        if len(parts) >= 2:
            species = parts[0]  # ara, zea, sol, sor

            # 判断组织类型
            if 'leaf' in filename:
                tissue = 'leaf'
            elif 'root' in filename:
                tissue = 'root'
            else:
                tissue = 'unknown'

            if species not in files_by_species:
                files_by_species[species] = {}
            if tissue not in files_by_species[species]:
                files_by_species[species][tissue] = []

            files_by_species[species][tissue].append(file_path)

    print(f"\n📁 找到的特征文件:")
    for species, tissues in files_by_species.items():
        print(f"  {species}:")
        for tissue, files in tissues.items():
            print(f"    {tissue}:")
            for f in files:
                print(f"      - {os.path.basename(f)}")

    return files_by_species


# =============================================================================================
#  模型训练函数
# =============================================================================================

def train_regression_model(x_train, y_train, x_test, y_test, model_type='random_forest', use_linear_svm=False, seed=42):
    """
    训练单个回归模型
    """
    # 标准化特征
    scaler = StandardScaler()
    x_train_std = scaler.fit_transform(x_train)
    x_test_std = scaler.transform(x_test)

    # 选择模型
    if model_type == 'random_forest':
        model = RandomForestRegressor(
            n_estimators=100,
            random_state=seed,
            n_jobs=-1,
            max_features='sqrt'
        )
    elif model_type == 'svm':
        if use_linear_svm:
            model = SVR(kernel='linear', C=1.0, epsilon=0.1)
        else:
            model = SVR(kernel='rbf', C=1.0, epsilon=0.1, gamma='scale')
    elif model_type == 'ridge':
        model = Ridge(alpha=1.0, random_state=seed)
    elif model_type == 'lightgbm':
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM未安装")
        model = lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.1,
            random_state=seed,
            n_jobs=-1,
            verbose=-1
        )
    elif model_type == 'xgboost':
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost未安装")
        model = xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            random_state=seed,
            n_jobs=-1,
            verbosity=0
        )
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    # 训练模型
    model.fit(x_train_std, y_train)

    # 预测
    y_pred = model.predict(x_test_std)

    # 计算性能指标
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    spearman_corr, spearman_p = spearmanr(y_test, y_pred)
    pearson_corr, pearson_p = pearsonr(y_test, y_pred)

    # 特征重要性
    feature_importance = None
    if model_type in ['random_forest', 'lightgbm', 'xgboost']:
        feature_importance = model.feature_importances_

    return {
        'model_type': model_type,
        'mse': mse,
        'mae': mae,
        'r2': r2,
        'spearman_corr': spearman_corr,
        'spearman_p': spearman_p,
        'spearman_significant': spearman_p < 0.05,
        'pearson_corr': pearson_corr,
        'pearson_p': pearson_p,
        'pearson_significant': pearson_p < 0.05,
        'feature_importance': feature_importance,
        'model': model,
        'scaler': scaler,
        'predictions': y_pred,
        'true_values': y_test
    }


# =============================================================================================
#  运行回归分析（支持两种模式）
# =============================================================================================

def run_regression_analysis(use_linear_svm=True, target_species=None, target_tissue=None,
                            cv_mode='single_split', test_size=0.15, val_size=0.15, seed=42,
                            selected_models=None):
    """
    运行回归分析

    Parameters:
    -----------
    cv_mode: 交叉验证模式
        - 'single_split': 单次划分（训练/验证/测试）
        - 'leave_one_chrom': 留一染色体法
    test_size: 测试集比例（单次划分模式）
    val_size: 验证集比例（单次划分模式）
    """
    # 查找特征文件
    feature_files_by_species = find_feature_files()

    if not feature_files_by_species:
        print("❌ 未找到任何特征文件")
        return None, None

    # 模型类型
    model_types = ['random_forest', 'svm', 'ridge']
    if LIGHTGBM_AVAILABLE:
        model_types.append('lightgbm')
    if XGBOOST_AVAILABLE:
        model_types.append('xgboost')
    if selected_models is not None:
        model_types = [model for model in model_types if model in selected_models]

    # 存储所有结果
    all_results = []
    feature_importance_data = []

    # 创建结果目录
    results_dir = os.environ.get('PLANT_ML_RESULTS_DIR', 'ml_results_plant')
    os.makedirs(results_dir, exist_ok=True)
    print(f"\n📁 结果将保存在: {results_dir}/")
    print(f"\n📊 交叉验证模式: {cv_mode}")
    print(f"🎲 当前随机种子: {seed}")
    if cv_mode == 'single_split':
        print(f"  数据划分: 训练 {1 - test_size - val_size:.0%} / 验证 {val_size:.0%} / 测试 {test_size:.0%}")

    # 确定要处理的物种
    if target_species:
        species_list = [target_species]
    else:
        species_list = list(feature_files_by_species.keys())

    # 遍历每个物种
    for species_code in species_list:
        if species_code not in feature_files_by_species:
            print(f"\n⚠️ 物种 {species_code} 没有特征文件，跳过")
            continue

        if species_code not in SPECIES_CONFIG:
            print(f"\n⚠️ 物种 {species_code} 没有对应的配置，跳过")
            continue

        print(f"\n{'=' * 70}")
        print(f"🌱 处理物种: {species_code.upper()} ({SPECIES_CONFIG[species_code]['name']})")
        print(f"{'=' * 70}")

        # 确定要处理的组织
        tissues = [target_tissue] if target_tissue else list(feature_files_by_species[species_code].keys())

        for tissue in tissues:
            if tissue not in feature_files_by_species[species_code]:
                print(f"\n⚠️ 组织 {tissue} 没有特征文件，跳过")
                continue

            print(f"\n📊 组织: {tissue.upper()}")

            # 加载标签数据
            label_df, gene_ids = load_label_data(species_code, tissue)
            if label_df is None:
                continue

            feature_files = feature_files_by_species[species_code][tissue]

            # 处理每个特征文件
            for feature_file in feature_files:
                print(f"\n📊 使用特征文件: {os.path.basename(feature_file)}")

                try:
                    # 加载特征数据
                    predictors = pd.read_csv(feature_file)
                    print(f"  特征数据形状: {predictors.shape}")

                    # 检查必要的列
                    required_cols = ['gene_id', 'Chromosome']
                    missing_cols = [col for col in required_cols if col not in predictors.columns]
                    if missing_cols:
                        print(f"❌ 缺少必要列: {missing_cols}")
                        continue

                    # 合并特征和标签
                    data = predictors.merge(label_df, on='gene_id', how='inner')

                    if data.empty:
                        print(f"⚠️ 数据合并后为空，跳过")
                        continue

                    print(f"  合并后数据大小: {data.shape}")
                    print(f"  匹配率: {len(data)}/{len(predictors)} ({len(data) / len(predictors) * 100:.1f}%)")

                    # 过滤核染色体，并统一染色体编号格式
                    original_size = len(data)
                    data['Chromosome'] = data['Chromosome'].apply(normalize_chromosome)
                    data = data[
                        data.apply(lambda row: is_nuclear_chromosome(row['Chromosome'], species_code), axis=1)].copy()
                    filtered_size = len(data)

                    print(
                        f"  染色体过滤: {original_size} → {filtered_size} (移除 {original_size - filtered_size} 个非核染色体基因)")

                    if data.empty:
                        print(f"⚠️ 过滤后数据为空，跳过")
                        continue

                    chrom_counts = data['Chromosome'].value_counts().sort_index(key=lambda x: x.astype(int))
                    print("  核染色体基因数:")
                    for chrom, count in chrom_counts.items():
                        print(f"    chr{chrom}: {count}")

                    print(f"\n📈 目标值统计:")
                    print(
                        f"  范围: [{data['log2_mean_expression'].min():.4f}, {data['log2_mean_expression'].max():.4f}]")
                    print(f"  均值: {data['log2_mean_expression'].mean():.4f}")
                    print(f"  中位数: {data['log2_mean_expression'].median():.4f}")

                    # 根据cv_mode选择不同的划分策略
                    if cv_mode == 'leave_one_chrom':
                        # 留一染色体法
                        chromosomes = sorted(data['Chromosome'].astype(str).unique())
                        print(f"\n🔀 使用留一染色体法 (共{len(chromosomes)}条染色体)")

                        for chrom in chromosomes:
                            print(f"\n  染色体 {chrom}:")

                            # 划分训练集和测试集
                            data_train = data[data['Chromosome'].astype(str) != chrom].copy()
                            data_test = data[data['Chromosome'].astype(str) == chrom].copy()

                            if data_test.empty or len(data_test) < 5:
                                print(f"    测试集太小({len(data_test)})，跳过")
                                continue

                            print(f"    训练集: {len(data_train)}, 测试集: {len(data_test)}")

                            # 删除不需要的列
                            drop_cols = ['gene_id', 'Chromosome', 'log2_mean_expression']
                            if 'Strand' in data_train.columns:
                                drop_cols.append('Strand')

                            # 分离特征和目标
                            X_train = data_train.drop(columns=drop_cols).values
                            y_train = data_train['log2_mean_expression'].values
                            X_test = data_test.drop(columns=drop_cols).values
                            y_test = data_test['log2_mean_expression'].values

                            feature_names = data_train.drop(columns=drop_cols).columns.tolist()

                            # 训练各种模型
                            for model_type in model_types:
                                print(f"      训练 {model_type.upper()}...", end=' ')

                                try:
                                    result = train_regression_model(
                                        X_train, y_train, X_test, y_test,
                                        model_type, use_linear_svm, seed=seed
                                    )

                                    # 保存结果
                                    result_record = {
                                        'species': species_code,
                                        'tissue': tissue,
                                        'feature_file': os.path.basename(feature_file),
                                        'chromosome': chrom,
                                        'model_type': model_type,
                                        'mse': result['mse'],
                                        'mae': result['mae'],
                                        'r2': result['r2'],
                                        'spearman_corr': result['spearman_corr'],
                                        'spearman_p': result['spearman_p'],
                                        'spearman_significant': result['spearman_significant'],
                                        'pearson_corr': result['pearson_corr'],
                                        'pearson_p': result['pearson_p'],
                                        'pearson_significant': result['pearson_significant'],
                                        'train_size': len(y_train),
                                        'test_size': len(y_test)
                                    }
                                    all_results.append(result_record)

                                    # 保存特征重要性
                                    if result['feature_importance'] is not None:
                                        for feat_name, importance in zip(feature_names, result['feature_importance']):
                                            feature_importance_data.append({
                                                'species': species_code,
                                                'tissue': tissue,
                                                'feature_file': os.path.basename(feature_file),
                                                'chromosome': chrom,
                                                'feature': feat_name,
                                                'importance': float(importance),
                                                'model': model_type
                                            })

                                    print(f"R²={result['r2']:.4f}, Spearman={result['spearman_corr']:.4f}")

                                except Exception as e:
                                    print(f"❌ 失败: {str(e)}")
                                    continue

                    else:  # chromosome_split/single_split 模式：按整条染色体划分
                        drop_cols = ['gene_id', 'Chromosome', 'log2_mean_expression']
                        if 'Strand' in data.columns:
                            drop_cols.append('Strand')

                        feature_cols = [col for col in data.columns if col not in drop_cols]
                        train_ratio = max(0.0, 1.0 - test_size - val_size)
                        train_chroms, val_chroms, test_chroms = split_chromosomes(
                            data['Chromosome'].tolist(), seed=seed,
                            train_ratio=train_ratio, val_ratio=val_size, test_ratio=test_size
                        )
                        train_set, val_set, test_set = set(train_chroms), set(val_chroms), set(test_chroms)
                        data_train = data[data['Chromosome'].isin(train_set)].copy()
                        data_val = data[data['Chromosome'].isin(val_set)].copy()
                        data_test = data[data['Chromosome'].isin(test_set)].copy()

                        print(f"\n🔀 按染色体划分数据集:")
                        print(f"  训练染色体: {train_chroms}")
                        print(f"  验证染色体: {val_chroms}")
                        print(f"  测试染色体: {test_chroms}")
                        print(f"  特征数量: {len(feature_cols)}")
                        print(f"  训练集: {len(data_train)} 个样本 ({len(data_train) / len(data) * 100:.1f}%)")
                        print(f"  验证集: {len(data_val)} 个样本 ({len(data_val) / len(data) * 100:.1f}%)")
                        print(f"  测试集: {len(data_test)} 个样本 ({len(data_test) / len(data) * 100:.1f}%)")

                        X_train = data_train[feature_cols].values
                        y_train = data_train['log2_mean_expression'].values
                        X_val = data_val[feature_cols].values
                        y_val = data_val['log2_mean_expression'].values
                        X_test = data_test[feature_cols].values
                        y_test = data_test['log2_mean_expression'].values

                        for model_type in model_types:
                            print(f"\n  训练 {model_type.upper()}...")

                            try:
                                result = train_regression_model(
                                    X_train, y_train, X_test, y_test,
                                    model_type, use_linear_svm
                                )

                                result_record = {
                                    'species': species_code,
                                    'tissue': tissue,
                                    'feature_file': os.path.basename(feature_file),
                                    'model_type': model_type,
                                    'split_mode': 'chromosome_split',
                                    'seed': seed,
                                    'train_chromosomes': ','.join(train_chroms),
                                    'val_chromosomes': ','.join(val_chroms),
                                    'test_chromosomes': ','.join(test_chroms),
                                    'mse': result['mse'],
                                    'mae': result['mae'],
                                    'r2': result['r2'],
                                    'spearman_corr': result['spearman_corr'],
                                    'spearman_p': result['spearman_p'],
                                    'spearman_significant': result['spearman_significant'],
                                    'pearson_corr': result['pearson_corr'],
                                    'pearson_p': result['pearson_p'],
                                    'pearson_significant': result['pearson_significant'],
                                    'train_size': len(y_train),
                                    'val_size': len(y_val),
                                    'test_size': len(y_test),
                                    'total_size': len(data)
                                }
                                all_results.append(result_record)

                                if result['feature_importance'] is not None:
                                    for feat_name, importance in zip(feature_cols, result['feature_importance']):
                                        feature_importance_data.append({
                                            'species': species_code,
                                            'tissue': tissue,
                                            'feature_file': os.path.basename(feature_file),
                                            'split_mode': 'chromosome_split',
                                            'seed': seed,
                                            'feature': feat_name,
                                            'importance': float(importance),
                                            'model': model_type
                                        })

                                print(f"    R²: {result['r2']:.4f}")
                                print(f"    MSE: {result['mse']:.4f}")
                                print(f"    MAE: {result['mae']:.4f}")
                                print(f"    Spearman: {result['spearman_corr']:.4f} (p={result['spearman_p']:.4e})")
                                print(f"    Pearson: {result['pearson_corr']:.4f} (p={result['pearson_p']:.4e})")

                            except Exception as e:
                                print(f"    ❌ 训练失败: {str(e)}")
                                continue

                except Exception as e:
                    print(f"❌ 处理文件 {feature_file} 时出错: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    continue

    # 保存所有结果
    if all_results:
        results_df = pd.DataFrame(all_results)
        print(f"\n{'=' * 70}")
        print(f"✅ 生成 {len(results_df)} 条结果记录")

        # 按物种和组织分别保存
        for species in results_df['species'].unique():
            species_df = results_df[results_df['species'] == species]
            for tissue in species_df['tissue'].unique():
                tissue_df = species_df[species_df['tissue'] == tissue]

                output_file = os.path.join(results_dir, f"{species}_{tissue}_ml_results_{cv_mode}.csv")
                tissue_df.to_csv(output_file, index=False)
                print(f"✅ 保存 {species} ({tissue}) 结果到: {output_file}")

        # 保存汇总结果
        summary_file = os.path.join(results_dir, f"all_ml_results_{cv_mode}.csv")
        results_df.to_csv(summary_file, index=False)
        print(f"✅ 保存所有结果到: {summary_file}")

        # 保存特征重要性
        if feature_importance_data:
            importance_df = pd.DataFrame(feature_importance_data)

            # 按物种、组织和模型分别保存特征重要性
            for species in importance_df['species'].unique():
                species_imp = importance_df[importance_df['species'] == species]
                for tissue in species_imp['tissue'].unique():
                    tissue_imp = species_imp[species_imp['tissue'] == tissue]

                    for model_type in tissue_imp['model'].unique():
                        model_imp = tissue_imp[tissue_imp['model'] == model_type]

                        # 计算平均重要性
                        avg_importance = model_imp.groupby('feature')['importance'].mean().reset_index()
                        avg_importance = avg_importance.sort_values('importance', ascending=False)

                        output_file = os.path.join(results_dir,
                                                   f"{species}_{tissue}_{model_type}_feature_importance.csv")
                        avg_importance.to_csv(output_file, index=False)
                        print(f"✅ 保存 {species} ({tissue}) {model_type} 特征重要性到: {output_file}")

            # 保存所有特征重要性
            all_importance_file = os.path.join(results_dir, f"all_feature_importance_{cv_mode}.csv")
            importance_df.to_csv(all_importance_file, index=False)
            print(f"✅ 保存所有特征重要性到: {all_importance_file}")

        # 打印摘要
        print_summary(results_df, cv_mode)

        return results_df, importance_df if feature_importance_data else None

    else:
        print("❌ 未生成任何结果")
        return None, None


# =============================================================================================
#  打印摘要
# =============================================================================================

def print_summary(results_df, cv_mode):
    """打印性能摘要"""
    print(f"\n{'=' * 80}")
    print(f"机器学习回归模型性能摘要 ({cv_mode})")
    print(f"{'=' * 80}")

    # 按物种、组织和模型类型分组
    for species in results_df['species'].unique():
        species_df = results_df[results_df['species'] == species]
        print(f"\n🌱 物种: {species.upper()} ({SPECIES_CONFIG[species]['name']})")
        print("-" * 50)

        for tissue in species_df['tissue'].unique():
            tissue_df = species_df[species_df['tissue'] == tissue]
            print(f"\n  📊 {tissue.upper()}组织:")

            for model_type in tissue_df['model_type'].unique():
                model_df = tissue_df[tissue_df['model_type'] == model_type]

                if len(model_df) > 0:
                    print(f"\n    🔹 {model_type.upper()}:")
                    print(f"       测试次数: {len(model_df)}")
                    print(f"       平均R²: {model_df['r2'].mean():.4f} ± {model_df['r2'].std():.4f}")
                    print(f"       平均MSE: {model_df['mse'].mean():.4f} ± {model_df['mse'].std():.4f}")
                    print(f"       平均MAE: {model_df['mae'].mean():.4f} ± {model_df['mae'].std():.4f}")
                    print(
                        f"       平均Spearman: {model_df['spearman_corr'].mean():.4f} ± {model_df['spearman_corr'].std():.4f}")
                    print(
                        f"       平均Pearson: {model_df['pearson_corr'].mean():.4f} ± {model_df['pearson_corr'].std():.4f}")

                    # 计算显著相关比例
                    if 'spearman_significant' in model_df.columns:
                        sig_spearman = model_df['spearman_significant'].sum() / len(model_df)
                        print(f"       Spearman显著比例: {sig_spearman:.1%}")

                    if 'pearson_significant' in model_df.columns:
                        sig_pearson = model_df['pearson_significant'].sum() / len(model_df)
                        print(f"       Pearson显著比例: {sig_pearson:.1%}")

    # 总体模型比较
    print(f"\n{'=' * 80}")
    print("总体模型比较")
    print(f"{'=' * 80}")

    for model_type in results_df['model_type'].unique():
        model_df = results_df[results_df['model_type'] == model_type]
        if len(model_df) > 0:
            print(f"\n🔹 {model_type.upper()}:")
            print(f"   平均R²: {model_df['r2'].mean():.4f}")
            print(f"   平均Spearman: {model_df['spearman_corr'].mean():.4f}")
            print(f"   平均Pearson: {model_df['pearson_corr'].mean():.4f}")


# =============================================================================================
#  主函数
# =============================================================================================

def main():
    parser = argparse.ArgumentParser(description='植物物种机器学习回归模型训练')
    parser.add_argument('--species', type=str, default=None,
                        choices=['ara', 'zea', 'sol', 'sor'],
                        help='指定处理的物种（不指定则处理所有）')
    parser.add_argument('--tissue', type=str, default=None,
                        choices=['leaf', 'root'],
                        help='指定处理的组织（不指定则处理所有）')
    parser.add_argument('--cv_mode', type=str, default='chromosome_split',
                        choices=['chromosome_split', 'single_split', 'leave_one_chrom'],
                        help='交叉验证模式: chromosome_split(按染色体70/15/15), single_split(兼容旧参数，也按染色体划分) 或 leave_one_chrom(留一染色体法)')
    parser.add_argument('--use_linear_svm', action='store_true',
                        help='SVM使用linear核（速度更快）')
    parser.add_argument('--use_rbf_svm', action='store_true',
                        help='SVM使用rbf核（精度可能更高）')
    parser.add_argument('--test_size', type=float, default=0.15,
                        help='测试集比例 (默认0.15)')
    parser.add_argument('--val_size', type=float, default=0.15,
                        help='验证集比例 (默认0.15)')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 456, 1024],
                        help='随机种子列表，默认: 42 456 1024')
    parser.add_argument('--models', nargs='+',
                        choices=['random_forest', 'svm', 'ridge', 'lightgbm', 'xgboost'],
                        help='只运行指定的模型；默认运行全部五种')

    args = parser.parse_args()

    # 确定SVM核函数
    use_linear_svm = True
    if args.use_rbf_svm:
        use_linear_svm = False

    print("=" * 80)
    print("🌱 植物物种机器学习回归分析")
    print("=" * 80)

    models_list = ["随机森林", "SVM", "岭回归"]
    if LIGHTGBM_AVAILABLE:
        models_list.append("LightGBM")
    if XGBOOST_AVAILABLE:
        models_list.append("XGBoost")

    print(f"模型: {', '.join(models_list)}")
    print(f"SVM核函数: {'linear' if use_linear_svm else 'rbf'}")
    print(f"目标物种: {args.species if args.species else '所有植物物种'}")
    print(f"目标组织: {args.tissue if args.tissue else 'leaf + root'}")
    print(f"交叉验证模式: {args.cv_mode}")
    if args.cv_mode in ['single_split', 'chromosome_split']:
        print(
            f"数据划分: 训练 {1 - args.test_size - args.val_size:.0%} / 验证 {args.val_size:.0%} / 测试 {args.test_size:.0%}")
    label_source = os.environ.get('PLANT_EXPRESSION_SOURCE', 'original')
    label_method = ('外部预计算标签（EBI为log2组中位数TPM+1，番茄为逐样本log2后平均）'
                    if label_source == 'external' else '逐样本log2(TPM+1)后求平均')
    print(f"表达值预处理: {label_method}")
    print(f"染色体处理: 只处理核染色体")
    print(f"评估指标: MSE, MAE, R², Spearman相关系数, Pearson相关系数")
    print("=" * 80)

    all_seed_results = []
    all_seed_importance = []
    for seed in args.seeds:
        print(f"\n{'#' * 80}")
        print(f"🎲 开始 ML 训练 seed={seed}")
        print(f"{'#' * 80}")
        results_df, importance_df = run_regression_analysis(
            use_linear_svm=use_linear_svm,
            target_species=args.species,
            target_tissue=args.tissue,
            cv_mode=args.cv_mode,
            test_size=args.test_size,
            val_size=args.val_size,
            seed=seed,
            selected_models=args.models
        )
        if results_df is not None:
            all_seed_results.append(results_df)
        if importance_df is not None:
            all_seed_importance.append(importance_df)

    if all_seed_results:
        combined = pd.concat(all_seed_results, ignore_index=True)
        results_dir = os.environ.get('PLANT_ML_RESULTS_DIR', 'ml_results_plant')
        combined_path = os.path.join(results_dir, 'all_ml_results_three_seeds.csv')
        combined.to_csv(combined_path, index=False)
        if all_seed_importance:
            combined_importance = pd.concat(all_seed_importance, ignore_index=True)
            combined_importance.to_csv(os.path.join(results_dir, 'all_feature_importance_three_seeds.csv'), index=False)
        print(f"\n{'=' * 80}")
        print("✅ 三种子回归模型训练完成!")
        print(f"合并结果: {combined_path}")
        print("=" * 80)
    else:
        print(f"\n❌ 回归模型训练失败")



if __name__ == "__main__":
    main()

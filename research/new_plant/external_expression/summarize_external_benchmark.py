"""Summarize all plant models trained on the external TPM labels."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1] / "Results_ExternalTPM"
SPECIES = ("zea", "sol", "ara", "sor")
TISSUES = ("leaf", "root")
SEEDS = (42, 456, 1024)
MODELS = ("HGNT", "DeepCRE", "PlantCRE/Basenji2", "DeepCBA", "LightGBM",
          "XGBoost", "RandomForest", "SVM", "Ridge")
ML_NAMES = {"lightgbm": "LightGBM", "xgboost": "XGBoost",
            "random_forest": "RandomForest", "svm": "SVM", "ridge": "Ridge"}


def add(rows, model, species, tissue, seed, metrics, test_size):
    rows.append({
        "model": model, "species": species, "tissue": tissue, "seed": int(seed),
        "r2": float(metrics["r2"]), "pearson": float(metrics["pearson_corr"]),
        "spearman": float(metrics["spearman_corr"]), "test_size": int(test_size),
    })


def collect(root=ROOT, corrected_ml_dir=None, source="external", svm_rbf_dir=None):
    rows = []
    ml_file = (root / "ML" / "all_ml_results_three_seeds.csv" if source == "external"
               else root.parent / "ml_results_plant/all_ml_results_three_seeds.csv")
    ml = pd.read_csv(ml_file)
    if corrected_ml_dir is not None:
        ml = ml.loc[~ml.species.isin(("sol", "ara"))]
        replacement = [pd.read_csv(corrected_ml_dir / f"{source}_{species}" /
                                   "all_ml_results_three_seeds.csv")
                       for species in ("sol", "ara")]
        ml = pd.concat((ml, *replacement), ignore_index=True)
    if svm_rbf_dir is not None:
        ml = ml.loc[~((ml.species.isin(("sol", "ara"))) & (ml.model_type == "svm"))]
        rbf = [pd.read_csv(svm_rbf_dir / f"rbf_{source}_{species}" /
                           "all_ml_results_three_seeds.csv")
               for species in ("sol", "ara")]
        ml = pd.concat((ml, *rbf), ignore_index=True)
    for record in ml.to_dict("records"):
        add(rows, ML_NAMES[record["model_type"]], record["species"],
            record["tissue"], record["seed"], record, record["test_size"])
    for path in (root / "HGNT_Agro_GATv2_Dropout10").glob("*/*/seed_*/result.json"):
        record = json.loads(path.read_text())
        add(rows, "HGNT", record["species"], record["tissue"], record["seed"],
            record["metrics"], record["split"]["split_counts"]["test"])
    for model, folder in (("DeepCRE", "DeepCRE"), ("PlantCRE/Basenji2", "PlantCRE"),
                          ("DeepCBA", "DeepCBA")):
        for path in (root / folder).rglob("*test*metrics.json" if model != "DeepCBA" else "*test*json"):
            match = re.match(r"(zea|sol|ara|sor)_(leaf|root)_.*seed(42|456|1024)", path.name)
            if not match:
                continue
            species, tissue, seed = match.groups()
            record = json.loads(path.read_text())
            add(rows, model, species, tissue, seed, record, record["num_samples"])
    frame = pd.DataFrame(rows)
    if frame.duplicated(["model", "species", "tissue", "seed"]).any():
        raise ValueError("Duplicate model/species/tissue/seed results")
    expected = {(model, species, tissue, seed) for model in MODELS
                for species in SPECIES for tissue in TISSUES for seed in SEEDS}
    found = set(frame[["model", "species", "tissue", "seed"]].itertuples(index=False, name=None))
    if found != expected:
        raise ValueError(f"Missing results: {sorted(expected - found)}; unexpected: {sorted(found - expected)}")
    if not np.isfinite(frame[["r2", "pearson", "spearman"]].to_numpy()).all():
        raise ValueError("Nonfinite performance metric")
    return frame


def summary_table(frame):
    summary = frame.groupby(["species", "tissue", "model"], sort=False).agg(
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        pearson_mean=("pearson", "mean"), pearson_sd=("pearson", "std"),
        spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
        test_size_min=("test_size", "min"), test_size_max=("test_size", "max"),
    ).reset_index()
    return summary


def markdown(summary, corrected_ml=False, source="external", svm_rbf=False):
    title = "外部 TPM" if source == "external" else "DeepCRE 原始 TPM"
    lines = [f"# {title} 标签：植物模型结果", "",
             *([] if corrected_ml else [
                 "> 历史 ML 特征表未覆盖全部植物目标；跨模型比较请使用补全 ML 后的修正版汇总。", ""]),
             "四物种、叶/根、种子 42/456/1024。单元格为测试集均值 ± 样本标准差。",
             *( ["番茄、拟南芥修正版 SVM 使用 RBF 核，与历史实验一致；其余 ML 设置未改变。"]
                if svm_rbf else []),
             "最佳值按每个物种/组织/指标分别加粗。", ""]
    for species in SPECIES:
        for tissue in TISSUES:
            group = summary[(summary.species == species) & (summary.tissue == tissue)].set_index("model")
            best = {metric: group[f"{metric}_mean"].max()
                    for metric in ("r2", "pearson", "spearman")}
            lines.extend([f"## {species.upper()} / {tissue}", "",
                          "| 模型 | R² | Pearson | Spearman | 测试基因数范围 |",
                          "|---|---:|---:|---:|---:|"])
            for model in MODELS:
                record = group.loc[model]
                cells = []
                for metric in ("r2", "pearson", "spearman"):
                    value = f"{record[f'{metric}_mean']:.4f} ± {record[f'{metric}_sd']:.4f}"
                    if np.isclose(record[f"{metric}_mean"], best[metric], atol=1e-12):
                        value = f"**{value}**"
                    cells.append(value)
                nmin, nmax = int(record.test_size_min), int(record.test_size_max)
                size = str(nmin) if nmin == nmax else f"{nmin}–{nmax}"
                lines.append(f"| {model} | {' | '.join(cells)} | {size} |")
            lines.append("")
    lines.extend([
        "## 数据与解释边界", "",
        ("- EBI 六组标签为 `log2(分组中位数TPM + 1)`；番茄为三个对照样本逐一 `log2(TPM+1)` 后平均。"
         if source == "external" else
         "- 四植物均对每个样本先算 `log2(TPM+1)`，再按组织内样本平均。"),
        ("- 番茄仅 32,567/34,658 个旧目标基因与新研究的 ID 无歧义匹配；未匹配者不参与本版训练。"
         if source == "external" else
         "- 本版标签来自 DeepCRE 补充材料，不能视为独立于 DeepCRE 的新测序研究。"),
        ("- ML 已补齐历史缺失目标的基础特征；修正版 ML 与深度模型的测试基因 ID 已逐基因核对一致。"
         if corrected_ml else
         "- 历史 ML 特征表缺少少量基因，测试样本数略低于深度模型；应使用修正版汇总作跨模型对照。"),
        "- DeepCBA 使用已有 `all` 配对序列缓存，无 PPI 邻居基因使用自身序列；四个深度模型对应种子的染色体划分一致。",
        ("- 本表是**新外部标签任务**，不能与旧 DeepCRE 补充表标签上的指标做同任务性能升降判断。"
         if source == "external" else
         "- 本表是 DeepCRE 补充材料标签任务，不能与外部标签任务的指标直接解释为模型性能升降。"),
        "- 两套标签来源与选择边界见 `journal_materials/EXPRESSION_SOURCE_SELECTION_CN.md`。",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrected-ml-dir", type=Path)
    parser.add_argument("--svm-rbf-dir", type=Path)
    parser.add_argument("--source", choices=("external", "original"), default="external")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = ROOT if args.source == "external" else ROOT.parent / "Results_LabelMeanLog2"
    output_dir = args.output_dir or root
    frame = collect(root, args.corrected_ml_dir, args.source, args.svm_rbf_dir)
    summary = summary_table(frame)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "performance_by_seed.csv", index=False)
    summary.to_csv(output_dir / "performance_mean_std.csv", index=False)
    (output_dir / "PERFORMANCE_SUMMARY.md").write_text(
        markdown(summary, corrected_ml=args.corrected_ml_dir is not None,
                 source=args.source, svm_rbf=args.svm_rbf_dir is not None))
    print(f"{len(frame)} per-seed results; {len(summary)} model/tissue summaries")


if __name__ == "__main__":
    main()

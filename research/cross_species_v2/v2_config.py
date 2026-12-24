from pathlib import Path


V2_DIR = Path(__file__).resolve().parent
ALL_DIR = V2_DIR.parent
HUMAN_MOUSE_DIR = ALL_DIR / "human_mouse"
CRAYFISH_DIR = ALL_DIR / "crayfish"
PLANT_DIR = ALL_DIR / "plant"

LABEL_DIR = V2_DIR / "labels"
SPLIT_DIR = V2_DIR / "splits"
LEGACY_GRAPH_DIR = V2_DIR / "graphs"
GRAPH_DIR = V2_DIR / "network_sources" / "processed" / "graphs"
REPORT_DIR = V2_DIR / "reports"

NETWORK_RELATIONS = ("ppi", "tf")
COEXPRESSION_ENABLED = False

LABEL_FORMULA = "mean(log2(TPM+1))"
SPLIT_SEED = 42
TRAINING_SEEDS = (42, 456, 1024)

PLANT_TASKS = {
    "zea_leaf": PLANT_DIR / "tpm_counts/zea_counts.csv",
    "zea_root": PLANT_DIR / "tpm_counts/zea_root_counts.csv",
    "sol_leaf": PLANT_DIR / "tpm_counts/solanum_counts.csv",
    "sol_root": PLANT_DIR / "tpm_counts/solanum_root_counts.csv",
    "ara_leaf": PLANT_DIR / "tpm_counts/arabidopsis_counts.csv",
    "ara_root": PLANT_DIR / "tpm_counts/arabidopsis_root_counts.csv",
    "sor_leaf": PLANT_DIR / "tpm_counts/sbicolor_counts.csv",
    "sor_root": PLANT_DIR / "tpm_counts/sbicolor_root_counts.csv",
}

GTF_PATHS = {
    "human": HUMAN_MOUSE_DIR / "gencode.v49.primary_assembly.basic.annotation.gtf",
    "mouse": HUMAN_MOUSE_DIR / "gencode.vM38.primary_assembly.basic.annotation.gtf",
    "zea": PLANT_DIR / "gene_models/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.52.gtf",
    "sol": PLANT_DIR / "gene_models/Solanum_lycopersicum.SL3.0.52.gtf",
    "ara": PLANT_DIR / "gene_models/Arabidopsis_thaliana.TAIR10.52.gtf",
    "sor": PLANT_DIR / "gene_models/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.52.gtf",
}

MAX_AUTOSOME = {
    "human": 22,
    "mouse": 19,
    "zea": 10,
    "sol": 12,
    "ara": 5,
    "sor": 10,
    "crayfish": 94,
}

# Keep raw labels complete, but restrict graph-based expression tasks to
# biologically compatible gene types when a species-specific rule is defined.
GENE_BIOTYPE_FILTERS = {
    "human": {"protein_coding"},
}

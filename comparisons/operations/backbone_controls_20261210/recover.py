"""Locate the exact selected backbone/task/control in a copy of the original project."""
import argparse
import csv
import json
import math
from pathlib import Path

SEEDS = (42, 456, 1024)
MODES = ("sequence_only", "graph_no_edges", "randomized_graph", "ppi_only", "tf_only", "real_graph")
ANIMALS = ("human", "mouse", "zebrafish", "crayfish")
PLANTS = ("zea", "sol", "ara", "sor", "rice")
MODELS = {"DNABERT-2": "dnabert2", "GENA": "gena", "HyenaDNA": "hyenadna", "PlantCAD2": "plantcad2"}
def tasks():
    for sp in (*ANIMALS, *PLANTS):
        for suffix in (("a", "b") if sp != "rice" else ("a",)):
            for tissue in (("expression",) if sp in ANIMALS else ("leaf", "root")):
                task = f"{sp}_{suffix}" if sp in ANIMALS else f"{sp}_{tissue}_{suffix}"
                for model in ("dnabert2", "gena", "hyenadna" if sp in ANIMALS else "plantcad2"):
                    yield task, sp, tissue, suffix, model

def plant_head(sp):
    return {"zea": "plantcad2_appnp5_qv_ppi_only", "sol": "plantcad2_appnp5_qv_ppi_tf",
            "sor": "plantcad2_gcn2_qv_ppi_only", "ara": "plantcad2_gcn_qv"}[sp]

def old_dirs(sp, tissue, cohort, model, mode):
    j = Path("journal_materials")
    enc = Path("encoder_baselines")
    mode0 = {"real_graph":"hgnt"}.get(mode, mode)
    if sp == "zebrafish":
        root = Path("new_zebrafish/Results_Fish_Backbone_Graph") if cohort == "a" else j/"zebrafish_bgee_trial/results_backbones"
        return [root/model/{"real_graph":"gcn2_qv","graph_no_edges":"empty_graph"}.get(mode,mode)]
    if sp == "rice":
        root = Path("new_rice")
        base = root/"Results_Rice_PlantCAD2_GCN2_QV"/"gcn2_concat" if model=="plantcad2" else root/"Results_Rice_Universal_Graph"/model
        return [base/{"real_graph":"","graph_no_edges":"empty_graph"}.get(mode,mode)/tissue] if mode!="sequence_only" else []
    if sp in ANIMALS:
        if cohort == "a":
            names=[j/"animal_graph_evidence"/("controls_crayfish" if sp=="crayfish" else "controls_human_mouse"),
                   enc/("Results_Crayfish_Backbone_Comparison" if sp=="crayfish" else "Results_Backbone_Comparison_Zscore_FixedInit")]
        elif sp=="crayfish":
            names=[j/"crayfish_b/results/backbones"/model]
        else:
            names=[j/("human_hpa_trial" if sp=="human" else "mouse_alt_expression")/"results_backbones"]
        return [base/model/sp/tissue/mode0 for base in names]
    standard=(j/"plant_original_backbone_results" if cohort=="a" else enc/"Results_Backbone_Comparison_Zscore_FixedInit")
    if cohort=="a" or model!="plantcad2" or mode=="sequence_only":
        return [standard/model/sp/tissue/mode0]
    head=plant_head(sp)
    dirs={"zea":"Results_PlantCAD2_Extra_Operators","sol":"Results_PlantCAD2_Extra_Operators",
          "ara":"Results_PlantCAD2_Graph_Grid_Full","sor":"Results_PlantCAD2_PerSpecies_Relation"}
    selected=enc/dirs[sp]/head/sp/tissue
    if sp=="ara" and mode in ("ppi_only","tf_only"):
        return [enc/"Results_PlantCAD2_PerSpecies_Relation"/f"plantcad2_gcn_qv_{mode}"/sp/tissue/"hgnt"]
    if sp=="sor" and mode=="graph_no_edges":
        return [selected/mode0,enc/"Results_PlantCAD2_Selected_Empty_Graph"/head/sp/tissue/mode0]
    if sp=="sor" and mode=="tf_only":
        return [enc/dirs[sp]/head.replace("ppi_only","tf_only")/sp/tissue/"hgnt"]
    if sp in ("zea","sor") and mode=="ppi_only":
        return [selected/"hgnt"]
    if sp=="ara" and mode=="graph_no_edges":
        return [selected/mode0, enc/"Results_PlantCAD2_Selected_Empty_Graph"/"plantcad2_gcn_qv_ppi_tf"/sp/tissue/mode0]
    return [selected/mode0]

def metrics(r):
    obj=r.get("macro_metrics",r.get("metrics",{}))
    vals={k:float(obj[k] if k in obj else obj[k+"_corr"]) for k in ("r2","pearson","spearman")}
    if not all(map(math.isfinite,vals.values())): raise ValueError("Nonfinite archived metric")
    return vals

def recover(all_dir):
    out=[]
    for task,sp,tissue,cohort,model in tasks():
        for mode in MODES:
            if sp=="crayfish" and mode in ("ppi_only","tf_only"): continue
            for seed in SEEDS:
                for base in old_dirs(sp,tissue,cohort,model,mode):
                    path=all_dir/base/f"seed_{seed}"/"result.json"
                    if not path.is_file(): continue
                    r=json.loads(path.read_text())
                    if int(r["seed"])!=seed:raise ValueError(path)
                    for field,want in (("species",sp),("tissue",tissue)):
                        if field in r and r[field]!=want:raise ValueError((path,field,r[field],want))
                    out.append(dict(task=task,model=model,mode=mode,seed=seed,**metrics(r),source=str(path.relative_to(all_dir))))
                    break
    return out

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("all_dir",type=Path)
    args=parser.parse_args()
    print(json.dumps(recover(args.all_dir),ensure_ascii=True,allow_nan=False))

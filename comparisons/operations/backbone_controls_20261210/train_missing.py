"""Run one model/species/label cohort through its original training entry points."""
import argparse
import json
import os
import sys
from pathlib import Path
import torch
from recover import ANIMALS, metrics
from cohort_labels import labels as fingerprint

HERE=Path(__file__).resolve().parent
ALL=HERE.parents[1] / "all"
ENC=ALL/"encoder_baselines"
SEED_RANGE=(42,456,1024)
def base_args(output,cohort):
    return argparse.Namespace(output_dir=output,device="cuda",epochs=300,learning_rate=1e-4,weight_decay=1e-3,
                              dropout=.3,patience=15,lr_patience=5,min_lr=1e-6,feature_normalization="train_zscore",
                              plant_expression_source="original" if cohort=="a" else "external",
                              labels_file=None)
def atomic(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,allow_nan=False));temp.replace(path)
def train(sp,model,cohort,items):
    os.environ["PLANT_EXPRESSION_SOURCE"]="original" if cohort=="a" else "external"
    output=HERE/"runs"/sp/model/cohort
    output.mkdir(parents=True,exist_ok=True)
    args=base_args(output,cohort)
    torch.set_num_threads(4)
    sys.path.insert(0,str(ENC))
    from train_backbone_comparison import build_task,load_windows,train_run
    features=HERE/"features"
    reference_fingerprints=json.loads((HERE/"holdout_fingerprints.json").read_text())
    if not (features/model/sp/"archive_verified.json").is_file(): raise ValueError("Unverified cache")
    if sp in ("rice","zebrafish"):
        loc=ALL/("new_rice" if sp=="rice" else "new_zebrafish")
        sys.path.insert(0,str(loc))
        if sp=="rice":
            import train_rice_plantcad2_graph as mod
            args.extra_operator=None
            args.backbone=model
            args.variant="gcn2_concat" if model=="plantcad2" else "gcn2_qv"
            genes,reference=mod.load_inputs(loc/"prepared/embeddings/rice_agro_embeddings.pt")
        else:
            import train_fish_backbone_graph as mod
            raw=torch.load(loc/"prepared/embeddings/fish_nt_embeddings.pt",map_location="cpu",weights_only=False)
            genes=list(raw["gene_ids"]);reference=raw["x"]
            if cohort=="b":args.labels_file=ALL/"journal_materials/zebrafish_bgee_trial/candidate_labels.tsv"
        idx={g:i for i,g in enumerate(genes)}
        graph={"ppi":mod.load_graph(loc/"prepared/string700_gene_edges.tsv",idx,True),
               "tf":mod.load_graph(loc/"prepared"/("tflink_tf_target_edges.tsv" if sp=="zebrafish" else "plantregmap_tf_target_edges.tsv"),idx,False)}
        cache=load_windows(model,sp,genes,reference,features)
    else:
        task=None
        cache=None
    for seed in SEED_RANGE:
        jobs=[r for r in items if r["seed"]==seed]
        if not jobs:continue
        if sp not in ("rice","zebrafish"):
            task=build_task(sp,seed,output/"splits"/f"seed_{seed}")
            if sp in ("human","mouse") and cohort=="b":
                sys.path.insert(0,str(ALL/"journal_materials"))
                from run_alt_expression_backbones import apply_manifest
                apply_manifest(task,"human_hpa" if sp=="human" else "mouse_ebi",sp,seed)
            if cache is None:
                genes=list(task["genes"])
                cache=load_windows(model,sp,genes,task["reference"],features)
            elif genes!=list(task["genes"]):raise ValueError("Gene order changed between splits")
        for r in jobs:
            mode=r["mode"];tissue=r["tissue"]
            path=HERE/"scored"/r["task"]/model/mode/f"seed_{seed}.json"
            if path.exists():continue
            if sp=="zebrafish":
                cond={"graph_no_edges":"empty_graph","real_graph":"gcn2_qv"}.get(mode,mode)
                result=mod.train_one(model,cond,seed,genes,cache,graph,args)
                prediction=output/model/cond/f"seed_{seed}"/"test_predictions.tsv"
            elif sp=="rice":
                args.graph_mode={"graph_no_edges":"empty","real_graph":"real"}.get(mode,mode)
                result=mod.train_one(tissue,seed,genes,cache,graph,args)
                prefix=output if model=="plantcad2" else output/model
                if args.variant!="gcn2_qv":prefix=prefix/args.variant
                prediction=prefix/mode/tissue/f"seed_{seed}"/"test_predictions.csv"
            else:
                cond="hgnt" if mode=="real_graph" else mode
                factory=None
                cfg={"matched_task":r["task"],"matched_backbone":model}
                if model=="plantcad2" and cohort=="b":
                    if sp in ("zea","sol"):
                        from plantcad2_extra_operators import PlantCAD2ExtraOperator
                        def factory(width,_mode,dropout,model_seed):
                            return PlantCAD2ExtraOperator(width,"appnp5","qv",dropout,model_seed,task["graph"],len(genes))
                        cfg["matched_head"]="appnp5_qv"
                    elif sp in ("ara","sor"):
                        from run_plantcad2_graph_grid import PlantCAD2Variant
                        variant="gcn_qv" if sp=="ara" else "gcn2_qv"
                        def factory(width,_mode,dropout,model_seed):
                            return PlantCAD2Variant(width,"hgnt",dropout,model_seed,variant)
                        cfg["matched_head"]=variant
                result=train_run(args,model,sp,tissue,seed,cond,task,cache,model_factory=factory,experiment_config=cfg)
                prediction=output/model/sp/tissue/cond/f"seed_{seed}"/"test_predictions.csv"
            if result is None: raise ValueError(f"No training result for {r}")
            if int(result["seed"])!=seed: raise ValueError("Seed mismatch")
            scores=metrics(result)
            observed=fingerprint(prediction)
            expected=reference_fingerprints[f"{r['task']}/{seed}"]
            if observed!=expected:raise ValueError(("Holdout fingerprint differs",prediction,observed,expected))
            record=dict(task=r["task"],model=model,mode=mode,seed=seed,**scores,
                        source=str(prediction.with_name("result.json").relative_to(HERE)),epoch=result["best_epoch"])
            atomic(path,record)
            print("accepted",r["task"],model,mode,seed,scores["pearson"],flush=True)

if __name__=="__main__":
    sp,model,cohort=sys.argv[1:4]
    pending=json.loads((HERE/"pending.json").read_text())
    jobs=[r for r in pending if (r["species"],r["model"],r["cohort"])==(sp,model,cohort)]
    train(sp,model,cohort,jobs)

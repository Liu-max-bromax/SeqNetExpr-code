"""Restartable full-input gradients for one held-out crayfish A model per gene."""
import fcntl
import hashlib
import os
from pathlib import Path
import sys
import time
from review import ALL,JOB,ROOT,SUP,desc,sequences,status,table

def workers(device):
    import numpy as np
    import torch
    sys.path.insert(0,str(ROOT/"operations/coding_oof_20261207"))
    from analyze_folds import AuditAdapter,FrozenSequenceEncoder,encoder_config
    from check_derivative import verify
    from single_pass import single_pass
    shared = device == "cuda" and os.environ.get("CRAYFISH_SHARED_GPU") == "1"
    if shared:
        from resident_gpu import pause_point
    sys.path.insert(0,str(SUP))
    from targeted_adapter import UnifiedModelAdapter as Complement
    class ComplementAudit(Complement):
        _verify_predictions=AuditAdapter._verify_predictions
    torch.set_num_threads(4 if device=="cpu" else 2)
    torch.set_num_interop_threads(1)
    if device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.60)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        from cuda_precision import FullPrecisionGraph, compare_cpu_map
    meta=table(JOB/"cohort.csv");rows={r["gene"]:r for r in meta};dna=sequences(rows)
    retry=JOB/"cpu_retry";locks=JOB/"locks";locks.mkdir(exist_ok=True);retry.mkdir(exist_ok=True)
    # Load the original weights in fp32; casting a half-precision GPU load back
    # to float would retain the half-precision rounding.
    enc=FrozenSequenceEncoder(encoder_config("crayfish"),torch.device("cpu"),1)
    if device=="cuda":
        enc.device=torch.device("cuda")
        enc.model=enc.model.to(enc.device)
    enc.model.requires_grad_(False)
    n=0
    pilot_done=(JOB/f"pilot_{device}.json").is_file()
    for uid in sorted({int(r["uid"]) for r in meta}):
        mode,seed,_=desc(uid)
        dst=JOB/"gradients/crayfish"/str(uid);dst.mkdir(parents=True,exist_ok=True)
        order=sorted((r["gene"] for r in meta if int(r["uid"])==uid and not (dst/(r["gene"]+".json")).exists()),
                     key=lambda g:hashlib.sha256(("crayfish-A-attrib-v1:"+g).encode()).digest(),reverse=device=="cuda")
        if not order:continue
        status("worker_"+device,state="loading_model",uid=uid,pid=os.getpid(),written=n)
        ad=(AuditAdapter if uid<2000 else ComplementAudit)("crayfish",seed,JOB/"models"/mode,device).load()
        if device=="cuda":
            ad.model=FullPrecisionGraph(ad.model).eval()
            ad.baseline=ad.predict_all()
            assert torch.isfinite(ad.baseline).all()
            if not (JOB/"cuda_cpu_parity.json").is_file():
                compare_cpu_map(ad,enc,dna,dst,single_pass)
        ad.model.requires_grad_(False)
        for g in order:
            if shared:
                pause_point()
            done=dst/(g+".json")
            if done.exists() or (device=="cuda" and (retry/g).exists()):continue
            lane=hashlib.sha256(g.encode()).hexdigest()[:3]
            with (locks/lane).open("a") as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if done.exists():continue
                assert g in ad.old and abs(ad.old[g]-float(rows[g]["prediction"]))<1e-5
                start=time.monotonic();baseline=float(ad.baseline[ad.gene_index[g]])
                if abs(baseline-ad.old[g])>.01:
                    values=None;q=dict(status="checkpoint_excluded")
                else:
                    values,q=single_pass(ad,enc,g,dna[g])
                if values is not None and abs(baseline+q["drift"]-ad.old[g])>.01:
                    q["status"]="baseline_excluded";values=None
                if device=="cuda" and values is None:
                    (retry/g).touch();continue
                if values is not None:
                    if not pilot_done:
                        native=float(ad.predict_with_embedding(ad.gene_index[g],enc.encode([dna[g]])[0]))
                        assert abs(native-(baseline+q["drift"]))<.002,(g,native,baseline,q)
                        status("worker_"+device,state="checking_directional_derivative",uid=uid,gene=g,pid=os.getpid(),written=n)
                        proof=verify(ad,enc,g,dna[g],values)
                        status("pilot_fine_steps_"+device,**proof,native_prediction=native)
                        if not proof["numerical_pass"]:
                            if device=="cuda":
                                status("gpu_pilot_hold",state="cpu_continues",**proof)
                                return
                            raise ValueError(f"CPU numerical check failed: {proof}")
                        status("pilot_"+device,**proof,native_prediction=native,passed=True);pilot_done=True
                    tmp=dst/f"{g}.{os.getpid()}.tmp.npz"
                    np.savez_compressed(tmp,first_order_delta=values);tmp.replace(done.with_suffix(".npz"))
                status(str(done.relative_to(JOB).with_suffix("")),gene=g,species="crayfish",seed=seed,uid=uid,device=device,
                       precision="float32",saved=ad.old[g],model_reference=baseline,seconds=time.monotonic()-start,**q)
                n+=1
                if n<4 or n%10==0:status("worker_"+device,state="working",uid=uid,last_gene=g,last_status=q["status"],written=n,pid=os.getpid())
        del ad
    status("worker_"+device,state="pass_finished",written=n,pid=os.getpid())

if __name__=="__main__":
    workers(sys.argv[1])

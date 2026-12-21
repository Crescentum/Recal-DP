"""Stage 2C offline audit on frozen shared forks. All new comparisons are exploratory."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from hs_dp.models.forward_world_model import load_world_model
from recovery.gate2_manifold import (build_expert_bank, concordance, knn_distance,
                                     resolve_wm_path, save_json, spearman_corr)
from recovery.proposals import DIVERSE_SPECS, build_causal_fifo_proxy
from recovery.stage2_eval import (load_stage2_records, paired_comparison, score_pool_distances,
                                  select_from_scores, zscore)
from recovery.stage2b_protocol import digest, check_checkpoint

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "L2": "stage2b_validation/libero2_slip_1121460",
    "L3": "stage2b_validation/libero3_slip_1121461",
    "L4_impulse": "stage2b_validation/libero4_eef_impulse_1121462",
    "L4_slip": "stage2_validation/libero4_1121253",
    "L8": "stage2_validation/libero8_1121254",
    "ToolHang": "stage2_validation/tool_hang_1121252",
}
NAMES = [name for name, _ in DIVERSE_SPECS]
# Set before inspecting any 2C scores. Unit of margin is within-pool score SD.
MARGIN = 0.5
PENALTY = 0.25


def choose(distance, uncertainty):
    """Deployable rules. No labels, environment flags or future state inputs."""
    d, u = [np.asarray(x, dtype=float) for x in (distance, uncertainty)]
    if d.shape != (13,) or u.shape != d.shape or not np.isfinite([d,u]).all():
        raise ValueError("Expected 13 finite predicted distances and uncertainties")
    gain = -zscore(d)
    # Differential uncertainty relative to FIFO. It cannot turn a negative
    # unadjusted gain into permission to intervene.
    extra = np.maximum(0., zscore(u) - zscore(u)[12])
    adjusted = gain - PENALTY * extra
    return {"12": int(d[:12].argmin()),
            "13": select_from_scores(-d, True),
            "margin": select_from_scores(gain, True, MARGIN),
            "risk": select_from_scores(adjusted, True, MARGIN)}


@torch.no_grad()
def uncertainty(model, context, actions, device):
    x = torch.as_tensor(context,device=device,dtype=torch.float32)[None]
    v0,p0,v,p = torch.split(x,[model.exo_dim,model.prop_dim]*2,dim=1)
    args = [a.expand(13,-1) for a in (v0,v,p0,p)]
    _, lv, _, _ = model.forward_horizon(8,*args,torch.as_tensor(actions,device=device,dtype=torch.float32))
    # RMS of predicted feature noise in expert-bank coordinates.
    var = (lv.exp()+1e-3)*(model.d_exo_std_8/model.exo_std).square()
    return var.mean(dim=1).sqrt().cpu().numpy()


def factual(data, model, bank, device, k):
    target = data[f"div12_target{k}"]
    if len(target)!=12 or not np.isfinite(target).all():
        raise ValueError("Incomplete factual feature set; do not change the choice set")
    n=model.exo_dim
    origin = data["context"][n+model.prop_dim:]
    state = origin + target*data[f"scale{k}"]
    query=(torch.as_tensor(state[:,:n],device=device,dtype=torch.float32)-model.exo_mean)/model.exo_std
    return knn_distance(query,bank["exo"],k_nn=5)


def record(row, models, bank, device):
    base = row["baseline"]
    r = {"seed":row["seed"],"mode":row["mode"],"fifo":base,"fork":row["intervention"] is not None}
    if not r["fork"]:
        return r
    d=row["data"]
    if [x["name"] for x in row["div12_candidates"]]!=NAMES:
        raise ValueError("Candidate names changed")
    m = models["clean"]
    a = d["div12_actions"]
    if not np.array_equal(a[:2],d["dp12_actions"][:2]):
        raise ValueError("Shared DP actions changed")
    proxy=build_causal_fifo_proxy(d["pending"],row["queue"],d["dp12_actions"][0])
    actions=np.concatenate([a,proxy[None]],axis=0)
    choices, distances, uncert = {}, {}, {}
    for name, model in models.items():
        pred=score_pool_distances(model,bank,d["context"],actions,device,k_nn=5)
        u=uncertainty(model,d["context"],actions,device)
        for rule, idx in choose(pred[8]["exo"],u).items():
            choices[name+"_"+rule]=int(idx)
        choices[name+"_4"]=int(pred[4]["exo"][:12].argmin())
        uncert[name]=u.tolist()
        distances[name]=pred[8]["exo"].tolist()
    # Retrospective diagnostics below. Never included in the online rules above.
    for k in (4,8):
        f=factual(d,m,bank,device,k)
        choices[f"real_{k}"]=int(f.argmin())
        distances[f"real_{k}"]=f.tolist()
    y=row["y_div12"].tolist()
    r.update(queue=row["queue"], override=row.get("override_remaining",0),
             intervention=row["intervention"], y=y, dp=row["y_dp12"].tolist(),
             distances=distances, uncertainty=uncert, choices=choices)
    return r


def outcomes(rows):
    b=np.array([r["fifo"] for r in rows],dtype=int)
    # Non-triggered episodes continue the exact original policy in every method.
    out={"fifo":b}
    names=[f"{m}_{s}" for m in ("clean","ood") for s in ("12","13","4","margin","risk")]
    for name in names+["real_4","real_8","oracle12","oracle13","dp_oracle13"]+NAMES:
        out[name]=b.copy()
    for i,r in enumerate(rows):
        if not r["fork"]:
            continue
        labels=r["y"]+[r["fifo"]]
        for j,name in enumerate(NAMES):
            out[name][i]=labels[j]
        for name,idx in r["choices"].items():
            out[name][i]=labels[idx]
        out["oracle12"][i]=max(labels[:12])
        out["oracle13"][i]=max(labels)
        out["dp_oracle13"][i]=max(r["dp"]+[r["fifo"]])
    return out


def summarize(rows):
    if not rows:
        raise ValueError("Empty cohort")
    forks=[r for r in rows if r["fork"]]
    mixed=[r for r in forks if min(r["y"])!=max(r["y"])]
    y=outcomes(rows)
    b=y["fifo"]
    room=int(y["oracle13"].sum()-b.sum())
    report={"n":len(rows),"forks":len(forks),"mixed12":len(mixed),
            "queue_partial":sum(0<r["queue"]<8 for r in forks),
            "override_forks":sum(r["override"]>0 for r in forks),
            "eligible_rescues":room,"methods":{},"paired":{},"diagnostics":{}}
    for key,v in y.items():
        z=paired_comparison(v,b)
        report["methods"][key]=dict(successes=int(v.sum()),vs_fifo=z,
            rescue_fraction=round(z["wins_losses"][0]/room,5) if room and key!="dp_oracle13" else None,
            net_utilization=round(float(v.sum()-b.sum())/room,5) if room and key!="dp_oracle13" else None)
    for a,ref in [("real_8","ood_12"),("real_8","clean_12"),("real_4","real_8"),
                  ("oracle12","real_8"),("oracle13","dp_oracle13"),
                  ("ood_13","clean_13"),("ood_margin","ood_13"),("ood_risk","ood_13"),
                  ("ood_risk","prim_reverse_cmd"),("ood_13","prim_reverse_cmd")]:
        report["paired"][a+"_vs_"+ref]=paired_comparison(y[a],y[ref])
    for key in ["real_8","clean","ood"]:
        acc=[concordance(np.array(r["y"]),-np.array(r["distances"][key][:12])) for r in mixed]
        rho=[spearman_corr(np.array(r["distances"][key][:12]),np.array(r["distances"]["real_8"])) for r in forks]
        rho=[v for v in rho if v is not None and np.isfinite(v)]
        report["diagnostics"][key]=dict(pair_acc12=float(np.mean(acc)) if acc else None,
            rho_vs_real8=float(np.mean(rho)) if rho else None)
    for key in ("ood_13","ood_margin","ood_risk"):
        report["methods"][key]["fifo_chosen"]=sum(r["choices"][key]==12 for r in forks)
        report["methods"][key]["lost_seeds"]=[r["seed"] for r,u,v in zip(rows,b,y[key]) if u>v]
        report["methods"][key]["rescued_seeds"]=[r["seed"] for r,u,v in zip(rows,b,y[key]) if u<v]
    for a,ref in [("clean_13","ood_13"),("real_8","ood_12")]:
        report["paired"][a+"_vs_"+ref]=dict(paired_comparison(y[a],y[ref]),
             won_seeds=[r["seed"] for r,u,v in zip(rows,y[a],y[ref]) if u>v],
             lost_seeds=[r["seed"] for r,u,v in zip(rows,y[a],y[ref]) if u<v])
    return report


def check_reproduction(source,mode,report):
    tab=source["conditions"][mode]["primary_rule_exo_k8_table"]
    for wm,suffix in [("clean","Div12_FIFO_CleanWM_13way"),("ood","Div12_FIFO_OODWM_13way")]:
        ref=next(r for r in tab if r["method"].endswith(suffix))
        got=report["methods"][wm+"_13"]
        if (ref["successes"],ref["wins_losses_vs_B0"])!=(got["successes"],got["vs_fifo"]["wins_losses"]):
            raise ValueError(f"Reproduction mismatch: {mode}/{wm} {got} vs {ref}")


def evaluate(label, directory, output, device):
    cfg,rows=load_stage2_records(directory)
    source=json.loads((directory/"stage2_eval_report.json").read_text())
    if not source["complete"] or source["config"]!=cfg:
        raise ValueError("Incomplete or inconsistent baseline report")
    task=cfg["task"]
    ckpts={"clean":resolve_wm_path(task,None),"ood":ROOT/f"checkpoints/world_model_{task}_ood_pilot/best.pt"}
    models={}
    for wm,path in ckpts.items():
        models[wm],meta=load_world_model(str(path),device)
        if wm=="ood":
            check_checkpoint(cfg,meta,ROOT)
        if source.get(wm+"_sha256",digest(path))!=digest(path):
            raise ValueError(f"Changed weights: {path}")
    bank=build_expert_bank(task,models["clean"],device)
    recs=[record(r,models,bank,device) for r in rows]
    save_json(output/(label+"_rows.json"),recs)
    report={"source":str(directory),"weights":{k:digest(p) for k,p in ckpts.items()},
            "cohorts":{}}
    folds={"primary":(25,40),"secondary":(41,49),"extended":(25,49)} if label=="L4_impulse" else {"primary":(cfg["start"],cfg["start"]+cfg["n"]-1)}
    for name,(lo,hi) in folds.items():
        cohort={}
        for mode in cfg["modes"]:
            subset=[r for r in recs if r["mode"]==mode and lo<=r["seed"]<=hi]
            if len(subset)!=hi-lo+1:
                raise ValueError(f"Wrong cohort {name}")
            metrics=summarize(subset)
            if name=="extended" or len(folds)==1:
                check_reproduction(source,mode,metrics)
            else:
                check_reproduction(source["strata"][f"{name}_{lo}_{hi}"],mode,metrics)
            cohort[mode]=metrics
            print(label,name,mode,len(subset),
                  {k:metrics["methods"][k]["successes"] for k in
                   ("fifo","clean_12","ood_12","real_8","oracle12","ood_13",
                    "ood_margin","ood_risk","prim_reverse_cmd")},flush=True)
        report["cohorts"][name]=cohort
    return report,recs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    device=torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    reports={}
    cross=[]
    for label,run in RUNS.items():
        report,rows=evaluate(label,ROOT/"results"/run,args.output,device)
        reports[label]=report
        save_json(args.output/(label+".json"),report)
        if label in ("L2","L3"):
            cross.extend(dict(r,seed=f"{label}-{r['seed']}") for r in rows)
    save_json(args.output/"summary.json",dict(
        analysis="exploratory_offline_v1", source_sha256=digest(__file__),
        constants=dict(margin=MARGIN,uncertainty_penalty=PENALTY),
        policy="Predicted 13-way scores use a causal FIFO proxy. Real-state 12-way scores and oracles are diagnostic only.",
        datasets=reports, cross_task={mode:summarize([r for r in cross if r["mode"]==mode])
                                      for mode in ("clean","slip")}))
    print("STAGE 2C OFFLINE COMPLETE",flush=True)


if __name__=="__main__":
    main()


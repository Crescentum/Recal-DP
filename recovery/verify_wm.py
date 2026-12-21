"""Re-evaluate frozen WM predictions with true and counterfactual action inputs."""
from pathlib import Path
import argparse
import numpy as np
import torch
from recovery.analyze import load, save, H
from hs_dp.models.forward_world_model import load_world_model


@torch.no_grad()
def evaluate(root, partial, device='cuda:0'):
    cfg, rows = load(root, partial)
    task = cfg["task"]
    name = ("tool_hang_ph" if task == "tool_hang"
            else f"libero_10_task{task[-1]}_stage_dp")
    path = Path(__file__).resolve().parents[1]/f"checkpoints/world_model_{name}_seed42/best.pt"
    model, _ = load_world_model(str(path), torch.device(device))
    torch.backends.cuda.matmul.allow_tf32 = False
    stats = {}
    for mode in cfg["modes"]:
        group = [r["data"] for r in rows if r["mode"]==mode and "data" in r]
        if not group:
            continue
        ctx = torch.tensor(np.stack([d["context"] for d in group]), device=device)
        v0,p0,v,p = torch.split(ctx, [model.exo_dim,model.prop_dim]*2, dim=1)
        inputs = [t.repeat_interleave(8,0) for t in (v0,v,p0,p)]
        acts = torch.tensor(np.stack([d["actions"] for d in group]),device=device)
        stats[mode] = {}
        for k in H:
            def run(a):
                mu,_,prop,_ = model.forward_horizon(k,*inputs,a.flatten(0,1)[:,:k])
                return torch.cat([mu,prop],1).reshape(len(group),8,-1)
            factual = run(acts)
            swap = run(torch.roll(acts,1,1))
            avg = run(acts.mean(dim=1,keepdim=True).expand_as(acts))
            stored = torch.tensor(np.stack([d[f"mu{k}"] for d in group]), device=device)
            gold = torch.tensor(np.stack([d[f"target{k}"] for d in group]), device=device)
            if not torch.isfinite(factual).all():
                raise ValueError("Invalid WM output")
            drift = float((stored-factual).abs().max())
            if not torch.allclose(factual,stored,rtol=2e-4,atol=2e-4):
                raise ValueError(f"Recomputed WM differs from stored output, max diff {drift}")
            def mse(pred):
                e = (gold-pred).square().mean(-1)
                return float(e.nanmean()) if e.isfinite().any() else None
            stats[mode][str(k)] = dict(states=len(group), max_diff=drift, factual=mse(factual),
                mean_action=mse(avg), shifted=mse(swap), action_response=float((swap-factual).square().mean()))
    save(root/("wm_preview.json" if partial else "wm_ablation.json"),stats)
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--device",choices=["cpu","cuda:0"],default="cuda:0")
    args=parser.parse_args()
    evaluate(args.root,args.partial,args.device)

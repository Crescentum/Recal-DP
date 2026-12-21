"""C2: inspect identical-budget dynamics pairs and their held-out metrics."""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .c1 import ROOT, RUNS, read, check, pair
else:
    from c1 import ROOT, RUNS, read, check, pair


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(task, report, pair_dir):
    r=read(report)
    cfg=r["config"]
    p=read(pair_dir/"pair.json")
    check(r["complete"] and r["analysis"]=="matched_fixed_epoch",report)
    check(p["task"]==cfg["task"]==task and cfg["trigger"]=="falling_edge" and
          (cfg["start"],cfg["n"],cfg["modes"])==(25,25,["slip","clean"]),task)
    check(p["selection"]=="fixed_final" and p["epoch"]==80 and p["updates"]>0,p)
    check(len(p["init_sha256"])==64,"Missing initialization digest")
    cache=ROOT/f"results/gate_tests/gate3_ood_wm_{task}/post_slip_rollouts_v2.npz"
    check(p["source_sha256"]==sha(cache),"Training cache changed")
    ids=r["ood_development_ids"]
    check(0<len(ids)<=20 and len(set(ids))==len(ids) and all(0<=i<25 for i in ids),ids)
    for arm in ("clean","ood"):
        weight=pair_dir/(arm+".pt")
        check(p["weights"][arm]==r[arm+"_sha256"],"Checkpoint/report mismatch")
        if weight.is_file():
            check(sha(weight)==p["weights"][arm],weight)
    result=dict(updates=p["updates"],training_and_validation_ids=ids)
    for mode in ("slip","clean"):
        c=r["conditions"][mode]
        check(c["n_episodes"]==25,mode)
        t={a["method"]:a["successes"] for a in c["primary_rule_exo_k8_table"]}
        cw=t["A1_Div12_FIFO_CleanWM_13way"]
        ow=t["Ours_Primary_Div12_FIFO_OODWM_13way"]
        w,l=c["key_paired_ablations"]["ours_vs_A1_clean_wm_ood_calibration"]["wins_losses"]
        check(w-l==ow-cw and w+l<=25,"Invalid paired differences")
        result[mode]=dict(fifo=t["B0_Vanilla_DP"],clean_wm=cw,ood_wm=ow,paired=pair(w,l,25),
            metrics={m:{k:c["wm_diagnostics"][m][k] for k in
                        ("pair_acc_div12_12way","div12_k8_factual_mse","spearman_div12_exo8")}
                     for m in ("clean_wm","ood_wm")})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun",type=Path,help="Isolated output of run.sh c2")
    args=parser.parse_args()
    out={}
    for i in (2,3):
        task=f"libero{i}"
        d=args.rerun/task if args.rerun else ROOT/"results"/RUNS[f"L{i}"]
        p=d/"pair" if args.rerun else ROOT/"checkpoints/stage2b_matched_1123329"/task
        out[task]=verify(task,d/"stage2_matched_eval_report.json",p)
    w,l=[sum(t["slip"]["paired"][k] for t in out.values()) for k in ("wins","losses")]
    out["pooled_slip"]=pair(w,l,50)
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()

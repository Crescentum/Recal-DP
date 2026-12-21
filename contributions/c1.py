"""C1: paired candidate coverage. Standard library only; run from any directory."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "L2": "stage2b_validation/libero2_slip_1121460",
    "L3": "stage2b_validation/libero3_slip_1121461",
    "L4_impulse": "stage2b_validation/libero4_eef_impulse_1121462",
    "L4_slip": "stage2_validation/libero4_1121253",
    "L8": "stage2_validation/libero8_1121254",
    "ToolHang": "stage2_validation/tool_hang_1121252",
}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def check(ok, message):
    if not ok:
        raise ValueError(str(message))


def pair(w, l, n):
    k = w + l
    p = min(1., 2 * sum(math.comb(k, i) for i in range(min(w,l)+1)) / (2**k))
    return dict(wins=w, losses=l, delta_pp=round(100*(w-l)/n, 3), exact_p=round(p, 6))


def candidates(r, cfg):
    base = int(r["continued"]["success"])
    if r["intervention"] is None:
        return (base,) * 4
    dp, div = r["dp12_candidates"], r["div12_candidates"]
    check(r["verified"] and len(dp)==len(div)==12, "Unverified or incomplete fork")
    check([c["name"] for c in div]==cfg["diverse_names"], "Candidate order changed")
    for i in (0,1):
        check(div[i]["shared_with"]==f"dp12_{i}" and
              dp[i]["success"]==div[i]["success"], "Unpaired shared draws")
    reverse = next(c for c in div if c["name"]=="prim_reverse_cmd")
    return (base, max(base,int(any(c["success"] for c in dp))),
            max(base,int(any(c["success"] for c in div))), int(reverse["success"]))


def rows(directory, mode, primary=True):
    cfg = read(directory / "config.json")
    mode = cfg["modes"][0] if mode=="perturbed" else mode
    check(mode in cfg["modes"], mode)
    for i in range(cfg["start"],cfg["start"]+cfg["n"]):
        if primary and cfg["task"]=="libero4" and cfg.get("cross_perturbation") and not 25<=i<=40:
            continue
        r = read(directory/f"{i}_{mode}.json")
        check((r["task"],r["mode"],r["seed"])==(cfg["task"],mode,i), i)
        yield candidates(r, cfg)


def summarize(vectors):
    check(len(vectors)>0, "Empty cohort")
    n=len(vectors)
    fifo,dp,div,reverse=map(sum,zip(*vectors))
    w=sum(b>a for _,a,b,_ in vectors)
    l=sum(a>b for _,a,b,_ in vectors)
    return dict(n=n, fifo=fifo, dp12_oracle_fifo=dp, diverse12_oracle_fifo=div,
                reverse_exploratory=reverse, diverse_vs_dp=pair(w,l,n))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,help="Evaluate an alternate Stage 2/2B collection")
    parser.add_argument("--mode",choices=["perturbed","clean"],default="perturbed")
    args=parser.parse_args()
    if args.run:
        result=summarize(list(rows(args.run,args.mode)))
    else:
        groups={name:list(rows(ROOT/"results"/path,args.mode)) for name,path in RUNS.items()}
        result={name:summarize(group) for name,group in groups.items()}
        result["L2_L3"]=summarize(groups["L2"]+groups["L3"])
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

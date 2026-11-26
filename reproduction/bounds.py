"""Bound the minimum channel gap over the two-parameter response family."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

RUN = Path(__file__).resolve().parents[1] / "results70"
COMPETITORS = ("A1g", "A2g", "B2g")


def design_constraints(bins, cuts, error, q_error=0.05):
    # Each row represents row[:2] @ theta <= row[2]. Ratio centers are prospective.
    q = np.array(bins["Q"]["weights"])
    rows = [(*q, q_error), (*-q, q_error)]
    for name in cuts:
        m = np.array(bins[name]["weights"])
        rows.extend([(*(m-(1+error)*q), error), (*(-m+(1-error)*q), error)])
    return rows


def triangle_lines(x):
    a = np.linalg.inv(np.column_stack((x,np.ones(3))))
    # Barycentric coordinates must be nonnegative.
    return [(-v[0],-v[1],v[2]) for v in a.T]


def vertices(rows):
    A = np.asarray(rows)[:,:2]
    b = np.asarray(rows)[:,2]
    points=[]
    for i,j in combinations(range(len(b)),2):
        plane=A[[i,j]]
        if abs(np.linalg.det(plane))<1e-14:
            continue
        trial=np.linalg.solve(plane,b[[i,j]])
        if np.all(A@trial<=b+1e-10):
            points.append(trial)
    return points


class GapBounds:
    def __init__(self,nodes):
        self.x=np.array([n["theta"] for n in nodes])
        self.values={}
        self.supports={}
        for name in ("B1g",*COMPETITORS):
            vals=np.array([n["sectors"][name]["lambda"] for n in nodes])
            slopes=np.array([n["sectors"][name]["slopes"] for n in nodes])
            self.values[name]=vals
            self.supports[name]=np.column_stack((slopes, vals-(slopes*self.x).sum(axis=1)))
        # Origin followed by nodes on the boundary in counterclockwise order.
        self.triangles=[[0,i,1+i%(len(nodes)-1)] for i in range(1,len(nodes))]

    def worst(self,common):
        lower, upper = np.inf,np.inf
        low_witness = high_witness = None
        for inds in self.triangles:
            x=self.x[inds]
            rows=common+triangle_lines(x)
            pts=vertices(rows)
            if not pts:
                continue
            # Chords are upper planes for convex sector maxima.
            linear=np.column_stack((x,np.ones(3)))
            for c in COMPETITORS:
                chord=np.linalg.solve(linear,self.values[c][inds])
                # Max of trial Rayleigh planes for d, minus one rival chord.
                planes=self.supports["B1g"]-chord
                inequalities=[(a,b,0) for a,b,_ in rows]+[(a,b,-1) for a,b,_ in planes]
                rhs=[v[2] for v in rows]+[-v[2] for v in planes]
                lp=linprog([0,0,1],A_ub=inequalities,b_ub=rhs,bounds=[(None,None)]*3,method="highs")
                if not lp.success:
                    raise RuntimeError(lp.message)
                if lp.fun<lower:
                    lower=lp.fun
                    low_witness=[c,*lp.x[:2]]
                # For any allowed point an upper bound there is an upper bound on inf gamma.
                dchord=np.linalg.solve(linear,self.values["B1g"][inds])
                for point in pts:
                    v=np.r_[point,1]
                    score=float(dchord@v-max(self.supports[c]@v))
                    if score<upper:
                        upper=score
                        high_witness=[c,*point]
        return {"lower":float(lower),"upper":float(upper),"lower_witness":low_witness,"upper_witness":high_witness}


def main():
    data=json.loads((RUN/"kernels.json").read_text())
    engine=GapBounds(data["nodes"])
    central=data["nodes"][0]["sectors"]
    gap=central["B1g"]["lambda"]-max(central[k]["lambda"] for k in COMPETITORS)
    out={"central_gap":gap,"illustrative_target":gap*2/3,"designs":{}}
    for label in ("bins","bins_broad"):
        bins=data[label]
        scenarios={}
        for names in [[],["axis"],["diagonal"],["axis","diagonal"]]:
            key="+".join(names) or "Q_only"
            scenarios[key]={}
            for e in ([0.05] if not names else [0,0.05,0.10,0.20]):
                scenarios[key][str(e)]=engine.worst(design_constraints(bins,names,e))
            if names:
                target=out["illustrative_target"]
                if engine.worst(design_constraints(bins,names,0))["lower"]>=target:
                    lo,hi=0.,1.
                    for _ in range(16):
                        mid=(lo+hi)/2
                        if engine.worst(design_constraints(bins,names,mid))["lower"]>=target:
                            lo=mid
                        else:
                            hi=mid
                    scenarios[key]["sufficient_error_for_target"]=lo
                else:
                    scenarios[key]["sufficient_error_for_target"]=None
        scenarios["Q_exact_bin"]=engine.worst(design_constraints(bins,[],0,q_error=0))
        scenarios["Q_only_0.1_percent"]=engine.worst(design_constraints(bins,[],0,q_error=0.001))
        out["designs"][label]=scenarios
    (RUN/"designs.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")
    q_only = out["designs"]["bins"]["Q_only"]["0.05"]
    print(f"Baseline gap: {gap:.8f}")
    print(f"Q-only worst gap (lower, upper): {q_only['lower']:.8f}, {q_only['upper']:.8f}")
    for key,entries in out["designs"]["bins"].items():
        print(key,entries.get("0.1",entries.get("0.05",entries)),entries.get("sufficient_error_for_target"))


if __name__=="__main__":
    main()

"""Native four-sector eigenvalues for two smooth changes in measured spin spectral weight."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.fft import rfftn, irfftn
from scipy.sparse.linalg import LinearOperator, eigsh
from threadpoolctl import threadpool_limits

import channels70 as ch
import reproduce70 as rec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = ROOT / "results70"

REGIONS = ("Q", "axis", "diagonal")
NODES = [(0,0), (-1,-1), (0,-1), (1,-1), (1,0), (1,1), (0,1), (-1,1), (-1,0)]
WORKERS = 4


def angular_templates(x, y, radius):
    square = x*x + y*y
    t = square / radius**2
    envelope = t*t*np.exp(2*(1-t))
    # cos^2(2 phi) gives an axis maximum and vanishes on diagonals.
    axis_weight = np.divide((x*x-y*y)**2, square**2,
                            out=np.zeros_like(square), where=square>0)
    return envelope*axis_weight, envelope*(1-axis_weight)


def bin_weights(q, omega, y0, templates, radius, width):
    # Use one quadrant near Q with wraparound for bins that cross the BZ boundary.
    centers = [(0.5,0.5), (0.5-radius,0.5), (0.5-radius/np.sqrt(2),)*2]
    # Periodic endpoints on the author grid share one physical point.
    q = q[:-1]
    mats = [m[:-1,:-1] for m in templates]
    spectrum = y0[:-1,:-1]
    lo, hi = 0.051, 0.057
    energies = np.r_[lo, omega[(omega>lo) & (omega<hi)], hi]
    grid = np.zeros(spectrum.shape[:2])
    for left,right in zip(energies[:-1],energies[1:]):
        vals = []
        for e in (left,right):
            j = np.searchsorted(omega,e,side="right")-1
            w = (e-omega[j])/(omega[j+1]-omega[j])
            vals.append((1-w)*spectrum[...,j] + w*spectrum[...,j+1])
        grid += (right-left)*(vals[0]+vals[1])/2
    out = {}
    step = q[1]-q[0]
    for name,(cx,cy) in zip(REGIONS,centers):
        def overlap(c):
            dist = np.abs((q-c+0.5)%1-0.5)
            return np.clip((width+step)/2-dist,0,min(width,step))
        area = overlap(cx)[:,None]*overlap(cy)[None,:]
        base = area*grid
        out[name] = {"center_rlu":[cx,cy],
                     "mean_response":float(base.sum()/area.sum()/(hi-lo)),
                     "weights":[float((base*m).sum()/base.sum()) for m in mats]}
    return out


def symbol(chi):
    spec = rfftn(np.fft.ifftshift(chi),workers=WORKERS)
    return spec.real*(-1.5*rec.U**2*ch.KBT/chi.shape[0]**2)


def solve(P, chi, templates, radius):
    syms = [symbol(chi)] + [symbol(chi*m[...,None]) for m in templates]
    sqrtp = np.sqrt(P)
    bases = {name:ch.OrbitBasis(P.shape,name,None,False) for name in ch.CHARACTERS}
    rng = np.random.default_rng(7311)
    starts = {k:rng.normal(size=b.size) for k,b in bases.items()}
    records = []
    for ta,td in NODES:
        mult = syms[0] + ta*syms[1] + td*syms[2]
        blocks = {}
        for name,basis in bases.items():
            def apply(v):
                x = sqrtp * basis.expand(v)
                ft = rfftn(x,workers=WORKERS,overwrite_x=True)
                y = irfftn(ft*mult,s=P.shape,workers=WORKERS,overwrite_x=True)
                return basis.compress(sqrtp*y)
            op = LinearOperator((basis.size,basis.size),matvec=apply,dtype=np.float64)
            ev,vec=eigsh(op,k=1,which="LA",v0=starts[name],tol=1e-7,ncv=16)
            v=vec[:,0]
            if (ta,td)==(0,0):
                starts[name]=v + 1e-4*rng.normal(size=basis.size)/np.sqrt(basis.size)
            x=sqrtp*basis.expand(v)
            ft=rfftn(x,workers=WORKERS)
            gradients=[float(np.vdot(x,irfftn(ft*m,s=P.shape,workers=WORKERS))) for m in syms[1:]]
            blocks[name]={"lambda":float(ev[0]), "slopes":gradients,
                          "residual":float(np.linalg.norm(apply(v)-ev[0]*v))}
        records.append({"theta":[ta,td],"sectors":blocks})
        (RUN/"cache"/f"nodes-{radius}.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
        print(radius,(ta,td),{k:round(v["lambda"],6) for k,v in blocks.items()},flush=True)
    return records


def main():
    raw=ROOT/"data70"
    quad,meta=rec.quadrant_spectra(raw,65)
    reference=json.loads((HERE/"reference.json").read_text(encoding="utf-8"))
    if meta["file_sha256"]!=reference["file_sha256"]:
        raise ValueError("Raw scans differ from archived hashes")
    P,chi,_=rec.construct(quad)
    bare_file=RUN/"cache/chi0_70.npz"
    with np.load(bare_file) as f:
        zr,omega,q=f["chi0"],f["omega_eV"],f["q_radian"]/(2*np.pi)
    fq=-(np.cos(2*np.pi*q)[:,None]+np.cos(2*np.pi*q)[None,:])/2
    y0=(zr/(1-rec.U*fq[...,None]*zr)).imag
    delta=0.5-abs(q)
    x,y=np.meshgrid(delta,delta,indexing="ij")
    radius=0.125
    tpl=angular_templates(x,y,radius)
    (RUN/"cache").mkdir(exist_ok=True)
    result={"radius_rlu":radius,"energy_bin_meV":[51,57],"q_bin_width_rlu":1/32,
            "inputs":str(raw.relative_to(ROOT)),"sha256_chi0_npz":hashlib.sha256(bare_file.read_bytes()).hexdigest(),
            "bins":bin_weights(q,omega,y0,tpl,radius,1/32),
            "bins_broad":bin_weights(q,omega,y0,tpl,radius,1/16),
            "nodes":solve(P,chi,tpl,radius)}
    expected=reference["native_top"]
    err=max(abs(v["lambda"]-expected[name]) for name,v in result["nodes"][0]["sectors"].items())
    if err>1e-7:
        raise ValueError("Central kernel does not reproduce native baseline")
    result["central_max_discrepancy"]=err
    (RUN/"kernels.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()

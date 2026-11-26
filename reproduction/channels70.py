"""Even-frequency singlet irreps of the public OP80 70 K circular-FFT kernel.

Input: centered arrays P.npy and chiM.npy from reproduce70.py. Frequencies of
P are (j + 1/2)*2*pi*kBT for centered integer j; chiM contains bosonic j.
Results from grids coarsened here are post-reconstruction sensitivity checks.

Run reproduce70.py with --sensitivity to create CACHE and its subdirectories.
From the directory containing both scripts:
  python channels70.py CACHE channels70.json --strides 2 1 --cutoffs 0 1
  python channels70.py CACHE channels70.json --append --wrap-endpoint
  python channels70.py CACHE/quad33 channels70.json --append
  python channels70.py CACHE/edge-repeat channels70.json --append
  python channels70.py CACHE/u065 channels70.json --append --coupling 0.65
  python channels70.py CACHE/u069 channels70.json --append --coupling 0.69
  python channels70.py CACHE channels70.json --append --bound-source AUTHOR_CLONE
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import irfftn, rfftn
from scipy.sparse.linalg import LinearOperator, eigsh
from threadpoolctl import threadpool_limits


CHARACTERS = {"A1g": (1, 1), "B1g": (1, -1),
              "B2g": (-1, 1), "A2g": (-1, -1)}
KBT = 8.6173303e-5 * 70


class OrbitBasis:
    """Orthonormal spatial D4 orbit vectors, times even Matsubara pairs."""
    def __init__(self, shape, sector, cutoff, wrap_endpoint):
        n, _, nf = shape
        c = n // 2
        self.shape = shape
        mirror, swap = CHARACTERS[sector]
        orbits = []
        for a in range(c + 1):
            for b in range(a + 1):
                orbit = {}
                consistent = True
                for sw in [False, True]:
                    u, v = (b, a) if sw else (a, b)
                    for sx in [1, -1]:
                        for sy in [1, -1]:
                            point = (c + sx*u)*n + c + sy*v
                            sign = (swap if sw else 1) * mirror**((sx < 0)+(sy < 0))
                            if point in orbit and orbit[point] != sign:
                                consistent = False
                            orbit[point] = sign
                if consistent:
                    orbits.append(orbit)
        self.members = []
        for slot in range(8):
            entries = [(i, list(o.items())[slot], len(o))
                       for i, o in enumerate(orbits) if len(o) > slot]
            self.members.append((np.array([j for _, (j, _), _ in entries], dtype=int),
                                 np.array([s/np.sqrt(m) for _, (_, s), m in entries]),
                                 np.array([i for i, _, _ in entries], dtype=int)))

        # j -> -j-1. The final positive physical frequency lacks its partner.
        freq = (np.arange(nf) - nf//2 + 0.5) * (2*np.pi*KBT)
        i = np.arange(nf)
        mate = (nf-2-i) % nf
        keep = (i < mate) | ((i == mate) & wrap_endpoint)
        if cutoff is not None:
            keep &= np.abs(freq) <= cutoff + 1e-13
        self.first, self.second = i[keep], mate[keep]
        self.scale = np.where(self.first == self.second, 1.0, 1/np.sqrt(2))
        self.dimensions = len(orbits), len(self.first)
        self.size = int(np.prod(self.dimensions))

    def expand(self, v):
        n, _, nf = self.shape
        v = v.reshape(self.dimensions)
        space = np.empty((self.dimensions[0], nf))
        space.fill(0)
        space[:, self.first] = v*self.scale
        space[:, self.second] = v*self.scale
        result = np.zeros((n*n, nf))
        for points, coefs, inds in self.members:
            result[points] = coefs[:, None]*space[inds]
        return result.reshape(self.shape)

    def compress(self, x):
        n, _, nf = self.shape
        x = x.reshape(n*n, nf)
        combined = x[:, self.first].copy()
        paired = self.first != self.second
        combined[:, paired] += x[:, self.second[paired]]
        combined *= self.scale
        out = np.zeros(self.dimensions)
        for points, coefs, inds in self.members:
            out[inds] += coefs[:, None]*combined[points]
        return out.ravel()


def relative_difference(a, b):
    return float(np.max(np.abs(a-b))/max(np.max(np.abs(a)), 1e-300))


def analyse(P, chi, coupling=0.67, cutoff=None, wrap_endpoint=False, workers=2,
            tol=2e-7):
    n, n2, nf = P.shape
    if P.shape != chi.shape or n != n2 or n % 2 != 1 or nf % 2 != 1:
        raise ValueError("Expected matching odd square momentum and odd frequency grids")
    if np.min(P) < 0 or not np.isfinite(P).all() or not np.isfinite(chi).all():
        raise ValueError("P and chi must be finite, with nonnegative P")
    nf_mate = (nf - 2 - np.arange(nf)) % nf
    defects = {}
    for name, matrix in (("P", P), ("chi", chi)):
        defects[name+"_swap"] = relative_difference(matrix, matrix.swapaxes(0, 1))
        defects[name+"_mirror"] = relative_difference(matrix, matrix[::-1])
        reversed_frequency = matrix[..., nf_mate] if name=="P" else matrix[..., ::-1]
        defects[name+"_frequency"] = relative_difference(matrix, reversed_frequency)
    spectrum = rfftn(np.fft.ifftshift(chi), workers=workers)
    defects["chi_fft_imaginary"] = float(np.max(np.abs(spectrum.imag)) /
                                        max(np.max(np.abs(spectrum.real)), 1e-300))
    # Author's 'real(chirt)' removes the antisymmetric convolution part.
    multiplier = spectrum.real.copy()
    del spectrum
    multiplier *= -1.5*coupling**2*KBT/n**2
    root = np.sqrt(P)

    def apply(x):
        fx = rfftn(x*root, workers=workers, overwrite_x=True)
        fx *= multiplier
        y = irfftn(fx, s=P.shape, workers=workers, overwrite_x=True)
        y *= root
        return y

    rng = np.random.default_rng(24501)
    result = {}
    # Matrix-element tests use normalized vectors but report a scale-free ratio.
    x, y = rng.standard_normal(P.shape), rng.standard_normal(P.shape)
    kx, ky = apply(x), apply(y)
    lhs, rhs = np.vdot(x, ky), np.vdot(kx, y)
    defects["hermitian_bilinear"] = float(abs(lhs-rhs) /
        max(np.linalg.norm(x)*np.linalg.norm(ky), 1e-300))
    del x, y, kx, ky

    for name in CHARACTERS:
        basis = OrbitBasis(P.shape, name, cutoff, wrap_endpoint)
        ini = rng.standard_normal(basis.size)
        ini /= np.linalg.norm(ini)
        isoerr = float(np.linalg.norm(basis.compress(basis.expand(ini))-ini))
        nmult = 0

        def multiply(v):
            nonlocal nmult
            nmult += 1
            return basis.compress(apply(basis.expand(v)))

        operator = LinearOperator((basis.size, basis.size), matvec=multiply,
                                  dtype=np.float64)
        if basis.size <= 24:
            dense = np.column_stack([multiply(col) for col in np.eye(basis.size)])
            vals, vecs = np.linalg.eigh(dense)
            val, vec = vals[-1], vecs[:, -1]
        else:
            vals, vecs = eigsh(operator, k=1, which="LA", v0=ini, tol=tol, ncv=16)
            val, vec = vals[0], vecs[:, 0]
        lifted = apply(basis.expand(vec))
        compressed = basis.compress(lifted)
        result[name] = dict(lambda_LA=float(val), n_spatial=basis.dimensions[0],
            n_even_freq=basis.dimensions[1], n_matvec=nmult,
            residual_projected=float(np.linalg.norm(compressed-val*vec)),
            residual_full=float(np.linalg.norm(lifted-val*basis.expand(vec))),
            basis_isometry_error=isoerr)
        print(name, result[name], flush=True)
    return dict(shape=list(P.shape), cutoff_eV=cutoff, U_eV=coupling,
                periodic_orphan_retained=bool(wrap_endpoint), defects=defects,
                results=result)


def coupling_envelope(source, P, chi, workers):
    """Uniform comparison for the frozen 70 K reconstruction and U in [0.65,0.69].

    At each transfer (q,Omega), U^2 Im chi_RPA = U^2 b / |1-U f(a+ib)|^2.
    Its derivative is 2 U b (1-U f a) / |1-U f(a+ib)|^4. Evaluate endpoints
    and the possible stationary point, then propagate absolute differences
    through the nonnegative Matsubara quadrature. Mirror the envelope as in
    the author's real FFT. If B dominates |H(U)-H(Uref)| entrywise,
    ||H(U)-H(Uref)|| <= rho(B) <= max_i (Bv)_i/v_i for every v>0.
    Use v_i=sqrt(P_i)*u_i on P_i>0; the zero-weight rows and columns vanish.
    """
    from reproduce70 import BETA, DE, particle_hole, quadrant_spectra, reflect
    lower, ref, upper = 0.65, 0.67, 0.69
    n, _, nf = P.shape
    if (n, nf) != (129, 183):
        raise ValueError("The interval check uses the native 129 by 129 by 183 grid")
    qspec = quadrant_spectra(source, (n+1)//2)[0]
    spec = reflect(qspec)
    w = np.linspace(-0.644, 0.644, spec.shape[-1])
    spec /= np.mean(DE*np.trapezoid(spec, axis=-1))
    om = np.linspace(0, 0.2, 80)
    bare = particle_hole(spec, w, om)
    del spec, qspec
    k = np.cos(np.linspace(-np.pi, np.pi, n))
    form = -(k[:,None] + k[None,:])/2
    fa = form[...,None]*bare.real
    fb = form[...,None]*bare.imag

    def denominator(u):
        return (1 - u*fa)**2 + (u*fb)**2

    closest = np.divide(fa, fa**2 + fb**2, out=np.full_like(fa, ref), where=(fa!=0)|(fb!=0))
    min_den = float(np.sqrt(np.min(denominator(np.clip(closest, lower, upper)))))
    if min_den <= 0:
        raise ValueError("A pole prevents a uniform bound")
    def response(u):
        return u**2 * bare.imag / denominator(u)

    center = response(ref)
    envelope = np.maximum(np.abs(response(lower)-center), np.abs(response(upper)-center))
    stationary = (lower*fa <= 1) & (upper*fa >= 1)
    if stationary.any():
        u = 1/fa[stationary]
        peak = u**2 * bare.imag[stationary] / ((1-u*fa[stationary])**2 + (u*fb[stationary])**2)
        envelope[stationary] = np.maximum(envelope[stationary], np.abs(peak-center[stationary]))
    nu = 2*np.pi/BETA*(np.arange(nf)-nf//2)
    pos = om[1:,None]
    weights = (om[1]-om[0])*2*pos/(np.pi*(pos**2+nu**2))
    weights[-1] *= 0.75
    weights[0,nf//2] += 1/np.pi
    frozen_chi = center[...,1:] @ weights
    central_check = relative_difference(ref**2 * chi, frozen_chi)
    if central_check > 1e-12:
        raise ValueError("Baseline RPA quadrature did not match supplied cache")
    h = (1.5*KBT/n**2) * (envelope[...,1:] @ weights)
    h = 0.5*(h + h[::-1,::-1,::-1])
    symbol = rfftn(np.fft.ifftshift(h), workers=workers)
    directions = np.ones_like(P)
    support = P>0
    bounds = []
    for j in range(9):
        pu = P*directions
        vals = irfftn(symbol*rfftn(pu, workers=workers), s=P.shape, workers=workers)
        ratios = np.divide(vals, directions, out=np.zeros_like(vals), where=support)
        bounds.append(float(ratios.max()))
        if j < 8:
            directions = np.maximum(vals/np.max(vals), 1e-12)
    # Independently sum the maximizing convolution row without FFT.
    row = np.unravel_index(np.argmax(ratios), P.shape)
    displ = [(i-np.arange(length)+length//2)%length for i,length in zip(row,P.shape)]
    direct_row = np.sum(h[np.ix_(*displ)] * pu)/directions[row]
    return dict(reconstruction_directory="continuous-U", post_reconstruction_stride=1,
        nominal_U_eV=ref, interval_U_eV=[lower,upper], shape=list(P.shape),
        min_abs_RPA_denominator_across_interval=min_den, center_relative_check=central_check,
        interior_extrema_count=int(stationary.sum()), schur_row_bounds=bounds,
        direct_row_absolute_difference=abs(float(direct_row)-bounds[-1]),
        interpretation="Analytic finite-grid inequality evaluated in float64 without directed rounding; "
            "no experimental justification for this U interval. Reconstruction, grids and RPA form fixed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--strides", nargs="+", type=int, default=[1])
    p.add_argument("--cutoffs", nargs="+", type=float, default=[0],
                   help="Physical eV cutoff, 0 uses all available pairs")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--coupling", type=float, default=0.67,
                   help="Use the same U (eV) used to construct this input's RPA chi")
    p.add_argument("--append", action="store_true",
                   help="Keep other configurations in an existing results file")
    p.add_argument("--bound-source", type=Path,
                   help="Evaluate the full-interval 70 K U-only Schur estimate from this author checkout")
    p.add_argument("--wrap-endpoint", action="store_true",
                   help="Identify the unmatched highest frequency with itself periodically")
    opts = p.parse_args()
    P = np.load(opts.directory / "P.npy", mmap_mode="r")
    chi = np.load(opts.directory / "chiM.npy", mmap_mode="r")
    out = json.loads(opts.output.read_text(encoding="utf-8")) if opts.append and opts.output.exists() else []
    with threadpool_limits(limits=1, user_api="blas"):
        if opts.bound_source:
            row = coupling_envelope(opts.bound_source, P, chi, opts.workers)
            out = [old for old in out if old.get("reconstruction_directory") != "continuous-U"]
            out.append(row)
            opts.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(row, flush=True)
            return
        for stride in opts.strides:
            if (P.shape[0]-1) % (2*stride):
                raise ValueError("Strided grid must include endpoints and origin")
            for cutoff in opts.cutoffs:
                run = analyse(P[::stride, ::stride], chi[::stride, ::stride], coupling=opts.coupling,
                    cutoff=cutoff or None, workers=opts.workers,
                    wrap_endpoint=opts.wrap_endpoint)
                run["post_reconstruction_stride"] = stride
                run["reconstruction_directory"] = opts.directory.name
                keys = ("reconstruction_directory", "post_reconstruction_stride",
                        "U_eV", "cutoff_eV", "periodic_orphan_retained")
                out = [old for old in out if not all(old.get(key) == run[key] for key in keys)]
                out.append(run)
                opts.output.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

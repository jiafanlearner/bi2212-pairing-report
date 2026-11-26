"""OP80/70 K public-input reconstruction using the Restrepo et al. MATLAB scripts.

Reproduce from this script's directory (Python 3, NumPy >=2, SciPy, threadpoolctl):
  git clone https://github.com/Francisco-QED/Spin_fluctuations.git author_data
  git -C author_data checkout --detach 3b4212ae6434c0b8fb98bb0f9cd691b0e5e0355d
  python reproduce70.py author_data --cache ./arrays70 --output reproduction70.json --sensitivity
The folder arrays70 receives P.npy and chiM.npy, indexed (ky,kx,frequency)
and centered in all axes. With --sensitivity the subfolders quad33, edge-repeat,
u065 and u069 contain independently rebuilt arrays. All except u065 (0.65 eV)
and u069 (0.69 eV) use U0=0.67 eV, including the BSE prefactor.
The README lists one additional detector cut absent from this tree. The default
calculation processes only the available cuts; it does not synthesize that cut.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy import fft, interpolate, special
from threadpoolctl import threadpool_limits


KB = 8.6173303e-5
T = 70
BETA = 1 / (KB * T)
U = 0.67
DE = 0.004


def quadrant_spectra(folder, ki, repeat_missing=False):
    files = sorted(folder.glob("R99S1*.txt"))
    if files[0].name != "R99S10040.txt" or len(files) < 2:
        raise ValueError("Expected OP80 detector files starting with R99S10040.txt")
    header = files[0].read_bytes().decode("latin1").splitlines()
    angles = np.fromstring(header[11].split("=", 1)[1], sep=" ")
    energy = np.fromstring(header[8].split("=", 1)[1], sep=" ")
    assert energy.size == 376 and np.isclose(energy[322], 17.644)
    tags = ("Instrument", "Location", "Sample", "Excitation Energy", "Date")
    metadata = {key:set() for key in tags}
    for file in files:
        with file.open(encoding="latin1") as inp:
            for _, line in zip(range(40), inp):
                key, sep, value = line.strip().partition("=")
                if sep and key in metadata:
                    metadata[key].add(value)
    cuts = []
    for file in files[1:]:  # discard the Au reference as in BZ_quadrant.m
        wave = np.loadtxt(file, skiprows=40)[:, 1:]
        wave -= wave.min(axis=0)
        wave /= wave[:5].mean(axis=0)
        cuts.append(wave.T)
    if repeat_missing:
        if files[-1].name != "R99S10057.txt":
            raise ValueError("Edge-repeat sensitivity assumes only R99S10058.txt is missing")
        cuts.append(cuts[-1])
    cube = np.stack(cuts, axis=1)[::-1, ::-1, :]
    background = cube[:30, :2].mean(axis=(0, 1))
    background -= background.min()
    cube = cube * (background[0] / cube[:, :, :1]) - background
    cube[cube < 0.2 * cube.max(axis=(0, 1), keepdims=True)] = 0
    rows, cols, ne = cube.shape
    nx = int(np.floor(cols * rows / np.ptp(angles) + 0.5))
    strip = interpolate.interp1d(np.arange(cols), cube[:117], axis=1)(
        np.linspace(0, cols - 1, nx))
    offset = 122 - 54
    strip[np.arange(nx)[None, :] > np.arange(117)[:, None] + offset] = 0
    pad_y = abs(117 - (nx - offset))
    ces = np.pad(strip[::-1], ((0, offset), (0, pad_y), (0, 0)))[:, ::-1]
    size = ces.shape[0]
    assert ces.shape[:2] == (size, size)
    k = np.linspace(0, np.pi, size)
    x, y = np.meshgrid(np.cos(k), np.cos(k))
    x2, y2 = np.meshgrid(np.cos(2*k), np.cos(2*k))
    ek = 19 + 1000 * (0.1960 - 0.6798/2*(x+y) + 0.2368*x*y
                      - 0.0794/2*(x2+y2) - 0.0343/2*(x2*y+x*y2) + 0.0011*x2*y2)
    # MATLAB find() iterates column first and the source selects the last tie.
    fc, fr = np.nonzero(np.triu((abs(ek) <= 2) & (ek != 0)).T)
    fs = np.column_stack((fr, fc))[::-1]
    nout = 645
    sym = np.zeros((size, size, nout))
    for col in range(size):
        for row in range(col+1):
            if ek[row, col] > 80 or (row < 56 and col < 56):
                continue
            pos = np.array((row, col))
            closest = fs[np.argmin(np.sum((fs-pos)**2, axis=1))]
            mirror = 2*closest-pos
            spectrum = sym[row, col]
            spectrum[:ne] = ces[row, col]
            if np.all(mirror >= 0):
                spectrum[-ne:] += ces[tuple(mirror)][::-1]
            area = 0.002 * np.trapezoid(spectrum)
            if area != 0:
                spectrum /= area
            sym[col, row] = spectrum
    sym[71, 71, 318:332] = sym[:, :, 318:332].min(axis=(0, 1))
    # MATLAB's spatial interp2 followed by linear energy reduction (645 -> 323).
    k_red = np.linspace(0, size-1, ki)
    ky, kx = np.meshgrid(k_red, k_red, indexing="ij")
    reduced = interpolate.RegularGridInterpolator(
        (np.arange(size), np.arange(size)), sym[:, :, ::2])((ky, kx))
    assert np.isfinite(reduced).all()
    return reduced, {"detector_files": len(files), "sample_cuts": len(files)-1,
                     "detector_header_unique_values": {key:sorted(v) for key,v in metadata.items()},
                     "repeat_missing_edge_for_sensitivity_only": repeat_missing,
                     "missing_expected": [f"R99S1{i:04}.txt" for i in range(40,59)
                                          if not (folder/f"R99S1{i:04}.txt").is_file()],
                     "quadrant_size_before_resampling": size, "interpolated_strip_columns": nx,
                     "file_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}


def reflect(arr):
    row = np.concatenate((arr[:, :0:-1], arr), axis=1)
    return np.concatenate((row[:0:-1], row), axis=0)


def spatial_ft(arr, inverse=False):
    axes = (0, 1)
    transform = fft.ifft2 if inverse else fft.fft2
    return fft.fftshift(transform(fft.ifftshift(arr, axes=axes), axes=axes), axes=axes)


def particle_hole(arr, w, om):
    """Author chi0 energy sums, grouped by energy difference; same periodic k grid."""
    n, _, nw = arr.shape
    f = special.expit(-BETA*w)
    transformed = spatial_ft(arr)
    imag_leak = np.max(abs(transformed.imag)) / np.max(abs(transformed.real))
    assert imag_leak < 1e-12
    ar = np.ascontiguousarray(transformed.real.reshape(-1, nw))
    del transformed
    lags = np.arange(1, nw)
    z = om + 0.0055j
    factors = 1/(z[None, :] - DE*lags[:, None]) - 1/(z[None, :] + DE*lags[:, None])
    padded = fft.next_fast_len(2*nw-1)
    chi_r = np.empty((n*n, len(om)), dtype=complex)
    for start in range(0, len(ar), 256):
        stop = min(start+256, len(ar))
        block = ar[start:stop]
        cross = fft.irfft(fft.rfft(block*f, padded).conj() * fft.rfft(block, padded), padded)
        delta = cross[:, lags] - cross[:, -lags]
        chi_r[start:stop] = (-DE**2/(n*n)) * (delta @ factors)
    return spatial_ft(chi_r.reshape(n, n, -1), inverse=True)


def bubble_self_test():
    """Check the FFT energy-lag shortcut against literal double sums on a small grid."""
    rng = np.random.default_rng(42)
    arr = reflect(rng.uniform(size=(3,3,6)))
    w = DE * (np.arange(6)-2)
    om = np.array([0., 0.06])
    fast = particle_hole(arr, w, om)
    ar = spatial_ft(arr)
    f = special.expit(-BETA*w)
    direct = np.zeros_like(fast)
    for i in range(len(w)):
        for j in range(len(w)):
            corr = spatial_ft(ar[:,:,i] * ar[:,:,j], inverse=True)
            direct -= (DE**2/arr.shape[0]**2)*corr[:,:,None]*(f[i]-f[j])/(om+w[i]-w[j]+0.0055j)
    error = np.max(abs(fast-direct)) / np.max(abs(direct))
    assert error < 1e-11
    return float(error)


def construct(qspec, coupling=U):
    """Return P and chiM with centered k and frequency axes as in the MATLAB scripts."""
    w = np.linspace(-0.644, 0.644, qspec.shape[-1])
    weights = np.ones(w.shape)
    weights[[0,-1]] = 0.5
    # MATLAB normalizes G on the quadrant but the bubble on the full grid.
    qnorm = DE*np.mean(qspec @ weights)
    spec = reflect(qspec)
    fullnorm = DE*np.mean(spec @ weights)
    om = np.linspace(0, 0.2, 80)
    chi0 = particle_hole(spec/fullnorm, w, om)
    n = spec.shape[0]
    del spec
    k = np.linspace(-np.pi, np.pi, n)
    uq = -0.5*coupling*(np.cos(k)[:,None]+np.cos(k)[None,:])
    response = (chi0/(1-uq[:,:,None]*chi0)).imag
    pmax = int(np.rint(15*BETA/np.pi))
    pmax += pmax % 2 == 0
    wp = np.arange(-pmax, pmax+1, 2)*np.pi/BETA
    shifted = wp-wp[len(wp)//2]
    kept = slice(np.argmin(abs(shifted+3.5))+1, np.argmin(abs(shifted-3.5)))
    wp = wp[kept]
    lehmann_imag = -wp/(w[:,None]**2+wp**2)
    gg = (qspec @ (lehmann_imag*weights[:,None]))*(DE/qnorm)
    pair = reflect(gg**2)
    mmax = int(np.rint(3.49*BETA/np.pi))
    mmax += mmax % 2
    wm = np.arange(-mmax+2, mmax, 2)*np.pi/BETA
    assert len(wm) == len(wp)
    dom = om[1]-om[0]
    positive = om[1:]
    chi_weights = 2*positive[:,None]/(np.pi*(wm**2+positive[:,None]**2))
    # Author allocates integ(:,:,1:185), writes 159 energy slices and leaves the
    # trailing slots at zero. trapz gives the positive endpoint full weight and
    # the negative endpoint half weight, equivalent to 3/4 of the joined pair.
    if mmax + 1 < 2*len(om)-1:
        raise ValueError("This endpoint convention is specific to the 70 K grid")
    chi_weights[-1] *= 0.75
    chi_m = dom*(response[:,:,1:] @ chi_weights)
    zero = len(wm)//2
    chi_m[:,:,zero] += response[:,:,1]/np.pi
    info = {"quadrant_normalization": float(qnorm), "full_normalization": float(fullnorm),
            "P_minmax": [float(pair.min()),float(pair.max())],
            "positive_fermion_first_eV":float(wp[zero]), "fermion_endpoints_eV":list(wp[[0,-1]]),
            "boson_endpoints_eV":list(wm[[0,-1]]), "min_abs_RPA_denominator":float(np.min(abs(1-uq[:,:,None]*chi0))),
            "Q_susceptibility_peak_eV":float(om[np.argmax(response[-1,-1])]),
            "Q_susceptibility_peak_im":float(np.max(response[-1,-1]))}
    return pair, chi_m, info


def author_iteration(pair, chi, coupling=U):
    """Exact norm-based 20-step d-seed iteration of matsubara_G_BSE.m."""
    n = pair.shape[0]
    k = np.linspace(-np.pi, np.pi,n)
    phi = (np.cos(k)[None,:]-np.cos(k)[:,None])[:,:,None]
    ck = fft.fftn(fft.ifftshift(chi)).real
    prefactor = -1.5*coupling**2/(n*n*BETA)
    def apply(v):
        weighted = fft.fftn(fft.ifftshift(pair*v))
        return prefactor*fft.fftshift(fft.ifftn(ck*weighted).real)
    factors = [1.0]
    for step in range(20):
        tmp = apply(phi)
        scale = (np.max(abs(phi))+np.max(abs(tmp)))/2
        phi = tmp/scale
        factors.append(float(scale))
    applied = apply(phi)
    weighted = pair*phi
    rayleigh = np.sum(weighted*applied)/np.sum(weighted*phi)
    resid = np.sqrt(np.sum(pair*(applied-rayleigh*phi)**2)/np.sum(weighted*phi))
    return {"author_normalizations":factors,"final_rayleigh":float(rayleigh),
            "whitened_residual":float(resid)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo",type=Path,help="Directory containing original R99S1*.txt detector files")
    parser.add_argument("--ki",type=int,default=65,help="quadrant sampling, author value 65")
    parser.add_argument("--cache",type=Path,required=True,help="Output directory for the centered arrays")
    parser.add_argument("--output",type=Path,required=True,help="Path of the JSON numerical report")
    parser.add_argument("--sensitivity", action="store_true",
                        help="Also rebuild 33/quadrant, duplicated last cut and U=0.65/0.69 eV cases.")
    args = parser.parse_args()
    error = bubble_self_test()
    with threadpool_limits(limits=2):
        qspec, data = quadrant_spectra(args.repo,args.ki)
        print(f"Quadrant reconstructed, ki={args.ki}.",flush=True)
        pair,chi,details = construct(qspec)
        args.cache.mkdir(exist_ok=True,parents=True)
        np.save(args.cache/"P.npy",pair)
        np.save(args.cache/"chiM.npy",chi)
        print(f"Prepared {pair.shape} arrays in {args.cache}.",flush=True)
        out = {"sample":"OP80", "temperature_K":T, "U_eV":U,"shape":list(pair.shape),
               "source_commit":subprocess.check_output(["git","-C",str(args.repo),"rev-parse","HEAD"],text=True).strip(),
               "source_url":"https://github.com/Francisco-QED/Spin_fluctuations",
               "method":"Python translation using available detector cuts; scope is below Tc.",
               "small_bubble_relative_error":error,**data,**details,**author_iteration(pair,chi)}
        if args.sensitivity:
            del pair, chi
            out["one_at_a_time_scans_not_error_bounds"] = []
            for name, ki, repeat, coupling in (("quad33",33,False,U),("edge-repeat",args.ki,True,U),
                                               ("u065",args.ki,False,0.65),("u069",args.ki,False,0.69)):
                trial = quadrant_spectra(args.repo,ki,repeat)[0] if repeat or ki!=args.ki else qspec
                p,c,stats = construct(trial,coupling)
                subdir = args.cache / name
                subdir.mkdir(exist_ok=True)
                np.save(subdir/"P.npy",p)
                np.save(subdir/"chiM.npy",c)
                row = {"case":name,"ki":ki,"U_eV":coupling,"replicated_edge":repeat,**stats,
                       **author_iteration(p,c,coupling)}
                out["one_at_a_time_scans_not_error_bounds"].append(row)
                print(f"{name}: {row['final_rayleigh']:.8f}",flush=True)
                del trial, p, c
    args.output.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:out[k] for k in ("shape","final_rayleigh","whitened_residual","missing_expected")}))


if __name__ == "__main__":
    main()

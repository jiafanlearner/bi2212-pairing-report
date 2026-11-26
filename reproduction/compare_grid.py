"""Evaluate two 70 K RPA predictions on the archived reconstruction grid."""
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import reproduce70 as rec

HERE = Path(__file__).resolve().parent
run = HERE.parent / "results70"


def main():
    source = HERE.parent / "data70"
    archive = HERE / "reference.json"
    expected = json.loads(archive.read_text(encoding="utf-8"))
    quadrant, meta = rec.quadrant_spectra(source, 65)
    if meta["file_sha256"] != expected["file_sha256"]:
        raise ValueError("Raw scans differ from the original 70 K reconstruction")
    A = rec.reflect(quadrant)
    A /= np.mean(rec.DE * np.trapezoid(A, axis=-1))
    energy = np.linspace(0, 0.2, 80)
    z = rec.particle_hole(A, np.linspace(-0.644, 0.644, A.shape[-1]), energy)
    k = np.linspace(-np.pi, np.pi, z.shape[0])
    factor = -(np.cos(k)[:, None] + np.cos(k)[None, :]) / 2
    point_errors = []
    for point in expected["points"]:
        i, j = (64 + shift for shift in point["qbins"])
        n = np.argmin(abs(energy - point["Omega_eV"]))
        point_errors.append(abs(z[i,j,n] - complex(*point["reconstructed_chi0"])))
    if max(point_errors) > 1e-11:
        raise ValueError("Bare response disagrees with frozen diagnostics")

    couplings = [0.670, 0.721930754288744]
    denominators = [1-u*factor[:,:,None]*z for u in couplings]
    y1, y2 = [(z/d).imag for d in denominators]
    delta = np.abs(y2-y1)
    max_index = list(np.unravel_index(np.argmax(delta[:,:,1:]), delta[:,:,1:].shape))
    max_index[2] += 1
    def record(i, j, n):
        return {"q_over_pi": [float(k[i]/np.pi), float(k[j]/np.pi)],
                "omega_meV": float(1000*energy[n]), "Im_chi":[float(y1[i,j,n]),float(y2[i,j,n])],
                "absolute_difference":float(delta[i,j,n])}

    q = len(k)-1
    def at_q(n):
        return record(q,q,n)

    def area(spectrum, low, high):
        inside = energy[(energy > low) & (energy < high)]
        grid = np.r_[low, inside, high]
        return float(np.trapezoid(np.interp(grid, energy, spectrum), grid))

    band_ratios = []
    for response in (y1, y2):
        low_area = area(response[q,q], 0.020, 0.030)
        high_area = area(response[q,q], 0.035, 0.045)
        band_ratios.append(low_area / high_area)

    cache = run / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache / "chi0_70.npz", q_radian=k, omega_eV=energy, chi0=z)
    output = {
        "U0_eV": couplings,
        "shape": list(z.shape),
        "code_sha256": hashlib.sha256(Path(rec.__file__).read_bytes()).hexdigest(),
        "max_abs_chi0_error_vs_nine_frozen_points":float(max(point_errors)),
        "max_abs_positive_energy_difference_on_grid":record(*max_index),
        "max_abs_positive_energy_difference_at_Q":at_q(1+np.argmax(delta[q,q,1:])),
        "peaks_at_Q":[at_q(1+np.argmax(y[q,q,1:])) for y in (y1,y2)],
        "Q_area_ratio_20_30_over_35_45_meV":band_ratios,
        "minimum_static_RPA_denominator_real_on_grid":[float(np.min(d[:,:,0].real)) for d in denominators],
        "Q_profile":[at_q(n) for n in range(len(energy))],
    }
    (run/"grid-comparison.json").write_text(json.dumps(output,indent=2, allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

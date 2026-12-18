"""Ground-truth 3D renders of one TrueCT COPD phantom (CVIT, 2026-12-18): simulator-material map and mass-density field,
same voxel cutaway, same camera and scale. Phantom ground truth only (no model).

usage: python gt_render.py <volume.npz> <xlsx_json> <out_dir> <md_dir>
  volume.npz: cls (19-class labels) and density (g/cm3) on a 1.2 mm grid in training orientation (axes I, P, L), from
              $W/results/e00/targets/<sid> (labels: every 2nd voxel; density: 2x2x2 mean), valid slices only.
  xlsx_json:  per-MC-ID composition read from TrueCT phantoms/COPD/material_tables/challenge_materials_copd_smeared_<sid>.xlsx
Needs pyvista (offscreen VTK); run from a separate render environment.
Rendering: exposed voxel faces of the body (air excluded) after removing an anterior-left notch above mid-height, so the
axial, coronal and sagittal cut faces show the interior; faces are flat-coloured by the voxel's material or density.
"""
import csv, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

MC_OF_CLASS = [1, 9, 2, 5, 4, 4, 5, 5, 4, 6, 6, 6, 6, 8, 7, 7, 3, 3, 9]  # truect/data.py
MATS = [  # MC id, simulator material (truect.data.MATERIALS), label, colour (pres_figs.MAT palette)
    (1, "air", "Air", "#3b3b3b"), (2, "body_fat", "Fat (body)", "#f2c14e"), (3, "sternum_bone", "Sternum bone", "#00a6a6"),
    (4, "soft_tissue", "Soft tissue", "#d1495b"), (5, "lung", "Lung", "#9ecae1"), (6, "rib_scapula_bone", "Rib / scapula bone", "#257de0"),
    (7, "spine_bone", "Spine bone", "#6a4ce2"), (8, "skin", "Skin", "#f4a6c1"), (9, "blood", "Blood", "#7b0828")]
DNORM, DCMAP, DTICKS = PowerNorm(0.5, 0, 1.6), "magma", [0, 0.1, 0.3, 0.6, 1.0, 1.6]
ELEM = [("1", "H"), ("6", "C"), ("7", "N"), ("8", "O"), ("11", "Na"), ("12", "Mg"), ("15", "P"), ("16", "S"), ("17", "Cl"), ("19", "K"),
        ("20", "Ca"), ("26", "Fe"), ("53", "I")]
SP = 1.2  # mm


def exposed_faces(keep):
    """Quads on the boundary of `keep` [k (up), j, i]: corner points [nf,4,3] in (i, j, k) voxel units and the owning voxel."""
    pts, own = [], []
    K, J, I = keep.shape
    for ax in range(3):
        for sgn in (-1, 1):
            nb = np.zeros_like(keep)
            src = [slice(None)] * 3; dst = [slice(None)] * 3
            if sgn == 1:
                src[ax] = slice(1, None); dst[ax] = slice(None, -1)
            else:
                src[ax] = slice(None, -1); dst[ax] = slice(1, None)
            nb[tuple(dst)] = keep[tuple(src)]  # neighbour in direction sgn along ax is kept
            k, j, i = np.nonzero(keep & ~nb)
            base = np.stack([i, j, k], 1).astype(np.float32)  # (x, y, z) = (i, j, k)
            a = 2 - ax  # array axis (k, j, i) -> coordinate axis (x=i:0, y=j:1, z=k:2)
            off = 1.0 if sgn == 1 else 0.0
            u, v = [c for c in range(3) if c != a]
            q = np.repeat(base[:, None, :], 4, 1)
            q[:, :, a] += off
            for n, (du, dv) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                q[:, n, u] += du; q[:, n, v] += dv
            pts.append(q); own.append(np.stack([k, j, i], 1))
    return np.concatenate(pts), np.concatenate(own)


def face_neighbour(faces, own):
    """Voxel (k, j, i) on the other side of each quad (all 4 corners share the face-normal coordinate)."""
    q = faces
    nb = own.copy()
    for a, col in ((0, 2), (1, 1), (2, 0)):  # coordinate axis a (x=i, y=j, z=k) -> own column
        flat = (q[:, :, a] == q[:, :1, a]).all(1)
        lo = q[:, 0, a] == own[:, col]  # face at the low side of the voxel
        nb[flat, col] = np.where(lo[flat], own[flat, col] - 1, own[flat, col] + 1)
    return nb


def smooth_shell(filled, cut):
    """Smoothed outer body surface with the notch removed (pyvista PolyData, mm)."""
    import pyvista as pv
    from scipy import ndimage as ndi
    K, J, I = filled.shape
    g = pv.ImageData(dimensions=(I, J, K), spacing=(SP, SP, SP), origin=(0.5 * SP,) * 3)
    g.point_data["v"] = ndi.gaussian_filter(filled.astype(np.float32), 1.6).ravel()  # C order [k, j, i]: i fastest = VTK x
    surf = g.contour([0.5], scalars="v")
    kc, jc, ic = cut
    box = (ic * SP, I * SP + SP, -SP, jc * SP, kc * SP, K * SP + SP)
    return surf.clip_box(box, invert=True)


def cutaway(keep):
    """Remove the anterior-left block above mid-height (k up; j = posterior; i = patient left)."""
    K, J, I = keep.shape
    rows = np.nonzero(keep.any((0, 2)))[0]; cols = np.nonzero(keep.any((0, 1)))[0]; lev = np.nonzero(keep.any((1, 2)))[0]
    jc = int(rows.min() + 0.52 * (rows.max() - rows.min()))
    ic = int(cols.min() + 0.5 * (cols.max() - cols.min()))
    kc = int(lev.min() + 0.45 * (lev.max() - lev.min()))
    k = keep.copy()
    k[kc:, :jc, ic:] = False
    return k, (kc, jc, ic)


def render(faces, colors, path, cam, window=(2400, 2600), shell=None, shell_rgb=None):
    import pyvista as pv
    pv.OFF_SCREEN = True
    nf = len(faces)
    pts = (faces.reshape(-1, 3) * SP).astype(np.float32)
    cells = np.hstack([np.full((nf, 1), 4), np.arange(4 * nf).reshape(nf, 4)]).ravel()
    mesh = pv.PolyData(pts, cells)
    mesh.cell_data["rgb"] = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
    p = pv.Plotter(off_screen=True, window_size=window)
    p.add_mesh(mesh, scalars="rgb", rgb=True, lighting=True, ambient=0.35, diffuse=0.7, specular=0.05, show_edges=False)
    if shell is not None:
        p.add_mesh(shell, color=shell_rgb, smooth_shading=True, ambient=0.3, diffuse=0.75, specular=0.08)
    p.camera_position = cam
    p.screenshot(str(path) + "_transparent.png", transparent_background=True)
    p.set_background("white")
    p.screenshot(str(path) + ".png")
    p.close()


def autocrop(path, margin=24):
    t = plt.imread(str(path) + "_transparent.png")
    r, c = np.nonzero(t[..., 3] > 0.02)
    box = slice(max(r.min() - margin, 0), r.max() + margin + 1), slice(max(c.min() - margin, 0), c.max() + margin + 1)
    for suf in ("_transparent.png", ".png"):
        f = str(path) + suf
        plt.imsave(f, plt.imread(f)[box])
    return box


def legends(out):
    fig = plt.figure(figsize=(9.5, 1.0))
    fig.legend(handles=[Patch(facecolor=c, edgecolor="#888888", label=f"{l} (MC {m})") for m, _, l, c in MATS if m != 1]
               + [Patch(facecolor="white", edgecolor="#888888", label="Air (MC 1): not drawn, shows as gaps")],
               loc="center", ncol=3, frameon=False, fontsize=11.5, labelcolor="#333333")
    for tr, suf in ((False, ".png"), (True, "_transparent.png")):
        fig.savefig(out / f"legend_materials{suf}", dpi=300, bbox_inches="tight", transparent=tr, facecolor=None if tr else "white")
    plt.close(fig)
    fig = plt.figure(figsize=(5, 0.95)); cax = fig.add_axes([0.08, 0.5, 0.84, 0.22])
    cb = fig.colorbar(plt.cm.ScalarMappable(DNORM, DCMAP), cax=cax, orientation="horizontal", ticks=DTICKS)
    cb.set_label("Mass density (g/cm³)", color="#333333", fontsize=12); cb.ax.tick_params(labelsize=11, colors="#333333"); cb.outline.set_linewidth(0.5)
    for tr, suf in ((False, ".png"), (True, "_transparent.png")):
        fig.savefig(out / f"colorbar_density{suf}", dpi=300, bbox_inches="tight", transparent=tr, facecolor=None if tr else "white")
    plt.close(fig)


def composition_table(xj, out, md):
    comp = json.loads(Path(xj).read_text())
    rows = []
    for m, key, lab, _ in MATS:
        c = comp[str(m)]
        fr = {e: float(c["comp"][z]) for z, e in ELEM}
        rows.append(dict(mc_id=m, material=key, phantom_labels=" ".join(c["names"]), density_range_g_cm3=f"{c['dmin']:.4f}–{c['dmax']:.4f}",
                         **{e: fr[e] for _, e in ELEM}, sum=round(sum(fr.values()), 4)))
    with open(out / "material_composition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    used = [e for _, e in ELEM if any(r[e] for r in rows)]
    s = "| MC | Material | Labels | ρ in 21400 (g/cm³) | " + " | ".join(used) + " | Sum |\n|" + "---|" * (len(used) + 5) + "\n"
    for r in rows:
        s += f"| {r['mc_id']} | {r['material']} | {r['phantom_labels'].replace(' ', ', ')} | {r['density_range_g_cm3']} | " + \
             " | ".join(f"{100 * r[e]:.2f}".rstrip("0").rstrip(".") if r[e] else "–" for e in used) + f" | {100 * r['sum']:.1f} |\n"
    (md / "material_composition.md").write_text(s)
    return rows


def run(vol, xj, out, md):
    out, md = Path(out), Path(md); out.mkdir(parents=True, exist_ok=True); md.mkdir(parents=True, exist_ok=True)
    z = np.load(vol)
    cls = z["cls"][::-1].copy(); den = z["density"][::-1].astype(np.float32)  # flip I->S so array axis 0 points up
    lut = np.zeros(256, np.uint8); lut[:len(MC_OF_CLASS)] = MC_OF_CLASS
    mat = lut[cls]  # 0 = outside FOV (255) or unknown
    keep = (mat > 1)
    from scipy import ndimage as ndi
    lab, _ = ndi.label(keep); keep = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)  # body only (no FOV fragments)
    filled = ndi.binary_fill_holes(keep)
    inner_air = filled & ~keep  # airways / internal air inside the body
    keep_cut, cut = cutaway(keep)
    notch = filled & ~cutaway(filled)[0]
    faces, own = exposed_faces(keep_cut)
    # keep a face only if the voxel beyond it is in the notch or is internal air (the exterior is drawn as a smooth shell)
    nb = face_neighbour(faces, own)
    K, J, I = keep.shape
    inb = (nb >= 0).all(1) & (nb < np.array([K, J, I])).all(1)
    nbc = np.clip(nb, 0, np.array([K, J, I]) - 1)
    slab_end = ~inb & ((nb[:, 0] < 0) | (nb[:, 0] >= K))  # first/last scanned slice: show the axial section there too
    sel = (inb & (notch[nbc[:, 0], nbc[:, 1], nbc[:, 2]] | inner_air[nbc[:, 0], nbc[:, 1], nbc[:, 2]])) | slab_end
    faces, own = faces[sel], own[sel]
    print("faces", len(faces), "cut (k,j,i)", cut, flush=True)
    shell = smooth_shell(filled, cut)
    mcol = np.zeros((10, 3)); [mcol.__setitem__(m, matplotlib.colors.to_rgb(c)) for m, _, _, c in MATS]
    cm = mcol[mat[own[:, 0], own[:, 1], own[:, 2]]]
    dv = den[own[:, 0], own[:, 1], own[:, 2]]
    dc = plt.get_cmap(DCMAP)(DNORM(np.clip(dv, 0, 1.6)))[:, :3]
    K, J, I = keep.shape
    ctr = np.array([I / 2, J / 2, K / 2]) * SP
    d = 1.9 * max(I, J, K) * SP
    cam = [tuple(ctr + d * np.array([0.62, -0.68, 0.38])), tuple(ctr), (0, 0, 1)]  # from anterior-left-above (x = patient left)
    skin_rgb = dict((m, c) for m, _, _, c in MATS)[8]
    skin_rho = float(np.median(den[mat == 8]))
    for name, col, srgb in (("gt_material3d", cm, skin_rgb), ("gt_density3d", dc, plt.get_cmap(DCMAP)(DNORM(skin_rho))[:3])):
        render(faces, col, out / name, cam, shell=shell, shell_rgb=srgb)
    b1 = autocrop(out / "gt_material3d")
    # identical crop for both (same camera and scale): reuse the material crop on the density render
    for suf in ("_transparent.png", ".png"):
        f = str(out / "gt_density3d") + suf
        plt.imsave(f, plt.imread(f)[b1])
    legends(out)
    rows = composition_table(xj, out, md)
    print("sums", {r["mc_id"]: r["sum"] for r in rows})


def selftest():
    k = np.zeros((3, 3, 3), bool); k[1, 1, 1] = True
    f, o = exposed_faces(k)
    assert len(f) == 6 and (o == 1).all()
    lo, hi = f.reshape(-1, 3).min(0), f.reshape(-1, 3).max(0)
    assert (lo == 1).all() and (hi == 2).all()
    k2 = np.zeros((3, 3, 4), bool); k2[1, 1, 1:3] = True
    assert len(exposed_faces(k2)[0]) == 10
    nb = face_neighbour(f, o)
    assert sorted(map(tuple, nb.tolist())) == sorted([(0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2)])
    print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1] == "test" else run(*sys.argv[1:5])

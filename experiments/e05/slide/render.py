"""Slide assets: CT -> learned material map + learned density map (U-Net u5a_wide, COPD val subject 16747)."""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, PowerNorm
from matplotlib.patches import Patch
from scipy import ndimage as ndi
d = np.load(sys.argv[1]); out = sys.argv[2]
names = list(d['names'])
GROUPS = [  # (label, colour, classes) - shown on the material map
    ('Lung parenchyma', '#9ecae1', ['lung_parenchyma', 'lung', 'fissure']),
    ('Emphysema',       '#08306b', ['emphysema']),
    ('Fat / soft tissue', '#f6d8a8', ['body', 'skin', 'esophagus']),
    ('Muscle',          '#c0504d', ['muscle']),
    ('Blood / vessels', '#7b2d8e', ['aorta', 'vessel']),
    ('Trabecular bone', '#e3b23c', [n for n in names if n.endswith('trabecular')]),
    ('Cortical bone',   '#f2f2f2', ['ribs_cortical', 'spine_cortical', 'sternum', 'scapulas']),
]
lut = np.zeros(256, np.uint8)
for gi, (_, _, cs) in enumerate(GROUPS, 1):
    for c in cs: lut[names.index(c)] = gi
TXT = '#333333'
for view in ['coronal', 'axial']:
    t = view[:2]
    body = ~np.isin(d[f'{t}_cls'], [0, 255])
    body &= (d[f'{t}_ct'] > -1000).any(1, keepdims=True)  # drop rows outside the reconstructed slab
    body = ndi.binary_fill_holes(ndi.binary_opening(body, iterations=2))
    lab, n = ndi.label(body); body = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    r, c = np.where(body); m = 6
    sl = (slice(r.min() - m, r.max() + m + 1), slice(c.min() - m, c.max() + m + 1))
    B = body[sl]
    ct = np.ma.masked_where(~B, d[f'{t}_ct'][sl].astype(float))
    mat = np.ma.masked_where(~B, lut[d[f'{t}_pcls'][sl]])
    den = np.ma.masked_where(~B, d[f'{t}_pden'][sl].astype(float))
    h, w = B.shape; W = 5.0; H = W * h / w; strip = 1.05
    def fig(img, **kw):
        f = plt.figure(figsize=(W, H + strip), dpi=300)
        a = f.add_axes([0, strip / (H + strip), 1, H / (H + strip)]); a.axis('off')
        a.imshow(img, interpolation='nearest' if kw.get('cmap') is cmat else 'bilinear', **kw)
        return f
    cmat = ListedColormap(['#000000'] + [g[1] for g in GROUPS])
    jobs = {}
    f = fig(ct, cmap='gray', vmin=-1000, vmax=400)
    f.text(0.5, 0.80 * strip / (H + strip), 'CT', ha='center', va='center', fontsize=20, color=TXT, weight='bold'); jobs['ct'] = f
    f = fig(mat, cmap=cmat, vmin=-0.5, vmax=len(GROUPS) + 0.5)
    f.legend(handles=[Patch(fc=g[1], ec='#888888', lw=0.5, label=g[0]) for g in GROUPS] + [Patch(fc='#000000', ec='#888888', lw=0.5, label='Air (airways)')], loc='lower center',
             bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=7.5, handlelength=1.2, columnspacing=1.0, labelcolor=TXT)
    f.text(0.5, 0.80 * strip / (H + strip), 'Material map', ha='center', va='center', fontsize=20, color=TXT, weight='bold'); jobs['materials'] = f
    norm = PowerNorm(0.5, 0, 1.6)
    f = fig(den, cmap='magma', norm=norm)
    cax = f.add_axes([0.2, 0.17 * strip / (H + strip), 0.6, 0.07 * strip / (H + strip)])
    cb = f.colorbar(plt.cm.ScalarMappable(norm, 'magma'), cax=cax, orientation='horizontal', ticks=[0, 0.1, 0.3, 0.6, 1.0, 1.6])
    cb.ax.tick_params(labelsize=8, colors=TXT, length=2); cb.outline.set_linewidth(0.4)
    cb.set_label('g/cm³', fontsize=8, color=TXT, labelpad=1)
    f.text(0.5, 0.80 * strip / (H + strip), 'Density map', ha='center', va='center', fontsize=20, color=TXT, weight='bold'); jobs['density'] = f
    for k, f in jobs.items():
        f.savefig(f'{out}/{view}_{k}.png', facecolor='white')
        f.savefig(f'{out}/{view}_{k}_transparent.png', transparent=True)
        plt.close(f)
    # image only, no label / legend / colorbar strip
    for k, img, kw in [('ct', ct, dict(cmap='gray', vmin=-1000, vmax=400)), ('materials', mat, dict(cmap=cmat, vmin=-0.5, vmax=len(GROUPS) + 0.5)),
                       ('density', den, dict(cmap='magma', norm=norm))]:
        rgba = plt.get_cmap(kw['cmap'])((kw['norm'] if 'norm' in kw else matplotlib.colors.Normalize(kw['vmin'], kw['vmax']))(img.filled(0)))
        rgba[..., 3] = B
        up = np.repeat(np.repeat(rgba, 4, 0), 4, 1) if k == 'materials' else ndi.zoom(rgba, (4, 4, 1), order=1).clip(0, 1)
        plt.imsave(f'{out}/{view}_{k}_bare.png', up)
print('ok')

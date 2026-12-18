import numpy as np, json, sys
W='/scratch/railabs/yb107/research-output/truect-copd-density/results'
sid=sys.argv[1]; T=f'{W}/e00/targets/{sid}'; P=f'{W}/e05/organ_eval/pred/u5a_wide/{sid}'
L=lambda p: np.load(p, mmap_mode='r')
ct,cls,den,pc,pd=L(f'{T}/ct.npy'),L(f'{T}/cls.npy'),L(f'{T}/density.npy'),L(f'{P}_cls.npy'),L(f'{P}_density.npy')
print(ct.shape, pc.shape)
meta=json.load(open(f'{T}/meta.json')); print(list(meta.keys()))
names=meta.get('classes') or meta.get('labels')
ie=names.index('emphysema'); il=names.index('lung_parenchyma')
zs=range(0,cls.shape[0],4)
sc=[((cls[z]==ie).sum(),(cls[z]==il).sum()) for z in zs]
za=max(zip(zs,sc),key=lambda t:t[1][0]+0.3*t[1][1])[0]
ys=range(0,cls.shape[1],4)
yc=max(ys,key=lambda y:((cls[:,y]==il)|(cls[:,y]==ie)).sum())
print('axial z',za,'coronal y',yc)
out={'names':np.array(names),'sp':np.array(meta.get('spacing',[0,0,0]),float)}
for tag,sl in [('ax',(za,)),('co',(slice(None),yc))]:
    for k,a in [('ct',ct),('cls',cls),('den',den),('pcls',pc),('pden',pd)]:
        out[f'{tag}_{k}']=np.asarray(a[sl])
np.savez_compressed(f'{W}/../tmp_slide_{sid}.npz',**out)

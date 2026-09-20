"""Corner and centre localisation accuracy -- the project's actual deliverable.

    PDP_CKPT=runs/x/best.pt PDP_PRESET=a53c python scripts/corner_acc.py

Reports median and p90 error for both, and corner error normalised by module
size.  The number to watch first is not the error but the RADIUS: a corner
head that has collapsed predicts a radius well below the true one and its
error then sits at the "all corners on the centre" baseline, which looks like
a merely-inaccurate head rather than a broken one.
"""
import os, numpy as np, torch
from pdp.datagen.render import make_sample
from pdp.datagen.degrade import DegradeConfig, degrade
from pdp.model.pdpnet import build
from pdp.model.decode import decode_with_corners
from pdp.geometry import apply_h, capstone_corners_module

CKPT = os.environ.get("PDP_CKPT")
if not CKPT:
    raise SystemExit("set PDP_CKPT=<path to a *c preset checkpoint>")
PRESET = os.environ.get("PDP_PRESET", "rf120c")
m=build(PRESET); m.load_state_dict(torch.load(CKPT,map_location="cpu",
    weights_only=False)["model"]); m.eval()

print(f"{'sev':>5}{'n':>5}{'centre p50':>12}{'centre p90':>12}"
      f"{'corner p50':>12}{'corner p90':>12}{'corner/mod p50':>16}"
      f"{'pred radius':>14}{'true rad':>12}")
for sev in (0.0, 0.3, 0.6):
    rng=np.random.default_rng(600+int(sev*10))
    ce=[]; co=[]; con=[]; pr=[]; gr=[]; n=0
    while n < 200:
        s=make_sample(rng,120,120,version_range=(1,4),module_px_range=(2.5,5.5),
                      max_tilt_deg=30,require_full_symbol=True,contrast=(0.05,0.95))
        img=s.image if sev==0 else degrade(s.image,rng,DegradeConfig(),sev,s.centers,s.module_px)
        n+=1
        with torch.no_grad():
            pts,cors,sc=decode_with_corners(
                m(torch.from_numpy(img.astype(np.float32))[None,None]),k=3,stride=4)
        p=pts[0].numpy(); q=cors[0].numpy(); v=sc[0].numpy()
        gt_q=apply_h(s.homography, capstone_corners_module(s.version).reshape(-1,2)).reshape(3,4,2)
        for j in range(3):
            if v[j] < 0.5: continue
            k=int(np.argmin(np.linalg.norm(s.centers-p[j],axis=1)))
            d=np.linalg.norm(s.centers[k]-p[j])
            if d > 3.0: continue                      # not a match
            ce.append(d)
            # corners are ordered in module space; compare element-wise
            e=np.linalg.norm(q[j]-gt_q[k],axis=1)
            co.extend(e.tolist()); con.extend((e/s.module_px).tolist())
            # radius check: a collapsed head predicts far too small a radius
            pr.append(float(np.linalg.norm(q[j]-p[j][None],axis=1).mean()))
            gr.append(float(np.linalg.norm(gt_q[k]-s.centers[k][None],axis=1).mean()))
    f=lambda a,p: np.percentile(a,p) if len(a) else float("nan")
    print(f"{sev:>5.1f}{n:>5}{f(ce,50):>12.3f}{f(ce,90):>12.3f}"
          f"{f(co,50):>12.3f}{f(co,90):>12.3f}{f(con,50):>16.3f}"
          f"{f(pr,50):>14.2f}{f(gr,50):>12.2f}")

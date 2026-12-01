"""Design prompts by GEOMETRY ONLY. No labels, no accuracy -- just how far
apart CLIP places the four class anchors. Scoring comes afterwards."""
import torch, clip, numpy as np
cm,_=clip.load('ViT-B/32',device='cpu',download_root='.clip_cache'); cm.eval()
C=['wheat','flax','fallow','barley']

V={
 'bare': ["wheat","flax","fallow land","barley"],

 'phenology (current)': [
   "a field of spring wheat ripening in late summer",
   "a field of blue flowering flax",
   "bare fallow farmland left unplanted",
   "a field of spring barley ripening in midsummer"],

 'A distinct syntax': [
   "golden bread wheat standing tall before harvest",
   "blue flax flowers over slender green stems",
   "bare brown soil, nothing planted this season",
   "bristly bearded barley awns drooping over"],

 'B visual detail': [
   "dense amber heads of bread wheat",
   "pale blue petals of a flowering linseed crop",
   "ploughed empty ground with no vegetation",
   "long whiskered barley spikes bending down"],

 'C zero lexical overlap': [
   "bread grain cultivation, amber coloured",
   "linseed in flower, blue petals",
   "uncultivated bare earth, resting ground",
   "malting cereal with whiskers, early maturing"],

 'D crop + different framing': [
   "wheat",
   "flax plants flowering blue in midsummer",
   "an empty unplanted agricultural plot",
   "barley, a bearded cereal harvested before the wheat"],
}

print(f"{'variant':<22}{'mean':>7}{'min':>7}{'WHEAT-BARLEY':>14}{'wheat-flax':>12}{'flax-fallow':>13}")
print('-'*76)
res={}
for nm,names in V.items():
    with torch.no_grad(): W=cm.encode_text(clip.tokenize(names)).float()
    W=W/W.norm(dim=-1,keepdim=True); G=(W@W.T).numpy()
    off=G[~np.eye(4,dtype=bool)]
    res[nm]=G
    print(f"{nm:<22}{off.mean():7.3f}{off.min():7.3f}{G[0,3]:14.3f}{G[0,1]:12.3f}{G[1,2]:13.3f}")
print('-'*76)
print("lower = better separated.  0.595 = 'a field of wheat' vs 'a cat on a sofa' (unrelated)")
print()
best=min(res, key=lambda k: res[k][0,3])
print(f"best wheat-barley separation: '{best}'  ({res[best][0,3]:.3f})")
print(f"\nfull matrix for {best}:")
for s in V[best]: print(f"    {s}")
print(f"\n    {'':<9}"+"".join(f"{c:>9}" for c in C))
for i,c in enumerate(C):
    print(f"    {c:<9}"+"".join(f"{res[best][i,j]:9.3f}" for j in range(4)))

"""Compare the Kotlin/LiteRT outputs with saved reference vectors and rankings."""
import csv
import json
import hashlib
import sys
from pathlib import Path
import numpy as np

local, work, manifest, out = map(Path, sys.argv[1:])
def table(path):
    return list(csv.DictReader(path.open(), delimiter='\t'))
def unit(a):
    a = np.asarray(a, np.float64)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    assert np.all(np.isfinite(n) & (n>0))
    return a/n
def load_vector(key):
    v = np.fromfile(work/f'vectors/{key}.f32','<f4')
    assert v.shape == (1024,)
    return v
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
assert digest(local/'out/phrase-targets.tsv') == (local/'evidence/phrase-lock.sha256').read_text().split()[0]
photo_rows=table(local/'out/photos.tsv')
all_ids=[p['id'] for p in photo_rows]
eligible=[p for p in table(manifest) if p['decision']=='include']
kept=[p['id'] for p in eligible]
for p in eligible:
    assert digest(manifest.parent/f"photos/{p['id']}.jpg") == p['sha256'] == photo_rows[all_ids.index(p['id'])]['SHA-256']
queries=table(local/'out/phrase-targets.tsv')
indices=[all_ids.index(pid) for pid in kept]
reference_imgs=unit(np.load(local/'out/image-embeddings.npy'))
reference_queries=unit(np.load(local/'out/text-embeddings.npy'))
groups=[('photo',kept,reference_imgs[indices]),('phrase',[q['phrase_id'] for q in queries],reference_queries)]
checks=np.load(local/'out/publisher-reference.npz')['query_ids']
groups.append(('check',['check-'+key for key in checks],unit(np.load(local/'out/check-text-embeddings.npy'))))
stats={}
with (out/'cosines.tsv').open('w') as f:
    f.write('kind\tid\tcosine\n')
    for name,ids,expected in groups:
        values=np.sum(unit([load_vector(i) for i in ids])*expected,axis=1)
        stats[name]=dict(n=len(ids),min=float(values.min()),id=ids[int(values.argmin())],pass_count=int((values>=.999).sum()))
        for key,val in zip(ids,values,strict=True): f.write(f'{name}\t{key}\t{val:.15f}\n')
ranks=json.loads((work/'linux-ranks.json').read_text())
source=json.loads((local/'out/rankings.json').read_text())
changes=[]
pass_count=0
with (out/'ranks.tsv').open('w') as f:
    f.write('phrase_id\ttarget\told_rank\tshipped_rank\tshipped_top3\tremoved_from_original_top3\tsurviving_ids_reordered\n')
    for i,(q,original) in enumerate(zip(queries,source,strict=True)):
        qid,target=q['phrase_id'],q['target_id']
        actual=ranks[qid]
        assert actual['query']==q['phrase']==original['phrase']
        order=[hit['id'] for hit in actual['hits']]
        assert len(order)==len(kept) and set(order)==set(kept)
        full_order=[all_ids[j] for j in np.argsort(-(reference_imgs@reference_queries[i]),kind='stable')]
        assert full_order[:3]==[p['id'] for p in original['top']]
        remaining=[x for x in full_order if x in kept]
        rank=order.index(target)+1 if target in order else None
        if rank==1: pass_count+=1
        mismatch=[j for j,(a,b) in enumerate(zip(order,remaining,strict=True)) if a!=b]
        changes.append(dict(phrase_id=qid,phrase=q['phrase'],target=target,old_rank=original['rank'],rank=rank,
                            old_top3=full_order[:3],new_top3=order[:3],
                            reordered_positions=[dict(rank=j+1,expected=remaining[j],actual=order[j]) for j in mismatch],
                            shifted_after_removal=[dict(id=key,old=full_order.index(key)+1,new=j+1) for j,key in enumerate(remaining) if full_order[j]!=key]))
        removed=','.join(x for x in full_order[:3] if x not in kept)
        top=','.join(order[:3])
        f.write(f'{qid}\t{target}\t{original["rank"]}\t{rank or "absent"}\t{top}\t{removed}\t{len(mismatch)}\n')
(out/'rank-changes.json').write_text(json.dumps(changes,indent=2)+'\n')
stats['ranks']={'n':len(queries),'target_first':pass_count,'missing':[c['phrase_id'] for c in changes if c['rank'] is None]}
(out/'check2.json').write_text(json.dumps(stats,indent=2)+'\n')
print(json.dumps(stats,indent=2))
sys.exit(0 if pass_count==40 and all(v['pass_count']==v['n'] for k,v in stats.items() if k!='ranks') else 2)

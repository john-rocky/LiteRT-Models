"""Generate JVM fixtures from the pinned example and the measured run."""
import csv, sys, shutil
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
model, local, work = map(Path,sys.argv[1:])
sys.path.insert(0,str(model.resolve()))
from example import image_pixels, text_inputs
work.mkdir(exist_ok=True,parents=True)
(work/'inputs').mkdir(exist_ok=True)
(work/'reference').mkdir(exist_ok=True)
def table(path):
    return list(csv.DictReader(path.open(),delimiter='\t'))
photos = table(local/'out/photos.tsv')
(work/'photo-directory.txt').write_text(str((local/'out/photos').resolve())+'\n')
with (work/'reference-photos.tsv').open('w') as f:
    for photo in photos:
        if photo['id'] not in {'016','092','159','176','187'}:
            f.write(f"{photo['id']}\t{photo['SHA-256']}\n")
queries = table(local/'out/phrase-targets.tsv')
check = np.load(local/'out/publisher-reference.npz',allow_pickle=False)['query_ids']
lookup = {q['phrase_id']:q for q in queries}
shutil.copyfile(model/'tokenizer.json',work/'tokenizer.json')
tokenizer=Tokenizer.from_file(str(model/'tokenizer.json'))
with (work/'queries.tsv').open('w') as f:
    for key,q in [(q['phrase_id'],q) for q in queries]+[('check-'+qid,lookup[qid]) for qid in check]:
        inputs=text_inputs(tokenizer,q['phrase'])
        f.write(f"{key}\t{q['phrase']}\n")
        prefix=work/'reference'/key
        np.concatenate([inputs['input_ids'],inputs['attention_mask']],axis=1).astype('<i4').tofile(prefix.with_suffix('.tokens'))
for pid in ['001','003','011','014','035','043','061','085','132','153','185','200']:
    image=image_pixels(local/f'out/photos/{pid}.jpg')
    _,h,w=image.shape
    pixels=np.zeros((3,448,448),'<f4')
    pixels[:,:h,:w]=image
    patch=np.zeros((32,32),'<i4')
    patch[:h//14,:w//14]=1
    sources=np.arange(256,dtype='<i4').reshape(16,16)[:h//28,:w//28].flatten()
    mask=(np.arange(1024)<len(sources)).astype('<i4')
    with (work/f'reference/{pid}.frame').open('wb') as f:
        for array in (pixels,patch,mask,sources): array.tofile(f)

"""Generate JVM token fixtures from the downloaded tokenizers with special tokens and no padding."""
import csv
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

app = Path(__file__).resolve().parents[1] / "app/src"
resources = app / "test/resources"
models = Path(sys.argv[1])


def table(path, column):
    with path.open() as source:
        return {r["id"]: r[column] for r in csv.DictReader(source, delimiter="\t")}


notes = table(app / "main/assets/notes.tsv", "text")
queries = table(resources / "questions.tsv", "question")
scores = json.loads((resources / "litert-scores.json").read_text())
encoders = {}
for kind in ("embed", "rerank"):
    encoder = Tokenizer.from_file(str(models / kind / "tokenizer.json"))
    encoder.no_padding()
    encoder.no_truncation()
    encoders[kind] = encoder
with (resources / "token-ids.tsv").open("w") as out:
    for kind, encoder in encoders.items():
        for key, text in {**notes, **queries}.items():
            print(kind, key, ",".join(map(str, encoder.encode(text).ids)), sep="\t", file=out)
        for qid, query in queries.items():
            for nid in scores[qid]["probability"]:
                ids = encoder.encode(query, notes[nid], add_special_tokens=True).ids
                print(kind, qid + "/" + nid, ",".join(map(str, ids)), sep="\t", file=out)
lengths = [(len(encoders["rerank"].encode(q, n).ids), qid, nid)
           for qid, q in queries.items() for nid, n in notes.items()]
print("Checked all", len(lengths), "pairs. Longest (tokens, question, note):", max(lengths))
print("Longest single:", max(len(encoders["embed"].encode(t).ids) for t in [*notes.values(), *queries.values()]))

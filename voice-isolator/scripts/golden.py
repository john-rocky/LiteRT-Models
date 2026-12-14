"""Generate the JVM parity corpus with the pinned publisher package and LiteRT 2.3.0."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import soundfile as sf
import torch
from inworld.voice_isolation.audio import load_audio, resample
from inworld.voice_isolation.isolator import VoiceIsolator
from ai_edge_litert.compiled_model import CompiledModel, CpuOptions, HardwareAccelerator, Options

p = argparse.ArgumentParser()
for name in ("inputs", "checkpoint", "model", "out"):
    p.add_argument("--" + name, type=Path, required=True)
args = p.parse_args()
sys.path.insert(0, str(args.inputs.resolve()))
from host import GraphHost
from common import BINS, FRAMES

def score(x, ref):
    x, ref = x.reshape(-1).astype("float64"), ref.reshape(-1).astype("float64")
    assert x.shape == ref.shape and np.isfinite(x).all()
    signal = ref * (x @ ref / (ref @ ref))
    return 10 * np.log10(np.sum(signal**2) / np.maximum(np.sum((x-signal)**2), 1e-300))

torch.set_num_threads(8)
out = args.out
out.mkdir(parents=True, exist_ok=True)
pub = VoiceIsolator(str(args.checkpoint.resolve()), device="cpu", precision="fp32", mode="offline")
config = pub.model.config
names = list(json.loads((args.inputs / "reference/manifest.json").read_text())["clips"])
def source(name):
    return args.inputs / "inputs" / (("demo/" + name + ".wav") if name.startswith("sample") else name + "/input.wav")
results = {}
for name in names:
    folder = out / name
    folder.mkdir(exist_ok=True)
    wav, rate = load_audio(str(source(name)))
    y = pub.isolate(wav, rate, output_sample_rate=48000).numpy()
    db = score(y, np.load(args.inputs / "reference" / (name + ".npy")))
    print(f"publisher {name} {db:.6f} dB", flush=True)
    assert db >= 60
    np.save(folder / "publisher.npy", y)
    results[name] = {"publisher_db": db}
del pub
options = Options(hardware_accelerators=HardwareAccelerator.CPU, cpu_options=CpuOptions(num_threads=8))
with CompiledModel.from_file(str(args.model), options=options) as model:
    sig = "serving_default"
    inputs = {n: model.create_input_buffer_by_name(sig, n) for n in ("spectrum", "valid_frames")}
    outputs = {"decoder_raw": model.create_output_buffer_by_name(sig, "decoder_raw")}
    for name in names:
        folder = out / name
        windows = []
        def run(spectrum, valid):
            i = len(windows)
            for n, x in (("spectrum", spectrum), ("valid_frames", valid)):
                np.save(folder / f"{i}-{n}.npy", x.numpy())
                inputs[n].write(x.numpy())
            model.run_by_name(sig, inputs, outputs)
            raw = outputs["decoder_raw"].read(BINS * FRAMES * 4, np.float32).reshape(1,BINS,FRAMES,4)
            np.save(folder / f"{i}-decoder_raw.npy", raw)
            windows.append(int(valid.sum().item()))
            return torch.from_numpy(raw)
        wav, rate = load_audio(str(source(name)))
        y = GraphHost(config, run).enhance(wav).numpy()
        results[name].update(windows=windows, graph_db=score(y,np.load(folder / "publisher.npy")))
        print("litert", name, results[name], flush=True)

for rate in (44100, 16000):
    rng = np.random.default_rng(rate)
    t = np.arange(rate+7) / rate
    stereo = np.stack([.28*np.sin(2*np.pi*920*t), .11*np.cos(2*np.pi*1710*t)],axis=1)
    stereo += rng.normal(0,.05,stereo.shape)
    path = out / f"stereo-{rate}.wav"
    sf.write(path, stereo, rate, subtype="PCM_16")
    mono, sr = load_audio(str(path))
    np.save(out / f"mono-{rate}.npy", mono.numpy())
    np.save(out / f"resampled-{rate}.npy", resample(mono, sr, 48000).numpy())
(out / "manifest.json").write_text(json.dumps(results,indent=2)+"\n")

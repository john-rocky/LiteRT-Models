"""The LiteRT files of one TinyASR language pack.

    python convert.py ja out/ja        # a name under checkpoints/float32 in TelegramMessenger/TinyASR

encoder_fp16.tflite            for a GPU: the author's 32-bit weights in 16 bits
encoder_int4.tflite            for a CPU: the author's own 4-bit weights, with one scale for 64 weights
decoder.tflite, joiner.tflite  for a CPU: the author's 8-bit weights, with one scale for each row

Both encoders hold one signature for each window (encode_5s, encode_10s, encode_20s) and one copy of the weights.
"""
import argparse
import copy
import gzip
import json
import os
import tempfile

import litert_torch
import numpy as np
import torch
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter
from ai_edge_quantizer import qtyping as T
from ai_edge_quantizer import quantizer
from huggingface_hub import hf_hub_download, snapshot_download

import zapformer
import zipformer

SOURCE, REVISION = "TelegramMessenger/TinyASR", "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
WINDOWS = {"encode_5s": 248, "encode_10s": 496, "encode_20s": 1000}  # steps of 20 ms, whole numbers of 8

OP, GROUPS = T.TFLOperationName, T.QuantGranularity
ROUND, CAST = "min_max_uniform_quantize", "float_casting"


def integer(bits, granularity):
    weight = T.TensorQuantizationConfig(num_bits=bits, symmetric=True, granularity=granularity)
    return T.OpQuantizationConfig(weight_tensor_config=weight, compute_precision=T.ComputePrecision.INTEGER, explicit_dequantize=False)


HALF = T.OpQuantizationConfig(
    weight_tensor_config=T.TensorQuantizationConfig(num_bits=16, dtype=T.TensorDataType.FLOAT), compute_precision=T.ComputePrecision.FLOAT)
EIGHT = integer(8, GROUPS.CHANNELWISE)
FOUR = integer(4, GROUPS.BLOCKWISE_64)


def quantize(source, target, rules):
    q = quantizer.Quantizer(source)
    for where, operation, config, how in rules:
        q.update_quantization_recipe(where, operation, config, algorithm_key=how)
    q.quantize().export_model(target, overwrite=True)


def prepare(net):
    """Constants that are views are mixed up by litert-torch 0.9.4, and a group of 64 zeros has no 4-bit scale."""
    for w in (*net.parameters(), *net.buffers()):
        w.data = w.data.contiguous().clone()
    for m in net.modules():
        if isinstance(m, torch.nn.Linear) and m.weight.shape[1] % 64 == 0:
            w = m.weight.data.reshape(m.weight.shape[0], -1, 64)
            w[..., 0][w.abs().amax(2) < 1e-4] = 5e-4
    return net.eval()


def check(path, key, net, inputs, least=80):
    """Stops when the file does not compute what the network computes, down to an error of `least` dB below the answer."""
    run = Interpreter(path, num_threads=os.cpu_count()).get_signature_runner(key)
    out = run(**{f"args_{i}": x.contiguous().numpy() for i, x in enumerate(inputs)})
    with torch.no_grad():
        want = net(*inputs)
    for i, a in enumerate(want if isinstance(want, tuple) else (want,)):
        a, b = a.numpy(), out[f"output_{i}"]
        db = 10 * np.log10((a**2).sum() / max(((a - b) ** 2).sum(), 1e-20))
        print(f"  {key} output {i}: {db:.0f} dB", flush=True)
        if db < least:
            raise SystemExit(f"{path} differs from the network")


def exchange(source, target, pairs):
    """A copy of a float file with other weights. pairs: (network in the file, the same network with the other weights).

    The converter may have moved a constant factor into a weight. The other weight gets the same factor.
    """
    data, other = bytearray(open(source, "rb").read()), {}
    for a, b in pairs:
        for m, n in zip(a.modules(), b.modules()):
            if isinstance(m, (torch.nn.Linear, torch.nn.Embedding)) and m.weight.numel() > 256:
                w = m.weight.detach().numpy().reshape(-1)
                other[w.tobytes()] = (w, n.weight.detach().numpy().reshape(-1))
    model, left = schema.Model.GetRootAsModel(data, 0), set(other)
    for i in range(model.BuffersLength()):
        buffer = model.Buffers(i)
        if buffer.DataLength() < 1024:
            continue
        start = buffer._tab.Vector(buffer._tab.Offset(4))
        old = bytes(data[start : start + buffer.DataLength()])
        if old in other:
            data[start : start + len(old)] = other[old][1].tobytes()
            left.discard(old)
            continue
        for key, (w, changed) in other.items():
            if len(key) != len(old):
                continue
            x, v = np.frombuffer(old, "<f4").astype(np.float64), w.astype(np.float64)
            factor = float(x @ v) / float(v @ v)
            if abs(factor) > 1e-6 and np.abs(x - factor * v).max() < 1e-5 * np.abs(x).max():
                data[start : start + len(old)] = (factor * changed).astype("<f4").tobytes()
                left.discard(key)
                break
    if left:
        raise SystemExit(f"{len(left)} weights were not found in {source}")
    with open(target, "wb") as f:
        f.write(data)
    return len(other)


def mixed(net, rounded):
    """The network that a file for a CPU holds: rounded matrices, and everything else in 32 bits."""
    net = copy.deepcopy(net)
    for m, n in zip(net.modules(), rounded.modules()):
        if isinstance(m, (torch.nn.Linear, torch.nn.Embedding)) and m.weight.numel() > 256:
            m.weight.data = n.weight.data
    return net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pack")
    p.add_argument("out")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    folder = snapshot_download(SOURCE, revision=REVISION, allow_patterns=f"checkpoints/float32/{a.pack}/*")
    weights, config, _, _ = zapformer.from_checkpoint(os.path.join(folder, "checkpoints/float32", a.pack))
    family, language = (zapformer if config.get("arch") else zipformer), torch.eye(16)[:1]

    with tempfile.TemporaryDirectory(prefix="tinyasr") as tmp:
        with gzip.open(hf_hub_download(SOURCE, f"models/{a.pack}.tzf.gz", revision=REVISION)) as f, open(f"{tmp}/pack.tzf", "wb") as g:
            g.write(f.read())
        rounded, _, text, pieces = zapformer.from_tzf(f"{tmp}/pack.tzf")
        for key in ("decoder.embedding.weight", "joiner.output_linear.weight", "joiner.output_linear.bias"):
            if len(rounded[key]) >= len(weights[key]):
                rounded[key] = rounded[key][: len(weights[key])]  # the author's 4-bit file goes on with rows that no piece uses
            else:
                weights[key] = rounded[key].clone()  # Uzbek: the checkpoint still holds more languages, in another order
        for key in ("lang_embed.weight", "lang_dec.weight"):  # the same for the tables of languages
            if key in weights and len(rounded[key]) < len(weights[key]):
                rounded[key] = torch.cat((rounded[key], torch.zeros(len(weights[key]) - len(rounded[key]), rounded[key].shape[1])))
                weights[key] = rounded[key].clone()

        windows = {}
        for key, steps in WINDOWS.items():
            sound = (torch.randn(1, 2 * steps + 7, 80), (torch.arange(steps)[None] < steps * 3 // 4 // 8 * 8).float(), language)
            windows[key] = (*(prepare(family.Encoder(w, config, steps)) for w in (weights, rounded)), sound)
        decoders = [prepare(family.Decoder(w, config)) for w in (weights, rounded)]
        joiners = [prepare(family.Joiner(w)) for w in (weights, rounded)]
        n = getattr(decoders[0], "n", 0)  # the size of the decoder's memory, in packs that have one
        ids = torch.randint(1, 100, (1, config["context"]), dtype=torch.int32)
        memory = [torch.randn(1, n), torch.randn(1, n)] if n else []  # never one tensor twice: the converter would join the two inputs
        parts = {
            "encoder": windows,
            "decoder": {"serving_default": (*decoders, (ids, language, *memory))},
            "joiner": {"serving_default": (*joiners, (torch.randn(1, 512), torch.randn(1, 512))),
                       "four": (*joiners, (torch.randn(4, 512), torch.randn(4, 512)))},  # four candidate texts at once
        }
        for name, signatures in parts.items():
            print(name, flush=True)
            made = litert_torch
            for key, (net, _, inputs) in signatures.items():
                made = made.signature(key, net, inputs)
            made.convert().export(f"{tmp}/{name}.tflite")
            for key, (net, _, inputs) in signatures.items():
                check(f"{tmp}/{name}.tflite", key, net, inputs)
            exchange(f"{tmp}/{name}.tflite", f"{tmp}/{name}_rounded.tflite", [s[:2] for s in signatures.values()])

        layers = r".*(Ffn|Attn|Conv_c|Scores|Gated.*Linear_a).*"  # the layers that the author's file holds in 4 bits
        quantize(f"{tmp}/encoder.tflite", f"{a.out}/encoder_fp16.tflite",
                 [(".*", o, HALF, CAST) for o in (OP.FULLY_CONNECTED, OP.CONV_2D, OP.DEPTHWISE_CONV_2D)])
        quantize(f"{tmp}/encoder_rounded.tflite", f"{a.out}/encoder_int4.tflite",
                 [(".*", OP.FULLY_CONNECTED, EIGHT, ROUND), (layers, OP.FULLY_CONNECTED, FOUR, ROUND), (r".*Past.*", OP.FULLY_CONNECTED, HALF, CAST)])
        for name in ("decoder", "joiner"):
            quantize(f"{tmp}/{name}_rounded.tflite", f"{a.out}/{name}.tflite",
                     [(".*", OP.FULLY_CONNECTED, EIGHT, ROUND), (".*", OP.EMBEDDING_LOOKUP, EIGHT, ROUND)])
        print("the files for a CPU against the network with the author's rounded matrices", flush=True)
        for name, file in (("encoder", "encoder_int4"), ("decoder", "decoder"), ("joiner", "joiner")):
            for key, (net, rounded, inputs) in parts[name].items():
                check(f"{a.out}/{file}.tflite", key, mixed(net, rounded), inputs, 15)  # about 20 to 55 dB: a CPU rounds the inputs of the matrices to 8 bits
    with open(f"{a.out}/config.json", "w", encoding="utf-8") as f:
        json.dump({"runtime_config": config, "text_config": text}, f, ensure_ascii=False, indent=1)
    with open(f"{a.out}/tokens.json", "w", encoding="utf-8") as f:
        json.dump(pieces, f, ensure_ascii=False)
    for name in sorted(os.listdir(a.out)):
        print(f"{os.path.getsize(os.path.join(a.out, name)):>12,}  {name}")


if __name__ == "__main__":
    main()

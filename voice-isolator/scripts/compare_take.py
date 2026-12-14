"""Check one app take and its JSON on a Mac or Linux CPU, with Python's standard library."""
import argparse
import array
import ast
import json
import math
from pathlib import Path
import struct
import sys

def floats(raw):
    samples = array.array("f")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples

def reference(path):
    with path.open("rb") as f:
        if f.read(8) != b"\x93NUMPY\x01\x00":
            raise ValueError("Expected NPY version 1")
        header = ast.literal_eval(f.read(struct.unpack("<H", f.read(2))[0]).decode("ascii").strip())
        result = floats(f.read())
    if header != {"descr": "<f4", "fortran_order": False, "shape": (len(result),)}:
        raise ValueError(f"Unexpected reference header {header}")
    return result

def wav(path):
    data = path.read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE" or struct.unpack_from("<I",data,4)[0] + 8 != len(data):
        raise ValueError("Invalid RIFF/WAVE")
    offset = 12
    fmt = None
    while offset + 8 <= len(data):
        tag, size = struct.unpack_from("<4sI", data, offset)
        start = offset + 8
        if start + size > len(data):
            raise ValueError("Truncated chunk")
        if tag == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH",data,start)
        if tag == b"data" and fmt == (3,1,48000,192000,4,32):
            return floats(data[start:start+size])
        offset = start + size + (size % 2)
    raise ValueError("Expected 48 kHz mono float32 WAV")

def si_sdr(estimate, ref):
    if not ref or len(estimate) != len(ref):
        raise ValueError("Sample count mismatch")
    gain = sum(x*y for x,y in zip(estimate,ref)) / sum(y*y for y in ref)
    target_energy = sum((gain*y)**2 for y in ref)
    noise = sum((x-gain*y)**2 for x,y in zip(estimate,ref))
    if not math.isfinite(noise + target_energy) or target_energy <= 0:
        raise ValueError("Non-finite or silent result")
    return 10*math.log10(target_energy/noise) if noise else math.inf

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voice", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("record", type=Path)
    parser.add_argument("device_input")
    parser.add_argument("--play-log", type=Path, help="Verify the silent playhead sync marker from logcat")
    args = parser.parse_args()
    ref = reference(args.reference)
    score = si_sdr(wav(args.voice), ref)
    record = json.loads(args.record.read_text())
    print(json.dumps(record,ensure_ascii=False))
    count = 1 + math.ceil(max(0,len(ref)-384000)/288000)
    times = record["graph_ms"]
    checks = [
        record["backend"] == "GPU", record["input_file"] == args.device_input,
        record["windows"] == len(times) == count, abs(record["audio_seconds"] - len(ref)/48000) < 1e-8,
        all(math.isfinite(v) and v > 0 for v in times), math.isfinite(record["total_ms"]),
        record["total_ms"] >= sum(times), score >= 20,
        Path(record["voice_file"]).name == args.voice.name,
    ]
    if args.play_log:
        epoch = record.get("play_start_epoch_ms")
        marker = f"PLAY_START {epoch} {record['voice_file']}"
        checks.extend([record.get("silent_play") is True, isinstance(epoch, int) and epoch > 0,
                       any(line.endswith(marker) for line in args.play_log.read_text().splitlines())])
        print(marker)
    print(f"{args.voice.name} · {len(ref)} samples · SI-SDR {score:.2f} dB")
    if not all(checks):
        sys.exit("FAIL: GPU backend, take metadata, timing or SI-SDR threshold")

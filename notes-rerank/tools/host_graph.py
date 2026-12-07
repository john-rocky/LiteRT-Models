"""Execute Kotlin-prepared tensors on Linux. One JSON request and response per graph call."""
import json
import os
import resource
import sys
from pathlib import Path

resource.setrlimit(resource.RLIMIT_AS, (24 << 30, 24 << 30))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "4"

import numpy as np
from ai_edge_litert.compiled_model import CompiledModel, CpuOptions, HardwareAccelerator, Options

models = Path(sys.argv[1])
graphs = {}
options = Options(hardware_accelerators=HardwareAccelerator.CPU, cpu_options=CpuOptions(num_threads=4))
for line in sys.stdin:
    path, signature, output, size, ids, mask = json.loads(line)
    if path not in graphs:
        model = CompiledModel.from_file(str(models / path), options=options)
        assert list(model.get_signature_list()) == [signature], (path, signature, model.get_signature_list())
        inputs = {name: model.create_input_buffer_by_name(signature, name)
                  for name in ("input_ids", "attention_mask")}
        outputs = {output: model.create_output_buffer_by_name(signature, output)}
        graphs[path] = model, signature, inputs, outputs, output
    model, signature, inputs, outputs, output = graphs[path]
    inputs["input_ids"].write(np.array([ids], dtype=np.int32))
    inputs["attention_mask"].write(np.array([mask], dtype=np.float32))
    model.run_by_name(signature, inputs, outputs)
    print(json.dumps(outputs[output].read(size, np.float32).tolist(), allow_nan=False), flush=True)

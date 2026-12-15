"""Binary stdio bridge to the Linux release of the Android app's two graphs.

The caller supplies all tensor values, including packed rows. Each response
contains one graph output. A failed call terminates the stream.
"""
import sys
from pathlib import Path
import numpy as np
from ai_edge_litert.interpreter import Interpreter

models = Path(sys.argv[1])
current = None
runner = None
def tensor(dtype, shape):
    size = int(np.prod(shape)) * 4
    raw = sys.stdin.buffer.read(size)
    if len(raw) != size: raise EOFError('Incomplete input tensor')
    return np.frombuffer(raw,dtype=dtype).reshape(shape)

for code in iter(lambda: sys.stdin.buffer.read(1), b''):
    family = 'text' if code == b'T' else 'vision'
    if current != family:
        del runner
        runner = Interpreter(model_path=str(models/f'{family}-fp16.tflite'),num_threads=4)
        current = family
    if code == b'T':
        signature = 'text'
        args = dict(input_ids=tensor('<i4',(1,144)), attention_mask=tensor('<i4',(1,144)))
        output = 'embedding'
    elif code == b'V':
        signature = 'vision_rows'
        args = dict(pixels=tensor('<f4',(1,3,448,448)), patch_valid=tensor('<i4',(32,32)))
        output = 'merged'
    elif code == b'P':
        signature = 'vision_pool'
        args = dict(rows=tensor('<f4',(1024,1024)), row_valid=tensor('<i4',(1024,)))
        output = 'embedding'
    else: raise ValueError(f'Bad graph code {code!r}')
    data = runner.get_signature_runner(signature)(**args)[output]
    assert np.isfinite(data).all()
    sys.stdout.buffer.write(data.astype('<f4',copy=False).tobytes())
    sys.stdout.buffer.flush()

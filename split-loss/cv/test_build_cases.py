import base64

import numpy as np
from cv.build_cases import encode


def test_decoding_sparse_sections():
    rng = np.random.default_rng(77)
    for arr in [np.zeros((240, 240), np.uint8), rng.integers(16, size=(72, 131), dtype=np.uint8)]:
        data = base64.b64decode(encode(base64.b64encode(arr)))
        out = bytearray()
        for j in range(0, len(data), 3):
            out.extend([data[j]] * (data[j+1] + 256*data[j+2]))
        assert out == arr.tobytes()

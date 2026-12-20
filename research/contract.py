"""Validate both ONNX metadata and concrete output tensors across ORT builds."""

import numpy as np


def check_signature(session):
    inputs = [(p.name, p.type, p.shape) for p in session.get_inputs()]
    outputs = [(p.name, p.type, p.shape) for p in session.get_outputs()]
    if inputs != [("image", "tensor(uint8)", [1, 720, 1280, 3])]:
        raise ValueError(f"Unexpected input: {inputs}")
    # The released protobuf names the terrain dimension. Some ORT versions
    # resolve it to 1 at load time. Always verify the actual arrays below.
    if (
        len(outputs) != 2
        or outputs[0] != ("signal", "tensor(int64)", [1])
        or outputs[1][:2] != ("terrain", "tensor(int64)")
        or outputs[1][2] not in ([1], ["Castterrain_dim_0"])
    ):
        raise ValueError(f"Unexpected outputs: {outputs}")


def infer(session, image):
    result = session.run(["signal", "terrain"], {"image": image})
    if len(result) != 2 or any(t.dtype != np.int64 or t.shape != (1,) for t in result):
        raise ValueError(
            f"Expected two int64[1] arrays, got {[(t.dtype, t.shape) for t in result]}"
        )
    if int(result[0][0]) not in range(4) or int(result[1][0]) not in range(6):
        raise ValueError("Out-of-range observation")
    return result

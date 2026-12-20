"""StepSignal v5.1. One RGB image in, two categorical observations out."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).resolve().parent / "models/stepsignal-v5.1.onnx"
DIGEST = "ad1fa2a6dbb8e94fad21d33164517555441dcd5659322ae123393b5daf9fb5df"
SIGNALS = ("none", "red", "green", "uncertain")
TERRAINS = ("unknown", "flat", "stairs_up", "stairs_down", "curb_up", "curb_down")


def prepare(rgb):
    """Match the benchmark: uint8 RGB HWC, aspect fit with 114 padding."""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
    ):
        raise ValueError("Expected RGB uint8 [height,width,3]")
    h, w = rgb.shape[:2]
    if not h or not w:
        raise ValueError("Empty image")
    if (h, w) == (720, 1280):
        return np.ascontiguousarray(rgb[None])
    scale = min(1280 / w, 720 / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (1280 - nw) // 2, (720 - nh) // 2
    out = np.full((1, 720, 1280, 3), 114, dtype=np.uint8)
    out[0, y : y + nh, x : x + nw] = cv2.resize(
        rgb, (nw, nh), interpolation=cv2.INTER_LINEAR
    )
    return out


class StepSignal:
    def __init__(self):
        blob = MODEL.read_bytes()
        if sha256(blob).hexdigest() != DIGEST:
            raise ValueError(
                "Unexpected model checksum. Restore the unmodified release file."
            )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            blob, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inputs = [(p.name, p.type, p.shape) for p in self.session.get_inputs()]
        outputs = [(p.name, p.type, p.shape) for p in self.session.get_outputs()]
        if inputs != [("image", "tensor(uint8)", [1, 720, 1280, 3])] or outputs != [
            ("signal", "tensor(int64)", [1]),
            ("terrain", "tensor(int64)", [1]),
        ]:
            raise ValueError("Unexpected StepSignal I/O signature")

    def predict(self, rgb):
        """Return (signal, terrain). No value is a permission to cross."""
        raw = self.session.run(["signal", "terrain"], {"image": prepare(rgb)})
        signal, terrain = (int(v.item()) for v in raw)
        if signal not in range(4) or terrain not in range(6):
            raise ValueError("Invalid output")
        return signal, terrain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("photo", type=Path, nargs="?")
    group.add_argument(
        "--smoke",
        action="store_true",
        help="Validate the graph with black and white images",
    )
    args = parser.parse_args()
    model = StepSignal()
    if args.smoke:
        for value in (0, 255):
            observed = model.predict(np.full((720, 1280, 3), value, np.uint8))
            if observed != (0, 0):
                raise RuntimeError(f"Smoke mismatch for input {value}: {observed}")
            print(f"RGB {value}: signal=0 terrain=0")
        print("OK", DIGEST, ort.__version__)
        return
    raw = np.frombuffer(args.photo.read_bytes(), np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if bgr is None:
        parser.error("Cannot decode the supplied image")
    s, t = model.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    print(
        json.dumps(
            dict(
                signal=s, terrain=t, signal_label=SIGNALS[s], terrain_label=TERRAINS[t]
            )
        )
    )


if __name__ == "__main__":
    main()

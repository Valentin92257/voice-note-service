"""Export GigaAM RNN-T and its speech detector from the official local checkpoints."""
from pathlib import Path
import sys

import gigaam
import torch


def main(checkpoints, output):
    output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    for model_name in ("v4_rnnt", "vad"):
        model = gigaam.load_model(model_name, device="cpu", download_root=str(checkpoints))
        model.to_onnx(str(output))
        del model
        print(f"Exported {model_name}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

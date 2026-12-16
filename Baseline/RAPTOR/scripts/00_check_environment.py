from __future__ import annotations

import json
import sys

import numpy
import openai
import sentence_transformers
import sklearn
import torch
import transformers
import umap


def main() -> None:
    print(
        json.dumps(
            {
                "status": "ENVIRONMENT_OK",
                "python": sys.executable,
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "numpy": numpy.__version__,
                "transformers": transformers.__version__,
                "sentence_transformers": sentence_transformers.__version__,
                "scikit_learn": sklearn.__version__,
                "umap": umap.__version__,
                "openai": openai.__version__,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Load the GNN weights shipped with the add-on."""

import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def load_layers():
    path = Path(__file__).with_name("gnn_model.json")
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        model = artifact["models"]["gnn"]
        if artifact["protocol"]["schema"] != 1 or model["kind"] != "gnn":
            raise ValueError("unsupported model schema")
        return artifact["epochs"], [(layer["w"], layer["b"]) for layer in model["layers"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("Не удалось прочитать обученную GNN из архива аддона.") from exc

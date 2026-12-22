# Configuration

ETHE uses YAML files for model, data, and training settings. Load a complete configuration with:

```python
from ethe.config import load_config

config = load_config("configs/ethe-small.yaml")
print(config.model.d_model)
```

## Sections

- `model`: vocabulary size, hidden dimension, attention heads, layers, context length, and dropout.
- `data`: train/validation/test paths and split ratios.
- `training`: seed, batch size, optimizer settings, epoch/step limits, gradient clipping, and output directory.

The loader rejects unknown sections and keys. Validation also checks positive dimensions, attention divisibility, valid dropout, and data split ratios summing to 1.0.

## Experiment profiles

- `configs/ethe-small.yaml` is a complete, single-file profile.
- `configs/model/ethe-small.yaml`, `configs/data/default.yaml`, and `configs/training/pretraining.yaml` are reusable section examples.

The initial values are conservative placeholders for software tests and small experiments, not a claim of an optimal or capable model. Hardware memory and dataset size must be considered before increasing model dimensions or batch size.

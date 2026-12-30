# PyTorch Primer

A collection of small, self-contained PyTorch scripts for learning tensors, automatic differentiation, `nn.Module`, and basic training loops locally.

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

The examples run on the CPU with the standard PyTorch wheels and need no API key, GPU, external service, or downloaded dataset.

## Installation

```bash
uv sync
```

## Curriculum

Run each lesson from the repository root with `uv run examples/<file>`.

| File | Topic |
| --- | --- |
| `examples/01_tensors.py` | Create tensors; inspect shape and dtype; reduce values with `sum` and `mean`. |
| `examples/02_tensor_operations.py` | Broadcasting, matrix multiplication, and reductions along dimensions. |
| `examples/03_autograd.py` | Compute derivatives with `requires_grad` and `backward`. |
| `examples/04_modules.py` | Build and run a small `nn.Sequential` neural network. |
| `examples/05_linear_regression.py` | Fit `y = 2x + 1` using `nn.Linear`, MSE, and SGD. |
| `examples/06_classification.py` | Train a two-class linear classifier with logits and cross-entropy. |

For example:

```bash
uv run examples/05_linear_regression.py
```

Expected tail output:

```text
weight=2.000 bias=1.000 loss=0.000000
OK: linear regression
```

## Verification

Run the complete example smoke suite:

```bash
uv run pytest -q
```

Check style:

```bash
uv run ruff check .
uv run ruff format --check .
```

## Development

```bash
make help       # list available targets
make install    # create the locked uv environment
make run        # run one lesson (override EXAMPLE=examples/05_linear_regression.py)
make test       # run the complete smoke suite
make lint       # run Ruff checks
make check-all  # format, lint, type-check, and test
```

## Next topics

The initial curriculum intentionally stays local and deterministic. Likely follow-ups include datasets/DataLoaders, validation splits, model checkpointing, device placement (CPU/MPS/CUDA), convolutional networks, and transformer training/inference.

## Further reading

- **Official documentation:** [PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html)
- **Guided learning:** [PyTorch Tutorials](https://docs.pytorch.org/tutorials/)
- **API reference:** [`torch` API documentation](https://docs.pytorch.org/docs/stable/torch.html)
- **Next step:** [PyTorch Data Loading tutorial](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)

## License

MIT. See [LICENSE](LICENSE).

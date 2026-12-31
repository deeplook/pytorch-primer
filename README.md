# PyTorch Primer

PyTorch for applied AI engineers on a laptop: small, self-contained scripts covering tensors, transformer internals, debugging and testing ML code, Apple Silicon performance, and model serving.

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

The default curriculum runs offline on CPU and needs no API key, GPU, or downloaded dataset. Optional flags exercise Apple MPS (when available) or download a tiny Hugging Face checkpoint.

## Installation

```bash
uv sync --all-groups
```

## Curriculum

Run each lesson from the repository root with `uv run examples/<file>`. Shared corpus loading and the toy decoder-only transformer live in `examples/_common.py`.

### Warm-up (01–06)

| File | Topic |
| --- | --- |
| `examples/01_tensors.py` | Create tensors; inspect shape and dtype; reduce values with `sum` and `mean`. |
| `examples/02_tensor_operations.py` | Broadcasting, matrix multiplication, and reductions along dimensions. |
| `examples/03_autograd.py` | Compute derivatives with `requires_grad` and `backward`. |
| `examples/04_modules.py` | Build and run a small `nn.Sequential` neural network. |
| `examples/05_linear_regression.py` | Fit `y = 2x + 1` using `nn.Linear`, MSE, and SGD. |
| `examples/06_classification.py` | Train a two-class linear classifier with logits and cross-entropy. |

### Track A — What's inside an LLM (07–11)

| File | Topic |
| --- | --- |
| `examples/07_embeddings.py` | Map token IDs to vectors with `nn.Embedding`, add positions, and measure cosine similarity. |
| `examples/08_attention.py` | Implement scaled dot-product attention as matrix math and verify against `F.scaled_dot_product_attention`. |
| `examples/09_causal_multihead_attention.py` | Add a causal mask and split channels across multiple heads; verify no future-token leakage. |
| `examples/10_tiny_gpt.py` | Train bigram, MLP, and tiny GPT models on Grimms' Fairy Tales; compare validation loss and sample text. |
| `examples/11_real_model.py` | Map Hugging Face GPT-2 tensor names to lessons 07–10 (offline `GPT2Config` by default; `--real` loads a Hub checkpoint). |

### Track B — Debugging and testing model code (12–16)

| File | Topic |
| --- | --- |
| `examples/12_shape_bugs.py` | Reproduce silent broadcasting, matmul, and 3D cross-entropy shape bugs and fix them. |
| `examples/13_overfit_one_batch.py` | Sanity-check a training loop by overfitting one batch of Grimms' Fairy Tales to near-zero loss. |
| `examples/14_gradient_checks.py` | Verify attention gradients with `torch.autograd.gradcheck` and catch detached tensors. |
| `examples/15_reproducibility.py` | Control randomness with seeds and `torch.use_deterministic_algorithms`, and see what still varies. |
| `examples/16_testing_ml_code.py` | Property-style checks for output shapes, loss decrease, causality, and batch independence. |

### Track C — PyTorch on your Mac (17–19)

| File | Topic |
| --- | --- |
| `examples/17_devices_cpu_mps.py` | Select CPU vs Apple MPS and time identical TinyGPT training steps (skips MPS cleanly when unavailable). |
| `examples/18_dtypes_and_memory.py` | Compare `float32`, `bfloat16`, `float16`, and CPU `autocast` memory footprint and numerical drift. |
| `examples/19_quantization.py` | Apply dynamic int8 quantization to `nn.Linear` layers and measure checkpoint size vs validation loss drift. |

### Track D — From model to service (20–22)

| File | Topic |
| --- | --- |
| `examples/20_checkpoints.py` | Save and reload model, optimizer, config, and sampler RNG state to resume training cleanly. |
| `examples/21_compile_and_export.py` | Benchmark `torch.compile` speed-up and capture a static ATen graph with `torch.export`. |
| `examples/22_serving_fastapi.py` | Wrap TinyGPT in a FastAPI `/generate` endpoint and test it offline with `TestClient`. |

For example:

```bash
uv run examples/10_tiny_gpt.py
```

To inspect a real Hugging Face checkpoint (requires network):

```bash
uv run examples/11_real_model.py --real
```

To run lesson 22 as a live local HTTP server:

```bash
uv run uvicorn --app-dir examples 22_serving_fastapi:create_app --factory
```

## Bundled dataset notice

`data/grimm.txt` contains the 62 tales of *Grimms' Fairy Tales* (English translation by Edgar Taylor and Marian Edwardes), sourced from [Project Gutenberg eBook #2591](https://www.gutenberg.org/ebooks/2591) (public domain in the United States). The Project Gutenberg header, table of contents, license boilerplate, and postscript have been stripped so the corpus stays small (~528 kB) and ready for offline character-level training.

## Verification

Run the complete offline test suite:

```bash
uv run pytest -q
```

Run opt-in network tests (downloads `sshleifer/tiny-gpt2` from Hugging Face Hub):

```bash
make live-test
```

Check style and types:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy examples tests
```

## Development

```bash
make help       # list available targets
make install    # create the locked uv environment
make run        # run one lesson (override EXAMPLE=examples/10_tiny_gpt.py)
make test       # run the complete offline smoke suite
make live-test  # run opt-in network tests
make lint       # run Ruff checks, including docstring coverage
make typecheck  # run strict mypy checks
make check-all  # format, lint, type-check, and test
```

Handwritten Python modules document their purpose, and public APIs document
behavior and non-obvious contracts such as tensor shapes and preprocessing.
Ruff checks docstring coverage; descriptive tests and explicitly marked routine
entry points or framework methods are exempt.


## Further reading

- **Official documentation:** [PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html)
- **Guided learning:** [PyTorch Tutorials](https://docs.pytorch.org/tutorials/)
- **API reference:** [`torch` API documentation](https://docs.pytorch.org/docs/stable/torch.html)
- **Next step:** [PyTorch Data Loading tutorial](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)

## License

MIT. See [LICENSE](LICENSE).

# Changelog

## [Unreleased]

### Documentation
- Document module purpose and public API contracts; enforce docstring coverage
  with Ruff, with exceptions for descriptive tests and routine framework methods.

### Added
- Full curriculum (lessons 07–22) across four tracks: LLM internals (embeddings, attention, causal multi-head attention, tiny GPT on Grimms' Fairy Tales, Hugging Face GPT-2 tensor mapping), debugging and testing ML code, Mac performance (CPU vs MPS, dtypes, dynamic int8 quantization), and model deployment (checkpoints, `torch.compile`/`torch.export`, FastAPI serving).
- Bundled public-domain corpus `data/grimm.txt` (cleaned Project Gutenberg eBook #2591, ~528 kB) and shared `examples/_common.py` helpers.
- Optional `hf` (`transformers`) and `serving` (`fastapi`, `httpx`, `uvicorn`) dependency groups, plus `make live-test` for opt-in network tests.
- Initial PyTorch primer with six numbered lessons: tensors, tensor operations, autograd, modules, linear regression, and classification.
- Makefile targets for installing, formatting, linting, type-checking, testing, and running lessons.
- GitHub Actions workflow that runs the full quality checks.
- Further reading and development commands in the README.
- MIT license file.

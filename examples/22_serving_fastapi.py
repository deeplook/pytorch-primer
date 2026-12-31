"""22 — Serve the TinyGPT model behind a minimal FastAPI /generate endpoint."""

from __future__ import annotations

import torch
from _common import CharTokenizer, TinyGPT, TinyGPTConfig, get_batch, load_corpus
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from torch import Tensor


class GenerateRequest(BaseModel):
    """Validate a nonempty prompt, bounded token count, and positive sampling temperature."""

    prompt: str = Field(default="Once upon a time", min_length=1)
    max_new_tokens: int = Field(default=40, ge=1, le=200)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)


class GenerateResponse(BaseModel):
    """Return the original prompt and generated text including that prompt."""

    prompt: str
    generated: str


def build_demo_model(steps: int = 80) -> tuple[TinyGPT, CharTokenizer]:
    """Quickly train a tiny model on Grimm so responses have recognizable shape."""
    torch.manual_seed(0)
    tokenizer, train_data, _ = load_corpus()
    config = TinyGPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=32,
        n_embd=48,
        n_head=4,
        n_layer=1,
    )
    model = TinyGPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-3)
    gen = torch.Generator().manual_seed(0)
    model.train()
    for _ in range(steps):
        x, y = get_batch(train_data, config.block_size, 16, generator=gen)
        _, loss = model(x, y)
        assert isinstance(loss, Tensor)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
    model.eval()
    return model, tokenizer


def create_app(steps: int = 80) -> FastAPI:
    """Train an in-memory demo model and return its health and generation API."""
    model, tokenizer = build_demo_model(steps=steps)
    app = FastAPI(title="TinyGPT Primer Service")

    @app.get("/health")
    def health() -> dict[str, object]:
        """Return service readiness and the trained tokenizer vocabulary size."""
        return {"status": "ok", "vocab_size": tokenizer.vocab_size}

    @app.post("/generate", response_model=GenerateResponse)
    def generate(req: GenerateRequest) -> GenerateResponse:
        """Append a seeded continuation while preserving the original prompt verbatim."""
        ids = tokenizer.encode(req.prompt) or [0]
        idx = torch.tensor([ids], dtype=torch.long)
        out = model.generate(
            idx,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            generator=torch.Generator().manual_seed(7),
        )
        continuation = tokenizer.decode(out[0, len(ids) :].tolist())
        text = req.prompt + continuation.replace("\n", " ")
        return GenerateResponse(prompt=req.prompt, generated=text)

    return app


def main() -> None:  # noqa: D103 -- routine entry point or override
    # Exercise the API in-process with TestClient (no server socket needed).
    # For a live server: uv run uvicorn --app-dir examples 22_serving_fastapi:create_app --factory
    client = TestClient(create_app())
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"

    reply = client.post(
        "/generate",
        json={"prompt": "Once ", "max_new_tokens": 30, "temperature": 0.8},
    )
    assert reply.status_code == 200
    body = reply.json()
    assert body["generated"].startswith("Once ")
    assert len(body["generated"]) == len("Once ") + 30
    print(f"health={health.json()}")
    print(f"generated={body['generated']!r}")
    print("OK: serving fastapi")


if __name__ == "__main__":
    main()

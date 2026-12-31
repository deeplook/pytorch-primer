"""Generation preserves user text even outside the character vocabulary."""

import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize("prompt", ["Hello 🌍", "🌍", "Once\nupon a time"])
def test_generate_preserves_original_prompt(prompt: str) -> None:
    lesson = importlib.import_module("22_serving_fastapi")
    with TestClient(lesson.create_app(steps=0)) as client:
        response = client.post(
            "/generate", json={"prompt": prompt, "max_new_tokens": 3}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["prompt"] == prompt
    assert body["generated"].startswith(prompt)
    assert len(body["generated"]) == len(prompt) + 3

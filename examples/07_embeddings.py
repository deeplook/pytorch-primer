"""07 — Map token IDs to vectors with nn.Embedding and measure cosine similarity."""

import torch
from torch import nn
from torch.nn import functional as F


def main() -> None:  # noqa: D103 -- routine entry point or override
    torch.manual_seed(0)
    vocab = ["king", "queen", "prince", "frog", "forest"]
    embedding = nn.Embedding(num_embeddings=len(vocab), embedding_dim=4)

    # Set hand-crafted vectors so royalty clusters together and away from nature.
    with torch.no_grad():
        embedding.weight.copy_(
            torch.tensor(
                [
                    [0.9, 0.8, 0.1, 0.0],  # king
                    [0.85, 0.85, 0.1, 0.0],  # queen
                    [0.8, 0.7, 0.2, 0.0],  # prince
                    [0.0, 0.1, 0.9, 0.8],  # frog
                    [0.1, 0.0, 0.85, 0.9],  # forest
                ]
            )
        )

    token_ids = torch.tensor([[0, 1, 3]])  # batch=1, seq_len=3
    vectors = embedding(token_ids)
    assert torch.equal(vectors[0, 0], embedding.weight[0])

    # Add learned positional embeddings, the standard input to a transformer.
    pos_emb = nn.Embedding(num_embeddings=8, embedding_dim=4)
    positions = torch.arange(token_ids.shape[1])
    combined = vectors + pos_emb(positions)

    sim_king_queen = F.cosine_similarity(
        embedding.weight[0:1], embedding.weight[1:2]
    ).item()
    sim_king_frog = F.cosine_similarity(
        embedding.weight[0:1], embedding.weight[3:4]
    ).item()

    print(f"token_shape={tuple(vectors.shape)} with_pos_shape={tuple(combined.shape)}")
    print(f"cos(king, queen)={sim_king_queen:.3f} cos(king, frog)={sim_king_frog:.3f}")
    assert sim_king_queen > 0.95
    assert sim_king_frog < 0.30
    print("OK: embeddings")


if __name__ == "__main__":
    main()

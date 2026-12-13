from functools import lru_cache
from typing import cast

from sentence_transformers import SentenceTransformer

from citylens.core.config import get_settings


class Embeddings:
    @staticmethod
    @lru_cache(maxsize=1)
    def get_model() -> SentenceTransformer:
        return SentenceTransformer(
            get_settings().embedding_model,
            device="cpu",
        )

    @staticmethod
    def encode(
        texts: list[str],
        *,
        is_query: bool = False,
    ) -> list[list[float]]:
        prefix = "query: " if is_query else "passage: "

        model = Embeddings.get_model()

        vectors = model.encode(
            [prefix + text for text in texts],
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return cast(list[list[float]], vectors.tolist())

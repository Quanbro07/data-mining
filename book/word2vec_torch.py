"""Self-contained PyTorch implementation of Word2Vec (Skip-gram with Negative Sampling).

Follows Mikolov et al. (2013):
- Dynamic context window sampling (1..window)
- Unigram^0.75 negative sampling noise table
- Combined input + output embeddings for smoother semantic representations
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _SkipGramNS(nn.Module):
    """Skip-gram with Negative Sampling neural architecture."""

    def __init__(self, vocab_size: int, embed_dim: int = 100) -> None:
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, embed_dim)
        self.out_embed = nn.Embedding(vocab_size, embed_dim)

        # Standard Word2Vec initialization (Mikolov et al., 2013)
        init_range = 0.5 / embed_dim
        nn.init.uniform_(self.in_embed.weight, -init_range, init_range)
        nn.init.zeros_(self.out_embed.weight)

    def forward(
        self,
        center: torch.Tensor,
        pos_ctx: torch.Tensor,
        neg_ctx: torch.Tensor,
    ) -> torch.Tensor:
        v_c = self.in_embed(center)     # (B, D)
        u_o = self.out_embed(pos_ctx)   # (B, D)
        u_neg = self.out_embed(neg_ctx) # (B, K, D)

        pos_score = (v_c * u_o).sum(dim=1)                             # (B,)
        neg_score = torch.bmm(u_neg, v_c.unsqueeze(2)).squeeze(2)      # (B, K)

        pos_loss = F.logsigmoid(pos_score)
        neg_loss = F.logsigmoid(-neg_score).sum(dim=1)
        return -(pos_loss + neg_loss).mean()


class Word2VecTorch:
    """Word2Vec (Skip-gram + Negative Sampling) trained in pure PyTorch.

    Parameters
    ----------
    vector_size : int, default=100
        Dimensionality of the word embeddings.
    window : int, default=5
        Maximum distance between the center word and context words.
    min_count : int, default=2
        Ignores all words with total frequency lower than this.
    negative : int, default=5
        Number of negative samples drawn per positive pair.
    epochs : int, default=10
        Number of passes over the generated (center, context) pairs.
    batch_size : int, default=4096
        Mini-batch size for Adam optimization.
    lr : float, default=0.003
        Learning rate for Adam.
    noise_table_size : int, default=1_000_000
        Size of the precomputed unigram^0.75 sampling table.
    seed : int, default=42
        Random seed for reproducibility.
    device : str | torch.device | None, default=None
        Compute device ('cuda' or 'cpu'). Auto-detects if None.
    """

    def __init__(
        self,
        vector_size: int = 100,
        window: int = 5,
        min_count: int = 2,
        negative: int = 5,
        epochs: int = 10,
        batch_size: int = 4096,
        lr: float = 0.003,
        noise_table_size: int = 1_000_000,
        seed: int = 42,
        device: str | torch.device | None = None,
    ) -> None:
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.negative = negative
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.noise_table_size = noise_table_size
        self.seed = seed
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Fitted attributes
        self.vocab_: list[str] = []
        self.word2idx_: dict[str, int] = {}
        self.idx2word_: list[str] = []
        self.embeddings_: np.ndarray | None = None
        self.embeddings_norm_: np.ndarray | None = None
        self.loss_history_: list[float] = []
        self.model_: _SkipGramNS | None = None

    @staticmethod
    def _tokenize(sentences: Iterable[str | Sequence[str]]) -> list[list[str]]:
        tokenized: list[list[str]] = []
        for s in sentences:
            if isinstance(s, str):
                tokenized.append(s.split())
            else:
                tokenized.append(list(s))
        return tokenized

    def _check_is_fitted(self) -> None:
        if self.embeddings_ is None or self.embeddings_norm_ is None:
            raise RuntimeError("Word2VecTorch is not fitted yet. Call .fit() first.")

    @property
    def vocab_size(self) -> int:
        return len(self.vocab_)

    def __contains__(self, word: str) -> bool:
        return word in self.word2idx_

    def fit(
        self,
        sentences: Iterable[str | Sequence[str]],
        verbose: bool = True,
    ) -> "Word2VecTorch":
        """Train Skip-gram with Negative Sampling on the given corpus."""
        tokenized = self._tokenize(sentences)

        # 1. Build vocabulary filtered by min_count
        word_counts = Counter(w for doc in tokenized for w in doc)
        self.vocab_ = [w for w, c in word_counts.items() if c >= self.min_count]
        self.word2idx_ = {w: i for i, w in enumerate(self.vocab_)}
        self.idx2word_ = self.vocab_
        vocab_size = len(self.vocab_)

        if vocab_size == 0:
            raise ValueError(
                f"Empty vocabulary after applying min_count={self.min_count}."
            )

        rng = np.random.default_rng(self.seed)

        # 2. Build unigram^0.75 negative sampling table
        freqs = np.array([word_counts[w] for w in self.vocab_], dtype=np.float64)
        neg_probs = freqs ** 0.75
        neg_probs /= neg_probs.sum()
        noise_table = torch.tensor(
            rng.choice(vocab_size, size=self.noise_table_size, p=neg_probs),
            dtype=torch.long,
            device=self.device,
        )

        # 3. Generate (center, context) training pairs with dynamic window
        centers_list: list[int] = []
        contexts_list: list[int] = []
        for doc in tokenized:
            ids = [self.word2idx_[w] for w in doc if w in self.word2idx_]
            doc_len = len(ids)
            for i, center_id in enumerate(ids):
                w = int(rng.integers(1, self.window + 1))
                start = max(0, i - w)
                end = min(doc_len, i + w + 1)
                for j in range(start, end):
                    if j != i:
                        centers_list.append(center_id)
                        contexts_list.append(ids[j])

        if not centers_list:
            raise ValueError("No (center, context) pairs were generated from sentences.")

        centers_t = torch.tensor(centers_list, dtype=torch.long, device=self.device)
        contexts_t = torch.tensor(contexts_list, dtype=torch.long, device=self.device)
        n_pairs = len(centers_t)

        if verbose:
            print(
                f"[Word2VecTorch] device={self.device} | vocab={vocab_size:,} "
                f"| pairs={n_pairs:,} | dim={self.vector_size}"
            )

        # 4. Initialize model and optimizer
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        self.model_ = _SkipGramNS(vocab_size, embed_dim=self.vector_size).to(self.device)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        gen = torch.Generator(device=self.device).manual_seed(self.seed)

        # 5. Training loop
        self.loss_history_ = []
        table_len = len(noise_table)
        self.model_.train()

        for epoch in range(1, self.epochs + 1):
            perm = torch.randperm(n_pairs, generator=gen, device=self.device)
            total_loss = 0.0
            n_batches = 0

            for start in range(0, n_pairs, self.batch_size):
                idx = perm[start : start + self.batch_size]
                c = centers_t[idx]
                o = contexts_t[idx]
                neg_idx = torch.randint(
                    0, table_len, (len(idx), self.negative), generator=gen, device=self.device
                )
                neg = noise_table[neg_idx]

                optimizer.zero_grad()
                loss = self.model_(c, o, neg)
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item())
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            self.loss_history_.append(avg_loss)
            if verbose:
                print(f"  Epoch {epoch:02d}/{self.epochs} | Loss: {avg_loss:.4f}")

        # 6. Extract final word embeddings: (W_in + W_out) / 2
        self.model_.eval()
        with torch.no_grad():
            emb = (
                (self.model_.in_embed.weight + self.model_.out_embed.weight) * 0.5
            ).detach().cpu().numpy().astype(np.float32)

        self.embeddings_ = emb
        norms = np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
        self.embeddings_norm_ = emb / norms
        return self

    def transform(self, sentences: Iterable[str | Sequence[str]]) -> np.ndarray:
        """Encode each document as the mean of its in-vocabulary word vectors."""
        self._check_is_fitted()
        assert self.embeddings_ is not None

        tokenized = self._tokenize(sentences)
        vecs = np.zeros((len(tokenized), self.vector_size), dtype=np.float32)
        w2i = self.word2idx_
        W = self.embeddings_

        for i, tokens in enumerate(tokenized):
            ids = [w2i[w] for w in tokens if w in w2i]
            if ids:
                vecs[i] = W[ids].mean(axis=0)
        return vecs

    def transform_tfidf(self, texts: Sequence[str], tfidf_vectorizer) -> np.ndarray:
        """Encode each document as the TF-IDF weighted average of its word vectors."""
        self._check_is_fitted()
        assert self.embeddings_ is not None

        X_tfidf = tfidf_vectorizer.transform(texts)
        feature_names = tfidf_vectorizer.get_feature_names_out()
        w2i = self.word2idx_
        W = self.embeddings_

        # Map each TF-IDF column to its Word2Vec row index (if present)
        col_to_w2v = np.array([w2i.get(tok, -1) for tok in feature_names], dtype=np.int64)
        valid_cols = col_to_w2v >= 0

        # Build aligned embedding matrix for valid TF-IDF columns
        W_aligned = np.zeros((len(feature_names), self.vector_size), dtype=np.float32)
        W_aligned[valid_cols] = W[col_to_w2v[valid_cols]]

        # Weighted sum: (N, V_tfidf) @ (V_tfidf, D) -> (N, D)
        weighted_sum = X_tfidf @ W_aligned
        weight_totals = np.asarray(X_tfidf[:, valid_cols].sum(axis=1)).ravel()

        vecs = np.zeros((len(texts), self.vector_size), dtype=np.float32)
        nonzero = weight_totals > 0
        vecs[nonzero] = weighted_sum[nonzero] / weight_totals[nonzero, None]
        return vecs

    def fit_transform(
        self,
        sentences: Iterable[str | Sequence[str]],
        verbose: bool = True,
    ) -> np.ndarray:
        """Fit on sentences and return Mean-Pooled document embeddings."""
        self.fit(sentences, verbose=verbose)
        return self.transform(sentences)

    def get_vector(self, word: str) -> np.ndarray:
        """Return the raw embedding vector for a single word."""
        self._check_is_fitted()
        assert self.embeddings_ is not None
        if word not in self.word2idx_:
            raise KeyError(f"Word '{word}' not in vocabulary.")
        return self.embeddings_[self.word2idx_[word]]

    def most_similar(self, word: str, topn: int = 5) -> list[tuple[str, float]]:
        """Return top-N nearest words by cosine similarity."""
        self._check_is_fitted()
        assert self.embeddings_norm_ is not None
        if word not in self.word2idx_:
            return []

        idx = self.word2idx_[word]
        sims = self.embeddings_norm_ @ self.embeddings_norm_[idx]
        sims[idx] = -np.inf

        k = min(topn, len(self.vocab_) - 1)
        if k <= 0:
            return []

        top_ids = np.argpartition(sims, -k)[-k:]
        top_ids = top_ids[np.argsort(sims[top_ids])[::-1]]
        return [(self.idx2word_[j], round(float(sims[j]), 4)) for j in top_ids]

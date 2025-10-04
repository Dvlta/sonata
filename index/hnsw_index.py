\
import hnswlib
import numpy as np
import os, json

class HNSW:
    def __init__(self, dim: int | None = None, space: str = "cosine"):
        self.dim = dim
        self.space = space
        self.index = None
        self.init = False
        self.ids = []

    def add(self, vec: np.ndarray, track_id: str):
        if vec.ndim == 1:
            vec = vec[None, :]
        if self.index is None:
            self.dim = int(vec.shape[1])
            self.index = hnswlib.Index(space=self.space, dim=self.dim)
            self.index.init_index(max_elements=200000, ef_construction=200, M=32)
            self.init = True
        else:
            if self.dim is None:
                # Dimension was not restored on load (older indexes without meta). Infer from incoming vec
                # and rely on hnswlib to raise if it doesn't match the actual index.
                self.dim = int(vec.shape[1])
            if int(vec.shape[1]) != int(self.dim):
                raise ValueError(
                    f"Vector dimensionality {int(vec.shape[1])} does not match index dimensionality {int(self.dim)}"
                )
        try:
            self.index.add_items(vec, [len(self.ids)])
        except Exception as e:
            # Provide a clearer hint for common dimension mismatches on loaded indexes without meta
            raise ValueError(f"Failed to add items to HNSW index: {e}")
        self.ids.append(track_id)

    def search(self, q: np.ndarray, k: int = 10):
        if q.ndim == 1:
            q = q[None, :]
        if not self.init or self.index is None:
            return []
        self.index.set_ef(max(k*4, 50))
        labels, distances = self.index.knn_query(q, k=k)
        out = []
        for lbl, dist in zip(labels[0], distances[0]):
            out.append({"track_id": self.ids[int(lbl)], "distance": float(dist)})
        return out

    def save(self, path_prefix: str):
        os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
        if self.index is None:
            return
        # Save ANN structure
        self.index.save_index(path_prefix + ".bin")
        # Save external id mapping
        with open(path_prefix + ".ids.json", "w") as f:
            json.dump(self.ids, f)
        # Save meta (dim and space) for reliable reloads
        meta = {"dim": int(self.dim) if self.dim is not None else None, "space": self.space}
        with open(path_prefix + ".meta.json", "w") as f:
            json.dump(meta, f)

    def load(self, path_prefix: str):
        # When loading, we don't know dim until file is read; hnswlib handles it.
        if self.index is None:
            # Create a placeholder; dim will be inferred by load_index.
            # We must pass some integer; use 1 and overwrite internally.
            self.index = hnswlib.Index(space=self.space, dim=max(1, int(self.dim or 1)))
        self.index.load_index(path_prefix + ".bin", max_elements=200000)
        self.init = True
        # Restore ids mapping
        with open(path_prefix + ".ids.json") as f:
            self.ids = json.load(f)
        # Try to restore meta (dim and space). Older saves may not have it.
        meta_path = path_prefix + ".meta.json"
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                self.dim = int(meta.get("dim")) if meta.get("dim") is not None else self.dim
                # Space is fixed at index construction time; keep current if absent
                ms = meta.get("space")
                if isinstance(ms, str):
                    self.space = ms
            except Exception:
                pass

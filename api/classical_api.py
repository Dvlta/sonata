\
from fastapi import FastAPI, UploadFile, Form, HTTPException
from pydantic import BaseModel
from embed.classical import classical_vector
from index.hnsw_index import HNSW
import tempfile, os, glob, numpy as np

app = FastAPI(title="Music Similarity (Classical Only)")

index = None
CLASSICAL_PATH = "artifacts/hnsw/classical"
VEC_DIR = "artifacts/vectors"

@app.on_event("startup")
def startup():
    global index
    index = HNSW()
    # Attempt to load persisted index
    try:
        index.load(CLASSICAL_PATH)
    except Exception:
        pass

@app.on_event("shutdown")
def shutdown():
    global index
    try:
        if index and index.init and len(index.ids) > 0:
            index.save(CLASSICAL_PATH)
    except Exception:
        pass

class AdminResetRequest(BaseModel):
    delete_vectors: bool = False

@app.post("/admin/reset")
def admin_reset(req: AdminResetRequest):
    """Delete persisted classical index files and optionally cached classic vectors, then reset the in-memory index."""
    global index
    removed = {"index_files": [], "vector_files": []}
    # Remove index files
    for suffix in (".bin", ".ids.json"):
        p = f"{CLASSICAL_PATH}{suffix}"
        try:
            if os.path.exists(p):
                os.remove(p); removed["index_files"].append(p)
        except Exception:
            pass
    # Optionally remove cached vectors for classical
    if req.delete_vectors:
        try:
            for vf in glob.glob(os.path.join(VEC_DIR, "*_classic.npy")):
                try:
                    os.remove(vf); removed["vector_files"].append(vf)
                except Exception:
                    pass
        except Exception:
            pass
    # Reset in-memory index
    index = HNSW()
    return {"ok": True, "removed": removed}

@app.get("/admin/status")
def admin_status():
    """Report current index status and artifact presence for classical mode."""
    idx_info = {
        "initialized": bool(index and index.init),
        "count": int(len(index.ids)) if index else 0,
        "dim": int(index.dim) if getattr(index, "dim", None) else None,
    }
    artifacts = {
        "index_bin": os.path.exists(CLASSICAL_PATH + ".bin"),
        "index_ids": os.path.exists(CLASSICAL_PATH + ".ids.json"),
    }
    # Count cached vectors
    try:
        cached = len(glob.glob(os.path.join(VEC_DIR, "*_classic.npy")))
    except Exception:
        cached = 0
    return {"ok": True, "index": idx_info, "artifacts": artifacts, "cached_vectors": cached}

@app.post("/add")
async def add_track(file: UploadFile, track_id: str = Form(...)):
    global index
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read()); path = tmp.name
    # Vector cache: reuse if present to avoid recompute
    os.makedirs(VEC_DIR, exist_ok=True)
    vec_path = os.path.join(VEC_DIR, f"{track_id}_classic.npy")
    if os.path.exists(vec_path):
        vec = np.load(vec_path).astype("float32")
    else:
        vec = classical_vector(path)
        try:
            np.save(vec_path, vec)
        except Exception:
            pass
    os.remove(path)
    # Avoid duplicate adds by track_id
    if track_id in index.ids:
        return {"ok": True, "dim": int(vec.shape[0]), "note": "already indexed"}
    try:
        index.add(vec, track_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail={
            "error": str(e),
            "hint": "Embedding configuration changed. Delete artifacts/hnsw/classical.* (and optional cached vectors under artifacts/vectors/) then restart to rebuild the index."
        })
    return {"ok": True, "dim": int(vec.shape[0])}

@app.post("/similar")
async def similar(file: UploadFile, k: int = 5):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read()); path = tmp.name
    vec = classical_vector(path)
    os.remove(path)
    if not index.init:
        return {"neighbors": []}
    hits = index.search(vec, k=k)
    return {"neighbors": hits}

@app.get("/health")
def health():
    return {"status": "ok"}


from fastapi import FastAPI, UploadFile, Form, HTTPException
from pydantic import BaseModel
from embed.make_vector import fused_vector, get_clap
from index.hnsw_index import HNSW
import tempfile, os, glob, numpy as np
import json, time, subprocess
from typing import List, Dict, Any

# Spotify integration deps
try:
    import spotipy
    from spotipy.oauth2 import SpotifyOAuth
    import requests
except Exception:  # allow server to start without spotipy installed until endpoints are used
    spotipy = None
    SpotifyOAuth = None
    requests = None

app = FastAPI(title="Music Similarity (Hybrid: CLAP + MERT + Classical)")

fused_index = None
clap_index = None
TRACK_META = {}

FUSED_PATH = "artifacts/hnsw/fused"
CLAP_PATH = "artifacts/hnsw/clap"
VEC_DIR = "artifacts/vectors"
SPOTIFY_DIR = "artifacts/spotify"
SPOTIFY_TOKENS = os.path.join(SPOTIFY_DIR, "tokens.json")
SPOTIFY_META = os.path.join(SPOTIFY_DIR, "meta.json")
SPOTIFY_PREVIEWS = os.path.join(SPOTIFY_DIR, "previews")
SPOTIFY_WAV = os.path.join(SPOTIFY_DIR, "wav")

class TextQuery(BaseModel):
    text: str
    k: int = 5

class AdminResetRequest(BaseModel):
    reset_fused: bool = True
    reset_clap: bool = True
    delete_vectors: bool = False

@app.on_event("startup")
def startup():
    global fused_index, clap_index
    fused_index = HNSW()
    clap_index = HNSW()
    # Try loading persisted indexes
    try:
        fused_index.load(FUSED_PATH)
    except Exception:
        pass
    try:
        clap_index.load(CLAP_PATH)
    except Exception:
        pass

@app.on_event("shutdown")
def shutdown():
    global fused_index, clap_index
    try:
        if fused_index and fused_index.init and len(fused_index.ids) > 0:
            fused_index.save(FUSED_PATH)
    except Exception:
        pass
    try:
        if clap_index and clap_index.init and len(clap_index.ids) > 0:
            clap_index.save(CLAP_PATH)
    except Exception:
        pass

@app.post("/admin/reset")
def admin_reset(req: AdminResetRequest):
    """Delete persisted hybrid indexes and optionally cached vectors, then reset the in-memory indexes."""
    global fused_index, clap_index
    removed = {"index_files": [], "vector_files": []}
    # Remove index files as requested
    targets = []
    if req.reset_fused:
        targets.append(FUSED_PATH)
    if req.reset_clap:
        targets.append(CLAP_PATH)
    for base in targets:
        for suffix in (".bin", ".ids.json"):
            p = f"{base}{suffix}"
            try:
                if os.path.exists(p):
                    os.remove(p); removed["index_files"].append(p)
            except Exception:
                pass
    # Optionally remove cached vectors for hybrid
    if req.delete_vectors:
        try:
            for pat in ("*_fused.npy", "*_clap.npy"):
                for vf in glob.glob(os.path.join(VEC_DIR, pat)):
                    try:
                        os.remove(vf); removed["vector_files"].append(vf)
                    except Exception:
                        pass
        except Exception:
            pass
    # Reset in-memory indexes as requested
    if req.reset_fused:
        fused_index = HNSW()
    if req.reset_clap:
        clap_index = HNSW()
    return {"ok": True, "removed": removed}

@app.get("/admin/status")
def admin_status():
    """Report current index status and artifact presence for hybrid mode (fused + CLAP)."""
    fused_info = {
        "initialized": bool(fused_index and fused_index.init),
        "count": int(len(fused_index.ids)) if fused_index else 0,
        "dim": int(fused_index.dim) if getattr(fused_index, "dim", None) else None,
        "bin_exists": os.path.exists(FUSED_PATH + ".bin"),
        "ids_exists": os.path.exists(FUSED_PATH + ".ids.json"),
    }
    clap_info = {
        "initialized": bool(clap_index and clap_index.init),
        "count": int(len(clap_index.ids)) if clap_index else 0,
        "dim": int(clap_index.dim) if getattr(clap_index, "dim", None) else None,
        "bin_exists": os.path.exists(CLAP_PATH + ".bin"),
        "ids_exists": os.path.exists(CLAP_PATH + ".ids.json"),
    }
    # Cached vector counts
    try:
        cached_fused = len(glob.glob(os.path.join(VEC_DIR, "*_fused.npy")))
        cached_clap = len(glob.glob(os.path.join(VEC_DIR, "*_clap.npy")))
    except Exception:
        cached_fused = 0; cached_clap = 0
    return {"ok": True, "fused": fused_info, "clap": clap_info, "cached_vectors": {"fused": cached_fused, "clap": cached_clap}}

@app.post("/add")
async def add_track(file: UploadFile, track_id: str = Form(...)):
    global fused_index, clap_index
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read()); path = tmp.name
    # Vector cache: load if present, else compute and save
    os.makedirs(VEC_DIR, exist_ok=True)
    fused_np = os.path.join(VEC_DIR, f"{track_id}_fused.npy")
    clap_np = os.path.join(VEC_DIR, f"{track_id}_clap.npy")
    if os.path.exists(fused_np) and os.path.exists(clap_np):
        z = np.load(fused_np).astype("float32")
        v_clap = np.load(clap_np).astype("float32")
    else:
        vecs = fused_vector(path)
        z = vecs["fused"]
        v_clap = vecs["clap"]
        try:
            np.save(fused_np, z)
            np.save(clap_np, v_clap)
        except Exception:
            pass
    os.remove(path)
    # Avoid duplicate adds by track_id; add to whichever index is missing it
    try:
        if track_id not in fused_index.ids:
            fused_index.add(z, track_id)
        if track_id not in clap_index.ids:
            clap_index.add(v_clap, track_id)
    except ValueError as e:
        # Likely caused by embedding dimension changes vs. existing persisted index
        raise HTTPException(status_code=400, detail={
            "error": str(e),
            "hint": "Embedding configuration changed. Delete artifacts/hnsw/fused.* and artifacts/hnsw/clap.* (and optional cached vectors under artifacts/vectors/) then restart to rebuild indexes."
        })
    TRACK_META[track_id] = {"dim": int(z.shape[0])}
    note = None
    if track_id in fused_index.ids and track_id in clap_index.ids and os.path.exists(fused_np):
        note = "cached"
    return {"ok": True, "dim": int(z.shape[0]), **({"note": note} if note else {})}

@app.post("/similar")
async def similar(file: UploadFile, k: int = 5):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read()); path = tmp.name
    vecs = fused_vector(path)
    os.remove(path)
    z = vecs["fused"]
    if not fused_index.init:
        return {"neighbors": []}
    hits = fused_index.search(z, k=k)
    # Enrich with Spotify metadata if available
    meta = _load_json(SPOTIFY_META, {})
    enriched = []
    for h in hits:
        tid = h["track_id"]
        m = meta.get(tid, {})
        enriched.append({
            "track_id": tid,
            "uri": m.get("uri"),
            "name": m.get("name"),
            "artists": m.get("artists"),
            "distance": h["distance"],
        })
    return {"neighbors": enriched}

@app.post("/search_text")
async def search_text(q: TextQuery):
    # Compute text embedding and search CLAP audio index
    text_vec = get_clap().text_embed(q.text)
    if not clap_index.init:
        return {"neighbors": []}
    hits = clap_index.search(text_vec, k=q.k)
    # Enrich with Spotify metadata if available
    meta = _load_json(SPOTIFY_META, {})
    enriched = []
    for h in hits:
        tid = h["track_id"]
        m = meta.get(tid, {})
        enriched.append({
            "track_id": tid,
            "uri": m.get("uri"),
            "name": m.get("name"),
            "artists": m.get("artists"),
            "distance": h["distance"],
        })
    return {"neighbors": enriched}

@app.get("/health")
def health():
    return {"status": "ok", "count": len(TRACK_META)}

# -------------------
# Spotify Integration
# -------------------

SPOTIFY_SCOPES = "playlist-read-private playlist-read-collaborative playlist-modify-public playlist-modify-private user-read-email"

def _ensure_spotify_dirs():
    os.makedirs(SPOTIFY_DIR, exist_ok=True)
    os.makedirs(SPOTIFY_PREVIEWS, exist_ok=True)
    os.makedirs(SPOTIFY_WAV, exist_ok=True)

def _load_json(path: str, default):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return default

def _save_json(path: str, data: Any):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)

def _get_sp_oauth() -> SpotifyOAuth:
    if SpotifyOAuth is None:
        raise HTTPException(status_code=500, detail="spotipy is not installed. pip install spotipy")
    client_id = os.getenv("SPOTIFY_CLIENT_ID")
    client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")
    redirect_uri = os.getenv("SPOTIFY_REDIRECT_URI", "http://localhost:8000/spotify/callback")
    if not client_id or not client_secret:
        raise HTTPException(status_code=400, detail="Missing SPOTIFY_CLIENT_ID or SPOTIFY_CLIENT_SECRET env vars")
    cache_path = None  # we store tokens separately
    return SpotifyOAuth(client_id=client_id, client_secret=client_secret, redirect_uri=redirect_uri, scope=SPOTIFY_SCOPES, cache_path=cache_path)

def _get_token_info() -> Dict[str, Any] | None:
    return _load_json(SPOTIFY_TOKENS, None)

def _save_token_info(token_info: Dict[str, Any]):
    _ensure_spotify_dirs()
    _save_json(SPOTIFY_TOKENS, token_info)

def _ensure_sp_client():
    if spotipy is None:
        raise HTTPException(status_code=500, detail="spotipy is not installed. pip install spotipy")
    oauth = _get_sp_oauth()
    token_info = _get_token_info()
    if not token_info:
        raise HTTPException(status_code=401, detail="Not authenticated. Visit /spotify/login to authorize.")
    # refresh if needed
    if time.time() > token_info.get("expires_at", 0) - 60:
        token_info = oauth.refresh_access_token(token_info.get("refresh_token"))
        _save_token_info(token_info)
    return spotipy.Spotify(auth=token_info["access_token"])  # type: ignore[arg-type]

@app.get("/spotify/login")
def spotify_login():
    oauth = _get_sp_oauth()
    auth_url = oauth.get_authorize_url()
    return {"authorize_url": auth_url}

@app.get("/spotify/callback")
def spotify_callback(code: str, state: str | None = None):
    oauth = _get_sp_oauth()
    token_info = oauth.get_access_token(code, as_dict=True)
    _save_token_info(token_info)
    return {"ok": True, "expires_at": token_info.get("expires_at")}

@app.get("/spotify/me")
def spotify_me():
    sp = _ensure_sp_client()
    return sp.me()

@app.get("/spotify/playlists")
def spotify_playlists(limit: int = 50, offset: int = 0):
    sp = _ensure_sp_client()
    playlists = sp.current_user_playlists(limit=limit, offset=offset)
    return playlists

@app.get("/spotify/playlist_tracks")
def spotify_playlist_tracks(playlist_id: str, limit: int = 100):
    sp = _ensure_sp_client()
    out = []
    meta = _load_json(SPOTIFY_META, {})
    results = sp.playlist_items(playlist_id, limit=min(100, limit))
    ids_for_isrc: List[str] = []
    idx_map: Dict[str, Dict[str, Any]] = {}
    while True:
        for item in results.get("items", []):
            tr = item.get("track") or {}
            if not tr:
                continue
            tid = tr.get("id")
            if not tid:
                continue
            rec = {
                "id": tid,
                "uri": tr.get("uri"),
                "name": tr.get("name"),
                "artists": [a.get("name") for a in (tr.get("artists") or [])],
                "preview_url": tr.get("preview_url"),
                "isrc": (tr.get("external_ids", {}) or {}).get("isrc"),
            }
            if not rec["isrc"]:
                ids_for_isrc.append(tid)
                idx_map[tid] = rec
            out.append(rec)
            meta[tid] = rec
        if results.get("next") and len(out) < limit:
            results = sp.next(results)
        else:
            break
    # Enrich missing ISRCs in batches (50 max per Spotify API call)
    for i in range(0, len(ids_for_isrc), 50):
        batch = ids_for_isrc[i:i+50]
        if not batch:
            continue
        try:
            tracks = sp.tracks(batch)
            for tr in tracks.get("tracks", []) or []:
                tid = tr.get("id")
                if not tid:
                    continue
                isrc = (tr.get("external_ids", {}) or {}).get("isrc")
                if isrc and tid in idx_map:
                    idx_map[tid]["isrc"] = isrc
                    meta[tid]["isrc"] = isrc
        except Exception:
            # best effort; skip if Spotify blocks enrichment
            pass
    _ensure_spotify_dirs()
    _save_json(SPOTIFY_META, meta)
    return {"tracks": out}

class CachePlaylistReq(BaseModel):
    playlist_id: str
    limit: int = 200

def _download(url: str, dst: str):
    if requests is None:
        raise HTTPException(status_code=500, detail="requests missing; install spotipy which depends on requests")
    if os.path.exists(dst):
        return
    r = requests.get(url, stream=True)
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Failed to download preview: {r.status_code}")
    with open(dst, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)

def _audio_to_wav(src_path: str, wav_path: str, sr: int = 22050):
    if os.path.exists(wav_path):
        return
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)
    # Requires ffmpeg installed
    cmd = ["ffmpeg", "-y", "-i", src_path, "-ac", "1", "-ar", str(sr), wav_path]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ffmpeg failed for {src_path}: {e}")

def _url_guess_ext(url: str) -> str:
    try:
        from urllib.parse import urlparse
        path = urlparse(url).path
        _, ext = os.path.splitext(path)
        if ext:
            return ext
    except Exception:
        pass
    return ".mp3"

def _deezer_preview_by_isrc(isrc: str) -> str | None:
    if requests is None:
        return None
    try:
        # Deezer search by ISRC. Quote ISRC to favor exact match.
        url = f"https://api.deezer.com/search?q=isrc:%22{isrc}%22"
        r = requests.get(url, timeout=8)
        if r.status_code != 200:
            return None
        data = r.json() or {}
        items = data.get("data") or []
        if not items:
            return None
        # Pick first item's preview
        prev = items[0].get("preview")
        return prev or None
    except Exception:
        return None

def _itunes_preview_by_meta(artist: str | None, title: str | None) -> str | None:
    if requests is None:
        return None
    if not title:
        return None
    try:
        q = title
        if artist:
            q = f"{artist} {title}"
        params = {
            "term": q,
            "media": "music",
            "limit": 5,
            "country": "US",
        }
        r = requests.get("https://itunes.apple.com/search", params=params, timeout=8)
        if r.status_code != 200:
            return None
        data = r.json() or {}
        results = data.get("results") or []
        if not results:
            return None
        # Prefer exact-ish match on track/artist names if available
        title_l = (title or "").lower()
        artist_l = (artist or "").lower()
        for res in results:
            t = (res.get("trackName") or "").lower()
            a = (res.get("artistName") or "").lower()
            if title_l in t and (not artist_l or artist_l in a):
                return res.get("previewUrl") or None
        return results[0].get("previewUrl") or None
    except Exception:
        return None

@app.post("/spotify/cache_playlist_previews")
def spotify_cache_playlist_previews(req: CachePlaylistReq):
    sp = _ensure_sp_client()
    _ensure_spotify_dirs()
    tracks = spotify_playlist_tracks(req.playlist_id, limit=req.limit)["tracks"]
    downloaded = 0
    converted = 0
    skipped = 0
    by_source = {"spotify": 0, "deezer": 0, "itunes": 0}
    meta = _load_json(SPOTIFY_META, {})
    for tr in tracks:
        tid = tr["id"]
        url = tr.get("preview_url")
        source = None
        # Fallbacks if Spotify preview is missing
        if not url:
            isrc = tr.get("isrc") or (meta.get(tid, {}) or {}).get("isrc")
            if isrc:
                url = _deezer_preview_by_isrc(isrc)
                source = "deezer" if url else None
            if not url:
                artist = (tr.get("artists") or [None])[0]
                title = tr.get("name")
                url = _itunes_preview_by_meta(artist, title)
                source = "itunes" if url else None
        else:
            source = "spotify"

        if not url:
            skipped += 1
            continue

        ext = _url_guess_ext(url)
        prev_path = os.path.join(SPOTIFY_PREVIEWS, f"{tid}{ext}")
        wav = os.path.join(SPOTIFY_WAV, f"{tid}.wav")
        if not os.path.exists(prev_path):
            _download(url, prev_path); downloaded += 1
        if not os.path.exists(wav):
            _audio_to_wav(prev_path, wav); converted += 1
        by_source[source or "spotify"] = by_source.get(source or "spotify", 0) + 1
        # Update meta
        m = meta.get(tid, {})
        m["fetched_preview_url"] = url
        m["preview_source"] = source or "spotify"
        meta[tid] = m
    _save_json(SPOTIFY_META, meta)
    return {"ok": True, "downloaded": downloaded, "converted": converted, "skipped_no_preview": skipped, "downloaded_by": by_source}

class EmbedPlaylistReq(BaseModel):
    playlist_id: str
    limit: int = 200

@app.post("/spotify/embed_playlist")
def spotify_embed_playlist(req: EmbedPlaylistReq):
    tracks = spotify_playlist_tracks(req.playlist_id, limit=req.limit)["tracks"]
    os.makedirs(VEC_DIR, exist_ok=True)
    added = 0
    cached = 0
    for tr in tracks:
        tid = tr["id"]
        wav = os.path.join(SPOTIFY_WAV, f"{tid}.wav")
        if not os.path.exists(wav):
            # skip tracks without cached audio
            continue
        fused_np = os.path.join(VEC_DIR, f"{tid}_fused.npy")
        clap_np = os.path.join(VEC_DIR, f"{tid}_clap.npy")
        if os.path.exists(fused_np) and os.path.exists(clap_np):
            z = np.load(fused_np).astype("float32")
            v_clap = np.load(clap_np).astype("float32")
            cached += 1
        else:
            vecs = fused_vector(wav)
            z = vecs["fused"]
            v_clap = vecs["clap"]
            try:
                np.save(fused_np, z)
                np.save(clap_np, v_clap)
            except Exception:
                pass
        if tid not in fused_index.ids:
            try:
                fused_index.add(z, tid)
                added += 1
            except ValueError as e:
                # Likely dimension mismatch vs persisted fused index
                raise HTTPException(status_code=400, detail={
                    "error": str(e),
                    "index": "fused",
                    "hint": "Fused index dimensionality differs from current embeddings. Call POST /admin/reset with {\"reset_fused\": true, \"delete_vectors\": false} to rebuild from cached vectors, or set delete_vectors=true to recompute all vectors.",
                    "progress": {"added": added, "cached": cached}
                })
        if tid not in clap_index.ids:
            try:
                clap_index.add(v_clap, tid)
            except ValueError as e:
                # Likely dimension mismatch vs persisted CLAP index
                raise HTTPException(status_code=400, detail={
                    "error": str(e),
                    "index": "clap",
                    "hint": "CLAP index dimensionality differs from current embeddings. Call POST /admin/reset with {\"reset_clap\": true, \"delete_vectors\": false} to rebuild from cached vectors, or set delete_vectors=true to recompute all vectors.",
                    "progress": {"added": added, "cached": cached}
                })
    return {"ok": True, "added": added, "cached": cached}

class RecommendFromPlaylistReq(BaseModel):
    playlist_id: str
    k: int = 50
    exclude_seed: bool = True

@app.post("/spotify/recommend_from_playlist")
def spotify_recommend_from_playlist(req: RecommendFromPlaylistReq):
    tracks = spotify_playlist_tracks(req.playlist_id, limit=1000)["tracks"]
    seed_ids = [t["id"] for t in tracks if t.get("preview_url")]
    if not seed_ids:
        raise HTTPException(status_code=400, detail="No eligible seed tracks with previews in this playlist")
    vecs = []
    for tid in seed_ids:
        fused_np = os.path.join(VEC_DIR, f"{tid}_fused.npy")
        if os.path.exists(fused_np):
            v = np.load(fused_np).astype("float32")
        else:
            wav = os.path.join(SPOTIFY_WAV, f"{tid}.wav")
            if not os.path.exists(wav):
                # skip if not cached
                continue
            v = fused_vector(wav)["fused"]
            try:
                np.save(fused_np, v)
            except Exception:
                pass
        vecs.append(v)
    if not vecs:
        raise HTTPException(status_code=400, detail="No seed vectors found. Run /spotify/cache_playlist_previews and /spotify/embed_playlist first.")
    q = np.mean(np.stack(vecs, axis=0), axis=0).astype("float32")
    q /= (np.linalg.norm(q) + 1e-8)
    if not fused_index.init:
        return {"neighbors": []}
    hits = fused_index.search(q, k=req.k + (len(seed_ids) if req.exclude_seed else 0))
    if req.exclude_seed:
        seed_set = set(seed_ids)
        hits = [h for h in hits if h["track_id"] not in seed_set]
        hits = hits[: req.k]
    meta = _load_json(SPOTIFY_META, {})
    enriched = []
    for h in hits:
        tid = h["track_id"]
        m = meta.get(tid, {})
        enriched.append({
            "track_id": tid,
            "uri": m.get("uri"),
            "name": m.get("name"),
            "artists": m.get("artists"),
            "distance": h["distance"],
        })
    return {"neighbors": enriched}

class CreatePlaylistReq(BaseModel):
    name: str
    public: bool = False
    description: str | None = None
    track_uris: List[str]

@app.post("/spotify/create_playlist")
def spotify_create_playlist(req: CreatePlaylistReq):
    sp = _ensure_sp_client()
    me = sp.me()
    user_id = me.get("id")
    if not user_id:
        raise HTTPException(status_code=500, detail="Failed to get user id")
    pl = sp.user_playlist_create(user=user_id, name=req.name, public=req.public, description=req.description or "")
    pl_id = pl.get("id")
    if not pl_id:
        raise HTTPException(status_code=500, detail="Failed to create playlist")
    # Add tracks in chunks of 100
    uris = list(req.track_uris)
    for i in range(0, len(uris), 100):
        sp.playlist_add_items(pl_id, uris[i:i+100])
    return {"ok": True, "playlist_id": pl_id, "external_url": pl.get("external_urls", {}).get("spotify")}

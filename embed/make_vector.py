\
import numpy as np
from embed.classical import classical_vector
from embed.clap import CLAPEncoder
from embed.mert import MERTEncoder

# Lazy singletons
_clap = None
_mert = None

def get_clap():
    global _clap
    if _clap is None:
        _clap = CLAPEncoder()
    return _clap

def get_mert():
    global _mert
    if _mert is None:
        _mert = MERTEncoder()
    return _mert

def fused_vector(path: str, alpha=0.3, beta=0.5, gamma=0.2):
    v_classic = classical_vector(path)
    v_clap = get_clap().embed(path)
    v_mert = get_mert().embed(path)
    z = np.concatenate([alpha*v_clap, beta*v_mert, gamma*v_classic]).astype("float32")
    z /= (np.linalg.norm(z) + 1e-8)
    return {"clap": v_clap, "mert": v_mert, "classic": v_classic, "fused": z}

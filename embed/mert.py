\
import numpy as np, torch, torchaudio
from transformers import AutoProcessor, AutoModel

class MERTEncoder:
    def __init__(self, model_id="m-a-p/MERT-v1-330M", sr: int | None = None):
        self.proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
        self.model.eval()
        # Prefer the processor's expected sampling rate if available
        proc_sr = getattr(self.proc, "sampling_rate", None)
        if proc_sr is None and hasattr(self.proc, "feature_extractor"):
            proc_sr = getattr(self.proc.feature_extractor, "sampling_rate", None)
        self.sr = int(proc_sr or sr or 24000)

    def _load(self, path):
        wav, sr = torchaudio.load(path)
        if sr != self.sr:
            wav = torchaudio.functional.resample(wav, sr, self.sr)
        wav = torch.mean(wav, dim=0, keepdim=True)  # mono -> (1, T)
        return wav

    @torch.inference_mode()
    def embed(self, path: str) -> np.ndarray:
        # Convert to 1D numpy float array and wrap in a list for the processor
        wav = self._load(path).squeeze(0).detach().cpu().numpy()
        inputs = self.proc(raw_speech=[wav], sampling_rate=self.sr, return_tensors="pt")
        out = self.model(**inputs)
        hid = out.last_hidden_state.mean(dim=1)  # (1, D)
        v = hid.detach().cpu().numpy().squeeze().astype("float32")
        v /= (np.linalg.norm(v) + 1e-8)
        return v

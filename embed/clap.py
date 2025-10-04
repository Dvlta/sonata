\
import numpy as np, torch, torchaudio
from transformers import AutoProcessor, AutoModel

class CLAPEncoder:
    def __init__(self, model_id="laion/clap-htsat-fused", sr=48000):
        self.proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
        self.model.eval()
        self.sr = sr

    def _load(self, path):
        wav, sr = torchaudio.load(path)
        if sr != self.sr:
            wav = torchaudio.functional.resample(wav, sr, self.sr)
        wav = torch.mean(wav, dim=0, keepdim=True)  # mono
        return wav

    @torch.inference_mode()
    def embed(self, path: str) -> np.ndarray:
        wav = self._load(path).squeeze(0).numpy()
        inputs = self.proc(audios=wav, sampling_rate=self.sr, return_tensors="pt")
        feat = self.model.get_audio_features(**inputs)  # (1, D)
        v = feat.detach().cpu().numpy().squeeze().astype("float32")
        v /= (np.linalg.norm(v) + 1e-8)
        return v

    @torch.inference_mode()
    def text_embed(self, text: str) -> np.ndarray:
        inputs = self.proc(text=text, return_tensors="pt")
        feat = self.model.get_text_features(**inputs)  # (1, D)
        v = feat.detach().cpu().numpy().squeeze().astype("float32")
        v /= (np.linalg.norm(v) + 1e-8)
        return v

"""Reconnaissance de mots-clés : Speech Commands v0.02 (Warden, 2018), tâche à 12 classes.

Source : archives officielles de Google (licence CC BY 4.0). Rien n'est redistribué par le
dépôt : la préparation télécharge les archives, vérifie leur SHA-256 et calcule les entrées.

Partitions, sans fuite de locuteur :
- ``train`` et ``validation`` : archive principale, selon ``validation_list.txt`` et
  ``testing_list.txt`` fournis par les auteurs (répartition par locuteur, par hachage) ;
  les clips listés dans ``testing_list.txt`` sont écartés ;
- ``test`` : archive de test officielle à 12 classes (``_silence_`` et ``_unknown_`` inclus),
  la référence publiée dans la littérature.

Classes : 10 mots-clés, ``_unknown_`` (les 25 autres mots, sous-échantillonnés) et
``_silence_`` (fenêtres d'une seconde tirées des bruits de fond, avec un gain aléatoire ;
chaque fichier de bruit est coupé dans le temps entre entraînement et validation).

Entrées : log-mel fixe, (98 trames × 40 bandes), float16. Le frontal est figé dans cette
version pour que la recherche porte sur le réseau ; il pourra entrer dans l'espace de
recherche plus tard (on garde les clips bruts dans ``data/raw``).
"""

from __future__ import annotations

import io
import random
import shutil
import sys
import tarfile
import urllib.request
import wave
from pathlib import Path

import numpy as np

from singularai.datasets.base import Writer, sha256_file, stable_rank


# --- Frontal log-mel en numpy pur (pas de dépendance audio) ---------------------------------

def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    pts = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    for i in range(n_mels):
        lo, ce, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - lo) / (ce - lo), (hi - freqs) / (hi - ce)), 0, None)
    return fb


class LogMel:
    def __init__(self, sample_rate=16000, clip_seconds=1.0, n_mels=40, win_ms=25, hop_ms=10, n_fft=512,
                 fmin=20.0, fmax=7600.0):
        self.sr = sample_rate
        self.n = int(sample_rate * clip_seconds)
        self.win = int(sample_rate * win_ms / 1000)
        self.hop = int(sample_rate * hop_ms / 1000)
        self.n_fft = n_fft
        self.window = np.hanning(self.win + 1)[:-1]
        self.fb = mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax)
        self.frames = 1 + (self.n - self.win) // self.hop

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        """``batch`` : (N, échantillons) float32 dans [-1, 1] → (N, trames, bandes) float16."""
        idx = np.arange(self.win)[None, :] + self.hop * np.arange(self.frames)[:, None]
        frames = batch[:, idx] * self.window
        power = np.abs(np.fft.rfft(frames, n=self.n_fft, axis=-1)) ** 2
        mel = power @ self.fb.T
        return np.log(mel + 1e-6).astype(np.float16)


def read_wav(data: bytes, n: int | None = None) -> np.ndarray:
    """Clip 16 kHz mono 16 bits → float32 ; complété par des zéros ou tronqué à ``n`` échantillons."""
    with wave.open(io.BytesIO(data)) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1 and w.getframerate() == 16000
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if n is None:
        return x
    out = np.zeros(n, dtype=np.float32)
    out[: min(n, len(x))] = x[:n]
    return out


# --- Téléchargement et extraction -------------------------------------------------------------

def _download(url: str, dest: Path, sha256: str) -> Path:
    if dest.exists() and sha256_file(dest) == sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Téléchargement de {url}", file=sys.stderr)
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh, length=1 << 20)
    got = sha256_file(tmp)
    if got != sha256:
        tmp.unlink()
        raise RuntimeError(f"Empreinte inattendue pour {url} : {got} (attendu {sha256})")
    tmp.replace(dest)
    return dest


def _read_archive(path: Path, feat: "LogMel", batch: int = 1024) -> tuple[dict[str, np.ndarray], dict[str, bytes]]:
    """Lit l'archive en un seul passage, sans rien extraire sur disque.

    Renvoie les log-mel de chaque clip d'une seconde (calculés au fil de la lecture pour
    limiter la mémoire) et le contenu brut des autres fichiers utiles (listes, bruits de fond).
    """
    feats: dict[str, np.ndarray] = {}
    others: dict[str, bytes] = {}
    pending: list[tuple[str, np.ndarray]] = []

    def flush():
        if pending:
            out = feat(np.stack([w for _, w in pending]))
            feats.update({n: f for (n, _), f in zip(pending, out)})
            pending.clear()

    with tarfile.open(path, "r:gz") as tar:
        for m in tar:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if not m.isfile():
                continue
            if name.endswith(".txt") or name.startswith("_background_noise_/"):
                others[name] = tar.extractfile(m).read()
            elif name.endswith(".wav"):
                pending.append((name, read_wav(tar.extractfile(m).read(), feat.n)))
                if len(pending) >= batch:
                    flush()
    flush()
    return feats, others


# --- Préparation ------------------------------------------------------------------------------

def prepare(spec: dict, root: Path, out_dir: Path, manifests_dir: Path | None) -> dict:
    src = spec["source"]
    raw = root / spec.get("raw_dir", "data/raw/speech_commands_v0.02")
    archives = {k: _download(a["url"], raw / Path(a["url"]).name, a["sha256"]) for k, a in src["archives"].items()}
    keywords: list[str] = spec["keywords"]
    if not all(isinstance(k, str) for k in keywords):
        raise ValueError("Mots-clés non textuels : mettre yes, no, on, off entre guillemets dans le YAML")
    labels = keywords + ["_silence_", "_unknown_"]
    seed = int(spec["seed"])
    feat = LogMel(**spec["features"])

    print("Lecture de l'archive principale (quelques minutes)…", file=sys.stderr)
    clips, others = _read_archive(archives["main"], feat)
    val_list = set(others["validation_list.txt"].decode().split())
    test_list = set(others["testing_list.txt"].decode().split())
    noise_wavs = {n: read_wav(d) for n, d in sorted(others.items()) if n.startswith("_background_noise_/") and n.endswith(".wav")}
    clips = {n: f for n, f in clips.items() if not n.startswith("_background_noise_/")}

    by_split: dict[str, dict[str, list[str]]] = {"train": {}, "validation": {}}
    for name in clips:
        if name in test_list:
            continue
        word = name.split("/")[0]
        split = "validation" if name in val_list else "train"
        cls = word if word in keywords else "_unknown_"
        by_split[split].setdefault(cls, []).append(name)

    writer = Writer(out_dir, spec["id"], labels)
    unknown_ratio = float(spec["balance"]["unknown_per_keyword_mean"])
    silence_ratio = float(spec["balance"]["silence_per_keyword_mean"])
    noise_cut = float(spec["balance"]["noise_time_split"])  # part de chaque bruit réservée à l'entraînement
    selection = {}
    for split in ("train", "validation"):
        groups = by_split[split]
        mean_kw = int(round(np.mean([len(groups[k]) for k in keywords])))
        unk = sorted(groups["_unknown_"], key=lambda n: stable_rank(n, seed))[: int(round(mean_kw * unknown_ratio))]
        names = sorted(n for k in keywords for n in groups[k]) + sorted(unk)
        x = [clips[n] for n in names]
        y = [labels.index(n.split("/")[0]) if n.split("/")[0] in keywords else labels.index("_unknown_") for n in names]
        meta = [{"id": n, "group": n.split("/")[1].split("_nohash_")[0]} for n in names]

        n_sil = int(round(mean_kw * silence_ratio))
        sil = _silence(noise_wavs, n_sil, feat.n, split, noise_cut, seed)
        x.extend(feat(np.stack([w for w, _ in sil])))
        y += [labels.index("_silence_")] * n_sil
        meta += [{"id": m, "group": m.split("@")[0]} for _, m in sil]
        writer.write_arrays(split, np.stack(x), np.asarray(y, dtype=np.int16), meta)
        selection[split] = {"keyword_mean_per_class": mean_kw, "unknown_kept": len(unk),
                            "unknown_available": len(groups["_unknown_"]), "silence_generated": n_sil}
    del clips

    print("Lecture de l'archive de test officielle…", file=sys.stderr)
    test, _ = _read_archive(archives["test"], feat)
    names = sorted(test)
    y = np.asarray([labels.index(n.split("/")[0]) for n in names], dtype=np.int16)
    meta = [{"id": n, "group": n.split("/")[1].split("_nohash_")[0]} for n in names]
    writer.write_arrays("test", np.stack([test[n] for n in names]), y, meta)

    # Contrôle de fuite : aucun locuteur commun entre l'entraînement et le test officiel
    train_speakers = {m["group"] for m in _meta(out_dir, "train") if "@" not in m["id"]}
    test_speakers = {m["group"] for m in meta if not m["id"].startswith("_silence_")}
    leak = sorted(train_speakers & test_speakers)
    return writer.finish(spec, {
        "silence_meta_id": "fichier_de_bruit@échantillon_de_début@gain",
        "selection": selection,
        "features": {**spec["features"], "shape": [feat.frames, feat.fb.shape[0]], "dtype": "float16",
                     "layout": "(exemples, trames, bandes mel), log(mel + 1e-6)"},
        "archives_sha256": {k: sha256_file(p) for k, p in archives.items()},
        "speaker_overlap_train_test": len(leak),
    }, manifests_dir)


def _meta(out_dir: Path, split: str) -> list[dict]:
    import json
    with open(out_dir / f"{split}.meta.jsonl", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def _silence(noise: dict[str, np.ndarray], count: int, n: int, split: str, cut: float, seed: int):
    """Fenêtres d'une seconde dans les bruits de fond ; l'entraînement prend le début de chaque
    fichier, la validation la fin. Gain uniforme dans [0, 1] (0 = silence numérique)."""
    rng = random.Random(f"{seed}:{split}:silence")
    names = sorted(noise)
    out = []
    for i in range(count):
        name = names[i % len(names)]
        wav = noise[name]
        boundary = int(len(wav) * cut)
        lo, hi = (0, boundary - n) if split == "train" else (boundary, len(wav) - n)
        start = rng.randrange(lo, max(lo + 1, hi))
        gain = rng.random()
        out.append((wav[start:start + n] * gain, f"{name}@{start}@{gain:.4f}"))
    return out

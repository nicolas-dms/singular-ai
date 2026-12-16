"""Format commun des jeux préparés et préparation des trois benchmarks (versions réduites)."""
import copy
import hashlib
import io
import json
import tarfile
import wave

import numpy as np
import pytest

from singularai.datasets import audio_kws, base, text_itsm, vision_docs
from tests.conftest import ROOT


def _spec(name):
    spec = base.load_spec(ROOT / "configs" / "datasets" / f"{name}.yaml")
    return spec


# --- Format commun ----------------------------------------------------------------------------

def test_writer_roundtrip_and_balanced_subsets(tmp_path):
    spec = {"_path": str(tmp_path / "spec.yaml"), "modality": "audio", "seed": 3,
            "search_subsets": {"search_train": {"per_class": 2}, "search_validation": {"per_class": None}}}
    (tmp_path / "spec.yaml").write_text("x: 1\n", encoding="utf-8")
    w = base.Writer(tmp_path / "out", "toy", ["a", "b"])
    for split, n in (("train", 10), ("validation", 4), ("test", 4)):
        y = np.arange(n, dtype=np.int16) % 2
        meta = [{"id": f"{split}/{i}", "group": f"{split}/{i // 2}"} for i in range(n)]
        w.write_arrays(split, np.arange(n * 3, dtype=np.float16).reshape(n, 3), y, meta)
    m = w.finish(spec, {}, tmp_path / "manifests")
    assert m["subsets"]["search_train"]["total"] == 4
    assert m["id_overlap_between_splits"] == {"train/validation": 0, "train/test": 0, "validation/test": 0}
    assert (tmp_path / "manifests" / "toy.json").exists()
    sub = base.read_split(tmp_path / "out", "toy", "search_train")
    assert sorted(np.bincount(sub.y).tolist()) == [2, 2]
    again = base.read_split(tmp_path / "out", "toy", "search_train")
    assert [m["id"] for m in sub.meta] == [m["id"] for m in again.meta]
    full = base.read_split(tmp_path / "out", "toy", "train")
    assert full.x.shape == (10, 3) and len(full.meta) == 10
    with pytest.raises(ValueError):
        base.read_split(tmp_path / "out", "toy", "nope")


def test_stable_rank_is_platform_independent():
    assert base.stable_rank("yes/abc_nohash_0.wav", 1) == hashlib.sha256(b"1:yes/abc_nohash_0.wav").hexdigest()


# --- Texte ------------------------------------------------------------------------------------

def test_itsm_v2_partitions(tmp_path):
    spec = _spec("itsm_v2")
    m = text_itsm.prepare(spec, ROOT, tmp_path, None)
    assert m["family_overlap"] == {"validation_novel_in_train": 0, "test_novel_in_train": 0}
    split_of_incident = {}
    for split in base.SPLITS:
        s = base.read_split(tmp_path, "itsm_v2", split)
        for meta in s.meta:
            assert split_of_incident.setdefault(meta["group"], split) == split
        assert {meta["language"] for meta in s.meta} == {"fr", "en"}
        if split != "train":
            assert any(meta["novel"] for meta in s.meta) and not all(meta["novel"] for meta in s.meta)
        assert set(s.y.tolist()) == set(range(len(s.labels)))


# --- Vision -----------------------------------------------------------------------------------

def test_docimg_render_is_deterministic():
    spec = _spec("docimg_v1")
    cfg = {**spec["degradation"], "image_size": 64}
    a, lang_a = vision_docs.render("facture", 1, 0, 7, cfg)
    b, lang_b = vision_docs.render("facture", 1, 0, 7, cfg)
    assert a.shape == (64, 64) and a.dtype == np.uint8
    assert np.array_equal(a, b) and lang_a == lang_b


def test_docimg_layout_families_never_cross_partitions(tmp_path):
    spec = copy.deepcopy(_spec("docimg_v1"))
    spec["image_size"] = 32
    spec["generation"] = {"families_per_class": 4, "validation_families": 1, "test_families": 1,
                          "pages_per_family": {"train": 2, "validation": 2, "test": 2}}
    spec["search_subsets"] = {"search_train": {"per_class": 2}, "search_validation": {"per_class": 1}}
    m = vision_docs.prepare(spec, ROOT, tmp_path, None)
    seen = {}
    for split in base.SPLITS:
        for meta in base.read_split(tmp_path, "docimg_v1", split).meta:
            assert seen.setdefault(meta["group"], split) == split
    assert m["splits"]["train"]["total"] == 8 * 2 * 2
    assert base.read_split(tmp_path, "docimg_v1", "test").x.shape == (16, 32, 32)


# --- Audio : archive factice au format de Speech Commands -------------------------------------

def _wav(seconds=1.0, freq=440.0, sr=16000):
    t = np.arange(int(sr * seconds)) / sr
    data = (0.3 * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data)
    return buf.getvalue()


def _tar(path, files):
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo("./" + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_speech_commands_pipeline_on_fake_archives(tmp_path):
    spec = copy.deepcopy(_spec("speech_commands_kws12"))
    words = spec["keywords"] + ["bed", "cat"]
    main, test_files, val, tst = {}, {}, [], []
    for w_i, word in enumerate(words):
        for spk in range(6):
            name = f"{word}/spk{spk}_nohash_0.wav"
            main[name] = _wav(freq=200 + 40 * w_i)
            if spk == 4:
                val.append(name)
            if spk == 5:
                tst.append(name)
    main["_background_noise_/white.wav"] = _wav(seconds=5, freq=3000)
    main["validation_list.txt"] = "\n".join(val).encode()
    main["testing_list.txt"] = "\n".join(tst).encode()
    for label in spec["keywords"] + ["_silence_", "_unknown_"]:
        test_files[f"{label}/tst9_nohash_0.wav"] = _wav(freq=300)
    raw = tmp_path / "raw"
    raw.mkdir()
    for key, name, files in (("main", "main.tar.gz", main), ("test", "test.tar.gz", test_files)):
        sha = _tar(raw / name, files)
        spec["source"]["archives"][key] = {"url": f"https://example.invalid/{name}", "sha256": sha}
    spec["raw_dir"] = "raw"
    spec["search_subsets"] = {"search_train": {"per_class": 2}, "search_validation": {"per_class": 1}}
    m = audio_kws.prepare(spec, tmp_path, tmp_path / "out", None)

    assert m["speaker_overlap_train_test"] == 0
    tr = base.read_split(tmp_path / "out", "kws", "train")
    assert tr.x.shape[1:] == (98, 40) and tr.x.dtype == np.float16
    assert m["splits"]["train"]["by_label"]["yes"] == 4  # spk0..3 ; spk4 en validation, spk5 écarté
    assert m["splits"]["validation"]["by_label"]["yes"] == 1
    assert m["selection"]["train"]["unknown_available"] == 8 and m["splits"]["train"]["by_label"]["_unknown_"] == 4
    assert m["splits"]["train"]["by_label"]["_silence_"] == 4
    assert m["splits"]["test"]["total"] == 12
    assert not any("spk5" in meta["id"] for meta in tr.meta)


def test_silence_windows_respect_time_split():
    noise = {"n.wav": np.arange(100_000, dtype=np.float32)}
    for split, ok in (("train", lambda s: s + 16000 <= 80_000), ("validation", lambda s: s >= 80_000)):
        for _, ident in audio_kws._silence(noise, 50, 16000, split, 0.8, 1):
            assert ok(int(ident.split("@")[1]))


def test_logmel_shape():
    feat = audio_kws.LogMel()
    out = feat(np.zeros((2, 16000), dtype=np.float32))
    assert out.shape == (2, 98, 40) and out.dtype == np.float16

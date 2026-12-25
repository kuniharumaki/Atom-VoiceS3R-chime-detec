from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

# Configure isolated test data directory before importing app modules
import shutil
import tempfile

TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix="chime_ml_test_"))
os.environ["DATA_DIR"] = str(TEST_DATA_DIR)
os.environ["SEED_DIR"] = str(Path(__file__).resolve().parents[2] / "chime-data")
os.environ["MQTT_HOST"] = ""
os.environ["DEVICE_IP"] = ""


@pytest.fixture(scope="session", autouse=True)
def _cleanup_test_dir():
    yield
    shutil.rmtree(TEST_DATA_DIR, ignore_errors=True)

from app import config, db, features, trainer  # noqa: E402
from app.main import app  # noqa: E402

CHIME_DATA_DIR = Path(__file__).resolve().parents[2] / "chime-data"


def _synth_wav(freq_hz: float, duration_s: float = 2.56, amp: float = 20000.0, warble_hz: float = 0.0) -> bytes:
    n = int(features.SAMPLE_RATE * duration_s)
    t = np.arange(n, dtype=np.float64) / features.SAMPLE_RATE
    if warble_hz > 0:
        f_inst = freq_hz + 180.0 * np.sin(2.0 * np.pi * warble_hz * t)
        phase = 2.0 * np.pi * np.cumsum(f_inst) / features.SAMPLE_RATE
        sig = amp * np.sin(phase)
    else:
        sig = amp * np.sin(2.0 * np.pi * freq_hz * t)
    # Zero out first 0.512s (pre-trigger)
    sig[: features.PRE_TRIGGER_FRAMES * features.FFT_SAMPLES] = 0.0
    pcm = np.clip(np.round(sig), -32768, 32767).astype(np.int16)
    return features.encode_16k_mono_wav(pcm)


def _synth_impulse_noise(duration_s: float = 2.56) -> bytes:
    rng = np.random.default_rng(123)
    n = int(features.SAMPLE_RATE * duration_s)
    sig = rng.normal(0.0, 2500.0, size=n)
    # Short broadband bang around 0.6s
    bang_start = int(0.6 * features.SAMPLE_RATE)
    sig[bang_start : bang_start + 1200] += rng.normal(0.0, 14000.0, size=1200)
    pcm = np.clip(np.round(sig), -32768, 32767).astype(np.int16)
    return features.encode_16k_mono_wav(pcm)


def test_real_chime_wav_extraction():
    genkan_path = CHIME_DATA_DIR / "chime_sample-玄関_20260822.wav"
    entrance_path = CHIME_DATA_DIR / "chime_sample-エントランス_20260822.wav"
    assert genkan_path.exists()
    assert entrance_path.exists()

    feat_g, wav_g = features.extract_features_from_wav_bytes(genkan_path.read_bytes())
    feat_e, wav_e = features.extract_features_from_wav_bytes(entrance_path.read_bytes())

    assert len(feat_g) == features.FEATURE_DIM
    assert len(feat_e) == features.FEATURE_DIM
    assert len(wav_g) == 44 + features.EVENT_WAV_SAMPLES * 2
    assert len(wav_e) == 44 + features.EVENT_WAV_SAMPLES * 2
    # Both real chimes should show high Ding1 dominance (feature[85]) and Dong1 dominance (feature[86])
    assert feat_g[85] > 0.05
    assert feat_g[86] > 0.05
    assert feat_e[85] > 0.05


def test_multiclass_training_with_phone_class():
    genkan_wavs = [
        CHIME_DATA_DIR / "chime_sample-玄関_20260822.wav",
        CHIME_DATA_DIR / "chime_sample1.wav",
    ]
    entrance_wavs = [
        CHIME_DATA_DIR / "chime_sample-エントランス_20260822.wav",
        CHIME_DATA_DIR / "chime_sample2.wav",
    ]

    labeled_events = []
    for p in genkan_wavs:
        f, _ = features.extract_features_from_wav_bytes(p.read_bytes())
        labeled_events.append({"label": "Genkan", "features": f})
    for p in entrance_wavs:
        f, _ = features.extract_features_from_wav_bytes(p.read_bytes())
        labeled_events.append({"label": "Entrance", "features": f})

    # Synthetic telephone warble ringtone (~1800 Hz, 14 Hz trill)
    for amp in (18000.0, 22000.0):
        f_phone, _ = features.extract_features_from_wav_bytes(_synth_wav(1800.0, amp=amp, warble_hz=14.0))
        labeled_events.append({"label": "Phone", "features": f_phone})

    # Impulse noise examples
    for _ in range(3):
        f_noise, _ = features.extract_features_from_wav_bytes(_synth_impulse_noise())
        labeled_events.append({"label": "Noise", "features": f_noise})

    model_dict, metrics = trainer.train_model_from_events(
        labeled_events, ["Noise", "Genkan", "Entrance", "Phone"]
    )

    assert metrics["positive_recall"] == 1.0
    assert model_dict["classes"] == ["Noise", "Genkan", "Entrance", "Phone"]
    # Trigger band mask must cover Ding (band 5) AND Phone (~1800Hz = band 11)
    assert model_dict["trigger_band_mask"] & (1 << 5)
    assert model_dict["trigger_band_mask"] & (1 << 11)

    # Verify unseen Phone amplitude and unseen impulse noise
    f_phone_test, _ = features.extract_features_from_wav_bytes(_synth_wav(1820.0, amp=19500.0, warble_hz=14.0))
    res_phone = trainer.evaluate_model_json(model_dict, f_phone_test)
    assert res_phone["accepted"] is True
    assert res_phone["predicted_class"] == "Phone"

    f_unseen_noise, _ = features.extract_features_from_wav_bytes(_synth_impulse_noise())
    res_noise = trainer.evaluate_model_json(model_dict, f_unseen_noise)
    assert res_noise["accepted"] is False
    assert res_noise["predicted_class"] == "Noise"


def test_fastapi_endpoints_flow(tmp_path):
    config.DATA_DIR = tmp_path
    config.AUDIO_DIR = tmp_path / "audio"
    config.MODELS_DIR = tmp_path / "models"
    config.DB_PATH = tmp_path / "test.db"

    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "/app.js?v=2" in r_index.text

        r_js = client.get("/app.js")
        assert r_js.status_code == 200
        assert "prevClassesSig" in r_js.text

        r_seed = client.post("/api/events/import-seeds")
        assert r_seed.status_code == 200
        assert r_seed.json()["imported"] == 4

        r_cls = client.post("/api/classes", json={"name": "Phone", "display_name": "電話", "color": "#38bdf8"})
        assert r_cls.status_code == 200

        phone_wav = _synth_wav(1800.0, amp=20000.0, warble_hz=14.0)
        r_up = client.post(
            "/api/events/upload",
            files={"file": ("phone.wav", phone_wav, "audio/wav")},
            data={"label": "Phone", "notes": "test phone"},
        )
        assert r_up.status_code == 200
        ev_id = r_up.json()["id"]

        r_wav = client.get(f"/api/events/{ev_id}/audio")
        assert r_wav.status_code == 200
        assert r_wav.headers["content-type"] == "audio/wav"

        r_train = client.post("/api/train", json={"deploy": False})
        assert r_train.status_code == 200
        data = r_train.json()
        assert data["version"] >= 1
        assert data["metrics"]["positive_recall"] == 1.0


def test_early_horizon_detection_and_tight_mask(tmp_path):
    events = []
    for i, (fname, lbl) in enumerate([
        ("chime_sample-玄関_20260822.wav", "Genkan"),
        ("chime_sample1.wav", "Genkan"),
        ("chime_sample-エントランス_20260822.wav", "Entrance"),
        ("chime_sample2.wav", "Entrance"),
    ]):
        raw = (CHIME_DATA_DIR / fname).read_bytes()
        feat, cwav = features.extract_features_from_wav_bytes(raw)
        wname = f"chime_{i}.wav"
        (tmp_path / wname).write_bytes(cwav)
        events.append({"label": lbl, "features": feat, "audio_filename": wname})

    for j in range(3):
        nwav = _synth_impulse_noise()
        nf, _ = features.extract_features_from_wav_bytes(nwav)
        nwname = f"noise_{j}.wav"
        (tmp_path / nwname).write_bytes(nwav)
        events.append({"label": "Noise", "features": nf, "audio_filename": nwname})

    # 1. Chime-only model must have tight trigger_band_mask == (1 << 5)
    chime_model, chime_metrics = trainer.train_model_from_events(
        events, ["Noise", "Genkan", "Entrance"], audio_dir=tmp_path
    )
    assert chime_metrics["positive_recall"] == 1.0
    assert chime_model["trigger_band_mask"] == (1 << 5)

    # Verify early Entrance (16 frames ~ 1.0s) and early Genkan (22 frames ~ 1.4s)
    ent_frames = features.extract_post_frames_from_wav_bytes((tmp_path / "chime_2.wav").read_bytes())
    ent_f16 = features.extract_event_features_partial(ent_frames, 16)
    res_ent_early = trainer.evaluate_model_json(chime_model, ent_f16, num_frames=16, early_chime_hint="Entrance")
    assert res_ent_early["accepted"] is True
    assert res_ent_early["predicted_class"] == "Entrance"

    gen_frames = features.extract_post_frames_from_wav_bytes((tmp_path / "chime_0.wav").read_bytes())
    gen_f22 = features.extract_event_features_partial(gen_frames, 22)
    res_gen_early = trainer.evaluate_model_json(chime_model, gen_f22, num_frames=22, early_chime_hint="Genkan")
    assert res_gen_early["accepted"] is True
    assert res_gen_early["predicted_class"] == "Genkan"

    # Verify unseen impulse noise is rejected at 16, 22, and 32 frames
    noise_frames = features.extract_post_frames_from_wav_bytes(_synth_impulse_noise())
    for n_h in (16, 22, 32):
        nf_h = features.extract_event_features_partial(noise_frames, n_h)
        res_n = trainer.evaluate_model_json(chime_model, nf_h, num_frames=n_h)
        assert res_n["accepted"] is False
        assert res_n["predicted_class"] == "Noise"

    # 2. Adding Phone class (1800Hz warble) adds band 11 and triggers early at 16 frames
    for k, amp in enumerate((18000.0, 22000.0)):
        pwav = _synth_wav(1800.0, amp=amp, warble_hz=14.0)
        pf, _ = features.extract_features_from_wav_bytes(pwav)
        pwname = f"phone_{k}.wav"
        (tmp_path / pwname).write_bytes(pwav)
        events.append({"label": "Phone", "features": pf, "audio_filename": pwname})

    multi_model, multi_metrics = trainer.train_model_from_events(
        events, ["Noise", "Genkan", "Entrance", "Phone"], audio_dir=tmp_path
    )
    assert multi_metrics["positive_recall"] == 1.0
    assert multi_model["trigger_band_mask"] == ((1 << 5) | (1 << 11))

    phone_frames = features.extract_post_frames_from_wav_bytes(_synth_wav(1810.0, amp=19500.0, warble_hz=14.0))
    phone_f16 = features.extract_event_features_partial(phone_frames, 16)
    res_phone_early = trainer.evaluate_model_json(multi_model, phone_f16, num_frames=16)
    assert res_phone_early["accepted"] is True
    assert res_phone_early["predicted_class"] == "Phone"


def test_jst_timestamps_and_migration(tmp_path):
    assert db.jst_now_iso().endswith("+09:00")

    test_db = tmp_path / "jst_test.db"
    db.init_db(test_db)
    conn = db.get_connection(test_db)
    try:
        # Insert legacy +00:00 rows for seed, device, class, and model
        conn.execute(
            "UPDATE sound_classes SET created_at = '2026-12-25T04:46:44+00:00' WHERE name = 'Genkan'"
        )
        conn.execute(
            """
            INSERT INTO events (boot_id, device_event_id, source, datetime_str, features_json, created_at)
            VALUES
              (0, 0, 'seed', '2026-12-25 04:50:00', '[]', '2026-12-25T04:50:00+00:00'),
              (123, 1, 'device', '2026-12-25 13:55:00', '[]', '2026-12-25T04:55:00+00:00')
            """
        )
        conn.execute(
            """
            INSERT INTO models (created_at, classes_json, metrics_json, model_json, deployed_at)
            VALUES ('2026-12-25T05:08:54+00:00', '["Noise","Genkan"]', '{}', '{"trained_at":"2026-12-25T05:08:54+00:00"}', '2026-12-25T05:08:54+00:00')
            """
        )
        conn.commit()
    finally:
        conn.close()

    # Re-run init_db to trigger idempotent JST migration
    db.init_db(test_db)
    conn = db.get_connection(test_db)
    try:
        cls_row = conn.execute("SELECT created_at FROM sound_classes WHERE name = 'Genkan'").fetchone()
        assert cls_row["created_at"] == "2026-12-25T13:46:44+09:00"

        seed_row = conn.execute("SELECT datetime_str, created_at FROM events WHERE source = 'seed'").fetchone()
        assert seed_row["datetime_str"] == "2026-12-25 13:50:00"
        assert seed_row["created_at"] == "2026-12-25T13:50:00+09:00"

        dev_row = conn.execute("SELECT datetime_str, created_at FROM events WHERE source = 'device'").fetchone()
        assert dev_row["datetime_str"] == "2026-12-25 13:55:00"  # ESP32 JST preserved
        assert dev_row["created_at"] == "2026-12-25T13:55:00+09:00"

        m_row = db.get_latest_model(conn)
        assert m_row["created_at"] == "2026-12-25T14:08:54+09:00"
        assert m_row["deployed_at"] == "2026-12-25T14:08:54+09:00"
        assert m_row["model"]["trained_at"] == "2026-12-25T14:08:54+09:00"
    finally:
        conn.close()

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
        assert "/app.js?v=5" in r_index.text
        assert "/favicon.svg" in r_index.text
        assert "th-eff-conf" in r_index.text
        assert "th-skip-conf" in r_index.text

        assert client.get("/favicon.svg").status_code == 200
        assert client.get("/favicon.ico").status_code == 200

        r_js = client.get("/app.js")
        assert r_js.status_code == 200
        assert "prevClassesSig" in r_js.text
        assert "DEFAULT_SMART_THRESHOLDS" in r_js.text
        assert "matchesHighEffect" in r_js.text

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


def test_bulk_operations_and_cutoff_cleanup(tmp_path):
    config.DATA_DIR = tmp_path
    config.AUDIO_DIR = tmp_path / "audio"
    config.MODELS_DIR = tmp_path / "models"
    config.DB_PATH = tmp_path / "bulk_test.db"

    with TestClient(app) as client:
        conn = db.get_connection()
        try:
            config.AUDIO_DIR.mkdir(parents=True, exist_ok=True)
            dummy_wav = _synth_impulse_noise()
            specs = [
                # (datetime_str, published_mqtt, label, wav_name)
                ("2026-12-20 10:00:00", False, None, "old_unlabeled_1.wav"),
                ("2026-12-21 10:00:00", False, None, "old_unlabeled_2.wav"),
                ("2026-12-21 12:00:00", False, "Noise", "old_labeled_noise.wav"),
                ("2026-12-21 14:00:00", True, None, "old_published.wav"),
                ("2026-12-24 10:00:00", False, None, "new_unlabeled_1.wav"),
                ("2026-12-24 12:00:00", False, None, "new_unlabeled_2.wav"),
            ]
            ids = []
            for idx, (dt_s, pub, lbl, wname) in enumerate(specs, start=1):
                (config.AUDIO_DIR / wname).write_bytes(dummy_wav)
                ev_id = db.insert_event(
                    conn,
                    boot_id=999,
                    device_event_id=idx,
                    source="device",
                    datetime_str=dt_s,
                    predicted_class="Noise",
                    baseline_result="Abort",
                    confidence=0.5,
                    prototype_sim=0.3,
                    published_mqtt=pub,
                    reason="test",
                    timeline="test",
                    max_amp=16000.0,
                    features=[0.0] * features.FEATURE_DIM,
                    audio_filename=wname,
                    label=lbl,
                )
                ids.append(ev_id)
        finally:
            conn.close()

        # 1. Dry-run cutoff cleanup <= 2026-12-22T00:00 (must match only old_unlabeled_1 & old_unlabeled_2)
        r_dry = client.post(
            "/api/events/cleanup-unlabeled",
            json={"before": "2026-12-22T00:00", "dry_run": True},
        )
        assert r_dry.status_code == 200
        assert r_dry.json()["matched"] == 2
        assert r_dry.json()["estimated_bytes"] > 0

        # 2. Execute cutoff cleanup
        r_exec = client.post(
            "/api/events/cleanup-unlabeled",
            json={"before": "2026-12-22T00:00", "dry_run": False},
        )
        assert r_exec.status_code == 200
        assert r_exec.json()["deleted"] == 2
        assert not (config.AUDIO_DIR / "old_unlabeled_1.wav").exists()
        assert not (config.AUDIO_DIR / "old_unlabeled_2.wav").exists()
        # Labeled & published events must remain untouched
        assert (config.AUDIO_DIR / "old_labeled_noise.wav").exists()
        assert (config.AUDIO_DIR / "old_published.wav").exists()
        assert (config.AUDIO_DIR / "new_unlabeled_1.wav").exists()

        # 3. Bulk label the two new unlabeled events
        r_bl = client.post(
            "/api/events/bulk-label",
            json={"event_ids": [ids[4], ids[5]], "label": "Noise"},
        )
        assert r_bl.status_code == 200
        assert r_bl.json()["updated"] == 2

        # 4. Bulk delete one of them + old_labeled_noise
        r_bd = client.post(
            "/api/events/bulk-delete",
            json={"event_ids": [ids[2], ids[4]]},
        )
        assert r_bd.status_code == 200
        assert r_bd.json()["deleted"] == 2
        assert not (config.AUDIO_DIR / "old_labeled_noise.wav").exists()
        assert not (config.AUDIO_DIR / "new_unlabeled_1.wav").exists()
        assert (config.AUDIO_DIR / "new_unlabeled_2.wav").exists()


def test_device_config_proxy_onset_tuning(tmp_path, monkeypatch):
    import app.main as main_mod

    config.DATA_DIR = tmp_path
    config.AUDIO_DIR = tmp_path / "audio"
    config.MODELS_DIR = tmp_path / "models"
    config.DB_PATH = tmp_path / "cfg_test.db"

    captured: dict = {}

    class _FakeResponse:
        status_code = 200
        text = "ok"

        def __init__(self, payload: dict):
            self._payload = payload

        def json(self):
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str):
            captured["get_url"] = url
            return _FakeResponse(
                {
                    "ml_enabled": True,
                    "amp_threshold_start": 15000.0,
                    "onset_purity_min": 0.18,
                    "onset_low_ratio_max": 0.65,
                    "min_tonal_frames": 3,
                    "discovery_amp_threshold": 8000.0,
                }
            )

        async def post(self, url: str, json: dict):
            captured["post_url"] = url
            captured["post_json"] = json
            return _FakeResponse({"ok": True, **json})

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeAsyncClient)

    with TestClient(app) as client:
        conn = db.get_connection()
        try:
            db.update_settings(conn, {"device_ip": "192.168.50.102"})
        finally:
            conn.close()

        r_get = client.get("/api/device/config")
        assert r_get.status_code == 200
        assert captured["get_url"] == "http://192.168.50.102/api/config"
        assert r_get.json()["onset_purity_min"] == 0.18
        assert r_get.json()["onset_low_ratio_max"] == 0.65
        assert r_get.json()["min_tonal_frames"] == 3

        r_post = client.post(
            "/api/device/config",
            json={
                "amp_threshold_start": 16000.0,
                "onset_purity_min": 0.2,
                "onset_low_ratio_max": 0.6,
                "min_tonal_frames": 3,
            },
        )
        assert r_post.status_code == 200
        assert captured["post_url"] == "http://192.168.50.102/api/config"
        assert captured["post_json"] == {
            "amp_threshold_start": 16000.0,
            "onset_purity_min": 0.2,
            "onset_low_ratio_max": 0.6,
            "min_tonal_frames": 3,
        }

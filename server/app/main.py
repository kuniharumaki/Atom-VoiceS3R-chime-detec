from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, db, features, trainer
from .collector import DeviceCollector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

collector = DeviceCollector()
STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    config.ensure_data_dirs()
    db.init_db()
    import asyncio

    collector.start(asyncio.get_running_loop())
    try:
        yield
    finally:
        await collector.stop()


app = FastAPI(title="Chime ML Studio", lifespan=lifespan)


class EventLabelPatch(BaseModel):
    label: str | None = None
    notes: str | None = None


class BulkLabelRequest(BaseModel):
    event_ids: list[int]
    label: str | None = None


class BulkDeleteRequest(BaseModel):
    event_ids: list[int]


class CleanupUnlabeledRequest(BaseModel):
    before: str
    include_published: bool = False
    dry_run: bool = False


class SoundClassCreate(BaseModel):
    name: str
    display_name: str
    color: str = "#38bdf8"


class TrainRequest(BaseModel):
    deploy: bool = False


class SettingsUpdate(BaseModel):
    device_ip: str | None = None
    mqtt_host: str | None = None
    mqtt_port: int | None = None
    mqtt_topic: str | None = None


class DeviceConfigProxy(BaseModel):
    ml_enabled: bool | None = None
    amp_threshold_start: float | None = None
    amp_threshold_continue: float | None = None
    amp_threshold_ding2: float | None = None
    discovery_amp_threshold: float | None = None
    onset_purity_min: float | None = None
    onset_low_ratio_max: float | None = None
    min_tonal_frames: int | None = None
    cooldown_ms: int | None = None
    discovery_mode: bool | None = None
    discovery_timeout_sec: int | None = None


def _get_device_ip(conn) -> str:
    return db.get_settings(conn).get("device_ip", "").strip()


async def _push_model_to_device(device_ip: str, model_dict: dict[str, Any]) -> dict[str, Any]:
    if not device_ip:
        raise HTTPException(status_code=400, detail="マイコンのIPアドレスが未設定です。設定からIPを入力するかMQTT自動検出をお待ちください。")
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(f"http://{device_ip}/api/model", json=model_dict)
            if resp.status_code != 200:
                raise HTTPException(status_code=502, detail=f"マイコンへのモデル反映に失敗: HTTP {resp.status_code} {resp.text}")
            return resp.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"マイコン ({device_ip}) に接続できません: {exc}")


@app.get("/api/health")
def health():
    return {"status": "ok", "mqtt_connected": collector.mqtt_connected}


@app.get("/api/dashboard")
async def get_dashboard():
    conn = db.get_connection()
    try:
        settings = db.get_settings(conn)
        classes = db.list_classes(conn)
        latest_model = db.get_latest_model(conn)
        total_events = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
        unlabeled_events = int(conn.execute("SELECT COUNT(*) FROM events WHERE label IS NULL").fetchone()[0])
        blocked_events = int(conn.execute("SELECT COUNT(*) FROM events WHERE published_mqtt = 0").fetchone()[0])
    finally:
        conn.close()

    device_ip = settings.get("device_ip", "").strip()
    device_status: dict[str, Any] | None = None
    device_error: str | None = None
    if device_ip:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"http://{device_ip}/api/status")
                if r.status_code == 200:
                    device_status = r.json()
                else:
                    device_error = f"HTTP {r.status_code}"
        except Exception as exc:
            device_error = str(exc)

    seed_available = any(config.SEED_DIR.glob("*.wav")) if config.SEED_DIR.exists() else False

    return {
        "device_ip": device_ip,
        "device_status": device_status,
        "device_error": device_error,
        "mqtt_connected": collector.mqtt_connected,
        "last_sync_ok_at": collector.last_sync_ok_at,
        "last_sync_error": collector.last_sync_error,
        "counts": {
            "total": total_events,
            "unlabeled": unlabeled_events,
            "blocked": blocked_events,
        },
        "classes": classes,
        "latest_model": (
            {
                "version": latest_model["version"],
                "created_at": latest_model["created_at"],
                "deployed_at": latest_model["deployed_at"],
                "classes": latest_model["classes"],
                "metrics": latest_model["metrics"],
            }
            if latest_model
            else None
        ),
        "settings": {
            "device_ip": device_ip,
            "mqtt_host": settings.get("mqtt_host", ""),
            "mqtt_port": int(settings.get("mqtt_port") or 1883),
            "mqtt_topic": settings.get("mqtt_topic", config.DEFAULT_MQTT_TOPIC),
        },
        "seed_available": seed_available,
    }


@app.get("/api/events")
def api_list_events(label_filter: str = "all", limit: int = 50, offset: int = 0):
    conn = db.get_connection()
    try:
        items, total = db.list_events(conn, label_filter=label_filter, limit=limit, offset=offset)
    finally:
        conn.close()

    for it in items:
        it["spectrogram"] = features.compute_spectrogram_preview(it.get("features", []))
    return {"total": total, "items": items}


@app.get("/api/events/{event_id}/audio")
def api_get_event_audio(event_id: int):
    conn = db.get_connection()
    try:
        ev = db.get_event(conn, event_id)
    finally:
        conn.close()
    if not ev or not ev["audio_filename"]:
        raise HTTPException(status_code=404, detail="音声ファイルが見つかりません")
    wav_path = config.AUDIO_DIR / ev["audio_filename"]
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="音声ファイルが存在しません")
    return FileResponse(wav_path, media_type="audio/wav", filename=ev["audio_filename"])


@app.patch("/api/events/{event_id}")
def api_patch_event(event_id: int, body: EventLabelPatch):
    conn = db.get_connection()
    try:
        ev = db.update_event_label(conn, event_id, body.label, body.notes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        conn.close()
    ev["spectrogram"] = features.compute_spectrogram_preview(ev.get("features", []))
    return ev


@app.delete("/api/events/{event_id}")
def api_delete_event(event_id: int):
    conn = db.get_connection()
    try:
        db.delete_event(conn, event_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    finally:
        conn.close()
    return {"ok": True}


@app.post("/api/events/bulk-label")
def api_bulk_label_events(body: BulkLabelRequest):
    conn = db.get_connection()
    try:
        updated = db.bulk_update_labels(conn, body.event_ids, body.label)
        return {"ok": True, "updated": updated}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        conn.close()


@app.post("/api/events/bulk-delete")
def api_bulk_delete_events(body: BulkDeleteRequest):
    conn = db.get_connection()
    try:
        res = db.bulk_delete_events(conn, body.event_ids)
        return {"ok": True, **res}
    finally:
        conn.close()


@app.post("/api/events/cleanup-unlabeled")
def api_cleanup_unlabeled_events(body: CleanupUnlabeledRequest):
    conn = db.get_connection()
    try:
        res = db.cleanup_unlabeled_events_before(
            conn,
            body.before,
            include_published=body.include_published,
            dry_run=body.dry_run,
        )
        return {"ok": True, **res}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        conn.close()


@app.post("/api/events/upload")
async def api_upload_event_wav(
    file: UploadFile = File(...),
    label: str | None = Form(None),
    notes: str = Form(""),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="空のファイルです")
    try:
        feat_vec, canonical_wav = features.extract_features_from_wav_bytes(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"WAV解析エラー: {exc}")

    clean_label = label.strip() if label and label.strip() else None
    conn = db.get_connection()
    try:
        if clean_label is not None:
            exists = conn.execute("SELECT 1 FROM sound_classes WHERE name = ?", (clean_label,)).fetchone()
            if not exists:
                raise HTTPException(status_code=400, detail=f"未知のクラスです: {clean_label}")

        filename = f"upload_{uuid.uuid4().hex[:12]}.wav"
        (config.AUDIO_DIR / filename).write_bytes(canonical_wav)

        ev_id = db.insert_event(
            conn,
            boot_id=0,
            device_event_id=0,
            source="upload",
            datetime_str=db.jst_now_iso().replace("T", " ")[:19],
            predicted_class=clean_label or "Uploaded",
            baseline_result="Upload",
            confidence=1.0 if clean_label else 0.0,
            prototype_sim=0.0,
            published_mqtt=False,
            reason=f"Uploaded: {file.filename}",
            timeline="Uploaded WAV",
            max_amp=0.0,
            features=feat_vec,
            audio_filename=filename,
            label=clean_label,
            notes=notes,
        )
        ev = db.get_event(conn, ev_id)
    finally:
        conn.close()

    if ev:
        ev["spectrogram"] = features.compute_spectrogram_preview(ev.get("features", []))
    return ev


@app.post("/api/events/import-seeds")
def api_import_seeds():
    if not config.SEED_DIR.exists():
        raise HTTPException(status_code=404, detail="シードサンプルフォルダが見つかりません")

    wav_files = sorted(config.SEED_DIR.glob("*.wav"))
    if not wav_files:
        raise HTTPException(status_code=404, detail="シードWAVファイルがありません")

    imported = 0
    skipped = 0
    conn = db.get_connection()
    try:
        for wf in wav_files:
            reason_tag = f"Seed: {wf.name}"
            already = conn.execute("SELECT 1 FROM events WHERE reason = ?", (reason_tag,)).fetchone()
            if already:
                skipped += 1
                continue

            feat_vec, canonical_wav = features.extract_features_from_wav_bytes(wf.read_bytes())
            fname = wf.name
            if "エントランス" in fname or "sample2" in fname:
                inferred_label = "Entrance"
            elif "玄関" in fname or "sample1" in fname:
                inferred_label = "Genkan"
            else:
                inferred_label = None

            out_name = f"seed_{uuid.uuid4().hex[:10]}.wav"
            (config.AUDIO_DIR / out_name).write_bytes(canonical_wav)

            db.insert_event(
                conn,
                boot_id=0,
                device_event_id=0,
                source="seed",
                datetime_str=db.jst_now_iso().replace("T", " ")[:19],
                predicted_class=inferred_label or "Seed",
                baseline_result=inferred_label or "Seed",
                confidence=1.0,
                prototype_sim=0.0,
                published_mqtt=False,
                reason=reason_tag,
                timeline="Seed sample imported",
                max_amp=0.0,
                features=feat_vec,
                audio_filename=out_name,
                label=inferred_label,
                notes="Initial chime-data WAV",
            )
            imported += 1
    finally:
        conn.close()

    return {"imported": imported, "skipped": skipped}


@app.get("/api/classes")
def api_list_classes():
    conn = db.get_connection()
    try:
        return {"classes": db.list_classes(conn)}
    finally:
        conn.close()


@app.post("/api/classes")
def api_add_class(body: SoundClassCreate):
    conn = db.get_connection()
    try:
        cls = db.add_class(conn, body.name, body.display_name, body.color)
        return cls
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        conn.close()


@app.delete("/api/classes/{name}")
def api_delete_class(name: str):
    conn = db.get_connection()
    try:
        db.delete_class(conn, name)
        return {"ok": True}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        conn.close()


@app.post("/api/train")
async def api_train(body: TrainRequest):
    conn = db.get_connection()
    try:
        all_classes = [c["name"] for c in db.list_classes(conn)]
        events, _ = db.list_events(conn, label_filter="labeled", limit=2000, offset=0)
        try:
            model_dict, metrics = trainer.train_model_from_events(events, all_classes, audio_dir=config.AUDIO_DIR)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        version = db.save_model(conn, model_dict["classes"], metrics, model_dict)
        model_dict["version"] = version
        (config.MODELS_DIR / f"model_v{version}.json").write_text(
            JSONResponse(content=model_dict).body.decode("utf-8"),
            encoding="utf-8",
        )
        device_ip = _get_device_ip(conn)
    finally:
        conn.close()

    deploy_result = None
    if body.deploy:
        deploy_result = await _push_model_to_device(device_ip, model_dict)
        conn = db.get_connection()
        try:
            db.mark_model_deployed(conn, version)
        finally:
            conn.close()

    return {
        "version": version,
        "metrics": metrics,
        "deployed": bool(body.deploy),
        "deploy_result": deploy_result,
    }


@app.get("/api/models")
def api_list_models():
    conn = db.get_connection()
    try:
        return {"models": db.list_models(conn)}
    finally:
        conn.close()


@app.post("/api/models/{version}/deploy")
async def api_deploy_model(version: int):
    conn = db.get_connection()
    try:
        m = db.get_model(conn, version)
        if not m:
            raise HTTPException(status_code=404, detail="モデルが見つかりません")
        device_ip = _get_device_ip(conn)
    finally:
        conn.close()

    deploy_result = await _push_model_to_device(device_ip, m["model"])
    conn = db.get_connection()
    try:
        db.mark_model_deployed(conn, version)
    finally:
        conn.close()
    return {"ok": True, "version": version, "deploy_result": deploy_result}


@app.get("/api/settings")
def api_get_settings():
    conn = db.get_connection()
    try:
        s = db.get_settings(conn)
    finally:
        conn.close()
    return {
        "device_ip": s.get("device_ip", ""),
        "mqtt_host": s.get("mqtt_host", ""),
        "mqtt_port": int(s.get("mqtt_port") or 1883),
        "mqtt_topic": s.get("mqtt_topic", config.DEFAULT_MQTT_TOPIC),
    }


@app.post("/api/settings")
async def api_update_settings(body: SettingsUpdate):
    conn = db.get_connection()
    try:
        updates: dict[str, Any] = {}
        if body.device_ip is not None:
            updates["device_ip"] = body.device_ip.strip()
        if body.mqtt_host is not None:
            updates["mqtt_host"] = body.mqtt_host.strip()
        if body.mqtt_port is not None:
            updates["mqtt_port"] = str(body.mqtt_port)
        if body.mqtt_topic is not None:
            updates["mqtt_topic"] = body.mqtt_topic.strip()
        s = db.update_settings(conn, updates)
    finally:
        conn.close()

    collector.reload_settings()
    sync_res = await collector.sync_from_device()
    return {"settings": s, "sync": sync_res}


@app.get("/api/device/config")
async def api_get_device_config():
    conn = db.get_connection()
    try:
        device_ip = _get_device_ip(conn)
    finally:
        conn.close()
    if not device_ip:
        raise HTTPException(status_code=400, detail="マイコンのIPアドレスが未設定です")

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"http://{device_ip}/api/config")
            if r.status_code != 200:
                raise HTTPException(status_code=502, detail=f"設定取得失敗: {r.text}")
            return r.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"マイコン ({device_ip}) に接続できません: {exc}")


@app.post("/api/device/config")
async def api_device_config(body: DeviceConfigProxy):
    conn = db.get_connection()
    try:
        device_ip = _get_device_ip(conn)
    finally:
        conn.close()
    if not device_ip:
        raise HTTPException(status_code=400, detail="マイコンのIPアドレスが未設定です")

    payload = {k: v for k, v in body.model_dump().items() if v is not None}
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            r = await client.post(f"http://{device_ip}/api/config", json=payload)
            if r.status_code != 200:
                raise HTTPException(status_code=502, detail=f"設定更新失敗: {r.text}")
            return r.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"マイコン ({device_ip}) に接続できません: {exc}")


@app.post("/api/device/sync")
async def api_device_sync():
    return await collector.sync_from_device()


@app.post("/api/device/ota")
async def api_device_ota(firmware: UploadFile = File(...)):
    conn = db.get_connection()
    try:
        device_ip = _get_device_ip(conn)
    finally:
        conn.close()
    if not device_ip:
        raise HTTPException(status_code=400, detail="マイコンのIPアドレスが未設定です")

    raw = await firmware.read()
    if not raw:
        raise HTTPException(status_code=400, detail="空のファームウェアファイルです")

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            files = {"firmware": (firmware.filename or "firmware.bin", raw, "application/octet-stream")}
            r = await client.post(f"http://{device_ip}/api/ota", files=files)
            if r.status_code != 200:
                raise HTTPException(status_code=502, detail=f"OTA失敗: {r.text}")
            return r.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"OTA転送エラー: {exc}")


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

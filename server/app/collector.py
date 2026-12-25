from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx
import paho.mqtt.client as mqtt

from . import config, db

logger = logging.getLogger("chime-studio.collector")


class DeviceCollector:
    """Background MQTT subscriber + HTTP poller for syncing events & WAV audio from Atom VoiceS3R."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._mqtt_client: mqtt.Client | None = None
        self._poll_task: asyncio.Task | None = None
        self._sync_lock: asyncio.Lock | None = None
        self._stop_event: asyncio.Event | None = None
        self._mqtt_connected = False
        self._last_sync_error: str | None = None
        self._last_sync_ok_at: str | None = None

    @property
    def mqtt_connected(self) -> bool:
        return self._mqtt_connected

    @property
    def last_sync_error(self) -> str | None:
        return self._last_sync_error

    @property
    def last_sync_ok_at(self) -> str | None:
        return self._last_sync_ok_at

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._sync_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._start_mqtt()
        self._poll_task = loop.create_task(self._poll_loop())

    async def stop(self) -> None:
        if self._stop_event:
            self._stop_event.set()
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        self._stop_mqtt()

    def reload_settings(self) -> None:
        self._stop_mqtt()
        self._start_mqtt()

    def _stop_mqtt(self) -> None:
        if self._mqtt_client:
            try:
                self._mqtt_client.loop_stop()
                self._mqtt_client.disconnect()
            except Exception:
                pass
            self._mqtt_client = None
        self._mqtt_connected = False

    def _start_mqtt(self) -> None:
        conn = db.get_connection()
        try:
            settings = db.get_settings(conn)
        finally:
            conn.close()

        mqtt_host = settings.get("mqtt_host", "").strip()
        mqtt_port = int(settings.get("mqtt_port") or 1883)
        mqtt_topic = settings.get("mqtt_topic", config.DEFAULT_MQTT_TOPIC).strip()
        if not mqtt_host:
            logger.info("MQTT_HOST not configured; skipping MQTT subscriber (HTTP polling only).")
            return

        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="chime_ml_studio")

        def on_connect(c, userdata, flags, reason_code, properties=None):
            if reason_code == 0:
                self._mqtt_connected = True
                base_prefix = mqtt_topic.rsplit("/", 1)[0] if "/" in mqtt_topic else mqtt_topic
                topics = [
                    (mqtt_topic, 0),
                    (f"{mqtt_topic}/candidate", 0),
                    (f"{base_prefix}/telemetry", 0),
                ]
                c.subscribe(topics)
                logger.info("Connected to MQTT %s:%s, subscribed %s", mqtt_host, mqtt_port, [t[0] for t in topics])
            else:
                self._mqtt_connected = False
                logger.warning("MQTT connect failed: %s", reason_code)

        def on_disconnect(c, userdata, disconnect_flags, reason_code, properties=None):
            self._mqtt_connected = False

        def on_message(c, userdata, msg):
            try:
                payload = json.loads(msg.payload.decode("utf-8", errors="ignore"))
            except Exception:
                return
            if not isinstance(payload, dict):
                return

            ip = str(payload.get("ip", "")).strip()
            if ip and ip != "Offline":
                self._update_discovered_ip(ip)

            event_name = payload.get("event", "")
            if self._loop and not self._loop.is_closed():
                if event_name in ("candidate", "event_ready"):
                    asyncio.run_coroutine_threadsafe(self.sync_from_device(), self._loop)
                elif event_name == "chime_detected":
                    asyncio.run_coroutine_threadsafe(self._delayed_sync(), self._loop)

        client.on_connect = on_connect
        client.on_disconnect = on_disconnect
        client.on_message = on_message
        try:
            client.connect_async(mqtt_host, mqtt_port, keepalive=60)
            client.loop_start()
            self._mqtt_client = client
        except Exception as exc:
            logger.warning("Failed to start MQTT client: %s", exc)

    def _update_discovered_ip(self, ip: str) -> None:
        conn = db.get_connection()
        try:
            settings = db.get_settings(conn)
            if settings.get("device_ip", "").strip() != ip:
                db.update_settings(conn, {"device_ip": ip})
                logger.info("Auto-discovered Atom VoiceS3R IP via MQTT: %s", ip)
        finally:
            conn.close()

    async def _delayed_sync(self) -> None:
        await asyncio.sleep(1.6)
        await self.sync_from_device()

    async def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.sync_from_device()
            except Exception as exc:
                logger.debug("Poll sync error: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=config.POLL_INTERVAL_SEC)
            except asyncio.TimeoutError:
                pass

    async def sync_from_device(self) -> dict[str, Any]:
        if self._sync_lock.locked():
            return {"synced": 0, "skipped": True}

        async with self._sync_lock:
            conn = db.get_connection()
            try:
                settings = db.get_settings(conn)
            finally:
                conn.close()

            device_ip = settings.get("device_ip", "").strip()
            if not device_ip:
                return {"synced": 0, "error": "device_ip not set"}

            last_boot_id = int(settings.get("last_boot_id") or 0)
            last_event_id = int(settings.get("last_device_event_id") or 0)
            base_url = f"http://{device_ip}"

            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    # Probe status first to detect boot_id change
                    status_resp = await client.get(f"{base_url}/api/status")
                    status_resp.raise_for_status()
                    status_data = status_resp.json()
                    remote_boot_id = int(status_data.get("boot_id") or 0)
                    if remote_boot_id != last_boot_id:
                        last_event_id = 0

                    ev_resp = await client.get(f"{base_url}/api/events", params={"since_id": last_event_id})
                    ev_resp.raise_for_status()
                    ev_data = ev_resp.json()
                    events = ev_data.get("events", [])
                    boot_id = int(ev_data.get("boot_id") or remote_boot_id)

                    synced_count = 0
                    max_seen_id = last_event_id

                    for ev in events:
                        dev_ev_id = int(ev["id"])
                        max_seen_id = max(max_seen_id, dev_ev_id)
                        audio_filename = ""
                        if ev.get("has_wav"):
                            try:
                                wav_resp = await client.get(f"{base_url}/api/events/audio", params={"id": dev_ev_id}, timeout=15.0)
                                if wav_resp.status_code == 200 and len(wav_resp.content) > 44:
                                    audio_filename = f"dev_{boot_id}_{dev_ev_id}.wav"
                                    (config.AUDIO_DIR / audio_filename).write_bytes(wav_resp.content)
                            except Exception as wav_exc:
                                logger.warning("Failed to download WAV for event %s: %s", dev_ev_id, wav_exc)

                        conn = db.get_connection()
                        try:
                            db.insert_event(
                                conn,
                                boot_id=boot_id,
                                device_event_id=dev_ev_id,
                                source="device",
                                datetime_str=str(ev.get("datetime", "")),
                                predicted_class=str(ev.get("predicted_class", "Noise")),
                                baseline_result=str(ev.get("baseline_result", "")),
                                confidence=float(ev.get("confidence", 0.0)),
                                prototype_sim=float(ev.get("prototype_sim", 0.0)),
                                published_mqtt=bool(ev.get("published_mqtt", False)),
                                reason=str(ev.get("reason", "")),
                                timeline=str(ev.get("timeline", "")),
                                max_amp=float(ev.get("max_amp_overall", 0.0)),
                                features=[float(x) for x in ev.get("features", [])],
                                audio_filename=audio_filename,
                            )
                            synced_count += 1
                        finally:
                            conn.close()

                    conn = db.get_connection()
                    try:
                        db.update_settings(
                            conn,
                            {
                                "last_boot_id": str(boot_id),
                                "last_device_event_id": str(max_seen_id),
                            },
                        )
                    finally:
                        conn.close()

                    self._last_sync_error = None
                    self._last_sync_ok_at = db.jst_now_iso()
                    return {"synced": synced_count, "boot_id": boot_id, "latest_id": max_seen_id}

            except Exception as exc:
                self._last_sync_error = str(exc)
                return {"synced": 0, "error": str(exc)}

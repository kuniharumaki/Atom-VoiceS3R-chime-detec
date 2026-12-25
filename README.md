# Atom-VoiceS3R-chime-detect

M5Stack Atom VoiceS3R を使用して、インターホンのチャイム音（玄関・エントランス）や追加学習させた電子音（電話着信音など）をマイクで集音し、マイコン単体で周波数解析（FFT）および Edge-ML 推論によって検知・分類するスマートホーム向けデバイス＆学習システムです。

## アーキテクチャ概要

1. **マイコン単体完結型の推論・通知 (Atom VoiceS3R)**:
   - PSRAM 上に 4 秒のオーディオリングバッファを保持し、音の立ち上がり前後 2.56 秒（40,960 サンプル @ 16kHz）を捕捉します。
   - **確定時即時通知 ＋ バックグラウンド録音**: エントランス（約 0.94 秒）・玄関（約 1.35 秒）・追加学習音（約 1.02 秒）が確定した瞬間に部分特徴量で Edge-ML 推論を実行して即座に MQTT 通知・OLED 表示を行い、残り時間の WAV 録音は裏で 2.56 秒まで継続してサーバーへ同期します。
   - 250〜3828Hz を 16 バンドに分割した時間×周波数特徴量・変調特徴量など **88 次元特徴量**を算出し、内蔵フラッシュ (`/model.json`) の学習済みモデル（プロトタイプ類似度＋決定木アンサンブル）で **1ms 未満**で分類します。
   - ラズパイが停止していても、マイコン単体で推論から MQTT 通知・OLED 表示まで完結します（モデル未反映時は従来のルールベース判定で動作）。
   - Wi-Fi 経由の **Web OTA 更新 (`/ota`)** に対応しているため、一度書き込んだ後はマイコンを壁から外す必要がありません。

2. **学習スタジオ / 履歴管理サーバー (`server/` — Docker コンテナ)**:
   - ラズパイ等で動作する Web UI（ポート `8085`）から、マイコンが記録したイベント（MQTT 通知したもの＋ML でブロックした候補の両方）を **実際の録音音声を再生** しながらワンクリックで振り分け（`玄関` / `エントランス` / `誤検知(ノイズ)` / 追加クラス）できます。
   - ブラウザで **`再学習してマイコンに反映`** を押すと、学習済みモデル JSON を自動生成してマイコンの LittleFS へ HTTP 転送し、即時反映します。
   - **新種音キャプチャモード**: 電話の音など新しい音を追加したい場合は、ブラウザでクラス（例: `Phone`）を追加し、ヘッダーの「🎙️ 新種音キャプチャモード」を ON にして音を鳴らしてラベル付け・再学習するだけで、マイコンのコード書き換えなしに検知対象を追加できます。
   - すべての永続データ（SQLite DB・WAV 録音・モデル履歴）は `./data` ボリュームに集約されており、ディレクトリをコピーするだけで別環境へ移行できます。

## ハードウェア要件
- **メインボード**: M5Stack Atom VoiceS3R (ESP32-S3 / 8MB PSRAM)
- **マイクベース**: M5Atomic-EchoBase (I2S 接続 / ES8311)
- **ディスプレイ (オプション)**: M5Stack 1.3インチ OLEDモジュール (SH1107) - Grove (`Wire1`) 接続

## 開発環境・ビルド (ファームウェア)
- [PlatformIO](https://platformio.org/)
- 依存ライブラリ: `M5GFX`, `M5Atomic-EchoBase`, `arduinoFFT`, `PubSubClient`, `ArduinoJson`

1. `src/wifi_config.h.example` を `src/wifi_config.h` にコピーして Wi-Fi・MQTT 設定を記入します（`.gitignore` 対象）。
2. ビルド（初回のみ USB 接続で書き込み、以降はブラウザから Web OTA 可能）:
   ```bash
   pio run -t upload
   ```

## Docker コンテナの起動・移行 (`server/`)

```bash
cd server
cp .env.example .env
# .env の MQTT_HOST / MQTT_TOPIC 等を環境に合わせて編集
mkdir -p data seed_samples
# 必要に応じて ../chime-data/*.wav を seed_samples/ にコピー
docker compose up -d --build
```

ブラウザで `http://<ホストIP>:8085` にアクセスして利用します。
別マシンへ移行する場合は、`docker-compose.yml`、`.env`、`data/` をそのまま新しいホストへコピーして `docker compose up -d --build` を実行してください。

## MQTT ペイロード仕様

### チャイム・音検知 (`MQTT_TOPIC`)
検知時 (`value: 1`):
```json
{
  "event": "chime_detected",
  "type": "Genkan",
  "device_id": "atom_voice_intercom",
  "value": 1,
  "confidence": 0.94,
  "event_id": 12,
  "boot_id": 284192014,
  "ip": "192.168.1.50"
}
```
※ `type` は学習済みクラス名（`"Genkan"`, `"Entrance"`, 追加した `"Phone"` など）になります。  
※ ML モデルによりブロックされた音や Discovery モードの候補は `<MQTT_TOPIC>/candidate` へ送信され、本番通知トピックを汚さずにサーバーへ自動回収されます。

待機状態 (`value: 0`, 接続時および5分毎):
```json
{
  "event": "idle",
  "type": "none",
  "device_id": "atom_voice_intercom",
  "value": 0,
  "ip": "192.168.1.50",
  "boot_id": 284192014
}
```

### 接続ステータス (`MQTT_TOPIC_STATUS`) / テレメトリー (`MQTT_TOPIC_TELEMETRY`)
- `MQTT_TOPIC_STATUS`: `online` / LWT `offline` (Retain: true)
- `MQTT_TOPIC_TELEMETRY`: `uptime`, `rssi`, `free_heap`, `free_psram`, `ip`, `boot_id`, `model_version`

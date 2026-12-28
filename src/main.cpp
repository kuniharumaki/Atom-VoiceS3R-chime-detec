#include <Arduino.h>
#include <ArduinoJson.h>
#include <ESPmDNS.h>
#include <LittleFS.h>
#include <M5EchoBase.h>
#include <M5UnitOLED.h>
#include <PubSubClient.h>
#include <Update.h>
#include <WebServer.h>
#include <WiFi.h>
#include <arduinoFFT.h>
#include <esp_heap_caps.h>
#include <esp_system.h>
#include <esp_task_wdt.h>
#include <math.h>
#include <time.h>

#include "audio_features.h"
#include "ml_classifier.h"
#include "wifi_config.h" // WIFI_SSID, WIFI_PASS, MQTT_SERVER, MQTT_PORT, MQTT_TOPIC, DEVICE_ID, NTP_SERVER_PRIMARY, NTP_SERVER_SECONDARY

// ============================================================
// NTP & 時刻同期設定
// ============================================================
static const long GMT_OFFSET_SEC = 9 * 3600; // JST (UTC+9)
static const int DAYLIGHT_OFFSET_SEC = 0;

String getFormattedDateTime() {
    struct tm timeinfo;
    if (getLocalTime(&timeinfo, 100)) {
        char buf[32];
        strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &timeinfo);
        return String(buf);
    }
    unsigned long s = millis() / 1000;
    char buf[32];
    snprintf(buf, sizeof(buf), "Uptime %02lu:%02lu:%02lu", (s / 3600), (s % 3600) / 60, s % 60);
    return String(buf);
}

// ============================================================
// ハードウェアピン定義 (AGENTS.md 準拠)
// ============================================================
static constexpr uint8_t PIN_CODEC_SDA = 45;
static constexpr uint8_t PIN_CODEC_SCL = 0;
static constexpr uint8_t PIN_I2S_BCLK = 17;
static constexpr uint8_t PIN_I2S_WS = 3;
static constexpr uint8_t PIN_I2S_DIN = 4;
static constexpr uint8_t PIN_I2S_DOUT = 48;
static constexpr uint8_t PIN_AMP_EN = 18;

// Grove (OLED用) I2C (Wire1)
static constexpr uint8_t PIN_GROVE_SDA = 2;
static constexpr uint8_t PIN_GROVE_SCL = 1;

// 本体ボタン
static constexpr uint8_t PIN_BTN = 41;

// ============================================================
// オーディオリングバッファ & イベントスロット定義 (PSRAM)
// ============================================================
static constexpr size_t AUDIO_RING_SAMPLES = 65536; // 4.096秒 @ 16kHz
static constexpr size_t MAX_EVENT_SLOTS = 12;

struct EventSlot {
    uint32_t id;
    uint32_t uptimeSec;
    char datetimeStr[32];
    char timeStr[16];
    char predictedClass[CLASS_NAME_LEN];
    char baselineResult[16];
    char reason[64];
    float confidence;
    float prototypeSim;
    bool publishedMqtt;
    uint32_t decisionLatencyMs;
    uint32_t totalDurationMs;
    uint16_t ding1Chunks;
    uint16_t dong1Chunks;
    float ding1MaxAmp;
    uint32_t ding2IntervalMs;
    uint16_t ding2Chunks;
    float ding2MaxAmp;
    bool dong2Detected;
    float maxAmpOverall;
    char timeline[160];
    float features[FEATURE_DIM];
    bool hasWav;
    int16_t pcm[EVENT_WAV_SAMPLES];
};

static int16_t *g_audioRing = nullptr;
static volatile uint64_t g_totalSamplesWritten = 0;
static SemaphoreHandle_t g_bufferMutex = nullptr;

static EventSlot *g_eventSlots = nullptr;
static int16_t *g_httpWavScratch = nullptr;
static size_t g_eventCount = 0;
static uint32_t g_eventNextId = 1;
static SemaphoreHandle_t g_logMutex = nullptr;

static MlModel *g_mlModel = nullptr;
static SemaphoreHandle_t g_modelMutex = nullptr;
static bool g_littleFsReady = false;

// ============================================================
// ランタイム設定 (NVS/LittleFS /config.json)
// ============================================================
struct RuntimeConfig {
    bool mlEnabled;
    float ampThresholdStart;
    float ampThresholdContinue;
    float ampThresholdDing2;
    float discoveryAmpThreshold;
    float onsetPurityMin;
    float onsetLowRatioMax;
    uint16_t minTonalFrames;
    uint32_t cooldownMs;
    bool discoveryMode;
    unsigned long discoveryStartedMs;
    uint32_t discoveryTimeoutSec;
};

static RuntimeConfig g_runtimeConfig = {
    true,     // mlEnabled
    15000.0f, // ampThresholdStart
    8000.0f,  // ampThresholdContinue
    12000.0f, // ampThresholdDing2
    8000.0f,  // discoveryAmpThreshold
    0.18f,    // onsetPurityMin (bandPeak / (allBands + low + high))
    0.65f,    // onsetLowRatioMax (lowMag / bandPeak)
    3,        // minTonalFrames (minimum qualified tonal frames in 2.05s window)
    3000,     // cooldownMs
    false,    // discoveryMode (RAM only)
    0,        // discoveryStartedMs
    300       // discoveryTimeoutSec
};
static SemaphoreHandle_t g_configMutex = nullptr;

// ============================================================
// デバイス・ネットワーク・ステータス変数
// ============================================================
static M5EchoBase echobase(I2S_NUM_0);
static M5UnitOLED oled(PIN_GROVE_SDA, PIN_GROVE_SCL, 400000, 1, 0x3C);
static M5Canvas canvas(&oled);
static bool g_oledEnabled = false;

WiFiClient espClient;
PubSubClient mqttClient(espClient);
static WebServer webServer(80);
static String g_ipAddress = "Offline";
static uint32_t g_bootId = 0;

static volatile float g_currentFreq = 0.0f;
static volatile float g_currentAmp = 0.0f;
static String g_statusText = "IDLE";
static unsigned long g_lastDetectTime = 0;
static unsigned long g_lastCandidateTime = 0;
static int g_chimeCount = 0;
static String g_lastChime = "None";
static float g_lastDetectMaxAmp = 0.0f;

// MQTT送信用フラグ
static volatile bool g_pendingPublish = false;
static char g_publishType[CLASS_NAME_LEN] = "";
static float g_publishConfidence = 0.0f;
static uint32_t g_publishEventId = 0;

static volatile bool g_pendingCandidatePublish = false;
static char g_candidateEventName[24] = "candidate";
static char g_candidateType[CLASS_NAME_LEN] = "";
static float g_candidateConfidence = 0.0f;
static uint32_t g_candidateEventId = 0;

static unsigned long g_lastStatePublishTime = 0;
static unsigned long g_offlineStartTime = 0;
static constexpr unsigned long OFFLINE_TIMEOUT = 5 * 60 * 1000;
static unsigned long g_lastBtnPressTime = 0;

static bool g_otaUpdateError = false;
static String g_otaErrorMsg = "";

// ============================================================
// ベースラインチャイム検知 ステートマシン定義
// ============================================================
enum DetectState {
    STATE_IDLE,
    STATE_DETECTING_DING_1,
    STATE_DETECTING_DONG_1,
    STATE_WAIT_ENTRANCE_DING,
    STATE_CONFIRMING_DING_2,
    STATE_CONFIRMING_DONG_2
};

static const int MIN_CHUNKS = 3;
static const int MIN_DONG1_CHUNKS = 2;
static const int MIN_DING2_CHUNKS = 2;
static const int MIN_ABORT_LOG_DING_CHUNKS = 2;
static const int MAX_MISS_TOLERANCE = 4;
static const int MAX_STATE_CHUNKS = 40;
static const unsigned long ENTRANCE_WINDOW_START_MS = 650;
static const unsigned long ENTRANCE_DECISION_LIMIT_MS = 1350;
static const int ENTRANCE_MAX_DING1_CHUNKS = 6;
static const unsigned long ENTRANCE_MAX_DONG1_TRANSITION_MS = 600;

struct BaselineTracker {
    DetectState state;
    bool finished;
    char result[16];
    char reason[64];
    unsigned long firstDingTime;
    unsigned long dong1TransitionMs;
    unsigned long ding2StartTime;
    unsigned long dong2WaitStart;
    int consecutiveDing;
    int consecutiveDong;
    int consecutiveDing2;
    int missCount;
    float ding1MaxAmp;
    float ding2MaxAmp;
    float maxAmpOverall;
    bool dong2Detected;
    uint32_t totalDurationMs;
    String timeline;
};

static void resetBaselineTracker(BaselineTracker &bt) {
    bt.state = STATE_IDLE;
    bt.finished = false;
    strcpy(bt.result, "Abort");
    strcpy(bt.reason, "No chime sequence");
    bt.firstDingTime = 0;
    bt.dong1TransitionMs = 0;
    bt.ding2StartTime = 0;
    bt.dong2WaitStart = 0;
    bt.consecutiveDing = 0;
    bt.consecutiveDong = 0;
    bt.consecutiveDing2 = 0;
    bt.missCount = 0;
    bt.ding1MaxAmp = 0.0f;
    bt.ding2MaxAmp = 0.0f;
    bt.maxAmpOverall = 0.0f;
    bt.dong2Detected = false;
    bt.totalDurationMs = 0;
    bt.timeline = "";
}

static void stepBaselineTracker(
    BaselineTracker &bt,
    const FrameSpec &spec,
    unsigned long nowMs,
    const RuntimeConfig &cfg
) {
    if (bt.finished) {
        return;
    }

    const bool isInSeq = (bt.state != STATE_IDLE);
    const bool isWaitingDing2 = (bt.state == STATE_WAIT_ENTRANCE_DING || bt.state == STATE_CONFIRMING_DING_2);
    const float fftAmpGate = isInSeq ? cfg.ampThresholdContinue : cfg.ampThresholdStart;

    bool isDing = false;
    bool isDong = false;
    if (spec.maxAmp >= fftAmpGate) {
        double magThreshold = isInSeq ? 10000.0 : 15000.0;
        double dingOverDongRatio = isWaitingDing2 ? 1.2 : 1.5;
        double dingMax = spec.bandMag[5];
        double dongMax = spec.bandMag[3];

        if (dingMax > magThreshold && dingMax > spec.dingNoiseAvg * 2.0 && dingMax > dongMax * dingOverDongRatio) {
            isDing = true;
        }
        if (dongMax > magThreshold && dongMax > spec.dongNoiseAvg * 2.0 && dongMax > dingMax * 1.5) {
            isDong = true;
        }
    }

    if (bt.state != STATE_IDLE && spec.maxAmp > bt.maxAmpOverall) {
        bt.maxAmpOverall = spec.maxAmp;
    }

    auto finishChime = [&](const char *chimeType, const char *reason, bool dong2Ok) {
        bt.finished = true;
        bt.state = STATE_IDLE;
        bt.dong2Detected = dong2Ok;
        bt.totalDurationMs = (uint32_t)(nowMs - bt.firstDingTime);
        strncpy(bt.result, chimeType, sizeof(bt.result) - 1);
        bt.result[sizeof(bt.result) - 1] = '\0';
        strncpy(bt.reason, reason, sizeof(bt.reason) - 1);
        bt.reason[sizeof(bt.reason) - 1] = '\0';
        bt.timeline += " -> " + String(bt.totalDurationMs) + "ms:" + chimeType;
    };

    auto abortChime = [&](const char *reason) {
        bt.finished = true;
        bt.state = STATE_IDLE;
        bt.totalDurationMs = (bt.firstDingTime > 0) ? (uint32_t)(nowMs - bt.firstDingTime) : 0;
        strcpy(bt.result, "Abort");
        strncpy(bt.reason, reason, sizeof(bt.reason) - 1);
        bt.reason[sizeof(bt.reason) - 1] = '\0';
        if (bt.timeline.length() > 0) {
            bt.timeline += " -> " + String(bt.totalDurationMs) + "ms:Abort(A:" + String((int)spec.maxAmp) + ")";
        }
    };

    switch (bt.state) {
        case STATE_IDLE:
            if (isDing && spec.maxAmp >= cfg.ampThresholdStart) {
                bt.state = STATE_DETECTING_DING_1;
                bt.firstDingTime = nowMs;
                bt.dong1TransitionMs = 0;
                bt.ding2StartTime = 0;
                bt.dong2WaitStart = 0;
                bt.consecutiveDing = 1;
                bt.consecutiveDong = 0;
                bt.consecutiveDing2 = 0;
                bt.missCount = 0;
                bt.ding1MaxAmp = spec.maxAmp;
                bt.ding2MaxAmp = 0.0f;
                bt.maxAmpOverall = spec.maxAmp;
                bt.timeline = "0ms:Ding1(A:" + String((int)spec.maxAmp) + ")";
            }
            break;

        case STATE_DETECTING_DING_1:
            if (isDong) {
                if (bt.consecutiveDing >= MIN_CHUNKS) {
                    bt.state = STATE_DETECTING_DONG_1;
                    bt.consecutiveDong = 1;
                    bt.missCount = 0;
                    unsigned long d1Time = nowMs - bt.firstDingTime;
                    bt.dong1TransitionMs = d1Time;
                    bt.timeline += " -> " + String(d1Time) + "ms:Dong1";
                } else {
                    abortChime("Ding1 too short before Dong1");
                }
            } else if (isDing) {
                bt.consecutiveDing++;
                bt.missCount = 0;
                if (spec.maxAmp > bt.ding1MaxAmp) bt.ding1MaxAmp = spec.maxAmp;
                if (bt.consecutiveDing > MAX_STATE_CHUNKS) {
                    abortChime("Ding1 timeout (too long)");
                }
            } else {
                bt.missCount++;
                if (bt.missCount > MAX_MISS_TOLERANCE) {
                    abortChime("Ding1: Dong1 not found (miss)");
                } else if (spec.maxAmp < cfg.ampThresholdContinue) {
                    abortChime("Ding1: amp dropped before Dong1");
                }
            }
            break;

        case STATE_DETECTING_DONG_1: {
            unsigned long elapsed = nowMs - bt.firstDingTime;
            if (isDong) {
                bt.consecutiveDong++;
                bt.missCount = 0;
                if (bt.consecutiveDong > MAX_STATE_CHUNKS) {
                    if (elapsed >= ENTRANCE_WINDOW_START_MS && bt.consecutiveDong >= MIN_DONG1_CHUNKS) {
                        bt.state = STATE_WAIT_ENTRANCE_DING;
                        bt.missCount = 0;
                    } else {
                        abortChime("Dong1 timeout (too long)");
                    }
                    break;
                }
            } else {
                bt.missCount++;
            }

            if (bt.consecutiveDong >= MIN_DONG1_CHUNKS) {
                if (elapsed >= ENTRANCE_WINDOW_START_MS || bt.missCount > MAX_MISS_TOLERANCE || spec.maxAmp < cfg.ampThresholdContinue) {
                    bt.state = STATE_WAIT_ENTRANCE_DING;
                    bt.missCount = 0;
                }
            } else {
                if (bt.missCount > MAX_MISS_TOLERANCE) {
                    abortChime("Dong1 too short (miss)");
                } else if (spec.maxAmp < cfg.ampThresholdContinue) {
                    abortChime("Dong1 too short (amp dropped)");
                }
            }
            break;
        }

        case STATE_WAIT_ENTRANCE_DING: {
            unsigned long elapsed = nowMs - bt.firstDingTime;
            if (elapsed >= ENTRANCE_DECISION_LIMIT_MS) {
                if (bt.consecutiveDing <= ENTRANCE_MAX_DING1_CHUNKS &&
                    bt.dong1TransitionMs > 0 &&
                    bt.dong1TransitionMs < ENTRANCE_MAX_DONG1_TRANSITION_MS) {
                    finishChime("Entrance", "Fast Ding1 tempo (Ding2 missed)", false);
                } else {
                    finishChime("Genkan", "Timeout: No Ding2 within 1350ms", false);
                }
                break;
            }

            if (elapsed >= ENTRANCE_WINDOW_START_MS && isDing && spec.maxAmp >= cfg.ampThresholdDing2) {
                bt.ding2StartTime = nowMs;
                bt.consecutiveDing2 = 1;
                bt.ding2MaxAmp = spec.maxAmp;

                if (bt.consecutiveDing <= ENTRANCE_MAX_DING1_CHUNKS &&
                    bt.dong1TransitionMs > 0 &&
                    bt.dong1TransitionMs < ENTRANCE_MAX_DONG1_TRANSITION_MS) {
                    bt.timeline += " -> " + String(elapsed) + "ms:Ding2(A:" + String((int)spec.maxAmp) + ")";
                    finishChime("Entrance", "Fast Ding1 + Ding2 onset", false);
                    break;
                }

                bt.state = STATE_CONFIRMING_DING_2;
                bt.timeline += " -> " + String(elapsed) + "ms:Ding2?(A:" + String((int)spec.maxAmp) + ")";
            }
            break;
        }

        case STATE_CONFIRMING_DING_2: {
            unsigned long elapsed = nowMs - bt.firstDingTime;
            if (isDing && spec.maxAmp >= cfg.ampThresholdContinue) {
                bt.consecutiveDing2++;
                if (spec.maxAmp > bt.ding2MaxAmp) bt.ding2MaxAmp = spec.maxAmp;
                if (bt.consecutiveDing2 >= MIN_DING2_CHUNKS) {
                    bt.state = STATE_CONFIRMING_DONG_2;
                    bt.dong2WaitStart = nowMs;
                    bt.timeline += " -> Ding2_OK(" + String(bt.consecutiveDing2) + "ch)";
                }
            } else {
                bt.timeline += " -> Ding2_Drop";
                bt.state = STATE_WAIT_ENTRANCE_DING;
                if (elapsed >= ENTRANCE_DECISION_LIMIT_MS) {
                    if (bt.consecutiveDing <= ENTRANCE_MAX_DING1_CHUNKS &&
                        bt.dong1TransitionMs > 0 &&
                        bt.dong1TransitionMs < ENTRANCE_MAX_DONG1_TRANSITION_MS) {
                        finishChime("Entrance", "Fast Ding1 tempo (Ding2 brief)", false);
                    } else {
                        finishChime("Genkan", "Timeout: Ding2 was noise spike", false);
                    }
                }
            }
            break;
        }

        case STATE_CONFIRMING_DONG_2: {
            unsigned long waitDongTime = nowMs - bt.dong2WaitStart;
            if (isDong) {
                unsigned long d2DongTime = nowMs - bt.firstDingTime;
                bt.timeline += " -> " + String(d2DongTime) + "ms:Dong2";
                finishChime("Entrance", "Ding2 confirmed + Dong detected", true);
                break;
            }
            if (isDing) {
                bt.consecutiveDing2++;
                if (spec.maxAmp > bt.ding2MaxAmp) bt.ding2MaxAmp = spec.maxAmp;
                if (bt.consecutiveDing2 >= 6) {
                    finishChime("Entrance", "Ding2 long duration confirmed", false);
                    break;
                }
            }
            if (waitDongTime > 400) {
                finishChime("Entrance", "Ding2 confirmed (Dong weak)", false);
                break;
            }
            break;
        }
    }
}

// ============================================================
// 永続化ヘルパー (LittleFS /config.json & /model.json)
// ============================================================
static void saveRuntimeConfigToFs() {
    if (!g_littleFsReady) return;
    RuntimeConfig cfg;
    if (xSemaphoreTake(g_configMutex, pdMS_TO_TICKS(100)) == pdTRUE) {
        cfg = g_runtimeConfig;
        xSemaphoreGive(g_configMutex);
    } else {
        return;
    }

    JsonDocument doc;
    doc["ml_enabled"] = cfg.mlEnabled;
    doc["amp_threshold_start"] = cfg.ampThresholdStart;
    doc["amp_threshold_continue"] = cfg.ampThresholdContinue;
    doc["amp_threshold_ding2"] = cfg.ampThresholdDing2;
    doc["discovery_amp_threshold"] = cfg.discoveryAmpThreshold;
    doc["onset_purity_min"] = cfg.onsetPurityMin;
    doc["onset_low_ratio_max"] = cfg.onsetLowRatioMax;
    doc["min_tonal_frames"] = cfg.minTonalFrames;
    doc["cooldown_ms"] = cfg.cooldownMs;

    File f = LittleFS.open("/config.json", FILE_WRITE);
    if (f) {
        serializeJson(doc, f);
        f.close();
    }
}

static void loadRuntimeConfigFromFs() {
    if (!g_littleFsReady || !LittleFS.exists("/config.json")) return;
    File f = LittleFS.open("/config.json", FILE_READ);
    if (!f) return;

    JsonDocument doc;
    DeserializationError err = deserializeJson(doc, f);
    f.close();
    if (err) return;

    if (xSemaphoreTake(g_configMutex, pdMS_TO_TICKS(100)) == pdTRUE) {
        if (doc["ml_enabled"].is<bool>()) g_runtimeConfig.mlEnabled = doc["ml_enabled"].as<bool>();
        if (doc["amp_threshold_start"].is<float>()) g_runtimeConfig.ampThresholdStart = doc["amp_threshold_start"].as<float>();
        if (doc["amp_threshold_continue"].is<float>()) g_runtimeConfig.ampThresholdContinue = doc["amp_threshold_continue"].as<float>();
        if (doc["amp_threshold_ding2"].is<float>()) g_runtimeConfig.ampThresholdDing2 = doc["amp_threshold_ding2"].as<float>();
        if (doc["discovery_amp_threshold"].is<float>()) g_runtimeConfig.discoveryAmpThreshold = doc["discovery_amp_threshold"].as<float>();
        if (doc["onset_purity_min"].is<float>()) {
            float v = doc["onset_purity_min"].as<float>();
            if (v >= 0.05f && v <= 0.80f) g_runtimeConfig.onsetPurityMin = v;
        }
        if (doc["onset_low_ratio_max"].is<float>()) {
            float v = doc["onset_low_ratio_max"].as<float>();
            if (v >= 0.05f && v <= 5.0f) g_runtimeConfig.onsetLowRatioMax = v;
        }
        if (doc["min_tonal_frames"].is<uint16_t>()) {
            uint16_t v = doc["min_tonal_frames"].as<uint16_t>();
            if (v >= 2 && v <= 16) g_runtimeConfig.minTonalFrames = v;
        }
        if (doc["cooldown_ms"].is<uint32_t>()) g_runtimeConfig.cooldownMs = doc["cooldown_ms"].as<uint32_t>();
        xSemaphoreGive(g_configMutex);
    }
    Serial.println("[Config] Loaded /config.json from LittleFS.");
}

static void loadModelFromFs() {
    if (!g_littleFsReady || !g_mlModel || !LittleFS.exists("/model.json")) {
        Serial.println("[ML] No /model.json on LittleFS (running baseline mode).");
        return;
    }
    File f = LittleFS.open("/model.json", FILE_READ);
    if (!f) return;
    size_t sz = f.size();
    if (sz == 0 || sz > 512 * 1024) {
        f.close();
        Serial.println("[ML] /model.json size invalid.");
        return;
    }

    char *buf = (char *)(psramFound() ? ps_malloc(sz + 1) : malloc(sz + 1));
    if (!buf) {
        f.close();
        return;
    }
    size_t readLen = f.readBytes(buf, sz);
    f.close();
    buf[readLen] = '\0';

    char errMsg[96] = {0};
    MlModel *tmpModel = (MlModel *)(psramFound() ? ps_malloc(sizeof(MlModel)) : malloc(sizeof(MlModel)));
    if (!tmpModel) {
        free(buf);
        return;
    }

    if (loadMlModelFromJson(buf, readLen, tmpModel, errMsg, sizeof(errMsg))) {
        if (xSemaphoreTake(g_modelMutex, pdMS_TO_TICKS(500)) == pdTRUE) {
            memcpy(g_mlModel, tmpModel, sizeof(MlModel));
            xSemaphoreGive(g_modelMutex);
            Serial.printf("[ML] Loaded model v%lu (%u classes, %u trees, mask=0x%04X)\n",
                          (unsigned long)tmpModel->version,
                          (unsigned)tmpModel->numClasses,
                          (unsigned)tmpModel->numTrees,
                          (unsigned)tmpModel->triggerBandMask);
        }
    } else {
        Serial.printf("[ML] Failed to load /model.json: %s\n", errMsg);
    }

    free(tmpModel);
    free(buf);
}

// ============================================================
// リングバッファからPCMコピー & イベント保存
// ============================================================
static bool copyPcmWindowFromRing(int64_t onsetSample, int16_t *dstPcm) {
    if (!g_audioRing || !dstPcm) return false;
    int64_t startSample = onsetSample - (int64_t)(PRE_TRIGGER_FRAMES * AUDIO_FFT_SAMPLES); // onset - 8192

    if (xSemaphoreTake(g_bufferMutex, pdMS_TO_TICKS(50)) != pdTRUE) {
        return false;
    }

    uint64_t totalWritten = g_totalSamplesWritten;
    int64_t oldestAvailable = (totalWritten > AUDIO_RING_SAMPLES) ? (int64_t)(totalWritten - AUDIO_RING_SAMPLES) : 0;

    for (size_t i = 0; i < EVENT_WAV_SAMPLES; i++) {
        int64_t target = startSample + (int64_t)i;
        if (target < oldestAvailable || target >= (int64_t)totalWritten) {
            dstPcm[i] = 0;
        } else {
            dstPcm[i] = g_audioRing[(size_t)((uint64_t)target % AUDIO_RING_SAMPLES)];
        }
    }

    xSemaphoreGive(g_bufferMutex);
    return true;
}

static uint32_t reserveEventId() {
    uint32_t assignedId = 0;
    if (g_logMutex && xSemaphoreTake(g_logMutex, pdMS_TO_TICKS(200)) == pdTRUE) {
        assignedId = g_eventNextId++;
        xSemaphoreGive(g_logMutex);
    }
    return assignedId;
}

static void storeEventSlotWithId(const EventSlot &slot, uint32_t assignedId) {
    if (g_logMutex && xSemaphoreTake(g_logMutex, pdMS_TO_TICKS(200)) == pdTRUE) {
        size_t idx = g_eventCount % MAX_EVENT_SLOTS;
        g_eventSlots[idx] = slot;
        g_eventSlots[idx].id = assignedId;
        g_eventCount++;
        xSemaphoreGive(g_logMutex);
    }
}

static bool modelHasCustomClasses(const MlModel *m) {
    if (!m || !m->loaded) return false;
    for (uint8_t c = 1; c < m->numClasses; c++) {
        if (strcmp(m->classes[c], "Genkan") != 0 && strcmp(m->classes[c], "Entrance") != 0) {
            return true;
        }
    }
    return false;
}

// ============================================================
// I2S 録音タスク (Core 1, Priority 3)
// ============================================================
void i2sRecordTask(void *pvParameters) {
    esp_task_wdt_add(NULL);

    const size_t stereoChunkBytes = AUDIO_I2S_READ_CHUNK * 4;
    int16_t *stereoBuffer = (int16_t *)malloc(stereoChunkBytes);
    if (!stereoBuffer) {
        Serial.println("[ERROR] i2sRecordTask malloc failed. Rebooting...");
        delay(1000);
        ESP.restart();
    }

    while (true) {
        esp_task_wdt_reset();

        bool success = echobase.record((uint8_t *)stereoBuffer, stereoChunkBytes);
        if (!success) {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }

        if (xSemaphoreTake(g_bufferMutex, pdMS_TO_TICKS(20)) == pdTRUE) {
            for (size_t i = 0; i < AUDIO_I2S_READ_CHUNK; i++) {
                g_audioRing[g_totalSamplesWritten % AUDIO_RING_SAMPLES] = stereoBuffer[i * 2]; // Lch
                g_totalSamplesWritten++;
            }
            xSemaphoreGive(g_bufferMutex);
        }
    }
}

// ============================================================
// 周波数解析・検知タスク (Core 0, Priority 2)
// ============================================================
static bool isFrameTonalQualified(
    const FrameSpec &spec,
    uint16_t activeMask,
    float ampGate,
    const RuntimeConfig &cfg
) {
    if (spec.maxAmp < ampGate) return false;

    float totalSpec = spec.lowMag + spec.highMag;
    float bestMasked = 0.0f;
    for (size_t b = 0; b < NUM_SPEC_BANDS; b++) {
        totalSpec += spec.bandMag[b];
        if ((activeMask & (1u << b)) && spec.bandMag[b] > bestMasked) {
            bestMasked = spec.bandMag[b];
        }
    }

    if (bestMasked <= 15000.0f) return false;

    const float purity = bestMasked / (totalSpec + 1.0f);
    const float lowRatio = spec.lowMag / (bestMasked + 1.0f);

    if (cfg.discoveryMode) {
        // 新種音キャプチャモード時は未知の電子音も取りこぼさないよう緩やかに判定
        return (purity >= 0.12f) && (lowRatio <= 1.0f);
    }

    return (purity >= cfg.onsetPurityMin) && (lowRatio <= cfg.onsetLowRatioMax);
}

void monitorTask(void *pvParameters) {
    esp_task_wdt_add(NULL);

    double *vReal = (double *)malloc(AUDIO_FFT_SAMPLES * sizeof(double));
    double *vImag = (double *)malloc(AUDIO_FFT_SAMPLES * sizeof(double));
    int16_t *frameSamples = (int16_t *)malloc(AUDIO_FFT_SAMPLES * sizeof(int16_t));
    FrameSpec *captureFrames = (FrameSpec *)malloc(sizeof(FrameSpec) * POST_TRIGGER_FRAMES);
    EventSlot *workSlot = (EventSlot *)(psramFound() ? ps_malloc(sizeof(EventSlot)) : malloc(sizeof(EventSlot)));

    if (!vReal || !vImag || !frameSamples || !captureFrames || !workSlot) {
        Serial.println("[ERROR] monitorTask allocation failed. Rebooting...");
        delay(1000);
        ESP.restart();
    }

    ArduinoFFT<double> fft(vReal, vImag, AUDIO_FFT_SAMPLES, AUDIO_SAMPLE_RATE);

    uint64_t nextFrameSample = 0;
    bool initializedSampleCursor = false;

    bool hasPrevFrame = false;
    bool prevQualified = false;
    FrameSpec prevSpec;
    uint64_t prevSampleStart = 0;

    bool captureActive = false;
    size_t captureCount = 0;
    size_t captureActiveTonalFrames = 0;
    uint64_t captureOnsetSample = 0;
    unsigned long captureStartMs = 0;
    float captureMaxAmpOverall = 0.0f;

    // 早期確定＆即時通知用ステート（WAV録音はバックグラウンドで32フレームまで継続）
    bool decisionLocked = false;
    bool acceptedDetection = false;
    bool publishedEarlyMqtt = false;
    uint32_t reservedId = 0;
    uint32_t decidedLatencyMs = 0;
    char decidedClass[CLASS_NAME_LEN] = "Noise";
    char decidedReason[64] = "";
    float decidedConf = 0.0f;
    float decidedSim = 0.0f;
    float earlyFeatures[FEATURE_DIM];

    BaselineTracker baseline;
    resetBaselineTracker(baseline);

    auto fireImmediateDetection = [&]() {
        if (publishedEarlyMqtt) return;
        publishedEarlyMqtt = true;
        if (reservedId == 0) {
            reservedId = reserveEventId();
        }
        g_chimeCount++;
        g_lastChime = String(decidedClass);
        g_lastDetectTime = millis();
        g_lastBtnPressTime = millis();
        g_lastDetectMaxAmp = captureMaxAmpOverall;

        strncpy(g_publishType, decidedClass, sizeof(g_publishType) - 1);
        g_publishType[sizeof(g_publishType) - 1] = '\0';
        g_publishConfidence = decidedConf;
        g_publishEventId = reservedId;
        g_pendingPublish = true;

        Serial.printf("=== EARLY DETECTED [%s] id=%lu latency=%lums conf=%.2f sim=%.2f (%s) ===\n",
                      decidedClass, (unsigned long)reservedId, (unsigned long)decidedLatencyMs,
                      decidedConf, decidedSim, decidedReason);
    };

    while (true) {
        esp_task_wdt_reset();

        uint64_t availableTotal = 0;
        if (xSemaphoreTake(g_bufferMutex, pdMS_TO_TICKS(10)) == pdTRUE) {
            availableTotal = g_totalSamplesWritten;
            if (!initializedSampleCursor && availableTotal >= AUDIO_FFT_SAMPLES) {
                nextFrameSample = availableTotal - AUDIO_FFT_SAMPLES;
                initializedSampleCursor = true;
            }
            if (initializedSampleCursor && availableTotal > nextFrameSample + (AUDIO_RING_SAMPLES / 2)) {
                nextFrameSample = availableTotal - AUDIO_FFT_SAMPLES;
            }
            if (initializedSampleCursor && availableTotal >= nextFrameSample + AUDIO_FFT_SAMPLES) {
                for (size_t i = 0; i < AUDIO_FFT_SAMPLES; i++) {
                    frameSamples[i] = g_audioRing[(size_t)((nextFrameSample + i) % AUDIO_RING_SAMPLES)];
                }
                xSemaphoreGive(g_bufferMutex);
            } else {
                xSemaphoreGive(g_bufferMutex);
                vTaskDelay(pdMS_TO_TICKS(16));
                continue;
            }
        } else {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }

        uint64_t currSampleStart = nextFrameSample;
        nextFrameSample += AUDIO_FFT_SAMPLES;

        // 設定・モデル状態をスナップショット
        RuntimeConfig cfg;
        if (xSemaphoreTake(g_configMutex, pdMS_TO_TICKS(5)) == pdTRUE) {
            if (g_runtimeConfig.discoveryMode &&
                (millis() - g_runtimeConfig.discoveryStartedMs >= (unsigned long)g_runtimeConfig.discoveryTimeoutSec * 1000UL)) {
                g_runtimeConfig.discoveryMode = false;
                Serial.println("[Discovery] Timeout expired. Switched back to normal mode.");
            }
            cfg = g_runtimeConfig;
            xSemaphoreGive(g_configMutex);
        } else {
            cfg = g_runtimeConfig;
        }

        bool modelLoaded = false;
        uint16_t modelTriggerMask = (1u << 5);
        if (xSemaphoreTake(g_modelMutex, pdMS_TO_TICKS(5)) == pdTRUE) {
            modelLoaded = g_mlModel->loaded;
            if (modelLoaded) {
                modelTriggerMask = g_mlModel->triggerBandMask;
            }
            xSemaphoreGive(g_modelMutex);
        }

        FrameSpec spec;
        computeFrameSpec(frameSamples, vReal, vImag, fft, captureActive, spec);

        g_currentAmp = spec.maxAmp;
        g_currentFreq = spec.peakFreq;

        const uint16_t activeMask = cfg.discoveryMode
                                        ? 0xFFFFu
                                        : ((modelLoaded && cfg.mlEnabled) ? modelTriggerMask : (1u << 5));
        const float triggerAmpGate = cfg.discoveryMode ? cfg.discoveryAmpThreshold : cfg.ampThresholdStart;
        const bool currQualified = isFrameTonalQualified(spec, activeMask, triggerAmpGate, cfg);

        unsigned long nowMs = millis();

        if (!captureActive) {
            bool coolEnough = ((nowMs - g_lastDetectTime) >= cfg.cooldownMs) &&
                              ((nowMs - g_lastCandidateTime) >= 1000UL);

            if (coolEnough && hasPrevFrame) {
                bool startByDualFrame = (prevQualified && currQualified);

                if (startByDualFrame) {
                    captureActive = true;
                    captureCount = 2;
                    captureActiveTonalFrames = 2;
                    captureOnsetSample = prevSampleStart;
                    captureStartMs = (nowMs >= 64) ? (nowMs - 64) : nowMs;
                    captureMaxAmpOverall = (prevSpec.maxAmp > spec.maxAmp) ? prevSpec.maxAmp : spec.maxAmp;

                    decisionLocked = false;
                    acceptedDetection = false;
                    publishedEarlyMqtt = false;
                    reservedId = 0;
                    decidedLatencyMs = 0;
                    strcpy(decidedClass, "Noise");
                    decidedReason[0] = '\0';
                    decidedConf = 0.0f;
                    decidedSim = 0.0f;

                    captureFrames[0] = prevSpec;
                    captureFrames[1] = spec;

                    resetBaselineTracker(baseline);
                    stepBaselineTracker(baseline, prevSpec, captureStartMs, cfg);
                    stepBaselineTracker(baseline, spec, nowMs, cfg);

                    if (cfg.discoveryMode) {
                        g_statusText = "Discovering...";
                    } else if (baseline.state == STATE_DETECTING_DING_1) {
                        g_statusText = "Ding 1";
                    } else {
                        g_statusText = "Capturing...";
                    }
                }
            }

            prevSpec = spec;
            prevSampleStart = currSampleStart;
            prevQualified = currQualified;
            hasPrevFrame = true;
            continue;
        }

        // キャプチャ中 (frames[2..31])
        captureFrames[captureCount] = spec;
        captureCount++;
        if (currQualified) {
            captureActiveTonalFrames++;
        }
        if (spec.maxAmp > captureMaxAmpOverall) {
            captureMaxAmpOverall = spec.maxAmp;
        }

        bool prevBtFinished = baseline.finished;
        stepBaselineTracker(baseline, spec, nowMs, cfg);

        if (!cfg.discoveryMode && !publishedEarlyMqtt) {
            switch (baseline.state) {
                case STATE_DETECTING_DING_1: g_statusText = "Ding 1"; break;
                case STATE_DETECTING_DONG_1: g_statusText = "Dong 1"; break;
                case STATE_WAIT_ENTRANCE_DING: g_statusText = "Wait Ding2"; break;
                case STATE_CONFIRMING_DING_2: g_statusText = "Ding 2 Check"; break;
                case STATE_CONFIRMING_DONG_2: g_statusText = "Dong 2 Check"; break;
                default: g_statusText = "Analyzing..."; break;
            }
        }

        if (captureCount < POST_TRIGGER_FRAMES) {
            if (!decisionLocked) {
                // Case 1: ベースライン状態機械が Entrance / Genkan を確定した瞬間に即ML判定＆通知
                if (!prevBtFinished && baseline.finished &&
                    (strcmp(baseline.result, "Entrance") == 0 || strcmp(baseline.result, "Genkan") == 0)) {
                    decidedLatencyMs = (baseline.totalDurationMs > 0) ? baseline.totalDurationMs : (uint32_t)(captureCount * 64);

                    if (cfg.mlEnabled && modelLoaded) {
                        extractEventFeaturesPartial(captureFrames, captureCount, earlyFeatures);
                        MlInferenceResult mlRes;
                        bool hasCustom = false;
                        if (xSemaphoreTake(g_modelMutex, pdMS_TO_TICKS(50)) == pdTRUE) {
                            mlRes = evaluateMlModel(g_mlModel, earlyFeatures, captureCount, baseline.result);
                            hasCustom = modelHasCustomClasses(g_mlModel);
                            xSemaphoreGive(g_modelMutex);
                        } else {
                            memset(&mlRes, 0, sizeof(mlRes));
                        }

                        if (mlRes.accepted) {
                            decisionLocked = true;
                            acceptedDetection = true;
                            strncpy(decidedClass, mlRes.predictedClass, sizeof(decidedClass) - 1);
                            decidedClass[sizeof(decidedClass) - 1] = '\0';
                            decidedConf = mlRes.confidence;
                            decidedSim = mlRes.prototypeSim;
                            snprintf(decidedReason, sizeof(decidedReason), "Early(%lums) %s",
                                     (unsigned long)decidedLatencyMs, mlRes.reason);
                            fireImmediateDetection();
                        } else if (!hasCustom) {
                            decisionLocked = true;
                            acceptedDetection = false;
                            strcpy(decidedClass, "Noise");
                            decidedConf = mlRes.confidence;
                            decidedSim = mlRes.prototypeSim;
                            snprintf(decidedReason, sizeof(decidedReason), "Early(%lums) %s",
                                     (unsigned long)decidedLatencyMs, mlRes.reason);
                        }
                    } else {
                        decisionLocked = true;
                        acceptedDetection = true;
                        strncpy(decidedClass, baseline.result, sizeof(decidedClass) - 1);
                        decidedClass[sizeof(decidedClass) - 1] = '\0';
                        decidedConf = 1.0f;
                        decidedSim = 0.0f;
                        snprintf(decidedReason, sizeof(decidedReason), "Early(%lums) %s",
                                 (unsigned long)decidedLatencyMs, baseline.reason);
                        fireImmediateDetection();
                    }
                }
                // Case 2: 非チャイム（電話など追加クラス）向けの 1秒 (16フレーム) 早期ML判定
                else if (captureCount == 16 && baseline.state == STATE_IDLE &&
                         !cfg.discoveryMode && cfg.mlEnabled && modelLoaded) {
                    bool hasCustom = false;
                    MlInferenceResult mlRes;
                    memset(&mlRes, 0, sizeof(mlRes));
                    extractEventFeaturesPartial(captureFrames, captureCount, earlyFeatures);
                    if (xSemaphoreTake(g_modelMutex, pdMS_TO_TICKS(50)) == pdTRUE) {
                        hasCustom = modelHasCustomClasses(g_mlModel);
                        if (hasCustom) {
                            mlRes = evaluateMlModel(g_mlModel, earlyFeatures, captureCount, nullptr);
                        }
                        xSemaphoreGive(g_modelMutex);
                    }
                    if (hasCustom && mlRes.accepted &&
                        strcmp(mlRes.predictedClass, "Genkan") != 0 &&
                        strcmp(mlRes.predictedClass, "Entrance") != 0) {
                        decisionLocked = true;
                        acceptedDetection = true;
                        decidedLatencyMs = 16 * 64;
                        strncpy(decidedClass, mlRes.predictedClass, sizeof(decidedClass) - 1);
                        decidedClass[sizeof(decidedClass) - 1] = '\0';
                        decidedConf = mlRes.confidence;
                        decidedSim = mlRes.prototypeSim;
                        snprintf(decidedReason, sizeof(decidedReason), "Early(1024ms) %s", mlRes.reason);
                        fireImmediateDetection();
                    }
                }
            }
            continue;
        }

        // 32フレーム (2.048s) 完了 -> フルWAV保存・未確定イベントの最終判定
        captureActive = false;
        hasPrevFrame = false;
        prevQualified = false;
        g_statusText = "IDLE";

        if (!baseline.finished && baseline.state != STATE_IDLE) {
            if (baseline.state == STATE_WAIT_ENTRANCE_DING ||
                baseline.state == STATE_CONFIRMING_DING_2 ||
                baseline.state == STATE_CONFIRMING_DONG_2) {
                strcpy(baseline.result, "Abort");
                strcpy(baseline.reason, "Baseline incomplete at 2.0s");
            }
        }

        bool meaningful = publishedEarlyMqtt ||
                          cfg.discoveryMode ||
                          (strcmp(baseline.result, "Abort") != 0) ||
                          (captureActiveTonalFrames >= cfg.minTonalFrames);

        if (!meaningful) {
            resetBaselineTracker(baseline);
            continue;
        }

        memset(workSlot, 0, sizeof(EventSlot));
        workSlot->uptimeSec = nowMs / 1000;
        uint32_t s = workSlot->uptimeSec;
        snprintf(workSlot->timeStr, sizeof(workSlot->timeStr), "%02lu:%02lu:%02lu",
                 (unsigned long)(s / 3600), (unsigned long)((s % 3600) / 60), (unsigned long)(s % 60));
        String dtStr = getFormattedDateTime();
        strncpy(workSlot->datetimeStr, dtStr.c_str(), sizeof(workSlot->datetimeStr) - 1);

        extractEventFeatures(captureFrames, workSlot->features);
        workSlot->hasWav = copyPcmWindowFromRing((int64_t)captureOnsetSample, workSlot->pcm);

        strncpy(workSlot->baselineResult, baseline.result, sizeof(workSlot->baselineResult) - 1);
        workSlot->totalDurationMs = (baseline.totalDurationMs > 0) ? baseline.totalDurationMs : (uint32_t)(POST_TRIGGER_FRAMES * 64);
        workSlot->ding1Chunks = (uint16_t)baseline.consecutiveDing;
        workSlot->dong1Chunks = (uint16_t)baseline.consecutiveDong;
        workSlot->ding1MaxAmp = baseline.ding1MaxAmp;
        workSlot->ding2IntervalMs = (baseline.ding2StartTime > 0 && baseline.firstDingTime > 0)
                                        ? (uint32_t)(baseline.ding2StartTime - baseline.firstDingTime)
                                        : 0;
        workSlot->ding2Chunks = (uint16_t)baseline.consecutiveDing2;
        workSlot->ding2MaxAmp = baseline.ding2MaxAmp;
        workSlot->dong2Detected = baseline.dong2Detected;
        workSlot->maxAmpOverall = captureMaxAmpOverall;
        if (baseline.timeline.length() > 0) {
            strncpy(workSlot->timeline, baseline.timeline.c_str(), sizeof(workSlot->timeline) - 1);
        } else {
            snprintf(workSlot->timeline, sizeof(workSlot->timeline),
                     "0ms:TonalOnset(%u/%u frames, MaxAmp:%d)",
                     (unsigned)captureActiveTonalFrames, (unsigned)POST_TRIGGER_FRAMES, (int)captureMaxAmpOverall);
        }

        if (!decisionLocked) {
            decidedLatencyMs = (uint32_t)(POST_TRIGGER_FRAMES * 64);
            if (cfg.mlEnabled && modelLoaded && xSemaphoreTake(g_modelMutex, pdMS_TO_TICKS(100)) == pdTRUE) {
                MlInferenceResult mlRes = evaluateMlModel(g_mlModel, workSlot->features, POST_TRIGGER_FRAMES, nullptr);
                xSemaphoreGive(g_modelMutex);

                strncpy(decidedClass, mlRes.predictedClass, sizeof(decidedClass) - 1);
                decidedClass[sizeof(decidedClass) - 1] = '\0';
                decidedConf = mlRes.confidence;
                decidedSim = mlRes.prototypeSim;
                strncpy(decidedReason, mlRes.reason, sizeof(decidedReason) - 1);
                decidedReason[sizeof(decidedReason) - 1] = '\0';
                acceptedDetection = mlRes.accepted;
            } else {
                if (strcmp(baseline.result, "Genkan") == 0 || strcmp(baseline.result, "Entrance") == 0) {
                    acceptedDetection = true;
                    strncpy(decidedClass, baseline.result, sizeof(decidedClass) - 1);
                    decidedClass[sizeof(decidedClass) - 1] = '\0';
                    decidedConf = 1.0f;
                    decidedSim = 0.0f;
                    strncpy(decidedReason, baseline.reason, sizeof(decidedReason) - 1);
                    decidedReason[sizeof(decidedReason) - 1] = '\0';
                } else {
                    acceptedDetection = false;
                    strcpy(decidedClass, "Noise");
                    decidedConf = 0.0f;
                    decidedSim = 0.0f;
                    strncpy(decidedReason,
                            cfg.discoveryMode ? "Discovery capture" : baseline.reason,
                            sizeof(decidedReason) - 1);
                    decidedReason[sizeof(decidedReason) - 1] = '\0';
                }
            }
        }

        strncpy(workSlot->predictedClass, decidedClass, sizeof(workSlot->predictedClass) - 1);
        workSlot->confidence = decidedConf;
        workSlot->prototypeSim = decidedSim;
        strncpy(workSlot->reason, decidedReason, sizeof(workSlot->reason) - 1);
        workSlot->decisionLatencyMs = decidedLatencyMs;
        workSlot->publishedMqtt = acceptedDetection;

        uint32_t finalId = (reservedId > 0) ? reservedId : reserveEventId();
        storeEventSlotWithId(*workSlot, finalId);

        if (acceptedDetection) {
            if (!publishedEarlyMqtt) {
                g_chimeCount++;
                g_lastChime = String(workSlot->predictedClass);
                g_lastDetectTime = millis();
                g_lastBtnPressTime = millis();
                g_lastDetectMaxAmp = captureMaxAmpOverall;

                strncpy(g_publishType, workSlot->predictedClass, sizeof(g_publishType) - 1);
                g_publishType[sizeof(g_publishType) - 1] = '\0';
                g_publishConfidence = workSlot->confidence;
                g_publishEventId = finalId;
                g_pendingPublish = true;

                Serial.printf("=== DETECTED [%s] id=%lu conf=%.2f sim=%.2f (%s) ===\n",
                              workSlot->predictedClass, (unsigned long)finalId,
                              workSlot->confidence, workSlot->prototypeSim, workSlot->reason);
            }
            // WAV録音完了をラズパイへ通知して即座にWAV回収させる
            strcpy(g_candidateEventName, "event_ready");
            strncpy(g_candidateType, workSlot->predictedClass, sizeof(g_candidateType) - 1);
            g_candidateType[sizeof(g_candidateType) - 1] = '\0';
            g_candidateConfidence = workSlot->confidence;
            g_candidateEventId = finalId;
            g_pendingCandidatePublish = true;
        } else {
            g_lastCandidateTime = millis();
            strcpy(g_candidateEventName, "candidate");
            strncpy(g_candidateType, workSlot->predictedClass, sizeof(g_candidateType) - 1);
            g_candidateType[sizeof(g_candidateType) - 1] = '\0';
            g_candidateConfidence = workSlot->confidence;
            g_candidateEventId = finalId;
            g_pendingCandidatePublish = true;

            Serial.printf("--- CANDIDATE/BLOCKED [%s] id=%lu (%s) ---\n",
                          workSlot->predictedClass, (unsigned long)finalId, workSlot->reason);
        }

        resetBaselineTracker(baseline);
    }
}

// ============================================================
// OLED 描画タスク (Core 0, Priority 1, モノクロ仕様厳守)
// ============================================================
void oledDisplayTask(void *pvParameters) {
    esp_task_wdt_add(NULL);

    bool isSleeping = false;
    while (true) {
        esp_task_wdt_reset();
        vTaskDelay(pdMS_TO_TICKS(200));

        if (millis() - g_lastBtnPressTime > 30000) {
            if (!isSleeping) {
                canvas.fillScreen(TFT_BLACK);
                canvas.pushSprite(0, 0);
                isSleeping = true;
            }
            continue;
        }
        isSleeping = false;

        bool mlOn = false;
        uint32_t modelVer = 0;
        if (xSemaphoreTake(g_modelMutex, pdMS_TO_TICKS(10)) == pdTRUE) {
            mlOn = g_mlModel && g_mlModel->loaded;
            if (mlOn) modelVer = g_mlModel->version;
            xSemaphoreGive(g_modelMutex);
        }
        bool discOn = g_runtimeConfig.discoveryMode;

        canvas.fillScreen(TFT_BLACK);
        canvas.setTextColor(TFT_WHITE);

        canvas.setTextSize(1);
        canvas.setCursor(0, 0);
        if (discOn) {
            canvas.print("DISCOVER");
        } else if (mlOn) {
            canvas.printf("ML v%lu", (unsigned long)modelVer);
        } else {
            canvas.print("Chime Base");
        }

        canvas.setCursor(canvas.width() - 45, 0);
        canvas.printf("Cnt:%d", g_chimeCount);

        canvas.drawFastHLine(0, 10, canvas.width(), TFT_WHITE);

        canvas.setCursor(0, 14);
        canvas.printf("IP: %s", g_ipAddress.c_str());

        if (millis() - g_lastDetectTime < 5000 && g_lastDetectTime > 0) {
            canvas.setTextColor(TFT_WHITE);
            canvas.setTextSize(2);
            canvas.setCursor(0, 24);
            canvas.print(g_lastChime);
        } else {
            canvas.setTextColor(TFT_WHITE);
            canvas.setTextSize(1);
            canvas.setCursor(0, 24);
            canvas.printf("State: %s", g_statusText.c_str());
            canvas.setCursor(0, 34);
            canvas.printf("Last : %s", g_lastChime.c_str());
        }

        canvas.setTextColor(TFT_WHITE);
        canvas.setTextSize(1);
        canvas.setCursor(0, 44);
        canvas.printf("Freq: %4.0f Hz", g_currentFreq);
        canvas.setCursor(0, 54);
        canvas.printf("Amp: %.0f M:%.0f", g_currentAmp, g_lastDetectMaxAmp);

        canvas.pushSprite(0, 0);
    }
}

// ============================================================
// JSONシリアライズヘルパー
// ============================================================
static void appendEventJson(JsonObject &obj, const EventSlot &e, bool includeFeatures) {
    obj["id"] = e.id;
    obj["boot_id"] = g_bootId;
    obj["datetime"] = e.datetimeStr;
    obj["uptime_sec"] = e.uptimeSec;
    obj["time"] = e.timeStr;
    obj["predicted_class"] = e.predictedClass;
    obj["result"] = e.predictedClass;
    obj["baseline_result"] = e.baselineResult;
    obj["reason"] = e.reason;
    obj["confidence"] = roundf(e.confidence * 10000.0f) / 10000.0f;
    obj["prototype_sim"] = roundf(e.prototypeSim * 10000.0f) / 10000.0f;
    obj["published_mqtt"] = e.publishedMqtt;
    obj["decision_latency_ms"] = e.decisionLatencyMs;
    obj["total_duration_ms"] = e.totalDurationMs;
    obj["ding1_chunks"] = e.ding1Chunks;
    obj["dong1_chunks"] = e.dong1Chunks;
    obj["ding1_max_amp"] = roundf(e.ding1MaxAmp * 10.0f) / 10.0f;
    obj["ding2_interval_ms"] = e.ding2IntervalMs;
    obj["ding2_chunks"] = e.ding2Chunks;
    obj["ding2_max_amp"] = roundf(e.ding2MaxAmp * 10.0f) / 10.0f;
    obj["dong2_detected"] = e.dong2Detected;
    obj["max_amp_overall"] = roundf(e.maxAmpOverall * 10.0f) / 10.0f;
    obj["timeline"] = e.timeline;
    obj["has_wav"] = e.hasWav;
    if (includeFeatures) {
        JsonArray fArr = obj["features"].to<JsonArray>();
        for (size_t i = 0; i < FEATURE_DIM; i++) {
            fArr.add(roundf(e.features[i] * 100000.0f) / 100000.0f);
        }
    }
}

// ============================================================
// Web サーバー初期化
// ============================================================
void setupWebServer() {
    webServer.on("/", HTTP_GET, []() {
        RuntimeConfig cfg;
        if (xSemaphoreTake(g_configMutex, pdMS_TO_TICKS(50)) == pdTRUE) {
            cfg = g_runtimeConfig;
            xSemaphoreGive(g_configMutex);
        } else {
            cfg = g_runtimeConfig;
        }

        bool mlLoaded = false;
        uint32_t modelVer = 0;
        String classesLabel = "Genkan, Entrance (Baseline)";
        if (xSemaphoreTake(g_modelMutex, pdMS_TO_TICKS(50)) == pdTRUE) {
            mlLoaded = g_mlModel && g_mlModel->loaded;
            if (mlLoaded) {
                modelVer = g_mlModel->version;
                classesLabel = "";
                for (uint8_t c = 0; c < g_mlModel->numClasses; c++) {
                    if (c > 0) classesLabel += ", ";
                    classesLabel += g_mlModel->classes[c];
                }
            }
            xSemaphoreGive(g_modelMutex);
        }

        String html;
        html.reserve(8192);
        html += "<!DOCTYPE html><html lang=\"ja\"><head><meta charset=\"UTF-8\">";
        html += "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">";
        html += "<title>Chime Detect Dashboard</title>";
        html += "<style>";
        html += ":root { --bg: #0f172a; --card: #1e293b; --text: #f8fafc; --sub: #94a3b8; --border: #334155; --accent: #38bdf8; }";
        html += "* { box-sizing: border-box; margin: 0; padding: 0; }";
        html += "body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 20px; line-height: 1.5; }";
        html += ".container { max-width: 1150px; margin: 0 auto; }";
        html += "header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; flex-wrap: wrap; gap: 12px; }";
        html += "h1 { font-size: 1.5rem; color: var(--accent); }";
        html += ".grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin-bottom: 20px; }";
        html += ".card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }";
        html += ".card-title { font-size: 0.75rem; color: var(--sub); text-transform: uppercase; margin-bottom: 4px; }";
        html += ".card-val { font-size: 1.1rem; font-weight: bold; }";
        html += ".actions { display: flex; gap: 10px; margin-bottom: 20px; flex-wrap: wrap; }";
        html += ".btn { display: inline-flex; align-items: center; padding: 8px 16px; border-radius: 6px; font-size: 0.85rem; font-weight: 600; text-decoration: none; cursor: pointer; border: none; }";
        html += ".btn-pri { background: #0284c7; color: white; } .btn-sec { background: #334155; color: white; } .btn-dan { background: #dc2626; color: white; }";
        html += "table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.82rem; }";
        html += "th, td { padding: 9px 10px; text-align: left; border-bottom: 1px solid var(--border); }";
        html += "th { background: #162032; color: var(--sub); font-weight: 600; }";
        html += ".badge { display: inline-block; padding: 2px 7px; border-radius: 4px; font-weight: bold; font-size: 0.75rem; }";
        html += ".badge-ent { background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid rgba(16,185,129,0.4); }";
        html += ".badge-gen { background: rgba(245,158,11,0.2); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }";
        html += ".badge-noi { background: rgba(148,163,184,0.15); color: #94a3b8; border: 1px solid rgba(148,163,184,0.4); }";
        html += ".badge-oth { background: rgba(56,189,248,0.2); color: #38bdf8; border: 1px solid rgba(56,189,248,0.4); }";
        html += ".tl-code { font-family: monospace; font-size: 0.75rem; color: #a5b4fc; background: #0b1120; padding: 3px 6px; border-radius: 4px; display: block; overflow-x: auto; white-space: nowrap; max-width: 280px; }";
        html += "</style></head><body><div class=\"container\">";

        html += "<header><div><h1>Atom VoiceS3R Edge-ML Node</h1>";
        html += "<p style=\"color:var(--sub);font-size:0.85rem;\">Classes: " + classesLabel + "</p></div>";
        html += "<div style=\"display:flex;gap:8px;\"><a href=\"/ota\" class=\"btn btn-sec\">Firmware OTA</a><a href=\"/\" class=\"btn btn-sec\">Refresh</a></div></header>";

        unsigned long upSec = millis() / 1000;
        char upStr[32];
        snprintf(upStr, sizeof(upStr), "%02luh %02lum %02lus", upSec / 3600, (upSec % 3600) / 60, upSec % 60);

        html += "<div class=\"grid\">";
        html += "<div class=\"card\"><div class=\"card-title\">Current Time (JST)</div><div class=\"card-val\">" + getFormattedDateTime() + "</div></div>";
        html += "<div class=\"card\"><div class=\"card-title\">IP / Uptime</div><div class=\"card-val\">" + g_ipAddress + " (" + String(upStr) + ")</div></div>";
        html += "<div class=\"card\"><div class=\"card-title\">Inference Engine</div><div class=\"card-val\">" + String(mlLoaded && cfg.mlEnabled ? ("Edge-ML v" + String(modelVer)) : "Baseline Rules") + (cfg.discoveryMode ? " [DISCOVERY]" : "") + "</div></div>";
        html += "<div class=\"card\"><div class=\"card-title\">Detections (Last)</div><div class=\"card-val\">" + String(g_chimeCount) + " (" + g_lastChime + ")</div></div>";
        html += "<div class=\"card\"><div class=\"card-title\">Heap / PSRAM / RSSI</div><div class=\"card-val\">" + String(ESP.getFreeHeap() / 1024) + "K / " + String(ESP.getFreePsram() / 1024) + "K / " + String(WiFi.RSSI()) + "dBm</div></div>";
        html += "</div>";

        html += "<div class=\"actions\">";
        html += "<a href=\"/logs.csv\" class=\"btn btn-pri\" download>Download CSV</a>";
        html += "<a href=\"/logs.json\" class=\"btn btn-pri\" download>Download JSON</a>";
        html += "<a href=\"/api/status\" class=\"btn btn-sec\">API Status</a>";
        html += "<a href=\"/clear\" onclick=\"return confirm('ログを消去しますか？');\" class=\"btn btn-dan\">Clear Logs</a>";
        html += "</div>";

        html += "<div class=\"card\" style=\"overflow-x:auto;\">";
        html += "<h2 style=\"font-size:1.05rem;margin-bottom:8px;\">Buffered Events (Max " + String(MAX_EVENT_SLOTS) + " in PSRAM)</h2>";

        if (g_eventCount == 0) {
            html += "<p style=\"color:var(--sub);padding:16px 0;\">No audio events recorded yet.</p>";
        } else {
            html += "<table><thead><tr>";
            html += "<th>#</th><th>Date / Time</th><th>Predicted</th><th>Baseline</th><th>Conf / Sim</th><th>Reason</th><th>Audio</th><th>Timeline</th>";
            html += "</tr></thead><tbody>";

            if (g_logMutex && xSemaphoreTake(g_logMutex, pdMS_TO_TICKS(150)) == pdTRUE) {
                size_t displayCount = (g_eventCount < MAX_EVENT_SLOTS) ? g_eventCount : MAX_EVENT_SLOTS;
                for (size_t i = 0; i < displayCount; i++) {
                    size_t idx = (g_eventCount - 1 - i) % MAX_EVENT_SLOTS;
                    const EventSlot &e = g_eventSlots[idx];
                    html += "<tr>";
                    html += "<td>" + String(e.id) + "</td>";
                    html += "<td style=\"white-space:nowrap;\">" + String(e.datetimeStr) + "</td>";
                    if (strcmp(e.predictedClass, "Entrance") == 0) {
                        html += "<td><span class=\"badge badge-ent\">Entrance</span></td>";
                    } else if (strcmp(e.predictedClass, "Genkan") == 0) {
                        html += "<td><span class=\"badge badge-gen\">Genkan</span></td>";
                    } else if (strcmp(e.predictedClass, "Noise") == 0) {
                        html += "<td><span class=\"badge badge-noi\">Noise</span></td>";
                    } else {
                        html += "<td><span class=\"badge badge-oth\">" + String(e.predictedClass) + "</span></td>";
                    }
                    html += "<td>" + String(e.baselineResult) + "</td>";
                    html += "<td>" + String(e.confidence, 2) + " / " + String(e.prototypeSim, 2) + "</td>";
                    html += "<td>" + String(e.reason) + "</td>";
                    html += "<td>" + (e.hasWav ? ("<a href=\"/api/events/audio?id=" + String(e.id) + "\" class=\"btn btn-sec\" style=\"padding:3px 8px;font-size:0.75rem;\">WAV</a>") : "-") + "</td>";
                    html += "<td><code class=\"tl-code\">" + String(e.timeline) + "</code></td>";
                    html += "</tr>";
                }
                xSemaphoreGive(g_logMutex);
            }
            html += "</tbody></table>";
        }
        html += "</div></div></body></html>";
        webServer.send(200, "text/html", html);
    });

    webServer.on("/logs.csv", HTTP_GET, []() {
        String csv;
        csv.reserve(4096);
        csv = "id,datetime,uptime_sec,result,baseline_result,confidence,prototype_sim,reason,total_duration_ms,ding1_chunks,dong1_chunks,ding1_max_amp,ding2_interval_ms,ding2_chunks,ding2_max_amp,dong2_detected,max_amp_overall,timeline\r\n";

        if (g_logMutex && xSemaphoreTake(g_logMutex, pdMS_TO_TICKS(150)) == pdTRUE) {
            size_t count = (g_eventCount < MAX_EVENT_SLOTS) ? g_eventCount : MAX_EVENT_SLOTS;
            size_t startIdx = (g_eventCount > MAX_EVENT_SLOTS) ? (g_eventCount % MAX_EVENT_SLOTS) : 0;
            for (size_t i = 0; i < count; i++) {
                size_t idx = (startIdx + i) % MAX_EVENT_SLOTS;
                const EventSlot &e = g_eventSlots[idx];
                csv += String(e.id) + ",\"" + String(e.datetimeStr) + "\"," + String(e.uptimeSec) + ",";
                csv += "\"" + String(e.predictedClass) + "\",\"" + String(e.baselineResult) + "\",";
                csv += String(e.confidence, 3) + "," + String(e.prototypeSim, 3) + ",";
                csv += "\"" + String(e.reason) + "\"," + String(e.totalDurationMs) + ",";
                csv += String(e.ding1Chunks) + "," + String(e.dong1Chunks) + "," + String((int)e.ding1MaxAmp) + ",";
                csv += String(e.ding2IntervalMs) + "," + String(e.ding2Chunks) + "," + String((int)e.ding2MaxAmp) + ",";
                csv += String(e.dong2Detected ? "true" : "false") + "," + String((int)e.maxAmpOverall) + ",";
                csv += "\"" + String(e.timeline) + "\"\r\n";
            }
            xSemaphoreGive(g_logMutex);
        }
        webServer.sendHeader("Content-Disposition", "attachment; filename=\"chime_logs.csv\"");
        webServer.send(200, "text/csv; charset=utf-8", csv);
    });

    webServer.on("/logs.json", HTTP_GET, []() {
        JsonDocument doc;
        JsonArray arr = doc.to<JsonArray>();
        if (g_logMutex && xSemaphoreTake(g_logMutex, pdMS_TO_TICKS(150)) == pdTRUE) {
            size_t count = (g_eventCount < MAX_EVENT_SLOTS) ? g_eventCount : MAX_EVENT_SLOTS;
            size_t startIdx = (g_eventCount > MAX_EVENT_SLOTS) ? (g_eventCount % MAX_EVENT_SLOTS) : 0;
            for (size_t i = 0; i < count; i++) {
                size_t idx = (startIdx + i) % MAX_EVENT_SLOTS;
                JsonObject obj = arr.add<JsonObject>();
                appendEventJson(obj, g_eventSlots[idx], false);
            }
            xSemaphoreGive(g_logMutex);
        }
        String out;
        serializeJsonPretty(doc, out);
        webServer.sendHeader("Content-Disposition", "attachment; filename=\"chime_logs.json\"");
        webServer.send(200, "application/json", out);
    });

    webServer.on("/clear", []() {
        if (g_logMutex && xSemaphoreTake(g_logMutex, pdMS_TO_TICKS(150)) == pdTRUE) {
            g_eventCount = 0;
            xSemaphoreGive(g_logMutex);
        }
        webServer.sendHeader("Location", "/");
        webServer.send(302, "text/plain", "Cleared");
    });

    webServer.on("/api/status", HTTP_GET, []() {
        RuntimeConfig cfg;
        if (xSemaphoreTake(g_configMutex, pdMS_TO_TICKS(50)) == pdTRUE) {
            cfg = g_runtimeConfig;
            xSemaphoreGive(g_configMutex);
        } else {
            cfg = g_runtimeConfig;
        }

        JsonDocument doc;
        doc["boot_id"] = g_bootId;
        doc["device_id"] = DEVICE_ID;
        doc["ip"] = g_ipAddress;
        doc["datetime"] = getFormattedDateTime();
        doc["uptime_sec"] = (uint32_t)(millis() / 1000);
        doc["rssi"] = WiFi.RSSI();
        doc["free_heap"] = ESP.getFreeHeap();
        doc["free_psram"] = ESP.getFreePsram();
        doc["ml_enabled"] = cfg.mlEnabled;
        doc["discovery_mode"] = cfg.discoveryMode;

        uint32_t discRem = 0;
        if (cfg.discoveryMode) {
            unsigned long elapsedSec = (millis() - cfg.discoveryStartedMs) / 1000UL;
            discRem = (elapsedSec < cfg.discoveryTimeoutSec) ? (cfg.discoveryTimeoutSec - (uint32_t)elapsedSec) : 0;
        }
        doc["discovery_remaining_sec"] = discRem;
        doc["chime_count"] = g_chimeCount;
        doc["last_chime"] = g_lastChime;

        if (xSemaphoreTake(g_modelMutex, pdMS_TO_TICKS(50)) == pdTRUE) {
            doc["model_loaded"] = g_mlModel && g_mlModel->loaded;
            doc["model_version"] = (g_mlModel && g_mlModel->loaded) ? g_mlModel->version : 0;
            doc["trained_at"] = (g_mlModel && g_mlModel->loaded) ? g_mlModel->trainedAt : "";
            doc["trigger_band_mask"] = (g_mlModel && g_mlModel->loaded) ? g_mlModel->triggerBandMask : (1u << 5);
            JsonArray clsArr = doc["classes"].to<JsonArray>();
            if (g_mlModel && g_mlModel->loaded) {
                for (uint8_t c = 0; c < g_mlModel->numClasses; c++) {
                    clsArr.add(g_mlModel->classes[c]);
                }
            } else {
                clsArr.add("Noise");
                clsArr.add("Genkan");
                clsArr.add("Entrance");
            }
            xSemaphoreGive(g_modelMutex);
        }

        if (g_logMutex && xSemaphoreTake(g_logMutex, pdMS_TO_TICKS(50)) == pdTRUE) {
            size_t count = (g_eventCount < MAX_EVENT_SLOTS) ? g_eventCount : MAX_EVENT_SLOTS;
            doc["buffered_events"] = count;
            doc["latest_event_id"] = (g_eventCount > 0) ? (g_eventNextId - 1) : 0;
            xSemaphoreGive(g_logMutex);
        }

        String out;
        serializeJson(doc, out);
        webServer.send(200, "application/json", out);
    });

    webServer.on("/api/events", HTTP_GET, []() {
        uint32_t sinceId = 0;
        if (webServer.hasArg("since_id")) {
            sinceId = (uint32_t)webServer.arg("since_id").toInt();
        }

        JsonDocument doc;
        doc["boot_id"] = g_bootId;
        doc["device_id"] = DEVICE_ID;
        JsonArray arr = doc["events"].to<JsonArray>();

        if (g_logMutex && xSemaphoreTake(g_logMutex, pdMS_TO_TICKS(200)) == pdTRUE) {
            size_t count = (g_eventCount < MAX_EVENT_SLOTS) ? g_eventCount : MAX_EVENT_SLOTS;
            size_t startIdx = (g_eventCount > MAX_EVENT_SLOTS) ? (g_eventCount % MAX_EVENT_SLOTS) : 0;
            for (size_t i = 0; i < count; i++) {
                size_t idx = (startIdx + i) % MAX_EVENT_SLOTS;
                const EventSlot &e = g_eventSlots[idx];
                if (e.id > sinceId) {
                    JsonObject obj = arr.add<JsonObject>();
                    appendEventJson(obj, e, true);
                }
            }
            xSemaphoreGive(g_logMutex);
        }

        String out;
        serializeJson(doc, out);
        webServer.send(200, "application/json", out);
    });

    webServer.on("/api/events/audio", HTTP_GET, []() {
        if (!webServer.hasArg("id")) {
            webServer.send(400, "application/json", "{\"error\":\"missing id\"}");
            return;
        }
        uint32_t targetId = (uint32_t)webServer.arg("id").toInt();
        bool found = false;

        if (g_logMutex && xSemaphoreTake(g_logMutex, pdMS_TO_TICKS(200)) == pdTRUE) {
            size_t count = (g_eventCount < MAX_EVENT_SLOTS) ? g_eventCount : MAX_EVENT_SLOTS;
            size_t startIdx = (g_eventCount > MAX_EVENT_SLOTS) ? (g_eventCount % MAX_EVENT_SLOTS) : 0;
            for (size_t i = 0; i < count; i++) {
                size_t idx = (startIdx + i) % MAX_EVENT_SLOTS;
                if (g_eventSlots[idx].id == targetId && g_eventSlots[idx].hasWav) {
                    memcpy(g_httpWavScratch, g_eventSlots[idx].pcm, EVENT_WAV_SAMPLES * sizeof(int16_t));
                    found = true;
                    break;
                }
            }
            xSemaphoreGive(g_logMutex);
        }

        if (!found) {
            webServer.send(404, "application/json", "{\"error\":\"audio not found\"}");
            return;
        }

        const uint32_t dataBytes = EVENT_WAV_SAMPLES * sizeof(int16_t);
        const uint32_t riffSize = 36 + dataBytes;
        const uint32_t sampleRate = AUDIO_SAMPLE_RATE;
        const uint32_t byteRate = AUDIO_SAMPLE_RATE * 2;
        uint8_t header[44] = {
            'R', 'I', 'F', 'F',
            (uint8_t)(riffSize & 0xFF), (uint8_t)((riffSize >> 8) & 0xFF), (uint8_t)((riffSize >> 16) & 0xFF), (uint8_t)((riffSize >> 24) & 0xFF),
            'W', 'A', 'V', 'E',
            'f', 'm', 't', ' ',
            16, 0, 0, 0,
            1, 0,
            1, 0,
            (uint8_t)(sampleRate & 0xFF), (uint8_t)((sampleRate >> 8) & 0xFF), (uint8_t)((sampleRate >> 16) & 0xFF), (uint8_t)((sampleRate >> 24) & 0xFF),
            (uint8_t)(byteRate & 0xFF), (uint8_t)((byteRate >> 8) & 0xFF), (uint8_t)((byteRate >> 16) & 0xFF), (uint8_t)((byteRate >> 24) & 0xFF),
            2, 0,
            16, 0,
            'd', 'a', 't', 'a',
            (uint8_t)(dataBytes & 0xFF), (uint8_t)((dataBytes >> 8) & 0xFF), (uint8_t)((dataBytes >> 16) & 0xFF), (uint8_t)((dataBytes >> 24) & 0xFF)
        };

        webServer.setContentLength(44 + dataBytes);
        webServer.send(200, "audio/wav", "");
        WiFiClient client = webServer.client();
        client.write(header, 44);

        const uint8_t *pcmBytes = (const uint8_t *)g_httpWavScratch;
        size_t sent = 0;
        while (sent < dataBytes && client.connected()) {
            esp_task_wdt_reset();
            size_t chunk = (dataBytes - sent > 4096) ? 4096 : (dataBytes - sent);
            size_t w = client.write(pcmBytes + sent, chunk);
            if (w == 0) {
                delay(2);
                w = client.write(pcmBytes + sent, chunk);
                if (w == 0) break;
            }
            sent += w;
            delay(1);
        }
    });

    webServer.on("/api/config", HTTP_GET, []() {
        RuntimeConfig cfg;
        if (xSemaphoreTake(g_configMutex, pdMS_TO_TICKS(50)) == pdTRUE) {
            cfg = g_runtimeConfig;
            xSemaphoreGive(g_configMutex);
        } else {
            cfg = g_runtimeConfig;
        }
        JsonDocument doc;
        doc["ml_enabled"] = cfg.mlEnabled;
        doc["amp_threshold_start"] = cfg.ampThresholdStart;
        doc["amp_threshold_continue"] = cfg.ampThresholdContinue;
        doc["amp_threshold_ding2"] = cfg.ampThresholdDing2;
        doc["discovery_amp_threshold"] = cfg.discoveryAmpThreshold;
        doc["onset_purity_min"] = roundf(cfg.onsetPurityMin * 1000.0f) / 1000.0f;
        doc["onset_low_ratio_max"] = roundf(cfg.onsetLowRatioMax * 1000.0f) / 1000.0f;
        doc["min_tonal_frames"] = cfg.minTonalFrames;
        doc["cooldown_ms"] = cfg.cooldownMs;
        doc["discovery_mode"] = cfg.discoveryMode;
        doc["discovery_timeout_sec"] = cfg.discoveryTimeoutSec;
        String out;
        serializeJson(doc, out);
        webServer.send(200, "application/json", out);
    });

    webServer.on("/api/config", HTTP_POST, []() {
        JsonDocument doc;
        DeserializationError err = deserializeJson(doc, webServer.arg("plain"));
        if (err) {
            webServer.send(400, "application/json", "{\"error\":\"invalid json\"}");
            return;
        }

        bool persistNeeded = false;
        if (xSemaphoreTake(g_configMutex, pdMS_TO_TICKS(100)) == pdTRUE) {
            if (doc["ml_enabled"].is<bool>()) {
                g_runtimeConfig.mlEnabled = doc["ml_enabled"].as<bool>();
                persistNeeded = true;
            }
            if (doc["amp_threshold_start"].is<float>()) {
                g_runtimeConfig.ampThresholdStart = doc["amp_threshold_start"].as<float>();
                persistNeeded = true;
            }
            if (doc["amp_threshold_continue"].is<float>()) {
                g_runtimeConfig.ampThresholdContinue = doc["amp_threshold_continue"].as<float>();
                persistNeeded = true;
            }
            if (doc["amp_threshold_ding2"].is<float>()) {
                g_runtimeConfig.ampThresholdDing2 = doc["amp_threshold_ding2"].as<float>();
                persistNeeded = true;
            }
            if (doc["discovery_amp_threshold"].is<float>()) {
                g_runtimeConfig.discoveryAmpThreshold = doc["discovery_amp_threshold"].as<float>();
                persistNeeded = true;
            }
            if (doc["onset_purity_min"].is<float>()) {
                float v = doc["onset_purity_min"].as<float>();
                if (v >= 0.05f && v <= 0.80f) {
                    g_runtimeConfig.onsetPurityMin = v;
                    persistNeeded = true;
                }
            }
            if (doc["onset_low_ratio_max"].is<float>()) {
                float v = doc["onset_low_ratio_max"].as<float>();
                if (v >= 0.05f && v <= 5.0f) {
                    g_runtimeConfig.onsetLowRatioMax = v;
                    persistNeeded = true;
                }
            }
            if (doc["min_tonal_frames"].is<uint16_t>()) {
                uint16_t v = doc["min_tonal_frames"].as<uint16_t>();
                if (v >= 2 && v <= 16) {
                    g_runtimeConfig.minTonalFrames = v;
                    persistNeeded = true;
                }
            }
            if (doc["cooldown_ms"].is<uint32_t>()) {
                g_runtimeConfig.cooldownMs = doc["cooldown_ms"].as<uint32_t>();
                persistNeeded = true;
            }
            if (doc["discovery_timeout_sec"].is<uint32_t>()) {
                uint32_t t = doc["discovery_timeout_sec"].as<uint32_t>();
                if (t >= 30 && t <= 3600) g_runtimeConfig.discoveryTimeoutSec = t;
            }
            if (doc["discovery_mode"].is<bool>()) {
                g_runtimeConfig.discoveryMode = doc["discovery_mode"].as<bool>();
                if (g_runtimeConfig.discoveryMode) {
                    g_runtimeConfig.discoveryStartedMs = millis();
                }
            }
            xSemaphoreGive(g_configMutex);
        }

        if (persistNeeded) {
            saveRuntimeConfigToFs();
        }

        JsonDocument resp;
        resp["ok"] = true;
        resp["ml_enabled"] = g_runtimeConfig.mlEnabled;
        resp["amp_threshold_start"] = g_runtimeConfig.ampThresholdStart;
        resp["discovery_amp_threshold"] = g_runtimeConfig.discoveryAmpThreshold;
        resp["onset_purity_min"] = roundf(g_runtimeConfig.onsetPurityMin * 1000.0f) / 1000.0f;
        resp["onset_low_ratio_max"] = roundf(g_runtimeConfig.onsetLowRatioMax * 1000.0f) / 1000.0f;
        resp["min_tonal_frames"] = g_runtimeConfig.minTonalFrames;
        resp["discovery_mode"] = g_runtimeConfig.discoveryMode;
        resp["discovery_timeout_sec"] = g_runtimeConfig.discoveryTimeoutSec;
        String out;
        serializeJson(resp, out);
        webServer.send(200, "application/json", out);
    });

    webServer.on("/api/model", HTTP_GET, []() {
        if (!g_littleFsReady || !LittleFS.exists("/model.json")) {
            webServer.send(404, "application/json", "{\"error\":\"no model stored\"}");
            return;
        }
        File f = LittleFS.open("/model.json", FILE_READ);
        if (!f) {
            webServer.send(500, "application/json", "{\"error\":\"failed to open model\"}");
            return;
        }
        webServer.streamFile(f, "application/json");
        f.close();
    });

    webServer.on("/api/model", HTTP_POST, []() {
        String body = webServer.arg("plain");
        if (body.length() == 0) {
            webServer.send(400, "application/json", "{\"error\":\"empty body\"}");
            return;
        }

        MlModel *tmp = (MlModel *)(psramFound() ? ps_malloc(sizeof(MlModel)) : malloc(sizeof(MlModel)));
        if (!tmp) {
            webServer.send(500, "application/json", "{\"error\":\"oom\"}");
            return;
        }
        char errMsg[96] = {0};
        if (!loadMlModelFromJson(body.c_str(), body.length(), tmp, errMsg, sizeof(errMsg))) {
            free(tmp);
            JsonDocument errDoc;
            errDoc["error"] = errMsg;
            String out;
            serializeJson(errDoc, out);
            webServer.send(400, "application/json", out);
            return;
        }

        if (xSemaphoreTake(g_modelMutex, pdMS_TO_TICKS(500)) == pdTRUE) {
            memcpy(g_mlModel, tmp, sizeof(MlModel));
            xSemaphoreGive(g_modelMutex);
        }

        if (g_littleFsReady) {
            File f = LittleFS.open("/model.json", FILE_WRITE);
            if (f) {
                f.write((const uint8_t *)body.c_str(), body.length());
                f.close();
            }
        }

        JsonDocument resp;
        resp["ok"] = true;
        resp["version"] = tmp->version;
        resp["trigger_band_mask"] = tmp->triggerBandMask;
        JsonArray clsArr = resp["classes"].to<JsonArray>();
        for (uint8_t c = 0; c < tmp->numClasses; c++) {
            clsArr.add(tmp->classes[c]);
        }
        free(tmp);

        String out;
        serializeJson(resp, out);
        webServer.send(200, "application/json", out);
        Serial.printf("[ML] Deployed new model v%lu via HTTP.\n", (unsigned long)g_mlModel->version);
    });

    webServer.on("/api/model", HTTP_DELETE, []() {
        if (xSemaphoreTake(g_modelMutex, pdMS_TO_TICKS(500)) == pdTRUE) {
            if (g_mlModel) {
                memset(g_mlModel, 0, sizeof(MlModel));
            }
            xSemaphoreGive(g_modelMutex);
        }
        if (g_littleFsReady && LittleFS.exists("/model.json")) {
            LittleFS.remove("/model.json");
        }
        webServer.send(200, "application/json", "{\"ok\":true,\"model_loaded\":false}");
    });

    webServer.on("/ota", HTTP_GET, []() {
        String html = "<!DOCTYPE html><html lang=\"ja\"><head><meta charset=\"UTF-8\">";
        html += "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1.0\">";
        html += "<title>OTA Firmware Update</title>";
        html += "<style>body{font-family:sans-serif;background:#0f172a;color:#f8fafc;padding:24px;}";
        html += ".box{max-width:480px;margin:40px auto;background:#1e293b;border:1px solid #334155;border-radius:10px;padding:24px;}";
        html += "input[type=file]{margin:16px 0;width:100%;}button{background:#0284c7;color:#fff;border:none;padding:10px 18px;border-radius:6px;font-weight:bold;cursor:pointer;}</style>";
        html += "</head><body><div class=\"box\"><h2>OTA Firmware Update</h2>";
        html += "<p style=\"color:#94a3b8;font-size:0.9rem;margin-top:8px;\">PlatformIO の <code>.pio/build/atoms3r/firmware.bin</code> を選択してアップロードしてください。</p>";
        html += "<form method=\"POST\" action=\"/api/ota\" enctype=\"multipart/form-data\">";
        html += "<input type=\"file\" name=\"firmware\" accept=\".bin\" required>";
        html += "<button type=\"submit\">Upload &amp; Reboot</button></form>";
        html += "<p style=\"margin-top:16px;\"><a href=\"/\" style=\"color:#38bdf8;\">&larr; Back to Dashboard</a></p>";
        html += "</div></body></html>";
        webServer.send(200, "text/html", html);
    });

    webServer.on(
        "/api/ota", HTTP_POST,
        []() {
            if (g_otaUpdateError || Update.hasError()) {
                JsonDocument errDoc;
                errDoc["ok"] = false;
                errDoc["error"] = g_otaErrorMsg.length() ? g_otaErrorMsg : "OTA Update failed";
                String out;
                serializeJson(errDoc, out);
                webServer.send(500, "application/json", out);
            } else {
                webServer.send(200, "application/json", "{\"ok\":true,\"rebooting\":true}");
                webServer.client().flush();
                delay(600);
                ESP.restart();
            }
        },
        []() {
            HTTPUpload &upload = webServer.upload();
            esp_task_wdt_reset();
            if (upload.status == UPLOAD_FILE_START) {
                g_otaUpdateError = false;
                g_otaErrorMsg = "";
                Serial.printf("[OTA] Start: %s\n", upload.filename.c_str());
                if (!Update.begin(UPDATE_SIZE_UNKNOWN)) {
                    g_otaUpdateError = true;
                    g_otaErrorMsg = Update.errorString();
                }
            } else if (upload.status == UPLOAD_FILE_WRITE) {
                if (!g_otaUpdateError) {
                    if (Update.write(upload.buf, upload.currentSize) != upload.currentSize) {
                        g_otaUpdateError = true;
                        g_otaErrorMsg = Update.errorString();
                    }
                }
            } else if (upload.status == UPLOAD_FILE_END) {
                if (!g_otaUpdateError) {
                    if (!Update.end(true)) {
                        g_otaUpdateError = true;
                        g_otaErrorMsg = Update.errorString();
                    } else {
                        Serial.printf("[OTA] Success: %u bytes\n", (unsigned)upload.totalSize);
                    }
                }
            } else if (upload.status == UPLOAD_FILE_ABORTED) {
                Update.abort();
                g_otaUpdateError = true;
                g_otaErrorMsg = "Upload aborted";
            }
        }
    );

    webServer.begin();
    Serial.println("[Web] HTTP Server started on port 80.");
}

// ============================================================
// setup()
// ============================================================
void setup() {
    Serial.begin(115200);
    delay(500);
    Serial.println("=== Chime & Sound Detect Edge-ML System ===");

    g_bootId = esp_random();

    pinMode(PIN_BTN, INPUT_PULLUP);
    g_lastBtnPressTime = millis();

    // --- OLED接続確認と初期化 (Grove I2C Wire1: M5EchoBaseより先に必ず実施) ---
    Wire1.begin(PIN_GROVE_SDA, PIN_GROVE_SCL);
    Wire1.setTimeOut(50);
    Wire1.beginTransmission(0x3C);
    if (Wire1.endTransmission() == 0) {
        g_oledEnabled = true;
        Serial.println("[OLED] Module detected at 0x3C.");
        oled.init();
        oled.setRotation(1);
        canvas.setColorDepth(1);
        canvas.createSprite(oled.width(), oled.height());
        canvas.setTextWrap(true);
        canvas.fillScreen(TFT_BLACK);
        canvas.setTextColor(TFT_WHITE);
        canvas.setCursor(0, 0);
        canvas.print("Initializing...");
        canvas.pushSprite(0, 0);
    } else {
        g_oledEnabled = false;
        Serial.println("[OLED] Module not detected. Display skipped.");
    }

    // --- PSRAMバッファ & ミューテックス初期化 ---
    g_bufferMutex = xSemaphoreCreateMutex();
    g_logMutex = xSemaphoreCreateMutex();
    g_modelMutex = xSemaphoreCreateMutex();
    g_configMutex = xSemaphoreCreateMutex();

    g_audioRing = (int16_t *)(psramFound() ? ps_malloc(AUDIO_RING_SAMPLES * sizeof(int16_t)) : malloc(AUDIO_RING_SAMPLES * sizeof(int16_t)));
    g_eventSlots = (EventSlot *)(psramFound() ? ps_malloc(MAX_EVENT_SLOTS * sizeof(EventSlot)) : malloc(MAX_EVENT_SLOTS * sizeof(EventSlot)));
    g_httpWavScratch = (int16_t *)(psramFound() ? ps_malloc(EVENT_WAV_SAMPLES * sizeof(int16_t)) : malloc(EVENT_WAV_SAMPLES * sizeof(int16_t)));
    g_mlModel = (MlModel *)(psramFound() ? ps_malloc(sizeof(MlModel)) : malloc(sizeof(MlModel)));

    if (!g_audioRing || !g_eventSlots || !g_httpWavScratch || !g_mlModel) {
        Serial.println("[ERROR] PSRAM buffer allocation failed. Rebooting...");
        delay(1000);
        ESP.restart();
    }
    memset(g_audioRing, 0, AUDIO_RING_SAMPLES * sizeof(int16_t));
    memset(g_eventSlots, 0, MAX_EVENT_SLOTS * sizeof(EventSlot));
    memset(g_mlModel, 0, sizeof(MlModel));

    // --- LittleFS 初期化 & 設定・モデル読込 ---
    if (LittleFS.begin(true)) {
        g_littleFsReady = true;
        loadRuntimeConfigFromFs();
        loadModelFromFs();
    } else {
        Serial.println("[FS] LittleFS mount failed.");
    }

    // --- I2S / マイク初期化 (Wire) ---
    Wire.begin(PIN_CODEC_SDA, PIN_CODEC_SCL);
    bool i2s_ok = echobase.init(AUDIO_SAMPLE_RATE, PIN_CODEC_SDA, PIN_CODEC_SCL, PIN_I2S_DIN,
                                PIN_I2S_WS, PIN_I2S_DOUT, PIN_I2S_BCLK, Wire);
    if (!i2s_ok) {
        Serial.println("[I2S] Init Failed.");
    } else {
        echobase.setMicGain(ES8311_MIC_GAIN_12DB);
    }
    pinMode(PIN_AMP_EN, OUTPUT);
    digitalWrite(PIN_AMP_EN, LOW);
    echobase.setMute(false);

    // --- Wi-Fi接続 ---
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASS);

    int retryCount = 0;
    while (WiFi.status() != WL_CONNECTED && retryCount < 20) {
        delay(500);
        Serial.print(".");
        retryCount++;
    }
    if (WiFi.status() == WL_CONNECTED) {
        Serial.println("\n[WiFi] Connected.");
        g_ipAddress = WiFi.localIP().toString();

        if (MDNS.begin(DEVICE_ID)) {
            MDNS.addService("http", "tcp", 80);
        }

        configTime(GMT_OFFSET_SEC, DAYLIGHT_OFFSET_SEC, NTP_SERVER_PRIMARY, NTP_SERVER_SECONDARY);
        Serial.printf("[NTP] Time synchronization configured\n");

        setupWebServer();
    } else {
        Serial.println("\n[WiFi] Timeout.");
    }

    // --- MQTT初期設定 ---
    mqttClient.setBufferSize(1024);
    mqttClient.setServer(MQTT_SERVER, MQTT_PORT);

    // --- Watchdog Timer 初期化 (10秒) ---
    esp_task_wdt_init(10, true);
    esp_task_wdt_add(NULL);

    // --- タスク起動 ---
    xTaskCreatePinnedToCore(i2sRecordTask, "I2S_REC", 8192, NULL, 3, NULL, 1);
    xTaskCreatePinnedToCore(monitorTask, "MONITOR", 8192, NULL, 2, NULL, 0);
    if (g_oledEnabled) {
        xTaskCreatePinnedToCore(oledDisplayTask, "OLED", 4096, NULL, 1, NULL, 0);
    }

    Serial.println("System Ready.");
}

void publishIdleState() {
    JsonDocument doc;
    doc["event"] = "idle";
    doc["type"] = "none";
    doc["device_id"] = DEVICE_ID;
    doc["value"] = 0;
    doc["ip"] = g_ipAddress;
    doc["boot_id"] = g_bootId;

    String payload;
    serializeJson(doc, payload);
    if (mqttClient.publish(MQTT_TOPIC, payload.c_str())) {
        Serial.println("[MQTT] State Published (Idle)");
    } else {
        Serial.println("[MQTT] State Publish Failed!");
    }
}

void reconnectMQTT() {
    if (WiFi.status() != WL_CONNECTED) return;

    static unsigned long lastReconnectAttempt = 0;
    if (!mqttClient.connected()) {
        if (g_offlineStartTime == 0) {
            g_offlineStartTime = millis();
        } else if (millis() - g_offlineStartTime > OFFLINE_TIMEOUT) {
            Serial.println("[ERROR] MQTT Offline timeout. Rebooting...");
            ESP.restart();
        }

        if (millis() - lastReconnectAttempt > 5000) {
            lastReconnectAttempt = millis();
            Serial.print("[MQTT] Attempting connection...");
            if (mqttClient.connect(DEVICE_ID, MQTT_TOPIC_STATUS, 0, true, "offline")) {
                Serial.println("connected");
                mqttClient.publish(MQTT_TOPIC_STATUS, "online", true);
                publishIdleState();
                g_lastStatePublishTime = millis();
            } else {
                Serial.print("failed, rc=");
                Serial.println(mqttClient.state());
            }
        }
    }
}

void loop() {
    if (WiFi.status() == WL_CONNECTED) {
        webServer.handleClient();

        if (!mqttClient.connected()) {
            reconnectMQTT();
        } else {
            g_offlineStartTime = 0;
            mqttClient.loop();

            if (g_pendingPublish) {
                g_pendingPublish = false;
                JsonDocument doc;
                doc["event"] = "chime_detected";
                doc["type"] = g_publishType;
                doc["device_id"] = DEVICE_ID;
                doc["value"] = 1;
                doc["confidence"] = roundf(g_publishConfidence * 1000.0f) / 1000.0f;
                doc["event_id"] = g_publishEventId;
                doc["boot_id"] = g_bootId;
                doc["ip"] = g_ipAddress;

                String payload;
                serializeJson(doc, payload);
                if (mqttClient.publish(MQTT_TOPIC, payload.c_str())) {
                    Serial.println("[MQTT] Detection Published: " + payload);
                } else {
                    Serial.println("[MQTT] Detection Publish Failed!");
                }
                g_lastStatePublishTime = millis();
            }

            if (g_pendingCandidatePublish) {
                g_pendingCandidatePublish = false;
                JsonDocument doc;
                doc["event"] = g_candidateEventName;
                doc["type"] = g_candidateType;
                doc["device_id"] = DEVICE_ID;
                doc["value"] = 0;
                doc["confidence"] = roundf(g_candidateConfidence * 1000.0f) / 1000.0f;
                doc["event_id"] = g_candidateEventId;
                doc["boot_id"] = g_bootId;
                doc["ip"] = g_ipAddress;

                String payload;
                serializeJson(doc, payload);
                String candTopic = String(MQTT_TOPIC) + "/candidate";
                mqttClient.publish(candTopic.c_str(), payload.c_str());
            }

            if (millis() - g_lastStatePublishTime > 300000) {
                g_lastStatePublishTime = millis();
                publishIdleState();
            }

            static unsigned long lastTelemetryTime = 0;
            if (millis() - lastTelemetryTime > 300000) {
                lastTelemetryTime = millis();
                JsonDocument doc;
                doc["uptime"] = (uint32_t)(millis() / 1000);
                doc["rssi"] = WiFi.RSSI();
                doc["free_heap"] = ESP.getFreeHeap();
                doc["free_psram"] = ESP.getFreePsram();
                doc["ip"] = g_ipAddress;
                doc["boot_id"] = g_bootId;
                doc["model_version"] = (g_mlModel && g_mlModel->loaded) ? g_mlModel->version : 0;

                String telemetryPayload;
                serializeJson(doc, telemetryPayload);
                if (mqttClient.publish(MQTT_TOPIC_TELEMETRY, telemetryPayload.c_str())) {
                    Serial.println("[MQTT] Telemetry Published");
                }
            }
        }
    } else {
        if (g_offlineStartTime == 0) {
            g_offlineStartTime = millis();
        } else if (millis() - g_offlineStartTime > OFFLINE_TIMEOUT) {
            Serial.println("[ERROR] WiFi Offline timeout. Rebooting...");
            ESP.restart();
        }

        static unsigned long lastWifiAttempt = 0;
        if (millis() - lastWifiAttempt > 5000) {
            lastWifiAttempt = millis();
            Serial.println("[WiFi] Reconnecting...");
            WiFi.disconnect();
            WiFi.begin(WIFI_SSID, WIFI_PASS);
        }
    }

    if (digitalRead(PIN_BTN) == LOW) {
        g_lastBtnPressTime = millis();
    }

    esp_task_wdt_reset();
    delay(2);
}

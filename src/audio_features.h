#pragma once

#include <Arduino.h>
#include <arduinoFFT.h>
#include <stddef.h>
#include <stdint.h>

static constexpr uint32_t AUDIO_SAMPLE_RATE = 16000;
static constexpr size_t AUDIO_FFT_SAMPLES = 1024;
static constexpr size_t AUDIO_I2S_READ_CHUNK = 512;

static constexpr size_t PRE_TRIGGER_FRAMES = 8;
static constexpr size_t POST_TRIGGER_FRAMES = 32;
static constexpr size_t TOTAL_EVENT_FRAMES = PRE_TRIGGER_FRAMES + POST_TRIGGER_FRAMES; // 40
static constexpr size_t EVENT_WAV_SAMPLES = TOTAL_EVENT_FRAMES * AUDIO_FFT_SAMPLES;    // 40960 (2.56s)

static constexpr size_t NUM_SPEC_BANDS = 16;
static constexpr size_t FEATURE_DIM = 88; // 64 (4x16 blocks) + 16 (modulation) + 8 (global/chime)

extern const uint16_t BAND_RANGES[NUM_SPEC_BANDS][2];
static constexpr uint16_t LOW_BIN_START = 3;
static constexpr uint16_t LOW_BIN_END = 15;
static constexpr uint16_t HIGH_BIN_START = 246;
static constexpr uint16_t HIGH_BIN_END = 450;

/**
 * @brief Single 64ms (1024-sample) FFT frame summary.
 */
struct FrameSpec {
    float maxAmp;
    float peakFreq;
    float bandMag[NUM_SPEC_BANDS];
    float lowMag;
    float highMag;
    float dingNoiseAvg;
    float dongNoiseAvg;
};

/**
 * @brief Compute FrameSpec from 1024 int16_t samples using ArduinoFFT.
 * @param samples Input PCM frame (1024 samples).
 * @param vReal Scratch buffer of length AUDIO_FFT_SAMPLES.
 * @param vImag Scratch buffer of length AUDIO_FFT_SAMPLES.
 * @param fft ArduinoFFT instance configured for AUDIO_FFT_SAMPLES @ AUDIO_SAMPLE_RATE.
 * @param forceFft If false and maxAmp < 1500.0f, skips FFT and zeroes spectral fields.
 * @param out Output FrameSpec struct.
 */
void computeFrameSpec(
    const int16_t *samples,
    double *vReal,
    double *vImag,
    ArduinoFFT<double> &fft,
    bool forceFft,
    FrameSpec &out
);

/**
 * @brief Extract the 88-dimensional feature vector from up to 32 post-onset FrameSpec frames.
 * @param frames Array of at least numFrames FrameSpec frames.
 * @param numFrames Number of valid frames (1..POST_TRIGGER_FRAMES).
 * @param outFeatures Output float array of length FEATURE_DIM (88).
 */
void extractEventFeaturesPartial(const FrameSpec *frames, size_t numFrames, float *outFeatures);

/**
 * @brief Extract the 88-dimensional feature vector from 32 post-onset FrameSpec frames.
 * @param frames Array of POST_TRIGGER_FRAMES (32) frames.
 * @param outFeatures Output float array of length FEATURE_DIM (88).
 */
void extractEventFeatures(const FrameSpec *frames, float *outFeatures);

#include "audio_features.h"
#include <math.h>
#include <string.h>

const uint16_t BAND_RANGES[NUM_SPEC_BANDS][2] = {
    {16, 20},   // Band 0:  250 - 313 Hz
    {21, 25},   // Band 1:  328 - 391 Hz
    {26, 30},   // Band 2:  406 - 469 Hz
    {31, 35},   // Band 3:  484 - 547 Hz (Dong 513 Hz)
    {36, 39},   // Band 4:  563 - 609 Hz
    {40, 44},   // Band 5:  625 - 688 Hz (Ding 652 Hz)
    {45, 52},   // Band 6:  703 - 813 Hz
    {53, 62},   // Band 7:  828 - 969 Hz
    {63, 74},   // Band 8:  984 - 1156 Hz
    {75, 89},   // Band 9:  1172 - 1391 Hz
    {90, 108},  // Band 10: 1406 - 1688 Hz
    {109, 131}, // Band 11: 1703 - 2047 Hz
    {132, 159}, // Band 12: 2063 - 2484 Hz
    {160, 192}, // Band 13: 2500 - 3000 Hz
    {193, 218}, // Band 14: 3016 - 3406 Hz
    {219, 245}  // Band 15: 3422 - 3828 Hz
};

void computeFrameSpec(
    const int16_t *samples,
    double *vReal,
    double *vImag,
    ArduinoFFT<double> &fft,
    bool forceFft,
    FrameSpec &out
) {
    memset(&out, 0, sizeof(out));

    double sum = 0.0;
    for (size_t i = 0; i < AUDIO_FFT_SAMPLES; i++) {
        double val = (double)samples[i];
        vReal[i] = val;
        sum += val;
    }

    double mean = sum / (double)AUDIO_FFT_SAMPLES;
    double maxAmp = 0.0;
    for (size_t i = 0; i < AUDIO_FFT_SAMPLES; i++) {
        double centered = vReal[i] - mean;
        vReal[i] = centered;
        vImag[i] = 0.0;
        double a = fabs(centered);
        if (a > maxAmp) {
            maxAmp = a;
        }
    }

    out.maxAmp = (float)maxAmp;

    if (!forceFft && maxAmp < 1500.0) {
        return;
    }

    fft.windowing(FFTWindow::Hamming, FFTDirection::Forward);
    fft.compute(FFTDirection::Forward);
    fft.complexToMagnitude();

    double peakFreq = 0.0;
    double peakMag = 0.0;
    fft.majorPeak(&peakFreq, &peakMag);
    if (isnan(peakFreq) || isinf(peakFreq)) {
        peakFreq = 0.0;
    }
    out.peakFreq = (float)peakFreq;

    for (size_t b = 0; b < NUM_SPEC_BANDS; b++) {
        double m = 0.0;
        for (uint16_t k = BAND_RANGES[b][0]; k <= BAND_RANGES[b][1]; k++) {
            if (vReal[k] > m) {
                m = vReal[k];
            }
        }
        out.bandMag[b] = (float)m;
    }

    double lowM = 0.0;
    for (uint16_t k = LOW_BIN_START; k <= LOW_BIN_END; k++) {
        if (vReal[k] > lowM) {
            lowM = vReal[k];
        }
    }
    out.lowMag = (float)lowM;

    double highM = 0.0;
    for (uint16_t k = HIGH_BIN_START; k <= HIGH_BIN_END; k++) {
        if (vReal[k] > highM) {
            highM = vReal[k];
        }
    }
    out.highMag = (float)highM;

    double dingNoiseSum = 0.0;
    for (int k = 36; k <= 39; k++) dingNoiseSum += vReal[k];
    for (int k = 45; k <= 51; k++) dingNoiseSum += vReal[k];
    out.dingNoiseAvg = (float)(dingNoiseSum / 11.0);

    double dongNoiseSum = 0.0;
    for (int k = 26; k <= 29; k++) dongNoiseSum += vReal[k];
    for (int k = 36; k <= 39; k++) dongNoiseSum += vReal[k];
    out.dongNoiseAvg = (float)(dongNoiseSum / 8.0);
}

void extractEventFeaturesPartial(const FrameSpec *frames, size_t numFrames, float *outFeatures) {
    memset(outFeatures, 0, sizeof(float) * FEATURE_DIM);
    if (!frames || numFrames == 0) {
        return;
    }
    if (numFrames > POST_TRIGGER_FRAMES) {
        numFrames = POST_TRIGGER_FRAMES;
    }

    // 1. 4 time blocks x 16 bands = 64 features
    float blockAvg[4][NUM_SPEC_BANDS];
    memset(blockAvg, 0, sizeof(blockAvg));
    float blockMax = 0.0f;
    for (size_t blk = 0; blk < 4; blk++) {
        size_t start = blk * 8;
        if (numFrames <= start) {
            continue;
        }
        size_t end = start + 8;
        if (end > numFrames) {
            end = numFrames;
        }
        size_t count = end - start;
        for (size_t b = 0; b < NUM_SPEC_BANDS; b++) {
            float sum = 0.0f;
            for (size_t t = start; t < end; t++) {
                sum += frames[t].bandMag[b];
            }
            float avg = sum / (float)count;
            blockAvg[blk][b] = avg;
            if (avg > blockMax) {
                blockMax = avg;
            }
        }
    }
    for (size_t blk = 0; blk < 4; blk++) {
        for (size_t b = 0; b < NUM_SPEC_BANDS; b++) {
            outFeatures[blk * NUM_SPEC_BANDS + b] = blockAvg[blk][b] / (blockMax + 1.0f);
        }
    }

    // 2. 16 per-band modulation / trill scores (features[64..79])
    float sTotal = 1.0f;
    for (size_t t = 0; t < numFrames; t++) {
        float frameMaxBand = 0.0f;
        for (size_t b = 0; b < NUM_SPEC_BANDS; b++) {
            if (frames[t].bandMag[b] > frameMaxBand) {
                frameMaxBand = frames[t].bandMag[b];
            }
        }
        sTotal += frameMaxBand;
    }

    for (size_t b = 0; b < NUM_SPEC_BANDS; b++) {
        float sb = 0.0f;
        float delta = 0.0f;
        for (size_t t = 0; t < numFrames; t++) {
            sb += frames[t].bandMag[b];
            if (t > 0) {
                delta += fabsf(frames[t].bandMag[b] - frames[t - 1].bandMag[b]);
            }
        }
        outFeatures[64 + b] = delta / (sb + 0.05f * sTotal + 1000.0f);
    }

    // 3. 8 global & structural features (features[80..87])
    float maxAmpAll = 0.0f;
    float puritySum = 0.0f;
    int purityCount = 0;
    float lowSum = 0.0f;
    float highSum = 0.0f;
    int activeFrames = 0;

    for (size_t t = 0; t < numFrames; t++) {
        const FrameSpec &f = frames[t];
        if (f.maxAmp > maxAmpAll) {
            maxAmpAll = f.maxAmp;
        }
        lowSum += f.lowMag;
        highSum += f.highMag;
        if (f.maxAmp >= 6000.0f) {
            activeFrames++;
        }
        if (f.maxAmp >= 4000.0f) {
            float maxB = 0.0f;
            float sumB = 0.0f;
            for (size_t b = 0; b < NUM_SPEC_BANDS; b++) {
                if (f.bandMag[b] > maxB) {
                    maxB = f.bandMag[b];
                }
                sumB += f.bandMag[b];
            }
            puritySum += maxB / (sumB + f.lowMag + f.highMag + 1.0f);
            purityCount++;
        }
    }

    outFeatures[80] = log10f(maxAmpAll + 1.0f) / 5.0f;
    outFeatures[81] = (purityCount > 0) ? (puritySum / (float)purityCount) : 0.0f;

    float lowRatio = lowSum / sTotal;
    if (lowRatio > 5.0f) lowRatio = 5.0f;
    outFeatures[82] = lowRatio;

    float highRatio = highSum / sTotal;
    if (highRatio > 5.0f) highRatio = 5.0f;
    outFeatures[83] = highRatio;

    outFeatures[84] = (float)activeFrames / (float)numFrames;

    size_t nDing1 = (numFrames < 16) ? numFrames : 16;
    int ding1Count = 0;
    for (size_t t = 0; t < nDing1; t++) {
        float e5 = frames[t].bandMag[5];
        float e3 = frames[t].bandMag[3];
        if (e5 > 10000.0f && e5 > 1.3f * e3) {
            ding1Count++;
        }
    }
    outFeatures[85] = (float)ding1Count / (float)nDing1;

    size_t nDong1 = (numFrames < 23) ? numFrames : 23;
    if (nDong1 > 3) {
        int dong1Count = 0;
        for (size_t t = 3; t < nDong1; t++) {
            float e3 = frames[t].bandMag[3];
            float e5 = frames[t].bandMag[5];
            if (e3 > 10000.0f && e3 > 1.3f * e5) {
                dong1Count++;
            }
        }
        outFeatures[86] = (float)dong1Count / (float)(nDong1 - 3);
    } else {
        outFeatures[86] = 0.0f;
    }

    size_t nEarly = (numFrames < 16) ? numFrames : 16;
    int dongEarlyCount = 0;
    for (size_t t = 2; t < nEarly; t++) {
        float e3 = frames[t].bandMag[3];
        float e5 = frames[t].bandMag[5];
        if (e3 > 10000.0f && e3 > 1.3f * e5) {
            dongEarlyCount++;
        }
    }
    if (dongEarlyCount >= 2 && numFrames > 10) {
        size_t nDing2 = (numFrames < 28) ? numFrames : 28;
        int ding2Count = 0;
        for (size_t t = 10; t < nDing2; t++) {
            float e5 = frames[t].bandMag[5];
            float e3 = frames[t].bandMag[3];
            if (e5 > 10000.0f && e5 > 1.2f * e3) {
                ding2Count++;
            }
        }
        outFeatures[87] = (float)ding2Count / (float)(nDing2 - 10);
    } else {
        outFeatures[87] = 0.0f;
    }
}

void extractEventFeatures(const FrameSpec *frames, float *outFeatures) {
    extractEventFeaturesPartial(frames, POST_TRIGGER_FRAMES, outFeatures);
}

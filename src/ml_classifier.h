#pragma once

#include "audio_features.h"
#include <Arduino.h>
#include <stdint.h>

static constexpr size_t MAX_ML_CLASSES = 8;
static constexpr size_t MAX_TREES = 40;
static constexpr size_t MAX_NODES_PER_TREE = 64;
static constexpr size_t PROTOTYPE_DIM = 64;
static constexpr size_t CLASS_NAME_LEN = 24;

struct MlTree {
    uint16_t numNodes;
    int16_t feat[MAX_NODES_PER_TREE];
    float thresh[MAX_NODES_PER_TREE];
    int16_t left[MAX_NODES_PER_TREE];
    int16_t right[MAX_NODES_PER_TREE];
    float probs[MAX_NODES_PER_TREE][MAX_ML_CLASSES];
};

struct MlModel {
    bool loaded;
    uint32_t version;
    char trainedAt[32];
    uint8_t numClasses;
    char classes[MAX_ML_CLASSES][CLASS_NAME_LEN];
    float classThresholds[MAX_ML_CLASSES];
    float classMinSim[MAX_ML_CLASSES];
    float alpha;
    uint16_t triggerBandMask;
    float prototypes[MAX_ML_CLASSES][PROTOTYPE_DIM];
    uint16_t numTrees;
    MlTree trees[MAX_TREES];
};

struct MlInferenceResult {
    bool accepted;
    char predictedClass[CLASS_NAME_LEN];
    float confidence;
    float prototypeSim;
    char reason[64];
};

/**
 * @brief Parse JSON bytes into an MlModel structure (allocated by caller, e.g. in PSRAM).
 * @param jsonPtr Raw JSON string.
 * @param jsonLen Length in bytes.
 * @param outModel Target MlModel struct.
 * @param errMsg Buffer for error reason if false is returned.
 * @param errLen Size of errMsg buffer.
 * @return true if valid and loaded.
 */
bool loadMlModelFromJson(const char *jsonPtr, size_t jsonLen, MlModel *outModel, char *errMsg, size_t errLen);

/**
 * @brief Run prototype similarity + decision tree ensemble inference (supports partial frame horizons).
 */
MlInferenceResult evaluateMlModel(
    const MlModel *model,
    const float *features,
    size_t numFrames = POST_TRIGGER_FRAMES,
    const char *earlyChimeHint = nullptr
);

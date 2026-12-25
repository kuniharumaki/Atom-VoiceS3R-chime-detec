#include "ml_classifier.h"
#include <ArduinoJson.h>
#include <esp_heap_caps.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

struct PsramJsonAllocator : ArduinoJson::Allocator {
    void *allocate(size_t size) override {
        if (psramFound()) {
            void *p = ps_malloc(size);
            if (p) return p;
        }
        return malloc(size);
    }

    void deallocate(void *ptr) override {
        free(ptr);
    }

    void *reallocate(void *ptr, size_t new_size) override {
        if (psramFound()) {
            void *p = ps_realloc(ptr, new_size);
            if (p) return p;
        }
        return realloc(ptr, new_size);
    }
};

static PsramJsonAllocator g_psramJsonAllocator;

bool loadMlModelFromJson(const char *jsonPtr, size_t jsonLen, MlModel *outModel, char *errMsg, size_t errLen) {
    if (!jsonPtr || jsonLen == 0 || !outModel) {
        snprintf(errMsg, errLen, "Invalid input buffer");
        return false;
    }

    JsonDocument doc(&g_psramJsonAllocator);
    DeserializationError err = deserializeJson(doc, jsonPtr, jsonLen);
    if (err) {
        snprintf(errMsg, errLen, "JSON parse error: %s", err.c_str());
        return false;
    }

    JsonArray classesArr = doc["classes"].as<JsonArray>();
    if (classesArr.isNull() || classesArr.size() < 2 || classesArr.size() > MAX_ML_CLASSES) {
        snprintf(errMsg, errLen, "classes must have 2..%u items", (unsigned)MAX_ML_CLASSES);
        return false;
    }

    const char *c0 = classesArr[0] | "";
    if (strcmp(c0, "Noise") != 0) {
        snprintf(errMsg, errLen, "classes[0] must be Noise");
        return false;
    }

    MlModel *tmp = nullptr;
    if (psramFound()) {
        tmp = (MlModel *)ps_malloc(sizeof(MlModel));
    }
    if (!tmp) {
        tmp = (MlModel *)malloc(sizeof(MlModel));
    }
    if (!tmp) {
        snprintf(errMsg, errLen, "Out of memory allocating MlModel");
        return false;
    }
    memset(tmp, 0, sizeof(MlModel));

    tmp->version = doc["version"] | 1;
    const char *trainedAt = doc["trained_at"] | "";
    strncpy(tmp->trainedAt, trainedAt, sizeof(tmp->trainedAt) - 1);

    tmp->numClasses = (uint8_t)classesArr.size();
    for (uint8_t c = 0; c < tmp->numClasses; c++) {
        const char *cname = classesArr[c] | "";
        strncpy(tmp->classes[c], cname, CLASS_NAME_LEN - 1);
    }

    JsonArray threshArr = doc["class_thresholds"].as<JsonArray>();
    JsonArray minSimArr = doc["class_min_sim"].as<JsonArray>();
    for (uint8_t c = 0; c < tmp->numClasses; c++) {
        tmp->classThresholds[c] = (c < threshArr.size()) ? (float)(threshArr[c] | 0.5f) : 0.5f;
        tmp->classMinSim[c] = (c < minSimArr.size()) ? (float)(minSimArr[c] | 0.6f) : 0.6f;
    }

    tmp->alpha = doc["alpha"] | 0.6f;
    if (tmp->alpha < 0.0f) tmp->alpha = 0.0f;
    if (tmp->alpha > 1.0f) tmp->alpha = 1.0f;

    uint32_t maskVal = doc["trigger_band_mask"] | (1u << 5);
    tmp->triggerBandMask = (uint16_t)(maskVal & 0xFFFFu);
    if (tmp->triggerBandMask == 0) {
        tmp->triggerBandMask = (1u << 5);
    }

    JsonArray protosArr = doc["prototypes"].as<JsonArray>();
    if (!protosArr.isNull()) {
        for (uint8_t c = 0; c < tmp->numClasses && c < protosArr.size(); c++) {
            JsonArray pRow = protosArr[c].as<JsonArray>();
            if (!pRow.isNull()) {
                for (size_t d = 0; d < PROTOTYPE_DIM && d < pRow.size(); d++) {
                    tmp->prototypes[c][d] = (float)(pRow[d] | 0.0f);
                }
            }
        }
    }

    JsonArray treesArr = doc["trees"].as<JsonArray>();
    if (!treesArr.isNull()) {
        if (treesArr.size() > MAX_TREES) {
            free(tmp);
            snprintf(errMsg, errLen, "Too many trees (%u > %u)", (unsigned)treesArr.size(), (unsigned)MAX_TREES);
            return false;
        }
        tmp->numTrees = (uint16_t)treesArr.size();
        for (uint16_t ti = 0; ti < tmp->numTrees; ti++) {
            JsonObject tObj = treesArr[ti].as<JsonObject>();
            JsonArray fArr = tObj["feat"].as<JsonArray>();
            JsonArray thArr = tObj["thresh"].as<JsonArray>();
            JsonArray lArr = tObj["left"].as<JsonArray>();
            JsonArray rArr = tObj["right"].as<JsonArray>();
            JsonArray prArr = tObj["probs"].as<JsonArray>();

            if (fArr.isNull() || fArr.size() == 0 || fArr.size() > MAX_NODES_PER_TREE) {
                free(tmp);
                snprintf(errMsg, errLen, "Invalid tree %u node count", (unsigned)ti);
                return false;
            }

            MlTree &tree = tmp->trees[ti];
            tree.numNodes = (uint16_t)fArr.size();
            for (uint16_t ni = 0; ni < tree.numNodes; ni++) {
                tree.feat[ni] = (int16_t)(fArr[ni] | -1);
                tree.thresh[ni] = (ni < thArr.size()) ? (float)(thArr[ni] | 0.0f) : 0.0f;
                tree.left[ni] = (ni < lArr.size()) ? (int16_t)(lArr[ni] | -1) : -1;
                tree.right[ni] = (ni < rArr.size()) ? (int16_t)(rArr[ni] | -1) : -1;

                if (ni < prArr.size()) {
                    JsonArray nodeProbs = prArr[ni].as<JsonArray>();
                    if (!nodeProbs.isNull()) {
                        for (uint8_t c = 0; c < tmp->numClasses && c < nodeProbs.size(); c++) {
                            tree.probs[ni][c] = (float)(nodeProbs[c] | 0.0f);
                        }
                    }
                }
            }
        }
    }

    tmp->loaded = true;
    memcpy(outModel, tmp, sizeof(MlModel));
    free(tmp);
    return true;
}

MlInferenceResult evaluateMlModel(
    const MlModel *model,
    const float *features,
    size_t numFrames,
    const char *earlyChimeHint
) {
    MlInferenceResult res;
    memset(&res, 0, sizeof(res));
    strncpy(res.predictedClass, "Noise", sizeof(res.predictedClass) - 1);

    if (!model || !model->loaded || model->numClasses < 2) {
        snprintf(res.reason, sizeof(res.reason), "ML model not loaded");
        return res;
    }

    // 1. L2-normalize active partial blocks of features[0..validDims-1] and prototypes
    size_t validBlocks = (numFrames >= 28) ? 4 : (numFrames >= 20) ? 3 : (numFrames >= 12) ? 2 : 1;
    size_t validDims = validBlocks * NUM_SPEC_BANDS;

    float normSq = 0.0f;
    for (size_t d = 0; d < validDims; d++) {
        normSq += features[d] * features[d];
    }
    float norm = sqrtf(normSq) + 1e-8f;

    float sim[MAX_ML_CLASSES];
    memset(sim, 0, sizeof(sim));
    for (uint8_t c = 1; c < model->numClasses; c++) {
        float pNormSq = 0.0f;
        for (size_t d = 0; d < validDims; d++) {
            float pv = model->prototypes[c][d];
            pNormSq += pv * pv;
        }
        float pNorm = sqrtf(pNormSq) + 1e-8f;

        float dot = 0.0f;
        for (size_t d = 0; d < validDims; d++) {
            dot += (features[d] / norm) * (model->prototypes[c][d] / pNorm);
        }
        sim[c] = (dot > 0.0f) ? dot : 0.0f;
    }

    // 2. Evaluate decision tree ensemble
    float treeProb[MAX_ML_CLASSES];
    memset(treeProb, 0, sizeof(treeProb));
    float effectiveAlpha = model->alpha;

    if (model->numTrees > 0) {
        for (uint16_t ti = 0; ti < model->numTrees; ti++) {
            const MlTree &tree = model->trees[ti];
            int16_t node = 0;
            for (int depth = 0; depth < 32; depth++) {
                if (node < 0 || node >= (int16_t)tree.numNodes) {
                    node = 0;
                    break;
                }
                int16_t fIdx = tree.feat[node];
                if (fIdx < 0) {
                    break; // Leaf reached
                }
                float val = (fIdx < (int16_t)FEATURE_DIM) ? features[fIdx] : 0.0f;
                int16_t nextNode = (val <= tree.thresh[node]) ? tree.left[node] : tree.right[node];
                if (nextNode < 0 || nextNode >= (int16_t)tree.numNodes) {
                    break;
                }
                node = nextNode;
            }
            for (uint8_t c = 0; c < model->numClasses; c++) {
                treeProb[c] += tree.probs[node][c];
            }
        }
        for (uint8_t c = 0; c < model->numClasses; c++) {
            treeProb[c] /= (float)model->numTrees;
        }
    } else {
        effectiveAlpha = 0.0f;
    }

    // Pool Entrance + Genkan tree mass when Ding2 onset was already observed before Block-2 frames arrive
    if (numFrames < 20 && earlyChimeHint != nullptr && strcmp(earlyChimeHint, "Entrance") == 0) {
        int idxEnt = -1;
        int idxGen = -1;
        for (uint8_t c = 1; c < model->numClasses; c++) {
            if (strcmp(model->classes[c], "Entrance") == 0) idxEnt = (int)c;
            else if (strcmp(model->classes[c], "Genkan") == 0) idxGen = (int)c;
        }
        if (idxEnt >= 1 && idxGen >= 1) {
            float pooled = treeProb[idxEnt] + treeProb[idxGen];
            treeProb[idxEnt] = (pooled > 1.0f) ? 1.0f : pooled;
        }
    }

    // 3. Combine tree probability + prototype similarity
    float score[MAX_ML_CLASSES];
    memset(score, 0, sizeof(score));
    uint8_t bestClass = 1;
    for (uint8_t c = 1; c < model->numClasses; c++) {
        score[c] = effectiveAlpha * treeProb[c] + (1.0f - effectiveAlpha) * sim[c];
        if (score[c] > score[bestClass]) {
            bestClass = c;
        }
    }

    res.prototypeSim = sim[bestClass];
    if (score[bestClass] >= model->classThresholds[bestClass] &&
        sim[bestClass] >= model->classMinSim[bestClass]) {
        res.accepted = true;
        strncpy(res.predictedClass, model->classes[bestClass], sizeof(res.predictedClass) - 1);
        res.confidence = score[bestClass];
        snprintf(res.reason, sizeof(res.reason),
                 "ML:%s score=%.2f sim=%.2f tree=%.2f",
                 res.predictedClass, score[bestClass], sim[bestClass], treeProb[bestClass]);
    } else {
        res.accepted = false;
        strncpy(res.predictedClass, "Noise", sizeof(res.predictedClass) - 1);
        res.confidence = 1.0f - score[bestClass];
        snprintf(res.reason, sizeof(res.reason),
                 "ML rejected(%s): score=%.2f sim=%.2f",
                 model->classes[bestClass], score[bestClass], sim[bestClass]);
    }

    return res;
}

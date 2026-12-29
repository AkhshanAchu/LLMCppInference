#include "llm.h"

#include <algorithm>
#include <cmath>

void rope(floats& head, int pos) {
    for (int i = 0; i < 32; i++) {
        float angle = pos / pow(100000.0f, i / 32.0f);
        float a = head[i];
        float b = head[i + 32];
        head[i] = a * cos(angle) - b * sin(angle);
        head[i + 32] = a * sin(angle) + b * cos(angle);
    }
}

void softmax(floats& scores) {
    float biggest = *max_element(scores.begin(), scores.end());
    float total = 0;
    for (float& score : scores) {
        score = exp(score - biggest);
        total += score;
    }
    for (float& score : scores) {
        score /= total;
    }
}

floats attend(const floats& query, const vector<floats>& keys, const vector<floats>& values) {
    floats scores;
    for (const floats& key : keys) {
        float sum = 0;
        for (int i = 0; i < 64; i++) {
            sum += query[i] * key[i];
        }
        scores.push_back(sum / 8);
    }
    softmax(scores);

    floats result(64);
    for (size_t t = 0; t < values.size(); t++) {
        for (int i = 0; i < 64; i++) {
            result[i] += scores[t] * values[t][i];
        }
    }
    return result;
}

floats feed_forward(const floats& x, const Layer& layer) {
    floats gate = matvec(layer.gate, x);
    floats up = matvec(layer.up, x);
    for (size_t i = 0; i < up.size(); i++) {
        up[i] *= gate[i] / (1 + exp(-gate[i]));
    }
    return matvec(layer.down, up);
}

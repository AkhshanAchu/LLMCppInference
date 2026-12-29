#include "llm.h"

#include <algorithm>

int sample(floats scores, float temperature, int top_k, mt19937& rng) {
    floats best = scores;
    partial_sort(best.begin(), best.begin() + top_k, best.end(), greater<float>());
    float lowest = best[top_k - 1];

    for (float& score : scores) {
        score = score < lowest ? -1000000 : score / temperature;
    }
    softmax(scores);

    discrete_distribution<int> pick(scores.begin(), scores.end());
    return pick(rng);
}

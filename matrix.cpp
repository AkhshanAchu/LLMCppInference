#include "llm.h"

#include <cmath>

floats matvec(const floats& matrix, const floats& x) {
    int cols = x.size();
    int rows = matrix.size() / cols;
    floats result(rows);

    #pragma omp parallel for
    for (int r = 0; r < rows; r++) {
        float sum = 0;
        for (int c = 0; c < cols; c++) {
            sum += matrix[r * cols + c] * x[c];
        }
        result[r] = sum;
    }
    return result;
}

floats rmsnorm(const floats& x, const floats& weight) {
    float sum = 0;
    for (float number : x) {
        sum += number * number;
    }
    float size = sqrt(sum / x.size() + 0.00001f);

    floats result(x.size());
    for (size_t i = 0; i < x.size(); i++) {
        result[i] = x[i] / size * weight[i];
    }
    return result;
}

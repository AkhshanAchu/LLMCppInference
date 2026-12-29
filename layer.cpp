#include "llm.h"

floats add(floats a, const floats& b) {
    for (size_t i = 0; i < a.size(); i++) {
        a[i] += b[i];
    }
    return a;
}

floats run_layer(const floats& x, int pos, Layer& layer) {
    floats h = add(x, attention(rmsnorm(x, layer.input_norm), pos, layer));
    return add(h, feed_forward(rmsnorm(h, layer.post_norm), layer));
}

floats run_token(Model& model, int id, int pos) {
    auto row = model.embedding.begin() + id * 576;
    floats x(row, row + 576);
    for (Layer& layer : model.layers) {
        x = run_layer(x, pos, layer);
    }
    return x;
}

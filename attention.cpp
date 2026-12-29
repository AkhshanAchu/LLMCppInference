#include "llm.h"

floats get_head(const floats& numbers, int h) {
    return floats(numbers.begin() + h * 64, numbers.begin() + (h + 1) * 64);
}

floats attention(const floats& x, int pos, Layer& layer) {
    floats q = matvec(layer.q, x);
    floats k = matvec(layer.k, x);
    floats v = matvec(layer.v, x);

    for (int h = 0; h < 3; h++) {
        floats key = get_head(k, h);
        rope(key, pos);
        layer.keys[h].push_back(key);
        layer.values[h].push_back(get_head(v, h));
    }

    floats joined;
    for (int h = 0; h < 9; h++) {
        floats query = get_head(q, h);
        rope(query, pos);
        floats result = attend(query, layer.keys[h / 3], layer.values[h / 3]);
        joined.insert(joined.end(), result.begin(), result.end());
    }
    return matvec(layer.o, joined);
}

#pragma once

#include <map>
#include <random>
#include <string>
#include <vector>

using namespace std;
using floats = vector<float>;

struct Layer {
    floats input_norm, q, k, v, o;
    floats post_norm, gate, up, down;
    vector<floats> keys[3], values[3];
};

struct Model {
    floats embedding, final_norm;
    vector<Layer> layers;
};

Model load_model(string path);
vector<string> load_vocab(string path);
map<string, int> load_merges(string path);

vector<int> encode(string text, map<string, int>& token_ids, map<string, int>& merges);
string decode(string text);

floats matvec(const floats& matrix, const floats& x);
floats rmsnorm(const floats& x, const floats& weight);

void rope(floats& head, int pos);
void softmax(floats& scores);
floats attend(const floats& query, const vector<floats>& keys, const vector<floats>& values);
floats feed_forward(const floats& x, const Layer& layer);

floats attention(const floats& x, int pos, Layer& layer);
floats run_layer(const floats& x, int pos, Layer& layer);
floats run_token(Model& model, int id, int pos);

int sample(floats scores, float temperature, int top_k, mt19937& rng);

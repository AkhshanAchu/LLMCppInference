#include "llm.h"

#include <iostream>

int main() {
    float temperature = 0.8;
    int top_k = 40;
    int max_tokens = 500;

    string folder = "models/SmolLM2-135M/";
    Model model = load_model(folder + "model.safetensors");
    vector<string> vocab = load_vocab(folder + "vocab.json");
    map<string, int> merges = load_merges(folder + "merges.txt");

    map<string, int> token_ids;
    for (int id = 0; id < 49152; id++) {
        token_ids[vocab[id]] = id;
    }

    string text;
    cout << "Prompt: ";
    getline(cin, text);
    if (text.empty()) return 0;

    floats x;
    int pos = 0;
    for (int id : encode(text, token_ids, merges)) {
        x = run_token(model, id, pos);
        pos++;
    }

    cout << "\n" << text;
    mt19937 rng(random_device{}());

    for (int i = 0; i < max_tokens; i++) {
        floats scores = matvec(model.embedding, rmsnorm(x, model.final_norm));
        int next = sample(scores, temperature, top_k, rng);
        if (next == 0) break;

        cout << decode(vocab[next]) << flush;
        x = run_token(model, next, pos);
        pos++;
    }
    cout << "\n";
}

#include "llm.h"

#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>

floats load_tensor(ifstream& file, const string& header, string name) {
    size_t at = header.find("\"" + name + ".weight\"");
    at = header.find("[", header.find("data_offsets", at)) + 1;
    size_t begin = stoull(header.substr(at, 20));
    at = header.find(",", at) + 1;
    size_t end = stoull(header.substr(at, 20));

    vector<uint16_t> raw((end - begin) / 2);
    file.seekg(8 + header.size() + begin);
    file.read((char*)raw.data(), end - begin);

    floats numbers;
    for (uint32_t bits : raw) {
        numbers.push_back(bit_cast<float>(bits << 16));
    }
    return numbers;
}

Model load_model(string path) {
    ifstream file(path, ios::binary);
    if (!file) {
        cout << "Cannot find " << path << "\n";
        exit(1);
    }

    uint64_t size;
    file.read((char*)&size, 8);
    string header(size, ' ');
    file.read(header.data(), size);

    Model model;
    model.embedding = load_tensor(file, header, "model.embed_tokens");
    model.final_norm = load_tensor(file, header, "model.norm");

    for (int i = 0; i < 30; i++) {
        string name = "model.layers." + to_string(i) + ".";
        Layer layer;
        layer.input_norm = load_tensor(file, header, name + "input_layernorm");
        layer.q = load_tensor(file, header, name + "self_attn.q_proj");
        layer.k = load_tensor(file, header, name + "self_attn.k_proj");
        layer.v = load_tensor(file, header, name + "self_attn.v_proj");
        layer.o = load_tensor(file, header, name + "self_attn.o_proj");
        layer.post_norm = load_tensor(file, header, name + "post_attention_layernorm");
        layer.gate = load_tensor(file, header, name + "mlp.gate_proj");
        layer.up = load_tensor(file, header, name + "mlp.up_proj");
        layer.down = load_tensor(file, header, name + "mlp.down_proj");
        model.layers.push_back(layer);
    }
    return model;
}

vector<string> load_vocab(string path) {
    ifstream file(path, ios::binary);
    stringstream buffer;
    buffer << file.rdbuf();
    string text = buffer.str();

    vector<string> vocab(49152);
    size_t pos = 0;

    while ((pos = text.find('"', pos)) != string::npos) {
        pos++;
        string token;
        while (text[pos] != '"') {
            if (text[pos] == '\\') pos++;
            token += text[pos];
            pos++;
        }
        pos += 2;
        int id = stoi(text.substr(pos, 10));
        vocab[id] = token;
    }
    return vocab;
}

map<string, int> load_merges(string path) {
    ifstream file(path);
    map<string, int> merges;
    string line;
    int number = 0;

    while (getline(file, line)) {
        merges[line] = number;
        number++;
    }
    return merges;
}

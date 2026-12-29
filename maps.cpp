#include "llm.h"

#include <regex>

vector<string> split_words(string text) {
    regex rule("'s|'t|'re|'ve|'m|'ll|'d|[0-9]| ?[a-zA-Z]+| ?[^ a-zA-Z0-9]+| +(?![^ 0-9])| +");
    vector<string> words;
    for (sregex_iterator word(text.begin(), text.end(), rule), end; word != end; word++) {
        words.push_back(word->str());
    }
    return words;
}

vector<string> bpe(string word, map<string, int>& merges) {
    vector<string> pieces;
    for (char c : word) {
        pieces.push_back(c == ' ' ? "Ġ" : string(1, c));
    }

    while (true) {
        int best = -1;
        int best_number = 1000000;

        for (int i = 0; i + 1 < (int)pieces.size(); i++) {
            auto found = merges.find(pieces[i] + " " + pieces[i + 1]);
            if (found != merges.end() && found->second < best_number) {
                best = i;
                best_number = found->second;
            }
        }

        if (best == -1) return pieces;

        pieces[best] += pieces[best + 1];
        pieces.erase(pieces.begin() + best + 1);
    }
}

vector<int> encode(string text, map<string, int>& token_ids, map<string, int>& merges) {
    vector<int> ids;
    for (string word : split_words(text)) {
        for (string piece : bpe(word, merges)) {
            ids.push_back(token_ids[piece]);
        }
    }
    return ids;
}

string decode(string text) {
    size_t pos;
    while ((pos = text.find("Ġ")) != string::npos) text.replace(pos, 2, " ");
    while ((pos = text.find("Ċ")) != string::npos) text.replace(pos, 2, "\n");
    return text;
}

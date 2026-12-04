// Qualification-only driver of the pinned public llama.cpp C API.
// No tokenizer algorithm is implemented here. Inputs and outputs are JSON lines.
#include "llama.h"
#include "nlohmann/json.hpp"
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
using json = nlohmann::ordered_json;
int main(int argc, char ** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: tokenizer-reference MODEL.gguf");
        auto params = llama_model_default_params();
        params.vocab_only = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], params), llama_model_free);
        if (!model) throw std::runtime_error("vocabulary load failed");
        const auto * vocab = llama_model_get_vocab(model.get());
        std::string line;
        while (std::getline(std::cin, line)) {
            const auto request = json::parse(line);
            if (request.value("vocab", false)) {
                auto definitions = json::array();
                for (int id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
                    const auto attr = llama_vocab_get_attr(vocab, id);
                    int kind = attr == (LLAMA_TOKEN_ATTR_NORMAL | LLAMA_TOKEN_ATTR_CONTROL) ? 7 : attr == LLAMA_TOKEN_ATTR_NORMAL ? 1 : attr == LLAMA_TOKEN_ATTR_UNKNOWN ? 2 : attr == LLAMA_TOKEN_ATTR_CONTROL ? 3 : attr == LLAMA_TOKEN_ATTR_BYTE ? 6 : attr == LLAMA_TOKEN_ATTR_USER_DEFINED ? 4 : attr == LLAMA_TOKEN_ATTR_UNUSED ? 5 : -1;
                    if (kind == -1) throw std::runtime_error("unsupported fixture token attributes");
                    definitions.push_back({{"piece", llama_vocab_get_text(vocab, id)}, {"score", llama_vocab_get_score(vocab, id)}, {"kind", kind}});
                }
                std::cout << json{{"tokens", definitions}}.dump() << '\n';
                continue;
            }
            const auto text = request.value("text", std::string());
            if (text.size() > 65536) throw std::runtime_error("fixture input too large");
            std::vector<llama_token> tokens;
            int n;
            if (request.contains("ids")) {
                tokens = request.at("ids").get<std::vector<llama_token>>();
                for (auto id : tokens) if (id < 0 || id >= llama_vocab_n_tokens(vocab)) throw std::runtime_error("invalid fixture ID");
            } else {
                tokens.resize(text.size() * 3 + 16);
                n = llama_tokenize(vocab, text.data(), (int)text.size(), tokens.data(), (int)tokens.size(), false, request.value("parse_special", false));
                if (n < 0) throw std::runtime_error("reference encode failed");
                tokens.resize(n);
            }
            if (request.value("add_bos", false)) tokens.insert(tokens.begin(), llama_vocab_bos(vocab));
            if (request.value("add_eos", false)) tokens.push_back(llama_vocab_eos(vocab));
            const bool skip = request.value("skip_special", false);
            std::vector<uint8_t> decoded(3 * text.size() + 1024);
            n = llama_detokenize(vocab, tokens.data(), (int)tokens.size(), (char *)decoded.data(), (int)decoded.size(), false, !skip);
            if (n < 0) { decoded.resize(-n); n = llama_detokenize(vocab, tokens.data(), (int)tokens.size(), (char *)decoded.data(), (int)decoded.size(), false, !skip); }
            if (n < 0) throw std::runtime_error("reference decode failed");
            decoded.resize(n);
            std::vector<uint8_t> rendered;
            for (const auto id : tokens) {
                std::vector<char> piece(128);
                int size = llama_token_to_piece(vocab, id, piece.data(), (int)piece.size(), 0, !skip);
                if (size < 0) { piece.resize(-size); size = llama_token_to_piece(vocab, id, piece.data(), (int)piece.size(), 0, !skip); }
                if (size < 0) throw std::runtime_error("reference piece failed");
                rendered.insert(rendered.end(), piece.begin(), piece.begin() + size);
            }
            std::cout << json{{"tokens", tokens}, {"decoded_bytes", decoded}, {"rendered_bytes", rendered}}.dump() << '\n';
        }
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}

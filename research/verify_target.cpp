// Component diagnostic using known token prefixes to isolate batch verifier math.
// This measures target evaluation capacity, not autonomous generation throughput.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <vector>
#ifdef HYPERDRIVE_LOGIT_SHA256
#include <iomanip>
#include <memory>
#include <openssl/evp.h>
#include <sstream>
#endif
namespace fs = std::filesystem;
struct Score {
    int token;
    float margin;
};
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model)
        return 3;
    auto params = llama_context_default_params();
    params.n_ctx = 32768;
    params.n_batch = 1024;
    params.n_ubatch = 512;
    params.n_threads = std::stoi(argv[3]);
    params.n_threads_batch = params.n_threads * 2;
    params.type_k = params.type_v = GGML_TYPE_Q8_0;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.n_rs_seq = 64;
    auto *ctx = llama_init_from_model(model, params);
    if (!ctx)
        return 4;
    auto *vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);
    auto b = llama_batch_init(1024, 0, 1);
    for (auto name : {"prose", "code", "reasoning", "edit"}) {
        fs::path dir = argv[2];
        std::ifstream prompt_file(dir / (std::string(name) + ".prompt"));
        std::string prompt((std::istreambuf_iterator<char>(prompt_file)), {});
        std::vector<llama_token> prefix(prompt.size() + 16);
        int n = llama_tokenize(vocab, prompt.data(), prompt.size(), prefix.data(), prefix.size(),
                               true, false);
        prefix.resize(n);
        std::ifstream tokfile(dir / (std::string(name) + ".tokens"));
        std::vector<llama_token> seq;
        int token;
        while (tokfile >> token)
            seq.push_back(token);
        if (seq.empty())
            return 5;
        auto decode = [&](const std::vector<llama_token> &tokens, int offset, int count, int pos,
                          bool all) {
            b.n_tokens = count;
            for (int i = 0; i < count; ++i) {
                b.token[i] = tokens[offset + i];
                b.pos[i] = pos + i;
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = 0;
                b.logits[i] = all || i == count - 1;
            }
            if (llama_decode(ctx, b) != 0)
                throw std::runtime_error("decode failed");
        };
        std::vector<Score> baseline;
        std::vector<float> reference_logits(seq.size() * size_t(nv));
        for (int group : {1, 2, 4, 8, 16, 32, 64}) {
            llama_set_exact_verification(ctx, false);
            llama_memory_clear(llama_get_memory(ctx), true);
            decode(prefix, 0, n, 0, false);
            std::vector<Score> result;
#ifdef HYPERDRIVE_LOGIT_SHA256
            std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> digest(EVP_MD_CTX_new(), EVP_MD_CTX_free);
            if (!digest || EVP_DigestInit_ex(digest.get(), EVP_sha256(), nullptr) != 1)
                throw std::runtime_error("logit digest initialization failed");
#endif
            double took = 0;
            float max_logit_error = 0;
            size_t different_logits = 0;
            for (int offset = 0; offset < int(seq.size()); offset += group) {
                int count = std::min(group, int(seq.size()) - offset);
                llama_set_exact_verification(ctx,
                                             count > 1 && std::getenv("HYPERDRIVE_EXACT_VERIFY"));
                auto start = std::chrono::steady_clock::now();
                decode(seq, offset, count, n + offset, true);
                llama_synchronize(ctx);
                took +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                for (int i = 0; i < count; ++i) {
                    auto *logits = llama_get_logits_ith(ctx, i);
#ifdef HYPERDRIVE_LOGIT_SHA256
                    if (EVP_DigestUpdate(digest.get(), logits, nv * sizeof(float)) != 1)
                        throw std::runtime_error("logit digest update failed");
#endif
                    float *reference = reference_logits.data() + size_t(offset + i) * nv;
                    if (group == 1) {
                        std::copy(logits, logits + nv, reference);
                    } else {
                        for (int j = 0; j < nv; ++j) {
                            different_logits += logits[j] != reference[j];
                            if (std::isfinite(logits[j]) && std::isfinite(reference[j])) {
                                max_logit_error =
                                    std::max(max_logit_error, std::abs(logits[j] - reference[j]));
                            }
                        }
                    }
                    int best = 0;
                    float a = -INFINITY, c = -INFINITY;
                    for (int j = 0; j < nv; ++j) {
                        float v = logits[j];
                        if (v > a) {
                            c = a;
                            a = v;
                            best = j;
                        } else if (v > c)
                            c = v;
                    }
                    result.push_back({best, a - c});
                }
            }
            if (group == 1)
                baseline = result;
            int mismatches = 0;
            float maxmargin = 0;
            int first = -1;
            for (size_t i = 0; i < result.size(); ++i)
                if (result[i].token != baseline[i].token) {
                    if (first < 0)
                        first = i;
                    ++mismatches;
                    maxmargin = std::max(maxmargin, baseline[i].margin);
                }
            std::cout << "{\"prompt\":\"" << name << "\",\"batch\":" << group
                      << ",\"evaluated_tokens\":" << result.size()
                      << ",\"evaluation_seconds\":" << took
                      << ",\"target_evaluation_tps\":" << result.size() / took
                      << ",\"argmax_mismatches\":" << mismatches << ",\"first_mismatch\":" << first
                      << ",\"max_reference_margin\":" << maxmargin
                      << ",\"different_logits\":" << different_logits
                      << ",\"max_logit_error\":" << max_logit_error;
#ifdef HYPERDRIVE_LOGIT_SHA256
            unsigned char hash[EVP_MAX_MD_SIZE];
            unsigned int hash_size = 0;
            if (EVP_DigestFinal_ex(digest.get(), hash, &hash_size) != 1)
                throw std::runtime_error("logit digest finalization failed");
            std::ostringstream hex;
            for (unsigned int i = 0; i < hash_size; ++i)
                hex << std::setw(2) << std::setfill('0') << std::hex << int(hash[i]);
            std::cout << ",\"logit_sha256\":\"" << hex.str() << "\"";
#endif
            std::cout << "}" << std::endl;
        }
    }
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}

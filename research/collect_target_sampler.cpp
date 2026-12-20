// Collect exact top-20 target logits for frozen proposal alignment trajectories.
// The frozen token sequences and next-token labels come from the MTP
// feature manifest. The full target remains unchanged.
#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct trace_row {
    int32_t token;
    int32_t next;
    float margin;
};
static_assert(sizeof(trace_row) == 12);
struct ranked_token { int32_t id; float logit; };
static_assert(sizeof(ranked_token) == 8);
constexpr int top_k = 20;

static std::array<ranked_token, top_k> top_logits(const float * logits, int vocab) {
    std::array<ranked_token, top_k> result;
    for (auto & token : result) token = {-1, -std::numeric_limits<float>::infinity()};
    for (int id = 0; id < vocab; ++id) {
        const float score = logits[id];
        if (score <= result.back().logit) continue;
        int i = top_k - 1;
        while (i > 0 && score > result[i - 1].logit) {
            result[i] = result[i - 1];
            --i;
        }
        result[i] = {id, score};
    }
    return result;
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::cerr << "Usage: collect_target_sampler TARGET MANIFEST OUTPUT THREADS\n";
        return 2;
    }

    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) {
        return 3;
    }

    auto context_params = llama_context_default_params();
    context_params.n_ctx = 512;
    context_params.n_batch = context_params.n_ubatch = 128;
    context_params.n_threads = std::stoi(argv[4]);
    context_params.n_threads_batch = context_params.n_threads;
    context_params.type_k = context_params.type_v = GGML_TYPE_Q8_0;
    context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * context = llama_init_from_model(model, context_params);
    if (!context) {
        return 4;
    }

    llama_set_embeddings_nextn(context, true, false);
    auto * vocab = llama_model_get_vocab(model);
    const int vocabulary = llama_vocab_n_tokens(vocab);
    auto batch = llama_batch_init(128, 0, 1);
    std::ifstream manifest(argv[2]);
    if (!manifest) {
        return 5;
    }
    fs::create_directories(argv[3]);

    std::string line;
    while (std::getline(manifest, line)) {
        const auto separator = line.find('\t');
        if (separator == std::string::npos) {
            return 5;
        }
        const fs::path trace = line.substr(0, separator);
        const fs::path text_path = line.substr(separator + 1);
        const fs::path destination = fs::path(argv[3]) / trace.filename();
        if (fs::exists(destination)) {
            continue;
        }

        std::ifstream input(trace, std::ios::binary);
        int32_t header[4];
        input.read(reinterpret_cast<char *>(header), sizeof(header));
        if (!input || header[0] < 1 || header[0] + 1 > 512 || header[3] != sizeof(trace_row)) {
            return 6;
        }
        const int n = header[0];
        std::vector<trace_row> labels(n);
        input.read(reinterpret_cast<char *>(labels.data()), n * sizeof(trace_row));
        if (!input) {
            return 7;
        }

        std::ifstream text_file(text_path);
        if (!text_file) {
            return 8;
        }
        const std::string text((std::istreambuf_iterator<char>(text_file)), {});
        std::vector<llama_token> initial(text.size() + 32);
        const int first_count = llama_tokenize(vocab, text.data(), text.size(),
                initial.data(), initial.size(), true, false);
        if (first_count < 1) {
            return 8;
        }
        std::vector<llama_token> sequence;
        sequence.reserve(n + 1);
        sequence.push_back(initial[0]);
        for (const auto & label : labels) {
            sequence.push_back(label.token);
        }

        const int prompt_count = std::min(first_count, 256);
        if (prompt_count > n + 1 || !std::equal(initial.begin(), initial.begin() + prompt_count, sequence.begin())) {
            std::cerr << "Frozen prompt sequence mismatch: " << trace << std::endl;
            return 13;
        }
        llama_memory_clear(llama_get_memory(context), true);
        std::vector<std::array<ranked_token, top_k>> features(n);
        for (int start = 0; start <= n;) {
            // Reproduce the original teacher's prompt microbatches and its
            // single-token autoregressive trajectory, including graph mode.
            const int count = start < prompt_count ? std::min(128, prompt_count - start) : 1;
            batch.n_tokens = count;
            for (int i = 0; i < count; ++i) {
                batch.token[i] = sequence[start + i];
                batch.pos[i] = start + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = true;
            }
            if (llama_decode(context, batch) != 0) {
                return 9;
            }
            for (int i = 0; i < count; ++i) {
                const int position = start + i;
                if (position == 0) continue;
                const float * logits = llama_get_logits_ith(context, i);
                if (!logits) return 10;
                auto ranked = top_logits(logits, vocabulary);
                if (ranked[0].id != labels[position - 1].next) {
                    std::cerr << trace << " target argmax mismatch at " << position << ": " << ranked[0].id << " vs " << labels[position - 1].next << std::endl;
                    return 12;
                }
                features[position - 1] = ranked;
            }
            start += count;
        }

        auto partial = destination;
        partial += ".partial";
        std::ofstream output(partial, std::ios::binary);
        const int32_t info[] = {n, top_k, vocabulary, sizeof(trace_row)};
        output.write(reinterpret_cast<const char *>(info), sizeof(info));
        output.write(reinterpret_cast<const char *>(labels.data()), n * sizeof(trace_row));
        output.write(reinterpret_cast<const char *>(features.data()), features.size() * sizeof(features[0]));
        output.close();
        if (!output) {
            return 11;
        }
        fs::rename(partial, destination);
        std::cout << trace.filename() << " rows=" << n << " exact_top_k=" << top_k << std::endl;
    }

    llama_batch_free(batch);
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
}

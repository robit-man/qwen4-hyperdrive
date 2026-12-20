// Collect target-only hidden states for a compact proposal model.
// The frozen token sequences and next-token labels come from the MTP
// feature manifest. The full target remains unchanged.
#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct trace_row {
    int32_t token;
    int32_t next;
    float margin;
};
static_assert(sizeof(trace_row) == 12);

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::cerr << "Usage: collect_target_hidden TARGET MANIFEST OUTPUT THREADS\n";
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
    const int width = llama_model_n_embd_nextn(model);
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
            return 12;
        }
        llama_memory_clear(llama_get_memory(context), true);
        std::vector<ggml_fp16_t> features(size_t(n + 1) * width);
        for (int start = 0; start <= n;) {
            // Match the teacher's original prefill graph and its one-token
            // continuation. A different prefill graph can change logits.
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
                const float * hidden = llama_get_embeddings_nextn_ith(context, i);
                if (!hidden) {
                    return 10;
                }
                const int position = start + i;
                if (position > 0) {
                    const float * logits = llama_get_logits_ith(context, i);
                    if (!logits) return 10;
                    const int best = std::max_element(logits, logits + vocabulary) - logits;
                    if (best != labels[position - 1].next) {
                        std::cerr << trace << " target argmax mismatch at " << position << std::endl;
                        return 13;
                    }
                }
                ggml_fp32_to_fp16_row(hidden, features.data() + size_t(position) * width, width);
            }
            start += count;
        }

        auto partial = destination;
        partial += ".partial";
        std::ofstream output(partial, std::ios::binary);
        const int32_t info[] = {n, width, 1, sizeof(trace_row)};
        output.write(reinterpret_cast<const char *>(info), sizeof(info));
        output.write(reinterpret_cast<const char *>(labels.data()), n * sizeof(trace_row));
        output.write(reinterpret_cast<const char *>(features.data()), features.size() * sizeof(ggml_fp16_t));
        output.close();
        if (!output) {
            return 11;
        }
        fs::rename(partial, destination);
        std::cout << trace.filename() << " rows=" << n << " target_hidden=" << width << std::endl;
    }

    llama_batch_free(batch);
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
}

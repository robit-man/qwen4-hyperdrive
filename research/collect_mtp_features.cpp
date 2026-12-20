// Capture detached MTP head features and frozen target next-token labels.
#include "llama.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

namespace fs = std::filesystem;

struct Row {
    int32_t token;
    int32_t next;
    float margin;
};
static_assert(sizeof(Row) == 12);

int main(int argc, char **argv) {
    // target.gguf mtp.gguf corpus-directory feature-directory threads
    if (argc != 6) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto *target = llama_model_load_from_file(argv[1], mp);
    if (!target) return 3;
    mp.load_mtp = true;
    auto *draft = llama_model_load_from_file(argv[2], mp);
    if (!draft) return 4;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = std::stoi(argv[5]);
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto *ctx = llama_init_from_model(target, cp);
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    auto *dc = llama_init_from_model(draft, cp);
    if (!ctx || !dc) return 5;
    llama_set_embeddings_nextn(ctx, true, false);
    llama_set_embeddings_nextn(dc, true, true);
    const int hwidth = llama_model_n_embd_nextn(target);
    const int width = llama_model_n_embd_out(draft);
    auto *vocab = llama_model_get_vocab(target);
    const int nv = llama_vocab_n_tokens(vocab);
    auto batch = llama_batch_init(128, 0, 1);
    auto db = llama_batch_ext_init(dc);
    std::vector<fs::path> files;
    for (const auto &file : fs::directory_iterator(argv[3])) {
        if (file.is_regular_file()) files.push_back(file.path());
    }
    std::sort(files.begin(), files.end());
    for (const auto &file : files) {
        auto dest = fs::path(argv[4]) / (file.filename().string() + ".bin");
        if (fs::exists(dest)) continue;
        std::ifstream in(file);
        std::string text((std::istreambuf_iterator<char>(in)), {});
        std::vector<llama_token> tokens(text.size() + 32);
        int n = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, false);
        if (n < 1) continue;
        n = std::min(n, 256);
        tokens.resize(n);
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_memory_clear(llama_get_memory(dc), true);
        std::vector<Row> rows;
        std::vector<float> hidden;
        auto target_decode = [&](int start, int count) {
            batch.n_tokens = count;
            for (int i = 0; i < count; ++i) {
                batch.token[i] = tokens[start+i];
                batch.pos[i] = start+i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = true;
            }
            if (llama_decode(ctx, batch) != 0) throw std::runtime_error("target decode failed");
            for (int i = 0; i < count; ++i) {
                const float *logits = llama_get_logits_ith(ctx, i);
                const float *h = llama_get_embeddings_nextn_ith(ctx, i);
                if (!h || !logits) throw std::runtime_error("target outputs missing");
                int best = 0;
                float first = -INFINITY, second = -INFINITY;
                for (int j = 0; j < nv; ++j) {
                    const float x = logits[j];
                    if (x > first) {
                        second = first;
                        first = x;
                        best = j;
                    } else if (x > second) {
                        second = x;
                    }
                }
                rows.push_back({tokens[start+i], best, first-second});
                hidden.insert(hidden.end(), h, h+hwidth);
            }
        };
        for (int start = 0; start < n; start += 128) target_decode(start, std::min(128, n-start));
        // These files contain independent generation prompts. Continue them
        // with the same frozen target to obtain its actual generation history.
        if (file.filename().string().find("onpolicy-") == 0) {
            for (int i = 0; i < 112; ++i) {
                const int t = rows.back().next;
                if (llama_vocab_is_eog(vocab, t)) break;
                tokens.push_back(t);
                target_decode(tokens.size()-1, 1);
            }
        }
        if (tokens.size() < 3) continue;
        std::vector<float> zero(hwidth, 0);
        std::vector<ggml_fp16_t> features;
        std::vector<Row> labels;
        for (int start = 0; start < int(tokens.size()); start += 128) {
            const int count = std::min(128, int(tokens.size())-start);
            llama_batch_ext_clear(db);
            for (int i = 0; i < count; ++i) {
                const int at = start+i;
                const int idx = llama_batch_ext_add_token(db, 0, tokens[at]);
                if (idx < 0) throw std::runtime_error("draft batch add failed");
                llama_pos pos = at;
                llama_batch_ext_set_pos(db, idx, &pos);
                llama_batch_ext_set_output_embd(db, idx, true);
                llama_batch_ext_set_embd_state(db, idx, {
                    at ? hidden.data()+size_t(at-1)*hwidth : zero.data(), 1, size_t(hwidth)});
            }
            if (llama_process(dc, LLAMA_PROCESS_TYPE_DECODE, db) != 0) {
                throw std::runtime_error("draft process failed");
            }
            for (int i = 0; i < count; ++i) {
                const int at = start+i;
                if (!at) continue;
                const float *h = llama_get_embeddings_ith(dc, i);
                if (!h) throw std::runtime_error("MTP head feature missing");
                const size_t old = features.size();
                features.resize(old+width);
                ggml_fp32_to_fp16_row(h, features.data()+old, width);
                labels.push_back(rows[at]);
            }
        }
        auto temporary = dest;
        temporary += ".part";
        std::ofstream out(temporary, std::ios::binary);
        const int32_t header[] = {int32_t(labels.size()), width, 1, 12};
        out.write(reinterpret_cast<const char *>(header), sizeof(header));
        out.write(reinterpret_cast<const char *>(labels.data()), labels.size()*sizeof(Row));
        out.write(reinterpret_cast<const char *>(features.data()), features.size()*sizeof(ggml_fp16_t));
        out.close();
        if (!out) throw std::runtime_error("failed to write feature trace");
        fs::rename(temporary, dest);
        std::cout << file.filename() << " rows=" << labels.size() << std::endl;
    }
    llama_batch_ext_free(db);
    llama_batch_free(batch);
    llama_free(dc);
    llama_free(ctx);
    llama_model_free(draft);
    llama_model_free(target);
    llama_backend_free();
}

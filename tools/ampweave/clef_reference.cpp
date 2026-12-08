// Build against the reference llama.cpp, then pipe selected activations to the native probe.
#include "llama.h"
#include "llama-ext.h"
#include "ggml-backend.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr size_t tokens = 96;
static constexpr std::array<int, 4> positions{0, 16, 63, 95};

struct Trace {
    uint32_t width;
    std::vector<std::vector<float>> frames;
    bool invalid = false;
    bool force_causal = false;
    bool scores = false;
    bool emit_hidden = false;
    std::vector<float> hidden;
    size_t rows = tokens;
    unsigned attention_ops = 0;
    unsigned already_causal = 0;
};

static void discard(enum ggml_log_level, const char *, void *) {}

static bool read_row(ggml_tensor * t, size_t row, size_t width, float * out) {
    const size_t offset = row * t->nb[1];
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out, offset, width * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> half(width);
        ggml_backend_tensor_get(t, half.data(), offset, width * sizeof(half[0]));
        ggml_fp16_to_fp32_row(half.data(), out, width);
    } else if (t->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> half(width);
        ggml_backend_tensor_get(t, half.data(), offset, width * sizeof(half[0]));
        ggml_bf16_to_fp32_row(half.data(), out, width);
    } else {
        return false;
    }
    return true;
}

static bool observe(ggml_tensor * tensor, bool ask, void * user) {
    auto & trace = *static_cast<Trace *>(user);
    // The reference encoder can omit the mask while leaving the graph
    // noncausal. Run a separate control with the intended trunk mask.
    if (ask && tensor->op == GGML_OP_FLASH_ATTN_EXT && !tensor->src[3] &&
        tensor->src[0]->ne[1] == trace.rows && tensor->src[1]->ne[1] == trace.rows) {
        ++trace.attention_ops;
        trace.already_causal += ggml_flash_attn_ext_get_causal(tensor);
        if (trace.force_causal) ggml_flash_attn_ext_set_causal(tensor, true);
    }
    const char * name = ggml_get_name(tensor);
    if (trace.scores) {
        if (!trace.emit_hidden || std::strcmp(name, "result_norm")) return !ask;
        if (ask) return true;
        if (tensor->ne[0] != trace.width || tensor->ne[1] != trace.rows ||
            tensor->nb[0] != ggml_element_size(tensor)) {
            trace.invalid = true;
            return true;
        }
        trace.hidden.resize(trace.rows * trace.width);
        for (size_t i = 0; i < trace.rows; ++i) {
            if (!read_row(tensor, i, trace.width, trace.hidden.data() + i * trace.width)) {
                trace.invalid = true;
                break;
            }
        }
        return true;
    }
    size_t stage;
    if (std::strcmp(name, "result_norm") == 0) {
        stage = trace.frames.size() - 1;
    } else if (std::strncmp(name, "l_out-", 6) == 0) {
        char * end = nullptr;
        auto number = std::strtoul(name + 6, &end, 10);
        if (*end || number >= trace.frames.size() - 1) return !ask;
        stage = number;
    } else {
        return !ask;
    }
    if (ask) return true;
    if (tensor->ne[0] != trace.width || tensor->ne[1] != tokens ||
        tensor->nb[0] != ggml_element_size(tensor)) {
        trace.invalid = true;
        return true;
    }
    auto & values = trace.frames[stage];
    values.resize(trace.width * positions.size());
    for (size_t i = 0; i < positions.size(); ++i) {
        float * out = values.data() + i * trace.width;
        if (!read_row(tensor, positions[i], trace.width, out)) {
            trace.invalid = true;
        }
    }
    return true;
}

static int score_panel(llama_context * ctx, Trace & trace) {
    uint32_t cases;
    if (std::fread(&cases, sizeof(cases), 1, stdin) != 1 || !cases || cases > 64) return 10;
    auto * batch = llama_batch_ext_init(ctx);
    int status = 0;
    for (uint32_t c = 0; c < cases && !status; c++) {
        uint32_t dims[2];
        if (std::fread(dims, sizeof(dims[0]), 2, stdin) != 2 ||
            !dims[0] || dims[0] > 4096 || !dims[1] || dims[1] > dims[0]) {
            status = 11;
            break;
        }
        trace.rows = dims[0];
        trace.hidden.clear();
        llama_batch_ext_clear(batch);
        for (uint32_t i = 0; i < dims[0]; i++) {
            uint32_t row[2];
            if (std::fread(row, sizeof(row[0]), 2, stdin) != 2 || row[1] > LLAMA_DECISION_ORDER_OPTION) {
                status = 12;
                break;
            }
            int32_t idx = llama_batch_ext_add_token(batch, 0, row[0]);
            llama_pos pos = i;
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
                !llama_batch_ext_set_output_embd(batch, idx, true) ||
                !llama_batch_ext_set_decision_order(batch, idx, static_cast<llama_decision_order>(row[1]))) {
                status = 13;
                break;
            }
        }
        if (status) break;
        const unsigned before = trace.attention_ops;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch) != 0 || trace.attention_ops == before) {
            status = 14;
            break;
        }
        for (uint32_t i = 0; i < dims[1]; ++i) {
            const float * result = llama_get_embeddings_ith(ctx, i);
            if (!result || !std::isfinite(*result) || std::fwrite(result, sizeof(*result), 1, stdout) != 1) {
                status = 15;
                break;
            }
        }
        if (!status && trace.emit_hidden &&
            (trace.invalid || trace.hidden.size() != trace.rows * trace.width ||
             std::fwrite(trace.hidden.data(), sizeof(float), trace.hidden.size(), stdout) != trace.hidden.size())) {
            status = 16;
        }
    }
    llama_batch_ext_free(batch);
    return status;
}

int main(int argc, char ** argv) {
    const bool emit_hidden = argc == 4 && std::strcmp(argv[3], "--scores-hidden") == 0;
    const bool scores = emit_hidden || (argc == 4 && std::strcmp(argv[3], "--scores") == 0);
    if (argc != 3 && !scores && (argc != 4 || std::strcmp(argv[3], "--causal") != 0)) return 2;
    llama_log_set(discard, nullptr);
    ggml_backend_load_all_from_path(argv[2]);
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 999;
    model_params.split_mode = LLAMA_SPLIT_MODE_LAYER;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (model == nullptr) return 3;

    const uint32_t width = llama_model_n_embd(model);
    const uint32_t frames = llama_model_n_layer(model) + 1;
    Trace trace{width, std::vector<std::vector<float>>(frames)};
    trace.force_causal = argc == 4;
    trace.scores = scores;
    trace.emit_hidden = emit_hidden;
    auto context_params = llama_context_default_params();
    context_params.n_ctx = scores ? 4096 : 1024;
    context_params.n_batch = context_params.n_ubatch = scores ? 4096 : tokens;
    context_params.n_threads = context_params.n_threads_batch = 4;
    context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    context_params.type_k = context_params.type_v = GGML_TYPE_Q8_0;
    context_params.embeddings = true;
    context_params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    context_params.cb_eval = observe;
    context_params.cb_eval_user_data = &trace;
    llama_context * ctx = llama_init_from_model(model, context_params);
    if (ctx == nullptr) return 4;
    std::array<llama_token, tokens> ids{};
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = 100 + 53 * i % 971;
    const int status = scores ? score_panel(ctx, trace)
                              : llama_encode(ctx, llama_batch_get_one(ids.data(), ids.size()));
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    if (status != 0) return scores ? status : 5;
    if (trace.invalid) return 6;
    if (trace.force_causal && trace.attention_ops == 0) return 9;
    std::fprintf(stderr, "attention_ops=%u already_causal=%u force_causal=%d\n",
        trace.attention_ops, trace.already_causal, trace.force_causal);
    if (scores) return 0;
    for (const auto & frame : trace.frames) if (frame.size() != width * positions.size()) return 7;
    const uint32_t header[] = {width, frames};
    if (std::fwrite(header, sizeof(header[0]), 2, stdout) != 2) return 8;
    for (const auto & frame : trace.frames) {
        if (std::fwrite(frame.data(), sizeof(float), frame.size(), stdout) != frame.size()) return 8;
    }
    return 0;
}

// Lightweight C ABI bridge exposing llama.cpp's native GBNF grammar sampler
// (`vocab_only = true`, 0 VRAM) to PyTorch HTTP servers (`lumen_hf_server.py`,
// `moe_upcycle.py`).
//
// Build on Linux against a compiled llama.cpp tree:
//   g++ -O3 -shared -fPIC -std=c++17 lumen/lumen_gbnf_bridge.cpp \
//     -I/content/workspace/llama.cpp/include \
//     -I/content/workspace/llama.cpp/ggml/include \
//     -L/content/workspace/llama.cpp/build/bin \
//     -Wl,-rpath,/content/workspace/llama.cpp/build/bin \
//     -lllama -o /content/workspace/llama.cpp/build/bin/liblumen_gbnf.so

#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct LumenVocabHandle {
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    int32_t n_vocab = 0;
};

struct LumenGrammarHandle {
    llama_sampler * sampler = nullptr;
    int32_t n_vocab = 0;
    std::vector<llama_token_data> buf;
};

extern "C" {

void * lumen_gbnf_open_vocab(const char * gguf_path) {
    if (!gguf_path || !gguf_path[0]) {
        return nullptr;
    }
    static bool backend_ready = false;
    if (!backend_ready) {
        llama_backend_init();
        backend_ready = true;
    }
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(gguf_path, mparams);
    if (!model) {
        return nullptr;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!vocab) {
        llama_model_free(model);
        return nullptr;
    }
    auto * h = new LumenVocabHandle();
    h->model = model;
    h->vocab = vocab;
    h->n_vocab = llama_vocab_n_tokens(vocab);
    return static_cast<void *>(h);
}

void lumen_gbnf_close_vocab(void * vh) {
    if (!vh) return;
    auto * h = static_cast<LumenVocabHandle *>(vh);
    if (h->model) {
        llama_model_free(h->model);
    }
    delete h;
}

int32_t lumen_gbnf_n_tokens(void * vh) {
    if (!vh) return 0;
    return static_cast<LumenVocabHandle *>(vh)->n_vocab;
}

void * lumen_gbnf_new(void * vh, const char * grammar_str, const char * root) {
    if (!vh || !grammar_str || !grammar_str[0]) {
        return nullptr;
    }
    auto * v = static_cast<LumenVocabHandle *>(vh);
    const char * r = (root && root[0]) ? root : "root";
    llama_sampler * smpl = llama_sampler_init_grammar(v->vocab, grammar_str, r);
    if (!smpl) {
        return nullptr;
    }
    auto * g = new LumenGrammarHandle();
    g->sampler = smpl;
    g->n_vocab = v->n_vocab;
    g->buf.resize(static_cast<size_t>(v->n_vocab));
    return static_cast<void *>(g);
}

int32_t lumen_gbnf_apply(void * gh, float * logits, int32_t n_logits) {
    if (!gh || !logits || n_logits <= 0) {
        return -1;
    }
    auto * g = static_cast<LumenGrammarHandle *>(gh);
    const int32_t n = (n_logits < g->n_vocab) ? n_logits : g->n_vocab;
    for (int32_t i = 0; i < n; ++i) {
        g->buf[static_cast<size_t>(i)] = llama_token_data{i, logits[i], 0.0f};
    }
    llama_token_data_array cur_p = {
        g->buf.data(),
        static_cast<size_t>(n),
        -1,
        false,
    };
    llama_sampler_apply(g->sampler, &cur_p);
    // Reset all logits to -inf, then write back surviving valid token logits.
    for (int32_t i = 0; i < n_logits; ++i) {
        logits[i] = -INFINITY;
    }
    int32_t valid_count = 0;
    for (size_t i = 0; i < cur_p.size; ++i) {
        const llama_token_data & td = cur_p.data[i];
        if (td.id >= 0 && td.id < n_logits && std::isfinite(td.logit)) {
            logits[td.id] = td.logit;
            ++valid_count;
        }
    }
    return valid_count;
}

void lumen_gbnf_accept(void * gh, int32_t token_id) {
    if (!gh || token_id < 0) return;
    auto * g = static_cast<LumenGrammarHandle *>(gh);
    if (token_id < g->n_vocab) {
        llama_sampler_accept(g->sampler, token_id);
    }
}

void lumen_gbnf_free(void * gh) {
    if (!gh) return;
    auto * g = static_cast<LumenGrammarHandle *>(gh);
    if (g->sampler) {
        llama_sampler_free(g->sampler);
    }
    delete g;
}

}  // extern "C"

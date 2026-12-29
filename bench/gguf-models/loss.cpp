// loss MODEL.gguf ROWS.bin T [LORA.gguf]: the mean loss of llama.cpp over rows of T+1 tokens (i32),
// each scored at all T places, and of each row. With T = 0: prints the token ids of the text file.
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>
#include <string>
int main(int n, char ** a) {
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    int T = atoi(a[3]);
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.vocab_only = T == 0;
    llama_model * m = llama_model_load_from_file(a[1], mp);
    if (!m) { puts("no model"); return 1; }
    const llama_vocab * v = llama_model_get_vocab(m);
    std::ifstream f(a[2], std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(f)), {});
    if (T == 0) {
        std::vector<llama_token> t(bytes.size() + 8);
        int k = llama_tokenize(v, bytes.data(), bytes.size(), t.data(), t.size(), false, true);
        for (int i = 0; i < k; i++) printf("%d\n", t[i]);
        return 0;
    }
    auto cp = llama_context_default_params(); cp.n_ctx = T; cp.n_batch = T; cp.n_ubatch = T; cp.n_threads = 4; cp.n_threads_batch = 4;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    llama_context * c = llama_init_from_model(m, cp);
    if (!c) { puts("no context"); return 1; }
    if (n > 4) {
        llama_adapter_lora * l = llama_adapter_lora_init(m, a[4]);
        float one = 1; if (!l || llama_set_adapters_lora(c, &l, 1, &one)) { puts("no adapter"); return 1; }
    }
    std::vector<int32_t> t(bytes.size() / 4); memcpy(t.data(), bytes.data(), t.size() * 4);
    int V = llama_vocab_n_tokens(v); double all = 0; int rows = t.size() / (T + 1);
    for (int r = 0; r < rows; r++) {
        llama_memory_clear(llama_get_memory(c), true);
        llama_batch b = llama_batch_init(T, 0, 1); b.n_tokens = T;
        for (int i = 0; i < T; i++) { b.token[i] = t[r * (T + 1) + i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        if (llama_decode(c, b)) { puts("no decode"); return 1; }
        double sum = 0;
        for (int i = 0; i < T; i++) {
            const float * x = llama_get_logits_ith(c, i); float top = -INFINITY; for (int j = 0; j < V; j++) top = std::fmax(top, x[j]);
            double z = 0; for (int j = 0; j < V; j++) z += std::exp(double(x[j] - top));
            sum += std::log(z) + top - x[t[r * (T + 1) + i + 1]];
        }
        printf("row %d %.6f\n", r, sum / T); all += sum / T; llama_batch_free(b);
    }
    printf("loss %.6f\n", all / rows);
}

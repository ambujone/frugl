// Writes the experts that each layer picks for each token.
#include "llama.h"
#include "ggml.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
static int text, isnew, pos0; static FILE *out;
static bool cb(ggml_tensor *t, bool ask, void *) {
    if (strncmp(t->name, "ffn_moe_topk-", 13)) return false;
    if (ask) return true;
    int l = atoi(t->name + 13);
    for (int64_t j = 0; j < t->ne[1]; j++) {
        fprintf(out, "%d %d %d %d", text, isnew, pos0 + (int)j, l);
        for (int64_t i = 0; i < t->ne[0]; i++)
            fprintf(out, " %d", *(int32_t *)((char *)t->data + j * t->nb[1] + i * t->nb[0]));
        fputc('\n', out);
    }
    return true;
}
int main(int c, char **v) {
    const char *prompts[] = {
        "Write a long story about a robot who learns to paint in a small town by the sea.",
        "Write a Python program that reads a CSV file of sales and prints the total for each month. Explain each part.",
        "Explain how a heat pump works and when it saves money compared with a gas boiler.",
        "Solve step by step: a train leaves at 9:40 at 80 km/h and another at 10:10 at 110 km/h from the same station. When and where does the second catch up?",
        "Schreibe einen freundlichen Brief an meine Nachbarn, in dem ich mein Sommerfest ankuendige und um Hilfe bitte.",
        "What are the main causes of the fall of the Western Roman Empire? Give an answer with several points of view.",
        "Give me a recipe for a vegetable lasagne for six people with a shopping list and the time for each step.",
        "Write a contract clause about late payment for a freelance designer and explain in plain words what it means."};
    int n_new = atoi(v[3]);
    out = fopen(v[2], "w");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.use_extra_bufts = false; mp.n_gpu_layers = 0;
    auto *m = llama_model_load_from_file(v[1], mp);
    if (!m) return 1;
    auto *vb = llama_model_get_vocab(m);
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = 4; cp.cb_eval = cb;
    auto *ctx = llama_init_from_model(m, cp);
    if (!ctx) return 2;
    auto *sm = llama_sampler_init_greedy();
    int from = atoi(v[4]), to = atoi(v[5]);
    for (text = from; text < to; text++) {
        std::string p = std::string("<|im_start|>user\n") + prompts[text] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        std::vector<llama_token> tk(512);
        int n = llama_tokenize(vb, p.c_str(), p.size(), tk.data(), tk.size(), false, true);
        llama_memory_clear(llama_get_memory(ctx), true);
        isnew = 0; pos0 = 0;
        if (llama_decode(ctx, llama_batch_get_one(tk.data(), n))) return 3;
        isnew = 1; pos0 = n;
        int64_t t0 = ggml_time_us(); int k = 0;
        for (; k < n_new; k++) {
            llama_token t = llama_sampler_sample(sm, ctx, -1);
            if (llama_vocab_is_eog(vb, t)) break;
            char b[64]; int q = llama_token_to_piece(vb, t, b, 64, 0, false);
            fwrite(b, 1, q > 0 ? q : 0, stdout); fflush(stdout);
            if (llama_decode(ctx, llama_batch_get_one(&t, 1))) return 4;
            pos0++;
        }
        fflush(out);
        fprintf(stderr, "\nTEXT %d: %d prompt, %d new, %.1f s\n", text, n, k, (ggml_time_us() - t0) / 1e6);
    }
    fclose(out);
}

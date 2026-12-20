#include "llama.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { printf("load failed\n"); return 1; }
    const char * tmpl = llama_model_chat_template(model, nullptr);
    printf("TEMPLATE: [%s]\n", tmpl ? tmpl : "(null)");
    llama_chat_message msgs[2];
    msgs[0] = {"system", "Ты — овощ после лоботомии. Отвечай коротко и бессвязно."};
    msgs[1] = {"user", "Кто ты?"};
    int need = llama_chat_apply_template(tmpl, msgs, 2, true, nullptr, 0);
    printf("NEED: %d\n", need);
    if (need > 0) {
        std::string buf((size_t) need, '\0');
        int got = llama_chat_apply_template(tmpl, msgs, 2, true, &buf[0], need);
        printf("GOT: %d\nPROMPT: [%s]\n", got, buf.c_str());
        buf.resize(got);
        std::vector<llama_token> toks(buf.size() + 16);
        int n = llama_tokenize(llama_model_get_vocab(model), buf.data(), (int32_t) buf.size(), toks.data(), (int32_t) toks.size(), true, true);
        if (n < 0) { toks.resize(-n); n = llama_tokenize(llama_model_get_vocab(model), buf.data(), (int32_t) buf.size(), toks.data(), (int32_t) toks.size(), true, true); }
        printf("TOKENS n=%d:", n);
        for (int i = 0; i < n && i < 80; i++) printf(" %d", toks[i]);
        printf("\n");
        for (int i = 0; i < n && i < 80; i++) {
            char b[64];
            int l = llama_token_to_piece(llama_model_get_vocab(model), toks[i], b, sizeof(b), 0, false);
            if (l > 0) { std::string p(b, l); printf("[%d:%s]", toks[i], p.c_str()); }
        }
        printf("\n");
    }
    llama_model_free(model);
    return 0;
}

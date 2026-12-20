#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "llama.h"

#define TAG "VeggieLLM"

static llama_model * g_model = nullptr;
static llama_context * g_ctx = nullptr;
static const llama_vocab * g_vocab = nullptr;
static std::mutex g_mutex;
static std::atomic<bool> g_stop{false};

static void log_callback(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (text == nullptr) return;
    int prio = ANDROID_LOG_DEFAULT;
    switch (level) {
        case GGML_LOG_LEVEL_DEBUG: prio = ANDROID_LOG_DEBUG; break;
        case GGML_LOG_LEVEL_INFO:  prio = ANDROID_LOG_INFO;  break;
        case GGML_LOG_LEVEL_WARN:  prio = ANDROID_LOG_WARN;  break;
        case GGML_LOG_LEVEL_ERROR: prio = ANDROID_LOG_ERROR; break;
        default:                   prio = ANDROID_LOG_VERBOSE; break;
    }
    __android_log_write(prio, TAG, text);
}

static std::string jstring_to_utf8(JNIEnv * env, jstring js) {
    if (js == nullptr) return {};
    const jchar * chars = env->GetStringChars(js, nullptr);
    if (chars == nullptr) return {};
    jsize len = env->GetStringLength(js);
    std::string out;
    out.reserve((size_t) len);
    for (jsize i = 0; i < len; i++) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < len) {
            uint32_t lo = chars[i + 1];
            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                i++;
            } else {
                cp = 0xFFFD;
            }
        } else if (cp >= 0xD800 && cp <= 0xDFFF) {
            cp = 0xFFFD;
        }
        if (cp < 0x80) {
            out.push_back((char) cp);
        } else if (cp < 0x800) {
            out.push_back((char) (0xC0 | (cp >> 6)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char) (0xE0 | (cp >> 12)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char) (0xF0 | (cp >> 18)));
            out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        }
    }
    env->ReleaseStringChars(js, chars);
    return out;
}

static std::u16string utf8_to_utf16(const std::string & s) {
    std::u16string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char) s[i];
        uint32_t cp = 0;
        int extra = -1;
        if (c < 0x80) {
            cp = c;
            extra = 0;
        } else if ((c & 0xE0) == 0xC0) {
            cp = c & 0x1F;
            extra = 1;
        } else if ((c & 0xF0) == 0xE0) {
            cp = c & 0x0F;
            extra = 2;
        } else if ((c & 0xF8) == 0xF0) {
            cp = c & 0x07;
            extra = 3;
        } else {
            out.push_back((char16_t) 0xFFFD);
            i++;
            continue;
        }
        if (i + (size_t) extra >= s.size()) {
            out.push_back((char16_t) 0xFFFD);
            break;
        }
        bool ok = true;
        for (int k = 1; k <= extra; k++) {
            unsigned char cc = (unsigned char) s[i + k];
            if ((cc & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF) ||
            (extra == 1 && cp < 0x80) || (extra == 2 && cp < 0x800) ||
            (extra == 3 && cp < 0x10000)) {
            out.push_back((char16_t) 0xFFFD);
            i++;
            continue;
        }
        i += (size_t) extra + 1;
        if (cp <= 0xFFFF) {
            out.push_back((char16_t) cp);
        } else {
            cp -= 0x10000;
            out.push_back((char16_t) (0xD800 + (cp >> 10)));
            out.push_back((char16_t) (0xDC00 + (cp & 0x3FF)));
        }
    }
    return out;
}

static jstring new_jstring(JNIEnv * env, const std::string & s) {
    std::u16string u = utf8_to_utf16(s);
    return env->NewString(reinterpret_cast<const jchar *>(u.data()), (jsize) u.size());
}

static jstring error_string(JNIEnv * env, const std::string & msg) {
    return new_jstring(env, "ERR\n" + msg);
}

static size_t utf8_complete_prefix(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char) s[i];
        int extra = 0;
        if (c < 0x80) extra = 0;
        else if ((c & 0xE0) == 0xC0) extra = 1;
        else if ((c & 0xF0) == 0xE0) extra = 2;
        else if ((c & 0xF8) == 0xF0) extra = 3;
        else {
            i++;
            continue;
        }
        if (i + (size_t) extra >= s.size()) break;
        bool ok = true;
        for (int k = 1; k <= extra; k++) {
            if (((unsigned char) s[i + k] & 0xC0) != 0x80) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            i++;
            continue;
        }
        i += (size_t) extra + 1;
    }
    return i;
}

struct ProgressCtx {
    JNIEnv * env = nullptr;
    jobject cb = nullptr;
    jmethodID mid = nullptr;
    int last = -1;
};

static bool progress_cb(float progress, void * user_data) {
    auto * p = static_cast<ProgressCtx *>(user_data);
    if (p == nullptr || p->env == nullptr || p->cb == nullptr || p->mid == nullptr) {
        return !g_stop.load();
    }
    int pct = (int) (std::max(0.0f, std::min(1.0f, progress)) * 100.0f);
    if (pct == p->last) return !g_stop.load();
    p->last = pct;
    p->env->CallVoidMethod(p->cb, p->mid, (jint) pct);
    if (p->env->ExceptionCheck()) {
        p->env->ExceptionClear();
        return false;
    }
    return !g_stop.load();
}

static void free_locked() {
    if (g_ctx != nullptr) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model != nullptr) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    g_vocab = nullptr;
}

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM * /*vm*/, void * /*reserved*/) {
    llama_log_set(log_callback, nullptr);
    llama_backend_init();
    return JNI_VERSION_1_6;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_veggie_lobotomy_NativeLlama_load(
        JNIEnv * env, jclass, jstring jpath, jint jn_ctx, jint jthreads, jobject cb) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_stop.store(false);
    free_locked();

    std::string path = jstring_to_utf8(env, jpath);
    if (path.empty()) return error_string(env, "Пустой путь к модели.");

    ProgressCtx pc;
    pc.env = env;
    pc.cb = cb;
    if (cb != nullptr) {
        jclass cls = env->GetObjectClass(cb);
        pc.mid = env->GetMethodID(cls, "onProgress", "(I)V");
        env->DeleteLocalRef(cls);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            pc.mid = nullptr;
        }
    }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.check_tensors = false;
    if (pc.mid != nullptr) {
        mp.progress_callback = progress_cb;
        mp.progress_callback_user_data = &pc;
    }

    __android_log_print(ANDROID_LOG_INFO, TAG, "loading model: %s", path.c_str());
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (model == nullptr) {
        return error_string(env, "llama.cpp не смог открыть GGUF. Файл битый, недокачанный или архитектура не поддерживается.");
    }
    g_model = model;

    int ctx_train = llama_model_n_ctx_train(g_model);
    int want_ctx = (int) jn_ctx;
    if (want_ctx < 128) want_ctx = 2048;
    if (ctx_train > 0 && want_ctx > ctx_train) want_ctx = ctx_train;
    if (want_ctx < 64) want_ctx = 64;

    int threads = (int) jthreads;
    if (threads < 1) threads = 2;
    if (threads > 8) threads = 8;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) want_ctx;
    cp.n_batch = (uint32_t) std::min(256, want_ctx);
    cp.n_ubatch = (uint32_t) std::min(128, (int) cp.n_batch);
    cp.n_seq_max = 1;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;

    g_ctx = llama_init_from_model(g_model, cp);
    if (g_ctx == nullptr) {
        free_locked();
        return error_string(env, "Не хватило памяти на контекст модели. Попробуй модель поменьше.");
    }
    g_vocab = llama_model_get_vocab(g_model);
    if (g_vocab == nullptr) {
        free_locked();
        return error_string(env, "В модели нет словаря — это странный овощ.");
    }

    char desc[512] = {0};
    llama_model_desc(g_model, desc, sizeof(desc));
    const char * ftype = llama_ftype_name(llama_model_ftype(g_model));
    std::string out = "OK\n";
    out += desc;
    out += "\n";
    out += std::to_string((unsigned long long) llama_model_n_params(g_model));
    out += "\n";
    out += std::to_string((unsigned long long) llama_model_size(g_model));
    out += "\n";
    out += (ftype == nullptr ? "?" : ftype);
    out += "\n";
    out += std::to_string((long long) ctx_train);
    __android_log_print(ANDROID_LOG_INFO, TAG, "loaded: %s (%d threads, ctx %d)", desc, threads, want_ctx);
    return new_jstring(env, out);
}

static std::string build_chat_prompt(const std::string & system, const std::string & user) {
    const char * tmpl = g_model ? llama_model_chat_template(g_model, nullptr) : nullptr;
    if (tmpl != nullptr && tmpl[0] != '\0') {
        llama_chat_message msgs[2];
        int n = 0;
        if (!system.empty()) msgs[n++] = {"system", system.c_str()};
        msgs[n++] = {"user", user.c_str()};
        int need = llama_chat_apply_template(tmpl, msgs, (size_t) n, true, nullptr, 0);
        if (need > 0) {
            std::string buf((size_t) need, '\0');
            int got = llama_chat_apply_template(tmpl, msgs, (size_t) n, true, &buf[0], need);
            if (got > 0) {
                buf.resize((size_t) got);
                return buf;
            }
        }
    }
    std::string p;
    if (!system.empty()) {
        p += system;
        p += "\n\n";
    }
    p += "Пользователь: ";
    p += user;
    p += "\nОвощ: ";
    return p;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_veggie_lobotomy_NativeLlama_generate(
        JNIEnv * env, jclass, jstring jprompt, jstring jsystem, jint jmax,
        jfloat jtemp, jfloat jtopp, jint jtopk, jint jseed, jobject cb) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_stop.store(false);

    if (g_model == nullptr || g_ctx == nullptr || g_vocab == nullptr) {
        return error_string(env, "Овощ ещё не загружен.");
    }
    if (cb == nullptr) {
        return error_string(env, "Нет канала для ответа.");
    }

    jclass cbClass = env->GetObjectClass(cb);
    jmethodID onToken = env->GetMethodID(cbClass, "onToken", "(Ljava/lang/String;)V");
    env->DeleteLocalRef(cbClass);
    if (onToken == nullptr) {
        env->ExceptionClear();
        return error_string(env, "Java-колбэк овоща сломан.");
    }

    std::string user = jstring_to_utf8(env, jprompt);
    std::string system = jstring_to_utf8(env, jsystem);
    if (user.empty()) return error_string(env, "Пустой запрос.");

    std::string prompt = build_chat_prompt(system, user);
    std::vector<llama_token> tokens(std::max<size_t>(64, prompt.size() + 16));
    int n = llama_tokenize(g_vocab, prompt.data(), (int32_t) prompt.size(),
                           tokens.data(), (int32_t) tokens.size(), true, true);
    if (n < 0) {
        tokens.resize((size_t) (-n));
        n = llama_tokenize(g_vocab, prompt.data(), (int32_t) prompt.size(),
                           tokens.data(), (int32_t) tokens.size(), true, true);
    }
    if (n <= 0) return error_string(env, "Не смог разбить запрос на токены.");
    tokens.resize((size_t) n);

    int n_ctx = (int) llama_n_ctx(g_ctx);
    int max_new = std::max(1, (int) jmax);
    if (max_new > 512) max_new = 512;
    if (n_ctx <= 16) return error_string(env, "Слишком маленький контекст.");

    if ((int) tokens.size() + max_new + 2 > n_ctx) {
        int keep = std::max(1, n_ctx - max_new - 2);
        std::vector<llama_token> truncated;
        truncated.reserve((size_t) keep);
        truncated.push_back(tokens[0]);
        int tail = keep - 1;
        if (tail > 0 && (int) tokens.size() > tail) {
            truncated.insert(truncated.end(), tokens.end() - tail, tokens.end());
        } else {
            truncated.insert(truncated.end(), tokens.begin() + 1, tokens.end());
        }
        tokens.swap(truncated);
    }
    max_new = std::min(max_new, n_ctx - (int) tokens.size() - 1);
    if (max_new <= 0) return error_string(env, "Запрос не влез в контекст овоща. Сократи его.");

    llama_memory_clear(llama_get_memory(g_ctx), true);

    const int batch = std::max(1, (int) llama_n_batch(g_ctx));
    for (int i = 0; i < (int) tokens.size(); i += batch) {
        int chunk = std::min(batch, (int) tokens.size() - i);
        llama_batch b = llama_batch_get_one(tokens.data() + i, chunk);
        if (llama_decode(g_ctx, b) != 0) {
            return error_string(env, "llama.cpp не смог обработать запрос (decode failed).");
        }
        if (g_stop.load()) return new_jstring(env, "STOP");
    }

    float temp = jtemp;
    float top_p = jtopp;
    int top_k = jtopk;
    if (temp < 0.0f) temp = 0.0f;
    if (temp > 2.5f) temp = 2.5f;
    if (top_p < 0.05f) top_p = 0.05f;
    if (top_p > 1.0f) top_p = 1.0f;
    if (top_k < 0) top_k = 0;

    llama_sampler * raw_sampler = nullptr;
    if (temp <= 0.01f) {
        raw_sampler = llama_sampler_init_greedy();
    } else {
        llama_sampler_chain_params sp = llama_sampler_chain_default_params();
        raw_sampler = llama_sampler_chain_init(sp);
        if (top_k > 0) llama_sampler_chain_add(raw_sampler, llama_sampler_init_top_k(top_k));
        if (top_p < 0.999f) llama_sampler_chain_add(raw_sampler, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(raw_sampler, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(raw_sampler, llama_sampler_init_dist((uint32_t) jseed));
    }
    if (raw_sampler == nullptr) return error_string(env, "Не смог создать сэмплер.");
    std::unique_ptr<llama_sampler, void (*)(llama_sampler *)> sampler(raw_sampler, llama_sampler_free);

    std::string pending;
    bool stopped = false;
    bool callback_failed = false;
    int produced = 0;
    const int n_vocab = llama_vocab_n_tokens(g_vocab);

    auto logits_are_uniform = [&]() -> bool {
        const float * logits = llama_get_logits_ith(g_ctx, -1);
        if (logits == nullptr || n_vocab <= 1) return false;
        const float ref = logits[0];
        for (int i = 1; i < n_vocab; i++) {
            if (fabsf(logits[i] - ref) > 1e-4f) return false;
        }
        return true;
    };

    for (int i = 0; i < max_new; i++) {
        if (g_stop.load()) {
            stopped = true;
            break;
        }
        llama_token tok = 0;
        // У полностью обнулённой модели все логиты равны. Не даём ей сразу
        // выбрать EOG/служебный токен — овощ должен хотя бы что-то сказать.
        for (int attempt = 0; attempt < 256; attempt++) {
            tok = llama_sampler_sample(sampler.get(), g_ctx, -1);
            bool maybe_reject = llama_vocab_is_control(g_vocab, tok)
                    || (produced < 3 && llama_vocab_is_eog(g_vocab, tok));
            if (!maybe_reject || !logits_are_uniform()) break;
        }
        if (llama_vocab_is_eog(g_vocab, tok)) break;

        std::vector<char> piece(256);
        int len = llama_token_to_piece(g_vocab, tok, piece.data(), (int) piece.size(), 0, false);
        if (len < 0) {
            piece.resize((size_t) (-len));
            len = llama_token_to_piece(g_vocab, tok, piece.data(), (int) piece.size(), 0, false);
        }
        if (len > 0) {
            pending.append(piece.data(), (size_t) len);
            size_t cut = utf8_complete_prefix(pending);
            if (cut > 0) {
                std::u16string u = utf8_to_utf16(pending.substr(0, cut));
                jstring js = env->NewString(reinterpret_cast<const jchar *>(u.data()), (jsize) u.size());
                if (js != nullptr) {
                    env->CallVoidMethod(cb, onToken, js);
                    env->DeleteLocalRef(js);
                }
                pending.erase(0, cut);
                if (env->ExceptionCheck()) {
                    env->ExceptionClear();
                    callback_failed = true;
                    break;
                }
            }
        }
        produced++;

        llama_batch b = llama_batch_get_one(&tok, 1);
        if (llama_decode(g_ctx, b) != 0) {
            return error_string(env, "Овощ сломался на середине мысли (decode failed).");
        }
    }

    if (!callback_failed && !pending.empty()) {
        std::u16string u = utf8_to_utf16(pending);
        jstring js = env->NewString(reinterpret_cast<const jchar *>(u.data()), (jsize) u.size());
        if (js != nullptr) {
            env->CallVoidMethod(cb, onToken, js);
            env->DeleteLocalRef(js);
        }
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            callback_failed = true;
        }
    }

    if (callback_failed) return error_string(env, "UI овоща перестал слушать.");
    if (stopped) return new_jstring(env, "STOP");
    __android_log_print(ANDROID_LOG_INFO, TAG, "generated %d tokens", produced);
    return new_jstring(env, "OK");
}

extern "C" JNIEXPORT void JNICALL
Java_com_veggie_lobotomy_NativeLlama_stop(JNIEnv *, jclass) {
    g_stop.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_veggie_lobotomy_NativeLlama_free(JNIEnv *, jclass) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_stop.store(true);
    free_locked();
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_veggie_lobotomy_NativeLlama_systemInfo(JNIEnv * env, jclass) {
    std::string out = "llama.cpp ";
    const char * v = llama_version();
    out += (v == nullptr ? "?" : v);
    out += "\n";
    const char * info = llama_print_system_info();
    out += (info == nullptr ? "CPU" : info);
    return new_jstring(env, out);
}

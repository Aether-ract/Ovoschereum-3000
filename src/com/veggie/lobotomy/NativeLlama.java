package com.veggie.lobotomy;

/** JNI-мост к llama.cpp. Всё считается локально на телефоне. */
public final class NativeLlama {
    public interface TokenCallback {
        void onToken(String piece);
    }

    public interface ProgressCallback {
        void onProgress(int percent);
    }

    private NativeLlama() {}

    static {
        // Если libveggie.so собран с динамическим libc++, он уже лежит рядом.
        try {
            System.loadLibrary("c++_shared");
        } catch (Throwable ignored) {
        }
        System.loadLibrary("veggie");
    }

    /**
     * @return "OK\n<desc>\n<params>\n<size>\n<ftype>\n<n_ctx_train>" или "ERR\n<текст>"
     */
    public static native String load(String path, int nCtx, int threads, ProgressCallback cb);

    /**
     * Стримит кусочки ответа в cb.onToken.
     *
     * @return "OK", "STOP" или "ERR\n<текст>"
     */
    public static native String generate(
            String prompt,
            String system,
            int maxTokens,
            float temp,
            float topP,
            int topK,
            int seed,
            TokenCallback cb);

    public static native void stop();

    public static native void free();

    public static native String systemInfo();
}

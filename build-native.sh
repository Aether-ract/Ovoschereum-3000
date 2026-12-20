#!/bin/bash
# Сборка JNI-плеера llama.cpp для Android arm64 (Termux clang, статические libllama/ggml)
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
LLAMA_SRC="${LLAMA_SRC:-$HOME/llama.cpp}"
BUILD="${LLAMA_BUILD:-$ROOT/llama-build}"
TERMUX_PREFIX="${PREFIX:-/data/data/com.termux/files/usr}"

if [ ! -f "$BUILD/src/libllama.a" ] || [ ! -f "$BUILD/ggml/src/libggml.a" ]; then
  echo "Нет статических библиотек llama.cpp в $BUILD. Сначала собери:"
  echo "  cmake -S $LLAMA_SRC -B $BUILD -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_MTMD=OFF -DGGML_OPENMP=OFF -DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF"
  echo "  cmake --build $BUILD --target llama -j8"
  exit 1
fi

mkdir -p "$ROOT/jni/arm64-v8a"
echo "[native] clang++ JNI + llama.cpp..."
clang++ -std=c++17 -O3 -fPIC -shared -fvisibility=hidden -ffunction-sections -fdata-sections \
  -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
  -o "$ROOT/jni/arm64-v8a/libveggie.so" "$ROOT/jni/veggie_jni.cpp" \
  -Wl,--start-group \
    "$BUILD/src/libllama.a" \
    "$BUILD/ggml/src/libggml.a" \
    "$BUILD/ggml/src/libggml-cpu.a" \
    "$BUILD/ggml/src/libggml-base.a" \
  -Wl,--end-group \
  -llog -lm -ldl -pthread -Wl,--gc-sections -Wl,-soname,libveggie.so

# libc++_shared.so из Termux нужен нашему .so; кладём его рядом в APK.
cp "$TERMUX_PREFIX/lib/libc++_shared.so" "$ROOT/jni/arm64-v8a/libc++_shared.so"
chmod 755 "$ROOT/jni/arm64-v8a/libveggie.so" "$ROOT/jni/arm64-v8a/libc++_shared.so"
echo "[native] готово: $(du -h "$ROOT/jni/arm64-v8a/libveggie.so" | cut -f1)"

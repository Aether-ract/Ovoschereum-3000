#!/bin/bash
# Сборка APK «Овощериум 3000» в Termux без Gradle и Android SDK.
set -e
cd "$(dirname "$0")"
ROOT="$(cd "$(dirname "$0")" && pwd)"
ANDROID_JAR="${ANDROID_JAR:-$ROOT/android.jar}"
OUT="$ROOT/build"
APK="$ROOT/Ovoschereum-3000.apk"
DOCS="${VEGGIE_DOCS:-/storage/emulated/0/Documents}"

if [ ! -f "$ROOT/jni/arm64-v8a/libveggie.so" ] || [ "$ROOT/jni/veggie_jni.cpp" -nt "$ROOT/jni/arm64-v8a/libveggie.so" ]; then
  bash "$ROOT/build-native.sh"
fi

rm -rf "$OUT"
mkdir -p "$OUT/gen" "$OUT/classes" "$OUT/dex" "$OUT/stage/lib/arm64-v8a"

echo "[1/6] aapt: манифест, ресурсы, assets..."
aapt package -f -m \
  -M AndroidManifest.xml \
  -S res \
  -A assets \
  -I "$ANDROID_JAR" \
  -J "$OUT/gen"

echo "[2/6] javac..."
SOURCES=$(find "$OUT/gen" src -name "*.java" 2>/dev/null || true)
javac --release 17 -nowarn -encoding UTF-8 \
  -classpath "$ANDROID_JAR" \
  -d "$OUT/classes" \
  $SOURCES

echo "[3/6] d8 -> classes.dex..."
d8 --release --lib "$ANDROID_JAR" --output "$OUT/dex" \
  $(find "$OUT/classes" -name "*.class")

echo "[4/6] aapt: упаковка APK + нативные библиотеки..."
aapt package -f \
  -M AndroidManifest.xml \
  -S res \
  -A assets \
  -I "$ANDROID_JAR" \
  -F "$OUT/app-unsigned.apk"

cp "$OUT/dex/classes.dex" "$OUT/stage/classes.dex"
cp "$ROOT/jni/arm64-v8a/libveggie.so" "$OUT/stage/lib/arm64-v8a/libveggie.so"
cp "$ROOT/jni/arm64-v8a/libc++_shared.so" "$OUT/stage/lib/arm64-v8a/libc++_shared.so"
(cd "$OUT/stage" && aapt add "$OUT/app-unsigned.apk" classes.dex lib/arm64-v8a/libveggie.so lib/arm64-v8a/libc++_shared.so >/dev/null)

if command -v zipalign >/dev/null 2>&1; then
  zipalign -f 4 "$OUT/app-unsigned.apk" "$OUT/app-aligned.apk"
  mv "$OUT/app-aligned.apk" "$OUT/app-unsigned.apk"
fi

echo "[5/6] подпись..."
KEYSTORE="$ROOT/release.keystore"
if [ ! -f "$KEYSTORE" ]; then
  keytool -genkeypair \
    -keystore "$KEYSTORE" \
    -alias app \
    -keyalg RSA -keysize 2048 -validity 10000 \
    -storepass password -keypass password \
    -dname "CN=Ovoschereum 3000, OU=Veggie Lab, O=Veggie Lab, C=RU"
fi
apksigner sign \
  --ks "$KEYSTORE" \
  --ks-pass pass:password \
  --key-pass pass:password \
  --out "$APK" \
  "$OUT/app-unsigned.apk"
apksigner verify --verbose "$APK" | head -8

echo "[6/6] копирование в Documents..."
if mkdir -p "$DOCS" 2>/dev/null && cp "$APK" "$DOCS/Ovoschereum-3000.apk" 2>/dev/null; then
  echo ""
  echo "Готово: $APK ($(du -h "$APK" | cut -f1))"
  echo "Для установки: $DOCS/Ovoschereum-3000.apk"
else
  echo ""
  echo "Готово: $APK ($(du -h "$APK" | cut -f1))"
  echo "Скопировать в Documents не удалось — APK лежит по пути выше."
fi

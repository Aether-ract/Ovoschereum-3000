package com.veggie.lobotomy;

import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.OpenableColumns;
import android.util.Log;
import android.view.View;
import android.view.Window;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String TAG = "VeggieApp";
    private static final int REQ_IMPORT = 1001;
    private static final int REQ_EXPORT = 1002;
    private static final String PREFS = "veggie_state";

    private WebView web;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private ExecutorService io;

    private File modelsDir;
    private File patientFile;
    private File veggieFile;
    private SharedPreferences prefs;

    private Gguf.Info patientInfo;
    private Gguf.Info veggieInfo;
    private int veggieLevel;

    private final Object stateLock = new Object();
    private volatile boolean busy;
    private volatile boolean nativeLoaded;
    private volatile boolean generating;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        Window w = getWindow();
        w.setStatusBarColor(0xFF070A10);
        w.setNavigationBarColor(0xFF070A10);
        w.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        io = Executors.newSingleThreadExecutor();
        prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        File base = getExternalFilesDir(null);
        if (base == null) base = getFilesDir();
        modelsDir = new File(base, "models");
        if (!modelsDir.isDirectory() && !modelsDir.mkdirs()) {
            modelsDir = new File(getFilesDir(), "models");
            //noinspection ResultOfMethodCallIgnored
            modelsDir.mkdirs();
        }
        patientFile = new File(modelsDir, "patient.gguf");
        veggieFile = new File(modelsDir, "vegetable.gguf");

        restoreState();

        web = new WebView(this);
        web.setBackgroundColor(0xFF070A10);
        web.setOverScrollMode(View.OVER_SCROLL_NEVER);
        web.setVerticalScrollBarEnabled(false);
        web.setHorizontalScrollBarEnabled(false);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setDatabaseEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setUseWideViewPort(false);
        s.setLoadWithOverviewMode(false);
        s.setSupportZoom(false);
        s.setBuiltInZoomControls(false);
        s.setTextZoom(100);
        s.setAllowFileAccess(true);
        s.setAllowContentAccess(false);
        s.setCacheMode(WebSettings.LOAD_NO_CACHE);
        s.setDefaultTextEncodingName("utf-8");
        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                return true;
            }
        });
        web.addJavascriptInterface(new Bridge(), "Veggie");
        setContentView(web);
        web.loadUrl("file:///android_asset/index.html");

        if (patientInfo == null && patientFile.isFile()) {
            io.execute(new Runnable() {
                @Override
                public void run() {
                    try {
                        patientInfo = Gguf.probe(patientFile);
                        patientInfo.fileName = "patient.gguf";
                        if (veggieFile.isFile()) {
                            try {
                                veggieInfo = Gguf.probe(veggieFile);
                                veggieInfo.vegetable = true;
                                veggieInfo.level = prefs.getInt("level", 2);
                                veggieInfo.levelName = Gguf.levelName(veggieInfo.level);
                                veggieInfo.fileName = "vegetable.gguf";
                            } catch (Exception ignored) {
                            }
                        }
                        saveState();
                        emitState();
                    } catch (Exception e) {
                        Log.w(TAG, "Не смог прочитать старый GGUF", e);
                    }
                }
            });
        }
    }

    private void restoreState() {
        try {
            String p = prefs.getString("patient_json", null);
            if (p != null) patientInfo = infoFromJson(new JSONObject(p));
            String v = prefs.getString("veggie_json", null);
            if (v != null) veggieInfo = infoFromJson(new JSONObject(v));
            veggieLevel = prefs.getInt("level", 0);
        } catch (Exception e) {
            Log.w(TAG, "Не смог восстановить состояние", e);
        }
        if (!patientFile.isFile()) {
            patientInfo = null;
            veggieInfo = null;
            veggieLevel = 0;
        }
        if (!veggieFile.isFile()) {
            veggieInfo = null;
            veggieLevel = 0;
        }
    }

    private void saveState() {
        SharedPreferences.Editor e = prefs.edit();
        if (patientInfo != null) e.putString("patient_json", patientInfo.toJson().toString());
        else e.remove("patient_json");
        if (veggieInfo != null) e.putString("veggie_json", veggieInfo.toJson().toString());
        else e.remove("veggie_json");
        e.putInt("level", veggieLevel);
        e.apply();
    }

    private Gguf.Info infoFromJson(JSONObject o) {
        if (o == null) return null;
        Gguf.Info i = new Gguf.Info();
        i.name = o.optString("name", "безымянный пациент");
        i.arch = o.optString("arch", "unknown");
        i.quant = o.optString("quant", "?");
        i.fileName = o.optString("fileName", "model.gguf");
        i.fileSize = o.optLong("fileSize", 0);
        i.params = o.optLong("params", 0);
        i.layers = o.optLong("layers", 0);
        i.context = o.optLong("context", 0);
        i.embd = o.optLong("embd", 0);
        i.tensorCount = o.optLong("tensorCount", 0);
        i.kvCount = o.optLong("kvCount", 0);
        i.version = o.optInt("version", 0);
        i.fileType = o.optInt("fileType", -1);
        i.vegetable = o.optBoolean("vegetable", false);
        i.level = o.optInt("level", 0);
        i.levelName = o.optString("levelName", "");
        i.damageBytes = o.optLong("damageBytes", 0);
        i.damageTotalBytes = o.optLong("damageTotalBytes", 0);
        i.destroyedRows = o.optLong("destroyedRows", 0);
        i.totalRows = o.optLong("totalRows", 0);
        i.damageTensors = o.optInt("damageTensors", 0);
        i.damageLayers = o.optInt("damageLayers", 0);
        return i;
    }

    private JSONObject stateJson() {
        JSONObject o = new JSONObject();
        try {
            o.put("busy", busy);
            o.put("loaded", nativeLoaded);
            o.put("generating", generating);
            boolean hasPatient = patientInfo != null && patientFile.isFile();
            boolean hasVeggie = veggieInfo != null && veggieFile.isFile();
            o.put("hasPatient", hasPatient);
            o.put("hasVeggie", hasVeggie);
            if (hasPatient) o.put("patient", patientInfo.toJson());
            if (hasVeggie) o.put("veggie", veggieInfo.toJson());
            o.put("level", veggieLevel);
            o.put("version", "1.0");
        } catch (Exception ignored) {
        }
        return o;
    }

    private void emitState() {
        emit("state", stateJson());
    }

    private void emit(String event, JSONObject data) {
        final String js = "window.onNativeEvent(" + JSONObject.quote(event) + ","
                + (data == null ? "{}" : data.toString()) + ");";
        ui.post(new Runnable() {
            @Override
            public void run() {
                if (web != null) {
                    web.evaluateJavascript(js, null);
                }
            }
        });
    }

    private void emitError(String message) {
        Log.w(TAG, message);
        try {
            emit("error", new JSONObject().put("message", message));
        } catch (Exception ignored) {
        }
    }

    private boolean beginOp() {
        synchronized (stateLock) {
            if (busy) {
                emitError("Лаборатория занята: овощ уже что-то делает. Подожди.");
                return false;
            }
            busy = true;
        }
        emitState();
        return true;
    }

    private boolean beginGenerate() {
        synchronized (stateLock) {
            if (busy || generating) {
                emitError("Лаборатория занята: овощ уже что-то делает. Подожди.");
                return false;
            }
            busy = true;
            generating = true;
        }
        emitState();
        return true;
    }

    private void endOp() {
        synchronized (stateLock) {
            busy = false;
            generating = false;
        }
        emitState();
    }

    private static String friendly(Throwable e) {
        if (e == null) return "неизвестная ошибка";
        if (e instanceof OutOfMemoryError) {
            return "телефону не хватило памяти. Возьми модель поменьше или закрой другие приложения.";
        }
        String m = e.getMessage();
        if (m == null || m.trim().isEmpty()) m = e.getClass().getSimpleName();
        return m;
    }

    private String queryName(Uri uri) {
        String name = null;
        try (Cursor c = getContentResolver().query(uri,
                new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                int idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (idx >= 0) name = c.getString(idx);
            }
        } catch (Exception ignored) {
        }
        return (name == null || name.trim().isEmpty()) ? "patient.gguf" : name;
    }

    private long querySize(Uri uri) {
        try (Cursor c = getContentResolver().query(uri,
                new String[]{OpenableColumns.SIZE}, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                int idx = c.getColumnIndex(OpenableColumns.SIZE);
                if (idx >= 0 && !c.isNull(idx)) return c.getLong(idx);
            }
        } catch (Exception ignored) {
        }
        return -1;
    }

    private void importUri(final Uri uri) {
        if (!beginOp()) return;
        io.execute(new Runnable() {
            @Override
            public void run() {
                File temp = new File(modelsDir, "patient_new.gguf");
                try {
                    if (temp.exists() && !temp.delete()) {
                        throw new IOException("Не могу убрать старый временный файл.");
                    }
                    NativeLlama.stop();
                    NativeLlama.free();
                    nativeLoaded = false;

                    String displayName = queryName(uri);
                    long total = querySize(uri);
                    long usable = modelsDir.getUsableSpace();
                    if (total > 0 && usable > 0 && usable < total + 64L * 1024 * 1024) {
                        throw new IOException("Мало места: нужно ещё примерно " + Gguf.bytes(total)
                                + ", а свободно " + Gguf.bytes(usable) + ".");
                    }

                    emitProgress("importProgress", 0, 0, total, "Тащим пациента в лабораторию...");
                    InputStream is = getContentResolver().openInputStream(uri);
                    if (is == null) throw new IOException("Файловый менеджер не дал прочитать файл.");
                    long done = 0;
                    long lastEmit = 0;
                    int lastPct = -1;
                    byte[] buf = new byte[1 << 20];
                    try (InputStream in = is; FileOutputStream out = new FileOutputStream(temp)) {
                        int n;
                        while ((n = in.read(buf)) > 0) {
                            out.write(buf, 0, n);
                            done += n;
                            int pct = total > 0 ? (int) Math.min(100, done * 100 / total) : -1;
                            long now = System.currentTimeMillis();
                            if (now - lastEmit > 350 || pct != lastPct) {
                                lastEmit = now;
                                lastPct = pct;
                                emitProgress("importProgress", pct, done, total,
                                        "Тащим пациента: " + Gguf.bytes(done)
                                                + (total > 0 ? " из " + Gguf.bytes(total) : ""));
                            }
                        }
                        out.getFD().sync();
                    }
                    emitProgress("importProgress", 100, done, total, "Вскрываем череп и читаем GGUF...");

                    Gguf.Info info = Gguf.probe(temp);
                    info.fileName = displayName;
                    if (patientFile.exists() && !patientFile.delete()) {
                        throw new IOException("Не могу заменить старого пациента.");
                    }
                    if (!temp.renameTo(patientFile)) {
                        throw new IOException("Не могу сохранить пациента на диск.");
                    }
                    if (veggieFile.exists()) {
                        //noinspection ResultOfMethodCallIgnored
                        veggieFile.delete();
                    }
                    patientInfo = info;
                    veggieInfo = null;
                    veggieLevel = 0;
                    saveState();
                    JSONObject o = new JSONObject();
                    o.put("patient", info.toJson());
                    emit("importDone", o);
                } catch (Throwable e) {
                    Log.e(TAG, "import failed", e);
                    //noinspection ResultOfMethodCallIgnored
                    temp.delete();
                    emitError("Импорт не удался: " + friendly(e));
                } finally {
                    endOp();
                }
            }
        });
    }

    private void emitProgress(String event, int pct, long done, long total, String text) {
        try {
            JSONObject o = new JSONObject();
            o.put("percent", pct);
            o.put("done", done);
            o.put("total", total);
            o.put("text", text);
            emit(event, o);
        } catch (Exception ignored) {
        }
    }

    private void doLobotomy(final int level) {
        if (level < 1 || level > 3) {
            emitError("Неизвестный уровень лоботомии.");
            return;
        }
        if (patientInfo == null || !patientFile.isFile()) {
            emitError("Сначала импортируй GGUF-пациента.");
            return;
        }
        long needed = patientFile.length();
        long usable = modelsDir.getUsableSpace();
        if (usable > 0 && usable < needed + 32L * 1024 * 1024) {
            emitError("Мало места для операции: нужно ещё примерно " + Gguf.bytes(needed)
                    + " под копию овоща, а свободно " + Gguf.bytes(usable) + ".");
            return;
        }
        if (!beginOp()) return;
        io.execute(new Runnable() {
            @Override
            public void run() {
                try {
                    NativeLlama.stop();
                    NativeLlama.free();
                    nativeLoaded = false;
                    emitProgress("lobotomyProgress", 0, 0, 0, "Готовим анестезию...");
                    Gguf.Info info = Gguf.lobotomize(patientFile, veggieFile, level,
                            new Gguf.Progress() {
                                @Override
                                public void onProgress(int percent, String message) {
                                    emitProgress("lobotomyProgress", percent, 0, 0, message);
                                }
                            });
                    veggieInfo = info;
                    veggieLevel = level;
                    saveState();
                    JSONObject o = new JSONObject();
                    o.put("veggie", info.toJson());
                    o.put("level", level);
                    emit("lobotomyDone", o);
                } catch (Throwable e) {
                    Log.e(TAG, "lobotomy failed", e);
                    emitError("Лоботомия сорвалась: " + friendly(e));
                } finally {
                    endOp();
                }
            }
        });
    }

    private void loadVeggie() {
        if (veggieInfo == null || !veggieFile.isFile()) {
            emitError("Сначала сделай из модели овоща.");
            return;
        }
        if (!beginOp()) return;
        io.execute(new Runnable() {
            @Override
            public void run() {
                try {
                    NativeLlama.stop();
                    NativeLlama.free();
                    nativeLoaded = false;
                    int cores = Runtime.getRuntime().availableProcessors();
                    final int threads = Math.max(2, Math.min(4, cores - 1));
                    final int[] last = {-1};
                    String result = NativeLlama.load(veggieFile.getAbsolutePath(), 2048, threads,
                            new NativeLlama.ProgressCallback() {
                                @Override
                                public void onProgress(int percent) {
                                    if (percent == last[0]) return;
                                    last[0] = percent;
                                    try {
                                        JSONObject o = new JSONObject();
                                        o.put("percent", percent);
                                        o.put("text", percent < 95
                                                ? "Загружаем овоща в память..."
                                                : "Овощ почти проснулся...");
                                        emit("loadProgress", o);
                                    } catch (Exception ignored) {
                                    }
                                }
                            });
                    if (result == null || !result.startsWith("OK\n")) {
                        throw new IOException(nativeError(result));
                    }
                    String[] p = result.split("\n", -1);
                    JSONObject o = new JSONObject();
                    o.put("desc", p.length > 1 ? p[1] : "овощ");
                    o.put("params", p.length > 2 ? parseLong(p[2]) : 0);
                    o.put("size", p.length > 3 ? parseLong(p[3]) : 0);
                    o.put("ftype", p.length > 4 ? p[4] : "?");
                    o.put("ctxTrain", p.length > 5 ? parseLong(p[5]) : 0);
                    o.put("threads", threads);
                    nativeLoaded = true;
                    emit("loadDone", o);
                } catch (Throwable e) {
                    Log.e(TAG, "load failed", e);
                    nativeLoaded = false;
                    emitError("Овощ не загрузился: " + friendly(e));
                } finally {
                    endOp();
                }
            }
        });
    }

    private static long parseLong(String s) {
        try {
            return Long.parseLong(s.trim());
        } catch (Exception e) {
            return 0;
        }
    }

    private static String nativeError(String result) {
        if (result == null) return "движок вернул пустоту.";
        if (result.startsWith("ERR\n")) return result.substring(4).trim();
        return result.trim();
    }

    private void generate(String prompt, String system, int maxTokens, float temp, float topP, int topK) {
        if (!nativeLoaded) {
            emitError("Сначала запусти овоща.");
            return;
        }
        if (prompt == null || prompt.trim().isEmpty()) {
            emitError("Напиши овощу хоть что-нибудь.");
            return;
        }
        if (prompt.length() > 12000) prompt = prompt.substring(0, 12000);
        if (system == null) system = "";
        if (system.length() > 4000) system = system.substring(0, 4000);
        maxTokens = Math.max(8, Math.min(512, maxTokens));
        temp = Math.max(0.0f, Math.min(2.5f, temp));
        topP = Math.max(0.1f, Math.min(1.0f, topP));
        topK = Math.max(0, Math.min(200, topK));

        if (!beginGenerate()) return;
        final String fp = prompt.trim();
        final String fs = system;
        final int fm = maxTokens;
        final float ft = temp;
        final float fpp = topP;
        final int fk = topK;
        final int seed = (int) (System.nanoTime() & 0x7fffffffL);

        try {
            JSONObject start = new JSONObject();
            start.put("maxTokens", fm);
            start.put("temp", ft);
            emit("generateStart", start);
        } catch (Exception ignored) {
        }

        io.execute(new Runnable() {
            @Override
            public void run() {
                try {
                    final StringBuilder all = new StringBuilder();
                    String status = NativeLlama.generate(fp, fs, fm, ft, fpp, fk, seed,
                            new NativeLlama.TokenCallback() {
                                @Override
                                public void onToken(String piece) {
                                    if (piece == null || piece.isEmpty()) return;
                                    all.append(piece);
                                    try {
                                        emit("generateToken", new JSONObject().put("text", piece));
                                    } catch (Exception ignored) {
                                    }
                                }
                            });
                    if (status != null && status.startsWith("ERR")) {
                        throw new IOException(nativeError(status));
                    }
                    JSONObject o = new JSONObject();
                    o.put("status", status != null && status.startsWith("STOP") ? "stop" : "ok");
                    o.put("text", all.toString());
                    emit("generateDone", o);
                } catch (Throwable e) {
                    Log.e(TAG, "generate failed", e);
                    emitError("Овощ подавился: " + friendly(e));
                    try {
                        JSONObject o = new JSONObject();
                        o.put("status", "error");
                        emit("generateDone", o);
                    } catch (Exception ignored) {
                    }
                } finally {
                    endOp();
                }
            }
        });
    }

    private void pickExport() {
        if (busy) {
            emitError("Подожди: овощ занят.");
            return;
        }
        if (veggieInfo == null || !veggieFile.isFile()) {
            emitError("Экспортировать пока нечего: сначала сделай овоща.");
            return;
        }
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("application/octet-stream");
                i.putExtra(Intent.EXTRA_TITLE, suggestedExportName());
                startActivityForResult(i, REQ_EXPORT);
            }
        });
    }

    private String suggestedExportName() {
        String base = patientInfo == null ? "patient" : patientInfo.name;
        base = base.replaceAll("[^A-Za-z0-9._-]+", "_");
        if (base.length() > 48) base = base.substring(0, 48);
        if (base.isEmpty()) base = "patient";
        return "vegetable-" + base + "-L" + veggieLevel + ".gguf";
    }

    private void exportToUri(final Uri uri) {
        if (!beginOp()) return;
        final String name = queryName(uri);
        io.execute(new Runnable() {
            @Override
            public void run() {
                try {
                    long total = veggieFile.length();
                    long done = 0;
                    long lastEmit = 0;
                    int lastPct = -1;
                    emitProgress("exportProgress", 0, 0, total, "Пакуем овоща в GGUF...");
                    OutputStream raw = getContentResolver().openOutputStream(uri, "w");
                    if (raw == null) throw new IOException("Файловый менеджер не дал записать файл.");
                    byte[] buf = new byte[1 << 20];
                    try (InputStream in = new java.io.FileInputStream(veggieFile);
                         OutputStream out = raw) {
                        int n;
                        while ((n = in.read(buf)) > 0) {
                            out.write(buf, 0, n);
                            done += n;
                            int pct = total > 0 ? (int) Math.min(100, done * 100 / total) : -1;
                            long now = System.currentTimeMillis();
                            if (now - lastEmit > 350 || pct != lastPct) {
                                lastEmit = now;
                                lastPct = pct;
                                emitProgress("exportProgress", pct, done, total,
                                        "Экспортируем овоща: " + Gguf.bytes(done));
                            }
                        }
                        out.flush();
                    }
                    JSONObject o = new JSONObject();
                    o.put("name", name);
                    o.put("size", done);
                    emit("exportDone", o);
                } catch (Throwable e) {
                    Log.e(TAG, "export failed", e);
                    emitError("Экспорт не удался: " + friendly(e));
                } finally {
                    endOp();
                }
            }
        });
    }

    private void resetAll() {
        if (!beginOp()) return;
        io.execute(new Runnable() {
            @Override
            public void run() {
                try {
                    NativeLlama.stop();
                    NativeLlama.free();
                    nativeLoaded = false;
                    //noinspection ResultOfMethodCallIgnored
                    patientFile.delete();
                    //noinspection ResultOfMethodCallIgnored
                    veggieFile.delete();
                    //noinspection ResultOfMethodCallIgnored
                    new File(modelsDir, "patient_new.gguf").delete();
                    //noinspection ResultOfMethodCallIgnored
                    new File(modelsDir, "vegetable.gguf.part").delete();
                    patientInfo = null;
                    veggieInfo = null;
                    veggieLevel = 0;
                    prefs.edit().clear().apply();
                    emit("resetDone", new JSONObject());
                } catch (Throwable e) {
                    emitError("Не смог выписать пациента: " + friendly(e));
                } finally {
                    endOp();
                }
            }
        });
    }

    public class Bridge {
        @JavascriptInterface
        public String getState() {
            return stateJson().toString();
        }

        @JavascriptInterface
        public void pickImport() {
            if (busy) {
                emitError("Лаборатория занята. Подожди.");
                return;
            }
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                    i.addCategory(Intent.CATEGORY_OPENABLE);
                    i.setType("*/*");
                    startActivityForResult(i, REQ_IMPORT);
                }
            });
        }

        @JavascriptInterface
        public void lobotomize(int level) {
            doLobotomy(level);
        }

        @JavascriptInterface
        public void loadVeggie() {
            MainActivity.this.loadVeggie();
        }

        @JavascriptInterface
        public void generate(String prompt, String system, int maxTokens, float temp, float topP, int topK) {
            MainActivity.this.generate(prompt, system, maxTokens, temp, topP, topK);
        }

        @JavascriptInterface
        public void stopGenerate() {
            NativeLlama.stop();
            emit("generateStopping", new JSONObject());
        }

        @JavascriptInterface
        public void pickExport() {
            MainActivity.this.pickExport();
        }

        @JavascriptInterface
        public void resetAll() {
            MainActivity.this.resetAll();
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null || data.getData() == null) return;
        if (requestCode == REQ_IMPORT) {
            importUri(data.getData());
        } else if (requestCode == REQ_EXPORT) {
            exportToUri(data.getData());
        }
    }

    @Override
    public void onBackPressed() {
        if (busy || generating) {
            emitError("Не выходи: овощ ещё в процессе. Дождись конца операции.");
            return;
        }
        super.onBackPressed();
    }

    @Override
    protected void onDestroy() {
        NativeLlama.stop();
        if (io != null) io.shutdown();
        if (web != null) {
            web.removeJavascriptInterface("Veggie");
            web.destroy();
            web = null;
        }
        super.onDestroy();
    }
}

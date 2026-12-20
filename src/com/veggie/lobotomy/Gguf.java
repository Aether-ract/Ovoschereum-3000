package com.veggie.lobotomy;

import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.EOFException;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Минимальный, но честный парсер/редактор GGUF v2/v3.
 *
 * Лоботомия не меняет метаданные и раскладку тензоров: файл остаётся
 * валидным GGUF, который понимает llama.cpp. Мы просто выключаем часть
 * "нейронов" (строк матриц), записывая нули поверх весов.
 */
public final class Gguf {
    public interface Progress {
        void onProgress(int percent, String message);
    }

    public static final class GgufException extends Exception {
        public GgufException(String message) {
            super(message);
        }
    }

    public static final class Tensor {
        public String name;
        public int nDims;
        public long[] dims;
        public int type;
        public long offset;
        public long elements;
        public long byteSize;
    }

    public static final class Info {
        public String name = "безымянный пациент";
        public String arch = "unknown";
        public String quant = "?";
        public String fileName = "model.gguf";
        public long fileSize;
        public long params;
        public long layers;
        public long context;
        public long embd;
        public long tensorCount;
        public long kvCount;
        public int version;
        public int fileType = -1;

        // Результат операции
        public boolean vegetable;
        public int level;
        public String levelName = "";
        public long damageBytes;
        public long damageTotalBytes;
        public long destroyedRows;
        public long totalRows;
        public int damageTensors;
        public int damageLayers;

        public JSONObject toJson() {
            JSONObject o = new JSONObject();
            try {
                o.put("name", name);
                o.put("arch", arch);
                o.put("quant", quant);
                o.put("fileName", fileName);
                o.put("fileSize", fileSize);
                o.put("params", params);
                o.put("layers", layers);
                o.put("context", context);
                o.put("embd", embd);
                o.put("tensorCount", tensorCount);
                o.put("kvCount", kvCount);
                o.put("version", version);
                o.put("fileType", fileType);
                o.put("vegetable", vegetable);
                o.put("level", level);
                o.put("levelName", levelName);
                o.put("damageBytes", damageBytes);
                o.put("damageTotalBytes", damageTotalBytes);
                o.put("damagePercent", damageTotalBytes > 0 ? (damageBytes * 100.0 / damageTotalBytes) : 0.0);
                o.put("destroyedRows", destroyedRows);
                o.put("totalRows", totalRows);
                o.put("damageTensors", damageTensors);
                o.put("damageLayers", damageLayers);
            } catch (Exception ignored) {
            }
            return o;
        }
    }

    public static final class Parsed {
        public final Info info = new Info();
        public final List<Tensor> tensors = new ArrayList<>();
        public long dataStart;
        public long alignment = 32;
        public long metadataEnd;
    }

    private static final int[] BLOCK = {
            1, 1, 32, 32, 0, 0, 32, 32, 32, 32,
            256, 256, 256, 256, 256, 256, 256, 256, 256, 256,
            32, 256, 256, 256, 1, 1, 1, 1, 1, 256,
            1, 0, 0, 0, 256, 256, 0, 0, 0, 32,
            64, 128, 64, 1
    };
    private static final int[] TYPE_SIZE = {
            4, 2, 18, 20, 0, 0, 22, 24, 34, 36,
            84, 110, 144, 176, 210, 292, 66, 74, 98, 50,
            18, 110, 82, 136, 1, 2, 4, 8, 8, 56,
            2, 0, 0, 0, 54, 66, 0, 0, 0, 17,
            36, 18, 18, 1
    };
    private static final String[] TYPE_NAME = {
            "F32", "F16", "Q4_0", "Q4_1", "Q4_2", "Q4_3", "Q5_0", "Q5_1", "Q8_0", "Q8_1",
            "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S",
            "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS", "I8", "I16", "I32", "I64", "F64", "IQ1_M",
            "BF16", "Q4_0_4_4", "Q4_0_4_8", "Q4_0_8_8", "TQ1_0", "TQ2_0", "IQ4_NL_4_4", "IQ4_NL_4_8", "IQ4_NL_8_8", "MXFP4",
            "NVFP4", "Q1_0", "Q2_0", "F8_E4M3"
    };

    private static final Pattern LAYER_RE = Pattern.compile("blk\\.(\\d+)\\.");

    private Gguf() {
    }

    public static Info probe(File file) throws IOException, GgufException {
        return parse(file).info;
    }

    public static Parsed parse(File file) throws IOException, GgufException {
        if (!file.isFile()) {
            throw new GgufException("Файл не найден.");
        }
        long fileSize = file.length();
        if (fileSize < 24) {
            throw new GgufException("Это не GGUF: файл слишком маленький.");
        }

        Parsed out = new Parsed();
        out.info.fileSize = fileSize;
        out.info.fileName = file.getName();

        try (CountingInput in = new CountingInput(new BufferedInputStream(new FileInputStream(file), 1 << 20))) {
            int magic = in.u32();
            if (magic != 0x46554747) {
                if (magic == 0x47475546) {
                    throw new GgufException("Big-endian GGUF не поддерживается. Нужен обычный little-endian GGUF.");
                }
                throw new GgufException("Это не GGUF: неверная сигнатура (нет магии GGUF).");
            }
            int version = in.u32();
            if (version != 2 && version != 3) {
                throw new GgufException("Поддерживаются GGUF версии 2 и 3, а тут v" + version + ".");
            }
            out.info.version = version;
            long tensorCount = in.u64();
            long kvCount = in.u64();
            if (tensorCount < 0 || tensorCount > 5_000_000L || kvCount < 0 || kvCount > 2_000_000L) {
                throw new GgufException("Битые счётчики GGUF.");
            }
            out.info.tensorCount = tensorCount;
            out.info.kvCount = kvCount;

            Map<String, Object> meta = new HashMap<>();
            for (long i = 0; i < kvCount; i++) {
                String key = in.string(1 << 20);
                int type = in.u32();
                Object value = readMetaValue(in, key, type, meta);
                if (value != null) {
                    meta.put(key, value);
                }
            }
            out.metadataEnd = in.pos;

            long computedParams = 0;
            int maxLayer = -1;
            long dominantTypeBytes = -1;
            int dominantType = -1;

            for (long i = 0; i < tensorCount; i++) {
                Tensor t = new Tensor();
                t.name = in.string(1 << 20);
                int nDims = in.u32();
                if (nDims < 1 || nDims > 8) {
                    throw new GgufException("Тензор «" + t.name + "» имеет странную размерность: " + nDims);
                }
                t.nDims = nDims;
                t.dims = new long[nDims];
                long elements = 1;
                for (int d = 0; d < nDims; d++) {
                    long dim = in.u64();
                    if (dim <= 0 || dim > (1L << 40)) {
                        throw new GgufException("Тензор «" + t.name + "» имеет битую размерность.");
                    }
                    t.dims[d] = dim;
                    try {
                        elements = Math.multiplyExact(elements, dim);
                    } catch (ArithmeticException e) {
                        throw new GgufException("Тензор «" + t.name + "» слишком большой.");
                    }
                }
                t.elements = elements;
                t.type = in.u32();
                if (t.type < 0 || t.type >= BLOCK.length || BLOCK[t.type] == 0) {
                    throw new GgufException("Неизвестный тип тензора " + t.type + " у «" + t.name + "». Этот GGUF новее движка.");
                }
                int block = BLOCK[t.type];
                int typeSize = TYPE_SIZE[t.type];
                if (elements % block != 0) {
                    throw new GgufException("Тензор «" + t.name + "» не делится на блок квантования.");
                }
                t.byteSize = (elements / block) * typeSize;
                t.offset = in.u64();
                if (t.offset < 0) {
                    throw new GgufException("Битое смещение тензора «" + t.name + "».");
                }
                out.tensors.add(t);

                try {
                    computedParams = Math.addExact(computedParams, elements);
                } catch (ArithmeticException e) {
                    computedParams = Long.MAX_VALUE;
                }
                if (t.byteSize > dominantTypeBytes) {
                    dominantTypeBytes = t.byteSize;
                    dominantType = t.type;
                }
                Matcher m = LAYER_RE.matcher(t.name);
                if (m.find()) {
                    try {
                        maxLayer = Math.max(maxLayer, Integer.parseInt(m.group(1)));
                    } catch (NumberFormatException ignored) {
                    }
                }
            }

            Object alignObj = meta.get("general.alignment");
            long alignment = asLong(alignObj, 32);
            if (alignment <= 0 || alignment > (1 << 20)) {
                alignment = 32;
            }
            out.alignment = alignment;
            long infoEnd = in.pos;
            out.dataStart = align(infoEnd, alignment);
            if (out.dataStart > fileSize) {
                throw new GgufException("Файл обрезан: заголовок GGUF длиннее самого файла.");
            }
            for (Tensor t : out.tensors) {
                long end;
                try {
                    end = Math.addExact(out.dataStart, Math.addExact(t.offset, t.byteSize));
                } catch (ArithmeticException e) {
                    throw new GgufException("Тензор «" + t.name + "» выходит за пределы файла.");
                }
                if (end > fileSize) {
                    throw new GgufException("Тензор «" + t.name + "» выходит за пределы файла. "
                            + "Возможно, это split-GGUF из нескольких частей — такие пока не поддерживаются.");
                }
            }

            String arch = asString(meta.get("general.architecture"));
            if (arch == null || arch.isEmpty()) {
                for (String k : meta.keySet()) {
                    if (k.endsWith(".block_count")) {
                        arch = k.substring(0, k.length() - ".block_count".length());
                        break;
                    }
                }
            }
            out.info.arch = (arch == null || arch.isEmpty()) ? "unknown" : arch;

            String name = asString(meta.get("general.name"));
            if (name == null || name.trim().isEmpty()) {
                name = file.getName().replaceFirst("(?i)\\.gguf$", "");
            }
            out.info.name = name.trim();

            out.info.params = asLong(meta.get("general.parameter_count"), 0);
            if (out.info.params <= 0) {
                out.info.params = computedParams;
            }
            out.info.layers = asLong(meta.get(out.info.arch + ".block_count"), maxLayer + 1);
            if (out.info.layers <= 0) {
                out.info.layers = maxLayer + 1;
            }
            out.info.context = asLong(meta.get(out.info.arch + ".context_length"), 0);
            out.info.embd = asLong(meta.get(out.info.arch + ".embedding_length"), 0);

            long ft = asLong(meta.get("general.file_type"), -1);
            out.info.fileType = (int) ft;
            out.info.quant = quantName((int) ft, dominantType);
            return out;
        } catch (EOFException e) {
            throw new GgufException("Файл неожиданно закончился. Похоже, GGUF битый или недокачанный.");
        }
    }

    /**
     * level 1 — микроинсульт, 2 — овощ, 3 — абсолютный овощ.
     * Возвращает описание уже готового овоща.
     */
    public static Info lobotomize(File input, File output, int level, Progress progress)
            throws IOException, GgufException {
        if (level < 1) level = 1;
        if (level > 3) level = 3;
        Parsed parsed = parse(input);
        Info info = parsed.info;

        double layerChance = level == 1 ? 0.35 : (level == 2 ? 0.70 : 1.0);
        double rowChance = level == 1 ? 0.35 : (level == 2 ? 0.70 : 1.0);

        Set<Integer> chosenLayers = new HashSet<>();
        if (level < 3) {
            // Собираем реально существующие слои с «мозговыми» матрицами и выбираем
            // точную долю (35% / 70%), а не подбрасываем монетку для каждого слоя.
            List<Integer> candidates = new ArrayList<>();
            Set<Integer> seen = new HashSet<>();
            for (Tensor t : parsed.tensors) {
                if (t.nDims < 2 || !looksLikeBrain(t.name)) continue;
                int layer = layerOf(t.name);
                if (layer >= 0 && seen.add(layer)) candidates.add(layer);
            }
            if (candidates.isEmpty()) {
                for (Tensor t : parsed.tensors) {
                    if (t.nDims < 2) continue;
                    int layer = layerOf(t.name);
                    if (layer >= 0 && seen.add(layer)) candidates.add(layer);
                }
            }
            if (!candidates.isEmpty()) {
                Collections.sort(candidates);
                Collections.shuffle(candidates, new Random(
                        0x0B0B0B0DL + level * 1000003L + info.name.hashCode()));
                int pick = (int) Math.max(1, Math.round(candidates.size() * layerChance));
                pick = Math.min(pick, candidates.size());
                chosenLayers.addAll(candidates.subList(0, pick));
            }
        }

        List<Target> targets = new ArrayList<>();
        for (Tensor t : parsed.tensors) {
            if (t.nDims < 2) continue;
            int layer = layerOf(t.name);
            if (level < 3) {
                if (layer < 0 || !chosenLayers.contains(layer)) continue;
                if (!looksLikeBrain(t.name)) continue;
            }
            Target target = makeTarget(t, level, rowChance);
            if (target != null) targets.add(target);
        }
        // На случай экзотической архитектуры: если имена незнакомые — бьём все матрицы выбранных слоёв.
        if (targets.isEmpty() && level < 3) {
            for (Tensor t : parsed.tensors) {
                if (t.nDims < 2) continue;
                int layer = layerOf(t.name);
                if (layer < 0 || !chosenLayers.contains(layer)) continue;
                Target target = makeTarget(t, level, rowChance);
                if (target != null) targets.add(target);
            }
        }
        if (targets.isEmpty()) {
            throw new GgufException("Не нашёл матрицы, которые можно лоботомировать. Модель слишком овощная даже для нас.");
        }

        Collections.sort(targets, new Comparator<Target>() {
            @Override
            public int compare(Target a, Target b) {
                return Long.compare(a.tensor.offset, b.tensor.offset);
            }
        });

        long damageBytes = 0;
        long destroyedRows = 0;
        long totalRows = 0;
        Set<Integer> hitLayers = new HashSet<>();
        for (Target t : targets) {
            damageBytes += t.zeroBytes;
            destroyedRows += t.zeroRows;
            totalRows += t.rows;
            int layer = layerOf(t.tensor.name);
            if (layer >= 0) hitLayers.add(layer);
        }

        File part = new File(output.getParentFile(), output.getName() + ".part");
        if (part.exists() && !part.delete()) {
            throw new IOException("Не могу удалить старый временный файл.");
        }

        long total = input.length();
        try (RandomAccessFile rafIn = new RandomAccessFile(input, "r");
             RandomAccessFile rafOut = new RandomAccessFile(part, "rw")) {
            FileChannel in = rafIn.getChannel();
            FileChannel out = rafOut.getChannel();
            out.truncate(0);
            copyRange(in, out, 0, parsed.dataStart, total, progress, 0, 12,
                    "Копируем пациента в операционную...");
            long pos = parsed.dataStart;
            for (Target target : targets) {
                long tensorStart = parsed.dataStart + target.tensor.offset;
                if (tensorStart > pos) {
                    copyRange(in, out, pos, tensorStart, total, progress, 12, 88,
                            "Удаляем нейроны...");
                }
                long tensorEnd = tensorStart + target.tensor.byteSize;
                writeLobotomized(in, out, target, tensorStart, total, progress);
                pos = tensorEnd;
            }
            if (pos < total) {
                copyRange(in, out, pos, total, total, progress, 90, 99,
                        "Зашиваем череп...");
            }
            if (out.position() != total) {
                if (out.size() < total) {
                    writeZeros(out, total - out.size());
                } else {
                    out.truncate(total);
                }
            }
            out.force(false);
        } catch (Exception e) {
            part.delete();
            if (e instanceof GgufException) throw (GgufException) e;
            if (e instanceof IOException) throw (IOException) e;
            throw new IOException(e.getMessage() == null ? e.toString() : e.getMessage(), e);
        }

        if (output.exists() && !output.delete()) {
            part.delete();
            throw new IOException("Не могу заменить старый файл овоща.");
        }
        if (!part.renameTo(output)) {
            part.delete();
            throw new IOException("Не могу сохранить овоща на диск.");
        }

        info.vegetable = true;
        info.level = level;
        info.levelName = levelName(level);
        info.damageBytes = damageBytes;
        info.damageTotalBytes = total;
        info.destroyedRows = destroyedRows;
        info.totalRows = totalRows;
        info.damageTensors = targets.size();
        info.damageLayers = hitLayers.size();
        info.fileSize = output.length();
        info.fileName = output.getName();
        if (progress != null) progress.onProgress(100, "Овощ готов. Он ничего не понял.");
        return info;
    }

    private static final class Target {
        Tensor tensor;
        long rows;
        long rowBytes;
        boolean allZero;
        boolean[] zeroMask;
        long zeroRows;
        long zeroBytes;
    }

    private static Target makeTarget(Tensor t, int level, double rowChance) {
        if (t.nDims < 2 || t.dims[0] <= 0) return null;
        int block = BLOCK[t.type];
        if (block <= 0 || t.dims[0] % block != 0) return null;
        long rowBytes = (t.dims[0] / block) * TYPE_SIZE[t.type];
        if (rowBytes <= 0) return null;
        long rows = t.elements / t.dims[0];
        if (rows <= 0 || rows > 50_000_000L) return null;
        Target target = new Target();
        target.tensor = t;
        target.rows = rows;
        target.rowBytes = rowBytes;
        if (level >= 3 || rowChance >= 0.999) {
            target.allZero = true;
            target.zeroRows = rows;
            target.zeroBytes = rows * rowBytes;
            return target;
        }
        int n = (int) rows;
        int count = Math.max(1, (int) Math.round(rows * rowChance));
        if (count >= n) {
            target.allZero = true;
            target.zeroRows = rows;
            target.zeroBytes = rows * rowBytes;
            return target;
        }
        boolean[] mask = new boolean[n];
        Random r = new Random(0x51A5A5A5L + level * 131L + t.name.hashCode() * 17L);
        int made = 0;
        while (made < count) {
            int idx = r.nextInt(n);
            if (!mask[idx]) {
                mask[idx] = true;
                made++;
            }
        }
        target.zeroMask = mask;
        target.zeroRows = count;
        target.zeroBytes = (long) count * rowBytes;
        return target;
    }

    private static void writeLobotomized(FileChannel in, FileChannel out, Target target,
                                         long tensorStart, long total, Progress progress)
            throws IOException {
        if (target.allZero) {
            writeZeros(out, target.rows * target.rowBytes);
            report(progress, out.position(), total, 12, 99, "Удаляем нейроны...");
            return;
        }
        long row = 0;
        while (row < target.rows) {
            if (target.zeroMask[(int) row]) {
                long start = row;
                while (row < target.rows && target.zeroMask[(int) row]) row++;
                writeZeros(out, (row - start) * target.rowBytes);
            } else {
                long start = row;
                while (row < target.rows && !target.zeroMask[(int) row]) row++;
                copyRange(in, out, tensorStart + start * target.rowBytes,
                        tensorStart + row * target.rowBytes, total, progress, 12, 99,
                        "Удаляем нейроны...");
            }
        }
    }

    private static void copyRange(FileChannel in, FileChannel out, long start, long end,
                                  long total, Progress progress, int p0, int p1, String msg)
            throws IOException {
        if (end <= start) return;
        in.position(start);
        long left = end - start;
        ByteBuffer buf = ByteBuffer.allocate(1 << 20);
        while (left > 0) {
            buf.clear();
            buf.limit((int) Math.min(buf.capacity(), left));
            int n = in.read(buf);
            if (n < 0) throw new EOFException("Файл закончился во время операции.");
            buf.flip();
            while (buf.hasRemaining()) out.write(buf);
            left -= n;
            report(progress, out.position(), total, p0, p1, msg);
        }
    }

    private static final ByteBuffer ZERO = ByteBuffer.allocate(1 << 20);

    private static void writeZeros(FileChannel out, long count) throws IOException {
        long left = count;
        while (left > 0) {
            ZERO.clear();
            ZERO.limit((int) Math.min(ZERO.capacity(), left));
            int n = out.write(ZERO);
            if (n <= 0) throw new IOException("Не удалось записать нули.");
            left -= n;
        }
    }

    private static long lastReportAt = 0;
    private static int lastReportPct = -1;

    private static void report(Progress p, long done, long total, int p0, int p1, String msg) {
        if (p == null || total <= 0) return;
        int raw = (int) Math.max(0, Math.min(100, done * 100 / total));
        int pct = p0 + (p1 - p0) * raw / 100;
        long now = System.currentTimeMillis();
        if (pct == lastReportPct && now - lastReportAt < 120) return;
        if (now - lastReportAt < 60 && pct < 100) return;
        lastReportAt = now;
        lastReportPct = pct;
        p.onProgress(Math.max(0, Math.min(100, pct)), msg);
    }

    private static Object readMetaValue(CountingInput in, String key, int type, Map<String, Object> meta)
            throws IOException, GgufException {
        switch (type) {
            case 0: return (int) in.u8();
            case 1: return (int) (byte) in.u8();
            case 2: return (int) in.u16();
            case 3: return (int) (short) in.u16();
            case 4: return in.u32() & 0xFFFFFFFFL;
            case 5: return in.u32();
            case 6: return Float.intBitsToFloat(in.u32());
            case 7: return in.u8() != 0;
            case 8: {
                if (wantedString(key)) {
                    return in.string(32 << 20);
                }
                long len = in.u64();
                if (len < 0) throw new GgufException("Битые метаданные.");
                in.skipFully(len);
                return null;
            }
            case 9: {
                int elemType = in.u32();
                long count = in.u64();
                if (count < 0 || count > 200_000_000L) {
                    throw new GgufException("Слишком большой массив в метаданных.");
                }
                skipArray(in, elemType, count);
                return null;
            }
            case 10: return in.u64();
            case 11: return in.u64();
            case 12: return Double.longBitsToDouble(in.u64());
            default:
                throw new GgufException("Неизвестный тип метаданных: " + type);
        }
    }

    private static boolean wantedString(String key) {
        return key.startsWith("general.") || key.endsWith(".name");
    }

    private static void skipArray(CountingInput in, int type, long count)
            throws IOException, GgufException {
        int fixed = fixedSize(type);
        if (fixed > 0) {
            try {
                in.skipFully(Math.multiplyExact(count, fixed));
            } catch (ArithmeticException e) {
                throw new GgufException("Битый размер массива метаданных.");
            }
            return;
        }
        if (type == 8) {
            for (long i = 0; i < count; i++) {
                long len = in.u64();
                if (len < 0) throw new GgufException("Битые метаданные.");
                in.skipFully(len);
            }
            return;
        }
        if (type == 9) {
            for (long i = 0; i < count; i++) {
                int elem = in.u32();
                long n = in.u64();
                if (n < 0 || n > 200_000_000L) throw new GgufException("Битые метаданные.");
                skipArray(in, elem, n);
            }
            return;
        }
        throw new GgufException("Неизвестный тип элемента массива: " + type);
    }

    private static int fixedSize(int type) {
        switch (type) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    }

    private static long align(long v, long a) {
        long rem = v % a;
        return rem == 0 ? v : v + (a - rem);
    }

    private static int layerOf(String name) {
        Matcher m = LAYER_RE.matcher(name);
        if (!m.find()) return -1;
        try {
            return Integer.parseInt(m.group(1));
        } catch (NumberFormatException e) {
            return -1;
        }
    }

    private static boolean looksLikeBrain(String name) {
        return name.contains("attn_") || name.contains("ffn_") || name.contains("ff_");
    }

    public static String levelName(int level) {
        if (level <= 1) return "МИКРОИНСУЛЬТ";
        if (level == 2) return "ОВОЩ";
        return "АБСОЛЮТНЫЙ ОВОЩ";
    }

    private static long asLong(Object o, long def) {
        if (o instanceof Number) return ((Number) o).longValue();
        if (o instanceof Boolean) return ((Boolean) o) ? 1 : 0;
        return def;
    }

    private static String asString(Object o) {
        return o instanceof String ? (String) o : null;
    }

    public static String quantName(int ftype, int dominantType) {
        String[] names = {
                "F32", "F16", "Q4_0", "Q4_1", "Q4_1", "Q4_2", "Q4_3", "Q8_0", "Q5_0", "Q5_1",
                "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K",
                "IQ2_XXS", "IQ2_XS", "Q2_K_S", "IQ3_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S",
                "IQ3_M", "IQ2_S", "IQ2_M", "IQ4_XS", "IQ1_M", "BF16", "Q4_0_4_4", "Q4_0_4_8",
                "Q4_0_8_8", "TQ1_0", "TQ2_0", "MXFP4_MOE", "NVFP4", "Q1_0", "Q2_0", "F8_E4M3"
        };
        if (ftype >= 0 && ftype < names.length) return names[ftype];
        return typeName(dominantType);
    }

    private static String typeName(int type) {
        if (type >= 0 && type < TYPE_NAME.length && BLOCK[type] != 0) return TYPE_NAME[type];
        return "?";
    }

    public static String bytes(long b) {
        if (b >= 1024L * 1024 * 1024) {
            return String.format(Locale.US, "%.2f ГБ", b / (1024.0 * 1024 * 1024));
        }
        if (b >= 1024L * 1024) {
            return String.format(Locale.US, "%.1f МБ", b / (1024.0 * 1024));
        }
        if (b >= 1024) {
            return String.format(Locale.US, "%.1f КБ", b / 1024.0);
        }
        return b + " Б";
    }

    public static String count(long n) {
        if (n >= 1_000_000_000L) return String.format(Locale.US, "%.2fB", n / 1_000_000_000.0);
        if (n >= 1_000_000L) return String.format(Locale.US, "%.0fM", n / 1_000_000.0);
        if (n >= 1_000L) return String.format(Locale.US, "%.1fK", n / 1_000.0);
        return Long.toString(n);
    }

    private static final class CountingInput implements AutoCloseable {
        private final InputStream in;
        long pos = 0;

        CountingInput(InputStream in) {
            this.in = in;
        }

        int u8() throws IOException {
            int v = in.read();
            if (v < 0) throw new EOFException();
            pos++;
            return v;
        }

        int u16() throws IOException {
            int a = u8();
            int b = u8();
            return a | (b << 8);
        }

        int u32() throws IOException {
            int a = u8();
            int b = u8();
            int c = u8();
            int d = u8();
            return a | (b << 8) | (c << 16) | (d << 24);
        }

        long u64() throws IOException {
            long v = 0;
            for (int i = 0; i < 8; i++) {
                v |= ((long) u8()) << (8 * i);
            }
            return v;
        }

        String string(long max) throws IOException, GgufException {
            long len = u64();
            if (len < 0 || len > max || len > Integer.MAX_VALUE) {
                throw new GgufException("Строка в GGUF подозрительно длинная (" + len + ").");
            }
            byte[] bytes = new byte[(int) len];
            readFully(bytes, 0, bytes.length);
            return new String(bytes, StandardCharsets.UTF_8);
        }

        void readFully(byte[] b, int off, int len) throws IOException {
            while (len > 0) {
                int n = in.read(b, off, len);
                if (n < 0) throw new EOFException();
                off += n;
                len -= n;
                pos += n;
            }
        }

        void skipFully(long n) throws IOException {
            if (n < 0) throw new EOFException();
            while (n > 0) {
                long skipped = in.skip(n);
                if (skipped > 0) {
                    pos += skipped;
                    n -= skipped;
                } else {
                    if (in.read() < 0) throw new EOFException();
                    pos++;
                    n--;
                }
            }
        }

        @Override
        public void close() throws IOException {
            in.close();
        }
    }
}

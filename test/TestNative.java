import com.veggie.lobotomy.Gguf;
import com.veggie.lobotomy.NativeLlama;
import java.io.File;

public class TestNative {
    public static void main(String[] args) throws Exception {
        String mode = args.length > 0 ? args[0] : "probe";
        if (mode.equals("probe")) {
            Gguf.Info i = Gguf.probe(new File(args[1]));
            System.out.println("PROBE: name=" + i.name + " arch=" + i.arch + " quant=" + i.quant
                    + " params=" + i.params + " layers=" + i.layers + " ctx=" + i.context
                    + " tensors=" + i.tensorCount + " size=" + i.fileSize + " v=" + i.version);
        } else if (mode.equals("lob")) {
            File in = new File(args[1]);
            File out = new File(args[2]);
            int level = Integer.parseInt(args[3]);
            Gguf.Info v = Gguf.lobotomize(in, out, level, (p, m) -> {});
            System.out.println("VEG: level=" + v.level + " damage=" + (100.0 * v.damageBytes / Math.max(1, v.damageTotalBytes)) + "%"
                    + " bytes=" + v.damageBytes + " rows=" + v.destroyedRows + "/" + v.totalRows
                    + " tensors=" + v.damageTensors + " layers=" + v.damageLayers
                    + " outSize=" + out.length());
            Gguf.Info p = Gguf.probe(out);
            System.out.println("REPROBE: name=" + p.name + " arch=" + p.arch + " tensors=" + p.tensorCount
                    + " params=" + p.params + " v=" + p.version + " size=" + p.fileSize);
        } else if (mode.equals("run")) {
            String path = args[1];
            String prompt = args.length > 2 ? args[2] : "Кто ты?";
            String res = NativeLlama.load(path, 2048, 4, pct -> {});
            System.out.println("LOAD: " + res.replace("\n", " | "));
            if (!res.startsWith("OK\n")) {
                NativeLlama.free();
                return;
            }
            final StringBuilder out = new StringBuilder();
            float temp = args.length > 3 ? Float.parseFloat(args[3]) : 1.0f;
            String sys = args.length > 4 ? args[4] : "Ты — овощ после лоботомии. Отвечай коротко и бессвязно.";
            String status = NativeLlama.generate(prompt,
                    sys,
                    80, temp, 0.95f, 40, 12345,
                    piece -> { out.append(piece); });
            System.out.println("STATUS: " + status);
            System.out.println("OUTPUT: [" + out.toString() + "]");
            NativeLlama.free();
            System.out.println("DONE");
        }
    }
}

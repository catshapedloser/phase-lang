import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

public class BenchCloudRpc {
    static final int MAGIC = 0x43525050;
    static final short VER = 1;

    static long fnv1a64(byte[] p, int off, int len) {
        long h = 0xcbf29ce484222325L;
        for (int i = 0; i < len; i++) {
            h ^= (p[off + i] & 0xFFL);
            h *= 0x100000001b3L;
        }
        return h;
    }

    static int hdrCrc32(byte[] p) {
        int x = 0x811c9dc5;
        for (int i = 0; i < 20; i++) {
            x ^= (p[i] & 0xFF);
            x *= 0x01000193;
        }
        return x;
    }

    static long splitmix64(long x) {
        x += 0x9e3779b97f4a7c15L;
        x = (x ^ (x >>> 30)) * 0xbf58476d1ce4e5b9L;
        x = (x ^ (x >>> 27)) * 0x94d049bb133111ebL;
        return x ^ (x >>> 31);
    }

    static final class Vnode implements Comparable<Vnode> {
        final long k;
        final int s;
        Vnode(long k, int s) { this.k = k; this.s = s; }
        public int compareTo(Vnode o) { return Long.compareUnsigned(this.k, o.k); }
    }

    public static void main(String[] args) {
        final int N = 500_000;
        Vnode[] ring = new Vnode[512];
        int idx = 0;
        for (int s = 0; s < 64; s++) {
            for (int v = 0; v < 8; v++) {
                ring[idx++] = new Vnode(splitmix64((((long) s) << 32) | (long) v), s);
            }
        }
        Arrays.sort(ring);
        long[] ringKeys = new long[512];
        int[] ringShards = new int[512];
        for (int i = 0; i < 512; i++) {
            ringKeys[i] = ring[i].k;
            ringShards[i] = ring[i].s;
        }

        byte[] wire = new byte[64];
        byte[] payload = new byte[32];
        ByteBuffer bb = ByteBuffer.wrap(wire).order(ByteOrder.LITTLE_ENDIAN);
        long[] q = new long[1024];
        int head = 0, tail = 0;
        long fold = 0L;

        long t0 = System.nanoTime();
        for (int i = 0; i < N; i++) {
            for (int b = 0; b < 32; b++) payload[b] = (byte) ((i + b * 17) & 0xFF);
            long ph = fnv1a64(payload, 0, 32);
            bb.putInt(0, MAGIC);
            bb.putShort(4, VER);
            bb.putShort(6, (short) (i & 0xFFFF));
            bb.putInt(8, 1);
            bb.putInt(12, i);
            bb.putInt(16, 32);
            bb.putInt(20, hdrCrc32(wire));
            bb.putLong(24, ph);
            System.arraycopy(payload, 0, wire, 32, 32);

            int rm = bb.getInt(0);
            int rplen = bb.getInt(16);
            int rcrc = bb.getInt(20);
            long rph = bb.getLong(24);
            if (rm != MAGIC || rcrc != hdrCrc32(wire) || fnv1a64(wire, 32, rplen) != rph) {
                throw new RuntimeException("verify failed");
            }
            int lo = 0, hi = 512;
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (Long.compareUnsigned(ringKeys[mid], rph) < 0) lo = mid + 1; else hi = mid;
            }
            if (lo == 512) lo = 0;
            q[head & 1023] = rph ^ (long) ringShards[lo];
            head++;
            fold ^= q[tail & 1023];
            tail++;
        }
        double ms = (System.nanoTime() - t0) / 1e6;
        System.out.printf("lang=Java ms=%.3f checksum=0x%016x frames=%d%n", ms, fold, N);
    }
}

// NanoKV-Comp Verilator testbench.
//
// Builds a sample FP16 KV cache (random, or a file from scale_calculator.py),
// streams it through kv_cache_compressor -> kv_cache_decompressor and checks:
//   1. every compressed word   == C++ golden model (bit exact)
//   2. every decompressed FP16 == C++ golden model (bit exact)
//   3. quantisation error vs the original data (RMSE, max |err|, SNR)
// Random tvalid / tready throttling is applied on both ends.
//
//   ./obj_dir/Vnanokv_tb_top [--frames N] [--seed S] [--in kv.f16] [--stall P]
//                            [--dump DIR] [--trace wave.vcd]
#include "Vnanokv_tb_top.h"
#include "verilated.h"
#if VM_TRACE
#include "verilated_vcd_c.h"
#endif
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// ------------------------------------------------------------------ FP16 helpers
static double h2d(uint16_t h) {
    int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    double v;
    if (e == 0)       v = std::ldexp(m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else              v = std::ldexp(m + 1024, e - 25);
    return s ? -v : v;
}
static uint16_t d2h(double v) {                  // round to nearest even
    uint16_t s = std::signbit(v) ? 0x8000 : 0;
    if (std::isnan(v)) return 0x7E00;
    double a = std::fabs(v);
    if (a >= 65520.0) return s | 0x7C00;
    if (a == 0.0) return s;
    int e; std::frexp(a, &e); int E = e - 1;     // a = 1.f * 2^E
    if (E < -14) return s | (uint16_t)std::nearbyint(std::ldexp(a, 24));
    double m = std::nearbyint(std::ldexp(a, 10 - E));
    if (m == 2048.0) { m = 1024.0; E++; }
    if (E > 15) return s | 0x7C00;
    return s | (uint16_t)((E + 15) << 10) | (uint16_t)((int)m - 1024);
}

// ------------------------------------------------------------------ golden model
// asym64: zp = min, scale = fp16_rne((max - min) / 15) (>= 2^-14, 0 if max == min),
// q = clamp(rint((x - zp) / scale), 0, 15), x' = fp16_rne(q * scale + zp) saturating.
// Every step is exact in double (see DESIGN.md), so this is the same math as
// sw/scale_calculator.py.
struct Model {
    std::vector<uint32_t> words;     // compressed stream
    std::vector<uint16_t> deq;       // decompressed values
};
static uint16_t canon(uint16_t x) {
    if ((x & 0x7C00) == 0x7C00) return (x & 0x8000) | 0x7BFF;
    return x == 0x8000 ? 0 : x;
}
static uint16_t dequant(int q, uint16_t s, uint16_t z) {
    if ((s & 0x7C00) == 0x7C00 || (z & 0x7C00) == 0x7C00) return 0x7E00;
    double sd = ((s & 0x7C00) == 0) ? 0.0 : h2d(s);
    double e = q * sd + h2d(z);
    if (e == 0.0) return 0;
    uint16_t y = d2h(e);
    if ((y & 0x7FFF) == 0x7C00) y = (y & 0x8000) | 0x7BFF;     // saturate
    return y;
}

static Model run_model(const std::vector<uint16_t>& x) {
    Model m;
    for (size_t f = 0; f < x.size() / 64; f++) {
        double v[64], mn = INFINITY, mx = -INFINITY; uint16_t zb = 0; int q[64];
        for (int i = 0; i < 64; i++) {
            uint16_t c = canon(x[f*64 + i]); v[i] = h2d(c);
            if (v[i] < mn) { mn = v[i]; zb = c; }
            if (v[i] > mx) mx = v[i];
        }
        double rng = mx - mn;
        uint16_t s = d2h(rng / 15.0);
        if (rng > 0 && s < 0x0400) s = 0x0400;
        double sd = h2d(s);
        for (int i = 0; i < 64; i++) {
            double r = sd > 0 ? std::nearbyint((v[i] - mn) / sd) : 0.0;
            q[i] = (int)std::fmax(0.0, std::fmin(15.0, r));
            m.deq.push_back(dequant(q[i], s, zb));
        }
        m.words.push_back((uint32_t)zb << 16 | s);
        for (int w = 0; w < 8; w++) {
            uint32_t wd = 0;
            for (int j = 0; j < 8; j++) wd |= (uint32_t)(q[w*8 + j] & 0xF) << (4*j);
            m.words.push_back(wd);
        }
    }
    return m;
}

// ------------------------------------------------------------------ stimulus
static std::vector<uint16_t> make_data(int frames, std::mt19937& rng) {
    std::vector<uint16_t> x;
    std::normal_distribution<double> n01(0, 1);
    std::uniform_real_distribution<double> u(0, 1);
    auto push_block = [&](auto gen) { for (int i = 0; i < 64; i++) x.push_back(gen(i)); };
    // corner blocks: zeros / -0, ties, subnormals, +/-65504, Inf/NaN, narrow range far
    // from zero, a constant block, the double-rounding case, raw bit patterns
    push_block([](int i) { return (uint16_t)(i & 1 ? 0x8000 : 0); });
    push_block([](int i) { return d2h(i == 0 ? 0.0 : i == 1 ? 15.0 : (double)(i % 31) * 0.5); });
    push_block([&](int i) { return (uint16_t)((i * 37) & 0x3FF | (i & 1 ? 0x8000 : 0)); });
    push_block([&](int i) { return d2h(n01(rng) * 1e-4); });
    push_block([&](int i) { return (uint16_t)(i & 1 ? 0x7BFF : 0xFBFF); });
    push_block([&](int i) { return (uint16_t)(i == 5 ? 0x7C00 : i == 9 ? 0xFE00 : d2h(n01(rng))); });
    push_block([&](int i) { return d2h(-60000.0 + 32.0 * (i % 5)); });
    push_block([&](int) { return (uint16_t)0x3C00; });
    push_block([&](int i) { return i == 0 ? (uint16_t)1 : i == 1 ? d2h(15.046875) : i == 2 ? d2h(3.0) : (uint16_t)0x3C00; });
    for (int b = 0; b < 40; b++) push_block([&](int) { return (uint16_t)(rng() & 0xFFFF); });
    // KV-like blocks: Gaussian with a random per-block magnitude and offset, rare outliers
    while ((int)x.size() < frames * 64) {
        double sig = std::pow(10.0, u(rng) * 5 - 3), off = n01(rng) * sig * (u(rng) < 0.3 ? 3 : 0);
        push_block([&](int) { return d2h(off + n01(rng) * sig * (u(rng) < 0.02 ? 8 : 1)); });
    }
    x.resize((size_t)frames * 64);
    return x;
}

int main(int argc, char** argv) {
    int frames = 2000; unsigned seed = 1; double stall = 0.3;
    std::string in_file, dump_dir, trace_file;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto nxt = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--frames") frames = std::stoi(nxt());
        else if (a == "--seed") seed = std::stoul(nxt());
        else if (a == "--in") in_file = nxt();
        else if (a == "--stall") stall = std::stod(nxt());
        else if (a == "--dump") dump_dir = nxt();
        else if (a == "--trace") trace_file = nxt();
        else if (a[0] != '+') { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    std::mt19937 rng(seed);
    std::vector<uint16_t> x;
    if (!in_file.empty()) {
        FILE* fp = std::fopen(in_file.c_str(), "rb");
        if (!fp) { std::perror(in_file.c_str()); return 2; }
        uint16_t v; while (std::fread(&v, 2, 1, fp) == 1) x.push_back(v);
        std::fclose(fp);
        x.resize(x.size() / 64 * 64);
        frames = (int)(x.size() / 64);
    } else {
        x = make_data(frames, rng);
    }
    Model gold = run_model(x);

    Verilated::commandArgs(argc, argv);
    auto* dut = new Vnanokv_tb_top;
#if VM_TRACE
    VerilatedVcdC* tfp = nullptr;
    if (!trace_file.empty()) { Verilated::traceEverOn(true); tfp = new VerilatedVcdC; dut->trace(tfp, 99); tfp->open(trace_file.c_str()); }
#endif
    uint64_t t = 0;
    auto tick = [&]() {
        dut->clk = 0; dut->eval();
#if VM_TRACE
        if (tfp) tfp->dump(t * 2);
#endif
        dut->clk = 1; dut->eval();
#if VM_TRACE
        if (tfp) tfp->dump(t * 2 + 1);
#endif
        t++;
    };
    std::uniform_real_distribution<double> u(0, 1);

    size_t xi = 0, wi = 0, vi = 0, werr = 0, verr = 0;
    std::vector<uint32_t> got_w; std::vector<uint16_t> got_v;
    dut->rst_n = 0; dut->in_tvalid = 0; dut->out_tready = 0;
    for (int i = 0; i < 5; i++) tick();
    dut->rst_n = 1;
    uint64_t t_first = 0, t_last = 0, guard = (uint64_t)frames * 64 * 20 + 10000;

    while (vi < gold.deq.size() && t < guard) {
        // drive inputs for this cycle (AXI rule: hold while valid && !ready)
        if (!(dut->in_tvalid && !dut->in_tready)) {
            bool go = xi < x.size() && u(rng) >= stall;
            dut->in_tvalid = go;
            if (go) { dut->in_tdata = x[xi]; dut->in_tlast = (xi % 64 == 63) && ((xi / 64) % 4 == 3); }
        }
        dut->out_tready = u(rng) >= stall;
        dut->clk = 0; dut->eval();
        // sample handshakes before the rising edge
        bool in_fire = dut->in_tvalid && dut->in_tready;
        if (dut->mid_tvalid && dut->mid_tready) {
            uint32_t w = dut->mid_tdata; got_w.push_back(w);
            bool exp_last = (wi % 9 == 8) && ((wi / 9) % 4 == 3);
            if (wi >= gold.words.size() || w != gold.words[wi] || (bool)dut->mid_tlast != exp_last) {
                if (werr < 10) std::printf("WORD MISMATCH %zu: got %08x exp %08x\n", wi, w, wi < gold.words.size() ? gold.words[wi] : 0);
                werr++;
            }
            wi++;
        }
        if (dut->out_tvalid && dut->out_tready) {
            uint16_t v = dut->out_tdata; got_v.push_back(v);
            if (vi == 0) t_first = t;
            t_last = t;
            bool exp_last = (vi % 64 == 63) && ((vi / 64) % 4 == 3);
            if (v != gold.deq[vi] || (bool)dut->out_tlast != exp_last) {
                if (verr < 10) std::printf("VALUE MISMATCH %zu: got %04x exp %04x (x=%04x)\n", vi, v, gold.deq[vi], x[vi]);
                verr++;
            }
            vi++;
        }
        tick();
        if (in_fire) xi++;
    }

    // quantisation error vs original (finite inputs only)
    double se = 0, ss = 0, maxe = 0; size_t nfin = 0;
    for (size_t i = 0; i < got_v.size(); i++) {
        double r = h2d(canon(x[i])), g = h2d(got_v[i]);
        if (!std::isfinite(h2d(x[i])) || !std::isfinite(g)) continue;
        se += (g - r) * (g - r); ss += r * r; maxe = std::fmax(maxe, std::fabs(g - r)); nfin++;
    }
    double snr = 10 * std::log10(ss / se);
    size_t raw_b = x.size() * 2, cmp_b = gold.words.size() * 4;
    std::printf("NanoKV-Comp Verilator TB: %d frames (%zu values), seed %u, stall %.2f%s%s\n",
                frames, x.size(), seed, stall, in_file.empty() ? "" : ", input ", in_file.c_str());
    std::printf("  compressor   : %zu/%zu words, %zu mismatches, frame_err=%d\n", wi, gold.words.size(), werr, dut->comp_err);
    std::printf("  decompressor : %zu/%zu values, %zu mismatches, frame_err=%d\n", vi, gold.deq.size(), verr, dut->decomp_err);
    std::printf("  bytes        : raw %zu, compressed %zu, ratio %.3fx (%.3f bit/value)\n",
                raw_b, cmp_b, (double)raw_b / cmp_b, 8.0 * cmp_b / x.size());
    std::printf("  quant error  : RMSE %.4g, max |err| %.4g, SNR %.2f dB (%zu finite values)\n",
                std::sqrt(se / nfin), maxe, snr, nfin);
    std::printf("  throughput   : %.3f values/clk end to end (%.1f Mvalue/s at 27 MHz)\n",
                (double)vi / (double)(t_last - t_first + 1), 27.0 * vi / (double)(t_last - t_first + 1));

    if (!dump_dir.empty()) {
        auto wr = [&](const std::string& n, const void* p, size_t sz) {
            FILE* fp = std::fopen((dump_dir + "/" + n).c_str(), "wb"); std::fwrite(p, 1, sz, fp); std::fclose(fp); };
        wr("original.f16", x.data(), x.size() * 2);
        wr("compressed_rtl.bin", got_w.data(), got_w.size() * 4);
        wr("decompressed_rtl.f16", got_v.data(), got_v.size() * 2);
        std::printf("  dumped original.f16, compressed_rtl.bin, decompressed_rtl.f16 to %s\n", dump_dir.c_str());
    }
#if VM_TRACE
    if (tfp) tfp->close();
#endif
    bool ok = werr == 0 && verr == 0 && vi == gold.deq.size() && !dut->comp_err && !dut->decomp_err;
    std::printf(ok ? "TEST PASSED\n" : "TEST FAILED\n");
    dut->final(); delete dut;
    return ok ? 0 : 1;
}

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::array<const char*, 9> kClassNames = {
    "none", "Edge-Ring", "Edge-Loc", "Center", "Loc",
    "Scratch", "Random", "Donut", "Near-full"
};

struct FixtureHeader {
    char magic[4];
    uint32_t n_samples;
    uint32_t height;
    uint32_t width;
    uint32_t n_classes;
    uint32_t cam_h;
    uint32_t cam_w;
};

struct FixtureData {
    FixtureHeader header{};
    std::vector<uint8_t> maps;
    std::vector<int32_t> labels;
    std::vector<float> ref_logits;
    std::vector<float> ref_cam;
};

struct Args {
    std::string model_path;
    std::string fixture_path;
    std::string telemetry_out;
    bool bench = false;
    bool skip_diff_check = false;
    int threads = 0;
    float tol = 1e-4f;
    float quarantine_thresh = 0.75f;
};

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--model" && i + 1 < argc) {
            args.model_path = argv[++i];
        } else if (flag == "--fixture" && i + 1 < argc) {
            args.fixture_path = argv[++i];
        } else if (flag == "--telemetry-out" && i + 1 < argc) {
            args.telemetry_out = argv[++i];
        } else if (flag == "--bench") {
            args.bench = true;
        } else if (flag == "--skip-diff-check") {
            args.skip_diff_check = true;
        } else if (flag == "--threads" && i + 1 < argc) {
            args.threads = std::stoi(argv[++i]);
        } else if (flag == "--tol" && i + 1 < argc) {
            args.tol = std::stof(argv[++i]);
        } else if (flag == "--quarantine-thresh" && i + 1 < argc) {
            args.quarantine_thresh = std::stof(argv[++i]);
        } else if (flag == "--help" || flag == "-h") {
            std::cout
                << "Usage: wafer_infer --model <path> [--fixture <path>] [--bench] "
                << "[--threads N] [--tol FLOAT] [--quarantine-thresh FLOAT] "
                << "[--telemetry-out PATH] [--skip-diff-check]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown or incomplete argument: " + flag);
        }
    }
    if (args.model_path.empty()) {
        throw std::runtime_error("--model <path> is required.");
    }
    return args;
}

template <typename T>
void read_exact(std::ifstream& ifs, std::vector<T>& vec, size_t count) {
    vec.resize(count);
    ifs.read(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!ifs) {
        throw std::runtime_error("Unexpected EOF while reading fixture binary.");
    }
}

FixtureData load_fixture(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open fixture: " + path);
    }

    FixtureData fx;
    ifs.read(reinterpret_cast<char*>(&fx.header), sizeof(FixtureHeader));
    if (!ifs || std::memcmp(fx.header.magic, "WAF1", 4) != 0) {
        throw std::runtime_error("Invalid fixture header magic (expected WAF1).");
    }

    const size_t n = fx.header.n_samples;
    const size_t h = fx.header.height;
    const size_t w = fx.header.width;
    const size_t c = fx.header.n_classes;
    const size_t ch = fx.header.cam_h;
    const size_t cw = fx.header.cam_w;

    read_exact(ifs, fx.maps, n * h * w);
    read_exact(ifs, fx.labels, n);
    read_exact(ifs, fx.ref_logits, n * c);
    read_exact(ifs, fx.ref_cam, n * c * ch * cw);
    return fx;
}

// Exact equivalent of train_baseline.to_3ch_binary:
// (B, H, W) uint8 {0=bg, 1=pass, 2=defect} -> NCHW (B, 3, H, W) float32.
void encode_3ch_binary(const uint8_t* maps, float* out, size_t batch, size_t h, size_t w) {
    const size_t plane = h * w;
    for (size_t b = 0; b < batch; ++b) {
        const uint8_t* src = maps + b * plane;
        float* c0 = out + (b * 3 + 0) * plane;
        float* c1 = out + (b * 3 + 1) * plane;
        float* c2 = out + (b * 3 + 2) * plane;
        for (size_t i = 0; i < plane; ++i) {
            const uint8_t v = src[i];
            c0[i] = (v == 0) ? 1.0f : 0.0f;
            c1[i] = (v == 1) ? 1.0f : 0.0f;
            c2[i] = (v == 2) ? 1.0f : 0.0f;
        }
    }
}

float softmax_conf(const float* logits, size_t n_classes, size_t pred_idx) {
    float max_v = logits[0];
    for (size_t i = 1; i < n_classes; ++i) {
        max_v = std::max(max_v, logits[i]);
    }
    float sum_e = 0.0f;
    for (size_t i = 0; i < n_classes; ++i) {
        sum_e += std::exp(logits[i] - max_v);
    }
    return std::exp(logits[pred_idx] - max_v) / sum_e;
}

double percentile(std::vector<double> vals, double q) {
    if (vals.empty()) {
        return 0.0;
    }
    std::sort(vals.begin(), vals.end());
    const double pos = q * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, vals.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

int run_fixture_check(
    Ort::Session& session,
    const FixtureData& fx,
    const Args& args) {
    const size_t n = fx.header.n_samples;
    const size_t h = fx.header.height;
    const size_t w = fx.header.width;
    const size_t c = fx.header.n_classes;
    const size_t ch = fx.header.cam_h;
    const size_t cw = fx.header.cam_w;
    const size_t cam_per_sample = c * ch * cw;

    std::vector<float> input_buf(n * 3 * h * w);
    encode_3ch_binary(fx.maps.data(), input_buf.data(), n, h, w);

    std::vector<float> logits_out(n * c);
    std::vector<float> cam_out(n * cam_per_sample);

    auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<int64_t, 4> in_shape{
        static_cast<int64_t>(n), 3, static_cast<int64_t>(h), static_cast<int64_t>(w)
    };
    std::array<int64_t, 2> logit_shape{static_cast<int64_t>(n), static_cast<int64_t>(c)};
    std::array<int64_t, 4> cam_shape{
        static_cast<int64_t>(n), static_cast<int64_t>(c),
        static_cast<int64_t>(ch), static_cast<int64_t>(cw)
    };

    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
        mem_info, input_buf.data(), input_buf.size(), in_shape.data(), in_shape.size());
    std::array<Ort::Value, 2> out_tensors{
        Ort::Value::CreateTensor<float>(
            mem_info, logits_out.data(), logits_out.size(), logit_shape.data(), logit_shape.size()),
        Ort::Value::CreateTensor<float>(
            mem_info, cam_out.data(), cam_out.size(), cam_shape.data(), cam_shape.size())
    };

    const std::array<const char*, 1> in_names{"input"};
    const std::array<const char*, 2> out_names{"logits", "cam"};
    const auto t0 = std::chrono::steady_clock::now();
    session.Run(
        Ort::RunOptions{nullptr},
        in_names.data(), &in_tensor, in_names.size(),
        out_names.data(), out_tensors.data(), out_tensors.size());
    const auto t1 = std::chrono::steady_clock::now();
    const double per_wafer_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(n);

    std::cout << "\n=== C++ vs Python ORT Fixture Parity (tol=" << args.tol
              << (args.skip_diff_check ? ", skip-diff-check=true" : "") << ") ===\n";
    std::cout << std::left
              << std::setw(4) << "Idx" << " | "
              << std::setw(10) << "True" << " | "
              << std::setw(10) << "Pred" << " | "
              << std::setw(7) << "Conf%" << " | "
              << std::setw(12) << "MaxLogitDiff" << " | "
              << std::setw(10) << "MaxCAMDiff" << "\n";
    std::cout << std::string(68, '-') << "\n";

    std::ofstream telemetry_fs;
    if (!args.telemetry_out.empty()) {
        telemetry_fs.open(args.telemetry_out, std::ios::out | std::ios::trunc);
        if (!telemetry_fs) {
            throw std::runtime_error("Failed to open telemetry output: " + args.telemetry_out);
        }
    }

    size_t matches = 0;
    size_t auto_accepted = 0;
    size_t quarantined_count = 0;
    size_t clean_cam_omitted = 0;
    size_t jsonl_bytes = 0;
    float global_max_logit = 0.0f;
    float global_max_cam = 0.0f;

    for (size_t i = 0; i < n; ++i) {
        const float* l_got = logits_out.data() + i * c;
        const float* l_ref = fx.ref_logits.data() + i * c;
        const float* cm_got = cam_out.data() + i * cam_per_sample;
        const float* cm_ref = fx.ref_cam.data() + i * cam_per_sample;

        size_t pred = 0;
        size_t ref_pred = 0;
        float max_logit_diff = 0.0f;
        for (size_t k = 0; k < c; ++k) {
            if (l_got[k] > l_got[pred]) pred = k;
            if (l_ref[k] > l_ref[ref_pred]) ref_pred = k;
            max_logit_diff = std::max(max_logit_diff, std::fabs(l_got[k] - l_ref[k]));
        }

        float max_cam_diff = 0.0f;
        for (size_t k = 0; k < cam_per_sample; ++k) {
            max_cam_diff = std::max(max_cam_diff, std::fabs(cm_got[k] - cm_ref[k]));
        }

        global_max_logit = std::max(global_max_logit, max_logit_diff);
        global_max_cam = std::max(global_max_cam, max_cam_diff);

        const bool top1_ok = args.skip_diff_check
                                 ? (static_cast<int32_t>(pred) == fx.labels[i])
                                 : (pred == ref_pred);
        if (top1_ok) {
            ++matches;
        }

        const float conf = softmax_conf(l_got, c, pred);
        const float conf_pct = conf * 100.0f;
        const bool quarantined = (conf < args.quarantine_thresh);
        if (quarantined) {
            ++quarantined_count;
        } else {
            ++auto_accepted;
        }

        const char* true_name = (fx.labels[i] >= 0 && fx.labels[i] < 9) ? kClassNames[fx.labels[i]] : "?";
        const char* pred_name = (pred < 9) ? kClassNames[pred] : "?";
        const bool include_cam = (std::strcmp(pred_name, "none") != 0) || quarantined;
        if (!include_cam) {
            ++clean_cam_omitted;
        }

        std::cout << std::left
                  << std::setw(4) << i << " | "
                  << std::setw(10) << true_name << " | "
                  << std::setw(10) << pred_name << " | "
                  << std::right << std::fixed << std::setprecision(2) << std::setw(6) << conf_pct << "% | "
                  << std::scientific << std::setprecision(2) << std::setw(12) << max_logit_diff << " | "
                  << std::setw(10) << max_cam_diff << "\n";

        if (telemetry_fs.is_open()) {
            const float* pred_cam = cm_got + pred * (ch * cw);
            size_t peak_r = 0;
            size_t peak_c = 0;
            float peak_v = pred_cam[0];
            for (size_t r = 0; r < ch; ++r) {
                for (size_t col = 0; col < cw; ++col) {
                    const float v = pred_cam[r * cw + col];
                    if (v > peak_v) {
                        peak_v = v;
                        peak_r = r;
                        peak_c = col;
                    }
                }
            }

            std::ostringstream line;
            line << std::fixed
                 << "{\"wafer_idx\":" << i
                 << ",\"lot_id\":\"LOT-0001\""
                 << ",\"pred_class\":\"" << pred_name << "\""
                 << ",\"confidence\":" << std::setprecision(6) << conf
                 << ",\"latency_ms\":" << std::setprecision(4) << per_wafer_ms
                 << ",\"quarantined\":" << (quarantined ? "true" : "false")
                 << ",\"cam_peak\":[" << peak_r << "," << peak_c << "]";

            if (include_cam) {
                line << ",\"cam_8x8\":[";
                line << std::setprecision(5);
                for (size_t r = 0; r < ch; ++r) {
                    if (r > 0) line << ",";
                    line << "[";
                    for (size_t col = 0; col < cw; ++col) {
                        if (col > 0) line << ",";
                        line << pred_cam[r * cw + col];
                    }
                    line << "]";
                }
                line << "]";
            }
            line << "}\n";
            const std::string s = line.str();
            telemetry_fs << s;
            jsonl_bytes += s.size();
        }
    }

    if (telemetry_fs.is_open()) {
        telemetry_fs.close();
        std::cout << "\nTelemetry summary (" << args.telemetry_out << "): "
                  << "Auto-accepted: " << auto_accepted
                  << " | Quarantined (< " << std::fixed << std::setprecision(2) << args.quarantine_thresh
                  << "): " << quarantined_count
                  << " | JSONL bytes: " << jsonl_bytes
                  << " | Clean-wafer CAM omitted: " << clean_cam_omitted << "\n";
    }

    const bool diff_ok = args.skip_diff_check
                             ? true
                             : ((global_max_logit < args.tol) && (global_max_cam < args.tol));
    const bool ok = (matches == n) && diff_ok;
    std::cout << std::fixed << std::setprecision(2)
              << "\nTop-1 match: " << matches << "/" << n
              << " | Global max logit diff: " << std::scientific << global_max_logit
              << " | Global max CAM diff: " << global_max_cam
              << " | Status: " << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}

void run_benchmark(Ort::Session& session) {
    struct BenchCfg {
        size_t batch;
        int warmup;
        int iters;
    };
    const std::array<BenchCfg, 3> cfgs{{
        {1, 10, 30},
        {32, 5, 20},
        {256, 2, 10},
    }};

    auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const std::array<const char*, 1> in_names{"input"};
    const std::array<const char*, 2> out_names{"logits", "cam"};

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 2);

    std::cout << "\n=== C++ ORT CPU Steady-State Benchmark (pre-allocated tensors) ===\n";
    std::cout << std::left
              << std::setw(7) << "Batch" << " | "
              << std::setw(9) << "p50 (ms)" << " | "
              << std::setw(9) << "p95 (ms)" << " | "
              << std::setw(9) << "p99 (ms)" << " | "
              << std::setw(11) << "wafers/s" << "\n";
    std::cout << std::string(58, '-') << "\n";

    for (const auto& cfg : cfgs) {
        const size_t b = cfg.batch;
        std::vector<uint8_t> maps(b * 64 * 64);
        for (auto& v : maps) {
            v = static_cast<uint8_t>(dist(rng));
        }

        std::vector<float> input_buf(b * 3 * 64 * 64);
        encode_3ch_binary(maps.data(), input_buf.data(), b, 64, 64);
        std::vector<float> logits_out(b * 9);
        std::vector<float> cam_out(b * 9 * 8 * 8);

        std::array<int64_t, 4> in_shape{static_cast<int64_t>(b), 3, 64, 64};
        std::array<int64_t, 2> logit_shape{static_cast<int64_t>(b), 9};
        std::array<int64_t, 4> cam_shape{static_cast<int64_t>(b), 9, 8, 8};

        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            mem_info, input_buf.data(), input_buf.size(), in_shape.data(), in_shape.size());
        std::array<Ort::Value, 2> out_tensors{
            Ort::Value::CreateTensor<float>(
                mem_info, logits_out.data(), logits_out.size(), logit_shape.data(), logit_shape.size()),
            Ort::Value::CreateTensor<float>(
                mem_info, cam_out.data(), cam_out.size(), cam_shape.data(), cam_shape.size())
        };

        for (int i = 0; i < cfg.warmup; ++i) {
            session.Run(
                Ort::RunOptions{nullptr},
                in_names.data(), &in_tensor, in_names.size(),
                out_names.data(), out_tensors.data(), out_tensors.size());
        }

        std::vector<double> lats;
        lats.reserve(static_cast<size_t>(cfg.iters));
        for (int i = 0; i < cfg.iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            session.Run(
                Ort::RunOptions{nullptr},
                in_names.data(), &in_tensor, in_names.size(),
                out_names.data(), out_tensors.data(), out_tensors.size());
            auto t1 = std::chrono::steady_clock::now();
            lats.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        const double mean_ms = std::accumulate(lats.begin(), lats.end(), 0.0) / static_cast<double>(lats.size());
        const double wps = static_cast<double>(b) / (mean_ms / 1000.0);

        std::cout << std::right << std::fixed
                  << std::setw(7) << b << " | "
                  << std::setprecision(3) << std::setw(9) << percentile(lats, 0.50) << " | "
                  << std::setw(9) << percentile(lats, 0.95) << " | "
                  << std::setw(9) << percentile(lats, 0.99) << " | "
                  << std::setprecision(1) << std::setw(11) << wps << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args args = parse_args(argc, argv);

        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "wafer_infer");
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (args.threads > 0) {
            opts.SetIntraOpNumThreads(args.threads);
        }

        Ort::Session session(env, args.model_path.c_str(), opts);

        int rc = 0;
        if (!args.fixture_path.empty()) {
            FixtureData fx = load_fixture(args.fixture_path);
            rc = run_fixture_check(session, fx, args);
        }
        if (args.bench) {
            run_benchmark(session);
        }
        if (args.fixture_path.empty() && !args.bench) {
            std::cout << "Model loaded successfully: " << args.model_path
                      << " (pass --fixture <path> and/or --bench).\n";
        }
        return rc;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

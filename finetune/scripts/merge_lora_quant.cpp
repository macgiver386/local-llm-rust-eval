// Standalone quantized GGUF LoRA merger (supports 2D, 3D MoE, and split GGUF shards).
// Dequantizes each LoRA-targeted base tensor to F32, adds scale * (lora_b @ lora_a),
// and requantizes directly back to the exact original ggml_type (Q8_0, Q4_K, Q5_K, Q6_K, ...).
// Untouched tensors (including MTP/nextn, norms, embeddings, routers) are copied byte-for-byte.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static std::string get_kv_str(struct gguf_context * ctx, const std::string & key) {
    int id = gguf_find_key(ctx, key.c_str());
    return id < 0 ? "" : std::string(gguf_get_val_str(ctx, id));
}

static float get_kv_f32(struct gguf_context * ctx, const std::string & key) {
    int id = gguf_find_key(ctx, key.c_str());
    return id < 0 ? 0.0f : gguf_get_val_f32(ctx, id);
}

static void write_zeros(std::ofstream & f, size_t n) {
    if (n == 0) return;
    static const char buf[4096] = {0};
    while (n > 0) {
        size_t chunk = n < sizeof(buf) ? n : sizeof(buf);
        f.write(buf, chunk);
        n -= chunk;
    }
}

struct gguf_file {
    struct ggml_context * ctx_meta = nullptr;
    struct gguf_context * ctx_gguf = nullptr;
    std::ifstream f_in;
    std::map<std::string, struct ggml_tensor *> tensors;
    std::vector<std::string> tensor_order;
    float alpha = 0.0f;

    explicit gguf_file(const std::string & fname) : f_in(fname, std::ios::binary) {
        if (!f_in.is_open()) {
            throw std::runtime_error("failed to open: " + fname);
        }
        struct gguf_init_params params = {
            /*.no_alloc =*/ true,
            /*.ctx      =*/ &ctx_meta,
        };
        ctx_gguf = gguf_init_from_file(fname.c_str(), params);
        if (!ctx_gguf) {
            throw std::runtime_error("gguf_init_from_file failed: " + fname);
        }
        alpha = get_kv_f32(ctx_gguf, "adapter.lora.alpha");
        for (struct ggml_tensor * cur = ggml_get_first_tensor(ctx_meta); cur; cur = ggml_get_next_tensor(ctx_meta, cur)) {
            std::string name(cur->name);
            tensors[name] = cur;
            tensor_order.push_back(name);
        }
    }

    struct ggml_tensor * get(const std::string & name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : it->second;
    }

    void read_data(const std::string & name, std::vector<uint8_t> & buf) {
        auto * t = get(name);
        if (!t) throw std::runtime_error("missing tensor: " + name);
        size_t len = ggml_nbytes(t);
        if (buf.size() < len) buf.resize(len);
        int64_t idx = gguf_find_tensor(ctx_gguf, name.c_str());
        size_t off = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, idx);
        f_in.seekg(static_cast<std::streamoff>(off));
        f_in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(len));
        if (!f_in) throw std::runtime_error("read failed for tensor: " + name);
    }

    ~gguf_file() {
        if (ctx_gguf) gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
    }
};

static double rms_f32(const float * x, int64_t n) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double v = x[i];
        s += v * v;
    }
    return std::sqrt(s / static_cast<double>(n));
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <base.gguf> <lora.gguf> <out.gguf> [n_threads=8] [lora_scale=1.0]\n", argv[0]);
        return 1;
    }
    std::string base_path = argv[1];
    std::string lora_path = argv[2];
    std::string out_path  = argv[3];
    int n_threads = argc >= 5 ? std::stoi(argv[4]) : 8;
    float lora_scale = argc >= 6 ? std::stof(argv[5]) : 1.0f;

    printf("Loading base: %s\n", base_path.c_str());
    gguf_file base(base_path);
    printf("Loading lora: %s (alpha=%.2f, scale=%.2f)\n", lora_path.c_str(), base.alpha, lora_scale);
    gguf_file lora(lora_path);
    printf("LoRA alpha=%.2f, tensors=%zu, base tensors=%zu\n", lora.alpha, lora.tensors.size(), base.tensors.size());

    auto arch_base = get_kv_str(base.ctx_gguf, "general.architecture");
    auto arch_lora = get_kv_str(lora.ctx_gguf, "general.architecture");
    if (arch_base != arch_lora) {
        fprintf(stderr, "Arch mismatch: base=%s lora=%s\n", arch_base.c_str(), arch_lora.c_str());
        return 1;
    }

    // Output GGUF preserves exact metadata (including split.* and general.file_type) and exact tensor types!
    struct gguf_context * ctx_out = gguf_init_empty();
    gguf_set_kv(ctx_out, base.ctx_gguf);

    struct ggml_init_params meta_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (base.tensor_order.size() + 16),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * ctx_out_ggml = ggml_init(meta_params);

    struct item {
        struct ggml_tensor * base_t;
        bool merge;
    };
    std::vector<item> items;
    size_t n_to_merge = 0;

    for (const auto & name : base.tensor_order) {
        auto * bt = base.get(name);
        auto * ta = lora.get(name + ".lora_a");
        auto * tb = lora.get(name + ".lora_b");
        if ((ta != nullptr) != (tb != nullptr)) {
            fprintf(stderr, "Incomplete LoRA pair for %s\n", name.c_str());
            return 1;
        }
        bool do_merge = (ta != nullptr);
        if (do_merge) {
            if (ggml_is_quantized(ta->type) || ggml_is_quantized(tb->type)) {
                fprintf(stderr, "Quantized LoRA not supported for %s\n", name.c_str());
                return 1;
            }
            if (ggml_is_quantized(bt->type) && ggml_quantize_requires_imatrix(bt->type)) {
                fprintf(stderr, "Base tensor %s has type %s which requires imatrix!\n",
                        name.c_str(), ggml_type_name(bt->type));
                return 1;
            }
            n_to_merge++;
        }
        struct ggml_tensor * ot = ggml_dup_tensor(ctx_out_ggml, bt);
        ggml_set_name(ot, bt->name);
        gguf_add_tensor(ctx_out, ot);
        items.push_back({bt, do_merge});
    }
    printf("Planned: %zu tensors to merge (requantizing to original type), %zu to copy byte-for-byte\n",
           n_to_merge, items.size() - n_to_merge);
    fflush(stdout);

    std::ofstream fout(out_path, std::ios::binary);
    fout.exceptions(std::ofstream::failbit);
    size_t meta_size = gguf_get_meta_size(ctx_out);
    write_zeros(fout, meta_size);

    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));

    std::vector<uint8_t> read_buf;
    std::vector<uint8_t> out_buf;
    size_t merged_done = 0;

    for (const auto & it : items) {
        auto * bt = it.base_t;
        std::string name(bt->name);
        size_t out_nbytes = ggml_nbytes(bt);

        if (!it.merge) {
            base.read_data(name, read_buf);
            fout.write(reinterpret_cast<const char *>(read_buf.data()), static_cast<std::streamsize>(out_nbytes));
            write_zeros(fout, GGML_PAD(out_nbytes, GGUF_DEFAULT_ALIGNMENT) - out_nbytes);
            continue;
        }

        // Merge tensor in F32, then requantize back to bt->type
        auto * ta = lora.get(name + ".lora_a");
        auto * tb = lora.get(name + ".lora_b");

        struct ggml_init_params p_in = {
            /*.mem_size   =*/ ggml_tensor_overhead() * 8,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        struct ggml_context * ctx_in = ggml_init(p_in);
        struct ggml_tensor * inp_base = ggml_new_tensor(ctx_in, GGML_TYPE_F32, GGML_MAX_DIMS, bt->ne);
        struct ggml_tensor * inp_a    = ggml_dup_tensor(ctx_in, ta);
        struct ggml_tensor * inp_b    = ggml_dup_tensor(ctx_in, tb);
        ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);

        // Load & dequantize base -> F32
        base.read_data(name, read_buf);
        int64_t nels = ggml_nelements(inp_base);
        double base_rms = 0.0;
        if (bt->type != GGML_TYPE_F32) {
            const auto * qtype = ggml_get_type_traits(bt->type);
            std::vector<float> deq(nels);
            qtype->to_float(read_buf.data(), deq.data(), nels);
            if (merged_done < 5) base_rms = rms_f32(deq.data(), nels);
            ggml_backend_tensor_set(inp_base, deq.data(), 0, nels * sizeof(float));
        } else {
            if (merged_done < 5) base_rms = rms_f32(reinterpret_cast<const float *>(read_buf.data()), nels);
            ggml_backend_tensor_set(inp_base, read_buf.data(), 0, nels * sizeof(float));
        }

        // Load LoRA A and B
        lora.read_data(name + ".lora_a", read_buf);
        ggml_backend_tensor_set(inp_a, read_buf.data(), 0, ggml_nbytes(inp_a));
        lora.read_data(name + ".lora_b", read_buf);
        ggml_backend_tensor_set(inp_b, read_buf.data(), 0, ggml_nbytes(inp_b));

        // Build compute graph in F32
        size_t gbuf_sz = ggml_tensor_overhead() * GGML_DEFAULT_GRAPH_SIZE + ggml_graph_overhead();
        std::vector<uint8_t> gbuf(gbuf_sz);
        struct ggml_init_params p_g = {
            /*.mem_size   =*/ gbuf_sz,
            /*.mem_buffer =*/ gbuf.data(),
            /*.no_alloc   =*/ true,
        };
        struct ggml_context * ctx_g = ggml_init(p_g);
        struct ggml_cgraph * gf = ggml_new_graph(ctx_g);

        struct ggml_tensor * delta = ggml_mul_mat(ctx_g,
            ggml_cont(ctx_g, ggml_transpose(ctx_g, ggml_cast(ctx_g, inp_a, GGML_TYPE_F32))),
            ggml_cast(ctx_g, inp_b, GGML_TYPE_F32));

        const float rank = static_cast<float>(inp_b->ne[0]);
        const float scale = lora.alpha > 0.0f ? lora_scale * lora.alpha / rank : lora_scale;
        delta = ggml_scale(ctx_g, delta, scale);
        struct ggml_tensor * merged = ggml_add(ctx_g, delta, inp_base);
        ggml_build_forward_expand(gf, merged);
        ggml_free(ctx_g);

        ggml_gallocr_alloc_graph(allocr, gf);
        ggml_backend_cpu_set_n_threads(backend, n_threads);
        ggml_backend_graph_compute(backend, gf);

        auto * res = ggml_graph_node(gf, -1);
        const float * merged_f32 = reinterpret_cast<const float *>(res->data);

        // Requantize merged_f32 -> bt->type in parallel
        if (out_buf.size() < out_nbytes) out_buf.resize(out_nbytes);
        if (bt->type == GGML_TYPE_F32) {
            std::memcpy(out_buf.data(), merged_f32, out_nbytes);
        } else if (ggml_is_quantized(bt->type)) {
            ggml_quantize_init(bt->type);
            int64_t n_per_row  = bt->ne[0];
            int64_t total_rows = bt->ne[1] * bt->ne[2] * bt->ne[3];
            int nt = n_threads;
            if (total_rows < nt) nt = static_cast<int>(total_rows);
            std::vector<std::thread> workers;
            workers.reserve(nt);
            for (int t = 0; t < nt; ++t) {
                int64_t r0 = (total_rows * t) / nt;
                int64_t r1 = (total_rows * (t + 1)) / nt;
                workers.emplace_back([&, r0, r1]() {
                    ggml_quantize_chunk(bt->type, merged_f32, out_buf.data(),
                                        r0 * n_per_row, r1 - r0, n_per_row, nullptr);
                });
            }
            for (auto & w : workers) w.join();
        } else {
            // F16 or BF16
            const auto * traits = ggml_get_type_traits(bt->type);
            traits->from_float_ref(merged_f32, out_buf.data(), nels);
        }

        if (merged_done < 5 || (merged_done + 1) % 25 == 0 || merged_done + 1 == n_to_merge) {
            if (merged_done < 5) {
                double merged_rms = rms_f32(merged_f32, nels);
                printf("[%3zu/%zu] %-42s [%lld,%lld,%lld] %s scale=%.4f base_rms=%.5f merged_rms=%.5f\n",
                       merged_done + 1, n_to_merge, name.c_str(),
                       (long long)bt->ne[0], (long long)bt->ne[1], (long long)bt->ne[2],
                       ggml_type_name(bt->type), scale, base_rms, merged_rms);
            } else {
                printf("[%3zu/%zu] %-42s [%lld,%lld,%lld] %s scale=%.4f\n",
                       merged_done + 1, n_to_merge, name.c_str(),
                       (long long)bt->ne[0], (long long)bt->ne[1], (long long)bt->ne[2],
                       ggml_type_name(bt->type), scale);
            }
            fflush(stdout);
        }

        fout.write(reinterpret_cast<const char *>(out_buf.data()), static_cast<std::streamsize>(out_nbytes));
        write_zeros(fout, GGML_PAD(out_nbytes, GGUF_DEFAULT_ALIGNMENT) - out_nbytes);

        ggml_free(ctx_in);
        ggml_backend_buffer_free(buf_in);
        merged_done++;
    }

    // Write final header metadata at offset 0
    std::vector<uint8_t> meta_buf(gguf_get_meta_size(ctx_out));
    gguf_get_meta_data(ctx_out, meta_buf.data());
    fout.seekp(0);
    fout.write(reinterpret_cast<const char *>(meta_buf.data()), static_cast<std::streamsize>(meta_buf.size()));
    fout.close();

    printf("DONE! Merged %zu/%zu LoRA tensors into %s\n", merged_done, n_to_merge, out_path.c_str());

    ggml_gallocr_free(allocr);
    ggml_backend_free(backend);
    gguf_free(ctx_out);
    ggml_free(ctx_out_ggml);
    return 0;
}

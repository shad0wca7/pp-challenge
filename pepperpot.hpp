// D1-2B Q8_0 on one Arc A310. Include from the b13673 SYCL graph executor.
// Other graphs keep the stock path. No state is shared between graph executions.
#include "element_wise.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool d1_enabled() {
    static const bool enabled = [] {
        const char *f = std::getenv("D1_PEPPERPOT");
        return f && std::strcmp(f, "1") == 0;
    }();
    return enabled;
}

// X [tokens,k] @ W.T [k,m] -> Y [tokens,m].
// W is physically [m,k] so tag::ba is a view, not a reorder.
#if GGML_SYCL_DNNL && defined(GGML_SYCL_F16)
static void d1_mm2d(ggml_backend_sycl_context &ctx, ggml_tensor *dst, sycl::half *x, const queue_ptr &q) {
    const auto *w = dst->src[0];
    const int m = dst->ne[0], n = dst->ne[1], k = w->ne[0];
    GGML_ASSERT(w->ne[1] == m && (((m == 7680 || m == 6144) && k == 2048) || (m == 2048 && k == 7680)));
    GGML_ASSERT(ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device()));
    auto cast = ggml_get_to_fp16_sycl(w->type, dst);
    GGML_ASSERT(cast);
    ggml_sycl_pool_alloc<sycl::half> tmp(ctx.pool(), m * k);
    cast(w->data, tmp.get(), m * k, q);
    auto stream = ctx.stream_dnnl(q);
    auto eng = ctx.engine_dnnl(q);
    using M = dnnl::memory;
    using T = M::data_type;
    using F = M::format_tag;
    const auto xd = M::desc({n, k}, T::f16, F::ab);
    const auto wd = M::desc({k, m}, T::f16, F::ba);
    const auto yd = M::desc({n, m}, T::f32, F::ab);
    dnnl::primitive_attr attr;
    attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    attr.set_fpmath_mode(dnnl::fpmath_mode::f16);
    const auto pd = dnnl::matmul::primitive_desc(eng, xd, wd, yd, attr);
    const auto sd = pd.scratchpad_desc();
    ggml_sycl_pool_alloc<uint8_t> scratch(ctx.pool());
    void *sp = sd.get_size() > 0 ? scratch.alloc(sd.get_size()) : nullptr;
    auto mul = dnnl::matmul(pd);
    std::unordered_map<int, M> args;
    args.emplace(DNNL_ARG_SRC, M(xd, eng, x));
    args.emplace(DNNL_ARG_WEIGHTS, M(wd, eng, tmp.get()));
    args.emplace(DNNL_ARG_DST, M(yd, eng, dst->data));
    args.emplace(DNNL_ARG_SCRATCHPAD, M(sd, eng, sp));
    mul.execute(stream, args);
}
#endif

// Only the wide B/C/X input projection. The three views and the convolution
// still consume the original FP32 output buffer in the unmodified graph.
static bool d1_sc_input(ggml_backend_sycl_context &ctx, ggml_tensor *m) {
#if !defined(GGML_SYCL_F16) || !GGML_SYCL_DNNL
    return false;
#else
    if (m->ne[0] != 6144 || !d1_enabled())
        return false;
    static const bool enabled = [] {
        const char *f = std::getenv("D1_PEPPERPOT_SC");
        return f && std::strcmp(f, "1") == 0;
    }();
    if (!enabled || g_ggml_sycl_enable_graph || !g_ggml_sycl_enable_fusion || !g_ggml_sycl_enable_dnn ||
        g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F16 || ggml_sycl_info().device_count != 1)
        return false;
    auto *w = m->src[0], *x = m->src[1];
    const int64_t n = m->ne[1];
    if (!w || !x || n < 64 || n > 8192)
        return false;

    // D1 has 13 short-convolution layers: block zero and odd blocks 1..23.
    int layer = -1;
    if (std::sscanf(w->name, "blk.%2d", &layer) != 1 || layer < 0 || layer > 23 || (layer && !(layer & 1)))
        return false;
    char name[64];
    std::snprintf(name, sizeof(name), "blk.%d.shortconv.in_proj.weight", layer);
    if (std::strcmp(w->name, name) != 0)
        return false;
    auto ok = [](ggml_tensor *t, ggml_type type, int64_t dim, int64_t rows) {
        return t && t->type == type && t->ne[0] == dim && t->ne[1] == rows && t->ne[2] == 1 && t->ne[3] == 1 &&
               t->data && t->buffer && ggml_backend_buffer_is_sycl(t->buffer) && ggml_is_contiguous(t) &&
               ((uintptr_t)t->data % 16 == 0);
    };
    if (!ok(x, GGML_TYPE_F32, 2048, n) || !ok(w, GGML_TYPE_Q8_0, 2048, 6144) ||
        !ok(m, GGML_TYPE_F32, 6144, n) || !ggml_sycl_src1_f16_ok(m) ||
        ggml_prec_get_acc(m) != GGML_PREC_UNDEFINED || can_use_mul_mat_vec_q(ctx.device, w, x, m) ||
        can_use_mul_mat_q(w, x, m) || can_use_dequantize_mul_mat_vec(w, x, m) ||
        !ggml_sycl_dnnl_has_optimized_gemm(ctx.device))
        return false;
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    auto q = ctx.stream();
    if (!q->is_in_order())
        return false;
    auto cast = ggml_get_to_fp16_sycl(GGML_TYPE_F32, m);
    if (!cast || !ggml_get_to_fp16_sycl(w->type, m))
        return false;
    ggml_sycl_pool_alloc<sycl::half> packed(ctx.pool(), 2048 * n);
    cast(x->data, packed.get(), 2048 * n, q);
    d1_mm2d(ctx, m, packed.get(), q);
    static const bool announced = [] {
        std::fputs("D1 Pepperpot: 2D shortconv input active\n", stderr);
        return true;
    }();
    (void)announced;
    return true;
#endif
}

static bool d1_run(ggml_backend_sycl_context &ctx, ggml_cgraph *graph, int i) {
#if !defined(GGML_SYCL_F16) || !GGML_SYCL_DNNL
    return false;
#else
    if (!d1_enabled() || g_ggml_sycl_enable_graph || !g_ggml_sycl_enable_fusion || !g_ggml_sycl_enable_dnn ||
        g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F16 || ggml_sycl_info().device_count != 1 ||
        i + 3 >= graph->n_nodes ||
        !ggml_can_fuse_subgraph(graph, i, {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT},
                                {i + 3}))
        return false;
    auto *a = graph->nodes[i], *b = graph->nodes[i + 1], *glu = graph->nodes[i + 2], *out = graph->nodes[i + 3];
    auto *x = a->src[1];
    auto *g = glu->src[0], *u = glu->src[1];
    if (!((g == a && u == b) || (g == b && u == a)) || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
        b->src[1] != x || out->src[1] != glu || x->ne[1] < 64 || x->ne[1] > 8192 ||
        !std::strstr(g->src[0]->name, "ffn_gate.weight") || !std::strstr(u->src[0]->name, "ffn_up.weight") ||
        !std::strstr(out->src[0]->name, "ffn_down.weight"))
        return false;
    auto ok = [](ggml_tensor *t, ggml_type type, int64_t w, int64_t n) {
        return t && t->type == type && t->ne[0] == w && t->ne[1] == n && t->ne[2] == 1 && t->ne[3] == 1 &&
               t->data && t->buffer && ggml_backend_buffer_is_sycl(t->buffer) && ggml_is_contiguous(t) &&
               ((uintptr_t)t->data % 16 == 0);
    };
    const int64_t n = x->ne[1];
    if (!ok(x, GGML_TYPE_F32, 2048, n) || !ok(glu, GGML_TYPE_F32, 7680, n))
        return false;
    for (auto *m : {a, b, out}) {
        if (!ok(m, GGML_TYPE_F32, m == out ? 2048 : 7680, n) ||
            !ok(m->src[0], GGML_TYPE_Q8_0, m == out ? 7680 : 2048, m == out ? 2048 : 7680) ||
            !ggml_sycl_src1_f16_ok(m) || ggml_prec_get_acc(m) != GGML_PREC_UNDEFINED ||
            can_use_mul_mat_vec_q(ctx.device, m->src[0], m->src[1], m) ||
            can_use_mul_mat_q(m->src[0], m->src[1], m) || can_use_dequantize_mul_mat_vec(m->src[0], m->src[1], m))
            return false;
    }
    if (!ggml_sycl_dnnl_has_optimized_gemm(ctx.device))
        return false;
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    auto q = ctx.stream();
    if (!q->is_in_order())
        return false;
    auto mm = [&](ggml_tensor *dst, sycl::half *data) { d1_mm2d(ctx, dst, data, q); };
    {
        ggml_sycl_pool_alloc<sycl::half> packed(ctx.pool(), 2048 * n);
        auto cast = ggml_get_to_fp16_sycl(GGML_TYPE_F32, a);
        GGML_ASSERT(cast);
        cast(x->data, packed.get(), 2048 * n, q);
        mm(a, packed.get());
        mm(b, packed.get());
    }
    {
        // No change to gate arithmetic, weights or accumulation. Round once, at the old conversion point.
        ggml_sycl_pool_alloc<sycl::half> z(ctx.pool(), 7680 * n);
        auto *gx = (const sycl::float4 *)g->data, *ux = (const sycl::float4 *)u->data;
        auto *y = (sycl::half4 *)z.get();
        q->parallel_for(sycl::range<1>(size_t(7680 * n / 4)), [=](sycl::id<1> id) {
            const auto j = id[0];
            const sycl::float4 v = gx[j], w = ux[j];
            sycl::float4 f;
#pragma unroll
            for (int t = 0; t < 4; t++)
                f[t] = op_silu(float(v[t])) * float(w[t]);
            y[j] = f.convert<sycl::half, sycl::rounding_mode::automatic>();
        });
        mm(out, z.get());
    }

    static const bool announced = [] {
        std::fputs("D1 Pepperpot: 2D FFN active\n", stderr);
        return true;
    }();
    (void)announced;
    return true;
#endif
}

struct d1_proj {
    ggml_sycl_pool_alloc<sycl::half> buf;
    ggml_tensor *origin = nullptr;
    void *address = nullptr;
    int layer = -1, piece = 0;
    int64_t length = 0;
    explicit d1_proj(ggml_backend_sycl_context &ctx) : buf(ctx.pool()) {}
    // Reuse only Q -> K -> V -> gate with exactly the same input in this layer.
    bool take(ggml_backend_sycl_context &ctx, ggml_tensor *m) {
#if !defined(GGML_SYCL_F16) || !GGML_SYCL_DNNL
        return false;
#else
        if (!d1_enabled() || g_ggml_sycl_enable_graph || !g_ggml_sycl_enable_fusion || !g_ggml_sycl_enable_dnn ||
            g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F16 ||
            ggml_sycl_info().device_count != 1 || !ctx.stream()->is_in_order())
            return false;
        auto *x = m->src[1], *w = m->src[0];
        if (!w || !x || !std::strstr(w->name, ".attn_"))
            return false;
        int l = -1, idx = 0;
        if (std::sscanf(w->name, "blk.%d.attn_%n", &l, &idx) != 1 || idx < 1 || l < 0 || l > 23)
            return false;
        const char *names[] = {"q.weight", "k.weight", "v.weight", "gate.weight"};
        const int widths[] = {2048, 512, 512, 16};
        int p = 0;
        while (p < 4 && std::strcmp(w->name + idx, names[p]))
            p++;
        if (p == 4)
            return false;
        const int64_t n = x->ne[1];
        if (n < 64 || n > 8192 || (length != 0 && n != length))
            return false;
        if (p != 0 && (piece != p || l != layer || origin != x || address != x->data))
            return false;
        auto ok = [](ggml_tensor *t, ggml_type type, int64_t dim, int64_t rows) {
            return t && t->type == type && t->ne[0] == dim && t->ne[1] == rows && t->ne[2] == 1 && t->ne[3] == 1 &&
                   t->data && t->buffer && ggml_backend_buffer_is_sycl(t->buffer) && ggml_is_contiguous(t) &&
                   ((uintptr_t)t->data % 16 == 0);
        };
        if (!ok(x, GGML_TYPE_F32, 2048, n) || !ok(w, GGML_TYPE_Q8_0, 2048, widths[p]) ||
            !ok(m, GGML_TYPE_F32, widths[p], n) || !ggml_sycl_src1_f16_ok(m) ||
            ggml_prec_get_acc(m) != GGML_PREC_UNDEFINED || can_use_mul_mat_vec_q(ctx.device, w, x, m) ||
            can_use_mul_mat_q(w, x, m) || can_use_dequantize_mul_mat_vec(w, x, m))
            return false;
        SYCL_CHECK(ggml_sycl_set_device(ctx.device));
        if (p == 0) {
            auto cast = ggml_get_to_fp16_sycl(GGML_TYPE_F32, m);
            if (!cast)
                return false;
            if (!length) {
                buf.alloc(2048 * n);
                length = n;
            }
            layer = l;
            origin = x;
            address = x->data;
            cast(x->data, buf.get(), 2048 * n, ctx.stream());
        }
        ggml_tensor src = *x, prod = *m;
        src.data = buf.get();
        src.type = GGML_TYPE_F16;
        src.nb[0] = sizeof(sycl::half);
        for (int j = 1; j < 4; j++)
            src.nb[j] = src.nb[j - 1] * src.ne[j - 1];
        prod.src[1] = &src;
        ggml_sycl_op_mul_mat<no_quantize_q8_1>(ctx, w, &src, &prod, ggml_sycl_op_mul_mat_sycl);
        piece = p + 1;
        if (piece == 4) {

            static const bool announced = [] {
                std::fputs("D1 Pepperpot: projection reuse active\n", stderr);
                return true;
            }();
            (void)announced;
            origin = nullptr;
            address = nullptr;
            piece = 0;
            layer = -1;
        }
        return true;
#endif
    }
};

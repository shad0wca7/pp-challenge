"""Apply the D1 fast path to a clean b13673 source tree only."""
from pathlib import Path
import hashlib

src = Path("src/ggml/src/ggml-sycl/ggml-sycl.cpp")
b = src.read_bytes()
if hashlib.sha256(b).hexdigest() != "b187520fb663ef99be3a7cc37d224f3a2cf868adb720a863f66a144aca7420b4":
    raise SystemExit("expected clean b13673 ggml-sycl.cpp")
s = b.decode()


def add(key, extra):
    global s
    if s.count(key) != 1:
        raise SystemExit("unexpected insertion point: " + key)
    s = s.replace(key, extra + key)


add('static void ggml_backend_sycl_graph_compute_impl(ggml_backend_sycl_context * sycl_ctx, ggml_cgraph * cgraph) {','#include "pepperpot.hpp"\n')
add('    ggml_sycl_conv_window_match conv_window;', '    d1_proj projections(*sycl_ctx);\n')
add('        if (node->op == GGML_OP_MUL_MAT && ggml_sycl_mul_mat_glu_fused(*sycl_ctx, cgraph, i)) {','''        if (node->op == GGML_OP_MUL_MAT && projections.take(*sycl_ctx, node)) { continue; }
        if (node->op == GGML_OP_MUL_MAT && d1_sc_input(*sycl_ctx, node)) { continue; }
        if (node->op == GGML_OP_MUL_MAT && d1_run(*sycl_ctx, cgraph, i)) {
            i += 3;
            continue;
        }
''')
src.write_text(s)

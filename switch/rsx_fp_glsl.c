/*
 * Switch Milestone 3C: Translates rsx_fp_decompile() HLSL output into
 * OpenGL 4.3 Core GLSL so Ratchet & Clank's real NV40 fragment programs
 * (Bink YUV, 3D lighting, materials, alpha-cutout, UI) execute natively
 * on the Nintendo Switch GPU.
 */
#include "libs/video/rsx_fp_decompiler.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

typedef struct {
    char*  buf;
    size_t len;
    size_t cap;
} StrBuf;

static void sb_append_n(StrBuf* sb, const char* s, size_t n)
{
    if (sb->len + n + 1 > sb->cap) {
        size_t ncap = sb->cap ? sb->cap * 2 : 32768;
        while (ncap < sb->len + n + 1) ncap *= 2;
        char* nb = (char*)realloc(sb->buf, ncap);
        if (!nb) return;
        sb->buf = nb;
        sb->cap = ncap;
    }
    memcpy(sb->buf + sb->len, s, n);
    sb->len += n;
    sb->buf[sb->len] = '\0';
}

static void sb_append(StrBuf* sb, const char* s)
{
    sb_append_n(sb, s, strlen(s));
}

static int is_ident_char(char c)
{
    return isalnum((unsigned char)c) || c == '_';
}

static const char* skip_spaces(const char* p)
{
    while (*p == ' ' || *p == '\t') p++;
    return p;
}

static const char* cmp_op_to_glsl(const char* p, size_t* op_len)
{
    if (p[0] == '<' && p[1] == '=') { *op_len = 2; return "lessThanEqual"; }
    if (p[0] == '>' && p[1] == '=') { *op_len = 2; return "greaterThanEqual"; }
    if (p[0] == '=' && p[1] == '=') { *op_len = 2; return "equal"; }
    if (p[0] == '!' && p[1] == '=') { *op_len = 2; return "notEqual"; }
    if (p[0] == '<')                { *op_len = 1; return "lessThan"; }
    if (p[0] == '>')                { *op_len = 1; return "greaterThan"; }
    return NULL;
}

/* Recursively translate an HLSL sub-expression into GLSL (used inside vec comparisons & tex calls). */
static void translate_slice(const char* start, size_t len, StrBuf* out);

/* Match `(_p.<m> != 0.0) ? _v.<m> : <reg>[<idx>].<m>` -> `mix(<reg>[<idx>].<m>, _v.<m>, notEqual(_p.<m>, vecN(0.0)))` */
static const char* try_convert_pred_write(const char* p, StrBuf* out)
{
    if (strncmp(p, "(_p.", 4) != 0) return NULL;
    const char* m_start = p + 4;
    const char* m_end = m_start;
    while (*m_end == 'x' || *m_end == 'y' || *m_end == 'z' || *m_end == 'w') m_end++;
    size_t mlen = (size_t)(m_end - m_start);
    if (mlen == 0 || mlen > 4) return NULL;
    if (mlen == 1) return NULL; /* scalar `(_p.x != 0.0) ? ...` is already valid GLSL */
    if (strncmp(m_end, " != 0.0) ? ", 11) != 0) return NULL;

    const char* true_start = m_end + 11;
    const char* colon = strstr(true_start, " : ");
    if (!colon) return NULL;
    const char* false_start = colon + 3;
    const char* semi = strchr(false_start, ';');
    if (!semi) return NULL;

    char m[8];
    memcpy(m, m_start, mlen);
    m[mlen] = '\0';

    char buf[64];
    sb_append(out, "mix(");
    sb_append_n(out, false_start, (size_t)(semi - false_start));
    sb_append(out, ", ");
    sb_append_n(out, true_start, (size_t)(colon - true_start));
    snprintf(buf, sizeof(buf), ", notEqual(_p.%s, vec%zu(0.0)))", m, mlen);
    sb_append(out, buf);
    return semi;
}

/* Match `(float4)((ccN).<swz> <op> (float4)0)` or `(float4)(ccN.<swz> <op> (float4)0)` */
static const char* try_convert_cc_vec_cmp(const char* p, StrBuf* out)
{
    if (strncmp(p, "(float4)(", 9) != 0) return NULL;
    const char* s = p + 9;
    if (strncmp(s, "(cc", 3) != 0 && strncmp(s, "cc", 2) != 0) return NULL;
    const char* q = s;
    while (*q && *q != ' ' && *q != '<' && *q != '>' && *q != '=' && *q != '!') q++;
    const char* lhs_end = q;
    const char* op_p = skip_spaces(q);
    size_t op_len = 0;
    const char* fn = cmp_op_to_glsl(op_p, &op_len);
    if (!fn) return NULL;
    const char* rhs_p = skip_spaces(op_p + op_len);
    size_t rhs_len = 0;
    if (strncmp(rhs_p, "(float4)0.0)", 12) == 0) rhs_len = 12;
    else if (strncmp(rhs_p, "(float4)0)", 10) == 0) rhs_len = 10;
    else if (strncmp(rhs_p, "0.0)", 4) == 0) rhs_len = 4;
    else if (strncmp(rhs_p, "0)", 2) == 0) rhs_len = 2;
    else return NULL;

    sb_append(out, "vec4(");
    sb_append(out, fn);
    sb_append(out, "(");
    sb_append_n(out, s, (size_t)(lhs_end - s));
    sb_append(out, ", vec4(0.0)))");
    return rhs_p + rhs_len;
}

/* Match `(float4)((A) <op> (B))` -> `vec4(fn((A), (B)))` */
static const char* try_convert_vec_cmp(const char* p, StrBuf* out)
{
    if (strncmp(p, "(float4)((", 10) != 0) return NULL;
    const char* a_start = p + 9;
    int depth = 0;
    const char* q = a_start;
    while (*q) {
        if (*q == '(') depth++;
        else if (*q == ')') { depth--; if (depth == 0) break; }
        q++;
    }
    if (*q != ')') return NULL;
    const char* op_p = skip_spaces(q + 1);
    size_t op_len = 0;
    const char* fn = cmp_op_to_glsl(op_p, &op_len);
    if (!fn) return NULL;

    const char* b_start = skip_spaces(op_p + op_len);
    if (*b_start != '(') return NULL;
    depth = 0;
    const char* b_end = b_start;
    while (*b_end) {
        if (*b_end == '(') depth++;
        else if (*b_end == ')') { depth--; if (depth == 0) break; }
        b_end++;
    }
    if (*b_end != ')' || b_end[1] != ')') return NULL;

    sb_append(out, "vec4(");
    sb_append(out, fn);
    sb_append(out, "(");
    translate_slice(a_start, (size_t)(q - a_start + 1), out);
    sb_append(out, ", ");
    translate_slice(b_start, (size_t)(b_end - b_start + 1), out);
    sb_append(out, "))");
    return b_end + 2;
}

/* Match `any(ccN.<swz> <op> (float4)0)` -> `any(fn(ccN.<swz>, vec4(0.0)))` */
static const char* try_convert_any_cc(const char* p, StrBuf* out)
{
    if (strncmp(p, "any(cc", 6) != 0 && strncmp(p, "any((cc", 7) != 0) return NULL;
    const char* q = p + 4;
    while (*q && *q != ' ' && *q != '<' && *q != '>' && *q != '=' && *q != '!') q++;
    const char* lhs_end = q;
    const char* op_p = skip_spaces(q);
    size_t op_len = 0;
    const char* fn = cmp_op_to_glsl(op_p, &op_len);
    if (!fn) return NULL;
    const char* rhs_p = skip_spaces(op_p + op_len);
    size_t rhs_len = 0;
    if (strncmp(rhs_p, "(float4)0.0)", 12) == 0) rhs_len = 12;
    else if (strncmp(rhs_p, "(float4)0)", 10) == 0) rhs_len = 10;
    else return NULL;

    sb_append(out, "any(");
    sb_append(out, fn);
    sb_append(out, "(");
    sb_append_n(out, p + 4, (size_t)(lhs_end - (p + 4)));
    sb_append(out, ", vec4(0.0)))");
    return rhs_p + rhs_len;
}

/* Match `rsx_tex[U].Sample*` or `rsx_texU.Sample*` (when cubemaps active) */
static const char* try_convert_tex_sample(const char* p, StrBuf* out)
{
    if (strncmp(p, "rsx_tex", 7) != 0) return NULL;
    unsigned long u = 0;
    const char* m = NULL;
    if (p[7] == '[') {
        char* end_u = NULL;
        u = strtoul(p + 8, &end_u, 10);
        if (!end_u || end_u[0] != ']' || end_u[1] != '.') return NULL;
        m = end_u + 2;
    } else if (isdigit((unsigned char)p[7])) {
        char* end_u = NULL;
        u = strtoul(p + 7, &end_u, 10);
        if (!end_u || end_u[0] != '.') return NULL;
        m = end_u + 1;
    } else {
        return NULL;
    }
    const char* gl_fn = NULL;
    size_t mlen = 0;
    if (strncmp(m, "SampleLevel(", 12) == 0)     { gl_fn = "textureLod"; mlen = 12; }
    else if (strncmp(m, "SampleBias(", 11) == 0) { gl_fn = "texture";    mlen = 11; }
    else if (strncmp(m, "Sample(", 7) == 0)      { gl_fn = "texture";    mlen = 7;  }
    else return NULL;

    const char* arg = m + mlen;
    /* Skip `rsx_samp[U], ` */
    if (strncmp(arg, "rsx_samp[", 9) != 0) return NULL;
    const char* comma = strchr(arg, ',');
    if (!comma) return NULL;
    const char* uv_start = skip_spaces(comma + 1);

    /* Find matching `)` for the Sample*( call */
    int depth = 1;
    const char* q = uv_start;
    while (*q && depth > 0) {
        if (*q == '(') depth++;
        else if (*q == ')') depth--;
        if (depth > 0) q++;
    }
    if (*q != ')') return NULL;

    char head[48];
    snprintf(head, sizeof(head), "%s(u_tex%lu, ", gl_fn, u & 15ul);
    sb_append(out, head);
    translate_slice(uv_start, (size_t)(q - uv_start), out);
    sb_append(out, ")");
    return q + 1;
}

/* Match `(abs(A) > 0.0 ? B : (float4)0.0)` from OP_DIVSQ -> `mix(vec4(0.0), B, greaterThan(abs(A), vec4(0.0)))` */
static const char* try_convert_divsq(const char* p, StrBuf* out)
{
    if (strncmp(p, "(abs(", 5) != 0) return NULL;
    int depth = 1;
    const char* q = p + 1;
    const char* qmark = NULL;
    const char* colon = NULL;
    while (*q && depth > 0) {
        if (*q == '(') depth++;
        else if (*q == ')') { depth--; if (depth == 0) break; }
        else if (depth == 1 && *q == '?' && !qmark) qmark = q;
        else if (depth == 1 && *q == ':' && qmark && !colon) colon = q;
        q++;
    }
    if (*q != ')' || !qmark || !colon) return NULL;
    const char* gt = strstr(p + 5, ") > 0.0");
    if (!gt || gt > qmark) return NULL;

    sb_append(out, "mix(vec4(0.0), ");
    translate_slice(qmark + 1, (size_t)(colon - (qmark + 1)), out);
    sb_append(out, ", greaterThan(abs(");
    translate_slice(p + 5, (size_t)(gt - (p + 5)), out);
    sb_append(out, "), vec4(0.0)))");
    return q + 1;
}

static void translate_slice(const char* start, size_t len, StrBuf* out)
{
    char* tmp = (char*)malloc(len + 1);
    if (!tmp) return;
    memcpy(tmp, start, len);
    tmp[len] = '\0';

    const char* p = tmp;
    while (*p) {
        /* Strip HLSL attributes */
        if (strncmp(p, "[unroll]", 8) == 0) { p += 8; continue; }
        if (strncmp(p, "[loop]", 6) == 0)   { p += 6; continue; }
        if (strncmp(p, "[branch]", 8) == 0) { p += 8; continue; }

        /* Single-target return: `return (_o == _o) ? _o : (float4)0;` */
        if (strncmp(p, "return (_o == _o) ? _o : (float4)0;", 35) == 0) {
            sb_append(out, "{ vec4 _ac = mix(vec4(0.0), _o, equal(_o, _o)); if (rsx_alpha_fail(_ac.a)) discard; o_col0 = _ac; return; }");
            p += 35;
            continue;
        }
        /* MRT output struct */
        if (strncmp(p, "PSOutput _out;", 14) == 0) { p += 14; continue; }
        if (strncmp(p, "return _out;", 12) == 0)   { sb_append(out, "if (rsx_alpha_fail(_rsx_mrt_a0)) discard; return;"); p += 12; continue; }
        if (strncmp(p, "_out.t", 6) == 0 && isdigit((unsigned char)p[6]) &&
            strncmp(p + 7, " = (_o", 6) == 0) {
            int t = p[6] - '0';
            const char* semi = strchr(p, ';');
            if (semi) {
                char buf[160];
                if (t == 0)
                    snprintf(buf, sizeof(buf), "o_col0 = mix(vec4(0.0), _o0, equal(_o0, _o0)); _rsx_mrt_a0 = o_col0.a;");
                else
                    snprintf(buf, sizeof(buf), "o_col%d = mix(vec4(0.0), _o%d, equal(_o%d, _o%d));", t, t, t, t);
                sb_append(out, buf);
                p = semi + 1;
                continue;
            }
        }

        /* Texture sampling */
        if (strncmp(p, "rsx_tex", 7) == 0 && (p == tmp || !is_ident_char(p[-1])) &&
            (p[7] == '[' || isdigit((unsigned char)p[7]))) {
            const char* next = try_convert_tex_sample(p, out);
            if (next) { p = next; continue; }
        }

        /* OP_KIL conditional */
        if (strncmp(p, "any(cc", 6) == 0 || strncmp(p, "any((cc", 7) == 0) {
            const char* next = try_convert_any_cc(p, out);
            if (next) { p = next; continue; }
        }

        /* OP_DIVSQ vector ternary */
        if (strncmp(p, "(abs(", 5) == 0) {
            const char* next = try_convert_divsq(p, out);
            if (next) { p = next; continue; }
        }

        /* Predicated vector write: `(_p.<m> != 0.0) ? _v.<m> : dst.<m>;` */
        if (strncmp(p, "(_p.", 4) == 0) {
            const char* next = try_convert_pred_write(p, out);
            if (next) { p = next; continue; }
        }

        /* Condition-code vector comparison: `(float4)((ccN).swz <op> (float4)0)` */
        if (strncmp(p, "(float4)(", 9) == 0) {
            const char* next = try_convert_cc_vec_cmp(p, out);
            if (next) { p = next; continue; }
        }

        /* Vector comparisons `(float4)((A) <op> (B))` */
        if (strncmp(p, "(float4)((", 10) == 0) {
            const char* next = try_convert_vec_cmp(p, out);
            if (next) { p = next; continue; }
        }

        /* Casts */
        if (strncmp(p, "(float4)0.0", 11) == 0) { sb_append(out, "vec4(0.0)"); p += 11; continue; }
        if (strncmp(p, "(float4)0", 9) == 0)    { sb_append(out, "vec4(0.0)"); p += 9;  continue; }
        if (strncmp(p, "(float4)(", 9) == 0)    { sb_append(out, "vec4(");     p += 9;  continue; }
        if (strncmp(p, "(int4)0", 7) == 0)      { sb_append(out, "ivec4(0)");  p += 7;  continue; }
        if (strncmp(p, "(int4)(", 7) == 0)      { sb_append(out, "ivec4(");    p += 7;  continue; }

        /* `input.` -> `inp.` */
        if (strncmp(p, "input.", 6) == 0 && (p == tmp || !is_ident_char(p[-1]))) {
            sb_append(out, "inp.");
            p += 6;
            continue;
        }

        /* HLSL types -> GLSL types */
        if (strncmp(p, "float4", 6) == 0 && (p == tmp || !is_ident_char(p[-1])) && !is_ident_char(p[6])) {
            sb_append(out, "vec4"); p += 6; continue;
        }
        if (strncmp(p, "float3", 6) == 0 && (p == tmp || !is_ident_char(p[-1])) && !is_ident_char(p[6])) {
            sb_append(out, "vec3"); p += 6; continue;
        }
        if (strncmp(p, "float2", 6) == 0 && (p == tmp || !is_ident_char(p[-1])) && !is_ident_char(p[6])) {
            sb_append(out, "vec2"); p += 6; continue;
        }

        sb_append_n(out, p, 1);
        p++;
    }
    free(tmp);
}

/* Translate NV40 Fragment Program bytecode into OpenGL 4.3 Core GLSL.
 * Caller frees returned string. Returns NULL on failure. */
char* rsx_fp_hlsl_to_glsl430_ex(const u8* ucode, u32 max_bytes, u32 ctrl,
                                 u32 unnorm_mask, const u32 dim[16][2],
                                 u32 cube_mask, u32 shadow_mask, const u8 shadow_funcs[16],
                                 const u32 texel_ops[16])
{
    static char hlsl[256 * 1024];
    u32 fp_const_count = 0;
    int has_texops = 0;
    if (texel_ops) {
        for (int u = 0; u < 16; u++) if (texel_ops[u]) { has_texops = 1; break; }
    }
    rsx_fp_set_shadow_units(shadow_mask, shadow_funcs);
    rsx_fp_set_unnorm_units(unnorm_mask, dim);
    rsx_fp_set_texel_ops(has_texops ? texel_ops : NULL);
    int rc = rsx_fp_decompile_buffered_ex(ucode, max_bytes, ctrl, cube_mask, hlsl, sizeof(hlsl), &fp_const_count);
    rsx_fp_set_shadow_units(0u, NULL);
    rsx_fp_set_unnorm_units(0u, NULL);
    rsx_fp_set_texel_ops(NULL);
    if (rc <= 0) return NULL;

    int is_mrt = 0;
    const char* main_hdr = strstr(hlsl, "float4 main(PSInput input) : SV_TARGET {");
    const char* body = NULL;
    if (main_hdr) {
        body = main_hdr + strlen("float4 main(PSInput input) : SV_TARGET {");
    } else {
        main_hdr = strstr(hlsl, "PSOutput main(PSInput input) {");
        if (!main_hdr) return NULL;
        body = main_hdr + strlen("PSOutput main(PSInput input) {");
        is_mrt = 1;
    }

    /* Scan body for max r[N], max h[N], and used u_texK / rsx_shadowK / rsx_texopK */
    int max_r = 1, max_h = 1;
    u32 tex_mask = 0, shadow_used = 0, texop_used = 0;
    for (const char* p = body; *p; p++) {
        if ((p[0] == 'r' || p[0] == 'h') && p[1] == '[' && (p == body || !is_ident_char(p[-1])) && isdigit((unsigned char)p[2])) {
            int idx = 0;
            const char* q = p + 2;
            while (isdigit((unsigned char)*q)) { idx = idx * 10 + (*q - '0'); q++; }
            if (*q == ']' && idx >= 0 && idx < 48) {
                if (p[0] == 'r' && idx + 1 > max_r) max_r = idx + 1;
                if (p[0] == 'h' && idx + 1 > max_h) max_h = idx + 1;
            }
        } else if (strncmp(p, "rsx_tex[", 8) == 0 && (p == body || !is_ident_char(p[-1])) && isdigit((unsigned char)p[8])) {
            int u = p[8] - '0';
            if (isdigit((unsigned char)p[9])) u = u * 10 + (p[9] - '0');
            if (u >= 0 && u < 16) tex_mask |= (1u << u);
        } else if (strncmp(p, "rsx_tex", 7) == 0 && (p == body || !is_ident_char(p[-1])) && isdigit((unsigned char)p[7])) {
            int u = p[7] - '0';
            if (isdigit((unsigned char)p[8])) u = u * 10 + (p[8] - '0');
            if (u >= 0 && u < 16) tex_mask |= (1u << u);
        } else if (strncmp(p, "rsx_shadow", 10) == 0 && (p == body || !is_ident_char(p[-1])) && isdigit((unsigned char)p[10])) {
            int u = p[10] - '0';
            if (isdigit((unsigned char)p[11])) u = u * 10 + (p[11] - '0');
            if (u >= 0 && u < 16) {
                shadow_used |= (1u << u);
                if (!shadow_funcs || shadow_funcs[u] != 7u) tex_mask |= (1u << u);
            }
        } else if (strncmp(p, "rsx_texop", 9) == 0 && (p == body || !is_ident_char(p[-1])) && isdigit((unsigned char)p[9])) {
            int u = p[9] - '0';
            if (isdigit((unsigned char)p[10])) u = u * 10 + (p[10] - '0');
            if (u >= 0 && u < 16) texop_used |= (1u << u);
        } else if (strncmp(p, "u_tex", 5) == 0 && (p == body || !is_ident_char(p[-1])) && isdigit((unsigned char)p[5])) {
            int u = p[5] - '0';
            if (isdigit((unsigned char)p[6])) u = u * 10 + (p[6] - '0');
            if (u >= 0 && u < 16) tex_mask |= (1u << u);
        }
    }

    StrBuf out = {0};
    sb_append(&out,
        "#version 430 core\n"
        "layout(location=0)  in vec4 v_col0;\n"
        "layout(location=1)  in vec4 v_col1;\n"
        "layout(location=2)  in vec4 v_fog;\n"
        "layout(location=3)  in vec4 v_t0;\n"
        "layout(location=4)  in vec4 v_t1;\n"
        "layout(location=5)  in vec4 v_t2;\n"
        "layout(location=6)  in vec4 v_t3;\n"
        "layout(location=7)  in vec4 v_t4;\n"
        "layout(location=8)  in vec4 v_t5;\n"
        "layout(location=9)  in vec4 v_t6;\n"
        "layout(location=10) in vec4 v_t7;\n"
        "layout(location=11) in vec4 v_t8;\n"
        "layout(location=12) in vec4 v_t9;\n"
        "\n"
    );
    for (int u = 0; u < 16; u++) {
        if (tex_mask & (1u << u)) {
            char tbuf[80];
            const int is_cube = ((cube_mask >> u) & 1u) && !((shadow_mask >> u) & 1u);
            snprintf(tbuf, sizeof(tbuf), "layout(binding=%d) uniform %s u_tex%d;\n",
                     u, is_cube ? "samplerCube" : "sampler2D", u);
            sb_append(&out, tbuf);
        }
    }
    if (fp_const_count > 0) {
        char cbuf[160];
        snprintf(cbuf, sizeof(cbuf),
                 "layout(std140, binding=1) uniform FPConst {\n"
                 "    vec4 fp_constants[%u];\n"
                 "};\n",
                 (unsigned)fp_const_count);
        sb_append(&out, cbuf);
    }
    sb_append(&out,
        "layout(std140, binding=2) uniform FPAlpha {\n"
        "    vec4 u_alpha_ctrl;\n"
        "};\n"
        "bool rsx_alpha_fail(float a) {\n"
        "    bool fail = false;\n"
        "    if (u_alpha_ctrl.x >= 0.5) {\n"
        "        int f = int(u_alpha_ctrl.y + 0.5);\n"
        "        float r = u_alpha_ctrl.z;\n"
        "        if (f == 0) fail = true;\n"
        "        else if (f == 1) fail = !(a < r);\n"
        "        else if (f == 2) fail = !(a == r);\n"
        "        else if (f == 3) fail = !(a <= r);\n"
        "        else if (f == 4) fail = !(a > r);\n"
        "        else if (f == 5) fail = !(a != r);\n"
        "        else if (f == 6) fail = !(a >= r);\n"
        "    }\n"
        "    return fail;\n"
        "}\n"
        "\n"
        "layout(location=0) out vec4 o_col0;\n"
    );
    if (is_mrt) {
        sb_append(&out,
            "layout(location=1) out vec4 o_col1;\n"
            "layout(location=2) out vec4 o_col2;\n"
            "layout(location=3) out vec4 o_col3;\n"
        );
    }
    sb_append(&out,
        "\n"
        "struct PSInput {\n"
        "    vec4 position, col0, col1, fog;\n"
        "    vec4 tc0, tc1, tc2, tc3, tc4, tc5, tc6, tc7, tc8, tc9;\n"
        "};\n"
        "\n"
        "float saturate(float x) { return clamp(x, 0.0, 1.0); }\n"
        "vec4  saturate(vec4 x)  { return clamp(x, 0.0, 1.0); }\n"
        "float frac(float x)     { return fract(x); }\n"
        "vec4  frac(vec4 x)      { return fract(x); }\n"
        "float rsqrt(float x)    { return inversesqrt(x); }\n"
        "vec4  rsqrt(vec4 x)     { return inversesqrt(x); }\n"
        "vec4  lerp(vec4 a, vec4 b, vec4 t)  { return mix(a, b, t); }\n"
        "vec4  lerp(vec4 a, vec4 b, float t) { return mix(a, b, t); }\n"
        "vec4  ddx(vec4 x)       { return dFdx(x); }\n"
        "vec4  ddy(vec4 x)       { return dFdy(x); }\n"
        "\n"
    );
    if (shadow_used) {
        static const char* flip[8] = { ">", ">", "==", ">=", "<", "!=", "<=", ">" };
        const int oob_lit = rsx_fp_shadow_oob_lit();
        for (int u = 0; u < 16; u++) {
            if (!((shadow_used >> u) & 1u)) continue;
            const u8 fn_id = shadow_funcs ? shadow_funcs[u] : 1u;
            char sbuf[1400];
            if (fn_id == 7u) {
                snprintf(sbuf, sizeof(sbuf), "vec4 rsx_shadow%d(vec3 c) { return vec4(1.0); }\n", u);
            } else {
                const char* op = flip[fn_id & 7u];
                snprintf(sbuf, sizeof(sbuf),
                    "vec4 rsx_shadow%d(vec3 c) {\n"
                    "%s"
                    "    ivec2 sz = textureSize(u_tex%d, 0);\n"
                    "    vec2 st = c.xy * vec2(sz) - 0.5;\n"
                    "    vec2 f = fract(st);\n"
                    "    ivec2 i0 = ivec2(floor(st));\n"
                    "    ivec2 lim = sz - 1;\n"
                    "    ivec2 a = clamp(i0, ivec2(0), lim), b = clamp(i0 + ivec2(1), ivec2(0), lim);\n"
                    "    vec4 d = vec4(texelFetch(u_tex%d, ivec2(a.x, a.y), 0).x, texelFetch(u_tex%d, ivec2(b.x, a.y), 0).x,\n"
                    "                  texelFetch(u_tex%d, ivec2(a.x, b.y), 0).x, texelFetch(u_tex%d, ivec2(b.x, b.y), 0).x);\n"
                    "    vec4 dq = floor(clamp(d, 0.0, 1.0) * 16777215.0 + 0.5);\n"
                    "    float rq = floor(clamp(c.z, 0.0, 1.0) * 16777215.0 + 0.5);\n"
                    "    vec4 p = vec4(rq %s dq.x ? 1.0 : 0.0, rq %s dq.y ? 1.0 : 0.0,\n"
                    "                  rq %s dq.z ? 1.0 : 0.0, rq %s dq.w ? 1.0 : 0.0);\n"
                    "    float v = mix(mix(p.x, p.y, f.x), mix(p.z, p.w, f.x), f.y);\n"
                    "    return vec4(v);\n"
                    "}\n",
                    u, oob_lit ? "    if (c.x < 0.0 || c.x > 1.0 || c.y < 0.0 || c.y > 1.0) return vec4(1.0);\n" : "",
                    u, u, u, u, u, op, op, op, op);
            }
            sb_append(&out, sbuf);
        }
    }
    if (texop_used) {
        for (int u = 0; u < 16; u++) {
            if (!((texop_used >> u) & 1u)) continue;
            const u32 o = texel_ops ? texel_ops[u] : 0u;
            char fbuf[768];
            int n = 0;
            n += snprintf(fbuf + n, sizeof(fbuf) - n, "vec4 rsx_texop%d(vec4 v) {\n", u);
            if (o & 0xFu) {
                n += snprintf(fbuf + n, sizeof(fbuf) - n,
                    "    vec4 lin = mix(v / 12.92, pow(max((v + 0.055) / 1.055, vec4(0.0)), vec4(2.4)), step(vec4(0.04045), v));\n"
                    "    v = mix(v, lin, vec4(%u.0, %u.0, %u.0, %u.0));\n",
                    o & 1u, (o >> 1) & 1u, (o >> 2) & 1u, (o >> 3) & 1u);
            }
            if (o & 0xF0u) {
                n += snprintf(fbuf + n, sizeof(fbuf) - n,
                    (o & 0x100u)
                    ? "    vec4 ex = (floor(v * 65535.0 + 0.5) - 32768.0) / 32767.0;\n"
                    : "    vec4 ex = (floor(v * 255.0 + 0.5) - 128.0) / 127.0;\n");
                n += snprintf(fbuf + n, sizeof(fbuf) - n,
                    "    v = mix(v, ex, vec4(%u.0, %u.0, %u.0, %u.0));\n",
                    (o >> 4) & 1u, (o >> 5) & 1u, (o >> 6) & 1u, (o >> 7) & 1u);
            }
            snprintf(fbuf + n, sizeof(fbuf) - n, "    return v;\n}\n");
            sb_append(&out, fbuf);
        }
    }
    sb_append(&out,
        "void main() {\n"
        "    PSInput inp = PSInput(\n"
        "        vec4(gl_FragCoord.xyz, 1.0 / gl_FragCoord.w),\n"
        "        v_col0, v_col1, v_fog,\n"
        "        v_t0, v_t1, v_t2, v_t3, v_t4, v_t5, v_t6, v_t7, v_t8, v_t9\n"
        "    );\n"
    );
    if (is_mrt) sb_append(&out, "    float _rsx_mrt_a0 = 1.0;\n");

    const char* loop_end = strstr(body, "h[_i] = (float4)0; }");
    if (loop_end) {
        body = loop_end + strlen("h[_i] = (float4)0; }");
        char rbuf[160];
        snprintf(rbuf, sizeof(rbuf),
                 "\n    vec4 r[%d]; vec4 h[%d];\n"
                 "    for (int _i = 0; _i < %d; _i++) r[_i] = vec4(0.0);\n"
                 "    for (int _i = 0; _i < %d; _i++) h[_i] = vec4(0.0);\n",
                 max_r, max_h, max_r, max_h);
        sb_append(&out, rbuf);
    }
    translate_slice(body, strlen(body), &out);
    return out.buf;
}

char* rsx_fp_hlsl_to_glsl430(const u8* ucode, u32 max_bytes, u32 ctrl,
                             u32 unnorm_mask, const u32 dim[16][2])
{
    return rsx_fp_hlsl_to_glsl430_ex(ucode, max_bytes, ctrl, unnorm_mask, dim, 0u, 0u, NULL, NULL);
}

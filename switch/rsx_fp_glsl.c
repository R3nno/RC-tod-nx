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
    if (strncmp(rhs_p, "(float4)0)", 10) != 0) return NULL;

    sb_append(out, "vec4(");
    sb_append(out, fn);
    sb_append(out, "(");
    sb_append_n(out, s, (size_t)(lhs_end - s));
    sb_append(out, ", vec4(0.0)))");
    return rhs_p + 10;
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
    if (strncmp(p, "any(cc", 6) != 0) return NULL;
    const char* q = p + 4;
    while (*q && *q != ' ' && *q != '<' && *q != '>' && *q != '=' && *q != '!') q++;
    const char* lhs_end = q;
    const char* op_p = skip_spaces(q);
    size_t op_len = 0;
    const char* fn = cmp_op_to_glsl(op_p, &op_len);
    if (!fn) return NULL;
    const char* rhs_p = skip_spaces(op_p + op_len);
    if (strncmp(rhs_p, "(float4)0)", 10) != 0) return NULL;

    sb_append(out, "any(");
    sb_append(out, fn);
    sb_append(out, "(");
    sb_append_n(out, p + 4, (size_t)(lhs_end - (p + 4)));
    sb_append(out, ", vec4(0.0)))");
    return rhs_p + 10;
}

/* Match `rsx_tex[U].Sample(rsx_samp[U], ...)` / SampleLevel / SampleBias */
static const char* try_convert_tex_sample(const char* p, StrBuf* out)
{
    if (strncmp(p, "rsx_tex[", 8) != 0) return NULL;
    char* end_u = NULL;
    unsigned long u = strtoul(p + 8, &end_u, 10);
    if (!end_u || end_u[0] != ']' || end_u[1] != '.') return NULL;
    const char* m = end_u + 2;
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
            sb_append(out, "o_col0 = mix(vec4(0.0), _o, equal(_o, _o)); return;");
            p += 35;
            continue;
        }
        /* MRT output struct */
        if (strncmp(p, "PSOutput _out;", 14) == 0) { p += 14; continue; }
        if (strncmp(p, "return _out;", 12) == 0)   { sb_append(out, "return;"); p += 12; continue; }
        if (strncmp(p, "_out.t", 6) == 0 && isdigit((unsigned char)p[6]) &&
            strncmp(p + 7, " = (_o", 6) == 0) {
            int t = p[6] - '0';
            const char* semi = strchr(p, ';');
            if (semi) {
                char buf[96];
                snprintf(buf, sizeof(buf), "o_col%d = mix(vec4(0.0), _o%d, equal(_o%d, _o%d));", t, t, t, t);
                sb_append(out, buf);
                p = semi + 1;
                continue;
            }
        }

        /* Texture sampling */
        if (strncmp(p, "rsx_tex[", 8) == 0) {
            const char* next = try_convert_tex_sample(p, out);
            if (next) { p = next; continue; }
        }

        /* OP_KIL conditional */
        if (strncmp(p, "any(cc", 6) == 0) {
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
char* rsx_fp_hlsl_to_glsl430(const u8* ucode, u32 max_bytes, u32 ctrl,
                             u32 unnorm_mask, const u32 dim[16][2])
{
    static char hlsl[256 * 1024];
    rsx_fp_set_unnorm_units(unnorm_mask, dim);
    int rc = rsx_fp_decompile_ex(ucode, max_bytes, ctrl, 0u, hlsl, sizeof(hlsl));
    rsx_fp_set_unnorm_units(0u, NULL);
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
        "\n"
        "layout(binding=0)  uniform sampler2D u_tex0;\n"
        "layout(binding=1)  uniform sampler2D u_tex1;\n"
        "layout(binding=2)  uniform sampler2D u_tex2;\n"
        "layout(binding=3)  uniform sampler2D u_tex3;\n"
        "layout(binding=4)  uniform sampler2D u_tex4;\n"
        "layout(binding=5)  uniform sampler2D u_tex5;\n"
        "layout(binding=6)  uniform sampler2D u_tex6;\n"
        "layout(binding=7)  uniform sampler2D u_tex7;\n"
        "layout(binding=8)  uniform sampler2D u_tex8;\n"
        "layout(binding=9)  uniform sampler2D u_tex9;\n"
        "layout(binding=10) uniform sampler2D u_tex10;\n"
        "layout(binding=11) uniform sampler2D u_tex11;\n"
        "layout(binding=12) uniform sampler2D u_tex12;\n"
        "layout(binding=13) uniform sampler2D u_tex13;\n"
        "layout(binding=14) uniform sampler2D u_tex14;\n"
        "layout(binding=15) uniform sampler2D u_tex15;\n"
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
        "void main() {\n"
        "    PSInput inp = PSInput(\n"
        "        vec4(gl_FragCoord.xyz, 1.0 / gl_FragCoord.w),\n"
        "        v_col0, v_col1, v_fog,\n"
        "        v_t0, v_t1, v_t2, v_t3, v_t4, v_t5, v_t6, v_t7, vec4(0.0), vec4(0.0)\n"
        "    );\n"
    );

    translate_slice(body, strlen(body), &out);
    return out.buf;
}

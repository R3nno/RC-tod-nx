/*
 * Switch Milestone 3B: Translates rsx_vp_decompile() HLSL output into
 * OpenGL 4.3 Core GLSL so Ratchet & Clank's real NV40 vertex programs
 * (3D MVP transforms, skinning, UI transforms) execute natively on the
 * Nintendo Switch GPU.
 */
#include "libs/video/rsx_vp_decompiler.h"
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
        size_t ncap = sb->cap ? sb->cap * 2 : 16384;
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

/* Convert a `(float4)((A)<op>(B))` vector comparison into GLSL `vec4(fn((A),(B)))`.
 * Returns pointer after closing `)` if matched, else NULL. */
static const char* try_convert_vec_cmp(const char* p, StrBuf* out)
{
    if (strncmp(p, "(float4)((", 10) != 0) return NULL;
    /* Find the matching `)` for the first `(` at p+9 */
    const char* a_start = p + 9;
    int depth = 0;
    const char* q = a_start;
    while (*q) {
        if (*q == '(') depth++;
        else if (*q == ')') {
            depth--;
            if (depth == 0) break;
        }
        q++;
    }
    if (*q != ')') return NULL;
    const char* op_p = q + 1;
    const char* fn = NULL;
    size_t op_len = 0;
    if (op_p[0] == '<' && op_p[1] == '=')      { fn = "lessThanEqual";    op_len = 2; }
    else if (op_p[0] == '>' && op_p[1] == '=') { fn = "greaterThanEqual"; op_len = 2; }
    else if (op_p[0] == '=' && op_p[1] == '=') { fn = "equal";            op_len = 2; }
    else if (op_p[0] == '!' && op_p[1] == '=') { fn = "notEqual";         op_len = 2; }
    else if (op_p[0] == '<')                   { fn = "lessThan";         op_len = 1; }
    else if (op_p[0] == '>')                   { fn = "greaterThan";      op_len = 1; }
    else return NULL;

    const char* b_start = op_p + op_len;
    if (*b_start != '(') return NULL;
    depth = 0;
    const char* b_end = b_start;
    while (*b_end) {
        if (*b_end == '(') depth++;
        else if (*b_end == ')') {
            depth--;
            if (depth == 0) break;
        }
        b_end++;
    }
    if (*b_end != ')' || b_end[1] != ')') return NULL;

    sb_append(out, "vec4(");
    sb_append(out, fn);
    sb_append(out, "(");
    sb_append_n(out, a_start, (size_t)(q - a_start + 1));
    sb_append(out, ",");
    sb_append_n(out, b_start, (size_t)(b_end - b_start + 1));
    sb_append(out, "))");
    return b_end + 2;
}

/* Convert a balanced parenthesised call argument after `(int4)floor(` -> `ivec4(floor(`. */
static int is_ident_char(char c)
{
    return isalnum((unsigned char)c) || c == '_';
}

/* Translate rsx_vp_decompile() HLSL into GLSL 430 Core.
 * Caller frees returned string. Returns NULL on failure. */
char* rsx_vp_hlsl_to_glsl430(const u8* ucode, u32 max_bytes, u32 start_slot, u32 branch_bits)
{
    static char hlsl[256 * 1024];
    rsx_vp_set_branch_base(start_slot);
    rsx_vp_set_branch_bits(branch_bits);
    int rc = rsx_vp_decompile(ucode, max_bytes, hlsl, sizeof(hlsl));
    if (rc <= 0) return NULL;

    /* Locate the body inside `VSOutput main(VSInput input) {` */
    const char* main_hdr = strstr(hlsl, "VSOutput main(VSInput input) {");
    if (!main_hdr) return NULL;
    const char* body = main_hdr + strlen("VSOutput main(VSInput input) {");

    /* Find highest static vp_c[k] referenced so we only bind/upload used constants.
     * Any dynamic index (e.g. vp_c[(base + a0.x) & 511u]) keeps the full 512 slots. */
    u32 max_c = 1u;
    const char* sc = body;
    while ((sc = strstr(sc, "vp_c[")) != NULL) {
        sc += 5;
        if (*sc >= '0' && *sc <= '9') {
            u32 idx = 0;
            while (*sc >= '0' && *sc <= '9') {
                idx = idx * 10u + (u32)(*sc - '0');
                sc++;
            }
            if (*sc == ']' && idx < 512u) {
                if (idx + 1u > max_c) max_c = idx + 1u;
                continue;
            }
        }
        max_c = 512u;
        break;
    }
    if (max_c < 512u) {
        u32 blk = (32u + max_c * 16u + 255u) & ~255u;
        u32 aligned_c = (blk - 32u) / 16u;
        if (aligned_c > 512u) aligned_c = 512u;
        max_c = aligned_c;
    }

    char ubo_decl[160];
    snprintf(ubo_decl, sizeof(ubo_decl),
             "layout(std140, binding=0) uniform VPConst {\n"
             "    vec4 vp_posscale;\n"
             "    vec4 vp_posoffset;\n"
             "    vec4 vp_c[%u];\n"
             "};\n",
             (unsigned)max_c);

    StrBuf out = {0};
    sb_append(&out,
        "#version 430 core\n"
        "layout(location=0)  in vec4 in_a0;\n"
        "layout(location=1)  in vec4 in_a1;\n"
        "layout(location=2)  in vec4 in_a2;\n"
        "layout(location=3)  in vec4 in_a3;\n"
        "layout(location=4)  in vec4 in_a4;\n"
        "layout(location=5)  in vec4 in_a5;\n"
        "layout(location=6)  in vec4 in_a6;\n"
        "layout(location=7)  in vec4 in_a7;\n"
        "layout(location=8)  in vec4 in_a8;\n"
        "layout(location=9)  in vec4 in_a9;\n"
        "layout(location=10) in vec4 in_a10;\n"
        "layout(location=11) in vec4 in_a11;\n"
        "layout(location=12) in vec4 in_a12;\n"
        "layout(location=13) in vec4 in_a13;\n"
        "layout(location=14) in vec4 in_a14;\n"
        "layout(location=15) in vec4 in_a15;\n"
        "\n"
        "layout(location=0)  out vec4 v_col0;\n"
        "layout(location=1)  out vec4 v_col1;\n"
        "layout(location=2)  out vec4 v_fog;\n"
        "layout(location=3)  out vec4 v_t0;\n"
        "layout(location=4)  out vec4 v_t1;\n"
        "layout(location=5)  out vec4 v_t2;\n"
        "layout(location=6)  out vec4 v_t3;\n"
        "layout(location=7)  out vec4 v_t4;\n"
        "layout(location=8)  out vec4 v_t5;\n"
        "layout(location=9)  out vec4 v_t6;\n"
        "layout(location=10) out vec4 v_t7;\n"
        "layout(location=11) out vec4 v_t8;\n"
        "layout(location=12) out vec4 v_t9;\n"
        "out gl_PerVertex { vec4 gl_Position; };\n"
        "\n");
    sb_append(&out, ubo_decl);
    sb_append(&out,
        "\n"
        "struct VSInput {\n"
        "    vec4 a0, a1, a2, a3, a4, a5, a6, a7;\n"
        "    vec4 a8, a9, a10, a11, a12, a13, a14, a15;\n"
        "};\n"
        "struct VSOutput {\n"
        "    vec4 pos, col0, col1, fog;\n"
        "    vec4 t0, t1, t2, t3, t4, t5, t6, t7, t8, t9;\n"
        "};\n"
        "\n"
        "float saturate(float x) { return clamp(x, 0.0, 1.0); }\n"
        "vec4  saturate(vec4 x)  { return clamp(x, 0.0, 1.0); }\n"
        "float frac(float x)     { return fract(x); }\n"
        "vec4  frac(vec4 x)      { return fract(x); }\n"
        "float rsqrt(float x)    { return inversesqrt(x); }\n"
        "vec4  rsqrt(vec4 x)     { return inversesqrt(x); }\n"
        "float vp_mul1(float a, float b) { return (a == 0.0 || b == 0.0) ? 0.0 : a * b; }\n"
        "vec4  vp_mul(vec4 a, vec4 b) { return vec4(vp_mul1(a.x,b.x), vp_mul1(a.y,b.y), vp_mul1(a.z,b.z), vp_mul1(a.w,b.w)); }\n"
        "float vp_dot3(vec4 a, vec4 b) { vec4 m = vp_mul(a,b); return m.x + m.y + m.z; }\n"
        "float vp_dot4(vec4 a, vec4 b) { vec4 m = vp_mul(a,b); return m.x + m.y + m.z + m.w; }\n"
        "\n"
        "void main() {\n"
        "    VSInput inp = VSInput(in_a0,in_a1,in_a2,in_a3,in_a4,in_a5,in_a6,in_a7,\n"
        "                          in_a8,in_a9,in_a10,in_a11,in_a12,in_a13,in_a14,in_a15);\n"
    );

    const char* p = body;
    while (*p) {
        /* End of main(): `return Out;` -> emit GLSL outputs */
        if (strncmp(p, "return Out;", 11) == 0) {
            sb_append(&out,
                "gl_Position = Out.pos;\n"
                "    v_col0 = Out.col0; v_col1 = Out.col1; v_fog = Out.fog;\n"
                "    v_t0 = Out.t0; v_t1 = Out.t1; v_t2 = Out.t2; v_t3 = Out.t3;\n"
                "    v_t4 = Out.t4; v_t5 = Out.t5; v_t6 = Out.t6; v_t7 = Out.t7;\n"
                "    v_t8 = Out.t8; v_t9 = Out.t9;\n"
                "    return;");
            p += 11;
            continue;
        }
        /* Strip HLSL loop attributes */
        if (strncmp(p, "[unroll]", 8) == 0) { p += 8; continue; }
        if (strncmp(p, "[loop]", 6) == 0)   { p += 6; continue; }
        if (strncmp(p, "[branch]", 8) == 0) { p += 8; continue; }

        /* Vector comparisons `(float4)((A)<(B))` -> `vec4(lessThan((A),(B)))` */
        if (strncmp(p, "(float4)((", 10) == 0) {
            const char* next = try_convert_vec_cmp(p, &out);
            if (next) { p = next; continue; }
        }

        /* `(float4)0` -> `vec4(0.0)`, `(int4)0` -> `ivec4(0)`, `(float4)(x)` -> `vec4(x)` */
        if (strncmp(p, "(float4)0", 9) == 0) { sb_append(&out, "vec4(0.0)"); p += 9; continue; }
        if (strncmp(p, "(int4)0", 7) == 0)   { sb_append(&out, "ivec4(0)");  p += 7; continue; }
        if (strncmp(p, "(float4)(", 9) == 0) { sb_append(&out, "vec4(");     p += 9; continue; }
        if (strncmp(p, "(int4)(", 7) == 0)   { sb_append(&out, "ivec4(");    p += 7; continue; }

        /* `(int4)floor(...)` -> `ivec4(floor(vec4(...) * 1.000001) * 1.000001)` so Mesa/Eden
         * cannot fold abs/floor into F2I.S32.F32.FLOOR (which mis-negates a0.x). */
        if (strncmp(p, "(int4)floor(", 12) == 0) {
            const char* q = p + 12;
            int depth = 1;
            while (*q && depth > 0) {
                if (*q == '(') depth++;
                else if (*q == ')') depth--;
                q++;
            }
            size_t inner_len = (q > p + 12) ? (size_t)(q - (p + 12) - 1) : 0u;
            sb_append(&out, "ivec4(floor(vec4(");
            sb_append_n(&out, p + 12, inner_len);
            sb_append(&out, ") * 1.000001) * 1.000001)");
            p = q;
            continue;
        }

        /* `float4 _v = (float4)(` -> `vec4 _v = vec4(` */
        if (strncmp(p, "float4 _v = (float4)(", 21) == 0) {
            sb_append(&out, "vec4 _v = vec4(");
            p += 21;
            continue;
        }

        /* `input.` -> `inp.` (`input` is reserved in some GLSL versions) */
        if (strncmp(p, "input.", 6) == 0 && (p == body || !is_ident_char(p[-1]))) {
            sb_append(&out, "inp.");
            p += 6;
            continue;
        }

        /* Type replacements */
        if (strncmp(p, "float4", 6) == 0 && (p == body || !is_ident_char(p[-1])) && !is_ident_char(p[6])) {
            sb_append(&out, "vec4"); p += 6; continue;
        }
        if (strncmp(p, "float3", 6) == 0 && (p == body || !is_ident_char(p[-1])) && !is_ident_char(p[6])) {
            sb_append(&out, "vec3"); p += 6; continue;
        }
        if (strncmp(p, "float2", 6) == 0 && (p == body || !is_ident_char(p[-1])) && !is_ident_char(p[6])) {
            sb_append(&out, "vec2"); p += 6; continue;
        }
        if (strncmp(p, "int4", 4) == 0 && (p == body || !is_ident_char(p[-1])) && !is_ident_char(p[4])) {
            sb_append(&out, "ivec4"); p += 4; continue;
        }

        sb_append_n(&out, p, 1);
        p++;
    }

    return out.buf;
}

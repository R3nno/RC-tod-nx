/*
 * Nintendo Switch Hardware OpenGL 4.3+ (Mesa/nouveau via EGL) RSX Backend
 * Milestone 3C:
 *  - Real NV40 Vertex Programs -> GLSL 430 Core (512-slot VP constant UBO)
 *  - Real NV40 Fragment Programs -> GLSL 430 Core (16 texture units, MRT, KIL)
 *  - Offscreen FBO Render Targets with zero-copy RTT texture binding
 *  - Full 3D pipeline state (blend, depth, cull, viewport, color mask, wrap)
 *  - Hardware DXT1/3/5 + linear R8 + RGBA8 textures + 60 Hz eglSwapBuffers
 */
#include "libs/video/rsx_commands.h"
#include "libs/video/rsx_vertex_fetch.h"
#include "libs/video/rsx_texture_layout.h"
#include "libs/video/rsx_fp_decompiler.h"
#include "libs/video/cellGcmSys.h"
#include "runtime/memory/vm.h"
#include "runtime/ppu/ppu_memory.h"

#include <glad/glad.h>
#include <SDL2/SDL.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>

extern int   switch_egl_init(uint32_t width, uint32_t height);
extern void* switch_egl_get_proc(const char* name);
extern void  switch_egl_swap(void);
extern void  switch_egl_shutdown(void);
extern char* rsx_vp_hlsl_to_glsl430(const u8* ucode, u32 max_bytes, u32 start_slot, u32 branch_bits);
extern char* rsx_fp_hlsl_to_glsl430(const u8* ucode, u32 max_bytes, u32 ctrl,
                                   u32 unnorm_mask, const u32 dim[16][2]);

extern uint8_t* vm_base;

typedef struct {
    float a[12][4];
} GlFullVert;

typedef struct {
    float vp_c[512][4];
    float vp_posscale[4];
    float vp_posoffset[4];
} GlVPConstUBO;

typedef struct {
    u64    hash;
    GLuint shader;
    GLuint sep_prog;
    int    failed;
} GlShaderCacheEntry;

typedef struct {
    u64    vp_hash;
    u64    fp_hash; /* 0 = fallback fs_3d */
    GLuint prog;
    GLuint vs_sep;
    GLuint fs_sep;
    GLint  u_has_tex;
    GLint  u_yuv_mode;
    GLint  u_uv_scale;
    int    is_real_fp;
    int    failed;
    u32    prof_ms;
    u32    prof_calls;
} GlProgCacheEntry;

typedef struct {
    u32    offset;
    u32    ea;
    u32    w, h;
    GLuint fbo;
    GLuint color_tex;
    GLuint depth_rbo;
    int    valid;
} GlFboEntry;

typedef struct {
    u32    offset;
    u32    ea;
    u32    w, h;
    GLuint depth_tex;
    int    valid;
} GlDepthEntry;

#define GL_SH_CACHE_SIZE    2048
#define GL_PROG_CACHE_SIZE  8192
#define GL_FBO_CACHE_SIZE   64
#define GL_DEPTH_CACHE_SIZE 32
#define GL_TEX_CACHE_SIZE   4096
#define GL_FP_FAST_SIZE     2048

typedef struct {
    u32    ea;
    u32    w, h, fmt;
    u32    addr;
    GLuint tex_id;
    u64    last_use;
    int    valid;
} GlTexCacheEntry;

typedef struct {
    u32    fp_ea;
    u32    ctrl;
    u32    unnorm_mask;
    u64    hash;
    GLuint shader;
    GLuint sep_prog;
    int    valid;
} GlFpFastEntry;

typedef struct {
    GLuint tex_id;
    u32    ea;
    u32    w, h, fmt, pitch;
    int    valid;
} GlTexSlot;

#define GL_STATIC_VBO_VERTS 2097152u
#define GL_STATIC_CACHE_SIZE 16384u

typedef struct {
    u32 ea0;
    u32 min_idx;
    u32 stride0;
    u32 span;
    u32 fast_mask;
    u64 sig0;
    u64 sig1;
    u32 vbo_base;
    u32 valid;
} GlStaticVboEntry;

static struct {
    int                inited;
    u32                width;
    u32                height;
    GLuint             fs_3d;
    GLuint             prog_fallback;
    GLint              fb_has_tex;
    GLint              fb_yuv_mode;
    GLint              fb_uv_scale;
    GLint              fb_screen_mode;
    GLint              fb_viewport;
    GLuint             vao;
    GLuint             vbo;
    GLuint             ebo;
    GLuint             static_vao;
    GLuint             static_vbo;
    size_t             static_vbo_pos;
    GLuint             cur_vao;
    s32                cached_base_vert;
    GlStaticVboEntry   static_cache[GL_STATIC_CACHE_SIZE];
    GLuint             ubo_vp;
    GLuint             pipeline;
    GLuint             cur_vs_sep;
    GLuint             cur_fs_sep;
    GLuint             cur_bound_prog;
    int                pipeline_bound;
    GlShaderCacheEntry vs_cache[GL_SH_CACHE_SIZE];
    GlShaderCacheEntry fs_cache[GL_SH_CACHE_SIZE];
    GlFpFastEntry      fp_fast[GL_FP_FAST_SIZE];
    GlProgCacheEntry   prog_cache[GL_PROG_CACHE_SIZE];
    GlFboEntry         fbo_cache[GL_FBO_CACHE_SIZE];
    GlDepthEntry       depth_cache[GL_DEPTH_CACHE_SIZE];
    GlTexCacheEntry    tex_cache[GL_TEX_CACHE_SIZE];
    GLuint             mrt_fbo;
    GlTexSlot          tex[16];
    const rsx_state*   state;
    GlFullVert*        vbuf;
    size_t             vcap;
    u32*               ebuf;
    size_t             ecap;
    u32*               ibuf;
    size_t             ilen;
    size_t             icap;
    u32                iprim;
    int                iis_u16;
    const rsx_state*   ist;
    GlVPConstUBO       vp_ubo_cpu;
    int                vp_ubo_valid;
    u32                vp_ubo_gen;
    size_t             ubo_ring_pos;
    size_t             ubo_ring_stride;
    u32                cur_rt_w;
    u32                cur_rt_h;
    u32                last_rt_target;
    u32                last_rt_offs[4];
    u32                last_rt_zeta;
    u32                last_rt_cw;
    u32                last_rt_ch;
    int                last_rt_valid;
    int                has_prog_binary;
    u64                draw_count;
    u64                frame_count;
    u64                tex_clock;
    u32                prof_draws;
    u32                prof_verts;
    u32                prof_tex_uploads;
    u32                prof_tex_ms;
    u32                prof_fetch_ms;
    u32                prof_submit_ms;
    u32                prof_skip_v0;
    u32                prof_slow_verts;
    u32                prof_big_span;
    u32                prof_f_mm;
    u32                prof_f_prep;
    u32                prof_f_emitv;
    u32                prof_f_emite;
    u32                prof_s_prog;
    u32                prof_s_vbo;
    u32                prof_s_draw;
    u32                prof_prog_miss;
    u32                prof_p_vs;
    u32                prof_p_fs;
    u32                prof_p_lk;
    u32                prof_vc_hit;
    u32                prof_vc_miss;
    u32                prof_vc_sm;
    u32                prof_vc_span;
    u32                prof_vc_p4;
    u32                prof_vc_new;
    u32                prof_vc_full;
    size_t             vbo_pos;
    size_t             ebo_pos;
    u32                prof_rt_binds;
    int                gl_state_valid;
    int                last_blend_en;
    u32                last_blend_sf;
    u32                last_blend_df;
    int                last_depth_en;
    u32                last_depth_fn;
    int                last_depth_mk;
    u32                last_cmask;
    int                last_cull_en;
    u32                last_cull_mode;
    u32                last_front_face;
    GLuint             last_prog;
    GLuint             last_bound_tex[16];
} s_gl;

static const char* kFallbackVertSrc =
    "#version 430 core\n"
    "layout(location=0) in vec4 a_pos;\n"
    "layout(location=1) in vec4 a_uv1;\n"
    "layout(location=3) in vec4 a_col;\n"
    "layout(location=8) in vec4 a_uv8;\n"
    "uniform int u_screen_mode;\n"
    "uniform vec2 u_viewport;\n"
    "layout(location=0) out vec4 v_col0;\n"
    "layout(location=1) out vec4 v_col1;\n"
    "layout(location=2) out vec4 v_fog;\n"
    "layout(location=3) out vec4 v_t0;\n"
    "void main() {\n"
    "    v_col0 = a_col;\n"
    "    v_col1 = vec4(0.0);\n"
    "    v_fog  = vec4(0.0);\n"
    "    v_t0   = (length(a_uv8.xy) > 0.0) ? a_uv8 : a_uv1;\n"
    "    if (u_screen_mode != 0) {\n"
    "        float nx = (a_pos.x / u_viewport.x) * 2.0 - 1.0;\n"
    "        float ny = 1.0 - (a_pos.y / u_viewport.y) * 2.0;\n"
    "        gl_Position = vec4(nx, ny, 0.0, 1.0);\n"
    "    } else {\n"
    "        float w = (abs(a_pos.w) > 1e-6) ? a_pos.w : 1.0;\n"
    "        gl_Position = vec4(a_pos.xyz, w);\n"
    "    }\n"
    "}\n";

static const char* kFrag3DSrc =
    "#version 430 core\n"
    "layout(location=0) in vec4 v_col0;\n"
    "layout(location=1) in vec4 v_col1;\n"
    "layout(location=2) in vec4 v_fog;\n"
    "layout(location=3) in vec4 v_t0;\n"
    "uniform int  u_has_tex;\n"
    "uniform int  u_yuv_mode;\n"
    "uniform vec2 u_uv_scale;\n"
    "layout(binding=0) uniform sampler2D u_tex0;\n"
    "layout(binding=1) uniform sampler2D u_tex1;\n"
    "layout(binding=2) uniform sampler2D u_tex2;\n"
    "out vec4 o_col;\n"
    "void main() {\n"
    "    vec4 col = v_col0;\n"
    "    if ((u_has_tex != 0 || u_yuv_mode != 0) && length(col.rgb) < 1e-5 && col.a > 0.99) col = vec4(1.0);\n"
    "    if (u_yuv_mode != 0) {\n"
    "        vec2 uv = v_t0.xy * u_uv_scale;\n"
    "        float y = texture(u_tex0, uv).r;\n"
    "        float cb = texture(u_tex1, uv).r - 0.5;\n"
    "        float cr = texture(u_tex2, uv).r - 0.5;\n"
    "        vec3 rgb = vec3(y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb);\n"
    "        o_col = vec4(clamp(rgb, 0.0, 1.0), 1.0);\n"
    "        return;\n"
    "    }\n"
    "    if (u_has_tex != 0) {\n"
    "        vec2 uv = v_t0.xy * u_uv_scale;\n"
    "        vec4 t = texture(u_tex0, uv);\n"
    "        col = t * col;\n"
    "    }\n"
    "    if (col.a < 0.004) discard;\n"
    "    o_col = col;\n"
    "}\n";

static GLuint compile_shader(GLenum type, const char* src, const char* tag)
{
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(sh, sizeof(log), NULL, log);
        fprintf(stderr, "[rsx_gl] %s compile error: %s\n", tag, log);
        fflush(stderr);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static u64 fnv1a_64(const void* data, size_t len, u64 seed)
{
    const u8* p = (const u8*)data;
    u64 h = seed ? seed : 14695981039346656037ull;
    for (size_t i = 0; i < len; i++) {
        h ^= (u64)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static GLuint gl_make_separable(GLuint shader)
{
    if (!shader) return 0;
    GLuint p = glCreateProgram();
    glProgramParameteri(p, GL_PROGRAM_SEPARABLE, GL_TRUE);
    glAttachShader(p, shader);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

static GLuint gl_get_vs(const rsx_state* st, u64* out_hash, GLuint* out_sep)
{
    if (out_sep) *out_sep = 0;
    if (!st || st->vp_ucode_bytes < 16) return 0;
    u32 start_off = st->transform_program_start * 16u;
    if (start_off >= st->vp_ucode_bytes) start_off = 0;
    u32 avail = st->vp_ucode_bytes - start_off;
    if (avail < 16) return 0;

    /* Fast-path check: avoid re-hashing 8 KB of VP microcode on every draw call */
    static u32 s_last_start = 0xFFFFFFFFu, s_last_avail = 0, s_last_branch = 0;
    static u64 s_last_head = 0, s_last_tail = 0, s_last_h = 0;
    static GLuint s_last_vs = 0, s_last_vs_sep = 0;
    u64 head_q = 0, tail_q = 0;
    memcpy(&head_q, st->vp_ucode + start_off, 8);
    memcpy(&tail_q, st->vp_ucode + start_off + avail - 8, 8);
    if (s_last_vs && st->transform_program_start == s_last_start &&
        avail == s_last_avail && st->transform_branch_bits == s_last_branch &&
        head_q == s_last_head && tail_q == s_last_tail) {
        *out_hash = s_last_h;
        if (out_sep) *out_sep = s_last_vs_sep;
        return s_last_vs;
    }

    u64 h = fnv1a_64(st->vp_ucode + start_off, avail, 14695981039346656037ull);
    h ^= ((u64)st->transform_program_start << 32) | st->transform_branch_bits;
    *out_hash = h;

    u32 mask = GL_SH_CACHE_SIZE - 1u;
    u32 start = (u32)(h ^ (h >> 32)) & mask;
    GlShaderCacheEntry* empty = NULL;
    for (u32 k = 0; k < GL_SH_CACHE_SIZE; k++) {
        GlShaderCacheEntry* e = &s_gl.vs_cache[(start + k) & mask];
        if (!e->shader && !e->failed) {
            empty = e;
            break;
        }
        if (e->hash == h) {
            GLuint ret = e->failed ? 0 : e->shader;
            if (ret) {
                s_last_start = st->transform_program_start; s_last_avail = avail;
                s_last_branch = st->transform_branch_bits; s_last_head = head_q;
                s_last_tail = tail_q; s_last_h = h; s_last_vs = ret; s_last_vs_sep = e->sep_prog;
                if (out_sep) *out_sep = e->sep_prog;
            }
            return ret;
        }
    }
    if (!empty) empty = &s_gl.vs_cache[start];
    if (empty->sep_prog) { glDeleteProgram(empty->sep_prog); empty->sep_prog = 0; }
    if (empty->shader) { glDeleteShader(empty->shader); empty->shader = 0; }
    empty->hash = h;
    empty->failed = 0;

    char* glsl = rsx_vp_hlsl_to_glsl430(st->vp_ucode + start_off, avail,
                                        st->transform_program_start, st->transform_branch_bits);
    if (!glsl) { empty->failed = 1; return 0; }
    if (strstr(glsl, "_pc")) {
        static int s_flow_dump = 0;
        if (s_flow_dump < 2) {
            s_flow_dump++;
            FILE* ff = fopen("sdmc:/switch/ratchet_tod/vp_flow_diag.txt", s_flow_dump == 1 ? "w" : "a");
            if (ff) {
                fprintf(ff, "=== VP-FLOW #%d start=%u branch=0x%X bytes=%u ===\n%s\n",
                        s_flow_dump, st->transform_program_start, st->transform_branch_bits, avail, glsl);
                fclose(ff);
            }
        }
    }
    GLuint vs = compile_shader(GL_VERTEX_SHADER, glsl, "NV40-VP");
    free(glsl);
    if (!vs) { empty->failed = 1; return 0; }

    empty->shader = vs;
    empty->sep_prog = 0;
    s_last_start = st->transform_program_start; s_last_avail = avail;
    s_last_branch = st->transform_branch_bits; s_last_head = head_q;
    s_last_tail = tail_q; s_last_h = h; s_last_vs = vs; s_last_vs_sep = empty->sep_prog;
    if (out_sep) *out_sep = empty->sep_prog;
    static int s_vp_ok = 0;
    if (s_vp_ok < 16) {
        s_vp_ok++;
        fprintf(stderr, "[rsx_gl] NV40 VP compiled OK #%d (hash=0x%016llX bytes=%u start=%u)\n",
                s_vp_ok, (unsigned long long)h, avail, st->transform_program_start);
        fflush(stderr);
    }
    return vs;
}

static GLuint gl_get_fs(const rsx_state* st, u64* out_hash, GLuint* out_sep)
{
    if (out_sep) *out_sep = 0;
    *out_hash = 0;
    if (!st || !st->shader_program || !vm_base) return 0;

    const u32 fp_off = st->shader_program & ~3u;
    const u32 fp_loc = st->shader_program & 3u;
    const u32 fp_ea  = cellGcmResolveLocated(fp_loc == 1u, fp_off);
    if (fp_ea == 0xFFFFFFFFu) return 0;

    u32 unnorm_mask = 0;
    u32 dim[16][2];
    memset(dim, 0, sizeof(dim));
    for (int u = 0; u < 16; u++) {
        if (s_gl.tex[u].valid && (s_gl.tex[u].fmt & 0x40u) && s_gl.tex[u].w && s_gl.tex[u].h) {
            unnorm_mask |= (1u << u);
            dim[u][0] = s_gl.tex[u].w;
            dim[u][1] = s_gl.tex[u].h;
        }
    }

    /* O(1) fast-path lookup on (fp_ea, ctrl, unnorm_mask) -- avoids scanning
     * guest VRAM bytecode on every draw call! */
    const u32 ctrl_key = st->shader_control & 0x40u;
    const u32 fslot = (fp_ea ^ (fp_ea >> 6) ^ (unnorm_mask * 31u)) & (GL_FP_FAST_SIZE - 1u);
    if (s_gl.fp_fast[fslot].valid &&
        s_gl.fp_fast[fslot].fp_ea == fp_ea &&
        s_gl.fp_fast[fslot].ctrl == ctrl_key &&
        s_gl.fp_fast[fslot].unnorm_mask == unnorm_mask) {
        *out_hash = s_gl.fp_fast[fslot].hash;
        if (out_sep) *out_sep = s_gl.fp_fast[fslot].sep_prog;
        return s_gl.fp_fast[fslot].shader;
    }

    if (fp_ea >= 0x5C000000u) return 0;
    const u8* ucode = vm_base + fp_ea;
    const u32 fp_bytes = rsx_fp_program_size(ucode, 16384u);
    if (fp_bytes < 16) return 0;

    u64 h = fnv1a_64(ucode, fp_bytes, 14695981039346656037ull);
    h ^= ((u64)ctrl_key << 48) ^ ((u64)unnorm_mask << 32);
    if (unnorm_mask) h = fnv1a_64(dim, sizeof(dim), h);
    if (h == 0) h = 1;
    *out_hash = h;

    u32 mask = GL_SH_CACHE_SIZE - 1u;
    u32 start = (u32)(h ^ (h >> 32)) & mask;
    GlShaderCacheEntry* empty = NULL;
    for (u32 k = 0; k < GL_SH_CACHE_SIZE; k++) {
        GlShaderCacheEntry* e = &s_gl.fs_cache[(start + k) & mask];
        if (!e->shader && !e->failed) {
            empty = e;
            break;
        }
        if (e->hash == h) {
            GLuint sh = e->failed ? 0 : e->shader;
            s_gl.fp_fast[fslot] = (GlFpFastEntry){ fp_ea, ctrl_key, unnorm_mask, sh ? h : 0, sh, e->sep_prog, 1 };
            if (out_sep) *out_sep = e->sep_prog;
            return sh;
        }
    }
    if (!empty) empty = &s_gl.fs_cache[start];
    if (empty->sep_prog) { glDeleteProgram(empty->sep_prog); empty->sep_prog = 0; }
    if (empty->shader) { glDeleteShader(empty->shader); empty->shader = 0; }
    empty->hash = h;
    empty->failed = 0;

    char* glsl = rsx_fp_hlsl_to_glsl430(ucode, fp_bytes, st->shader_control, unnorm_mask, dim);
    if (!glsl) { empty->failed = 1; *out_hash = 0; return 0; }
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, glsl, "NV40-FP");
    if (!fs) {
        static int s_fp_fail = 0;
        if (s_fp_fail < 3) {
            s_fp_fail++;
            char path[128];
            snprintf(path, sizeof(path), "sdmc:/switch/ratchet_tod/fp_fail_%d.glsl", s_fp_fail);
            FILE* f = fopen(path, "w");
            if (f) { fputs(glsl, f); fclose(f); }
        }
        free(glsl);
        empty->failed = 1;
        *out_hash = 0;
        return 0;
    }
    free(glsl);

    empty->shader = fs;
    empty->sep_prog = 0;
    s_gl.fp_fast[fslot] = (GlFpFastEntry){ fp_ea, ctrl_key, unnorm_mask, h, fs, empty->sep_prog, 1 };
    if (out_sep) *out_sep = empty->sep_prog;
    static int s_fp_ok = 0;
    if (s_fp_ok < 16) {
        s_fp_ok++;
        fprintf(stderr, "[rsx_gl] NV40 FP compiled OK #%d (hash=0x%016llX bytes=%u ctrl=0x%X unnorm=0x%X)\n",
                s_fp_ok, (unsigned long long)h, fp_bytes, st->shader_control, unnorm_mask);
        fflush(stderr);
    }
    return fs;
}

static u64 gl_peek_vs_hash(const rsx_state* st)
{
    if (!st || st->vp_ucode_bytes < 16) return 0;
    u32 start_off = st->transform_program_start * 16u;
    if (start_off >= st->vp_ucode_bytes) start_off = 0;
    u32 avail = st->vp_ucode_bytes - start_off;
    if (avail < 16) return 0;
    static u32 s_ls = 0xFFFFFFFFu, s_la = 0, s_lb = 0;
    static u64 s_lh = 0, s_lt = 0, s_lhash = 0;
    u64 hq = 0, tq = 0;
    memcpy(&hq, st->vp_ucode + start_off, 8);
    memcpy(&tq, st->vp_ucode + start_off + avail - 8, 8);
    if (s_lhash && st->transform_program_start == s_ls && avail == s_la &&
        st->transform_branch_bits == s_lb && hq == s_lh && tq == s_lt) {
        return s_lhash;
    }
    u64 h = fnv1a_64(st->vp_ucode + start_off, avail, 14695981039346656037ull);
    h ^= ((u64)st->transform_program_start << 32) | st->transform_branch_bits;
    if (!h) h = 1;
    s_ls = st->transform_program_start; s_la = avail; s_lb = st->transform_branch_bits;
    s_lh = hq; s_lt = tq; s_lhash = h;
    return h;
}

static u64 gl_peek_fs_hash(const rsx_state* st, u32* out_fp_ea, u32* out_ctrl, u32* out_unnorm, u32* out_fslot)
{
    if (!st || !st->shader_program || !vm_base) return 0;
    const u32 fp_off = st->shader_program & ~3u;
    const u32 fp_loc = st->shader_program & 3u;
    const u32 fp_ea  = cellGcmResolveLocated(fp_loc == 1u, fp_off);
    if (fp_ea == 0xFFFFFFFFu || fp_ea >= 0x5C000000u) return 0;
    u32 unnorm_mask = 0;
    u32 dim[16][2];
    memset(dim, 0, sizeof(dim));
    for (int u = 0; u < 16; u++) {
        if (s_gl.tex[u].valid && (s_gl.tex[u].fmt & 0x40u) && s_gl.tex[u].w && s_gl.tex[u].h) {
            unnorm_mask |= (1u << u);
            dim[u][0] = s_gl.tex[u].w;
            dim[u][1] = s_gl.tex[u].h;
        }
    }
    const u32 ctrl_key = st->shader_control & 0x40u;
    const u32 fslot = (fp_ea ^ (fp_ea >> 6) ^ (unnorm_mask * 31u)) & (GL_FP_FAST_SIZE - 1u);
    if (out_fp_ea) *out_fp_ea = fp_ea;
    if (out_ctrl)  *out_ctrl  = ctrl_key;
    if (out_unnorm)*out_unnorm= unnorm_mask;
    if (out_fslot) *out_fslot = fslot;
    if (s_gl.fp_fast[fslot].valid && s_gl.fp_fast[fslot].fp_ea == fp_ea &&
        s_gl.fp_fast[fslot].ctrl == ctrl_key && s_gl.fp_fast[fslot].unnorm_mask == unnorm_mask) {
        return s_gl.fp_fast[fslot].hash;
    }
    const u8* ucode = vm_base + fp_ea;
    const u32 fp_bytes = rsx_fp_program_size(ucode, 16384u);
    if (fp_bytes < 16) return 0;
    u64 h = fnv1a_64(ucode, fp_bytes, 14695981039346656037ull);
    h ^= ((u64)ctrl_key << 48) ^ ((u64)unnorm_mask << 32);
    if (unnorm_mask) h = fnv1a_64(dim, sizeof(dim), h);
    if (h == 0) h = 1;
    return h;
}

typedef struct {
    u32 magic;
    u32 version;
    u32 format;
    u32 length;
} GlProgBinHeader;
#define GL_PROG_BIN_MAGIC   0x52435343u
#define GL_PROG_BIN_VERSION 1u

static GlProgCacheEntry* gl_get_program(const rsx_state* st)
{
    u64 vp_hash = gl_peek_vs_hash(st);
    if (!vp_hash) return NULL;

    u32 fp_ea = 0, fp_ctrl = 0, fp_unnorm = 0, fslot = 0;
    u64 fp_hash = gl_peek_fs_hash(st, &fp_ea, &fp_ctrl, &fp_unnorm, &fslot);
    const int is_real_fp = (fp_hash != 0);

    u32 mask = GL_PROG_CACHE_SIZE - 1u;
    u32 start = (u32)((vp_hash ^ fp_hash) ^ ((vp_hash ^ fp_hash) >> 32)) & mask;
    GlProgCacheEntry* empty = NULL;
    for (u32 k = 0; k < GL_PROG_CACHE_SIZE; k++) {
        GlProgCacheEntry* e = &s_gl.prog_cache[(start + k) & mask];
        if (!e->prog && !e->vs_sep && !e->failed) {
            empty = e;
            break;
        }
        if (e->vp_hash == vp_hash && e->fp_hash == fp_hash) {
            return e->failed ? NULL : e;
        }
    }
    if (!empty) empty = &s_gl.prog_cache[start];
    if (empty->prog) { glDeleteProgram(empty->prog); empty->prog = 0; }
    s_gl.prof_prog_miss++;
    empty->vp_hash    = vp_hash;
    empty->fp_hash    = fp_hash;
    empty->vs_sep     = 0;
    empty->fs_sep     = 0;
    empty->is_real_fp = is_real_fp;
    empty->failed     = 0;

    GLuint prog = 0;
    int loaded_from_disk = 0;
    if (s_gl.has_prog_binary && is_real_fp) {
        char cpath[160];
        snprintf(cpath, sizeof(cpath), "sdmc:/switch/ratchet_tod/shader_cache/%016llX_%016llX.bin",
                 (unsigned long long)vp_hash, (unsigned long long)fp_hash);
        FILE* cf = fopen(cpath, "rb");
        if (cf) {
            GlProgBinHeader hdr;
            if (fread(&hdr, sizeof(hdr), 1, cf) == 1 &&
                hdr.magic == GL_PROG_BIN_MAGIC && hdr.version == GL_PROG_BIN_VERSION &&
                hdr.length > 0 && hdr.length <= (8u * 1024u * 1024u)) {
                void* bin = malloc(hdr.length);
                if (bin && fread(bin, 1, hdr.length, cf) == hdr.length) {
                    GLuint p = glCreateProgram();
                    glProgramBinary(p, (GLenum)hdr.format, bin, (GLsizei)hdr.length);
                    GLint ok = 0;
                    glGetProgramiv(p, GL_LINK_STATUS, &ok);
                    if (ok) {
                        prog = p;
                        loaded_from_disk = 1;
                    } else {
                        glDeleteProgram(p);
                    }
                }
                free(bin);
            }
            fclose(cf);
        }
    }

    if (!prog) {
        u64 vh2 = 0, fh2 = 0;
        GLuint vs_sep = 0, fs_sep = 0;
        u32 tp0 = SDL_GetTicks();
        GLuint vs = gl_get_vs(st, &vh2, &vs_sep);
        u32 tp1 = SDL_GetTicks();
        s_gl.prof_p_vs += (tp1 - tp0);
        if (!vs) { empty->failed = 1; return NULL; }
        GLuint fs = gl_get_fs(st, &fh2, &fs_sep);
        u32 tp2 = SDL_GetTicks();
        s_gl.prof_p_fs += (tp2 - tp1);
        if (!fs) { fs = s_gl.fs_3d; fs_sep = 0; }
        if (is_real_fp && 0 && vs_sep && fs_sep && s_gl.pipeline) {
            empty->prog       = 0;
            empty->vs_sep     = vs_sep;
            empty->fs_sep     = fs_sep;
            empty->u_has_tex  = -1;
            empty->u_yuv_mode = -1;
            empty->u_uv_scale = -1;
            return empty;
        }

        prog = glCreateProgram();
        if (s_gl.has_prog_binary && is_real_fp) {
            glProgramParameteri(prog, GL_PROGRAM_BINARY_RETRIEVABLE_HINT, GL_TRUE);
        }
        glAttachShader(prog, vs);
        glAttachShader(prog, fs);
        u32 tp3 = SDL_GetTicks();
        glLinkProgram(prog);
        s_gl.prof_p_lk += (SDL_GetTicks() - tp3);

        GLint ok = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[512];
            glGetProgramInfoLog(prog, sizeof(log), NULL, log);
            fprintf(stderr, "[rsx_gl] NV40 program link error (real_fp=%d): %s\n", is_real_fp, log);
            fflush(stderr);
            glDeleteProgram(prog);
            empty->failed = 1;
            return NULL;
        }

        if (s_gl.has_prog_binary && is_real_fp) {
            GLint blen = 0;
            glGetProgramiv(prog, GL_PROGRAM_BINARY_LENGTH, &blen);
            if (blen > 0 && blen <= (8 * 1024 * 1024)) {
                void* bin = malloc((size_t)blen);
                if (bin) {
                    GLenum bfmt = 0;
                    GLsizei actual = 0;
                    glGetProgramBinary(prog, blen, &actual, &bfmt, bin);
                    if (actual > 0) {
                        char cpath[160];
                        snprintf(cpath, sizeof(cpath), "sdmc:/switch/ratchet_tod/shader_cache/%016llX_%016llX.bin",
                                 (unsigned long long)vp_hash, (unsigned long long)fp_hash);
                        FILE* cf = fopen(cpath, "wb");
                        if (cf) {
                            GlProgBinHeader hdr = { GL_PROG_BIN_MAGIC, GL_PROG_BIN_VERSION, (u32)bfmt, (u32)actual };
                            fwrite(&hdr, sizeof(hdr), 1, cf);
                            fwrite(bin, 1, (size_t)actual, cf);
                            fclose(cf);
                        }
                    }
                    free(bin);
                }
            }
        }
    } else {
        /* Populate fp_fast even on disk-cache hit so subsequent draws are O(1) */
        if (fp_ea && !s_gl.fp_fast[fslot].valid) {
            s_gl.fp_fast[fslot] = (GlFpFastEntry){ fp_ea, fp_ctrl, fp_unnorm, fp_hash, 0, 0, 1 };
        }
    }
    (void)loaded_from_disk;

    if (s_gl.pipeline_bound) { glBindProgramPipeline(0); s_gl.pipeline_bound = 0; }
    glUseProgram(prog);
    s_gl.cur_bound_prog = prog;
    for (int u = 0; u < 16; u++) {
        char uname[16];
        snprintf(uname, sizeof(uname), "u_tex%d", u);
        GLint loc = glGetUniformLocation(prog, uname);
        if (loc >= 0) glUniform1i(loc, u);
    }

    empty->prog       = prog;
    empty->u_has_tex  = is_real_fp ? -1 : glGetUniformLocation(prog, "u_has_tex");
    empty->u_yuv_mode = is_real_fp ? -1 : glGetUniformLocation(prog, "u_yuv_mode");
    empty->u_uv_scale = is_real_fp ? -1 : glGetUniformLocation(prog, "u_uv_scale");
    return empty;
}

static int gl_is_display_buffer(u32 off)
{
    /* Ratchet & Clank ToD 1280x720x4 display buffers (Tile 2: 0x00000000 size 0x870000 ->
     * 2 buffers at 0x00000000 and 0x00438000). 0x00870000 is Tile 1 = offscreen 3D HDR RT! */
    return (off == 0x0u || off == 0x438000u);
}

static GlFboEntry* gl_get_rt_color(u32 off, u32 w, u32 h)
{
    if (!w || !h || w > 2048 || h > 2048) return NULL;
    GlFboEntry* empty = NULL;
    for (int i = 0; i < GL_FBO_CACHE_SIZE; i++) {
        if (s_gl.fbo_cache[i].valid && s_gl.fbo_cache[i].offset == off &&
            s_gl.fbo_cache[i].w == w && s_gl.fbo_cache[i].h == h) {
            return &s_gl.fbo_cache[i];
        }
        if (!empty && !s_gl.fbo_cache[i].valid) empty = &s_gl.fbo_cache[i];
    }
    if (!empty) empty = &s_gl.fbo_cache[(off ^ (w << 4) ^ h) % GL_FBO_CACHE_SIZE];

    if (empty->valid) {
        if (empty->color_tex) glDeleteTextures(1, &empty->color_tex);
        empty->color_tex = 0;
        empty->valid = 0;
    }

    glGenTextures(1, &empty->color_tex);
    glBindTexture(GL_TEXTURE_2D, empty->color_tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, (GLsizei)w, (GLsizei)h, 0, GL_RGBA, GL_FLOAT, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    empty->offset = off;
    empty->ea     = cellGcmResolveLocated(1, off);
    empty->w      = w;
    empty->h      = h;
    empty->valid  = 1;
    fprintf(stderr, "[rsx_gl] Created RT color off=0x%08X ea=0x%08X (%ux%u)\n", off, empty->ea, w, h);
    fflush(stderr);
    return empty;
}

static GlDepthEntry* gl_get_rt_depth(u32 off, u32 w, u32 h)
{
    if (!w || !h || w > 2048 || h > 2048) return NULL;
    GlDepthEntry* empty = NULL;
    for (int i = 0; i < GL_DEPTH_CACHE_SIZE; i++) {
        if (s_gl.depth_cache[i].valid && s_gl.depth_cache[i].offset == off &&
            s_gl.depth_cache[i].w == w && s_gl.depth_cache[i].h == h) {
            return &s_gl.depth_cache[i];
        }
        if (!empty && !s_gl.depth_cache[i].valid) empty = &s_gl.depth_cache[i];
    }
    if (!empty) empty = &s_gl.depth_cache[(off ^ (w << 4) ^ h) % GL_DEPTH_CACHE_SIZE];

    if (empty->valid) {
        if (empty->depth_tex) glDeleteTextures(1, &empty->depth_tex);
        empty->depth_tex = 0;
        empty->valid = 0;
    }

    glGenTextures(1, &empty->depth_tex);
    glBindTexture(GL_TEXTURE_2D, empty->depth_tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, (GLsizei)w, (GLsizei)h, 0,
                 GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    empty->offset = off;
    empty->ea     = cellGcmResolveLocated(1, off);
    empty->w      = w;
    empty->h      = h;
    empty->valid  = 1;
    fprintf(stderr, "[rsx_gl] Created RT depth off=0x%08X ea=0x%08X (%ux%u)\n", off, empty->ea, w, h);
    fflush(stderr);
    return empty;
}

static void gl_bind_current_rt(const rsx_state* st)
{
    if (!st) return;
    u32 cw = st->surface_clip_w ? st->surface_clip_w : s_gl.width;
    u32 ch = st->surface_clip_h ? st->surface_clip_h : s_gl.height;

    if (s_gl.last_rt_valid &&
        s_gl.last_rt_target == st->color_target &&
        s_gl.last_rt_zeta   == st->surface_zeta_offset &&
        s_gl.last_rt_cw     == cw &&
        s_gl.last_rt_ch     == ch &&
        memcmp(s_gl.last_rt_offs, st->surface_color_offset, sizeof(s_gl.last_rt_offs)) == 0) {
        goto set_vp;
    }
    s_gl.prof_rt_binds++;
    s_gl.last_rt_target = st->color_target;
    s_gl.last_rt_zeta   = st->surface_zeta_offset;
    s_gl.last_rt_cw     = cw;
    s_gl.last_rt_ch     = ch;
    memcpy(s_gl.last_rt_offs, st->surface_color_offset, sizeof(s_gl.last_rt_offs));
    s_gl.last_rt_valid  = 1;

    u32 rt_offs[4] = {0, 0, 0, 0};
    int num_rt = 0;
    switch (st->color_target) {
    case CELL_GCM_SURFACE_TARGET_NONE:
        num_rt = 0;
        break;
    case CELL_GCM_SURFACE_TARGET_1:
        rt_offs[0] = st->surface_color_offset[1];
        num_rt = 1;
        break;
    case CELL_GCM_SURFACE_TARGET_MRT1:
        rt_offs[0] = st->surface_color_offset[0];
        rt_offs[1] = st->surface_color_offset[1];
        num_rt = 2;
        break;
    case CELL_GCM_SURFACE_TARGET_MRT2:
        rt_offs[0] = st->surface_color_offset[0];
        rt_offs[1] = st->surface_color_offset[1];
        rt_offs[2] = st->surface_color_offset[2];
        num_rt = 3;
        break;
    case CELL_GCM_SURFACE_TARGET_MRT3:
        rt_offs[0] = st->surface_color_offset[0];
        rt_offs[1] = st->surface_color_offset[1];
        rt_offs[2] = st->surface_color_offset[2];
        rt_offs[3] = st->surface_color_offset[3];
        num_rt = 4;
        break;
    case CELL_GCM_SURFACE_TARGET_0:
    default:
        rt_offs[0] = st->surface_color_offset[0];
        num_rt = 1;
        break;
    }

    if (num_rt == 1 && gl_is_display_buffer(rt_offs[0])) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        s_gl.cur_rt_w = s_gl.width;
        s_gl.cur_rt_h = s_gl.height;
    } else {
        if (!s_gl.mrt_fbo) glGenFramebuffers(1, &s_gl.mrt_fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, s_gl.mrt_fbo);

        GLenum draw_bufs[4] = { GL_NONE, GL_NONE, GL_NONE, GL_NONE };
        for (int i = 0; i < 4; i++) {
            if (i < num_rt) {
                GlFboEntry* c = gl_get_rt_color(rt_offs[i], cw, ch);
                if (c) {
                    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i,
                                           GL_TEXTURE_2D, c->color_tex, 0);
                    draw_bufs[i] = GL_COLOR_ATTACHMENT0 + i;
                } else {
                    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i,
                                           GL_TEXTURE_2D, 0, 0);
                }
            } else {
                glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i,
                                       GL_TEXTURE_2D, 0, 0);
            }
        }
        if (num_rt > 0) glDrawBuffers(num_rt, draw_bufs);
        else            glDrawBuffer(GL_NONE);

        GlDepthEntry* d = gl_get_rt_depth(st->surface_zeta_offset, cw, ch);
        if (d) {
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                                   GL_TEXTURE_2D, d->depth_tex, 0);
        } else {
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                                   GL_TEXTURE_2D, 0, 0);
        }

        s_gl.cur_rt_w = cw;
        s_gl.cur_rt_h = ch;
    }

set_vp:
    if (st->viewport_w > 0 && st->viewport_h > 0 && st->viewport_w <= 4096 && st->viewport_h <= 4096) {
        GLint vy = (GLint)s_gl.cur_rt_h - (GLint)(st->viewport_y + st->viewport_h);
        if (vy < 0) vy = 0;
        glViewport((GLint)st->viewport_x, vy, (GLsizei)st->viewport_w, (GLsizei)st->viewport_h);
    } else {
        glViewport(0, 0, (GLsizei)s_gl.cur_rt_w, (GLsizei)s_gl.cur_rt_h);
    }
}

static int gl_ensure_vbuf(size_t needed)
{
    if (needed <= s_gl.vcap) return 1;
    size_t cap = s_gl.vcap ? s_gl.vcap : 4096;
    while (cap < needed) cap *= 2;
    GlFullVert* nb = (GlFullVert*)realloc(s_gl.vbuf, cap * sizeof(GlFullVert));
    if (!nb) return 0;
    s_gl.vbuf = nb;
    s_gl.vcap = cap;
    return 1;
}

static int gl_ensure_ebuf(size_t needed)
{
    if (needed <= s_gl.ecap) return 1;
    size_t cap = s_gl.ecap ? s_gl.ecap : 4096;
    while (cap < needed) cap *= 2;
    u32* nb = (u32*)realloc(s_gl.ebuf, cap * sizeof(u32));
    if (!nb) return 0;
    s_gl.ebuf = nb;
    s_gl.ecap = cap;
    return 1;
}

static void gl_set_render_target(void* ud, const rsx_state* st)
{
    (void)ud;
    s_gl.state = st;
    if (s_gl.inited) {
        s_gl.last_rt_valid = 0;
    s_gl.gl_state_valid = 0;
    s_gl.last_prog = 0;
    memset(s_gl.last_bound_tex, 0, sizeof(s_gl.last_bound_tex));
        gl_bind_current_rt(st);
    }
}
static void gl_set_vertex_attribs(void* ud, const rsx_state* st) { (void)ud; s_gl.state = st; }
static void gl_set_shader(void* ud, const rsx_state* st) { (void)ud; s_gl.state = st; }

static void gl_clear(void* ud, u32 flags, u32 color, float depth, u8 stencil)
{
    (void)ud;
    if (!s_gl.inited) return;
    if (s_gl.state) gl_bind_current_rt(s_gl.state);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    s_gl.gl_state_valid = 0;
    GLbitfield mask = 0;
    if (flags & 0xF0u) {
        float a = ((color >> 24) & 0xFFu) / 255.0f;
        float r = ((color >> 16) & 0xFFu) / 255.0f;
        float g = ((color >> 8)  & 0xFFu) / 255.0f;
        float b = ( color        & 0xFFu) / 255.0f;
        glClearColor(r, g, b, a);
        mask |= GL_COLOR_BUFFER_BIT;
    }
    if (flags & 0x01u) {
        glClearDepth((double)depth);
        mask |= GL_DEPTH_BUFFER_BIT;
    }
    if (flags & 0x02u) {
        glClearStencil((GLint)stencil);
        mask |= GL_STENCIL_BUFFER_BIT;
    }
    if (mask) glClear(mask);
}

static GLint rsx_wrap_to_gl(u32 w)
{
    switch (w & 0xFu) {
    case 1: return GL_REPEAT;
    case 2: return GL_MIRRORED_REPEAT;
    default: return GL_CLAMP_TO_EDGE;
    }
}

static void gl_bind_texture(void* ud, u32 unit, const rsx_texture_state* tex)
{
    (void)ud;
    if (!s_gl.inited || unit >= 16 || !tex) return;
    GlTexSlot* slot = &s_gl.tex[unit];

    if (!(tex->control0 & 0x80000000u) || !tex->offset) {
        slot->valid = 0;
        return;
    }

    u32 w = (tex->image_rect >> 16) & 0xFFFFu;
    u32 h =  tex->image_rect        & 0xFFFFu;
    if (!w || !h || w > 4096u || h > 4096u) {
        slot->valid = 0;
        return;
    }

    u32 ea = cellGcmResolveLocated((tex->format & 3u) == 1u, tex->offset);
    if (!vm_base || ea == 0xFFFFFFFFu) {
        slot->valid = 0;
        return;
    }

    const u32 fmt = (tex->format >> 8) & 0xFFu;

    /* Zero-copy bind if this texture is one of our GPU FBO render targets!
     * Prefer exact (ea, w, h) match first (bloom mipmaps reuse scratch offsets). */
    GlFboEntry* fbo_hit = NULL;
    for (int i = 0; i < GL_FBO_CACHE_SIZE; i++) {
        if (s_gl.fbo_cache[i].valid && s_gl.fbo_cache[i].ea == ea) {
            if (s_gl.fbo_cache[i].w == w && s_gl.fbo_cache[i].h == h) {
                fbo_hit = &s_gl.fbo_cache[i];
                break;
            }
            if (!fbo_hit) fbo_hit = &s_gl.fbo_cache[i];
        }
    }
    if (fbo_hit) {
        slot->tex_id = fbo_hit->color_tex;
        slot->ea     = ea;
        slot->w      = w;
        slot->h      = h;
        slot->fmt    = fmt;
        slot->valid  = 1;
        return;
    }

    GlDepthEntry* depth_hit = NULL;
    for (int i = 0; i < GL_DEPTH_CACHE_SIZE; i++) {
        if (s_gl.depth_cache[i].valid && s_gl.depth_cache[i].ea == ea) {
            if (s_gl.depth_cache[i].w == w && s_gl.depth_cache[i].h == h) {
                depth_hit = &s_gl.depth_cache[i];
                break;
            }
            if (!depth_hit) depth_hit = &s_gl.depth_cache[i];
        }
    }
    if (depth_hit) {
        slot->tex_id = depth_hit->depth_tex;
        slot->ea     = ea;
        slot->w      = depth_hit->w;
        slot->h      = depth_hit->h;
        slot->fmt    = fmt;
        slot->valid  = 1;
        return;
    }

    rsx_tex_layout tl;
    rsx_texture_layout(fmt, w, h, &tl);

    /* Dynamic Bink R8 YUV planes live in RSX IO main RAM (0x20000000..0x2FFFFFFF) */
    const int is_dynamic_yuv = (!tl.compressed && tl.bytes_per_texel == 1 && !tl.swizzled && ea >= 0x20000000u && ea < 0x30000000u);

    /* 256-entry GPU Texture Cache on (ea, w, h, fmt) -- eliminates per-frame CPU
     * swizzle decoding and glTexImage2D reallocations when units switch textures! */
    const u32 h0 = ((ea >> 4) ^ (w << 12) ^ (h << 2) ^ (fmt * 2654435761u)) & (GL_TEX_CACHE_SIZE - 1u);
    GlTexCacheEntry* entry = NULL;
    GlTexCacheEntry* lru   = &s_gl.tex_cache[h0];
    int hit = 0;
    for (u32 p = 0; p < 16u; p++) {
        GlTexCacheEntry* e = &s_gl.tex_cache[(h0 + p) & (GL_TEX_CACHE_SIZE - 1u)];
        if (e->valid && e->ea == ea && e->w == w && e->h == h && e->fmt == fmt) {
            entry = e;
            hit = 1;
            break;
        }
        if (!e->valid && !entry) entry = e;
        if (e->last_use < lru->last_use) lru = e;
    }
    if (!entry) entry = lru;

    s_gl.tex_clock++;
    if (hit && !is_dynamic_yuv) {
        entry->last_use = s_gl.tex_clock;
        slot->tex_id = entry->tex_id;
        slot->ea = ea; slot->w = w; slot->h = h;
        slot->fmt = fmt; slot->pitch = tl.row_bytes;
        slot->valid = 1;
        return;
    }

    if (ea >= 0x5C000000u || (u64)ea + (u64)tl.face_bytes > 0x5C000000ull) {
        static int s_td1 = 0;
        if (s_td1 < 8 && ++s_td1) {
            fprintf(stderr, "[TEX-DROP] OOB unit=%u ea=0x%X w=%u h=%u fmt=0x%X bytes=%u\n",
                    unit, ea, w, h, fmt, tl.face_bytes);
        }
        slot->valid = 0;
        return;
    }
    if (!entry->tex_id) glGenTextures(1, &entry->tex_id);
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(GL_TEXTURE_2D, entry->tex_id);
    s_gl.last_bound_tex[unit] = entry->tex_id;

    if (hit && is_dynamic_yuv) {
        /* Fast-path in-place update for dynamic Bink Y/Cb/Cr plane */
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)w, (GLsizei)h,
                        GL_RED, GL_UNSIGNED_BYTE, vm_base + ea);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        entry->last_use = s_gl.tex_clock;
        slot->tex_id = entry->tex_id;
        slot->ea = ea; slot->w = w; slot->h = h;
        slot->fmt = fmt; slot->pitch = tl.row_bytes;
        slot->valid = 1;
        return;
    }

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, rsx_wrap_to_gl(tex->address));
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, rsx_wrap_to_gl(tex->address >> 8));

    if (tl.compressed) {
        u32 t0 = SDL_GetTicks();
        static const GLint swiz_rgba[4] = { GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA };
        glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, swiz_rgba);
        GLenum gl_fmt = 0;
        if (tl.fmt == RSX_TEXFMT_BC1)      gl_fmt = 0x83F1;
        else if (tl.fmt == RSX_TEXFMT_BC2) gl_fmt = 0x83F2;
        else if (tl.fmt == RSX_TEXFMT_BC3) gl_fmt = 0x83F3;
        else {
            static int s_td2 = 0;
            if (s_td2 < 8 && ++s_td2) {
                fprintf(stderr, "[TEX-DROP] comp unit=%u ea=0x%X w=%u h=%u fmt=0x%X tl_fmt=%u\n",
                        unit, ea, w, h, fmt, tl.fmt);
            }
            slot->valid = 0; return;
        }
        glCompressedTexImage2D(GL_TEXTURE_2D, 0, gl_fmt, (GLsizei)w, (GLsizei)h, 0,
                               (GLsizei)tl.face_bytes, vm_base + ea);
        s_gl.prof_tex_uploads++;
        s_gl.prof_tex_ms += (SDL_GetTicks() - t0);
    } else if (tl.bytes_per_texel == 1 && !tl.swizzled) {
        u32 t0 = SDL_GetTicks();
        static const GLint swiz[4] = { GL_RED, GL_RED, GL_RED, GL_RED };
        glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, swiz);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, (GLsizei)w, (GLsizei)h, 0,
                     GL_RED, GL_UNSIGNED_BYTE, vm_base + ea);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        s_gl.prof_tex_uploads++;
        s_gl.prof_tex_ms += (SDL_GetTicks() - t0);
    } else {
        u32 t0 = SDL_GetTicks();
        static const GLint swiz_rgba[4] = { GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA };
        glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, swiz_rgba);
        u8* rgba = (u8*)malloc((size_t)w * h * 4u);
        if (!rgba) return;

        if (tl.fmt == RSX_TEXFMT_R8G8B8A8) {
            rsx_texture_decode(rgba, w * 4u, vm_base + ea, w, h, &tl,
                               rsx_texture_argb_is_rgba());
        } else {
            u8* tmp = (u8*)malloc((size_t)tl.row_bytes * h);
            if (!tmp) { free(rgba); return; }
            rsx_texture_decode(tmp, tl.row_bytes, vm_base + ea, w, h, &tl, 0);
            for (u32 y = 0; y < h; y++) {
                for (u32 x = 0; x < w; x++) {
                    const u8* sp = tmp + (size_t)y * tl.row_bytes + (size_t)x * tl.bytes_per_texel;
                    u8* dp = rgba + ((size_t)y * w + x) * 4u;
                    if (tl.bytes_per_texel == 1) {
                        dp[0] = 255; dp[1] = 255; dp[2] = 255; dp[3] = sp[0];
                    } else {
                        dp[0] = sp[0];
                        dp[1] = sp[1];
                        dp[2] = tl.bytes_per_texel > 2 ? sp[2] : sp[0];
                        dp[3] = 255;
                    }
                }
            }
            free(tmp);
        }
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)w, (GLsizei)h, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        free(rgba);
        s_gl.prof_tex_uploads++;
        s_gl.prof_tex_ms += (SDL_GetTicks() - t0);
    }

    entry->ea = ea; entry->w = w; entry->h = h;
    entry->fmt = fmt; entry->addr = tex->address;
    entry->last_use = s_gl.tex_clock;
    entry->valid = 1;

    slot->tex_id = entry->tex_id;
    slot->ea = ea; slot->w = w; slot->h = h;
    slot->fmt = fmt; slot->pitch = tl.row_bytes;
    slot->valid = 1;
}

static GLenum rsx_blend_factor(u32 f, GLenum def)
{
    switch (f & 0xFFFFu) {
    case 0x0000: return GL_ZERO;
    case 0x0001: return GL_ONE;
    case 0x0300: return GL_SRC_COLOR;
    case 0x0301: return GL_ONE_MINUS_SRC_COLOR;
    case 0x0302: return GL_SRC_ALPHA;
    case 0x0303: return GL_ONE_MINUS_SRC_ALPHA;
    case 0x0304: return GL_DST_ALPHA;
    case 0x0305: return GL_ONE_MINUS_DST_ALPHA;
    case 0x0306: return GL_DST_COLOR;
    case 0x0307: return GL_ONE_MINUS_DST_COLOR;
    case 0x0308: return GL_SRC_ALPHA_SATURATE;
    case 0x8001: return GL_CONSTANT_COLOR;
    case 0x8002: return GL_ONE_MINUS_CONSTANT_COLOR;
    case 0x8003: return GL_CONSTANT_ALPHA;
    case 0x8004: return GL_ONE_MINUS_CONSTANT_ALPHA;
    default:     return def;
    }
}

static GLenum rsx_depth_func(u32 f)
{
    if (f >= 0x0200u && f <= 0x0207u) return (GLenum)f;
    return GL_LEQUAL;
}

static void gl_apply_pipeline_state(const rsx_state* st)
{
    gl_bind_current_rt(st);

    int bl_en = st->blend_enable ? 1 : 0;
    int dp_en = st->depth_test_enable ? 1 : 0;
    int dp_mk = (dp_en && st->depth_mask) ? 1 : 0;
    u32 dp_fn = st->depth_func;
    u32 cmask = st->color_mask;

    int cu_en = st->cull_face_enable ? 1 : 0;
    GLenum cu_mode = (st->cull_face == 0x0404u) ? GL_FRONT :
                     (st->cull_face == 0x0408u) ? GL_FRONT_AND_BACK : GL_BACK;
    int is_ccw = (st->front_face == 0x0901u);
    if (!gl_is_display_buffer(st->surface_color_offset[0])) is_ccw = !is_ccw;
    GLenum cu_front = is_ccw ? GL_CCW : GL_CW;

    if (!s_gl.gl_state_valid) {
        if (bl_en) {
            glEnable(GL_BLEND);
            GLenum sr = rsx_blend_factor(st->blend_sfactor & 0xFFFFu, GL_SRC_ALPHA);
            GLenum sa = rsx_blend_factor((st->blend_sfactor >> 16) & 0xFFFFu, sr);
            GLenum dr = rsx_blend_factor(st->blend_dfactor & 0xFFFFu, GL_ONE_MINUS_SRC_ALPHA);
            GLenum da = rsx_blend_factor((st->blend_dfactor >> 16) & 0xFFFFu, dr);
            glBlendFuncSeparate(sr, dr, sa, da);
        } else {
            glDisable(GL_BLEND);
        }
        if (dp_en) {
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(rsx_depth_func(dp_fn));
        } else {
            glDisable(GL_DEPTH_TEST);
        }
        glDepthMask(dp_mk ? GL_TRUE : GL_FALSE);
        if (cu_en) {
            glEnable(GL_CULL_FACE);
            glCullFace(cu_mode);
            glFrontFace(cu_front);
        } else {
            glDisable(GL_CULL_FACE);
        }
        glColorMask((cmask & 0x00FF0000u) ? GL_TRUE : GL_FALSE,
                    (cmask & 0x0000FF00u) ? GL_TRUE : GL_FALSE,
                    (cmask & 0x000000FFu) ? GL_TRUE : GL_FALSE,
                    (cmask & 0xFF000000u) ? GL_TRUE : GL_FALSE);
        s_gl.last_blend_en = bl_en;
        s_gl.last_blend_sf = st->blend_sfactor;
        s_gl.last_blend_df = st->blend_dfactor;
        s_gl.last_depth_en = dp_en;
        s_gl.last_depth_fn = dp_fn;
        s_gl.last_depth_mk = dp_mk;
        s_gl.last_cmask      = cmask;
        s_gl.last_cull_en    = cu_en;
        s_gl.last_cull_mode  = (u32)cu_mode;
        s_gl.last_front_face = (u32)cu_front;
        s_gl.gl_state_valid = 1;
        return;
    }

    if (bl_en != s_gl.last_blend_en) {
        if (bl_en) glEnable(GL_BLEND);
        else       glDisable(GL_BLEND);
        s_gl.last_blend_en = bl_en;
    }
    if (bl_en && (st->blend_sfactor != s_gl.last_blend_sf || st->blend_dfactor != s_gl.last_blend_df)) {
        GLenum sr = rsx_blend_factor(st->blend_sfactor & 0xFFFFu, GL_SRC_ALPHA);
        GLenum sa = rsx_blend_factor((st->blend_sfactor >> 16) & 0xFFFFu, sr);
        GLenum dr = rsx_blend_factor(st->blend_dfactor & 0xFFFFu, GL_ONE_MINUS_SRC_ALPHA);
        GLenum da = rsx_blend_factor((st->blend_dfactor >> 16) & 0xFFFFu, dr);
        glBlendFuncSeparate(sr, dr, sa, da);
        s_gl.last_blend_sf = st->blend_sfactor;
        s_gl.last_blend_df = st->blend_dfactor;
    }

    if (dp_en != s_gl.last_depth_en) {
        if (dp_en) glEnable(GL_DEPTH_TEST);
        else       glDisable(GL_DEPTH_TEST);
        s_gl.last_depth_en = dp_en;
    }
    if (dp_en && dp_fn != s_gl.last_depth_fn) {
        glDepthFunc(rsx_depth_func(dp_fn));
        s_gl.last_depth_fn = dp_fn;
    }
    if (dp_mk != s_gl.last_depth_mk) {
        glDepthMask(dp_mk ? GL_TRUE : GL_FALSE);
        s_gl.last_depth_mk = dp_mk;
    }
    if (cmask != s_gl.last_cmask) {
        glColorMask((cmask & 0x00FF0000u) ? GL_TRUE : GL_FALSE,
                    (cmask & 0x0000FF00u) ? GL_TRUE : GL_FALSE,
                    (cmask & 0x000000FFu) ? GL_TRUE : GL_FALSE,
                    (cmask & 0xFF000000u) ? GL_TRUE : GL_FALSE);
        s_gl.last_cmask = cmask;
    }
    if (cu_en != s_gl.last_cull_en) {
        if (cu_en) glEnable(GL_CULL_FACE);
        else       glDisable(GL_CULL_FACE);
        s_gl.last_cull_en = cu_en;
    }
    if (cu_en) {
        if ((u32)cu_mode != s_gl.last_cull_mode) {
            glCullFace(cu_mode);
            s_gl.last_cull_mode = (u32)cu_mode;
        }
        if ((u32)cu_front != s_gl.last_front_face) {
            glFrontFace(cu_front);
            s_gl.last_front_face = (u32)cu_front;
        }
    }
}

typedef struct {
    const u8* base[16];
    u32       stride[16];
    u8        type[16];
    u8        size[16];
    u32       fast_mask;
    u32       slow_mask;
    u32       base_idx;
    u32       min_ei;
} GlAttrFetchCtx;

static void gl_prepare_attr_ctx(const rsx_state* st, u32 min_vi, u32 max_vi, GlAttrFetchCtx* ctx)
{
    ctx->fast_mask = 0;
    ctx->slow_mask = 0;
    ctx->base_idx  = st->vertex_data_base_index;
    ctx->min_ei    = min_vi + ctx->base_idx;
    if (!vm_base) return;
    u32 min_ei = ctx->min_ei;
    u32 max_ei = max_vi + ctx->base_idx;
    for (int a = 0; a < 12; a++) {
        const rsx_vertex_attrib* va = &st->vertex_attribs[a];
        if (!va->enabled || va->stride == 0) continue;
        if (va->frequency <= 1 && va->type >= 1 && va->type <= 7) {
            int is_main = (va->offset & 0x80000000u) != 0;
            u32 off0 = (va->offset & 0x7FFFFFFFu) + st->vertex_data_base_offset + min_ei * va->stride;
            u32 off1 = (va->offset & 0x7FFFFFFFu) + st->vertex_data_base_offset + max_ei * va->stride;
            u32 ea0 = cellGcmResolveLocated(!is_main, off0);
            u32 ea1 = cellGcmResolveLocated(!is_main, off1);
            if (ea0 != 0xFFFFFFFFu && ea1 != 0xFFFFFFFFu &&
                (ea1 - ea0) == (max_ei - min_ei) * va->stride) {
                ctx->base[a]   = vm_base + ea0;
                ctx->stride[a] = va->stride;
                ctx->type[a]   = (u8)va->type;
                ctx->size[a]   = (u8)(va->size ? (va->size > 4 ? 4 : va->size) : 4);
                ctx->fast_mask |= (1u << a);
                continue;
            }
        }
        ctx->slow_mask |= (1u << a);
    }
}

static inline float gl_rd_bef(const u8* p)
{
    u32 v;
    memcpy(&v, p, 4);
    v = __builtin_bswap32(v);
    float f;
    memcpy(&f, &v, 4);
    return f;
}

static inline float gl_rd_half_be(const u8* p)
{
    u16 h;
    memcpy(&h, p, 2);
    h = __builtin_bswap16(h);
    u32 s = ((u32)(h & 0x8000u)) << 16;
    u32 e = (h >> 10) & 0x1Fu;
    u32 m = h & 0x03FFu;
    u32 out;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            out = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static inline void gl_emit_vert_fast(const rsx_state* st, const GlAttrFetchCtx* ctx, u32 idx, GlFullVert* out)
{
    memcpy(out->a, st->vertex_data4f, sizeof(out->a));
    u32 rel_ei = (idx + ctx->base_idx) - ctx->min_ei;
    u32 m = ctx->fast_mask;
    while (m) {
        int a = __builtin_ctz(m);
        m &= m - 1u;
        const u8* p = ctx->base[a] + (size_t)rel_ei * ctx->stride[a];
        u32 n = ctx->size[a];
        float* dst = out->a[a];
        switch (ctx->type[a]) {
        case 2:
            for (u32 k = 0; k < n; k++) dst[k] = gl_rd_bef(p + k * 4u);
            break;
        case 6: {
            u32 word;
            memcpy(&word, p, 4);
            word = __builtin_bswap32(word);
            s32 x = (s32)(word & 0x7FFu);
            s32 y = (s32)((word >> 11) & 0x7FFu);
            s32 z = (s32)((word >> 22) & 0x3FFu);
            if (x & 0x400) x -= 0x800;
            if (y & 0x400) y -= 0x800;
            if (z & 0x200) z -= 0x400;
            dst[0] = (float)x * (1.0f / 1023.0f);
            dst[1] = (float)y * (1.0f / 1023.0f);
            dst[2] = (float)z * (1.0f / 511.0f);
            dst[3] = 1.0f;
            break;
        }
        case 3:
            for (u32 k = 0; k < n; k++) dst[k] = gl_rd_half_be(p + k * 2u);
            break;
        case 4:
            for (u32 k = 0; k < n; k++) dst[k] = (float)p[k] * (1.0f / 255.0f);
            break;
        case 1:
            for (u32 k = 0; k < n; k++) {
                u16 raw; memcpy(&raw, p + k * 2u, 2);
                dst[k] = (float)(s16)__builtin_bswap16(raw) * (1.0f / 32767.0f);
            }
            break;
        case 5:
            for (u32 k = 0; k < n; k++) {
                u16 raw; memcpy(&raw, p + k * 2u, 2);
                dst[k] = (float)(s16)__builtin_bswap16(raw);
            }
            break;
        case 7:
            for (u32 k = 0; k < n; k++) dst[k] = (float)p[k];
            break;
        }
    }
    m = ctx->slow_mask;
    while (m) {
        int a = __builtin_ctz(m);
        m &= m - 1u;
        rsx_fetch_attrib(st, (u32)a, idx, out->a[a]);
    }
}

static void gl_submit_common(const rsx_state* st, size_t nverts, size_t nindices)
{
    if (nverts == 0) return;
    if (st->vertex_attribs[0].enabled && st->vertex_attribs[0].offset == 0x80000000u &&
        st->vertex_data_base_offset == 0u) {
        s_gl.prof_skip_v0++;
        return;
    }
    u32 ts0 = SDL_GetTicks();
    s_gl.draw_count++;
    s_gl.prof_draws++;
    s_gl.prof_verts += (u32)nverts;

    gl_apply_pipeline_state(st);

    for (int u = 0; u < 16; u++) {
        GLuint tid = s_gl.tex[u].valid ? s_gl.tex[u].tex_id : 0u;
        if (s_gl.last_bound_tex[u] != tid) {
            glActiveTexture(GL_TEXTURE0 + u);
            glBindTexture(GL_TEXTURE_2D, tid);
            s_gl.last_bound_tex[u] = tid;
        }
    }

    u32 ts1 = SDL_GetTicks();
    GlProgCacheEntry* prg = gl_get_program(st);
    u32 ts2 = SDL_GetTicks();
    s_gl.prof_s_prog += (ts2 - ts1);
    const int yuv_mode = (s_gl.tex[0].valid && s_gl.tex[1].valid && s_gl.tex[2].valid &&
                          s_gl.tex[0].w == s_gl.tex[1].w * 2u &&
                          s_gl.tex[0].h == s_gl.tex[1].h * 2u);

    if (prg) {
        const float y_scale = gl_is_display_buffer(st->surface_color_offset[0]) ? 1.0f : -1.0f;
        const float z_scale = (st->viewport_scale[2] != 0.0f) ? st->viewport_scale[2] : 1.0f;
        const float z_off   = (st->viewport_scale[2] != 0.0f) ? st->viewport_offset[2] : 0.0f;
        const int consts_changed = (!s_gl.vp_ubo_valid || s_gl.vp_ubo_gen != st->vp_const_gen);
        const int pos_changed = (!s_gl.vp_ubo_valid ||
                                 s_gl.vp_ubo_cpu.vp_posscale[1] != y_scale ||
                                 s_gl.vp_ubo_cpu.vp_posscale[2] != z_scale ||
                                 s_gl.vp_ubo_cpu.vp_posoffset[2] != z_off);
        if (consts_changed || pos_changed) {
            if (consts_changed) {
                memcpy(s_gl.vp_ubo_cpu.vp_c, st->vertex_constants, sizeof(s_gl.vp_ubo_cpu.vp_c));
            }
            if (pos_changed) {
                s_gl.vp_ubo_cpu.vp_posscale[0]  = 1.0f;
                s_gl.vp_ubo_cpu.vp_posscale[1]  = y_scale;
                s_gl.vp_ubo_cpu.vp_posscale[2]  = z_scale;
                s_gl.vp_ubo_cpu.vp_posscale[3]  = 1.0f;
                s_gl.vp_ubo_cpu.vp_posoffset[0] = 0.0f;
                s_gl.vp_ubo_cpu.vp_posoffset[1] = 0.0f;
                s_gl.vp_ubo_cpu.vp_posoffset[2] = z_off;
                s_gl.vp_ubo_cpu.vp_posoffset[3] = 0.0f;
            }
            glBindBuffer(GL_UNIFORM_BUFFER, s_gl.ubo_vp);
            if (s_gl.ubo_ring_pos + s_gl.ubo_ring_stride > (16u * 1024u * 1024u)) {
                glBufferData(GL_UNIFORM_BUFFER, (GLsizeiptr)(16u * 1024u * 1024u), NULL, GL_STREAM_DRAW);
                s_gl.ubo_ring_pos = 0;
            }
            glBufferSubData(GL_UNIFORM_BUFFER, (GLintptr)s_gl.ubo_ring_pos,
                            (GLsizeiptr)sizeof(s_gl.vp_ubo_cpu), &s_gl.vp_ubo_cpu);
            glBindBufferRange(GL_UNIFORM_BUFFER, 0, s_gl.ubo_vp,
                              (GLintptr)s_gl.ubo_ring_pos, (GLsizeiptr)sizeof(s_gl.vp_ubo_cpu));
            s_gl.ubo_ring_pos += s_gl.ubo_ring_stride;
            s_gl.vp_ubo_valid = 1;
            s_gl.vp_ubo_gen   = st->vp_const_gen;
        }

        if (s_gl.last_prog != prg->prog) {
            if (prg->vs_sep && prg->fs_sep && s_gl.pipeline) {
            if (s_gl.cur_bound_prog != 0) { glUseProgram(0); s_gl.cur_bound_prog = 0; }
            if (!s_gl.pipeline_bound) { glBindProgramPipeline(s_gl.pipeline); s_gl.pipeline_bound = 1; }
            if (s_gl.cur_vs_sep != prg->vs_sep) {
                glUseProgramStages(s_gl.pipeline, GL_VERTEX_SHADER_BIT, prg->vs_sep);
                s_gl.cur_vs_sep = prg->vs_sep;
            }
            if (s_gl.cur_fs_sep != prg->fs_sep) {
                glUseProgramStages(s_gl.pipeline, GL_FRAGMENT_SHADER_BIT, prg->fs_sep);
                s_gl.cur_fs_sep = prg->fs_sep;
            }
        } else {
            if (s_gl.pipeline_bound) { glBindProgramPipeline(0); s_gl.pipeline_bound = 0; }
            if (s_gl.cur_bound_prog != prg->prog) {
                glUseProgram(prg->prog);
                s_gl.cur_bound_prog = prg->prog;
            }
        }
            s_gl.last_prog = prg->prog;
        }
        if (!prg->is_real_fp) {
            glUniform1i(prg->u_has_tex, s_gl.tex[0].valid ? 1 : 0);
            glUniform1i(prg->u_yuv_mode, yuv_mode);
            if (s_gl.tex[0].valid && (s_gl.tex[0].fmt & 0x40u) && s_gl.tex[0].w && s_gl.tex[0].h) {
                glUniform2f(prg->u_uv_scale, 1.0f / (float)s_gl.tex[0].w, 1.0f / (float)s_gl.tex[0].h);
            } else {
                glUniform2f(prg->u_uv_scale, 1.0f, 1.0f);
            }
        }
    } else {
        int screen_mode = 0;
        float max_xy = 0.0f;
        for (size_t i = 0; i < nverts && i < 16; i++) {
            float ax = fabsf(s_gl.vbuf[i].a[0][0]);
            float ay = fabsf(s_gl.vbuf[i].a[0][1]);
            if (ax > max_xy) max_xy = ax;
            if (ay > max_xy) max_xy = ay;
        }
        if (max_xy > 2.0f && max_xy <= 2048.0f) screen_mode = 1;

        if (s_gl.last_prog != s_gl.prog_fallback) {
            if (s_gl.pipeline_bound) { glBindProgramPipeline(0); s_gl.pipeline_bound = 0; }
        if (s_gl.cur_bound_prog != s_gl.prog_fallback) {
            glUseProgram(s_gl.prog_fallback);
            s_gl.cur_bound_prog = s_gl.prog_fallback;
        }
            s_gl.last_prog = s_gl.prog_fallback;
        }
        glUniform1i(s_gl.fb_has_tex, s_gl.tex[0].valid ? 1 : 0);
        glUniform1i(s_gl.fb_yuv_mode, yuv_mode);
        glUniform2f(s_gl.fb_uv_scale, 1.0f, 1.0f);
        glUniform1i(s_gl.fb_screen_mode, screen_mode);
        glUniform2f(s_gl.fb_viewport, (float)s_gl.cur_rt_w, (float)s_gl.cur_rt_h);
    }

    #define GL_VBO_RING_VERTS 524288u
    #define GL_EBO_RING_CAP   2097152u
    GLint base_vert = 0;
    if (s_gl.cached_base_vert >= 0) {
        if (s_gl.cur_vao != s_gl.static_vao) {
            glBindVertexArray(s_gl.static_vao);
            s_gl.cur_vao = s_gl.static_vao;
        }
        base_vert = (GLint)s_gl.cached_base_vert;
        s_gl.cached_base_vert = -1;
    } else {
        if (s_gl.cur_vao != s_gl.vao) {
            glBindVertexArray(s_gl.vao);
            s_gl.cur_vao = s_gl.vao;
        }
        if (nverts <= GL_VBO_RING_VERTS) {
            if (s_gl.vbo_pos + nverts > GL_VBO_RING_VERTS) {
                glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(GL_VBO_RING_VERTS * sizeof(GlFullVert)), NULL, GL_STREAM_DRAW);
                s_gl.vbo_pos = 0;
            }
            glBufferSubData(GL_ARRAY_BUFFER, (GLintptr)(s_gl.vbo_pos * sizeof(GlFullVert)),
                            (GLsizeiptr)(nverts * sizeof(GlFullVert)), s_gl.vbuf);
            base_vert = (GLint)s_gl.vbo_pos;
            s_gl.vbo_pos += nverts;
        } else {
            glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(nverts * sizeof(GlFullVert)), s_gl.vbuf, GL_STREAM_DRAW);
            s_gl.vbo_pos = GL_VBO_RING_VERTS;
        }
    }
    u32 ts3 = SDL_GetTicks();
    if (nindices > 0) {
        if (nindices <= GL_EBO_RING_CAP) {
            if (s_gl.ebo_pos + nindices > GL_EBO_RING_CAP) {
                glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(GL_EBO_RING_CAP * sizeof(u32)), NULL, GL_STREAM_DRAW);
                s_gl.ebo_pos = 0;
            }
            glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, (GLintptr)(s_gl.ebo_pos * sizeof(u32)),
                            (GLsizeiptr)(nindices * sizeof(u32)), s_gl.ebuf);
            glDrawElementsBaseVertex(GL_TRIANGLES, (GLsizei)nindices, GL_UNSIGNED_INT,
                                     (void*)(uintptr_t)(s_gl.ebo_pos * sizeof(u32)), base_vert);
            s_gl.ebo_pos += nindices;
        } else {
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(nindices * sizeof(u32)), s_gl.ebuf, GL_STREAM_DRAW);
            glDrawElementsBaseVertex(GL_TRIANGLES, (GLsizei)nindices, GL_UNSIGNED_INT, 0, base_vert);
            s_gl.ebo_pos = GL_EBO_RING_CAP;
        }
    } else {
        glDrawArrays(GL_TRIANGLES, base_vert, (GLsizei)nverts);
    }
    u32 dt_ms = SDL_GetTicks() - ts0;
    s_gl.prof_s_vbo += (ts3 - ts2);
    s_gl.prof_s_draw += (SDL_GetTicks() - ts3);
    s_gl.prof_submit_ms += dt_ms;
    if (prg) { prg->prof_ms += dt_ms; prg->prof_calls++; }
    if (st->transform_program_start == 185u && st->surface_color_offset[0] == 0x00870000u) {
        static int s_td_185 = 0;
        if (!s_td_185) {
            s_td_185 = 1;
            fprintf(stderr, "[TEX-DIAG start=185 fp=0x%X nv=%zu ni=%zu]\n", st->shader_program, nverts, nindices);
            for (int u = 0; u < 16; u++) {
                if (s_gl.tex[u].valid) {
                    fprintf(stderr, "  u%d: ea=0x%08X %ux%u fmt=0x%X tid=%u\n",
                            u, s_gl.tex[u].ea, s_gl.tex[u].w, s_gl.tex[u].h, s_gl.tex[u].fmt, s_gl.tex[u].tex_id);
                }
            }
            fflush(stderr);
        }
    }
    if (dt_ms > 50 && s_gl.frame_count >= 3) {
        static int s_slow_log = 0;
        if (s_slow_log < 16) {
            s_slow_log++;
            FILE* sf = fopen("sdmc:/switch/ratchet_tod/slow_draw_diag.txt", s_slow_log == 1 ? "w" : "a");
            if (sf) {
                fprintf(sf, "#%d dt=%ums nv=%zu ni=%zu start=%u fp=0x%X a0off=0x%08X(en=%d,str=%u,ty=%u) vbase=(0x%X,%u) surf=0x%X vp=0x%llX fs=0x%llX v0=(%.2f,%.2f,%.2f,%.2f)\n",
                        s_slow_log, dt_ms, nverts, nindices, st->transform_program_start, st->shader_program,
                        st->vertex_attribs[0].offset, st->vertex_attribs[0].enabled,
                        st->vertex_attribs[0].stride, st->vertex_attribs[0].type,
                        st->vertex_data_base_offset, st->vertex_data_base_index,
                        st->surface_color_offset[0],
                        prg ? (unsigned long long)prg->vp_hash : 0ull,
                        prg ? (unsigned long long)prg->fp_hash : 0ull,
                        s_gl.vbuf[0].a[0][0], s_gl.vbuf[0].a[0][1], s_gl.vbuf[0].a[0][2], s_gl.vbuf[0].a[0][3]);
                fclose(sf);
            }
        }
    }

    if (s_gl.prof_draws > 100) {
        if (st->vertex_attribs[0].enabled && st->vertex_attribs[0].offset == 0x80000000u) {
            static int s_v0d = 0;
            if (s_v0d < 6) {
                s_v0d++;
                FILE* vf = fopen("sdmc:/switch/ratchet_tod/v0_diag.txt", s_v0d == 1 ? "w" : "a");
                if (vf) {
                    fprintf(vf, "#%d start=%u fp=0x%X vbase=(0x%X,%u) nv=%zu ni=%zu surf=0x%X\n",
                            s_v0d, st->transform_program_start, st->shader_program,
                            st->vertex_data_base_offset, st->vertex_data_base_index,
                            nverts, nindices, st->surface_color_offset[0]);
                    for (int a = 0; a < 5; a++) {
                        const rsx_vertex_attrib* va = &st->vertex_attribs[a];
                        fprintf(vf, "  a%d: en=%d off=0x%X str=%u sz=%u ty=%u\n",
                                a, va->enabled, va->offset, va->stride, va->size, va->type);
                    }
                    for (size_t v = 0; v < 3 && v < nverts; v++) {
                        fprintf(vf, "  v[%zu] a0=(%g,%g,%g,%g)\n", v,
                                s_gl.vbuf[v].a[0][0], s_gl.vbuf[v].a[0][1],
                                s_gl.vbuf[v].a[0][2], s_gl.vbuf[v].a[0][3]);
                    }
                    fclose(vf);
                }
            }
        }
        if (st->vertex_attribs[0].enabled && st->vertex_attribs[0].offset == 0x80000000u &&
            (st->transform_program_start == 312u || st->transform_program_start == 125u || st->transform_program_start == 70u)) {
            static u32 s_dumped_starts[8];
            static int s_dn = 0;
            int seen = 0;
            for (int k = 0; k < s_dn; k++) if (s_dumped_starts[k] == st->transform_program_start) seen = 1;
            if (!seen && s_dn < 8) {
                s_dumped_starts[s_dn++] = st->transform_program_start;
                FILE* pf = fopen("sdmc:/switch/ratchet_tod/vp_starts_diag.txt", s_dn == 1 ? "w" : "a");
                if (pf) {
                    fprintf(pf, "=== START=%u nv=%zu ni=%zu vbase=0x%X v0=(%g,%g,%g,%g) ===\n",
                            st->transform_program_start, nverts, nindices, st->vertex_data_base_offset,
                            s_gl.vbuf[0].a[0][0], s_gl.vbuf[0].a[0][1], s_gl.vbuf[0].a[0][2], s_gl.vbuf[0].a[0][3]);
                    for (int c = 0; c < 32; c++) {
                        const float* vc = st->vertex_constants[c];
                        if (vc[0] != 0.f || vc[1] != 0.f || vc[2] != 0.f || vc[3] != 0.f)
                            fprintf(pf, "  vp_c[%d]=(%g,%g,%g,%g)\n", c, vc[0], vc[1], vc[2], vc[3]);
                    }
                    u32 soff = st->transform_program_start * 16u;
                    if (st->vp_ucode_bytes > soff + 16) {
                        char* vg = rsx_vp_hlsl_to_glsl430(st->vp_ucode + soff, st->vp_ucode_bytes - soff,
                                                          st->transform_program_start, st->transform_branch_bits);
                        if (vg) { fprintf(pf, "%s\n", vg); free(vg); }
                    }
                    fclose(pf);
                }
            }
        }
        static int s_diag_3d = 0;
        static int s_diag_d2 = 0;
        static int s_diag_d4 = 0;
        int is_disp = gl_is_display_buffer(st->surface_color_offset[0]);
        if (!is_disp && st->surface_clip_w == 960 && st->surface_clip_h == 704) {
            static u32 s_seen_off[32];
            static int s_seen_n = 0;
            u32 a0off = st->vertex_attribs[0].offset;
            int found = 0;
            for (int k = 0; k < s_seen_n; k++) if (s_seen_off[k] == a0off) { found = 1; break; }
            if (!found && s_seen_n < 32) {
                s_seen_off[s_seen_n++] = a0off;
                FILE* uf = fopen("sdmc:/switch/ratchet_tod/voff_diag.txt", s_seen_n == 1 ? "w" : "a");
                if (uf) {
                    fprintf(uf, "#%d a0off=0x%08X en=%d str=%u sz=%u ty=%u nv=%zu ni=%zu ia=0x%08X(dma=0x%X) v0=(%.2f,%.2f,%.2f,%.2f) start=%u fp=0x%X\n",
                            s_seen_n, a0off, st->vertex_attribs[0].enabled, st->vertex_attribs[0].stride,
                            st->vertex_attribs[0].size, st->vertex_attribs[0].type,
                            nverts, nindices, st->index_array_offset, st->index_array_dma,
                            s_gl.vbuf[0].a[0][0], s_gl.vbuf[0].a[0][1], s_gl.vbuf[0].a[0][2], s_gl.vbuf[0].a[0][3],
                            st->transform_program_start, st->shader_program);
                    fclose(uf);
                }
            }
        }
        int dump_tag = 0; /* 1=3D, 2=DISP#2, 3=DISP#4 */
        if (!is_disp && st->surface_clip_w == 960 && st->surface_clip_h == 704 &&
            nverts >= 200 && st->vertex_attribs[0].offset != 0x80000000u &&
            st->vertex_attribs[0].offset != 0u && !s_diag_3d) {
            s_diag_3d = 1; dump_tag = 1;
        }
        if (is_disp) {
            static int s_disp_log = 0;
            if (s_disp_log < 12) {
                s_disp_log++;
                fprintf(stderr, "[DISP-DRAW #%d] nv=%zu ni=%zu prg=%p real_fp=%d t0=(%d,0x%08X,%ux%u) t1=(%d,0x%08X,%ux%u) cm=0x%08X bl=%d dp=%d/%u cl=%d a0=(%.2f,%.2f,%.2f,%.2f)\n",
                        s_disp_log, nverts, nindices, (void*)prg, prg ? prg->is_real_fp : -1,
                        s_gl.tex[0].valid, s_gl.tex[0].ea, s_gl.tex[0].w, s_gl.tex[0].h,
                        s_gl.tex[1].valid, s_gl.tex[1].ea, s_gl.tex[1].w, s_gl.tex[1].h,
                        st->color_mask, st->blend_enable, st->depth_test_enable, st->depth_func, st->cull_face_enable,
                        s_gl.vbuf[0].a[0][0], s_gl.vbuf[0].a[0][1], s_gl.vbuf[0].a[0][2], s_gl.vbuf[0].a[0][3]);
                fflush(stderr);
                if (s_disp_log == 2 && !s_diag_d2) {
                    s_diag_d2 = 1; dump_tag = 2;
                    for (size_t k = 0; k < nverts && k < 6; k++) {
                        fprintf(stderr, "  [D2-V%zu] pos=(%.1f,%.1f) tc0=(%.1f,%.1f) tc1=(%.2f,%.2f,%.2f,%.2f)\n",
                                k, s_gl.vbuf[k].a[0][0], s_gl.vbuf[k].a[0][1],
                                s_gl.vbuf[k].a[1][0], s_gl.vbuf[k].a[1][1],
                                s_gl.vbuf[k].a[2][0], s_gl.vbuf[k].a[2][1], s_gl.vbuf[k].a[2][2], s_gl.vbuf[k].a[2][3]);
                    }
                    fflush(stderr);
                }
                if (s_disp_log == 4 && !s_diag_d4) { s_diag_d4 = 1; dump_tag = 3; }
                if (s_disp_log == 2 && s_gl.tex[0].valid && s_gl.tex[0].tex_id) {
                    GLuint tf = 0; glGenFramebuffers(1, &tf);
                    glBindFramebuffer(GL_FRAMEBUFFER, tf);
                    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_gl.tex[0].tex_id, 0);
                    float px[4]; int nz = 0; float mx = 0.0f; double sum = 0.0;
                    for (int sy = 0; sy < 16; sy++) for (int sx = 0; sx < 16; sx++) {
                        glReadPixels(sx * 60 + 30, sy * 44 + 22, 1, 1, GL_RGBA, GL_FLOAT, px);
                        float s = fabsf(px[0]) + fabsf(px[1]) + fabsf(px[2]);
                        if (s > 0.001f) nz++;
                        if (s > mx) mx = s;
                        sum += s;
                    }
                    fprintf(stderr, "[RT-SAMPLE 0x%X] nz=%d/256 max=%g avg=%g\n",
                            s_gl.tex[0].ea, nz, mx, sum / 256.0);
                    fflush(stderr);
                    glBindFramebuffer(GL_FRAMEBUFFER, 0);
                    glDeleteFramebuffers(1, &tf);
                    s_gl.last_rt_valid = 0;
    s_gl.gl_state_valid = 0;
    s_gl.last_prog = 0;
    memset(s_gl.last_bound_tex, 0, sizeof(s_gl.last_bound_tex));
                    gl_bind_current_rt(st);
                }
            }
        }
        if (dump_tag) {
            FILE* df = fopen("sdmc:/switch/ratchet_tod/shader_diag.txt", dump_tag == 1 ? "w" : "a");
            if (df) {
                fprintf(df, "=== DUMP TAG %d (nv=%zu ni=%zu surf=0x%X tgt=0x%X clip=%ux%u vp=%d,%d,%u,%u) ===\n",
                        dump_tag, nverts, nindices, st->surface_color_offset[0], st->color_target,
                        st->surface_clip_w, st->surface_clip_h,
                        st->viewport_x, st->viewport_y, st->viewport_w, st->viewport_h);
                fprintf(df, "vp_scale=(%g,%g,%g,%g) vp_off=(%g,%g,%g,%g) start=%u branch=0x%X fp=0x%X ctrl=0x%X\n",
                        st->viewport_scale[0], st->viewport_scale[1], st->viewport_scale[2], st->viewport_scale[3],
                        st->viewport_offset[0], st->viewport_offset[1], st->viewport_offset[2], st->viewport_offset[3],
                        st->transform_program_start, st->transform_branch_bits, st->shader_program, st->shader_control);
                fprintf(df, "blend=%d(0x%X/0x%X) alpha=(%d %u %u) cmask=0x%08X depth=(%d/%u) vbase=(0x%X,%u)\n",
                        st->blend_enable, st->blend_sfactor, st->blend_dfactor,
                        st->alpha_test_enable, st->alpha_func, st->alpha_ref,
                        st->color_mask, st->depth_test_enable, st->depth_func,
                        st->vertex_data_base_offset, st->vertex_data_base_index);
                for (int a = 0; a < 5; a++) {
                    const rsx_vertex_attrib* va = &st->vertex_attribs[a];
                    fprintf(df, "  attr[%d]: en=%d off=0x%X str=%u sz=%u ty=%u\n",
                            a, va->enabled, va->offset, va->stride, va->size, va->type);
                }
                for (size_t v = 0; v < 4 && v < nverts; v++) {
                    fprintf(df, "  v[%zu] a0=(%g,%g,%g,%g) a1=(%g,%g,%g,%g) a2=(%g,%g,%g,%g)\n", v,
                            s_gl.vbuf[v].a[0][0], s_gl.vbuf[v].a[0][1], s_gl.vbuf[v].a[0][2], s_gl.vbuf[v].a[0][3],
                            s_gl.vbuf[v].a[1][0], s_gl.vbuf[v].a[1][1], s_gl.vbuf[v].a[1][2], s_gl.vbuf[v].a[1][3],
                            s_gl.vbuf[v].a[2][0], s_gl.vbuf[v].a[2][1], s_gl.vbuf[v].a[2][2], s_gl.vbuf[v].a[2][3]);
                }
                int nz = 0;
                for (int c = 0; c < RSX_MAX_VERTEX_CONSTANTS && nz < 48; c++) {
                    const float* vc = st->vertex_constants[c];
                    if (vc[0] != 0.0f || vc[1] != 0.0f || vc[2] != 0.0f || vc[3] != 0.0f) {
                        fprintf(df, "  vp_c[%d]=(%g, %g, %g, %g)\n", c, vc[0], vc[1], vc[2], vc[3]);
                        nz++;
                    }
                }
                u32 soff = st->transform_program_start * 16u;
                if (st->vp_ucode_bytes > soff + 16) {
                    char* vglsl = rsx_vp_hlsl_to_glsl430(st->vp_ucode + soff, st->vp_ucode_bytes - soff,
                                                         st->transform_program_start, st->transform_branch_bits);
                    if (vglsl) { fprintf(df, "--- VP GLSL ---\n%s\n", vglsl); free(vglsl); }
                }
                if (st->shader_program && vm_base) {
                    u32 fpea = cellGcmResolveLocated((st->shader_program & 3u) == 1u, st->shader_program & ~3u);
                    if (fpea < 0x5C000000u) {
                        u32 fpb = rsx_fp_program_size(vm_base + fpea, 16384u);
                        u32 umask = 0; u32 udim[16][2]; memset(udim, 0, sizeof(udim));
                        for (int u = 0; u < 16; u++) if (s_gl.tex[u].valid && (s_gl.tex[u].fmt & 0x40u)) {
                            umask |= (1u << u); udim[u][0] = s_gl.tex[u].w; udim[u][1] = s_gl.tex[u].h;
                        }
                        char* fglsl = rsx_fp_hlsl_to_glsl430(vm_base + fpea, fpb, st->shader_control, umask, udim);
                        if (fglsl) { fprintf(df, "--- FP GLSL ---\n%s\n", fglsl); free(fglsl); }
                    }
                }
                fclose(df);
            }
        }
    }
}

static void gl_submit_triangles(const rsx_state* st, size_t nverts)
{
    if (nverts < 3) return;
    gl_submit_common(st, nverts, 0);
}

static void gl_draw_arrays(void* ud, u32 prim, u32 first, u32 count)
{
    (void)ud;
    const rsx_state* st = s_gl.state;
    if (!s_gl.inited || !st || count < 3) return;

    size_t out_n = 0;
    if (!gl_ensure_vbuf((size_t)count * 3u)) return;

    GlAttrFetchCtx fctx;
    gl_prepare_attr_ctx(st, first, first + count - 1u, &fctx);
    #define EMIT_TRI(i0, i1, i2) do { \
        gl_emit_vert_fast(st, &fctx, (i0), &s_gl.vbuf[out_n++]); \
        gl_emit_vert_fast(st, &fctx, (i1), &s_gl.vbuf[out_n++]); \
        gl_emit_vert_fast(st, &fctx, (i2), &s_gl.vbuf[out_n++]); \
    } while (0)

    u32 tf0 = SDL_GetTicks();
    switch (prim) {
    case RSX_PRIMITIVE_TRIANGLES:
        for (u32 i = 0; i + 2 < count; i += 3) EMIT_TRI(first + i, first + i + 1, first + i + 2);
        break;
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
        for (u32 i = 0; i + 2 < count; i++) EMIT_TRI(first + i, first + i + 1 + (i & 1), first + i + 2 - (i & 1));
        break;
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON:
        for (u32 i = 1; i + 1 < count; i++) EMIT_TRI(first, first + i, first + i + 1);
        break;
    case RSX_PRIMITIVE_QUADS:
        for (u32 i = 0; i + 3 < count; i += 4) {
            EMIT_TRI(first + i, first + i + 1, first + i + 2);
            EMIT_TRI(first + i, first + i + 2, first + i + 3);
        }
        break;
    case RSX_PRIMITIVE_QUAD_STRIP:
        for (u32 i = 0; i + 3 < count; i += 2) {
            EMIT_TRI(first + i, first + i + 1, first + i + 2);
            EMIT_TRI(first + i + 1, first + i + 3, first + i + 2);
        }
        break;
    default: break;
    }
    #undef EMIT_TRI

    gl_submit_triangles(st, out_n);
}

void rsx_gl_flush_indexed(void)
{
    if (!s_gl.inited || !s_gl.ist || s_gl.ilen < 3) {
        s_gl.ilen = 0;
        return;
    }
    const rsx_state* st = s_gl.ist;
    const size_t count  = s_gl.ilen;
    const u32 prim      = s_gl.iprim;
    const u32 restart_idx = s_gl.iis_u16 ? 0xFFFFu : 0xFFFFFFFFu;
    s_gl.ilen = 0;

    u32 tf0 = SDL_GetTicks();

    u32 min_idx = 0xFFFFFFFFu, max_idx = 0;
    for (size_t i = 0; i < count; i++) {
        u32 idx = s_gl.ibuf[i];
        if (idx == restart_idx) continue;
        if (idx < min_idx) min_idx = idx;
        if (idx > max_idx) max_idx = idx;
    }
    if (min_idx > max_idx) return;
    u32 tf1 = SDL_GetTicks();
    s_gl.prof_f_mm += (tf1 - tf0);

    u32 span = max_idx - min_idx + 1u;
    GlAttrFetchCtx fctx;
    gl_prepare_attr_ctx(st, min_idx, max_idx, &fctx);
    u32 tf2 = SDL_GetTicks();
    s_gl.prof_f_prep += (tf2 - tf1);
    if (span > 32768u) s_gl.prof_big_span++;
    if (span <= 32768u && gl_ensure_vbuf(span) && gl_ensure_ebuf(count * 3u)) {
        if (fctx.slow_mask) s_gl.prof_slow_verts += span;
        s_gl.cached_base_vert = -1;
        int vcache_hit = 0;
        GlStaticVboEntry* vcent = NULL;
        u32 vc_ea0 = 0; u64 vc_sig0 = 0, vc_sig1 = 0;
        if (fctx.slow_mask == 0 && (fctx.fast_mask & 1u) && span >= 4u && span <= 32768u &&
            fctx.stride[0] >= 8u && s_gl.static_vao) {
            vc_ea0 = (u32)(fctx.base[0] - vm_base);
            memcpy(&vc_sig0, fctx.base[0] + (size_t)min_idx * fctx.stride[0], 8);
            memcpy(&vc_sig1, fctx.base[0] + (size_t)(min_idx + span - 1u) * fctx.stride[0], 8);
            vc_sig0 ^= ((u64)fctx.stride[0] << 32) ^ fctx.fast_mask;
            for (u32 a = 1u; a < 12u; a++) {
                if (fctx.fast_mask & (1u << a)) {
                    u64 v = (fctx.stride[a] > 0)
                        ? (u64)(u32)(fctx.base[a] - vm_base)
                        : (u64)(*(const u32*)fctx.base[a]);
                    vc_sig1 ^= (v << ((a & 1u) ? 32 : 0)) ^ ((u64)a * 0x9E3779B97F4A7C15ull);
                }
            }
            u64 kh = ((u64)vc_ea0 * 0x9E3779B97F4A7C15ull) ^ ((u64)min_idx * 0xBF58476D1CE4E5B9ull) ^
                     ((u64)span * 0x94D049BB133111EBull) ^ vc_sig0 ^ vc_sig1;
            u32 slot = (u32)(kh ^ (kh >> 32)) & (GL_STATIC_CACHE_SIZE - 1u);
            for (u32 p = 0; p < 32u; p++) {
                GlStaticVboEntry* e = &s_gl.static_cache[(slot + p) & (GL_STATIC_CACHE_SIZE - 1u)];
                if (!e->valid) { vcent = e; break; }
                if (e->ea0 == vc_ea0 && e->min_idx == min_idx && e->stride0 == fctx.stride[0] &&
                    e->span == span && e->fast_mask == fctx.fast_mask &&
                    e->sig0 == vc_sig0 && e->sig1 == vc_sig1) {
                    vcent = e;
                    vcache_hit = 1;
                    break;
                }
            }
        }
        if (vcache_hit) {
            s_gl.cached_base_vert = (s32)vcent->vbo_base;
            s_gl.prof_vc_hit++;
        } else {
            s_gl.prof_vc_miss++;
            if (fctx.slow_mask != 0 || !(fctx.fast_mask & 1u)) s_gl.prof_vc_sm++;
            else if (span < 16u || span > 8192u) s_gl.prof_vc_span++;
            else if (!vcent) s_gl.prof_vc_p4++;
            else if (s_gl.static_vbo_pos + span > GL_STATIC_VBO_VERTS) s_gl.prof_vc_full++;
            else s_gl.prof_vc_new++;
            for (u32 i = 0; i < span; i++) {
                gl_emit_vert_fast(st, &fctx, min_idx + i, &s_gl.vbuf[i]);
            }
            if (vcent && !vcent->valid && s_gl.static_vbo_pos + span <= GL_STATIC_VBO_VERTS) {
                glBindBuffer(GL_ARRAY_BUFFER, s_gl.static_vbo);
                glBufferSubData(GL_ARRAY_BUFFER, (GLintptr)(s_gl.static_vbo_pos * sizeof(GlFullVert)),
                                (GLsizeiptr)(span * sizeof(GlFullVert)), s_gl.vbuf);
                glBindBuffer(GL_ARRAY_BUFFER, s_gl.vbo);
                vcent->ea0 = vc_ea0;
                vcent->min_idx = min_idx;
                vcent->stride0 = fctx.stride[0];
                vcent->span = span;
                vcent->fast_mask = fctx.fast_mask;
                vcent->sig0 = vc_sig0;
                vcent->sig1 = vc_sig1;
                vcent->vbo_base = (u32)s_gl.static_vbo_pos;
                vcent->valid = 1;
                s_gl.static_vbo_pos += span;
                s_gl.cached_base_vert = (s32)vcent->vbo_base;
            }
        }
        u32 tf3 = SDL_GetTicks();
        s_gl.prof_f_emitv += (tf3 - tf2);
        size_t e_n = 0;
        #define EMIT_EIDX(a, b, c) do { \
            s_gl.ebuf[e_n++] = (a) - min_idx; \
            s_gl.ebuf[e_n++] = (b) - min_idx; \
            s_gl.ebuf[e_n++] = (c) - min_idx; \
        } while (0)
        switch (prim) {
        case RSX_PRIMITIVE_TRIANGLES:
            for (size_t i = 0; i + 2 < count; i += 3) {
                u32 a = s_gl.ibuf[i], b = s_gl.ibuf[i + 1], c = s_gl.ibuf[i + 2];
                if (a != b && b != c && a != c) EMIT_EIDX(a, b, c);
            }
            break;
        case RSX_PRIMITIVE_TRIANGLE_STRIP: {
            int strip_pos = 0;
            u32 prev0 = 0, prev1 = 0;
            for (size_t i = 0; i < count; i++) {
                u32 idx = s_gl.ibuf[i];
                if (idx == restart_idx) { strip_pos = 0; continue; }
                if (strip_pos >= 2) {
                    u32 a = prev0, b = prev1, c = idx;
                    if (strip_pos & 1) { u32 t = b; b = c; c = t; }
                    if (a != b && b != c && a != c) EMIT_EIDX(a, b, c);
                }
                prev0 = prev1;
                prev1 = idx;
                strip_pos++;
            }
            break;
        }
        case RSX_PRIMITIVE_TRIANGLE_FAN:
        case RSX_PRIMITIVE_POLYGON:
            for (size_t i = 1; i + 1 < count; i++) {
                EMIT_EIDX(s_gl.ibuf[0], s_gl.ibuf[i], s_gl.ibuf[i + 1]);
            }
            break;
        case RSX_PRIMITIVE_QUADS:
            for (size_t i = 0; i + 3 < count; i += 4) {
                EMIT_EIDX(s_gl.ibuf[i], s_gl.ibuf[i + 1], s_gl.ibuf[i + 2]);
                EMIT_EIDX(s_gl.ibuf[i], s_gl.ibuf[i + 2], s_gl.ibuf[i + 3]);
            }
            break;
        default: break;
        }
        #undef EMIT_EIDX
        s_gl.prof_fetch_ms += (SDL_GetTicks() - tf0);
        if (e_n >= 3) gl_submit_common(st, span, e_n);
        return;
    }

    if (!gl_ensure_vbuf(count * 3u)) return;

    size_t out_n = 0;
    #define EMIT_ITRI_B(a, b, c) do { \
        gl_emit_vert_fast(st, &fctx, (a), &s_gl.vbuf[out_n++]); \
        gl_emit_vert_fast(st, &fctx, (b), &s_gl.vbuf[out_n++]); \
        gl_emit_vert_fast(st, &fctx, (c), &s_gl.vbuf[out_n++]); \
    } while (0)

    switch (prim) {
    case RSX_PRIMITIVE_TRIANGLES:
        for (size_t i = 0; i + 2 < count; i += 3) {
            u32 a = s_gl.ibuf[i], b = s_gl.ibuf[i + 1], c = s_gl.ibuf[i + 2];
            if (a != b && b != c && a != c) EMIT_ITRI_B(a, b, c);
        }
        break;
    case RSX_PRIMITIVE_TRIANGLE_STRIP: {
        int strip_pos = 0;
        u32 prev0 = 0, prev1 = 0;
        for (size_t i = 0; i < count; i++) {
            u32 idx = s_gl.ibuf[i];
            if (idx == restart_idx) { strip_pos = 0; continue; }
            if (strip_pos >= 2) {
                u32 a = prev0, b = prev1, c = idx;
                if (strip_pos & 1) { u32 t = b; b = c; c = t; }
                if (a != b && b != c && a != c) EMIT_ITRI_B(a, b, c);
            }
            prev0 = prev1;
            prev1 = idx;
            strip_pos++;
        }
        break;
    }
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON:
        for (size_t i = 1; i + 1 < count; i++) {
            EMIT_ITRI_B(s_gl.ibuf[0], s_gl.ibuf[i], s_gl.ibuf[i + 1]);
        }
        break;
    case RSX_PRIMITIVE_QUADS:
        for (size_t i = 0; i + 3 < count; i += 4) {
            EMIT_ITRI_B(s_gl.ibuf[i], s_gl.ibuf[i + 1], s_gl.ibuf[i + 2]);
            EMIT_ITRI_B(s_gl.ibuf[i], s_gl.ibuf[i + 2], s_gl.ibuf[i + 3]);
        }
        break;
    default: break;
    }
    #undef EMIT_ITRI_B
    s_gl.prof_fetch_ms += (SDL_GetTicks() - tf0);

    gl_submit_triangles(st, out_n);
}

static void gl_draw_indexed(void* ud, u32 prim, u32 index_offset, u32 count)
{
    (void)ud;
    const rsx_state* st = s_gl.state;
    if (!s_gl.inited || !st || !vm_base || count == 0) return;

    const int local = ((st->index_array_dma & 0xFu) == 0);
    const int is_u16 = (((st->index_array_dma >> 4) & 0xFu) == 1);
    const u32 idx_stride = is_u16 ? 2u : 4u;
    u32 idx_ea = cellGcmResolveLocated(local, st->index_array_offset + index_offset * idx_stride);
    if (!idx_ea || idx_ea == 0xFFFFFFFFu || idx_ea >= 0x5C000000u) return;

    if (s_gl.ilen + count > s_gl.icap) {
        size_t ncap = s_gl.icap ? s_gl.icap : 4096;
        while (ncap < s_gl.ilen + count) ncap *= 2;
        u32* nb = (u32*)realloc(s_gl.ibuf, ncap * sizeof(u32));
        if (!nb) return;
        s_gl.ibuf = nb;
        s_gl.icap = ncap;
    }

    const u8* src = vm_base + idx_ea;
    if (is_u16) {
        for (u32 k = 0; k < count; k++) {
            s_gl.ibuf[s_gl.ilen++] = ((u32)src[k * 2u] << 8) | (u32)src[k * 2u + 1u];
        }
    } else {
        for (u32 k = 0; k < count; k++) {
            const u8* p = src + k * 4u;
            s_gl.ibuf[s_gl.ilen++] = ((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | (u32)p[3];
        }
    }
    s_gl.iprim   = prim;
    s_gl.iis_u16 = is_u16;
    s_gl.ist     = st;
}

static u32 rsx_type_size_bytes(u32 type)
{
    switch (type) {
    case 1: return 2;
    case 2: return 4;
    case 3: return 2;
    case 4: return 1;
    case 5: return 2;
    case 6: return 4;
    case 7: return 1;
    default: return 4;
    }
}

static float rd_be_f32(const u8* p)
{
    u32 u = ((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | (u32)p[3];
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void gl_emit_inline_vert(const rsx_state* st, const u8* vptr, const u32 offsets[16], GlFullVert* out)
{
    for (int a = 0; a < 12; a++) {
        if (st->vertex_attribs[a].enabled && st->vertex_attribs[a].size > 0) {
            const u8* p = vptr + offsets[a];
            u32 sz = st->vertex_attribs[a].size;
            u32 tp = st->vertex_attribs[a].type;
            out->a[a][0] = 0.0f; out->a[a][1] = 0.0f; out->a[a][2] = 0.0f; out->a[a][3] = 1.0f;
            for (u32 c = 0; c < sz && c < 4; c++) {
                if (tp == 2)      out->a[a][c] = rd_be_f32(p + c * 4u);
                else if (tp == 4) out->a[a][c] = (float)p[c] / 255.0f;
                else if (tp == 7) out->a[a][c] = (float)p[c];
                else if (tp == 1) out->a[a][c] = (float)(int16_t)(((u32)p[c * 2u] << 8) | p[c * 2u + 1]) / 32767.0f;
                else if (tp == 5) out->a[a][c] = (float)(int16_t)(((u32)p[c * 2u] << 8) | p[c * 2u + 1]);
            }
        } else {
            out->a[a][0] = st->vertex_data4f[a][0];
            out->a[a][1] = st->vertex_data4f[a][1];
            out->a[a][2] = st->vertex_data4f[a][2];
            out->a[a][3] = st->vertex_data4f[a][3];
        }
    }
}

void rsx_gl_draw_inline(const rsx_state* st, u32 prim, const u8* data, u32 bytes)
{
    if (!s_gl.inited || !st || !data || bytes < 12) return;
    s_gl.state = st;

    u32 offsets[16] = {0};
    u32 stride = 0;
    for (int a = 0; a < 16; a++) {
        if (st->vertex_attribs[a].enabled && st->vertex_attribs[a].size > 0) {
            offsets[a] = stride;
            u32 ab = st->vertex_attribs[a].size * rsx_type_size_bytes(st->vertex_attribs[a].type);
            stride += (ab + 3u) & ~3u;
        }
    }
    if (!stride || bytes < stride) return;
    u32 count = bytes / stride;
    if (count < 3) return;

    if (!gl_ensure_vbuf((size_t)count * 3u)) return;
    size_t out_n = 0;
    #define EMIT_INL(i0, i1, i2) do { \
        gl_emit_inline_vert(st, data + (i0) * stride, offsets, &s_gl.vbuf[out_n++]); \
        gl_emit_inline_vert(st, data + (i1) * stride, offsets, &s_gl.vbuf[out_n++]); \
        gl_emit_inline_vert(st, data + (i2) * stride, offsets, &s_gl.vbuf[out_n++]); \
    } while (0)

    u32 tf0 = SDL_GetTicks();
    switch (prim) {
    case RSX_PRIMITIVE_TRIANGLES:
        for (u32 i = 0; i + 2 < count; i += 3) EMIT_INL(i, i + 1, i + 2);
        break;
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
        for (u32 i = 0; i + 2 < count; i++) EMIT_INL(i, i + 1 + (i & 1), i + 2 - (i & 1));
        break;
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON:
        for (u32 i = 1; i + 1 < count; i++) EMIT_INL(0, i, i + 1);
        break;
    case RSX_PRIMITIVE_QUADS:
        for (u32 i = 0; i + 3 < count; i += 4) {
            EMIT_INL(i, i + 1, i + 2);
            EMIT_INL(i, i + 2, i + 3);
        }
        break;
    default: break;
    }
    #undef EMIT_INL

    gl_submit_triangles(st, out_n);
}

void rsx_gl_draw_imm(const rsx_state* st, u32 prim, const float (*verts)[16][4], u32 count)
{
    if (!s_gl.inited || !st || !verts || count < 3) return;
    s_gl.state = st;

    if (!gl_ensure_vbuf((size_t)count * 3u)) return;
    size_t out_n = 0;
    #define EMIT_IMM(i0, i1, i2) do { \
        memcpy(s_gl.vbuf[out_n++].a, verts[(i0)], sizeof(s_gl.vbuf[0].a)); \
        memcpy(s_gl.vbuf[out_n++].a, verts[(i1)], sizeof(s_gl.vbuf[0].a)); \
        memcpy(s_gl.vbuf[out_n++].a, verts[(i2)], sizeof(s_gl.vbuf[0].a)); \
    } while (0)

    u32 tf0 = SDL_GetTicks();
    switch (prim) {
    case RSX_PRIMITIVE_TRIANGLES:
        for (u32 i = 0; i + 2 < count; i += 3) EMIT_IMM(i, i + 1, i + 2);
        break;
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
        for (u32 i = 0; i + 2 < count; i++) EMIT_IMM(i, i + 1 + (i & 1), i + 2 - (i & 1));
        break;
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON:
        for (u32 i = 1; i + 1 < count; i++) EMIT_IMM(0, i, i + 1);
        break;
    case RSX_PRIMITIVE_QUADS:
        for (u32 i = 0; i + 3 < count; i += 4) {
            EMIT_IMM(i, i + 1, i + 2);
            EMIT_IMM(i, i + 2, i + 3);
        }
        break;
    default: break;
    }
    #undef EMIT_IMM

    gl_submit_triangles(st, out_n);
}

static void gl_present(void* ud, u32 buffer_id)
{
    (void)ud; (void)buffer_id;
    if (!s_gl.inited) return;
    if (s_gl.prof_draws > 50 || s_gl.prof_submit_ms > 100 || s_gl.prof_tex_ms > 100) {
        fprintf(stderr, "[GL-PROF] draws=%u verts=%u rt_binds=%u tex_up=%u(%ums) fetch=%ums(mm=%u,pr=%u,ev=%u,vc=%u/%u@%zu[sm=%u,sp=%u,p4=%u,nw=%u,fl=%u]) submit=%ums(prg=%u[%u/%u/%u],vbo=%u,drw=%u,miss=%u) skip_v0=%u\n",
                s_gl.prof_draws, s_gl.prof_verts, s_gl.prof_rt_binds,
                s_gl.prof_tex_uploads, s_gl.prof_tex_ms, s_gl.prof_fetch_ms,
                s_gl.prof_f_mm, s_gl.prof_f_prep, s_gl.prof_f_emitv,
                s_gl.prof_vc_hit, s_gl.prof_vc_miss, s_gl.static_vbo_pos,
                s_gl.prof_vc_sm, s_gl.prof_vc_span, s_gl.prof_vc_p4, s_gl.prof_vc_new, s_gl.prof_vc_full,
                s_gl.prof_submit_ms, s_gl.prof_s_prog, s_gl.prof_p_vs, s_gl.prof_p_fs, s_gl.prof_p_lk,
                s_gl.prof_s_vbo, s_gl.prof_s_draw, s_gl.prof_prog_miss,
                s_gl.prof_skip_v0);
        for (int top = 0; top < 3; top++) {
            int best = -1;
            for (int i = 0; i < GL_PROG_CACHE_SIZE; i++) {
                if (s_gl.prog_cache[i].prog && s_gl.prog_cache[i].prof_ms > 0) {
                    if (best < 0 || s_gl.prog_cache[i].prof_ms > s_gl.prog_cache[best].prof_ms) best = i;
                }
            }
            if (best < 0) break;
            fprintf(stderr, "  [SLOW-PRG #%d] vp=0x%llX fp=0x%llX ms=%u calls=%u\n",
                    top + 1, (unsigned long long)s_gl.prog_cache[best].vp_hash,
                    (unsigned long long)s_gl.prog_cache[best].fp_hash,
                    s_gl.prog_cache[best].prof_ms, s_gl.prog_cache[best].prof_calls);
            s_gl.prog_cache[best].prof_ms = 0;
            s_gl.prog_cache[best].prof_calls = 0;
        }
        for (int i = 0; i < GL_PROG_CACHE_SIZE; i++) {
            s_gl.prog_cache[i].prof_ms = 0;
            s_gl.prog_cache[i].prof_calls = 0;
        }
        fflush(stderr);
    }
    s_gl.prof_draws = s_gl.prof_verts = s_gl.prof_tex_uploads = s_gl.prof_skip_v0 = 0;
    s_gl.prof_slow_verts = s_gl.prof_big_span = 0;
    s_gl.prof_f_mm = s_gl.prof_f_prep = s_gl.prof_f_emitv = s_gl.prof_f_emite = 0;
    s_gl.prof_s_prog = s_gl.prof_s_vbo = s_gl.prof_s_draw = s_gl.prof_prog_miss = 0;
    s_gl.prof_p_vs = s_gl.prof_p_fs = s_gl.prof_p_lk = 0;
    s_gl.prof_vc_hit = s_gl.prof_vc_miss = 0;
    s_gl.prof_vc_sm = s_gl.prof_vc_span = s_gl.prof_vc_p4 = s_gl.prof_vc_new = s_gl.prof_vc_full = 0;
    s_gl.prof_tex_ms = s_gl.prof_fetch_ms = s_gl.prof_submit_ms = s_gl.prof_rt_binds = 0;
    s_gl.last_rt_valid = 0;
    s_gl.gl_state_valid = 0;
    s_gl.last_prog = 0;
    memset(s_gl.last_bound_tex, 0, sizeof(s_gl.last_bound_tex));
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (s_gl.frame_count < 8 && s_gl.draw_count > 100) {
        u8 px[4]; int nz = 0; u32 mx = 0;
        for (int sy = 0; sy < 16; sy++) for (int sx = 0; sx < 16; sx++) {
            glReadPixels(sx * 80 + 40, sy * 44 + 22, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
            u32 s = (u32)px[0] + px[1] + px[2];
            if (s > 2) nz++;
            if (s > mx) mx = s;
        }
        fprintf(stderr, "[FB0-SAMPLE frame=%llu] nz=%d/256 max_rgb_sum=%u\n",
                (unsigned long long)s_gl.frame_count, nz, mx);
        fflush(stderr);
    }
    s_gl.frame_count++;
    switch_egl_swap();
}

static rsx_backend s_gl_backend = {
    .set_render_target  = gl_set_render_target,
    .set_shader         = gl_set_shader,
    .set_vertex_attribs = gl_set_vertex_attribs,
    .clear              = gl_clear,
    .bind_texture       = gl_bind_texture,
    .draw_arrays        = gl_draw_arrays,
    .draw_indexed       = gl_draw_indexed,
    .present            = gl_present,
};

int rsx_gl_backend_init(u32 width, u32 height)
{
    memset(&s_gl, 0, sizeof(s_gl));
    s_gl.width    = width  ? width  : 1280;
    s_gl.height   = height ? height : 720;
    s_gl.cur_rt_w = s_gl.width;
    s_gl.cur_rt_h = s_gl.height;

    if (switch_egl_init(s_gl.width, s_gl.height) != 0) return -1;
    if (!gladLoadGLLoader((GLADloadproc)switch_egl_get_proc)) {
        fprintf(stderr, "[rsx_gl] gladLoadGLLoader failed!\n");
        switch_egl_shutdown();
        return -1;
    }

    fprintf(stderr, "[rsx_gl] GPU: %s | %s | OpenGL %s\n",
            (const char*)glGetString(GL_VENDOR),
            (const char*)glGetString(GL_RENDERER),
            (const char*)glGetString(GL_VERSION));

    mkdir("sdmc:/switch/ratchet_tod/shader_cache", 0777);
    {
        GLint nfmts = 0;
        glGetIntegerv(GL_NUM_PROGRAM_BINARY_FORMATS, &nfmts);
        s_gl.has_prog_binary = (nfmts > 0 && glGetProgramBinary && glProgramBinary) ? 1 : 0;
        fprintf(stderr, "[rsx_gl] Program binary cache: %s (formats=%d)\n",
                s_gl.has_prog_binary ? "ENABLED" : "unavailable", (int)nfmts);
    }

    s_gl.fs_3d = compile_shader(GL_FRAGMENT_SHADER, kFrag3DSrc, "Frag3D");
    GLuint fb_vs = compile_shader(GL_VERTEX_SHADER, kFallbackVertSrc, "FallbackVS");
    if (!s_gl.fs_3d || !fb_vs) return -1;

    s_gl.prog_fallback = glCreateProgram();
    glAttachShader(s_gl.prog_fallback, fb_vs);
    glAttachShader(s_gl.prog_fallback, s_gl.fs_3d);
    glLinkProgram(s_gl.prog_fallback);
    glDeleteShader(fb_vs);

    s_gl.fb_has_tex     = glGetUniformLocation(s_gl.prog_fallback, "u_has_tex");
    s_gl.fb_yuv_mode    = glGetUniformLocation(s_gl.prog_fallback, "u_yuv_mode");
    s_gl.fb_uv_scale    = glGetUniformLocation(s_gl.prog_fallback, "u_uv_scale");
    s_gl.fb_screen_mode = glGetUniformLocation(s_gl.prog_fallback, "u_screen_mode");
    s_gl.fb_viewport    = glGetUniformLocation(s_gl.prog_fallback, "u_viewport");

    glGenVertexArrays(1, &s_gl.vao);
    glBindVertexArray(s_gl.vao);
    glGenBuffers(1, &s_gl.vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s_gl.vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(524288u * sizeof(GlFullVert)), NULL, GL_STREAM_DRAW);
    glGenBuffers(1, &s_gl.ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_gl.ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(2097152u * sizeof(u32)), NULL, GL_STREAM_DRAW);

    for (GLuint a = 0; a < 12; a++) {
        glEnableVertexAttribArray(a);
        glVertexAttribPointer(a, 4, GL_FLOAT, GL_FALSE, sizeof(GlFullVert),
                              (void*)(uintptr_t)(a * 4 * sizeof(float)));
    }
    for (GLuint a = 12; a < 16; a++) {
        glDisableVertexAttribArray(a);
    }

    glGenVertexArrays(1, &s_gl.static_vao);
    glBindVertexArray(s_gl.static_vao);
    glGenBuffers(1, &s_gl.static_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s_gl.static_vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(GL_STATIC_VBO_VERTS * sizeof(GlFullVert)), NULL, GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_gl.ebo);
    for (GLuint a = 0; a < 12; a++) {
        glEnableVertexAttribArray(a);
        glVertexAttribPointer(a, 4, GL_FLOAT, GL_FALSE, sizeof(GlFullVert),
                              (void*)(uintptr_t)(a * 4 * sizeof(float)));
    }
    for (GLuint a = 12; a < 16; a++) {
        glDisableVertexAttribArray(a);
    }
    glBindVertexArray(s_gl.vao);
    glBindBuffer(GL_ARRAY_BUFFER, s_gl.vbo);
    s_gl.cur_vao = s_gl.vao;
    s_gl.cached_base_vert = -1;

    GLint ubo_align = 256;
    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &ubo_align);
    if (ubo_align < 16) ubo_align = 256;
    s_gl.ubo_ring_stride = ((sizeof(GlVPConstUBO) + (size_t)ubo_align - 1u) / (size_t)ubo_align) * (size_t)ubo_align;
    s_gl.ubo_ring_pos = 0;
    glGenProgramPipelines(1, &s_gl.pipeline);
    glGenBuffers(1, &s_gl.ubo_vp);
    glBindBuffer(GL_UNIFORM_BUFFER, s_gl.ubo_vp);
    glBufferData(GL_UNIFORM_BUFFER, (GLsizeiptr)(16u * 1024u * 1024u), NULL, GL_STREAM_DRAW);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, s_gl.ubo_vp, 0, (GLsizeiptr)sizeof(GlVPConstUBO));

    glViewport(0, 0, (GLsizei)s_gl.width, (GLsizei)s_gl.height);
    glClearColor(0.04f, 0.06f, 0.14f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    switch_egl_swap();

    s_gl.inited = 1;
    rsx_set_backend(&s_gl_backend);
    fprintf(stderr, "[rsx_gl] Switch OpenGL 4.3 RSX backend (NV40 VP+FP -> GLSL + FBOs) active!\n");
    return 0;
}

void rsx_gl_backend_present(void) { gl_present(NULL, 0); }

void rsx_gl_backend_shutdown(void)
{
    if (!s_gl.inited) return;
    rsx_set_backend(NULL);
    free(s_gl.vbuf);
    s_gl.vbuf = NULL;
    switch_egl_shutdown();
    s_gl.inited = 0;
}

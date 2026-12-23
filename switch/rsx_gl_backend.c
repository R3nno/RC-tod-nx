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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

extern int   switch_egl_init(uint32_t width, uint32_t height);
extern void* switch_egl_get_proc(const char* name);
extern void  switch_egl_swap(void);
extern void  switch_egl_shutdown(void);
extern char* rsx_vp_hlsl_to_glsl430(const u8* ucode, u32 max_bytes, u32 start_slot, u32 branch_bits);
extern char* rsx_fp_hlsl_to_glsl430(const u8* ucode, u32 max_bytes, u32 ctrl,
                                   u32 unnorm_mask, const u32 dim[16][2]);

extern uint8_t* vm_base;

typedef struct {
    float a[16][4];
} GlFullVert;

typedef struct {
    float vp_c[512][4];
    float vp_posscale[4];
    float vp_posoffset[4];
} GlVPConstUBO;

typedef struct {
    u64    hash;
    GLuint shader;
    int    failed;
} GlShaderCacheEntry;

typedef struct {
    u64    vp_hash;
    u64    fp_hash; /* 0 = fallback fs_3d */
    GLuint prog;
    GLint  u_has_tex;
    GLint  u_yuv_mode;
    GLint  u_uv_scale;
    int    is_real_fp;
    int    failed;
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

#define GL_SH_CACHE_SIZE   128
#define GL_PROG_CACHE_SIZE 256
#define GL_FBO_CACHE_SIZE  16
#define GL_TEX_CACHE_SIZE  256
#define GL_FP_FAST_SIZE    64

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
    int    valid;
} GlFpFastEntry;

typedef struct {
    GLuint tex_id;
    u32    ea;
    u32    w, h, fmt, pitch;
    int    valid;
} GlTexSlot;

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
    GLuint             ubo_vp;
    GlShaderCacheEntry vs_cache[GL_SH_CACHE_SIZE];
    GlShaderCacheEntry fs_cache[GL_SH_CACHE_SIZE];
    GlFpFastEntry      fp_fast[GL_FP_FAST_SIZE];
    GlProgCacheEntry   prog_cache[GL_PROG_CACHE_SIZE];
    GlFboEntry         fbo_cache[GL_FBO_CACHE_SIZE];
    GlTexCacheEntry    tex_cache[GL_TEX_CACHE_SIZE];
    GlTexSlot          tex[16];
    const rsx_state*   state;
    GlFullVert*        vbuf;
    size_t             vcap;
    GlVPConstUBO       vp_ubo_cpu;
    int                vp_ubo_valid;
    u32                cur_rt_w;
    u32                cur_rt_h;
    u64                draw_count;
    u64                frame_count;
    u64                tex_clock;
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

static GLuint gl_get_vs(const rsx_state* st, u64* out_hash)
{
    if (!st || st->vp_ucode_bytes < 16) return 0;
    u32 start_off = st->transform_program_start * 16u;
    if (start_off >= st->vp_ucode_bytes) start_off = 0;
    u32 avail = st->vp_ucode_bytes - start_off;
    if (avail < 16) return 0;

    u64 h = fnv1a_64(st->vp_ucode + start_off, avail, 14695981039346656037ull);
    h ^= ((u64)st->transform_program_start << 32) | st->transform_branch_bits;
    *out_hash = h;

    GlShaderCacheEntry* empty = NULL;
    for (int i = 0; i < GL_SH_CACHE_SIZE; i++) {
        if (s_gl.vs_cache[i].hash == h && (s_gl.vs_cache[i].shader || s_gl.vs_cache[i].failed)) {
            return s_gl.vs_cache[i].failed ? 0 : s_gl.vs_cache[i].shader;
        }
        if (!empty && !s_gl.vs_cache[i].shader && !s_gl.vs_cache[i].failed) empty = &s_gl.vs_cache[i];
    }
    if (!empty) empty = &s_gl.vs_cache[h % GL_SH_CACHE_SIZE];
    if (empty->shader) { glDeleteShader(empty->shader); empty->shader = 0; }
    empty->hash = h;
    empty->failed = 0;

    char* glsl = rsx_vp_hlsl_to_glsl430(st->vp_ucode + start_off, avail,
                                        st->transform_program_start, st->transform_branch_bits);
    if (!glsl) { empty->failed = 1; return 0; }
    GLuint vs = compile_shader(GL_VERTEX_SHADER, glsl, "NV40-VP");
    free(glsl);
    if (!vs) { empty->failed = 1; return 0; }

    empty->shader = vs;
    static int s_vp_ok = 0;
    if (s_vp_ok < 16) {
        s_vp_ok++;
        fprintf(stderr, "[rsx_gl] NV40 VP compiled OK #%d (hash=0x%016llX bytes=%u start=%u)\n",
                s_vp_ok, (unsigned long long)h, avail, st->transform_program_start);
        fflush(stderr);
    }
    return vs;
}

static GLuint gl_get_fs(const rsx_state* st, u64* out_hash)
{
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
        return s_gl.fp_fast[fslot].shader;
    }

    const u8* ucode = vm_base + fp_ea;
    const u32 fp_bytes = rsx_fp_program_size(ucode, 16384u);
    if (fp_bytes < 16) return 0;

    u64 h = fnv1a_64(ucode, fp_bytes, 14695981039346656037ull);
    h ^= ((u64)ctrl_key << 48) ^ ((u64)unnorm_mask << 32);
    if (unnorm_mask) h = fnv1a_64(dim, sizeof(dim), h);
    if (h == 0) h = 1;
    *out_hash = h;

    GlShaderCacheEntry* empty = NULL;
    for (int i = 0; i < GL_SH_CACHE_SIZE; i++) {
        if (s_gl.fs_cache[i].hash == h && (s_gl.fs_cache[i].shader || s_gl.fs_cache[i].failed)) {
            GLuint sh = s_gl.fs_cache[i].failed ? 0 : s_gl.fs_cache[i].shader;
            s_gl.fp_fast[fslot] = (GlFpFastEntry){ fp_ea, ctrl_key, unnorm_mask, sh ? h : 0, sh, 1 };
            return sh;
        }
        if (!empty && !s_gl.fs_cache[i].shader && !s_gl.fs_cache[i].failed) empty = &s_gl.fs_cache[i];
    }
    if (!empty) empty = &s_gl.fs_cache[h % GL_SH_CACHE_SIZE];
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
    s_gl.fp_fast[fslot] = (GlFpFastEntry){ fp_ea, ctrl_key, unnorm_mask, h, fs, 1 };
    static int s_fp_ok = 0;
    if (s_fp_ok < 16) {
        s_fp_ok++;
        fprintf(stderr, "[rsx_gl] NV40 FP compiled OK #%d (hash=0x%016llX bytes=%u ctrl=0x%X unnorm=0x%X)\n",
                s_fp_ok, (unsigned long long)h, fp_bytes, st->shader_control, unnorm_mask);
        fflush(stderr);
    }
    return fs;
}

static GlProgCacheEntry* gl_get_program(const rsx_state* st)
{
    u64 vp_hash = 0, fp_hash = 0;
    GLuint vs = gl_get_vs(st, &vp_hash);
    if (!vs) return NULL;

    GLuint fs = gl_get_fs(st, &fp_hash);
    const int is_real_fp = (fs != 0);
    if (!fs) { fs = s_gl.fs_3d; fp_hash = 0; }

    GlProgCacheEntry* empty = NULL;
    for (int i = 0; i < GL_PROG_CACHE_SIZE; i++) {
        GlProgCacheEntry* e = &s_gl.prog_cache[i];
        if (e->vp_hash == vp_hash && e->fp_hash == fp_hash && (e->prog || e->failed)) {
            return e->failed ? NULL : e;
        }
        if (!empty && !e->prog && !e->failed) empty = e;
    }
    if (!empty) empty = &s_gl.prog_cache[(vp_hash ^ fp_hash) % GL_PROG_CACHE_SIZE];
    if (empty->prog) { glDeleteProgram(empty->prog); empty->prog = 0; }
    empty->vp_hash    = vp_hash;
    empty->fp_hash    = fp_hash;
    empty->is_real_fp = is_real_fp;
    empty->failed     = 0;

    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);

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

    glUseProgram(prog);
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
    /* Ratchet & Clank ToD 1280x720x4 display buffers (stride 5120 -> 0x438000 each) */
    return (off == 0x0u || off == 0x438000u || off == 0x870000u);
}

static GlFboEntry* gl_get_fbo(u32 off, u32 w, u32 h)
{
    if (!w || !h || w > 2048 || h > 2048) return NULL;
    GlFboEntry* empty = NULL;
    for (int i = 0; i < GL_FBO_CACHE_SIZE; i++) {
        if (s_gl.fbo_cache[i].valid && s_gl.fbo_cache[i].offset == off) {
            if (s_gl.fbo_cache[i].w == w && s_gl.fbo_cache[i].h == h) return &s_gl.fbo_cache[i];
            empty = &s_gl.fbo_cache[i];
            break;
        }
        if (!empty && !s_gl.fbo_cache[i].valid) empty = &s_gl.fbo_cache[i];
    }
    if (!empty) empty = &s_gl.fbo_cache[off % GL_FBO_CACHE_SIZE];

    if (empty->valid) {
        glDeleteFramebuffers(1, &empty->fbo);
        glDeleteTextures(1, &empty->color_tex);
        glDeleteRenderbuffers(1, &empty->depth_rbo);
        empty->valid = 0;
    }

    glGenFramebuffers(1, &empty->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, empty->fbo);

    glGenTextures(1, &empty->color_tex);
    glBindTexture(GL_TEXTURE_2D, empty->color_tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)w, (GLsizei)h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, empty->color_tex, 0);

    glGenRenderbuffers(1, &empty->depth_rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, empty->depth_rbo);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, (GLsizei)w, (GLsizei)h);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, empty->depth_rbo);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &empty->fbo);
        glDeleteTextures(1, &empty->color_tex);
        glDeleteRenderbuffers(1, &empty->depth_rbo);
        return NULL;
    }

    empty->offset = off;
    empty->ea     = cellGcmResolveLocated(1, off);
    empty->w      = w;
    empty->h      = h;
    empty->valid  = 1;
    fprintf(stderr, "[rsx_gl] Created FBO off=0x%08X ea=0x%08X (%ux%u)\n", off, empty->ea, w, h);
    fflush(stderr);
    return empty;
}

static void gl_bind_current_rt(const rsx_state* st)
{
    if (!st) return;
    u32 off = st->surface_color_offset[0];
    u32 cw  = st->surface_clip_w ? st->surface_clip_w : s_gl.width;
    u32 ch  = st->surface_clip_h ? st->surface_clip_h : s_gl.height;

    if (gl_is_display_buffer(off)) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        s_gl.cur_rt_w = s_gl.width;
        s_gl.cur_rt_h = s_gl.height;
    } else {
        GlFboEntry* f = gl_get_fbo(off, cw, ch);
        if (f) {
            glBindFramebuffer(GL_FRAMEBUFFER, f->fbo);
            s_gl.cur_rt_w = f->w;
            s_gl.cur_rt_h = f->h;
        } else {
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            s_gl.cur_rt_w = s_gl.width;
            s_gl.cur_rt_h = s_gl.height;
        }
    }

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

static void gl_set_render_target(void* ud, const rsx_state* st)
{
    (void)ud;
    s_gl.state = st;
    if (s_gl.inited) gl_bind_current_rt(st);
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

    /* Zero-copy bind if this texture is one of our GPU FBO render targets! */
    for (int i = 0; i < GL_FBO_CACHE_SIZE; i++) {
        if (s_gl.fbo_cache[i].valid && s_gl.fbo_cache[i].ea == ea) {
            slot->tex_id = s_gl.fbo_cache[i].color_tex;
            slot->ea     = ea;
            slot->w      = s_gl.fbo_cache[i].w;
            slot->h      = s_gl.fbo_cache[i].h;
            slot->fmt    = fmt;
            slot->valid  = 1;
            return;
        }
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

    if (!entry->tex_id) glGenTextures(1, &entry->tex_id);
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(GL_TEXTURE_2D, entry->tex_id);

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
        static const GLint swiz_rgba[4] = { GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA };
        glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, swiz_rgba);
        GLenum gl_fmt = 0;
        if (tl.fmt == RSX_TEXFMT_BC1)      gl_fmt = 0x83F1;
        else if (tl.fmt == RSX_TEXFMT_BC2) gl_fmt = 0x83F2;
        else if (tl.fmt == RSX_TEXFMT_BC3) gl_fmt = 0x83F3;
        else { slot->valid = 0; return; }
        glCompressedTexImage2D(GL_TEXTURE_2D, 0, gl_fmt, (GLsizei)w, (GLsizei)h, 0,
                               (GLsizei)tl.face_bytes, vm_base + ea);
    } else if (tl.bytes_per_texel == 1 && !tl.swizzled) {
        static const GLint swiz[4] = { GL_RED, GL_RED, GL_RED, GL_RED };
        glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, swiz);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, (GLsizei)w, (GLsizei)h, 0,
                     GL_RED, GL_UNSIGNED_BYTE, vm_base + ea);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    } else {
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

    if (st->blend_enable) {
        glEnable(GL_BLEND);
        GLenum sr = rsx_blend_factor(st->blend_sfactor & 0xFFFFu, GL_SRC_ALPHA);
        GLenum sa = rsx_blend_factor((st->blend_sfactor >> 16) & 0xFFFFu, sr);
        GLenum dr = rsx_blend_factor(st->blend_dfactor & 0xFFFFu, GL_ONE_MINUS_SRC_ALPHA);
        GLenum da = rsx_blend_factor((st->blend_dfactor >> 16) & 0xFFFFu, dr);
        glBlendFuncSeparate(sr, dr, sa, da);
    } else {
        glDisable(GL_BLEND);
    }

    if (st->depth_test_enable) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(rsx_depth_func(st->depth_func));
        glDepthMask(st->depth_mask ? GL_TRUE : GL_FALSE);
    } else {
        glDisable(GL_DEPTH_TEST);
    }

    if (st->cull_face_enable) {
        glEnable(GL_CULL_FACE);
        GLenum cf = (st->cull_face == 0x0404u) ? GL_FRONT :
                    (st->cull_face == 0x0408u) ? GL_FRONT_AND_BACK : GL_BACK;
        glCullFace(cf);
        glFrontFace((st->front_face == 0x0900u) ? GL_CW : GL_CCW);
    } else {
        glDisable(GL_CULL_FACE);
    }

    if (st->color_mask) {
        glColorMask((st->color_mask & 0x00FF0000u) ? GL_TRUE : GL_FALSE,
                    (st->color_mask & 0x0000FF00u) ? GL_TRUE : GL_FALSE,
                    (st->color_mask & 0x000000FFu) ? GL_TRUE : GL_FALSE,
                    (st->color_mask & 0xFF000000u) ? GL_TRUE : GL_FALSE);
    } else {
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    }
}

static void gl_emit_vert(const rsx_state* st, u32 idx, GlFullVert* out)
{
    memcpy(out->a, st->vertex_data4f, sizeof(out->a));
    for (int a = 0; a < 16; a++) {
        if (st->vertex_attribs[a].enabled) {
            rsx_fetch_attrib(st, (u32)a, idx, out->a[a]);
        }
    }
}

static void gl_submit_triangles(const rsx_state* st, size_t nverts)
{
    if (nverts < 3) return;
    s_gl.draw_count++;

    gl_apply_pipeline_state(st);

    for (int u = 0; u < 16; u++) {
        if (s_gl.tex[u].valid && s_gl.tex[u].tex_id) {
            glActiveTexture(GL_TEXTURE0 + u);
            glBindTexture(GL_TEXTURE_2D, s_gl.tex[u].tex_id);
        }
    }

    GlProgCacheEntry* prg = gl_get_program(st);
    const int yuv_mode = (s_gl.tex[0].valid && s_gl.tex[1].valid && s_gl.tex[2].valid &&
                          s_gl.tex[0].w == s_gl.tex[1].w * 2u &&
                          s_gl.tex[0].h == s_gl.tex[1].h * 2u);

    if (prg) {
        if (!s_gl.vp_ubo_valid || memcmp(s_gl.vp_ubo_cpu.vp_c, st->vertex_constants, sizeof(s_gl.vp_ubo_cpu.vp_c)) != 0) {
            memcpy(s_gl.vp_ubo_cpu.vp_c, st->vertex_constants, sizeof(s_gl.vp_ubo_cpu.vp_c));
            s_gl.vp_ubo_cpu.vp_posscale[0]  = 1.0f;
            s_gl.vp_ubo_cpu.vp_posscale[1]  = 1.0f;
            s_gl.vp_ubo_cpu.vp_posscale[2]  = (st->viewport_scale[2] != 0.0f) ? st->viewport_scale[2] : 1.0f;
            s_gl.vp_ubo_cpu.vp_posscale[3]  = 1.0f;
            s_gl.vp_ubo_cpu.vp_posoffset[0] = 0.0f;
            s_gl.vp_ubo_cpu.vp_posoffset[1] = 0.0f;
            s_gl.vp_ubo_cpu.vp_posoffset[2] = (st->viewport_scale[2] != 0.0f) ? st->viewport_offset[2] : 0.0f;
            s_gl.vp_ubo_cpu.vp_posoffset[3] = 0.0f;
            glBindBuffer(GL_UNIFORM_BUFFER, s_gl.ubo_vp);
            glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(s_gl.vp_ubo_cpu), &s_gl.vp_ubo_cpu);
            s_gl.vp_ubo_valid = 1;
        }

        glUseProgram(prg->prog);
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

        glUseProgram(s_gl.prog_fallback);
        glUniform1i(s_gl.fb_has_tex, s_gl.tex[0].valid ? 1 : 0);
        glUniform1i(s_gl.fb_yuv_mode, yuv_mode);
        glUniform2f(s_gl.fb_uv_scale, 1.0f, 1.0f);
        glUniform1i(s_gl.fb_screen_mode, screen_mode);
        glUniform2f(s_gl.fb_viewport, (float)s_gl.cur_rt_w, (float)s_gl.cur_rt_h);
    }

    glBindVertexArray(s_gl.vao);
    glBindBuffer(GL_ARRAY_BUFFER, s_gl.vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(nverts * sizeof(GlFullVert)), s_gl.vbuf, GL_STREAM_DRAW);
    glDrawArrays(GL_TRIANGLES, 0, (GLsizei)nverts);
}

static void gl_draw_arrays(void* ud, u32 prim, u32 first, u32 count)
{
    (void)ud;
    const rsx_state* st = s_gl.state;
    if (!s_gl.inited || !st || count < 3) return;

    size_t out_n = 0;
    if (!gl_ensure_vbuf((size_t)count * 3u)) return;

    #define EMIT_TRI(i0, i1, i2) do { \
        gl_emit_vert(st, (i0), &s_gl.vbuf[out_n++]); \
        gl_emit_vert(st, (i1), &s_gl.vbuf[out_n++]); \
        gl_emit_vert(st, (i2), &s_gl.vbuf[out_n++]); \
    } while (0)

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

static void gl_draw_indexed(void* ud, u32 prim, u32 index_offset, u32 count)
{
    (void)ud;
    const rsx_state* st = s_gl.state;
    if (!s_gl.inited || !st || !vm_base || count < 3) return;

    const int local = ((st->index_array_dma & 0xFu) == 0);
    const int is_u16 = (((st->index_array_dma >> 4) & 0xFu) == 1);
    u32 idx_ea = cellGcmResolveLocated(local, st->index_array_offset + index_offset);
    if (!idx_ea || idx_ea == 0xFFFFFFFFu) return;

    if (!gl_ensure_vbuf((size_t)count * 3u)) return;

    #define READ_IDX(k) (is_u16 ? (u32)vm_read16(idx_ea + (k) * 2u) : vm_read32(idx_ea + (k) * 4u))
    size_t out_n = 0;
    #define EMIT_ITRI(k0, k1, k2) do { \
        gl_emit_vert(st, READ_IDX(k0), &s_gl.vbuf[out_n++]); \
        gl_emit_vert(st, READ_IDX(k1), &s_gl.vbuf[out_n++]); \
        gl_emit_vert(st, READ_IDX(k2), &s_gl.vbuf[out_n++]); \
    } while (0)

    switch (prim) {
    case RSX_PRIMITIVE_TRIANGLES:
        for (u32 i = 0; i + 2 < count; i += 3) EMIT_ITRI(i, i + 1, i + 2);
        break;
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
        for (u32 i = 0; i + 2 < count; i++) EMIT_ITRI(i, i + 1 + (i & 1), i + 2 - (i & 1));
        break;
    case RSX_PRIMITIVE_QUADS:
        for (u32 i = 0; i + 3 < count; i += 4) {
            EMIT_ITRI(i, i + 1, i + 2);
            EMIT_ITRI(i, i + 2, i + 3);
        }
        break;
    default: break;
    }
    #undef EMIT_ITRI
    #undef READ_IDX

    gl_submit_triangles(st, out_n);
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
    for (int a = 0; a < 16; a++) {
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
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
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

    for (GLuint a = 0; a < 16; a++) {
        glEnableVertexAttribArray(a);
        glVertexAttribPointer(a, 4, GL_FLOAT, GL_FALSE, sizeof(GlFullVert),
                              (void*)(uintptr_t)(a * 4 * sizeof(float)));
    }

    glGenBuffers(1, &s_gl.ubo_vp);
    glBindBuffer(GL_UNIFORM_BUFFER, s_gl.ubo_vp);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(GlVPConstUBO), NULL, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, s_gl.ubo_vp);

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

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
#include "libs/video/rsx_vp_decompiler.h"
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

#ifndef GL_MAP_PERSISTENT_BIT
#define GL_MAP_PERSISTENT_BIT 0x0040
#endif
#ifndef GL_MAP_COHERENT_BIT
#define GL_MAP_COHERENT_BIT   0x0080
#endif
typedef void (APIENTRY *PFN_RSX_GLBUFFERSTORAGE)(GLenum, GLsizeiptr, const void*, GLbitfield);
static PFN_RSX_GLBUFFERSTORAGE pfn_glBufferStorage = NULL;

extern int   switch_egl_init(uint32_t width, uint32_t height);
extern void* switch_egl_get_proc(const char* name);
extern void  switch_egl_swap(void);
extern void  switch_egl_shutdown(void);
extern char* rsx_vp_hlsl_to_glsl430(const u8* ucode, u32 max_bytes, u32 start_slot, u32 branch_bits);
extern char* rsx_fp_hlsl_to_glsl430(const u8* ucode, u32 max_bytes, u32 ctrl,
                                   u32 unnorm_mask, const u32 dim[16][2]);
extern char* rsx_fp_hlsl_to_glsl430_ex(const u8* ucode, u32 max_bytes, u32 ctrl,
                                      u32 unnorm_mask, const u32 dim[16][2],
                                      u32 cube_mask, u32 shadow_mask, const u8 shadow_funcs[16],
                                      const u32 texel_ops[16]);

extern uint8_t* vm_base;

typedef struct {
    float a[16][4];
} GlFullVert;

typedef struct {
    float vp_posscale[4];
    float vp_posoffset[4];
    float vp_c[512][4];
} GlVPConstUBO;

typedef struct {
    u64    hash;
    GLuint shader;
    GLuint sep_prog;
    u16    vp_max_c;
    u16    fp_const_count;
    int    failed;
} GlShaderCacheEntry;

typedef struct {
    u64    vp_hash;
    u64    fp_hash; /* 0 = fallback fs_3d */
    GLuint prog;
    GLuint vs_sep;
    GLuint fs_sep;
    u16    vp_max_c;
    u16    fp_const_count;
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
    u32    loc;
    u32    aa;
    u32    byte_end;
    int    blit_only;
    GLenum int_fmt;
    u64    last_use;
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
#define GL_FBO_CACHE_SIZE   128
#define GL_DEPTH_CACHE_SIZE 32
#define GL_TEX_CACHE_SIZE   4096
#define GL_FP_FAST_SIZE     2048

typedef struct {
    u32    ea;
    u32    w, h, fmt;
    u32    ctrl1;
    u32    addr;
    u32    ctrl3;
    int    is_cube;
    GLuint tex_id;
    u64    last_use;
    int    valid;
} GlTexCacheEntry;

typedef struct {
    u32    fp_ea;
    u32    ctrl;
    u32    tex_reads;
    u32    unnorm_mask;
    u32    cube_mask;
    u32    shadow_mask;
    u32    texop_mask;
    u8     shadow_funcs[16];
    u32    dim[16][2];
    u32    texel_ops[16];
    u64    head;
    u64    hash;
    GLuint shader;
    GLuint sep_prog;
    u16    fp_const_count;
    int    valid;
} GlFpFastEntry;

typedef struct {
    GLuint tex_id;
    u32    ea;
    u32    w, h, fmt, pitch;
    u32    ctrl1, addr, ctrl3, filter;
    u8     is_rt;
    int    is_cube;
    int    valid;
} GlTexSlot;

#define GL_STATIC_VBO_VERTS 1966080u
#define GL_STATIC_CACHE_SIZE 32768u

typedef struct {
    u32 ea0;
    u32 min_idx;
    u32 stride0;
    u32 span;
    u32 fast_mask;
    u32 last_frame;
    u64 attr_sig;
    u64 sig0;
    u64 sig1;
    u32 vbo_base;
    u32 valid;
} GlStaticVboEntry;

#define GL_DYN_TRACK_SIZE 8192u
typedef struct {
    u32 ea0;
    u32 min_idx;
    u32 span;
    u32 fast_mask;
    u64 sig0;
    u64 sig1;
    u32 last_frame;
    u32 muts;
} GlDynVboTrack;

#define GL_STATIC_EBO_INDS 1048576u
#define GL_VBO_RING_VERTS  262144u
#define GL_UBO_RING_COUNT  8u
#define GL_UBO_RING_SIZE   (4u * 1024u * 1024u)
#define GL_FPU_RING_COUNT  4u
#define GL_FPU_RING_SIZE   (512u * 1024u)
typedef struct {
    u32 idx_ea0;
    u32 count;
    u32 min_idx;
    u32 max_idx;
    u32 prim_u16;
    u64 sig0;
    u64 sig1;
    u32 ebo_base;
    u32 ebo_n;
    u32 valid;
} GlStaticEboEntry;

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
    GLuint             static_ebo;
    GLuint             static_vao_ebo;
    size_t             static_vbo_pos;
    size_t             static_ebo_pos;
    GLuint             cur_vao;
    s32                cached_base_vert;
    u32                cached_ebo_base;
    u32                cached_ebo_n;
    u32                idx_ea0;
    u32                idx_chunks;
    GlStaticEboEntry*  fast_ecent;
    u32                fast_idx_ea;
    u32                fast_count;
    int                fast_is_u16;
    GlStaticVboEntry   static_cache[GL_STATIC_CACHE_SIZE];
    GlStaticEboEntry   static_ebo_cache[GL_STATIC_CACHE_SIZE];
    GlDynVboTrack      dyn_vbo_track[GL_DYN_TRACK_SIZE];
    GLuint             ubo_vp_buf[GL_UBO_RING_COUNT];
    GLsync             ubo_vp_fence[GL_UBO_RING_COUNT];
    u8*                ubo_vp_map[GL_UBO_RING_COUNT];
    u32                ubo_vp_idx;
    GLuint             ubo_fp_buf[GL_FPU_RING_COUNT];
    GLsync             ubo_fp_fence[GL_FPU_RING_COUNT];
    u8*                ubo_fp_map[GL_FPU_RING_COUNT];
    u32                ubo_fp_idx;
    u8*                vbo_map;
    GLsync             vbo_fence[2];
    u32                vbo_half;
    GLuint             ubo_alpha_buf;
    float              alpha_ubo_cpu[4];
    int                alpha_ubo_valid;
    GLuint             last_ubo_buf;
    GLuint             blit_src_fbo;
    GLuint             blit_dst_fbo;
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
    u32                vp_ubo_max_c;
    u32                vp_ubo_cpu_c;
    size_t             ubo_ring_pos;
    u32                fp_ubo_cpu[RSX_FP_MAX_INLINE_CONSTANTS][4];
    u32                fp_ubo_cnt;
    int                fp_ubo_valid;
    size_t             ubo_fp_pos;
    size_t             ubo_align;
    u32                cur_rt_w;
    u32                cur_rt_h;
    int                cur_rt_is_disp;
    u32                last_rt_target;
    u32                last_rt_offs[4];
    u32                last_rt_zeta;
    u32                last_rt_cw;
    u32                last_rt_ch;
    u32                last_rt_aa;
    u32                last_rt_sf_fmt;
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
    u32                last_min_vi;
    u32                last_vc_hit;
    u32                last_ec_hit;
    u32                last_base_vert;
    u32                last_was_static;
    u32                prof_s_prog;
    u32                prof_s_vbo;
    u32                prof_s_ubo;
    u32                prof_ubo_cnt;
    size_t             prof_ubo_bytes;
    u32                prof_ubo_wraps;
    u32                prof_ubo_orph;
    u32                prof_fpu_cnt;
    size_t             prof_fpu_bytes;
    u32                prof_fpu_wraps;
    u32                prof_s_use;
    u32                prof_s_buf;
    u32                prof_s_draw;
    u32                prof_prog_miss;
    u32                prof_p_vs;
    u32                prof_p_fs;
    u32                prof_p_lk;
    u32                prof_vc_hit;
    u32                prof_vc_miss;
    u32                prof_vc_sm;
    u32                prof_vc_span;
    u32                prof_vc_sp_sm;
    u32                prof_vc_sp_lg;
    u32                prof_ev_verts;
    u32                prof_ev_vc;
    u32                prof_ev_span;
    u32                prof_ev_fill;
    u32                prof_ev_attr;
    u64                prof_ev_t[8];
    u32                prof_ev_tc[8];
    u32                prof_ev_up;
    u32                prof_vc_p4;
    u32                prof_vc_new;
    u32                prof_vc_full;
    u32                prof_fe_hit;
    size_t             vbo_pos;
    size_t             ebo_pos;
    u32                prof_rt_binds;
    u32                prof_frames;
    int                gl_state_valid;
    int                last_blend_en;
    u32                last_blend_sf;
    u32                last_blend_df;
    u32                last_blend_eq;
    u32                last_blend_col;
    u32                last_blend_col2;
    u32                last_blend_fmt;
    int                last_depth_en;
    u32                last_depth_fn;
    int                last_depth_mk;
    u32                last_cmask;
    int                last_cull_en;
    u32                last_cull_mode;
    u32                last_front_face;
    int                last_stencil_en;
    u32                last_stencil_fn, last_stencil_ref, last_stencil_mask, last_stencil_wmask;
    u32                last_stencil_fail, last_stencil_zfail, last_stencil_zpass;
    int                last_two_sided;
    u32                last_bs_fn, last_bs_ref, last_bs_mask, last_bs_wmask;
    u32                last_bs_fail, last_bs_zfail, last_bs_zpass;
    int                last_poly_en;
    float              last_poly_scale, last_poly_bias;
    int                last_scissor_en;
    u32                last_sc_x, last_sc_y, last_sc_w, last_sc_h;
    int                last_sc_disp;
    GLuint             last_prog;
    GLuint             last_bound_tex[16];
    int                last_bound_cube[16];
    u32                frames_since_vc_reset;
    u32                cur_prim;
    u32                cur_rh;
    u32                cur_dis_ffff;
    u32                cur_oob;
    u32                cur_slow_mask;
    u32                cur_attr_mask;
    float              cur_a0_sample[4];
    float              cur_a0_min[4];
    float              cur_a0_max[4];
    int                cur_a0_valid;
} s_gl;

static inline int gl_f32_nan_or_inf(float f)
{
    u32 u;
    memcpy(&u, &f, 4);
    return (u & 0x7F800000u) == 0x7F800000u;
}

typedef struct {
    u32 off, sf_fmt, w, h, draws;
    GLenum int_fmt;
} GlDbgRtInfo;

typedef struct {
    u32 draw_idx, surf, sf_fmt, vp_start, fp_ea, bl_eq, bl_sf, bl_df, al_func, al_ref, cmask, texop, unnorm;
    u8 bl_en, al_en, is_fb, nu, has_u0_px;
    u64 vp_hash, fp_hash;
    size_t nv, ni;
    float p_before[3][4], p_after[3][4];
    float u0_px[4];
    struct {
        u32 u, tid, ea, dw, dh, sw, sh, fmt, ctrl1, addr, flt, op;
        u8 is_rt;
    } tex[16];
} GlDbgDispDraw;

static struct {
    int did_menu;
    int did_menu2;
    int did_3d;
    int did_late;
    int opened;
    u64 frame_id;
    u32 draws_3d;
    u32 draws_disp;
    GlDbgRtInfo rts[32];
    int nrts;
    GlDbgDispDraw disp[32];
    int ndisp;
    struct { u32 draw_idx; float px[4]; float blob_px[4]; } sky[48];
    int nsky;
    int blob_stage;
    u32 blob_win_lo;
    int blob_det_idx;
    float blob_prev[4];
    struct {
        u32 draw_idx, prim, nv, ni, vp_start, vp_branch, fp_ea, cmask, a0_off, bl_sf, bl_df, al_fn, al_ref;
        u32 vbase_off, vbase_idx, min_vi, base_vert, dp_en, dp_fn, dp_mk;
        u32 vao_b, ub0, ubs0, gpu_idx[24];
        u32 ppb, curp, p_vs, p_fs, exp_vs, exp_fs, va0_buf, va0_str, sciss_en;
        u32 ebo_b, dfbo_b, rfbo_b, va0_en, va0_sz, va0_ty, va0_norm, va0_div, va0_ptr, prim_rst, gl_err;
        GLint ub_blk_bind, ub0_sz;
        u32 gpu_v_mm, gpu_e_max, gpu_e_oob, tri_hits, gvc64_mm;
        u32 repro_ran, pa_ok, pa_cov_px, pa_pids_n, pb_ok, pb_hits, vs_src_len, vs_src_mm;
        float repro_px[4][2][4];
        float pa_480[4], pa_480_t2[4], pa_543[4], pa_box[4];
        int   pa_480_vi[3];
        float pa_vi_cpu[3][3][4];
        float pb_box[4], pb_w[2], pb_v0[5][4], pb_bad[5][4], pb_pid[3][5][4];
        int   pb_bad_vi;
        char  vs_sh_head[96];
        GLint vp4[4], sciss4[4];
        u8 bl_en, al_en, cu_en, was_static, vc_hit, ec_hit, vp_ubo_mismatch, gpu_vc_mm;
        float gpu_a0[8][4], gpu_vc[20][4], gvc_ps[4], gvc_po[4], gvc_32[3][4], sbox[4];
        u64 vp, fp;
        float old_px[4], new_px[4], a0s[4], vc18[4], vp_ps[4], vp_po[4];
        u32 vp_ucode_len;
        u8 vp_ucode[8192];
        u32 vp_max_c;
        u32 u0_ea, u0_w, u0_h, u0_fmt, u0_ctrl1, u0_addr, u0_flt;
        u8  u0_is_rt;
        struct { u8 valid; u32 u, ea, w, h, fmt, ctrl1; } utex[16];
        struct { u8 en, ty, sz; u32 str, off, freq; } va[8];
        float v_samp[8][3][4];
        float all_a0[80][4];
        float vc_dump[32][4];
        float vc64[64][4];
        float u0_grid[16][4];
    } blob[16];
    int nblob;
    struct { u32 draw_idx, prim, nv, ni, rh, df, oob, a0_off; u64 vp, fp; float a0s[4]; } anom[24];
    int nanoms;
} s_disp_dbg;

#define GL_MD_BUCKETS 128
#define GL_MD_VPS     48
#define GL_MD_ANOMS   24
#define GL_MD_PHITS   64

typedef struct {
    u64 vp_hash;
    u64 fp_hash;
    u32 fp_ea;
    u32 vp_start;
    u32 vp_branch;
    u32 surf0;
    u32 prim;
    u32 draws;
    u32 verts;
    u32 inds;
    u32 rh;
    u32 dis_ffff;
    u32 oob;
    u32 slow_mask;
    u32 attr_mask;
    u32 a0_off;
    u32 a0_str;
    u32 a0_sz;
    u32 a0_ty;
    u32 vbase_off;
    u32 vbase_idx;
    u32 cmask;
    u32 alpha_func;
    u32 alpha_ref;
    u32 depth_fn;
    u32 cull_face;
    u32 front_face;
    u8  blend_en;
    u8  alpha_en;
    u8  depth_en;
    u8  depth_mk;
    u8  cull_en;
    u8  anom;
    float vc18[4];
    float a0_sample[4];
    float a0_min[4];
    float a0_max[4];
} GlMdBucket;

typedef struct {
    u64 vp_hash;
    u32 vp_start;
    u32 vp_branch;
    u32 avail;
    u32 seq_draw;
    u8  ucode[8192];
    float vc_nz[24][4];
    int   vc_idx[24];
    int   vc_cnt;
} GlMdVpDump;

typedef struct {
    u32 draw_idx;
    u64 vp_hash;
    u64 fp_hash;
    u32 start;
    u32 prim;
    u32 nv;
    u32 ni;
    u32 a0_off;
    u32 attr_mask;
    u32 slow_mask;
    u32 rh;
    u32 dis_ffff;
    u32 oob;
    u32 anom_flags;
    float vc18[4];
    float a0_s[4];
    float a0_min[4];
    float a0_max[4];
} GlMdAnom;

typedef struct {
    u32 draw_idx;
    u32 px_mask;
    u64 vp_hash;
    u64 fp_hash;
    u32 fp_ea;
    u32 vp_start;
    u32 vp_branch;
    u32 prim;
    u32 nv;
    u32 ni;
    u32 cmask;
    u32 alpha_func;
    u32 alpha_ref;
    u8  blend_en;
    u8  alpha_en;
    u8  cull_en;
    u32 cull_face;
    u32 front_face;
    float old_px[5][4];
    float new_px[5][4];
    float vc18[4];
    float a0_s[4];
} GlMdProbeHit;

static const int kProbeXY[5][2] = {
    {160, 150}, {480, 150}, {720, 150}, {480, 260}, {560, 480}
};

static struct {
    int        active;
    u64        frame_id;
    u32        draws_3d;
    u32        probe_draws;
    int        probe_init;
    float      probe_prev[5][4];
    int        nph;
    GlMdProbeHit phits[GL_MD_PHITS];
    u32        total_rh;
    u32        total_dis_ffff;
    u32        total_oob;
    int        nb;
    GlMdBucket buckets[GL_MD_BUCKETS];
    int        nvp;
    GlMdVpDump vps[GL_MD_VPS];
    int        na;
    GlMdAnom   anoms[GL_MD_ANOMS];
} s_md;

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
    "layout(std140, binding=2) uniform FPAlpha {\n"
    "    vec4 u_alpha_ctrl;\n"
    "};\n"
    "bool rsx_alpha_fail(float a) {\n"
    "    if (u_alpha_ctrl.x < 0.5) return false;\n"
    "    int f = int(u_alpha_ctrl.y + 0.5);\n"
    "    float r = u_alpha_ctrl.z;\n"
    "    if (f == 0) return true;\n"
    "    if (f == 1) return !(a < r);\n"
    "    if (f == 2) return !(a == r);\n"
    "    if (f == 3) return !(a <= r);\n"
    "    if (f == 4) return !(a > r);\n"
    "    if (f == 5) return !(a != r);\n"
    "    if (f == 6) return !(a >= r);\n"
    "    return false;\n"
    "}\n"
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
    "    if (rsx_alpha_fail(col.a)) discard;\n"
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
        static int s_sep_err = 0;
        if (s_sep_err < 4) {
            s_sep_err++;
            char log[512];
            glGetProgramInfoLog(p, sizeof(log), NULL, log);
            fprintf(stderr, "[rsx_gl] separable link error: %s\n", log);
            fflush(stderr);
        }
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

static u64 gl_compute_vs_key(const rsx_state* st, u32* out_start_off, u32* out_prog_bytes)
{
    if (!st || st->vp_ucode_bytes < 16u) return 0;
    u32 start_off = st->transform_program_start * 16u;
    if (start_off >= st->vp_ucode_bytes) start_off = 0;
    u32 avail = st->vp_ucode_bytes - start_off;
    if (avail < 16u) return 0;

    /* Scan to D3.end so trailing stale microcode after END never perturbs keys
     * or wastes hash time, and verify the full active program with memcmp so
     * different programs sharing a prologue/tail can never collide. */
    const u8* uc = st->vp_ucode + start_off;
    u32 ni = rsx_vp_program_size_instrs(uc, avail);
    u32 plen = (ni > 0u && ni <= (avail >> 4)) ? (ni << 4) : (avail & ~15u);
    if (plen < 16u) plen = avail;
    if (plen > 16384u) plen = 16384u;
    if (out_start_off) *out_start_off = start_off;
    if (out_prog_bytes) *out_prog_bytes = plen;

    static u32 s_ls = 0xFFFFFFFFu, s_ll = 0, s_lb = 0;
    static u64 s_lhash = 0;
    static u8  s_lucode[16384];
    if (s_lhash && st->transform_program_start == s_ls && plen == s_ll &&
        st->transform_branch_bits == s_lb && memcmp(s_lucode, uc, plen) == 0) {
        return s_lhash;
    }

    u64 h = fnv1a_64(uc, plen, 14695981039346656037ull);
    h ^= ((u64)st->transform_program_start << 32) | st->transform_branch_bits;
    if (!h) h = 1;
    s_ls = st->transform_program_start;
    s_ll = plen;
    s_lb = st->transform_branch_bits;
    memcpy(s_lucode, uc, plen);
    s_lhash = h;
    return h;
}

static GLuint gl_get_vs(const rsx_state* st, u64* out_hash, GLuint* out_sep, u32* out_max_c)
{
    if (out_sep) *out_sep = 0;
    if (out_max_c) *out_max_c = 512u;
    u32 start_off = 0, plen = 0;
    u64 h = gl_compute_vs_key(st, &start_off, &plen);
    if (!h) return 0;
    if (out_hash) *out_hash = h;

    static u64 s_last_h = 0;
    static u32 s_last_slot = 0, s_last_max_c = 512u;
    static GLuint s_last_vs = 0, s_last_vs_sep = 0;
    if (s_last_vs && h == s_last_h &&
        s_gl.vs_cache[s_last_slot].hash == h &&
        s_gl.vs_cache[s_last_slot].shader == s_last_vs &&
        !s_gl.vs_cache[s_last_slot].failed) {
        if (out_sep) *out_sep = s_last_vs_sep;
        if (out_max_c) *out_max_c = s_last_max_c;
        return s_last_vs;
    }

    u32 mask = GL_SH_CACHE_SIZE - 1u;
    u32 start = (u32)(h ^ (h >> 32)) & mask;
    GlShaderCacheEntry* empty = NULL;
    for (u32 k = 0; k < GL_SH_CACHE_SIZE; k++) {
        u32 slot = (start + k) & mask;
        GlShaderCacheEntry* e = &s_gl.vs_cache[slot];
        if (!e->shader && !e->failed) {
            empty = e;
            break;
        }
        if (e->hash == h) {
            GLuint ret = e->failed ? 0 : e->shader;
            if (ret) {
                u32 mc = e->vp_max_c ? (u32)e->vp_max_c : 512u;
                s_last_h = h; s_last_slot = slot; s_last_vs = ret;
                s_last_vs_sep = e->sep_prog; s_last_max_c = mc;
                if (out_sep) *out_sep = e->sep_prog;
                if (out_max_c) *out_max_c = mc;
            }
            return ret;
        }
    }
    if (!empty) empty = &s_gl.vs_cache[start];
    if (empty->sep_prog) { glDeleteProgram(empty->sep_prog); empty->sep_prog = 0; }
    if (empty->shader) { glDeleteShader(empty->shader); empty->shader = 0; }
    empty->hash = h;
    empty->vp_max_c = 512u;
    empty->failed = 0;

    char* glsl = rsx_vp_hlsl_to_glsl430(st->vp_ucode + start_off, plen,
                                        st->transform_program_start, st->transform_branch_bits);
    if (!glsl) { empty->failed = 1; return 0; }
    u32 vp_max_c = 512u;
    const char* ctag = strstr(glsl, "vec4 vp_c[");
    if (ctag) {
        unsigned parsed = 0;
        if (sscanf(ctag + 10, "%u", &parsed) == 1 && parsed >= 1u && parsed <= 512u) {
            vp_max_c = (u32)parsed;
        }
    }
    GLuint vs = compile_shader(GL_VERTEX_SHADER, glsl, "NV40-VP");
    free(glsl);
    if (!vs) { empty->failed = 1; return 0; }

    empty->shader = vs;
    empty->sep_prog = gl_make_separable(vs);
    empty->vp_max_c = (u16)vp_max_c;
    s_last_h = h; s_last_slot = (u32)(empty - s_gl.vs_cache);
    s_last_vs = vs; s_last_vs_sep = empty->sep_prog; s_last_max_c = vp_max_c;
    if (out_sep) *out_sep = empty->sep_prog;
    if (out_max_c) *out_max_c = vp_max_c;
    static int s_vp_ok = 0;
    if (s_vp_ok < 16) {
        s_vp_ok++;
        fprintf(stderr, "[rsx_gl] NV40 VP compiled OK #%d (hash=0x%016llX bytes=%u start=%u)\n",
                s_vp_ok, (unsigned long long)h, plen, st->transform_program_start);
        fflush(stderr);
    }
    return vs;
}

typedef struct {
    u32 tex_reads;
    u32 unnorm_mask;
    u32 cube_mask;
    u32 shadow_mask;
    u32 texop_mask;
    u8  shadow_funcs[16];
    u32 dim[16][2];
    u32 texel_ops[16];
} GlFpTexState;

static void gl_collect_fp_tex_state(u32 tex_reads, GlFpTexState* out)
{
    memset(out, 0, sizeof(*out));
    out->tex_reads = tex_reads;
    for (int u = 0; u < 16; u++) {
        if (!((tex_reads >> u) & 1u)) continue;
        const GlTexSlot* s = &s_gl.tex[u];
        if (!s->valid) continue;
        if (s->is_cube) out->cube_mask |= (1u << u);
        if ((s->fmt & 0x40u) && s->w && s->h) {
            out->unnorm_mask |= (1u << u);
            out->dim[u][0] = s->w;
            out->dim[u][1] = s->h;
        }
        const u32 base = s->fmt & 0x9Fu;
        if (!s->is_cube && base >= 0x90u && base <= 0x93u) {
            const u32 zf = (s->addr >> 28) & 0xFu;
            if (zf >= 1u && zf <= 7u) {
                out->shadow_mask |= (1u << u);
                out->shadow_funcs[u] = (u8)zf;
            }
        }
        int can_gamma = 0, can_expand = 0, wide = 0;
        switch (base) {
        case 0x81: case 0x82: case 0x83: case 0x84: case 0x85: case 0x86: case 0x87:
        case 0x88: case 0x8B: case 0x8D: case 0x8E: case 0x8F: case 0x97: case 0x9D: case 0x9E:
            can_gamma = can_expand = 1; break;
        case 0x90: case 0x91: case 0x92: case 0x93: case 0x98:
            can_expand = 1; break;
        case 0x94: case 0x95:
            can_expand = 1; wide = 1; break;
        default: break;
        }
        const u32 gamma = can_gamma ? ((s->addr >> 20) & 0xFu) : 0u;
        u32 expand = 0u;
        if (can_expand && ((s->addr >> 12) & 0xFu) == 1u) {
            const u32 r = (s->ctrl1 & 0xFFFFu) ? (s->ctrl1 & 0xFFFFu) : 0xAAE4u;
            const u32 op_r = (r >> 10) & 3u, op_g = (r >> 12) & 3u, op_b = (r >> 14) & 3u, op_a = (r >> 8) & 3u;
            expand = (op_r == 2u ? 1u : 0u) | (op_g == 2u ? 2u : 0u) | (op_b == 2u ? 4u : 0u) | (op_a == 2u ? 8u : 0u);
            expand &= ~gamma;
        }
        if (gamma || expand) {
            out->texel_ops[u] = gamma | (expand << 4) | (wide ? 0x100u : 0u);
            out->texop_mask |= (1u << u);
        }
    }
}

static int gl_fp_fast_match(const GlFpFastEntry* e, u32 fp_ea, u32 ctrl_key, u64 fp_head, GlFpTexState* ts)
{
    if (!e->valid || e->fp_ea != fp_ea || e->ctrl != ctrl_key || e->head != fp_head) return 0;
    gl_collect_fp_tex_state(e->tex_reads, ts);
    if (ts->unnorm_mask != e->unnorm_mask || ts->cube_mask != e->cube_mask ||
        ts->shadow_mask != e->shadow_mask || ts->texop_mask != e->texop_mask)
        return 0;
    if (e->unnorm_mask && memcmp(ts->dim, e->dim, sizeof(e->dim)) != 0) return 0;
    if (e->shadow_mask && memcmp(ts->shadow_funcs, e->shadow_funcs, sizeof(e->shadow_funcs)) != 0) return 0;
    if (e->texop_mask && memcmp(ts->texel_ops, e->texel_ops, sizeof(e->texel_ops)) != 0) return 0;
    return 1;
}

static void gl_fp_fast_store(u32 fslot_base, u32 fp_ea, u32 ctrl_key, u64 fp_head,
                             const GlFpTexState* ts, u64 hash, GLuint shader, GLuint sep_prog, u16 fp_const_count)
{
    static u32 s_rr = 0;
    GlFpFastEntry* dst = NULL;
    for (u32 k = 0; k < 4u; k++) {
        GlFpFastEntry* e = &s_gl.fp_fast[(fslot_base + k) & (GL_FP_FAST_SIZE - 1u)];
        if (!e->valid || (e->fp_ea == fp_ea && e->ctrl == ctrl_key && e->head == fp_head &&
                          e->unnorm_mask == ts->unnorm_mask && e->cube_mask == ts->cube_mask &&
                          e->shadow_mask == ts->shadow_mask && e->texop_mask == ts->texop_mask)) {
            dst = e;
            break;
        }
    }
    if (!dst) dst = &s_gl.fp_fast[(fslot_base + (s_rr++ & 3u)) & (GL_FP_FAST_SIZE - 1u)];
    dst->fp_ea       = fp_ea;
    dst->ctrl        = ctrl_key;
    dst->tex_reads   = ts->tex_reads;
    dst->unnorm_mask = ts->unnorm_mask;
    dst->cube_mask   = ts->cube_mask;
    dst->shadow_mask = ts->shadow_mask;
    dst->texop_mask  = ts->texop_mask;
    memcpy(dst->shadow_funcs, ts->shadow_funcs, sizeof(ts->shadow_funcs));
    memcpy(dst->dim, ts->dim, sizeof(ts->dim));
    memcpy(dst->texel_ops, ts->texel_ops, sizeof(ts->texel_ops));
    dst->head           = fp_head;
    dst->hash           = hash;
    dst->shader         = shader;
    dst->sep_prog       = sep_prog;
    dst->fp_const_count = fp_const_count;
    dst->valid          = 1;
}

static u64 gl_compute_fs_struct_hash(const u8* ucode, u32 ctrl_key, const GlFpTexState* ts)
{
    rsx_fp_constant_block fc_tmp;
    u64 h = 0;
    if (rsx_fp_scan(ucode, 16384u, &fc_tmp, &h, NULL) < 0) return 0;
    h ^= 0x3250464E9E3779B9ull;
    h ^= ((u64)ctrl_key << 48) ^ ((u64)ts->unnorm_mask << 32) ^ ((u64)ts->cube_mask << 16) ^
         (u64)ts->shadow_mask ^ ((u64)ts->texop_mask << 24);
    if (ts->unnorm_mask) h = fnv1a_64(ts->dim, sizeof(ts->dim), h);
    if (ts->shadow_mask) h = fnv1a_64(ts->shadow_funcs, sizeof(ts->shadow_funcs), h);
    if (ts->texop_mask)  h = fnv1a_64(ts->texel_ops, sizeof(ts->texel_ops), h);
    if (h == 0) h = 1;
    return h;
}

static GLuint gl_get_fs(const rsx_state* st, u64* out_hash, GLuint* out_sep, u32* out_fp_consts)
{
    if (out_sep) *out_sep = 0;
    if (out_fp_consts) *out_fp_consts = 0;
    *out_hash = 0;
    if (!st || !st->shader_program || !vm_base) return 0;

    const u32 fp_off = st->shader_program & ~3u;
    const u32 fp_loc = st->shader_program & 3u;
    const u32 fp_ea  = cellGcmResolveLocated(fp_loc == 1u, fp_off);
    if (fp_ea == 0xFFFFFFFFu || fp_ea >= 0x5C000000u) return 0;

    u64 fp_head = 0;
    memcpy(&fp_head, vm_base + fp_ea, 8);
    const u32 ctrl_key = st->shader_control & 0x40u;
    const u32 fslot_base = (fp_ea ^ (fp_ea >> 6)) & (GL_FP_FAST_SIZE - 1u);
    GlFpTexState ts;
    for (u32 k = 0; k < 4u; k++) {
        const GlFpFastEntry* fe = &s_gl.fp_fast[(fslot_base + k) & (GL_FP_FAST_SIZE - 1u)];
        if (gl_fp_fast_match(fe, fp_ea, ctrl_key, fp_head, &ts)) {
            *out_hash = fe->hash;
            if (out_sep) *out_sep = fe->sep_prog;
            if (out_fp_consts) *out_fp_consts = fe->fp_const_count;
            return fe->shader;
        }
    }

    const u8* ucode = vm_base + fp_ea;
    const u32 fp_bytes = rsx_fp_program_size(ucode, 16384u);
    if (fp_bytes < 16) return 0;
    const u32 tex_reads = rsx_fp_texture_mask(ucode, fp_bytes);
    gl_collect_fp_tex_state(tex_reads, &ts);

    u64 h = gl_compute_fs_struct_hash(ucode, ctrl_key, &ts);
    if (!h) return 0;
    if (out_hash) *out_hash = h;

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
            gl_fp_fast_store(fslot_base, fp_ea, ctrl_key, fp_head, &ts, sh ? h : 0, sh, e->sep_prog, e->fp_const_count);
            if (out_sep) *out_sep = e->sep_prog;
            if (out_fp_consts) *out_fp_consts = e->fp_const_count;
            return sh;
        }
    }
    if (!empty) empty = &s_gl.fs_cache[start];
    if (empty->sep_prog) { glDeleteProgram(empty->sep_prog); empty->sep_prog = 0; }
    if (empty->shader) { glDeleteShader(empty->shader); empty->shader = 0; }
    empty->hash = h;
    empty->fp_const_count = 0;
    empty->failed = 0;

    char* glsl = rsx_fp_hlsl_to_glsl430_ex(ucode, fp_bytes, st->shader_control,
                                           ts.unnorm_mask, ts.dim, ts.cube_mask,
                                           ts.shadow_mask, ts.shadow_funcs, ts.texel_ops);
    if (!glsl) { empty->failed = 1; *out_hash = 0; return 0; }
    u32 fp_const_cnt = 0;
    const char* fptag = strstr(glsl, "vec4 fp_constants[");
    if (fptag) {
        unsigned parsed = 0;
        if (sscanf(fptag + 18, "%u", &parsed) == 1 && parsed <= RSX_FP_MAX_INLINE_CONSTANTS) {
            fp_const_cnt = (u32)parsed;
        }
    }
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
    empty->sep_prog = gl_make_separable(fs);
    empty->fp_const_count = (u16)fp_const_cnt;
    gl_fp_fast_store(fslot_base, fp_ea, ctrl_key, fp_head, &ts, h, fs, empty->sep_prog, (u16)fp_const_cnt);
    if (out_sep) *out_sep = empty->sep_prog;
    if (out_fp_consts) *out_fp_consts = fp_const_cnt;
    static int s_fp_ok = 0;
    if (s_fp_ok < 16) {
        s_fp_ok++;
        fprintf(stderr, "[rsx_gl] NV40 FP compiled OK #%d (hash=0x%016llX bytes=%u ctrl=0x%X un=0x%X cu=0x%X sh=0x%X op=0x%X k=%u)\n",
                s_fp_ok, (unsigned long long)h, fp_bytes, st->shader_control,
                ts.unnorm_mask, ts.cube_mask, ts.shadow_mask, ts.texop_mask, (unsigned)fp_const_cnt);
        fflush(stderr);
    }
    return fs;
}

static u64 gl_peek_vs_hash(const rsx_state* st)
{
    return gl_compute_vs_key(st, NULL, NULL);
}

static u64 gl_peek_fs_hash(const rsx_state* st, u32* out_fp_ea, u32* out_ctrl, u32* out_fslot, GlFpTexState* out_ts)
{
    if (!st || !st->shader_program || !vm_base) return 0;
    const u32 fp_off = st->shader_program & ~3u;
    const u32 fp_loc = st->shader_program & 3u;
    const u32 fp_ea  = cellGcmResolveLocated(fp_loc == 1u, fp_off);
    if (fp_ea == 0xFFFFFFFFu || fp_ea >= 0x5C000000u) return 0;
    u64 fp_head = 0;
    memcpy(&fp_head, vm_base + fp_ea, 8);
    const u32 ctrl_key = st->shader_control & 0x40u;
    const u32 fslot_base = (fp_ea ^ (fp_ea >> 6)) & (GL_FP_FAST_SIZE - 1u);
    if (out_fp_ea) *out_fp_ea = fp_ea;
    if (out_ctrl)  *out_ctrl  = ctrl_key;
    if (out_fslot) *out_fslot = fslot_base;
    GlFpTexState ts_local;
    GlFpTexState* ts = out_ts ? out_ts : &ts_local;
    for (u32 k = 0; k < 4u; k++) {
        const GlFpFastEntry* fe = &s_gl.fp_fast[(fslot_base + k) & (GL_FP_FAST_SIZE - 1u)];
        if (gl_fp_fast_match(fe, fp_ea, ctrl_key, fp_head, ts)) {
            return fe->hash;
        }
    }
    const u8* ucode = vm_base + fp_ea;
    const u32 tex_reads = rsx_fp_texture_mask(ucode, 16384u);
    gl_collect_fp_tex_state(tex_reads, ts);
    return gl_compute_fs_struct_hash(ucode, ctrl_key, ts);
}

typedef struct {
    u32 magic;
    u32 version;
    u32 format;
    u32 length;
} GlProgBinHeader;
#define GL_PROG_BIN_MAGIC   0x52435343u
#define GL_PROG_BIN_VERSION 4u

static GlProgCacheEntry* gl_get_program(const rsx_state* st)
{
    u64 vp_hash = gl_peek_vs_hash(st);
    if (!vp_hash) return NULL;

    u32 fp_ea = 0, fp_ctrl = 0, fslot = 0;
    GlFpTexState fp_ts;
    memset(&fp_ts, 0, sizeof(fp_ts));
    u64 fp_hash = gl_peek_fs_hash(st, &fp_ea, &fp_ctrl, &fslot, &fp_ts);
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
    if (vp_hash == 0x6054B504DDCC4A1Bull && vm_base && fp_ea && fp_ea < 0x5C000000u) {
        static int s_dfp_cnt = 0;
        if (s_dfp_cnt < 4) {
            s_dfp_cnt++;
            const u32* w = (const u32*)(vm_base + fp_ea);
            u32 nb = rsx_fp_program_size(vm_base + fp_ea, 16384u);
            fprintf(stderr, "[DYN-FP #%d] ea=0x%X bytes=%u fp=0x%llX ctrl=0x%X unnorm=0x%X cube=0x%X sh=0x%X w0..15=%08X %08X %08X %08X | %08X %08X %08X %08X | %08X %08X %08X %08X | %08X %08X %08X %08X\n",
                    s_dfp_cnt, fp_ea, nb, (unsigned long long)fp_hash, fp_ctrl, fp_ts.unnorm_mask, fp_ts.cube_mask, fp_ts.shadow_mask,
                    w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7],
                    w[8], w[9], w[10], w[11], w[12], w[13], w[14], w[15]);
            fflush(stderr);
        }
    }
    empty->vp_hash        = vp_hash;
    empty->fp_hash        = fp_hash;
    empty->vs_sep         = 0;
    empty->fs_sep         = 0;
    empty->vp_max_c       = 512u;
    empty->fp_const_count = 0;
    empty->is_real_fp     = is_real_fp;
    empty->failed         = 0;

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
        u32 vp_max_c = 512u, fp_const_cnt = 0;
        u32 tp0 = SDL_GetTicks();
        GLuint vs = gl_get_vs(st, &vh2, &vs_sep, &vp_max_c);
        u32 tp1 = SDL_GetTicks();
        s_gl.prof_p_vs += (tp1 - tp0);
        if (!vs) { empty->failed = 1; return NULL; }
        empty->vp_max_c = (u16)vp_max_c;
        GLuint fs = gl_get_fs(st, &fh2, &fs_sep, &fp_const_cnt);
        u32 tp2 = SDL_GetTicks();
        s_gl.prof_p_fs += (tp2 - tp1);
        if (!fs) { fs = s_gl.fs_3d; fs_sep = 0; fp_const_cnt = 0; }
        empty->fp_const_count = (u16)fp_const_cnt;
        if (is_real_fp && vs_sep && fs_sep && s_gl.pipeline) {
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
        if (fp_ea && vm_base && fp_ea < 0x5C000000u) {
            u64 fph = 0;
            memcpy(&fph, vm_base + fp_ea, 8);
            gl_fp_fast_store(fslot, fp_ea, fp_ctrl, fph, &fp_ts, fp_hash, 0, 0, 0);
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

static GLenum rsx_rt_int_fmt(u32 sf_fmt)
{
    switch (sf_fmt & 0x1Fu) {
    case 11u: return GL_RGBA16F;
    case 12u: return GL_RGBA32F;
    case 13u: return GL_R32F;
    default:  return GL_RGBA8;
    }
}

static GlFboEntry* gl_get_rt_color_ex(u32 loc, u32 off, u32 w, u32 h, u32 pitch, u32 aa, GLenum int_fmt, int blit_only)
{
    if (!w || !h || w > 2048 || h > 2048) return NULL;
    s_gl.tex_clock++;
    GlFboEntry* empty = NULL;
    GlFboEntry* lru = NULL;
    for (int i = 0; i < GL_FBO_CACHE_SIZE; i++) {
        GlFboEntry* e = &s_gl.fbo_cache[i];
        if (e->valid && e->loc == loc && e->offset == off && e->w == w && e->h == h && e->int_fmt == int_fmt) {
            e->aa = aa;
            if (!blit_only) e->blit_only = 0;
            e->last_use = s_gl.tex_clock;
            return e;
        }
        if (!empty && !e->valid) empty = e;
        if (e->valid && (!lru || (e->blit_only && !lru->blit_only) ||
                         (e->blit_only == lru->blit_only && e->last_use < lru->last_use))) {
            lru = e;
        }
    }
    if (!empty) empty = lru ? lru : &s_gl.fbo_cache[(off ^ (w << 4) ^ h) % GL_FBO_CACHE_SIZE];

    if (empty->valid) {
        if (empty->color_tex) glDeleteTextures(1, &empty->color_tex);
        empty->color_tex = 0;
        empty->valid = 0;
    }

    glGenTextures(1, &empty->color_tex);
    glBindTexture(GL_TEXTURE_2D, empty->color_tex);
    {
        const GLenum px_fmt  = (int_fmt == GL_R32F) ? GL_RED : GL_RGBA;
        const GLenum px_type = (int_fmt == GL_RGBA8) ? GL_UNSIGNED_BYTE : GL_FLOAT;
        glTexImage2D(GL_TEXTURE_2D, 0, (GLint)int_fmt, (GLsizei)w, (GLsizei)h, 0, px_fmt, px_type, NULL);
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    empty->loc       = loc;
    empty->offset    = off;
    empty->ea        = cellGcmResolveLocated(loc == 0u ? 1 : 0, off);
    empty->w         = w;
    empty->h         = h;
    empty->aa        = aa;
    empty->byte_end  = off + h * (pitch ? pitch : w * 4u);
    empty->blit_only = blit_only;
    empty->int_fmt   = int_fmt;
    empty->last_use  = s_gl.tex_clock;
    empty->valid     = 1;
    if (!blit_only) {
        fprintf(stderr, "[rsx_gl] Created RT color off=0x%08X ea=0x%08X (%ux%u fmt=0x%X)\n", off, empty->ea, w, h, (u32)int_fmt);
        fflush(stderr);
    }
    return empty;
}

static GlFboEntry* gl_get_rt_color(u32 off, u32 w, u32 h)
{
    return gl_get_rt_color_ex(0u, off, w, h, w * 4u, 0u, GL_RGBA8, 0);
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
    u32 aa = (st->surface_format >> 12) & 0xFu;
    u32 sf_fmt = st->surface_format & 0x1Fu;

    if (s_gl.last_rt_valid &&
        s_gl.last_rt_target == st->color_target &&
        s_gl.last_rt_zeta   == st->surface_zeta_offset &&
        s_gl.last_rt_cw     == cw &&
        s_gl.last_rt_ch     == ch &&
        s_gl.last_rt_aa     == aa &&
        s_gl.last_rt_sf_fmt == sf_fmt &&
        memcmp(s_gl.last_rt_offs, st->surface_color_offset, sizeof(s_gl.last_rt_offs)) == 0) {
        goto set_vp;
    }
    s_gl.prof_rt_binds++;
    s_gl.last_rt_target = st->color_target;
    s_gl.last_rt_zeta   = st->surface_zeta_offset;
    s_gl.last_rt_cw     = cw;
    s_gl.last_rt_ch     = ch;
    s_gl.last_rt_aa     = aa;
    s_gl.last_rt_sf_fmt = sf_fmt;
    memcpy(s_gl.last_rt_offs, st->surface_color_offset, sizeof(s_gl.last_rt_offs));
    s_gl.last_rt_valid  = 1;

    u32 rt_offs[4] = {0, 0, 0, 0};
    u32 rt_pitches[4] = {0, 0, 0, 0};
    int num_rt = 0;
    switch (st->color_target) {
    case CELL_GCM_SURFACE_TARGET_NONE:
        num_rt = 0;
        break;
    case CELL_GCM_SURFACE_TARGET_1:
        rt_offs[0] = st->surface_color_offset[1];
        rt_pitches[0] = st->surface_color_pitch[1];
        num_rt = 1;
        break;
    case CELL_GCM_SURFACE_TARGET_MRT1:
        rt_offs[0] = st->surface_color_offset[0]; rt_pitches[0] = st->surface_color_pitch[0];
        rt_offs[1] = st->surface_color_offset[1]; rt_pitches[1] = st->surface_color_pitch[1];
        num_rt = 2;
        break;
    case CELL_GCM_SURFACE_TARGET_MRT2:
        rt_offs[0] = st->surface_color_offset[0]; rt_pitches[0] = st->surface_color_pitch[0];
        rt_offs[1] = st->surface_color_offset[1]; rt_pitches[1] = st->surface_color_pitch[1];
        rt_offs[2] = st->surface_color_offset[2]; rt_pitches[2] = st->surface_color_pitch[2];
        num_rt = 3;
        break;
    case CELL_GCM_SURFACE_TARGET_MRT3:
        rt_offs[0] = st->surface_color_offset[0]; rt_pitches[0] = st->surface_color_pitch[0];
        rt_offs[1] = st->surface_color_offset[1]; rt_pitches[1] = st->surface_color_pitch[1];
        rt_offs[2] = st->surface_color_offset[2]; rt_pitches[2] = st->surface_color_pitch[2];
        rt_offs[3] = st->surface_color_offset[3]; rt_pitches[3] = st->surface_color_pitch[3];
        num_rt = 4;
        break;
    case CELL_GCM_SURFACE_TARGET_0:
    default:
        rt_offs[0] = st->surface_color_offset[0];
        rt_pitches[0] = st->surface_color_pitch[0];
        num_rt = 1;
        break;
    }

    if (num_rt == 1 && gl_is_display_buffer(rt_offs[0])) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        s_gl.cur_rt_w = s_gl.width;
        s_gl.cur_rt_h = s_gl.height;
        s_gl.cur_rt_is_disp = 1;
    } else {
        if (!s_gl.mrt_fbo) glGenFramebuffers(1, &s_gl.mrt_fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, s_gl.mrt_fbo);
        s_gl.cur_rt_is_disp = 0;

        const GLenum rt_int_fmt = rsx_rt_int_fmt(sf_fmt);
        GLenum draw_bufs[4] = { GL_NONE, GL_NONE, GL_NONE, GL_NONE };
        for (int i = 0; i < 4; i++) {
            if (i < num_rt) {
                GlFboEntry* c = gl_get_rt_color_ex(0u, rt_offs[i], cw, ch, rt_pitches[i], aa, rt_int_fmt, 0);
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
        GLint vy = s_gl.cur_rt_is_disp
                 ? ((GLint)s_gl.cur_rt_h - (GLint)(st->viewport_y + st->viewport_h))
                 : (GLint)st->viewport_y;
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

static void gl_apply_scissor(const rsx_state* st)
{
    int sc_en = 0;
    u32 sx = st ? st->scissor_x : 0u;
    u32 sy = st ? st->scissor_y : 0u;
    u32 sw = st ? st->scissor_w : 4096u;
    u32 sh = st ? st->scissor_h : 4096u;
    if (st && (sx > 0u || sy > 0u || sw < s_gl.cur_rt_w || sh < s_gl.cur_rt_h) && sw <= 4096u && sh <= 4096u) {
        sc_en = 1;
    }
    if (!s_gl.gl_state_valid || sc_en != s_gl.last_scissor_en ||
        (sc_en && (sx != s_gl.last_sc_x || sy != s_gl.last_sc_y || sw != s_gl.last_sc_w ||
                   sh != s_gl.last_sc_h || s_gl.cur_rt_is_disp != s_gl.last_sc_disp))) {
        if (sc_en) {
            u32 eff_h = sh;
            if (s_gl.cur_rt_is_disp && sy + eff_h > s_gl.cur_rt_h) {
                eff_h = (s_gl.cur_rt_h > sy) ? (s_gl.cur_rt_h - sy) : 0u;
            }
            GLint gy = s_gl.cur_rt_is_disp
                     ? ((GLint)s_gl.cur_rt_h - (GLint)(sy + eff_h))
                     : (GLint)sy;
            if (gy < 0) gy = 0;
            glEnable(GL_SCISSOR_TEST);
            glScissor((GLint)sx, gy, (GLsizei)sw, (GLsizei)eff_h);
        } else {
            glDisable(GL_SCISSOR_TEST);
        }
        s_gl.last_scissor_en = sc_en;
        s_gl.last_sc_x = sx; s_gl.last_sc_y = sy; s_gl.last_sc_w = sw; s_gl.last_sc_h = sh;
        s_gl.last_sc_disp = s_gl.cur_rt_is_disp;
    }
}

static void gl_clear(void* ud, u32 flags, u32 color, float depth, u8 stencil)
{
    (void)ud;
    if (!s_gl.inited) return;
    if (s_gl.state) gl_bind_current_rt(s_gl.state);
    gl_apply_scissor(s_gl.state);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glStencilMask(0xFFu);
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

int rsx_gl_nv3089_blit(u32 src_loc, u32 src_off, u32 src_pitch, u32 sw, u32 sh,
                       u32 dst_loc, u32 dst_off, u32 dst_pitch, u32 w, u32 h)
{
    if (!s_gl.inited || !src_pitch || !dst_pitch || !sw || !sh || !w || !h) return 0;
    if (dst_loc == 0u && gl_is_display_buffer(dst_off)) return 0;

    GlFboEntry* src_fbo = NULL;
    u32 gx = 0, gy = 0, kx = 1, ky = 1;
    for (int i = 0; i < GL_FBO_CACHE_SIZE; i++) {
        GlFboEntry* e = &s_gl.fbo_cache[i];
        if (!e->valid || e->loc != src_loc || src_off < e->offset) continue;
        const u32 kx_t = (e->aa >= 3u) ? 2u : 1u;
        const u32 ky_t = (e->aa >= 4u) ? 2u : 1u;
        const u32 d = src_off - e->offset;
        const u32 x = (d % src_pitch) / 4u / kx_t;
        const u32 y = d / src_pitch / ky_t;
        if (x + (sw + kx_t - 1u) / kx_t > e->w || y + (sh + ky_t - 1u) / ky_t > e->h) continue;
        if (src_fbo && src_fbo->offset > e->offset) continue;
        src_fbo = e;
        gx = x; gy = y; kx = kx_t; ky = ky_t;
    }
    if (!src_fbo) return 0;
    if (dst_loc == src_loc && dst_off == src_fbo->offset) return 0;

    const u32 d_end = dst_off + h * dst_pitch;
    for (int i = 0; i < GL_FBO_CACHE_SIZE; i++) {
        GlFboEntry* e = &s_gl.fbo_cache[i];
        if (!e->valid || !e->blit_only || e == src_fbo || e->loc != dst_loc) continue;
        if (e->offset == dst_off && e->w == w && e->h == h) continue;
        if (e->offset >= d_end || e->byte_end <= dst_off) continue;
        if (e->color_tex) glDeleteTextures(1, &e->color_tex);
        e->color_tex = 0;
        e->valid = 0;
    }

    GlFboEntry* dst_fbo = gl_get_rt_color_ex(dst_loc, dst_off, w, h, dst_pitch, 0u, src_fbo->int_fmt, 1);
    if (!dst_fbo || dst_fbo == src_fbo) return 0;

    if (!s_gl.blit_src_fbo) glGenFramebuffers(1, &s_gl.blit_src_fbo);
    if (!s_gl.blit_dst_fbo) glGenFramebuffers(1, &s_gl.blit_dst_fbo);

    if (s_gl.last_scissor_en) glDisable(GL_SCISSOR_TEST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_gl.blit_src_fbo);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, src_fbo->color_tex, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_gl.blit_dst_fbo);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dst_fbo->color_tex, 0);

    const u32 sw_r = (sw + kx - 1u) / kx;
    const u32 sh_r = (sh + ky - 1u) / ky;
    glBlitFramebuffer((GLint)gx, (GLint)gy, (GLint)(gx + sw_r), (GLint)(gy + sh_r),
                      0, 0, (GLint)w, (GLint)h, GL_COLOR_BUFFER_BIT, GL_LINEAR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    src_fbo->last_use = s_gl.tex_clock;
    dst_fbo->last_use = s_gl.tex_clock;
    s_gl.last_rt_valid = 0;
    s_gl.gl_state_valid = 0;
    return 1;
}

static GLint rsx_remap_sel_to_gl(u8 s)
{
    switch (s) {
    case 0: return GL_RED;
    case 1: return GL_GREEN;
    case 2: return GL_BLUE;
    case 3: return GL_ALPHA;
    case RSX_REMAP_ZERO: return GL_ZERO;
    case RSX_REMAP_ONE:  return GL_ONE;
    default: return GL_ALPHA;
    }
}

static void rsx_apply_tex_swizzle(GLenum target, u32 control1, u32 rsx_fmt)
{
    u8 remap[4];
    rsx_texture_component_remap(control1, rsx_fmt, remap);
    GLint swiz[4] = {
        rsx_remap_sel_to_gl(remap[1]), /* R */
        rsx_remap_sel_to_gl(remap[2]), /* G */
        rsx_remap_sel_to_gl(remap[3]), /* B */
        rsx_remap_sel_to_gl(remap[0]), /* A */
    };
    glTexParameteriv(target, GL_TEXTURE_SWIZZLE_RGBA, swiz);
}

static GLint rsx_wrap_to_gl(u32 w)
{
    switch (w & 0xFu) {
    case 1: return GL_REPEAT;
    case 2: return GL_MIRRORED_REPEAT;
    default: return GL_CLAMP_TO_EDGE;
    }
}

static GlFboEntry* gl_find_fbo_hit(u32 ea, u32 w, u32 h)
{
    GlFboEntry* fbo_hit = NULL;
    for (int i = 0; i < GL_FBO_CACHE_SIZE; i++) {
        GlFboEntry* e = &s_gl.fbo_cache[i];
        if (!e->valid || e->ea != ea || (e->loc == 0u && gl_is_display_buffer(e->offset))) continue;
        if (e->w == w && e->h == h) return e;
        if (!fbo_hit) fbo_hit = e;
    }
    return fbo_hit;
}

static GlDepthEntry* gl_find_depth_hit(u32 ea, u32 w, u32 h)
{
    GlDepthEntry* depth_hit = NULL;
    for (int i = 0; i < GL_DEPTH_CACHE_SIZE; i++) {
        GlDepthEntry* e = &s_gl.depth_cache[i];
        if (!e->valid || e->ea != ea) continue;
        if (e->w == w && e->h == h) return e;
        if (!depth_hit) depth_hit = e;
    }
    return depth_hit;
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
    const u32 base_fmt = fmt & 0x9Fu;
    const int is_cube = (((tex->format >> 2) & 1u) != 0 && w == h) ? 1 : 0;
    const u32 pitch = tex->control3 & 0xFFFFFu;
    const u32 mip_levels = (tex->format >> 16) & 0xFFu;
    const int is_depth_tex = (base_fmt >= 0x90u && base_fmt <= 0x93u);
    const int is_dxt = (base_fmt >= 0x86u && base_fmt <= 0x88u);

    /* Zero-copy RTT / depth bind: depth textures must check depth_cache first
     * (ToD shadows share the exact offset with an unused R5G6B5 color target). */
    if (is_depth_tex && !is_cube) {
        GlDepthEntry* depth_hit = gl_find_depth_hit(ea, w, h);
        if (depth_hit) {
            slot->tex_id = depth_hit->depth_tex;
            slot->ea     = ea;
            slot->w      = (depth_hit->w > w) ? depth_hit->w : w;
            slot->h      = (depth_hit->h > h) ? depth_hit->h : h;
            slot->fmt    = fmt;
            slot->pitch  = 0;
            slot->ctrl1  = tex->control1;
            slot->addr   = tex->address;
            slot->ctrl3  = tex->control3;
            slot->filter = tex->filter;
            slot->is_rt  = 1;
            slot->is_cube = 0;
            slot->valid  = 1;
            return;
        }
    } else if (!is_cube && !is_dxt) {
        GlFboEntry* fbo_hit = gl_find_fbo_hit(ea, w, h);
        if (fbo_hit) {
            fbo_hit->last_use = s_gl.tex_clock;
            slot->tex_id = fbo_hit->color_tex;
            slot->ea     = ea;
            slot->w      = (fbo_hit->w > w) ? fbo_hit->w : w;
            slot->h      = (fbo_hit->h > h) ? fbo_hit->h : h;
            slot->fmt    = fmt;
            slot->pitch  = 0;
            slot->ctrl1  = tex->control1;
            slot->addr   = tex->address;
            slot->ctrl3  = tex->control3;
            slot->filter = tex->filter;
            slot->is_rt  = 1;
            slot->is_cube = 0;
            slot->valid  = 1;
            return;
        }
        GlDepthEntry* depth_hit = gl_find_depth_hit(ea, w, h);
        if (depth_hit) {
            slot->tex_id = depth_hit->depth_tex;
            slot->ea     = ea;
            slot->w      = (depth_hit->w > w) ? depth_hit->w : w;
            slot->h      = (depth_hit->h > h) ? depth_hit->h : h;
            slot->fmt    = fmt;
            slot->pitch  = 0;
            slot->ctrl1  = tex->control1;
            slot->addr   = tex->address;
            slot->ctrl3  = tex->control3;
            slot->filter = tex->filter;
            slot->is_rt  = 1;
            slot->is_cube = 0;
            slot->valid  = 1;
            return;
        }
    }

    rsx_tex_layout tl;
    rsx_texture_layout_pitched(fmt, w, h, pitch, &tl);

    const int is_dynamic_yuv = (!is_cube && !tl.compressed && tl.bytes_per_texel == 1 &&
                                !tl.swizzled && tl.row_bytes == w &&
                                ea >= 0x20000000u && ea < 0x30000000u);

    const u32 h0 = ((ea >> 4) ^ (w << 12) ^ (h << 2) ^ (fmt * 2654435761u) ^ ((u32)is_cube << 20)) & (GL_TEX_CACHE_SIZE - 1u);
    GlTexCacheEntry* entry = NULL;
    GlTexCacheEntry* lru   = &s_gl.tex_cache[h0];
    int hit = 0;
    for (u32 p = 0; p < 16u; p++) {
        GlTexCacheEntry* e = &s_gl.tex_cache[(h0 + p) & (GL_TEX_CACHE_SIZE - 1u)];
        if (e->valid && e->ea == ea && e->w == w && e->h == h && e->fmt == fmt &&
            e->ctrl3 == tex->control3 && e->is_cube == is_cube) {
            entry = e;
            hit = 1;
            break;
        }
        if (!e->valid && !entry) entry = e;
        if (e->last_use < lru->last_use) lru = e;
    }
    if (!entry) entry = lru;

    const GLenum target = is_cube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
    s_gl.tex_clock++;
    if (hit && !is_dynamic_yuv) {
        entry->last_use = s_gl.tex_clock;
        if (entry->ctrl1 != tex->control1 || (entry->addr & 0xFFFFu) != (tex->address & 0xFFFFu)) {
            glActiveTexture(GL_TEXTURE0 + unit);
            glBindTexture(target, entry->tex_id);
            s_gl.last_bound_tex[unit] = entry->tex_id;
            s_gl.last_bound_cube[unit] = is_cube;
            if (entry->ctrl1 != tex->control1) {
                rsx_apply_tex_swizzle(target, tex->control1, fmt);
                entry->ctrl1 = tex->control1;
            }
            if ((entry->addr & 0xFFFFu) != (tex->address & 0xFFFFu)) {
                glTexParameteri(target, GL_TEXTURE_WRAP_S, rsx_wrap_to_gl(tex->address));
                glTexParameteri(target, GL_TEXTURE_WRAP_T, rsx_wrap_to_gl(tex->address >> 8));
                entry->addr = tex->address;
            }
        }
        slot->tex_id = entry->tex_id;
        slot->ea = ea; slot->w = w; slot->h = h;
        slot->fmt = fmt; slot->pitch = tl.row_bytes;
        slot->ctrl1 = tex->control1; slot->addr = tex->address; slot->ctrl3 = tex->control3;
        slot->filter = tex->filter; slot->is_rt = 0;
        slot->is_cube = is_cube;
        slot->valid = 1;
        return;
    }

    const u32 faces = is_cube ? 6u : 1u;
    const u32 face_stride = is_cube ? rsx_texture_cube_face_stride(fmt, w, h, mip_levels, pitch) : tl.face_bytes;
    const u64 need_bytes = (u64)(faces - 1u) * (u64)face_stride + (u64)tl.face_bytes;
    if (ea >= 0x5C000000u || (u64)ea + need_bytes > 0x5C000000ull) {
        slot->valid = 0;
        return;
    }
    if (!entry->tex_id || entry->is_cube != is_cube) {
        if (entry->tex_id) glDeleteTextures(1, &entry->tex_id);
        glGenTextures(1, &entry->tex_id);
    }
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(target, entry->tex_id);
    s_gl.last_bound_tex[unit] = entry->tex_id;
    s_gl.last_bound_cube[unit] = is_cube;

    if (hit && is_dynamic_yuv) {
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)w, (GLsizei)h,
                        GL_RED, GL_UNSIGNED_BYTE, vm_base + ea);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        entry->last_use = s_gl.tex_clock;
        if (entry->ctrl1 != tex->control1) {
            rsx_apply_tex_swizzle(GL_TEXTURE_2D, tex->control1, fmt);
            entry->ctrl1 = tex->control1;
        }
        if ((entry->addr & 0xFFFFu) != (tex->address & 0xFFFFu)) {
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, rsx_wrap_to_gl(tex->address));
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, rsx_wrap_to_gl(tex->address >> 8));
            entry->addr = tex->address;
        }
        slot->tex_id = entry->tex_id;
        slot->ea = ea; slot->w = w; slot->h = h;
        slot->fmt = fmt; slot->pitch = tl.row_bytes;
        slot->ctrl1 = tex->control1; slot->addr = tex->address; slot->ctrl3 = tex->control3;
        slot->filter = tex->filter; slot->is_rt = 0;
        slot->is_cube = 0;
        slot->valid = 1;
        return;
    }

    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(target, GL_TEXTURE_WRAP_S, is_cube ? GL_CLAMP_TO_EDGE : rsx_wrap_to_gl(tex->address));
    glTexParameteri(target, GL_TEXTURE_WRAP_T, is_cube ? GL_CLAMP_TO_EDGE : rsx_wrap_to_gl(tex->address >> 8));
    if (is_cube) glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    rsx_apply_tex_swizzle(target, tex->control1, fmt);

    u32 t0 = SDL_GetTicks();
    if (tl.compressed) {
        GLenum gl_fmt = 0;
        if (tl.fmt == RSX_TEXFMT_BC1)      gl_fmt = 0x83F1;
        else if (tl.fmt == RSX_TEXFMT_BC2) gl_fmt = 0x83F2;
        else if (tl.fmt == RSX_TEXFMT_BC3) gl_fmt = 0x83F3;
        else {
            slot->valid = 0;
            return;
        }
        for (u32 f = 0; f < faces; f++) {
            const GLenum face_target = is_cube ? (GL_TEXTURE_CUBE_MAP_POSITIVE_X + f) : GL_TEXTURE_2D;
            glCompressedTexImage2D(face_target, 0, gl_fmt, (GLsizei)w, (GLsizei)h, 0,
                                   (GLsizei)tl.face_bytes, vm_base + ea + (size_t)f * face_stride);
        }
    } else {
        GLenum int_fmt = GL_RGBA8, gl_fmt = GL_RGBA, gl_type = GL_UNSIGNED_BYTE;
        switch (tl.fmt) {
        case RSX_TEXFMT_R8:               int_fmt = GL_R8;      gl_fmt = GL_RED;  gl_type = GL_UNSIGNED_BYTE;  break;
        case RSX_TEXFMT_R8G8:             int_fmt = GL_RG8;     gl_fmt = GL_RG;   gl_type = GL_UNSIGNED_BYTE;  break;
        case RSX_TEXFMT_R8G8B8A8:         int_fmt = GL_RGBA8;   gl_fmt = GL_RGBA; gl_type = GL_UNSIGNED_BYTE;  break;
        case RSX_TEXFMT_R16:              int_fmt = GL_R16;     gl_fmt = GL_RED;  gl_type = GL_UNSIGNED_SHORT; break;
        case RSX_TEXFMT_R16G16:           int_fmt = GL_RG16;    gl_fmt = GL_RG;   gl_type = GL_UNSIGNED_SHORT; break;
        case RSX_TEXFMT_R16G16F:          int_fmt = GL_RG16F;   gl_fmt = GL_RG;   gl_type = GL_HALF_FLOAT;     break;
        case RSX_TEXFMT_R16G16B16A16F:    int_fmt = GL_RGBA16F; gl_fmt = GL_RGBA; gl_type = GL_HALF_FLOAT;     break;
        case RSX_TEXFMT_R32F:             int_fmt = GL_R32F;    gl_fmt = GL_RED;  gl_type = GL_FLOAT;          break;
        case RSX_TEXFMT_R32G32B32A32F:    int_fmt = GL_RGBA32F; gl_fmt = GL_RGBA; gl_type = GL_FLOAT;          break;
        default: break;
        }
        const int direct_linear = ((tl.fmt == RSX_TEXFMT_R8 || tl.fmt == RSX_TEXFMT_R8G8) &&
                                   !tl.swizzled && tl.row_bytes == tl.dst_row_bytes);
        u8* dst_buf = direct_linear ? NULL : (u8*)malloc((size_t)tl.dst_row_bytes * h);
        if (!direct_linear && !dst_buf) { slot->valid = 0; return; }
        const int argb_rgba = rsx_texture_argb_is_rgba();
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        for (u32 f = 0; f < faces; f++) {
            const GLenum face_target = is_cube ? (GL_TEXTURE_CUBE_MAP_POSITIVE_X + f) : GL_TEXTURE_2D;
            const u8* fsrc = vm_base + ea + (size_t)f * face_stride;
            const void* pix = fsrc;
            if (!direct_linear) {
                rsx_texture_decode(dst_buf, tl.dst_row_bytes, fsrc, w, h, &tl, argb_rgba);
                pix = dst_buf;
            }
            glTexImage2D(face_target, 0, (GLint)int_fmt, (GLsizei)w, (GLsizei)h, 0, gl_fmt, gl_type, pix);
        }
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        free(dst_buf);
    }
    s_gl.prof_tex_uploads++;
    s_gl.prof_tex_ms += (SDL_GetTicks() - t0);

    entry->ea = ea; entry->w = w; entry->h = h;
    entry->fmt = fmt; entry->ctrl1 = tex->control1; entry->addr = tex->address;
    entry->ctrl3 = tex->control3; entry->is_cube = is_cube;
    entry->last_use = s_gl.tex_clock;
    entry->valid = 1;

    slot->tex_id = entry->tex_id;
    slot->ea = ea; slot->w = w; slot->h = h;
    slot->fmt = fmt; slot->pitch = tl.row_bytes;
    slot->ctrl1 = tex->control1; slot->addr = tex->address; slot->ctrl3 = tex->control3;
    slot->filter = tex->filter; slot->is_rt = 0;
    slot->is_cube = is_cube;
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

static GLenum rsx_blend_eq(u32 eq)
{
    switch (eq & 0xFFFFu) {
    case 0x8006u: return GL_FUNC_ADD;
    case 0x8007u: return GL_MIN;
    case 0x8008u: return GL_MAX;
    case 0x800Au: return GL_FUNC_SUBTRACT;
    case 0x800Bu: return GL_FUNC_REVERSE_SUBTRACT;
    default:      return GL_FUNC_ADD;
    }
}

static GLenum rsx_depth_func(u32 f)
{
    if (f >= 0x0200u && f <= 0x0207u) return (GLenum)f;
    return GL_LEQUAL;
}

static GLenum rsx_stencil_op(u32 op)
{
    switch (op & 0xFFFFu) {
    case 0x0000u: return GL_ZERO;
    case 0x1E00u: return GL_KEEP;
    case 0x1E01u: return GL_REPLACE;
    case 0x1E02u: return GL_INCR;
    case 0x1E03u: return GL_DECR;
    case 0x150Au: return GL_INVERT;
    case 0x8507u: return GL_INCR_WRAP;
    case 0x8508u: return GL_DECR_WRAP;
    default:      return GL_KEEP;
    }
}

static void rsx_apply_blend_color(const rsx_state* st)
{
    const u32 c = st->blend_color;
    const u32 c2 = st->blend_color2;
    if ((st->surface_format & 0x1Fu) == 11u) {
        const u16 h[4] = { (u16)c, (u16)(c >> 16), (u16)c2, (u16)(c2 >> 16) };
        float bc[4];
        for (int k = 0; k < 4; k++) {
            const u32 e = (h[k] >> 10) & 0x1Fu, m = h[k] & 0x3FFu;
            float v = (e == 0u) ? ((float)m / 16777216.0f)
                                : ((e == 31u) ? 65504.0f : ldexpf(1.0f + (float)m / 1024.0f, (int)e - 15));
            bc[k] = (h[k] & 0x8000u) ? -v : v;
        }
        glBlendColor(bc[0], bc[1], bc[2], bc[3]);
    } else {
        glBlendColor(((c >> 16) & 0xFFu) / 255.0f,
                     ((c >> 8)  & 0xFFu) / 255.0f,
                     ( c        & 0xFFu) / 255.0f,
                     ((c >> 24) & 0xFFu) / 255.0f);
    }
}

static void gl_apply_pipeline_state(const rsx_state* st)
{
    gl_bind_current_rt(st);
    gl_apply_scissor(st);

    int bl_en = st->blend_enable ? 1 : 0;
    int dp_en = st->depth_test_enable ? 1 : 0;
    int dp_mk = (dp_en && st->depth_mask) ? 1 : 0;
    u32 dp_fn = st->depth_func;
    u32 cmask = st->color_mask;
    u32 eq_val = st->blend_equation ? st->blend_equation : 0x80068006u;
    u32 sf_fmt = st->surface_format & 0x1Fu;

    int cu_en = st->cull_face_enable ? 1 : 0;
    GLenum cu_mode = (st->cull_face == 0x0404u) ? GL_FRONT :
                     (st->cull_face == 0x0408u) ? GL_FRONT_AND_BACK : GL_BACK;
    int is_ccw = (st->front_face == 0x0901u);
    if (!gl_is_display_buffer(st->surface_color_offset[0])) is_ccw = !is_ccw;
    GLenum cu_front = is_ccw ? GL_CCW : GL_CW;

    int st_en = st->stencil_test_enable ? 1 : 0;
    int st_2s = st->two_sided_stencil ? 1 : 0;
    u32 b_fn    = st_2s ? st->back_stencil_func       : st->stencil_func;
    u32 b_ref   = st_2s ? st->back_stencil_ref        : st->stencil_ref;
    u32 b_mask  = st_2s ? st->back_stencil_mask       : st->stencil_mask;
    u32 b_wmask = st_2s ? st->back_stencil_write_mask : st->stencil_write_mask;
    u32 b_fail  = st_2s ? st->back_stencil_op_fail    : st->stencil_op_fail;
    u32 b_zfail = st_2s ? st->back_stencil_op_zfail   : st->stencil_op_zfail;
    u32 b_zpass = st_2s ? st->back_stencil_op_zpass   : st->stencil_op_zpass;

    int po_en = st->poly_offset_fill ? 1 : 0;
    float po_sc = st->poly_offset_scale, po_bi = st->poly_offset_bias;

    if (!s_gl.gl_state_valid) {
        if (bl_en) {
            glEnable(GL_BLEND);
            GLenum sr = rsx_blend_factor(st->blend_sfactor & 0xFFFFu, GL_SRC_ALPHA);
            GLenum sa = rsx_blend_factor((st->blend_sfactor >> 16) & 0xFFFFu, sr);
            GLenum dr = rsx_blend_factor(st->blend_dfactor & 0xFFFFu, GL_ONE_MINUS_SRC_ALPHA);
            GLenum da = rsx_blend_factor((st->blend_dfactor >> 16) & 0xFFFFu, dr);
            glBlendFuncSeparate(sr, dr, sa, da);
            glBlendEquationSeparate(rsx_blend_eq(eq_val & 0xFFFFu),
                                    rsx_blend_eq((eq_val >> 16) & 0xFFFFu));
            rsx_apply_blend_color(st);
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
        if (st_en) {
            glEnable(GL_STENCIL_TEST);
            glStencilFuncSeparate(GL_FRONT, rsx_depth_func(st->stencil_func),
                                  (GLint)(st->stencil_ref & 0xFFu), st->stencil_mask & 0xFFu);
            glStencilFuncSeparate(GL_BACK, rsx_depth_func(b_fn),
                                  (GLint)(b_ref & 0xFFu), b_mask & 0xFFu);
            glStencilOpSeparate(GL_FRONT, rsx_stencil_op(st->stencil_op_fail),
                                rsx_stencil_op(st->stencil_op_zfail), rsx_stencil_op(st->stencil_op_zpass));
            glStencilOpSeparate(GL_BACK, rsx_stencil_op(b_fail),
                                rsx_stencil_op(b_zfail), rsx_stencil_op(b_zpass));
            glStencilMaskSeparate(GL_FRONT, st->stencil_write_mask & 0xFFu);
            glStencilMaskSeparate(GL_BACK, b_wmask & 0xFFu);
        } else {
            glDisable(GL_STENCIL_TEST);
            glStencilMask(0u);
        }
        if (po_en) {
            glEnable(GL_POLYGON_OFFSET_FILL);
            glPolygonOffset(po_sc, po_bi);
        } else {
            glDisable(GL_POLYGON_OFFSET_FILL);
        }
        s_gl.last_blend_en    = bl_en;
        s_gl.last_blend_sf    = st->blend_sfactor;
        s_gl.last_blend_df    = st->blend_dfactor;
        s_gl.last_blend_eq    = eq_val;
        s_gl.last_blend_col   = st->blend_color;
        s_gl.last_blend_col2  = st->blend_color2;
        s_gl.last_blend_fmt   = sf_fmt;
        s_gl.last_depth_en    = dp_en;
        s_gl.last_depth_fn    = dp_fn;
        s_gl.last_depth_mk    = dp_mk;
        s_gl.last_cmask       = cmask;
        s_gl.last_cull_en     = cu_en;
        s_gl.last_cull_mode   = (u32)cu_mode;
        s_gl.last_front_face  = (u32)cu_front;
        s_gl.last_stencil_en  = st_en;
        s_gl.last_two_sided   = st_2s;
        s_gl.last_stencil_fn  = st->stencil_func;
        s_gl.last_stencil_ref = st->stencil_ref;
        s_gl.last_stencil_mask = st->stencil_mask;
        s_gl.last_stencil_wmask = st->stencil_write_mask;
        s_gl.last_stencil_fail = st->stencil_op_fail;
        s_gl.last_stencil_zfail = st->stencil_op_zfail;
        s_gl.last_stencil_zpass = st->stencil_op_zpass;
        s_gl.last_bs_fn       = b_fn;
        s_gl.last_bs_ref      = b_ref;
        s_gl.last_bs_mask     = b_mask;
        s_gl.last_bs_wmask    = b_wmask;
        s_gl.last_bs_fail     = b_fail;
        s_gl.last_bs_zfail    = b_zfail;
        s_gl.last_bs_zpass    = b_zpass;
        s_gl.last_poly_en     = po_en;
        s_gl.last_poly_scale  = po_sc;
        s_gl.last_poly_bias   = po_bi;
        s_gl.gl_state_valid   = 1;
        return;
    }

    if (bl_en != s_gl.last_blend_en) {
        if (bl_en) glEnable(GL_BLEND);
        else       glDisable(GL_BLEND);
        s_gl.last_blend_en = bl_en;
    }
    if (bl_en) {
        if (st->blend_sfactor != s_gl.last_blend_sf || st->blend_dfactor != s_gl.last_blend_df) {
            GLenum sr = rsx_blend_factor(st->blend_sfactor & 0xFFFFu, GL_SRC_ALPHA);
            GLenum sa = rsx_blend_factor((st->blend_sfactor >> 16) & 0xFFFFu, sr);
            GLenum dr = rsx_blend_factor(st->blend_dfactor & 0xFFFFu, GL_ONE_MINUS_SRC_ALPHA);
            GLenum da = rsx_blend_factor((st->blend_dfactor >> 16) & 0xFFFFu, dr);
            glBlendFuncSeparate(sr, dr, sa, da);
            s_gl.last_blend_sf = st->blend_sfactor;
            s_gl.last_blend_df = st->blend_dfactor;
        }
        if (eq_val != s_gl.last_blend_eq) {
            glBlendEquationSeparate(rsx_blend_eq(eq_val & 0xFFFFu),
                                    rsx_blend_eq((eq_val >> 16) & 0xFFFFu));
            s_gl.last_blend_eq = eq_val;
        }
        if (st->blend_color != s_gl.last_blend_col || st->blend_color2 != s_gl.last_blend_col2 ||
            sf_fmt != s_gl.last_blend_fmt) {
            rsx_apply_blend_color(st);
            s_gl.last_blend_col  = st->blend_color;
            s_gl.last_blend_col2 = st->blend_color2;
            s_gl.last_blend_fmt  = sf_fmt;
        }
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
    if (st_en != s_gl.last_stencil_en) {
        if (st_en) glEnable(GL_STENCIL_TEST);
        else { glDisable(GL_STENCIL_TEST); glStencilMask(0u); }
        s_gl.last_stencil_en = st_en;
    }
    if (st_en) {
        if (st->stencil_func != s_gl.last_stencil_fn || st->stencil_ref != s_gl.last_stencil_ref ||
            st->stencil_mask != s_gl.last_stencil_mask) {
            glStencilFuncSeparate(GL_FRONT, rsx_depth_func(st->stencil_func),
                                  (GLint)(st->stencil_ref & 0xFFu), st->stencil_mask & 0xFFu);
            s_gl.last_stencil_fn = st->stencil_func;
            s_gl.last_stencil_ref = st->stencil_ref;
            s_gl.last_stencil_mask = st->stencil_mask;
        }
        if (b_fn != s_gl.last_bs_fn || b_ref != s_gl.last_bs_ref || b_mask != s_gl.last_bs_mask ||
            st_2s != s_gl.last_two_sided) {
            glStencilFuncSeparate(GL_BACK, rsx_depth_func(b_fn),
                                  (GLint)(b_ref & 0xFFu), b_mask & 0xFFu);
            s_gl.last_bs_fn = b_fn; s_gl.last_bs_ref = b_ref; s_gl.last_bs_mask = b_mask;
        }
        if (st->stencil_op_fail != s_gl.last_stencil_fail ||
            st->stencil_op_zfail != s_gl.last_stencil_zfail ||
            st->stencil_op_zpass != s_gl.last_stencil_zpass) {
            glStencilOpSeparate(GL_FRONT, rsx_stencil_op(st->stencil_op_fail),
                                rsx_stencil_op(st->stencil_op_zfail), rsx_stencil_op(st->stencil_op_zpass));
            s_gl.last_stencil_fail = st->stencil_op_fail;
            s_gl.last_stencil_zfail = st->stencil_op_zfail;
            s_gl.last_stencil_zpass = st->stencil_op_zpass;
        }
        if (b_fail != s_gl.last_bs_fail || b_zfail != s_gl.last_bs_zfail ||
            b_zpass != s_gl.last_bs_zpass || st_2s != s_gl.last_two_sided) {
            glStencilOpSeparate(GL_BACK, rsx_stencil_op(b_fail),
                                rsx_stencil_op(b_zfail), rsx_stencil_op(b_zpass));
            s_gl.last_bs_fail = b_fail; s_gl.last_bs_zfail = b_zfail; s_gl.last_bs_zpass = b_zpass;
        }
        if (st->stencil_write_mask != s_gl.last_stencil_wmask) {
            glStencilMaskSeparate(GL_FRONT, st->stencil_write_mask & 0xFFu);
            s_gl.last_stencil_wmask = st->stencil_write_mask;
        }
        if (b_wmask != s_gl.last_bs_wmask || st_2s != s_gl.last_two_sided) {
            glStencilMaskSeparate(GL_BACK, b_wmask & 0xFFu);
            s_gl.last_bs_wmask = b_wmask;
        }
        s_gl.last_two_sided = st_2s;
    }
    if (po_en != s_gl.last_poly_en) {
        if (po_en) glEnable(GL_POLYGON_OFFSET_FILL);
        else       glDisable(GL_POLYGON_OFFSET_FILL);
        s_gl.last_poly_en = po_en;
    }
    if (po_en && (po_sc != s_gl.last_poly_scale || po_bi != s_gl.last_poly_bias)) {
        glPolygonOffset(po_sc, po_bi);
        s_gl.last_poly_scale = po_sc;
        s_gl.last_poly_bias  = po_bi;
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
    for (int a = 0; a < 16; a++) {
        const rsx_vertex_attrib* va = &st->vertex_attribs[a];
        if (!va->enabled) continue;
        if (va->stride > 0 && va->frequency <= 1 && va->type >= 1 && va->type <= 7) {
            int is_main = (va->offset & 0x80000000u) != 0;
            u32 off0 = (va->offset & 0x7FFFFFFFu) + st->vertex_data_base_offset + min_ei * va->stride;
            u32 off1 = (va->offset & 0x7FFFFFFFu) + st->vertex_data_base_offset + max_ei * va->stride;
            u32 ea0 = cellGcmResolveLocated(!is_main, off0);
            u32 ea1 = cellGcmResolveLocated(!is_main, off1);
            if (ea0 >= 0x50600000u && ea0 < 0x58000000u) {
                static int s_oob_va_log = 0;
                if (s_oob_va_log < 10) {
                    s_oob_va_log++;
                    u32 m20 = (off0 >= 0x10000000u && off0 < 0x30000000u) ? vm_read32(off0) : 0xDEADu;
                    fprintf(stderr, "[OOB-VA] a=%d type=%u size=%u str=%u va_off=0x%X base_off=0x%X min_ei=%u off0=0x%X ea0=0x%X (at_off0=0x%X)\n",
                            a, va->type, va->size, va->stride, va->offset, st->vertex_data_base_offset, min_ei, off0, ea0, m20);
                    fflush(stderr);
                }
                continue;
            }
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

static float s_f16_lut[65536];

static void gl_init_f16_lut(void)
{
    static int s_inited = 0;
    if (s_inited) return;
    for (u32 h = 0; h < 65536u; h++) {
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
        memcpy(&s_f16_lut[h], &out, 4);
    }
    s_inited = 1;
}

static inline float gl_rd_half_be(const u8* p)
{
    u16 h;
    memcpy(&h, p, 2);
    return s_f16_lut[__builtin_bswap16(h)];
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

static void gl_emit_verts_span(const rsx_state* st, const GlAttrFetchCtx* ctx,
                               u32 min_idx, u32 span, GlFullVert* out_buf)
{
    u32 t_f0 = SDL_GetTicks();
    for (u32 i = 0; i < span; i++) {
        memcpy(out_buf[i].a, st->vertex_data4f, sizeof(out_buf[0].a));
    }
    u32 t_f1 = SDL_GetTicks();
    s_gl.prof_ev_fill += (t_f1 - t_f0);
    u32 m = ctx->fast_mask;
    while (m) {
        const int a = __builtin_ctz(m);
        m &= m - 1u;
        const u64 ta0 = SDL_GetPerformanceCounter();
        const u8* p = ctx->base[a];
        const size_t str = (size_t)ctx->stride[a];
        const u32 n = ctx->size[a];
        float* dst = &out_buf[0].a[a][0];
        switch (ctx->type[a]) {
        case 2:
            if (n == 3u) {
                for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                    u32 v0, v1, v2;
                    memcpy(&v0, p, 4); memcpy(&v1, p + 4, 4); memcpy(&v2, p + 8, 4);
                    v0 = __builtin_bswap32(v0); v1 = __builtin_bswap32(v1); v2 = __builtin_bswap32(v2);
                    memcpy(dst, &v0, 4); memcpy(dst + 1, &v1, 4); memcpy(dst + 2, &v2, 4);
                }
            } else if (n == 4u) {
                for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                    u32 v0, v1, v2, v3;
                    memcpy(&v0, p, 4); memcpy(&v1, p + 4, 4); memcpy(&v2, p + 8, 4); memcpy(&v3, p + 12, 4);
                    v0 = __builtin_bswap32(v0); v1 = __builtin_bswap32(v1);
                    v2 = __builtin_bswap32(v2); v3 = __builtin_bswap32(v3);
                    memcpy(dst, &v0, 4); memcpy(dst + 1, &v1, 4); memcpy(dst + 2, &v2, 4); memcpy(dst + 3, &v3, 4);
                }
            } else if (n == 2u) {
                for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                    u32 v0, v1;
                    memcpy(&v0, p, 4); memcpy(&v1, p + 4, 4);
                    v0 = __builtin_bswap32(v0); v1 = __builtin_bswap32(v1);
                    memcpy(dst, &v0, 4); memcpy(dst + 1, &v1, 4);
                }
            } else {
                for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                    dst[0] = gl_rd_bef(p);
                }
            }
            break;
        case 3:
            if (n == 2u) {
                for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                    u16 h0, h1; memcpy(&h0, p, 2); memcpy(&h1, p + 2, 2);
                    h0 = __builtin_bswap16(h0); h1 = __builtin_bswap16(h1);
#ifdef __aarch64__
                    __fp16 f0, f1; memcpy(&f0, &h0, 2); memcpy(&f1, &h1, 2);
                    dst[0] = (float)f0; dst[1] = (float)f1;
#else
                    dst[0] = s_f16_lut[h0]; dst[1] = s_f16_lut[h1];
#endif
                }
            } else if (n == 4u) {
                for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                    u16 h0, h1, h2, h3;
                    memcpy(&h0, p, 2); memcpy(&h1, p + 2, 2); memcpy(&h2, p + 4, 2); memcpy(&h3, p + 6, 2);
                    h0 = __builtin_bswap16(h0); h1 = __builtin_bswap16(h1);
                    h2 = __builtin_bswap16(h2); h3 = __builtin_bswap16(h3);
#ifdef __aarch64__
                    __fp16 f0, f1, f2, f3;
                    memcpy(&f0, &h0, 2); memcpy(&f1, &h1, 2); memcpy(&f2, &h2, 2); memcpy(&f3, &h3, 2);
                    dst[0] = (float)f0; dst[1] = (float)f1; dst[2] = (float)f2; dst[3] = (float)f3;
#else
                    dst[0] = s_f16_lut[h0]; dst[1] = s_f16_lut[h1]; dst[2] = s_f16_lut[h2]; dst[3] = s_f16_lut[h3];
#endif
                }
            } else if (n == 3u) {
                for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                    u16 h0, h1, h2;
                    memcpy(&h0, p, 2); memcpy(&h1, p + 2, 2); memcpy(&h2, p + 4, 2);
                    h0 = __builtin_bswap16(h0); h1 = __builtin_bswap16(h1); h2 = __builtin_bswap16(h2);
#ifdef __aarch64__
                    __fp16 f0, f1, f2;
                    memcpy(&f0, &h0, 2); memcpy(&f1, &h1, 2); memcpy(&f2, &h2, 2);
                    dst[0] = (float)f0; dst[1] = (float)f1; dst[2] = (float)f2;
#else
                    dst[0] = s_f16_lut[h0]; dst[1] = s_f16_lut[h1]; dst[2] = s_f16_lut[h2];
#endif
                }
            } else {
                for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                    for (u32 k = 0; k < n; k++) dst[k] = gl_rd_half_be(p + k * 2u);
                }
            }
            break;
        case 6:
            for (u32 i = 0; i < span; i++, p += str, dst += 64) {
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
            }
            break;
        case 4:
            if (n == 4u) {
                for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                    dst[0] = (float)p[0] * (1.0f / 255.0f);
                    dst[1] = (float)p[1] * (1.0f / 255.0f);
                    dst[2] = (float)p[2] * (1.0f / 255.0f);
                    dst[3] = (float)p[3] * (1.0f / 255.0f);
                }
            } else {
                for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                    for (u32 k = 0; k < n; k++) dst[k] = (float)p[k] * (1.0f / 255.0f);
                }
            }
            break;
        case 1:
            for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                for (u32 k = 0; k < n; k++) {
                    u16 raw; memcpy(&raw, p + k * 2u, 2);
                    dst[k] = (float)(s16)__builtin_bswap16(raw) * (1.0f / 32767.0f);
                }
            }
            break;
        case 5:
            for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                for (u32 k = 0; k < n; k++) {
                    u16 raw; memcpy(&raw, p + k * 2u, 2);
                    dst[k] = (float)(s16)__builtin_bswap16(raw);
                }
            }
            break;
        case 7: {
            static float s_u8_f[256];
            static int s_u8_init = 0;
            if (!s_u8_init) { for (int k = 0; k < 256; k++) s_u8_f[k] = (float)k; s_u8_init = 1; }
            if (n == 4u) {
                for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                    dst[0] = s_u8_f[p[0]]; dst[1] = s_u8_f[p[1]];
                    dst[2] = s_u8_f[p[2]]; dst[3] = s_u8_f[p[3]];
                }
            } else {
                for (u32 i = 0; i < span; i++, p += str, dst += 64) {
                    for (u32 k = 0; k < n; k++) dst[k] = s_u8_f[p[k]];
                }
            }
            break;
        }
        }
        const u32 tp = ctx->type[a] & 7u;
        const u64 dt_t = SDL_GetPerformanceCounter() - ta0;
        s_gl.prof_ev_t[tp] += dt_t;
        s_gl.prof_ev_tc[tp] += span;
        if (tp == 7u && dt_t > (SDL_GetPerformanceFrequency() / 2000u)) {
            static int s_t7_log = 0;
            if (s_t7_log < 10) {
                s_t7_log++;
                fprintf(stderr, "[T7-SLOW] a=%d n=%u str=%u span=%u ea=0x%X dt=%.2fms\n",
                        a, n, (u32)str, span, (u32)(p - vm_base),
                        (double)dt_t * 1000.0 / (double)SDL_GetPerformanceFrequency());
                fflush(stderr);
            }
        }
    }
    s_gl.prof_ev_attr += (SDL_GetTicks() - t_f1);
    if (ctx->slow_mask) {
        for (u32 i = 0; i < span; i++) {
            u32 sm = ctx->slow_mask;
            while (sm) {
                int a = __builtin_ctz(sm);
                sm &= sm - 1u;
                rsx_fetch_attrib(st, (u32)a, min_idx + i, out_buf[i].a[a]);
            }
        }
    }
}

static void gl_ubo_ring_upload(GLuint* bufs, GLsync* fences, u8* const* maps, u32 ring_cnt, size_t ring_cap,
                               u32* io_idx, size_t* io_pos, u32* io_wraps, u32* io_orphs,
                               GLuint binding, const void* data, size_t up_bytes)
{
    const size_t stride = ((up_bytes + s_gl.ubo_align - 1u) / s_gl.ubo_align) * s_gl.ubo_align;
    int wrapped = 0;
    if (*io_pos + stride > ring_cap) {
        u32 old_idx = *io_idx;
        if (fences[old_idx]) glDeleteSync(fences[old_idx]);
        fences[old_idx] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        *io_idx = (old_idx + 1u) % ring_cnt;
        *io_pos = 0;
        (*io_wraps)++;
        wrapped = 1;
    }
    GLuint ubuf = bufs[*io_idx];
    u8* dst_ptr = maps ? maps[*io_idx] : NULL;
    if (wrapped && fences[*io_idx]) {
        if (dst_ptr) {
            glClientWaitSync(fences[*io_idx], GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000ull);
            glDeleteSync(fences[*io_idx]);
            fences[*io_idx] = NULL;
        } else {
            if (s_gl.last_ubo_buf != ubuf) {
                glBindBuffer(GL_UNIFORM_BUFFER, ubuf);
                s_gl.last_ubo_buf = ubuf;
            }
            GLenum wr = glClientWaitSync(fences[*io_idx], 0, 0);
            glDeleteSync(fences[*io_idx]);
            fences[*io_idx] = NULL;
            if (wr == GL_TIMEOUT_EXPIRED) {
                glBufferData(GL_UNIFORM_BUFFER, (GLsizeiptr)ring_cap, NULL, GL_STREAM_DRAW);
                if (io_orphs) (*io_orphs)++;
            }
        }
    }
    if (dst_ptr) {
        memcpy(dst_ptr + *io_pos, data, up_bytes);
    } else {
        if (s_gl.last_ubo_buf != ubuf) {
            glBindBuffer(GL_UNIFORM_BUFFER, ubuf);
            s_gl.last_ubo_buf = ubuf;
        }
        glBufferSubData(GL_UNIFORM_BUFFER, (GLintptr)(*io_pos), (GLsizeiptr)up_bytes, data);
    }
    glBindBufferRange(GL_UNIFORM_BUFFER, binding, ubuf, (GLintptr)(*io_pos), (GLsizeiptr)up_bytes);
    *io_pos += stride;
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
    if ((s_gl.draw_count & 63u) == 0u) {
        static u32 s_hb_ms = 0;
        if (!s_hb_ms) s_hb_ms = ts0;
        if (ts0 - s_hb_ms >= 8000u) {
            fprintf(stderr, "[GL-HEARTBEAT] draws=%u verts=%u frame=%llu dt=%ums\n",
                    s_gl.prof_draws, s_gl.prof_verts, (unsigned long long)s_gl.frame_count, ts0 - s_hb_ms);
            fflush(stderr);
            s_hb_ms = ts0;
        }
    }

    gl_apply_pipeline_state(st);

    for (int u = 0; u < 16; u++) {
        GLuint tid = s_gl.tex[u].valid ? s_gl.tex[u].tex_id : 0u;
        int is_c   = s_gl.tex[u].valid ? s_gl.tex[u].is_cube : 0;
        if (s_gl.last_bound_tex[u] != tid || s_gl.last_bound_cube[u] != is_c) {
            glActiveTexture(GL_TEXTURE0 + u);
            glBindTexture(is_c ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D, tid);
            s_gl.last_bound_tex[u]  = tid;
            s_gl.last_bound_cube[u] = is_c;
        }
    }

    u32 miss0 = s_gl.prof_prog_miss;
    u32 ts1 = SDL_GetTicks();
    GlProgCacheEntry* prg = gl_get_program(st);
    u32 ts2 = SDL_GetTicks();
    s_gl.prof_s_prog += (ts2 - ts1);
    const int yuv_mode = (s_gl.tex[0].valid && s_gl.tex[1].valid && s_gl.tex[2].valid &&
                          s_gl.tex[0].w == s_gl.tex[1].w * 2u &&
                          s_gl.tex[0].h == s_gl.tex[1].h * 2u);

    {
        const u32 afn = (st->alpha_func >= 0x0200u && st->alpha_func <= 0x0207u) ? (st->alpha_func - 0x0200u) : 7u;
        const float ac[4] = {
            st->alpha_test_enable ? 1.0f : 0.0f,
            (float)afn,
            st->alpha_test_enable ? rsx_fp_alpha_ref(st->alpha_ref, st->surface_format & 0x1Fu) : 0.0f,
            0.0f
        };
        if (!s_gl.alpha_ubo_valid || memcmp(s_gl.alpha_ubo_cpu, ac, sizeof(ac)) != 0) {
            glBindBuffer(GL_UNIFORM_BUFFER, s_gl.ubo_alpha_buf);
            glBufferData(GL_UNIFORM_BUFFER, sizeof(ac), ac, GL_STREAM_DRAW);
            glBindBufferRange(GL_UNIFORM_BUFFER, 2, s_gl.ubo_alpha_buf, 0, sizeof(ac));
            s_gl.last_ubo_buf = s_gl.ubo_alpha_buf;
            memcpy(s_gl.alpha_ubo_cpu, ac, sizeof(ac));
            s_gl.alpha_ubo_valid = 1;
        }
    }

    u32 tu0 = SDL_GetTicks();
    u32 tu1 = tu0;
    if (prg) {
        const u32 need_c = (prg->vp_max_c >= 1u && prg->vp_max_c <= 512u) ? (u32)prg->vp_max_c : 512u;
        const float y_scale = gl_is_display_buffer(st->surface_color_offset[0]) ? 1.0f : -1.0f;
        const float z_scale = (st->viewport_scale[2] != 0.0f) ? (2.0f * st->viewport_scale[2]) : 1.0f;
        const float z_off   = (st->viewport_scale[2] != 0.0f) ? (2.0f * st->viewport_offset[2] - 1.0f) : 0.0f;
        const int consts_changed = (!s_gl.vp_ubo_valid || s_gl.vp_ubo_gen != st->vp_const_gen);
        const int pos_changed = (!s_gl.vp_ubo_valid ||
                                 s_gl.vp_ubo_cpu.vp_posscale[1] != y_scale ||
                                 s_gl.vp_ubo_cpu.vp_posscale[2] != z_scale ||
                                 s_gl.vp_ubo_cpu.vp_posoffset[2] != z_off);
        if (consts_changed || pos_changed || need_c > s_gl.vp_ubo_max_c) {
            if (consts_changed) {
                s_gl.vp_ubo_cpu_c = 0;
            }
            if (need_c > s_gl.vp_ubo_cpu_c) {
                memcpy(s_gl.vp_ubo_cpu.vp_c + s_gl.vp_ubo_cpu_c,
                       st->vertex_constants + s_gl.vp_ubo_cpu_c,
                       (size_t)(need_c - s_gl.vp_ubo_cpu_c) * sizeof(s_gl.vp_ubo_cpu.vp_c[0]));
                s_gl.vp_ubo_cpu_c = need_c;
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
            const size_t up_bytes = 32u + (size_t)need_c * 16u;
            gl_ubo_ring_upload(s_gl.ubo_vp_buf, s_gl.ubo_vp_fence, s_gl.ubo_vp_map, GL_UBO_RING_COUNT, GL_UBO_RING_SIZE,
                               &s_gl.ubo_vp_idx, &s_gl.ubo_ring_pos, &s_gl.prof_ubo_wraps, &s_gl.prof_ubo_orph,
                               0u, &s_gl.vp_ubo_cpu, up_bytes);
            s_gl.vp_ubo_valid = 1;
            s_gl.vp_ubo_gen   = st->vp_const_gen;
            s_gl.vp_ubo_max_c = need_c;
            s_gl.prof_ubo_cnt++;
            s_gl.prof_ubo_bytes += up_bytes;
        }
        if (prg->fp_const_count > 0 && st->shader_program && vm_base) {
            const u32 fp_ea = cellGcmResolveLocated((st->shader_program & 3u) == 1u, st->shader_program & ~3u);
            if (fp_ea < 0x5C000000u) {
                rsx_fp_constant_block fc;
                int got = rsx_fp_collect_constants(vm_base + fp_ea, 16384u, &fc);
                u32 need_fpc = (u32)prg->fp_const_count;
                if (need_fpc > RSX_FP_MAX_INLINE_CONSTANTS) need_fpc = RSX_FP_MAX_INLINE_CONSTANTS;
                if (got >= 0) {
                    if ((u32)got < need_fpc) {
                        memset(fc.values[got], 0, (size_t)(need_fpc - (u32)got) * sizeof(fc.values[0]));
                    }
                    const size_t fp_bytes = (size_t)need_fpc * 16u;
                    if (!s_gl.fp_ubo_valid || s_gl.fp_ubo_cnt != need_fpc ||
                        memcmp(s_gl.fp_ubo_cpu, fc.values, fp_bytes) != 0) {
                        memcpy(s_gl.fp_ubo_cpu, fc.values, fp_bytes);
                        gl_ubo_ring_upload(s_gl.ubo_fp_buf, s_gl.ubo_fp_fence, s_gl.ubo_fp_map, GL_FPU_RING_COUNT, GL_FPU_RING_SIZE,
                                           &s_gl.ubo_fp_idx, &s_gl.ubo_fp_pos, &s_gl.prof_fpu_wraps, NULL,
                                           1u, s_gl.fp_ubo_cpu, fp_bytes);
                        s_gl.fp_ubo_cnt   = need_fpc;
                        s_gl.fp_ubo_valid = 1;
                        s_gl.prof_fpu_cnt++;
                        s_gl.prof_fpu_bytes += fp_bytes;
                    }
                }
            }
        }
        tu1 = SDL_GetTicks();
        s_gl.prof_s_ubo += (tu1 - tu0);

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
            s_gl.last_prog = 0;
        } else if (s_gl.last_prog != prg->prog || s_gl.pipeline_bound) {
            if (s_gl.pipeline_bound) { glBindProgramPipeline(0); s_gl.pipeline_bound = 0; }
            if (s_gl.cur_bound_prog != prg->prog) {
                glUseProgram(prg->prog);
                s_gl.cur_bound_prog = prg->prog;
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

        if (s_gl.last_prog != s_gl.prog_fallback || s_gl.pipeline_bound) {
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

    u32 tb0 = SDL_GetTicks();
    s_gl.prof_s_use += (tb0 - tu1);
    #define GL_EBO_RING_CAP   262144u
    GLint base_vert = 0;
    if (s_gl.cached_base_vert >= 0) {
        if (s_gl.cur_vao != s_gl.static_vao) {
            glBindVertexArray(s_gl.static_vao);
            s_gl.cur_vao = s_gl.static_vao;
        }
        base_vert = (GLint)s_gl.cached_base_vert;
        s_gl.cached_base_vert = -1;
        s_gl.last_was_static = 1u;
    } else {
        s_gl.last_was_static = 0u;
        if (s_gl.cur_vao != s_gl.vao) {
            glBindVertexArray(s_gl.vao);
            s_gl.cur_vao = s_gl.vao;
        }
        if (nverts <= GL_VBO_RING_VERTS) {
            if (s_gl.vbo_map) {
                const u32 half_verts = GL_VBO_RING_VERTS / 2u;
                if (s_gl.vbo_pos + nverts > GL_VBO_RING_VERTS) {
                    if (s_gl.vbo_fence[s_gl.vbo_half]) glDeleteSync(s_gl.vbo_fence[s_gl.vbo_half]);
                    s_gl.vbo_fence[s_gl.vbo_half] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
                    s_gl.vbo_pos = 0;
                    s_gl.vbo_half = 0u;
                    if (s_gl.vbo_fence[0]) {
                        glClientWaitSync(s_gl.vbo_fence[0], GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000ull);
                        glDeleteSync(s_gl.vbo_fence[0]);
                        s_gl.vbo_fence[0] = NULL;
                    }
                } else {
                    u32 next_half = (s_gl.vbo_pos + nverts > half_verts) ? 1u : 0u;
                    if (next_half != s_gl.vbo_half) {
                        if (s_gl.vbo_fence[s_gl.vbo_half]) glDeleteSync(s_gl.vbo_fence[s_gl.vbo_half]);
                        s_gl.vbo_fence[s_gl.vbo_half] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
                        s_gl.vbo_half = next_half;
                        if (s_gl.vbo_fence[next_half]) {
                            glClientWaitSync(s_gl.vbo_fence[next_half], GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000ull);
                            glDeleteSync(s_gl.vbo_fence[next_half]);
                            s_gl.vbo_fence[next_half] = NULL;
                        }
                    }
                }
                memcpy(s_gl.vbo_map + s_gl.vbo_pos * sizeof(GlFullVert), s_gl.vbuf, nverts * sizeof(GlFullVert));
                base_vert = (GLint)s_gl.vbo_pos;
                s_gl.vbo_pos += nverts;
            } else {
                if (s_gl.vbo_pos + nverts > GL_VBO_RING_VERTS) {
                    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(GL_VBO_RING_VERTS * sizeof(GlFullVert)), NULL, GL_STREAM_DRAW);
                    s_gl.vbo_pos = 0;
                }
                glBufferSubData(GL_ARRAY_BUFFER, (GLintptr)(s_gl.vbo_pos * sizeof(GlFullVert)),
                                (GLsizeiptr)(nverts * sizeof(GlFullVert)), s_gl.vbuf);
                base_vert = (GLint)s_gl.vbo_pos;
                s_gl.vbo_pos += nverts;
            }
        } else {
            glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(nverts * sizeof(GlFullVert)), s_gl.vbuf, GL_STREAM_DRAW);
            s_gl.vbo_pos = GL_VBO_RING_VERTS;
        }
    }
    s_gl.last_base_vert = (u32)base_vert;
    if (s_disp_dbg.frame_id != s_gl.frame_count) {
        s_disp_dbg.frame_id = s_gl.frame_count;
        s_disp_dbg.draws_3d = 0;
        s_disp_dbg.draws_disp = 0;
        s_disp_dbg.nrts = 0;
        s_disp_dbg.ndisp = 0;
        if (s_disp_dbg.blob_stage == 0) s_disp_dbg.nsky = 0;
        s_disp_dbg.nanoms = 0;
    }
    if (!s_gl.cur_rt_is_disp) {
        s_disp_dbg.draws_3d++;
        if (!s_disp_dbg.did_late && s_gl.frame_count >= 1455u &&
            st->surface_color_offset[0] == 0x00870000u && s_disp_dbg.nanoms < 24 &&
            (s_gl.cur_dis_ffff > 0u || s_gl.cur_oob > 0u || s_gl.cur_rh > 0u)) {
            int dup = 0;
            const u64 vh = prg ? prg->vp_hash : gl_peek_vs_hash(st);
            const u64 fh = prg ? prg->fp_hash : 0ull;
            for (int i = 0; i < s_disp_dbg.nanoms; i++) {
                if (s_disp_dbg.anom[i].vp == vh && s_disp_dbg.anom[i].fp == fh) { dup = 1; break; }
            }
            if (!dup) {
                int k = s_disp_dbg.nanoms++;
                s_disp_dbg.anom[k].draw_idx = s_gl.prof_draws;
                s_disp_dbg.anom[k].prim = s_gl.cur_prim ? s_gl.cur_prim : st->primitive_type;
                s_disp_dbg.anom[k].nv = (u32)nverts;
                s_disp_dbg.anom[k].ni = (u32)nindices;
                s_disp_dbg.anom[k].rh = s_gl.cur_rh;
                s_disp_dbg.anom[k].df = s_gl.cur_dis_ffff;
                s_disp_dbg.anom[k].oob = s_gl.cur_oob;
                s_disp_dbg.anom[k].a0_off = st->vertex_attribs[0].offset;
                s_disp_dbg.anom[k].vp = vh;
                s_disp_dbg.anom[k].fp = fh;
                for (int c = 0; c < 4; c++) s_disp_dbg.anom[k].a0s[c] = nverts ? s_gl.vbuf[0].a[0][c] : 0.0f;
            }
        }
    } else {
        s_disp_dbg.draws_disp++;
    }
    if ((!s_disp_dbg.did_menu || !s_disp_dbg.did_3d) && !s_gl.cur_rt_is_disp) {
        const u32 rtoff = st->surface_color_offset[0];
        const u32 rtsf  = st->surface_format & 0x1Fu;
        int found_rt = 0;
        for (int i = 0; i < s_disp_dbg.nrts; i++) {
            if (s_disp_dbg.rts[i].off == rtoff && s_disp_dbg.rts[i].sf_fmt == rtsf &&
                s_disp_dbg.rts[i].w == s_gl.cur_rt_w && s_disp_dbg.rts[i].h == s_gl.cur_rt_h) {
                s_disp_dbg.rts[i].draws++;
                found_rt = 1;
                break;
            }
        }
        if (!found_rt && s_disp_dbg.nrts < 32) {
            GlDbgRtInfo* ri = &s_disp_dbg.rts[s_disp_dbg.nrts++];
            ri->off = rtoff;
            ri->sf_fmt = rtsf;
            ri->w = s_gl.cur_rt_w;
            ri->h = s_gl.cur_rt_h;
            ri->draws = 1;
            ri->int_fmt = rsx_rt_int_fmt(rtsf);
        }
    }
    const int disp_want_menu  = (!s_disp_dbg.did_menu  && s_gl.frame_count == 1100u);
    const int disp_want_menu2 = (!s_disp_dbg.did_menu2 && s_gl.frame_count == 1250u);
    const int disp_want_3d    = (!s_disp_dbg.did_3d    && s_disp_dbg.draws_3d >= 220u);
    const int disp_want_late  = (!s_disp_dbg.did_late  && s_gl.frame_count >= 1460u && s_disp_dbg.draws_3d >= 200u);
    const int disp_cap        = (s_gl.cur_rt_is_disp &&
                                 (disp_want_menu || disp_want_menu2 || disp_want_3d || disp_want_late) &&
                                 s_disp_dbg.ndisp < 32);
    static const GLint kDispPts[3][2] = { {320, 360}, {640, 120}, {960, 360} };
    GlDbgDispDraw* disp_ent = NULL;
    if (disp_cap) {
        disp_ent = &s_disp_dbg.disp[s_disp_dbg.ndisp++];
        memset(disp_ent, 0, sizeof(*disp_ent));
        disp_ent->draw_idx = s_gl.prof_draws;
        disp_ent->surf     = st->surface_color_offset[0];
        disp_ent->sf_fmt   = st->surface_format & 0x1Fu;
        disp_ent->nv       = nverts;
        disp_ent->ni       = nindices;
        disp_ent->vp_start = st->transform_program_start;
        disp_ent->vp_hash  = prg ? prg->vp_hash : gl_peek_vs_hash(st);
        disp_ent->fp_hash  = prg ? prg->fp_hash : 0ull;
        disp_ent->fp_ea    = (st->shader_program && vm_base)
            ? cellGcmResolveLocated((st->shader_program & 3u) == 1u, st->shader_program & ~3u) : 0u;
        disp_ent->bl_en    = (u8)(st->blend_enable ? 1 : 0);
        disp_ent->bl_eq    = st->blend_equation ? st->blend_equation : 0x80068006u;
        disp_ent->bl_sf    = st->blend_sfactor;
        disp_ent->bl_df    = st->blend_dfactor;
        disp_ent->al_en    = (u8)(st->alpha_test_enable ? 1 : 0);
        disp_ent->al_func  = st->alpha_func;
        disp_ent->al_ref   = st->alpha_ref;
        disp_ent->cmask    = st->color_mask;
        disp_ent->is_fb    = (u8)(prg ? 0 : 1);
        GlFpTexState dts;
        gl_collect_fp_tex_state(0xFFFFu, &dts);
        disp_ent->texop    = dts.texop_mask;
        disp_ent->unnorm   = dts.unnorm_mask;
        for (int u = 0; u < 16; u++) {
            if (!s_gl.tex[u].valid) continue;
            int k = disp_ent->nu++;
            disp_ent->tex[k].u     = (u32)u;
            disp_ent->tex[k].tid   = s_gl.tex[u].tex_id;
            disp_ent->tex[k].ea    = s_gl.tex[u].ea;
            disp_ent->tex[k].dw    = s_gl.tex[u].w;
            disp_ent->tex[k].dh    = s_gl.tex[u].h;
            disp_ent->tex[k].fmt   = s_gl.tex[u].fmt;
            disp_ent->tex[k].ctrl1 = s_gl.tex[u].ctrl1;
            disp_ent->tex[k].addr  = s_gl.tex[u].addr;
            disp_ent->tex[k].flt   = s_gl.tex[u].filter;
            disp_ent->tex[k].op    = dts.texel_ops[u];
            disp_ent->tex[k].is_rt = s_gl.tex[u].is_rt;
        }
        if (s_gl.tex[0].valid && s_gl.tex[0].is_rt && s_gl.tex[0].tex_id) {
            if (!s_gl.blit_src_fbo) glGenFramebuffers(1, &s_gl.blit_src_fbo);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, s_gl.blit_src_fbo);
            glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_gl.tex[0].tex_id, 0);
            glReadPixels(240, 352, 1, 1, GL_RGBA, GL_FLOAT, disp_ent->u0_px);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
            disp_ent->has_u0_px = 1;
        }
        for (int p = 0; p < 3; p++) {
            glReadPixels(kDispPts[p][0], kDispPts[p][1], 1, 1, GL_RGBA, GL_FLOAT, disp_ent->p_before[p]);
        }
    }
    const int is_md_frame = 0;
    const int do_probe = 0;

    u32 ts3 = SDL_GetTicks();
    s_gl.prof_s_buf += (ts3 - tb0);
    u32 dbg_ebo_off = 0, dbg_ebo_cnt = 0;
    GLuint dbg_ebo_buf = 0;
    if (nindices > 0) {
        if (s_gl.cached_ebo_n > 0 && s_gl.cur_vao == s_gl.static_vao && s_gl.static_ebo) {
            if (s_gl.static_vao_ebo != s_gl.static_ebo) {
                glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_gl.static_ebo);
                s_gl.static_vao_ebo = s_gl.static_ebo;
            }
            dbg_ebo_buf = s_gl.static_ebo;
            dbg_ebo_off = (u32)(s_gl.cached_ebo_base * sizeof(u32));
            dbg_ebo_cnt = s_gl.cached_ebo_n;
            glDrawElementsBaseVertex(GL_TRIANGLES, (GLsizei)s_gl.cached_ebo_n, GL_UNSIGNED_INT,
                                     (void*)(uintptr_t)((size_t)s_gl.cached_ebo_base * sizeof(u32)), base_vert);
            s_gl.cached_ebo_n = 0;
        } else {
            if (s_gl.cur_vao == s_gl.static_vao && s_gl.static_vao_ebo != s_gl.ebo) {
                glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_gl.ebo);
                s_gl.static_vao_ebo = s_gl.ebo;
            }
            dbg_ebo_buf = s_gl.ebo;
            dbg_ebo_cnt = (u32)nindices;
            if (nindices <= GL_EBO_RING_CAP) {
                if (s_gl.ebo_pos + nindices > GL_EBO_RING_CAP) {
                    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(GL_EBO_RING_CAP * sizeof(u32)), NULL, GL_STREAM_DRAW);
                    s_gl.ebo_pos = 0;
                }
                dbg_ebo_off = (u32)(s_gl.ebo_pos * sizeof(u32));
                glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, (GLintptr)(s_gl.ebo_pos * sizeof(u32)),
                                (GLsizeiptr)(nindices * sizeof(u32)), s_gl.ebuf);
                glDrawElementsBaseVertex(GL_TRIANGLES, (GLsizei)nindices, GL_UNSIGNED_INT,
                                         (void*)(uintptr_t)(s_gl.ebo_pos * sizeof(u32)), base_vert);
                s_gl.ebo_pos += nindices;
            } else {
                dbg_ebo_off = 0;
                glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(nindices * sizeof(u32)), s_gl.ebuf, GL_STREAM_DRAW);
                glDrawElementsBaseVertex(GL_TRIANGLES, (GLsizei)nindices, GL_UNSIGNED_INT, 0, base_vert);
                s_gl.ebo_pos = GL_EBO_RING_CAP;
            }
        }
    } else {
        s_gl.cached_ebo_n = 0;
        glDrawArrays(GL_TRIANGLES, base_vert, (GLsizei)nverts);
    }
    u32 t_end = SDL_GetTicks();
    if (s_disp_dbg.blob_stage < 2 && s_disp_dbg.did_3d && !s_gl.cur_rt_is_disp &&
        st->surface_color_offset[0] == 0x00870000u) {
        if (s_disp_dbg.blob_stage == 0 && (s_disp_dbg.draws_3d & 255u) == 1u && s_disp_dbg.nsky < 48) {
            int k = s_disp_dbg.nsky++;
            s_disp_dbg.sky[k].draw_idx = s_disp_dbg.draws_3d;
            glReadPixels(480, 100, 1, 1, GL_RGBA, GL_FLOAT, s_disp_dbg.sky[k].px);
            glReadPixels(715, 350, 1, 1, GL_RGBA, GL_FLOAT, s_disp_dbg.sky[k].blob_px);
            if (k > 0) {
                float dp = fabsf(s_disp_dbg.sky[k].px[0] - s_disp_dbg.sky[k - 1].px[0]) +
                           fabsf(s_disp_dbg.sky[k].px[1] - s_disp_dbg.sky[k - 1].px[1]) +
                           fabsf(s_disp_dbg.sky[k].px[2] - s_disp_dbg.sky[k - 1].px[2]);
                if (dp > 0.25f && s_disp_dbg.sky[k - 1].px[0] > 0.45f &&
                    s_disp_dbg.sky[k].px[0] < 0.25f && s_disp_dbg.sky[k].px[1] < 0.30f && s_disp_dbg.sky[k].px[2] < 0.30f) {
                    s_disp_dbg.blob_win_lo = s_disp_dbg.sky[k - 1].draw_idx;
                }
            }
        } else if (s_disp_dbg.blob_stage == 1 &&
                   s_disp_dbg.draws_3d >= s_disp_dbg.blob_win_lo &&
                   s_disp_dbg.draws_3d <= s_disp_dbg.blob_win_lo + 320u &&
                   (st->color_mask & 0x00FFFFFFu) != 0u) {
            float cur_bp[4];
            glReadPixels(480, 100, 1, 1, GL_RGBA, GL_FLOAT, cur_bp);
            if (s_disp_dbg.draws_3d > s_disp_dbg.blob_win_lo) {
                float d = fabsf(cur_bp[0] - s_disp_dbg.blob_prev[0]) +
                          fabsf(cur_bp[1] - s_disp_dbg.blob_prev[1]) +
                          fabsf(cur_bp[2] - s_disp_dbg.blob_prev[2]);
                if (d > 0.03f && s_disp_dbg.nblob < 16) {
                    int k = s_disp_dbg.nblob++;
                    const int take_det = (s_disp_dbg.blob_det_idx < 0 &&
                                          cur_bp[0] < 0.28f && cur_bp[1] < 0.32f && cur_bp[2] < 0.32f) ? 1 : 0;
                    if (take_det) s_disp_dbg.blob_det_idx = k;
                    memset(&s_disp_dbg.blob[k], 0, sizeof(s_disp_dbg.blob[k]));
                    s_disp_dbg.blob[k].draw_idx  = s_disp_dbg.draws_3d;
                    s_disp_dbg.blob[k].prim      = s_gl.cur_prim ? s_gl.cur_prim : st->primitive_type;
                    s_disp_dbg.blob[k].nv        = (u32)nverts;
                    s_disp_dbg.blob[k].ni        = (u32)nindices;
                    s_disp_dbg.blob[k].vp_start  = st->transform_program_start;
                    s_disp_dbg.blob[k].vp_branch = st->transform_branch_bits;
                    s_disp_dbg.blob[k].fp_ea     = (st->shader_program && vm_base)
                        ? cellGcmResolveLocated((st->shader_program & 3u) == 1u, st->shader_program & ~3u) : 0u;
                    s_disp_dbg.blob[k].vp        = prg ? prg->vp_hash : gl_peek_vs_hash(st);
                    s_disp_dbg.blob[k].fp        = prg ? prg->fp_hash : 0ull;
                    s_disp_dbg.blob[k].cmask     = st->color_mask;
                    s_disp_dbg.blob[k].a0_off    = st->vertex_attribs[0].offset;
                    s_disp_dbg.blob[k].bl_en     = (u8)(st->blend_enable ? 1 : 0);
                    s_disp_dbg.blob[k].bl_sf     = st->blend_sfactor;
                    s_disp_dbg.blob[k].bl_df     = st->blend_dfactor;
                    s_disp_dbg.blob[k].al_en     = (u8)(st->alpha_test_enable ? 1 : 0);
                    s_disp_dbg.blob[k].al_fn     = st->alpha_func;
                    s_disp_dbg.blob[k].al_ref    = st->alpha_ref;
                    s_disp_dbg.blob[k].cu_en     = (u8)(st->cull_face_enable ? 1 : 0);
                    memcpy(s_disp_dbg.blob[k].old_px, s_disp_dbg.blob_prev, 16);
                    memcpy(s_disp_dbg.blob[k].new_px, cur_bp, 16);
                    memcpy(s_disp_dbg.blob[k].vc18, st->vertex_constants[18], 16);
                    if (nverts) memcpy(s_disp_dbg.blob[k].a0s, s_gl.vbuf[0].a[0], 16);
                    s_disp_dbg.blob[k].vp_max_c = prg ? prg->vp_max_c : 0u;
                    if (take_det) {
                        s_disp_dbg.blob[k].vbase_off  = st->vertex_data_base_offset;
                        s_disp_dbg.blob[k].vbase_idx  = st->vertex_data_base_index;
                        s_disp_dbg.blob[k].min_vi     = s_gl.last_min_vi;
                        s_disp_dbg.blob[k].base_vert  = s_gl.last_base_vert;
                        s_disp_dbg.blob[k].was_static = (u8)s_gl.last_was_static;
                        s_disp_dbg.blob[k].vc_hit     = (u8)s_gl.last_vc_hit;
                        s_disp_dbg.blob[k].ec_hit     = (u8)s_gl.last_ec_hit;
                        s_disp_dbg.blob[k].dp_en      = st->depth_test_enable;
                        s_disp_dbg.blob[k].dp_fn      = st->depth_func;
                        s_disp_dbg.blob[k].dp_mk      = st->depth_mask;
                        memcpy(s_disp_dbg.blob[k].vp_ps, s_gl.vp_ubo_cpu.vp_posscale, 16);
                        memcpy(s_disp_dbg.blob[k].vp_po, s_gl.vp_ubo_cpu.vp_posoffset, 16);
                        {
                            GLint iv = 0; GLint64 iv64 = 0;
                            glGetIntegerv(GL_VIEWPORT, s_disp_dbg.blob[k].vp4);
                            glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &iv);
                            s_disp_dbg.blob[k].vao_b = (u32)iv;
                            if (glGetIntegeri_v) {
                                iv = 0; glGetIntegeri_v(GL_UNIFORM_BUFFER_BINDING, 0, &iv);
                                s_disp_dbg.blob[k].ub0 = (u32)iv;
                                iv64 = 0; glGetInteger64i_v(GL_UNIFORM_BUFFER_START, 0, &iv64);
                                s_disp_dbg.blob[k].ubs0 = (u32)iv64;
                            }
                            if (glGetBufferSubData) {
                                GLuint vbuf_id = (s_gl.cur_vao == s_gl.static_vao) ? s_gl.static_vbo : s_gl.vbo;
                                u32 rd_v = ((u32)nverts < 8u) ? (u32)nverts : 8u;
                                GlFullVert gv[8]; memset(gv, 0, sizeof(gv));
                                glBindBuffer(GL_COPY_READ_BUFFER, vbuf_id);
                                glGetBufferSubData(GL_COPY_READ_BUFFER, (GLintptr)((size_t)base_vert * sizeof(GlFullVert)),
                                                   (GLsizeiptr)(rd_v * sizeof(GlFullVert)), gv);
                                for (u32 vi = 0; vi < rd_v; vi++) memcpy(s_disp_dbg.blob[k].gpu_a0[vi], gv[vi].a[0], 16);
                                if (dbg_ebo_buf && dbg_ebo_cnt > 0u) {
                                    u32 rd_i = (dbg_ebo_cnt < 24u) ? dbg_ebo_cnt : 24u;
                                    glBindBuffer(GL_COPY_READ_BUFFER, dbg_ebo_buf);
                                    glGetBufferSubData(GL_COPY_READ_BUFFER, (GLintptr)dbg_ebo_off,
                                                       (GLsizeiptr)(rd_i * sizeof(u32)), s_disp_dbg.blob[k].gpu_idx);
                                }
                                if (s_disp_dbg.blob[k].ub0) {
                                    float gvc[66][4]; memset(gvc, 0, sizeof(gvc));
                                    glBindBuffer(GL_COPY_READ_BUFFER, s_disp_dbg.blob[k].ub0);
                                    glGetBufferSubData(GL_COPY_READ_BUFFER, (GLintptr)s_disp_dbg.blob[k].ubs0,
                                                       (GLsizeiptr)sizeof(gvc), gvc);
                                    memcpy(s_disp_dbg.blob[k].gvc_ps, gvc[0], 16);
                                    memcpy(s_disp_dbg.blob[k].gvc_po, gvc[1], 16);
                                    for (int c = 0; c < 3; c++) memcpy(s_disp_dbg.blob[k].gvc_32[c], gvc[2 + 32 + c], 16);
                                    for (int c = 0; c < 20; c++) memcpy(s_disp_dbg.blob[k].gpu_vc[c], gvc[c + 2], 16);
                                    s_disp_dbg.blob[k].gpu_vc_mm =
                                        (memcmp(gvc + 2, st->vertex_constants, 20u * 16u) != 0) ? 1u : 0u;
                                    s_disp_dbg.blob[k].gvc64_mm =
                                        (memcmp(gvc + 2, st->vertex_constants, 64u * 16u) != 0) ? 1u : 0u;
                                }
                                if (nverts <= 512u && dbg_ebo_buf && dbg_ebo_cnt > 0u && dbg_ebo_cnt <= 4096u) {
                                    GlFullVert* gv_all = (GlFullVert*)malloc((size_t)nverts * sizeof(GlFullVert));
                                    u32* gi_all = (u32*)malloc((size_t)dbg_ebo_cnt * sizeof(u32));
                                    if (gv_all && gi_all) {
                                        glBindBuffer(GL_COPY_READ_BUFFER, vbuf_id);
                                        glGetBufferSubData(GL_COPY_READ_BUFFER, (GLintptr)((size_t)base_vert * sizeof(GlFullVert)),
                                                           (GLsizeiptr)(nverts * sizeof(GlFullVert)), gv_all);
                                        glBindBuffer(GL_COPY_READ_BUFFER, dbg_ebo_buf);
                                        glGetBufferSubData(GL_COPY_READ_BUFFER, (GLintptr)dbg_ebo_off,
                                                           (GLsizeiptr)(dbg_ebo_cnt * sizeof(u32)), gi_all);
                                        u32 vmm = 0, emax = 0, eoob = 0, thits = 0;
                                        if (nindices > 0) {
                                            GlAttrFetchCtx cfctx;
                                            gl_prepare_attr_ctx(st, s_gl.last_min_vi, s_gl.last_min_vi + (u32)nverts - 1u, &cfctx);
                                            for (u32 vi = 0; vi < (u32)nverts; vi++) {
                                                GlFullVert tv; gl_emit_vert_fast(st, &cfctx, s_gl.last_min_vi + vi, &tv);
                                                if (memcmp(gv_all[vi].a[0], tv.a[0], 16) != 0) vmm++;
                                            }
                                        }
                                        float sx_arr[512], sy_arr[512];
                                        float minx = 1e9f, maxx = -1e9f, miny = 1e9f, maxy = -1e9f;
                                        for (u32 vi = 0; vi < (u32)nverts; vi++) {
                                            float* a0 = gv_all[vi].a[0];
                                            int a0i = (int)floorf(fabsf(a0[3]));
                                            int m = (31 + a0i) & 511;
                                            float rx = a0[0] * s_disp_dbg.blob[k].gpu_vc[18][3];
                                            float ry = a0[1] * s_disp_dbg.blob[k].gpu_vc[18][3];
                                            float rz = a0[2] * s_disp_dbg.blob[k].gpu_vc[18][3];
                                            const float* r0 = st->vertex_constants[m];
                                            const float* r1 = st->vertex_constants[(m + 1) & 511];
                                            const float* r2 = st->vertex_constants[(m + 2) & 511];
                                            float wx = rx*r0[0] + ry*r0[1] + rz*r0[2] + r0[3] + s_disp_dbg.blob[k].gpu_vc[18][0];
                                            float wy = rx*r1[0] + ry*r1[1] + rz*r1[2] + r1[3] + s_disp_dbg.blob[k].gpu_vc[18][1];
                                            float wz = rx*r2[0] + ry*r2[1] + rz*r2[2] + r2[3] + s_disp_dbg.blob[k].gpu_vc[18][2];
                                            float cx = wx*s_disp_dbg.blob[k].gpu_vc[8][0] + wy*s_disp_dbg.blob[k].gpu_vc[8][1] + wz*s_disp_dbg.blob[k].gpu_vc[8][2] + s_disp_dbg.blob[k].gpu_vc[8][3];
                                            float cy = wx*s_disp_dbg.blob[k].gpu_vc[9][0] + wy*s_disp_dbg.blob[k].gpu_vc[9][1] + wz*s_disp_dbg.blob[k].gpu_vc[9][2] + s_disp_dbg.blob[k].gpu_vc[9][3];
                                            float cw = wx*s_disp_dbg.blob[k].gpu_vc[11][0] + wy*s_disp_dbg.blob[k].gpu_vc[11][1] + wz*s_disp_dbg.blob[k].gpu_vc[11][2] + s_disp_dbg.blob[k].gpu_vc[11][3];
                                            float invw = (fabsf(cw) > 1e-6f) ? (1.0f / cw) : 0.0f;
                                            float sx = ((cx * invw) * s_disp_dbg.blob[k].gvc_ps[0] + s_disp_dbg.blob[k].gvc_po[0]) * 0.5f + 0.5f;
                                            float sy = ((cy * invw) * s_disp_dbg.blob[k].gvc_ps[1] + s_disp_dbg.blob[k].gvc_po[1]) * 0.5f + 0.5f;
                                            sx *= 960.0f; sy *= 704.0f;
                                            sx_arr[vi] = sx; sy_arr[vi] = sy;
                                            if (sx < minx) minx = sx;
                                            if (sx > maxx) maxx = sx;
                                            if (sy < miny) miny = sy;
                                            if (sy > maxy) maxy = sy;
                                        }
                                        for (u32 ii = 0; ii + 2 < dbg_ebo_cnt; ii += 3) {
                                            u32 i0 = gi_all[ii], i1 = gi_all[ii + 1], i2 = gi_all[ii + 2];
                                            if (i0 > emax) emax = i0;
                                            if (i1 > emax) emax = i1;
                                            if (i2 > emax) emax = i2;
                                            if (i0 >= nverts || i1 >= nverts || i2 >= nverts) { eoob++; continue; }
                                            float tminx = sx_arr[i0]; if (sx_arr[i1] < tminx) tminx = sx_arr[i1]; if (sx_arr[i2] < tminx) tminx = sx_arr[i2];
                                            float tmaxx = sx_arr[i0]; if (sx_arr[i1] > tmaxx) tmaxx = sx_arr[i1]; if (sx_arr[i2] > tmaxx) tmaxx = sx_arr[i2];
                                            float tminy = sy_arr[i0]; if (sy_arr[i1] < tminy) tminy = sy_arr[i1]; if (sy_arr[i2] < tminy) tminy = sy_arr[i2];
                                            float tmaxy = sy_arr[i0]; if (sy_arr[i1] > tmaxy) tmaxy = sy_arr[i1]; if (sy_arr[i2] > tmaxy) tmaxy = sy_arr[i2];
                                            if (480.0f >= tminx && 480.0f <= tmaxx && 100.0f >= tminy && 100.0f <= tmaxy) thits++;
                                        }
                                        s_disp_dbg.blob[k].gpu_v_mm  = vmm;
                                        s_disp_dbg.blob[k].gpu_e_max = emax;
                                        s_disp_dbg.blob[k].gpu_e_oob = eoob;
                                        s_disp_dbg.blob[k].tri_hits  = thits;
                                        s_disp_dbg.blob[k].sbox[0] = minx; s_disp_dbg.blob[k].sbox[1] = maxx;
                                        s_disp_dbg.blob[k].sbox[2] = miny; s_disp_dbg.blob[k].sbox[3] = maxy;
                                    }
                                    if (gv_all) free(gv_all);
                                    if (gi_all) free(gi_all);
                                }
                                glBindBuffer(GL_COPY_READ_BUFFER, 0);
                            }
                            iv = 0; glGetIntegerv(GL_PROGRAM_PIPELINE_BINDING, &iv); s_disp_dbg.blob[k].ppb = (u32)iv;
                            iv = 0; glGetIntegerv(GL_CURRENT_PROGRAM, &iv); s_disp_dbg.blob[k].curp = (u32)iv;
                            if (s_disp_dbg.blob[k].ppb && glGetProgramPipelineiv) {
                                GLint pvs = 0, pfs = 0;
                                glGetProgramPipelineiv(s_disp_dbg.blob[k].ppb, GL_VERTEX_SHADER, &pvs);
                                glGetProgramPipelineiv(s_disp_dbg.blob[k].ppb, GL_FRAGMENT_SHADER, &pfs);
                                s_disp_dbg.blob[k].p_vs = (u32)pvs;
                                s_disp_dbg.blob[k].p_fs = (u32)pfs;
                            }
                            s_disp_dbg.blob[k].exp_vs = prg ? prg->vs_sep : 0u;
                            s_disp_dbg.blob[k].exp_fs = prg ? prg->fs_sep : 0u;
                            iv = 0; glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, &iv); s_disp_dbg.blob[k].va0_buf = (u32)iv;
                            iv = 0; glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_STRIDE, &iv); s_disp_dbg.blob[k].va0_str = (u32)iv;
                            iv = 0; glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &iv); s_disp_dbg.blob[k].ebo_b = (u32)iv;
                            iv = 0; glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &iv); s_disp_dbg.blob[k].dfbo_b = (u32)iv;
                            iv = 0; glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &iv); s_disp_dbg.blob[k].rfbo_b = (u32)iv;
                            s_disp_dbg.blob[k].prim_rst = (glIsEnabled(GL_PRIMITIVE_RESTART) ? 1u : 0u) |
                                                          (glIsEnabled(GL_PRIMITIVE_RESTART_FIXED_INDEX) ? 2u : 0u);
                            iv = 0; glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_ENABLED, &iv); s_disp_dbg.blob[k].va0_en = (u32)iv;
                            iv = 0; glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_SIZE, &iv); s_disp_dbg.blob[k].va0_sz = (u32)iv;
                            iv = 0; glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_TYPE, &iv); s_disp_dbg.blob[k].va0_ty = (u32)iv;
                            iv = 0; glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_NORMALIZED, &iv); s_disp_dbg.blob[k].va0_norm = (u32)iv;
                            iv = 0; glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_DIVISOR, &iv); s_disp_dbg.blob[k].va0_div = (u32)iv;
                            {
                                void* ptr_v = NULL;
                                if (glGetVertexAttribPointerv) glGetVertexAttribPointerv(0, GL_VERTEX_ATTRIB_ARRAY_POINTER, &ptr_v);
                                s_disp_dbg.blob[k].va0_ptr = (u32)(uintptr_t)ptr_v;
                            }
                            s_disp_dbg.blob[k].ub_blk_bind = -1;
                            if (s_disp_dbg.blob[k].p_vs && glGetUniformBlockIndex && glGetActiveUniformBlockiv) {
                                GLuint ubi = glGetUniformBlockIndex(s_disp_dbg.blob[k].p_vs, "VPConst");
                                if (ubi != GL_INVALID_INDEX) {
                                    GLint bb = -1;
                                    glGetActiveUniformBlockiv(s_disp_dbg.blob[k].p_vs, ubi, GL_UNIFORM_BLOCK_BINDING, &bb);
                                    s_disp_dbg.blob[k].ub_blk_bind = bb;
                                }
                            }
                            iv64 = 0;
                            if (glGetInteger64i_v) glGetInteger64i_v(GL_UNIFORM_BUFFER_SIZE, 0, &iv64);
                            s_disp_dbg.blob[k].ub0_sz = (GLint)iv64;
                            s_disp_dbg.blob[k].gl_err = (u32)glGetError();
                            s_disp_dbg.blob[k].sciss_en = glIsEnabled(GL_SCISSOR_TEST) ? 1u : 0u;
                            glGetIntegerv(GL_SCISSOR_BOX, s_disp_dbg.blob[k].sciss4);
                            {
                                static int s_blob_repro_done = 0;
                                if (!s_blob_repro_done && nverts > 0 && nverts <= 4096u && dbg_ebo_cnt <= 16384u &&
                                    glGetBufferSubData && s_disp_dbg.blob[k].p_vs && s_disp_dbg.blob[k].p_fs) {
                                    s_blob_repro_done = 1;
                                    const u32 pa_cnt = (dbg_ebo_cnt > 0u) ? dbg_ebo_cnt : (u32)nverts;
                                    GLint sv_dfbo = (GLint)s_disp_dbg.blob[k].dfbo_b;
                                    GLint sv_rfbo = (GLint)s_disp_dbg.blob[k].rfbo_b;
                                    GLint sv_vao = (GLint)s_disp_dbg.blob[k].vao_b;
                                    GLint sv_abuf = 0, sv_pipe = 0, sv_prog = 0, sv_act = 0, sv_t2d = 0;
                                    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &sv_abuf);
                                    glGetIntegerv(GL_PROGRAM_PIPELINE_BINDING, &sv_pipe);
                                    glGetIntegerv(GL_CURRENT_PROGRAM, &sv_prog);
                                    glGetIntegerv(GL_ACTIVE_TEXTURE, &sv_act);
                                    glGetIntegerv(GL_TEXTURE_BINDING_2D, &sv_t2d);

                                    GlFullVert* r_verts = (GlFullVert*)malloc((size_t)nverts * sizeof(GlFullVert));
                                    u32* r_inds = (dbg_ebo_cnt > 0u) ? (u32*)malloc((size_t)dbg_ebo_cnt * sizeof(u32)) : NULL;
                                    GlFullVert* r_arr = (GlFullVert*)malloc((size_t)pa_cnt * sizeof(GlFullVert));
                                    if (r_verts && r_arr && (dbg_ebo_cnt == 0u || r_inds)) {
                                        glBindBuffer(GL_COPY_READ_BUFFER, (s_gl.cur_vao == s_gl.static_vao) ? s_gl.static_vbo : s_gl.vbo);
                                        glGetBufferSubData(GL_COPY_READ_BUFFER, (GLintptr)((size_t)base_vert * sizeof(GlFullVert)),
                                                           (GLsizeiptr)(nverts * sizeof(GlFullVert)), r_verts);
                                        if (r_inds && dbg_ebo_buf && dbg_ebo_cnt > 0u) {
                                            glBindBuffer(GL_COPY_READ_BUFFER, dbg_ebo_buf);
                                            glGetBufferSubData(GL_COPY_READ_BUFFER, (GLintptr)dbg_ebo_off,
                                                               (GLsizeiptr)(dbg_ebo_cnt * sizeof(u32)), r_inds);
                                            for (u32 ii = 0; ii < dbg_ebo_cnt; ii++) {
                                                u32 idx = r_inds[ii] < (u32)nverts ? r_inds[ii] : 0u;
                                                r_arr[ii] = r_verts[idx];
                                            }
                                        } else {
                                            memcpy(r_arr, r_verts, (size_t)pa_cnt * sizeof(GlFullVert));
                                        }
                                        glBindBuffer(GL_COPY_READ_BUFFER, 0);

                                        GLuint sfbo = 0, stex = 0, tvao = 0, tvbo = 0, tebo = 0, tvao_a = 0, tvbo_a = 0;
                                        glGenTextures(1, &stex);
                                        glBindTexture(GL_TEXTURE_2D, stex);
                                        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, 960, 704, 0, GL_RGBA, GL_FLOAT, NULL);
                                        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                                        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                                        glGenFramebuffers(1, &sfbo);
                                        glBindFramebuffer(GL_FRAMEBUFFER, sfbo);
                                        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, stex, 0);
                                        { GLenum db = GL_COLOR_ATTACHMENT0; glDrawBuffers(1, &db); }

                                        glDisable(GL_DEPTH_TEST);
                                        glDisable(GL_CULL_FACE);
                                        glDisable(GL_BLEND);
                                        glDisable(GL_SCISSOR_TEST);
                                        glDisable(GL_STENCIL_TEST);
                                        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                                        glViewport(0, 0, 960, 704);

                                        glGenVertexArrays(1, &tvao);
                                        glBindVertexArray(tvao);
                                        glGenBuffers(1, &tvbo);
                                        glBindBuffer(GL_ARRAY_BUFFER, tvbo);
                                        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(nverts * sizeof(GlFullVert)), r_verts, GL_STATIC_DRAW);
                                        glGenBuffers(1, &tebo);
                                        if (r_inds) {
                                            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, tebo);
                                            glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(dbg_ebo_cnt * sizeof(u32)), r_inds, GL_STATIC_DRAW);
                                        }
                                        for (GLuint a = 0; a < 16; a++) {
                                            glEnableVertexAttribArray(a);
                                            glVertexAttribPointer(a, 4, GL_FLOAT, GL_FALSE, sizeof(GlFullVert),
                                                                  (void*)(uintptr_t)(a * 4 * sizeof(float)));
                                        }

                                        glGenVertexArrays(1, &tvao_a);
                                        glBindVertexArray(tvao_a);
                                        glGenBuffers(1, &tvbo_a);
                                        glBindBuffer(GL_ARRAY_BUFFER, tvbo_a);
                                        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(pa_cnt * sizeof(GlFullVert)), r_arr, GL_STATIC_DRAW);
                                        for (GLuint a = 0; a < 16; a++) {
                                            glEnableVertexAttribArray(a);
                                            glVertexAttribPointer(a, 4, GL_FLOAT, GL_FALSE, sizeof(GlFullVert),
                                                                  (void*)(uintptr_t)(a * 4 * sizeof(float)));
                                        }

                                        /* T0: exact same static_vao + base_vert + pipeline */
                                        glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
                                        glClear(GL_COLOR_BUFFER_BIT);
                                        glUseProgram(0);
                                        glBindProgramPipeline((GLuint)sv_pipe);
                                        glBindVertexArray((GLuint)sv_vao);
                                        if (dbg_ebo_cnt > 0u) {
                                            glDrawElementsBaseVertex(GL_TRIANGLES, (GLsizei)dbg_ebo_cnt, GL_UNSIGNED_INT,
                                                                     (void*)(uintptr_t)dbg_ebo_off, base_vert);
                                        } else {
                                            glDrawArrays(GL_TRIANGLES, base_vert, (GLsizei)nverts);
                                        }
                                        glReadPixels(480, 100, 1, 1, GL_RGBA, GL_FLOAT, s_disp_dbg.blob[k].repro_px[0][0]);
                                        glReadPixels(715, 350, 1, 1, GL_RGBA, GL_FLOAT, s_disp_dbg.blob[k].repro_px[0][1]);

                                        /* T1: fresh VAO/VBO/EBO at base_vert=0 + pipeline */
                                        glClear(GL_COLOR_BUFFER_BIT);
                                        glBindVertexArray(tvao);
                                        if (r_inds) {
                                            glDrawElementsBaseVertex(GL_TRIANGLES, (GLsizei)dbg_ebo_cnt, GL_UNSIGNED_INT, 0, 0);
                                        } else {
                                            glDrawArrays(GL_TRIANGLES, 0, (GLsizei)nverts);
                                        }
                                        glReadPixels(480, 100, 1, 1, GL_RGBA, GL_FLOAT, s_disp_dbg.blob[k].repro_px[1][0]);
                                        glReadPixels(715, 350, 1, 1, GL_RGBA, GL_FLOAT, s_disp_dbg.blob[k].repro_px[1][1]);

                                        /* T2: monolithic linked program (non-separable) + fresh VAO at base_vert=0 */
                                        GLuint vs_sh = 0, fs_sh = 0, mono_p = 0;
                                        GLsizei scnt = 0;
                                        if (glGetAttachedShaders) {
                                            glGetAttachedShaders(s_disp_dbg.blob[k].p_vs, 1, &scnt, &vs_sh);
                                            scnt = 0;
                                            glGetAttachedShaders(s_disp_dbg.blob[k].p_fs, 1, &scnt, &fs_sh);
                                        }
                                        if (vs_sh && fs_sh) {
                                            mono_p = glCreateProgram();
                                            glAttachShader(mono_p, vs_sh);
                                            glAttachShader(mono_p, fs_sh);
                                            glLinkProgram(mono_p);
                                            GLint lok = 0;
                                            glGetProgramiv(mono_p, GL_LINK_STATUS, &lok);
                                            if (lok) {
                                                glBindProgramPipeline(0);
                                                glUseProgram(mono_p);
                                                for (int u = 0; u < 16; u++) {
                                                    char uname[16];
                                                    snprintf(uname, sizeof(uname), "u_tex%d", u);
                                                    GLint loc = glGetUniformLocation(mono_p, uname);
                                                    if (loc >= 0) glUniform1i(loc, u);
                                                }
                                                glClear(GL_COLOR_BUFFER_BIT);
                                                glBindVertexArray(tvao);
                                                if (r_inds) {
                                                    glDrawElementsBaseVertex(GL_TRIANGLES, (GLsizei)dbg_ebo_cnt, GL_UNSIGNED_INT, 0, 0);
                                                } else {
                                                    glDrawArrays(GL_TRIANGLES, 0, (GLsizei)nverts);
                                                }
                                                glReadPixels(480, 100, 1, 1, GL_RGBA, GL_FLOAT, s_disp_dbg.blob[k].repro_px[2][0]);
                                                glReadPixels(715, 350, 1, 1, GL_RGBA, GL_FLOAT, s_disp_dbg.blob[k].repro_px[2][1]);
                                                glUseProgram(0);
                                            }
                                            glDeleteProgram(mono_p);
                                        }

                                        /* T3: unindexed glDrawArrays + pipeline */
                                        glClear(GL_COLOR_BUFFER_BIT);
                                        glBindProgramPipeline((GLuint)sv_pipe);
                                        glBindVertexArray(tvao_a);
                                        glDrawArrays(GL_TRIANGLES, 0, (GLsizei)pa_cnt);
                                        glReadPixels(480, 100, 1, 1, GL_RGBA, GL_FLOAT, s_disp_dbg.blob[k].repro_px[3][0]);
                                        glReadPixels(715, 350, 1, 1, GL_RGBA, GL_FLOAT, s_disp_dbg.blob[k].repro_px[3][1]);

                                        /* Probe A: unmodified vs_sh + RGBA32F FS capturing gl_PrimitiveID, 1/gl_FragCoord.w, v_t2, and exact screen coverage */
                                        if (vs_sh) {
                                            static const char* kPaFsSrc =
                                                "#version 430 core\n"
                                                "layout(location=3) in vec4 v_t0;\n"
                                                "layout(location=5) in vec4 v_t2;\n"
                                                "layout(location=0) out vec4 o0;\n"
                                                "layout(location=1) out vec4 o1;\n"
                                                "void main() {\n"
                                                "    o0 = vec4(float(gl_PrimitiveID), gl_FragCoord.z, 1.0 / gl_FragCoord.w, v_t0.x);\n"
                                                "    o1 = v_t2;\n"
                                                "}\n";
                                            GLuint pa_fs = compile_shader(GL_FRAGMENT_SHADER, kPaFsSrc, "PA-FS");
                                            if (pa_fs) {
                                                GLuint pa_p = glCreateProgram();
                                                glAttachShader(pa_p, vs_sh);
                                                glAttachShader(pa_p, pa_fs);
                                                glLinkProgram(pa_p);
                                                GLint pok = 0;
                                                glGetProgramiv(pa_p, GL_LINK_STATUS, &pok);
                                                if (pok) {
                                                    GLuint pafbo = 0, pat0 = 0, pat1 = 0;
                                                    glGenTextures(1, &pat0);
                                                    glBindTexture(GL_TEXTURE_2D, pat0);
                                                    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, 960, 704, 0, GL_RGBA, GL_FLOAT, NULL);
                                                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                                                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                                                    glGenTextures(1, &pat1);
                                                    glBindTexture(GL_TEXTURE_2D, pat1);
                                                    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, 960, 704, 0, GL_RGBA, GL_FLOAT, NULL);
                                                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                                                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                                                    glGenFramebuffers(1, &pafbo);
                                                    glBindFramebuffer(GL_FRAMEBUFFER, pafbo);
                                                    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, pat0, 0);
                                                    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, pat1, 0);
                                                    { GLenum dbs[2] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 }; glDrawBuffers(2, dbs); }
                                                    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
                                                        glClearColor(-1.0f, -1.0f, -1.0f, -1.0f);
                                                        glClear(GL_COLOR_BUFFER_BIT);
                                                        glBindProgramPipeline(0);
                                                        glUseProgram(pa_p);
                                                        glBindVertexArray(tvao_a);
                                                        glDrawArrays(GL_TRIANGLES, 0, (GLsizei)pa_cnt);
                                                        glFinish();
                                                        glReadBuffer(GL_COLOR_ATTACHMENT0);
                                                        glReadPixels(480, 100, 1, 1, GL_RGBA, GL_FLOAT, s_disp_dbg.blob[k].pa_480);
                                                        glReadPixels(715, 350, 1, 1, GL_RGBA, GL_FLOAT, s_disp_dbg.blob[k].pa_543);
                                                        glReadBuffer(GL_COLOR_ATTACHMENT1);
                                                        glReadPixels(480, 100, 1, 1, GL_RGBA, GL_FLOAT, s_disp_dbg.blob[k].pa_480_t2);
                                                        glReadBuffer(GL_COLOR_ATTACHMENT0);
                                                        float* full = (float*)malloc((size_t)960u * 704u * 16u);
                                                        if (full) {
                                                            glReadPixels(0, 0, 960, 704, GL_RGBA, GL_FLOAT, full);
                                                            u32 cov = 0;
                                                            float mn_x = 1e9f, mx_x = -1e9f, mn_y = 1e9f, mx_y = -1e9f;
                                                            for (int y = 0; y < 704; y++) {
                                                                for (int x = 0; x < 960; x++) {
                                                                    float pidv = full[((size_t)y * 960u + (size_t)x) * 4u];
                                                                    if (pidv >= -0.25f) {
                                                                        cov++;
                                                                        if ((float)x < mn_x) mn_x = (float)x;
                                                                        if ((float)x > mx_x) mx_x = (float)x;
                                                                        if ((float)y < mn_y) mn_y = (float)y;
                                                                        if ((float)y > mx_y) mx_y = (float)y;
                                                                    }
                                                                }
                                                            }
                                                            free(full);
                                                            s_disp_dbg.blob[k].pa_cov_px = cov;
                                                            s_disp_dbg.blob[k].pa_box[0] = mn_x; s_disp_dbg.blob[k].pa_box[1] = mx_x;
                                                            s_disp_dbg.blob[k].pa_box[2] = mn_y; s_disp_dbg.blob[k].pa_box[3] = mx_y;
                                                        }
                                                        int pid480 = (int)floorf(s_disp_dbg.blob[k].pa_480[0] + 0.5f);
                                                        if (pid480 >= 0 && (u32)(pid480 * 3 + 2) < pa_cnt) {
                                                            s_disp_dbg.blob[k].pa_480_vi[0] = r_inds ? (int)r_inds[pid480 * 3 + 0] : (pid480 * 3 + 0);
                                                            s_disp_dbg.blob[k].pa_480_vi[1] = r_inds ? (int)r_inds[pid480 * 3 + 1] : (pid480 * 3 + 1);
                                                            s_disp_dbg.blob[k].pa_480_vi[2] = r_inds ? (int)r_inds[pid480 * 3 + 2] : (pid480 * 3 + 2);
                                                        } else {
                                                            s_disp_dbg.blob[k].pa_480_vi[0] = s_disp_dbg.blob[k].pa_480_vi[1] = s_disp_dbg.blob[k].pa_480_vi[2] = -1;
                                                        }
                                                        s_disp_dbg.blob[k].pa_ok = 1;
                                                        glBindFramebuffer(GL_FRAMEBUFFER, sfbo);
                                                    }
                                                    glDeleteFramebuffers(1, &pafbo);
                                                    glDeleteTextures(1, &pat0);
                                                    glDeleteTextures(1, &pat1);
                                                    glUseProgram(0);
                                                }
                                                glDeleteProgram(pa_p);
                                            }
                                            if (pa_fs) glDeleteShader(pa_fs);
                                        }

                                        /* Probe B: GPGPU 16x8 GL_TRIANGLES readback of Out.pos, in_a0, vp_c[18], vp_c[31+a0.x], a0.x */
                                        {
                                            u32 soff = st->transform_program_start * 16u;
                                            u32 av = (st->vp_ucode_bytes > soff + 16u) ? (st->vp_ucode_bytes - soff) : 0u;
                                            char* vsrc = av ? rsx_vp_hlsl_to_glsl430(st->vp_ucode + soff, av,
                                                                                      st->transform_program_start, st->transform_branch_bits) : NULL;
                                            if (vs_sh && glGetShaderSource) {
                                                GLint slen = 0;
                                                glGetShaderiv(vs_sh, GL_SHADER_SOURCE_LENGTH, &slen);
                                                s_disp_dbg.blob[k].vs_src_len = (u32)slen;
                                                if (slen > 0 && slen < 131072) {
                                                    char* cur_src = (char*)malloc((size_t)slen + 4);
                                                    if (cur_src) {
                                                        GLsizei got_l = 0;
                                                        glGetShaderSource(vs_sh, slen + 2, &got_l, cur_src);
                                                        snprintf(s_disp_dbg.blob[k].vs_sh_head, sizeof(s_disp_dbg.blob[k].vs_sh_head), "%.80s", cur_src);
                                                        if (vsrc) s_disp_dbg.blob[k].vs_src_mm = (strcmp(cur_src, vsrc) != 0) ? 1u : 0u;
                                                        free(cur_src);
                                                    }
                                                }
                                            }
                                            for (int pvi = 0; pvi < 3; pvi++) {
                                                int rvi = s_disp_dbg.blob[k].pa_480_vi[pvi];
                                                if (rvi >= 0 && (u32)rvi < (u32)nverts) {
                                                    for (int a = 0; a < 3; a++) memcpy(s_disp_dbg.blob[k].pa_vi_cpu[pvi][a], r_verts[rvi].a[a], 16);
                                                }
                                            }
                                            if (vsrc) {
                                                const char* anchor = strstr(vsrc, "v_t8 = Out.t8; v_t9 = Out.t9;");
                                                const char* retp = anchor ? strstr(anchor, "return;") : NULL;
                                                if (retp) {
                                                    static const char* kInj =
                                                        "v_col0 = Out.pos;\n"
                                                        "    v_col1 = vec4(float(a0.x), vp_c[min((31 + a0.x) & 511, vp_c.length() - 1)].x,\n"
                                                        "                  vp_c[min((31 + a0.x) & 511, vp_c.length() - 1)].w, Out.t0.x);\n"
                                                        "    int _id = gl_VertexID;\n"
                                                        "    gl_Position = vec4(((float(_id & 127) + 0.5) / 128.0) * 2.0 - 1.0,\n"
                                                        "                       ((float(_id >> 7) + 0.5) / 16.0) * 2.0 - 1.0,\n"
                                                        "                       0.0, 1.0);\n"
                                                        "    return;";
                                                    size_t pre = (size_t)(retp - vsrc);
                                                    size_t tail = strlen(retp + 7);
                                                    char* psrc = (char*)malloc(pre + strlen(kInj) + tail + 16);
                                                    if (psrc) {
                                                        memcpy(psrc, vsrc, pre);
                                                        memcpy(psrc + pre, kInj, strlen(kInj));
                                                        memcpy(psrc + pre + strlen(kInj), retp + 7, tail + 1);
                                                        static const char* kPbFsSrc =
                                                            "#version 430 core\n"
                                                            "layout(location=0) in vec4 v_col0;\n"
                                                            "layout(location=1) in vec4 v_col1;\n"
                                                            "layout(location=0) out vec4 o0;\n"
                                                            "layout(location=1) out vec4 o1;\n"
                                                            "void main() { o0=v_col0; o1=v_col1; }\n";
                                                        GLuint pb_vs = compile_shader(GL_VERTEX_SHADER, psrc, "PB-VS");
                                                        GLuint pb_fs = compile_shader(GL_FRAGMENT_SHADER, kPbFsSrc, "PB-FS");
                                                        if (pb_vs && pb_fs) {
                                                            GLuint pb_p = glCreateProgram();
                                                            glAttachShader(pb_p, pb_vs);
                                                            glAttachShader(pb_p, pb_fs);
                                                            glLinkProgram(pb_p);
                                                            GLint pok = 0;
                                                            glGetProgramiv(pb_p, GL_LINK_STATUS, &pok);
                                                            if (pok) {
                                                                GLuint pbfbo = 0, pbt[2] = {0};
                                                                glGenTextures(2, pbt);
                                                                glGenFramebuffers(1, &pbfbo);
                                                                glBindFramebuffer(GL_FRAMEBUFFER, pbfbo);
                                                                for (int ti = 0; ti < 2; ti++) {
                                                                    glBindTexture(GL_TEXTURE_2D, pbt[ti]);
                                                                    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, 128, 16, 0, GL_RGBA, GL_FLOAT, NULL);
                                                                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                                                                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                                                                    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + ti, GL_TEXTURE_2D, pbt[ti], 0);
                                                                }
                                                                { GLenum dbs[2] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 }; glDrawBuffers(2, dbs); }
                                                                if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
                                                                    u32 pb_nv = ((u32)nverts <= 2048u) ? (u32)nverts : 2048u;
                                                                    glViewport(0, 0, 128, 16);
                                                                    glClearColor(-999.0f, -999.0f, -999.0f, -999.0f);
                                                                    glClear(GL_COLOR_BUFFER_BIT);
                                                                    glBindProgramPipeline(0);
                                                                    glUseProgram(pb_p);
                                                                    glBindVertexArray(tvao);
                                                                    glPointSize(1.0f);
                                                                    glDrawArrays(GL_POINTS, 0, (GLsizei)pb_nv);
                                                                    glFinish();
                                                                    float* pbuf0 = (float*)malloc(2048u * 16u);
                                                                    float* pbuf1 = (float*)malloc(2048u * 16u);
                                                                    if (pbuf0 && pbuf1) {
                                                                        glReadBuffer(GL_COLOR_ATTACHMENT0);
                                                                        glReadPixels(0, 0, 128, 16, GL_RGBA, GL_FLOAT, pbuf0);
                                                                        glReadBuffer(GL_COLOR_ATTACHMENT1);
                                                                        glReadPixels(0, 0, 128, 16, GL_RGBA, GL_FLOAT, pbuf1);
                                                                        glReadBuffer(GL_COLOR_ATTACHMENT0);
                                                                        float mn_x = 1e9f, mx_x = -1e9f, mn_y = 1e9f, mx_y = -1e9f;
                                                                        float mn_w = 1e9f, mx_w = -1e9f;
                                                                        u32 hits_c = 0;
                                                                        s_disp_dbg.blob[k].pb_bad_vi = 0;
                                                                        for (u32 vi = 0; vi < pb_nv; vi++) {
                                                                            float gx = pbuf0[vi * 4 + 0], gy = pbuf0[vi * 4 + 1], gw = pbuf0[vi * 4 + 3];
                                                                            if (gw == -999.0f && gx == -999.0f) continue;
                                                                            hits_c++;
                                                                            float aux[4] = { pbuf1[vi * 4 + 0], pbuf1[vi * 4 + 1], pbuf1[vi * 4 + 2], pbuf1[vi * 4 + 3] };
                                                                            if (vi == 0) {
                                                                                memcpy(s_disp_dbg.blob[k].pb_v0[0], pbuf0 + vi * 4, 16);
                                                                                memcpy(s_disp_dbg.blob[k].pb_v0[1], r_verts[vi].a[0], 16);
                                                                                memcpy(s_disp_dbg.blob[k].pb_v0[2], st->vertex_constants[18], 16);
                                                                                memcpy(s_disp_dbg.blob[k].pb_v0[4], aux, 16);
                                                                            }
                                                                            for (int pvi = 0; pvi < 3; pvi++) {
                                                                                if (s_disp_dbg.blob[k].pa_480_vi[pvi] == (int)vi) {
                                                                                    memcpy(s_disp_dbg.blob[k].pb_pid[pvi][0], pbuf0 + vi * 4, 16);
                                                                                    memcpy(s_disp_dbg.blob[k].pb_pid[pvi][1], r_verts[vi].a[0], 16);
                                                                                    memcpy(s_disp_dbg.blob[k].pb_pid[pvi][2], st->vertex_constants[18], 16);
                                                                                    memcpy(s_disp_dbg.blob[k].pb_pid[pvi][4], aux, 16);
                                                                                }
                                                                            }
                                                                            if (gw < mn_w) mn_w = gw;
                                                                            if (gw > mx_w) mx_w = gw;
                                                                            float iw = (fabsf(gw) > 1e-6f) ? (1.0f / gw) : 0.0f;
                                                                            float sx = ((gx * iw) * 0.5f + 0.5f) * 960.0f;
                                                                            float sy = ((gy * iw) * 0.5f + 0.5f) * 704.0f;
                                                                            if (sx < mn_x) mn_x = sx;
                                                                            if (sx > mx_x) mx_x = sx;
                                                                            if (sy < mn_y) mn_y = sy;
                                                                            if (sy > mx_y) mx_y = sy;
                                                                            if (s_disp_dbg.blob[k].pb_bad_vi == 0 && (sx < 800.0f || gw <= 0.0f)) {
                                                                                s_disp_dbg.blob[k].pb_bad_vi = (int)vi + 1;
                                                                                memcpy(s_disp_dbg.blob[k].pb_bad[0], pbuf0 + vi * 4, 16);
                                                                                memcpy(s_disp_dbg.blob[k].pb_bad[1], r_verts[vi].a[0], 16);
                                                                                memcpy(s_disp_dbg.blob[k].pb_bad[2], st->vertex_constants[18], 16);
                                                                                memcpy(s_disp_dbg.blob[k].pb_bad[4], aux, 16);
                                                                            }
                                                                        }
                                                                        s_disp_dbg.blob[k].pb_hits = hits_c;
                                                                        s_disp_dbg.blob[k].pb_box[0] = mn_x; s_disp_dbg.blob[k].pb_box[1] = mx_x;
                                                                        s_disp_dbg.blob[k].pb_box[2] = mn_y; s_disp_dbg.blob[k].pb_box[3] = mx_y;
                                                                        s_disp_dbg.blob[k].pb_w[0] = mn_w;   s_disp_dbg.blob[k].pb_w[1] = mx_w;
                                                                        s_disp_dbg.blob[k].pb_ok = 1;
                                                                    }
                                                                    if (pbuf0) free(pbuf0);
                                                                    if (pbuf1) free(pbuf1);
                                                                }
                                                                glBindFramebuffer(GL_FRAMEBUFFER, sfbo);
                                                                glViewport(0, 0, 960, 704);
                                                                glDeleteFramebuffers(1, &pbfbo);
                                                                glDeleteTextures(2, pbt);
                                                                glUseProgram(0);
                                                            }
                                                            glDeleteProgram(pb_p);
                                                        }
                                                        if (pb_vs) glDeleteShader(pb_vs);
                                                        if (pb_fs) glDeleteShader(pb_fs);
                                                        free(psrc);
                                                    }
                                                }
                                                free(vsrc);
                                            }
                                        }
                                        glReadBuffer(GL_COLOR_ATTACHMENT0);
                                        s_disp_dbg.blob[k].repro_ran = 1;

                                        glBindVertexArray(0);
                                        glDeleteVertexArrays(1, &tvao);
                                        glDeleteVertexArrays(1, &tvao_a);
                                        glDeleteBuffers(1, &tvbo);
                                        glDeleteBuffers(1, &tebo);
                                        glDeleteBuffers(1, &tvbo_a);
                                        glDeleteFramebuffers(1, &sfbo);
                                        glDeleteTextures(1, &stex);
                                    }
                                    if (r_verts) free(r_verts);
                                    if (r_inds) free(r_inds);
                                    if (r_arr) free(r_arr);

                                    glBindVertexArray((GLuint)sv_vao);
                                    glBindBuffer(GL_ARRAY_BUFFER, (GLuint)sv_abuf);
                                    glActiveTexture((GLenum)sv_act);
                                    glBindTexture(GL_TEXTURE_2D, (GLuint)sv_t2d);
                                    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)sv_dfbo);
                                    glBindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)sv_rfbo);
                                    glUseProgram((GLuint)sv_prog);
                                    glBindProgramPipeline((GLuint)sv_pipe);
                                    glViewport(s_disp_dbg.blob[k].vp4[0], s_disp_dbg.blob[k].vp4[1],
                                               s_disp_dbg.blob[k].vp4[2], s_disp_dbg.blob[k].vp4[3]);
                                    if (s_disp_dbg.blob[k].sciss_en) glEnable(GL_SCISSOR_TEST);
                                    memset(s_gl.last_bound_tex, 0xFF, sizeof(s_gl.last_bound_tex));
                                    s_gl.gl_state_valid = 0;
                                }
                            }
                        }
                        {
                            u32 chk = (s_disp_dbg.blob[k].vp_max_c >= 1u && s_disp_dbg.blob[k].vp_max_c <= 512u)
                                      ? s_disp_dbg.blob[k].vp_max_c : 64u;
                            s_disp_dbg.blob[k].vp_ubo_mismatch =
                                (memcmp(st->vertex_constants, s_gl.vp_ubo_cpu.vp_c, (size_t)chk * 16u) != 0) ? 1u : 0u;
                        }
                        for (int a = 0; a < 8; a++) {
                            s_disp_dbg.blob[k].va[a].en   = (u8)(st->vertex_attribs[a].enabled ? 1 : 0);
                            s_disp_dbg.blob[k].va[a].ty   = (u8)st->vertex_attribs[a].type;
                            s_disp_dbg.blob[k].va[a].sz   = (u8)st->vertex_attribs[a].size;
                            s_disp_dbg.blob[k].va[a].str  = st->vertex_attribs[a].stride;
                            s_disp_dbg.blob[k].va[a].off  = st->vertex_attribs[a].offset;
                            s_disp_dbg.blob[k].va[a].freq = st->vertex_attribs[a].frequency;
                        }
                        if (nindices > 0 && nverts <= 256u) {
                            GlAttrFetchCtx dfctx;
                            gl_prepare_attr_ctx(st, s_gl.last_min_vi, s_gl.last_min_vi + (u32)nverts - 1u, &dfctx);
                            for (u32 vi = 0; vi < 80u && vi < (u32)nverts; vi++) {
                                GlFullVert tmpv;
                                gl_emit_vert_fast(st, &dfctx, s_gl.last_min_vi + vi, &tmpv);
                                memcpy(s_disp_dbg.blob[k].all_a0[vi], tmpv.a[0], 16);
                                if (vi < 8u) {
                                    for (int a = 0; a < 3; a++) memcpy(s_disp_dbg.blob[k].v_samp[vi][a], tmpv.a[a], 16);
                                }
                            }
                        } else {
                            for (u32 vi = 0; vi < 80u && vi < (u32)nverts; vi++) {
                                memcpy(s_disp_dbg.blob[k].all_a0[vi], s_gl.vbuf[vi].a[0], 16);
                                if (vi < 8u) {
                                    for (int a = 0; a < 3; a++) memcpy(s_disp_dbg.blob[k].v_samp[vi][a], s_gl.vbuf[vi].a[a], 16);
                                }
                            }
                        }
                        for (int c = 0; c < 64; c++) {
                            memcpy(s_disp_dbg.blob[k].vc64[c], st->vertex_constants[c], 16);
                        }
                        for (int u = 0; u < 16; u++) {
                            s_disp_dbg.blob[k].utex[u].valid = s_gl.tex[u].valid ? 1u : 0u;
                            s_disp_dbg.blob[k].utex[u].u     = (u32)u;
                            s_disp_dbg.blob[k].utex[u].ea    = s_gl.tex[u].ea;
                            s_disp_dbg.blob[k].utex[u].w     = s_gl.tex[u].w;
                            s_disp_dbg.blob[k].utex[u].h     = s_gl.tex[u].h;
                            s_disp_dbg.blob[k].utex[u].fmt   = s_gl.tex[u].fmt;
                            s_disp_dbg.blob[k].utex[u].ctrl1 = s_gl.tex[u].ctrl1;
                        }
                        static const u32 kVcIdx[32] = {
                            0, 5, 12, 13, 14, 15, 24, 25,
                            26, 32, 33, 34, 35, 36, 37, 38,
                            40, 41, 42, 43, 44, 45, 46, 47,
                            48, 49, 50, 51, 52, 53, 54, 467
                        };
                        for (int c = 0; c < 32; c++) {
                            memcpy(s_disp_dbg.blob[k].vc_dump[c], st->vertex_constants[kVcIdx[c]], 16);
                        }
                        if (s_gl.tex[0].valid) {
                            s_disp_dbg.blob[k].u0_ea    = s_gl.tex[0].ea;
                            s_disp_dbg.blob[k].u0_w     = s_gl.tex[0].w;
                            s_disp_dbg.blob[k].u0_h     = s_gl.tex[0].h;
                            s_disp_dbg.blob[k].u0_fmt   = s_gl.tex[0].fmt;
                            s_disp_dbg.blob[k].u0_ctrl1 = s_gl.tex[0].ctrl1;
                            s_disp_dbg.blob[k].u0_addr  = s_gl.tex[0].addr;
                            s_disp_dbg.blob[k].u0_flt   = s_gl.tex[0].filter;
                            s_disp_dbg.blob[k].u0_is_rt = s_gl.tex[0].is_rt;
                            if (glGetTexImage && !s_gl.tex[0].is_cube && s_gl.tex[0].w > 0 && s_gl.tex[0].h > 0 &&
                                s_gl.tex[0].w <= 512u && s_gl.tex[0].h <= 512u) {
                                float* tmp = (float*)malloc((size_t)s_gl.tex[0].w * s_gl.tex[0].h * 16u);
                                if (tmp) {
                                    glActiveTexture(GL_TEXTURE0);
                                    glBindTexture(GL_TEXTURE_2D, s_gl.tex[0].tex_id);
                                    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_FLOAT, tmp);
                                    for (int sy = 0; sy < 4; sy++) {
                                        for (int sx = 0; sx < 4; sx++) {
                                            u32 tx = ((u32)sx * s_gl.tex[0].w) / 4u + s_gl.tex[0].w / 8u;
                                            u32 ty = ((u32)sy * s_gl.tex[0].h) / 4u + s_gl.tex[0].h / 8u;
                                            size_t idx = ((size_t)ty * s_gl.tex[0].w + tx) * 4u;
                                            memcpy(s_disp_dbg.blob[k].u0_grid[sy * 4 + sx], tmp + idx, 16);
                                        }
                                    }
                                    free(tmp);
                                    s_gl.last_bound_tex[0] = s_gl.tex[0].tex_id;
                                }
                            }
                        }
                    }
                    u32 soff = st->transform_program_start * 16u;
                    if (st->vp_ucode_bytes > soff + 16u) {
                        u32 av = st->vp_ucode_bytes - soff;
                        if (av > sizeof(s_disp_dbg.blob[k].vp_ucode)) av = (u32)sizeof(s_disp_dbg.blob[k].vp_ucode);
                        s_disp_dbg.blob[k].vp_ucode_len = av;
                        memcpy(s_disp_dbg.blob[k].vp_ucode, st->vp_ucode + soff, av);
                    }
                }
            }
            memcpy(s_disp_dbg.blob_prev, cur_bp, 16);
        }
    }
    if (disp_ent) {
        for (int p = 0; p < 3; p++) {
            glReadPixels(kDispPts[p][0], kDispPts[p][1], 1, 1, GL_RGBA, GL_FLOAT, disp_ent->p_after[p]);
        }
    }
    if (do_probe) {
        s_md.probe_draws++;
        u32 mask = 0u;
        float cur_px[5][4];
        for (int p = 0; p < 5; p++) {
            glReadPixels(kProbeXY[p][0], kProbeXY[p][1], 1, 1, GL_RGBA, GL_FLOAT, cur_px[p]);
            float d = fabsf(cur_px[p][0] - s_md.probe_prev[p][0]) +
                      fabsf(cur_px[p][1] - s_md.probe_prev[p][1]) +
                      fabsf(cur_px[p][2] - s_md.probe_prev[p][2]);
            if (d > 0.01f) mask |= (1u << p);
        }
        if (mask && s_md.nph < GL_MD_PHITS) {
            GlMdProbeHit* ph = &s_md.phits[s_md.nph++];
            ph->draw_idx = s_gl.prof_draws;
            ph->px_mask  = mask;
            ph->vp_hash  = prg ? prg->vp_hash : gl_peek_vs_hash(st);
            ph->fp_hash  = prg ? prg->fp_hash : 0ull;
            ph->fp_ea    = (st->shader_program && vm_base)
                ? cellGcmResolveLocated((st->shader_program & 3u) == 1u, st->shader_program & ~3u) : 0u;
            ph->vp_start  = st->transform_program_start;
            ph->vp_branch = st->transform_branch_bits;
            ph->prim      = s_gl.cur_prim ? s_gl.cur_prim : st->primitive_type;
            ph->nv        = (u32)nverts;
            ph->ni        = (u32)nindices;
            ph->cmask     = st->color_mask;
            ph->alpha_func= st->alpha_func;
            ph->alpha_ref = st->alpha_ref;
            ph->blend_en  = (u8)(st->blend_enable ? 1 : 0);
            ph->alpha_en  = (u8)(st->alpha_test_enable ? 1 : 0);
            ph->cull_en   = (u8)(st->cull_face_enable ? 1 : 0);
            ph->cull_face = st->cull_face;
            ph->front_face= st->front_face;
            memcpy(ph->old_px, s_md.probe_prev, sizeof(ph->old_px));
            memcpy(ph->new_px, cur_px, sizeof(ph->new_px));
            memcpy(ph->vc18, st->vertex_constants[18], sizeof(ph->vc18));
            memcpy(ph->a0_s, s_gl.vbuf[0].a[0], sizeof(ph->a0_s));
        }
        memcpy(s_md.probe_prev, cur_px, sizeof(cur_px));
    }
    u32 dt_ms = t_end - ts0;
    s_gl.prof_s_vbo += (ts3 - ts2);
    s_gl.prof_s_draw += (t_end - ts3);
    s_gl.prof_submit_ms += dt_ms;
    if (prg) { prg->prof_ms += dt_ms; prg->prof_calls++; }
    if (dt_ms > 100u && miss0 == s_gl.prof_prog_miss) {
        static int s_sc_cnt = 0;
        if (s_sc_cnt < 25 && ((tu1 - tu0) > 50u || (ts3 - tb0) > 50u || (t_end - ts3) > 500u)) {
            s_sc_cnt++;
            fprintf(stderr, "[SLOW-CALL #%d] vp=0x%llX fp=0x%llX nv=%zu ni=%zu pipe=%u ubo=%u use=%u buf=%u drw=%u tot=%u\n",
                    s_sc_cnt,
                    (unsigned long long)(prg ? prg->vp_hash : 0),
                    (unsigned long long)(prg ? prg->fp_hash : 0),
                    nverts, nindices,
                    (ts1 - ts0), (tu1 - tu0), (tb0 - tu1), (ts3 - tb0), (t_end - ts3), dt_ms);
            fflush(stderr);
        }
    }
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
    if (is_md_frame) {
        const u32 surf0 = st->surface_color_offset[0];
        if (!gl_is_display_buffer(surf0)) s_md.draws_3d++;
        s_md.total_rh       += s_gl.cur_rh;
        s_md.total_dis_ffff += s_gl.cur_dis_ffff;
        s_md.total_oob      += s_gl.cur_oob;

        const u64 vh = prg ? prg->vp_hash : gl_peek_vs_hash(st);
        const u64 fh = prg ? prg->fp_hash : 0ull;
        const u32 fpea = (st->shader_program && vm_base)
            ? cellGcmResolveLocated((st->shader_program & 3u) == 1u, st->shader_program & ~3u) : 0u;
        const u32 prim = s_gl.cur_prim ? s_gl.cur_prim : st->primitive_type;

        if (!s_gl.cur_a0_valid && nverts > 0) {
            for (int c = 0; c < 4; c++) {
                s_gl.cur_a0_sample[c] = s_gl.vbuf[0].a[0][c];
                s_gl.cur_a0_min[c]    = s_gl.vbuf[0].a[0][c];
                s_gl.cur_a0_max[c]    = s_gl.vbuf[0].a[0][c];
            }
            size_t step = (nverts > 64u) ? (nverts / 64u) : 1u;
            for (size_t i = 0; i < nverts; i += step) {
                for (int c = 0; c < 4; c++) {
                    float v = s_gl.vbuf[i].a[0][c];
                    if (v < s_gl.cur_a0_min[c]) s_gl.cur_a0_min[c] = v;
                    if (v > s_gl.cur_a0_max[c]) s_gl.cur_a0_max[c] = v;
                }
            }
            s_gl.cur_a0_valid = 1;
        }
        u32 attr_mask = s_gl.cur_attr_mask;
        if (!attr_mask) {
            for (int a = 0; a < 16; a++) if (st->vertex_attribs[a].enabled) attr_mask |= (1u << a);
        }
        const float* vc18 = st->vertex_constants[18];
        u32 aflags = 0u;
        if (gl_f32_nan_or_inf(vc18[0]) || gl_f32_nan_or_inf(vc18[1]) || gl_f32_nan_or_inf(vc18[2])) aflags |= 0x01u;
        if (gl_f32_nan_or_inf(s_gl.cur_a0_sample[0]) || gl_f32_nan_or_inf(s_gl.cur_a0_min[0]) ||
            gl_f32_nan_or_inf(s_gl.cur_a0_max[0])) aflags |= 0x02u;
        if (fabsf(s_gl.cur_a0_max[0]) > 50000.0f || fabsf(s_gl.cur_a0_min[0]) > 50000.0f ||
            fabsf(s_gl.cur_a0_max[1]) > 50000.0f || fabsf(s_gl.cur_a0_max[2]) > 50000.0f) aflags |= 0x04u;
        if (st->transform_program_start == 0u && !gl_is_display_buffer(surf0) &&
            (fabsf(s_gl.cur_a0_max[3]) > 256.0f || fabsf(s_gl.cur_a0_min[3]) > 256.0f)) aflags |= 0x08u;
        if (prim >= 9u || prim <= 4u) aflags |= 0x10u;
        if ((attr_mask >> 12) != 0u) aflags |= 0x20u;
        if (s_gl.cur_slow_mask != 0u) aflags |= 0x40u;
        if (s_gl.cur_oob > 0u) aflags |= 0x80u;
        if (s_gl.cur_dis_ffff > 0u) aflags |= 0x100u;

        GlMdBucket* bk = NULL;
        for (int i = 0; i < s_md.nb; i++) {
            GlMdBucket* b = &s_md.buckets[i];
            if (b->vp_hash == vh && b->fp_hash == fh && b->surf0 == surf0 &&
                b->prim == prim && b->vp_start == st->transform_program_start) {
                bk = b; break;
            }
        }
        if (!bk && s_md.nb < GL_MD_BUCKETS) {
            bk = &s_md.buckets[s_md.nb++];
            memset(bk, 0, sizeof(*bk));
            bk->vp_hash   = vh;
            bk->fp_hash   = fh;
            bk->fp_ea     = fpea;
            bk->vp_start  = st->transform_program_start;
            bk->vp_branch = st->transform_branch_bits;
            bk->surf0     = surf0;
            bk->prim      = prim;
            bk->a0_off    = st->vertex_attribs[0].offset;
            bk->a0_str    = st->vertex_attribs[0].stride;
            bk->a0_sz     = st->vertex_attribs[0].size;
            bk->a0_ty     = st->vertex_attribs[0].type;
            bk->vbase_off = st->vertex_data_base_offset;
            bk->vbase_idx = st->vertex_data_base_index;
            bk->cmask     = st->color_mask;
            bk->alpha_func= st->alpha_func;
            bk->alpha_ref = st->alpha_ref;
            bk->depth_fn  = st->depth_func;
            bk->cull_face = st->cull_face;
            bk->front_face= st->front_face;
            bk->blend_en  = (u8)(st->blend_enable ? 1 : 0);
            bk->alpha_en  = (u8)(st->alpha_test_enable ? 1 : 0);
            bk->depth_en  = (u8)(st->depth_test_enable ? 1 : 0);
            bk->depth_mk  = (u8)(st->depth_mask ? 1 : 0);
            bk->cull_en   = (u8)(st->cull_face_enable ? 1 : 0);
            memcpy(bk->vc18, vc18, sizeof(bk->vc18));
            memcpy(bk->a0_sample, s_gl.cur_a0_sample, sizeof(bk->a0_sample));
            memcpy(bk->a0_min, s_gl.cur_a0_min, sizeof(bk->a0_min));
            memcpy(bk->a0_max, s_gl.cur_a0_max, sizeof(bk->a0_max));
        }
        if (bk) {
            bk->draws++;
            bk->verts    += (u32)nverts;
            bk->inds     += (u32)nindices;
            bk->rh       += s_gl.cur_rh;
            bk->dis_ffff += s_gl.cur_dis_ffff;
            bk->oob      += s_gl.cur_oob;
            bk->slow_mask |= s_gl.cur_slow_mask;
            bk->attr_mask |= attr_mask;
            bk->anom      |= (u8)(aflags ? 1 : 0);
        }
        if (aflags && s_md.na < GL_MD_ANOMS) {
            int seen_a = 0;
            for (int k = 0; k < s_md.na; k++) {
                if (s_md.anoms[k].vp_hash == vh && s_md.anoms[k].fp_hash == fh &&
                    s_md.anoms[k].anom_flags == aflags) { seen_a = 1; break; }
            }
            if (!seen_a) {
                GlMdAnom* am = &s_md.anoms[s_md.na++];
                am->draw_idx  = s_gl.prof_draws;
                am->vp_hash   = vh; am->fp_hash = fh;
                am->start     = st->transform_program_start; am->prim = prim;
                am->nv        = (u32)nverts; am->ni = (u32)nindices;
                am->a0_off    = st->vertex_attribs[0].offset;
                am->attr_mask = attr_mask; am->slow_mask = s_gl.cur_slow_mask;
                am->rh        = s_gl.cur_rh; am->dis_ffff = s_gl.cur_dis_ffff;
                am->oob       = s_gl.cur_oob; am->anom_flags = aflags;
                memcpy(am->vc18, vc18, sizeof(am->vc18));
                memcpy(am->a0_s, s_gl.cur_a0_sample, sizeof(am->a0_s));
                memcpy(am->a0_min, s_gl.cur_a0_min, sizeof(am->a0_min));
                memcpy(am->a0_max, s_gl.cur_a0_max, sizeof(am->a0_max));
            }
        }
        if (surf0 == 0x00870000u && vh && s_md.nvp < GL_MD_VPS) {
            int seen_vp = 0;
            for (int k = 0; k < s_md.nvp; k++) if (s_md.vps[k].vp_hash == vh) { seen_vp = 1; break; }
            if (!seen_vp) {
                u32 soff = st->transform_program_start * 16u;
                if (st->vp_ucode_bytes > soff + 16u) {
                    GlMdVpDump* vd = &s_md.vps[s_md.nvp++];
                    memset(vd, 0, sizeof(*vd));
                    vd->vp_hash   = vh;
                    vd->vp_start  = st->transform_program_start;
                    vd->vp_branch = st->transform_branch_bits;
                    vd->seq_draw  = s_gl.prof_draws;
                    u32 av = st->vp_ucode_bytes - soff;
                    if (av > sizeof(vd->ucode)) av = (u32)sizeof(vd->ucode);
                    vd->avail = av;
                    memcpy(vd->ucode, st->vp_ucode + soff, av);
                    for (int c = 0; c < RSX_MAX_VERTEX_CONSTANTS && vd->vc_cnt < 24; c++) {
                        const float* vc = st->vertex_constants[c];
                        if (vc[0] != 0.0f || vc[1] != 0.0f || vc[2] != 0.0f || vc[3] != 0.0f) {
                            vd->vc_idx[vd->vc_cnt] = c;
                            memcpy(vd->vc_nz[vd->vc_cnt], vc, 16);
                            vd->vc_cnt++;
                        }
                    }
                }
            }
        }
    }
    s_gl.cur_rh = 0;
    s_gl.cur_dis_ffff = 0;
    s_gl.cur_oob = 0;
    s_gl.cur_slow_mask = 0;
    s_gl.cur_attr_mask = 0;
    s_gl.cur_a0_valid = 0;
}

static void gl_submit_triangles(const rsx_state* st, size_t nverts)
{
    if (nverts < 3) return;
    s_gl.cached_base_vert = -1;
    s_gl.cached_ebo_n = 0;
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
            EMIT_TRI(first + i, first + i + 1, first + i + 3);
            EMIT_TRI(first + i, first + i + 3, first + i + 2);
        }
        break;
    default: break;
    }
    #undef EMIT_TRI

    s_gl.cur_prim = prim;
    s_gl.last_min_vi = first;
    s_gl.last_vc_hit = 0;
    s_gl.last_ec_hit = 0;
    gl_submit_triangles(st, out_n);
}

static void gl_append_decoded_indices(u32 idx_ea, int is_u16, u32 count);

static size_t gl_triangulate_indices(u32 prim, const u32* src, size_t count,
                                     int use_restart, u32 restart_idx,
                                     u32 min_idx, u32 max_idx, u32 sub,
                                     u32* out_buf, u32* out_rh, u32* out_oob)
{
    size_t e_n = 0;
    u32 rh = 0, oob = 0;

    #define VALID_IDX(x) ((x) >= min_idx && (x) <= max_idx)
    #define EMIT_T(a, b, c) do { \
        if (VALID_IDX(a) && VALID_IDX(b) && VALID_IDX(c)) { \
            out_buf[e_n++] = (a) - sub; \
            out_buf[e_n++] = (b) - sub; \
            out_buf[e_n++] = (c) - sub; \
        } else { oob++; } \
    } while (0)

    switch (prim) {
    case RSX_PRIMITIVE_TRIANGLES: {
        u32 tv[3]; int tk = 0;
        for (size_t i = 0; i < count; i++) {
            u32 idx = src[i];
            if (use_restart && idx == restart_idx) { rh++; tk = 0; continue; }
            tv[tk++] = idx;
            if (tk == 3) {
                tk = 0;
                if (tv[0] != tv[1] && tv[1] != tv[2] && tv[0] != tv[2])
                    EMIT_T(tv[0], tv[1], tv[2]);
            }
        }
        break;
    }
    case RSX_PRIMITIVE_TRIANGLE_STRIP: {
        int strip_pos = 0;
        u32 prev0 = 0, prev1 = 0;
        for (size_t i = 0; i < count; i++) {
            u32 idx = src[i];
            if (use_restart && idx == restart_idx) { rh++; strip_pos = 0; continue; }
            if (strip_pos >= 2) {
                u32 a = prev0, b = prev1, c = idx;
                if (strip_pos & 1) { u32 t = b; b = c; c = t; }
                if (a != b && b != c && a != c) EMIT_T(a, b, c);
            }
            prev0 = prev1;
            prev1 = idx;
            strip_pos++;
        }
        break;
    }
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON: {
        u32 f0 = 0, fprev = 0; int fn = 0;
        for (size_t i = 0; i < count; i++) {
            u32 idx = src[i];
            if (use_restart && idx == restart_idx) { rh++; fn = 0; continue; }
            if (fn == 0) { f0 = idx; fn = 1; }
            else if (fn == 1) { fprev = idx; fn = 2; }
            else {
                if (f0 != fprev && fprev != idx && f0 != idx)
                    EMIT_T(f0, fprev, idx);
                fprev = idx;
            }
        }
        break;
    }
    case RSX_PRIMITIVE_QUADS: {
        u32 qv[4]; int qk = 0;
        for (size_t i = 0; i < count; i++) {
            u32 idx = src[i];
            if (use_restart && idx == restart_idx) { rh++; qk = 0; continue; }
            qv[qk++] = idx;
            if (qk == 4) {
                qk = 0;
                EMIT_T(qv[0], qv[1], qv[2]);
                EMIT_T(qv[0], qv[2], qv[3]);
            }
        }
        break;
    }
    case RSX_PRIMITIVE_QUAD_STRIP: {
        u32 qs[4]; int qsk = 0;
        for (size_t i = 0; i < count; i++) {
            u32 idx = src[i];
            if (use_restart && idx == restart_idx) { rh++; qsk = 0; continue; }
            qs[qsk++] = idx;
            if (qsk == 4) {
                EMIT_T(qs[0], qs[1], qs[3]);
                EMIT_T(qs[0], qs[3], qs[2]);
                qs[0] = qs[2];
                qs[1] = qs[3];
                qsk = 2;
            }
        }
        break;
    }
    default: break;
    }
    #undef EMIT_T
    #undef VALID_IDX

    if (out_rh)  *out_rh  = rh;
    if (out_oob) *out_oob = oob;
    return e_n;
}

void rsx_gl_flush_indexed(void)
{
    GlStaticEboEntry* fe = s_gl.fast_ecent;
    s_gl.fast_ecent = NULL;
    if (!s_gl.inited || !s_gl.ist || (!fe && s_gl.ilen < 3)) {
        s_gl.ilen = 0;
        s_gl.idx_chunks = 0;
        return;
    }
    const rsx_state* st = s_gl.ist;
    const size_t count  = fe ? (size_t)fe->count : s_gl.ilen;
    const u32 prim      = s_gl.iprim;
    const int use_restart = st->restart_index_enable ? 1 : 0;
    const u32 rmask       = s_gl.iis_u16 ? 0xFFFFu : 0xFFFFFFFFu;
    const u32 restart_idx = st->restart_index & rmask;
    const u32 idx_ea0_cur = s_gl.idx_ea0;
    const u32 idx_chunks_cur = s_gl.idx_chunks;
    s_gl.ilen = 0;
    s_gl.idx_chunks = 0;

    u32 tf0 = SDL_GetTicks();

    u32 min_idx = 0xFFFFFFFFu, max_idx = 0, dis_ffff = 0;
    if (fe) {
        min_idx = fe->min_idx;
        max_idx = fe->max_idx;
        s_gl.prof_fe_hit++;
    } else {
        for (size_t i = 0; i < count; i++) {
            u32 idx = s_gl.ibuf[i];
            if (use_restart && idx == restart_idx) continue;
            if (!use_restart && s_gl.iis_u16 && idx == 0xFFFFu) dis_ffff++;
            if (idx < min_idx) min_idx = idx;
            if (idx > max_idx) max_idx = idx;
        }
    }
    if (min_idx > max_idx) return;
    u32 tf1 = SDL_GetTicks();
    s_gl.prof_f_mm += (tf1 - tf0);

    u32 span = max_idx - min_idx + 1u;
    GlAttrFetchCtx fctx;
    gl_prepare_attr_ctx(st, min_idx, max_idx, &fctx);
    u32 tf2 = SDL_GetTicks();
    s_gl.prof_f_prep += (tf2 - tf1);

    const int diag_frame = 0;
    u32 attr_mask = 0u;
    for (int a = 0; a < 16; a++) if (st->vertex_attribs[a].enabled) attr_mask |= (1u << a);

    if (span <= 32768u && (span <= count * 4u + 64u || span <= 1024u) &&
        gl_ensure_vbuf(span) && gl_ensure_ebuf(count * 3u)) {
        if (fctx.slow_mask) s_gl.prof_slow_verts += span;
        s_gl.cached_base_vert = -1;
        int vcache_hit = 0, vcache_dyn = 0;
        GlStaticVboEntry* vcent = NULL;
        u32 vc_ea0 = 0; u64 vc_sig0 = 0, vc_sig1 = 0, vc_attr_sig = 0;
        if (fctx.slow_mask == 0 && (fctx.fast_mask & 1u) && span >= 16u && span <= 32768u &&
            span <= count * 4u + 64u && fctx.stride[0] >= 8u && s_gl.static_vao) {
            vc_ea0 = (u32)(fctx.base[0] - vm_base);
            memcpy(&vc_sig0, fctx.base[0], 8);
            memcpy(&vc_sig1, fctx.base[0] + (size_t)(span - 1u) * fctx.stride[0], 8);
            u64 vc_mid = 0;
            memcpy(&vc_mid, fctx.base[0] + (size_t)(span >> 1) * fctx.stride[0], 8);
            vc_sig0 ^= vc_mid ^ ((u64)fctx.stride[0] << 32) ^ ((u64)fctx.base_idx << 48) ^ fctx.fast_mask;
            vc_attr_sig = ((u64)fctx.type[0] << 8) | ((u64)fctx.size[0] << 16) |
                          ((u64)fctx.stride[0] << 24) | ((u64)fctx.base_idx << 40);
            for (u32 a = 1u; a < 16u; a++) {
                if (fctx.fast_mask & (1u << a)) {
                    u64 rel = (u64)(u32)(fctx.base[a] - vm_base);
                    u64 v4 = 0;
                    if (fctx.stride[a] >= 4u) {
                        u32 t4 = 0; memcpy(&t4, fctx.base[a], 4);
                        v4 = (u64)t4;
                    }
                    u64 meta = ((u64)fctx.type[a] << 32) | ((u64)fctx.size[a] << 36) | ((u64)fctx.stride[a] << 40);
                    vc_sig1     ^= (rel ^ v4 ^ meta) * (0x9E3779B97F4A7C15ull + a);
                    vc_attr_sig ^= (meta ^ rel) * (0xBF58476D1CE4E5B9ull + a);
                } else {
                    u32 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    memcpy(&c0, &st->vertex_data4f[a][0], 4);
                    memcpy(&c1, &st->vertex_data4f[a][1], 4);
                    memcpy(&c2, &st->vertex_data4f[a][2], 4);
                    memcpy(&c3, &st->vertex_data4f[a][3], 4);
                    vc_attr_sig ^= ((((u64)c0 << 32) | c1) ^ ((u64)c2 << 16) ^ c3) ^
                                   ((u64)a * 0x94D049BB133111EBull);
                }
            }
            u64 dkh = ((u64)vc_ea0 * 0x9E3779B97F4A7C15ull) ^ ((u64)min_idx * 0xBF58476D1CE4E5B9ull) ^
                      ((u64)span * 0x94D049BB133111EBull) ^ fctx.fast_mask;
            u32 dslot = (u32)(dkh ^ (dkh >> 32)) & (GL_DYN_TRACK_SIZE - 1u);
            for (u32 dp = 0; dp < 4u; dp++) {
                GlDynVboTrack* dt = &s_gl.dyn_vbo_track[(dslot + dp) & (GL_DYN_TRACK_SIZE - 1u)];
                if (dt->span == 0u) {
                    dt->ea0 = vc_ea0; dt->min_idx = min_idx; dt->span = span; dt->fast_mask = fctx.fast_mask;
                    dt->sig0 = vc_sig0; dt->sig1 = vc_sig1; dt->last_frame = (u32)s_gl.frame_count; dt->muts = 0u;
                    break;
                }
                if (dt->ea0 == vc_ea0 && dt->min_idx == min_idx && dt->span == span && dt->fast_mask == fctx.fast_mask) {
                    if (dt->muts >= 2u) { vcache_dyn = 1; break; }
                    if ((dt->sig0 != vc_sig0 || dt->sig1 != vc_sig1) && dt->last_frame != (u32)s_gl.frame_count) {
                        dt->last_frame = (u32)s_gl.frame_count;
                        dt->sig0 = vc_sig0; dt->sig1 = vc_sig1;
                        dt->muts++;
                        if (dt->muts >= 2u) vcache_dyn = 1;
                    }
                    break;
                }
            }
            if (!vcache_dyn) {
                u64 kh = ((u64)vc_ea0 * 0x9E3779B97F4A7C15ull) ^ ((u64)min_idx * 0xBF58476D1CE4E5B9ull) ^
                         ((u64)span * 0x94D049BB133111EBull) ^ ((u64)fctx.stride[0] << 32) ^ fctx.fast_mask ^
                         (vc_attr_sig * 0xBF58476D1CE4E5B9ull);
                u32 slot = (u32)(kh ^ (kh >> 32)) & (GL_STATIC_CACHE_SIZE - 1u);
                for (u32 p = 0; p < 32u; p++) {
                    GlStaticVboEntry* e = &s_gl.static_cache[(slot + p) & (GL_STATIC_CACHE_SIZE - 1u)];
                    if (!e->valid) { if (!vcent) vcent = e; break; }
                    if (e->ea0 == vc_ea0 && e->min_idx == min_idx && e->stride0 == fctx.stride[0] &&
                        e->span == span && e->fast_mask == fctx.fast_mask &&
                        e->attr_sig == vc_attr_sig && e->sig0 == vc_sig0 && e->sig1 == vc_sig1) {
                        vcent = e;
                        vcache_hit = 1;
                        break;
                    }
                }
            }
        }
        if (vcache_hit) {
            s_gl.prof_ev_vc += (SDL_GetTicks() - tf2);
            s_gl.cached_base_vert = (s32)vcent->vbo_base;
            s_gl.prof_vc_hit++;
            if (diag_frame && span > 0) {
                GlFullVert sv;
                gl_emit_vert_fast(st, &fctx, min_idx, &sv);
                for (int c = 0; c < 4; c++) {
                    s_gl.cur_a0_sample[c] = sv.a[0][c];
                    s_gl.cur_a0_min[c]    = sv.a[0][c];
                    s_gl.cur_a0_max[c]    = sv.a[0][c];
                }
                u32 step = (span > 64u) ? (span / 64u) : 1u;
                for (u32 i = 0; i < span; i += step) {
                    gl_emit_vert_fast(st, &fctx, min_idx + i, &sv);
                    for (int c = 0; c < 4; c++) {
                        if (sv.a[0][c] < s_gl.cur_a0_min[c]) s_gl.cur_a0_min[c] = sv.a[0][c];
                        if (sv.a[0][c] > s_gl.cur_a0_max[c]) s_gl.cur_a0_max[c] = sv.a[0][c];
                    }
                }
                s_gl.cur_a0_valid = 1;
            }
        } else {
            s_gl.prof_vc_miss++;
            if (fctx.slow_mask != 0 || !(fctx.fast_mask & 1u)) s_gl.prof_vc_sm++;
            else if (span < 16u || span > 32768u) {
                s_gl.prof_vc_span++;
                if (span < 16u) s_gl.prof_vc_sp_sm++;
                else s_gl.prof_vc_sp_lg++;
            }
            else if (!vcent && !vcache_dyn) s_gl.prof_vc_p4++;
            else if (!vcache_dyn && s_gl.static_vbo_pos + span > GL_STATIC_VBO_VERTS) s_gl.prof_vc_full++;
            else if (!vcache_dyn) s_gl.prof_vc_new++;
            u32 t_ev0 = SDL_GetTicks();
            s_gl.prof_ev_vc += (t_ev0 - tf2);
            s_gl.prof_ev_verts += span;
            gl_emit_verts_span(st, &fctx, min_idx, span, s_gl.vbuf);
            u32 t_ev1 = SDL_GetTicks();
            s_gl.prof_ev_span += (t_ev1 - t_ev0);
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
                vcent->last_frame = (u32)s_gl.frame_count;
                vcent->attr_sig = vc_attr_sig;
                vcent->sig0 = vc_sig0;
                vcent->sig1 = vc_sig1;
                vcent->vbo_base = (u32)s_gl.static_vbo_pos;
                vcent->valid = 1;
                s_gl.static_vbo_pos += span;
                s_gl.cached_base_vert = (s32)vcent->vbo_base;
                s_gl.prof_ev_up += (SDL_GetTicks() - t_ev1);
            }
        }
        u32 tf3 = SDL_GetTicks();
        s_gl.prof_f_emitv += (tf3 - tf2);
        s_gl.cached_ebo_n = 0;
        s_gl.cached_ebo_base = 0;
        GlStaticEboEntry* ecent = NULL;
        int ecache_hit = 0;
        u32 ep16 = (prim << 2) | (s_gl.iis_u16 ? 1u : 0u) | (use_restart ? 2u : 0u);
        u64 esig0 = 0, esig1 = 0;
        u32 rh = 0, oob = 0;
        if (fe && s_gl.cached_base_vert >= 0) {
            ecent = fe;
            ecache_hit = 1;
        } else {
            if (fe) {
                gl_append_decoded_indices(s_gl.fast_idx_ea, s_gl.fast_is_u16, s_gl.fast_count);
                s_gl.ilen = 0;
            }
            if (s_gl.cached_base_vert >= 0 && idx_chunks_cur == 1u && idx_ea0_cur && count >= 3u && s_gl.static_ebo) {
                u32 iq1 = s_gl.ibuf[count >> 2];
                u32 iq3 = s_gl.ibuf[(count * 3u) >> 2];
                esig0 = (((u64)s_gl.ibuf[0] << 32) | s_gl.ibuf[1]) ^ ((u64)iq1 * 0x9E3779B97F4A7C15ull);
                esig1 = (((u64)s_gl.ibuf[count >> 1] << 32) | s_gl.ibuf[count - 1]) ^
                        ((u64)iq3 * 0xBF58476D1CE4E5B9ull) ^ (use_restart ? (u64)restart_idx : 0ull);
                u64 eh = ((u64)idx_ea0_cur * 0x9E3779B97F4A7C15ull) ^
                         ((u64)count * 0x94D049BB133111EBull) ^ esig0 ^ esig1 ^ ep16;
                u32 eslot = (u32)(eh ^ (eh >> 32)) & (GL_STATIC_CACHE_SIZE - 1u);
                for (u32 p = 0; p < 32u; p++) {
                    GlStaticEboEntry* ee = &s_gl.static_ebo_cache[(eslot + p) & (GL_STATIC_CACHE_SIZE - 1u)];
                    if (!ee->valid) { ecent = ee; break; }
                    if (ee->idx_ea0 == idx_ea0_cur && ee->count == (u32)count && ee->min_idx == min_idx &&
                        ee->prim_u16 == ep16 && ee->sig0 == esig0 && ee->sig1 == esig1) {
                        ecent = ee;
                        ecache_hit = 1;
                        break;
                    }
                }
            }
        }
        size_t e_n = 0;
        if (ecache_hit) {
            s_gl.cached_ebo_base = ecent->ebo_base;
            s_gl.cached_ebo_n    = ecent->ebo_n;
            e_n = (size_t)ecent->ebo_n;
        } else {
            e_n = gl_triangulate_indices(prim, s_gl.ibuf, count, use_restart, restart_idx,
                                         min_idx, max_idx, min_idx, s_gl.ebuf, &rh, &oob);
            if (ecent && !ecent->valid && e_n >= 3u && s_gl.static_ebo_pos + e_n <= GL_STATIC_EBO_INDS) {
                glBindBuffer(GL_COPY_WRITE_BUFFER, s_gl.static_ebo);
                glBufferSubData(GL_COPY_WRITE_BUFFER, (GLintptr)(s_gl.static_ebo_pos * sizeof(u32)),
                                (GLsizeiptr)(e_n * sizeof(u32)), s_gl.ebuf);
                glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
                ecent->idx_ea0  = idx_ea0_cur;
                ecent->count    = (u32)count;
                ecent->min_idx  = min_idx;
                ecent->max_idx  = max_idx;
                ecent->prim_u16 = ep16;
                ecent->sig0     = esig0;
                ecent->sig1     = esig1;
                ecent->ebo_base = (u32)s_gl.static_ebo_pos;
                ecent->ebo_n    = (u32)e_n;
                ecent->valid    = 1;
                s_gl.static_ebo_pos += e_n;
                s_gl.cached_ebo_base = ecent->ebo_base;
                s_gl.cached_ebo_n    = ecent->ebo_n;
            }
        }
        s_gl.prof_fetch_ms += (SDL_GetTicks() - tf0);
        if (e_n >= 3) {
            s_gl.cur_prim = prim;
            s_gl.cur_rh = rh;
            s_gl.cur_dis_ffff = dis_ffff;
            s_gl.cur_oob = oob;
            s_gl.cur_slow_mask = fctx.slow_mask;
            s_gl.cur_attr_mask = attr_mask;
            s_gl.last_min_vi = min_idx;
            s_gl.last_vc_hit = (u32)(s_gl.cached_base_vert >= 0);
            s_gl.last_ec_hit = (u32)ecache_hit;
            gl_submit_common(st, span, e_n);
        }
        return;
    }

    if (fe) {
        gl_append_decoded_indices(s_gl.fast_idx_ea, s_gl.fast_is_u16, s_gl.fast_count);
        s_gl.ilen = 0;
    }
    if (!gl_ensure_ebuf(count * 3u) || !gl_ensure_vbuf(count * 3u)) return;

    u32 rh = 0, oob = 0;
    size_t out_n = gl_triangulate_indices(prim, s_gl.ibuf, count, use_restart, restart_idx,
                                          min_idx, max_idx, 0u, s_gl.ebuf, &rh, &oob);
    for (size_t k = 0; k < out_n; k++) {
        gl_emit_vert_fast(st, &fctx, s_gl.ebuf[k], &s_gl.vbuf[k]);
    }
    s_gl.prof_fetch_ms += (SDL_GetTicks() - tf0);

    if (out_n >= 3) {
        s_gl.cur_prim = prim;
        s_gl.cur_rh = rh;
        s_gl.cur_dis_ffff = dis_ffff;
        s_gl.cur_oob = oob;
        s_gl.cur_slow_mask = fctx.slow_mask;
        s_gl.cur_attr_mask = attr_mask;
        gl_submit_triangles(st, out_n);
    }
}

static inline u32 gl_read_be_idx(const u8* src, int is_u16, u32 k)
{
    if (is_u16) {
        u16 v;
        memcpy(&v, src + k * 2u, 2);
        return (u32)__builtin_bswap16(v);
    } else {
        u32 v;
        memcpy(&v, src + k * 4u, 4);
        return __builtin_bswap32(v);
    }
}

static void gl_append_decoded_indices(u32 idx_ea, int is_u16, u32 count)
{
    if (s_gl.ilen + count > s_gl.icap) {
        size_t ncap = s_gl.icap ? s_gl.icap : 4096;
        while (ncap < s_gl.ilen + count) ncap *= 2;
        u32* nb = (u32*)realloc(s_gl.ibuf, ncap * sizeof(u32));
        if (!nb) return;
        s_gl.ibuf = nb;
        s_gl.icap = ncap;
    }
    const u8* src = vm_base + idx_ea;
    u32* dst = s_gl.ibuf + s_gl.ilen;
    if (is_u16) {
        for (u32 k = 0; k < count; k++) {
            u16 v;
            memcpy(&v, src + k * 2u, 2);
            dst[k] = (u32)__builtin_bswap16(v);
        }
    } else {
        for (u32 k = 0; k < count; k++) {
            u32 v;
            memcpy(&v, src + k * 4u, 4);
            dst[k] = __builtin_bswap32(v);
        }
    }
    s_gl.ilen += count;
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

    if (s_gl.fast_ecent) {
        gl_append_decoded_indices(s_gl.fast_idx_ea, s_gl.fast_is_u16, s_gl.fast_count);
        s_gl.fast_ecent = NULL;
    } else if (s_gl.ilen == 0 && count >= 3u && s_gl.static_ebo) {
        const u8* src = vm_base + idx_ea;
        const int use_restart = st->restart_index_enable ? 1 : 0;
        const u32 rmask       = is_u16 ? 0xFFFFu : 0xFFFFFFFFu;
        const u32 restart_idx = st->restart_index & rmask;
        u32 iq1 = gl_read_be_idx(src, is_u16, count >> 2);
        u32 iq3 = gl_read_be_idx(src, is_u16, (count * 3u) >> 2);
        u64 esig0 = (((u64)gl_read_be_idx(src, is_u16, 0) << 32) | gl_read_be_idx(src, is_u16, 1)) ^
                    ((u64)iq1 * 0x9E3779B97F4A7C15ull);
        u64 esig1 = (((u64)gl_read_be_idx(src, is_u16, count >> 1) << 32) | gl_read_be_idx(src, is_u16, count - 1u)) ^
                    ((u64)iq3 * 0xBF58476D1CE4E5B9ull) ^ (use_restart ? (u64)restart_idx : 0ull);
        u32 ep16 = (prim << 2) | (is_u16 ? 1u : 0u) | (use_restart ? 2u : 0u);
        u64 eh = ((u64)idx_ea * 0x9E3779B97F4A7C15ull) ^
                 ((u64)count * 0x94D049BB133111EBull) ^ esig0 ^ esig1 ^ ep16;
        u32 eslot = (u32)(eh ^ (eh >> 32)) & (GL_STATIC_CACHE_SIZE - 1u);
        for (u32 p = 0; p < 32u; p++) {
            GlStaticEboEntry* ee = &s_gl.static_ebo_cache[(eslot + p) & (GL_STATIC_CACHE_SIZE - 1u)];
            if (!ee->valid) break;
            if (ee->idx_ea0 == idx_ea && ee->count == count &&
                ee->prim_u16 == ep16 && ee->sig0 == esig0 && ee->sig1 == esig1) {
                s_gl.fast_ecent  = ee;
                s_gl.fast_idx_ea = idx_ea;
                s_gl.fast_count  = count;
                s_gl.fast_is_u16 = is_u16;
                s_gl.idx_ea0     = idx_ea;
                s_gl.idx_chunks  = 1;
                s_gl.iprim       = prim;
                s_gl.iis_u16     = is_u16;
                s_gl.ist         = st;
                return;
            }
        }
    }

    if (s_gl.ilen == 0) {
        s_gl.idx_ea0 = idx_ea;
        s_gl.idx_chunks = 1;
    } else {
        s_gl.idx_chunks++;
    }

    gl_append_decoded_indices(idx_ea, is_u16, count);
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
    for (int a = 0; a < 16; a++) {
        if (st->vertex_attribs[a].enabled && st->vertex_attribs[a].size > 0) {
            const u8* p = vptr + offsets[a];
            u32 sz = st->vertex_attribs[a].size;
            u32 tp = st->vertex_attribs[a].type;
            out->a[a][0] = 0.0f; out->a[a][1] = 0.0f; out->a[a][2] = 0.0f; out->a[a][3] = 1.0f;
            if (tp == 6) {
                u32 word; memcpy(&word, p, 4);
                word = __builtin_bswap32(word);
                s32 x = (s32)(word & 0x7FFu);
                s32 y = (s32)((word >> 11) & 0x7FFu);
                s32 z = (s32)((word >> 22) & 0x3FFu);
                if (x & 0x400) x -= 0x800;
                if (y & 0x400) y -= 0x800;
                if (z & 0x200) z -= 0x400;
                out->a[a][0] = (float)x * (1.0f / 1023.0f);
                out->a[a][1] = (float)y * (1.0f / 1023.0f);
                out->a[a][2] = (float)z * (1.0f / 511.0f);
                out->a[a][3] = 1.0f;
            } else {
                for (u32 c = 0; c < sz && c < 4; c++) {
                    if (tp == 2)      out->a[a][c] = rd_be_f32(p + c * 4u);
                    else if (tp == 3) out->a[a][c] = gl_rd_half_be(p + c * 2u);
                    else if (tp == 4) out->a[a][c] = (float)p[c] / 255.0f;
                    else if (tp == 7) out->a[a][c] = (float)p[c];
                    else if (tp == 1) out->a[a][c] = (float)(int16_t)(((u32)p[c * 2u] << 8) | p[c * 2u + 1]) / 32767.0f;
                    else if (tp == 5) out->a[a][c] = (float)(int16_t)(((u32)p[c * 2u] << 8) | p[c * 2u + 1]);
                }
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
    case RSX_PRIMITIVE_QUAD_STRIP:
        for (u32 i = 0; i + 3 < count; i += 2) {
            EMIT_INL(i, i + 1, i + 3);
            EMIT_INL(i, i + 3, i + 2);
        }
        break;
    default: break;
    }
    #undef EMIT_INL

    s_gl.cur_prim = prim;
    s_gl.last_min_vi = 0;
    s_gl.last_vc_hit = 0;
    s_gl.last_ec_hit = 0;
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
    case RSX_PRIMITIVE_QUAD_STRIP:
        for (u32 i = 0; i + 3 < count; i += 2) {
            EMIT_IMM(i, i + 1, i + 3);
            EMIT_IMM(i, i + 3, i + 2);
        }
        break;
    default: break;
    }
    #undef EMIT_IMM

    s_gl.cur_prim = prim;
    s_gl.last_min_vi = 0;
    s_gl.last_vc_hit = 0;
    s_gl.last_ec_hit = 0;
    gl_submit_triangles(st, out_n);
}

static uint32_t s_acc_menu_draws = 0, s_acc_menu_verts = 0;
static uint32_t s_acc_menu_fetch = 0, s_acc_menu_sub   = 0;
static uint32_t s_acc_menu_prg   = 0, s_acc_menu_tex   = 0;

void rsx_gl_take_menu_prof(u32* draws, u32* verts, u32* fetch_ms, u32* submit_ms, u32* prg_ms, u32* tex_ms)
{
    if (draws)     *draws     = __atomic_exchange_n(&s_acc_menu_draws, 0u, __ATOMIC_RELAXED);
    if (verts)     *verts     = __atomic_exchange_n(&s_acc_menu_verts, 0u, __ATOMIC_RELAXED);
    if (fetch_ms)  *fetch_ms  = __atomic_exchange_n(&s_acc_menu_fetch, 0u, __ATOMIC_RELAXED);
    if (submit_ms) *submit_ms = __atomic_exchange_n(&s_acc_menu_sub,   0u, __ATOMIC_RELAXED);
    if (prg_ms)    *prg_ms    = __atomic_exchange_n(&s_acc_menu_prg,   0u, __ATOMIC_RELAXED);
    if (tex_ms)    *tex_ms    = __atomic_exchange_n(&s_acc_menu_tex,   0u, __ATOMIC_RELAXED);
}

static void gl_present(void* ud, u32 buffer_id)
{
    (void)ud; (void)buffer_id;
    if (!s_gl.inited) return;
    if (s_gl.prof_draws > 50 || s_gl.prof_submit_ms > 100 || s_gl.prof_tex_ms > 100) {
        fprintf(stderr, "[GL-PROF] draws=%u verts=%u rt_binds=%u tex_up=%u(%ums) fetch=%ums(mm=%u,pr=%u,ev=%u[vc=%u,sp=%u(fl=%u,at=%u),up=%u]@%uv,vc=%u/%u@%zu,fe=%u@%zu[sm=%u,sp=%u(%u/%u),p4=%u,nw=%u,fl=%u]) submit=%ums(prg=%u[%u/%u/%u],vbo=%u(u=%u[%u/%zuK/%u/%u],f=%u/%zuK/%u,p=%u,b=%u),drw=%u,miss=%u) skip_v0=%u\n",
                s_gl.prof_draws, s_gl.prof_verts, s_gl.prof_rt_binds,
                s_gl.prof_tex_uploads, s_gl.prof_tex_ms, s_gl.prof_fetch_ms,
                s_gl.prof_f_mm, s_gl.prof_f_prep, s_gl.prof_f_emitv,
                s_gl.prof_ev_vc, s_gl.prof_ev_span, s_gl.prof_ev_fill, s_gl.prof_ev_attr, s_gl.prof_ev_up, s_gl.prof_ev_verts,
                s_gl.prof_vc_hit, s_gl.prof_vc_miss, s_gl.static_vbo_pos,
                s_gl.prof_fe_hit, s_gl.static_ebo_pos,
                s_gl.prof_vc_sm, s_gl.prof_vc_span, s_gl.prof_vc_sp_sm, s_gl.prof_vc_sp_lg,
                s_gl.prof_vc_p4, s_gl.prof_vc_new, s_gl.prof_vc_full,
                s_gl.prof_submit_ms, s_gl.prof_s_prog, s_gl.prof_p_vs, s_gl.prof_p_fs, s_gl.prof_p_lk,
                s_gl.prof_s_vbo, s_gl.prof_s_ubo, s_gl.prof_ubo_cnt, s_gl.prof_ubo_bytes >> 10, s_gl.prof_ubo_wraps, s_gl.prof_ubo_orph,
                s_gl.prof_fpu_cnt, s_gl.prof_fpu_bytes >> 10, s_gl.prof_fpu_wraps,
                s_gl.prof_s_use, s_gl.prof_s_buf,
                s_gl.prof_s_draw, s_gl.prof_prog_miss,
                s_gl.prof_skip_v0);
        if (s_gl.prof_ev_attr > 100u) {
            double f_ms = 1000.0 / (double)SDL_GetPerformanceFrequency();
            fprintf(stderr, "  [GL-ATTR-TYPES] t1=%.1f(%u) t2=%.1f(%u) t3=%.1f(%u) t4=%.1f(%u) t5=%.1f(%u) t6=%.1f(%u) t7=%.1f(%u)\n",
                    s_gl.prof_ev_t[1] * f_ms, s_gl.prof_ev_tc[1],
                    s_gl.prof_ev_t[2] * f_ms, s_gl.prof_ev_tc[2],
                    s_gl.prof_ev_t[3] * f_ms, s_gl.prof_ev_tc[3],
                    s_gl.prof_ev_t[4] * f_ms, s_gl.prof_ev_tc[4],
                    s_gl.prof_ev_t[5] * f_ms, s_gl.prof_ev_tc[5],
                    s_gl.prof_ev_t[6] * f_ms, s_gl.prof_ev_tc[6],
                    s_gl.prof_ev_t[7] * f_ms, s_gl.prof_ev_tc[7]);
        }
        for (int top = 0; top < 3; top++) {
            int best = -1;
            for (int i = 0; i < GL_PROG_CACHE_SIZE; i++) {
                if ((s_gl.prog_cache[i].prog || s_gl.prog_cache[i].vs_sep) && s_gl.prog_cache[i].prof_ms > 0) {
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
    {
        const int save_m1   = (!s_disp_dbg.did_menu  && s_gl.frame_count == 1100u && s_disp_dbg.frame_id == s_gl.frame_count && s_disp_dbg.ndisp > 0);
        const int save_m2   = (!s_disp_dbg.did_menu2 && s_gl.frame_count == 1250u && s_disp_dbg.frame_id == s_gl.frame_count && s_disp_dbg.ndisp > 0);
        const int save_3d   = (!s_disp_dbg.did_3d    && s_disp_dbg.frame_id == s_gl.frame_count && s_disp_dbg.ndisp > 0 && s_disp_dbg.draws_3d >= 220u);
        const int save_late = (!s_disp_dbg.did_late  && s_gl.frame_count >= 1460u && s_disp_dbg.frame_id == s_gl.frame_count && s_disp_dbg.ndisp > 0 && s_disp_dbg.draws_3d >= 200u);
        if (save_m1 || save_m2 || save_3d || save_late) {
            const char* tag = save_late ? "LATE_3D" : (save_3d ? "3D" : (save_m2 ? "MENU_950" : "MENU_700"));
            FILE* df = fopen("sdmc:/switch/ratchet_tod/disp_diag.txt", s_disp_dbg.opened ? "a" : "w");
            if (df) {
                s_disp_dbg.opened = 1;
                fprintf(df, "\n=== %s frame=%llu draws_3d=%u draws_disp=%u ndisp=%d ===\n",
                        tag, (unsigned long long)s_gl.frame_count,
                        s_disp_dbg.draws_3d, s_disp_dbg.draws_disp, s_disp_dbg.ndisp);
                for (int i = 0; i < s_disp_dbg.nrts; i++) {
                    const GlDbgRtInfo* ri = &s_disp_dbg.rts[i];
                    fprintf(df, "  RT off=0x%X sf=0x%X %ux%u int=0x%X draws=%u\n",
                            ri->off, ri->sf_fmt, ri->w, ri->h, (u32)ri->int_fmt, ri->draws);
                }
                for (int i = 0; i < s_disp_dbg.nsky; i++) {
                    fprintf(df, "  PROBE@%u: top(480,100)=(%.3f,%.3f,%.3f,%.3f) blob(480,260)=(%.3f,%.3f,%.3f,%.3f)\n",
                            s_disp_dbg.sky[i].draw_idx,
                            s_disp_dbg.sky[i].px[0], s_disp_dbg.sky[i].px[1], s_disp_dbg.sky[i].px[2], s_disp_dbg.sky[i].px[3],
                            s_disp_dbg.sky[i].blob_px[0], s_disp_dbg.sky[i].blob_px[1], s_disp_dbg.sky[i].blob_px[2], s_disp_dbg.sky[i].blob_px[3]);
                }
                if (s_disp_dbg.blob_stage == 0 && s_disp_dbg.nsky > 0) {
                    fprintf(df, "  BLOB_WIN_LO=%u\n", s_disp_dbg.blob_win_lo);
                }
                for (int i = 0; i < s_disp_dbg.nanoms; i++) {
                    fprintf(df, "  ANOM drw=%u prim=%u nv=%u ni=%u rh=%u df=%u oob=%u off=0x%X vp=0x%llX fp=0x%llX a0=(%.2f,%.2f,%.2f,%.2f)\n",
                            s_disp_dbg.anom[i].draw_idx, s_disp_dbg.anom[i].prim, s_disp_dbg.anom[i].nv, s_disp_dbg.anom[i].ni,
                            s_disp_dbg.anom[i].rh, s_disp_dbg.anom[i].df, s_disp_dbg.anom[i].oob, s_disp_dbg.anom[i].a0_off,
                            (unsigned long long)s_disp_dbg.anom[i].vp, (unsigned long long)s_disp_dbg.anom[i].fp,
                            s_disp_dbg.anom[i].a0s[0], s_disp_dbg.anom[i].a0s[1], s_disp_dbg.anom[i].a0s[2], s_disp_dbg.anom[i].a0s[3]);
                }
                for (int i = 0; i < s_disp_dbg.ndisp; i++) {
                    const GlDbgDispDraw* d = &s_disp_dbg.disp[i];
                    fprintf(df, "  D%02d drw=%u %s surf=0x%X sf=0x%X nv=%zu ni=%zu vp=%u,%llX fp=0x%X,%llX bl=(%u eq=0x%X s=0x%X d=0x%X) al=(%u 0x%X %u) cm=0x%X texop=0x%X unnorm=0x%X\n",
                            i, d->draw_idx, d->is_fb ? "FB" : "FP", d->surf, d->sf_fmt, d->nv, d->ni,
                            d->vp_start, (unsigned long long)d->vp_hash, d->fp_ea, (unsigned long long)d->fp_hash,
                            d->bl_en, d->bl_eq, d->bl_sf, d->bl_df, d->al_en, d->al_func, d->al_ref,
                            d->cmask, d->texop, d->unnorm);
                    if (d->has_u0_px) {
                        fprintf(df, "    u0_rt(240,352)=(%.3f,%.3f,%.3f,%.3f)\n",
                                d->u0_px[0], d->u0_px[1], d->u0_px[2], d->u0_px[3]);
                    }
                    for (int t = 0; t < d->nu; t++) {
                        fprintf(df, "    u%u: tid=%u rt=%u ea=0x%X dim=%ux%u fmt=0x%X ctrl1=0x%X addr=0x%X flt=0x%X op=0x%X\n",
                                d->tex[t].u, d->tex[t].tid, d->tex[t].is_rt, d->tex[t].ea,
                                d->tex[t].dw, d->tex[t].dh, d->tex[t].fmt, d->tex[t].ctrl1,
                                d->tex[t].addr, d->tex[t].flt, d->tex[t].op);
                    }
                    fprintf(df, "    px(320,360)=(%.3f,%.3f,%.3f,%.3f)->(%.3f,%.3f,%.3f,%.3f) btn(640,120)=(%.3f,%.3f,%.3f,%.3f)->(%.3f,%.3f,%.3f,%.3f) px(960,360)=(%.3f,%.3f,%.3f,%.3f)->(%.3f,%.3f,%.3f,%.3f)\n",
                            d->p_before[0][0], d->p_before[0][1], d->p_before[0][2], d->p_before[0][3],
                            d->p_after[0][0], d->p_after[0][1], d->p_after[0][2], d->p_after[0][3],
                            d->p_before[1][0], d->p_before[1][1], d->p_before[1][2], d->p_before[1][3],
                            d->p_after[1][0], d->p_after[1][1], d->p_after[1][2], d->p_after[1][3],
                            d->p_before[2][0], d->p_before[2][1], d->p_before[2][2], d->p_before[2][3],
                            d->p_after[2][0], d->p_after[2][1], d->p_after[2][2], d->p_after[2][3]);
                }
                if ((save_3d || save_late) && vm_base && s_gl.state) {
                    u32 seen_fp[8]; int nfp = 0;
                    for (int i = 0; i < s_disp_dbg.ndisp && nfp < 8; i++) {
                        u32 ea = s_disp_dbg.disp[i].fp_ea;
                        if (!ea || ea >= 0x5C000000u) continue;
                        int dup = 0;
                        for (int k = 0; k < nfp; k++) if (seen_fp[k] == ea) { dup = 1; break; }
                        if (dup) continue;
                        seen_fp[nfp++] = ea;
                        u32 udim[16][2]; memset(udim, 0, sizeof(udim));
                        for (int t = 0; t < s_disp_dbg.disp[i].nu; t++) {
                            u32 u = s_disp_dbg.disp[i].tex[t].u;
                            if (u < 16u) { udim[u][0] = s_disp_dbg.disp[i].tex[t].dw; udim[u][1] = s_disp_dbg.disp[i].tex[t].dh; }
                        }
                        u32 fpb = rsx_fp_program_size(vm_base + ea, 16384u);
                        fprintf(df, "\n=== DISP_FP#%d fp_ea=0x%X hash=0x%llX unnorm=0x%X bytes=%u ===\n",
                                i, ea, (unsigned long long)s_disp_dbg.disp[i].fp_hash, s_disp_dbg.disp[i].unnorm, fpb);
                        rsx_fp_constant_block fc;
                        int nfc = rsx_fp_collect_constants(vm_base + ea, 16384u, &fc);
                        for (int c = 0; c < nfc && c < 12; c++) {
                            fprintf(df, "  fc[%d]=(%.4g, %.4g, %.4g, %.4g)\n", c, fc.values[c][0], fc.values[c][1], fc.values[c][2], fc.values[c][3]);
                        }
                        char* fglsl = rsx_fp_hlsl_to_glsl430(vm_base + ea, fpb, s_gl.state->shader_control, s_disp_dbg.disp[i].unnorm, udim);
                        if (fglsl) { fprintf(df, "%s\n", fglsl); free(fglsl); }
                    }
                }
                fclose(df);
            }
            if (save_m1)   s_disp_dbg.did_menu  = 1;
            if (save_m2)   s_disp_dbg.did_menu2 = 1;
            if (save_3d)   s_disp_dbg.did_3d    = 1;
            if (save_late) s_disp_dbg.did_late  = 1;
        }
        if (s_disp_dbg.blob_stage == 0 && s_disp_dbg.did_3d && s_disp_dbg.frame_id == s_gl.frame_count && s_disp_dbg.nsky > 0) {
            if (!s_disp_dbg.blob_win_lo && s_disp_dbg.nsky > 1) s_disp_dbg.blob_win_lo = 1;
            s_disp_dbg.blob_stage = 1;
            s_disp_dbg.blob_det_idx = -1;
            s_disp_dbg.nblob = 0;
        } else if (s_disp_dbg.blob_stage == 1 && s_disp_dbg.frame_id == s_gl.frame_count && s_disp_dbg.draws_3d >= 200u) {
            FILE* bf = fopen("sdmc:/switch/ratchet_tod/disp_diag.txt", s_disp_dbg.opened ? "a" : "w");
            if (bf) {
                s_disp_dbg.opened = 1;
                fprintf(bf, "\n=== BLOB_EXACT frame=%llu win_lo=%u nhits=%d ===\n",
                        (unsigned long long)s_gl.frame_count, s_disp_dbg.blob_win_lo, s_disp_dbg.nblob);
                for (int si = 0; si < s_disp_dbg.nsky; si++) {
                    fprintf(bf, "  SKY@%u: top=(%.3f,%.3f,%.3f) blob=(%.3f,%.3f,%.3f)\n",
                            s_disp_dbg.sky[si].draw_idx,
                            s_disp_dbg.sky[si].px[0], s_disp_dbg.sky[si].px[1], s_disp_dbg.sky[si].px[2],
                            s_disp_dbg.sky[si].blob_px[0], s_disp_dbg.sky[si].blob_px[1], s_disp_dbg.sky[si].blob_px[2]);
                }
                for (int i = 0; i < s_disp_dbg.nblob; i++) {
                    fprintf(bf, "  B#%02d drw3d=%u prim=%u nv=%u ni=%u vp=%u/0x%llX br=0x%X fp=0x%X/0x%llX bl=%u(%X/%X) al=%u(%X/%u) cu=%u cm=0x%X a0=0x%X (%.2f,%.2f,%.2f,%.2f) -> (%.3f,%.3f,%.3f)->(%.3f,%.3f,%.3f)\n",
                            i, s_disp_dbg.blob[i].draw_idx, s_disp_dbg.blob[i].prim, s_disp_dbg.blob[i].nv, s_disp_dbg.blob[i].ni,
                            s_disp_dbg.blob[i].vp_start, (unsigned long long)s_disp_dbg.blob[i].vp, s_disp_dbg.blob[i].vp_branch,
                            s_disp_dbg.blob[i].fp_ea, (unsigned long long)s_disp_dbg.blob[i].fp,
                            s_disp_dbg.blob[i].bl_en, s_disp_dbg.blob[i].bl_sf, s_disp_dbg.blob[i].bl_df,
                            s_disp_dbg.blob[i].al_en, s_disp_dbg.blob[i].al_fn, s_disp_dbg.blob[i].al_ref,
                            s_disp_dbg.blob[i].cu_en, s_disp_dbg.blob[i].cmask, s_disp_dbg.blob[i].a0_off,
                            s_disp_dbg.blob[i].a0s[0], s_disp_dbg.blob[i].a0s[1], s_disp_dbg.blob[i].a0s[2], s_disp_dbg.blob[i].a0s[3],
                            s_disp_dbg.blob[i].old_px[0], s_disp_dbg.blob[i].old_px[1], s_disp_dbg.blob[i].old_px[2],
                            s_disp_dbg.blob[i].new_px[0], s_disp_dbg.blob[i].new_px[1], s_disp_dbg.blob[i].new_px[2]);
                    if (i == s_disp_dbg.blob_det_idx || (s_disp_dbg.blob_det_idx < 0 && i == 0)) {
                        fprintf(bf, "    vp_max_c=%u ubo_mm=%u static=%u(bv=%u,min_vi=%u,vch=%u,ech=%u) vbo_off=0x%X vbase_idx=%u dp=(%u,0x%X,%u)\n",
                                s_disp_dbg.blob[i].vp_max_c, s_disp_dbg.blob[i].vp_ubo_mismatch,
                                s_disp_dbg.blob[i].was_static, s_disp_dbg.blob[i].base_vert,
                                s_disp_dbg.blob[i].min_vi, s_disp_dbg.blob[i].vc_hit, s_disp_dbg.blob[i].ec_hit,
                                s_disp_dbg.blob[i].vbase_off, s_disp_dbg.blob[i].vbase_idx,
                                s_disp_dbg.blob[i].dp_en, s_disp_dbg.blob[i].dp_fn, s_disp_dbg.blob[i].dp_mk);
                        fprintf(bf, "    vp_ps=(%.4g,%.4g,%.4g,%.4g) vp_po=(%.4g,%.4g,%.4g,%.4g)\n",
                                s_disp_dbg.blob[i].vp_ps[0], s_disp_dbg.blob[i].vp_ps[1], s_disp_dbg.blob[i].vp_ps[2], s_disp_dbg.blob[i].vp_ps[3],
                                s_disp_dbg.blob[i].vp_po[0], s_disp_dbg.blob[i].vp_po[1], s_disp_dbg.blob[i].vp_po[2], s_disp_dbg.blob[i].vp_po[3]);
                        fprintf(bf, "    gl_vp=(%d,%d,%d,%d) vao=%u(vbo=%u,str=%u,ebo=%u) ub0=%u(off=%u,sz=%d,blk=%d) vc_mm=(20:%u,64:%u) pipe=%u(vs=%u/%u,fs=%u/%u,cur=%u) fbo=(%u/%u) va0=(en=%u,sz=%u,ty=0x%X,nm=%u,div=%u,ptr=0x%X) pr=%u err=0x%X scis=%u(%d,%d,%d,%d)\n",
                                s_disp_dbg.blob[i].vp4[0], s_disp_dbg.blob[i].vp4[1], s_disp_dbg.blob[i].vp4[2], s_disp_dbg.blob[i].vp4[3],
                                s_disp_dbg.blob[i].vao_b, s_disp_dbg.blob[i].va0_buf, s_disp_dbg.blob[i].va0_str, s_disp_dbg.blob[i].ebo_b,
                                s_disp_dbg.blob[i].ub0, s_disp_dbg.blob[i].ubs0, s_disp_dbg.blob[i].ub0_sz, s_disp_dbg.blob[i].ub_blk_bind,
                                s_disp_dbg.blob[i].gpu_vc_mm, s_disp_dbg.blob[i].gvc64_mm,
                                s_disp_dbg.blob[i].ppb, s_disp_dbg.blob[i].p_vs, s_disp_dbg.blob[i].exp_vs,
                                s_disp_dbg.blob[i].p_fs, s_disp_dbg.blob[i].exp_fs, s_disp_dbg.blob[i].curp,
                                s_disp_dbg.blob[i].dfbo_b, s_disp_dbg.blob[i].rfbo_b,
                                s_disp_dbg.blob[i].va0_en, s_disp_dbg.blob[i].va0_sz, s_disp_dbg.blob[i].va0_ty,
                                s_disp_dbg.blob[i].va0_norm, s_disp_dbg.blob[i].va0_div, s_disp_dbg.blob[i].va0_ptr,
                                s_disp_dbg.blob[i].prim_rst, s_disp_dbg.blob[i].gl_err,
                                s_disp_dbg.blob[i].sciss_en, s_disp_dbg.blob[i].sciss4[0], s_disp_dbg.blob[i].sciss4[1],
                                s_disp_dbg.blob[i].sciss4[2], s_disp_dbg.blob[i].sciss4[3]);
                        if (s_disp_dbg.blob[i].repro_ran) {
                            static const char* kReproNames[4] = { "T0_static_bv", "T1_fresh_bv0", "T2_mono_bv0", "T3_arrays" };
                            for (int ri = 0; ri < 4; ri++) {
                                fprintf(bf, "    REPRO %s: px480_260=(%.3f,%.3f,%.3f,%.3f) px543_415=(%.3f,%.3f,%.3f,%.3f)\n",
                                        kReproNames[ri],
                                        s_disp_dbg.blob[i].repro_px[ri][0][0], s_disp_dbg.blob[i].repro_px[ri][0][1],
                                        s_disp_dbg.blob[i].repro_px[ri][0][2], s_disp_dbg.blob[i].repro_px[ri][0][3],
                                        s_disp_dbg.blob[i].repro_px[ri][1][0], s_disp_dbg.blob[i].repro_px[ri][1][1],
                                        s_disp_dbg.blob[i].repro_px[ri][1][2], s_disp_dbg.blob[i].repro_px[ri][1][3]);
                            }
                            fprintf(bf, "    PROBE_A ok=%u cov=%u box=(%.0f..%.0f, %.0f..%.0f) p480=(pid=%.0f,z=%.4f,w=%.2f,u=%.3f) p543=(pid=%.0f,z=%.4f,w=%.2f,u=%.3f) t2=(%.2f,%.2f,%.2f) pid480_vi=(%d,%d,%d)\n",
                                    s_disp_dbg.blob[i].pa_ok, s_disp_dbg.blob[i].pa_cov_px,
                                    s_disp_dbg.blob[i].pa_box[0], s_disp_dbg.blob[i].pa_box[1],
                                    s_disp_dbg.blob[i].pa_box[2], s_disp_dbg.blob[i].pa_box[3],
                                    s_disp_dbg.blob[i].pa_480[0], s_disp_dbg.blob[i].pa_480[1],
                                    s_disp_dbg.blob[i].pa_480[2], s_disp_dbg.blob[i].pa_480[3],
                                    s_disp_dbg.blob[i].pa_543[0], s_disp_dbg.blob[i].pa_543[1],
                                    s_disp_dbg.blob[i].pa_543[2], s_disp_dbg.blob[i].pa_543[3],
                                    s_disp_dbg.blob[i].pa_480_t2[0], s_disp_dbg.blob[i].pa_480_t2[1], s_disp_dbg.blob[i].pa_480_t2[2],
                                    s_disp_dbg.blob[i].pa_480_vi[0], s_disp_dbg.blob[i].pa_480_vi[1], s_disp_dbg.blob[i].pa_480_vi[2]);
                            fprintf(bf, "    PROBE_B vs_len=%u vs_mm=%u ok=%u n=%u box=(%.1f..%.1f, %.1f..%.1f) w=(%.2f..%.2f) bad_vi=%d\n",
                                    s_disp_dbg.blob[i].vs_src_len, s_disp_dbg.blob[i].vs_src_mm,
                                    s_disp_dbg.blob[i].pb_ok, s_disp_dbg.blob[i].pb_hits,
                                    s_disp_dbg.blob[i].pb_box[0], s_disp_dbg.blob[i].pb_box[1],
                                    s_disp_dbg.blob[i].pb_box[2], s_disp_dbg.blob[i].pb_box[3],
                                    s_disp_dbg.blob[i].pb_w[0], s_disp_dbg.blob[i].pb_w[1],
                                    s_disp_dbg.blob[i].pb_bad_vi);
                            fprintf(bf, "      PB_V0: pos=(%.3f,%.3f,%.3f,%.3f) a0=(%.1f,%.1f,%.1f,%.1f) vc18=(%.3f,%.3f,%.3f,%.5f) vc32=(%.3f,%.3f,%.3f,%.3f) t5=(%.1f,%.2f,%.2f,%.3f)\n",
                                    s_disp_dbg.blob[i].pb_v0[0][0], s_disp_dbg.blob[i].pb_v0[0][1], s_disp_dbg.blob[i].pb_v0[0][2], s_disp_dbg.blob[i].pb_v0[0][3],
                                    s_disp_dbg.blob[i].pb_v0[1][0], s_disp_dbg.blob[i].pb_v0[1][1], s_disp_dbg.blob[i].pb_v0[1][2], s_disp_dbg.blob[i].pb_v0[1][3],
                                    s_disp_dbg.blob[i].pb_v0[2][0], s_disp_dbg.blob[i].pb_v0[2][1], s_disp_dbg.blob[i].pb_v0[2][2], s_disp_dbg.blob[i].pb_v0[2][3],
                                    s_disp_dbg.blob[i].pb_v0[3][0], s_disp_dbg.blob[i].pb_v0[3][1], s_disp_dbg.blob[i].pb_v0[3][2], s_disp_dbg.blob[i].pb_v0[3][3],
                                    s_disp_dbg.blob[i].pb_v0[4][0], s_disp_dbg.blob[i].pb_v0[4][1], s_disp_dbg.blob[i].pb_v0[4][2], s_disp_dbg.blob[i].pb_v0[4][3]);
                            if (s_disp_dbg.blob[i].pb_bad_vi > 0) {
                                fprintf(bf, "      PB_BAD: pos=(%.3f,%.3f,%.3f,%.3f) a0=(%.1f,%.1f,%.1f,%.1f) vc18=(%.3f,%.3f,%.3f,%.5f) vc32=(%.3f,%.3f,%.3f,%.3f) t5=(%.1f,%.2f,%.2f,%.3f)\n",
                                        s_disp_dbg.blob[i].pb_bad[0][0], s_disp_dbg.blob[i].pb_bad[0][1], s_disp_dbg.blob[i].pb_bad[0][2], s_disp_dbg.blob[i].pb_bad[0][3],
                                        s_disp_dbg.blob[i].pb_bad[1][0], s_disp_dbg.blob[i].pb_bad[1][1], s_disp_dbg.blob[i].pb_bad[1][2], s_disp_dbg.blob[i].pb_bad[1][3],
                                        s_disp_dbg.blob[i].pb_bad[2][0], s_disp_dbg.blob[i].pb_bad[2][1], s_disp_dbg.blob[i].pb_bad[2][2], s_disp_dbg.blob[i].pb_bad[2][3],
                                        s_disp_dbg.blob[i].pb_bad[3][0], s_disp_dbg.blob[i].pb_bad[3][1], s_disp_dbg.blob[i].pb_bad[3][2], s_disp_dbg.blob[i].pb_bad[3][3],
                                        s_disp_dbg.blob[i].pb_bad[4][0], s_disp_dbg.blob[i].pb_bad[4][1], s_disp_dbg.blob[i].pb_bad[4][2], s_disp_dbg.blob[i].pb_bad[4][3]);
                            }
                            for (int pvi = 0; pvi < 3; pvi++) {
                                if (s_disp_dbg.blob[i].pa_480_vi[pvi] >= 0) {
                                    fprintf(bf, "      PB_PID[%d=%d]: cpu_a0=(%.1f,%.1f,%.1f,%.1f) cpu_a1=(%.3f,%.3f,%.3f,%.3f) gpu_pos=(%.3f,%.3f,%.3f,%.3f) gpu_a0=(%.1f,%.1f,%.1f,%.1f) vc18=(%.3f,%.3f,%.3f,%.5f) vc32=(%.3f,%.3f,%.3f,%.3f) t5=(%.1f,%.2f,%.2f,%.3f)\n",
                                            pvi, s_disp_dbg.blob[i].pa_480_vi[pvi],
                                            s_disp_dbg.blob[i].pa_vi_cpu[pvi][0][0], s_disp_dbg.blob[i].pa_vi_cpu[pvi][0][1], s_disp_dbg.blob[i].pa_vi_cpu[pvi][0][2], s_disp_dbg.blob[i].pa_vi_cpu[pvi][0][3],
                                            s_disp_dbg.blob[i].pa_vi_cpu[pvi][1][0], s_disp_dbg.blob[i].pa_vi_cpu[pvi][1][1], s_disp_dbg.blob[i].pa_vi_cpu[pvi][1][2], s_disp_dbg.blob[i].pa_vi_cpu[pvi][1][3],
                                            s_disp_dbg.blob[i].pb_pid[pvi][0][0], s_disp_dbg.blob[i].pb_pid[pvi][0][1], s_disp_dbg.blob[i].pb_pid[pvi][0][2], s_disp_dbg.blob[i].pb_pid[pvi][0][3],
                                            s_disp_dbg.blob[i].pb_pid[pvi][1][0], s_disp_dbg.blob[i].pb_pid[pvi][1][1], s_disp_dbg.blob[i].pb_pid[pvi][1][2], s_disp_dbg.blob[i].pb_pid[pvi][1][3],
                                            s_disp_dbg.blob[i].pb_pid[pvi][2][0], s_disp_dbg.blob[i].pb_pid[pvi][2][1], s_disp_dbg.blob[i].pb_pid[pvi][2][2], s_disp_dbg.blob[i].pb_pid[pvi][2][3],
                                            s_disp_dbg.blob[i].pb_pid[pvi][3][0], s_disp_dbg.blob[i].pb_pid[pvi][3][1], s_disp_dbg.blob[i].pb_pid[pvi][3][2], s_disp_dbg.blob[i].pb_pid[pvi][3][3],
                                            s_disp_dbg.blob[i].pb_pid[pvi][4][0], s_disp_dbg.blob[i].pb_pid[pvi][4][1], s_disp_dbg.blob[i].pb_pid[pvi][4][2], s_disp_dbg.blob[i].pb_pid[pvi][4][3]);
                                }
                            }
                        }
                        fprintf(bf, "    gvc_ps=(%.2f,%.2f,%.2f,%.2f) po=(%.2f,%.2f,%.2f,%.2f) gpu_vmm=%u emax=%u eoob=%u tri_hits=%u sbox=(%.1f..%.1f, %.1f..%.1f)\n",
                                s_disp_dbg.blob[i].gvc_ps[0], s_disp_dbg.blob[i].gvc_ps[1], s_disp_dbg.blob[i].gvc_ps[2], s_disp_dbg.blob[i].gvc_ps[3],
                                s_disp_dbg.blob[i].gvc_po[0], s_disp_dbg.blob[i].gvc_po[1], s_disp_dbg.blob[i].gvc_po[2], s_disp_dbg.blob[i].gvc_po[3],
                                s_disp_dbg.blob[i].gpu_v_mm, s_disp_dbg.blob[i].gpu_e_max, s_disp_dbg.blob[i].gpu_e_oob, s_disp_dbg.blob[i].tri_hits,
                                s_disp_dbg.blob[i].sbox[0], s_disp_dbg.blob[i].sbox[1], s_disp_dbg.blob[i].sbox[2], s_disp_dbg.blob[i].sbox[3]);
                        fprintf(bf, "    gvc[32..34]=(%.3f,%.3f,%.3f,%.3f) (%.3f,%.3f,%.3f,%.3f) (%.3f,%.3f,%.3f,%.3f)\n",
                                s_disp_dbg.blob[i].gvc_32[0][0], s_disp_dbg.blob[i].gvc_32[0][1], s_disp_dbg.blob[i].gvc_32[0][2], s_disp_dbg.blob[i].gvc_32[0][3],
                                s_disp_dbg.blob[i].gvc_32[1][0], s_disp_dbg.blob[i].gvc_32[1][1], s_disp_dbg.blob[i].gvc_32[1][2], s_disp_dbg.blob[i].gvc_32[1][3],
                                s_disp_dbg.blob[i].gvc_32[2][0], s_disp_dbg.blob[i].gvc_32[2][1], s_disp_dbg.blob[i].gvc_32[2][2], s_disp_dbg.blob[i].gvc_32[2][3]);
                        fprintf(bf, "    gpu_vc[8..11]=(%.3f,%.3f,%.3f,%.3f) (%.3f,%.3f,%.3f,%.3f) (%.3f,%.3f,%.3f,%.3f) (%.3f,%.3f,%.3f,%.3f) vc18=(%.3f,%.3f,%.3f,%.5f)\n",
                                s_disp_dbg.blob[i].gpu_vc[8][0], s_disp_dbg.blob[i].gpu_vc[8][1], s_disp_dbg.blob[i].gpu_vc[8][2], s_disp_dbg.blob[i].gpu_vc[8][3],
                                s_disp_dbg.blob[i].gpu_vc[9][0], s_disp_dbg.blob[i].gpu_vc[9][1], s_disp_dbg.blob[i].gpu_vc[9][2], s_disp_dbg.blob[i].gpu_vc[9][3],
                                s_disp_dbg.blob[i].gpu_vc[10][0], s_disp_dbg.blob[i].gpu_vc[10][1], s_disp_dbg.blob[i].gpu_vc[10][2], s_disp_dbg.blob[i].gpu_vc[10][3],
                                s_disp_dbg.blob[i].gpu_vc[11][0], s_disp_dbg.blob[i].gpu_vc[11][1], s_disp_dbg.blob[i].gpu_vc[11][2], s_disp_dbg.blob[i].gpu_vc[11][3],
                                s_disp_dbg.blob[i].gpu_vc[18][0], s_disp_dbg.blob[i].gpu_vc[18][1], s_disp_dbg.blob[i].gpu_vc[18][2], s_disp_dbg.blob[i].gpu_vc[18][3]);
                        fprintf(bf, "    gpu_v[0..3]=(%.1f,%.1f,%.1f,%.1f) (%.1f,%.1f,%.1f,%.1f) (%.1f,%.1f,%.1f,%.1f) (%.1f,%.1f,%.1f,%.1f)\n",
                                s_disp_dbg.blob[i].gpu_a0[0][0], s_disp_dbg.blob[i].gpu_a0[0][1], s_disp_dbg.blob[i].gpu_a0[0][2], s_disp_dbg.blob[i].gpu_a0[0][3],
                                s_disp_dbg.blob[i].gpu_a0[1][0], s_disp_dbg.blob[i].gpu_a0[1][1], s_disp_dbg.blob[i].gpu_a0[1][2], s_disp_dbg.blob[i].gpu_a0[1][3],
                                s_disp_dbg.blob[i].gpu_a0[2][0], s_disp_dbg.blob[i].gpu_a0[2][1], s_disp_dbg.blob[i].gpu_a0[2][2], s_disp_dbg.blob[i].gpu_a0[2][3],
                                s_disp_dbg.blob[i].gpu_a0[3][0], s_disp_dbg.blob[i].gpu_a0[3][1], s_disp_dbg.blob[i].gpu_a0[3][2], s_disp_dbg.blob[i].gpu_a0[3][3]);
                        fprintf(bf, "    gpu_idx[0..11]=%u,%u,%u, %u,%u,%u, %u,%u,%u, %u,%u,%u\n",
                                s_disp_dbg.blob[i].gpu_idx[0], s_disp_dbg.blob[i].gpu_idx[1], s_disp_dbg.blob[i].gpu_idx[2],
                                s_disp_dbg.blob[i].gpu_idx[3], s_disp_dbg.blob[i].gpu_idx[4], s_disp_dbg.blob[i].gpu_idx[5],
                                s_disp_dbg.blob[i].gpu_idx[6], s_disp_dbg.blob[i].gpu_idx[7], s_disp_dbg.blob[i].gpu_idx[8],
                                s_disp_dbg.blob[i].gpu_idx[9], s_disp_dbg.blob[i].gpu_idx[10], s_disp_dbg.blob[i].gpu_idx[11]);
                        for (int u = 0; u < 16; u++) {
                            if (s_disp_dbg.blob[i].utex[u].valid) {
                                fprintf(bf, "    tex[%u]: ea=0x%X %ux%u fmt=0x%X ctrl1=0x%X\n",
                                        u, s_disp_dbg.blob[i].utex[u].ea, s_disp_dbg.blob[i].utex[u].w,
                                        s_disp_dbg.blob[i].utex[u].h, s_disp_dbg.blob[i].utex[u].fmt,
                                        s_disp_dbg.blob[i].utex[u].ctrl1);
                            }
                        }
                        fprintf(bf, "    u0=(rt=%u ea=0x%X %ux%u fmt=0x%X ctrl1=0x%X addr=0x%X flt=0x%X)\n",
                                s_disp_dbg.blob[i].u0_is_rt, s_disp_dbg.blob[i].u0_ea,
                                s_disp_dbg.blob[i].u0_w, s_disp_dbg.blob[i].u0_h, s_disp_dbg.blob[i].u0_fmt,
                                s_disp_dbg.blob[i].u0_ctrl1, s_disp_dbg.blob[i].u0_addr, s_disp_dbg.blob[i].u0_flt);
                        for (int a = 0; a < 8; a++) {
                            if (s_disp_dbg.blob[i].va[a].en) {
                                fprintf(bf, "    va[%d]: ty=%u sz=%u str=%u off=0x%X freq=%u\n",
                                        a, s_disp_dbg.blob[i].va[a].ty, s_disp_dbg.blob[i].va[a].sz,
                                        s_disp_dbg.blob[i].va[a].str, s_disp_dbg.blob[i].va[a].off, s_disp_dbg.blob[i].va[a].freq);
                            }
                        }
                        for (u32 vi = 0; vi < 8u && vi < s_disp_dbg.blob[i].nv; vi++) {
                            fprintf(bf, "    v[%u]: a0=(%.3f,%.3f,%.3f,%.3f) a1=(%.3f,%.3f,%.3f,%.3f) a2=(%.3f,%.3f,%.3f,%.3f)\n",
                                    vi,
                                    s_disp_dbg.blob[i].v_samp[vi][0][0], s_disp_dbg.blob[i].v_samp[vi][0][1],
                                    s_disp_dbg.blob[i].v_samp[vi][0][2], s_disp_dbg.blob[i].v_samp[vi][0][3],
                                    s_disp_dbg.blob[i].v_samp[vi][1][0], s_disp_dbg.blob[i].v_samp[vi][1][1],
                                    s_disp_dbg.blob[i].v_samp[vi][1][2], s_disp_dbg.blob[i].v_samp[vi][1][3],
                                    s_disp_dbg.blob[i].v_samp[vi][2][0], s_disp_dbg.blob[i].v_samp[vi][2][1],
                                    s_disp_dbg.blob[i].v_samp[vi][2][2], s_disp_dbg.blob[i].v_samp[vi][2][3]);
                        }
                        for (u32 vi = 8u; vi < 80u && vi < s_disp_dbg.blob[i].nv; vi++) {
                            fprintf(bf, "    v[%u].a0=(%.2f,%.2f,%.2f,%.2f)\n", vi,
                                    s_disp_dbg.blob[i].all_a0[vi][0], s_disp_dbg.blob[i].all_a0[vi][1],
                                    s_disp_dbg.blob[i].all_a0[vi][2], s_disp_dbg.blob[i].all_a0[vi][3]);
                        }
                        for (int c = 0; c < 64; c++) {
                            fprintf(bf, "    vc[%d]=(%.4g, %.4g, %.4g, %.4g)\n", c,
                                    s_disp_dbg.blob[i].vc64[c][0], s_disp_dbg.blob[i].vc64[c][1],
                                    s_disp_dbg.blob[i].vc64[c][2], s_disp_dbg.blob[i].vc64[c][3]);
                        }
                        fprintf(bf, "    vc[467]=(%.4g, %.4g, %.4g, %.4g)\n",
                                s_disp_dbg.blob[i].vc_dump[31][0], s_disp_dbg.blob[i].vc_dump[31][1],
                                s_disp_dbg.blob[i].vc_dump[31][2], s_disp_dbg.blob[i].vc_dump[31][3]);
                        for (int g = 0; g < 16; g++) {
                            fprintf(bf, "    u0_grid[%d]=(%.3f,%.3f,%.3f,%.3f)\n", g,
                                    s_disp_dbg.blob[i].u0_grid[g][0], s_disp_dbg.blob[i].u0_grid[g][1],
                                    s_disp_dbg.blob[i].u0_grid[g][2], s_disp_dbg.blob[i].u0_grid[g][3]);
                        }
                    }
                    if (s_disp_dbg.blob[i].vp_ucode_len >= 16u) {
                        char* vglsl = rsx_vp_hlsl_to_glsl430(s_disp_dbg.blob[i].vp_ucode, s_disp_dbg.blob[i].vp_ucode_len,
                                                             s_disp_dbg.blob[i].vp_start, s_disp_dbg.blob[i].vp_branch);
                        if (vglsl) { fprintf(bf, "%s\n", vglsl); free(vglsl); }
                    }
                    if (s_disp_dbg.blob[i].fp_ea && s_disp_dbg.blob[i].fp_ea < 0x5C000000u && vm_base && s_gl.state) {
                        u32 udim[16][2]; memset(udim, 0, sizeof(udim));
                        u32 fpb = rsx_fp_program_size(vm_base + s_disp_dbg.blob[i].fp_ea, 16384u);
                        rsx_fp_constant_block fc;
                        int nfc = rsx_fp_collect_constants(vm_base + s_disp_dbg.blob[i].fp_ea, 16384u, &fc);
                        for (int c = 0; c < nfc && c < 24; c++) {
                            float f0, f1, f2, f3;
                            memcpy(&f0, &fc.values[c][0], 4);
                            memcpy(&f1, &fc.values[c][1], 4);
                            memcpy(&f2, &fc.values[c][2], 4);
                            memcpy(&f3, &fc.values[c][3], 4);
                            fprintf(bf, "    fc[%d]=(%.4g, %.4g, %.4g, %.4g)\n", c, f0, f1, f2, f3);
                        }
                        char* fglsl = rsx_fp_hlsl_to_glsl430(vm_base + s_disp_dbg.blob[i].fp_ea, fpb, s_gl.state->shader_control, 0u, udim);
                        if (fglsl) { fprintf(bf, "%s\n", fglsl); free(fglsl); }
                    }
                }
                fclose(bf);
            }
            s_disp_dbg.blob_stage = 2;
        }
    }
    if (0 && s_md.active && s_md.frame_id == s_gl.frame_count && s_md.draws_3d >= 20u) {
        FILE* mf = fopen("sdmc:/switch/ratchet_tod/metro_diag.txt", "w");
        if (mf) {
            fprintf(mf, "frame=%llu prof_draws=%u draws_3d=%u probe_draws=%u phits=%d buckets=%d anoms=%d vps=%d total_rh=%u dis_ffff=%u oob=%u vc_pos=%zu/%u ebo_pos=%zu/%u vc_full=%u\n",
                    (unsigned long long)s_md.frame_id, s_gl.prof_draws, s_md.draws_3d,
                    s_md.probe_draws, s_md.nph,
                    s_md.nb, s_md.na, s_md.nvp,
                    s_md.total_rh, s_md.total_dis_ffff, s_md.total_oob,
                    s_gl.static_vbo_pos, GL_STATIC_VBO_VERTS,
                    s_gl.static_ebo_pos, GL_STATIC_EBO_INDS,
                    s_gl.prof_vc_full);
            for (int i = 0; i < s_md.nph; i++) {
                const GlMdProbeHit* ph = &s_md.phits[i];
                fprintf(mf, "PH#%02d drw=%u mask=0x%X prim=%u start=%u br=0x%X nv=%u ni=%u vp=0x%llX fp=0x%llX(0x%X) "
                            "bl=%u al=%u/%u/%u cu=%u/%u/%u cm=0x%X vc18=(%.3g,%.3g,%.3g,%.3g)\n",
                        i, ph->draw_idx, ph->px_mask, ph->prim, ph->vp_start, ph->vp_branch, ph->nv, ph->ni,
                        (unsigned long long)ph->vp_hash, (unsigned long long)ph->fp_hash, ph->fp_ea,
                        ph->blend_en, ph->alpha_en, ph->alpha_func, ph->alpha_ref,
                        ph->cull_en, ph->cull_face, ph->front_face, ph->cmask,
                        ph->vc18[0], ph->vc18[1], ph->vc18[2], ph->vc18[3]);
                for (int p = 0; p < 5; p++) {
                    if (ph->px_mask & (1u << p)) {
                        fprintf(mf, "  p%d (%d,%d): (%.3f,%.3f,%.3f,%.3f) -> (%.3f,%.3f,%.3f,%.3f)\n",
                                p, kProbeXY[p][0], kProbeXY[p][1],
                                ph->old_px[p][0], ph->old_px[p][1], ph->old_px[p][2], ph->old_px[p][3],
                                ph->new_px[p][0], ph->new_px[p][1], ph->new_px[p][2], ph->new_px[p][3]);
                    }
                }
            }
            for (int i = 0; i < s_md.nb; i++) {
                const GlMdBucket* b = &s_md.buckets[i];
                fprintf(mf, "B%02d%s drw=%u v=%u i=%u prim=%u start=%u surf=0x%X vp=0x%llX fp=0x%llX(0x%X) "
                            "amask=0x%X smask=0x%X rh=%u df=%u oob=%u a0=(off=0x%X str=%u sz=%u ty=%u) "
                            "st=(bl=%u al=%u/%u/%u dp=%u/%u/%u cu=%u/%u/%u cm=0x%X) "
                            "vc18=(%.3g,%.3g,%.3g,%.3g) a0s=(%.2f,%.2f,%.2f,%.2f) a0min=(%.2f,%.2f,%.2f,%.2f) a0max=(%.2f,%.2f,%.2f,%.2f)\n",
                        i, b->anom ? "[ANOM]" : "",
                        b->draws, b->verts, b->inds, b->prim, b->vp_start, b->surf0,
                        (unsigned long long)b->vp_hash, (unsigned long long)b->fp_hash, b->fp_ea,
                        b->attr_mask, b->slow_mask, b->rh, b->dis_ffff, b->oob,
                        b->a0_off, b->a0_str, b->a0_sz, b->a0_ty,
                        b->blend_en, b->alpha_en, b->alpha_func, b->alpha_ref,
                        b->depth_en, b->depth_fn, b->depth_mk,
                        b->cull_en, b->cull_face, b->front_face, b->cmask,
                        b->vc18[0], b->vc18[1], b->vc18[2], b->vc18[3],
                        b->a0_sample[0], b->a0_sample[1], b->a0_sample[2], b->a0_sample[3],
                        b->a0_min[0], b->a0_min[1], b->a0_min[2], b->a0_min[3],
                        b->a0_max[0], b->a0_max[1], b->a0_max[2], b->a0_max[3]);
            }
            for (int i = 0; i < s_md.na; i++) {
                const GlMdAnom* am = &s_md.anoms[i];
                fprintf(mf, "ANOM#%d drw=%u flags=0x%X prim=%u start=%u nv=%u ni=%u vp=0x%llX fp=0x%llX off=0x%X "
                            "amask=0x%X smask=0x%X rh=%u df=%u oob=%u vc18=(%.3g,%.3g,%.3g,%.3g) "
                            "a0s=(%.2f,%.2f,%.2f,%.2f) min=(%.2f,%.2f,%.2f,%.2f) max=(%.2f,%.2f,%.2f,%.2f)\n",
                        i, am->draw_idx, am->anom_flags, am->prim, am->start, am->nv, am->ni,
                        (unsigned long long)am->vp_hash, (unsigned long long)am->fp_hash, am->a0_off,
                        am->attr_mask, am->slow_mask, am->rh, am->dis_ffff, am->oob,
                        am->vc18[0], am->vc18[1], am->vc18[2], am->vc18[3],
                        am->a0_s[0], am->a0_s[1], am->a0_s[2], am->a0_s[3],
                        am->a0_min[0], am->a0_min[1], am->a0_min[2], am->a0_min[3],
                        am->a0_max[0], am->a0_max[1], am->a0_max[2], am->a0_max[3]);
            }
            for (int i = 0; i < s_md.nvp; i++) {
                const GlMdVpDump* vd = &s_md.vps[i];
                fprintf(mf, "\n=== VP#%d hash=0x%llX start=%u branch=0x%X drw=%u ===\n",
                        i, (unsigned long long)vd->vp_hash, vd->vp_start, vd->vp_branch, vd->seq_draw);
                for (int c = 0; c < vd->vc_cnt; c++) {
                    fprintf(mf, "  vc[%d]=(%g, %g, %g, %g)\n",
                            vd->vc_idx[c], vd->vc_nz[c][0], vd->vc_nz[c][1], vd->vc_nz[c][2], vd->vc_nz[c][3]);
                }
                char* vglsl = rsx_vp_hlsl_to_glsl430(vd->ucode, vd->avail, vd->vp_start, vd->vp_branch);
                if (vglsl) { fprintf(mf, "%s\n", vglsl); free(vglsl); }
            }
            if (vm_base && s_gl.state) {
                u32 seen_fp[16]; int nfp = 0;
                u32 umask = 0; u32 udim[16][2]; memset(udim, 0, sizeof(udim));
                for (int u = 0; u < 16; u++) if (s_gl.tex[u].valid && (s_gl.tex[u].fmt & 0x40u)) {
                    umask |= (1u << u); udim[u][0] = s_gl.tex[u].w; udim[u][1] = s_gl.tex[u].h;
                }
                for (int i = 0; i < s_md.nph && nfp < 16; i++) {
                    u32 ea = s_md.phits[i].fp_ea;
                    if (!ea || ea >= 0x5C000000u) continue;
                    int dup = 0;
                    for (int k = 0; k < nfp; k++) if (seen_fp[k] == ea) { dup = 1; break; }
                    if (dup) continue;
                    seen_fp[nfp++] = ea;
                    u32 fpb = rsx_fp_program_size(vm_base + ea, 16384u);
                    fprintf(mf, "\n=== FP_PH#%d fp=0x%llX ea=0x%X drw=%u bytes=%u ===\n",
                            i, (unsigned long long)s_md.phits[i].fp_hash, ea, s_md.phits[i].draw_idx, fpb);
                    char* fglsl = rsx_fp_hlsl_to_glsl430(vm_base + ea, fpb, s_gl.state->shader_control, umask, udim);
                    if (fglsl) { fprintf(mf, "%s\n", fglsl); free(fglsl); }
                }
            }
            fclose(mf);
        }
    }
    s_md.active = 0;

    s_gl.frames_since_vc_reset++;
    if (s_gl.static_vbo && s_gl.static_ebo &&
        s_gl.prof_vc_full > 400u && s_gl.frames_since_vc_reset >= 16u) {
        fprintf(stderr, "[GL-VCACHE-RESET] frame=%llu vc_full=%u (evicting stale scene cache @ %zu verts)\n",
                (unsigned long long)s_gl.frame_count, s_gl.prof_vc_full, s_gl.static_vbo_pos);
        fflush(stderr);
        glBindBuffer(GL_ARRAY_BUFFER, s_gl.static_vbo);
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(GL_STATIC_VBO_VERTS * sizeof(GlFullVert)), NULL, GL_STATIC_DRAW);
        glBindBuffer(GL_ARRAY_BUFFER, s_gl.vbo);
        glBindBuffer(GL_COPY_WRITE_BUFFER, s_gl.static_ebo);
        glBufferData(GL_COPY_WRITE_BUFFER, (GLsizeiptr)(GL_STATIC_EBO_INDS * sizeof(u32)), NULL, GL_STATIC_DRAW);
        glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
        memset(s_gl.static_cache, 0, sizeof(s_gl.static_cache));
        memset(s_gl.static_ebo_cache, 0, sizeof(s_gl.static_ebo_cache));
        s_gl.static_vbo_pos = 0;
        s_gl.static_ebo_pos = 0;
        s_gl.frames_since_vc_reset = 0;
    }

    s_gl.prof_frames++;
    __atomic_fetch_add(&s_acc_menu_draws, s_gl.prof_draws,     __ATOMIC_RELAXED);
    __atomic_fetch_add(&s_acc_menu_verts, s_gl.prof_verts,     __ATOMIC_RELAXED);
    __atomic_fetch_add(&s_acc_menu_fetch, s_gl.prof_fetch_ms,  __ATOMIC_RELAXED);
    __atomic_fetch_add(&s_acc_menu_sub,   s_gl.prof_submit_ms, __ATOMIC_RELAXED);
    __atomic_fetch_add(&s_acc_menu_prg,   s_gl.prof_s_prog,    __ATOMIC_RELAXED);
    __atomic_fetch_add(&s_acc_menu_tex,   s_gl.prof_tex_ms,    __ATOMIC_RELAXED);
    s_gl.prof_draws = s_gl.prof_verts = s_gl.prof_tex_uploads = s_gl.prof_skip_v0 = 0;
    s_gl.prof_slow_verts = s_gl.prof_big_span = 0;
    s_gl.prof_f_mm = s_gl.prof_f_prep = s_gl.prof_f_emitv = s_gl.prof_f_emite = 0;
    s_gl.prof_s_prog = s_gl.prof_s_vbo = s_gl.prof_s_draw = s_gl.prof_prog_miss = 0;
    s_gl.prof_s_ubo = s_gl.prof_s_use = s_gl.prof_s_buf = 0;
    s_gl.prof_ubo_cnt = s_gl.prof_ubo_wraps = s_gl.prof_ubo_orph = 0;
    s_gl.prof_ubo_bytes = 0;
    s_gl.prof_fpu_cnt = s_gl.prof_fpu_wraps = 0;
    s_gl.prof_fpu_bytes = 0;
    s_gl.prof_p_vs = s_gl.prof_p_fs = s_gl.prof_p_lk = 0;
    s_gl.prof_vc_hit = s_gl.prof_vc_miss = s_gl.prof_fe_hit = 0;
    s_gl.prof_vc_sm = s_gl.prof_vc_span = s_gl.prof_vc_sp_sm = s_gl.prof_vc_sp_lg = s_gl.prof_ev_verts = s_gl.prof_ev_vc = s_gl.prof_ev_span = s_gl.prof_ev_fill = s_gl.prof_ev_attr = s_gl.prof_ev_up = s_gl.prof_vc_p4 = s_gl.prof_vc_new = s_gl.prof_vc_full = 0;
    memset(s_gl.prof_ev_t, 0, sizeof(s_gl.prof_ev_t));
    memset(s_gl.prof_ev_tc, 0, sizeof(s_gl.prof_ev_tc));
    s_gl.prof_tex_ms = s_gl.prof_fetch_ms = s_gl.prof_submit_ms = s_gl.prof_rt_binds = 0;
    s_gl.last_rt_valid = 0;
    s_gl.gl_state_valid = 0;
    s_gl.last_prog = 0;
    memset(s_gl.last_bound_tex, 0, sizeof(s_gl.last_bound_tex));
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (0 && s_gl.frame_count < 8 && s_gl.draw_count > 100) {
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

    pfn_glBufferStorage = (PFN_RSX_GLBUFFERSTORAGE)switch_egl_get_proc("glBufferStorage");
    int persist_ok = 0;
    glGenVertexArrays(1, &s_gl.vao);
    glBindVertexArray(s_gl.vao);
    glGenBuffers(1, &s_gl.vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s_gl.vbo);
    if (pfn_glBufferStorage) {
        while (glGetError() != GL_NO_ERROR) {}
        const GLsizeiptr vbo_sz = (GLsizeiptr)(GL_VBO_RING_VERTS * sizeof(GlFullVert));
        pfn_glBufferStorage(GL_ARRAY_BUFFER, vbo_sz, NULL,
                            GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
        if (glGetError() == GL_NO_ERROR) {
            s_gl.vbo_map = (u8*)glMapBufferRange(GL_ARRAY_BUFFER, 0, vbo_sz,
                                                 GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
            if (s_gl.vbo_map && glGetError() == GL_NO_ERROR) {
                persist_ok = 1;
            } else {
                s_gl.vbo_map = NULL;
                glDeleteBuffers(1, &s_gl.vbo);
                glGenBuffers(1, &s_gl.vbo);
                glBindBuffer(GL_ARRAY_BUFFER, s_gl.vbo);
            }
        }
    }
    if (!s_gl.vbo_map) {
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(GL_VBO_RING_VERTS * sizeof(GlFullVert)), NULL, GL_STREAM_DRAW);
    }
    glGenBuffers(1, &s_gl.ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_gl.ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(262144u * sizeof(u32)), NULL, GL_STREAM_DRAW);

    for (GLuint a = 0; a < 16; a++) {
        glEnableVertexAttribArray(a);
        glVertexAttribPointer(a, 4, GL_FLOAT, GL_FALSE, sizeof(GlFullVert),
                              (void*)(uintptr_t)(a * 4 * sizeof(float)));
    }

    glGenVertexArrays(1, &s_gl.static_vao);
    glBindVertexArray(s_gl.static_vao);
    glGenBuffers(1, &s_gl.static_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s_gl.static_vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(GL_STATIC_VBO_VERTS * sizeof(GlFullVert)), NULL, GL_STATIC_DRAW);
    glGenBuffers(1, &s_gl.static_ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_gl.static_ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(GL_STATIC_EBO_INDS * sizeof(u32)), NULL, GL_STATIC_DRAW);
    s_gl.static_vao_ebo = s_gl.static_ebo;
    for (GLuint a = 0; a < 16; a++) {
        glEnableVertexAttribArray(a);
        glVertexAttribPointer(a, 4, GL_FLOAT, GL_FALSE, sizeof(GlFullVert),
                              (void*)(uintptr_t)(a * 4 * sizeof(float)));
    }
    glBindVertexArray(s_gl.vao);
    glBindBuffer(GL_ARRAY_BUFFER, s_gl.vbo);
    s_gl.cur_vao = s_gl.vao;
    s_gl.cached_base_vert = -1;

    GLint ubo_align = 256;
    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &ubo_align);
    if (ubo_align < 16) ubo_align = 256;
    s_gl.ubo_align = (size_t)ubo_align;
    s_gl.ubo_ring_pos = 0;
    s_gl.ubo_vp_idx = 0;
    glGenProgramPipelines(1, &s_gl.pipeline);
    glGenBuffers((GLsizei)GL_UBO_RING_COUNT, s_gl.ubo_vp_buf);
    for (u32 i = 0; i < GL_UBO_RING_COUNT; i++) {
        glBindBuffer(GL_UNIFORM_BUFFER, s_gl.ubo_vp_buf[i]);
        if (persist_ok && pfn_glBufferStorage) {
            while (glGetError() != GL_NO_ERROR) {}
            pfn_glBufferStorage(GL_UNIFORM_BUFFER, (GLsizeiptr)GL_UBO_RING_SIZE, NULL,
                                GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
            if (glGetError() == GL_NO_ERROR) {
                s_gl.ubo_vp_map[i] = (u8*)glMapBufferRange(GL_UNIFORM_BUFFER, 0, (GLsizeiptr)GL_UBO_RING_SIZE,
                                                           GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
            }
        }
        if (!s_gl.ubo_vp_map[i]) {
            glBufferData(GL_UNIFORM_BUFFER, (GLsizeiptr)GL_UBO_RING_SIZE, NULL, GL_STREAM_DRAW);
        }
    }
    glGenBuffers((GLsizei)GL_FPU_RING_COUNT, s_gl.ubo_fp_buf);
    for (u32 i = 0; i < GL_FPU_RING_COUNT; i++) {
        glBindBuffer(GL_UNIFORM_BUFFER, s_gl.ubo_fp_buf[i]);
        if (persist_ok && pfn_glBufferStorage) {
            while (glGetError() != GL_NO_ERROR) {}
            pfn_glBufferStorage(GL_UNIFORM_BUFFER, (GLsizeiptr)GL_FPU_RING_SIZE, NULL,
                                GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
            if (glGetError() == GL_NO_ERROR) {
                s_gl.ubo_fp_map[i] = (u8*)glMapBufferRange(GL_UNIFORM_BUFFER, 0, (GLsizeiptr)GL_FPU_RING_SIZE,
                                                           GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
            }
        }
        if (!s_gl.ubo_fp_map[i]) {
            glBufferData(GL_UNIFORM_BUFFER, (GLsizeiptr)GL_FPU_RING_SIZE, NULL, GL_STREAM_DRAW);
        }
    }
    fprintf(stderr, "[rsx_gl] Persistent coherent rings: vbo=%s ubo_vp=%s ubo_fp=%s\n",
            s_gl.vbo_map ? "ON" : "OFF", s_gl.ubo_vp_map[0] ? "ON" : "OFF", s_gl.ubo_fp_map[0] ? "ON" : "OFF");
    glBindBufferRange(GL_UNIFORM_BUFFER, 1, s_gl.ubo_fp_buf[0], 0, 16);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, s_gl.ubo_vp_buf[0], 0, (GLsizeiptr)sizeof(s_gl.vp_ubo_cpu));
    {
        static const float kInitAlpha[4] = { 0.0f, 7.0f, 0.0f, 0.0f };
        glGenBuffers(1, &s_gl.ubo_alpha_buf);
        glBindBuffer(GL_UNIFORM_BUFFER, s_gl.ubo_alpha_buf);
        glBufferData(GL_UNIFORM_BUFFER, sizeof(kInitAlpha), kInitAlpha, GL_STREAM_DRAW);
        glBindBufferRange(GL_UNIFORM_BUFFER, 2, s_gl.ubo_alpha_buf, 0, sizeof(kInitAlpha));
        memcpy(s_gl.alpha_ubo_cpu, kInitAlpha, sizeof(kInitAlpha));
        s_gl.alpha_ubo_valid = 1;
        s_gl.last_ubo_buf = s_gl.ubo_alpha_buf;
    }

    glViewport(0, 0, (GLsizei)s_gl.width, (GLsizei)s_gl.height);
    glClearColor(0.04f, 0.06f, 0.14f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    switch_egl_swap();

    gl_init_f16_lut();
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

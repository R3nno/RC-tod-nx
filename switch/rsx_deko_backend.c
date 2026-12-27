/*
 * Nintendo Switch Native deko3d RSX Backend (Milestone 5 - Fase 1)
 * - Direct Maxwell GPU command-list submission (no OpenGL / Mesa / EGL overhead)
 * - Compact 48-byte vertex format for 2D / Bink / Fallback bring-up
 * - Hardware DXT1/3/5 + R8 + RGBA8 textures with GPU descriptor cache
 */
#include "libs/video/rsx_commands.h"
#include "libs/video/rsx_vertex_fetch.h"
#include "libs/video/rsx_texture_layout.h"
#include "libs/video/rsx_vp_decompiler.h"
#include "libs/video/rsx_fp_decompiler.h"
#include "libs/video/cellGcmSys.h"
#include "runtime/memory/vm.h"

extern char* rsx_vp_hlsl_to_glsl430(const u8* ucode, u32 max_bytes, u32 start_slot, u32 branch_bits);
extern int   rsx_vp_uses_branch_bits(const u8* ucode, u32 max_bytes);
extern char* rsx_fp_hlsl_to_glsl430_ex(const u8* ucode, u32 max_bytes, u32 ctrl,
                                       u32 unnorm_mask, const u32 dim[16][2], u32 cube_mask,
                                       u32 shadow_mask, const u8 shadow_funcs[16], const u32 texel_ops[16]);

#include <deko3d.h>
#include <SDL2/SDL.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>

extern void* nwindowGetDefault(void);
extern void  nwindowSetDimensions(void* win, u32 width, u32 height);

/* Workaround for Eden v0.2.1 MacroEngine use-after-free on deko3d MME macros:
 * deko3d uploads all 14 MME macros in one contiguous LoadMmeInstructionRamPointer(0)
 * block, forcing Eden to split sub-macros (e.g. 0x6a) into its flat hash map at
 * runtime while holding a dangling reference to entry 0 across rehash. Pre-registering
 * each start address right after Queue::setupEngines() keeps every lookup hit-in-place. */
extern void __real__ZN2dk6detail5Queue12setupEnginesEv(void* queue);
extern u32* _ZN2dk6detail6CmdBuf13requestCmdMemEj(void* cmdbuf, u32 numWords);

void __wrap__ZN2dk6detail5Queue12setupEnginesEv(void* queue)
{
    __real__ZN2dk6detail5Queue12setupEnginesEv(queue);

    u8*  qbytes    = (u8*)queue;
    u32* cmd_start = *(u32**)(qbytes + 0x4108u);
    u32* cmd_pos   = *(u32**)(qbytes + 0x4110u);
    u32* cmd_end   = *(u32**)(qbytes + 0x4118u);
    if (!cmd_start || !cmd_pos || cmd_pos - cmd_start < 209)
        return;

    const u32* pkt = cmd_pos - 209;
    const u32* mme_code = NULL;
    const u32* starts   = NULL;
    for (u32 i = 0; i + 183 <= 209u; i++) {
        if (pkt[i] == 0xA0B60045u && pkt[i + 1] == 0u) {
            mme_code = &pkt[i + 2];
            break;
        }
    }
    for (u32 i = 0; i + 16 <= 209u; i++) {
        if (pkt[i] == 0xA00F0047u && pkt[i + 1] == 0u) {
            starts = &pkt[i + 2];
            break;
        }
    }
    if (!mme_code || !starts)
        return;

    u32 code_copy[181];
    u32 starts_copy[14];
    memcpy(code_copy, mme_code, sizeof(code_copy));
    memcpy(starts_copy, starts, sizeof(starts_copy));

    u32 extra_words = 0;
    for (u32 m = 0; m < 14u; m++) {
        u32 s = starts_copy[m];
        u32 e = (m + 1u < 14u) ? starts_copy[m + 1u] : 181u;
        /* 0xe0c branches into 0xe0e's tail (0x70..0x7b) */
        if (m == 6u && m + 2u < 14u && starts_copy[m + 2u] <= 181u)
            e = starts_copy[m + 2u];
        if (s < e && e <= 181u)
            extra_words += 2u + (e - s);
    }
    if (!extra_words)
        return;

    u32* out = cmd_pos;
    if ((size_t)(cmd_end - cmd_pos) < extra_words)
        out = _ZN2dk6detail6CmdBuf13requestCmdMemEj(qbytes + 0x40A0u, extra_words);
    if (!out)
        return;

    for (u32 m = 0; m < 14u; m++) {
        u32 s = starts_copy[m];
        u32 e = (m + 1u < 14u) ? starts_copy[m + 1u] : 181u;
        if (m == 6u && m + 2u < 14u && starts_copy[m + 2u] <= 181u)
            e = starts_copy[m + 2u];
        if (s >= e || e > 181u)
            continue;
        u32 len = e - s;
        *out++ = 0xA0000045u | ((1u + len) << 16);
        *out++ = s;
        memcpy(out, &code_copy[s], len * sizeof(u32));
        out += len;
    }
    *(u32**)(qbytes + 0x4110u) = out;

    static int s_logged = 0;
    if (!s_logged) {
        s_logged = 1;
        fprintf(stderr, "[rsx_deko] setupEngines MME pre-split applied (%u words)\n", extra_words);
        fflush(stderr);
    }
}

#include "deko_shaders_bin.h"

extern uint8_t* vm_base;

#define DK_FB_NUM           2u
#define DK_CODE_MEM_SIZE    (8u * 1024u * 1024u)
#define DK_CMD_SLICES       2u
#define DK_CMD_OVF_CHUNKS   4u
#define DK_CMD_SLICE_SIZE   (8u * 1024u * 1024u)
#define DK_CMDBUF_MEM_SIZE  ((DK_CMD_SLICES + DK_CMD_OVF_CHUNKS) * DK_CMD_SLICE_SIZE)
#define DK_DATA_MEM_SIZE    (256u * 1024u * 1024u)
#define DK_STATIC_VB_SIZE   (192u * 1024u * 1024u)
#define DK_STATIC_IB_SIZE   (48u * 1024u * 1024u)
#define DK_STATIC_CACHE_SIZE 16384u
#define DK_DYN_TRACK_SIZE   16384u
#define DK_TEX_MEM_SIZE     (256u * 1024u * 1024u)
#define DK_RT_MEM_SIZE      (192u * 1024u * 1024u)
#define DK_MAX_IMAGE_DESCS  4096u
#define DK_MAX_TEX_DESCS    3072u
#define DK_RT_DESC_BASE     3072u
#define DK_MAX_SAMPLER_DESCS 32u
#define DK_TEX_CACHE_SIZE   4096u
#define DK_SH_CACHE_SIZE    2048u
#define DK_FP_FAST_SIZE     1024u
#define DK_RT_CACHE_SIZE    128u
#define DK_DEPTH_CACHE_SIZE 128u

typedef struct {
    u64      hash;
    int      state; /* 0=unused, 1=loaded, -1=missed */
    DkShader shader;
    u32      aux;   /* vp_max_c or fp_const_cnt */
    u32      aux2;  /* fp tex_reads mask */
    void*    dksh_buf;
} DekoShEntry;

typedef struct {
    u32 tex_reads;
    u32 unnorm_mask;
    u32 cube_mask;
    u32 shadow_mask;
    u32 texop_mask;
    u8  shadow_funcs[16];
    u32 dim[16][2];
    u32 texel_ops[16];
} DekoFpTexState;

typedef struct {
    u32   ea;
    int   valid;
    int   state;
    u64   hash;
    DekoShEntry* ent;
    u32   fp_const_cnt;
    u64   fp_head;
    u32   ctrl_key;
    DekoFpTexState ts;
} DekoFpFast;

typedef struct {
    float pos[4];
    float col[4];
    float uv[4];
} DekoVert;

typedef struct {
    float params[4]; /* x=has_tex, y=yuv_mode, z=screen_mode, w=0 */
    float uv_vp[4];  /* x=uv_scale.x, y=uv_scale.y, z=vp.x, w=vp.y */
} DekoFallbackUBO;

typedef struct {
    u32  ea;
    u32  w, h, fmt;
    u32  ctrl1, addr, ctrl3;
    int  is_cube;
    u32  sample_hash;
    int  valid;
    u32  desc_slot;
    DkImage image;
} DekoTexCacheEntry;

typedef struct {
    u32  loc, offset, ea, w, h, aa;
    u32  byte_end;
    u32  mem_off, alloc_sz;
    int  blit_only;
    DkImageFormat dkfmt;
    DkImage image;
    u64  last_use;
    int  valid;
} DekoRtEntry;

typedef struct {
    u32  offset, ea, w, h;
    u32  mem_off, alloc_sz;
    u64  last_use;
    DkImage image;
    int  valid;
} DekoDepthEntry;

typedef struct {
    u32  ea0, min_idx, span, stride0, fast_mask;
    u32  vb_off, vb_bytes;
    u16  attr_mask;
    int  valid;
    u64  sig0, sig1, attr_sig;
} DekoStaticVbEntry;

typedef struct {
    u32  prim_u16, count, min_idx, max_idx, restart_idx;
    u32  ib_off, ninds;
    int  use_restart, valid;
    u64  sig0, sig1;
} DekoStaticIbEntry;

typedef struct {
    u32  count, nchunks, idx_ea0, ep16, restart_idx;
    u32  min_idx, max_idx, ib_off, ninds;
    u64  chunk_sig, raw_sig0, raw_sig1;
    int  valid;
} DekoRawIbEntry;

typedef struct {
    u32  idx_ea, count;
} DekoIdxChunk;
#define DK_MAX_IDX_CHUNKS 256u

typedef struct {
    u32  ea0, min_idx, span, fast_mask, last_frame, muts;
    u64  sig0, sig1;
} DekoDynVbTrack;

typedef struct {
    u32 ea;
    u32 w, h, fmt;
    u32 ctrl1, addr, ctrl3, filter;
    u32 raw_off, raw_fmt, raw_rect;
    u32 rt_gen;
    u8  mip_levels;
    int is_cube;
    const DkImage* rtt_img;
    int rtt_is_depth;
    int valid;
    u32 desc_slot;
} DekoTexSlot;

static struct {
    int                inited;
    u32                width;
    u32                height;
    DkDevice           device;
    DkQueue            queue;
    DkSwapchain        swapchain;
    DkMemBlock         fb_mem;
    DkImage            fbs[DK_FB_NUM];
    DkMemBlock         code_mem;
    u32                code_off;
    DkShader           vsh_fb;
    DkShader           fsh_fb;
    DkMemBlock         cmd_mem;
    DkCmdBuf           cmdbuf;
    DkFence            cmd_fences[DK_CMD_SLICES];
    u32                cmd_slice;
    u32                cmd_ovf_idx;
    DkImage            white_img;
    DkMemBlock         data_mem;
    u8*                data_cpu;
    DkGpuAddr          data_gpu;
    u32                data_ring_base;
    u32                data_ring_size;
    u32                data_slice_size;
    u32                data_ring_pos;
    u32                data_ring_hi;
    DkMemBlock         vb_mem;
    u8*                vb_cpu;
    DkGpuAddr          vb_gpu;
    u32                vb_off;
    u32                vb_flush_off;
    int                vb_need_reset;
    DkMemBlock         ib_mem;
    u8*                ib_cpu;
    DkGpuAddr          ib_gpu;
    u32                ib_off;
    u32                ib_flush_off;
    u32                ib_static_base;
    int                ib_need_reset;
    int                desc_need_flush;
    DkGpuAddr          quad_ib_gpu;
    DkGpuAddr          qstrip_ib_gpu;
    DekoStaticVbEntry  vb_cache[DK_STATIC_CACHE_SIZE];
    DekoStaticIbEntry  ib_cache[DK_STATIC_CACHE_SIZE];
    DekoRawIbEntry     raw_ib_cache[DK_STATIC_CACHE_SIZE];
    DekoDynVbTrack     dyn_vb_track[DK_DYN_TRACK_SIZE];
    u32                img_desc_off;
    u32                smp_desc_off;
    DkImageDescriptor* img_descs;
    DkSamplerDescriptor* smp_descs;
    DkMemBlock         tex_mem;
    u32                tex_off;
    DekoTexCacheEntry  tex_cache[DK_TEX_CACHE_SIZE];
    DekoShEntry        vp_cache[DK_SH_CACHE_SIZE];
    DekoShEntry        fp_cache[DK_SH_CACHE_SIZE];
    DekoFpFast         fp_fast[DK_FP_FAST_SIZE];
    u32                next_desc_slot;
    DekoTexSlot        tex[16];
    DkMemBlock         rt_mem;
    u32                rt_off;
    u32                disp_depth_end;
    int                rt_need_reset;
    DkImage            disp_depth;
    DekoRtEntry        rt_cache[DK_RT_CACHE_SIZE];
    DekoDepthEntry     depth_cache[DK_DEPTH_CACHE_SIZE];
    u64                rt_bloom[4];
    u32                rt_gen;
    int                idx_pg_valid;
    int                idx_pg_local;
    u32                idx_pg20;
    u32                idx_pg_ea;
    u64                tex_clock;
    DkImage*           last_disp_rt;
    u32                last_disp_w, last_disp_h;
    u32                cur_rt_w, cur_rt_h, cur_num_rt;
    int                cur_rt_is_disp;
    int                last_rt_valid;
    int                last_vp_valid;
    float              last_vx, last_vy, last_vw, last_vh;
    u32                last_rt_target, last_rt_zeta, last_rt_cw, last_rt_ch, last_rt_aa, last_rt_sf_fmt;
    u32                last_rt_offs[4];
    int                cur_slot;
    int                frame_begun;
    u64                frame_count;
    u32                prof_draws;
    u32                prof_verts;
    u32                prof_tex_uploads;
    u32                prof_tex_ms;
    u32                prof_fetch_ms;
    u32                prof_submit_ms;
    u32                prof_vb_hit, prof_vb_miss, prof_vb_dyn, prof_vb_sm, prof_vb_span, prof_vb_full;
    u32                prof_ib_hit, prof_ib_miss, prof_else_drw;
    u64                prof_t_mm, prof_t_prep, prof_t_vb, prof_t_vbh, prof_t_vbd, prof_t_ib, prof_t_sh, prof_t_cnst, prof_t_vpc, prof_t_fpc, prof_t_pipe, prof_t_tex, prof_t_draw;
    u64                prof_t_dkidx, prof_t_dktex;
    u32                prof_dkidx_calls, prof_dktex_calls, prof_dyn_vtx, prof_vp_kb;
    const DkShader*    last_vs;
    const DkShader*    last_fs;
    int                last_vtx_mask;
    int                last_sc_valid;
    DkScissor          last_sc;
    int                last_bl_valid;
    int                last_bl_en;
    u32                last_bl_sf, last_bl_df, last_bl_eq, last_bl_bc;
    int                last_cw_valid;
    u32                last_cw_cm;
    int                last_rast_valid;
    int                last_rast_real;
    u32                last_cull_en, last_cull_face, last_front_face, last_poly_fill;
    float              last_poly_bias, last_poly_scale;
    int                last_ds_valid;
    int                last_ds_real;
    u32                last_z_en, last_z_mask, last_z_func, last_st_en;
    u32                last_st_hash0, last_st_hash1;
    u32                tex_dirty;
    u32                fs_tex_dirty;
    u32                tex_bound_mask;
    u32                sh_gen;
    int                cur_vs_valid, cur_fs_valid;
    u32                cur_vs_gen, cur_fs_gen;
    u32                cur_vp_start, cur_vp_bytes, cur_vp_br;
    const DkShader*    cur_vs;
    u32                cur_vp_max_c, cur_vp_in_mask;
    const DkShader*    cur_fs;
    u32                cur_fp_prog, cur_fp_ctrl, cur_fp_ea, cur_fp_const_cnt, cur_fs_tex_reads;
    int                last_tex_max;
    DkResHandle        tex_handles[16];
    u32                last_vp_gen, last_vp_max_c, last_vp_bytes;
    float              last_z_scale, last_z_off;
    DkGpuAddr          last_vp_gpu;
    u32                last_fp_ea, last_fp_cnt, last_fp_bytes;
    u64                last_fp_frame;
    DkGpuAddr          last_fp_gpu;
    int                last_al_valid, last_al_en;
    u32                last_al_fn;
    float              last_al_ref;
    DkGpuAddr          last_al_gpu;
    DkGpuAddr          last_al_gpu_bound;
    u32                attr_pg_key[128];
    u32                attr_pg_ea[128];
    u32                imin, imax, i_restart_idx;
    int                i_use_restart, i_minmax_ok;
    u32*               ibuf;
    size_t             ilen;
    size_t             icap;
    u32*               ebuf;
    size_t             ecap;
    float            (*vbuf16)[16][4];
    size_t             vcap16;
    u32                iprim;
    int                iis_u16;
    DekoIdxChunk       ichunks[DK_MAX_IDX_CHUNKS];
    u32                nchunks;
    size_t             itotal_count;
    int                iraw_fallback;
    u8*                vtmp;
    size_t             vtmp_cap;
    const rsx_state*   ist;
    const rsx_state*   state;
} s_dk;

static volatile u32 s_dk_menu_draws = 0;
static volatile u32 s_dk_menu_verts = 0;
static volatile u32 s_dk_menu_fetch = 0;
static volatile u32 s_dk_menu_sub   = 0;
static volatile u32 s_dk_menu_tex   = 0;

void rsx_gl_take_menu_prof(u32* draws, u32* verts, u32* fetch_ms, u32* submit_ms, u32* prg_ms, u32* tex_ms)
{
    if (draws)     *draws     = __atomic_exchange_n(&s_dk_menu_draws, 0u, __ATOMIC_RELAXED);
    if (verts)     *verts     = __atomic_exchange_n(&s_dk_menu_verts, 0u, __ATOMIC_RELAXED);
    if (fetch_ms)  *fetch_ms  = __atomic_exchange_n(&s_dk_menu_fetch, 0u, __ATOMIC_RELAXED);
    if (submit_ms) *submit_ms = __atomic_exchange_n(&s_dk_menu_sub,   0u, __ATOMIC_RELAXED);
    if (prg_ms)    *prg_ms    = 0u;
    if (tex_ms)    *tex_ms    = __atomic_exchange_n(&s_dk_menu_tex,   0u, __ATOMIC_RELAXED);
}

static u32 dk_ring_alloc(u32 bytes, u32 align, void** out_cpu, DkGpuAddr* out_gpu)
{
    if (align < 16u) align = 16u;
    u32 pos = (s_dk.data_ring_pos + align - 1u) & ~(align - 1u);
    if (pos + bytes > s_dk.data_slice_size) {
        static int s_dw = 0;
        if (s_dw < 8) {
            s_dw++;
            fprintf(stderr, "[rsx_deko] data_ring slice %u wrap! pos=0x%X bytes=0x%X draws=%u\n",
                    s_dk.cmd_slice, pos, bytes, s_dk.prof_draws);
            fflush(stderr);
        }
        pos = 0u;
    }
    u32 off = s_dk.data_ring_base + s_dk.cmd_slice * s_dk.data_slice_size + pos;
    s_dk.data_ring_pos = pos + bytes;
    if (s_dk.data_ring_pos > s_dk.data_ring_hi) s_dk.data_ring_hi = s_dk.data_ring_pos;
    if (out_cpu) *out_cpu = s_dk.data_cpu + off;
    if (out_gpu) *out_gpu = s_dk.data_gpu + off;
    return off;
}

static inline void dk_flush_range(DkMemBlock mb, u32 start, u32 end, u32 max_sz)
{
    if (!mb || end <= start) return;
    u32 a0 = start & ~63u;
    u32 a1 = (end + 63u) & ~63u;
    if (a1 > max_sz) a1 = max_sz & ~63u;
    if (a1 > a0) dkMemBlockFlushCpuCache(mb, a0, a1 - a0);
}

static void dk_flush_mem_blocks(void)
{
    if (s_dk.desc_need_flush) {
        dk_flush_range(s_dk.data_mem, 0u, s_dk.data_ring_base, DK_DATA_MEM_SIZE);
        s_dk.desc_need_flush = 0;
    }
    u32 rhi = (s_dk.data_ring_hi > s_dk.data_ring_pos) ? s_dk.data_ring_hi : s_dk.data_ring_pos;
    if (rhi > 0u) {
        u32 base = s_dk.data_ring_base + s_dk.cmd_slice * s_dk.data_slice_size;
        dk_flush_range(s_dk.data_mem, base, base + rhi, DK_DATA_MEM_SIZE);
    }
    if (s_dk.vb_off > s_dk.vb_flush_off) {
        dk_flush_range(s_dk.vb_mem, s_dk.vb_flush_off, s_dk.vb_off, DK_STATIC_VB_SIZE);
        s_dk.vb_flush_off = s_dk.vb_off;
    }
    if (s_dk.ib_off > s_dk.ib_flush_off) {
        dk_flush_range(s_dk.ib_mem, s_dk.ib_flush_off, s_dk.ib_off, DK_STATIC_IB_SIZE);
        s_dk.ib_flush_off = s_dk.ib_off;
    }
}

static pthread_mutex_t s_dk_mtx = PTHREAD_MUTEX_INITIALIZER;
static int s_dk_trace = 0;
static int s_dk_draw_trace = 0;

static inline u64 dk_ticks(void)
{
#ifdef __aarch64__
    u64 v;
    __asm__ volatile("mrs %x0, cntpct_el0" : "=r"(v));
    return v;
#else
    return (u64)SDL_GetTicks() * 19200ull;
#endif
}

static DkBlendFactor dk_blend_factor(u32 f, DkBlendFactor def)
{
    switch (f & 0xFFFFu) {
    case 0x0000: return DkBlendFactor_Zero;
    case 0x0001: return DkBlendFactor_One;
    case 0x0300: return DkBlendFactor_SrcColor;
    case 0x0301: return DkBlendFactor_InvSrcColor;
    case 0x0302: return DkBlendFactor_SrcAlpha;
    case 0x0303: return DkBlendFactor_InvSrcAlpha;
    case 0x0304: return DkBlendFactor_DstAlpha;
    case 0x0305: return DkBlendFactor_InvDstAlpha;
    case 0x0306: return DkBlendFactor_DstColor;
    case 0x0307: return DkBlendFactor_InvDstColor;
    case 0x0308: return DkBlendFactor_SrcAlphaSaturate;
    case 0x8001: return DkBlendFactor_ConstColor;
    case 0x8002: return DkBlendFactor_InvConstColor;
    case 0x8003: return DkBlendFactor_ConstAlpha;
    case 0x8004: return DkBlendFactor_InvConstAlpha;
    default:     return def;
    }
}

static DkBlendOp dk_blend_op(u32 eq)
{
    switch (eq & 0xFFFFu) {
    case 0x8006u: return DkBlendOp_Add;
    case 0x8007u: return DkBlendOp_Min;
    case 0x8008u: return DkBlendOp_Max;
    case 0x800Au: return DkBlendOp_Sub;
    case 0x800Bu: return DkBlendOp_RevSub;
    default:      return DkBlendOp_Add;
    }
}

static void dk_debug_cb(void* userData, const char* context, DkResult result, const char* message)
{
    (void)userData;
    fprintf(stderr, "[dk_dbg] %s res=%d: %s\n",
            context ? context : "?", (int)result, message ? message : "");
    fflush(stderr);
}

typedef struct {
    u32 magic;
    u32 header_sz;
    u32 control_sz;
    u32 code_sz;
    u32 programs_off;
    u32 num_programs;
} DekoDkshHeader;

static int dk_load_shader_mem(DkShader* sh, const void* dksh_data, size_t dksh_size, const char* name)
{
    const DekoDkshHeader* hdr = (const DekoDkshHeader*)dksh_data;
    if (!hdr || dksh_size < sizeof(DekoDkshHeader) || hdr->control_sz + hdr->code_sz > dksh_size) {
        fprintf(stderr, "[rsx_deko] invalid dksh %s (sz=%zu)\n", name, dksh_size);
        fflush(stderr);
        return -1;
    }
    u32 off = (s_dk.code_off + DK_SHADER_CODE_ALIGNMENT - 1u) & ~(DK_SHADER_CODE_ALIGNMENT - 1u);
    if (off + hdr->code_sz + DK_SHADER_CODE_UNUSABLE_SIZE > DK_CODE_MEM_SIZE) {
        fprintf(stderr, "[rsx_deko] code_mem full for %s\n", name);
        fflush(stderr);
        return -1;
    }
    memcpy((uint8_t*)dkMemBlockGetCpuAddr(s_dk.code_mem) + off,
           (const uint8_t*)dksh_data + hdr->control_sz, hdr->code_sz);
    s_dk.code_off = off + hdr->code_sz;
    DkShaderMaker sm;
    dkShaderMakerDefaults(&sm, s_dk.code_mem, off);
    sm.control = dksh_data;
    sm.programId = 0;
    dkShaderInitialize(sh, &sm);
    fprintf(stderr, "[rsx_deko] shader %s loaded: ctrl=%u code=%u off=0x%X\n",
            name, hdr->control_sz, hdr->code_sz, off);
    fflush(stderr);
    return 0;
}

static void dk_cmd_add_mem_cb(void* ud, DkCmdBuf cmdbuf, size_t minReqSize)
{
    (void)ud;
    if (!s_dk.cmd_mem || minReqSize > DK_CMD_SLICE_SIZE) return;
    u32 chunk = s_dk.cmd_ovf_idx % DK_CMD_OVF_CHUNKS;
    s_dk.cmd_ovf_idx = (chunk + 1u) % DK_CMD_OVF_CHUNKS;
    u32 off = (DK_CMD_SLICES + chunk) * DK_CMD_SLICE_SIZE;
    static int s_ovf_logs = 0;
    if (s_ovf_logs < 4) {
        s_ovf_logs++;
        fprintf(stderr, "[rsx_deko] cmd_add_mem req=%zu chunk=%u off=0x%X draws=%u\n",
                minReqSize, chunk, off, s_dk.prof_draws);
        fflush(stderr);
    }
    dkCmdBufAddMemory(cmdbuf, s_dk.cmd_mem, off, DK_CMD_SLICE_SIZE);
}

static void dk_begin_frame(void)
{
    if (s_dk.frame_begun) return;
    if (s_dk_trace < 8) {
        fprintf(stderr, "[dk_trace] begin_frame #%llu slice=%u enter\n",
                (unsigned long long)s_dk.frame_count, s_dk.cmd_slice);
        fflush(stderr);
    }
    s_dk.cur_slot = dkQueueAcquireImage(s_dk.queue, s_dk.swapchain);
    dkFenceWait(&s_dk.cmd_fences[s_dk.cmd_slice], -1);
    s_dk.data_ring_pos = 0u;
    s_dk.data_ring_hi = 0u;
    if (s_dk.vb_need_reset || s_dk.ib_need_reset || s_dk.rt_need_reset) {
        dkQueueWaitIdle(s_dk.queue);
        if (s_dk.vb_need_reset) {
            s_dk.vb_off = 0u;
            s_dk.vb_flush_off = 0u;
            memset(s_dk.vb_cache, 0, sizeof(s_dk.vb_cache));
            s_dk.vb_need_reset = 0;
        }
        if (s_dk.ib_need_reset) {
            s_dk.ib_off = s_dk.ib_static_base;
            s_dk.ib_flush_off = s_dk.ib_static_base;
            memset(s_dk.ib_cache, 0, sizeof(s_dk.ib_cache));
            s_dk.ib_need_reset = 0;
        }
        if (s_dk.rt_need_reset) {
            s_dk.rt_off = s_dk.disp_depth_end;
            memset(s_dk.rt_cache, 0, sizeof(s_dk.rt_cache));
            memset(s_dk.depth_cache, 0, sizeof(s_dk.depth_cache));
            memset(s_dk.rt_bloom, 0, sizeof(s_dk.rt_bloom));
            s_dk.rt_gen++;
            s_dk.last_disp_rt = NULL;
            s_dk.rt_need_reset = 0;
        }
    }
    dkCmdBufClear(s_dk.cmdbuf);
    dkCmdBufAddMemory(s_dk.cmdbuf, s_dk.cmd_mem,
                      s_dk.cmd_slice * DK_CMD_SLICE_SIZE, DK_CMD_SLICE_SIZE);

    DkImageView color_view, depth_view;
    dkImageViewDefaults(&color_view, &s_dk.fbs[s_dk.cur_slot]);
    dkImageViewDefaults(&depth_view, &s_dk.disp_depth);
    dkCmdBufBindRenderTarget(s_dk.cmdbuf, &color_view, &depth_view);

    DkViewport vp = { 0.0f, 0.0f, (float)s_dk.width, (float)s_dk.height, 0.0f, 1.0f };
    DkScissor sc = { 0, 0, s_dk.width, s_dk.height };
    dkCmdBufSetViewports(s_dk.cmdbuf, 0, &vp, 1);
    dkCmdBufSetScissors(s_dk.cmdbuf, 0, &sc, 1);

    dkCmdBufBindImageDescriptorSet(s_dk.cmdbuf, s_dk.data_gpu + s_dk.img_desc_off, DK_MAX_IMAGE_DESCS);
    dkCmdBufBindSamplerDescriptorSet(s_dk.cmdbuf, s_dk.data_gpu + s_dk.smp_desc_off, DK_MAX_SAMPLER_DESCS);

    DkRasterizerState rast;
    dkRasterizerStateDefaults(&rast);
    rast.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(s_dk.cmdbuf, &rast);

    DkColorState col_st;
    dkColorStateDefaults(&col_st);
    dkColorStateSetBlendEnable(&col_st, 0, true);
    dkCmdBufBindColorState(s_dk.cmdbuf, &col_st);

    DkColorWriteState cw_st;
    dkColorWriteStateDefaults(&cw_st);
    dkCmdBufBindColorWriteState(s_dk.cmdbuf, &cw_st);

    DkBlendState blend_st;
    dkBlendStateDefaults(&blend_st);
    dkCmdBufBindBlendStates(s_dk.cmdbuf, 0, &blend_st, 1);

    DkDepthStencilState ds_st;
    dkDepthStencilStateDefaults(&ds_st);
    ds_st.depthTestEnable = false;
    ds_st.depthWriteEnable = false;
    dkCmdBufBindDepthStencilState(s_dk.cmdbuf, &ds_st);

    s_dk.cur_rt_w = s_dk.width;
    s_dk.cur_rt_h = s_dk.height;
    s_dk.cur_num_rt = 1u;
    s_dk.cur_rt_is_disp = 1;
    s_dk.last_rt_valid = 0;
    s_dk.last_vp_valid = 0;
    s_dk.last_vs = NULL;
    s_dk.last_fs = NULL;
    s_dk.last_vtx_mask = -1;
    s_dk.last_sc_valid = 1;
    s_dk.last_sc = sc;
    s_dk.last_bl_valid = 0;
    s_dk.last_cw_valid = 0;
    s_dk.last_rast_valid = 0;
    s_dk.last_ds_valid = 0;
    s_dk.tex_dirty = 0xFFFFu;
    s_dk.fs_tex_dirty = 0xFFFFu;
    s_dk.tex_bound_mask = 0u;
    s_dk.sh_gen++;
    s_dk.cur_vs_valid = 0;
    s_dk.cur_fs_valid = 0;
    s_dk.last_tex_max = 0;
    for (u32 u = 0; u < 16u; u++) s_dk.tex_handles[u] = dkMakeTextureHandle(0, 0);
    s_dk.last_vp_gpu = 0;
    s_dk.last_fp_gpu = 0;
    s_dk.last_fp_ea = 0;
    s_dk.last_al_valid = 0;
    s_dk.last_al_gpu_bound = 0;
    memset(s_dk.attr_pg_key, 0xFF, sizeof(s_dk.attr_pg_key));
    s_dk.frame_begun = 1;
}

static int dk_is_display_buffer(u32 off);

static DkImageFormat dk_rt_dkfmt(u32 sf_fmt)
{
    switch (sf_fmt & 0x1Fu) {
    case 11u: return DkImageFormat_RGBA16_Float;
    case 12u: return DkImageFormat_RGBA32_Float;
    case 13u: return DkImageFormat_R32_Float;
    default:  return DkImageFormat_RGBA8_Unorm;
    }
}

static int dk_alloc_rt_image(DkImage* out_img, DkImageFormat fmt, u32 w, u32 h, u32* reuse_off, u32* reuse_sz)
{
    DkImageLayoutMaker ilm;
    dkImageLayoutMakerDefaults(&ilm, s_dk.device);
    ilm.flags = DkImageFlags_UsageRender;
    ilm.format = fmt;
    ilm.dimensions[0] = w;
    ilm.dimensions[1] = h;
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &ilm);
    u32 sz = (u32)dkImageLayoutGetSize(&layout);
    u32 al = (u32)dkImageLayoutGetAlignment(&layout);
    if (reuse_off && reuse_sz && *reuse_sz >= sz && (*reuse_off & (al - 1u)) == 0u) {
        dkImageInitialize(out_img, &layout, s_dk.rt_mem, *reuse_off);
        return 0;
    }
    u32 off = (s_dk.rt_off + al - 1u) & ~(al - 1u);
    if (off + sz > DK_RT_MEM_SIZE) {
        static int s_rt_w = 0;
        if (s_rt_w < 8) {
            s_rt_w++;
            fprintf(stderr, "[rsx_deko] rt_mem full (off=0x%X sz=0x%X)\n", off, sz);
            fflush(stderr);
        }
        s_dk.rt_need_reset = 1;
        return -1;
    }
    s_dk.rt_off = off + sz;
    dkImageInitialize(out_img, &layout, s_dk.rt_mem, off);
    if (reuse_off) *reuse_off = off;
    if (reuse_sz)  *reuse_sz = sz;
    return 0;
}

static DekoRtEntry* dk_get_rt_color_ex(u32 loc, u32 off, u32 w, u32 h, u32 pitch, u32 aa, DkImageFormat dkfmt, int blit_only)
{
    if (!w || !h || w > 2048u || h > 2048u) return NULL;
    s_dk.tex_clock++;
    DekoRtEntry* empty = NULL;
    DekoRtEntry* lru = NULL;
    for (u32 i = 0; i < DK_RT_CACHE_SIZE; i++) {
        DekoRtEntry* e = &s_dk.rt_cache[i];
        if (e->valid && e->loc == loc && e->offset == off && e->w == w && e->h == h && e->dkfmt == dkfmt) {
            e->aa = aa;
            if (!blit_only) e->blit_only = 0;
            e->last_use = s_dk.tex_clock;
            return e;
        }
        if (!empty && !e->valid) empty = e;
        if (e->valid && (!lru || (e->blit_only && !lru->blit_only) ||
                         (e->blit_only == lru->blit_only && e->last_use < lru->last_use))) {
            lru = e;
        }
    }
    if (!empty) {
        empty = lru ? lru : &s_dk.rt_cache[(off ^ (w << 4) ^ h) % DK_RT_CACHE_SIZE];
        if (s_dk.last_disp_rt == &empty->image) s_dk.last_disp_rt = NULL;
    }
    u32 r_off = empty->mem_off, r_sz = empty->alloc_sz;
    if (dk_alloc_rt_image(&empty->image, dkfmt, w, h, &r_off, &r_sz) != 0) return NULL;
    empty->loc = loc;
    empty->offset = off;
    empty->ea = cellGcmResolveLocated(loc == 0u ? 1 : 0, off);
    empty->w = w;
    empty->h = h;
    empty->aa = aa;
    empty->byte_end = off + h * (pitch ? pitch : w * 4u);
    empty->mem_off = r_off;
    empty->alloc_sz = r_sz;
    empty->blit_only = blit_only;
    empty->dkfmt = dkfmt;
    empty->last_use = s_dk.tex_clock;
    empty->valid = 1;
    if (empty->ea < 0x5C000000u) {
        s_dk.rt_bloom[(empty->ea >> 12) & 3u] |= (1ull << ((empty->ea >> 14) & 63u));
        s_dk.rt_gen++;
    }
    return empty;
}

static DekoRtEntry* dk_get_rt_color(u32 loc, u32 off, u32 w, u32 h, u32 pitch, u32 aa, DkImageFormat dkfmt)
{
    return dk_get_rt_color_ex(loc, off, w, h, pitch, aa, dkfmt, 0);
}

static DekoDepthEntry* dk_get_rt_depth(u32 off, u32 w, u32 h)
{
    if (!w || !h || w > 2048u || h > 2048u) return NULL;
    s_dk.tex_clock++;
    DekoDepthEntry* empty = NULL;
    DekoDepthEntry* lru = NULL;
    for (u32 i = 0; i < DK_DEPTH_CACHE_SIZE; i++) {
        DekoDepthEntry* e = &s_dk.depth_cache[i];
        if (e->valid && e->offset == off && e->w == w && e->h == h) {
            e->last_use = s_dk.tex_clock;
            return e;
        }
        if (!empty && !e->valid) empty = e;
        if (e->valid && (!lru || e->last_use < lru->last_use)) lru = e;
    }
    if (!empty) empty = lru ? lru : &s_dk.depth_cache[(off ^ (w << 4) ^ h) % DK_DEPTH_CACHE_SIZE];
    u32 r_off = empty->mem_off, r_sz = empty->alloc_sz;
    if (dk_alloc_rt_image(&empty->image, DkImageFormat_Z24S8, w, h, &r_off, &r_sz) != 0) return NULL;
    empty->offset = off;
    empty->ea = cellGcmResolveLocated(1, off);
    empty->w = w;
    empty->h = h;
    empty->mem_off = r_off;
    empty->alloc_sz = r_sz;
    empty->last_use = s_dk.tex_clock;
    empty->valid = 1;
    if (empty->ea < 0x5C000000u) {
        s_dk.rt_bloom[(empty->ea >> 12) & 3u] |= (1ull << ((empty->ea >> 14) & 63u));
        s_dk.rt_gen++;
    }
    return empty;
}

static void dk_apply_scissor(const rsx_state* st)
{
    u32 cw = s_dk.cur_rt_w ? s_dk.cur_rt_w : s_dk.width;
    u32 ch = s_dk.cur_rt_h ? s_dk.cur_rt_h : s_dk.height;
    DkScissor sc = { 0, 0, cw, ch };
    if (st && st->scissor_w > 0u && st->scissor_h > 0u && st->scissor_w <= 4096u && st->scissor_h <= 4096u) {
        u32 sx = st->scissor_x, sy = st->scissor_y;
        u32 sw = st->scissor_w, sh = st->scissor_h;
        if (sx < cw && sy < ch) {
            if (sx + sw > cw) sw = cw - sx;
            if (sy + sh > ch) sh = ch - sy;
            sc = (DkScissor){ sx, sy, sw, sh };
        } else {
            sc = (DkScissor){ 0, 0, 0, 0 };
        }
    }
    if (s_dk.last_sc_valid && s_dk.last_sc.x == sc.x && s_dk.last_sc.y == sc.y &&
        s_dk.last_sc.width == sc.width && s_dk.last_sc.height == sc.height) {
        return;
    }
    s_dk.last_sc_valid = 1;
    s_dk.last_sc = sc;
    dkCmdBufSetScissors(s_dk.cmdbuf, 0, &sc, 1);
}

static void dk_bind_current_rt(const rsx_state* st)
{
    if (!st) return;
    u32 cw = st->surface_clip_w ? st->surface_clip_w : s_dk.width;
    u32 ch = st->surface_clip_h ? st->surface_clip_h : s_dk.height;
    u32 aa = (st->surface_format >> 12) & 0xFu;
    u32 sf_fmt = st->surface_format & 0x1Fu;

    if (s_dk.last_rt_valid &&
        s_dk.last_rt_target == st->color_target &&
        s_dk.last_rt_zeta   == st->surface_zeta_offset &&
        s_dk.last_rt_cw     == cw &&
        s_dk.last_rt_ch     == ch &&
        s_dk.last_rt_aa     == aa &&
        s_dk.last_rt_sf_fmt == sf_fmt &&
        memcmp(s_dk.last_rt_offs, st->surface_color_offset, sizeof(s_dk.last_rt_offs)) == 0) {
        return;
    }

    s_dk.last_rt_target = st->color_target;
    s_dk.last_rt_zeta   = st->surface_zeta_offset;
    s_dk.last_rt_cw     = cw;
    s_dk.last_rt_ch     = ch;
    s_dk.last_rt_aa     = aa;
    s_dk.last_rt_sf_fmt = sf_fmt;
    memcpy(s_dk.last_rt_offs, st->surface_color_offset, sizeof(s_dk.last_rt_offs));
    s_dk.last_rt_valid  = 1;

    u32 rt_offs[4] = {0, 0, 0, 0};
    u32 rt_pitches[4] = {0, 0, 0, 0};
    u32 num_rt = 0;
    switch (st->color_target) {
    case CELL_GCM_SURFACE_TARGET_NONE: num_rt = 0; break;
    case CELL_GCM_SURFACE_TARGET_1:
        rt_offs[0] = st->surface_color_offset[1]; rt_pitches[0] = st->surface_color_pitch[1]; num_rt = 1; break;
    case CELL_GCM_SURFACE_TARGET_MRT1:
        rt_offs[0] = st->surface_color_offset[0]; rt_pitches[0] = st->surface_color_pitch[0];
        rt_offs[1] = st->surface_color_offset[1]; rt_pitches[1] = st->surface_color_pitch[1]; num_rt = 2; break;
    case CELL_GCM_SURFACE_TARGET_MRT2:
        rt_offs[0] = st->surface_color_offset[0]; rt_pitches[0] = st->surface_color_pitch[0];
        rt_offs[1] = st->surface_color_offset[1]; rt_pitches[1] = st->surface_color_pitch[1];
        rt_offs[2] = st->surface_color_offset[2]; rt_pitches[2] = st->surface_color_pitch[2]; num_rt = 3; break;
    case CELL_GCM_SURFACE_TARGET_MRT3:
        for (int i = 0; i < 4; i++) { rt_offs[i] = st->surface_color_offset[i]; rt_pitches[i] = st->surface_color_pitch[i]; }
        num_rt = 4; break;
    case CELL_GCM_SURFACE_TARGET_0:
    default:
        rt_offs[0] = st->surface_color_offset[0]; rt_pitches[0] = st->surface_color_pitch[0]; num_rt = 1; break;
    }

    if (num_rt == 1u && dk_is_display_buffer(rt_offs[0])) {
        DekoRtEntry* c = dk_get_rt_color(0u, rt_offs[0], s_dk.width, s_dk.height, rt_pitches[0], aa, DkImageFormat_RGBA8_Unorm);
        if (c) {
            DkImageView color_view, depth_view;
            dkImageViewDefaults(&color_view, &c->image);
            dkImageViewDefaults(&depth_view, &s_dk.disp_depth);
            dkCmdBufBindRenderTarget(s_dk.cmdbuf, &color_view, &depth_view);
            s_dk.last_disp_rt = &c->image;
            s_dk.last_disp_w = cw;
            s_dk.last_disp_h = ch;
            s_dk.cur_rt_w = cw;
            s_dk.cur_rt_h = ch;
        } else {
            DkImageView color_view, depth_view;
            dkImageViewDefaults(&color_view, &s_dk.fbs[s_dk.cur_slot]);
            dkImageViewDefaults(&depth_view, &s_dk.disp_depth);
            dkCmdBufBindRenderTarget(s_dk.cmdbuf, &color_view, &depth_view);
            s_dk.last_disp_rt = NULL;
            s_dk.cur_rt_w = s_dk.width;
            s_dk.cur_rt_h = s_dk.height;
        }
        s_dk.cur_num_rt = 1u;
        s_dk.cur_rt_is_disp = 1;
    } else {
        DkImageView color_views[4];
        DkImageView const* color_ptrs[4];
        u32 num_ok = 0;
        DkImageFormat dkfmt = dk_rt_dkfmt(sf_fmt);
        for (u32 i = 0; i < num_rt && i < 4u; i++) {
            DekoRtEntry* c = dk_get_rt_color(0u, rt_offs[i], cw, ch, rt_pitches[i], aa, dkfmt);
            if (c) {
                dkImageViewDefaults(&color_views[num_ok], &c->image);
                color_ptrs[num_ok] = &color_views[num_ok];
                num_ok++;
            }
        }
        DekoDepthEntry* d = dk_get_rt_depth(st->surface_zeta_offset, cw, ch);
        DkImageView depth_view;
        DkImageView const* depth_ptr = NULL;
        if (d) {
            dkImageViewDefaults(&depth_view, &d->image);
            depth_ptr = &depth_view;
        }
        dkCmdBufBindRenderTargets(s_dk.cmdbuf, num_ok ? color_ptrs : NULL, num_ok, depth_ptr);
        s_dk.cur_rt_w = cw;
        s_dk.cur_rt_h = ch;
        s_dk.cur_num_rt = num_ok;
        s_dk.cur_rt_is_disp = 0;
    }

    s_dk.last_vp_valid = 0;
}

static void dk_apply_viewport(const rsx_state* st)
{
    float vx = 0.0f, vy = 0.0f;
    float vw = (float)(s_dk.cur_rt_w ? s_dk.cur_rt_w : s_dk.width);
    float vh = (float)(s_dk.cur_rt_h ? s_dk.cur_rt_h : s_dk.height);
    if (st && st->viewport_w > 0u && st->viewport_h > 0u && st->viewport_w <= 4096u && st->viewport_h <= 4096u) {
        vx = (float)st->viewport_x;
        vy = (float)st->viewport_y;
        vw = (float)st->viewport_w;
        vh = (float)st->viewport_h;
    }
    if (s_dk.last_vp_valid && s_dk.last_vx == vx && s_dk.last_vy == vy &&
        s_dk.last_vw == vw && s_dk.last_vh == vh) {
        return;
    }
    s_dk.last_vp_valid = 1;
    s_dk.last_vx = vx; s_dk.last_vy = vy; s_dk.last_vw = vw; s_dk.last_vh = vh;
    DkViewport vp = { vx, vy, vw, vh, 0.0f, 1.0f };
    dkCmdBufSetViewports(s_dk.cmdbuf, 0, &vp, 1);
}

static void dk_set_render_target(void* ud, const rsx_state* st)
{
    (void)ud;
    s_dk.state = st;
    s_dk.last_rt_valid = 0;
}

static void dk_set_viewport(void* ud, const rsx_state* st)
{
    (void)ud;
    s_dk.state = st;
    s_dk.last_vp_valid = 0;
}

static void dk_set_shader(void* ud, const rsx_state* st)
{
    (void)ud;
    s_dk.state = st;
    s_dk.sh_gen++;
}

static void dk_set_vertex_attribs(void* ud, const rsx_state* st)
{
    (void)ud;
    s_dk.state = st;
}

static void dk_clear(void* ud, u32 flags, u32 color, float depth, u8 stencil)
{
    (void)ud;
    if (!s_dk.inited) return;
    pthread_mutex_lock(&s_dk_mtx);
    if (s_dk_trace < 8) {
        fprintf(stderr, "[dk_trace] clear flags=0x%X col=0x%08X depth=%.3f\n", flags, color, depth);
        fflush(stderr);
        s_dk_trace++;
    }
    dk_begin_frame();
    if (s_dk.state) dk_bind_current_rt(s_dk.state);
    dk_apply_viewport(s_dk.state);
    dk_apply_scissor(s_dk.state);
    if (flags & 0xF0u) {
        float c[4] = {
            ((color >> 16) & 0xFFu) / 255.0f,
            ((color >> 8)  & 0xFFu) / 255.0f,
            ( color        & 0xFFu) / 255.0f,
            ((color >> 24) & 0xFFu) / 255.0f,
        };
        for (u32 i = 0; i < s_dk.cur_num_rt && i < 4u; i++) {
            dkCmdBufClearColorFloat(s_dk.cmdbuf, i, DkColorMask_RGBA, c[0], c[1], c[2], c[3]);
        }
    }
    if (flags & 0x03u) {
        dkCmdBufClearDepthStencil(s_dk.cmdbuf, (flags & 0x01u) != 0, depth,
                                  (flags & 0x02u) ? 0xFFu : 0u, stencil);
    }
    pthread_mutex_unlock(&s_dk_mtx);
}

static u64 dk_fnv1a_64(const void* data, size_t len, u64 seed)
{
    const u8* p = (const u8*)data;
    u64 h = seed ? seed : 14695981039346656037ull;
    for (size_t i = 0; i < len; i++) {
        h ^= (u64)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static u64 dk_fast_hash64(const void* data, size_t len)
{
    const u8* p = (const u8*)data;
    u64 h = 14695981039346656037ull ^ (u64)len;
    while (len >= 8u) {
        u64 v;
        memcpy(&v, p, 8u);
        h ^= v;
        h *= 0x9E3779B97F4A7C15ull;
        p += 8u;
        len -= 8u;
    }
    while (len--) {
        h ^= (u64)(*p++);
        h *= 1099511628211ull;
    }
    return h ? h : 1ull;
}

static int dk_is_display_buffer(u32 off)
{
    return (off == 0x0u || off == 0x438000u);
}

static int dk_is_yuv_mode(void)
{
    return (s_dk.tex[0].valid && s_dk.tex[1].valid && s_dk.tex[2].valid &&
            (s_dk.tex[0].fmt & 0x9Fu) == 0x81u &&
            (s_dk.tex[1].fmt & 0x9Fu) == 0x81u &&
            (s_dk.tex[2].fmt & 0x9Fu) == 0x81u &&
            s_dk.tex[1].w == (s_dk.tex[0].w >> 1) &&
            s_dk.tex[2].w == (s_dk.tex[0].w >> 1)) ? 1 : 0;
}

/* Rewrite RSX GLSL 430 header -> uam-compatible GLSL 460 and save miss file for offline uam. */
static void dk_write_uam_glsl(const char* path, const char* glsl, int is_vs)
{
    FILE* f = fopen(path, "w");
    if (!f) return;
    const char* p = glsl;
    if (strncmp(p, "#version 430 core", 17) == 0) {
        fputs("#version 460", f);
        p += 17;
    }
    while (*p) {
        if (is_vs && strncmp(p, "out gl_PerVertex { vec4 gl_Position; };\n", 40) == 0) {
            p += 40;
            continue;
        }
        if (is_vs && strncmp(p, "    return;\n}", 13) == 0) {
            fputs("}", f);
            p += 13;
            continue;
        }
        fputc(*p, f);
        p++;
    }
    fclose(f);
}

static int dk_load_dksh_file(DekoShEntry* e, const char* path, const char* tag)
{
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 2 * 1024 * 1024) {
        fclose(f);
        return -1;
    }
    void* buf = malloc((size_t)sz);
    if (!buf) { fclose(f); return -1; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz || dk_load_shader_mem(&e->shader, buf, (size_t)sz, tag) != 0) {
        free(buf);
        return -1;
    }
    e->dksh_buf = buf;
    return 0;
}

static const DkShader* dk_get_vs(const rsx_state* st, u32* out_max_c, u32* out_in_mask)
{
    if (out_max_c) *out_max_c = 512u;
    if (out_in_mask) *out_in_mask = 0xFFFFu;
    if (!st || st->vp_ucode_bytes < 16u) return NULL;
    u32 start_off = st->transform_program_start * 16u;
    if (start_off >= st->vp_ucode_bytes) start_off = 0u;
    u32 avail = st->vp_ucode_bytes - start_off;
    if (avail < 16u) return NULL;

    const u8* uc = st->vp_ucode + start_off;
    u32 ni = rsx_vp_program_size_instrs(uc, avail);
    u32 plen = (ni > 0u && ni <= (avail >> 4)) ? (ni << 4) : (avail & ~15u);
    if (plen < 16u) plen = avail;
    if (plen > 16384u) plen = 16384u;

    typedef struct {
        u32 start, plen, branch;
        u8  uses_branch;
        u64 head8, tail8, h;
        u8  ucode[16384];
    } DekoVpMru;
    static DekoVpMru s_vp_mru[32];
    static u32 s_vp_mru_rr = 0u;
    static u32 s_vp_last = 0u;
    u64 head8 = 0, tail8 = 0;
    memcpy(&head8, uc, 8);
    memcpy(&tail8, uc + plen - 8u, 8);

    u64 h = 0;
    int uses_br_cached = -1;
    if (s_vp_mru[s_vp_last].h &&
        s_vp_mru[s_vp_last].start == st->transform_program_start &&
        s_vp_mru[s_vp_last].plen == plen &&
        s_vp_mru[s_vp_last].branch == (s_vp_mru[s_vp_last].uses_branch ? st->transform_branch_bits : 0u) &&
        s_vp_mru[s_vp_last].head8 == head8 &&
        s_vp_mru[s_vp_last].tail8 == tail8 &&
        memcmp(s_vp_mru[s_vp_last].ucode, uc, plen) == 0) {
        h = s_vp_mru[s_vp_last].h;
        uses_br_cached = (int)s_vp_mru[s_vp_last].uses_branch;
    } else {
        for (u32 m = 0; m < 32u; m++) {
            DekoVpMru* e = &s_vp_mru[m];
            if (e->h && e->start == st->transform_program_start && e->plen == plen &&
                e->branch == (e->uses_branch ? st->transform_branch_bits : 0u) &&
                e->head8 == head8 && e->tail8 == tail8 &&
                memcmp(e->ucode, uc, plen) == 0) {
                h = e->h;
                uses_br_cached = (int)e->uses_branch;
                s_vp_last = m;
                break;
            }
        }
        if (!h) {
            const int uses_br = rsx_vp_uses_branch_bits(uc, plen) ? 1 : 0;
            const u32 br_bits = uses_br ? st->transform_branch_bits : 0u;
            h = dk_fnv1a_64(uc, plen, 14695981039346656037ull);
            h ^= ((u64)st->transform_program_start << 32) | br_bits;
            if (!h) h = 1u;
            uses_br_cached = uses_br;
            u32 idx = s_vp_mru_rr++ & 31u;
            s_vp_mru[idx].start = st->transform_program_start;
            s_vp_mru[idx].plen = plen;
            s_vp_mru[idx].branch = br_bits;
            s_vp_mru[idx].uses_branch = (u8)uses_br;
            s_vp_mru[idx].head8 = head8;
            s_vp_mru[idx].tail8 = tail8;
            s_vp_mru[idx].h = h;
            memcpy(s_vp_mru[idx].ucode, uc, plen);
            s_vp_last = idx;
        }
    }

    u32 mask = DK_SH_CACHE_SIZE - 1u;
    u32 slot = (u32)(h ^ (h >> 32)) & mask;
    DekoShEntry* dst = NULL;
    for (u32 k = 0; k < DK_SH_CACHE_SIZE; k++) {
        DekoShEntry* e = &s_dk.vp_cache[(slot + k) & mask];
        if (e->state == 0) { dst = e; break; }
        if (e->hash == h) {
            if (e->state == 1) {
                if (out_max_c) *out_max_c = e->aux;
                if (out_in_mask) *out_in_mask = e->aux2 ? e->aux2 : 0xFFFFu;
                return &e->shader;
            }
            return NULL;
        }
    }
    if (!dst) return NULL;
    dst->hash = h;
    dst->state = -1;
    dst->aux = 512u;
    dst->aux2 = 0xFFFFu;
    {
        rsx_vp_input_analysis ana;
        if (rsx_vp_analyze_inputs(uc, plen, &ana) > 0 && ana.exact && (ana.input_mask & 0xFFFFu)) {
            dst->aux2 = (ana.input_mask | 1u) & 0xFFFFu;
        }
    }

    const u32 eff_br = (uses_br_cached > 0) ? st->transform_branch_bits : 0u;
    char* glsl = rsx_vp_hlsl_to_glsl430(uc, plen, st->transform_program_start, eff_br);
    if (!glsl) return NULL;
    u32 vp_max_c = 512u;
    const char* ctag = strstr(glsl, "vec4 vp_c[");
    if (ctag) {
        unsigned parsed = 0;
        if (sscanf(ctag + 10, "%u", &parsed) == 1 && parsed >= 1u && parsed <= 512u) {
            vp_max_c = (u32)parsed;
        }
    }
    dst->aux = vp_max_c;

    char dpath[160];
    snprintf(dpath, sizeof(dpath), "sdmc:/switch/ratchet_tod/dksh/vp_%016llX.dksh", (unsigned long long)h);
    if (dk_load_dksh_file(dst, dpath, dpath + 29) == 0) {
        dst->state = 1;
        free(glsl);
        if (out_max_c) *out_max_c = dst->aux;
        if (out_in_mask) *out_in_mask = dst->aux2;
        return &dst->shader;
    }
    if (uses_br_cached == 0 && st->transform_branch_bits != 0u) {
        u64 h_leg = h ^ (u64)st->transform_branch_bits;
        snprintf(dpath, sizeof(dpath), "sdmc:/switch/ratchet_tod/dksh/vp_%016llX.dksh", (unsigned long long)h_leg);
        if (dk_load_dksh_file(dst, dpath, dpath + 29) == 0) {
            dst->state = 1;
            free(glsl);
            if (out_max_c) *out_max_c = dst->aux;
            if (out_in_mask) *out_in_mask = dst->aux2;
            return &dst->shader;
        }
    }

    char mpath[160];
    snprintf(mpath, sizeof(mpath), "sdmc:/switch/ratchet_tod/dksh_miss/vp_%016llX.vert", (unsigned long long)h);
    dk_write_uam_glsl(mpath, glsl, 1);
    free(glsl);
    fprintf(stderr, "[dk_sh] MISS vp=%016llX (plen=%u max_c=%u) -> %s\n",
            (unsigned long long)h, plen, vp_max_c, mpath);
    fflush(stderr);
    return NULL;
}

static void dk_collect_fp_tex_state(u32 tex_reads, DekoFpTexState* out)
{
    memset(out, 0, sizeof(*out));
    out->tex_reads = tex_reads;
    for (int u = 0; u < 16; u++) {
        if (!((tex_reads >> u) & 1u)) continue;
        const DekoTexSlot* s = &s_dk.tex[u];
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

static int dk_fp_fast_match(const DekoFpFast* fe, u32 fp_ea, u32 ctrl_key, u64 fp_head, DekoFpTexState* ts)
{
    if (!fe->valid || fe->ea != fp_ea || fe->ctrl_key != ctrl_key || fe->fp_head != fp_head) return 0;
    dk_collect_fp_tex_state(fe->ts.tex_reads, ts);
    if (ts->unnorm_mask != fe->ts.unnorm_mask || ts->cube_mask != fe->ts.cube_mask ||
        ts->shadow_mask != fe->ts.shadow_mask || ts->texop_mask != fe->ts.texop_mask)
        return 0;
    if (fe->ts.unnorm_mask && memcmp(ts->dim, fe->ts.dim, sizeof(fe->ts.dim)) != 0) return 0;
    if (fe->ts.shadow_mask && memcmp(ts->shadow_funcs, fe->ts.shadow_funcs, sizeof(fe->ts.shadow_funcs)) != 0) return 0;
    if (fe->ts.texop_mask && memcmp(ts->texel_ops, fe->ts.texel_ops, sizeof(fe->ts.texel_ops)) != 0) return 0;
    return 1;
}

static void dk_fp_fast_store(u32 fslot_base, u32 fp_ea, u32 ctrl_key, u64 fp_head,
                             const DekoFpTexState* ts, DekoShEntry* ent)
{
    static u32 s_rr = 0u;
    DekoFpFast* dst = NULL;
    for (u32 k = 0; k < 4u; k++) {
        DekoFpFast* fe = &s_dk.fp_fast[(fslot_base + k) & (DK_FP_FAST_SIZE - 1u)];
        if (!fe->valid || (fe->ea == fp_ea && fe->ctrl_key == ctrl_key && fe->fp_head == fp_head &&
                           fe->ts.unnorm_mask == ts->unnorm_mask && fe->ts.cube_mask == ts->cube_mask &&
                           fe->ts.shadow_mask == ts->shadow_mask && fe->ts.texop_mask == ts->texop_mask)) {
            dst = fe;
            break;
        }
    }
    if (!dst) dst = &s_dk.fp_fast[(fslot_base + (s_rr++ & 3u)) & (DK_FP_FAST_SIZE - 1u)];
    dst->ea = fp_ea;
    dst->ctrl_key = ctrl_key;
    dst->fp_head = fp_head;
    dst->ts = *ts;
    dst->ent = ent;
    dst->hash = ent ? ent->hash : 0ull;
    dst->state = ent ? ent->state : -1;
    dst->fp_const_cnt = ent ? ent->aux : 0u;
    dst->valid = 1;
}

static const DkShader* dk_get_fs(const rsx_state* st, u32* out_fp_ea, u32* out_fp_consts, u32* out_tex_reads)
{
    if (out_fp_ea) *out_fp_ea = 0u;
    if (out_fp_consts) *out_fp_consts = 0u;
    if (out_tex_reads) *out_tex_reads = 0xFFFFu;
    if (!st || !st->shader_program || !vm_base) return NULL;

    const u32 fp_off = st->shader_program & ~3u;
    const u32 fp_loc = st->shader_program & 3u;
    const u32 fp_ea  = cellGcmResolveLocated(fp_loc == 1u, fp_off);
    if (fp_ea == 0xFFFFFFFFu || fp_ea >= 0x5C000000u) return NULL;
    if (out_fp_ea) *out_fp_ea = fp_ea;

    u64 fp_head = 0ull;
    memcpy(&fp_head, vm_base + fp_ea, 8u);
    const u32 ctrl_key = st->shader_control & 0x40u;
    const u32 fslot_base = (fp_ea ^ (fp_ea >> 6)) & (DK_FP_FAST_SIZE - 1u);
    DekoFpTexState ts;
    for (u32 k = 0; k < 4u; k++) {
        const DekoFpFast* fe = &s_dk.fp_fast[(fslot_base + k) & (DK_FP_FAST_SIZE - 1u)];
        if (dk_fp_fast_match(fe, fp_ea, ctrl_key, fp_head, &ts)) {
            if (fe->state == 1 && fe->ent) {
                if (out_fp_consts) *out_fp_consts = fe->fp_const_cnt;
                if (out_tex_reads) *out_tex_reads = fe->ts.tex_reads;
                return &fe->ent->shader;
            }
            return NULL;
        }
    }

    const u8* ucode = vm_base + fp_ea;
    const u32 fp_bytes = rsx_fp_program_size(ucode, 16384u);
    if (fp_bytes < 16u) return NULL;

    const u32 tex_reads = rsx_fp_texture_mask(ucode, fp_bytes);
    dk_collect_fp_tex_state(tex_reads, &ts);

    rsx_fp_constant_block fc_tmp;
    u64 h = 0;
    if (rsx_fp_scan(ucode, 16384u, &fc_tmp, &h, NULL) < 0) return NULL;
    h ^= 0x3250464E9E3779B9ull;
    h ^= ((u64)ctrl_key << 48) ^ ((u64)ts.unnorm_mask << 32) ^ ((u64)ts.cube_mask << 16) ^
         (u64)ts.shadow_mask ^ ((u64)ts.texop_mask << 24);
    if (ts.unnorm_mask) h = dk_fnv1a_64(ts.dim, sizeof(ts.dim), h);
    if (ts.shadow_mask) h = dk_fnv1a_64(ts.shadow_funcs, sizeof(ts.shadow_funcs), h);
    if (ts.texop_mask)  h = dk_fnv1a_64(ts.texel_ops, sizeof(ts.texel_ops), h);
    if (!h) h = 1u;

    u32 mask = DK_SH_CACHE_SIZE - 1u;
    u32 slot = (u32)(h ^ (h >> 32)) & mask;
    DekoShEntry* dst = NULL;
    for (u32 k = 0; k < DK_SH_CACHE_SIZE; k++) {
        DekoShEntry* e = &s_dk.fp_cache[(slot + k) & mask];
        if (e->state == 0) { dst = e; break; }
        if (e->hash == h) {
            dk_fp_fast_store(fslot_base, fp_ea, ctrl_key, fp_head, &ts, e);
            if (e->state == 1) {
                if (out_fp_consts) *out_fp_consts = e->aux;
                if (out_tex_reads) *out_tex_reads = e->aux2;
                return &e->shader;
            }
            return NULL;
        }
    }
    if (!dst) return NULL;
    dst->hash = h;
    dst->state = -1;
    dst->aux = 0u;
    dst->aux2 = tex_reads;

    char* glsl = rsx_fp_hlsl_to_glsl430_ex(ucode, fp_bytes, st->shader_control,
                                           ts.unnorm_mask, ts.dim, ts.cube_mask,
                                           ts.shadow_mask, ts.shadow_funcs, ts.texel_ops);
    if (!glsl) return NULL;
    u32 fp_const_cnt = 0u;
    const char* fptag = strstr(glsl, "vec4 fp_constants[");
    if (fptag) {
        unsigned parsed = 0;
        if (sscanf(fptag + 18, "%u", &parsed) == 1 && parsed <= RSX_FP_MAX_INLINE_CONSTANTS) {
            fp_const_cnt = (u32)parsed;
        }
    }
    dst->aux = fp_const_cnt;

    char dpath[160];
    snprintf(dpath, sizeof(dpath), "sdmc:/switch/ratchet_tod/dksh/fp_%016llX.dksh", (unsigned long long)h);
    if (dk_load_dksh_file(dst, dpath, dpath + 29) == 0) {
        dst->state = 1;
        free(glsl);
        dk_fp_fast_store(fslot_base, fp_ea, ctrl_key, fp_head, &ts, dst);
        if (out_fp_consts) *out_fp_consts = dst->aux;
        if (out_tex_reads) *out_tex_reads = dst->aux2;
        return &dst->shader;
    }

    char mpath[160];
    snprintf(mpath, sizeof(mpath), "sdmc:/switch/ratchet_tod/dksh_miss/fp_%016llX.frag", (unsigned long long)h);
    dk_write_uam_glsl(mpath, glsl, 0);
    free(glsl);
    dk_fp_fast_store(fslot_base, fp_ea, ctrl_key, fp_head, &ts, dst);
    fprintf(stderr, "[dk_sh] MISS fp=%016llX (ea=0x%X fpb=%u consts=%u) -> %s\n",
            (unsigned long long)h, fp_ea, fp_bytes, fp_const_cnt, mpath);
    fflush(stderr);
    return NULL;
}

static DkImageSwizzle dk_remap_swizzle(u8 sel)
{
    switch (sel) {
    case 0: return DkImageSwizzle_Red;
    case 1: return DkImageSwizzle_Green;
    case 2: return DkImageSwizzle_Blue;
    case 3: return DkImageSwizzle_Alpha;
    case RSX_REMAP_ZERO: return DkImageSwizzle_Zero;
    case RSX_REMAP_ONE:  return DkImageSwizzle_One;
    default:             return DkImageSwizzle_Alpha;
    }
}

static u32 dk_wrap_idx(u32 w)
{
    switch (w & 0xFu) {
    case 1u: return 1u; /* Repeat */
    case 2u: return 2u; /* MirroredRepeat */
    default: return 0u; /* ClampToEdge */
    }
}

static u32 dk_sampler_slot(u32 addr, u32 filter, int is_cube)
{
    u32 ws = is_cube ? 0u : dk_wrap_idx(addr);
    u32 wt = is_cube ? 0u : dk_wrap_idx(addr >> 8);
    u32 min_f = (filter >> 16) & 0xFu;
    u32 mag_f = (filter >> 24) & 0xFu;
    u32 nearest = (min_f == 1u && mag_f == 1u) ? 1u : 0u;
    return nearest * 9u + ws * 3u + wt;
}

static u32 dk_upload_texture(u32 ea, u32 w, u32 h, u32 fmt, u32 ctrl1, u32 addr, u32 ctrl3,
                             int is_cube, u32 mip_levels, int* did_upload)
{
    if (!vm_base || w == 0 || h == 0 || w > 4096 || h > 4096) return 0;

    rsx_tex_layout tl;
    rsx_texture_layout_pitched(fmt, w, h, ctrl3 & 0xFFFFFu, &tl);

    const int cpu_dec_small_bc = (tl.compressed && (tl.fmt == RSX_TEXFMT_BC1 || tl.fmt == RSX_TEXFMT_BC3) && h <= 32u && w <= 512u && !is_cube);
    DkImageFormat dkfmt = DkImageFormat_RGBA8_Unorm;
    if (!cpu_dec_small_bc) {
        switch (tl.fmt) {
        case RSX_TEXFMT_BC1:             dkfmt = DkImageFormat_RGBA_BC1; break;
        case RSX_TEXFMT_BC2:             dkfmt = DkImageFormat_RGBA_BC2; break;
        case RSX_TEXFMT_BC3:             dkfmt = DkImageFormat_RGBA_BC3; break;
        case RSX_TEXFMT_R8:              dkfmt = DkImageFormat_R8_Unorm; break;
        case RSX_TEXFMT_R8G8:            dkfmt = DkImageFormat_RG8_Unorm; break;
        case RSX_TEXFMT_R8G8B8A8:        dkfmt = DkImageFormat_RGBA8_Unorm; break;
        case RSX_TEXFMT_R16:             dkfmt = DkImageFormat_R16_Unorm; break;
        case RSX_TEXFMT_R16G16:          dkfmt = DkImageFormat_RG16_Unorm; break;
        case RSX_TEXFMT_R16G16F:         dkfmt = DkImageFormat_RG16_Float; break;
        case RSX_TEXFMT_R16G16B16A16F:   dkfmt = DkImageFormat_RGBA16_Float; break;
        case RSX_TEXFMT_R32F:            dkfmt = DkImageFormat_R32_Float; break;
        case RSX_TEXFMT_R32G32B32A32F:   dkfmt = DkImageFormat_RGBA32_Float; break;
        default:                         return 0;
        }
    }

    u32 src_bytes = tl.face_bytes;
    u32 dst_bytes = cpu_dec_small_bc ? (w * h * 4u) : (tl.rows * tl.dst_row_bytes);
    if (!src_bytes || !dst_bytes) return 0;
    const u32 faces = is_cube ? 6u : 1u;
    const u32 face_stride = is_cube ? rsx_texture_cube_face_stride(fmt, w, h, mip_levels, ctrl3 & 0xFFFFFu) : src_bytes;
    if (ea >= 0x5C000000u || (u64)ea + (u64)(faces - 1u) * (u64)face_stride + src_bytes > 0x5C000000ull) return 0;

    const u8* src = vm_base + ea;
    const int is_dyn_yuv = (!is_cube && tl.fmt == RSX_TEXFMT_R8 && !tl.swizzled && w >= 128u &&
                            ea >= 0x20000000u && ea < 0x30000000u);

    u32 hash = (ea ^ (w << 16) ^ h ^ (fmt << 8) ^ ((u32)is_cube << 20)) & (DK_TEX_CACHE_SIZE - 1u);
    DekoTexCacheEntry* slot = NULL;
    for (u32 k = 0; k < 64u; k++) {
        DekoTexCacheEntry* e = &s_dk.tex_cache[(hash + k) & (DK_TEX_CACHE_SIZE - 1u)];
        if (!e->valid) { if (!slot) slot = e; break; }
        if (e->ea == ea && e->w == w && e->h == h && e->fmt == fmt &&
            e->ctrl3 == ctrl3 && e->is_cube == is_cube) {
            if (!is_dyn_yuv) {
                if (e->ctrl1 != ctrl1) {
                    DkImageView iv;
                    dkImageViewDefaults(&iv, &e->image);
                    u8 remap[4];
                    rsx_texture_component_remap(ctrl1, fmt, remap);
                    iv.swizzle[0] = dk_remap_swizzle(remap[1]);
                    iv.swizzle[1] = dk_remap_swizzle(remap[2]);
                    iv.swizzle[2] = dk_remap_swizzle(remap[3]);
                    iv.swizzle[3] = dk_remap_swizzle(remap[0]);
                    dkImageDescriptorInitialize(&s_dk.img_descs[e->desc_slot], &iv, false, false);
                    dkCmdBufPushData(s_dk.cmdbuf,
                                     s_dk.data_gpu + s_dk.img_desc_off + e->desc_slot * (u32)sizeof(DkImageDescriptor),
                                     &s_dk.img_descs[e->desc_slot], (u32)sizeof(DkImageDescriptor));
                    e->ctrl1 = ctrl1;
                    if (did_upload) *did_upload = 1;
                }
                return e->desc_slot;
            }
            slot = e;
            break;
        }
    }
    if (!slot) slot = &s_dk.tex_cache[hash];

    u32 t0 = SDL_GetTicks();
    if (!slot->valid || slot->w != w || slot->h != h || slot->fmt != fmt || slot->is_cube != is_cube) {
        DkImageLayoutMaker ilm;
        dkImageLayoutMakerDefaults(&ilm, s_dk.device);
        ilm.type = is_cube ? DkImageType_Cubemap : DkImageType_2D;
        ilm.flags = 0;
        ilm.format = dkfmt;
        ilm.dimensions[0] = w;
        ilm.dimensions[1] = h;
        ilm.dimensions[2] = 1;
        DkImageLayout layout;
        dkImageLayoutInitialize(&layout, &ilm);

        u32 sz = (u32)dkImageLayoutGetSize(&layout);
        u32 al = (u32)dkImageLayoutGetAlignment(&layout);
        u32 off = (s_dk.tex_off + al - 1u) & ~(al - 1u);
        if (off + sz > DK_TEX_MEM_SIZE) {
            static int s_tw = 0;
            if (s_tw < 4) { s_tw++; fprintf(stderr, "[rsx_deko] tex_mem wrap (off=0x%X)\n", off); fflush(stderr); }
            s_dk.tex_off = 0u;
            off = 0u;
            s_dk.next_desc_slot = 0u;
            s_dk.tex_dirty = 0xFFFFu;
            s_dk.tex_bound_mask = 0u;
            memset(s_dk.tex_cache, 0, sizeof(s_dk.tex_cache));
        }
        s_dk.tex_off = off + sz;
        dkImageInitialize(&slot->image, &layout, s_dk.tex_mem, off);
    }

    DkImageView iv;
    dkImageViewDefaults(&iv, &slot->image);
    u8 remap[4];
    rsx_texture_component_remap(ctrl1, fmt, remap);
    iv.swizzle[0] = dk_remap_swizzle(remap[1]);
    iv.swizzle[1] = dk_remap_swizzle(remap[2]);
    iv.swizzle[2] = dk_remap_swizzle(remap[3]);
    iv.swizzle[3] = dk_remap_swizzle(remap[0]);

    for (u32 f = 0; f < faces; f++) {
        void* stg_cpu = NULL;
        DkGpuAddr stg_gpu = 0;
        dk_ring_alloc(dst_bytes, 256u, &stg_cpu, &stg_gpu);
        if (cpu_dec_small_bc) {
            const u8* sface = src + (size_t)f * face_stride;
            if (ea == 0x3E00EB80u || ea == 0x3E011180u) {
                static u32 s_hl_seen[2];
                const int sidx = (ea == 0x3E011180u) ? 1 : 0;
                if (!s_hl_seen[sidx]) {
                    s_hl_seen[sidx] = 1;
                    fprintf(stderr, "[dk_ui_hl] ea=0x%X %ux%u pitch=%u swz=%d blocks:\n",
                            ea, w, h, tl.row_bytes, tl.swizzled);
                    const u32 rows_n = (h + 3u) >> 2;
                    const u32 cols_n = (w + 3u) >> 2;
                    for (u32 r = 0; r < rows_n; r += (rows_n > 4u ? 4u : 1u)) {
                        for (u32 blk = 0; blk < 8u && blk < cols_n; blk++) {
                            const u8* p = sface + (size_t)r * tl.row_bytes + blk * 16u;
                            u16 c0 = (u16)p[8] | ((u16)p[9] << 8);
                            u16 c1 = (u16)p[10] | ((u16)p[11] << 8);
                            u32 ci = (u32)p[12] | ((u32)p[13] << 8) | ((u32)p[14] << 16) | ((u32)p[15] << 24);
                            fprintf(stderr, "  r%u.b%02u: a=(%02X,%02X,%02X%02X%02X%02X%02X%02X) c=(%04X,%04X) ci=%08X\n",
                                    r, blk, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], c0, c1, ci);
                        }
                    }
                    fflush(stderr);
                }
            }
            u8* dst_rgba = (u8*)stg_cpu;
            const u32 bw = (w + 3u) >> 2, bh = (h + 3u) >> 2;
            const u32 blk_sz = (tl.fmt == RSX_TEXFMT_BC3) ? 16u : 8u;
            const u32 dst_stride = w * 4u;
            for (u32 by = 0; by < bh; by++) {
                const u8* srow = sface + (size_t)by * tl.row_bytes;
                for (u32 bx = 0; bx < bw; bx++) {
                    const u8* bp = srow + (size_t)bx * blk_sz;
                    u8 a_lut[8];
                    u64 abits = 0;
                    const u8* cp = bp;
                    if (tl.fmt == RSX_TEXFMT_BC3) {
                        u8 a0 = bp[0], a1 = bp[1];
                        a_lut[0] = a0; a_lut[1] = a1;
                        if (a0 > a1) {
                            for (int i = 0; i < 6; i++) a_lut[2 + i] = (u8)(((6 - i) * (u32)a0 + (1 + i) * (u32)a1 + 3u) / 7u);
                        } else {
                            for (int i = 0; i < 4; i++) a_lut[2 + i] = (u8)(((4 - i) * (u32)a0 + (1 + i) * (u32)a1 + 2u) / 5u);
                            a_lut[6] = 0; a_lut[7] = 255;
                        }
                        for (int i = 0; i < 6; i++) abits |= ((u64)bp[2 + i]) << (8 * i);
                        cp = bp + 8;
                    }
                    u16 c0 = (u16)cp[0] | ((u16)cp[1] << 8);
                    u16 c1 = (u16)cp[2] | ((u16)cp[3] << 8);
                    u32 cbits = (u32)cp[4] | ((u32)cp[5] << 8) | ((u32)cp[6] << 16) | ((u32)cp[7] << 24);
                    u8 rgb[4][4];
                    rgb[0][0] = (u8)(((c0 >> 11) & 31u) * 255u / 31u);
                    rgb[0][1] = (u8)(((c0 >>  5) & 63u) * 255u / 63u);
                    rgb[0][2] = (u8)(( c0        & 31u) * 255u / 31u);
                    rgb[0][3] = 255;
                    rgb[1][0] = (u8)(((c1 >> 11) & 31u) * 255u / 31u);
                    rgb[1][1] = (u8)(((c1 >>  5) & 63u) * 255u / 63u);
                    rgb[1][2] = (u8)(( c1        & 31u) * 255u / 31u);
                    rgb[1][3] = 255;
                    if (tl.fmt == RSX_TEXFMT_BC3 || c0 > c1) {
                        for (int ch = 0; ch < 3; ch++) {
                            rgb[2][ch] = (u8)((2u * rgb[0][ch] + rgb[1][ch] + 1u) / 3u);
                            rgb[3][ch] = (u8)((rgb[0][ch] + 2u * rgb[1][ch] + 1u) / 3u);
                        }
                        rgb[2][3] = 255; rgb[3][3] = 255;
                    } else {
                        for (int ch = 0; ch < 3; ch++) {
                            rgb[2][ch] = (u8)((rgb[0][ch] + rgb[1][ch]) >> 1);
                            rgb[3][ch] = 0;
                        }
                        rgb[2][3] = 255; rgb[3][3] = 0;
                    }
                    for (u32 py = 0; py < 4u && by * 4u + py < h; py++) {
                        for (u32 px = 0; px < 4u && bx * 4u + px < w; px++) {
                            u32 pi = py * 4u + px;
                            u32 cc = (cbits >> (2u * pi)) & 3u;
                            u8 a = (tl.fmt == RSX_TEXFMT_BC3) ? a_lut[(abits >> (3u * pi)) & 7u] : rgb[cc][3];
                            u8* outp = dst_rgba + (size_t)(by * 4u + py) * dst_stride + (size_t)(bx * 4u + px) * 4u;
                            outp[0] = rgb[cc][0]; outp[1] = rgb[cc][1]; outp[2] = rgb[cc][2]; outp[3] = a;
                        }
                    }
                }
            }
        } else {
            rsx_texture_decode(stg_cpu, tl.dst_row_bytes, src + (size_t)f * face_stride, w, h, &tl, rsx_texture_argb_is_rgba());
        }
        DkCopyBuf cb = { stg_gpu, 0, 0 };
        DkImageRect rect = { 0, 0, f, w, h, 1 };
        dkCmdBufCopyBufferToImage(s_dk.cmdbuf, &cb, &iv, &rect, 0);
    }

    u32 dslot = slot->valid ? slot->desc_slot : (++s_dk.next_desc_slot);
    if (dslot >= DK_MAX_TEX_DESCS) { dslot = 1u; s_dk.next_desc_slot = 1u; }
    dkImageDescriptorInitialize(&s_dk.img_descs[dslot], &iv, false, false);
    dkCmdBufPushData(s_dk.cmdbuf,
                     s_dk.data_gpu + s_dk.img_desc_off + dslot * (u32)sizeof(DkImageDescriptor),
                     &s_dk.img_descs[dslot], (u32)sizeof(DkImageDescriptor));

    slot->ea = ea; slot->w = w; slot->h = h; slot->fmt = fmt;
    slot->ctrl1 = ctrl1; slot->addr = addr; slot->ctrl3 = ctrl3; slot->is_cube = is_cube;
    slot->sample_hash = 0u;
    slot->desc_slot = dslot;
    slot->valid = 1;
    if (did_upload) *did_upload = 1;
    s_dk.prof_tex_uploads++;
    s_dk.prof_tex_ms += (SDL_GetTicks() - t0);
    return dslot;
}

static const DkImage* dk_find_rt_hit(u32 ea, u32 w, u32 h, u32* out_w, u32* out_h)
{
    const DekoRtEntry* best = NULL;
    for (u32 i = 0; i < DK_RT_CACHE_SIZE; i++) {
        const DekoRtEntry* e = &s_dk.rt_cache[i];
        if (!e->valid || e->ea != ea) continue;
        if (e->w == w && e->h == h) { best = e; break; }
        if (!best) best = e;
    }
    if (!best) return NULL;
    *out_w = (best->w > w) ? best->w : w;
    *out_h = (best->h > h) ? best->h : h;
    return &best->image;
}

static const DkImage* dk_find_depth_hit(u32 ea, u32 w, u32 h, u32* out_w, u32* out_h)
{
    const DekoDepthEntry* best = NULL;
    for (u32 i = 0; i < DK_DEPTH_CACHE_SIZE; i++) {
        const DekoDepthEntry* e = &s_dk.depth_cache[i];
        if (!e->valid || e->ea != ea) continue;
        if (e->w == w && e->h == h) { best = e; break; }
        if (!best) best = e;
    }
    if (!best) return NULL;
    *out_w = (best->w > w) ? best->w : w;
    *out_h = (best->h > h) ? best->h : h;
    return &best->image;
}

static void dk_bind_texture(void* ud, u32 unit, const rsx_texture_state* t)
{
    (void)ud;
    if (unit >= 16u || !t) return;
    u64 tk0 = dk_ticks();
    s_dk.prof_dktex_calls++;
    if ((t->control0 & 0x80000000u) == 0) {
        if (s_dk.tex[unit].valid) {
            s_dk.tex[unit].valid = 0;
            s_dk.tex[unit].rtt_img = NULL;
            s_dk.tex_dirty |= (1u << unit);
            s_dk.fs_tex_dirty |= (1u << unit);
            s_dk.tex_bound_mask &= ~(1u << unit);
        }
        s_dk.prof_t_dktex += (dk_ticks() - tk0);
        return;
    }
    DekoTexSlot* ts = &s_dk.tex[unit];
    if (ts->valid && !ts->rtt_img && ts->rt_gen == s_dk.rt_gen &&
        ts->raw_off == t->offset && ts->raw_fmt == t->format && ts->raw_rect == t->image_rect &&
        ts->ctrl1 == t->control1 && ts->addr == t->address && ts->ctrl3 == t->control3 &&
        ts->filter == t->filter && !(ts->ea >= 0x20000000u && ts->ea < 0x30000000u)) {
        s_dk.prof_t_dktex += (dk_ticks() - tk0);
        return;
    }
    u32 w = (t->image_rect >> 16) & 0xFFFFu;
    u32 h = t->image_rect & 0xFFFFu;
    u32 ea = cellGcmResolveLocated((t->format & 3u) == 1u, t->offset);
    if (ea == 0xFFFFFFFFu || ea >= 0x5C000000u) {
        if (ts->valid) {
            ts->valid = 0;
            ts->rtt_img = NULL;
            s_dk.tex_dirty |= (1u << unit);
            s_dk.fs_tex_dirty |= (1u << unit);
            s_dk.tex_bound_mask &= ~(1u << unit);
        }
        s_dk.prof_t_dktex += (dk_ticks() - tk0);
        return;
    }
    const u32 fmt = (t->format >> 8) & 0xFFu;
    const u32 base_fmt = fmt & 0x9Fu;
    const int is_cube = (((t->format >> 2) & 1u) != 0 && w == h) ? 1 : 0;
    const int is_dxt = (base_fmt >= 0x86u && base_fmt <= 0x88u);
    const int is_depth_tex = (base_fmt >= 0x90u && base_fmt <= 0x93u);

    const DkImage* rtt_img = NULL;
    int rtt_is_depth = 0;
    u32 rw = w, rh = h;
    if (!is_cube && ((s_dk.rt_bloom[(ea >> 12) & 3u] >> ((ea >> 14) & 63u)) & 1ull)) {
        if (is_depth_tex) {
            rtt_img = dk_find_depth_hit(ea, w, h, &rw, &rh);
            if (rtt_img) rtt_is_depth = 1;
        } else if (!is_dxt) {
            rtt_img = dk_find_rt_hit(ea, w, h, &rw, &rh);
            if (!rtt_img) {
                rtt_img = dk_find_depth_hit(ea, w, h, &rw, &rh);
                if (rtt_img) rtt_is_depth = 1;
            }
        }
    }

    ts->ea = ea;
    ts->w = rtt_img ? rw : w;
    ts->h = rtt_img ? rh : h;
    ts->fmt = fmt;
    ts->mip_levels = (u8)((t->format >> 16) & 0xFFu);
    ts->ctrl1 = t->control1;
    ts->addr = t->address;
    ts->ctrl3 = t->control3;
    ts->filter = t->filter;
    ts->raw_off = t->offset;
    ts->raw_fmt = t->format;
    ts->raw_rect = t->image_rect;
    ts->rt_gen = s_dk.rt_gen;
    ts->is_cube = is_cube;
    ts->rtt_img = rtt_img;
    ts->rtt_is_depth = rtt_is_depth;
    ts->valid = 1;
    s_dk.tex_dirty |= (1u << unit);
    s_dk.fs_tex_dirty |= (1u << unit);
    s_dk.tex_bound_mask &= ~(1u << unit);
    s_dk.prof_t_dktex += (dk_ticks() - tk0);
}

static u32 s_menu_dump_mode = 0; /* 0=wait, 1=dumping_this_frame, 2=done */
static u32 s_ui_dump_active = 0;
u32 dk_get_menu_dump_state(int step)
{
    if (step) {
        if (s_menu_dump_mode == 1u) {
            s_menu_dump_mode = 2u;
        } else if (s_menu_dump_mode == 0u && s_dk.frame_count > 1000u && s_dk.prof_draws >= 18u) {
            s_menu_dump_mode = 1u;
        }
        s_ui_dump_active = ((s_dk.frame_count >= 120u && (s_dk.frame_count % 180u) == 0u &&
                             s_dk.prof_draws >= 8u && s_dk.prof_draws <= 160u) ||
                            (s_dk.frame_count >= 600u && s_dk.frame_count <= 2400u &&
                             (s_dk.frame_count % 60u) == 0u && s_dk.prof_draws <= 40u)) ? 1u : 0u;
    }
    return (s_menu_dump_mode == 1u) ? 1u : 0u;
}

static DkCompareOp dk_compare_op(u32 rsx_fn, DkCompareOp def)
{
    if (rsx_fn >= 0x0200u && rsx_fn <= 0x0207u)
        return (DkCompareOp)((rsx_fn - 0x0200u) + 1u);
    return def;
}

static DkStencilOp dk_stencil_op(u32 rsx_op)
{
    switch (rsx_op) {
    case 0x0000u: return DkStencilOp_Zero;
    case 0x1E00u: return DkStencilOp_Keep;
    case 0x1E01u: return DkStencilOp_Replace;
    case 0x1E02u: return DkStencilOp_Incr;
    case 0x1E03u: return DkStencilOp_Decr;
    case 0x150Au: return DkStencilOp_Invert;
    case 0x8507u: return DkStencilOp_IncrWrap;
    case 0x8508u: return DkStencilOp_DecrWrap;
    default:      return DkStencilOp_Keep;
    }
}

static int dk_apply_rsx_blend(const rsx_state* st)
{
    int bl_en = (st && st->blend_enable) ? 1 : 0;
    u32 sf = (bl_en && st) ? st->blend_sfactor : 0u;
    u32 df = (bl_en && st) ? st->blend_dfactor : 0u;
    u32 eq = (bl_en && st && st->blend_equation) ? st->blend_equation : 0x80068006u;
    u32 bc = (bl_en && st) ? st->blend_color : 0u;

    if (!s_dk.last_bl_valid || s_dk.last_bl_en != bl_en) {
        DkColorState col_st;
        dkColorStateDefaults(&col_st);
        for (u32 i = 0; i < 4u; i++) {
            dkColorStateSetBlendEnable(&col_st, i, bl_en ? true : false);
        }
        dkCmdBufBindColorState(s_dk.cmdbuf, &col_st);
    }

    if (bl_en && (!s_dk.last_bl_valid || !s_dk.last_bl_en ||
                  s_dk.last_bl_sf != sf || s_dk.last_bl_df != df ||
                  s_dk.last_bl_eq != eq || s_dk.last_bl_bc != bc)) {
        DkBlendState blend_st;
        dkBlendStateDefaults(&blend_st);
        blend_st.srcColorBlendFactor = dk_blend_factor(sf & 0xFFFFu, DkBlendFactor_SrcAlpha);
        blend_st.srcAlphaBlendFactor = dk_blend_factor((sf >> 16) & 0xFFFFu, blend_st.srcColorBlendFactor);
        blend_st.dstColorBlendFactor = dk_blend_factor(df & 0xFFFFu, DkBlendFactor_InvSrcAlpha);
        blend_st.dstAlphaBlendFactor = dk_blend_factor((df >> 16) & 0xFFFFu, blend_st.dstColorBlendFactor);
        blend_st.colorBlendOp = dk_blend_op(eq & 0xFFFFu);
        blend_st.alphaBlendOp = dk_blend_op((eq >> 16) & 0xFFFFu);
        dkCmdBufBindBlendStates(s_dk.cmdbuf, 0, &blend_st, 1);

        if (!s_dk.last_bl_valid || !s_dk.last_bl_en || s_dk.last_bl_bc != bc) {
            dkCmdBufSetBlendConst(s_dk.cmdbuf,
                                  ((bc >> 16) & 0xFFu) / 255.0f,
                                  ((bc >> 8)  & 0xFFu) / 255.0f,
                                  ( bc        & 0xFFu) / 255.0f,
                                  ((bc >> 24) & 0xFFu) / 255.0f);
        }
    }
    s_dk.last_bl_valid = 1;
    s_dk.last_bl_en = bl_en;
    s_dk.last_bl_sf = sf;
    s_dk.last_bl_df = df;
    s_dk.last_bl_eq = eq;
    s_dk.last_bl_bc = bc;
    return bl_en;
}

static int dk_apply_pipeline_state(const rsx_state* st, int is_real)
{
    if (st) dk_bind_current_rt(st);
    dk_apply_viewport(st);
    dk_apply_scissor(st);

    int bl_en = dk_apply_rsx_blend(st);

    u32 cm = st ? st->color_mask : 0xFFFFFFFFu;
    if (!s_dk.last_cw_valid || s_dk.last_cw_cm != cm) {
        DkColorWriteState cw_st;
        dkColorWriteStateDefaults(&cw_st);
        if (st) {
            u32 dk_cm = ((cm & 0x00FF0000u) ? DkColorMask_R : 0u) |
                        ((cm & 0x0000FF00u) ? DkColorMask_G : 0u) |
                        ((cm & 0x000000FFu) ? DkColorMask_B : 0u) |
                        ((cm & 0xFF000000u) ? DkColorMask_A : 0u);
            for (u32 i = 0; i < 4u; i++) dkColorWriteStateSetMask(&cw_st, i, dk_cm);
        }
        dkCmdBufBindColorWriteState(s_dk.cmdbuf, &cw_st);
        s_dk.last_cw_valid = 1;
        s_dk.last_cw_cm = cm;
    }

    u32 cull_en = (is_real && st) ? st->cull_face_enable : 0u;
    u32 cull_fc = (cull_en && st) ? st->cull_face : 0u;
    u32 front_fc = (is_real && st) ? st->front_face : 0u;
    u32 poly_fill = (is_real && st) ? st->poly_offset_fill : 0u;
    float poly_b = poly_fill ? st->poly_offset_bias : 0.0f;
    float poly_s = poly_fill ? st->poly_offset_scale : 0.0f;
    if (!s_dk.last_rast_valid || s_dk.last_rast_real != is_real ||
        s_dk.last_cull_en != cull_en || (cull_en && s_dk.last_cull_face != cull_fc) ||
        s_dk.last_front_face != front_fc || s_dk.last_poly_fill != poly_fill ||
        (poly_fill && (s_dk.last_poly_bias != poly_b || s_dk.last_poly_scale != poly_s))) {
        DkRasterizerState rast;
        dkRasterizerStateDefaults(&rast);
        if (is_real && st) {
            if (!cull_en) rast.cullMode = DkFace_None;
            else if (cull_fc == 0x0404u) rast.cullMode = DkFace_Front;
            else if (cull_fc == 0x0408u) rast.cullMode = DkFace_FrontAndBack;
            else rast.cullMode = DkFace_Back;
            rast.frontFace = (front_fc == 0x0901u) ? DkFrontFace_CCW : DkFrontFace_CW;
            if (poly_fill) {
                rast.depthBiasEnableMask = DkPolygonFlag_Fill;
                dkCmdBufSetDepthBias(s_dk.cmdbuf, poly_b, 0.0f, poly_s);
            }
        } else {
            rast.cullMode = DkFace_None;
        }
        dkCmdBufBindRasterizerState(s_dk.cmdbuf, &rast);
        s_dk.last_rast_valid = 1;
        s_dk.last_rast_real = is_real;
        s_dk.last_cull_en = cull_en;
        s_dk.last_cull_face = cull_fc;
        s_dk.last_front_face = front_fc;
        s_dk.last_poly_fill = poly_fill;
        s_dk.last_poly_bias = poly_b;
        s_dk.last_poly_scale = poly_s;
    }

    u32 z_en = (is_real && st) ? (st->depth_test_enable ? 1u : 0u) : 0u;
    u32 z_mk = (z_en && st->depth_mask) ? 1u : 0u;
    u32 z_fn = z_en ? st->depth_func : 0u;
    u32 st_en = (is_real && st && st->stencil_test_enable) ? 1u : 0u;
    u32 sh0 = 0u, sh1 = 0u;
    if (st_en) {
        sh0 = (st->stencil_func & 0xFFFFu) ^ (st->stencil_op_fail << 8) ^
              (st->stencil_op_zfail << 16) ^ (st->stencil_op_zpass << 24) ^
              ((st->stencil_ref & 0xFFu) | ((st->stencil_mask & 0xFFu) << 8) | ((st->stencil_write_mask & 0xFFu) << 16));
        sh1 = st->two_sided_stencil ? (
              (st->back_stencil_func & 0xFFFFu) ^ (st->back_stencil_op_fail << 8) ^
              (st->back_stencil_op_zfail << 16) ^ (st->back_stencil_op_zpass << 24) ^
              ((st->back_stencil_ref & 0xFFu) | ((st->back_stencil_mask & 0xFFu) << 8) | ((st->back_stencil_write_mask & 0xFFu) << 16))
              ) : 0xA5A5A5A5u;
    }
    if (!s_dk.last_ds_valid || s_dk.last_ds_real != is_real ||
        s_dk.last_z_en != z_en || s_dk.last_z_mask != z_mk ||
        (z_en && s_dk.last_z_func != z_fn) || s_dk.last_st_en != st_en ||
        (st_en && (s_dk.last_st_hash0 != sh0 || s_dk.last_st_hash1 != sh1))) {
        DkDepthStencilState ds;
        dkDepthStencilStateDefaults(&ds);
        if (is_real && st) {
            ds.depthTestEnable = z_en ? true : false;
            ds.depthWriteEnable = z_mk ? true : false;
            ds.depthCompareOp = dk_compare_op(z_fn, DkCompareOp_Less);
            ds.stencilTestEnable = st_en ? true : false;
            if (st_en) {
                u32 b_fn    = st->two_sided_stencil ? st->back_stencil_func       : st->stencil_func;
                u32 b_ref   = st->two_sided_stencil ? st->back_stencil_ref        : st->stencil_ref;
                u32 b_mask  = st->two_sided_stencil ? st->back_stencil_mask       : st->stencil_mask;
                u32 b_wmask = st->two_sided_stencil ? st->back_stencil_write_mask : st->stencil_write_mask;
                u32 b_fail  = st->two_sided_stencil ? st->back_stencil_op_fail    : st->stencil_op_fail;
                u32 b_zfail = st->two_sided_stencil ? st->back_stencil_op_zfail   : st->stencil_op_zfail;
                u32 b_zpass = st->two_sided_stencil ? st->back_stencil_op_zpass   : st->stencil_op_zpass;

                ds.stencilFrontCompareOp   = dk_compare_op(st->stencil_func, DkCompareOp_Always);
                ds.stencilFrontFailOp      = dk_stencil_op(st->stencil_op_fail);
                ds.stencilFrontDepthFailOp = dk_stencil_op(st->stencil_op_zfail);
                ds.stencilFrontPassOp      = dk_stencil_op(st->stencil_op_zpass);

                ds.stencilBackCompareOp   = dk_compare_op(b_fn, DkCompareOp_Always);
                ds.stencilBackFailOp      = dk_stencil_op(b_fail);
                ds.stencilBackDepthFailOp = dk_stencil_op(b_zfail);
                ds.stencilBackPassOp      = dk_stencil_op(b_zpass);

                dkCmdBufSetStencil(s_dk.cmdbuf, DkFace_Front, (u8)(st->stencil_write_mask & 0xFFu),
                                   (u8)(st->stencil_ref & 0xFFu), (u8)(st->stencil_mask & 0xFFu));
                dkCmdBufSetStencil(s_dk.cmdbuf, DkFace_Back, (u8)(b_wmask & 0xFFu),
                                   (u8)(b_ref & 0xFFu), (u8)(b_mask & 0xFFu));
            }
        } else {
            ds.depthTestEnable = false;
            ds.depthWriteEnable = false;
        }
        dkCmdBufBindDepthStencilState(s_dk.cmdbuf, &ds);
        s_dk.last_ds_valid = 1;
        s_dk.last_ds_real = is_real;
        s_dk.last_z_en = z_en;
        s_dk.last_z_mask = z_mk;
        s_dk.last_z_func = z_fn;
        s_dk.last_st_en = st_en;
        s_dk.last_st_hash0 = sh0;
        s_dk.last_st_hash1 = sh1;
    }
    return bl_en;
}

static void dk_bind_rsx_textures(u32 unit_mask)
{
    unit_mask &= 0xFFFFu;
    if (!unit_mask) return;
    int max_units = 32 - __builtin_clz(unit_mask);
    u32 todo = s_dk.tex_dirty & unit_mask;
    if (todo == 0u && (s_dk.tex_bound_mask & unit_mask) == unit_mask) return;

    int did_upload = 0;
    int did_rtt = 0;
    while (todo) {
        int u = __builtin_ctz(todo);
        todo &= todo - 1u;
        s_dk.tex_handles[u] = dkMakeTextureHandle(0, 0);
        if (s_dk.tex[u].valid) {
            u32 fmt8 = s_dk.tex[u].fmt;
            u32 mips = s_dk.tex[u].mip_levels;
            u32 smp_id = dk_sampler_slot(s_dk.tex[u].addr, s_dk.tex[u].filter, s_dk.tex[u].is_cube);
            if (s_dk.tex[u].rtt_img) {
                DkImageView iv;
                dkImageViewDefaults(&iv, s_dk.tex[u].rtt_img);
                if (s_dk.tex[u].rtt_is_depth) {
                    iv.dsSource = DkDsSource_Depth;
                    iv.swizzle[0] = DkImageSwizzle_Red;
                    iv.swizzle[1] = DkImageSwizzle_Red;
                    iv.swizzle[2] = DkImageSwizzle_Red;
                    iv.swizzle[3] = DkImageSwizzle_One;
                } else {
                    u8 remap[4];
                    rsx_texture_component_remap(s_dk.tex[u].ctrl1, fmt8, remap);
                    iv.swizzle[0] = dk_remap_swizzle(remap[1]);
                    iv.swizzle[1] = dk_remap_swizzle(remap[2]);
                    iv.swizzle[2] = dk_remap_swizzle(remap[3]);
                    iv.swizzle[3] = dk_remap_swizzle(remap[0]);
                }
                u32 dslot = DK_RT_DESC_BASE + (u32)u;
                dkImageDescriptorInitialize(&s_dk.img_descs[dslot], &iv, false, false);
                dkCmdBufPushData(s_dk.cmdbuf,
                                 s_dk.data_gpu + s_dk.img_desc_off + dslot * (u32)sizeof(DkImageDescriptor),
                                 &s_dk.img_descs[dslot], (u32)sizeof(DkImageDescriptor));
                s_dk.tex_handles[u] = dkMakeTextureHandle(dslot, smp_id);
                did_rtt = 1;
            } else {
                u32 ds = dk_upload_texture(s_dk.tex[u].ea, s_dk.tex[u].w, s_dk.tex[u].h, fmt8,
                                           s_dk.tex[u].ctrl1, s_dk.tex[u].addr, s_dk.tex[u].ctrl3,
                                           s_dk.tex[u].is_cube, mips, &did_upload);
                s_dk.tex_handles[u] = dkMakeTextureHandle(ds, smp_id);
                if (!did_upload && !(s_dk.tex[u].ea >= 0x20000000u && s_dk.tex[u].ea < 0x30000000u)) {
                    s_dk.tex_dirty &= ~(1u << u);
                }
            }
        } else {
            s_dk.tex_dirty &= ~(1u << u);
        }
    }
    if (did_upload || did_rtt) {
        dkCmdBufBarrier(s_dk.cmdbuf, did_rtt ? DkBarrier_Fragments : DkBarrier_Primitives,
                        DkInvalidateFlags_Image | DkInvalidateFlags_Descriptors);
    }
    dkCmdBufBindTextures(s_dk.cmdbuf, DkStage_Fragment, 0, s_dk.tex_handles, (u32)max_units);
    s_dk.tex_bound_mask = (s_dk.tex_bound_mask | ((1u << max_units) - 1u)) & ~s_dk.tex_dirty;
    s_dk.last_tex_max = max_units;
}

static void dk_emit_draw(u32 prim, const void* verts, u32 stride, u32 nverts, const u32* inds, u32 ninds)
{
    void* v_cpu = NULL; DkGpuAddr v_gpu = 0;
    dk_ring_alloc(nverts * stride, 16u, &v_cpu, &v_gpu);
    memcpy(v_cpu, verts, (size_t)nverts * stride);
    dkCmdBufBindVtxBuffer(s_dk.cmdbuf, 0, v_gpu, nverts * stride);

    DkPrimitive dkprim = DkPrimitive_Triangles;
    if (prim == 6u) dkprim = DkPrimitive_TriangleStrip;
    else if (prim == 7u || prim == 10u) dkprim = DkPrimitive_TriangleFan;
    else if (prim == 1u) dkprim = DkPrimitive_Points;
    else if (prim == 2u) dkprim = DkPrimitive_Lines;
    else if (prim == 4u) dkprim = DkPrimitive_LineStrip;

    if (inds && ninds > 0) {
        void* i_cpu = NULL; DkGpuAddr i_gpu = 0;
        dk_ring_alloc(ninds * 4u, 16u, &i_cpu, &i_gpu);
        memcpy(i_cpu, inds, ninds * 4u);
        dkCmdBufBindIdxBuffer(s_dk.cmdbuf, DkIdxFormat_Uint32, i_gpu);
        dkCmdBufDrawIndexed(s_dk.cmdbuf, dkprim, ninds, 1, 0, 0, 0);
    } else {
        dkCmdBufDraw(s_dk.cmdbuf, dkprim, nverts, 1, 0, 0);
    }
}

static void dk_submit_fb(const rsx_state* st, u32 prim, const DekoVert* verts, u32 nverts, const u32* inds, u32 ninds)
{
    if (!s_dk.inited || nverts == 0) return;
    dk_begin_frame();
    u32 ts0 = SDL_GetTicks();
    s_dk.prof_draws++;
    s_dk.prof_verts += nverts;

    const DkShader* sh[2] = { &s_dk.vsh_fb, &s_dk.fsh_fb };
    dkCmdBufBindShaders(s_dk.cmdbuf, DkStageFlag_GraphicsMask, sh, 2);
    s_dk.last_vs = sh[0]; s_dk.last_fs = sh[1];
    s_dk.last_vtx_mask = -2;

    static const DkVtxAttribState kAttr[3] = {
        { 0, 0, 0,  DkVtxAttribSize_4x32, DkVtxAttribType_Float, 0 },
        { 0, 0, 16, DkVtxAttribSize_4x32, DkVtxAttribType_Float, 0 },
        { 0, 0, 32, DkVtxAttribSize_4x32, DkVtxAttribType_Float, 0 },
    };
    static const DkVtxBufferState kBuf = { sizeof(DekoVert), 0 };
    dkCmdBufBindVtxAttribState(s_dk.cmdbuf, kAttr, 3);
    dkCmdBufBindVtxBufferState(s_dk.cmdbuf, &kBuf, 1);

    int yuv_mode = dk_is_yuv_mode();

    int screen_mode = 0;
    float max_xy = 0.0f;
    for (u32 i = 0; i < nverts && i < 16u; i++) {
        float ax = fabsf(verts[i].pos[0]);
        float ay = fabsf(verts[i].pos[1]);
        if (ax > max_xy) max_xy = ax;
        if (ay > max_xy) max_xy = ay;
    }
    if (max_xy > 2.0f && max_xy <= 2048.0f) screen_mode = 1;

    DekoFallbackUBO* u_cpu = NULL; DkGpuAddr u_gpu = 0;
    dk_ring_alloc((u32)sizeof(DekoFallbackUBO), DK_UNIFORM_BUF_ALIGNMENT, (void**)&u_cpu, &u_gpu);
    u_cpu->params[0] = s_dk.tex[0].valid ? 1.0f : 0.0f;
    u_cpu->params[1] = (float)yuv_mode;
    u_cpu->params[2] = (float)screen_mode;
    u_cpu->params[3] = 0.0f;
    u_cpu->uv_vp[0] = (s_dk.tex[0].valid && (s_dk.tex[0].fmt & 0x40u) && s_dk.tex[0].w) ? (1.0f / (float)s_dk.tex[0].w) : 1.0f;
    u_cpu->uv_vp[1] = (s_dk.tex[0].valid && (s_dk.tex[0].fmt & 0x40u) && s_dk.tex[0].h) ? (1.0f / (float)s_dk.tex[0].h) : 1.0f;
    u_cpu->uv_vp[2] = (float)s_dk.width;
    u_cpu->uv_vp[3] = (float)s_dk.height;
    dkCmdBufBindUniformBuffer(s_dk.cmdbuf, DkStage_Vertex,   0, u_gpu, sizeof(DekoFallbackUBO));
    dkCmdBufBindUniformBuffer(s_dk.cmdbuf, DkStage_Fragment, 0, u_gpu, sizeof(DekoFallbackUBO));
    s_dk.last_vp_gpu = 0;
    s_dk.last_fp_gpu = 0;
    s_dk.last_fp_ea = 0;
    s_dk.last_al_gpu_bound = 0;

    int bl_en = dk_apply_pipeline_state(st, 0);
    if (s_dk.frame_count >= 900u && s_dk.cur_rt_is_disp && s_dk.prof_draws <= 12u && st &&
        (st->viewport_w < 1200u || st->viewport_h < 600u || st->scissor_w < 1200u || st->scissor_h < 600u)) {
        static int s_fb_opt = 0;
        if (s_fb_opt < 12) {
            s_fb_opt++;
            fprintf(stderr, "[dk_opt_fb] f=%llu d=%u rt=0x%X(%ux%u) vp=(%u,%u,%u,%u) sc=(%u,%u,%u,%u) bbox=(%.1f,%.1f)-(%.1f,%.1f) t0=(0x%X,%ux%u)\n",
                    (unsigned long long)s_dk.frame_count, s_dk.prof_draws, st->surface_color_offset[0],
                    s_dk.cur_rt_w, s_dk.cur_rt_h, st->viewport_x, st->viewport_y, st->viewport_w, st->viewport_h,
                    st->scissor_x, st->scissor_y, st->scissor_w, st->scissor_h,
                    verts[0].pos[0], verts[0].pos[1], verts[nverts > 2 ? 2 : 0].pos[0], verts[nverts > 2 ? 2 : 0].pos[1],
                    s_dk.tex[0].ea, s_dk.tex[0].w, s_dk.tex[0].h);
        }
    }
    dk_bind_rsx_textures(0x7u);

    float minx = verts[0].pos[0], maxx = verts[0].pos[0];
    float miny = verts[0].pos[1], maxy = verts[0].pos[1];
    for (u32 k = 1; k < nverts; k++) {
        if (verts[k].pos[0] < minx) minx = verts[k].pos[0];
        if (verts[k].pos[0] > maxx) maxx = verts[k].pos[0];
        if (verts[k].pos[1] < miny) miny = verts[k].pos[1];
        if (verts[k].pos[1] > maxy) maxy = verts[k].pos[1];
    }
    static int s_odd_tr = 0;
    static u32 s_fb_small_f = 0, s_fb_small_n = 0;
    if (s_dk.frame_count != s_fb_small_f) { s_fb_small_f = (u32)s_dk.frame_count; s_fb_small_n = 0; }
    extern u32 dk_get_menu_dump_state(int step);
    const int dump_menu = dk_get_menu_dump_state(0);
    const int is_odd = (!yuv_mode && s_dk.frame_count >= 750u && (miny < 500.0f || (maxx - minx) > 450.0f) && s_odd_tr < 20);
    const int fb_small = (!yuv_mode && s_dk.frame_count >= 120u && (s_dk.frame_count % 120u) == 0u && s_dk.prof_draws <= 120u && s_fb_small_n < 8u);
    const int dump_frame = (s_dk.frame_count == 950u) || dump_menu;
    if (s_dk_draw_trace < 8 || dump_frame || is_odd || fb_small) {
        if (fb_small) s_fb_small_n++;
        u32 amask = 0;
        if (st) {
            for (u32 a = 0; a < 16u; a++) if (st->vertex_attribs[a].enabled) amask |= (1u << a);
        }
        fprintf(stderr,
                "[dk_draw #%u] f=%llu prim=%u nv=%u ni=%u scr=%d yuv=%d bl=%d sf=0x%X df=0x%X am=0x%X "
                "rt=0x%X(%ux%u) vp=%u fp=0x%X bbox=(%.1f,%.1f)-(%.1f,%.1f) c0=(%.2f,%.2f,%.2f,%.2f) t0=(%d,%ux%u,0x%X)\n",
                s_dk.prof_draws, (unsigned long long)s_dk.frame_count,
                prim, nverts, ninds, screen_mode, yuv_mode, bl_en,
                st ? st->blend_sfactor : 0u, st ? st->blend_dfactor : 0u, amask,
                st ? st->surface_color_offset[0] : 0u,
                st ? st->surface_clip_w : 0u, st ? st->surface_clip_h : 0u,
                st ? st->vp_ucode_bytes : 0u, st ? st->shader_program : 0u,
                minx, miny, maxx, maxy,
                verts[0].col[0], verts[0].col[1], verts[0].col[2], verts[0].col[3],
                s_dk.tex[0].valid, s_dk.tex[0].w, s_dk.tex[0].h, s_dk.tex[0].fmt);
        fflush(stderr);
        if (is_odd) s_odd_tr++;
        else if (!dump_frame) s_dk_draw_trace++;
    }

    if (s_ui_dump_active && s_dk.prof_draws <= 160u && st) {
        fprintf(stderr,
                "[dk_ui_fb] f=%llu d=%u prim=%u nv=%u ni=%u scr=%d yuv=%d rt=0x%X(%ux%u,disp=%d) "
                "vp=(%u,%u,%u,%u) sc=(%u,%u,%u,%u) bl=%u(0x%X,0x%X,0x%X,0x%X) z=(%u,%u) st=%u cm=0x%X "
                "bbox=(%.1f,%.1f)-(%.1f,%.1f) uv0=(%.3f,%.3f) t0=(ea=0x%X,%ux%u,fmt=0x%X,c1=0x%X,addr=0x%X,flt=0x%X,rtt=%d)\n",
                (unsigned long long)s_dk.frame_count, s_dk.prof_draws, prim, nverts, ninds,
                screen_mode, yuv_mode, st->surface_color_offset[0], s_dk.cur_rt_w, s_dk.cur_rt_h, s_dk.cur_rt_is_disp,
                st->viewport_x, st->viewport_y, st->viewport_w, st->viewport_h,
                st->scissor_x, st->scissor_y, st->scissor_w, st->scissor_h,
                st->blend_enable, st->blend_sfactor, st->blend_dfactor, st->blend_equation, st->blend_color,
                st->depth_test_enable, st->depth_mask, st->stencil_test_enable, st->color_mask,
                minx, miny, maxx, maxy, verts[0].uv[0], verts[0].uv[1],
                s_dk.tex[0].ea, s_dk.tex[0].w, s_dk.tex[0].h, s_dk.tex[0].fmt, s_dk.tex[0].ctrl1,
                s_dk.tex[0].addr, s_dk.tex[0].filter, s_dk.tex[0].rtt_img ? 1 : 0);
    }
    dk_emit_draw(prim, verts, (u32)sizeof(DekoVert), nverts, inds, ninds);
    s_dk.prof_submit_ms += (SDL_GetTicks() - ts0);
}

static void dk_submit_real_gpu(const rsx_state* st, u32 prim,
                               DkGpuAddr v_gpu, u32 v_bytes, u16 attr_mask,
                               DkGpuAddr i_gpu, u32 ninds, u32 nverts,
                               const DkShader* vs, u32 vp_max_c,
                               const DkShader* fs, u32 fp_ea, u32 fp_const_cnt, u32 fs_tex_reads)
{
    if (!s_dk.inited || nverts == 0) return;
    dk_begin_frame();
    u32 ts0 = SDL_GetTicks();
    u64 tk0 = dk_ticks();
    s_dk.prof_draws++;
    s_dk.prof_verts += nverts;

    if (s_dk.last_vs != vs || s_dk.last_fs != fs) {
        const DkShader* sh[2] = { vs, fs };
        dkCmdBufBindShaders(s_dk.cmdbuf, DkStageFlag_GraphicsMask, sh, 2);
        s_dk.last_vs = vs;
        s_dk.last_fs = fs;
    }

    const u32 pack_cnt = (u32)__builtin_popcount(attr_mask);
    const u32 v_stride = pack_cnt ? (pack_cnt * 16u) : 16u;
    if (s_dk.last_vtx_mask != (int)attr_mask) {
        if (attr_mask == 0xFFFFu) {
            DkVtxAttribState kAttr16[16];
            for (u32 a = 0; a < 16u; a++) {
                kAttr16[a] = (DkVtxAttribState){ 0, 0, (u16)(a * 16u), DkVtxAttribSize_4x32, DkVtxAttribType_Float, 0 };
            }
            static const DkVtxBufferState kBuf16 = { 16u * 16u, 0 };
            dkCmdBufBindVtxAttribState(s_dk.cmdbuf, kAttr16, 16);
            dkCmdBufBindVtxBufferState(s_dk.cmdbuf, &kBuf16, 1);
        } else {
            DkVtxAttribState kAttr[16];
            u32 off = 0u;
            for (u32 a = 0; a < 16u; a++) {
                if ((attr_mask >> a) & 1u) {
                    kAttr[a] = (DkVtxAttribState){ 0, 0, (u16)off, DkVtxAttribSize_4x32, DkVtxAttribType_Float, 0 };
                    off += 16u;
                } else {
                    kAttr[a] = (DkVtxAttribState){ 1, 0, (u16)(a * 16u), DkVtxAttribSize_4x32, DkVtxAttribType_Float, 0 };
                }
            }
            const DkVtxBufferState kBuf2[2] = { { v_stride, 0u }, { 0u, 0u } };
            dkCmdBufBindVtxAttribState(s_dk.cmdbuf, kAttr, 16);
            dkCmdBufBindVtxBufferState(s_dk.cmdbuf, kBuf2, 2);
        }
        s_dk.last_vtx_mask = (int)attr_mask;
    }
    u64 tk_cnst = dk_ticks();
    s_dk.prof_t_sh += (tk_cnst - tk0);

    /* VPConst: vp_posscale (16B) + vp_posoffset (16B) + vp_c[vp_max_c] */
    static float s_last_vp_c[512][4];
    const float z_scale = (st->viewport_scale[2] != 0.0f) ? st->viewport_scale[2] : 1.0f;
    const float z_off   = (st->viewport_scale[2] != 0.0f) ? st->viewport_offset[2] : 0.0f;
    if (s_dk.last_vp_gpu && vp_max_c <= s_dk.last_vp_max_c &&
        z_scale == s_dk.last_z_scale && z_off == s_dk.last_z_off &&
        (st->vp_const_gen == s_dk.last_vp_gen ||
         memcmp(s_last_vp_c, st->vertex_constants, (size_t)vp_max_c * 16u) == 0)) {
        /* Already bound on DkStage_Vertex slot 0 since last_vp_gpu != 0. */
        s_dk.last_vp_gen = st->vp_const_gen;
    } else {
        u32 vp_bytes = (32u + vp_max_c * 16u + 255u) & ~255u;
        s_dk.prof_vp_kb += (vp_bytes >> 10);
        u8* vp_cpu = NULL; DkGpuAddr vp_gpu = 0;
        dk_ring_alloc(vp_bytes, DK_UNIFORM_BUF_ALIGNMENT, (void**)&vp_cpu, &vp_gpu);
        float* vp_f = (float*)vp_cpu;
        vp_f[0] = 1.0f; vp_f[1] = 1.0f; vp_f[2] = z_scale; vp_f[3] = 1.0f;
        vp_f[4] = 0.0f; vp_f[5] = 0.0f; vp_f[6] = z_off;   vp_f[7] = 0.0f;
        memcpy(vp_f + 8, st->vertex_constants, (size_t)vp_max_c * 16u);
        memcpy(s_last_vp_c, st->vertex_constants, (size_t)vp_max_c * 16u);
        dkCmdBufBindUniformBuffer(s_dk.cmdbuf, DkStage_Vertex, 0, vp_gpu, vp_bytes);
        s_dk.last_vp_gen = st->vp_const_gen;
        s_dk.last_vp_max_c = vp_max_c;
        s_dk.last_z_scale = z_scale;
        s_dk.last_z_off = z_off;
        s_dk.last_vp_gpu = vp_gpu;
        s_dk.last_vp_bytes = vp_bytes;
    }
    u64 tk_fpc = dk_ticks();
    s_dk.prof_t_vpc += (tk_fpc - tk_cnst);

    /* FPConst (binding=1) — 128-entry constant cache + last-bound skip */
    if (fp_const_cnt > 0u && vm_base && fp_ea) {
        u32 fp_bytes = (fp_const_cnt * 16u + 255u) & ~255u;
        if (s_dk.last_fp_gpu && s_dk.last_fp_frame == s_dk.frame_count &&
            s_dk.last_fp_ea == fp_ea && s_dk.last_fp_cnt == fp_const_cnt && s_dk.last_fp_bytes == fp_bytes) {
            /* already bound in this command buffer slice */
        } else {
        typedef struct {
            u32 fp_ea, fp_cnt, prog_bytes, valid;
            u64 prog_hash, head8, tail8, frame_id;
            DkGpuAddr fp_gpu;
            float vals[128][4];
        } DekoFpConstCache;
        static DekoFpConstCache s_fpc[128];
        if (fp_const_cnt <= 128u) {
            u32 fslot = (fp_ea ^ (fp_ea >> 7) ^ fp_const_cnt) & 127u;
            DekoFpConstCache* ce = NULL;
            int fhit = 0;
            for (u32 p = 0; p < 8u; p++) {
                DekoFpConstCache* c = &s_fpc[(fslot + p) & 127u];
                if (!c->valid) { ce = c; break; }
                if (c->fp_ea == fp_ea && c->fp_cnt == fp_const_cnt && c->prog_bytes > 0u) {
                    u64 h8 = 0, t8 = 0;
                    memcpy(&h8, vm_base + fp_ea, 8);
                    memcpy(&t8, vm_base + fp_ea + c->prog_bytes - 8u, 8);
                    if (h8 == c->head8 && t8 == c->tail8) {
                        if (c->frame_id == s_dk.frame_count) { ce = c; fhit = 1; break; }
                        u64 ph = dk_fast_hash64(vm_base + fp_ea, c->prog_bytes);
                        if (ph == c->prog_hash) { ce = c; fhit = 1; break; }
                    }
                    ce = c; break;
                }
            }
            if (!ce) ce = &s_fpc[fslot];
            DkGpuAddr bind_fp_gpu = 0;
            if (fhit && ce->frame_id == s_dk.frame_count && ce->fp_gpu) {
                bind_fp_gpu = ce->fp_gpu;
            } else {
                if (!fhit) {
                    static rsx_fp_constant_block fc;
                    int got = rsx_fp_collect_constants(vm_base + fp_ea, 16384u, &fc);
                    if (got < 0) got = 0;
                    if ((u32)got < fp_const_cnt) memset(fc.values[got], 0, (size_t)(fp_const_cnt - (u32)got) * 16u);
                    u32 pb = rsx_fp_program_size(vm_base + fp_ea, 16384u);
                    if (pb == 0u || pb > 8192u) pb = 256u;
                    memcpy(ce->vals, fc.values, (size_t)fp_const_cnt * 16u);
                    ce->fp_ea = fp_ea; ce->fp_cnt = fp_const_cnt; ce->prog_bytes = pb;
                    memcpy(&ce->head8, vm_base + fp_ea, 8);
                    memcpy(&ce->tail8, vm_base + fp_ea + pb - 8u, 8);
                    ce->prog_hash = dk_fast_hash64(vm_base + fp_ea, pb);
                    ce->valid = 1;
                }
                void* fp_cpu = NULL; DkGpuAddr fp_gpu = 0;
                dk_ring_alloc(fp_bytes, DK_UNIFORM_BUF_ALIGNMENT, &fp_cpu, &fp_gpu);
                memcpy(fp_cpu, ce->vals, (size_t)fp_const_cnt * 16u);
                ce->fp_gpu = fp_gpu;
                ce->frame_id = s_dk.frame_count;
                bind_fp_gpu = fp_gpu;
            }
            if (bind_fp_gpu && bind_fp_gpu != s_dk.last_fp_gpu) {
                dkCmdBufBindUniformBuffer(s_dk.cmdbuf, DkStage_Fragment, 1, bind_fp_gpu, fp_bytes);
                s_dk.last_fp_gpu = bind_fp_gpu;
            }
            s_dk.last_fp_ea = fp_ea; s_dk.last_fp_cnt = fp_const_cnt;
            s_dk.last_fp_bytes = fp_bytes; s_dk.last_fp_frame = s_dk.frame_count;
        } else {
            static rsx_fp_constant_block fc;
            int got = rsx_fp_collect_constants(vm_base + fp_ea, 16384u, &fc);
            if (got < 0) got = 0;
            if ((u32)got < fp_const_cnt) memset(fc.values[got], 0, (size_t)(fp_const_cnt - (u32)got) * 16u);
            void* fp_cpu = NULL; DkGpuAddr fp_gpu = 0;
            dk_ring_alloc(fp_bytes, DK_UNIFORM_BUF_ALIGNMENT, &fp_cpu, &fp_gpu);
            memcpy(fp_cpu, fc.values, (size_t)fp_const_cnt * 16u);
            dkCmdBufBindUniformBuffer(s_dk.cmdbuf, DkStage_Fragment, 1, fp_gpu, fp_bytes);
            s_dk.last_fp_gpu = fp_gpu; s_dk.last_fp_ea = fp_ea;
            s_dk.last_fp_cnt = fp_const_cnt; s_dk.last_fp_bytes = fp_bytes; s_dk.last_fp_frame = s_dk.frame_count;
        }
        }
    }

    /* FPAlpha (binding=2) */
    {
        const int al_en = st->alpha_test_enable ? 1 : 0;
        const u32 afn = (st->alpha_func >= 0x0200u && st->alpha_func <= 0x0207u) ? (st->alpha_func - 0x0200u) : 7u;
        const float aref = al_en ? rsx_fp_alpha_ref(st->alpha_ref, st->surface_format & 0x1Fu) : 0.0f;
        if (!s_dk.last_al_valid || s_dk.last_al_en != al_en || (al_en && (s_dk.last_al_fn != afn || s_dk.last_al_ref != aref))) {
            float* al_cpu = NULL; DkGpuAddr al_gpu = 0;
            dk_ring_alloc(256u, DK_UNIFORM_BUF_ALIGNMENT, (void**)&al_cpu, &al_gpu);
            al_cpu[0] = (float)al_en; al_cpu[1] = (float)afn; al_cpu[2] = aref; al_cpu[3] = 0.0f;
            s_dk.last_al_valid = 1; s_dk.last_al_en = al_en; s_dk.last_al_fn = afn; s_dk.last_al_ref = aref;
            s_dk.last_al_gpu = al_gpu;
        }
        if (s_dk.last_al_gpu_bound != s_dk.last_al_gpu) {
            dkCmdBufBindUniformBuffer(s_dk.cmdbuf, DkStage_Fragment, 2, s_dk.last_al_gpu, 256u);
            s_dk.last_al_gpu_bound = s_dk.last_al_gpu;
        }
    }

    u64 tk_pipe = dk_ticks();
    s_dk.prof_t_fpc += (tk_pipe - tk_fpc);
    s_dk.prof_t_cnst += (tk_pipe - tk_cnst);
    dk_apply_pipeline_state(st, 1);
    u64 tk_tex = dk_ticks();
    s_dk.prof_t_pipe += (tk_tex - tk_pipe);
    dk_bind_rsx_textures(fs_tex_reads);
    u64 tk_draw = dk_ticks();
    s_dk.prof_t_tex += (tk_draw - tk_tex);

    if (attr_mask == 0xFFFFu) {
        dkCmdBufBindVtxBuffer(s_dk.cmdbuf, 0, v_gpu, v_bytes);
    } else {
        void* c_cpu = NULL; DkGpuAddr c_gpu = 0;
        dk_ring_alloc(256u, 16u, &c_cpu, &c_gpu);
        memcpy(c_cpu, st->vertex_data4f, 256u);
        const DkBufExtents exts[2] = {
            { pack_cnt ? v_gpu : c_gpu, pack_cnt ? v_bytes : 256u },
            { c_gpu, 256u }
        };
        dkCmdBufBindVtxBuffers(s_dk.cmdbuf, 0, exts, 2);
    }

    DkPrimitive dkprim = DkPrimitive_Triangles;
    if (prim == 6u) dkprim = DkPrimitive_TriangleStrip;
    else if (prim == 7u || prim == 10u) dkprim = DkPrimitive_TriangleFan;
    else if (prim == 1u) dkprim = DkPrimitive_Points;
    else if (prim == 2u) dkprim = DkPrimitive_Lines;
    else if (prim == 4u) dkprim = DkPrimitive_LineStrip;

    if (i_gpu && ninds > 0) {
        dkCmdBufBindIdxBuffer(s_dk.cmdbuf, DkIdxFormat_Uint32, i_gpu);
        dkCmdBufDrawIndexed(s_dk.cmdbuf, dkprim, ninds, 1, 0, 0, 0);
    } else {
        dkCmdBufDraw(s_dk.cmdbuf, dkprim, nverts, 1, 0, 0);
    }
    if (s_ui_dump_active && s_dk.prof_draws <= 160u && st) {
        fprintf(stderr,
                "[dk_ui] f=%llu d=%u prim=%u ni=%u nv=%u rt=0x%X(%ux%u,disp=%d) "
                "vp=(%u,%u,%u,%u) sc=(%u,%u,%u,%u) bl=%u(0x%X,0x%X,0x%X,0x%X) z=(%u,%u,0x%X) "
                "st=%u al=(%u,0x%X) cm=0x%X vps=%u fp=0x%X tr=0x%X am=0x%X "
                "t0=(ea=0x%X,%ux%u,fmt=0x%X,c1=0x%X,c3=0x%X,mip=%u,addr=0x%X,flt=0x%X,rtt=%d)\n",
                (unsigned long long)s_dk.frame_count, s_dk.prof_draws, prim, ninds, nverts,
                st->surface_color_offset[0], s_dk.cur_rt_w, s_dk.cur_rt_h, s_dk.cur_rt_is_disp,
                st->viewport_x, st->viewport_y, st->viewport_w, st->viewport_h,
                st->scissor_x, st->scissor_y, st->scissor_w, st->scissor_h,
                st->blend_enable, st->blend_sfactor, st->blend_dfactor, st->blend_equation, st->blend_color,
                st->depth_test_enable, st->depth_mask, st->depth_func, st->stencil_test_enable,
                st->alpha_test_enable, st->alpha_ref, st->color_mask,
                st->transform_program_start, fp_ea, fs_tex_reads, attr_mask,
                s_dk.tex[0].ea, s_dk.tex[0].w, s_dk.tex[0].h, s_dk.tex[0].fmt, s_dk.tex[0].ctrl1,
                s_dk.tex[0].ctrl3, s_dk.tex[0].mip_levels, s_dk.tex[0].addr, s_dk.tex[0].filter, s_dk.tex[0].rtt_img ? 1 : 0);
        if (s_dk.prof_draws >= 12u && s_dk.prof_draws <= 38u) {
            u32 idx0 = 0;
            u32 iea = cellGcmResolveLocated((st->index_array_dma & 0xFu) == 1u, st->index_array_offset);
            if (iea != 0xFFFFFFFFu && vm_base && iea + 2u <= 0x5C000000u) {
                idx0 = ((st->index_array_dma >> 4) & 1u)
                     ? (((u32)vm_base[iea] << 8) | vm_base[iea + 1u])
                     : (((u32)vm_base[iea] << 24) | ((u32)vm_base[iea + 1u] << 16) | ((u32)vm_base[iea + 2u] << 8) | vm_base[iea + 3u]);
            }
            float p0[4] = {0}, p1[4] = {0}, uv0[4] = {0}, uv1[4] = {0};
            if (st->vertex_attribs[0].enabled) {
                rsx_fetch_attrib(st, 0u, idx0, p0);
                rsx_fetch_attrib(st, 0u, idx0 + 2u, p1);
            }
            if (st->vertex_attribs[2].enabled) {
                rsx_fetch_attrib(st, 2u, idx0, uv0);
                rsx_fetch_attrib(st, 2u, idx0 + 2u, uv1);
            }
            const u8* tb = (vm_base && s_dk.tex[0].ea < 0x5C000000u) ? (vm_base + s_dk.tex[0].ea) : NULL;
            fprintf(stderr,
                    "[dk_ui_ex] d=%u af0=0x%X af2=0x%X c3=(%.2f,%.2f,%.2f,%.2f) p=(%.2f,%.2f)->(%.2f,%.2f) "
                    "uv=(%.3f,%.3f)->(%.3f,%.3f) tex16=%02X%02X%02X%02X_%02X%02X%02X%02X_%02X%02X%02X%02X_%02X%02X%02X%02X\n",
                    s_dk.prof_draws, st->vertex_attribs[0].format, st->vertex_attribs[2].format,
                    st->vertex_data4f[3][0], st->vertex_data4f[3][1], st->vertex_data4f[3][2], st->vertex_data4f[3][3],
                    p0[0], p0[1], p1[0], p1[1], uv0[0], uv0[1], uv1[0], uv1[1],
                    tb?tb[0]:0, tb?tb[1]:0, tb?tb[2]:0, tb?tb[3]:0, tb?tb[4]:0, tb?tb[5]:0, tb?tb[6]:0, tb?tb[7]:0,
                    tb?tb[8]:0, tb?tb[9]:0, tb?tb[10]:0, tb?tb[11]:0, tb?tb[12]:0, tb?tb[13]:0, tb?tb[14]:0, tb?tb[15]:0);
            if (s_dk.tex[0].ea == 0x3E00EB80u) {
                float p_all[4][4] = {{0}}, uv_all[4][4] = {{0}};
                u32 is16 = (st->index_array_dma >> 4) & 1u;
                u32 base_iea = cellGcmResolveLocated((st->index_array_dma & 0xFu) == 1u, st->index_array_offset);
                for (u32 vi = 0; vi < 4u && vi < ninds; vi++) {
                    u32 iea = (base_iea != 0xFFFFFFFFu && vm_base && base_iea + vi * (is16 ? 2u : 4u) + 4u <= 0x5C000000u)
                              ? (base_iea + vi * (is16 ? 2u : 4u)) : 0u;
                    u32 idx = iea ? (is16 ? (((u32)vm_base[iea] << 8) | vm_base[iea + 1u])
                                          : (((u32)vm_base[iea] << 24) | ((u32)vm_base[iea + 1u] << 16) | ((u32)vm_base[iea + 2u] << 8) | vm_base[iea + 3u])) : vi;
                    if (st->vertex_attribs[0].enabled) rsx_fetch_attrib(st, 0u, idx, p_all[vi]);
                    if (st->vertex_attribs[2].enabled) rsx_fetch_attrib(st, 2u, idx, uv_all[vi]);
                }
                fprintf(stderr, "[dk_ui_hlv] d=%u v0=(%.1f,%.1f %.3f,%.3f) v1=(%.1f,%.1f %.3f,%.3f) v2=(%.1f,%.1f %.3f,%.3f) v3=(%.1f,%.1f %.3f,%.3f) "
                        "vc0=(%.4f,%.4f,%.4f,%.4f) vc1=(%.4f,%.4f,%.4f,%.4f) vc3=(%.4f,%.4f,%.4f,%.4f)\n",
                        s_dk.prof_draws,
                        p_all[0][0], p_all[0][1], uv_all[0][0], uv_all[0][1],
                        p_all[1][0], p_all[1][1], uv_all[1][0], uv_all[1][1],
                        p_all[2][0], p_all[2][1], uv_all[2][0], uv_all[2][1],
                        p_all[3][0], p_all[3][1], uv_all[3][0], uv_all[3][1],
                        st->vertex_constants[0][0], st->vertex_constants[0][1], st->vertex_constants[0][2], st->vertex_constants[0][3],
                        st->vertex_constants[1][0], st->vertex_constants[1][1], st->vertex_constants[1][2], st->vertex_constants[1][3],
                        st->vertex_constants[3][0], st->vertex_constants[3][1], st->vertex_constants[3][2], st->vertex_constants[3][3]);
            }
        }
    }
    if (s_dk.frame_count >= 600u && s_dk.cur_rt_is_disp && st && s_dk.prof_draws <= 35u &&
        (st->scissor_w < 1200u || st->scissor_h < 600u || st->viewport_w < 1200u || st->viewport_h < 600u || s_dk.prof_draws <= 8u)) {
        static int s_opt_sc = 0;
        if (s_opt_sc < 18 && (st->scissor_w < 1200u || st->scissor_h < 600u || st->viewport_w < 1200u || st->viewport_h < 600u)) {
            s_opt_sc++;
            fprintf(stderr, "[dk_opt_sc] f=%llu d=%u rt=0x%X(%ux%u) vp=(%u,%u,%u,%u) sc=(%u,%u,%u,%u) fp=0x%X t0=(0x%X,%ux%u)\n",
                    (unsigned long long)s_dk.frame_count, s_dk.prof_draws,
                    st->surface_color_offset[0], s_dk.cur_rt_w, s_dk.cur_rt_h,
                    st->viewport_x, st->viewport_y, st->viewport_w, st->viewport_h,
                    st->scissor_x, st->scissor_y, st->scissor_w, st->scissor_h,
                    fp_ea, s_dk.tex[0].ea, s_dk.tex[0].w, s_dk.tex[0].h);
        }
    }
    if (s_dk.frame_count >= 120u && (s_dk.frame_count % 180u) == 0u && s_dk.prof_draws <= 16u && st) {
        fprintf(stderr, "[dk_small] f=%llu d=%u prim=%u ni=%u nv=%u rt=0x%X(%ux%u) vp=(%u,%u,%u,%u) sc=(%u,%u,%u,%u) am=0x%X t0=(0x%X,%ux%u,rtt=%d)\n",
                (unsigned long long)s_dk.frame_count, s_dk.prof_draws, prim, ninds, nverts,
                st->surface_color_offset[0], s_dk.cur_rt_w, s_dk.cur_rt_h,
                st->viewport_x, st->viewport_y, st->viewport_w, st->viewport_h,
                st->scissor_x, st->scissor_y, st->scissor_w, st->scissor_h, attr_mask,
                s_dk.tex[0].ea, s_dk.tex[0].w, s_dk.tex[0].h, s_dk.tex[0].rtt_img ? 1 : 0);
        fflush(stderr);
    }
    s_dk.prof_t_draw += (dk_ticks() - tk_draw);
    s_dk.prof_submit_ms += (SDL_GetTicks() - ts0);
}

static void dk_submit_real(const rsx_state* st, u32 prim, const float (*verts16)[16][4], u32 nverts,
                           const u32* inds, u32 ninds,
                           const DkShader* vs, u32 vp_max_c,
                           const DkShader* fs, u32 fp_ea, u32 fp_const_cnt, u32 fs_tex_reads)
{
    if (!s_dk.inited || nverts == 0) return;
    dk_begin_frame();
    const u32 v_bytes = nverts * (16u * 16u);
    void* v_cpu = NULL; DkGpuAddr v_gpu = 0;
    dk_ring_alloc(v_bytes, 16u, &v_cpu, &v_gpu);
    memcpy(v_cpu, verts16, v_bytes);
    DkGpuAddr i_gpu = 0;
    if (inds && ninds > 0) {
        void* i_cpu = NULL;
        dk_ring_alloc(ninds * 4u, 16u, &i_cpu, &i_gpu);
        memcpy(i_cpu, inds, ninds * 4u);
    }
    dk_submit_real_gpu(st, prim, v_gpu, v_bytes, 0xFFFFu, i_gpu, ninds, nverts,
                       vs, vp_max_c, fs, fp_ea, fp_const_cnt, fs_tex_reads);
}

static int dk_is_valid_color4(const float c[4])
{
    int nz = (c[0] != 0.0f || c[1] != 0.0f || c[2] != 0.0f || c[3] != 0.0f);
    if (!nz) return 0;
    for (int k = 0; k < 4; k++) {
        if (c[k] < -0.1f || c[k] > 2.0f) return 0;
    }
    return 1;
}

static u32* dk_build_quad_inds(u32 prim, u32 count, u32* out_ninds)
{
    *out_ninds = 0u;
    if (prim == 8u && count >= 4u) {
        u32 nq = count / 4u;
        u32* inds = (u32*)malloc(nq * 6u * sizeof(u32));
        if (!inds) return NULL;
        for (u32 q = 0; q < nq; q++) {
            u32 b = q * 4u;
            inds[q * 6 + 0] = b + 0; inds[q * 6 + 1] = b + 1; inds[q * 6 + 2] = b + 2;
            inds[q * 6 + 3] = b + 0; inds[q * 6 + 4] = b + 2; inds[q * 6 + 5] = b + 3;
        }
        *out_ninds = nq * 6u;
        return inds;
    }
    if (prim == 9u && count >= 4u) {
        u32 nq = (count - 2u) / 2u;
        u32* inds = (u32*)malloc(nq * 6u * sizeof(u32));
        if (!inds) return NULL;
        for (u32 q = 0; q < nq; q++) {
            u32 b = q * 2u;
            inds[q * 6 + 0] = b + 0; inds[q * 6 + 1] = b + 1; inds[q * 6 + 2] = b + 3;
            inds[q * 6 + 3] = b + 0; inds[q * 6 + 4] = b + 3; inds[q * 6 + 5] = b + 2;
        }
        *out_ninds = nq * 6u;
        return inds;
    }
    return NULL;
}

static void dk_submit_prim_fb(const rsx_state* st, u32 prim, const DekoVert* dv, u32 count)
{
    u32 ninds = 0u;
    u32* inds = dk_build_quad_inds(prim, count, &ninds);
    if (inds) {
        dk_submit_fb(st, 5u, dv, count, inds, ninds);
        free(inds);
    } else {
        dk_submit_fb(st, prim, dv, count, NULL, 0);
    }
}

static void dk_submit_prim_real(const rsx_state* st, u32 prim, const float (*dv16)[16][4], u32 count,
                                const DkShader* vs, u32 vp_max_c,
                                const DkShader* fs, u32 fp_ea, u32 fp_const_cnt, u32 fs_tex_reads)
{
    u32 ninds = 0u;
    u32* inds = dk_build_quad_inds(prim, count, &ninds);
    if (inds) {
        dk_submit_real(st, 5u, dv16, count, inds, ninds, vs, vp_max_c, fs, fp_ea, fp_const_cnt, fs_tex_reads);
        free(inds);
    } else {
        dk_submit_real(st, prim, dv16, count, NULL, 0, vs, vp_max_c, fs, fp_ea, fp_const_cnt, fs_tex_reads);
    }
}

static int dk_resolve_shaders(const rsx_state* st,
                              const DkShader** out_vs, u32* out_vp_max_c, u32* out_vp_in_mask,
                              const DkShader** out_fs, u32* out_fp_ea, u32* out_fp_consts, u32* out_tex_reads)
{
    static u64 s_cur_vp_head = 0ull, s_cur_fp_head = 0ull;
    u64 vp_head = 0ull;
    const u32 vp_off_b = st->transform_program_start * 16u;
    if (vp_off_b + 8u <= sizeof(st->vp_ucode)) memcpy(&vp_head, st->vp_ucode + vp_off_b, 8u);

    const DkShader* vs = NULL;
    u32 vp_max_c = 512u, vp_in_mask = 0xFFFFu;
    if (s_dk.cur_vs_valid && !st->shader_dirty && s_dk.cur_vs_gen == s_dk.sh_gen &&
        s_dk.cur_vp_start == st->transform_program_start &&
        s_dk.cur_vp_bytes == st->vp_ucode_bytes &&
        s_dk.cur_vp_br == st->transform_branch_bits &&
        s_cur_vp_head == vp_head) {
        vs = s_dk.cur_vs;
        vp_max_c = s_dk.cur_vp_max_c;
        vp_in_mask = s_dk.cur_vp_in_mask;
    } else {
        vs = dk_get_vs(st, &vp_max_c, &vp_in_mask);
        if (vs) {
            s_dk.cur_vs_valid = 1;
            s_dk.cur_vs_gen = s_dk.sh_gen;
            s_dk.cur_vp_start = st->transform_program_start;
            s_dk.cur_vp_bytes = st->vp_ucode_bytes;
            s_dk.cur_vp_br = st->transform_branch_bits;
            s_cur_vp_head = vp_head;
            s_dk.cur_vs = vs;
            s_dk.cur_vp_max_c = vp_max_c;
            s_dk.cur_vp_in_mask = vp_in_mask;
        } else {
            s_dk.cur_vs_valid = 0;
        }
    }

    const DkShader* fs = NULL;
    u32 fp_ea = 0u, fp_const_cnt = 0u, fs_tex_reads = 0xFFFFu;
    u64 fp_head = 0ull;
    if (s_dk.cur_fs_valid && !st->shader_dirty && s_dk.cur_fs_gen == s_dk.sh_gen &&
        s_dk.cur_fp_prog == st->shader_program &&
        (s_dk.cur_fp_ctrl & 0x40u) == (st->shader_control & 0x40u) &&
        (s_dk.fs_tex_dirty & s_dk.cur_fs_tex_reads) == 0u &&
        vm_base && s_dk.cur_fp_ea < 0x5C000000u &&
        (memcpy(&fp_head, vm_base + s_dk.cur_fp_ea, 8u), fp_head == s_cur_fp_head)) {
        fs = s_dk.cur_fs;
        fp_ea = s_dk.cur_fp_ea;
        fp_const_cnt = s_dk.cur_fp_const_cnt;
        fs_tex_reads = s_dk.cur_fs_tex_reads;
    } else {
        fs = dk_get_fs(st, &fp_ea, &fp_const_cnt, &fs_tex_reads);
        if (fs) {
            s_dk.cur_fs_valid = 1;
            s_dk.cur_fs_gen = s_dk.sh_gen;
            s_dk.cur_fp_prog = st->shader_program;
            s_dk.cur_fp_ctrl = st->shader_control;
            s_cur_fp_head = 0ull;
            if (vm_base && fp_ea + 8u <= 0x5C000000u) memcpy(&s_cur_fp_head, vm_base + fp_ea, 8u);
            s_dk.cur_fs = fs;
            s_dk.cur_fp_ea = fp_ea;
            s_dk.cur_fp_const_cnt = fp_const_cnt;
            s_dk.cur_fs_tex_reads = fs_tex_reads;
            s_dk.fs_tex_dirty &= ~fs_tex_reads;
        } else {
            s_dk.cur_fs_valid = 0;
        }
    }

    *out_vs = vs;
    if (out_vp_max_c) *out_vp_max_c = vp_max_c;
    if (out_vp_in_mask) *out_vp_in_mask = vp_in_mask;
    *out_fs = fs;
    if (out_fp_ea) *out_fp_ea = fp_ea;
    if (out_fp_consts) *out_fp_consts = fp_const_cnt;
    if (out_tex_reads) *out_tex_reads = fs_tex_reads;
    return (vs != NULL && fs != NULL) ? 1 : 0;
}

static inline void dk_select_quad_ib(u32 prim, u32 count, DkGpuAddr* out_igpu, u32* out_ninds, u32* out_prim)
{
    if (prim == 8u && count >= 4u && count <= 65536u && s_dk.quad_ib_gpu) {
        *out_igpu = s_dk.quad_ib_gpu;
        *out_ninds = (count / 4u) * 6u;
        *out_prim = 5u;
        return;
    }
    if (prim == 9u && count >= 4u && count <= 32768u && s_dk.qstrip_ib_gpu) {
        *out_igpu = s_dk.qstrip_ib_gpu;
        *out_ninds = ((count - 2u) / 2u) * 6u;
        *out_prim = 5u;
        return;
    }
    *out_igpu = 0;
    *out_ninds = 0u;
    *out_prim = prim;
}

typedef struct {
    const u8* base[16];
    u32 stride[16];
    u8  type[16];
    u8  size[16];
    u32 fast_mask;
    u32 slow_mask;
    u32 base_idx;
    u32 min_ei;
} DekoAttrFetchCtx;

static void dk_prepare_attr_ctx(const rsx_state* st, u32 min_vi, u32 max_vi, u32 vp_in_mask, DekoAttrFetchCtx* ctx);
static void dk_prepare_vb_alloc(const rsx_state* st, const DekoAttrFetchCtx* fctx,
                                u32 min_idx, u32 span, u16 attr_mask, u32 pack_cnt, u32 v_stride,
                                u64 tk_start, DkGpuAddr* out_v_gpu, u32* out_v_bytes);

static void dk_draw_arrays(void* ud, u32 prim, u32 first, u32 count)
{
    (void)ud;
    const rsx_state* st = s_dk.state;
    if (!s_dk.inited || !st || count == 0 || count > 65536u) return;
    pthread_mutex_lock(&s_dk_mtx);
    if (s_dk_trace < 8) {
        fprintf(stderr, "[dk_trace] draw_arrays prim=%u first=%u count=%u\n", prim, first, count);
        fflush(stderr);
        s_dk_trace++;
    }
    u32 tf0 = SDL_GetTicks();

    u32 vp_max_c = 512u, vp_in_mask = 0xFFFFu, fp_ea = 0u, fp_const_cnt = 0u, fs_tex_reads = 0xFFFFu;
    const DkShader* vs = NULL;
    const DkShader* fs = NULL;
    if (!dk_is_yuv_mode() &&
        dk_resolve_shaders(st, &vs, &vp_max_c, &vp_in_mask, &fs, &fp_ea, &fp_const_cnt, &fs_tex_reads)) {
        u64 tk1 = dk_ticks();
        DekoAttrFetchCtx fctx;
        dk_prepare_attr_ctx(st, first, first + count - 1u, vp_in_mask, &fctx);
        u64 tk2 = dk_ticks();
        s_dk.prof_t_prep += (tk2 - tk1);
        u32 dis_m = (vp_in_mask & 0xFFFFu) & ~(fctx.fast_mask | fctx.slow_mask);
        u32 nd_m = 0u;
        while (dis_m) {
            int a = __builtin_ctz(dis_m); dis_m &= dis_m - 1u;
            const float* d = st->vertex_data4f[a];
            if (d[0] != 0.0f || d[1] != 0.0f || d[2] != 0.0f || d[3] != 1.0f) nd_m |= (1u << a);
        }
        const u16 attr_mask = (u16)((fctx.fast_mask | fctx.slow_mask | nd_m) & 0xFFFFu);
        const u32 pack_cnt = (u32)__builtin_popcount(attr_mask);
        const u32 v_stride = pack_cnt ? (pack_cnt * 16u) : 16u;
        DkGpuAddr v_gpu = 0;
        u32 v_bytes = 0u;
        dk_prepare_vb_alloc(st, &fctx, first, count, attr_mask, pack_cnt, v_stride, tk2, &v_gpu, &v_bytes);
        s_dk.prof_t_vb += (dk_ticks() - tk2);
        DkGpuAddr i_gpu = 0;
        u32 ninds = 0u, out_prim = prim;
        dk_select_quad_ib(prim, count, &i_gpu, &ninds, &out_prim);
        s_dk.prof_fetch_ms += (SDL_GetTicks() - tf0);
        dk_submit_real_gpu(st, out_prim, v_gpu, v_bytes, attr_mask, i_gpu, ninds, count,
                           vs, vp_max_c, fs, fp_ea, fp_const_cnt, fs_tex_reads);
        pthread_mutex_unlock(&s_dk_mtx);
        return;
    }

    DekoVert* dv = (DekoVert*)malloc(count * sizeof(DekoVert));
    if (!dv) { pthread_mutex_unlock(&s_dk_mtx); return; }
    for (u32 i = 0; i < count; i++) {
        u32 idx = first + i;
        if (st->vertex_attribs[0].enabled) rsx_fetch_attrib(st, 0, idx, dv[i].pos);
        else memcpy(dv[i].pos, st->vertex_data4f[0], 16);

        if (st->vertex_attribs[9].enabled) {
            rsx_fetch_attrib(st, 9, idx, dv[i].col);
        } else if (st->vertex_attribs[3].enabled) {
            rsx_fetch_attrib(st, 3, idx, dv[i].col);
        } else if (dk_is_valid_color4(st->vertex_data4f[9])) {
            memcpy(dv[i].col, st->vertex_data4f[9], 16);
        } else if (dk_is_valid_color4(st->vertex_data4f[3])) {
            memcpy(dv[i].col, st->vertex_data4f[3], 16);
        } else {
            dv[i].col[0] = dv[i].col[1] = dv[i].col[2] = dv[i].col[3] = 1.0f;
        }

        if (st->vertex_attribs[8].enabled) {
            rsx_fetch_attrib(st, 8, idx, dv[i].uv);
        } else if (st->vertex_attribs[1].enabled) {
            rsx_fetch_attrib(st, 1, idx, dv[i].uv);
        } else if (st->vertex_attribs[2].enabled) {
            rsx_fetch_attrib(st, 2, idx, dv[i].uv);
        } else if (st->vertex_data4f[8][0] != 0.0f || st->vertex_data4f[8][1] != 0.0f) {
            memcpy(dv[i].uv, st->vertex_data4f[8], 16);
        } else {
            memcpy(dv[i].uv, st->vertex_data4f[1], 16);
        }
    }
    s_dk.prof_fetch_ms += (SDL_GetTicks() - tf0);

    dk_submit_prim_fb(st, prim, dv, count);
    free(dv);
    pthread_mutex_unlock(&s_dk_mtx);
}

static int dk_ensure_ebuf(size_t need)
{
    if (need <= s_dk.ecap) return 1;
    size_t nc = s_dk.ecap ? s_dk.ecap : 4096u;
    while (nc < need) nc *= 2u;
    u32* nb = (u32*)realloc(s_dk.ebuf, nc * sizeof(u32));
    if (!nb) return 0;
    s_dk.ebuf = nb;
    s_dk.ecap = nc;
    return 1;
}

static int dk_ensure_vbuf16(size_t need)
{
    if (need <= s_dk.vcap16) return 1;
    size_t nc = s_dk.vcap16 ? s_dk.vcap16 : 2048u;
    while (nc < need) nc *= 2u;
    float (*nb)[16][4] = (float (*)[16][4])realloc(s_dk.vbuf16, nc * sizeof(*s_dk.vbuf16));
    if (!nb) return 0;
    s_dk.vbuf16 = nb;
    s_dk.vcap16 = nc;
    return 1;
}

static void dk_prepare_attr_ctx(const rsx_state* st, u32 min_vi, u32 max_vi, u32 vp_in_mask, DekoAttrFetchCtx* ctx)
{
    ctx->fast_mask = 0u;
    ctx->slow_mask = 0u;
    ctx->base_idx  = st->vertex_data_base_index;
    ctx->min_ei    = min_vi + ctx->base_idx;
    if (!vm_base) return;
    u32 min_ei = ctx->min_ei;
    u32 max_ei = max_vi + ctx->base_idx;
    u32 delta_b = (max_ei >= min_ei) ? (max_ei - min_ei) : 0u;
    u32 pg_valid[2] = { 0u, 0u }, pg_id[2] = { 0u, 0u }, pg_ea[2] = { 0u, 0u };
    u32 em = (st->vertex_enabled_mask ? (u32)st->vertex_enabled_mask : 0xFFFFu) & (vp_in_mask & 0xFFFFu);
    while (em) {
        int a = __builtin_ctz(em);
        em &= em - 1u;
        const rsx_vertex_attrib* va = &st->vertex_attribs[a];
        if (!va->enabled) continue;
        if (va->frequency <= 1 && va->type >= 1 && va->type <= 7) {
            int is_main = (va->offset & 0x80000000u) != 0;
            u32 off0 = (va->offset & 0x7FFFFFFFu) + st->vertex_data_base_offset + min_ei * va->stride;
            u32 off1 = (va->offset & 0x7FFFFFFFu) + st->vertex_data_base_offset + max_ei * va->stride;
            u32 off0_m = is_main ? (off0 & 0x0FFFFFFFu) : off0;
            u32 off1_m = is_main ? (off1 & 0x0FFFFFFFu) : off1;
            u32 pg0 = off0_m >> 20;
            u32 ea0, ea1;
            if (pg0 == (off1_m >> 20) && max_ei >= min_ei) {
                u32 k = ((u32)is_main << 16) | (pg0 & 0xFFFFu);
                u32 ks = (pg0 ^ ((u32)is_main * 7u)) & 127u;
                if (pg_valid[is_main] && pg_id[is_main] == pg0) {
                    ea0 = pg_ea[is_main] + (off0_m & 0xFFFFFu);
                } else if (s_dk.attr_pg_key[ks] == k) {
                    ea0 = s_dk.attr_pg_ea[ks] + (off0_m & 0xFFFFFu);
                    pg_valid[is_main] = 1u;
                    pg_id[is_main] = pg0;
                    pg_ea[is_main] = s_dk.attr_pg_ea[ks];
                } else {
                    ea0 = cellGcmResolveLocated(!is_main, off0);
                    if (ea0 != 0xFFFFFFFFu && !(ea0 >= 0x50600000u && ea0 < 0x58000000u)) {
                        u32 base_pg = ea0 - (off0_m & 0xFFFFFu);
                        pg_valid[is_main] = 1u;
                        pg_id[is_main] = pg0;
                        pg_ea[is_main] = base_pg;
                        s_dk.attr_pg_key[ks] = k;
                        s_dk.attr_pg_ea[ks] = base_pg;
                    }
                }
                ea1 = (ea0 != 0xFFFFFFFFu) ? (ea0 + delta_b * va->stride) : 0xFFFFFFFFu;
            } else {
                ea0 = cellGcmResolveLocated(!is_main, off0);
                ea1 = cellGcmResolveLocated(!is_main, off1);
            }
            if (ea0 >= 0x50600000u && ea0 < 0x58000000u) continue;
            if (ea0 != 0xFFFFFFFFu && ea1 != 0xFFFFFFFFu &&
                (ea1 - ea0) == delta_b * va->stride) {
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

static inline float dk_rd_bef(const u8* p)
{
    u32 v; memcpy(&v, p, 4); v = __builtin_bswap32(v);
    float f; memcpy(&f, &v, 4);
    return f;
}

static inline float dk_rd_half_be(const u8* p)
{
    u16 h; memcpy(&h, p, 2); h = __builtin_bswap16(h);
#ifdef __aarch64__
    __fp16 fh; memcpy(&fh, &h, 2);
    return (float)fh;
#else
    u32 s = ((u32)(h & 0x8000u)) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x03FFu, out;
    if (e == 0) {
        if (m == 0) out = s;
        else { e = 113u; while ((m & 0x0400u) == 0) { m <<= 1; e--; } out = s | (e << 23) | ((m & 0x03FFu) << 13); }
    } else if (e == 31) out = s | 0x7F800000u | (m << 13);
    else out = s | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &out, 4); return f;
#endif
}

static void dk_decode_attrib_elem(u32 type, u32 n, const u8* p, float dst[4])
{
    switch (type) {
    case 2:
        for (u32 k = 0; k < n; k++) dst[k] = dk_rd_bef(p + k * 4u);
        break;
    case 6: {
        u32 word; memcpy(&word, p, 4); word = __builtin_bswap32(word);
        s32 x = (s32)(word & 0x7FFu), y = (s32)((word >> 11) & 0x7FFu), z = (s32)((word >> 22) & 0x3FFu);
        if (x & 0x400) x -= 0x800; if (y & 0x400) y -= 0x800; if (z & 0x200) z -= 0x400;
        dst[0] = (float)x * (1.0f / 1023.0f); dst[1] = (float)y * (1.0f / 1023.0f);
        dst[2] = (float)z * (1.0f / 511.0f); dst[3] = 1.0f;
        break;
    }
    case 3:
        for (u32 k = 0; k < n; k++) dst[k] = dk_rd_half_be(p + k * 2u);
        break;
    case 4:
        for (u32 k = 0; k < n; k++) dst[k] = (float)p[k] * (1.0f / 255.0f);
        break;
    case 1:
        for (u32 k = 0; k < n; k++) { u16 r; memcpy(&r, p + k * 2u, 2); dst[k] = (float)(s16)__builtin_bswap16(r) * (1.0f / 32767.0f); }
        break;
    case 5:
        for (u32 k = 0; k < n; k++) { u16 r; memcpy(&r, p + k * 2u, 2); dst[k] = (float)(s16)__builtin_bswap16(r); }
        break;
    case 7:
        for (u32 k = 0; k < n; k++) dst[k] = (float)p[k];
        break;
    }
}

static void dk_emit_vert_fast(const rsx_state* st, const DekoAttrFetchCtx* ctx, u32 idx, float out[16][4])
{
    memcpy(out, st->vertex_data4f, 16u * 16u);
    u32 rel_ei = (idx + ctx->base_idx) - ctx->min_ei;
    u32 m = ctx->fast_mask;
    while (m) {
        int a = __builtin_ctz(m); m &= m - 1u;
        dk_decode_attrib_elem(ctx->type[a], ctx->size[a], ctx->base[a] + (size_t)rel_ei * ctx->stride[a], out[a]);
    }
    m = ctx->slow_mask;
    while (m) {
        int a = __builtin_ctz(m); m &= m - 1u;
        rsx_fetch_attrib(st, (u32)a, idx, out[a]);
    }
}

static void dk_emit_verts_span(const rsx_state* st, const DekoAttrFetchCtx* ctx,
                               u32 min_idx, u32 span, float (*out_buf)[16][4])
{
    for (u32 i = 0; i < span; i++) memcpy(out_buf[i], st->vertex_data4f, 16u * 16u);
    u32 m = ctx->fast_mask;
    while (m) {
        int a = __builtin_ctz(m); m &= m - 1u;
        const u8* p = ctx->base[a];
        const size_t str = (size_t)ctx->stride[a];
        const u32 n = ctx->size[a], tp = ctx->type[a];
        for (u32 i = 0; i < span; i++, p += str) {
            dk_decode_attrib_elem(tp, n, p, out_buf[i][a]);
        }
    }
    m = ctx->slow_mask;
    while (m) {
        int a = __builtin_ctz(m); m &= m - 1u;
        for (u32 i = 0; i < span; i++) rsx_fetch_attrib(st, (u32)a, min_idx + i, out_buf[i][a]);
    }
}

static void dk_emit_verts_packed(const rsx_state* st, const DekoAttrFetchCtx* ctx,
                                 u32 min_idx, u32 span, u16 attr_mask, u8* out_base, u32 v_stride)
{
    u32 slot_off[16] = {0};
    u32 off = 0u;
    for (u32 a = 0; a < 16u; a++) {
        if ((attr_mask >> a) & 1u) {
            slot_off[a] = off;
            off += 16u;
        }
    }
    u32 m = ctx->fast_mask;
    while (m) {
        int a = __builtin_ctz(m); m &= m - 1u;
        const u8* p = ctx->base[a];
        const size_t str = (size_t)ctx->stride[a];
        const u32 n = ctx->size[a], tp = ctx->type[a];
        const float* def = st->vertex_data4f[a];
        u8* dst = out_base + slot_off[a];
        if (str == 0u) {
            float val[4];
            memcpy(val, def, 16u);
            dk_decode_attrib_elem(tp, n, p, val);
            for (u32 i = 0; i < span; i++, dst += v_stride) {
                memcpy(dst, val, 16u);
            }
            continue;
        }
        if (tp == 2u && n == 3u) {
            const float d3 = def[3];
            for (u32 i = 0; i < span; i++, p += str, dst += v_stride) {
                __builtin_prefetch(p + str * 4u, 0, 0);
                u32 v0, v1, v2;
                memcpy(&v0, p + 0u, 4); memcpy(&v1, p + 4u, 4); memcpy(&v2, p + 8u, 4);
                u32* dw = (u32*)dst;
                dw[0] = __builtin_bswap32(v0);
                dw[1] = __builtin_bswap32(v1);
                dw[2] = __builtin_bswap32(v2);
                ((float*)dst)[3] = d3;
            }
        } else if (tp == 2u && n == 4u) {
            for (u32 i = 0; i < span; i++, p += str, dst += v_stride) {
                __builtin_prefetch(p + str * 4u, 0, 0);
#ifdef __aarch64__
                uint8x16_t raw = vld1q_u8(p);
                vst1q_u8(dst, vrev32q_u8(raw));
#else
                u32 v0, v1, v2, v3;
                memcpy(&v0, p + 0u, 4); memcpy(&v1, p + 4u, 4); memcpy(&v2, p + 8u, 4); memcpy(&v3, p + 12u, 4);
                u32* dw = (u32*)dst;
                dw[0] = __builtin_bswap32(v0); dw[1] = __builtin_bswap32(v1);
                dw[2] = __builtin_bswap32(v2); dw[3] = __builtin_bswap32(v3);
#endif
            }
        } else if (tp == 2u && n == 2u) {
            const float d2 = def[2], d3 = def[3];
            for (u32 i = 0; i < span; i++, p += str, dst += v_stride) {
                __builtin_prefetch(p + str * 4u, 0, 0);
                u32 v0, v1;
                memcpy(&v0, p + 0u, 4); memcpy(&v1, p + 4u, 4);
                u32* dw = (u32*)dst;
                dw[0] = __builtin_bswap32(v0); dw[1] = __builtin_bswap32(v1);
                ((float*)dst)[2] = d2; ((float*)dst)[3] = d3;
            }
        } else if (tp == 3u && n == 2u) {
            const float d2 = def[2], d3 = def[3];
            for (u32 i = 0; i < span; i++, p += str, dst += v_stride) {
                __builtin_prefetch(p + str * 4u, 0, 0);
#ifdef __aarch64__
                u32 raw4; memcpy(&raw4, p, 4);
                uint16x4_t hv = vreinterpret_u16_u8(vrev16_u8(vreinterpret_u8_u32(vdup_n_u32(raw4))));
                float32x2_t f2 = vget_low_f32(vcvt_f32_f16(vreinterpret_f16_u16(hv)));
                float* fd = (float*)dst;
                vst1_f32(fd, f2);
                fd[2] = d2; fd[3] = d3;
#else
                float* fd = (float*)dst;
                fd[0] = dk_rd_half_be(p + 0u);
                fd[1] = dk_rd_half_be(p + 2u);
                fd[2] = d2; fd[3] = d3;
#endif
            }
        } else if (tp == 3u && n == 3u) {
            const float d3 = def[3];
            for (u32 i = 0; i < span; i++, p += str, dst += v_stride) {
                __builtin_prefetch(p + str * 4u, 0, 0);
#ifdef __aarch64__
                u64 raw8 = 0; memcpy(&raw8, p, 6);
                uint8x8_t raw = vreinterpret_u8_u64(vdup_n_u64(raw8));
                float16x4_t hv = vreinterpret_f16_u8(vrev16_u8(raw));
                float* fd = (float*)dst;
                vst1q_f32(fd, vcvt_f32_f16(hv));
                fd[3] = d3;
#else
                float* fd = (float*)dst;
                fd[0] = dk_rd_half_be(p + 0u); fd[1] = dk_rd_half_be(p + 2u);
                fd[2] = dk_rd_half_be(p + 4u); fd[3] = d3;
#endif
            }
        } else if (tp == 3u && n == 4u) {
            for (u32 i = 0; i < span; i++, p += str, dst += v_stride) {
                __builtin_prefetch(p + str * 4u, 0, 0);
#ifdef __aarch64__
                uint8x8_t raw = vld1_u8(p);
                float16x4_t hv = vreinterpret_f16_u8(vrev16_u8(raw));
                vst1q_f32((float*)dst, vcvt_f32_f16(hv));
#else
                float* fd = (float*)dst;
                fd[0] = dk_rd_half_be(p + 0u); fd[1] = dk_rd_half_be(p + 2u);
                fd[2] = dk_rd_half_be(p + 4u); fd[3] = dk_rd_half_be(p + 6u);
#endif
            }
        } else if (tp == 1u && n >= 3u) {
            const float inv32k = 1.0f / 32767.0f;
            const float d3 = def[3];
            for (u32 i = 0; i < span; i++, p += str, dst += v_stride) {
                __builtin_prefetch(p + str * 4u, 0, 0);
#ifdef __aarch64__
                uint8x8_t raw = (n == 4u) ? vld1_u8(p) : ({ u64 r8 = 0; memcpy(&r8, p, 6); vreinterpret_u8_u64(vdup_n_u64(r8)); });
                int16x4_t sv = vreinterpret_s16_u8(vrev16_u8(raw));
                float32x4_t fv = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(sv)), inv32k);
                float* fd = (float*)dst;
                vst1q_f32(fd, fv);
                if (n == 3u) fd[3] = d3;
#else
                float* fd = (float*)dst;
                fd[3] = d3;
                dk_decode_attrib_elem(1u, n, p, fd);
#endif
            }
        } else if (tp == 5u && n >= 3u) {
            const float d3 = def[3];
            for (u32 i = 0; i < span; i++, p += str, dst += v_stride) {
                __builtin_prefetch(p + str * 4u, 0, 0);
#ifdef __aarch64__
                uint8x8_t raw = (n == 4u) ? vld1_u8(p) : ({ u64 r8 = 0; memcpy(&r8, p, 6); vreinterpret_u8_u64(vdup_n_u64(r8)); });
                int16x4_t sv = vreinterpret_s16_u8(vrev16_u8(raw));
                float32x4_t fv = vcvtq_f32_s32(vmovl_s16(sv));
                float* fd = (float*)dst;
                vst1q_f32(fd, fv);
                if (n == 3u) fd[3] = d3;
#else
                float* fd = (float*)dst;
                fd[3] = d3;
                dk_decode_attrib_elem(5u, n, p, fd);
#endif
            }
        } else if (tp == 4u && n == 4u) {
            const float inv255 = 1.0f / 255.0f;
            for (u32 i = 0; i < span; i++, p += str, dst += v_stride) {
#ifdef __aarch64__
                uint32_t u4;
                memcpy(&u4, p, 4);
                uint16x4_t u16v = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u4))));
                float32x4_t fv = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(u16v)), inv255);
                vst1q_f32((float*)dst, fv);
#else
                float* fd = (float*)dst;
                fd[0] = (float)p[0] * inv255; fd[1] = (float)p[1] * inv255;
                fd[2] = (float)p[2] * inv255; fd[3] = (float)p[3] * inv255;
#endif
            }
        } else if (tp == 4u && n < 4u) {
            const float inv255 = 1.0f / 255.0f;
            const float d1 = def[1], d2 = def[2], d3 = def[3];
            for (u32 i = 0; i < span; i++, p += str, dst += v_stride) {
                float* fd = (float*)dst;
                fd[0] = (float)p[0] * inv255;
                fd[1] = (n >= 2u) ? ((float)p[1] * inv255) : d1;
                fd[2] = (n >= 3u) ? ((float)p[2] * inv255) : d2;
                fd[3] = d3;
            }
        } else if (tp == 6u) {
            for (u32 i = 0; i < span; i++, p += str, dst += v_stride) {
                __builtin_prefetch(p + str * 4u, 0, 0);
                u32 word; memcpy(&word, p, 4); word = __builtin_bswap32(word);
                s32 x = ((s32)(word << 21)) >> 21;
                s32 y = ((s32)(word << 10)) >> 21;
                s32 z = ((s32)word) >> 22;
                float* fd = (float*)dst;
                fd[0] = (float)x * (1.0f / 1023.0f); fd[1] = (float)y * (1.0f / 1023.0f);
                fd[2] = (float)z * (1.0f / 511.0f);  fd[3] = 1.0f;
            }
        } else if (n < 4u) {
            const float d0 = def[0], d1 = def[1], d2 = def[2], d3 = def[3];
            for (u32 i = 0; i < span; i++, p += str, dst += v_stride) {
                float* fd = (float*)dst;
                fd[0] = d0; fd[1] = d1; fd[2] = d2; fd[3] = d3;
                dk_decode_attrib_elem(tp, n, p, fd);
            }
        } else {
            for (u32 i = 0; i < span; i++, p += str, dst += v_stride) {
                dk_decode_attrib_elem(tp, n, p, (float*)dst);
            }
        }
    }
    m = ctx->slow_mask;
    while (m) {
        int a = __builtin_ctz(m); m &= m - 1u;
        const float* def = st->vertex_data4f[a];
        u8* dst = out_base + slot_off[a];
        for (u32 i = 0; i < span; i++, dst += v_stride) {
            memcpy(dst, def, 16u);
            rsx_fetch_attrib(st, (u32)a, min_idx + i, (float*)dst);
        }
    }
    m = (u32)attr_mask & ~(ctx->fast_mask | ctx->slow_mask);
    while (m) {
        int a = __builtin_ctz(m); m &= m - 1u;
        const float* def = st->vertex_data4f[a];
        u8* dst = out_base + slot_off[a];
        for (u32 i = 0; i < span; i++, dst += v_stride) {
            memcpy(dst, def, 16u);
        }
    }
}

static void dk_emit_vert_packed(const rsx_state* st, const DekoAttrFetchCtx* ctx,
                                u32 idx, u16 attr_mask, u8* out_vert)
{
    u32 off = 0u;
    const u32 rel_ei = (idx + ctx->base_idx) - ctx->min_ei;
    for (u32 a = 0; a < 16u; a++) {
        if (!((attr_mask >> a) & 1u)) continue;
        float* fd = (float*)(out_vert + off);
        memcpy(fd, st->vertex_data4f[a], 16u);
        if ((ctx->fast_mask >> a) & 1u) {
            dk_decode_attrib_elem(ctx->type[a], ctx->size[a],
                                  ctx->base[a] + (size_t)rel_ei * ctx->stride[a], fd);
        } else {
            rsx_fetch_attrib(st, a, idx, fd);
        }
        off += 16u;
    }
}

static void dk_prepare_vb_alloc(const rsx_state* st, const DekoAttrFetchCtx* fctx,
                                u32 min_idx, u32 span, u16 attr_mask, u32 pack_cnt, u32 v_stride,
                                u64 tk_start, DkGpuAddr* out_v_gpu, u32* out_v_bytes)
{
    const u32 v_bytes = pack_cnt ? (span * v_stride) : 256u;
    DkGpuAddr v_gpu = 0;
    int vcache_hit = 0, vcache_dyn = 0;
    DekoStaticVbEntry* vcent = NULL;
    u32 vc_ea0 = 0; u64 vc_sig0 = 0, vc_sig1 = 0, vc_attr_sig = 0;

    if (fctx->slow_mask == 0u && (fctx->fast_mask & 1u) && span >= 3u &&
        fctx->stride[0] >= 4u && s_dk.vb_mem && pack_cnt > 0u) {
        vc_ea0 = (u32)(fctx->base[0] - vm_base);
        memcpy(&vc_sig0, fctx->base[0], 8);
        if (fctx->stride[0] >= 8u) {
            memcpy(&vc_sig1, fctx->base[0] + (size_t)(span - 1u) * fctx->stride[0], 8);
        } else {
            u32 tail4 = 0u;
            memcpy(&tail4, fctx->base[0] + (size_t)(span - 1u) * fctx->stride[0], 4);
            vc_sig1 = tail4;
        }
        u64 vc_mid = 0;
        memcpy(&vc_mid, fctx->base[0] + (size_t)(span >> 1) * fctx->stride[0], 8);
        vc_sig0 ^= vc_mid ^ ((u64)fctx->stride[0] << 32) ^ ((u64)fctx->base_idx << 48) ^ fctx->fast_mask;
        vc_attr_sig = ((u64)fctx->type[0] << 8) | ((u64)fctx->size[0] << 16) |
                      ((u64)fctx->stride[0] << 24) | ((u64)fctx->base_idx << 40);
        u32 bm = fctx->fast_mask & ~1u;
        while (bm) {
            u32 a = (u32)__builtin_ctz(bm);
            bm &= bm - 1u;
            u64 rel = (u64)(u32)(fctx->base[a] - vm_base);
            u64 v4 = 0, v4e = 0;
            if (fctx->stride[a] >= 4u) {
                u32 t4 = 0, t4e = 0;
                memcpy(&t4, fctx->base[a], 4);
                memcpy(&t4e, fctx->base[a] + (size_t)(span - 1u) * fctx->stride[a], 4);
                v4 = t4;
                v4e = t4e;
            } else if (fctx->stride[a] == 0u) {
                u32 t4 = 0;
                memcpy(&t4, fctx->base[a], (fctx->type[a] == 4u || fctx->type[a] == 7u) ? 1u : 2u);
                v4 = t4;
            }
            u64 meta = ((u64)fctx->type[a] << 32) | ((u64)fctx->size[a] << 36) | ((u64)fctx->stride[a] << 40);
            vc_sig1     ^= (rel ^ v4 ^ (v4e << 32) ^ meta) * (0x9E3779B97F4A7C15ull + a);
            vc_attr_sig ^= (meta ^ rel) * (0xBF58476D1CE4E5B9ull + a);
        }
        const u32 def_mask = (u32)attr_mask & ~(fctx->fast_mask | fctx->slow_mask);
        u32 dm = fctx->fast_mask | def_mask;
        while (dm) {
            u32 a = (u32)__builtin_ctz(dm);
            dm &= dm - 1u;
            if ((fctx->size[a] < 4u && fctx->type[a] != 6u) || ((def_mask >> a) & 1u)) {
                u32 d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                memcpy(&d0, &st->vertex_data4f[a][0], 4); memcpy(&d1, &st->vertex_data4f[a][1], 4);
                memcpy(&d2, &st->vertex_data4f[a][2], 4); memcpy(&d3, &st->vertex_data4f[a][3], 4);
                vc_attr_sig ^= ((((u64)d0 << 32) | d1) ^ ((u64)d2 << 16) ^ d3) * (0x94D049BB133111EBull + a);
                vc_sig1     ^= ((((u64)d0 << 32) | d1) ^ ((u64)d2 << 16) ^ d3) * (0xD6E8FEB86659FD93ull + a);
            }
        }
        u64 dkh = ((u64)vc_ea0 * 0x9E3779B97F4A7C15ull) ^ ((u64)min_idx * 0xBF58476D1CE4E5B9ull) ^
                  ((u64)span * 0x94D049BB133111EBull) ^ fctx->fast_mask;
        u32 dslot = (u32)(dkh ^ (dkh >> 32)) & (DK_DYN_TRACK_SIZE - 1u);
        for (u32 dp = 0; dp < 4u; dp++) {
            DekoDynVbTrack* dt = &s_dk.dyn_vb_track[(dslot + dp) & (DK_DYN_TRACK_SIZE - 1u)];
            if (dt->span == 0u) {
                dt->ea0 = vc_ea0; dt->min_idx = min_idx; dt->span = span; dt->fast_mask = fctx->fast_mask;
                dt->sig0 = vc_sig0; dt->sig1 = vc_sig1; dt->last_frame = (u32)s_dk.frame_count; dt->muts = 0u;
                break;
            }
            if (dt->ea0 == vc_ea0 && dt->min_idx == min_idx && dt->span == span && dt->fast_mask == fctx->fast_mask) {
                if (dt->muts >= 2u) { vcache_dyn = 1; break; }
                if ((dt->sig0 != vc_sig0 || dt->sig1 != vc_sig1) && dt->last_frame != (u32)s_dk.frame_count) {
                    dt->last_frame = (u32)s_dk.frame_count;
                    dt->sig0 = vc_sig0; dt->sig1 = vc_sig1;
                    dt->muts++;
                    if (dt->muts >= 2u) vcache_dyn = 1;
                }
                break;
            }
        }
        if (!vcache_dyn) {
            u64 kh = ((u64)vc_ea0 * 0x9E3779B97F4A7C15ull) ^ ((u64)min_idx * 0xBF58476D1CE4E5B9ull) ^
                     ((u64)span * 0x94D049BB133111EBull) ^ ((u64)fctx->stride[0] << 32) ^ fctx->fast_mask ^
                     (vc_attr_sig * 0xBF58476D1CE4E5B9ull);
            u32 vslot = (u32)(kh ^ (kh >> 32)) & (DK_STATIC_CACHE_SIZE - 1u);
            for (u32 p = 0; p < 32u; p++) {
                DekoStaticVbEntry* e = &s_dk.vb_cache[(vslot + p) & (DK_STATIC_CACHE_SIZE - 1u)];
                if (!e->valid) { vcent = e; break; }
                if (e->ea0 == vc_ea0 && e->min_idx == min_idx && e->stride0 == fctx->stride[0] &&
                    e->span == span && e->fast_mask == fctx->fast_mask && e->attr_mask == attr_mask &&
                    e->attr_sig == vc_attr_sig && e->sig0 == vc_sig0 && e->sig1 == vc_sig1) {
                    vcent = e;
                    vcache_hit = 1;
                    break;
                }
            }
        }
    }

    u64 tk_vbh = dk_ticks();
    s_dk.prof_t_vbh += (tk_vbh - tk_start);
    if (vcache_hit) {
        s_dk.prof_vb_hit++;
        v_gpu = s_dk.vb_gpu + vcent->vb_off;
    } else {
        s_dk.prof_vb_miss++;
        s_dk.prof_dyn_vtx += span;
        if (fctx->slow_mask || !(fctx->fast_mask & 1u) || fctx->stride[0] < 8u) s_dk.prof_vb_sm++;
        else if (span < 3u) s_dk.prof_vb_span++;
        else if (vcache_dyn) s_dk.prof_vb_dyn++;
        else if (!vcent) s_dk.prof_vb_full++;
        u8* v_dst = NULL;
        u32 vb_al = (s_dk.vb_off + 15u) & ~15u;
        if (vcent && !vcache_dyn && !s_dk.vb_need_reset && (vb_al + v_bytes <= DK_STATIC_VB_SIZE)) {
            v_dst = s_dk.vb_cpu + vb_al;
            v_gpu = s_dk.vb_gpu + vb_al;
            s_dk.vb_off = vb_al + v_bytes;
            vcent->ea0 = vc_ea0; vcent->min_idx = min_idx; vcent->span = span;
            vcent->stride0 = fctx->stride[0]; vcent->fast_mask = fctx->fast_mask;
            vcent->attr_mask = attr_mask; vcent->vb_off = vb_al; vcent->vb_bytes = v_bytes;
            vcent->sig0 = vc_sig0; vcent->sig1 = vc_sig1; vcent->attr_sig = vc_attr_sig;
            vcent->valid = 1;
        } else {
            if (vcent && !vcache_dyn && (vb_al + v_bytes > DK_STATIC_VB_SIZE)) s_dk.vb_need_reset = 1;
            dk_begin_frame();
            dk_ring_alloc(v_bytes, 16u, (void**)&v_dst, &v_gpu);
        }
        if (pack_cnt) {
            dk_emit_verts_packed(st, fctx, min_idx, span, attr_mask, v_dst, v_stride);
        } else {
            memset(v_dst, 0, v_bytes);
        }
        s_dk.prof_t_vbd += (dk_ticks() - tk_vbh);
    }
    *out_v_gpu = v_gpu;
    *out_v_bytes = v_bytes;
}

static size_t dk_triangulate_indices(u32 prim, const u32* src, size_t count,
                                     int use_restart, u32 restart_idx,
                                     u32 min_idx, u32 max_idx, u32 sub, u32* out_buf)
{
    size_t e_n = 0;
    #define DK_EMIT_T(a, b, c) do { \
        if ((a) >= min_idx && (a) <= max_idx && (b) >= min_idx && (b) <= max_idx && (c) >= min_idx && (c) <= max_idx) { \
            out_buf[e_n++] = (a) - sub; out_buf[e_n++] = (b) - sub; out_buf[e_n++] = (c) - sub; \
        } \
    } while (0)
    switch (prim) {
    case RSX_PRIMITIVE_TRIANGLES: {
        u32 tv[3]; int tk = 0;
        for (size_t i = 0; i < count; i++) {
            u32 idx = src[i];
            if (use_restart && idx == restart_idx) { tk = 0; continue; }
            tv[tk++] = idx;
            if (tk == 3) { tk = 0; if (tv[0] != tv[1] && tv[1] != tv[2] && tv[0] != tv[2]) DK_EMIT_T(tv[0], tv[1], tv[2]); }
        }
        break;
    }
    case RSX_PRIMITIVE_TRIANGLE_STRIP: {
        int sp = 0; u32 p0 = 0, p1 = 0;
        for (size_t i = 0; i < count; i++) {
            u32 idx = src[i];
            if (use_restart && idx == restart_idx) { sp = 0; continue; }
            if (sp >= 2) {
                u32 a = p0, b = p1, c = idx;
                if (sp & 1) { u32 t = b; b = c; c = t; }
                if (a != b && b != c && a != c) DK_EMIT_T(a, b, c);
            }
            p0 = p1; p1 = idx; sp++;
        }
        break;
    }
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON: {
        u32 f0 = 0, fp = 0; int fn = 0;
        for (size_t i = 0; i < count; i++) {
            u32 idx = src[i];
            if (use_restart && idx == restart_idx) { fn = 0; continue; }
            if (fn == 0) { f0 = idx; fn = 1; }
            else if (fn == 1) { fp = idx; fn = 2; }
            else { if (f0 != fp && fp != idx && f0 != idx) DK_EMIT_T(f0, fp, idx); fp = idx; }
        }
        break;
    }
    case RSX_PRIMITIVE_QUADS: {
        u32 qv[4]; int qk = 0;
        for (size_t i = 0; i < count; i++) {
            u32 idx = src[i];
            if (use_restart && idx == restart_idx) { qk = 0; continue; }
            qv[qk++] = idx;
            if (qk == 4) { qk = 0; DK_EMIT_T(qv[0], qv[1], qv[2]); DK_EMIT_T(qv[0], qv[2], qv[3]); }
        }
        break;
    }
    case RSX_PRIMITIVE_QUAD_STRIP: {
        u32 qs[4]; int qk = 0;
        for (size_t i = 0; i < count; i++) {
            u32 idx = src[i];
            if (use_restart && idx == restart_idx) { qk = 0; continue; }
            qs[qk++] = idx;
            if (qk == 4) { DK_EMIT_T(qs[0], qs[1], qs[3]); DK_EMIT_T(qs[0], qs[3], qs[2]); qs[0] = qs[2]; qs[1] = qs[3]; qk = 2; }
        }
        break;
    }
    default: break;
    }
    #undef DK_EMIT_T
    return e_n;
}

static int dk_ensure_ibuf(size_t need)
{
    if (need <= s_dk.icap) return 1;
    size_t nc = s_dk.icap ? s_dk.icap : 4096u;
    while (nc < need) nc *= 2u;
    u32* nb = (u32*)realloc(s_dk.ibuf, nc * sizeof(u32));
    if (!nb) return 0;
    s_dk.ibuf = nb;
    s_dk.icap = nc;
    return 1;
}

static void dk_decode_idx_chunk(u32 idx_ea, u32 count, int is_u16, int use_restart, u32 restart_idx,
                                u32* dst, u32* io_mn, u32* io_mx)
{
    const u8* src = vm_base + idx_ea;
    u32 mn = *io_mn, mx = *io_mx;
    if (is_u16) {
        if (!use_restart) {
            for (u32 k = 0; k < count; k++) {
                u16 v; memcpy(&v, src + k * 2u, 2);
                u32 idx = (u32)__builtin_bswap16(v);
                dst[k] = idx;
                if (idx < mn) mn = idx;
                if (idx > mx) mx = idx;
            }
        } else {
            for (u32 k = 0; k < count; k++) {
                u16 v; memcpy(&v, src + k * 2u, 2);
                u32 idx = (u32)__builtin_bswap16(v);
                dst[k] = idx;
                if (idx != restart_idx) {
                    if (idx < mn) mn = idx;
                    if (idx > mx) mx = idx;
                }
            }
        }
    } else {
        for (u32 k = 0; k < count; k++) {
            u32 v; memcpy(&v, src + k * 4u, 4);
            u32 idx = __builtin_bswap32(v);
            dst[k] = idx;
            if (!use_restart || idx != restart_idx) {
                if (idx < mn) mn = idx;
                if (idx > mx) mx = idx;
            }
        }
    }
    *io_mn = mn;
    *io_mx = mx;
}

static int dk_materialize_chunks(const DekoIdxChunk* chunks, u32 nchunks, size_t total,
                                 int is_u16, int use_restart, u32 restart_idx,
                                 u32* out_mn, u32* out_mx)
{
    if (!dk_ensure_ibuf(s_dk.ilen + total)) return 0;
    u32 mn = (s_dk.ilen == 0u) ? 0xFFFFFFFFu : s_dk.imin;
    u32 mx = (s_dk.ilen == 0u) ? 0u : s_dk.imax;
    size_t pos = s_dk.ilen;
    for (u32 c = 0; c < nchunks; c++) {
        dk_decode_idx_chunk(chunks[c].idx_ea, chunks[c].count, is_u16, use_restart, restart_idx,
                            s_dk.ibuf + pos, &mn, &mx);
        pos += chunks[c].count;
    }
    s_dk.ilen = pos;
    *out_mn = mn;
    *out_mx = mx;
    s_dk.imin = mn;
    s_dk.imax = mx;
    return 1;
}

static void dk_draw_indexed(void* ud, u32 prim, u32 idx_off, u32 count)
{
    (void)ud;
    const rsx_state* st = s_dk.state;
    if (!s_dk.inited || !st || !vm_base || count == 0) return;
    u64 tk0 = dk_ticks();
    s_dk.prof_dkidx_calls++;

    const int local = ((st->index_array_dma & 0xFu) == 0);
    const int is_u16 = (((st->index_array_dma >> 4) & 0xFu) == 1);
    const u32 idx_stride = is_u16 ? 2u : 4u;
    const u32 off_raw = st->index_array_offset + idx_off * idx_stride;
    const u32 off_m = local ? off_raw : (off_raw & 0x0FFFFFFFu);
    const u32 pg0 = off_m >> 20;
    const u32 off_end_m = off_m + count * idx_stride - 1u;
    u32 idx_ea;
    if (s_dk.idx_pg_valid && s_dk.idx_pg_local == local && s_dk.idx_pg20 == pg0 && (off_end_m >> 20) == pg0) {
        idx_ea = s_dk.idx_pg_ea + (off_m & 0xFFFFFu);
    } else {
        idx_ea = cellGcmResolveLocated(local, off_raw);
        if (idx_ea && idx_ea != 0xFFFFFFFFu && idx_ea < 0x5C000000u && (off_end_m >> 20) == pg0) {
            s_dk.idx_pg_valid = 1;
            s_dk.idx_pg_local = local;
            s_dk.idx_pg20 = pg0;
            s_dk.idx_pg_ea = idx_ea - (off_m & 0xFFFFFu);
        }
    }
    if (!idx_ea || idx_ea == 0xFFFFFFFFu || idx_ea >= 0x5C000000u) {
        s_dk.prof_t_dkidx += (dk_ticks() - tk0);
        return;
    }

    const int use_restart = st->restart_index_enable ? 1 : 0;
    const u32 rmask       = is_u16 ? 0xFFFFu : 0xFFFFFFFFu;
    const u32 restart_idx = st->restart_index & rmask;
    if (!s_dk.iraw_fallback && s_dk.nchunks == 0u) {
        s_dk.iprim = prim;
        s_dk.iis_u16 = is_u16;
        s_dk.i_use_restart = use_restart;
        s_dk.i_restart_idx = restart_idx;
        s_dk.i_minmax_ok = 1;
        s_dk.ist = st;
        s_dk.itotal_count = 0u;
    }
    if (!s_dk.iraw_fallback && s_dk.nchunks < DK_MAX_IDX_CHUNKS &&
        s_dk.iprim == prim && s_dk.iis_u16 == is_u16 &&
        s_dk.i_use_restart == use_restart && (!use_restart || s_dk.i_restart_idx == restart_idx)) {
        s_dk.ichunks[s_dk.nchunks].idx_ea = idx_ea;
        s_dk.ichunks[s_dk.nchunks].count  = count;
        s_dk.nchunks++;
        s_dk.itotal_count += count;
        s_dk.prof_t_dkidx += (dk_ticks() - tk0);
        return;
    }

    if (!s_dk.iraw_fallback) {
        u32 tmp_mn = 0xFFFFFFFFu, tmp_mx = 0u;
        if (!dk_materialize_chunks(s_dk.ichunks, s_dk.nchunks, s_dk.itotal_count,
                                   s_dk.iis_u16, s_dk.i_use_restart, s_dk.i_restart_idx, &tmp_mn, &tmp_mx)) {
            return;
        }
        s_dk.iraw_fallback = 1;
    }

    if (!dk_ensure_ibuf(s_dk.ilen + count)) return;
    if (s_dk.ilen == 0u) {
        s_dk.imin = 0xFFFFFFFFu; s_dk.imax = 0u;
        s_dk.i_use_restart = use_restart;
        s_dk.i_restart_idx = restart_idx;
        s_dk.i_minmax_ok = 1;
    } else if (s_dk.i_use_restart != use_restart || (use_restart && s_dk.i_restart_idx != restart_idx)) {
        s_dk.i_minmax_ok = 0;
    }
    u32 mn = s_dk.imin, mx = s_dk.imax;
    dk_decode_idx_chunk(idx_ea, count, is_u16, use_restart, restart_idx, s_dk.ibuf + s_dk.ilen, &mn, &mx);
    s_dk.imin = mn; s_dk.imax = mx;
    s_dk.ilen += count;
    s_dk.iprim = prim;
    s_dk.iis_u16 = is_u16;
    s_dk.ist = st;
    s_dk.prof_t_dkidx += (dk_ticks() - tk0);
}

static void dk_present_locked(void)
{
    if (!s_dk.inited) return;
    dk_begin_frame();
    if (s_dk_trace < 8) {
        fprintf(stderr, "[dk_trace] present #%llu slice=%u slot=%d\n",
                (unsigned long long)s_dk.frame_count, s_dk.cmd_slice, s_dk.cur_slot);
        fflush(stderr);
        s_dk_trace++;
    }
    if (s_dk.last_disp_rt) {
        DkImageView sv, dv;
        dkImageViewDefaults(&sv, s_dk.last_disp_rt);
        dkImageViewDefaults(&dv, &s_dk.fbs[s_dk.cur_slot]);
        DkImageRect sr = { 0, 0, 0, s_dk.last_disp_w, s_dk.last_disp_h, 1 };
        DkImageRect dr = { 0, 0, 0, s_dk.width, s_dk.height, 1 };
        dkCmdBufBarrier(s_dk.cmdbuf, DkBarrier_Fragments, DkInvalidateFlags_Image);
        dkCmdBufBlitImage(s_dk.cmdbuf, &sv, &sr, &dv, &dr, DkBlitFlag_FilterLinear, 0);
    }
    dk_flush_mem_blocks();
    dkCmdBufSignalFence(s_dk.cmdbuf, &s_dk.cmd_fences[s_dk.cmd_slice], false);
    DkCmdList list = dkCmdBufFinishList(s_dk.cmdbuf);
    dkQueueSubmitCommands(s_dk.queue, list);
    dkQueuePresentImage(s_dk.queue, s_dk.swapchain, s_dk.cur_slot);
    s_dk.cmd_slice = (s_dk.cmd_slice + 1u) % DK_CMD_SLICES;
    s_dk.frame_begun = 0;
    s_dk.idx_pg_valid = 0;
    s_dk.frame_count++;
    {
        extern u32 dk_get_menu_dump_state(int step);
        dk_get_menu_dump_state(1);
    }

    if (s_dk.prof_draws > 100u && (s_dk.frame_count % 15u) == 0u) {
        const u64 k = 19200ull;
        fprintf(stderr,
                "[dk_prof] f=%llu drw=%u vtx=%u ring=%uMB vb_off=%uMB ib_off=%uMB "
                "vb(h=%u m=%u dyn=%u/v=%u sm=%u sp=%u full=%u) ib(h=%u m=%u else=%u) vp_kb=%u "
                "ms(mm=%.1f prep=%.1f vb=%.1f[h=%.1f,d=%.1f] ib=%.1f sh=%.1f cnst=%.1f[vp=%.1f,fp=%.1f] pipe=%.1f tex=%.1f draw=%.1f dkidx=%.1f/%u dktex=%.1f/%u)\n",
                (unsigned long long)s_dk.frame_count, s_dk.prof_draws, s_dk.prof_verts,
                s_dk.data_ring_pos >> 20, s_dk.vb_off >> 20, s_dk.ib_off >> 20,
                s_dk.prof_vb_hit, s_dk.prof_vb_miss, s_dk.prof_vb_dyn, s_dk.prof_dyn_vtx,
                s_dk.prof_vb_sm, s_dk.prof_vb_span, s_dk.prof_vb_full,
                s_dk.prof_ib_hit, s_dk.prof_ib_miss, s_dk.prof_else_drw, s_dk.prof_vp_kb,
                (double)s_dk.prof_t_mm / k, (double)s_dk.prof_t_prep / k,
                (double)s_dk.prof_t_vb / k, (double)s_dk.prof_t_vbh / k, (double)s_dk.prof_t_vbd / k, (double)s_dk.prof_t_ib / k,
                (double)s_dk.prof_t_sh / k, (double)s_dk.prof_t_cnst / k, (double)s_dk.prof_t_vpc / k, (double)s_dk.prof_t_fpc / k,
                (double)s_dk.prof_t_pipe / k, (double)s_dk.prof_t_tex / k,
                (double)s_dk.prof_t_draw / k,
                (double)s_dk.prof_t_dkidx / k, s_dk.prof_dkidx_calls,
                (double)s_dk.prof_t_dktex / k, s_dk.prof_dktex_calls);
        fflush(stderr);
    }
    __atomic_fetch_add(&s_dk_menu_draws, s_dk.prof_draws,     __ATOMIC_RELAXED);
    __atomic_fetch_add(&s_dk_menu_verts, s_dk.prof_verts,     __ATOMIC_RELAXED);
    __atomic_fetch_add(&s_dk_menu_fetch, s_dk.prof_fetch_ms,  __ATOMIC_RELAXED);
    __atomic_fetch_add(&s_dk_menu_sub,   s_dk.prof_submit_ms, __ATOMIC_RELAXED);
    __atomic_fetch_add(&s_dk_menu_tex,   s_dk.prof_tex_ms,    __ATOMIC_RELAXED);
    s_dk.prof_draws = s_dk.prof_verts = s_dk.prof_tex_uploads = 0;
    s_dk.prof_tex_ms = s_dk.prof_fetch_ms = s_dk.prof_submit_ms = 0;
    s_dk.prof_vb_hit = s_dk.prof_vb_miss = s_dk.prof_vb_dyn = 0;
    s_dk.prof_vb_sm = s_dk.prof_vb_span = s_dk.prof_vb_full = 0;
    s_dk.prof_ib_hit = s_dk.prof_ib_miss = s_dk.prof_else_drw = 0;
    s_dk.prof_t_mm = s_dk.prof_t_prep = s_dk.prof_t_vb = s_dk.prof_t_vbh = s_dk.prof_t_vbd = s_dk.prof_t_ib = 0;
    s_dk.prof_t_sh = s_dk.prof_t_cnst = s_dk.prof_t_vpc = s_dk.prof_t_fpc = s_dk.prof_t_pipe = s_dk.prof_t_tex = s_dk.prof_t_draw = 0;
    s_dk.prof_t_dkidx = s_dk.prof_t_dktex = 0;
    s_dk.prof_dkidx_calls = s_dk.prof_dktex_calls = s_dk.prof_dyn_vtx = s_dk.prof_vp_kb = 0;
}

static void dk_present(void* ud, u32 buffer_id)
{
    (void)ud; (void)buffer_id;
    if (!s_dk.inited) return;
    pthread_mutex_lock(&s_dk_mtx);
    dk_present_locked();
    pthread_mutex_unlock(&s_dk_mtx);
}

void rsx_gl_flush_indexed(void)
{
    const size_t total = s_dk.iraw_fallback ? s_dk.ilen : s_dk.itotal_count;
    if (!s_dk.inited || !s_dk.ist || total < 3u) {
        s_dk.ilen = 0u; s_dk.nchunks = 0u; s_dk.itotal_count = 0u; s_dk.iraw_fallback = 0;
        return;
    }
    pthread_mutex_lock(&s_dk_mtx);
    const rsx_state* st = s_dk.ist;
    const size_t count  = total;
    const u32 prim      = s_dk.iprim;
    const int is_u16    = s_dk.iis_u16;
    const int use_restart = st->restart_index_enable ? 1 : 0;
    const u32 rmask       = is_u16 ? 0xFFFFu : 0xFFFFFFFFu;
    const u32 restart_idx = st->restart_index & rmask;
    const u32 ep16        = (prim << 2) | (is_u16 ? 1u : 0u) | (use_restart ? 2u : 0u);
    const int raw_fb      = s_dk.iraw_fallback;
    const u32 nchunks     = s_dk.nchunks;
    DekoIdxChunk local_chunks[DK_MAX_IDX_CHUNKS];
    if (!raw_fb && nchunks > 0u) memcpy(local_chunks, s_dk.ichunks, (size_t)nchunks * sizeof(DekoIdxChunk));
    size_t ibuf_count = s_dk.ilen;
    s_dk.ilen = 0u; s_dk.nchunks = 0u; s_dk.itotal_count = 0u; s_dk.iraw_fallback = 0;

    u32 tf0 = SDL_GetTicks();
    u64 tk0 = dk_ticks();
    u32 min_idx = 0xFFFFFFFFu, max_idx = 0u;
    DekoRawIbEntry* rent = NULL;
    int raw_ib_hit = 0;
    u32 raw_idx_ea0 = 0u;
    u64 raw_chunk_sig = 0ull, raw_sig0 = 0ull, raw_sig1 = 0ull;

    if (!raw_fb && nchunks > 0u && s_dk.ib_mem) {
        const u32 sh = is_u16 ? 1u : 2u;
        raw_idx_ea0 = local_chunks[0].idx_ea;
        raw_chunk_sig = 0x9E3779B97F4A7C15ull;
        for (u32 c = 0; c < nchunks; c++) {
            raw_chunk_sig = (raw_chunk_sig ^ local_chunks[c].idx_ea ^ ((u64)local_chunks[c].count << 32)) * 0xBF58476D1CE4E5B9ull;
        }
        const u8* p0 = vm_base + raw_idx_ea0;
        const u32 b0 = local_chunks[0].count << sh;
        u64 w_head = 0, w_q1 = 0, w_mid = 0, w_q3 = 0, w_tail = 0, w_cmid = 0;
        memcpy(&w_head, p0, b0 >= 8u ? 8u : b0);
        if (b0 >= 32u) {
            memcpy(&w_q1,  p0 + ((b0 >> 2) & ~3u), 8u);
            memcpy(&w_mid, p0 + ((b0 >> 1) & ~3u), 8u);
            memcpy(&w_q3,  p0 + (((b0 * 3u) >> 2) & ~3u), 8u);
        }
        const DekoIdxChunk* lc = &local_chunks[nchunks - 1u];
        const u32 bn = lc->count << sh;
        const u8* pn = vm_base + lc->idx_ea;
        if (bn >= 8u) memcpy(&w_tail, pn + bn - 8u, 8u);
        else memcpy(&w_tail, pn, bn);
        if (nchunks >= 3u) {
            const DekoIdxChunk* mc = &local_chunks[nchunks >> 1];
            const u32 bm = mc->count << sh;
            memcpy(&w_cmid, vm_base + mc->idx_ea, bm >= 8u ? 8u : bm);
        }
        raw_sig0 = w_head ^ (w_q1 * 0x9E3779B97F4A7C15ull) ^ (w_cmid * 0xD6E8FEB86659FD93ull);
        raw_sig1 = w_tail ^ (w_mid * 0xBF58476D1CE4E5B9ull) ^ (w_q3 * 0x94D049BB133111EBull) ^ (use_restart ? (u64)restart_idx : 0ull);
        u64 rh = ((u64)count * 0x94D049BB133111EBull) ^ ((u64)raw_idx_ea0 << 17) ^
                 ((u64)nchunks << 48) ^ raw_chunk_sig ^ raw_sig0 ^ raw_sig1 ^ ep16;
        u32 rslot = (u32)(rh ^ (rh >> 32)) & (DK_STATIC_CACHE_SIZE - 1u);
        for (u32 p = 0; p < 32u; p++) {
            DekoRawIbEntry* re = &s_dk.raw_ib_cache[(rslot + p) & (DK_STATIC_CACHE_SIZE - 1u)];
            if (!re->valid) { rent = re; break; }
            if (re->count == (u32)count && re->nchunks == nchunks && re->idx_ea0 == raw_idx_ea0 &&
                re->ep16 == ep16 && (!use_restart || re->restart_idx == restart_idx) &&
                re->chunk_sig == raw_chunk_sig && re->raw_sig0 == raw_sig0 && re->raw_sig1 == raw_sig1) {
                rent = re;
                raw_ib_hit = 1;
                min_idx = re->min_idx;
                max_idx = re->max_idx;
                break;
            }
        }
    }

    int have_ibuf = raw_fb ? 1 : 0;
    if (!raw_ib_hit) {
        if (!raw_fb) {
            if (!dk_materialize_chunks(local_chunks, nchunks, count, is_u16, use_restart, restart_idx, &min_idx, &max_idx)) {
                pthread_mutex_unlock(&s_dk_mtx);
                return;
            }
            s_dk.ilen = 0u;
            have_ibuf = 1;
        } else {
            if (s_dk.i_minmax_ok && s_dk.i_use_restart == use_restart && (!use_restart || s_dk.i_restart_idx == restart_idx)) {
                min_idx = s_dk.imin; max_idx = s_dk.imax;
            } else {
                for (size_t i = 0; i < ibuf_count; i++) {
                    u32 idx = s_dk.ibuf[i];
                    if (use_restart && idx == restart_idx) continue;
                    if (idx < min_idx) min_idx = idx;
                    if (idx > max_idx) max_idx = idx;
                }
            }
        }
    }
    u64 tk1 = dk_ticks();
    s_dk.prof_t_mm += (tk1 - tk0);
    if (min_idx > max_idx) { pthread_mutex_unlock(&s_dk_mtx); return; }

    /* Always resolve/miss-dump shaders first so 3D shaders are captured even if skipped */
    u32 vp_max_c = 512u, vp_in_mask = 0xFFFFu, fp_ea = 0u, fp_const_cnt = 0u, fs_tex_reads = 0xFFFFu;
    const DkShader* vs = NULL;
    const DkShader* fs = NULL;
    if (!dk_resolve_shaders(st, &vs, &vp_max_c, &vp_in_mask, &fs, &fp_ea, &fp_const_cnt, &fs_tex_reads)) {
        s_dk.prof_fetch_ms += (SDL_GetTicks() - tf0);
        pthread_mutex_unlock(&s_dk_mtx);
        return;
    }

    u32 span = max_idx - min_idx + 1u;
    DekoAttrFetchCtx fctx;
    dk_prepare_attr_ctx(st, min_idx, max_idx, vp_in_mask, &fctx);
    u64 tk2 = dk_ticks();
    s_dk.prof_t_prep += (tk2 - tk1);
    const u16 attr_mask = (u16)((fctx.fast_mask | fctx.slow_mask) & 0xFFFFu);
    const u32 pack_cnt = (u32)__builtin_popcount(attr_mask);
    const u32 v_stride = pack_cnt ? (pack_cnt * 16u) : 16u;

    if (span <= 32768u && (span <= count * 4u + 64u || span <= 1024u)) {
        DkGpuAddr v_gpu = 0;
        u32 v_bytes = 0u;
        dk_prepare_vb_alloc(st, &fctx, min_idx, span, attr_mask, pack_cnt, v_stride, tk2, &v_gpu, &v_bytes);
        u64 tk3 = dk_ticks();
        s_dk.prof_t_vb += (tk3 - tk2);

        DkGpuAddr i_gpu = 0;
        u32 ninds = 0u;
        if (raw_ib_hit) {
            s_dk.prof_ib_hit++;
            i_gpu = s_dk.ib_gpu + rent->ib_off;
            ninds = rent->ninds;
        } else {
            DekoStaticIbEntry* icent = NULL;
            int icache_hit = 0;
            u64 isig0 = 0, isig1 = 0;
            if (s_dk.ib_mem && count >= 3u) {
                u32 iq1 = s_dk.ibuf[count >> 2], iq3 = s_dk.ibuf[(count * 3u) >> 2];
                isig0 = (((u64)s_dk.ibuf[0] << 32) | s_dk.ibuf[1]) ^ ((u64)iq1 * 0x9E3779B97F4A7C15ull);
                isig1 = (((u64)s_dk.ibuf[count >> 1] << 32) | s_dk.ibuf[count - 1]) ^
                        ((u64)iq3 * 0xBF58476D1CE4E5B9ull) ^ (use_restart ? (u64)restart_idx : 0ull);
                u64 ih = ((u64)count * 0x94D049BB133111EBull) ^ ((u64)min_idx << 32) ^ max_idx ^ isig0 ^ isig1 ^ ep16;
                u32 islot = (u32)(ih ^ (ih >> 32)) & (DK_STATIC_CACHE_SIZE - 1u);
                for (u32 p = 0; p < 32u; p++) {
                    DekoStaticIbEntry* ie = &s_dk.ib_cache[(islot + p) & (DK_STATIC_CACHE_SIZE - 1u)];
                    if (!ie->valid) { icent = ie; break; }
                    if (ie->count == (u32)count && ie->min_idx == min_idx && ie->max_idx == max_idx &&
                        ie->prim_u16 == ep16 && ie->use_restart == use_restart && ie->restart_idx == restart_idx &&
                        ie->sig0 == isig0 && ie->sig1 == isig1) {
                        icent = ie;
                        icache_hit = 1;
                        break;
                    }
                }
            }

            if (icache_hit) {
                s_dk.prof_ib_hit++;
                i_gpu = s_dk.ib_gpu + icent->ib_off;
                ninds = icent->ninds;
                if (rent && !raw_fb) {
                    rent->count = (u32)count; rent->nchunks = nchunks; rent->idx_ea0 = raw_idx_ea0;
                    rent->ep16 = ep16; rent->restart_idx = restart_idx;
                    rent->min_idx = min_idx; rent->max_idx = max_idx;
                    rent->ib_off = icent->ib_off; rent->ninds = ninds;
                    rent->chunk_sig = raw_chunk_sig; rent->raw_sig0 = raw_sig0; rent->raw_sig1 = raw_sig1;
                    rent->valid = 1;
                }
            } else if (dk_ensure_ebuf(count * 3u)) {
                s_dk.prof_ib_miss++;
                size_t e_n = dk_triangulate_indices(prim, s_dk.ibuf, count, use_restart, restart_idx,
                                                    min_idx, max_idx, min_idx, s_dk.ebuf);
                if (e_n >= 3u) {
                    ninds = (u32)e_n;
                    u32 ib_bytes = ninds * 4u;
                    u32 ib_al = (s_dk.ib_off + 15u) & ~15u;
                    void* i_dst = NULL;
                    if (icent && !s_dk.ib_need_reset && (ib_al + ib_bytes <= DK_STATIC_IB_SIZE)) {
                        i_dst = s_dk.ib_cpu + ib_al;
                        i_gpu = s_dk.ib_gpu + ib_al;
                        s_dk.ib_off = ib_al + ib_bytes;
                        icent->prim_u16 = ep16; icent->count = (u32)count;
                        icent->min_idx = min_idx; icent->max_idx = max_idx;
                        icent->use_restart = use_restart; icent->restart_idx = restart_idx;
                        icent->ib_off = ib_al; icent->ninds = ninds;
                        icent->sig0 = isig0; icent->sig1 = isig1; icent->valid = 1;
                        if (rent && !raw_fb) {
                            rent->count = (u32)count; rent->nchunks = nchunks; rent->idx_ea0 = raw_idx_ea0;
                            rent->ep16 = ep16; rent->restart_idx = restart_idx;
                            rent->min_idx = min_idx; rent->max_idx = max_idx;
                            rent->ib_off = ib_al; rent->ninds = ninds;
                            rent->chunk_sig = raw_chunk_sig; rent->raw_sig0 = raw_sig0; rent->raw_sig1 = raw_sig1;
                            rent->valid = 1;
                        }
                    } else {
                        if (icent && (ib_al + ib_bytes > DK_STATIC_IB_SIZE)) s_dk.ib_need_reset = 1;
                        dk_begin_frame();
                        dk_ring_alloc(ib_bytes, 16u, &i_dst, &i_gpu);
                    }
                    memcpy(i_dst, s_dk.ebuf, ib_bytes);
                }
            }
        }
        s_dk.prof_t_ib += (dk_ticks() - tk3);
        s_dk.prof_fetch_ms += (SDL_GetTicks() - tf0);
        if (i_gpu && ninds >= 3u) {
            dk_submit_real_gpu(st, RSX_PRIMITIVE_TRIANGLES, v_gpu, v_bytes, attr_mask,
                               i_gpu, ninds, span, vs, vp_max_c, fs, fp_ea, fp_const_cnt, fs_tex_reads);
        }
    } else if ((have_ibuf || dk_materialize_chunks(local_chunks, nchunks, count, is_u16, use_restart, restart_idx, &min_idx, &max_idx)) &&
               dk_ensure_ebuf(count * 3u)) {
        s_dk.ilen = 0u;
        s_dk.prof_else_drw++;
        size_t out_n = dk_triangulate_indices(prim, s_dk.ibuf, count, use_restart, restart_idx,
                                              min_idx, max_idx, 0u, s_dk.ebuf);
        if (out_n >= 3u) {
            const u32 v_bytes = pack_cnt ? ((u32)out_n * v_stride) : 256u;
            u8* v_dst = NULL; DkGpuAddr v_gpu = 0;
            dk_begin_frame();
            dk_ring_alloc(v_bytes, 16u, (void**)&v_dst, &v_gpu);
            if (pack_cnt) {
                for (size_t k = 0; k < out_n; k++) {
                    dk_emit_vert_packed(st, &fctx, s_dk.ebuf[k], attr_mask, v_dst + k * v_stride);
                }
            } else {
                memset(v_dst, 0, v_bytes);
            }
            s_dk.prof_fetch_ms += (SDL_GetTicks() - tf0);
            dk_submit_real_gpu(st, RSX_PRIMITIVE_TRIANGLES, v_gpu, v_bytes, attr_mask,
                               0u, 0u, (u32)out_n, vs, vp_max_c, fs, fp_ea, fp_const_cnt, fs_tex_reads);
        }
    }
    pthread_mutex_unlock(&s_dk_mtx);
}

static u32 dk_rsx_type_bytes(u32 type)
{
    switch (type) {
    case 1: case 3: case 5: return 2u;
    case 4: case 7:         return 1u;
    default:                return 4u;
    }
}

void rsx_gl_draw_inline(const rsx_state* st, u32 prim, const u8* data, u32 bytes)
{
    if (!s_dk.inited || !st || !data || bytes < 12u) return;
    pthread_mutex_lock(&s_dk_mtx);
    s_dk.state = st;

    u32 offsets[16] = {0};
    u32 stride = 0u, en_mask = 0u;
    for (int a = 0; a < 16; a++) {
        if (st->vertex_attribs[a].enabled && st->vertex_attribs[a].size > 0) {
            offsets[a] = stride;
            u32 ab = st->vertex_attribs[a].size * dk_rsx_type_bytes(st->vertex_attribs[a].type);
            stride += (ab + 3u) & ~3u;
            en_mask |= (1u << a);
        }
    }
    if (!stride || bytes < stride) { pthread_mutex_unlock(&s_dk_mtx); return; }
    u32 count = bytes / stride;
    if (count < 3u || count > 65536u) { pthread_mutex_unlock(&s_dk_mtx); return; }

    u32 vp_max_c = 512u, vp_in_mask = 0xFFFFu, fp_ea = 0u, fp_const_cnt = 0u, fs_tex_reads = 0xFFFFu;
    const DkShader* vs = NULL;
    const DkShader* fs = NULL;
    if (dk_resolve_shaders(st, &vs, &vp_max_c, &vp_in_mask, &fs, &fp_ea, &fp_const_cnt, &fs_tex_reads)) {
        u32 dis_m = (vp_in_mask & 0xFFFFu) & ~en_mask;
        u32 nd_m = 0u;
        while (dis_m) {
            int a = __builtin_ctz(dis_m); dis_m &= dis_m - 1u;
            const float* d = st->vertex_data4f[a];
            if (d[0] != 0.0f || d[1] != 0.0f || d[2] != 0.0f || d[3] != 1.0f) nd_m |= (1u << a);
        }
        const u16 attr_mask = (u16)(((en_mask & vp_in_mask) | nd_m) & 0xFFFFu);
        const u32 pack_cnt = (u32)__builtin_popcount(attr_mask);
        const u32 v_stride = pack_cnt ? (pack_cnt * 16u) : 16u;
        const u32 v_bytes = pack_cnt ? (count * v_stride) : 256u;
        dk_begin_frame();
        u8* v_dst = NULL; DkGpuAddr v_gpu = 0;
        dk_ring_alloc(v_bytes, 16u, (void**)&v_dst, &v_gpu);
        if (pack_cnt) {
            u8 slots[16]; u32 nslots = 0u;
            for (u32 a = 0; a < 16u; a++) if ((attr_mask >> a) & 1u) slots[nslots++] = (u8)a;
            for (u32 k = 0; k < nslots; k++) {
                u32 a = slots[k];
                const float* def = st->vertex_data4f[a];
                u8* dst = v_dst + k * 16u;
                if (!((en_mask >> a) & 1u)) {
                    for (u32 i = 0; i < count; i++, dst += v_stride) {
                        memcpy(dst, def, 16u);
                    }
                    continue;
                }
                u32 n = st->vertex_attribs[a].size;
                if (n > 4u) n = 4u;
                u32 tp = st->vertex_attribs[a].type;
                const u8* vp = data + offsets[a];
                for (u32 i = 0; i < count; i++, vp += stride, dst += v_stride) {
                    memcpy(dst, def, 16u);
                    dk_decode_attrib_elem(tp, n, vp, (float*)dst);
                }
            }
        } else {
            memset(v_dst, 0, v_bytes);
        }
        DkGpuAddr i_gpu = 0;
        u32 ninds = 0u, out_prim = prim;
        dk_select_quad_ib(prim, count, &i_gpu, &ninds, &out_prim);
        dk_submit_real_gpu(st, out_prim, v_gpu, v_bytes, attr_mask, i_gpu, ninds, count,
                           vs, vp_max_c, fs, fp_ea, fp_const_cnt, fs_tex_reads);
    }
    pthread_mutex_unlock(&s_dk_mtx);
}

void rsx_gl_draw_imm(const rsx_state* st, u32 prim, const float (*verts)[16][4], u32 count)
{
    if (!s_dk.inited || !st || !verts || count == 0 || count > 65536u) return;
    pthread_mutex_lock(&s_dk_mtx);
    if (s_dk_trace < 8) {
        fprintf(stderr, "[dk_trace] draw_imm prim=%u count=%u\n", prim, count);
        fflush(stderr);
        s_dk_trace++;
    }
    s_dk.state = st;
    if (!dk_is_yuv_mode()) {
        u32 vp_max_c = 512u, vp_in_mask = 0xFFFFu, fp_ea = 0u, fp_const_cnt = 0u, fs_tex_reads = 0xFFFFu;
        const DkShader* vs = NULL;
        const DkShader* fs = NULL;
        if (dk_resolve_shaders(st, &vs, &vp_max_c, &vp_in_mask, &fs, &fp_ea, &fp_const_cnt, &fs_tex_reads)) {
            const u16 attr_mask = (u16)(vp_in_mask & 0xFFFFu);
            const u32 pack_cnt = (u32)__builtin_popcount(attr_mask);
            const u32 v_stride = pack_cnt ? (pack_cnt * 16u) : 16u;
            const u32 v_bytes = pack_cnt ? (count * v_stride) : 256u;
            dk_begin_frame();
            u8* v_dst = NULL; DkGpuAddr v_gpu = 0;
            dk_ring_alloc(v_bytes, 16u, (void**)&v_dst, &v_gpu);
            if (pack_cnt) {
                u8 slots[16]; u32 nslots = 0u;
                for (u32 a = 0; a < 16u; a++) if ((attr_mask >> a) & 1u) slots[nslots++] = (u8)a;
                for (u32 i = 0; i < count; i++) {
                    u8* dst = v_dst + (size_t)i * v_stride;
                    for (u32 k = 0; k < nslots; k++) {
                        memcpy(dst + k * 16u, verts[i][slots[k]], 16u);
                    }
                }
            } else {
                memset(v_dst, 0, v_bytes);
            }
            DkGpuAddr i_gpu = 0;
            u32 ninds = 0u, out_prim = prim;
            dk_select_quad_ib(prim, count, &i_gpu, &ninds, &out_prim);
            dk_submit_real_gpu(st, out_prim, v_gpu, v_bytes, attr_mask, i_gpu, ninds, count,
                               vs, vp_max_c, fs, fp_ea, fp_const_cnt, fs_tex_reads);
            pthread_mutex_unlock(&s_dk_mtx);
            return;
        }
    }
    DekoVert* dv = (DekoVert*)malloc(count * sizeof(DekoVert));
    if (!dv) { pthread_mutex_unlock(&s_dk_mtx); return; }
    for (u32 i = 0; i < count; i++) {
        memcpy(dv[i].pos, verts[i][0], 16);
        if (dk_is_valid_color4(verts[i][3])) {
            memcpy(dv[i].col, verts[i][3], 16);
        } else if (dk_is_valid_color4(verts[i][9])) {
            memcpy(dv[i].col, verts[i][9], 16);
        } else {
            dv[i].col[0] = dv[i].col[1] = dv[i].col[2] = dv[i].col[3] = 1.0f;
        }
        if (verts[i][8][0] != 0.0f || verts[i][8][1] != 0.0f) {
            memcpy(dv[i].uv, verts[i][8], 16);
        } else {
            memcpy(dv[i].uv, verts[i][1], 16);
        }
    }
    dk_submit_prim_fb(st, prim, dv, count);
    free(dv);
    pthread_mutex_unlock(&s_dk_mtx);
}

int rsx_gl_nv3089_blit(u32 src_loc, u32 src_off, u32 src_pitch, u32 sw, u32 sh,
                       u32 dst_loc, u32 dst_off, u32 dst_pitch, u32 w, u32 h)
{
    if (!s_dk.inited || !src_pitch || !dst_pitch || !sw || !sh || !w || !h) return 0;
    if (dst_loc == 0u && dk_is_display_buffer(dst_off)) return 0;

    DekoRtEntry* src_rt = NULL;
    u32 gx = 0, gy = 0, kx = 1, ky = 1;
    for (u32 i = 0; i < DK_RT_CACHE_SIZE; i++) {
        DekoRtEntry* e = &s_dk.rt_cache[i];
        if (!e->valid || e->loc != src_loc || src_off < e->offset) continue;
        const u32 kx_t = (e->aa >= 3u) ? 2u : 1u;
        const u32 ky_t = (e->aa >= 4u) ? 2u : 1u;
        const u32 d = src_off - e->offset;
        const u32 x = (d % src_pitch) / 4u / kx_t;
        const u32 y = d / src_pitch / ky_t;
        if (x + (sw + kx_t - 1u) / kx_t > e->w || y + (sh + ky_t - 1u) / ky_t > e->h) continue;
        if (src_rt && src_rt->offset > e->offset) continue;
        src_rt = e;
        gx = x; gy = y; kx = kx_t; ky = ky_t;
    }
    if (!src_rt) return 0;
    if (dst_loc == src_loc && dst_off == src_rt->offset) return 0;

    const u32 d_end = dst_off + h * dst_pitch;
    for (u32 i = 0; i < DK_RT_CACHE_SIZE; i++) {
        DekoRtEntry* e = &s_dk.rt_cache[i];
        if (!e->valid || !e->blit_only || e == src_rt || e->loc != dst_loc) continue;
        if (e->offset == dst_off && e->w == w && e->h == h) continue;
        if (e->offset >= d_end || e->byte_end <= dst_off) continue;
        e->valid = 0;
    }

    DekoRtEntry* dst_rt = dk_get_rt_color_ex(dst_loc, dst_off, w, h, dst_pitch, 0u, src_rt->dkfmt, 1);
    if (!dst_rt || dst_rt == src_rt) return 0;

    pthread_mutex_lock(&s_dk_mtx);
    dk_begin_frame();
    const u32 sw_r = (sw + kx - 1u) / kx;
    const u32 sh_r = (sh + ky - 1u) / ky;
    DkImageView sv, dv;
    dkImageViewDefaults(&sv, &src_rt->image);
    dkImageViewDefaults(&dv, &dst_rt->image);
    DkImageRect sr = { gx, gy, 0, sw_r, sh_r, 1 };
    DkImageRect dr = { 0, 0, 0, w, h, 1 };
    dkCmdBufBarrier(s_dk.cmdbuf, DkBarrier_Fragments, DkInvalidateFlags_Image);
    dkCmdBufBlitImage(s_dk.cmdbuf, &sv, &sr, &dv, &dr, DkBlitFlag_FilterLinear, 0);
    dkCmdBufBarrier(s_dk.cmdbuf, DkBarrier_Primitives, DkInvalidateFlags_Image);
    src_rt->last_use = s_dk.tex_clock;
    dst_rt->last_use = s_dk.tex_clock;
    s_dk.last_rt_valid = 0;
    pthread_mutex_unlock(&s_dk_mtx);
    return 1;
}

void rsx_gl_backend_shutdown(void)
{
    if (!s_dk.inited) return;
    dkQueueWaitIdle(s_dk.queue);
    if (s_dk.queue)     dkQueueDestroy(s_dk.queue);
    if (s_dk.cmdbuf)    dkCmdBufDestroy(s_dk.cmdbuf);
    if (s_dk.swapchain) dkSwapchainDestroy(s_dk.swapchain);
    if (s_dk.rt_mem)    dkMemBlockDestroy(s_dk.rt_mem);
    if (s_dk.tex_mem)   dkMemBlockDestroy(s_dk.tex_mem);
    if (s_dk.ib_mem)    dkMemBlockDestroy(s_dk.ib_mem);
    if (s_dk.vb_mem)    dkMemBlockDestroy(s_dk.vb_mem);
    if (s_dk.data_mem)  dkMemBlockDestroy(s_dk.data_mem);
    if (s_dk.cmd_mem)   dkMemBlockDestroy(s_dk.cmd_mem);
    if (s_dk.code_mem)  dkMemBlockDestroy(s_dk.code_mem);
    if (s_dk.fb_mem)    dkMemBlockDestroy(s_dk.fb_mem);
    if (s_dk.device)    dkDeviceDestroy(s_dk.device);
    free(s_dk.ibuf);   s_dk.ibuf = NULL;
    free(s_dk.ebuf);   s_dk.ebuf = NULL;
    free(s_dk.vbuf16); s_dk.vbuf16 = NULL;
    free(s_dk.vtmp);   s_dk.vtmp = NULL; s_dk.vtmp_cap = 0;
    for (u32 i = 0; i < DK_SH_CACHE_SIZE; i++) {
        if (s_dk.vp_cache[i].dksh_buf) { free(s_dk.vp_cache[i].dksh_buf); s_dk.vp_cache[i].dksh_buf = NULL; }
        if (s_dk.fp_cache[i].dksh_buf) { free(s_dk.fp_cache[i].dksh_buf); s_dk.fp_cache[i].dksh_buf = NULL; }
    }
    s_dk.inited = 0;
}

void rsx_gl_backend_present(void)
{
    pthread_mutex_lock(&s_dk_mtx);
    if (s_dk.inited && s_dk.frame_begun) {
        dk_present_locked();
    }
    pthread_mutex_unlock(&s_dk_mtx);
}

static rsx_backend s_dk_backend = {
    .set_render_target  = dk_set_render_target,
    .set_viewport       = dk_set_viewport,
    .set_shader         = dk_set_shader,
    .set_vertex_attribs = dk_set_vertex_attribs,
    .clear              = dk_clear,
    .bind_texture       = dk_bind_texture,
    .draw_arrays        = dk_draw_arrays,
    .draw_indexed       = dk_draw_indexed,
    .present            = dk_present,
};

int rsx_gl_backend_init(u32 width, u32 height)
{
    memset(&s_dk, 0, sizeof(s_dk));
    s_dk.width  = width  ? width  : 1280u;
    s_dk.height = height ? height : 720u;

    DkDeviceMaker dm;
    dkDeviceMakerDefaults(&dm);
    dm.cbDebug = dk_debug_cb;
    s_dk.device = dkDeviceCreate(&dm);
    if (!s_dk.device) {
        fprintf(stderr, "[rsx_deko] dkDeviceCreate failed!\n");
        return -1;
    }

    DkQueueMaker qm;
    dkQueueMakerDefaults(&qm, s_dk.device);
    qm.flags = DkQueueFlags_Graphics;
    s_dk.queue = dkQueueCreate(&qm);
    if (!s_dk.queue) {
        fprintf(stderr, "[rsx_deko] dkQueueCreate failed!\n");
        return -1;
    }

    DkImageLayoutMaker ilm;
    dkImageLayoutMakerDefaults(&ilm, s_dk.device);
    ilm.flags = DkImageFlags_UsageRender | DkImageFlags_UsagePresent;
    ilm.format = DkImageFormat_RGBA8_Unorm;
    ilm.dimensions[0] = s_dk.width;
    ilm.dimensions[1] = s_dk.height;
    DkImageLayout fb_layout;
    dkImageLayoutInitialize(&fb_layout, &ilm);
    u32 fb_sz = (u32)dkImageLayoutGetSize(&fb_layout);
    u32 fb_al = (u32)dkImageLayoutGetAlignment(&fb_layout);
    fb_sz = (fb_sz + fb_al - 1u) & ~(fb_al - 1u);

    DkMemBlockMaker mbm;
    dkMemBlockMakerDefaults(&mbm, s_dk.device, DK_FB_NUM * fb_sz);
    mbm.flags = DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image;
    s_dk.fb_mem = dkMemBlockCreate(&mbm);

    DkImage const* fb_ptrs[DK_FB_NUM];
    for (u32 i = 0; i < DK_FB_NUM; i++) {
        dkImageInitialize(&s_dk.fbs[i], &fb_layout, s_dk.fb_mem, i * fb_sz);
        fb_ptrs[i] = &s_dk.fbs[i];
    }
    void* nwin = nwindowGetDefault();
    nwindowSetDimensions(nwin, s_dk.width, s_dk.height);
    DkSwapchainMaker scm;
    dkSwapchainMakerDefaults(&scm, s_dk.device, nwin, fb_ptrs, DK_FB_NUM);
    s_dk.swapchain = dkSwapchainCreate(&scm);

    dkMemBlockMakerDefaults(&mbm, s_dk.device, DK_CODE_MEM_SIZE);
    mbm.flags = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached | DkMemBlockFlags_Code;
    s_dk.code_mem = dkMemBlockCreate(&mbm);
    dk_load_shader_mem(&s_dk.vsh_fb, kDekoFallbackVsh, sizeof(kDekoFallbackVsh), "fallback_vsh");
    dk_load_shader_mem(&s_dk.fsh_fb, kDekoFallbackFsh, sizeof(kDekoFallbackFsh), "fallback_fsh");

    dkMemBlockMakerDefaults(&mbm, s_dk.device, DK_CMDBUF_MEM_SIZE);
    mbm.flags = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached;
    s_dk.cmd_mem = dkMemBlockCreate(&mbm);
    DkCmdBufMaker cbm;
    dkCmdBufMakerDefaults(&cbm, s_dk.device);
    cbm.cbAddMem = dk_cmd_add_mem_cb;
    s_dk.cmdbuf = dkCmdBufCreate(&cbm);
    s_dk.cmd_slice = 0u;
    s_dk.cmd_ovf_idx = 0u;
    memset(s_dk.cmd_fences, 0, sizeof(s_dk.cmd_fences));
    fprintf(stderr, "[dk_init] cmd_mem=%p cmdbuf=%p\n", (void*)s_dk.cmd_mem, (void*)s_dk.cmdbuf);
    fflush(stderr);

    dkMemBlockMakerDefaults(&mbm, s_dk.device, DK_DATA_MEM_SIZE);
    mbm.flags = DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached;
    s_dk.data_mem = dkMemBlockCreate(&mbm);
    fprintf(stderr, "[dk_init] data_mem=%p\n", (void*)s_dk.data_mem);
    fflush(stderr);
    if (!s_dk.cmd_mem || !s_dk.cmdbuf || !s_dk.data_mem) return -1;
    s_dk.data_cpu = (u8*)dkMemBlockGetCpuAddr(s_dk.data_mem);
    s_dk.data_gpu = dkMemBlockGetGpuAddr(s_dk.data_mem);

    s_dk.img_desc_off = 0u;
    s_dk.smp_desc_off = DK_MAX_IMAGE_DESCS * (u32)sizeof(DkImageDescriptor);
    s_dk.img_descs = (DkImageDescriptor*)(s_dk.data_cpu + s_dk.img_desc_off);
    s_dk.smp_descs = (DkSamplerDescriptor*)(s_dk.data_cpu + s_dk.smp_desc_off);
    u32 desc_end = (s_dk.smp_desc_off + DK_MAX_SAMPLER_DESCS * (u32)sizeof(DkSamplerDescriptor) + 255u) & ~255u;
    s_dk.data_ring_base  = desc_end;
    s_dk.data_ring_size  = DK_DATA_MEM_SIZE - desc_end;
    s_dk.data_slice_size = (s_dk.data_ring_size / DK_CMD_SLICES) & ~255u;
    s_dk.data_ring_pos   = 0u;

    dkMemBlockMakerDefaults(&mbm, s_dk.device, DK_STATIC_VB_SIZE);
    mbm.flags = DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached;
    s_dk.vb_mem = dkMemBlockCreate(&mbm);
    if (s_dk.vb_mem) {
        s_dk.vb_cpu = (u8*)dkMemBlockGetCpuAddr(s_dk.vb_mem);
        s_dk.vb_gpu = dkMemBlockGetGpuAddr(s_dk.vb_mem);
    }
    dkMemBlockMakerDefaults(&mbm, s_dk.device, DK_STATIC_IB_SIZE);
    mbm.flags = DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached;
    s_dk.ib_mem = dkMemBlockCreate(&mbm);
    if (s_dk.ib_mem) {
        s_dk.ib_cpu = (u8*)dkMemBlockGetCpuAddr(s_dk.ib_mem);
        s_dk.ib_gpu = dkMemBlockGetGpuAddr(s_dk.ib_mem);
        /* Prebuild static QUADS (16384 quads) + QUAD_STRIP (32767 quads) index buffers. */
        u32* qib = (u32*)s_dk.ib_cpu;
        for (u32 q = 0; q < 16384u; q++) {
            u32 b = q * 4u;
            qib[q * 6u + 0u] = b + 0u; qib[q * 6u + 1u] = b + 1u; qib[q * 6u + 2u] = b + 2u;
            qib[q * 6u + 3u] = b + 0u; qib[q * 6u + 4u] = b + 2u; qib[q * 6u + 5u] = b + 3u;
        }
        s_dk.quad_ib_gpu = s_dk.ib_gpu;
        const u32 qs_off = (16384u * 6u * 4u + 255u) & ~255u;
        u32* qsib = (u32*)(s_dk.ib_cpu + qs_off);
        for (u32 q = 0; q < 32767u; q++) {
            u32 b = q * 2u;
            qsib[q * 6u + 0u] = b + 0u; qsib[q * 6u + 1u] = b + 1u; qsib[q * 6u + 2u] = b + 3u;
            qsib[q * 6u + 3u] = b + 0u; qsib[q * 6u + 4u] = b + 3u; qsib[q * 6u + 5u] = b + 2u;
        }
        s_dk.qstrip_ib_gpu = s_dk.ib_gpu + qs_off;
        s_dk.ib_static_base = (qs_off + 32767u * 6u * 4u + 255u) & ~255u;
        s_dk.ib_off = s_dk.ib_static_base;
    }
    fprintf(stderr, "[dk_init] vb_mem=%p ib_mem=%p data_slice=%u MB\n",
            (void*)s_dk.vb_mem, (void*)s_dk.ib_mem, s_dk.data_slice_size >> 20);
    fflush(stderr);

    static const DkWrapMode kWraps[3] = {
        DkWrapMode_ClampToEdge, DkWrapMode_Repeat, DkWrapMode_MirroredRepeat
    };
    for (u32 n = 0; n < 2u; n++) {
        DkFilter flt = n ? DkFilter_Nearest : DkFilter_Linear;
        for (u32 ws = 0; ws < 3u; ws++) {
            for (u32 wt = 0; wt < 3u; wt++) {
                DkSampler smp;
                dkSamplerDefaults(&smp);
                smp.minFilter = flt;
                smp.magFilter = flt;
                smp.wrapMode[0] = kWraps[ws];
                smp.wrapMode[1] = kWraps[wt];
                smp.wrapMode[2] = DkWrapMode_ClampToEdge;
                dkSamplerDescriptorInitialize(&s_dk.smp_descs[n * 9u + ws * 3u + wt], &smp);
            }
        }
    }

    dkMemBlockMakerDefaults(&mbm, s_dk.device, DK_TEX_MEM_SIZE);
    mbm.flags = DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image;
    s_dk.tex_mem = dkMemBlockCreate(&mbm);
    s_dk.tex_off = 0u;
    fprintf(stderr, "[dk_init] tex_mem=%p\n", (void*)s_dk.tex_mem);
    fflush(stderr);
    if (!s_dk.tex_mem) return -1;

    dkMemBlockMakerDefaults(&mbm, s_dk.device, DK_RT_MEM_SIZE);
    mbm.flags = DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image;
    s_dk.rt_mem = dkMemBlockCreate(&mbm);
    if (!s_dk.rt_mem) return -1;
    {
        DkImageLayoutMaker dlm;
        dkImageLayoutMakerDefaults(&dlm, s_dk.device);
        dlm.flags = DkImageFlags_UsageRender;
        dlm.format = DkImageFormat_Z24S8;
        dlm.dimensions[0] = s_dk.width;
        dlm.dimensions[1] = s_dk.height;
        DkImageLayout d_layout;
        dkImageLayoutInitialize(&d_layout, &dlm);
        u32 d_sz = (u32)dkImageLayoutGetSize(&d_layout);
        u32 d_al = (u32)dkImageLayoutGetAlignment(&d_layout);
        u32 d_off = (d_al - 1u) & ~(d_al - 1u);
        dkImageInitialize(&s_dk.disp_depth, &d_layout, s_dk.rt_mem, d_off);
        s_dk.disp_depth_end = d_off + d_sz;
        s_dk.rt_off = s_dk.disp_depth_end;
    }

    /* Skip white_img GPU upload at init; slot 0 stays unused when u_params.x < 0.5 */
    fprintf(stderr, "[dk_init] data_cpu=%p data_gpu=0x%llX\n",
            (void*)s_dk.data_cpu, (unsigned long long)s_dk.data_gpu);
    fflush(stderr);

    s_dk.desc_need_flush = 1;
    s_dk.vb_flush_off = 0u;
    s_dk.ib_flush_off = 0u;
    s_dk.inited = 1;
    mkdir("sdmc:/switch/ratchet_tod/dksh", 0755);
    mkdir("sdmc:/switch/ratchet_tod/dksh_miss", 0755);
    dk_begin_frame();
    dkCmdBufClearColorFloat(s_dk.cmdbuf, 0, DkColorMask_RGBA, 0.04f, 0.06f, 0.14f, 1.0f);
    dk_present_locked();
    rsx_set_backend(&s_dk_backend);
    fprintf(stderr, "[rsx_deko] Native deko3d backend active (%ux%u)!\n", s_dk.width, s_dk.height);
    fflush(stderr);
    return 0;
}

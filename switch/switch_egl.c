/*
 * Nintendo Switch EGL context wrapper (isolated from ps3types.h to avoid
 * libnx u128 typedef collision).
 */
#include <switch.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <stdio.h>
#include <stdint.h>

static EGLDisplay s_display = EGL_NO_DISPLAY;
static EGLContext s_context = EGL_NO_CONTEXT;
static EGLSurface s_surface = EGL_NO_SURFACE;

int switch_egl_init(uint32_t width, uint32_t height)
{
    NWindow* win = nwindowGetDefault();
    if (width && height) {
        nwindowSetDimensions(win, width, height);
    }

    s_display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (s_display == EGL_NO_DISPLAY) {
        fprintf(stderr, "[switch_egl] eglGetDisplay failed: 0x%X\n", eglGetError());
        return -1;
    }

    EGLint major = 0, minor = 0;
    if (!eglInitialize(s_display, &major, &minor)) {
        fprintf(stderr, "[switch_egl] eglInitialize failed: 0x%X\n", eglGetError());
        return -1;
    }

    if (!eglBindAPI(EGL_OPENGL_API)) {
        fprintf(stderr, "[switch_egl] eglBindAPI(OPENGL) failed: 0x%X\n", eglGetError());
        return -1;
    }

    static const EGLint fb_attribs[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
        EGL_RED_SIZE,        8,
        EGL_GREEN_SIZE,      8,
        EGL_BLUE_SIZE,       8,
        EGL_ALPHA_SIZE,      8,
        EGL_DEPTH_SIZE,      24,
        EGL_STENCIL_SIZE,    8,
        EGL_NONE
    };
    EGLConfig cfg;
    EGLint num_cfg = 0;
    if (!eglChooseConfig(s_display, fb_attribs, &cfg, 1, &num_cfg) || num_cfg == 0) {
        fprintf(stderr, "[switch_egl] eglChooseConfig failed: 0x%X\n", eglGetError());
        return -1;
    }

    s_surface = eglCreateWindowSurface(s_display, cfg, (EGLNativeWindowType)win, NULL);
    if (s_surface == EGL_NO_SURFACE) {
        fprintf(stderr, "[switch_egl] eglCreateWindowSurface failed: 0x%X\n", eglGetError());
        return -1;
    }

    static const EGLint ctx_attribs[] = {
        EGL_CONTEXT_OPENGL_PROFILE_MASK_KHR, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT_KHR,
        EGL_CONTEXT_MAJOR_VERSION_KHR, 4,
        EGL_CONTEXT_MINOR_VERSION_KHR, 3,
        EGL_NONE
    };
    s_context = eglCreateContext(s_display, cfg, EGL_NO_CONTEXT, ctx_attribs);
    if (s_context == EGL_NO_CONTEXT) {
        fprintf(stderr, "[switch_egl] eglCreateContext(4.3 core) failed: 0x%X\n", eglGetError());
        return -1;
    }

    if (!eglMakeCurrent(s_display, s_surface, s_surface, s_context)) {
        fprintf(stderr, "[switch_egl] eglMakeCurrent failed: 0x%X\n", eglGetError());
        return -1;
    }

    eglSwapInterval(s_display, 1);
    fprintf(stderr, "[switch_egl] EGL %d.%d OpenGL Core context ready (%ux%u)\n",
            major, minor, width, height);
    return 0;
}

void* switch_egl_get_proc(const char* name)
{
    return (void*)eglGetProcAddress(name);
}

void switch_egl_swap(void)
{
    if (s_display != EGL_NO_DISPLAY && s_surface != EGL_NO_SURFACE) {
        eglSwapBuffers(s_display, s_surface);
    }
}

void switch_egl_shutdown(void)
{
    if (s_display != EGL_NO_DISPLAY) {
        eglMakeCurrent(s_display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (s_context != EGL_NO_CONTEXT) {
            eglDestroyContext(s_display, s_context);
            s_context = EGL_NO_CONTEXT;
        }
        if (s_surface != EGL_NO_SURFACE) {
            eglDestroySurface(s_display, s_surface);
            s_surface = EGL_NO_SURFACE;
        }
        eglTerminate(s_display);
        s_display = EGL_NO_DISPLAY;
    }
}

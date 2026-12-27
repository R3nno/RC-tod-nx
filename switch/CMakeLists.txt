cmake_minimum_required(VERSION 3.20)
project(RatchetToDSwitch
    VERSION 0.1.0
    LANGUAGES C CXX
    DESCRIPTION "Ratchet & Clank: Tools of Destruction - Nintendo Switch Port (Milestone 1)"
)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(PS3RECOMP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../ref/ps3recomp" CACHE PATH "Path to ps3recomp")
set(RECOMP_DIR    "${CMAKE_CURRENT_SOURCE_DIR}/../ref/recompiled" CACHE PATH "Path to lifted PPU C++")
set(SPU_DIR       "${CMAKE_CURRENT_SOURCE_DIR}/../ref/spu"        CACHE PATH "Path to lifted SPU C")
set(HLE_NIDS_CPP  "${CMAKE_CURRENT_SOURCE_DIR}/../ref/build/ppu_hle_nids.cpp" CACHE FILEPATH "HLE NID table")

get_filename_component(PS3RECOMP_DIR "${PS3RECOMP_DIR}" ABSOLUTE)
get_filename_component(RECOMP_DIR    "${RECOMP_DIR}"    ABSOLUTE)
get_filename_component(SPU_DIR       "${SPU_DIR}"       ABSOLUTE)
get_filename_component(HLE_NIDS_CPP  "${HLE_NIDS_CPP}"  ABSOLUTE)

set(PS3RECOMP_RSX_VULKAN OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

add_subdirectory("${PS3RECOMP_DIR}" "${CMAKE_BINARY_DIR}/ps3recomp_sdk" EXCLUDE_FROM_ALL)

target_include_directories(ps3recomp_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/compat")
target_include_directories(ps3recomp_runtime PRIVATE "${PS3RECOMP_DIR}/runtime/platform")
target_compile_options(ps3recomp_runtime PRIVATE $<$<COMPILE_LANGUAGE:C>:-include;switch_preinclude.h>)

# --- Target 1: Lightweight VM & Runtime Probe ---
add_executable(tod_switch_probe main.cpp switch_vm.c)
target_include_directories(tod_switch_probe PRIVATE "${PS3RECOMP_DIR}" "${PS3RECOMP_DIR}/include")
target_link_libraries(tod_switch_probe PRIVATE ps3recomp_runtime)

if(NINTENDO_SWITCH)
    nx_generate_nacp(tod_switch_probe.nacp
        NAME "Ratchet ToD Probe"
        AUTHOR "Switch Port"
        VERSION "0.1.0"
    )
    nx_create_nro(tod_switch_probe NACP tod_switch_probe.nacp)
endif()

# --- Target 2: Headless Ratchet & Clank: ToD Switch Build (Milestone 1C) ---
option(BUILD_TOD_SWITCH "Build full headless tod_switch.nro with lifted PPU + SPU" ON)
if(BUILD_TOD_SWITCH AND EXISTS "${RECOMP_DIR}/ppu_recomp.h")
    file(GLOB PPU_RECOMP_SOURCES "${RECOMP_DIR}/ppu_recomp_*.cpp")
    file(GLOB SPU_RECOMP_SOURCES "${SPU_DIR}/*/spu_recomp.c")
    set(SPU_REGISTRIES
        "${SPU_DIR}/spu_workloads.c"
        "${SPU_DIR}/spu_raw_workloads.c"
        "${SPU_DIR}/jobmods_register.c"
        "${PS3RECOMP_DIR}/runtime/spu/spu_dispatch_mt.c"
    )
    set(PPU_SCAFFOLD
        "${PS3RECOMP_DIR}/runtime/ppu/ppu_loader.cpp"
        "${PS3RECOMP_DIR}/runtime/ppu/ppu_hle.cpp"
        "${PS3RECOMP_DIR}/runtime/ppu/ppu_fs.cpp"
        "${PS3RECOMP_DIR}/runtime/ppu/ppu_sysprx.cpp"
        "${HLE_NIDS_CPP}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../ref/src/stubs/missing_hle.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../ref/src/stubs/lua_eh.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../ref/src/kernel/edgezlib_native.cpp"
    )

    option(USE_DEKO3D "Use native deko3d RSX backend instead of OpenGL" OFF)
    if(USE_DEKO3D)
        set(RSX_BACKEND_SRCS rsx_deko_backend.c rsx_vp_glsl.c rsx_fp_glsl.c)
        set(RSX_BACKEND_LIBS deko3d)
    else()
        set(RSX_BACKEND_SRCS switch_egl.c rsx_gl_backend.c rsx_vp_glsl.c rsx_fp_glsl.c)
        set(RSX_BACKEND_LIBS EGL glad glapi drm_nouveau)
    endif()

    add_executable(tod_switch
        tod_main.cpp
        switch_vm.c
        ${RSX_BACKEND_SRCS}
        switch_stubs.c
        ${PPU_SCAFFOLD}
        ${PPU_RECOMP_SOURCES}
        ${SPU_RECOMP_SOURCES}
        ${SPU_REGISTRIES}
    )

    target_include_directories(tod_switch PRIVATE
        "${RECOMP_DIR}"
        "${SPU_DIR}"
        "${PS3RECOMP_DIR}"
        "${PS3RECOMP_DIR}/include"
        "${PS3RECOMP_DIR}/runtime/ppu"
        "${PS3RECOMP_DIR}/runtime/spu"
        "${PS3RECOMP_DIR}/runtime/platform"
        "${CMAKE_CURRENT_SOURCE_DIR}/compat"
    )

    # Inline VM fast-path + AArch64 -O1 codegen for lifted PPU chunks (avoids GCC's
    # multi-15m -O2 quadratic pass on 40-52 MB TUs while keeping fast code + compact .text).
    target_compile_options(tod_switch PRIVATE
        -O2 -mcpu=cortex-a57 -g0 -w
        $<$<COMPILE_LANGUAGE:C>:-include;switch_preinclude.h>
    )
    set_source_files_properties(${SPU_RECOMP_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-O2;-mcpu=cortex-a57;-ffp-contract=off;-fwrapv;-fno-math-errno;-fomit-frame-pointer;-g0;-w"
        COMPILE_DEFINITIONS "SPU_RZ_FP_TLS"
    )
    set_source_files_properties(${PPU_RECOMP_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-O1;-mcpu=cortex-a57;-ffp-contract=off;-fwrapv;-fno-math-errno;-finline-functions;-ftree-vectorize;-fpeephole2;-fomit-frame-pointer;-g0;-w"
        COMPILE_DEFINITIONS "PPU_INLINE_VM"
    )
    foreach(_ppu_src ${PPU_RECOMP_SOURCES})
        if(_ppu_src MATCHES "ppu_recomp_0(0[4-9]|1[0-1])\\.cpp$")
            set_source_files_properties("${_ppu_src}" PROPERTIES
                COMPILE_OPTIONS "-O2;-mcpu=cortex-a57;-ffp-contract=off;-fwrapv;-fno-math-errno;-g0;-w"
            )
        endif()
    endforeach()

    target_link_libraries(tod_switch PRIVATE ps3recomp_runtime ${RSX_BACKEND_LIBS})
    if(USE_DEKO3D)
        target_compile_definitions(tod_switch PRIVATE USE_DEKO3D=1)
        target_link_options(tod_switch PRIVATE -Wl,--wrap=_ZN2dk6detail5Queue12setupEnginesEv)
    endif()

    if(NINTENDO_SWITCH)
        nx_generate_nacp(tod_switch.nacp
            NAME "Ratchet & Clank ToD"
            AUTHOR "Switch Port"
            VERSION "0.1.0"
        )
        nx_create_nro(tod_switch NACP tod_switch.nacp)
    endif()
endif()

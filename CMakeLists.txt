cmake_minimum_required(VERSION 3.24)

if(APPLE)
    project(InstantGSMetal LANGUAGES C CXX OBJCXX Swift)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS deployment version")
    set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Target Apple Silicon arm64")
else()
    # Cross-platform pure-CPU FP64 math & autograd parity build (Linux CI)
    project(InstantGSMetal LANGUAGES C CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(APPLE)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

    # -------------------------------------------------------------------------
    # 1. Compile Shared Metal 3.1 Shaders -> instantgs.metallib via xcrun
    # -------------------------------------------------------------------------
    set(IGS_METAL_SHADERS
        Projection
        RadixSort
        RasterForward
        LossAndSuperTiles
        RasterBackward
        OptimizerAndDensity
        StructureTensor
    )
    set(IGS_AIR_FILES "")
    foreach(SHADER_NAME IN LISTS IGS_METAL_SHADERS)
        set(METAL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/${SHADER_NAME}.metal")
        set(AIR_OUT   "${CMAKE_CURRENT_BINARY_DIR}/${SHADER_NAME}.air")
        add_custom_command(
            OUTPUT "${AIR_OUT}"
            COMMAND xcrun -sdk macosx metal
                    -std=metal3.1
                    -mmacosx-version-min=14.0
                    -O3
                    -I "${CMAKE_CURRENT_SOURCE_DIR}/Shaders"
                    -c "${METAL_SRC}"
                    -o "${AIR_OUT}"
            DEPENDS "${METAL_SRC}" "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/CommonTypes.h"
            COMMENT "Compiling Metal 3.1 shader ${SHADER_NAME}.metal"
            VERBATIM
        )
        list(APPEND IGS_AIR_FILES "${AIR_OUT}")
    endforeach()

    set(IGS_METALLIB "${CMAKE_CURRENT_BINARY_DIR}/instantgs.metallib")
    add_custom_command(
        OUTPUT "${IGS_METALLIB}"
        COMMAND xcrun -sdk macosx metallib ${IGS_AIR_FILES} -o "${IGS_METALLIB}"
        DEPENDS ${IGS_AIR_FILES}
        COMMENT "Linking Metal 3.1 library instantgs.metallib"
        VERBATIM
    )
    add_custom_target(instantgs_metallib ALL DEPENDS "${IGS_METALLIB}")

    # -------------------------------------------------------------------------
    # 2. Shared UMA Zero-Copy Core Static Library: libinstantgs_metal.a
    # -------------------------------------------------------------------------
    add_library(instantgs_metal STATIC
        Core/InstantGSEngine.mm
        Core/ColmapIO.mm
        Core/PlyExporter.cpp
        Core/DemoRecorder.mm
    )
    add_dependencies(instantgs_metal instantgs_metallib)
    target_include_directories(instantgs_metal PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/Core"
        "${CMAKE_CURRENT_SOURCE_DIR}/Shaders"
    )
    target_compile_options(instantgs_metal PRIVATE -fobjc-arc -Wall -Wextra -O3)
    target_link_libraries(instantgs_metal PUBLIC
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework AVFoundation"
        "-framework CoreMedia"
        "-framework CoreVideo"
        "-framework CoreGraphics"
        "-framework CoreText"
        "-framework ImageIO"
        "-framework QuartzCore"
    )

    # -------------------------------------------------------------------------
    # 3. CLI Executable: instantgs-metal
    # -------------------------------------------------------------------------
    add_executable(instantgs-metal Core/CLI_main.mm)
    target_compile_options(instantgs-metal PRIVATE -fobjc-arc -O3)
    target_link_libraries(instantgs-metal PRIVATE instantgs_metal)

    # -------------------------------------------------------------------------
    # 4. FP64 Autograd + Metal GPU Parity Suite: instantgs-parity-test
    # -------------------------------------------------------------------------
    add_executable(instantgs-parity-test Tests/test_fp64_parity.mm)
    target_compile_options(instantgs-parity-test PRIVATE -fobjc-arc -O2)
    target_link_libraries(instantgs-parity-test PRIVATE instantgs_metal)

    # -------------------------------------------------------------------------
    # 5. Native macOS 120Hz ProMotion SwiftUI Viewer Bundle: InstantGSViewer.app
    # -------------------------------------------------------------------------
    add_executable(InstantGSViewer MACOSX_BUNDLE
        Apps/MacViewer/MacViewerApp.swift
        Apps/MacViewer/MetalView.swift
        Apps/MacViewer/VideoImport.swift
        Apps/Shared/FramePresenter.swift
        "${IGS_METALLIB}"
    )
    add_dependencies(InstantGSViewer instantgs_metallib instantgs-metal)
    add_custom_command(TARGET InstantGSViewer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:instantgs-metal>
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/setup_video.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/video_to_3dgs.py"
            "$<TARGET_BUNDLE_DIR:InstantGSViewer>/Contents/Resources/"
        VERBATIM)
    set_source_files_properties("${IGS_METALLIB}" PROPERTIES
        MACOSX_PACKAGE_LOCATION "Resources"
    )
    set_target_properties(InstantGSViewer PROPERTIES
        Swift_LANGUAGE_VERSION 5.9
        MACOSX_BUNDLE_GUI_IDENTIFIER "org.instantgs.metal.macviewer"
        MACOSX_BUNDLE_BUNDLE_NAME "InstantGSViewer"
        MACOSX_BUNDLE_SHORT_VERSION_STRING "3.7.0"
        MACOSX_BUNDLE_BUNDLE_VERSION "1"
    )
    target_compile_options(InstantGSViewer PRIVATE
        "$<$<COMPILE_LANGUAGE:Swift>:-import-objc-header;${CMAKE_CURRENT_SOURCE_DIR}/Apps/MacViewer/BridgingHeader.h>"
    )
    target_link_libraries(InstantGSViewer PRIVATE
        instantgs_metal
        "-framework AppKit"
        "-framework SwiftUI"
        "-framework UniformTypeIdentifiers"
    )
else()
    # Pure-CPU FP64 autograd parity executable for Linux verification
    set_source_files_properties(Tests/test_fp64_parity.mm PROPERTIES LANGUAGE CXX)
    add_executable(instantgs-parity-test
        Tests/test_fp64_parity.mm
        Core/PlyExporter.cpp
    )
    target_include_directories(instantgs-parity-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/Core"
        "${CMAKE_CURRENT_SOURCE_DIR}/Shaders"
    )
    target_compile_options(instantgs-parity-test PRIVATE -O2 -Wall -Wextra)
endif()

enable_testing()
add_test(NAME FP64ParityTest COMMAND instantgs-parity-test)

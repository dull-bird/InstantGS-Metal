#!/usr/bin/env bash
# Copyright 2026 InstantGS-Metal Contributors
# Licensed under the Apache License, Version 2.0
#
# Builds the shared C++20/Objective-C++ Core + Metal 3.1 Shaders for iOS 17+ (arm64)
# into build-ios/InstantGSMetalCore.xcframework and build-ios/instantgs.metallib.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build-ios"
IOS_MIN="17.0"

mkdir -p "${BUILD_DIR}/air" "${BUILD_DIR}/obj-device" "${BUILD_DIR}/include"

echo "[InstantGS-Metal] Compiling shared Metal 3.1 shaders for iphoneos (arm64, iOS ${IOS_MIN}+)..."
SHADERS=(
    Projection
    RadixSort
    RasterForward
    LossAndSuperTiles
    RasterBackward
    OptimizerAndDensity
    StructureTensor
)

AIR_FILES=()
for s in "${SHADERS[@]}"; do
    AIR_OUT="${BUILD_DIR}/air/${s}.air"
    xcrun -sdk iphoneos metal \
        -std=metal3.1 \
        -mios-version-min="${IOS_MIN}" \
        -O3 \
        -I "${ROOT_DIR}/Shaders" \
        -c "${ROOT_DIR}/Shaders/${s}.metal" \
        -o "${AIR_OUT}"
    AIR_FILES+=("${AIR_OUT}")
done

xcrun -sdk iphoneos metallib "${AIR_FILES[@]}" -o "${BUILD_DIR}/instantgs.metallib"
echo "[InstantGS-Metal] Built iOS Metal 3.1 library: ${BUILD_DIR}/instantgs.metallib"

echo "[InstantGS-Metal] Compiling InstantGSMetalCore static archive for iphoneos (arm64)..."
IOS_SDK_PATH="$(xcrun -sdk iphoneos --show-sdk-path)"
COMMON_CXXFLAGS=(
    -arch arm64
    -isysroot "${IOS_SDK_PATH}"
    -mios-version-min="${IOS_MIN}"
    -std=c++20
    -O3
    -Wall
    -Wextra
    -I "${ROOT_DIR}/Core"
    -I "${ROOT_DIR}/Shaders"
)

xcrun -sdk iphoneos clang++ "${COMMON_CXXFLAGS[@]}" -fobjc-arc \
    -c "${ROOT_DIR}/Core/InstantGSEngine.mm" -o "${BUILD_DIR}/obj-device/InstantGSEngine.o"
xcrun -sdk iphoneos clang++ "${COMMON_CXXFLAGS[@]}" -fobjc-arc \
    -c "${ROOT_DIR}/Core/ColmapIO.mm" -o "${BUILD_DIR}/obj-device/ColmapIO.o"
xcrun -sdk iphoneos clang++ "${COMMON_CXXFLAGS[@]}" -fobjc-arc \
    -c "${ROOT_DIR}/Core/DemoRecorder.mm" -o "${BUILD_DIR}/obj-device/DemoRecorder.o"
xcrun -sdk iphoneos clang++ "${COMMON_CXXFLAGS[@]}" \
    -c "${ROOT_DIR}/Core/PlyExporter.cpp" -o "${BUILD_DIR}/obj-device/PlyExporter.o"

xcrun -sdk iphoneos libtool -static -o "${BUILD_DIR}/libInstantGSMetalCore.a" \
    "${BUILD_DIR}/obj-device/InstantGSEngine.o" \
    "${BUILD_DIR}/obj-device/ColmapIO.o" \
    "${BUILD_DIR}/obj-device/DemoRecorder.o" \
    "${BUILD_DIR}/obj-device/PlyExporter.o"

cp "${ROOT_DIR}/Core/InstantGSEngine.hpp" "${BUILD_DIR}/include/InstantGSEngine.hpp"
cp "${ROOT_DIR}/Shaders/CommonTypes.h" "${BUILD_DIR}/include/CommonTypes.h"

rm -rf "${BUILD_DIR}/InstantGSMetalCore.xcframework"
xcodebuild -create-xcframework \
    -library "${BUILD_DIR}/libInstantGSMetalCore.a" \
    -headers "${BUILD_DIR}/include" \
    -output "${BUILD_DIR}/InstantGSMetalCore.xcframework"

echo "[InstantGS-Metal] Successfully packaged:"
echo "  - ${BUILD_DIR}/InstantGSMetalCore.xcframework"
echo "  - ${BUILD_DIR}/instantgs.metallib"

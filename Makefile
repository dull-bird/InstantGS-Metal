# Copyright 2026 InstantGS-Metal Contributors
# Licensed under the Apache License, Version 2.0
#
# Zero-CMake standalone Makefile for InstantGS-Metal:
#   - macOS 14+ (arm64): builds instantgs.metallib, CLI, FP64/GPU parity test,
#                        InstantGSViewer.app (120Hz ProMotion), and iOS XCFramework.
#   - Linux (pure CPU):  builds and runs the FP64 autograd & math parity suite.

UNAME_S   := $(shell uname -s)
BUILD_DIR := build

.PHONY: all test app ios clean

ifeq ($(UNAME_S),Darwin)

MACOS_MIN  := 14.0
IOS_MIN    := 17.0
METAL      := xcrun -sdk macosx metal
METALLIB   := xcrun -sdk macosx metallib
CXX        := xcrun -sdk macosx clang++
LIBTOOL    := xcrun -sdk macosx libtool
SWIFTC     := xcrun -sdk macosx swiftc
IOS_SWIFTC := xcrun -sdk iphoneos swiftc

SHADERS   := Projection RadixSort RasterForward LossAndSuperTiles RasterBackward OptimizerAndDensity StructureTensor
AIR_FILES := $(addprefix $(BUILD_DIR)/,$(addsuffix .air,$(SHADERS)))
METALLIB_OUT := $(BUILD_DIR)/instantgs.metallib

CXXFLAGS := -arch arm64 -mmacosx-version-min=$(MACOS_MIN) -std=c++20 -O3 -Wall -Wextra -ICore -IShaders
OBJCXX_FLAGS := $(CXXFLAGS) -fobjc-arc

CORE_OBJS := \
	$(BUILD_DIR)/InstantGSEngine.o \
	$(BUILD_DIR)/ColmapIO.o \
	$(BUILD_DIR)/DemoRecorder.o \
	$(BUILD_DIR)/PlyExporter.o

LIB_CORE := $(BUILD_DIR)/libinstantgs_metal.a
CLI_BIN  := $(BUILD_DIR)/instantgs-metal
TEST_BIN := $(BUILD_DIR)/instantgs-parity-test
APP_BUNDLE := $(BUILD_DIR)/InstantGSViewer.app
APP_BIN    := $(APP_BUNDLE)/Contents/MacOS/InstantGSViewer

APPLE_FRAMEWORKS := \
	-framework Foundation \
	-framework Metal \
	-framework MetalKit \
	-framework AVFoundation \
	-framework CoreMedia \
	-framework CoreVideo \
	-framework CoreGraphics \
	-framework CoreText \
	-framework ImageIO \
	-framework QuartzCore

all: $(METALLIB_OUT) $(CLI_BIN) $(TEST_BIN) app

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.air: Shaders/%.metal Shaders/CommonTypes.h | $(BUILD_DIR)
	$(METAL) -std=metal3.1 -mmacosx-version-min=$(MACOS_MIN) -O3 -I Shaders -c $< -o $@

$(METALLIB_OUT): $(AIR_FILES)
	$(METALLIB) $(AIR_FILES) -o $@

$(BUILD_DIR)/InstantGSEngine.o: Core/InstantGSEngine.mm Core/InstantGSEngine.hpp Core/InstantGSMath.hpp Core/OfficialDensity.hpp Core/DemoRecorder.hpp Core/PlyExporter.hpp Shaders/CommonTypes.h | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) -c $< -o $@

$(BUILD_DIR)/ColmapIO.o: Core/ColmapIO.mm Core/ColmapIO.hpp Core/InstantGSMath.hpp | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) -c $< -o $@

$(BUILD_DIR)/DemoRecorder.o: Core/DemoRecorder.mm Core/DemoRecorder.hpp Core/InstantGSMath.hpp | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) -c $< -o $@

$(BUILD_DIR)/PlyExporter.o: Core/PlyExporter.cpp Core/PlyExporter.hpp Core/InstantGSMath.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB_CORE): $(CORE_OBJS)
	$(LIBTOOL) -static -o $@ $(CORE_OBJS)

$(CLI_BIN): Core/CLI_main.mm $(LIB_CORE) $(METALLIB_OUT)
	$(CXX) $(OBJCXX_FLAGS) $< $(LIB_CORE) $(APPLE_FRAMEWORKS) -o $@

$(TEST_BIN): Tests/test_fp64_parity.mm Core/OfficialDensity.hpp $(LIB_CORE) $(METALLIB_OUT)
	$(CXX) $(OBJCXX_FLAGS) $< $(LIB_CORE) $(APPLE_FRAMEWORKS) -o $@

app: $(CLI_BIN) Apps/Shared/FramePresenter.swift Apps/MacViewer/VideoImport.swift Apps/MacViewer/MacViewerApp.swift Apps/MacViewer/MetalView.swift Apps/MacViewer/BridgingHeader.h
	@mkdir -p $(APP_BUNDLE)/Contents/MacOS $(APP_BUNDLE)/Contents/Resources
	$(SWIFTC) -O -target arm64-apple-macos$(MACOS_MIN) \
		-import-objc-header Apps/MacViewer/BridgingHeader.h \
		Apps/MacViewer/MacViewerApp.swift \
		Apps/Shared/FramePresenter.swift Apps/MacViewer/VideoImport.swift Apps/MacViewer/MetalView.swift \
		$(LIB_CORE) \
		-lc++ \
		$(APPLE_FRAMEWORKS) \
		-framework AppKit \
		-framework SwiftUI \
		-framework UniformTypeIdentifiers \
		-o $(APP_BIN)
	cp $(METALLIB_OUT) $(CLI_BIN) scripts/setup_video.py scripts/video_to_3dgs.py $(APP_BUNDLE)/Contents/Resources/
	@printf '%s\n' \
		'<?xml version="1.0" encoding="UTF-8"?>' \
		'<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">' \
		'<plist version="1.0"><dict>' \
		'<key>CFBundleExecutable</key><string>InstantGSViewer</string>' \
		'<key>CFBundleIdentifier</key><string>org.instantgs.metal.macviewer</string>' \
		'<key>CFBundleName</key><string>InstantGSViewer</string>' \
		'<key>CFBundlePackageType</key><string>APPL</string>' \
		'<key>CFBundleShortVersionString</key><string>3.8.0</string>' \
		'<key>CFBundleVersion</key><string>3801</string>' \
		'<key>CFBundleIconFile</key><string>AppIcon</string>' \
		'<key>CFBundleDocumentTypes</key><array><dict>' \
		'<key>CFBundleTypeName</key><string>Gaussian PLY</string>' \
		'<key>CFBundleTypeExtensions</key><array><string>ply</string></array>' \
		'<key>CFBundleTypeRole</key><string>Viewer</string><key>LSHandlerRank</key><string>Alternate</string>' \
		'</dict><dict><key>CFBundleTypeName</key><string>Video</string>' \
		'<key>LSItemContentTypes</key><array><string>public.movie</string></array>' \
		'<key>CFBundleTypeRole</key><string>Viewer</string><key>LSHandlerRank</key><string>Alternate</string>' \
		'</dict></array>' \
		'<key>LSMinimumSystemVersion</key><string>$(MACOS_MIN)</string>' \
		'<key>NSHighResolutionCapable</key><true/>' \
		'</dict></plist>' > $(APP_BUNDLE)/Contents/Info.plist

test: $(TEST_BIN)
	./$(TEST_BIN)

ios:
	./scripts/build_ios_framework.sh
	$(IOS_SWIFTC) -typecheck -target arm64-apple-ios$(IOS_MIN) \
		-sdk "$$(xcrun -sdk iphoneos --show-sdk-path)" \
		-import-objc-header Apps/iOSApp/BridgingHeader.h \
		Apps/Shared/*.swift Apps/iOSApp/*.swift

else

CXX      := g++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -ICore -IShaders
TEST_BIN := $(BUILD_DIR)/instantgs-parity-test

all: $(TEST_BIN)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(TEST_BIN): Tests/test_fp64_parity.mm Core/PlyExporter.cpp Core/InstantGSMath.hpp Core/OfficialDensity.hpp Core/PlyExporter.hpp Shaders/CommonTypes.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -x c++ Tests/test_fp64_parity.mm Core/PlyExporter.cpp -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

app:
	@echo "InstantGSViewer.app requires macOS 14+ (arm64)."

ios:
	@echo "iOS XCFramework build requires macOS with Xcode iphoneos SDK."

endif

clean:
	rm -rf build build-ios

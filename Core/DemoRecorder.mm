// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#include "DemoRecorder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#if defined(__APPLE__)
#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreText/CoreText.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#endif

namespace igs {

struct DemoRecorder::Impl {
    uint32_t width = 1280u;
    uint32_t height = 720u;
    int fps = 60;
    uint32_t frames_written = 0u;
    float center[3] = {0.0f, 0.0f, 0.0f};
    float orbit_radius = 3.0f;
    float orbit_elevation = 0.5f;
    IGSCameraParams template_cam{};

#if defined(__APPLE__)
    AVAssetWriter* writer = nil;
    AVAssetWriterInput* video_input = nil;
    AVAssetWriterInputPixelBufferAdaptor* adaptor = nil;
#endif
};

DemoRecorder::DemoRecorder() : impl_(std::make_unique<Impl>()) {}
DemoRecorder::~DemoRecorder() { finish(nullptr); }

uint32_t DemoRecorder::width() const { return impl_->width; }
uint32_t DemoRecorder::height() const { return impl_->height; }
uint32_t DemoRecorder::frame_count() const { return impl_->frames_written; }

bool DemoRecorder::start(
    const std::string& output_mp4_path,
    uint32_t width,
    uint32_t height,
    int fps,
    const std::vector<IGSCameraParams>& orbit_anchor_cameras,
    const float scene_center[3],
    std::string* out_error)
{
    // H.264 / HEVC encoders require even dimensions
    impl_->width = (width + 1u) & ~1u;
    impl_->height = (height + 1u) & ~1u;
    impl_->fps = std::max(1, fps);
    impl_->frames_written = 0u;
    impl_->center[0] = scene_center[0];
    impl_->center[1] = scene_center[1];
    impl_->center[2] = scene_center[2];

    if (!orbit_anchor_cameras.empty()) {
        const IGSCameraParams& c0 = orbit_anchor_cameras[0];
        impl_->template_cam = c0;
        float sx = float(impl_->width) / float(std::max(1u, c0.width));
        float sy = float(impl_->height) / float(std::max(1u, c0.height));
        impl_->template_cam.width = impl_->width;
        impl_->template_cam.height = impl_->height;
        impl_->template_cam.fx = c0.fx * sx;
        impl_->template_cam.fy = c0.fy * sy;
        impl_->template_cam.cx = (c0.cx + 0.5f) * sx - 0.5f;
        impl_->template_cam.cy = (c0.cy + 0.5f) * sy - 0.5f;
        impl_->template_cam.tiles_x = (impl_->width + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
        impl_->template_cam.tiles_y = (impl_->height + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;

        double r_sum = 0.0;
        double y_sum = 0.0;
        for (const auto& cam : orbit_anchor_cameras) {
            double dx = cam.cam_x - scene_center[0];
            double dy = cam.cam_y - scene_center[1];
            double dz = cam.cam_z - scene_center[2];
            r_sum += std::sqrt(dx * dx + dz * dz);
            y_sum += dy;
        }
        impl_->orbit_radius = float(std::max(0.5, r_sum / double(orbit_anchor_cameras.size())));
        impl_->orbit_elevation = float(y_sum / double(orbit_anchor_cameras.size()));
    }

#if defined(__APPLE__)
    NSString* ns_path = [NSString stringWithUTF8String:output_mp4_path.c_str()];
    [[NSFileManager defaultManager] removeItemAtPath:ns_path error:nil];
    NSURL* url = [NSURL fileURLWithPath:ns_path];

    NSError* err = nil;
    impl_->writer = [[AVAssetWriter alloc] initWithURL:url fileType:AVFileTypeMPEG4 error:&err];
    if (!impl_->writer || err != nil) {
        if (out_error) *out_error = "Failed to initialize AVAssetWriter for MP4 output";
        return false;
    }

    NSDictionary* compression = @{
        AVVideoAverageBitRateKey : @(int(impl_->width * impl_->height * 10)),
        AVVideoExpectedSourceFrameRateKey : @(impl_->fps)
    };
    NSDictionary* video_settings = @{
        AVVideoCodecKey : AVVideoCodecTypeH264,
        AVVideoWidthKey : @(impl_->width),
        AVVideoHeightKey : @(impl_->height),
        AVVideoCompressionPropertiesKey : compression
    };

    impl_->video_input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                            outputSettings:video_settings];
    impl_->video_input.expectsMediaDataInRealTime = NO;

    NSDictionary* pix_attrs = @{
        (NSString*)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
        (NSString*)kCVPixelBufferWidthKey : @(impl_->width),
        (NSString*)kCVPixelBufferHeightKey : @(impl_->height),
        (NSString*)kCVPixelBufferCGImageCompatibilityKey : @YES,
        (NSString*)kCVPixelBufferCGBitmapContextCompatibilityKey : @YES
    };
    impl_->adaptor = [AVAssetWriterInputPixelBufferAdaptor
        assetWriterInputPixelBufferAdaptorWithAssetWriterInput:impl_->video_input
                                   sourcePixelBufferAttributes:pix_attrs];

    if (![impl_->writer canAddInput:impl_->video_input]) {
        if (out_error) *out_error = "AVAssetWriter unable to attach H.264 video input";
        return false;
    }
    [impl_->writer addInput:impl_->video_input];
    if (![impl_->writer startWriting]) {
        if (out_error) *out_error = "AVAssetWriter startWriting failed";
        return false;
    }
    [impl_->writer startSessionAtSourceTime:kCMTimeZero];
    return true;
#else
    (void)output_mp4_path;
    if (out_error) *out_error = "AVAssetWriter MP4 recording requires macOS or iOS";
    return false;
#endif
}

IGSCameraParams DemoRecorder::orbit_camera_for_frame(uint32_t frame_index) const {
    IGSCameraParams cam = impl_->template_cam;
    const float angle = float(frame_index) * (2.0f * 3.1415926535f / float(std::max(1, impl_->fps * 6)));

    const float eye_x = impl_->center[0] + impl_->orbit_radius * std::cos(angle);
    const float eye_y = impl_->center[1] + impl_->orbit_elevation + 0.12f * impl_->orbit_radius * std::sin(2.0f * angle);
    const float eye_z = impl_->center[2] + impl_->orbit_radius * std::sin(angle);

    // Look-at camera matrix (COLMAP convention: +Z forward toward target, +Y down, +X right)
    float fx = impl_->center[0] - eye_x;
    float fy = impl_->center[1] - eye_y;
    float fz = impl_->center[2] - eye_z;
    float fn = std::sqrt(std::max(1e-12f, fx * fx + fy * fy + fz * fz));
    fx /= fn; fy /= fn; fz /= fn;

    // World up = (0, -1, 0) in COLMAP Y-down convention -> right = normalize(forward x up_world_neg)
    float up_x = 0.0f, up_y = -1.0f, up_z = 0.0f;
    float rx = fy * up_z - fz * up_y;
    float ry = fz * up_x - fx * up_z;
    float rz = fx * up_y - fy * up_x;
    float rn = std::sqrt(std::max(1e-12f, rx * rx + ry * ry + rz * rz));
    rx /= rn; ry /= rn; rz /= rn;

    // Camera +Y down = forward x right
    float dx = fy * rz - fz * ry;
    float dy = fz * rx - fx * rz;
    float dz = fx * ry - fy * rx;

    cam.r00 = rx; cam.r01 = ry; cam.r02 = rz;
    cam.r10 = dx; cam.r11 = dy; cam.r12 = dz;
    cam.r20 = fx; cam.r21 = fy; cam.r22 = fz;

    cam.cam_x = eye_x;
    cam.cam_y = eye_y;
    cam.cam_z = eye_z;

    cam.tx = -(cam.r00 * eye_x + cam.r01 * eye_y + cam.r02 * eye_z);
    cam.ty = -(cam.r10 * eye_x + cam.r11 * eye_y + cam.r12 * eye_z);
    cam.tz = -(cam.r20 * eye_x + cam.r21 * eye_y + cam.r22 * eye_z);
    return cam;
}

bool DemoRecorder::append_frame_rgba8(
    const uint8_t* rgba8_pixels,
    const DemoHUDStats& hud,
    std::string* out_error)
{
#if defined(__APPLE__)
    if (!impl_->writer || !impl_->adaptor.pixelBufferPool) {
        if (out_error) *out_error = "DemoRecorder is not active";
        return false;
    }

    while (!impl_->video_input.readyForMoreMediaData) {
        [NSThread sleepForTimeInterval:0.001];
    }

    CVPixelBufferRef px_buf = nullptr;
    CVReturn cv_rc = CVPixelBufferPoolCreatePixelBuffer(
        kCFAllocatorDefault, impl_->adaptor.pixelBufferPool, &px_buf);
    if (cv_rc != kCVReturnSuccess || !px_buf) {
        if (out_error) *out_error = "Failed to allocate CVPixelBuffer from pool";
        return false;
    }

    CVPixelBufferLockBaseAddress(px_buf, 0);
    uint8_t* dst_base = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(px_buf));
    size_t dst_bpr = CVPixelBufferGetBytesPerRow(px_buf);

    // Copy RGBA8 -> BGRA8 into CVPixelBuffer
    for (uint32_t y = 0; y < impl_->height; ++y) {
        const uint8_t* src_row = rgba8_pixels + size_t(y) * impl_->width * 4u;
        uint8_t* dst_row = dst_base + size_t(y) * dst_bpr;
        for (uint32_t x = 0; x < impl_->width; ++x) {
            dst_row[x * 4u + 0u] = src_row[x * 4u + 2u]; // B
            dst_row[x * 4u + 1u] = src_row[x * 4u + 1u]; // G
            dst_row[x * 4u + 2u] = src_row[x * 4u + 0u]; // R
            dst_row[x * 4u + 3u] = 255u;                 // A
        }
    }

    // Draw crisp CoreGraphics + CoreText HUD overlay in top-left corner
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        dst_base,
        impl_->width,
        impl_->height,
        8,
        dst_bpr,
        cs,
        CGBitmapInfo(uint32_t(kCGImageAlphaPremultipliedFirst) | uint32_t(kCGBitmapByteOrder32Little)));
    CGColorSpaceRelease(cs);

    if (ctx) {
        const CGFloat panel_x = 24.0;
        const CGFloat panel_y = CGFloat(impl_->height) - 132.0;
        const CGFloat panel_w = hud.split_active ? 500.0 : 430.0;
        const CGFloat panel_h = 108.0;

        CGContextSaveGState(ctx);
        CGRect pill = CGRectMake(panel_x, panel_y, panel_w, panel_h);
        CGPathRef rounded = CGPathCreateWithRoundedRect(pill, 14.0, 14.0, nullptr);
        CGContextAddPath(ctx, rounded);
        CGContextSetRGBFillColor(ctx, 0.06, 0.08, 0.12, 0.78);
        CGContextFillPath(ctx);
        CGContextAddPath(ctx, rounded);
        CGContextSetRGBStrokeColor(ctx, 0.35, 0.78, 1.0, 0.45);
        CGContextSetLineWidth(ctx, 1.5);
        CGContextStrokePath(ctx);
        CGPathRelease(rounded);

        auto draw_line = [&](const char* text, CGFloat x, CGFloat y, CGFloat font_sz, CGFloat r, CGFloat g, CGFloat b) {
            NSString* str = [NSString stringWithUTF8String:text];
            CTFontRef font = CTFontCreateWithName(CFSTR("Menlo-Bold"), font_sz, nullptr);
            CGFloat comps[4] = {r, g, b, 1.0};
            CGColorSpaceRef rgb_cs = CGColorSpaceCreateDeviceRGB();
            CGColorRef col = CGColorCreate(rgb_cs, comps);
            CGColorSpaceRelease(rgb_cs);

            NSDictionary* attrs = @{
                (id)kCTFontAttributeName : (__bridge id)font,
                (id)kCTForegroundColorAttributeName : (__bridge id)col
            };
            NSAttributedString* attr_str = [[NSAttributedString alloc] initWithString:str attributes:attrs];
            CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)attr_str);
            CGContextSetTextPosition(ctx, x, y);
            CTLineDraw(line, ctx);

            CFRelease(line);
            CGColorRelease(col);
            CFRelease(font);
        };

        char line1[160];
        std::snprintf(line1, sizeof(line1), "InstantGS-Metal v3.7  |  %.2f s (%.2f ms/step)",
                      hud.elapsed_seconds, hud.ms_per_step);
        draw_line(line1, panel_x + 18.0, panel_y + 74.0, 17.0, 0.35, 0.92, 0.68);

        char line2[192];
        char line3[192];
        if (hud.split_active && hud.top_psnr_db > 0.0f && hud.bot_psnr_db > 0.0f) {
            std::snprintf(line2, sizeof(line2),
                          "TOP: %.2f dB (%.1fK)  |  BOT: %.2f dB (%+.2f dB, %.1fK)",
                          hud.top_psnr_db, double(hud.top_splats) / 1000.0,
                          hud.bot_psnr_db, hud.bot_psnr_db - hud.top_psnr_db,
                          double(hud.active_splats) / 1000.0);
            std::snprintf(line3, sizeof(line3), "Iter %u/%u  |  %s  |  %.0f FPS",
                          hud.iteration, hud.total_iters,
                          hud.backend_label.c_str(), hud.render_fps);
        } else if (hud.split_active) {
            std::snprintf(line2, sizeof(line2), "TOP: %s (%.1fK)  |  BOT: Iter %u/%u (%.1fK)",
                          hud.top_label.c_str(), double(hud.top_splats) / 1000.0,
                          hud.iteration, hud.total_iters, double(hud.active_splats) / 1000.0);
            std::snprintf(line3, sizeof(line3), "Backend: %s  |  %.0f FPS",
                          hud.backend_label.c_str(), hud.render_fps);
        } else {
            std::snprintf(line2, sizeof(line2), "Iter %u/%u  |  %.1fK splats",
                          hud.iteration, hud.total_iters, double(hud.active_splats) / 1000.0);
            std::snprintf(line3, sizeof(line3), "Backend: %s  |  %.0f FPS",
                          hud.backend_label.c_str(), hud.render_fps);
        }
        draw_line(line2, panel_x + 18.0, panel_y + 44.0, 14.0, 0.95, 0.97, 1.00);
        draw_line(line3, panel_x + 18.0, panel_y + 18.0, 14.0, 0.72, 0.80, 0.92);

        CGContextRestoreGState(ctx);
        CGContextRelease(ctx);
    }

    CVPixelBufferUnlockBaseAddress(px_buf, 0);

    CMTime pts = CMTimeMake(int64_t(impl_->frames_written), impl_->fps);
    BOOL ok = [impl_->adaptor appendPixelBuffer:px_buf withPresentationTime:pts];
    CVPixelBufferRelease(px_buf);
    if (!ok) {
        if (out_error) *out_error = "AVAssetWriterInputPixelBufferAdaptor append failed";
        return false;
    }

    impl_->frames_written += 1u;
    return true;
#else
    (void)rgba8_pixels;
    (void)hud;
    if (out_error) *out_error = "DemoRecorder unavailable on non-Apple OS";
    return false;
#endif
}

bool DemoRecorder::finish(std::string* out_error) {
#if defined(__APPLE__)
    if (!impl_->writer) return true;
    if (impl_->writer.status == AVAssetWriterStatusWriting) {
        [impl_->video_input markAsFinished];
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [impl_->writer finishWritingWithCompletionHandler:^{
            dispatch_semaphore_signal(sem);
        }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    }
    bool ok = (impl_->writer.status == AVAssetWriterStatusCompleted);
    if (!ok && out_error) {
        *out_error = "AVAssetWriter failed finalizing MP4";
    }
    impl_->adaptor = nil;
    impl_->video_input = nil;
    impl_->writer = nil;
    return ok;
#else
    (void)out_error;
    return true;
#endif
}

} // namespace igs

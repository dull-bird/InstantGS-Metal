// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#include "InstantGSEngine.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

namespace fs = std::filesystem;

namespace {

void print_usage(const char* prog) {
    std::cout
        << "InstantGS-Metal — Native 3D Gaussian Splatting on Apple Silicon (Apache-2.0)\n"
        << "Usage: " << prog << " --scene <colmap_dir> [options]\n\n"
        << "Options:\n"
        << "  --scene <dir>                 Path to COLMAP scene root (sparse/0 + images)\n"
        << "  --output <dir>                Output directory (default: ./output_instantgs)\n"
        << "  --preset <fast|default|quality> Training preset (default: default)\n"
        << "  --iterations <int>            Override total optimization steps\n"
        << "  --backend <matrix|butterfly|atomic>\n"
        << "                                Backward kernel: hardware simdgroup_matrix (matrix),\n"
        << "                                simd_shuffle_xor butterfly (butterfly), or baseline (atomic)\n"
        << "  --loss-mode <standard|edge_aware>\n"
        << "                                Official 3x3 fused L1+D-SSIM+L2 or legacy 11x11 edge-aware loss\n"
        << "  --lambda-dssim <float>        Override D-SSIM loss weight (lambda_l1 = 1 - lambda_dssim)\n"
        << "  --lambda-l2 <float>           Override L2 loss weight\n"
        << "  --compact-box-mult <float>    Ellipse tile-walk compactness multiplier (default: 1.0, quality: 0.7)\n"
        << "  --no-sample-bbox-faces        Disable 6-face bounding-box grid initialization\n"
        << "  --active-tiles-ratio <float>  Legacy active tile ratio parameter (default: 1.0)\n"
        << "  --bg <black|white|random|alternating>\n"
        << "                                Dynamic training background mode (default: black)\n"
        << "  --max-gaussians <int>         Bounded static UMA Gaussian pool capacity\n"
        << "  --eval                        Hold out every 8th sorted image and report PSNR & SSIM\n"
        << "  --compare-split               Auto-capture early comparison snapshot & enable Top/Bottom split outputs\n"
        << "  --split-snapshot-step <int>   Iteration at which to freeze Top comparison snapshot (default: auto)\n"
        << "  --render-holdout <out.png>    Save the first held-out rendered view as PNG\n"
        << "  --render-split <out.png>      Save Top/Bottom Split-Screen comparison of first held-out view as PNG\n"
        << "  --metrics-json <out.json>     Write training, evaluation, and render-throughput JSON\n"
        << "  --bench-ab <report.json>      Run hardware GPU-timestamp A/B/C kernel benchmark & write JSON\n"
        << "  --record-demo <out.mp4>       Record live H.264 orbit video with CoreGraphics HUD overlay\n"
        << "  --export-ply <out.ply>        Export trained model to standard 3DGS .ply\n"
        << "  --export-splat <out.splat>    Export trained model to compact 32-byte .splat\n"
        << "  --no-export                   Disable the default point_cloud.ply export\n"
        << "  --help                        Show this help message\n";
}

std::string json_escape(const std::string& value) {
    std::string out;
    for (char c : value) {
        if (c == '\\' || c == '"') out.push_back('\\');
        if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

void draw_split_hud_labels_rgba8(
    std::vector<uint8_t>& rgba,
    uint32_t width,
    uint32_t height,
    const IGSComparisonStatsC& cst,
    const IGSEngineStatsC& st,
    float holdout_psnr,
    bool has_eval_psnr)
{
    @autoreleasepool {
        if (width < 120u || height < 120u || rgba.size() != size_t(width) * height * 4u) return;

        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = CGBitmapContextCreate(
            rgba.data(), width, height, 8, size_t(width) * 4u, cs,
            CGBitmapInfo(uint32_t(kCGImageAlphaPremultipliedLast) | uint32_t(kCGBitmapByteOrder32Big)));
        CGColorSpaceRelease(cs);
        if (!ctx) return;

        const uint32_t split_y = std::clamp<uint32_t>(height / 2u, 16u, height - 16u);
        const CGFloat font_sz = std::clamp(CGFloat(width) * 0.0155, CGFloat(13.0), CGFloat(18.0));
        const CGFloat pill_h  = font_sz + 16.0;
        const CGFloat pad_x   = 14.0;
        const CGFloat margin_x = 14.0;

        auto draw_pill = [&](const char* text, CGFloat cg_y_bottom, CGFloat tr, CGFloat tg, CGFloat tb, CGFloat sr, CGFloat sg, CGFloat sb) {
            NSString* str = [NSString stringWithUTF8String:text];
            CTFontRef font = CTFontCreateWithName(CFSTR("Menlo-Bold"), font_sz, nullptr);
            CGFloat comps[4] = {tr, tg, tb, 1.0};
            CGColorSpaceRef rgb_cs = CGColorSpaceCreateDeviceRGB();
            CGColorRef col = CGColorCreate(rgb_cs, comps);
            CGColorSpaceRelease(rgb_cs);

            NSDictionary* attrs = @{
                (id)kCTFontAttributeName : (__bridge id)font,
                (id)kCTForegroundColorAttributeName : (__bridge id)col
            };
            NSAttributedString* attr_str = [[NSAttributedString alloc] initWithString:str attributes:attrs];
            CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)attr_str);
            double text_w = CTLineGetTypographicBounds(line, nullptr, nullptr, nullptr);
            CGFloat pill_w = std::min(CGFloat(width) - 2.0 * margin_x, CGFloat(text_w) + 2.0 * pad_x);

            CGRect pill = CGRectMake(margin_x, cg_y_bottom, pill_w, pill_h);
            CGPathRef rounded = CGPathCreateWithRoundedRect(pill, 8.0, 8.0, nullptr);
            CGContextAddPath(ctx, rounded);
            CGContextSetRGBFillColor(ctx, 0.05, 0.07, 0.11, 0.80);
            CGContextFillPath(ctx);
            CGContextAddPath(ctx, rounded);
            CGContextSetRGBStrokeColor(ctx, sr, sg, sb, 0.65);
            CGContextSetLineWidth(ctx, 1.25);
            CGContextStrokePath(ctx);
            CGPathRelease(rounded);

            CGContextSetTextPosition(ctx, margin_x + pad_x, cg_y_bottom + 9.0);
            CTLineDraw(line, ctx);

            CFRelease(line);
            CGColorRelease(col);
            CFRelease(font);
        };

        char top_text[224];
        if (cst.psnr_db > 0.0f) {
            std::snprintf(top_text, sizeof(top_text),
                          "TOP: Coarse Preview (Step %u | %.1fs | %.2f dB | %.1fK splats)",
                          cst.iteration, cst.train_sec, cst.psnr_db, double(cst.splats) / 1000.0);
        } else {
            std::snprintf(top_text, sizeof(top_text),
                          "TOP: Coarse Preview (Step %u | %.1fs | %.1fK splats)",
                          cst.iteration, cst.train_sec, double(cst.splats) / 1000.0);
        }

        char bot_text[224];
        if (has_eval_psnr && cst.psnr_db > 0.0f) {
            std::snprintf(bot_text, sizeof(bot_text),
                          "BOTTOM: InstantGS-Metal v3.9 (Step %u | %.1fs | %.2f dB [%+.2f dB] | %.1fK splats)",
                          st.current_iteration, st.elapsed_train_sec, holdout_psnr,
                          holdout_psnr - cst.psnr_db, double(st.active_gaussians) / 1000.0);
        } else if (has_eval_psnr) {
            std::snprintf(bot_text, sizeof(bot_text),
                          "BOTTOM: InstantGS-Metal v3.9 (Step %u | %.1fs | %.2f dB | %.1fK splats)",
                          st.current_iteration, st.elapsed_train_sec, holdout_psnr,
                          double(st.active_gaussians) / 1000.0);
        } else {
            std::snprintf(bot_text, sizeof(bot_text),
                          "BOTTOM: InstantGS-Metal v3.9 (Step %u | %.1fs | %.1fK splats)",
                          st.current_iteration, st.elapsed_train_sec,
                          double(st.active_gaussians) / 1000.0);
        }

        // CoreGraphics uses bottom-up Y inside CGBitmapContext over a top-down RGBA8 image buffer.
        const CGFloat top_pill_y = CGFloat(height) - 14.0 - pill_h;
        const CGFloat bot_pill_y = CGFloat(height - split_y) - 14.0 - pill_h;
        draw_pill(top_text, top_pill_y, 0.96, 0.80, 0.45, 0.96, 0.72, 0.30);
        draw_pill(bot_text, bot_pill_y, 0.38, 0.94, 0.70, 0.32, 0.86, 0.98);

        CGContextRelease(ctx);
    }
}

bool write_png_rgba8(
    const std::string& path,
    uint32_t width,
    uint32_t height,
    const std::vector<uint8_t>& rgba,
    std::string& out_error)
{
    @autoreleasepool {
        const size_t byte_count = size_t(width) * height * 4u;
        if (rgba.size() != byte_count) {
            out_error = "RGBA buffer size does not match PNG dimensions";
            return false;
        }
        void* pixels = std::malloc(byte_count);
        if (!pixels) {
            out_error = "Unable to allocate PNG pixel storage";
            return false;
        }
        std::memcpy(pixels, rgba.data(), byte_count);

        CGDataProviderRef provider = CGDataProviderCreateWithData(
            nullptr, pixels, byte_count, [](void* info, const void* data, size_t) {
                (void)info;
                std::free(const_cast<void*>(data));
            });
        CGColorSpaceRef color_space = CGColorSpaceCreateDeviceRGB();
        CGImageRef image = provider ? CGImageCreate(
            width, height, 8, 32, size_t(width) * 4u, color_space,
            CGBitmapInfo(uint32_t(kCGImageAlphaPremultipliedLast) | uint32_t(kCGBitmapByteOrder32Big)),
            provider, nullptr, false, kCGRenderingIntentDefault) : nullptr;
        CFURLRef url = CFURLCreateFromFileSystemRepresentation(
            nullptr, reinterpret_cast<const UInt8*>(path.c_str()), CFIndex(path.size()), false);
        CGImageDestinationRef destination = url ? CGImageDestinationCreateWithURL(
            url, CFSTR("public.png"), 1, nullptr) : nullptr;

        bool ok = image && destination;
        if (ok) {
            CGImageDestinationAddImage(destination, image, nullptr);
            ok = CGImageDestinationFinalize(destination);
        }
        if (!ok) out_error = "ImageIO failed to write PNG: " + path;

        if (destination) CFRelease(destination);
        if (url) CFRelease(url);
        if (image) CGImageRelease(image);
        if (color_space) CGColorSpaceRelease(color_space);
        if (provider) CGDataProviderRelease(provider);
        return ok;
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc <= 1) {
        print_usage(argv[0]);
        return 1;
    }

    std::string scene_dir;
    std::string output_dir = "./output_instantgs";
    std::string bench_ab_json;
    std::string record_demo_mp4;
    std::string render_holdout_png;
    std::string render_split_png;
    std::string metrics_json;
    std::string export_ply_path;
    std::string export_splat_path;

    igs::TrainingPreset preset = igs::TrainingPreset::Default;
    bool has_iter_override  = false;
    uint32_t iter_override  = 1500u;
    bool has_maxg_override  = false;
    uint32_t maxg_override  = 500000u;
    bool has_ratio_override = false;
    float ratio_override    = 1.0f;
    bool has_dssim_ov       = false;
    float dssim_ov          = 0.2f;
    bool has_l2_ov          = false;
    float l2_ov             = 6.0f;
    bool has_cbm_ov         = false;
    float cbm_ov            = 1.0f;
    bool no_bbox_faces      = false;
    bool has_backend_ov     = false;
    IGSBackwardBackend backend_ov = IGS_BACKEND_SIMD_BUTTERFLY;
    bool has_loss_ov        = false;
    IGSLossMode loss_ov     = IGS_LOSS_STANDARD;
    bool has_bg_ov          = false;
    IGSBackgroundMode bg_ov = IGS_BG_BLACK;
    bool eval_split         = false;
    bool compare_split      = false;
    uint32_t split_snapshot_step = 0u;
    bool export_default_ply = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value after " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--scene") {
            scene_dir = next_val("--scene");
        } else if (arg == "--output") {
            output_dir = next_val("--output");
        } else if (arg == "--preset") {
            std::string v = next_val("--preset");
            if (v == "fast") preset = igs::TrainingPreset::Fast;
            else if (v == "default") preset = igs::TrainingPreset::Default;
            else if (v == "quality") preset = igs::TrainingPreset::Quality;
            else {
                std::cerr << "Unknown --preset: " << v << "\n";
                return 2;
            }
        } else if (arg == "--iterations") {
            has_iter_override = true;
            iter_override = uint32_t(std::stoul(next_val("--iterations")));
        } else if (arg == "--backend") {
            has_backend_ov = true;
            std::string v = next_val("--backend");
            if (v == "matrix") backend_ov = IGS_BACKEND_SIMDGROUP_MATRIX;
            else if (v == "butterfly") backend_ov = IGS_BACKEND_SIMD_BUTTERFLY;
            else if (v == "atomic") backend_ov = IGS_BACKEND_NAIVE_ATOMIC;
            else {
                std::cerr << "Unknown --backend: " << v << "\n";
                return 2;
            }
        } else if (arg == "--loss-mode") {
            has_loss_ov = true;
            std::string v = next_val("--loss-mode");
            if (v == "standard") loss_ov = IGS_LOSS_STANDARD;
            else if (v == "edge_aware") loss_ov = IGS_LOSS_EDGE_AWARE;
            else {
                std::cerr << "Unknown --loss-mode: " << v << "\n";
                return 2;
            }
        } else if (arg == "--active-tiles-ratio") {
            has_ratio_override = true;
            ratio_override = std::stof(next_val("--active-tiles-ratio"));
        } else if (arg == "--lambda-dssim") {
            has_dssim_ov = true;
            dssim_ov = std::stof(next_val("--lambda-dssim"));
        } else if (arg == "--lambda-l2") {
            has_l2_ov = true;
            l2_ov = std::stof(next_val("--lambda-l2"));
        } else if (arg == "--compact-box-mult") {
            has_cbm_ov = true;
            cbm_ov = std::stof(next_val("--compact-box-mult"));
        } else if (arg == "--no-sample-bbox-faces") {
            no_bbox_faces = true;
        } else if (arg == "--bg") {
            has_bg_ov = true;
            std::string v = next_val("--bg");
            if (v == "black") bg_ov = IGS_BG_BLACK;
            else if (v == "white") bg_ov = IGS_BG_WHITE;
            else if (v == "random") bg_ov = IGS_BG_RANDOM;
            else if (v == "alternating") bg_ov = IGS_BG_ALTERNATING;
            else {
                std::cerr << "Unknown --bg: " << v << "\n";
                return 2;
            }
        } else if (arg == "--max-gaussians") {
            has_maxg_override = true;
            maxg_override = uint32_t(std::stoul(next_val("--max-gaussians")));
        } else if (arg == "--eval") {
            eval_split = true;
        } else if (arg == "--compare-split") {
            compare_split = true;
        } else if (arg == "--split-snapshot-step") {
            compare_split = true;
            split_snapshot_step = uint32_t(std::stoul(next_val("--split-snapshot-step")));
        } else if (arg == "--render-holdout") {
            render_holdout_png = next_val("--render-holdout");
        } else if (arg == "--render-split") {
            compare_split = true;
            render_split_png = next_val("--render-split");
        } else if (arg == "--metrics-json") {
            metrics_json = next_val("--metrics-json");
        } else if (arg == "--bench-ab") {
            bench_ab_json = next_val("--bench-ab");
        } else if (arg == "--record-demo") {
            record_demo_mp4 = next_val("--record-demo");
        } else if (arg == "--export-ply") {
            export_ply_path = next_val("--export-ply");
        } else if (arg == "--export-splat") {
            export_splat_path = next_val("--export-splat");
        } else if (arg == "--no-export") {
            export_default_ply = false;
        } else {
            std::cerr << "Unrecognized flag: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (scene_dir.empty()) {
        std::cerr << "Error: --scene <colmap_dir> is required.\n";
        return 2;
    }

    igs::EngineConfig cfg = igs::make_preset_config(preset);
    if (has_iter_override)  cfg.total_iterations   = iter_override;
    if (has_maxg_override)  cfg.max_gaussians      = maxg_override;
    if (has_ratio_override) cfg.active_tiles_ratio = ratio_override;
    if (has_dssim_ov)       { cfg.lambda_dssim = dssim_ov; cfg.has_lambda_dssim = true; }
    if (has_l2_ov)          { cfg.lambda_l2 = l2_ov; cfg.has_lambda_l2 = true; }
    if (has_cbm_ov)         { cfg.compact_box_mult = cbm_ov; cfg.has_compact_box = true; }
    if (no_bbox_faces)      cfg.sample_bbox_faces  = false;
    if (has_backend_ov)     cfg.backend            = backend_ov;
    if (has_loss_ov)        cfg.loss_mode          = loss_ov;
    if (has_bg_ov)          cfg.bg_mode            = bg_ov;
    cfg.eval_split = eval_split;
    cfg.compare_split = compare_split;
    cfg.split_snapshot_step = split_snapshot_step;

    fs::create_directories(output_dir);
    if (export_default_ply && export_ply_path.empty() && bench_ab_json.empty()) {
        export_ply_path = (fs::path(output_dir) / "point_cloud.ply").string();
    }

    igs::InstantGSEngine engine;
    if (!engine.initialize(cfg)) {
        std::cerr << "[InstantGS-Metal] Init failed: " << engine.last_error() << "\n";
        return 1;
    }

    std::cout << "[InstantGS-Metal] Device: " << engine.device_name() << "\n"
              << "[InstantGS-Metal] Loading COLMAP scene: " << scene_dir << " ...\n";
    if (!engine.load_colmap_scene(scene_dir)) {
        std::cerr << "[InstantGS-Metal] Scene load failed: " << engine.last_error() << "\n";
        return 1;
    }

    IGSEngineStatsC st0 = engine.get_stats();
    std::cout << "[InstantGS-Metal] Loaded " << st0.train_views << " train views, "
              << st0.eval_views << " holdout views, "
              << st0.active_gaussians << " initial Gaussians (extent="
              << std::fixed << std::setprecision(2) << st0.scene_extent << ")\n";

    if (!bench_ab_json.empty()) {
        std::cout << "[InstantGS-Metal] Running A/B/C Metal 3.1 backward kernel benchmark -> "
                  << bench_ab_json << " ...\n";
        if (!engine.run_ab_benchmark_json(bench_ab_json)) {
            std::cerr << "[InstantGS-Metal] Benchmark failed: " << engine.last_error() << "\n";
            return 1;
        }
        std::cout << "[InstantGS-Metal] Benchmark report written: " << bench_ab_json << "\n";
    }

    std::cout << "[InstantGS-Metal] Training for " << cfg.total_iterations << " iterations ...\n";
    if (!engine.train_to_completion(record_demo_mp4)) {
        std::cerr << "[InstantGS-Metal] Training failed: " << engine.last_error() << "\n";
        return 1;
    }

    IGSEngineStatsC st = engine.get_stats();
    std::cout << std::fixed << std::setprecision(3)
              << "[InstantGS-Metal] Structure tensor time: " << engine.structure_tensor_time_sec() << " s\n"
              << "[InstantGS-Metal] Training complete in " << st.elapsed_train_sec << " s ("
              << std::setprecision(2) << st.ms_per_step << " ms/step) | "
              << "Active splats: " << st.active_gaussians << " | "
              << "Final loss: " << std::setprecision(5) << st.last_loss << "\n";

    float holdout_psnr = 0.0f;
    float holdout_ssim = 0.0f;
    if (eval_split) {
        if (engine.evaluate_holdout(holdout_psnr, holdout_ssim)) {
            std::cout << std::fixed << std::setprecision(2)
                      << "[InstantGS-Metal] Holdout Eval (" << st.eval_views << " views): "
                      << "PSNR = " << holdout_psnr << " dB | SSIM = "
                      << std::setprecision(4) << holdout_ssim << "\n";
            if (engine.has_comparison_snapshot()) {
                IGSComparisonStatsC cst = engine.get_comparison_stats();
                float delta_psnr = holdout_psnr - cst.psnr_db;
                std::cout << std::fixed << std::setprecision(2)
                          << "[InstantGS-Metal] Top/Bottom Split Comparison [" << cst.label << " -> Final]: "
                          << cst.psnr_db << " -> " << holdout_psnr << " dB ("
                          << (delta_psnr >= 0.0f ? "+" : "") << delta_psnr << " dB) | SSIM "
                          << std::setprecision(4) << cst.ssim << " -> " << holdout_ssim << "\n";
            }
        }
    }

    if (!render_holdout_png.empty()) {
        std::vector<uint8_t> rgba;
        IGSCameraParams render_cam{};
        bool want_split_here = compare_split && render_split_png.empty();
        if (!engine.render_holdout_rgba8(0u, rgba, render_cam, want_split_here)) {
            std::cerr << "[InstantGS-Metal] Held-out render failed: " << engine.last_error() << "\n";
            return 1;
        }
        if (want_split_here && engine.has_comparison_snapshot()) {
            draw_split_hud_labels_rgba8(
                rgba, render_cam.width, render_cam.height,
                engine.get_comparison_stats(), engine.get_stats(),
                holdout_psnr, eval_split && holdout_psnr > 0.0f);
        }
        std::string png_error;
        if (!write_png_rgba8(render_holdout_png, render_cam.width, render_cam.height, rgba, png_error)) {
            std::cerr << "[InstantGS-Metal] " << png_error << "\n";
            return 1;
        }
        std::cout << "[InstantGS-Metal] Saved held-out PNG: " << render_holdout_png << "\n";
    }

    if (!render_split_png.empty()) {
        std::vector<uint8_t> rgba;
        IGSCameraParams render_cam{};
        if (!engine.render_holdout_rgba8(0u, rgba, render_cam, true)) {
            std::cerr << "[InstantGS-Metal] Split-screen render failed: " << engine.last_error() << "\n";
            return 1;
        }
        if (engine.has_comparison_snapshot()) {
            draw_split_hud_labels_rgba8(
                rgba, render_cam.width, render_cam.height,
                engine.get_comparison_stats(), engine.get_stats(),
                holdout_psnr, eval_split && holdout_psnr > 0.0f);
        }
        std::string png_error;
        if (!write_png_rgba8(render_split_png, render_cam.width, render_cam.height, rgba, png_error)) {
            std::cerr << "[InstantGS-Metal] " << png_error << "\n";
            return 1;
        }
        std::cout << "[InstantGS-Metal] Saved Top/Bottom Split-Screen PNG: " << render_split_png << "\n";
    }

    if (!metrics_json.empty()) {
        IGSCameraParams render_cam{};
        double render_fps = 0.0;
        uint32_t render_samples = 0u;
        if (engine.get_default_camera(render_cam)) {
            std::vector<uint8_t> rgba(size_t(render_cam.width) * render_cam.height * 4u);
            for (uint32_t i = 0; i < 3u; ++i) {
                engine.render_view_rgba8(render_cam, 0.0f, 0.0f, 0.0f, rgba.data());
            }
            render_samples = 30u;
            auto r0 = std::chrono::steady_clock::now();
            for (uint32_t i = 0; i < render_samples; ++i) {
                engine.render_view_rgba8(render_cam, 0.0f, 0.0f, 0.0f, rgba.data());
            }
            auto r1 = std::chrono::steady_clock::now();
            double seconds = std::chrono::duration<double>(r1 - r0).count();
            render_fps = seconds > 0.0 ? double(render_samples) / seconds : 0.0;
        }

        std::ofstream ofs(metrics_json);
        if (!ofs) {
            std::cerr << "[InstantGS-Metal] Unable to write metrics JSON: " << metrics_json << "\n";
            return 1;
        }
        IGSComparisonStatsC cst = engine.get_comparison_stats();
        const double steps_per_sec = st.elapsed_train_sec > 0.0f
            ? double(st.current_iteration) / double(st.elapsed_train_sec) : 0.0;
        const char* preset_str = (preset == igs::TrainingPreset::Fast) ? "fast"
            : ((preset == igs::TrainingPreset::Quality) ? "quality" : "default");
        ofs << std::fixed << std::setprecision(6)
            << "{\n"
            << "  \"scene\": \"" << json_escape(fs::path(scene_dir).filename().string()) << "\",\n"
            << "  \"preset\": \"" << preset_str << "\",\n"
            << "  \"device\": \"" << json_escape(engine.device_name()) << "\",\n"
            << "  \"structure_tensor_time_sec\": " << engine.structure_tensor_time_sec() << ",\n"
            << "  \"train_iterations\": " << st.current_iteration << ",\n"
            << "  \"train_seconds\": " << st.elapsed_train_sec << ",\n"
            << "  \"ms_per_step\": " << st.ms_per_step << ",\n"
            << "  \"steps_per_second\": " << steps_per_sec << ",\n"
            << "  \"final_gaussian_count\": " << st.active_gaussians << ",\n"
            << "  \"pool_watermark\": " << st.pool_watermark << ",\n"
            << "  \"train_views\": " << st.train_views << ",\n"
            << "  \"heldout_views\": " << st.eval_views << ",\n"
            << "  \"final_loss\": " << st.last_loss << ",\n"
            << "  \"heldout_psnr_db\": " << holdout_psnr << ",\n"
            << "  \"heldout_ssim\": " << holdout_ssim << ",\n"
            << "  \"has_comparison_snapshot\": " << (cst.has_snapshot ? "true" : "false") << ",\n"
            << "  \"snapshot_iteration\": " << cst.iteration << ",\n"
            << "  \"snapshot_psnr_db\": " << cst.psnr_db << ",\n"
            << "  \"snapshot_ssim\": " << cst.ssim << ",\n"
            << "  \"psnr_gain_db\": " << (cst.has_snapshot ? (holdout_psnr - cst.psnr_db) : 0.0f) << ",\n"
            << "  \"offscreen_render_fps\": " << render_fps << ",\n"
            << "  \"render_samples\": " << render_samples << ",\n"
            << "  \"render_width\": " << render_cam.width << ",\n"
            << "  \"render_height\": " << render_cam.height << "\n"
            << "}\n";
        if (!ofs.good()) {
            std::cerr << "[InstantGS-Metal] Failed while writing metrics JSON: " << metrics_json << "\n";
            return 1;
        }
    }

    if (!export_ply_path.empty()) {
        if (!engine.export_ply(export_ply_path)) {
            std::cerr << "[InstantGS-Metal] PLY export failed: " << engine.last_error() << "\n";
            return 1;
        }
        std::cout << "[InstantGS-Metal] Exported 3DGS PLY: " << export_ply_path << "\n";
    }

    if (!export_splat_path.empty()) {
        if (!engine.export_splat(export_splat_path)) {
            std::cerr << "[InstantGS-Metal] SPLAT export failed: " << engine.last_error() << "\n";
            return 1;
        }
        std::cout << "[InstantGS-Metal] Exported compact 32B .splat: " << export_splat_path << "\n";
    }

    return 0;
}

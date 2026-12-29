// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

import AppKit
import SwiftUI
import UniformTypeIdentifiers

@main
struct InstantGSViewerApp: App {
    var body: some Scene {
        WindowGroup("InstantGS-Metal v3.3 — 120Hz ProMotion Split-Screen Viewer & M6 Hyper") {
            MacViewerContentView()
                .frame(minWidth: 1180, minHeight: 760)
        }
    }
}

struct MacViewerContentView: View {
    @StateObject private var cameraController = ViewerCameraController()
    @State private var engineHandle: IGSEngineHandle? = nil
    @State private var isTrainingLive: Bool = false
    @State private var selectedBackend: UInt32 = 1
    @State private var selectedLossMode: UInt32 = 0
    @State private var activeTilesRatio: Double = 0.70
    @State private var splitMode: UInt32 = 1 // 0 = Full, 1 = Top/Bottom Split, 2 = Peek Top
    @State private var splitRatio: Double = 0.50
    @State private var autoSnapshotStep: UInt32 = 40
    @State private var didHandleCLIArgs: Bool = false
    @State private var stats: IGSEngineStatsC = IGSEngineStatsC()
    @State private var compStats: IGSComparisonStatsC = IGSComparisonStatsC()
    @State private var statusBanner: String = "Ready — Open a COLMAP scene or .ply pair for 120Hz Top/Bottom comparison."

    var body: some View {
        HSplitView {
            // Left Control & Telemetry Sidebar
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    HStack(alignment: .firstTextBaseline) {
                        Text("InstantGS-Metal")
                            .font(.system(size: 21, weight: .bold, design: .rounded))
                        Text("v3.3")
                            .font(.system(size: 12, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.cyan.opacity(0.22))
                            .clipShape(Capsule())
                    }
                    Text("Apple Silicon M6 Metal 3.1 + 120Hz Split Compare")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    Divider()

                    GroupBox("Scene & Model I/O") {
                        VStack(alignment: .leading, spacing: 8) {
                            Button("Open COLMAP Scene...") { openColmapFolder() }
                            HStack {
                                Button("Load Top .ply (A)") { openComparisonPlyFile() }
                                Button("Load Bot .ply (B)") { openPlyFile() }
                            }
                            HStack {
                                Button("Export .ply") { exportModel(asSplat: false) }
                                    .disabled(stats.active_gaussians == 0)
                                Button("Export .splat") { exportModel(asSplat: true) }
                                    .disabled(stats.active_gaussians == 0)
                            }
                        }
                        .padding(6)
                    }

                    GroupBox("120Hz Top/Bottom Split Compare") {
                        VStack(alignment: .leading, spacing: 9) {
                            Picker("View", selection: $splitMode) {
                                Text("Full").tag(UInt32(0))
                                Text("Top/Bot Split").tag(UInt32(1))
                                Text("Peek Top").tag(UInt32(2))
                            }
                            .pickerStyle(.segmented)

                            HStack {
                                Button("Freeze Top Snapshot") {
                                    captureManualSnapshot()
                                }
                                .disabled(stats.active_gaussians == 0)

                                if compStats.has_snapshot {
                                    Button("Clear") {
                                        if let h = engineHandle {
                                            igs_engine_clear_comparison_snapshot(h)
                                            refreshStats()
                                        }
                                    }
                                }
                            }

                            if splitMode != 0 && compStats.has_snapshot {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(String(format: "Horizontal Split Divider: %.0f%%", splitRatio * 100.0))
                                        .font(.caption)
                                    Slider(value: $splitRatio, in: 0.20...0.80, step: 0.02)
                                }
                            }

                            Stepper("Auto-Snapshot Step: \(autoSnapshotStep)", value: $autoSnapshotStep, in: 10...400, step: 10)
                                .font(.caption)
                                .onChange(of: autoSnapshotStep) { _, step in
                                    if let h = engineHandle {
                                        igs_engine_set_split_snapshot_step(h, step)
                                    }
                                }
                        }
                        .padding(6)
                    }

                    GroupBox("Metal 3.1 M6 Turbo Training") {
                        VStack(alignment: .leading, spacing: 10) {
                            Button(isTrainingLive ? "Pause Live Training" : "Start Live Training (20-Step Batch)") {
                                if !isTrainingLive, let h = engineHandle, !compStats.has_snapshot {
                                    igs_engine_set_split_snapshot_step(h, autoSnapshotStep)
                                }
                                isTrainingLive.toggle()
                            }
                            .buttonStyle(.borderedProminent)
                            .disabled(stats.train_views == 0)

                            Picker("Backward Kernel", selection: $selectedBackend) {
                                Text("simdgroup_matrix 8x8").tag(UInt32(0))
                                Text("simd_butterfly XOR").tag(UInt32(1))
                                Text("Naive Pixel Atomic").tag(UInt32(2))
                            }
                            .onChange(of: selectedBackend) { _, val in
                                if let h = engineHandle { igs_engine_set_backend(h, val) }
                            }

                            Picker("Loss Mode", selection: $selectedLossMode) {
                                Text("0.8 L1 + 0.2 D-SSIM").tag(UInt32(0))
                                Text("Edge-Aware Laplacian").tag(UInt32(1))
                            }
                            .onChange(of: selectedLossMode) { _, val in
                                if let h = engineHandle { igs_engine_set_loss_mode(h, val) }
                            }

                            VStack(alignment: .leading, spacing: 4) {
                                Text(String(format: "Active Super-Tiles: %.0f%%", activeTilesRatio * 100.0))
                                    .font(.caption)
                                Slider(value: $activeTilesRatio, in: 0.15...1.0, step: 0.05)
                                    .onChange(of: activeTilesRatio) { _, val in
                                        if let h = engineHandle {
                                            igs_engine_set_active_tiles_ratio(h, Float(val))
                                        }
                                    }
                            }

                            Button("Evaluate Holdout Views") {
                                runEvaluation()
                            }
                            .disabled(stats.train_views == 0)
                        }
                        .padding(6)
                    }

                    GroupBox("Live Telemetry") {
                        VStack(alignment: .leading, spacing: 5) {
                            metricRow("Train Time", String(format: "%.2f s (%.2f ms/st)", stats.elapsed_train_sec, stats.ms_per_step))
                            metricRow("Iteration", "\(stats.current_iteration) / \(stats.total_iterations)")
                            metricRow("Active Splats", String(format: "%.1f K", Double(stats.active_gaussians) / 1000.0))
                            metricRow("Views (Tr/Ev)", "\(stats.train_views) / \(stats.eval_views)")
                            metricRow("Loss", String(format: "%.5f", stats.last_loss))
                            metricRow("ProMotion FPS", String(format: "%.0f FPS", cameraController.measuredFPS))
                            if stats.last_eval_psnr > 0 {
                                metricRow("Eval PSNR", psnrSummaryString())
                                metricRow("Eval SSIM", String(format: "%.4f", stats.last_eval_ssim))
                            }
                        }
                        .font(.system(.caption, design: .monospaced))
                        .padding(6)
                    }

                    Text(statusBanner)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(3)
                }
                .padding(14)
            }
            .frame(minWidth: 300, maxWidth: 340)

            // Right 120Hz Synchronized Metal Viewport + High-Contrast Top/Bottom Stats HUD Overlay
            ZStack {
                MetalSplatView(
                    engineHandle: engineHandle,
                    cameraController: cameraController,
                    isTrainingLive: $isTrainingLive,
                    splitMode: splitMode,
                    splitRatio: Float(splitRatio),
                    stepsPerFrame: 20,
                    onFrameTick: refreshStats
                )

                // Top & Bottom Synchronized Stats HUD Overlay
                VStack(spacing: 0) {
                    // Top Bar: Controls Hint + Top Snapshot HUD Card
                    HStack(alignment: .top) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Left-Drag: Orbit  |  Right-Drag: Pan  |  Scroll: Zoom  |  WASD+QE: Fly")
                                .font(.system(size: 11, weight: .medium, design: .monospaced))
                                .foregroundStyle(.white)
                            if splitMode != 0 && compStats.has_snapshot {
                                Text(splitMode == 1
                                     ? "MODE: TOP/BOTTOM DUAL SYNCED SPLIT (1-Pass Metal)"
                                     : "MODE: PEEK TOP REGISTERED CURTAIN WIPE (1-Pass Metal)")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .foregroundStyle(.cyan)
                            }
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(Color.black.opacity(0.74))
                        .overlay(
                            RoundedRectangle(cornerRadius: 8)
                                .stroke(Color.white.opacity(0.18), lineWidth: 1)
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 8))

                        Spacer()

                        if splitMode != 0 && compStats.has_snapshot {
                            topSnapshotHUDCard()
                        } else {
                            bottomLiveHUDCard(isCompactFullMode: true)
                        }
                    }
                    .padding(12)

                    Spacer()

                    // Bottom Bar: Live / Final Quality Comparison HUD Card (with +Delta PSNR & 120Hz FPS)
                    if splitMode != 0 && compStats.has_snapshot {
                        HStack(alignment: .bottom) {
                            Text("BOTTOM  ·  LIVE / FINAL QUALITY")
                                .font(.system(size: 11, weight: .bold, design: .monospaced))
                                .foregroundStyle(.green)
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(Color.black.opacity(0.76))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 7)
                                        .stroke(Color.green.opacity(0.45), lineWidth: 1)
                                )
                                .clipShape(RoundedRectangle(cornerRadius: 7))

                            Spacer()

                            bottomLiveHUDCard(isCompactFullMode: false)
                        }
                        .padding(12)
                    }
                }
                .allowsHitTesting(false)
            }
        }
        .onAppear {
            ensureEngineInitialized()
            applyCLIArgumentsIfNeeded()
        }
    }

    @ViewBuilder
    private func topSnapshotHUDCard() -> some View {
        let lbl = snapshotLabelString(compStats)
        VStack(alignment: .trailing, spacing: 4) {
            HStack(spacing: 6) {
                Text("TOP · FROZEN SNAPSHOT")
                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                    .foregroundStyle(.cyan)
                Text("[\(lbl)]")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.9))
            }
            if compStats.psnr_db > 0 {
                Text(String(format: "PSNR %.2f dB  |  SSIM %.4f", compStats.psnr_db, compStats.ssim))
                    .font(.system(size: 12, weight: .bold, design: .monospaced))
                    .foregroundStyle(.white)
            } else {
                Text("PSNR --.-- dB  |  SSIM -.----")
                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.75))
            }
            Text(String(format: "Train %.2f s (%.2f ms/step)  |  %.1fK splats  |  %u views",
                        compStats.train_sec, compStats.ms_per_step,
                        Double(compStats.splats) / 1000.0, compStats.views))
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(.white.opacity(0.86))
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(Color.black.opacity(0.78))
        .overlay(
            RoundedRectangle(cornerRadius: 9)
                .stroke(Color.cyan.opacity(0.55), lineWidth: 1.2)
        )
        .clipShape(RoundedRectangle(cornerRadius: 9))
    }

    @ViewBuilder
    private func bottomLiveHUDCard(isCompactFullMode: Bool) -> some View {
        let totalViews = stats.train_views + stats.eval_views
        VStack(alignment: .trailing, spacing: 4) {
            HStack(spacing: 8) {
                Text(isCompactFullMode ? "LIVE TELEMETRY HUD" : "INIT -> FINAL QUALITY DELTA")
                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                    .foregroundStyle(.green)
                Text(String(format: "%.0f FPS", cameraController.measuredFPS))
                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                    .foregroundStyle(.black)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 1)
                    .background(Color.green)
                    .clipShape(Capsule())
            }
            Text("PSNR: \(psnrSummaryString())  |  SSIM: \(ssimSummaryString())")
                .font(.system(size: 12, weight: .bold, design: .monospaced))
                .foregroundStyle(.white)
            Text(String(format: "Train %.2f s (%.2f ms/step)  |  %.1fK splats  |  %u views",
                        stats.elapsed_train_sec, stats.ms_per_step,
                        Double(stats.active_gaussians) / 1000.0, totalViews))
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(.white.opacity(0.88))
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(Color.black.opacity(0.80))
        .overlay(
            RoundedRectangle(cornerRadius: 9)
                .stroke(Color.green.opacity(0.55), lineWidth: 1.2)
        )
        .clipShape(RoundedRectangle(cornerRadius: 9))
    }

    private func psnrSummaryString() -> String {
        if compStats.has_snapshot && compStats.psnr_db > 0 && stats.last_eval_psnr > 0 {
            let delta = stats.last_eval_psnr - compStats.psnr_db
            return String(format: "%.2f -> %.2f dB (%+.2f dB)", compStats.psnr_db, stats.last_eval_psnr, delta)
        } else if stats.last_eval_psnr > 0 {
            return String(format: "%.2f dB", stats.last_eval_psnr)
        }
        return "--.-- dB"
    }

    private func ssimSummaryString() -> String {
        if compStats.has_snapshot && compStats.ssim > 0 && stats.last_eval_ssim > 0 {
            return String(format: "%.4f -> %.4f", compStats.ssim, stats.last_eval_ssim)
        } else if stats.last_eval_ssim > 0 {
            return String(format: "%.4f", stats.last_eval_ssim)
        }
        return "-.----"
    }

    private func snapshotLabelString(_ cst: IGSComparisonStatsC) -> String {
        var copy = cst.label
        let s = withUnsafePointer(to: &copy) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: 64) { cPtr in
                String(cString: cPtr)
            }
        }
        return s.isEmpty ? "Snapshot" : s
    }

    private func metricRow(_ label: String, _ value: String) -> some View {
        HStack {
            Text(label).foregroundStyle(.secondary)
            Spacer()
            Text(value).fontWeight(.semibold)
        }
    }

    private func ensureEngineInitialized() {
        guard engineHandle == nil else { return }
        var cfg = igs_default_config()
        cfg.eval_split = true
        cfg.batch_steps = 20
        cfg.backend = selectedBackend
        cfg.loss_mode = selectedLossMode
        cfg.active_tiles_ratio = Float(activeTilesRatio)
        engineHandle = igs_engine_create(&cfg, nil)
        if let h = engineHandle {
            igs_engine_set_split_snapshot_step(h, autoSnapshotStep)
        }
        refreshStats()
    }

    private func applyCLIArgumentsIfNeeded() {
        guard !didHandleCLIArgs, let h = engineHandle else { return }
        didHandleCLIArgs = true
        let args = CommandLine.arguments
        var idx = 1
        while idx < args.count {
            let flag = args[idx]
            if flag == "--compare-split" {
                splitMode = 1
                idx += 1
            } else if flag == "--split-snapshot-step", idx + 1 < args.count {
                if let step = UInt32(args[idx + 1]) {
                    autoSnapshotStep = step
                    igs_engine_set_split_snapshot_step(h, step)
                }
                splitMode = 1
                idx += 2
            } else if flag == "--scene", idx + 1 < args.count {
                let path = args[idx + 1]
                if igs_engine_load_colmap(h, path) {
                    igs_engine_set_split_snapshot_step(h, autoSnapshotStep)
                    refreshStats()
                    cameraController.resetToScene(
                        center: SIMD3<Float>(stats.scene_center_x, stats.scene_center_y, stats.scene_center_z),
                        extent: stats.scene_extent
                    )
                    statusBanner = "Loaded COLMAP scene: \((path as NSString).lastPathComponent)"
                }
                idx += 2
            } else if flag == "--ply-a", idx + 1 < args.count {
                let path = args[idx + 1]
                _ = igs_engine_load_comparison_ply(h, path, nil)
                splitMode = 1
                refreshStats()
                idx += 2
            } else if (flag == "--ply-b" || flag == "--ply"), idx + 1 < args.count {
                let path = args[idx + 1]
                if igs_engine_load_ply(h, path) {
                    refreshStats()
                    cameraController.resetToScene(
                        center: SIMD3<Float>(stats.scene_center_x, stats.scene_center_y, stats.scene_center_z),
                        extent: stats.scene_extent
                    )
                }
                idx += 2
            } else {
                idx += 1
            }
        }
    }

    private func refreshStats() {
        guard let h = engineHandle else { return }
        var s = IGSEngineStatsC()
        igs_engine_get_stats(h, &s)
        stats = s
        var cs = IGSComparisonStatsC()
        igs_engine_get_comparison_stats(h, &cs)
        compStats = cs
    }

    private func captureManualSnapshot() {
        guard let h = engineHandle else { return }
        let label = stats.current_iteration > 0
            ? "Step \(stats.current_iteration)"
            : "Initial Seed"
        if igs_engine_save_comparison_snapshot(h, label) {
            if splitMode == 0 { splitMode = 1 }
            refreshStats()
            statusBanner = "Captured Top comparison snapshot: \(label)"
        }
    }

    private func openColmapFolder() {
        ensureEngineInitialized()
        guard let h = engineHandle else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            isTrainingLive = false
            igs_engine_clear_comparison_snapshot(h)
            if igs_engine_load_colmap(h, url.path) {
                igs_engine_set_split_snapshot_step(h, autoSnapshotStep)
                refreshStats()
                cameraController.resetToScene(
                    center: SIMD3<Float>(stats.scene_center_x, stats.scene_center_y, stats.scene_center_z),
                    extent: stats.scene_extent
                )
                statusBanner = "Loaded COLMAP scene: \(url.lastPathComponent) (Auto-Snapshot @ Step \(autoSnapshotStep))"
            } else if let cErr = igs_engine_last_error(h) {
                statusBanner = "Load error: \(String(cString: cErr))"
            }
        }
    }

    private func openComparisonPlyFile() {
        ensureEngineInitialized()
        guard let h = engineHandle else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        if panel.runModal() == .OK, let url = panel.url {
            if igs_engine_load_comparison_ply(h, url.path, url.lastPathComponent) {
                if splitMode == 0 { splitMode = 1 }
                refreshStats()
                if stats.active_gaussians == 0 {
                    cameraController.resetToScene(
                        center: SIMD3<Float>(stats.scene_center_x, stats.scene_center_y, stats.scene_center_z),
                        extent: stats.scene_extent
                    )
                }
                statusBanner = "Loaded Top Comparison PLY (A): \(url.lastPathComponent) (\(compStats.splats) splats)"
            } else if let cErr = igs_engine_last_error(h) {
                statusBanner = "Top PLY error: \(String(cString: cErr))"
            }
        }
    }

    private func openPlyFile() {
        ensureEngineInitialized()
        guard let h = engineHandle else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        if panel.runModal() == .OK, let url = panel.url {
            isTrainingLive = false
            if igs_engine_load_ply(h, url.path) {
                refreshStats()
                cameraController.resetToScene(
                    center: SIMD3<Float>(stats.scene_center_x, stats.scene_center_y, stats.scene_center_z),
                    extent: stats.scene_extent
                )
                statusBanner = "Loaded Bottom PLY (B): \(url.lastPathComponent) (\(stats.active_gaussians) splats)"
            } else if let cErr = igs_engine_last_error(h) {
                statusBanner = "PLY error: \(String(cString: cErr))"
            }
        }
    }

    private func runEvaluation() {
        guard let h = engineHandle else { return }
        var psnr: Float = 0
        var ssim: Float = 0
        if igs_engine_evaluate_holdout(h, &psnr, &ssim) {
            refreshStats()
            statusBanner = String(format: "Holdout Eval: %.2f dB PSNR, %.4f SSIM", psnr, ssim)
        }
    }

    private func exportModel(asSplat: Bool) {
        guard let h = engineHandle else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = asSplat ? "model.splat" : "point_cloud.ply"
        if panel.runModal() == .OK, let url = panel.url {
            let ok = asSplat
                ? igs_engine_export_splat(h, url.path)
                : igs_engine_export_ply(h, url.path)
            statusBanner = ok ? "Exported \(url.lastPathComponent)" : "Export failed"
        }
    }
}

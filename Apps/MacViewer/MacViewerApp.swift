// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

import AppKit
import SwiftUI
import UniformTypeIdentifiers

@main
struct InstantGSViewerApp: App {
    var body: some Scene {
        WindowGroup("InstantGS") {
            MacViewerContentView()
                .frame(minWidth: 760, minHeight: 520)
        }
        .defaultSize(width: 1120, height: 740)
    }
}

final class ViewerEngine {
    let handle: IGSEngineHandle
    init?(_ config: IGSEngineConfigC) {
        var copy = config
        guard let pointer = igs_engine_create(&copy, nil) else { return nil }
        handle = pointer
    }
    deinit { igs_engine_destroy(handle) }
}

struct MacViewerContentView: View {
    @StateObject private var cameraController = ViewerCameraController()
    @State private var engine: ViewerEngine?
    private var engineHandle: IGSEngineHandle? { engine?.handle }
    @State private var videoFOV: Float?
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
    @State private var statusBanner = ""
    @State private var sceneName = "InstantGS"
    @State private var inspector = false
    @State private var pendingSource: MediaSource?
    @State private var askSetup = false
    @State private var quality: ImportQuality = .detail
    @State private var importing = false
    @StateObject private var video = VideoImport()
    private var hasModel: Bool { stats.active_gaussians > 0 || compStats.has_snapshot }
    private var sample: URL? { Bundle.main.url(forResource: "Lighthouse", withExtension: nil) }
    private var busy: Bool { importing || !video.stage.isEmpty }

    var body: some View {
        ZStack {
            if busy {
                VStack(spacing: 14) {
                    ProgressView()
                    Text(importing ? "Opening scene…" : video.stage).font(.headline)
                    if !importing { Button("Cancel") { video.cancel() }.keyboardShortcut(.cancelAction) }
                }
            } else if hasModel {
                viewport
            } else {
                ContentUnavailableView {
                    Label("Create a 3D Scene", systemImage: "cube.transparent")
                } description: {
                    Text("Move around a still subject. Choose a short video or overlapping photos taken from different angles.")
                        .frame(maxWidth: 390)
                } actions: {
                    HStack {
                        Button("Video…", systemImage: "film", action: chooseMovie)
                        Button("Photos…", systemImage: "photo.on.rectangle") { choosePhotos(folder: false) }
                        Button("Folder…", systemImage: "folder") { choosePhotos(folder: true) }
                    }.buttonStyle(.borderedProminent).controlSize(.large)
                    if let sample {
                        Button("Try Lighthouse Offline", systemImage: "play.circle") { openSample(sample) }
                    }
                    HStack {
                        Button("Open Scene…", action: openColmapFolder)
                        Button("Open PLY…", action: openPlyFile)
                    }
                    Text("Drop photos, a video, a scene folder or a PLY here.")
                        .foregroundStyle(.secondary).font(.callout)
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .navigationTitle(sceneName)
        .onOpenURL { _ = route([$0]) }
        .dropDestination(for: URL.self) { urls, _ in route(urls) }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if !statusBanner.isEmpty && !busy {
                HStack {
                    Text(statusBanner).lineLimit(2).textSelection(.enabled)
                    Spacer()
                    if let result = video.result {
                        Button("Show in Finder") { NSWorkspace.shared.open(result) }
                    }
                }
                .font(.callout).padding(.horizontal).padding(.vertical, 8).background(.bar)
            }
        }
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Menu("Open", systemImage: "folder") {
                    Button("Import Video…", action: chooseMovie).keyboardShortcut("i")
                    Button("Import Photos…") { choosePhotos(folder: false) }
                    Button("Open Folder…") { choosePhotos(folder: true) }
                    Divider()
                    Button("Open COLMAP Scene…", action: openColmapFolder).keyboardShortcut("o")
                    if let sample { Button("Try Lighthouse Offline") { openSample(sample) } }
                    Button("Import GLUEMAP Result…", action: openReconstruction)
                    Button("Open PLY…", action: openPlyFile)
                    Button("Open Comparison PLY…", action: openComparisonPlyFile).disabled(!hasModel)
                }.disabled(busy)
            }
            if hasModel && !busy {
                ToolbarItemGroup {
                    if stats.train_views > 0 {
                        Button(isTrainingLive ? "Pause" : "Train", systemImage: isTrainingLive ? "pause.fill" : "play.fill") {
                            statusBanner = ""
                            isTrainingLive.toggle()
                        }.disabled(stats.current_iteration >= stats.total_iterations)
                    }
                    Button("Reset Camera", systemImage: "scope", action: resetCamera)
                        .help("Return to the starting viewpoint")
                    Menu("Export", systemImage: "square.and.arrow.up") {
                        Button("Save PLY…") { exportModel(asSplat: false) }
                        Button("Save SPLAT…") { exportModel(asSplat: true) }
                    }
                    Button("Inspector", systemImage: "sidebar.right") { inspector.toggle() }
                }
            }
        }
        .inspector(isPresented: $inspector) {
            controls.inspectorColumnWidth(min: 260, ideal: 300, max: 380)
                .disabled(busy || !hasModel)
        }
        .sheet(isPresented: $askSetup) {
            VStack(alignment: .leading, spacing: 16) {
                Text("Create a 3D Scene").font(.title2.bold())
                Text(pendingSource?.summary ?? "")
                Picker("Quality", selection: $quality) {
                    ForEach(ImportQuality.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }.pickerStyle(.segmented).labelsHidden()
                Text(quality.summary).foregroundStyle(.secondary)
                if !video.ready {
                    Text("Setup requires uv. It downloads Python, dependencies, DA3 code and a 137 MB model. Your photos and videos stay on this Mac.")
                    Link("Get uv", destination: URL(string: "https://docs.astral.sh/uv/getting-started/installation/")!)
                }
                Text("Results are saved in Movies/InstantGS.").font(.callout).foregroundStyle(.secondary)
                HStack {
                    Spacer()
                    Button("Cancel") { askSetup = false; pendingSource = nil }.keyboardShortcut(.cancelAction)
                    Button(video.ready ? "Create" : "Set Up and Create") {
                        askSetup = false
                        runVideo()
                    }.keyboardShortcut(.defaultAction)
                }
            }.padding(24).frame(width: 440)
        }
        .alert("Couldn’t Open Scene", isPresented: Binding(get: { video.problem != nil }, set: { if !$0 { video.problem = nil } })) {
            if let log = video.log { Button("Show Log") { NSWorkspace.shared.open(log) } }
            Button("OK", role: .cancel) {}
        } message: { Text(video.problem ?? "") }
        .onAppear {
            if CommandLine.arguments.contains(where: { ["--scene", "--ply", "--ply-a", "--ply-b"].contains($0) }) {
                ensureEngineInitialized()
                applyCLIArgumentsIfNeeded()
            }
            if hasModel { sceneName = "InstantGS"; inspector = true }
        }
        .onDisappear {
            video.cancel()
            isTrainingLive = false
        }
    }

    private var viewport: some View {
        MetalSplatView(engine: engine, cameraController: cameraController,
                       isTrainingLive: $isTrainingLive, splitMode: splitMode,
                       splitRatio: Float(splitRatio), stepsPerFrame: 20, onFrameTick: refreshStats)
            .overlay(alignment: .topLeading) {
                if splitMode != 0 && compStats.has_snapshot {
                    Text(snapshotLabelString(compStats)).padding(8).background(.regularMaterial, in: Capsule()).padding()
                }
            }
            .overlay(alignment: .bottom) {
                if isTrainingLive {
                    ProgressView(value: Double(stats.current_iteration), total: Double(max(1, stats.total_iterations))) {
                        Text("Training · \(stats.current_iteration) of \(stats.total_iterations)").monospacedDigit()
                    }.frame(maxWidth: 280).padding().background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14)).padding()
                }
            }
    }

    private var controls: some View {
        Form {
            Section("Scene") {
                LabeledContent("Gaussians", value: stats.active_gaussians.formatted())
                LabeledContent("Viewer", value: String(format: "%.0f fps", cameraController.measuredFPS))
                if stats.train_views > 0 {
                    LabeledContent("Training views", value: stats.train_views.formatted())
                    LabeledContent("Held-out views", value: stats.eval_views.formatted())
                    LabeledContent("Step", value: "\(stats.current_iteration) / \(stats.total_iterations)")
                    LabeledContent("Time", value: String(format: "%.2f s · %.2f ms/step", stats.elapsed_train_sec, stats.ms_per_step))
                    LabeledContent("Loss", value: String(format: "%.5f", stats.last_loss))
                    if stats.last_eval_psnr > 0 {
                        LabeledContent("PSNR", value: psnrSummaryString())
                        LabeledContent("SSIM", value: ssimSummaryString())
                    }
                    Button("Evaluate Held-Out Views", action: runEvaluation)
                        .disabled(isTrainingLive || stats.eval_views == 0)
                }
            }
            Section("Compare") {
                Button("Save Snapshot", action: captureManualSnapshot)
                Button("Open Comparison PLY…", action: openComparisonPlyFile)
                if compStats.has_snapshot {
                    Picker("View", selection: $splitMode) {
                        Text("Full").tag(UInt32(0))
                        Text("Split").tag(UInt32(1))
                        Text("Wipe").tag(UInt32(2))
                    }.pickerStyle(.segmented)
                    if splitMode != 0 { Slider(value: $splitRatio, in: 0.2...0.8) { Text("Divider") } }
                    Button("Clear Comparison") {
                        if let h = engineHandle { igs_engine_clear_comparison_snapshot(h); refreshStats() }
                    }
                }
            }
            if stats.train_views > 0 {
                DisclosureGroup("Training Settings") {
                    Picker("Backward kernel", selection: $selectedBackend) {
                        Text("Matrix").tag(UInt32(0))
                        Text("Butterfly").tag(UInt32(1))
                        Text("Atomic").tag(UInt32(2))
                    }.onChange(of: selectedBackend) { _, value in
                        if let h = engineHandle { igs_engine_set_backend(h, value) }
                    }
                    Picker("Loss", selection: $selectedLossMode) {
                        Text("Standard").tag(UInt32(0))
                        Text("Edge-aware").tag(UInt32(1))
                    }.onChange(of: selectedLossMode) { _, value in
                        if let h = engineHandle { igs_engine_set_loss_mode(h, value) }
                    }
                    Slider(value: $activeTilesRatio, in: 0.15...1, step: 0.05) { Text("Tiles \(Int(activeTilesRatio * 100))%") }
                        .onChange(of: activeTilesRatio) { _, value in
                            if let h = engineHandle { igs_engine_set_active_tiles_ratio(h, Float(value)) }
                        }
                    Stepper("Snapshot at step \(autoSnapshotStep)", value: $autoSnapshotStep, in: 10...400, step: 10)
                        .onChange(of: autoSnapshotStep) { _, step in
                            if let h = engineHandle { igs_engine_set_split_snapshot_step(h, step) }
                        }
                }
            }
            Section("Navigation") {
                Text("Drag to orbit. Right-drag to pan. Scroll to zoom. Use W, A, S, D, Q and E to move.")
                    .foregroundStyle(.secondary)
            }
        }.formStyle(.grouped).monospacedDigit()
    }

    private func chooseMovie() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.movie]
        panel.prompt = "Import"
        if panel.runModal() == .OK { _ = route(panel.urls) }
    }

    private func choosePhotos(folder: Bool) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = folder
        panel.canChooseFiles = !folder
        panel.allowsMultipleSelection = !folder
        if !folder { panel.allowedContentTypes = [.jpeg, .png, .heic, .heif, .tiff] }
        panel.message = folder ? "Choose a photo folder or a calibrated scene." : "Choose two or more overlapping photos."
        if panel.runModal() == .OK { _ = route(panel.urls) }
    }

    private func route(_ urls: [URL]) -> Bool {
        guard !busy, let url = urls.first, urls.allSatisfy({ $0.isFileURL }) else { return false }
        video.log = nil
        do {
            var photos = urls
            if urls.count == 1, url.hasDirectoryPath {
                if FileManager.default.fileExists(atPath: url.appending(path: "sparse").path) {
                    load(url, scene: true)
                    return true
                }
                photos = try FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil,
                    options: [.skipsHiddenFiles]).filter { !$0.hasDirectoryPath && MediaSource.isPhoto($0) }
            } else if urls.count == 1, url.pathExtension.lowercased() == "ply" {
                load(url, scene: false)
                return true
            } else if urls.count == 1, UTType(filenameExtension: url.pathExtension)?.conforms(to: .movie) == true {
                pendingSource = .clip(url)
                askSetup = true
                return true
            }
            guard photos.count >= 2, photos.allSatisfy(MediaSource.isPhoto) else {
                throw MediaSource.InputError("Choose at least two JPEG, HEIC, PNG or TIFF photos, one video, a COLMAP scene or one Gaussian PLY.")
            }
            pendingSource = .photos(photos.sorted(using: KeyPathComparator(\.lastPathComponent, comparator: .localizedStandard)))
            askSetup = true
        } catch {
            video.problem = error.localizedDescription
        }
        return true
    }

    private func runVideo() {
        guard let source = pendingSource else { return }
        pendingSource = nil
        isTrainingLive = false
        inspector = false
        video.run(source, quality: quality) { model in load(model, scene: false, title: source.title) }
    }

    private func openSample(_ url: URL) {
        load(url, scene: true, title: "Lighthouse", demo: true)
    }

    private func resetCamera() {
        if let fov = videoFOV {
            cameraController.target = SIMD3(0, 0, 4)
            cameraController.yaw = 0
            cameraController.pitch = 0
            cameraController.distance = 4
            cameraController.fovYDegrees = fov
            return
        }
        cameraController.fovYDegrees = 50
        cameraController.resetToScene(center: SIMD3(stats.scene_center_x, stats.scene_center_y, stats.scene_center_z),
                                      extent: stats.scene_extent)
    }

    private func load(_ url: URL, scene: Bool, title: String? = nil, temporary: Bool = false, demo: Bool = false) {
        isTrainingLive = false
        importing = true
        if scene || title == nil { video.result = nil; video.log = nil }
        var cfg = igs_default_config()
        cfg.eval_split = true
        cfg.backend = selectedBackend
        cfg.loss_mode = selectedLossMode
        cfg.active_tiles_ratio = Float(activeTilesRatio)
        if demo {
            cfg.eval_split = false
            cfg.total_iterations = 800
            cfg.max_gaussians = 300000
            cfg.active_tiles_ratio = 0.60
            cfg.backend = 1
            cfg.loss_mode = 0
        }
        let config = cfg
        // Keep the current model until a replacement has loaded successfully.
        DispatchQueue.global(qos: .userInitiated).async {
            defer { if temporary { try? FileManager.default.removeItem(at: url) } }
            let newEngine = ViewerEngine(config)
            let success = (newEngine?.handle).map { scene ? igs_engine_load_colmap($0, url.path) : igs_engine_load_ply($0, url.path) } ?? false
            DispatchQueue.main.async {
                importing = false
                guard success, let h = newEngine?.handle else {
                    video.problem = newEngine.flatMap { igs_engine_last_error($0.handle) }.map { String(cString: $0) } ?? "Metal initialization failed."
                    return
                }
                engine = newEngine
                videoFOV = nil
                let folder = url.deletingLastPathComponent()
                let timingFile = folder.appending(path: "timings.json")
                if !scene, url.lastPathComponent == "model.ply",
                   let size = try? timingFile.resourceValues(forKeys: [.fileSizeKey]).fileSize, size < 16384,
                   let data = try? Data(contentsOf: timingFile),
                   let record = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let fov = record["first_fov_y"] as? NSNumber, (1...175).contains(fov.intValue) {
                    videoFOV = fov.floatValue
                }
                if demo {
                    videoFOV = 25.86
                    splitMode = 0
                }
                igs_engine_set_split_snapshot_step(h, autoSnapshotStep)
                refreshStats()
                resetCamera()
                sceneName = title ?? url.lastPathComponent
                inspector = scene && !demo
                isTrainingLive = demo
                statusBanner = demo ? "Lighthouse · Drag to orbit, scroll to zoom. Export your result from the toolbar." : scene ? "Choose Train in the toolbar to start." : "\(stats.active_gaussians.formatted()) Gaussians · Drag to orbit, scroll to zoom."
            }
        }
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

    private func ensureEngineInitialized() {
        guard engineHandle == nil else { return }
        var cfg = igs_default_config()
        cfg.eval_split = true
        cfg.batch_steps = 20
        cfg.backend = selectedBackend
        cfg.loss_mode = selectedLossMode
        cfg.active_tiles_ratio = Float(activeTilesRatio)
        engine = ViewerEngine(cfg)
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

    private func openReconstruction() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose the reconstruction folder containing cameras, images and points3D files."
        panel.prompt = "Choose Model"
        guard panel.runModal() == .OK, let model = panel.url else { return }
        let fm = FileManager.default
        guard ["bin", "txt"].contains(where: { ext in
            ["cameras", "images", "points3D"].allSatisfy {
                fm.fileExists(atPath: model.appending(path: $0 + "." + ext).path)
            }
        }) else {
            video.problem = "Choose the folder with all three reconstruction files."
            return
        }
        panel.message = "Choose the matching source photos."
        panel.prompt = "Choose Photos"
        guard panel.runModal() == .OK, let photos = panel.url else { return }
        let staging = URL.temporaryDirectory.appending(path: UUID().uuidString)
        do {
            try fm.createDirectory(at: staging, withIntermediateDirectories: false)
            try fm.createSymbolicLink(at: staging.appending(path: "sparse"), withDestinationURL: model)
            try fm.createSymbolicLink(at: staging.appending(path: "images"), withDestinationURL: photos)
            load(staging, scene: true, title: model.lastPathComponent, temporary: true)
        } catch {
            try? fm.removeItem(at: staging)
            video.problem = error.localizedDescription
        }
    }

    private func openColmapFolder() {
        let panel = NSOpenPanel()
        panel.message = "Choose a scene with images and a sparse reconstruction from COLMAP or GLUEMAP."
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        if panel.runModal() == .OK, let url = panel.url { load(url, scene: true) }
    }

    private func openComparisonPlyFile() {
        ensureEngineInitialized()
        guard let h = engineHandle else { return }
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "ply") ?? .data]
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
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "ply") ?? .data]
        if panel.runModal() == .OK, let url = panel.url { load(url, scene: false) }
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

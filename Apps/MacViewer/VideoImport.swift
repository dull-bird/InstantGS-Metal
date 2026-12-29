// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

import AppKit
import SwiftUI
import AVFoundation
import ImageIO
import UniformTypeIdentifiers

enum ImportQuality: String, CaseIterable {
    case quick = "Quick"
    case detail = "Detail"
    case quality = "Quality"

    var arguments: [String] {
        switch self {
        case .quick: return []
        case .detail: return ["--detail"]
        case .quality: return ["--quality"]
        }
    }

    var summary: String {
        switch self {
        case .quick: return "100 steps · A quick preview with softer detail."
        case .detail: return "800 steps · Larger frames with adaptive refinement."
        case .quality: return "1,600 steps · Official Quality schedule (8-view batches, 4-level pyramid)."
        }
    }
}

enum MediaSource {
    case clip(URL)
    case photos([URL])

    var title: String {
        switch self {
        case .clip(let url): return url.lastPathComponent
        case .photos(let list): return list[0].deletingLastPathComponent().lastPathComponent
        }
    }

    var summary: String {
        switch self {
        case .clip: return "Sample 12 frames from this video."
        case .photos(let list): return "Use \(min(list.count, 12)) of \(list.count) photos, spaced evenly in filename order."
        }
    }

    static func isPhoto(_ url: URL) -> Bool {
        ["jpg", "jpeg", "png", "heic", "heif", "tiff", "tif"].contains(url.pathExtension.lowercased())
    }

    func prepare(in folder: URL) async throws -> Int {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        var aspect: Double?
        func save(_ image: CGImage, _ i: Int) throws {
            try Task.checkCancellation()
            let current = Double(image.width) / Double(image.height)
            if let aspect, abs(current / aspect - 1) > 0.01 {
                throw InputError("Choose photos with the same orientation and aspect ratio.")
            }
            aspect = current
            let url = folder.appending(path: String(format: "%04d.png", i + 1))
            guard let dst = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
                throw CocoaError(.fileWriteUnknown)
            }
            CGImageDestinationAddImage(dst, image, nil)
            guard CGImageDestinationFinalize(dst) else { throw CocoaError(.fileWriteUnknown) }
        }
        switch self {
        case .clip(let url):
            let asset = AVURLAsset(url: url)
            let seconds = try await asset.load(.duration).seconds
            guard seconds.isFinite, seconds > 0 else { throw InputError("Choose a playable video.") }
            let reader = AVAssetImageGenerator(asset: asset)
            reader.appliesPreferredTrackTransform = true
            reader.maximumSize = CGSize(width: 1024, height: 1024)
            reader.requestedTimeToleranceBefore = .zero
            reader.requestedTimeToleranceAfter = .zero
            for i in 0..<12 {
                let time = CMTime(seconds: (Double(i) + 0.5) * seconds / 12, preferredTimescale: 60000)
                let frame = try await reader.image(at: time)
                try save(frame.image, i)
            }
            return 12
        case .photos(let urls):
            let count = min(12, urls.count)
            guard count >= 2 else { throw InputError("Choose at least two overlapping photos.") }
            let settings: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceThumbnailMaxPixelSize: 1024]
            for i in 0..<count {
                let index = Int((Double(i * (urls.count - 1)) / Double(count - 1)).rounded())
                let url = urls[index]
                try autoreleasepool {
                    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
                          let image = CGImageSourceCreateThumbnailAtIndex(source, 0, settings as CFDictionary) else {
                        throw InputError("Could not decode \(url.lastPathComponent).")
                    }
                    try save(image, i)
                }
            }
            return count
        }
    }

    struct InputError: LocalizedError {
        let errorDescription: String?
        init(_ description: String) { errorDescription = description }
    }
}


@MainActor
final class VideoImport: ObservableObject {
    @Published var stage = ""
    @Published var problem: String?
    @Published var result: URL?
    @Published var log: URL?
    private var operation: Task<Void, Never>?
    private var process: Process?
    private let runtime = URL.applicationSupportDirectory.appending(path: "InstantGS-Metal/Video")
    var ready: Bool { FileManager.default.fileExists(atPath: runtime.appending(path: "ready-v1").path) }

    func cancel() {
        operation?.cancel()
        if let process, process.isRunning { process.terminate() }
    }

    func run(_ source: MediaSource, quality: ImportQuality, completion: @escaping (URL) -> Void) {
        guard operation == nil, let resources = Bundle.main.resourceURL else { return }
        let files = FileManager.default
        let folder = URL.temporaryDirectory.appending(path: UUID().uuidString)
        let output = URL.moviesDirectory.appending(path: "InstantGS")
            .appending(path: String(source.title.prefix(60)) + "-" + UUID().uuidString.prefix(8))
        let search = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:" + URL.homeDirectory.appending(path: ".local/bin").path
        log = nil
        stage = ready ? "Preparing images…" : "Setting up import…"
        operation = Task {
            defer {
                try? files.removeItem(at: folder)
                operation = nil
                stage = ""
            }
            do {
                if !ready {
                    guard search.split(separator: ":").contains(where: { files.isExecutableFile(atPath: "\($0)/uv") }) else {
                        throw MediaSource.InputError("Install uv to import photos or video. You can open the sample, a scene or a PLY without installing anything.")
                    }
                    try await execute(URL(filePath: "/usr/bin/env"), ["uv", "run", "--no-config", "--no-project",
                        "--python", "3.12", "python", resources.appending(path: "setup_video.py").path], resources, search)
                    guard ready else { throw MediaSource.InputError("Setup did not finish.") }
                }
                stage = "Preparing images…"
                let count = try await source.prepare(in: folder)
                try Task.checkCancellation()
                try files.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
                let arguments = [resources.appending(path: "video_to_3dgs.py").path, folder.path,
                    "--prepared-frames", "--frames", String(count), "--model", runtime.appending(path: "da3-small").path,
                    "--output", output.path, "--cli", resources.appending(path: "instantgs-metal").path]
                try await execute(runtime.appending(path: "venv/bin/python"),
                                  arguments + quality.arguments, resources, search)
                result = output
                completion(output.appending(path: "model.ply"))
            } catch is CancellationError {
                return
            } catch {
                problem = error.localizedDescription
            }
        }
    }

    private func execute(_ binary: URL, _ args: [String], _ resources: URL, _ search: String) async throws {
        try Task.checkCancellation()
        let task = Process()
        task.executableURL = binary
        task.currentDirectoryURL = resources
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = search
        env["PYTHONPATH"] = runtime.appending(path: "da3").path
        env["PYTHONNOUSERSITE"] = "1"
        task.environment = env
        task.arguments = args
        let file = URL.temporaryDirectory.appending(path: "InstantGS-\(UUID().uuidString).log")
        guard FileManager.default.createFile(atPath: file.path, contents: nil) else { throw CocoaError(.fileWriteUnknown) }
        log = file
        let stream = try FileHandle(forWritingTo: file)
        defer { try? stream.close(); process = nil }
        task.standardError = stream
        task.standardOutput = stream
        process = task
        try task.run()
        while task.isRunning {
            try Task.checkCancellation()
            if let text = try? String(contentsOf: file, encoding: .utf8) {
                let stages = ["Estimating cameras and depth", "Building the point cloud", "Training on Metal"]
                if let current = stages.last(where: { text.contains($0) }) { stage = current + "…" }
            }
            try await Task.sleep(for: .milliseconds(200))
        }
        try Task.checkCancellation()
        guard task.terminationStatus == 0 else {
            let text = (try? String(contentsOf: file, encoding: .utf8)) ?? ""
            throw MediaSource.InputError(text.split(separator: "\n").last.map(String.init) ?? "Import stopped. Check the log.")
        }
    }
}

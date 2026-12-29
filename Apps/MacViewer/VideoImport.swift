// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

import AppKit
import SwiftUI

@MainActor
final class VideoImport: ObservableObject {
    @Published var stage = ""
    @Published var problem: String?
    @Published var result: URL?
    @Published var log: URL?
    private var process: Process?
    private let runtime = URL.applicationSupportDirectory.appending(path: "InstantGS-Metal/Video")
    var ready: Bool { FileManager.default.fileExists(atPath: runtime.appending(path: "ready-v1").path) }

    func cancel() {
        guard let task = process else { return }
        process = nil
        if task.isRunning { task.terminate() }
        stage = ""
    }

    func run(_ movie: URL, completion: @escaping (URL) -> Void) {
        guard process == nil, let resources = Bundle.main.resourceURL else { return }
        let setup = !ready
        let output = URL.moviesDirectory.appending(path: "InstantGS")
            .appending(path: movie.deletingPathExtension().lastPathComponent + "-" + UUID().uuidString.prefix(8))
        let task = Process()
        let script = resources.appending(path: setup ? "setup_video.py" : "video_to_3dgs.py")
        task.executableURL = setup ? URL(filePath: "/usr/bin/python3") : runtime.appending(path: "venv/bin/python")
        task.currentDirectoryURL = resources
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:" + URL.homeDirectory.appending(path: ".local/bin").path
        env["PYTHONPATH"] = runtime.appending(path: "da3").path
        env["PYTHONNOUSERSITE"] = "1"
        task.environment = env
        task.arguments = setup ? [script.path] : [
            script.path, movie.path, "--model", runtime.appending(path: "da3-small").path,
            "--output", output.path, "--cli", resources.appending(path: "instantgs-metal").path
        ]
        do {
            try FileManager.default.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
            let file = URL.temporaryDirectory.appending(path: "InstantGS-\(UUID().uuidString).log")
            FileManager.default.createFile(atPath: file.path, contents: nil)
            log = file
            let stream = try FileHandle(forWritingTo: file)
            task.standardError = stream
            task.standardOutput = stream
            stage = setup ? "Setting up video import…" : "Reading video…"
            process = task
            try task.run()
            Task {
                while task.isRunning && process === task {
                    if !setup, let log = try? String(contentsOf: file, encoding: .utf8) {
                        let stages = ["Sampling video", "Estimating cameras and depth", "Building the point cloud", "Training on Metal"]
                        if let current = stages.last(where: { log.contains($0) }) { stage = current + "…" }
                    }
                    try? await Task.sleep(for: .milliseconds(200))
                }
                try? stream.close()
                guard process === task else { return }
                process = nil
                stage = ""
                guard task.terminationStatus == 0 else {
                    let text = (try? String(contentsOf: file, encoding: .utf8)) ?? ""
                    problem = text.split(separator: "\n").last.map(String.init) ?? "Import stopped. Check the log."
                    return
                }
                if setup {
                    guard ready else { problem = "Video setup did not finish."; return }
                    run(movie, completion: completion)
                } else {
                    result = output
                    completion(output.appending(path: "model.ply"))
                }
            }
        } catch {
            process = nil
            stage = ""
            problem = error.localizedDescription
        }
    }
}

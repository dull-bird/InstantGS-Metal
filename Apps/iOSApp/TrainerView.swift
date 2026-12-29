// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

import SwiftUI

struct TrainerView: View {
    @ObservedObject var captureSession: ARCaptureSession
    @Binding var activeTab: Int

    @State private var isTraining: Bool = false
    @State private var selectedBackend: UInt32 = 1
    @State private var edgeAwareLoss: Bool = false
    @State private var stats: IGSEngineStatsC = IGSEngineStatsC()
    @State private var previewImage: CGImage? = nil

    var body: some View {
        NavigationStack {
            VStack(spacing: 18) {
                ZStack {
                    RoundedRectangle(cornerRadius: 16)
                        .fill(Color.black)
                        .frame(height: 260)
                    if let img = previewImage {
                        Image(decorative: img, scale: 1.0)
                            .resizable()
                            .scaledToFit()
                            .clipShape(RoundedRectangle(cornerRadius: 16))
                    } else {
                        Text(captureSession.isReady ? "Start training to see a preview." : "Capture a scene first.")
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.horizontal)

                VStack(spacing: 10) {
                    ProgressView(
                        value: Double(stats.current_iteration),
                        total: Double(max(1, stats.total_iterations))
                    )
                    HStack {
                        Label(String(format: "%.2f s", stats.elapsed_train_sec), systemImage: "bolt.fill")
                        Spacer()
                        Text("Iter \(stats.current_iteration)/\(stats.total_iterations)")
                        Spacer()
                        Text("\(stats.active_gaussians) splats")
                    }
                    .font(.system(.caption, design: .monospaced))
                }
                .padding(.horizontal)

                Form {
                    Picker("Backward kernel", selection: $selectedBackend) {
                        Text("Matrix").tag(UInt32(0))
                        Text("Butterfly").tag(UInt32(1))
                        Text("Atomic").tag(UInt32(2))
                    }
                    .onChange(of: selectedBackend) { _, val in
                        if let h = captureSession.engineHandle {
                            igs_engine_set_backend(h, val)
                        }
                    }

                    Toggle("3x3 Laplacian Edge-Aware Loss", isOn: $edgeAwareLoss)
                        .onChange(of: edgeAwareLoss) { _, on in
                            if let h = captureSession.engineHandle {
                                igs_engine_set_loss_mode(h, on ? 1 : 0)
                            }
                        }
                }
                .frame(maxHeight: 170)

                HStack(spacing: 14) {
                    Button(isTraining ? "Pause" : "Train") {
                        toggleTraining()
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(!captureSession.isReady || stats.current_iteration >= stats.total_iterations)

                    Button("View in 3D") {
                        isTraining = false
                        activeTab = 2
                    }
                    .buttonStyle(.bordered)
                    .disabled(stats.active_gaussians == 0)
                }

                Spacer()
            }
            .navigationTitle("Train")
            .onAppear { pullStats(); previewImage = nil }
            .onDisappear { isTraining = false }
        }
    }

    private func pullStats() {
        guard let h = captureSession.engineHandle else { return }
        var s = IGSEngineStatsC()
        igs_engine_get_stats(h, &s)
        stats = s
    }

    private func toggleTraining() {
        if isTraining {
            isTraining = false
            return
        }
        isTraining = true
        Task {
            while isTraining, let h = captureSession.engineHandle {
                var s = IGSEngineStatsC()
                igs_engine_get_stats(h, &s)
                if s.current_iteration >= s.total_iterations {
                    isTraining = false
                    break
                }
                let remaining = s.total_iterations - s.current_iteration
                guard igs_engine_train_steps(h, min(12, remaining)) else {
                    isTraining = false
                    return
                }
                igs_engine_get_stats(h, &s)
                stats = s
                updatePreviewFrame(handle: h)
                try? await Task.sleep(nanoseconds: 5_000_000)
            }
        }
    }

    private func updatePreviewFrame(handle: IGSEngineHandle) {
        var cam = IGSCameraC()
        guard igs_engine_get_default_camera(handle, &cam) else { return }
        let pw: UInt32 = 480
        let ph: UInt32 = 360
        let sx = Float(pw) / Float(max(1, cam.width))
        let sy = Float(ph) / Float(max(1, cam.height))
        cam.width = pw
        cam.height = ph
        cam.fx *= sx
        cam.fy *= sy
        cam.cx = (cam.cx + 0.5) * sx - 0.5
        cam.cy = (cam.cy + 0.5) * sy - 0.5
        cam.tiles_x = (pw + 15) / 16
        cam.tiles_y = (ph + 15) / 16

        var rgba = [UInt8](repeating: 0, count: Int(pw * ph * 4))
        let ok = rgba.withUnsafeMutableBufferPointer { buf -> Bool in
            guard let ptr = buf.baseAddress else { return false }
            return igs_engine_render_rgba8(handle, &cam, 0.0, 0.0, 0.0, ptr)
        }
        guard ok else { return }

        let cs = CGColorSpaceCreateDeviceRGB()
        if let provider = CGDataProvider(data: Data(rgba) as CFData) {
            previewImage = CGImage(
                width: Int(pw),
                height: Int(ph),
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: Int(pw) * 4,
                space: cs,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: true,
                intent: .defaultIntent
            )
        }
    }
}

// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

import ARKit
import AVFoundation
import CoreImage
import Foundation
import simd

@MainActor
final class ARCaptureSession: NSObject, ObservableObject, ARSessionDelegate {
    @Published var isCapturing: Bool = false
    @Published var hasLiDAR: Bool = false
    @Published var keyframeCount: Int = 0
    @Published var seededPointCount: Int = 0
    @Published var isReady = false
    @Published var cameraDenied = false
    @Published var trackingStateText = "Move slowly around a stationary subject in good light."

    let arSession = ARSession()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private var lastKeyframePos: SIMD3<Float>? = nil
    private var lastKeyframeFwd: SIMD3<Float>? = nil
    private(set) var engineHandle: IGSEngineHandle? = nil

    override init() {
        super.init()
        arSession.delegate = self
        hasLiDAR = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
        var cfg = igs_default_config()
        cfg.max_gaussians = 350_000
        cfg.total_iterations = 900
        cfg.batch_steps = 6
        cfg.active_tiles_ratio = 0.65
        engineHandle = igs_engine_create(&cfg, nil)
    }

    deinit {
        if let h = engineHandle {
            igs_engine_destroy(h)
        }
    }

    func startCapture() async {
        guard let h = engineHandle, ARWorldTrackingConfiguration.isSupported else {
            trackingStateText = "This device requires AR world tracking and Metal."
            return
        }
        cameraDenied = !(await AVCaptureDevice.requestAccess(for: .video))
        guard !cameraDenied else {
            trackingStateText = "Allow camera access in Settings to begin."
            return
        }
        guard !Task.isCancelled, !isCapturing else { return }
        isReady = false
        igs_engine_clear_capture(h)
        keyframeCount = 0
        seededPointCount = 0
        lastKeyframePos = nil
        lastKeyframeFwd = nil

        let config = ARWorldTrackingConfiguration()
        config.planeDetection = [.horizontal, .vertical]
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) {
            config.frameSemantics.insert(.smoothedSceneDepth)
        } else if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            config.frameSemantics.insert(.sceneDepth)
        }

        arSession.run(config, options: [.resetTracking, .removeExistingAnchors])
        isCapturing = true
        trackingStateText = "Tracking active — move smoothly around target"
    }

    func stopAndFinalizeCapture() -> Bool {
        arSession.pause()
        isCapturing = false
        guard let h = engineHandle, keyframeCount >= 2 else {
            trackingStateText = "Capture at least two views from different positions."
            return false
        }
        let ok = igs_engine_finalize_capture(h)
        isReady = ok
        trackingStateText = ok
            ? "Ready to train (\(keyframeCount) views, \(seededPointCount) LiDAR splats)"
            : "Failed finalizing captured keyframes"
        return ok
    }

    nonisolated func session(_ session: ARSession, didFailWithError error: Error) {
        Task { @MainActor in
            self.isCapturing = false
            self.trackingStateText = error.localizedDescription
        }
    }

    nonisolated func session(_ session: ARSession, didUpdate frame: ARFrame) {
        Task { @MainActor in
            self.processFrame(frame)
        }
    }

    private func processFrame(_ frame: ARFrame) {
        guard isCapturing, let h = engineHandle else { return }
        guard case .normal = frame.camera.trackingState else {
            trackingStateText = "Initializing ARKit tracking..."
            return
        }

        let T = frame.camera.transform
        let pos = SIMD3<Float>(T.columns.3.x, T.columns.3.y, T.columns.3.z)
        let fwd = simd_normalize(SIMD3<Float>(-T.columns.2.x, -T.columns.2.y, -T.columns.2.z))

        // Select diverse keyframes separated by >= 8 cm translation or >= 10 deg parallax rotation
        if let prevPos = lastKeyframePos, let prevFwd = lastKeyframeFwd {
            let dist = simd_distance(pos, prevPos)
            let cosAngle = min(1.0, max(-1.0, simd_dot(fwd, prevFwd)))
            let angleDeg = acos(cosAngle) * 180.0 / .pi
            if dist < 0.08 && angleDeg < 10.0 {
                return
            }
        }

        guard let extracted = LiDARDepthSeeder.extractRGBA8AndSeeds(
            frame: frame,
            ciContext: ciContext
        ) else {
            return
        }

        var cam = extracted.camera
        let added = extracted.rgba8.withUnsafeBufferPointer { buf -> Bool in
            guard let ptr = buf.baseAddress else { return false }
            return igs_engine_add_captured_frame_rgba8(h, ptr, cam.width, cam.height, cam.width * 4, &cam)
        }
        guard added else { return }

        if !extracted.seeds.isEmpty {
            _ = extracted.seeds.withUnsafeBufferPointer { sBuf -> Bool in
                guard let sPtr = sBuf.baseAddress else { return false }
                return igs_engine_seed_points(h, sPtr, UInt32(extracted.seeds.count))
            }
            seededPointCount += extracted.seeds.count
        }

        lastKeyframePos = pos
        lastKeyframeFwd = fwd
        keyframeCount += 1
        trackingStateText = "Captured \(keyframeCount) keyframes (\(seededPointCount) LiDAR points)"
    }
}

// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

import AppKit
import Metal
import MetalKit
import SwiftUI

final class ViewerCameraController: ObservableObject {
    @Published var target: SIMD3<Float> = SIMD3<Float>(0, 0, 0)
    @Published var distance: Float = 3.5
    @Published var yaw: Float = 0.0
    @Published var pitch: Float = 0.15
    @Published var fovYDegrees: Float = 50.0
    @Published var measuredFPS: Double = 0.0

    private var pressedKeys: Set<UInt16> = []

    func resetToScene(center: SIMD3<Float>, extent: Float) {
        target = center
        distance = max(0.5, extent * 0.85)
        yaw = 0.0
        pitch = 0.18
    }

    func handleKey(code: UInt16, isDown: Bool) {
        if isDown {
            pressedKeys.insert(code)
        } else {
            pressedKeys.remove(code)
        }
    }

    func stepWASD(dt: Float) {
        guard !pressedKeys.isEmpty else { return }
        let speed = max(0.5, distance) * 1.5 * dt
        let forward = SIMD3<Float>(
            cos(pitch) * sin(yaw),
            -sin(pitch),
            cos(pitch) * cos(yaw)
        )
        let right = simd_normalize(simd_cross(SIMD3<Float>(0, -1, 0), forward))
        let up = SIMD3<Float>(0, -1, 0)

        // macOS virtual keyCodes: W=13, S=1, A=0, D=2, Q=12, E=14
        if pressedKeys.contains(13) { target += forward * speed }
        if pressedKeys.contains(1)  { target -= forward * speed }
        if pressedKeys.contains(0)  { target -= right * speed }
        if pressedKeys.contains(2)  { target += right * speed }
        if pressedKeys.contains(14) { target += up * speed }
        if pressedKeys.contains(12) { target -= up * speed }
    }

    func buildCameraC(width: UInt32, height: UInt32) -> IGSCameraC {
        let eyeOffset = SIMD3<Float>(
            -distance * cos(pitch) * sin(yaw),
             distance * sin(pitch),
            -distance * cos(pitch) * cos(yaw)
        )
        let eye = target + eyeOffset
        let fwd = simd_normalize(target - eye)
        let worldUp = SIMD3<Float>(0, -1, 0)
        let right = simd_normalize(simd_cross(fwd, worldUp))
        let down = simd_cross(fwd, right)

        let fy = Float(height) / (2.0 * tan(fovYDegrees * .pi / 360.0))
        let fx = fy
        let cx = Float(width) * 0.5 - 0.5
        let cy = Float(height) * 0.5 - 0.5

        var cam = IGSCameraC()
        cam.r00 = right.x; cam.r01 = right.y; cam.r02 = right.z
        cam.r10 = down.x;  cam.r11 = down.y;  cam.r12 = down.z
        cam.r20 = fwd.x;   cam.r21 = fwd.y;   cam.r22 = fwd.z

        cam.cam_x = eye.x; cam.cam_y = eye.y; cam.cam_z = eye.z
        cam.tx = -simd_dot(right, eye)
        cam.ty = -simd_dot(down, eye)
        cam.tz = -simd_dot(fwd, eye)

        cam.fx = fx; cam.fy = fy; cam.cx = cx; cam.cy = cy
        cam.tan_fovx = Float(width) / (2.0 * max(1.0, fx))
        cam.tan_fovy = Float(height) / (2.0 * max(1.0, fy))
        cam.z_near = 0.05
        cam.z_far = 2000.0
        cam.width = width
        cam.height = height
        cam.tiles_x = (width + 15) / 16
        cam.tiles_y = (height + 15) / 16
        return cam
    }
}

final class InteractiveMTKView: MTKView {
    weak var camController: ViewerCameraController?
    private var lastDragPoint: NSPoint = .zero

    override var acceptsFirstResponder: Bool { true }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        lastDragPoint = event.locationInWindow
    }

    override func rightMouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        lastDragPoint = event.locationInWindow
    }

    override func mouseDragged(with event: NSEvent) {
        guard let ctrl = camController else { return }
        let pt = event.locationInWindow
        let dx = Float(pt.x - lastDragPoint.x)
        let dy = Float(pt.y - lastDragPoint.y)
        lastDragPoint = pt

        ctrl.yaw += dx * 0.006
        ctrl.pitch = min(max(ctrl.pitch - dy * 0.006, -1.45), 1.45)
    }

    override func rightMouseDragged(with event: NSEvent) {
        guard let ctrl = camController else { return }
        let pt = event.locationInWindow
        let dx = Float(pt.x - lastDragPoint.x)
        let dy = Float(pt.y - lastDragPoint.y)
        lastDragPoint = pt

        let panScale = ctrl.distance * 0.0015
        let fwd = SIMD3<Float>(cos(ctrl.pitch) * sin(ctrl.yaw), -sin(ctrl.pitch), cos(ctrl.pitch) * cos(ctrl.yaw))
        let right = simd_normalize(simd_cross(fwd, SIMD3<Float>(0, -1, 0)))
        let down = simd_cross(fwd, right)
        ctrl.target -= right * (dx * panScale)
        ctrl.target += down * (dy * panScale)
    }

    override func scrollWheel(with event: NSEvent) {
        guard let ctrl = camController else { return }
        let factor = exp(-Float(event.scrollingDeltaY) * 0.015)
        ctrl.distance = min(max(ctrl.distance * factor, 0.1), 500.0)
    }

    override func keyDown(with event: NSEvent) {
        camController?.handleKey(code: event.keyCode, isDown: true)
    }

    override func keyUp(with event: NSEvent) {
        camController?.handleKey(code: event.keyCode, isDown: false)
    }
}

struct MetalSplatView: NSViewRepresentable {
    let engineHandle: IGSEngineHandle?
    @ObservedObject var cameraController: ViewerCameraController
    @Binding var isTrainingLive: Bool
    let splitMode: UInt32
    let splitRatio: Float
    let stepsPerFrame: UInt32
    let onFrameTick: () -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(parent: self)
    }

    func makeNSView(context: Context) -> InteractiveMTKView {
        let mtkView = InteractiveMTKView()
        mtkView.device = MTLCreateSystemDefaultDevice()
        mtkView.colorPixelFormat = .rgba8Unorm
        mtkView.framebufferOnly = false
        mtkView.preferredFramesPerSecond = 120 // 120Hz ProMotion
        mtkView.isPaused = false
        mtkView.enableSetNeedsDisplay = false
        mtkView.camController = cameraController
        mtkView.delegate = context.coordinator
        return mtkView
    }

    func updateNSView(_ nsView: InteractiveMTKView, context: Context) {
        context.coordinator.parent = self
        nsView.camController = cameraController
    }

    final class Coordinator: NSObject, MTKViewDelegate {
        var parent: MetalSplatView
        private var rgbaScratch: [UInt8] = []
        private var presentQueue: MTLCommandQueue? = nil
        private var lastTimestamp: CFAbsoluteTime = CFAbsoluteTimeGetCurrent()

        init(parent: MetalSplatView) {
            self.parent = parent
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            let now = CFAbsoluteTimeGetCurrent()
            let dt = max(1e-4, now - lastTimestamp)
            lastTimestamp = now
            parent.cameraController.stepWASD(dt: Float(dt))

            let instFPS = 1.0 / dt
            parent.cameraController.measuredFPS = parent.cameraController.measuredFPS == 0
                ? instFPS
                : (0.9 * parent.cameraController.measuredFPS + 0.1 * instFPS)

            guard let handle = parent.engineHandle,
                  let drawable = view.currentDrawable else {
                return
            }

            if parent.isTrainingLive {
                var st = IGSEngineStatsC()
                igs_engine_get_stats(handle, &st)
                if st.train_views > 0 && st.current_iteration < st.total_iterations {
                    _ = igs_engine_train_steps(handle, parent.stepsPerFrame)
                    igs_engine_get_stats(handle, &st)
                    if st.current_iteration >= st.total_iterations {
                        var p: Float = 0
                        var s: Float = 0
                        _ = igs_engine_evaluate_holdout(handle, &p, &s)
                        DispatchQueue.main.async {
                            self.parent.isTrainingLive = false
                        }
                    }
                    parent.onFrameTick()
                } else {
                    DispatchQueue.main.async {
                        self.parent.isTrainingLive = false
                    }
                }
            }

            let tex = drawable.texture
            let w = UInt32(max(32, tex.width))
            let h = UInt32(max(32, tex.height))
            let byteCount = Int(w) * Int(h) * 4
            if rgbaScratch.count != byteCount {
                rgbaScratch = [UInt8](repeating: 0, count: byteCount)
            }

            var cam = parent.cameraController.buildCameraC(width: w, height: h)
            let ok = rgbaScratch.withUnsafeMutableBufferPointer { buf -> Bool in
                guard let base = buf.baseAddress else { return false }
                return igs_engine_render_comparison_rgba8(
                    handle, &cam, parent.splitMode, parent.splitRatio,
                    0.05, 0.06, 0.08, base
                )
            }

            if ok {
                rgbaScratch.withUnsafeBytes { raw in
                    guard let ptr = raw.baseAddress else { return }
                    tex.replace(
                        region: MTLRegionMake2D(0, 0, Int(w), Int(h)),
                        mipmapLevel: 0,
                        withBytes: ptr,
                        bytesPerRow: Int(w) * 4
                    )
                }
            }

            if presentQueue == nil {
                presentQueue = view.device?.makeCommandQueue()
            }
            if let queue = presentQueue,
               let cb = queue.makeCommandBuffer() {
                cb.present(drawable)
                cb.commit()
            }
        }
    }
}

// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

import Metal
import MetalKit
import SwiftUI
import UIKit
import simd

final class TouchOrbitState: ObservableObject {
    var center: SIMD3<Float> = .zero
    var radius: Float = 2.5
    var yaw: Float = 0.0
    var pitch: Float = 0.2

    func buildCamera(width: UInt32, height: UInt32) -> IGSCameraC {
        let eye = center + SIMD3<Float>(
            -radius * cos(pitch) * sin(yaw),
             radius * sin(pitch),
            -radius * cos(pitch) * cos(yaw)
        )
        let fwd = simd_normalize(center - eye)
        let worldUp = SIMD3<Float>(0, -1, 0)
        let right = simd_normalize(simd_cross(fwd, worldUp))
        let down = simd_cross(fwd, right)

        let fy = Float(height) / (2.0 * tan(55.0 * Float.pi / 360.0))
        let fx = fy

        var cam = IGSCameraC()
        cam.r00 = right.x; cam.r01 = right.y; cam.r02 = right.z
        cam.r10 = down.x;  cam.r11 = down.y;  cam.r12 = down.z
        cam.r20 = fwd.x;   cam.r21 = fwd.y;   cam.r22 = fwd.z
        cam.cam_x = eye.x; cam.cam_y = eye.y; cam.cam_z = eye.z
        cam.tx = -simd_dot(right, eye)
        cam.ty = -simd_dot(down, eye)
        cam.tz = -simd_dot(fwd, eye)
        cam.fx = fx; cam.fy = fy
        cam.cx = Float(width) * 0.5 - 0.5
        cam.cy = Float(height) * 0.5 - 0.5
        cam.tan_fovx = Float(width) / (2.0 * max(1.0, fx))
        cam.tan_fovy = Float(height) / (2.0 * max(1.0, fy))
        cam.z_near = 0.05
        cam.z_far = 500.0
        cam.width = width
        cam.height = height
        cam.tiles_x = (width + 15) / 16
        cam.tiles_y = (height + 15) / 16
        return cam
    }
}

struct iOSSplatMTKView: UIViewRepresentable {
    let engineHandle: IGSEngineHandle?
    @ObservedObject var orbit: TouchOrbitState

    func makeCoordinator() -> Coordinator {
        Coordinator(parent: self)
    }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        view.device = MTLCreateSystemDefaultDevice()
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = false
        view.preferredFramesPerSecond = 120
        view.delegate = context.coordinator

        let pan = UIPanGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handlePan(_:)))
        let pinch = UIPinchGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handlePinch(_:)))
        view.addGestureRecognizer(pan)
        view.addGestureRecognizer(pinch)
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        context.coordinator.parent = self
    }

    final class Coordinator: NSObject, MTKViewDelegate {
        var parent: iOSSplatMTKView
        private var rgbaBuf: [UInt8] = []
        private var presenter: FramePresenter?
        private var lastPan: CGPoint = .zero

        init(parent: iOSSplatMTKView) {
            self.parent = parent
        }

        @objc func handlePan(_ gr: UIPanGestureRecognizer) {
            let pt = gr.translation(in: gr.view)
            if gr.state == .began { lastPan = .zero }
            let dx = Float(pt.x - lastPan.x)
            let dy = Float(pt.y - lastPan.y)
            lastPan = pt
            parent.orbit.yaw += dx * 0.007
            parent.orbit.pitch = min(max(parent.orbit.pitch - dy * 0.007, -1.4), 1.4)
        }

        @objc func handlePinch(_ gr: UIPinchGestureRecognizer) {
            guard gr.scale > 0 else { return }
            parent.orbit.radius = min(max(parent.orbit.radius / Float(gr.scale), 0.15), 80.0)
            gr.scale = 1.0
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            guard let handle = parent.engineHandle,
                  let drawable = view.currentDrawable else { return }

            let tex = drawable.texture
            guard tex.width >= 16, tex.height >= 16 else { return }
            let w = UInt32(tex.width)
            let h = UInt32(tex.height)
            let needed = Int(w * h * 4)
            if rgbaBuf.count != needed {
                rgbaBuf = [UInt8](repeating: 0, count: needed)
            }

            var cam = parent.orbit.buildCamera(width: w, height: h)
            let ok = rgbaBuf.withUnsafeMutableBufferPointer { ptr -> Bool in
                guard let base = ptr.baseAddress else { return false }
                return igs_engine_render_rgba8(handle, &cam, 0.04, 0.05, 0.07, base)
            }
            guard ok else { return }
            if presenter == nil { presenter = FramePresenter(view.device) }
            presenter?.present(rgbaBuf, on: drawable)
        }
    }
}

struct ViewerView: View {
    @ObservedObject var captureSession: ARCaptureSession
    @StateObject private var orbit = TouchOrbitState()
    @State private var exportedURL: URL? = nil

    var body: some View {
        NavigationStack {
            Group {
                if !captureSession.isReady {
                    ContentUnavailableView("No Scene", systemImage: "cube.transparent", description: Text("Finish a capture to view and share the result."))
                } else {
                    ZStack(alignment: .bottom) {
                        iOSSplatMTKView(engineHandle: captureSession.engineHandle, orbit: orbit)
                            .ignoresSafeArea(edges: .bottom)

                        HStack(spacing: 12) {
                            Button("Export .ply") { exportFile(asSplat: false) }
                                .buttonStyle(.borderedProminent)
                            Button("Export .splat") { exportFile(asSplat: true) }
                                .buttonStyle(.bordered)
                            if let url = exportedURL {
                                ShareLink(item: url) {
                                    Label("Share", systemImage: "square.and.arrow.up")
                                }
                                .buttonStyle(.bordered)
                            }
                        }
                        .padding(12)
                        .background(.ultraThinMaterial)
                        .clipShape(RoundedRectangle(cornerRadius: 14))
                        .padding(.bottom, 20)
                    }
                }
            }
            .navigationTitle("3D Viewer")
            .navigationBarTitleDisplayMode(.inline)
            .onAppear {
                exportedURL = nil
                if let h = captureSession.engineHandle {
                    var s = IGSEngineStatsC()
                    igs_engine_get_stats(h, &s)
                    orbit.center = SIMD3<Float>(s.scene_center_x, s.scene_center_y, s.scene_center_z)
                    orbit.radius = max(0.5, s.scene_extent * 0.85)
                }
            }
        }
    }

    private func exportFile(asSplat: Bool) {
        guard let h = captureSession.engineHandle else { return }
        let ext = asSplat ? "splat" : "ply"
        let dst = FileManager.default.temporaryDirectory.appendingPathComponent("instantgs_export.\(ext)")
        let ok = asSplat
            ? igs_engine_export_splat(h, dst.path)
            : igs_engine_export_ply(h, dst.path)
        if ok {
            exportedURL = dst
        }
    }
}

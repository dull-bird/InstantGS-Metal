// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

import ARKit
import CoreImage
import CoreVideo
import Foundation
import simd

/// Unprojects ARKit LiDAR depth maps + camera intrinsics into world-space colored seed splats
/// and converts ARKit camera poses (Y-up, -Z forward) into calibrated COLMAP pinhole conventions
/// (Y-down, +Z forward) with exact principal point scaling.
enum LiDARDepthSeeder {
    // Flip Y and Z axes to map ARKit camera coordinates -> COLMAP pinhole camera coordinates
    private static let arkitToColmapFlip = simd_float4x4(
        SIMD4<Float>(1,  0,  0, 0),
        SIMD4<Float>(0, -1,  0, 0),
        SIMD4<Float>(0,  0, -1, 0),
        SIMD4<Float>(0,  0,  0, 1)
    )

    static func makeColmapCamera(from arCamera: ARCamera, targetWidth: UInt32, targetHeight: UInt32) -> IGSCameraC {
        let camToWorldARKit = arCamera.transform
        let camToWorldColmap = simd_mul(camToWorldARKit, arkitToColmapFlip)
        let worldToCam = simd_inverse(camToWorldColmap)

        let res = arCamera.imageResolution
        let sx = Float(targetWidth) / Float(max(1.0, res.width))
        let sy = Float(targetHeight) / Float(max(1.0, res.height))

        let K = arCamera.intrinsics
        let fx = K.columns.0.x * sx
        let fy = K.columns.1.y * sy
        let cx = (K.columns.2.x + 0.5) * sx - 0.5
        let cy = (K.columns.2.y + 0.5) * sy - 0.5

        var out = IGSCameraC()
        // simd_float4x4 is column-major
        out.r00 = worldToCam.columns.0.x
        out.r01 = worldToCam.columns.1.x
        out.r02 = worldToCam.columns.2.x
        out.tx  = worldToCam.columns.3.x

        out.r10 = worldToCam.columns.0.y
        out.r11 = worldToCam.columns.1.y
        out.r12 = worldToCam.columns.2.y
        out.ty  = worldToCam.columns.3.y

        out.r20 = worldToCam.columns.0.z
        out.r21 = worldToCam.columns.1.z
        out.r22 = worldToCam.columns.2.z
        out.tz  = worldToCam.columns.3.z

        let eye = camToWorldColmap.columns.3
        out.cam_x = eye.x
        out.cam_y = eye.y
        out.cam_z = eye.z

        out.fx = fx
        out.fy = fy
        out.cx = cx
        out.cy = cy
        out.tan_fovx = Float(targetWidth) / (2.0 * max(1.0, fx))
        out.tan_fovy = Float(targetHeight) / (2.0 * max(1.0, fy))
        out.z_near = 0.08
        out.z_far = 50.0
        out.width = targetWidth
        out.height = targetHeight
        out.tiles_x = (targetWidth + 15) / 16
        out.tiles_y = (targetHeight + 15) / 16
        return out
    }

    static func extractRGBA8AndSeeds(
        frame: ARFrame,
        ciContext: CIContext,
        targetWidth: UInt32 = 960,
        targetHeight: UInt32 = 720,
        maxSeedsPerFrame: Int = 2048
    ) -> (rgba8: [UInt8], camera: IGSCameraC, seeds: [IGSSeedPointC])? {
        let cam = makeColmapCamera(from: frame.camera, targetWidth: targetWidth, targetHeight: targetHeight)

        let ciImg = CIImage(cvPixelBuffer: frame.capturedImage)
        let scaleX = CGFloat(targetWidth) / max(1.0, ciImg.extent.width)
        let scaleY = CGFloat(targetHeight) / max(1.0, ciImg.extent.height)
        let scaled = ciImg.transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))

        var rgba = [UInt8](repeating: 0, count: Int(targetWidth * targetHeight * 4))
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        rgba.withUnsafeMutableBytes { rawBuf in
            guard let ptr = rawBuf.baseAddress else { return }
            ciContext.render(
                scaled,
                toBitmap: ptr,
                rowBytes: Int(targetWidth) * 4,
                bounds: CGRect(x: 0, y: 0, width: Int(targetWidth), height: Int(targetHeight)),
                format: .RGBA8,
                colorSpace: colorSpace
            )
        }

        var seeds: [IGSSeedPointC] = []
        let depthData = frame.smoothedSceneDepth ?? frame.sceneDepth
        guard let depthMap = depthData?.depthMap else {
            return (rgba, cam, seeds)
        }
        let confMap = depthData?.confidenceMap

        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        if let cm = confMap { CVPixelBufferLockBaseAddress(cm, .readOnly) }
        defer {
            if let cm = confMap { CVPixelBufferUnlockBaseAddress(cm, .readOnly) }
            CVPixelBufferUnlockBaseAddress(depthMap, .readOnly)
        }

        let dw = CVPixelBufferGetWidth(depthMap)
        let dh = CVPixelBufferGetHeight(depthMap)
        guard let depthBase = CVPixelBufferGetBaseAddress(depthMap) else {
            return (rgba, cam, seeds)
        }
        let depthStride = CVPixelBufferGetBytesPerRow(depthMap) / MemoryLayout<Float32>.size
        let depthPtr = depthBase.assumingMemoryBound(to: Float32.self)

        var confPtr: UnsafePointer<UInt8>? = nil
        var confStride = 0
        if let cm = confMap, let cBase = CVPixelBufferGetBaseAddress(cm) {
            confPtr = UnsafePointer(cBase.assumingMemoryBound(to: UInt8.self))
            confStride = CVPixelBufferGetBytesPerRow(cm)
        }

        let stepY = max(2, dh / 48)
        let stepX = max(2, dw / 64)
        seeds.reserveCapacity(maxSeedsPerFrame)

        for dy in stride(from: stepY / 2, to: dh, by: stepY) {
            for dx in stride(from: stepX / 2, to: dw, by: stepX) {
                if seeds.count >= maxSeedsPerFrame { break }
                if let cp = confPtr {
                    // ARConfidenceLevel.medium == 1, .high == 2
                    if cp[dy * confStride + dx] < 1 { continue }
                }
                let z = depthPtr[dy * depthStride + dx]
                if !z.isFinite || z < 0.12 || z > 12.0 { continue }

                let uNorm = (Float(dx) + 0.5) / Float(dw)
                let vNorm = (Float(dy) + 0.5) / Float(dh)
                let uPx = min(Float(targetWidth - 1), max(0.0, uNorm * Float(targetWidth) - 0.5))
                let vPx = min(Float(targetHeight - 1), max(0.0, vNorm * Float(targetHeight) - 0.5))

                // Unproject through calibrated COLMAP camera frame -> world coordinates
                let xc = (uPx - cam.cx) * z / cam.fx
                let yc = (vPx - cam.cy) * z / cam.fy
                let zc = z

                let tx = xc - cam.tx
                let ty = yc - cam.ty
                let tz = zc - cam.tz
                let wx = cam.r00 * tx + cam.r10 * ty + cam.r20 * tz
                let wy = cam.r01 * tx + cam.r11 * ty + cam.r21 * tz
                let wz = cam.r02 * tx + cam.r12 * ty + cam.r22 * tz

                let ix = Int(uPx.rounded())
                let iy = Int(vPx.rounded())
                let cIdx = (iy * Int(targetWidth) + ix) * 4
                let r = Float(rgba[cIdx + 0]) / 255.0
                let g = Float(rgba[cIdx + 1]) / 255.0
                let b = Float(rgba[cIdx + 2]) / 255.0

                let worldPixelSize = max(1e-4, 2.0 * z / max(cam.fx, cam.fy))
                var pt = IGSSeedPointC()
                pt.x = wx; pt.y = wy; pt.z = wz
                pt.r = r;  pt.g = g;  pt.b = b
                pt.log_scale = log(worldPixelSize)
                seeds.append(pt)
            }
        }

        return (rgba, cam, seeds)
    }
}

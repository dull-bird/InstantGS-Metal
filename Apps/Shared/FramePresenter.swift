// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

import CoreImage
import MetalKit

/// The engine returns RGBA bytes. Let Core Image convert them into the
/// display's native BGRA drawable without a CPU write to a private texture.
final class FramePresenter {
    private let queue: MTLCommandQueue
    private let context: CIContext
    private let colorSpace = CGColorSpaceCreateDeviceRGB()

    init?(_ device: MTLDevice?) {
        guard let queue = device?.makeCommandQueue() else { return nil }
        self.queue = queue
        context = CIContext(mtlCommandQueue: queue, options: [.cacheIntermediates: false])
    }

    func present(_ rgba: [UInt8], on drawable: CAMetalDrawable) {
        let texture = drawable.texture
        guard let buffer = queue.makeCommandBuffer(),
              rgba.count == texture.width * texture.height * 4 else { return }
        let image = CIImage(bitmapData: Data(rgba), bytesPerRow: texture.width * 4,
                            size: CGSize(width: texture.width, height: texture.height),
                            format: .RGBA8, colorSpace: colorSpace)
        context.render(image, to: texture, commandBuffer: buffer, bounds: image.extent, colorSpace: colorSpace)
        buffer.present(drawable)
        buffer.commit()
    }
}

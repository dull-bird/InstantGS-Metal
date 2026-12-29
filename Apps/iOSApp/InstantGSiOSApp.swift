// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

import ARKit
import RealityKit
import SwiftUI

@main
struct InstantGSiOSApp: App {
    @StateObject private var captureSession = ARCaptureSession()
    @State private var selectedTab: Int = 0

    var body: some SwiftUI.Scene {
        WindowGroup {
            TabView(selection: $selectedTab) {
                ARCaptureScreen(captureSession: captureSession, selectedTab: $selectedTab)
                    .tabItem {
                        Label("LiDAR Capture", systemImage: "camera.viewfinder")
                    }
                    .tag(0)

                TrainerView(captureSession: captureSession, activeTab: $selectedTab)
                    .tabItem {
                        Label("Train", systemImage: "bolt.circle")
                    }
                    .tag(1)

                ViewerView(captureSession: captureSession)
                    .tabItem {
                        Label("3D Viewer", systemImage: "cube.transparent")
                    }
                    .tag(2)
            }
        }
    }
}

struct ARCameraPreviewRepresentable: UIViewRepresentable {
    let session: ARSession

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView()
        view.session = session
        view.automaticallyUpdatesLighting = true
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}

struct ARCaptureScreen: View {
    @ObservedObject var captureSession: ARCaptureSession
    @Binding var selectedTab: Int

    var body: some View {
        ZStack(alignment: .bottom) {
            ARCameraPreviewRepresentable(session: captureSession.arSession)
                .ignoresSafeArea()

            VStack(spacing: 12) {
                HStack {
                    Image(systemName: captureSession.hasLiDAR ? "sensor.tag.radiowaves.forward.fill" : "camera")
                    Text(captureSession.hasLiDAR ? "ARKit + LiDAR Depth Active" : "ARKit Camera Tracking")
                        .font(.caption.weight(.semibold))
                }
                Text(captureSession.trackingStateText)
                    .font(.caption2)
                    .multilineTextAlignment(.center)

                HStack(spacing: 16) {
                    if !captureSession.isCapturing {
                        Button("Start Capture") {
                            captureSession.startCapture()
                        }
                        .buttonStyle(.borderedProminent)
                    } else {
                        Button("Finish & Train") {
                            if captureSession.stopAndFinalizeCapture() {
                                selectedTab = 1
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.green)
                    }
                }
            }
            .padding(16)
            .background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 18))
            .padding(.bottom, 24)
            .padding(.horizontal, 16)
        }
    }
}

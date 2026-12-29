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
                        Label("Capture", systemImage: "camera.viewfinder")
                    }
                    .tag(0)

                TrainerView(captureSession: captureSession, activeTab: $selectedTab)
                    .tabItem {
                        Label("Train", systemImage: "bolt.circle")
                    }
                    .tag(1)

                ViewerView(captureSession: captureSession)
                    .tabItem {
                        Label("Viewer", systemImage: "cube.transparent")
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
    @Environment(\.openURL) private var openURL
    @State private var request: Task<Void, Never>?
    @State private var confirmReset = false

    private func start() {
        request = Task {
            await captureSession.startCapture()
            request = nil
        }
    }

    var body: some View {
        ZStack(alignment: .bottom) {
            if captureSession.isCapturing {
                ARCameraPreviewRepresentable(session: captureSession.arSession).ignoresSafeArea()
            } else {
                ContentUnavailableView {
                    Label(captureSession.isReady ? "Capture Complete" : "Capture a Scene", systemImage: "viewfinder")
                } description: {
                    Text("Keep the subject centered as you walk around it. Capture overlapping views from different angles.")
                }
                .padding(.bottom, 140)
            }

            VStack(spacing: 12) {
                HStack {
                    Image(systemName: captureSession.hasLiDAR ? "sensor.tag.radiowaves.forward.fill" : "camera")
                    Text(captureSession.hasLiDAR ? "LiDAR available" : "Camera tracking")
                        .font(.caption.weight(.semibold))
                }
                Text(captureSession.trackingStateText)
                    .font(.caption2)
                    .multilineTextAlignment(.center)

                HStack(spacing: 16) {
                    if !captureSession.isCapturing {
                        if captureSession.cameraDenied {
                            Button("Settings") {
                                if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
                            }
                        }
                        Button(captureSession.isReady ? "New Capture" : "Start Capture") {
                            if captureSession.isReady { confirmReset = true } else { start() }
                        }
                        .disabled(request != nil)
                        .buttonStyle(.borderedProminent)
                        .confirmationDialog("Replace this capture?", isPresented: $confirmReset) {
                            Button("Replace Capture", role: .destructive) { start() }
                        } message: { Text("Export your model first if you want to keep it.") }
                    } else {
                        Button("Finish Capture") {
                            if captureSession.stopAndFinalizeCapture() {
                                selectedTab = 1
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(captureSession.keyframeCount < 2)
                    }
                }
            }
            .padding(16)
            .background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 18))
            .padding(.bottom, 24)
            .padding(.horizontal, 16)
        }
        .onDisappear {
            request?.cancel()
            if captureSession.isCapturing { _ = captureSession.stopAndFinalizeCapture() }
        }
    }
}

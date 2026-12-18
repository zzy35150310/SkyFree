// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "thunder-agentd",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "ThunderCore", targets: ["ThunderCore"]),
        .executable(name: "thunder-agentd", targets: ["thunder-agentd"])
    ],
    targets: [
        .target(
            name: "ThunderCore",
            path: "Sources/ThunderCore",
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("ApplicationServices"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("Carbon"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("CoreImage"),
                .linkedFramework("CoreMedia"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("ImageIO"),
                .linkedFramework("ScreenCaptureKit"),
                .linkedFramework("UniformTypeIdentifiers")
            ]
        ),
        .executableTarget(
            name: "thunder-agentd",
            dependencies: ["ThunderCore"],
            path: "Sources/thunder-agentd"
        ),
        .testTarget(
            name: "ThunderCoreTests",
            dependencies: ["ThunderCore"],
            path: "Tests/ThunderCoreTests"
        )
    ]
)

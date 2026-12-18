// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "thunder-agentd",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "ThunderCore", targets: ["ThunderCore"]),
        .executable(name: "thunder-agentd", targets: ["thunder-agentd"]),
        .executable(name: "thunder-voice", targets: ["thunder-voice"])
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
                .linkedFramework("Speech"),
                .linkedFramework("UniformTypeIdentifiers")
            ]
        ),
        .executableTarget(
            name: "thunder-agentd",
            dependencies: ["ThunderCore"],
            path: "Sources/thunder-agentd"
        ),
        .executableTarget(
            name: "thunder-voice",
            dependencies: ["ThunderCore"],
            path: "Sources/thunder-voice",
            exclude: ["Info.plist"],
            linkerSettings: [
                .unsafeFlags([
                    "-Xlinker", "-sectcreate",
                    "-Xlinker", "__TEXT",
                    "-Xlinker", "__info_plist",
                    "-Xlinker", "Sources/thunder-voice/Info.plist"
                ])
            ]
        ),
        .testTarget(
            name: "ThunderCoreTests",
            dependencies: ["ThunderCore"],
            path: "Tests/ThunderCoreTests"
        )
    ]
)

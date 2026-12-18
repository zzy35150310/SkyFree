// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "ThunderAgentMenuBar",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "ThunderAgentMenuBar", targets: ["ThunderAgentMenuBar"]),
        .library(name: "ThunderAgentCore", targets: ["ThunderAgentCore"])
    ],
    targets: [
        .target(
            name: "ThunderAgentCore",
            path: "Sources/ThunderAgentCore"
        ),
        .executableTarget(
            name: "ThunderAgentMenuBar",
            dependencies: ["ThunderAgentCore"],
            path: "Sources/ThunderAgentMenuBar"
        ),
        .testTarget(
            name: "ThunderAgentCoreTests",
            dependencies: ["ThunderAgentCore"],
            path: "Tests/ThunderAgentCoreTests"
        )
    ],
    swiftLanguageVersions: [.v5]
)

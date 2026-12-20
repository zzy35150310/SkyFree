// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "ThunderAgentMenuBar",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "SkyFree", targets: ["SkyFree"]),
        .executable(name: "ThunderAgentMenuBar", targets: ["ThunderAgentMenuBar"]),
        .library(name: "ThunderAgentCore", targets: ["ThunderAgentCore"])
    ],
    dependencies: [
        .package(path: "../../native")
    ],
    targets: [
        .target(
            name: "ThunderAgentCore",
            path: "Sources/ThunderAgentCore"
        ),
        .executableTarget(
            name: "SkyFree",
            dependencies: ["ThunderAgentCore", .product(name: "ThunderCore", package: "native")],
            path: "Sources/SkyFree"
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

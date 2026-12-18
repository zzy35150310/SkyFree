// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "ThunderAgentMenuBar",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "ThunderAgentMenuBar", targets: ["ThunderAgentMenuBar"])
    ],
    targets: [
        .executableTarget(
            name: "ThunderAgentMenuBar",
            path: "Sources/ThunderAgentMenuBar"
        )
    ],
    swiftLanguageVersions: [.v5]
)

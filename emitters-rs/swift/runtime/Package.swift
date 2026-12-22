// swift-tools-version: 5.9
//
// FaberRuntime — Swift runtime package for Faber-generated Swift code.
//
// S6-U1 package identity (faber-target-runtime inventory §7): the recorded
// default is the SwiftPM package at `faber/runtime/swift/`, product/module
// `FaberRuntime`, materialized via core-support. Generated Swift (HIR-Swift
// emit) imports this module instead of inlining the `FaberRuntimeError`
// wrapper surface (S6-U2).
//
// The package has no dependencies; generated projects link it either from a
// checked-out path dependency or from the materialized core-support root.

import PackageDescription

let package = Package(
    name: "FaberRuntime",
    // Emitted Swift lowers ordinary `int` arithmetic to `Int128` (macOS 15,
    // iOS 18, tvOS 18, watchOS 11, visionOS 2). The regex namespace uses
    // Swift's native `Regex` (macOS 13 / iOS 16). Version-string forms keep
    // swift-tools-version 5.9 compatibility while expressing the exact floor.
    platforms: [
        .macOS("15.0"),
        .iOS("18.0"),
        .tvOS("18.0"),
        .watchOS("11.0"),
        .visionOS("2.0"),
    ],
    products: [
        .library(name: "FaberRuntime", targets: ["FaberRuntime"])
    ],
    targets: [
        .target(name: "FaberRuntime"),
        .executableTarget(
            name: "MagnusParity",
            dependencies: ["FaberRuntime"]
        ),
        .testTarget(
            name: "FaberRuntimeTests",
            dependencies: ["FaberRuntime"]
        ),
    ]
)

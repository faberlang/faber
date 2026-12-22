import FaberRuntime
import Foundation

private func debugName(_ error: MagnusError) -> String {
  switch error {
  case .divisionByZero: return "DivisionByZero"
  case .negativeExponent: return "NegativeExponent"
  case .negativeShift: return "NegativeShift"
  case .notFinite: return "NotFinite"
  case .malformed: return "Malformed"
  case .ceilingExceeded: return "CeilingExceeded"
  case .unrepresentable: return "Unrepresentable"
  }
}

var cases = 0
var counts: [String: Int] = [:]
do {
  while let line = readLine() {
    let fields = line.split(separator: "|", omittingEmptySubsequences: false).map(String.init)
    guard fields.count == 5,
      let a = try? Magnus.parse(fields[1]),
      let b = try? Magnus.parse(fields[2]),
      let cap = UInt64(fields[3])
    else {
      throw MagnusError.malformed
    }
    let actual: String
    switch fields[0] {
    case "cmp":
      let result = a == b ? 0 : (a < b ? -1 : 1)
      actual = String(result)
    case "add": actual = (a + b).description
    case "sub": actual = (a - b).description
    case "mul": actual = (a * b).description
    case "mulwithin":
      do {
        actual = try a.multipliedWithin(b, ceilingBits: cap).description
      } catch let error as MagnusError {
        actual = "ERR:\(debugName(error))"
      }
    default:
      throw MagnusError.malformed
    }
    guard actual == fields[4] else {
      FileHandle.standardError.write(
        Data(
          "case \(cases) \(fields[0])(\(fields[1]),\(fields[2]); cap \(fields[3])): got \(actual) expected \(fields[4])\n"
            .utf8))
      exit(1)
    }
    cases += 1
    counts[fields[0], default: 0] += 1
  }
  let summary =
    "Swift Magnus differential: \(cases) cases passed; cmp=\(counts["cmp", default: 0]) add=\(counts["add", default: 0]) sub=\(counts["sub", default: 0]) mul=\(counts["mul", default: 0]) mulwithin=\(counts["mulwithin", default: 0])\n"
  FileHandle.standardError.write(Data(summary.utf8))
} catch {
  FileHandle.standardError.write(Data("Swift Magnus differential failed: \(error)\n".utf8))
  exit(1)
}

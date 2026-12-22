use super::Helper;
use std::process::Command;

#[test]
fn fault_write_single_thread_records_lowest_lane() {
    let dir = std::env::temp_dir().join(format!("kir-fault-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("fault.cpp");
    let binary = dir.join("fault");
    let shim = r#"
#include <atomic>
#include <cstdint>
#include <cassert>
using uint = unsigned int;
using ulong = uint64_t;
using namespace std;
#define device
namespace mem_flags { const int mem_device = 0; }
const int thread_scope_device = 0;
void atomic_thread_fence(int, memory_order order, int) { std::atomic_thread_fence(order); }
"#;
    let driver = r#"
int main() {
    atomic_uint f[6] = {};
    kir_fault_write(f, 9, 3, 0x12345678abcdef01ul);
    assert(f[0] == 3 && f[2] == 9 && f[4] == 0xabcdef01u && f[5] == 0x12345678u);
    kir_fault_write(f, 10, 4, 0);
    assert(f[0] == 3 && f[2] == 9 && f[4] == 0xabcdef01u && f[5] == 0x12345678u);
    kir_fault_write(f, 2, 5, 0xfedcba9876543210ul);
    assert(f[0] == 5 && f[2] == 2 && f[4] == 0x76543210u && f[5] == 0xfedcba98u);
}
"#;
    std::fs::write(
        &source,
        format!("{shim}{}{driver}", Helper::FaultWrite.text()),
    )
    .unwrap();
    let output = Command::new("clang++")
        .args(["-std=c++17", "-o"])
        .arg(&binary)
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(Command::new(&binary).status().unwrap().success());
    std::fs::remove_dir_all(dir).unwrap();
}

use radix_amd_hsaco::{HsacoKernel, HsacoModule, KernargField, KernelDescriptor};
use std::collections::BTreeMap;

fn field(name: &str, offset: u32, size: u32, kind: &str, space: Option<&str>) -> KernargField {
    KernargField {
        name: name.into(),
        offset,
        size,
        value_kind: kind.into(),
        address_space: space.map(str::to_string),
    }
}
fn module() -> HsacoModule {
    HsacoModule {
        ef_amdgpu_mach: 0x4c,
        target_triple: "amdgcn-amd-amdhsa--gfx942".into(),
        kernels: vec![
            HsacoKernel {
                name: "alpha".into(),
                code: vec![0xaa; 12],
                descriptor: KernelDescriptor {
                    group_segment_fixed_size: 64,
                    private_segment_fixed_size: 4,
                    kernarg_size: 24,
                    compute_pgm_rsrc1: 5 | (2 << 6),
                    compute_pgm_rsrc2: 4,
                    compute_pgm_rsrc3: 3,
                    kernel_code_properties: 8,
                    kernarg_preload: 0,
                },
                kernarg_segment_align: 8,
                wavefront_size: 64,
                sgpr_count: 24,
                vgpr_count: 16,
                agpr_count: 8,
                max_flat_workgroup_size: 256,
                uses_dynamic_stack: false,
                args: vec![
                    field("ptr", 0, 8, "global_buffer", Some("global")),
                    field("n", 8, 4, "by_value", None),
                    field("hidden", 16, 8, "hidden_block_count_x", None),
                ],
            },
            HsacoKernel {
                name: "beta".into(),
                code: vec![0xbb; 300],
                descriptor: KernelDescriptor {
                    group_segment_fixed_size: 512,
                    private_segment_fixed_size: 12,
                    kernarg_size: 16,
                    compute_pgm_rsrc1: 11 | (4 << 6),
                    compute_pgm_rsrc2: 4,
                    compute_pgm_rsrc3: 7,
                    kernel_code_properties: 0x808,
                    kernarg_preload: 0,
                },
                kernarg_segment_align: 16,
                wavefront_size: 64,
                sgpr_count: 40,
                vgpr_count: 32,
                agpr_count: 16,
                max_flat_workgroup_size: 128,
                uses_dynamic_stack: true,
                args: vec![
                    field("value", 0, 4, "by_value", None),
                    field("buffer", 8, 8, "global_buffer", Some("global")),
                ],
            },
        ],
    }
}

fn u16le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64le(b: &[u8], o: usize) -> usize {
    usize::try_from(u64::from_le_bytes(b[o..o + 8].try_into().unwrap())).unwrap()
}
fn cstr(b: &[u8], offset: usize) -> &str {
    let s = &b[offset..];
    std::str::from_utf8(&s[..s.iter().position(|&x| x == 0).unwrap()]).unwrap()
}

// A test-only decoder, separate from both the writer and the runtime parser.
#[derive(Debug, PartialEq)]
enum Value {
    Map(BTreeMap<String, Value>),
    Array(Vec<Value>),
    Str(String),
    Uint(u32),
    Bool(bool),
}
fn read_value(b: &[u8], pos: &mut usize) -> Value {
    fn byte(b: &[u8], p: &mut usize) -> u8 {
        let v = b[*p];
        *p += 1;
        v
    }
    fn be32(b: &[u8], p: &mut usize) -> u32 {
        let v = u32::from_be_bytes(b[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    }
    match byte(b, pos) {
        0xc2 => Value::Bool(false),
        0xc3 => Value::Bool(true),
        0xce => Value::Uint(be32(b, pos)),
        0xdb => {
            let n = be32(b, pos) as usize;
            let s = std::str::from_utf8(&b[*pos..*pos + n]).unwrap().to_owned();
            *pos += n;
            Value::Str(s)
        }
        0xdd => {
            let n = be32(b, pos);
            Value::Array((0..n).map(|_| read_value(b, pos)).collect())
        }
        0xdf => {
            let n = be32(b, pos);
            let mut m = BTreeMap::new();
            for _ in 0..n {
                let Value::Str(k) = read_value(b, pos) else {
                    panic!("key")
                };
                assert!(m.insert(k, read_value(b, pos)).is_none());
            }
            Value::Map(m)
        }
        _ => panic!("unexpected MessagePack marker"),
    }
}
fn map(v: &Value) -> &BTreeMap<String, Value> {
    let Value::Map(m) = v else { panic!("not map") };
    m
}
fn array(v: &Value) -> &[Value] {
    let Value::Array(a) = v else {
        panic!("not array")
    };
    a
}
fn s(v: &str) -> Value {
    Value::Str(v.into())
}
fn n(v: u32) -> Value {
    Value::Uint(v)
}

fn verify(b: &[u8], expected: &HsacoModule) {
    assert_eq!(&b[..9], b"\x7fELF\x02\x01\x01\x40\x03");
    assert_eq!(
        (u16le(b, 16), u16le(b, 18), u32le(b, 20), u32le(b, 48)),
        (3, 224, 1, expected.ef_amdgpu_mach | 0x500)
    );
    let ph = u64le(b, 32);
    assert_eq!(u16le(b, 54), 56);
    let mut loads = Vec::new();
    let mut note = None;
    let mut dynamic = None;
    for i in 0..usize::from(u16le(b, 56)) {
        let p = ph + i * 56;
        let kind = u32le(b, p);
        let flags = u32le(b, p + 4);
        let off = u64le(b, p + 8);
        let va = u64le(b, p + 16);
        let len = u64le(b, p + 32);
        let mem = u64le(b, p + 40);
        let alignment = u64le(b, p + 48);
        assert!(off.checked_add(len).unwrap() <= b.len());
        assert!(len <= mem);
        assert!(alignment.is_power_of_two());
        assert_eq!(off % alignment, va % alignment);
        if kind == 1 {
            assert!(matches!(flags, 4 | 5 | 6));
            assert_eq!(alignment, 4096);
            loads.push((off, va, len, flags));
        }
        if kind == 4 {
            assert_eq!(flags, 4);
            note = Some((off, len));
        }
        if kind == 2 {
            assert_eq!(flags, 6);
            dynamic = Some((off, len));
        }
    }
    assert_eq!(loads.len(), 3);
    let (note_off, note_len) = note.unwrap();
    let (dyn_off, dyn_len) = dynamic.unwrap();
    let contains = |off: usize, len: usize, flags: u32| {
        loads
            .iter()
            .any(|&(o, _, l, f)| f == flags && off >= o && off.checked_add(len).unwrap() <= o + l)
    };
    assert!(contains(note_off, note_len, 4));
    assert!(contains(dyn_off, dyn_len, 6));
    assert_eq!(u32le(b, note_off), 7);
    assert_eq!(u32le(b, note_off + 8), 32);
    assert_eq!(&b[note_off + 12..note_off + 19], b"AMDGPU\0");
    let desc = note_off + 20;
    let desc_len = u32le(b, note_off + 4) as usize;
    assert!(desc + desc_len <= note_off + note_len);
    let mut pos = 0;
    let metadata = read_value(&b[desc..desc + desc_len], &mut pos);
    assert_eq!(pos, desc_len);
    let root = map(&metadata);
    assert_eq!(root["amdhsa.version"], Value::Array(vec![n(1), n(2)]));
    assert_eq!(root["amdhsa.target"], s(&expected.target_triple));
    let kernels = array(&root["amdhsa.kernels"]);
    assert_eq!(kernels.len(), expected.kernels.len());
    let sh = u64le(b, 40);
    assert_eq!(u16le(b, 58), 64);
    let shnum = usize::from(u16le(b, 60));
    let shstr = sh + usize::from(u16le(b, 62)) * 64;
    let str_off = u64le(b, shstr + 24);
    let mut sections = BTreeMap::new();
    for i in 1..shnum {
        let p = sh + i * 64;
        let name = cstr(b, str_off + u32le(b, p) as usize);
        let off = u64le(b, p + 24);
        let size = u64le(b, p + 32);
        assert!(off.checked_add(size).unwrap() <= b.len());
        sections.insert(name, (i, off, size));
    }
    let (_, ro, ro_len) = sections[".rodata"];
    let (_, text, text_len) = sections[".text"];
    let (_, sym, sym_len) = sections[".dynsym"];
    let (_, strs, _) = sections[".dynstr"];
    assert_eq!(ro % 64, 0);
    assert_eq!(text % 256, 0);
    assert!(contains(ro, ro_len, 4));
    assert!(contains(text, text_len, 5));
    assert_eq!(sym_len, (1 + 2 * expected.kernels.len()) * 24);
    let (_, hash, hash_len) = sections[".hash"];
    let (_, _, str_len) = sections[".dynstr"];
    assert!(contains(sym, sym_len, 4));
    assert!(contains(hash, hash_len, 4));
    assert!(contains(strs, str_len, 4));
    assert_eq!(sections[".dynamic"].1, dyn_off);
    let mut tags = BTreeMap::new();
    for p in (dyn_off..dyn_off + dyn_len).step_by(16) {
        let tag = u64le(b, p);
        if tag == 0 {
            break;
        }
        assert!(tags.insert(tag, u64le(b, p + 8)).is_none());
    }
    assert_eq!(tags.get(&6), Some(&sym));
    assert_eq!(tags.get(&11), Some(&24));
    assert_eq!(tags.get(&5), Some(&strs));
    assert_eq!(tags.get(&10), Some(&str_len));
    assert_eq!(tags.get(&4), Some(&hash));
    let buckets = u32le(b, hash) as usize;
    let chains = u32le(b, hash + 4) as usize;
    assert!(buckets > 0);
    assert_eq!(chains * 24, sym_len);
    assert!(8 + (buckets + chains) * 4 <= hash_len);
    // Look up both symbols exactly as a SysV dynamic linker does.
    for k in &expected.kernels {
        for name in [k.name.clone(), format!("{}.kd", k.name)] {
            let mut h = 0u32;
            for c in name.bytes() {
                h = (h << 4).wrapping_add(u32::from(c));
                let g = h & 0xf000_0000;
                h ^= g >> 24;
                h &= !g;
            }
            let mut index = u32le(b, hash + 8 + (h as usize % buckets) * 4) as usize;
            let mut found = false;
            for _ in 0..chains {
                if index == 0 {
                    break;
                }
                assert!(index < chains);
                if cstr(b, strs + u32le(b, sym + index * 24) as usize) == name {
                    found = true;
                    break;
                }
                index = u32le(b, hash + 8 + buckets * 4 + index * 4) as usize;
            }
            assert!(found, "missing dynamic lookup for {name}");
        }
    }
    for (i, k) in expected.kernels.iter().enumerate() {
        let m = map(&kernels[i]);
        for (key, val) in [
            (".name", s(&k.name)),
            (".symbol", s(&format!("{}.kd", k.name))),
            (".kernarg_segment_size", n(k.descriptor.kernarg_size)),
            (".kernarg_segment_align", n(k.kernarg_segment_align)),
            (
                ".group_segment_fixed_size",
                n(k.descriptor.group_segment_fixed_size),
            ),
            (
                ".private_segment_fixed_size",
                n(k.descriptor.private_segment_fixed_size),
            ),
            (".wavefront_size", n(k.wavefront_size)),
            (".sgpr_count", n(k.sgpr_count)),
            (".vgpr_count", n(k.vgpr_count)),
            (".agpr_count", n(k.agpr_count)),
            (".max_flat_workgroup_size", n(k.max_flat_workgroup_size)),
            (".uses_dynamic_stack", Value::Bool(k.uses_dynamic_stack)),
        ] {
            assert_eq!(m[key], val, "{key}");
        }
        let args = array(&m[".args"]);
        assert_eq!(args.len(), k.args.len());
        for (arg, a) in args.iter().zip(&k.args) {
            let m = map(arg);
            assert_eq!(m[".name"], s(&a.name));
            assert_eq!(m[".offset"], n(a.offset));
            assert_eq!(m[".size"], n(a.size));
            assert_eq!(m[".value_kind"], s(&a.value_kind));
            assert_eq!(
                m.get(".address_space"),
                a.address_space.as_ref().map(|x| s(x)).as_ref()
            );
        }
        let func = sym + (1 + i * 2) * 24;
        let kd_sym = func + 24;
        assert_eq!(cstr(b, strs + u32le(b, func) as usize), k.name);
        assert_eq!(b[func + 4], 0x12);
        assert_eq!(u16le(b, func + 6) as usize, sections[".text"].0);
        let entry = u64le(b, func + 8);
        assert_eq!(entry % 256, 0);
        assert_eq!(u64le(b, func + 16), k.code.len());
        assert!(entry >= text && entry + k.code.len() <= text + text_len);
        assert_eq!(&b[entry..entry + k.code.len()], k.code);
        assert_eq!(
            cstr(b, strs + u32le(b, kd_sym) as usize),
            format!("{}.kd", k.name)
        );
        assert_eq!(b[kd_sym + 4], 0x11);
        assert_eq!(u16le(b, kd_sym + 6) as usize, sections[".rodata"].0);
        let kd = u64le(b, kd_sym + 8);
        assert_eq!(kd % 64, 0);
        assert_eq!(u64le(b, kd_sym + 16), 64);
        assert!(kd >= ro && kd + 64 <= ro + ro_len);
        assert_eq!(u32le(b, kd), k.descriptor.group_segment_fixed_size);
        assert_eq!(u32le(b, kd + 4), k.descriptor.private_segment_fixed_size);
        assert_eq!(u32le(b, kd + 8), k.descriptor.kernarg_size);
        assert_eq!(&b[kd + 12..kd + 16], &[0; 4]);
        assert_eq!(&b[kd + 24..kd + 44], &[0; 20]);
        assert_eq!(&b[kd + 60..kd + 64], &[0; 4]);
        let delta = i64::from_le_bytes(b[kd + 16..kd + 24].try_into().unwrap());
        assert_eq!(kd as i64 + delta, entry as i64);
        assert_eq!(u32le(b, kd + 44), k.descriptor.compute_pgm_rsrc3);
        assert_eq!(u32le(b, kd + 48), k.descriptor.compute_pgm_rsrc1);
        assert_eq!(u32le(b, kd + 52), k.descriptor.compute_pgm_rsrc2);
        // gfx942 allocates VGPRs and AGPRs in one pool of four-register
        // granules; ACCUM_OFFSET is the first AGPR, also in granules.
        let rsrc1 = u32le(b, kd + 48);
        let rsrc3 = u32le(b, kd + 44);
        let total_vgpr = ((rsrc1 & 0x3f) + 1) * 4;
        let accum_start = ((rsrc3 & 0x3f) + 1) * 4;
        let sgpr_alloc = (((rsrc1 >> 6) & 0xf) + 1) * 8;
        let Value::Uint(sgprs) = m[".sgpr_count"] else {
            panic!("SGPR count")
        };
        let Value::Uint(vgprs) = m[".vgpr_count"] else {
            panic!("VGPR count")
        };
        let Value::Uint(agprs) = m[".agpr_count"] else {
            panic!("AGPR count")
        };
        assert!(sgpr_alloc >= sgprs);
        assert!(accum_start >= vgprs);
        assert!(total_vgpr >= accum_start + agprs);
        assert_eq!(u16le(b, kd + 56), k.descriptor.kernel_code_properties);
        assert_eq!(u16le(b, kd + 58), k.descriptor.kernarg_preload);
    }
}

#[test]
fn two_kernel_full_image_and_consumer() {
    let module = module();
    let bytes = module.emit().unwrap();
    verify(&bytes, &module);
}

#[test]
fn large_image_spans_pages() {
    let mut m = module();
    m.kernels[0].code = vec![0x44; 9000];
    m.kernels[0].descriptor.kernarg_size = 2048;
    m.kernels[0].args.clear();
    for i in 0..128 {
        m.kernels[0]
            .args
            .push(field(&format!("argument_{i}"), i * 8, 8, "by_value", None));
    }
    let bytes = m.emit().unwrap();
    verify(&bytes, &m);
}

#[test]
fn descriptor_entry_offset_is_signed() {
    let d = KernelDescriptor {
        kernarg_preload: 0x1234,
        ..KernelDescriptor::default()
    };
    let bytes = d.encode(-256);
    assert_eq!(&bytes[16..24], &(-256_i64).to_le_bytes());
    assert_eq!(&bytes[58..60], &[0x34, 0x12]);
}

#[test]
fn mutations_are_detected() {
    let m = module();
    let b = m.emit().unwrap();
    verify(&b, &m);
    let mut cases = Vec::new();
    let mut v = b.clone();
    v[8] = 2;
    cases.push(v);
    let mut v = b.clone();
    v[64 + 32..64 + 40].copy_from_slice(&u64::MAX.to_le_bytes());
    cases.push(v);
    let sh = u64le(&b, 40);
    let ro = u64le(&b, sh + 5 * 64 + 24);
    let mut v = b.clone();
    v[ro + 16] ^= 1;
    cases.push(v);
    let mut v = b.clone();
    let needle = b"gfx942";
    let p = v.windows(needle.len()).position(|w| w == needle).unwrap();
    v[p + 5] = b'0';
    cases.push(v);
    let mut v = b.clone();
    v[64 + 56 + 4] = 4; // The code segment must be executable.
    cases.push(v);
    let mut v = b.clone();
    v[ro + 48] ^= 1; // Resource fields must agree with the manifest.
    cases.push(v);
    let mut v = b.clone();
    let sym = u64le(&b, sh + 2 * 64 + 24);
    v[sym + 24 + 4] = 0x11; // Function changed into an object.
    cases.push(v);
    let mut v = b.clone();
    let hash = u64le(&b, sh + 3 * 64 + 24);
    let buckets = u32le(&v, hash) as usize;
    v[hash + 8..hash + 8 + buckets * 4].fill(0); // No symbols reachable.
    cases.push(v);
    for case in cases {
        assert!(std::panic::catch_unwind(|| verify(&case, &m)).is_err());
    }
}

#[test]
fn rejects_bad_manifests() {
    let mut m = module();
    m.kernels[1].name = "alpha".into();
    assert!(m.emit().is_err());
    let mut m = module();
    m.kernels[1].name = "alpha.kd".into();
    assert!(m.emit().is_err());
    let mut m = module();
    m.kernels[0].args[1].offset = 4;
    assert!(m.emit().is_err());
    let mut m = module();
    m.kernels[0].args[0].offset = u32::MAX;
    assert!(m.emit().is_err());
    let mut m = module();
    m.kernels[0].kernarg_segment_align = 3;
    assert!(m.emit().is_err());
    let mut m = module();
    m.kernels[0].wavefront_size = 32;
    assert!(m.emit().is_err());
    let mut m = module();
    m.kernels[0].uses_dynamic_stack = true;
    assert!(m.emit().is_err());
    let mut m = module();
    m.target_triple = "amdgcn-amd-amdhsa--gfx900".into();
    assert!(m.emit().is_err());
    let mut m = module();
    m.target_triple.push_str(":xnack+");
    assert!(m.emit().is_err());
    let mut m = module();
    m.kernels.clear();
    assert!(m.emit().is_err());
}

#[test]
fn verifier_rejects_underallocated_registers_even_when_manifest_matches() {
    for (rsrc1, rsrc3) in [
        (2 | (2 << 6), 3),
        (3 | (2 << 6), 3),
        (5 | (1 << 6), 3),
        (5 | (2 << 6), 2),
    ] {
        let mut m = module();
        m.kernels[0].descriptor.compute_pgm_rsrc1 = rsrc1;
        m.kernels[0].descriptor.compute_pgm_rsrc3 = rsrc3;
        let b = m.emit().unwrap();
        assert!(std::panic::catch_unwind(|| verify(&b, &m)).is_err());
    }
}

#[test]
fn sysv_lookup_handles_multiple_buckets_and_collisions() {
    let mut m = module();
    let template = m.kernels[0].clone();
    for i in 0..40 {
        let mut k = template.clone();
        k.name = format!("kernel_{i}");
        m.kernels.push(k);
    }
    let b = m.emit().unwrap();
    verify(&b, &m);
    let sh = u64le(&b, 40);
    let hash = u64le(&b, sh + 3 * 64 + 24);
    let buckets = u32le(&b, hash) as usize;
    assert!(buckets > 1);
    let used = (0..buckets)
        .filter(|&i| u32le(&b, hash + 8 + i * 4) != 0)
        .count();
    assert!(used > 1 && used < m.kernels.len() * 2);
}

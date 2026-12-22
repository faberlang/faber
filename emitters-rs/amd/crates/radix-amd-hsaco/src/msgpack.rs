use crate::HsacoModule;

struct Writer(Vec<u8>);
impl Writer {
    fn map(&mut self, n: u32) {
        self.0.push(0xdf);
        self.0.extend(n.to_be_bytes());
    }
    fn array(&mut self, n: usize) {
        self.0.push(0xdd);
        self.0.extend((n as u32).to_be_bytes());
    }
    fn string(&mut self, s: &str) {
        self.0.push(0xdb);
        self.0.extend((s.len() as u32).to_be_bytes());
        self.0.extend(s.as_bytes());
    }
    fn uint(&mut self, n: u32) {
        self.0.push(0xce);
        self.0.extend(n.to_be_bytes());
    }
    fn pair_str(&mut self, k: &str, v: &str) {
        self.string(k);
        self.string(v);
    }
    fn pair_uint(&mut self, k: &str, v: u32) {
        self.string(k);
        self.uint(v);
    }
}

pub(crate) fn metadata(module: &HsacoModule) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.map(3);
    w.string("amdhsa.version");
    w.array(2);
    w.uint(1);
    w.uint(2);
    w.pair_str("amdhsa.target", &module.target_triple);
    w.string("amdhsa.kernels");
    w.array(module.kernels.len());
    for k in &module.kernels {
        w.map(13);
        w.pair_str(".name", &k.name);
        w.pair_str(".symbol", &format!("{}.kd", k.name));
        w.pair_uint(".kernarg_segment_size", k.descriptor.kernarg_size);
        w.pair_uint(".kernarg_segment_align", k.kernarg_segment_align);
        w.pair_uint(
            ".group_segment_fixed_size",
            k.descriptor.group_segment_fixed_size,
        );
        w.pair_uint(
            ".private_segment_fixed_size",
            k.descriptor.private_segment_fixed_size,
        );
        w.pair_uint(".wavefront_size", k.wavefront_size);
        w.pair_uint(".sgpr_count", k.sgpr_count);
        w.pair_uint(".vgpr_count", k.vgpr_count);
        w.pair_uint(".agpr_count", k.agpr_count);
        w.pair_uint(".max_flat_workgroup_size", k.max_flat_workgroup_size);
        w.string(".uses_dynamic_stack");
        w.0.push(if k.uses_dynamic_stack { 0xc3 } else { 0xc2 });
        w.string(".args");
        w.array(k.args.len());
        for arg in &k.args {
            w.map(if arg.address_space.is_some() { 5 } else { 4 });
            w.pair_str(".name", &arg.name);
            w.pair_uint(".offset", arg.offset);
            w.pair_uint(".size", arg.size);
            w.pair_str(".value_kind", &arg.value_kind);
            if let Some(space) = &arg.address_space {
                w.pair_str(".address_space", space);
            }
        }
    }
    w.0
}

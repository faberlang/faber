//! Precompiled host-target Norma CLIF archive and JIT symbol table.

pub mod policy;

include!(concat!(env!("OUT_DIR"), "/clif_std_prebuilt.rs"));

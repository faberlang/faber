// Generated library package crate root — no paths.entry file.
// Package units live in nested modules below.
#![allow(
    non_camel_case_types,
    non_snake_case,
    dead_code,
    unused_variables,
    unused_parens,
    clippy::all,
    clippy::pedantic
)]

pub mod leaf {
    #[derive(Clone, PartialEq, Eq, Hash)]
    pub enum Leaf {
        Fs,
        Stdio,
        Process,
        Clock,
        Entropy,
        Tcp,
        Http,
        Websocket,
        Machine,
    }
    impl faber::FaberZero for Leaf {
        fn faber_zero() -> Self {
            Self::Fs
        }
    }

    impl ::core::fmt::Debug for Leaf {
        fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
            match self {
                Self::Fs => f.write_str("Leaf.Fs"),
                Self::Stdio => f.write_str("Leaf.Stdio"),
                Self::Process => f.write_str("Leaf.Process"),
                Self::Clock => f.write_str("Leaf.Clock"),
                Self::Entropy => f.write_str("Leaf.Entropy"),
                Self::Tcp => f.write_str("Leaf.Tcp"),
                Self::Http => f.write_str("Leaf.Http"),
                Self::Websocket => f.write_str("Leaf.Websocket"),
                Self::Machine => f.write_str("Leaf.Machine"),
            }
        }
    }

    pub fn leaf_all() -> Vec<Leaf> {
        vec![
            Leaf::Fs.clone(),
            Leaf::Stdio.clone(),
            Leaf::Process.clone(),
            Leaf::Clock.clone(),
            Leaf::Entropy.clone(),
            Leaf::Tcp.clone(),
            Leaf::Http.clone(),
            Leaf::Websocket.clone(),
            Leaf::Machine.clone(),
        ]
    }

    pub fn leaf_as_str(p_leaf: Leaf) -> String {
        match p_leaf {
            Leaf::Fs => "fs".to_string(),
            Leaf::Stdio => "stdio".to_string(),
            Leaf::Process => "process".to_string(),
            Leaf::Clock => "clock".to_string(),
            Leaf::Entropy => "entropy".to_string(),
            Leaf::Tcp => "tcp".to_string(),
            Leaf::Http => "http".to_string(),
            Leaf::Websocket => "websocket".to_string(),
            Leaf::Machine => "machine".to_string(),
        }
    }

    pub(crate) fn route_prefix_before_sep(p_route: String) -> String {
        let l_by_colon: Vec<String> = {
            let j0: String = ":".to_string();
            p_route
                .split(j0.as_str())
                .map(|q| q.to_string())
                .collect::<Vec<_>>()
        };
        let l_by_slash: Vec<String> = {
            let j1: String = "/".to_string();
            faber::trap::some(l_by_colon.get(0usize).cloned(), faber::Trap::ListaIndex)
                .split(j1.as_str())
                .map(|q| q.to_string())
                .collect::<Vec<_>>()
        };
        faber::trap::some(l_by_slash.get(0usize).cloned(), faber::Trap::ListaIndex)
    }

    pub fn leaf_from_route(p_route: String) -> Option<Leaf> {
        if p_route == "processus:exi"
            || ({
                let a0: String = "runtime:".to_string();
                p_route.starts_with(a0.as_str())
            })
        {
            return None;
        }
        let l_prefix: String = route_prefix_before_sep(p_route.clone());
        match l_prefix.as_str() {
            "solum" => Some(Leaf::Fs),
            "seratura" => Some(Leaf::Fs),
            "package_fs" => Some(Leaf::Fs),
            "consolum" => Some(Leaf::Stdio),
            "processus" => Some(Leaf::Process),
            "tempus" => Some(Leaf::Clock),
            "aleator" => Some(Leaf::Entropy),
            "caelum" => Some(Leaf::Tcp),
            "http" => Some(Leaf::Http),
            "websocket" => Some(Leaf::Websocket),
            "machina" => Some(Leaf::Machine),
            _ => None,
        }
    }
}
pub mod target {

    #[derive(Clone, PartialEq, Eq, Hash)]
    pub enum Target {
        MirStepper,
        HirRust,
        HirTypeScript,
        HirGo,
        HirSwift,
        HirPython,
        HirC,
        HirFaber,
        HirFhir,
        MirWasm,
        MirClif,
        MirAmd,
        MirMetal,
        MirScena,
    }
    impl faber::FaberZero for Target {
        fn faber_zero() -> Self {
            Self::MirStepper
        }
    }

    impl ::core::fmt::Debug for Target {
        fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
            match self {
                Self::MirStepper => f.write_str("Target.MirStepper"),
                Self::HirRust => f.write_str("Target.HirRust"),
                Self::HirTypeScript => f.write_str("Target.HirTypeScript"),
                Self::HirGo => f.write_str("Target.HirGo"),
                Self::HirSwift => f.write_str("Target.HirSwift"),
                Self::HirPython => f.write_str("Target.HirPython"),
                Self::HirC => f.write_str("Target.HirC"),
                Self::HirFaber => f.write_str("Target.HirFaber"),
                Self::HirFhir => f.write_str("Target.HirFhir"),
                Self::MirWasm => f.write_str("Target.MirWasm"),
                Self::MirClif => f.write_str("Target.MirClif"),
                Self::MirAmd => f.write_str("Target.MirAmd"),
                Self::MirMetal => f.write_str("Target.MirMetal"),
                Self::MirScena => f.write_str("Target.MirScena"),
            }
        }
    }

    #[derive(Clone, PartialEq, Eq, Hash)]
    pub enum IntWidthAdmission {
        All,
        UpTo128AndInferredWide,
        PackedAndNative,
        NativeAndWide,
        NativeAndInferredWide,
        NativeAndExactInferred128,
        NativeOnly,
    }
    impl faber::FaberZero for IntWidthAdmission {
        fn faber_zero() -> Self {
            Self::All
        }
    }

    impl ::core::fmt::Debug for IntWidthAdmission {
        fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
            match self {
                Self::All => f.write_str("IntWidthAdmission.All"),
                Self::UpTo128AndInferredWide => {
                    f.write_str("IntWidthAdmission.UpTo128AndInferredWide")
                }
                Self::PackedAndNative => f.write_str("IntWidthAdmission.PackedAndNative"),
                Self::NativeAndWide => f.write_str("IntWidthAdmission.NativeAndWide"),
                Self::NativeAndInferredWide => {
                    f.write_str("IntWidthAdmission.NativeAndInferredWide")
                }
                Self::NativeAndExactInferred128 => {
                    f.write_str("IntWidthAdmission.NativeAndExactInferred128")
                }
                Self::NativeOnly => f.write_str("IntWidthAdmission.NativeOnly"),
            }
        }
    }

    #[derive(Clone, PartialEq, Eq, Hash)]
    pub enum PackageMirArtifactRoute {
        Scena,
    }
    impl faber::FaberZero for PackageMirArtifactRoute {
        fn faber_zero() -> Self {
            Self::Scena
        }
    }

    impl ::core::fmt::Debug for PackageMirArtifactRoute {
        fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
            match self {
                Self::Scena => f.write_str("PackageMirArtifactRoute.Scena"),
            }
        }
    }

    #[derive(Clone, PartialEq, Eq, Hash)]
    pub enum OutputMode {
        Application,
        Library,
    }
    impl faber::FaberZero for OutputMode {
        fn faber_zero() -> Self {
            Self::Application
        }
    }

    impl ::core::fmt::Debug for OutputMode {
        fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
            match self {
                Self::Application => f.write_str("OutputMode.Application"),
                Self::Library => f.write_str("OutputMode.Library"),
            }
        }
    }

    pub fn target_all() -> Vec<Target> {
        vec![
            Target::MirStepper.clone(),
            Target::HirRust.clone(),
            Target::HirTypeScript.clone(),
            Target::HirGo.clone(),
            Target::HirSwift.clone(),
            Target::HirPython.clone(),
            Target::HirC.clone(),
            Target::HirFaber.clone(),
            Target::HirFhir.clone(),
            Target::MirWasm.clone(),
            Target::MirClif.clone(),
            Target::MirAmd.clone(),
            Target::MirMetal.clone(),
            Target::MirScena.clone(),
        ]
    }

    pub fn target_device_targets() -> Vec<Target> {
        vec![Target::MirAmd.clone(), Target::MirMetal.clone()]
    }

    pub fn target_as_str(p_target: Target) -> String {
        match p_target {
            Target::MirStepper => "stepper".to_string(),
            Target::HirRust => "rust".to_string(),
            Target::HirTypeScript => "ts".to_string(),
            Target::HirGo => "go".to_string(),
            Target::HirSwift => "swift".to_string(),
            Target::HirPython => "python".to_string(),
            Target::HirC => "c".to_string(),
            Target::HirFaber => "faber".to_string(),
            Target::HirFhir => "fhir".to_string(),
            Target::MirWasm => "wasm-text".to_string(),
            Target::MirClif => "clif".to_string(),
            Target::MirAmd => "amd".to_string(),
            Target::MirMetal => "metal-text".to_string(),
            Target::MirScena => "scena".to_string(),
        }
    }

    pub fn target_availability_spellings(p_target: Target) -> Vec<String> {
        match p_target {
            Target::MirStepper => vec!["stepper".to_string(), "mir-stepper".to_string()],
            Target::HirRust => vec!["rs".to_string(), "rust".to_string()],
            Target::HirFaber => vec!["faber".to_string(), "fab".to_string()],
            Target::HirTypeScript => vec!["ts".to_string(), "typescript".to_string()],
            Target::HirGo => vec!["go".to_string()],
            Target::HirSwift => vec!["swift".to_string()],
            Target::HirPython => vec!["python".to_string()],
            Target::HirC => vec!["c".to_string()],
            Target::HirFhir => vec!["fhir".to_string()],
            Target::MirWasm => vec![
                "wasm".to_string(),
                "wasm-text".to_string(),
                "wat".to_string(),
            ],
            Target::MirClif => vec!["clif".to_string(), "cranelift".to_string()],
            Target::MirMetal => vec!["metal".to_string(), "metal-text".to_string()],
            Target::MirAmd => vec!["amd".to_string()],
            Target::MirScena => vec!["scena".to_string()],
        }
    }

    pub fn target_from_spelling(p_spelling: String) -> Option<Target> {
        for i0 in &(target_all()) {
            let l_target = i0.clone();
            if target_as_str(l_target.clone()) == p_spelling {
                return Some(l_target);
            }
        }
        None
    }

    pub fn target_is_source_language(p_target: Target) -> bool {
        match p_target {
            Target::HirRust
            | Target::HirTypeScript
            | Target::HirGo
            | Target::HirSwift
            | Target::HirPython
            | Target::HirC => true,
            Target::MirStepper
            | Target::HirFaber
            | Target::HirFhir
            | Target::MirWasm
            | Target::MirClif
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => false,
        }
    }

    pub fn target_from_import_word(p_word: String) -> Option<Target> {
        for i0 in &(target_all()) {
            let l_target = i0.clone();
            if target_is_source_language(l_target.clone()) {
                if target_as_str(l_target.clone()) == p_word {
                    return Some(l_target);
                }
                for i1 in &(target_availability_spellings(l_target.clone())) {
                    let l_alias = i1.clone();
                    if l_alias == p_word {
                        return Some(l_target);
                    }
                }
            }
        }
        None
    }

    pub fn target_import_words() -> Vec<String> {
        let mut l_words: Vec<String> = vec![];
        for i0 in &(target_all()) {
            let l_target = i0.clone();
            if target_is_source_language(l_target.clone()) {
                l_words.push(target_as_str(l_target.clone()));
                for i1 in &(target_availability_spellings(l_target.clone())) {
                    let l_alias = i1.clone();
                    l_words.push(l_alias.clone());
                }
            }
        }
        l_words
    }

    pub(crate) fn abs_diff(p_a: i64, p_b: i64) -> i64 {
        if p_a >= p_b {
            return faber::exact::store::<i64>(
                faber::exact::sub_wide((p_a as i128), (p_b as i128)),
                "return",
            );
        }
        faber::exact::store::<i64>(
            faber::exact::sub_wide((p_b as i128), (p_a as i128)),
            "return",
        )
    }

    pub fn edit_distance(p_left: String, p_right: String) -> i64 {
        let mut l_left_chars: Vec<char> = vec![];
        for l_ch in (p_left).chars().collect::<Vec<char>>() {
            l_left_chars.push(l_ch);
        }
        let mut l_right_chars: Vec<char> = vec![];
        for l_ch in (p_right).chars().collect::<Vec<char>>() {
            l_right_chars.push(l_ch);
        }
        let l_left_len: i64 = l_left_chars.len() as i64;
        let l_right_len: i64 = l_right_chars.len() as i64;
        let mut l_previous: Vec<i64> = vec![];
        for l_j in {
            let s0: i64 = 0;
            let e0: i64 = {
                let __end: i64 = l_right_len;
                if __end < 0 { -1 } else { __end }
            };
            let d0: i64 = 1;
            let l0: i64 = e0;
            let u1: bool = d0 > 0;
            let mut n0 = s0;
            let mut b1 = false;
            std::iter::from_fn(move || {
                if !b1 && (if u1 { n0 <= l0 } else { n0 >= l0 }) {
                    let v0 = n0;
                    if v0 == l0 {
                        b1 = true;
                    } else if let Some(next) = n0.checked_add(d0) {
                        n0 = next;
                    } else {
                        b1 = true;
                    }
                    Some(v0)
                } else {
                    None
                }
            })
        } {
            l_previous.push(l_j);
        }
        let mut l_current: Vec<i64> = vec![];
        for l___itera_element_0 in {
            let s0: i64 = 0;
            let e0: i64 = {
                let __end: i64 = l_right_len;
                if __end < 0 { -1 } else { __end }
            };
            let d0: i64 = 1;
            let l0: i64 = e0;
            let u1: bool = d0 > 0;
            let mut n0 = s0;
            let mut b1 = false;
            std::iter::from_fn(move || {
                if !b1 && (if u1 { n0 <= l0 } else { n0 >= l0 }) {
                    let v0 = n0;
                    if v0 == l0 {
                        b1 = true;
                    } else if let Some(next) = n0.checked_add(d0) {
                        n0 = next;
                    } else {
                        b1 = true;
                    }
                    Some(v0)
                } else {
                    None
                }
            })
        } {
            l_current.push(0);
        }
        for l_i in {
            let s0: i64 = 0;
            let e0: i64 = {
                let __end: i64 = l_left_len;
                if __end < 0 { -1 } else { __end }
            };
            let d0: i64 = 1;
            let l0: i64 = e0;
            let u1: bool = d0 > 0;
            let mut n0 = s0;
            std::iter::from_fn(move || {
                if if u1 { n0 < l0 } else { n0 > l0 } {
                    let v0 = n0;
                    n0 = n0.checked_add(d0).unwrap_or(l0);
                    Some(v0)
                } else {
                    None
                }
            })
        } {
            let l_l: char = faber::trap::some(
                l_left_chars.get(l_i as usize).cloned(),
                faber::Trap::ListaIndex,
            );
            *faber::trap::some(l_current.get_mut((0) as usize), faber::Trap::ListaIndex) =
                l_i as i64 + 1_i64;
            for l_j in {
                let s0: i64 = 0;
                let e0: i64 = {
                    let __end: i64 = l_right_len;
                    if __end < 0 { -1 } else { __end }
                };
                let d0: i64 = 1;
                let l0: i64 = e0;
                let u1: bool = d0 > 0;
                let mut n0 = s0;
                std::iter::from_fn(move || {
                    if if u1 { n0 < l0 } else { n0 > l0 } {
                        let v0 = n0;
                        n0 = n0.checked_add(d0).unwrap_or(l0);
                        Some(v0)
                    } else {
                        None
                    }
                })
            } {
                let l_r: char = faber::trap::some(
                    l_right_chars.get(l_j as usize).cloned(),
                    faber::Trap::ListaIndex,
                );
                let mut l_cost: i64 = 1;
                if l_l == l_r {
                    l_cost = 0;
                }
                let l_substitution: i64 = {
                    let a0: i64 = (faber::trap::some(
                        l_previous.get(l_j as usize).cloned(),
                        faber::Trap::ListaIndex,
                    )) as i64;
                    let b2: i64 = (l_cost) as i64;
                    match a0.checked_add(b2) {
                        Some(__value) => __value,
                        None => faber::exact::store::<i64>(
                            faber::exact::add(a0 as i128, b2 as i128),
                            "declaration of `substitution`",
                        ),
                    }
                };
                let l_insertion: i64 = {
                    let a1: i64 = (faber::trap::some(
                        l_current.get(l_j as usize).cloned(),
                        faber::Trap::ListaIndex,
                    )) as i64;
                    let b3: i64 = (1) as i64;
                    match a1.checked_add(b3) {
                        Some(__value) => __value,
                        None => faber::exact::store::<i64>(
                            faber::exact::add(a1 as i128, b3 as i128),
                            "declaration of `insertion`",
                        ),
                    }
                };
                let l_deletion: i64 = {
                    let a2: i64 = (faber::trap::some(
                        l_previous
                            .get(
                                usize::try_from((l_j as i64 + 1_i64) as i128).unwrap_or(usize::MAX),
                            )
                            .cloned(),
                        faber::Trap::ListaIndex,
                    )) as i64;
                    let b4: i64 = (1) as i64;
                    match a2.checked_add(b4) {
                        Some(__value) => __value,
                        None => faber::exact::store::<i64>(
                            faber::exact::add(a2 as i128, b4 as i128),
                            "declaration of `deletion`",
                        ),
                    }
                };
                let mut l_best: i64 = l_substitution;
                if l_insertion < l_best {
                    l_best = l_insertion;
                }
                if l_deletion < l_best {
                    l_best = l_deletion;
                }
                *faber::trap::some(
                    l_current.get_mut(
                        usize::try_from((l_j as i64 + 1_i64) as i128).unwrap_or(usize::MAX),
                    ),
                    faber::Trap::ListaIndex,
                ) = l_best;
            }
            let l_swap: Vec<i64> = l_previous.clone();
            l_previous = l_current.clone();
            l_current = l_swap;
        }
        faber::trap::some(
            l_previous.get(l_right_len as usize).cloned(),
            faber::Trap::ListaIndex,
        )
    }

    pub fn target_nearest_import_word(p_word: String) -> Option<String> {
        let l_word_len: i64 = p_word.chars().count() as i64;
        let mut l_best_distance: i64 = 3;
        let mut l_best_candidate: Option<String> = None;
        for i0 in &(target_import_words()) {
            let l_candidate = i0.clone();
            if (abs_diff(l_word_len, l_candidate.chars().count() as i64)) > 2 {
                continue;
            }
            let l_distance: i64 = edit_distance(p_word.clone(), l_candidate.clone());
            if l_distance <= 2 && l_distance < l_best_distance {
                l_best_distance = l_distance;
                l_best_candidate = Some(l_candidate);
            }
        }
        l_best_candidate
    }

    pub fn target_supports_cross_module_numeric_specialize(p_target: Target) -> bool {
        match p_target {
            Target::HirRust | Target::MirClif | Target::MirStepper | Target::MirScena => true,
            Target::HirTypeScript
            | Target::HirGo
            | Target::HirSwift
            | Target::HirPython
            | Target::HirC
            | Target::HirFaber
            | Target::HirFhir
            | Target::MirWasm
            | Target::MirAmd
            | Target::MirMetal => false,
        }
    }

    pub fn target_supports_optional_range_extremum_store(p_target: Target) -> bool {
        match p_target {
            Target::MirClif | Target::HirRust | Target::HirPython => true,
            Target::MirStepper
            | Target::HirTypeScript
            | Target::HirGo
            | Target::HirSwift
            | Target::HirC
            | Target::HirFaber
            | Target::HirFhir
            | Target::MirWasm
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => false,
        }
    }

    pub fn target_handles_reduction_binder_conversion(p_target: Target) -> bool {
        match p_target {
            Target::HirRust
            | Target::HirGo
            | Target::HirC
            | Target::HirTypeScript
            | Target::HirSwift => true,
            Target::MirStepper
            | Target::HirPython
            | Target::HirFaber
            | Target::HirFhir
            | Target::MirWasm
            | Target::MirClif
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => false,
        }
    }

    pub fn target_is_swift(p_target: Target) -> bool {
        p_target == Target::HirSwift
    }

    pub fn target_supports_python_range_lockstep(p_target: Target) -> bool {
        p_target == Target::HirPython
    }

    pub fn target_is_python(p_target: Target) -> bool {
        target_supports_python_range_lockstep(p_target.clone())
    }

    pub fn target_supports_swift_range_reduction_lockstep(p_target: Target) -> bool {
        target_is_swift(p_target.clone())
    }

    pub fn target_guards_carried_range_lockstep(p_target: Target) -> bool {
        match p_target {
            Target::HirRust | Target::HirTypeScript | Target::HirGo | Target::HirSwift => true,
            Target::MirStepper
            | Target::HirPython
            | Target::HirC
            | Target::HirFaber
            | Target::HirFhir
            | Target::MirWasm
            | Target::MirClif
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => false,
        }
    }

    pub fn target_guards_mixed_range_lockstep(p_target: Target) -> bool {
        match p_target {
            Target::HirRust
            | Target::HirPython
            | Target::HirTypeScript
            | Target::HirSwift
            | Target::HirC
            | Target::MirClif
            | Target::MirStepper => true,
            Target::HirGo
            | Target::HirFaber
            | Target::HirFhir
            | Target::MirWasm
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => false,
        }
    }

    pub fn target_is_mir_backed(p_target: Target) -> bool {
        match p_target {
            Target::MirStepper
            | Target::MirWasm
            | Target::MirClif
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => true,
            Target::HirRust
            | Target::HirTypeScript
            | Target::HirGo
            | Target::HirSwift
            | Target::HirPython
            | Target::HirC
            | Target::HirFaber
            | Target::HirFhir => false,
        }
    }

    pub fn target_guards_mixed_tensor_range_reductions(p_target: Target) -> bool {
        matches!(
            p_target,
            Target::HirC | Target::MirClif | Target::MirStepper
        )
    }

    pub fn target_guards_dynamic_range_reductions(p_target: Target) -> bool {
        if p_target == Target::HirC {
            return true;
        }
        match p_target {
            Target::HirRust
            | Target::HirGo
            | Target::HirPython
            | Target::HirTypeScript
            | Target::HirSwift => true,
            Target::MirStepper
            | Target::HirC
            | Target::HirFaber
            | Target::HirFhir
            | Target::MirWasm
            | Target::MirClif
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => false,
        }
    }

    pub fn target_guards_range_lockstep(p_target: Target) -> bool {
        target_is_mir_backed(p_target.clone())
            || target_guards_dynamic_range_reductions(p_target.clone())
            || p_target == Target::HirRust
            || p_target == Target::HirSwift
    }

    pub fn target_is_device_target(p_target: Target) -> bool {
        p_target == Target::MirAmd || p_target == Target::MirMetal
    }

    pub fn target_supports_wrapping_kernel_integers(p_target: Target) -> bool {
        p_target == Target::MirMetal
    }

    pub fn target_lowers_checked_implicit_store(p_target: Target) -> bool {
        p_target == Target::MirMetal
    }

    pub fn target_supports_wide_kernel_values(p_target: Target) -> bool {
        p_target == Target::MirMetal
    }

    pub fn target_compiles_package_through_merged_consumer(p_target: Target) -> bool {
        p_target == Target::MirMetal
    }

    pub fn target_package_mir_artifact_route(p_target: Target) -> Option<PackageMirArtifactRoute> {
        match p_target {
            Target::MirScena => Some(PackageMirArtifactRoute::Scena),
            Target::MirStepper
            | Target::HirRust
            | Target::HirTypeScript
            | Target::HirGo
            | Target::HirSwift
            | Target::HirPython
            | Target::HirC
            | Target::HirFaber
            | Target::HirFhir
            | Target::MirWasm
            | Target::MirClif
            | Target::MirAmd
            | Target::MirMetal => None,
        }
    }

    pub(crate) fn is_faber_execution_target(p_target: Target) -> bool {
        match p_target {
            Target::HirFaber | Target::HirRust | Target::MirStepper => true,
            Target::HirTypeScript
            | Target::HirGo
            | Target::HirSwift
            | Target::HirPython
            | Target::HirC
            | Target::HirFhir
            | Target::MirWasm
            | Target::MirClif
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => false,
        }
    }

    pub fn target_supports_resource_identity(p_target: Target) -> bool {
        is_faber_execution_target(p_target.clone()) || p_target == Target::HirFhir
    }

    pub fn target_preserves_inferred_wide_int(p_target: Target) -> bool {
        p_target == Target::HirPython
    }

    pub fn target_preserves_product_term_range(p_target: Target) -> bool {
        p_target == Target::HirTypeScript
    }

    pub fn target_is_go(p_target: Target) -> bool {
        p_target == Target::HirGo
    }

    pub fn target_preserves_range_product_width(p_target: Target) -> bool {
        target_is_go(p_target.clone())
    }

    pub fn target_int_width_admission(p_target: Target) -> IntWidthAdmission {
        match p_target {
            Target::HirFaber | Target::HirFhir | Target::MirStepper => IntWidthAdmission::All,
            Target::HirRust => IntWidthAdmission::UpTo128AndInferredWide,
            Target::MirClif => IntWidthAdmission::NativeAndWide,
            Target::MirMetal => IntWidthAdmission::PackedAndNative,
            Target::HirTypeScript
            | Target::HirGo
            | Target::HirSwift
            | Target::HirPython
            | Target::HirC => IntWidthAdmission::NativeAndInferredWide,
            Target::MirWasm | Target::MirAmd | Target::MirScena => IntWidthAdmission::NativeOnly,
        }
    }

    pub fn target_lowers_ranged_int(p_target: Target) -> bool {
        if is_faber_execution_target(p_target.clone()) {
            return true;
        }
        match p_target {
            Target::MirClif | Target::HirGo | Target::HirC | Target::HirTypeScript => true,
            Target::HirSwift
            | Target::HirPython
            | Target::HirFhir
            | Target::MirWasm
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena
            | Target::MirStepper
            | Target::HirRust
            | Target::HirFaber => false,
        }
    }

    pub fn target_lowers_ranged_float(p_target: Target) -> bool {
        match p_target {
            Target::HirFaber
            | Target::HirRust
            | Target::HirTypeScript
            | Target::HirGo
            | Target::MirClif => true,
            Target::MirStepper
            | Target::HirSwift
            | Target::HirPython
            | Target::HirC
            | Target::HirFhir
            | Target::MirWasm
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => false,
        }
    }

    pub fn target_lowers_witness_ranged_int(p_target: Target) -> bool {
        if !target_lowers_ranged_int(p_target.clone()) {
            return false;
        }
        p_target != Target::HirC && p_target != Target::HirTypeScript
    }

    pub fn target_lowers_ranged_list(p_target: Target) -> bool {
        is_faber_execution_target(p_target.clone())
            || p_target == Target::MirClif
            || p_target == Target::HirGo
    }

    pub fn target_external_emitter_plugin(p_target: Target) -> Option<String> {
        match p_target {
            Target::HirRust => Some("faber-emit-rust".to_string()),
            Target::HirTypeScript => Some("faber-emit-ts".to_string()),
            Target::HirGo => Some("faber-emit-go".to_string()),
            Target::HirSwift => Some("faber-emit-swift".to_string()),
            Target::HirPython => Some("faber-emit-python".to_string()),
            Target::HirC => Some("faber-emit-c".to_string()),
            Target::MirWasm => Some("faber-emit-wasm".to_string()),
            Target::MirStepper
            | Target::HirFaber
            | Target::HirFhir
            | Target::MirClif
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => None,
        }
    }

    pub fn target_required_feature(p_target: Target) -> Option<String> {
        match p_target {
            Target::HirFaber => Some("hir-faber".to_string()),
            Target::HirFhir => Some("hir-fhir".to_string()),
            Target::MirMetal => Some("mir-metal".to_string()),
            Target::MirClif => Some("mir-clif".to_string()),
            Target::HirRust
            | Target::HirTypeScript
            | Target::HirGo
            | Target::HirSwift
            | Target::HirPython
            | Target::HirC
            | Target::MirWasm
            | Target::MirStepper
            | Target::MirAmd
            | Target::MirScena => None,
        }
    }

    pub fn target_lowers_cli_entry(p_target: Target) -> bool {
        match p_target {
            Target::HirRust
            | Target::HirGo
            | Target::HirTypeScript
            | Target::HirPython
            | Target::MirWasm
            | Target::MirClif
            | Target::HirSwift
            | Target::HirC => true,
            Target::MirStepper
            | Target::HirFaber
            | Target::HirFhir
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => false,
        }
    }

    pub fn target_supports_list_windows(p_target: Target) -> bool {
        target_lowers_cli_entry(p_target.clone())
            || p_target == Target::HirFaber
            || p_target == Target::MirStepper
    }

    pub fn target_supports_unbounded_range_loop(p_target: Target) -> bool {
        if !target_is_source_language(p_target.clone()) {
            return true;
        }
        match p_target {
            Target::HirRust
            | Target::HirC
            | Target::HirGo
            | Target::HirPython
            | Target::HirTypeScript => true,
            Target::HirSwift
            | Target::MirStepper
            | Target::HirFaber
            | Target::HirFhir
            | Target::MirWasm
            | Target::MirClif
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => false,
        }
    }

    pub fn target_supported_leaves(p_target: Target) -> Vec<crate::leaf::Leaf> {
        match p_target {
            Target::HirRust | Target::MirStepper | Target::HirFaber | Target::HirFhir => {
                crate::leaf::leaf_all()
            }
            Target::HirGo => vec![
                crate::leaf::Leaf::Fs.clone(),
                crate::leaf::Leaf::Stdio.clone(),
                crate::leaf::Leaf::Process.clone(),
                crate::leaf::Leaf::Clock.clone(),
                crate::leaf::Leaf::Entropy.clone(),
            ],
            Target::HirTypeScript => vec![
                crate::leaf::Leaf::Fs.clone(),
                crate::leaf::Leaf::Stdio.clone(),
                crate::leaf::Leaf::Clock.clone(),
                crate::leaf::Leaf::Entropy.clone(),
                crate::leaf::Leaf::Process.clone(),
                crate::leaf::Leaf::Tcp.clone(),
                crate::leaf::Leaf::Http.clone(),
                crate::leaf::Leaf::Websocket.clone(),
            ],
            Target::MirWasm => vec![crate::leaf::Leaf::Stdio.clone()],
            Target::MirClif => vec![
                crate::leaf::Leaf::Fs.clone(),
                crate::leaf::Leaf::Stdio.clone(),
                crate::leaf::Leaf::Process.clone(),
                crate::leaf::Leaf::Clock.clone(),
                crate::leaf::Leaf::Entropy.clone(),
                crate::leaf::Leaf::Tcp.clone(),
                crate::leaf::Leaf::Http.clone(),
                crate::leaf::Leaf::Websocket.clone(),
                crate::leaf::Leaf::Machine.clone(),
            ],
            Target::HirSwift => vec![crate::leaf::Leaf::Clock.clone()],
            Target::HirPython
            | Target::HirC
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => vec![],
        }
    }

    pub fn target_supports_leaf(p_target: Target, p_leaf: crate::leaf::Leaf) -> bool {
        for i0 in &(target_supported_leaves(p_target.clone())) {
            let l_supported = i0.clone();
            if l_supported == p_leaf {
                return true;
            }
        }
        false
    }
}

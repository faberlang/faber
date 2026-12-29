//! Experimental, opt-in schedule generator. Output is MSL; diagnostics go to stderr.
#[path = "count_map/generate.rs"]
mod generate;
#[path = "count_map/recognize.rs"]
mod recognize;

const USAGE: &str = "usage: count_map --support MIN WIDTH ROWS KIR WIDTH ROWS KIR WIDTH ROWS KIR WIDTH ROWS KIR\n\nOpt-in experimental Metal aggregation for four verified shapes, in ascending width.\nMIN is an independent positive support threshold. The generated kernel returns\nbounded threadgroup summaries and optional packed audit scores. It does not alter\nthe compiler dispatcher; callers must validate and execute the reported geometry.";

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let first = args.next();
    if matches!(first.as_deref(), Some("--help" | "-h")) {
        println!("{USAGE}");
        return Ok(());
    }
    if first.as_deref() != Some("--support") {
        return Err(USAGE.into());
    }
    let threshold: u32 = args
        .next()
        .ok_or("missing support threshold")?
        .parse()
        .map_err(|_| "invalid support threshold")?;
    if threshold == 0 {
        return Err("support threshold must be positive".into());
    }
    let mut plans = Vec::new();
    for _ in 0..4 {
        let width: u32 = args
            .next()
            .ok_or("missing width")?
            .parse()
            .map_err(|_| "invalid width")?;
        let rows: u32 = args
            .next()
            .ok_or("missing rows")?
            .parse()
            .map_err(|_| "invalid rows")?;
        let path = args.next().ok_or("missing KIR path")?;
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
        let start = text.find("(kir-programs").ok_or("missing KIR payload")?;
        let programs =
            radix_kir::program_codec::decode_programs(&text[start..]).map_err(|e| e.to_string())?;
        if programs.len() != 1 {
            return Err(format!("{path}: expected exactly one KIR program"));
        }
        let expected_target = match programs[0].0.target.0.as_str() {
            "metal" => radix_kir::Target::metal(),
            "metal4" => radix_kir::Target::metal4(),
            _ => return Err(format!("{path}: unsupported target")),
        };
        if programs[0].1 != expected_target {
            return Err(format!(
                "{path}: target capabilities differ from canonical Metal descriptor"
            ));
        }
        let plan = recognize::recognize(&programs[0].0, width, rows)
            .map_err(|e| format!("{path}: {e}"))?;
        eprintln!(
            "input={path} width={width} rows={rows} words={} stride={} offsets={:?} optional_count={} pack={} max_base={}",
            plan.words, plan.stride, plan.offsets, plan.optional_count, plan.pack, plan.max_base
        );
        plans.push(plan);
    }
    if args.next().is_some() {
        return Err("unexpected trailing argument".into());
    }
    let msl = generate::generate(&plans, threshold)?;
    for p in &plans {
        let width = u64::from(p.width);
        let tiles = u64::from(p.rows) * width.pow(3) / 16;
        eprintln!(
            "preflight width={} groups={} threads=128 features_u32={} event_u32={} output_rows={} audit_u32={} offset=base*{} selector=0..={} (last means inactive)",
            p.width,
            tiles / 128,
            u64::from(p.words) * u64::from(p.stride),
            p.words,
            tiles / 128,
            width.pow(4),
            width.pow(3) / 16,
            p.optional_count
        );
    }
    eprintln!(
        "experimental schedule: support>={threshold}; groups=128 threads, up to 8192 groups; offset in 16-candidate tiles; audit buffer has width^4 uints when audit=1; inputs and outputs must not alias"
    );
    print!("{msl}");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("count_map: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
#[path = "count_map/recognize_test.rs"]
mod recognize_test;

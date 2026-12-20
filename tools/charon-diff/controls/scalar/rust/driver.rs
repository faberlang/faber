mod subject;

use std::env;
use std::process;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: scalar-rust <add|sub|mul|div> <a> <b>");
        process::exit(64);
    }

    let op = args[1].as_str();
    let a: i64 = match args[2].parse() {
        Ok(v) => v,
        Err(err) => {
            eprintln!("invalid integer `a`: {}", err);
            process::exit(64);
        }
    };
    let b: i64 = match args[3].parse() {
        Ok(v) => v,
        Err(err) => {
            eprintln!("invalid integer `b`: {}", err);
            process::exit(64);
        }
    };

    let result = match op {
        "add" => subject::scalar_add(a, b),
        "sub" => subject::scalar_sub(a, b),
        "mul" => subject::scalar_mul(a, b),
        "div" => subject::scalar_div(a, b),
        other => {
            eprintln!("unknown op: {}", other);
            process::exit(64);
        }
    };

    println!("{}", result);
}

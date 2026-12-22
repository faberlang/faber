// Dumps the full Unicode case mappings and the Final_Sigma context classes of
// the Rust standard library, the oracle the MIR runner uses for text
// `uppercase` / `lowercase`. Usage: rustc -O dump.rs && ./dump > dump.txt
//
// Sections (one hex code point per line, or `cp to...`):
//   UPPER_MULTI / LOWER_MULTI  code points whose full mapping is not one char
//   UPPER_SINGLE / LOWER_SINGLE code points with a one-char mapping that moves
//   CASED                       Cased and not Case_Ignorable
//   IGNORABLE                   Case_Ignorable
fn hex(cs: &[char]) -> String {
    cs.iter().map(|c| format!("{:X}", *c as u32)).collect::<Vec<_>>().join(" ")
}

fn main() {
    let mut sections: Vec<(&str, Vec<String>)> = vec![
        ("UPPER_MULTI", vec![]),
        ("LOWER_MULTI", vec![]),
        ("UPPER_SINGLE", vec![]),
        ("LOWER_SINGLE", vec![]),
        ("CASED", vec![]),
        ("IGNORABLE", vec![]),
    ];
    for cp in 0u32..=0x10FFFF {
        let Some(c) = char::from_u32(cp) else { continue };
        let up: Vec<char> = c.to_uppercase().collect();
        let lo: Vec<char> = c.to_lowercase().collect();
        if up.len() != 1 {
            sections[0].1.push(format!("{:X} {}", cp, hex(&up)));
        } else if up[0] != c {
            sections[2].1.push(format!("{:X} {}", cp, hex(&up)));
        }
        if lo.len() != 1 {
            sections[1].1.push(format!("{:X} {}", cp, hex(&lo)));
        } else if lo[0] != c {
            sections[3].1.push(format!("{:X} {}", cp, hex(&lo)));
        }
        // `c Σ` lowercases to a final sigma only when c is Cased and not
        // Case_Ignorable; `A c Σ` does when c is either.
        let alone: String = [c, 'Σ'].iter().collect();
        let after_a: String = ['A', c, 'Σ'].iter().collect();
        let cased = alone.to_lowercase().ends_with('ς');
        let either = after_a.to_lowercase().ends_with('ς');
        if cased {
            sections[4].1.push(format!("{:X}", cp));
        } else if either {
            sections[5].1.push(format!("{:X}", cp));
        }
    }
    for (name, lines) in sections {
        println!("{name}");
        for line in lines {
            println!("{line}");
        }
    }
}

//! Replay RL episodes (JSONL: {"seed", "acts": [ast...]}) and report where the time goes.
//!     cargo run --release --features prof --bin replay -- workload.jsonl
use m2x_sim::{run_value, Sim};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("workload.jsonl");
    let text = std::fs::read_to_string(path).unwrap();
    let mut verbs: HashMap<String, (f64, u64)> = HashMap::new();
    let (mut t_run, mut t_obs, mut t_state, mut n) = (0.0, 0.0, 0.0, 0u64);
    let t_all = Instant::now();
    let mut digest = std::collections::hash_map::DefaultHasher::new();
    for line in text.lines() {
        let ep: serde_json::Value = serde_json::from_str(line).unwrap();
        let mut s = Sim::new(ep["seed"].as_u64().unwrap());
        s.obs();
        for a in ep["acts"].as_array().unwrap() {
            let verb = a["stmt"]["verb"].as_str().unwrap_or("?").to_string();
            let t = Instant::now();
            let o = run_value(&mut s, a);
            let dt = t.elapsed().as_secs_f64();
            o.res.hash(&mut digest);
            format!("{:?}", o.failed_expect).hash(&mut digest);
            t_run += dt;
            let key = format!("{verb} {}", if o.status == "ok" { "ok" } else { "fail" });
            let e = verbs.entry(key).or_insert((0.0, 0));
            e.0 += dt;
            e.1 += 1;
            let t = Instant::now();
            s.obs().hash(&mut digest);
            t_obs += t.elapsed().as_secs_f64();
            let t = Instant::now();
            s.state_json().to_string().hash(&mut digest);
            t_state += t.elapsed().as_secs_f64();
            n += 1;
        }
    }
    let all = t_all.elapsed().as_secs_f64();
    println!("{n} actions in {all:.2}s = {:.0} actions/s (1 thread)", n as f64 / all);
    println!("digest {:016x}", digest.finish());
    println!("run {t_run:.2}s  obs {t_obs:.2}s  state {t_state:.2}s");
    let mut v: Vec<_> = verbs.into_iter().collect();
    v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
    println!("\n{:<22}{:>8}{:>8}{:>10}", "verb", "total%", "n", "mean ms");
    for (k, (t, c)) in v.iter().take(18) {
        println!("{k:<22}{:>7.1}%{c:>8}{:>10.2}", 100.0 * t / all, 1000.0 * t / *c as f64);
    }
    #[cfg(feature = "prof")]
    {
        let mut p = m2x_sim::prof::dump();
        p.sort_by(|a, b| b.1.cmp(&a.1));
        println!("\n{:<16}{:>8}{:>10}{:>10}", "span", "total%", "calls", "mean us");
        for (k, ns, c) in p {
            println!("{k:<16}{:>7.1}%{c:>10}{:>10.1}", 100.0 * ns as f64 / 1e9 / all, ns as f64 / 1e3 / c as f64);
        }
    }
}

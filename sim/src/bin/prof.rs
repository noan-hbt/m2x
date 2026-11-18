use m2x_sim::{gen, Sim};
use std::time::Instant;
fn main() {
    let t = Instant::now();
    let _ = m2x_sim::data::data();
    println!("data load {:?}", t.elapsed());
    let t = Instant::now();
    for i in 0..50 {
        gen::gen_column(7, i, 3);
    }
    println!("gen_column {:?} each", t.elapsed() / 50);
    let t = Instant::now();
    for i in 0..2000 {
        gen::terrain(7, i, 3);
    }
    println!("terrain {:?} each", t.elapsed() / 2000);
    let t = Instant::now();
    let mut s = Sim::new(3);
    println!("Sim::new {:?}", t.elapsed());
    let t = Instant::now();
    for _ in 0..100 {
        s.obs();
    }
    println!("obs {:?}", t.elapsed() / 100);
    let t = Instant::now();
    for _ in 0..100 {
        s.light();
    }
    println!("light {:?}", t.elapsed() / 100);
    let ids = vec![m2x_sim::data::data().block("coal_ore").unwrap()];
    let t = Instant::now();
    let c = s.p.pos;
    for _ in 0..100 {
        s.find_blocks(c, &ids, 32, 64);
    }
    println!("find_blocks r32 {:?}", t.elapsed() / 100);
    let t = Instant::now();
    let g = [c[0] + 30, c[1], c[2] + 5];
    let p = s.path_to(g, 3.0, 20000);
    println!("path 30 {:?} {:?}", t.elapsed(), p.map(|p| p.steps.len()));
}

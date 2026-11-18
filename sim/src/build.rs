//! Blueprints: primitive list (spec §4) -> ordered cells, and local -> world rotation.
use crate::ast::{Coord, Prim, Val};
use crate::data::{data, BlockId};
use crate::sim::Blueprint;
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;

/// facing: 0 north, 1 east, 2 south, 3 west (direction the façade, local z=0, looks at)
pub fn facing_id(s: &str) -> u8 {
    match s {
        "east" => 1,
        "south" => 2,
        "west" => 3,
        _ => 0,
    }
}

pub fn to_world(l: [i32; 3], size: [i32; 3], at: [i32; 3], facing: u8) -> [i32; 3] {
    let (x, y, z) = (l[0], l[1], l[2]);
    let (sx, sz) = (size[0], size[2]);
    let (wx, wz) = match facing {
        2 => (sx - 1 - x, sz - 1 - z),
        1 => (sz - 1 - z, x),
        3 => (z, sx - 1 - x),
        _ => (x, z),
    };
    [at[0] + wx, at[1] + y, at[2] + wz]
}

fn abs3(c: &[Coord; 3]) -> [i32; 3] {
    let f = |c: &Coord| match c {
        Coord::Abs(v) | Coord::Rel(v) => *v,
    };
    [f(&c[0]), f(&c[1]), f(&c[2])]
}

pub fn compile(size: [i32; 3], body: &[Prim]) -> Result<Blueprint, String> {
    let d = data();
    let air = d.b.air;
    let mut pal: FxHashMap<String, BlockId> = FxHashMap::default();
    // BTreeMap keyed (y, z, x) => placement order bottom-up
    let mut g: BTreeMap<(i32, i32, i32), BlockId> = BTreeMap::new();
    let blk = |pal: &FxHashMap<String, BlockId>, v: Option<&Val>| -> Result<BlockId, String> {
        let n = v.and_then(|v| v.as_name()).ok_or("missing block")?;
        if let Some(b) = pal.get(n) {
            return Ok(*b);
        }
        d.block(n).ok_or(format!("unknown block {n}"))
    };
    let bx = |v: Option<&Val>| -> Result<([i32; 3], [i32; 3]), String> {
        match v {
            Some(Val::Box(a, b)) => {
                let (a, b) = (abs3(a), abs3(b));
                Ok(([a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])], [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]))
            }
            _ => Err("missing box".into()),
        }
    };
    let pos = |v: Option<&Val>| -> Result<[i32; 3], String> {
        match v {
            Some(Val::Pos(p)) => Ok(abs3(p)),
            _ => Err("missing pos".into()),
        }
    };
    let int = |v: Option<&Val>, def: i32| v.and_then(|x| x.as_num()).map_or(def, |x| x as i32);
    let put = |g: &mut BTreeMap<(i32, i32, i32), BlockId>, x: i32, y: i32, z: i32, b: BlockId| {
        if (0..size[0]).contains(&x) && (0..size[1]).contains(&y) && (0..size[2]).contains(&z) {
            g.insert((y, z, x), b);
        }
    };
    for p in body {
        let a = &p.args;
        match p.verb.as_str() {
            "palette" => {
                for (k, v) in a {
                    let n = v.as_name().ok_or("palette value")?;
                    pal.insert(k.clone(), d.block(n).ok_or(format!("unknown block {n}"))?);
                }
            }
            "fill" | "floor" | "window" | "clear" | "hollow" => {
                let (lo, hi) = bx(a.get("box"))?;
                let b = if p.verb == "clear" { air } else { blk(&pal, a.get("block"))? };
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        for x in lo[0]..=hi[0] {
                            let shell = x == lo[0] || x == hi[0] || y == lo[1] || y == hi[1] || z == lo[2] || z == hi[2];
                            if p.verb != "hollow" || shell {
                                put(&mut g, x, y, z, b);
                            } else {
                                put(&mut g, x, y, z, air);
                            }
                        }
                    }
                }
            }
            "wall" => {
                let b = blk(&pal, a.get("block"))?;
                let (f, t) = (pos(a.get("from"))?, pos(a.get("to"))?);
                let h = int(a.get("h"), 1);
                let n = (t[0] - f[0]).abs().max((t[2] - f[2]).abs());
                for i in 0..=n {
                    let (x, z) = if n == 0 { (f[0], f[2]) } else { (f[0] + (t[0] - f[0]) * i / n, f[2] + (t[2] - f[2]) * i / n) };
                    for y in f[1]..f[1] + h {
                        put(&mut g, x, y, z, b);
                    }
                }
            }
            "pillar" => {
                let b = blk(&pal, a.get("block"))?;
                let at = pos(a.get("at"))?;
                for y in at[1]..at[1] + int(a.get("h"), 1) {
                    put(&mut g, at[0], y, at[2], b);
                }
            }
            "door" => {
                let b = blk(&pal, a.get("block"))?;
                let at = pos(a.get("at"))?;
                put(&mut g, at[0], at[1], at[2], b);
                put(&mut g, at[0], at[1] + 1, at[2], b);
            }
            "stairs" => {
                let b = blk(&pal, a.get("block"))?;
                let (f, t) = (pos(a.get("from"))?, pos(a.get("to"))?);
                let steps = (t[1] - f[1]).abs().max(1);
                let (sx, sz) = ((t[0] - f[0]).signum(), (t[2] - f[2]).signum());
                for i in 0..=steps {
                    put(&mut g, f[0] + sx * i, f[1] + (t[1] - f[1]).signum() * i, f[2] + sz * i, b);
                }
            }
            "layer" => {
                let y = int(a.get("y"), 0);
                let Some(Val::List(rows)) = a.get("rows") else { return Err("layer rows".into()) };
                for (z, r) in rows.iter().enumerate() {
                    let Val::Text(s) = r else { continue };
                    for (x, ch) in s.chars().enumerate() {
                        match ch {
                            '_' => {}
                            '.' => put(&mut g, x as i32, y, z as i32, air),
                            c => {
                                let b = *pal.get(&c.to_string()).ok_or(format!("unknown palette key {c}"))?;
                                put(&mut g, x as i32, y, z as i32, b);
                            }
                        }
                    }
                }
            }
            "mirror" => {
                let ax = a.get("axis").and_then(|v| v.as_name()).unwrap_or("x").to_string();
                let cells: Vec<_> = g.iter().map(|(k, v)| (*k, *v)).collect();
                for ((y, z, x), b) in cells {
                    if ax == "x" {
                        put(&mut g, size[0] - 1 - x, y, z, b);
                    } else {
                        put(&mut g, x, y, size[2] - 1 - z, b);
                    }
                }
            }
            "room" => {
                let b = blk(&pal, a.get("block"))?;
                let fl = if a.contains_key("floor") { blk(&pal, a.get("floor"))? } else { b };
                let (lo, hi) = bx(a.get("box"))?;
                let roof = a.get("roof").and_then(|v| v.as_name()).unwrap_or("flat").to_string();
                for z in lo[2]..=hi[2] {
                    for x in lo[0]..=hi[0] {
                        put(&mut g, x, lo[1], z, fl);
                        let edge = x == lo[0] || x == hi[0] || z == lo[2] || z == hi[2];
                        for y in lo[1] + 1..hi[1] {
                            put(&mut g, x, y, z, if edge { b } else { air });
                        }
                    }
                }
                roof_cells(&mut g, &put, &roof, b, [lo[0], hi[1], lo[2]], [hi[0], hi[1], hi[2]], "z", 0);
                if let Some(dir) = a.get("door").and_then(|v| v.as_name()) {
                    let (mx, mz) = ((lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2);
                    let (x, z) = match dir {
                        "north" => (mx, lo[2]),
                        "south" => (mx, hi[2]),
                        "east" => (hi[0], mz),
                        _ => (lo[0], mz),
                    };
                    put(&mut g, x, lo[1] + 1, z, air);
                    put(&mut g, x, lo[1] + 2, z, air);
                }
            }
            "roof" => {
                let style = a.get("style").and_then(|v| v.as_name()).unwrap_or("flat").to_string();
                let b = blk(&pal, a.get("block"))?;
                let (lo, hi) = bx(a.get("box"))?;
                let axis = a.get("axis").and_then(|v| v.as_name()).unwrap_or("z").to_string();
                roof_cells(&mut g, &put, &style, b, lo, hi, &axis, int(a.get("overhang"), 0));
            }
            v => return Err(format!("unknown primitive {v}")),
        }
    }
    Ok(Blueprint { size, cells: g.into_iter().map(|((y, z, x), b)| ([x, y, z], b)).collect() })
}

#[allow(clippy::too_many_arguments)]
fn roof_cells(
    g: &mut BTreeMap<(i32, i32, i32), BlockId>,
    put: &dyn Fn(&mut BTreeMap<(i32, i32, i32), BlockId>, i32, i32, i32, BlockId),
    style: &str,
    b: BlockId,
    lo: [i32; 3],
    hi: [i32; 3],
    axis: &str,
    over: i32,
) {
    let (x0, x1, z0, z1) = (lo[0] - over, hi[0] + over, lo[2] - over, hi[2] + over);
    match style {
        "none" => {}
        "gable" | "hip" => {
            let mut k = 0;
            loop {
                let y = lo[1] + k;
                let (ax0, ax1) = if axis == "z" { (x0 + k, x1 - k) } else { (z0 + k, z1 - k) };
                if ax0 > ax1 {
                    break;
                }
                let (bz0, bz1) = if style == "hip" {
                    if axis == "z" { (z0 + k, z1 - k) } else { (x0 + k, x1 - k) }
                } else if axis == "z" {
                    (z0, z1)
                } else {
                    (x0, x1)
                };
                if bz0 > bz1 {
                    break;
                }
                for a in ax0..=ax1 {
                    for c in bz0..=bz1 {
                        let edge = a == ax0 || a == ax1 || c == bz0 || c == bz1;
                        if edge || ax1 - ax0 <= 1 {
                            if axis == "z" { put(g, a, y, c, b) } else { put(g, c, y, a, b) }
                        }
                    }
                }
                k += 1;
            }
        }
        _ => {
            for z in z0..=z1 {
                for x in x0..=x1 {
                    put(g, x, lo[1], z, b);
                }
            }
        }
    }
}

//! Terrain generation v0: value-noise heightmap, 7 biomes, trees, ores by layer, noodle caves, deep lava.
//! A column is a pure function of (seed, cx, cz): trees that overhang from neighbours are re-derived.
use crate::data::{data, BlockId};
use crate::rng::{hash3, unit, Rng};
use crate::world::{Column, Section, NSEC, YMAX, YMIN};
use std::sync::Arc;

pub const SEA: i32 = 62;
pub const BIOMES: [&str; 7] = ["plains", "forest", "desert", "taiga", "windswept_hills", "beach", "ocean"];
pub const PLAINS: u8 = 0;
pub const FOREST: u8 = 1;
pub const DESERT: u8 = 2;
pub const TAIGA: u8 = 3;
pub const HILLS: u8 = 4;
pub const BEACH: u8 = 5;
pub const OCEAN: u8 = 6;

#[inline]
fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn lattice2(seed: u64, x: i32, z: i32) -> f32 {
    unit(hash3(seed, x, 0, z)) * 2.0 - 1.0
}

pub fn noise2(seed: u64, x: f32, z: f32) -> f32 {
    let (x0, z0) = (x.floor(), z.floor());
    let (tx, tz) = (smooth(x - x0), smooth(z - z0));
    let (ix, iz) = (x0 as i32, z0 as i32);
    let a = lattice2(seed, ix, iz);
    let b = lattice2(seed, ix + 1, iz);
    let c = lattice2(seed, ix, iz + 1);
    let d = lattice2(seed, ix + 1, iz + 1);
    let ab = a + (b - a) * tx;
    let cd = c + (d - c) * tx;
    ab + (cd - ab) * tz
}

pub fn fbm2(seed: u64, x: f32, z: f32, oct: u32) -> f32 {
    let (mut s, mut amp, mut f, mut norm) = (0.0, 1.0, 1.0, 0.0);
    for o in 0..oct {
        s += noise2(seed.wrapping_add(o as u64 * 7919), x * f, z * f) * amp;
        norm += amp;
        amp *= 0.5;
        f *= 2.0;
    }
    s / norm
}

fn noise3(seed: u64, x: f32, y: f32, z: f32) -> f32 {
    let (x0, y0, z0) = (x.floor(), y.floor(), z.floor());
    let (tx, ty, tz) = (smooth(x - x0), smooth(y - y0), smooth(z - z0));
    let (ix, iy, iz) = (x0 as i32, y0 as i32, z0 as i32);
    let l = |dx, dy, dz| unit(hash3(seed, ix + dx, iy + dy, iz + dz)) * 2.0 - 1.0;
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = lerp(l(0, 0, 0), l(1, 0, 0), tx);
    let x10 = lerp(l(0, 1, 0), l(1, 1, 0), tx);
    let x01 = lerp(l(0, 0, 1), l(1, 0, 1), tx);
    let x11 = lerp(l(0, 1, 1), l(1, 1, 1), tx);
    lerp(lerp(x00, x10, ty), lerp(x01, x11, ty), tz)
}

/// Surface height and biome at (x, z).
pub fn terrain(seed: u64, x: i32, z: i32) -> (i32, u8) {
    let (fx, fz) = (x as f32, z as f32);
    let cont = fbm2(seed ^ 4, fx / 600.0, fz / 600.0, 3);
    let mount = fbm2(seed ^ 3, fx / 420.0, fz / 420.0, 3);
    let temp = fbm2(seed ^ 1, fx / 380.0, fz / 380.0, 2);
    let humid = fbm2(seed ^ 2, fx / 300.0, fz / 300.0, 2);
    let detail = fbm2(seed ^ 5, fx / 90.0, fz / 90.0, 4);
    let mut h = 66.0 + detail * 9.0 + cont * 22.0;
    let mut biome;
    if mount > 0.28 {
        h += (mount - 0.28) * 190.0 + fbm2(seed ^ 6, fx / 30.0, fz / 30.0, 3) * 6.0;
        biome = HILLS;
    } else if temp > 0.25 && humid < 0.05 {
        biome = DESERT;
        h = 64.0 + (h - 64.0) * 0.5;
    } else if temp < -0.28 {
        biome = TAIGA;
    } else if humid > 0.08 {
        biome = FOREST;
    } else {
        biome = PLAINS;
    }
    let h = h.round() as i32;
    if h < SEA - 1 {
        biome = OCEAN;
    } else if h <= SEA + 1 && biome != HILLS {
        biome = BEACH;
    }
    (h.clamp(YMIN + 8, YMAX - 20), biome)
}

/// Flat 16 x 256 x 16 buffer while generating; converted to paletted sections at the end.
struct Builder {
    a: Vec<BlockId>,
}

impl Builder {
    #[inline]
    fn set(&mut self, x: i32, y: i32, z: i32, b: BlockId) {
        if (0..16).contains(&x) && (0..16).contains(&z) && (YMIN..YMAX).contains(&y) {
            self.a[((((y - YMIN) << 8) | (z << 4) | x)) as usize] = b;
        }
    }
    #[inline]
    fn get(&self, x: i32, y: i32, z: i32) -> BlockId {
        self.a[((((y - YMIN) << 8) | (z << 4) | x)) as usize]
    }
    fn sections(&self) -> Vec<Section> {
        (0..NSEC)
            .map(|s| {
                let chunk = &self.a[s * 4096..(s + 1) * 4096];
                let first = chunk[0];
                if chunk.iter().all(|&b| b == first) {
                    return Section::Uniform(first);
                }
                let mut pal: Vec<BlockId> = Vec::new();
                let mut idx = Box::new([0u8; 4096]);
                for (i, &b) in chunk.iter().enumerate() {
                    let k = match pal.iter().position(|&p| p == b) {
                        Some(k) => k,
                        None => {
                            pal.push(b);
                            pal.len() - 1
                        }
                    };
                    if k > 255 {
                        let mut full = Box::new([0u16; 4096]);
                        full.copy_from_slice(chunk);
                        return Section::Full(full);
                    }
                    idx[i] = k as u8;
                }
                Section::Pal { pal, idx }
            })
            .collect()
    }
}

/// Tree at world (wx, wz)? Returns (kind 0 oak 1 birch 2 spruce 3 cactus, height).
fn tree_at(seed: u64, wx: i32, wz: i32) -> Option<(u8, i32, i32)> {
    let h = hash3(seed ^ 0x7EE, wx, 0, wz);
    let r = unit(h);
    if r >= 0.045 {
        return None; // cheap reject before evaluating the terrain (max density = forest)
    }
    let (gy, biome) = terrain(seed, wx, wz);
    if gy <= SEA {
        return None;
    }
    let p = match biome {
        FOREST => 0.045,
        TAIGA => 0.03,
        PLAINS => 0.0025,
        HILLS => 0.004,
        DESERT => 0.004,
        _ => 0.0,
    };
    if r >= p {
        return None;
    }
    let r2 = unit(splitmix_h(h));
    let kind = match biome {
        DESERT => 3,
        TAIGA => 2,
        HILLS => if r2 < 0.5 { 2 } else { 0 },
        FOREST => if r2 < 0.25 { 1 } else { 0 },
        _ => 0,
    };
    let height = match kind {
        2 => 6 + (h % 4) as i32,
        3 => 1 + (h % 3) as i32,
        _ => 4 + (h % 3) as i32,
    };
    Some((kind, gy, height))
}

fn splitmix_h(h: u64) -> u64 {
    crate::rng::splitmix(h)
}

pub fn gen_column(seed: u64, cx: i32, cz: i32) -> (Column, Vec<(u8, [i32; 3])>) {
    let d = data();
    let bb = &d.b;
    let mut b = Builder { a: vec![bb.air; NSEC * 4096] };
    let mut biome = vec![0u8; 256];
    let mut heights = [[0i32; 16]; 16];
    let (x0, z0) = (cx * 16, cz * 16);
    let mut rng = Rng::new(crate::rng::hash3(seed, cx, 77, cz));

    // ---- base terrain
    for lz in 0..16 {
        for lx in 0..16 {
            let (wx, wz) = (x0 + lx, z0 + lz);
            let (h, bi) = terrain(seed, wx, wz);
            heights[lz as usize][lx as usize] = h;
            biome[(lz * 16 + lx) as usize] = bi;
            for y in YMIN..=h.max(SEA) {
                let blk = if y == YMIN {
                    bb.bedrock
                } else if y <= YMIN + 4 && rng.chance(0.8 - (y - YMIN) as f32 * 0.2) {
                    bb.bedrock
                } else if y > h {
                    bb.water
                } else if y < 0 || (y < 8 && rng.chance((8 - y) as f32 / 8.0)) {
                    bb.deepslate
                } else if y >= h - 3 {
                    let top = y == h;
                    match bi {
                        DESERT | BEACH => if y >= h - 2 { bb.sand } else { bb.sandstone },
                        OCEAN => if h < SEA - 6 { bb.gravel } else { bb.sand },
                        HILLS if h > 120 => if top { bb.snow_block } else { bb.stone },
                        HILLS if h > 95 => bb.stone,
                        _ => if top { bb.grass_block } else { bb.dirt },
                    }
                } else {
                    bb.stone
                };
                b.set(lx, y, lz, blk);
            }
        }
    }

    // ---- blobs + ores (inside this column only)
    let ore = |s: &str| d.block(s).unwrap();
    let blobs: [(&str, Option<&str>, i32, i32, i32, f32); 13] = [
        // name, deepslate variant, y lo, y hi, vein size, attempts per column
        ("dirt", None, 0, 160, 24, 5.0),
        ("gravel", None, -60, 160, 24, 4.0),
        ("granite", None, 0, 120, 30, 2.0),
        ("diorite", None, 0, 120, 30, 2.0),
        ("andesite", None, 0, 120, 30, 2.0),
        ("coal_ore", Some("deepslate_coal_ore"), 0, 190, 12, 18.0),
        ("iron_ore", Some("deepslate_iron_ore"), -24, 72, 7, 10.0),
        ("copper_ore", Some("deepslate_copper_ore"), -16, 112, 9, 7.0),
        ("gold_ore", Some("deepslate_gold_ore"), -64, 32, 7, 3.0),
        ("redstone_ore", Some("deepslate_redstone_ore"), -64, 15, 7, 4.0),
        ("lapis_ore", Some("deepslate_lapis_ore"), -64, 64, 6, 2.0),
        ("diamond_ore", Some("deepslate_diamond_ore"), -64, 16, 5, 1.6),
        ("emerald_ore", Some("deepslate_emerald_ore"), -16, 190, 2, 0.0),
    ];
    let col_biome_hills = biome.iter().filter(|&&x| x == HILLS).count() > 128;
    for &(name, deep, lo, hi, size, tries) in &blobs {
        let tries = if name == "emerald_ore" && col_biome_hills { 3.0 } else { tries };
        let mut t = tries;
        let (bn, bd) = (ore(name), deep.map(ore).unwrap_or(ore(name)));
        while t > 0.0 {
            if t < 1.0 && !rng.chance(t) {
                break;
            }
            t -= 1.0;
            let (mut x, mut y, mut z) = (rng.range(0, 15), rng.range(lo, hi), rng.range(0, 15));
            let n = rng.range(size / 2, size);
            for _ in 0..n {
                if (YMIN + 1..YMAX).contains(&y) && (0..16).contains(&x) && (0..16).contains(&z) {
                    let cur = b.get(x, y, z);
                    if cur == bb.stone {
                        b.set(x, y, z, bn);
                    } else if cur == bb.deepslate {
                        b.set(x, y, z, bd);
                    }
                }
                match rng.range(0, 5) {
                    0 => x += 1,
                    1 => x -= 1,
                    2 => y += 1,
                    3 => y -= 1,
                    4 => z += 1,
                    _ => z -= 1,
                }
            }
        }
    }

    // ---- caves: two 3D noises on a 4x4x4 lattice, carve where both are near zero (noodles)
    // plus rarer big "cheese" chambers
    let lat = |gx: i32, gy: i32, gz: i32| -> (f32, f32, f32) {
        let (fx, fy, fz) = ((x0 + gx * 4) as f32, (gy * 4) as f32, (z0 + gz * 4) as f32);
        (
            noise3(seed ^ 0xCA1, fx / 48.0, fy / 32.0, fz / 48.0),
            noise3(seed ^ 0xCA2, fx / 48.0, fy / 32.0, fz / 48.0),
            noise3(seed ^ 0xCA3, fx / 80.0, fy / 40.0, fz / 80.0),
        )
    };
    let gy0 = (YMIN + 4) / 4; // lattice y index (world y = gy*4)
    let gy1 = 140 / 4;
    let ny = (gy1 - gy0 + 1) as usize;
    let mut grid = vec![(0f32, 0f32, 0f32); 5 * 5 * ny];
    for gz in 0..5 {
        for gx in 0..5 {
            for gy in 0..ny {
                grid[(gz * 5 + gx) * ny + gy] = lat(gx as i32, gy0 + gy as i32, gz as i32);
            }
        }
    }
    let cave_air = bb.cave_air;
    let mushrooms = [d.block("brown_mushroom").unwrap(), d.block("red_mushroom").unwrap()];
    for lz in 0..16i32 {
        for lx in 0..16i32 {
            let h = heights[lz as usize][lx as usize];
            let top = (h - 6).min(gy1 * 4 - 1);
            let (gx, gz) = ((lx / 4) as usize, (lz / 4) as usize);
            let (tx, tz) = ((lx % 4) as f32 / 4.0, (lz % 4) as f32 / 4.0);
            let mut y = YMIN + 5;
            while y <= top {
                let gyf = (y as f32 / 4.0) - gy0 as f32;
                let gyi = gyf.floor() as usize;
                let ty = gyf - gyi as f32;
                if gyi + 1 >= ny {
                    break;
                }
                let g = |dx: usize, dy: usize, dz: usize| grid[((gz + dz) * 5 + gx + dx) * ny + gyi + dy];
                let mut v = [0f32; 3];
                for k in 0..3 {
                    let pick = |t: (f32, f32, f32)| match k { 0 => t.0, 1 => t.1, _ => t.2 };
                    let c00 = pick(g(0, 0, 0)) * (1.0 - tx) + pick(g(1, 0, 0)) * tx;
                    let c10 = pick(g(0, 1, 0)) * (1.0 - tx) + pick(g(1, 1, 0)) * tx;
                    let c01 = pick(g(0, 0, 1)) * (1.0 - tx) + pick(g(1, 0, 1)) * tx;
                    let c11 = pick(g(0, 1, 1)) * (1.0 - tx) + pick(g(1, 1, 1)) * tx;
                    let c0 = c00 * (1.0 - ty) + c10 * ty;
                    let c1 = c01 * (1.0 - ty) + c11 * ty;
                    v[k] = c0 * (1.0 - tz) + c1 * tz;
                }
                let noodle = v[0].abs() < 0.06 && v[1].abs() < 0.06;
                let cheese = v[2] > 0.52 && y < 40;
                if noodle || cheese {
                    let cur = b.get(lx, y, lz);
                    if cur != bb.bedrock && cur != bb.water {
                        let mut carved = if y <= -55 { bb.lava } else { cave_air };
                        if y > -54 && d.blocks[b.get(lx, y - 1, lz) as usize].solid {
                            let roll = hash3(seed ^ 0xCAFE, x0 + lx, y, z0 + lz);
                            if roll & 511 == 0 {
                                carved = mushrooms[(roll >> 9 & 1) as usize];
                            }
                        }
                        b.set(lx, y, lz, carved);
                    }
                }
                y += 1;
            }
        }
    }

    // ---- trees (including canopies from neighbour columns)
    let oak = (d.block("oak_log").unwrap(), d.block("oak_leaves").unwrap());
    let birch = (d.block("birch_log").unwrap(), d.block("birch_leaves").unwrap());
    let spruce = (d.block("spruce_log").unwrap(), d.block("spruce_leaves").unwrap());
    for wz in z0 - 3..z0 + 19 {
        for wx in x0 - 3..x0 + 19 {
            let Some((kind, gy, th)) = tree_at(seed, wx, wz) else { continue };
            let (lx, lz) = (wx - x0, wz - z0);
            let inside = (0..16).contains(&lx) && (0..16).contains(&lz);
            if inside {
                let ground = b.get(lx, gy, lz);
                let ok = if kind == 3 { ground == bb.sand } else { ground == bb.grass_block || ground == bb.dirt };
                if !ok {
                    continue;
                }
            } else {
                // neighbour tree: trust the heightmap (same rule, deterministic)
                let (_, bi) = terrain(seed, wx, wz);
                if (kind == 3) != (bi == DESERT) {
                    continue;
                }
            }
            if kind == 3 {
                for y in 1..=th {
                    b.set(lx, gy + y, lz, bb.cactus);
                }
                continue;
            }
            let (log, leaves) = match kind { 1 => birch, 2 => spruce, _ => oak };
            let top = gy + th;
            if kind == 2 {
                // cone
                for y in (gy + 3)..=(top + 1) {
                    let rad = if y > top { 0 } else { ((top - y) / 2 % 3).min(2) + if (top - y) % 2 == 0 { 0 } else { 1 } };
                    let rad = rad.min(2);
                    for dz in -rad..=rad {
                        for dx in -rad..=rad {
                            if dx.abs() + dz.abs() <= rad + 1 && !(dx == 0 && dz == 0 && y <= top) {
                                if inside_any(lx + dx, lz + dz) && d.is_air(b.get(lx + dx, y, lz + dz)) {
                                    b.set(lx + dx, y, lz + dz, leaves);
                                }
                            }
                        }
                    }
                }
            } else {
                for y in (top - 2)..=(top + 1) {
                    let rad: i32 = if y >= top { 1 } else { 2 };
                    for dz in -rad..=rad {
                        for dx in -rad..=rad {
                            let corner = dx.abs() == rad && dz.abs() == rad;
                            if corner && (y >= top || hash3(seed, wx + dx, y, wz + dz) & 1 == 0) {
                                continue;
                            }
                            if inside_any(lx + dx, lz + dz) && d.is_air(b.get(lx + dx, y, lz + dz)) {
                                b.set(lx + dx, y, lz + dz, leaves);
                            }
                        }
                    }
                }
            }
            if inside {
                b.set(lx, gy, lz, bb.dirt);
                for y in 1..=th {
                    b.set(lx, gy + y, lz, log);
                }
            }
        }
    }

    // Decorate the surface after the trees so shade and occupied cells are known.
    let id = |name| d.block(name).unwrap();
    let plain_flowers = ["dandelion", "poppy", "cornflower", "oxeye_daisy", "azure_bluet",
        "red_tulip", "orange_tulip", "white_tulip", "pink_tulip"].map(id);
    let forest_flowers = ["dandelion", "poppy", "allium", "lily_of_the_valley"].map(id);
    let [tall, berries, dead, pumpkin, melon, cane, clay, kelp, kelp_plant, seagrass] =
        ["tall_grass", "sweet_berry_bush", "dead_bush", "pumpkin", "melon", "sugar_cane",
         "clay", "kelp", "kelp_plant", "seagrass"].map(id);
    for lz in 0..16i32 {
        for lx in 0..16i32 {
            let (x, z) = (x0 + lx, z0 + lz);
            let h = heights[lz as usize][lx as usize];
            let bi = biome[(lz * 16 + lx) as usize];
            let roll = hash3(seed ^ 0xF10, x, 0, z);
            let r = unit(roll);
            if h < SEA {
                if SEA - h <= 4 && unit(hash3(seed ^ 0xC1A, x.div_euclid(4), 0, z.div_euclid(4))) < 0.07 {
                    b.set(lx, h, lz, clay);
                }
                if bi == OCEAN && r < 0.10 {
                    if r < 0.03 && SEA - h >= 3 {
                        let height = (2 + ((roll >> 8) % 4) as i32).min(SEA - h);
                        for y in 1..=height {
                            b.set(lx, h + y, lz, if y == height { kelp } else { kelp_plant });
                        }
                    } else {
                        b.set(lx, h + 1, lz, seagrass);
                    }
                }
                continue;
            }
            if !d.is_air(b.get(lx, h + 1, lz)) {
                continue;
            }
            let floor = b.get(lx, h, lz);
            if h == SEA && r < 0.13 && [bb.sand, bb.grass_block, bb.dirt].contains(&floor)
                && [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().any(|&(dx, dz)| {
                    let (nx, nz) = (lx + dx, lz + dz);
                    if inside_any(nx, nz) { b.get(nx, h, nz) == bb.water }
                    else { terrain(seed, x + dx, z + dz).0 < SEA }
                })
            {
                for y in 1..=1 + ((roll >> 12) % 3) as i32 {
                    if !d.is_air(b.get(lx, h + y, lz)) { break; }
                    b.set(lx, h + y, lz, cane);
                }
                continue;
            }
            if bi == DESERT && floor == bb.sand && r < 0.025 {
                b.set(lx, h + 1, lz, dead);
            }
            if floor != bb.grass_block { continue; }
            let density = match bi { PLAINS => 0.18, FOREST => 0.08, TAIGA => 0.04, _ => 0.0 };
            let plant = if r < density {
                if roll & 15 == 0 && d.is_air(b.get(lx, h + 2, lz)) {
                    b.set(lx, h + 2, lz, tall);
                    tall
                } else { bb.short_grass }
            } else if bi == TAIGA && r < density + 0.015 {
                berries
            } else if matches!(bi, PLAINS | FOREST) && r < density + 0.015 {
                let flowers: &[BlockId] = if bi == PLAINS { &plain_flowers } else { &forest_flowers };
                flowers[(roll >> 8) as usize % flowers.len()]
            } else if r > 0.999 && matches!(bi, PLAINS | FOREST | TAIGA) {
                if bi == PLAINS && roll & 1 == 0 { melon } else { pumpkin }
            } else if r > 0.985 && matches!(bi, FOREST | TAIGA)
                && (2..=7).any(|dy| d.is_leaves(b.get(lx, h + dy, lz))) {
                mushrooms[(roll & 1) as usize]
            } else { continue };
            b.set(lx, h + 1, lz, plant);
        }
    }

    // ---- passive mobs
    let mut spawns = Vec::new();
    let mid_bi = biome[8 * 16 + 8];
    if matches!(mid_bi, PLAINS | FOREST | TAIGA | HILLS) && rng.chance(0.12) {
        let kinds = ["cow", "pig", "sheep", "chicken"];
        let k = d.mob_id[kinds[rng.range(0, 3) as usize]];
        for _ in 0..rng.range(2, 4) {
            let (lx, lz) = (rng.range(2, 13), rng.range(2, 13));
            let h = heights[lz as usize][lx as usize];
            if h > SEA && d.passable(b.get(lx, h + 1, lz)) && d.passable(b.get(lx, h + 2, lz)) {
                spawns.push((k, [x0 + lx, h + 1, z0 + lz]));
            }
        }
    }
    let extra = match mid_bi {
        TAIGA | FOREST if rng.chance(0.045) => Some("wolf"),
        PLAINS | DESERT | TAIGA if rng.chance(0.055) => Some("rabbit"),
        OCEAN if rng.chance(0.13) => Some("squid"),
        _ => None,
    };
    if let Some((name, &kind)) = extra.and_then(|name| d.mob_id.get(name).map(|kind| (name, kind))) {
        for _ in 0..rng.range(2, 3) {
            let (lx, lz) = (rng.range(2, 13), rng.range(2, 13));
            let h = heights[lz as usize][lx as usize];
            let y = h + if name == "squid" { 2 } else { 1 };
            let cell = b.get(lx, y, lz);
            if (name == "squid" && cell == bb.water) || (h >= SEA && d.passable(cell) && !d.is_liquid(cell)) {
                spawns.push((kind, [x0 + lx, y, z0 + lz]));
            }
        }
    }

    let secs = b.sections().into_iter().map(Arc::new).collect();
    (Column { secs, biome }, spawns)
}

#[inline]
fn inside_any(x: i32, z: i32) -> bool {
    (0..16).contains(&x) && (0..16).contains(&z)
}


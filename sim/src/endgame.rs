//! Minecraft 1.21.11 endgame & multi-dimension support:
//! - Dimensions (Overworld, Nether, End) with 8:1 portal scaling and End void death
//! - Nether & End terrain generators (Overworld `gen.rs` stays untouched for seed determinism)
//! - Endgame mobs & entities (blaze, enderman, piglin, ghast, ender_dragon, end_crystal, silverfish, wither_skeleton)
//! - Piglin gold armor pacification & barter loot table
//! - Seeded structure templates (Nether Fortress, Stronghold portal room, End Island, Nether Portal)
//! - Endgame verbs (`throw`, `barter`, `enter_portal`) and Nether/End bed explosions.

use crate::actions::n_arg;
use crate::ast::{Args, Val};
use crate::data::{data, BlockId, ItemId};
use crate::interactions::{ItemState, Plant};
use crate::path::P;
use crate::rng::{hash3, unit, Rng};
use crate::sim::{bdist, fail, pf, DropItem, Halt, Mob, Res, Sim, StoredStack, Target};
use crate::world::{Column, Section, World, NSEC, YMAX, YMIN};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Dimension {
    #[default]
    Overworld,
    Nether,
    End,
}

pub const NETHER_BIOMES: [&str; 5] = [
    "nether_wastes",
    "crimson_forest",
    "warped_forest",
    "soul_sand_valley",
    "basalt_deltas",
];

impl Dimension {
    pub fn name(self) -> &'static str {
        match self {
            Dimension::Overworld => "overworld",
            Dimension::Nether => "nether",
            Dimension::End => "end",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().trim_start_matches("minecraft:").trim_start_matches("the_") {
            "overworld" => Some(Dimension::Overworld),
            "nether" => Some(Dimension::Nether),
            "end" => Some(Dimension::End),
            _ => None,
        }
    }

    pub fn biome_name(self, b: u8) -> &'static str {
        match self {
            Dimension::Overworld => crate::gen::BIOMES.get(b as usize).copied().unwrap_or("plains"),
            Dimension::Nether => NETHER_BIOMES.get(b as usize).copied().unwrap_or("nether_wastes"),
            Dimension::End => "the_end",
        }
    }
}

/// Saved per-dimension state when the player is in another dimension.
#[derive(Clone)]
pub struct DimState {
    pub world: World,
    pub mobs: Vec<Mob>,
    pub drops: Vec<DropItem>,
    pub xp_orbs: Vec<(P, u32, u64)>,
    pub chests: Vec<P>,
    pub chest_inv: FxHashMap<P, Vec<StoredStack>>,
    pub placed: FxHashSet<P>,
    pub plants: FxHashMap<P, Plant>,
    pub explored: FxHashSet<(i32, i32)>,
}

/// Extra 1.21.11 endgame mobs appended at load time (keeps `mc.json` frozen & indices 0..12 identical).
pub fn extra_mobs() -> Vec<(&'static str, f32, f32, f32, bool, Vec<(&'static str, u8, u8)>)> {
    vec![
        ("blaze", 20.0, 6.0, 3.0, true, vec![("blaze_rod", 1, 1)]),
        ("enderman", 40.0, 7.0, 5.0, true, vec![("ender_pearl", 1, 1)]),
        ("piglin", 16.0, 5.0, 3.5, true, vec![("gold_nugget", 1, 3)]),
        ("ghast", 10.0, 8.0, 2.5, true, vec![("ghast_tear", 1, 1), ("gunpowder", 0, 2)]),
        ("ender_dragon", 200.0, 10.0, 6.0, true, vec![]),
        ("end_crystal", 1.0, 0.0, 0.0, false, vec![]),
        ("silverfish", 8.0, 1.0, 3.5, true, vec![]),
        ("wither_skeleton", 20.0, 8.0, 3.5, true, vec![("coal", 0, 1), ("bone", 0, 2)]),
    ]
}

/// Extra brewing recipes appended at load time (keeps `mc.json` frozen).
pub fn extra_brew_recipes() -> Vec<(&'static str, Vec<&'static str>)> {
    vec![
        ("slow_falling", vec!["nether_wart", "phantom_membrane"]),
        ("regeneration", vec!["nether_wart", "ghast_tear"]),
    ]
}

/// Weighted Piglin bartering table (Minecraft 1.21): returns (item_name, count, optional potion trait).
pub fn barter_roll(rng: &mut Rng) -> (&'static str, u32, Option<&'static str>) {
    // Total weight = 459 (matches vanilla ratios closely)
    let r = rng.range(0, 458);
    if r < 20 {
        ("ender_pearl", rng.range(2, 4) as u32, None)
    } else if r < 60 {
        ("obsidian", 1, None)
    } else if r < 100 {
        ("crying_obsidian", rng.range(1, 3) as u32, None)
    } else if r < 118 {
        ("potion", 1, Some("fire_resistance"))
    } else if r < 158 {
        ("string", rng.range(3, 9) as u32, None)
    } else if r < 198 {
        ("arrow", rng.range(6, 12) as u32, None)
    } else if r < 238 {
        ("fire_charge", 1, None)
    } else if r < 278 {
        ("gravel", rng.range(8, 16) as u32, None)
    } else if r < 318 {
        ("leather", rng.range(2, 4) as u32, None)
    } else if r < 358 {
        ("soul_sand", rng.range(2, 8) as u32, None)
    } else if r < 398 {
        ("nether_brick", rng.range(2, 8) as u32, None)
    } else if r < 428 {
        ("quartz", rng.range(5, 12) as u32, None)
    } else {
        ("iron_nugget", rng.range(10, 36) as u32, None)
    }
}

/// 8:1 Overworld -> Nether coordinate scaling.
pub fn overworld_to_nether(p: P) -> P {
    [p[0].div_euclid(8), p[1].clamp(36, 100), p[2].div_euclid(8)]
}

/// 1:8 Nether -> Overworld coordinate scaling.
pub fn nether_to_overworld(p: P) -> P {
    [p[0] * 8, p[1].clamp(64, 120), p[2] * 8]
}

/// Deterministic Stronghold portal room location for a world seed (radius 256..512 from origin).
pub fn default_stronghold_pos(seed: u64) -> P {
    let h = hash3(seed ^ 0x5720_4601, 13, 0, 37);
    let angle = unit(h) * std::f32::consts::TAU;
    let dist = 256.0 + unit(crate::rng::splitmix(h)) * 256.0;
    [(angle.cos() * dist).round() as i32, 24, (angle.sin() * dist).round() as i32]
}

fn fdist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

// ====================================================================== terrain generators

struct ColBuf {
    a: Vec<BlockId>,
}

impl ColBuf {
    fn new(fill: BlockId) -> Self {
        Self { a: vec![fill; NSEC * 4096] }
    }
    #[inline]
    fn set(&mut self, x: i32, y: i32, z: i32, b: BlockId) {
        if (0..16).contains(&x) && (0..16).contains(&z) && (YMIN..YMAX).contains(&y) {
            self.a[(((y - YMIN) << 8) | (z << 4) | x) as usize] = b;
        }
    }
    #[inline]
    fn get(&self, x: i32, y: i32, z: i32) -> BlockId {
        self.a[(((y - YMIN) << 8) | (z << 4) | x) as usize]
    }
    fn into_sections(self) -> Vec<Arc<Section>> {
        (0..NSEC)
            .map(|s| {
                let chunk = &self.a[s * 4096..(s + 1) * 4096];
                let first = chunk[0];
                if chunk.iter().all(|&b| b == first) {
                    return Arc::new(Section::Uniform(first));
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
                        return Arc::new(Section::Full(full));
                    }
                    idx[i] = k as u8;
                }
                Arc::new(Section::Pal { pal, idx })
            })
            .collect()
    }
}

/// Nether column: bedrock floor/roof, lava ocean (y <= 31), netherrack caverns, quartz/gold/debris, piglins.
pub fn gen_nether_column(seed: u64, cx: i32, cz: i32) -> (Column, Vec<(u8, [i32; 3])>) {
    let d = data();
    let bb = &d.b;
    let netherrack = d.block("netherrack").unwrap_or(bb.stone);
    let soul_sand = d.block("soul_sand").unwrap_or(bb.sand);
    let basalt = d.block("basalt").unwrap_or(bb.stone);
    let glowstone = d.block("glowstone").unwrap_or(bb.torch);
    let quartz = d.block("nether_quartz_ore").unwrap_or(netherrack);
    let gold = d.block("nether_gold_ore").unwrap_or(netherrack);
    let debris = d.block("ancient_debris").unwrap_or(netherrack);

    let mut buf = ColBuf::new(bb.air);
    let mut biome = vec![0u8; 256];
    let (x0, z0) = (cx * 16, cz * 16);
    let mut rng = Rng::new(hash3(seed ^ 0xAE74_E200, cx, 13, cz));

    for lz in 0..16 {
        for lx in 0..16 {
            let (wx, wz) = (x0 + lx, z0 + lz);
            let bval = crate::gen::fbm2(seed ^ 0xB10E, wx as f32 / 200.0, wz as f32 / 200.0, 2);
            let bi = if bval < -0.35 {
                3 // soul_sand_valley
            } else if bval < -0.15 {
                4 // basalt_deltas
            } else if bval > 0.35 {
                2 // warped_forest
            } else if bval > 0.15 {
                1 // crimson_forest
            } else {
                0 // nether_wastes
            };
            biome[(lz * 16 + lx) as usize] = bi;

            let floor_n = crate::gen::fbm2(seed ^ 0x4E71, wx as f32 / 48.0, wz as f32 / 48.0, 3);
            let ceil_n = crate::gen::fbm2(seed ^ 0x4E72, wx as f32 / 56.0, wz as f32 / 56.0, 2);
            let floor_y = (42.0 + floor_n * 24.0).round() as i32; // dips below 31 for lava lakes!
            let ceil_y = (104.0 + ceil_n * 14.0).round().clamp(82.0, 122.0) as i32;

            for y in YMIN..=127 {
                let blk = if y <= 0 || y == 127 {
                    bb.bedrock
                } else if y <= 3 && rng.chance(0.75 - y as f32 * 0.2) {
                    bb.bedrock
                } else if y >= 124 && rng.chance(0.75 - (127 - y) as f32 * 0.2) {
                    bb.bedrock
                } else if y <= floor_y {
                    if bi == 3 && y >= floor_y - 2 {
                        soul_sand
                    } else if bi == 4 && y >= floor_y - 2 {
                        basalt
                    } else {
                        netherrack
                    }
                } else if y <= 31 {
                    bb.lava
                } else if y >= ceil_y {
                    netherrack
                } else {
                    bb.air
                };
                buf.set(lx, y, lz, blk);
            }
            if ceil_y > floor_y + 8 && rng.chance(0.015) {
                buf.set(lx, ceil_y - 1, lz, glowstone);
            }
        }
    }

    // Nether ores
    for &(ore, lo, hi, size, tries) in &[
        (quartz, 10, 110, 8, 6),
        (gold, 10, 110, 6, 4),
        (debris, 8, 22, 2, 1),
    ] {
        for _ in 0..tries {
            let (mut x, mut y, mut z) = (rng.range(0, 15), rng.range(lo, hi), rng.range(0, 15));
            for _ in 0..size {
                if (4..123).contains(&y) && (0..16).contains(&x) && (0..16).contains(&z) {
                    if buf.get(x, y, z) == netherrack {
                        buf.set(x, y, z, ore);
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

    // Natural Nether mobs (piglins on land)
    let mut spawns = Vec::new();
    if rng.chance(0.14) {
        if let Some(&pk) = d.mob_id.get("piglin") {
            let (lx, lz) = (rng.range(2, 13), rng.range(2, 13));
            for y in (33..90).rev() {
                if buf.get(lx, y, lz) == bb.air
                    && buf.get(lx, y + 1, lz) == bb.air
                    && d.blocks[buf.get(lx, y - 1, lz) as usize].solid
                {
                    spawns.push((pk, [x0 + lx, y, z0 + lz]));
                    break;
                }
            }
        }
    }

    (Column { secs: buf.into_sections(), biome }, spawns)
}

/// End column: central End Island around (0, 60, 0) surrounded by void, plus distant outer islands.
pub fn gen_end_column(seed: u64, cx: i32, cz: i32) -> (Column, Vec<(u8, [i32; 3])>) {
    let d = data();
    let bb = &d.b;
    let end_stone = d.block("end_stone").unwrap_or(bb.stone);
    let mut buf = ColBuf::new(bb.air);
    let biome = vec![0u8; 256];
    let (x0, z0) = (cx * 16, cz * 16);
    let mut rng = Rng::new(hash3(seed ^ 0xE4D0_0001, cx, 7, cz));

    for lz in 0..16 {
        for lx in 0..16 {
            let (wx, wz) = (x0 + lx, z0 + lz);
            let r = ((wx * wx + wz * wz) as f32).sqrt();
            if r <= 48.0 {
                // Central End island: flat-ish top around y = 60, tapered bowl underside
                let edge = (1.0 - (r / 48.0).powi(2)).max(0.0);
                let top = 60;
                let bot = (60.0 - 26.0 * edge.sqrt()).round() as i32;
                for y in bot..=top {
                    buf.set(lx, y, lz, end_stone);
                }
            } else if r > 160.0 {
                let n = crate::gen::fbm2(seed ^ 0xE4D1, wx as f32 / 64.0, wz as f32 / 64.0, 2);
                if n > 0.25 {
                    let thick = ((n - 0.25) * 40.0).round() as i32;
                    for y in (58 - thick.min(18))..=60 {
                        buf.set(lx, y, lz, end_stone);
                    }
                }
            }
        }
    }

    let mut spawns = Vec::new();
    let dist_center = ((x0 + 8).pow(2) + (z0 + 8).pow(2)) as f32;
    if dist_center < 42.0 * 42.0 && rng.chance(0.25) {
        if let Some(&ek) = d.mob_id.get("enderman") {
            let (lx, lz) = (rng.range(2, 13), rng.range(2, 13));
            if buf.get(lx, 60, lz) == end_stone && buf.get(lx, 61, lz) == bb.air {
                spawns.push((ek, [x0 + lx, 61, z0 + lz]));
            }
        }
    }

    (Column { secs: buf.into_sections(), biome }, spawns)
}

// ====================================================================== Sim endgame methods

impl Sim {
    pub fn wearing_gold_armor(&self) -> bool {
        let d = data();
        self.p.armor.iter().flatten().any(|&id| d.iname(id).starts_with("golden_"))
    }

    pub fn has_effect(&self, name: &str) -> bool {
        self.p.effects.get(name).copied().unwrap_or(0.0) > 0.0
    }

    pub fn apply_effect(&mut self, name: &str, secs: f32) {
        let e = self.p.effects.entry(name.to_string()).or_insert(0.0);
        *e = e.max(secs);
    }

    pub fn dragon_hp(&self) -> f64 {
        let d = data();
        let Some(&dk) = d.mob_id.get("ender_dragon") else { return 0.0 };
        self.mobs
            .iter()
            .find(|m| m.kind == dk)
            .map_or(0.0, |m| m.hp.max(0.0).ceil() as f64)
    }

    pub fn end_crystal_count(&self) -> usize {
        let d = data();
        let Some(&ck) = d.mob_id.get("end_crystal") else { return 0 };
        self.mobs.iter().filter(|m| m.kind == ck).count()
    }

    pub fn is_mob_threatening(&self, m: &Mob) -> bool {
        if m.kind == 255 {
            return false;
        }
        let info = &data().mobs[m.kind as usize];
        if !info.hostile {
            return false;
        }
        if info.name == "piglin" && self.wearing_gold_armor() && !m.aggro {
            return false;
        }
        if info.name == "enderman" && !m.aggro {
            return false;
        }
        true
    }

    /// Transition between dimensions while preserving per-dimension worlds, mobs, chests, and plants.
    pub fn transition_dimension(&mut self, dest: Dimension, target_pos: P) {
        if self.dim != dest {
            let seed = self.world.seed;
            let cur_dim = self.dim;
            let next = self.other_dims.remove(&dest).unwrap_or_else(|| DimState {
                world: World::new_in(seed, dest),
                mobs: Vec::new(),
                drops: Vec::new(),
                xp_orbs: Vec::new(),
                chests: Vec::new(),
                chest_inv: FxHashMap::default(),
                placed: FxHashSet::default(),
                plants: FxHashMap::default(),
                explored: FxHashSet::default(),
            });
            let prev = DimState {
                world: std::mem::replace(&mut self.world, next.world),
                mobs: std::mem::replace(&mut self.mobs, next.mobs),
                drops: std::mem::replace(&mut self.drops, next.drops),
                xp_orbs: std::mem::replace(&mut self.xp_orbs, next.xp_orbs),
                chests: std::mem::replace(&mut self.chests, next.chests),
                chest_inv: std::mem::replace(&mut self.chest_inv, next.chest_inv),
                placed: std::mem::replace(&mut self.placed, next.placed),
                plants: std::mem::replace(&mut self.plants, next.plants),
                explored: std::mem::replace(&mut self.explored, next.explored),
            };
            self.other_dims.insert(cur_dim, prev);
            self.dim = dest;
            self.obs_blocks.clear();
            self.obs_ents.clear();
            self.obs_hb.clear();
            self.events.push(format!("entered {}", dest.name()));
        }
        self.p.pos = target_pos;
        self.load_area(2);
    }

    // ------------------------------------------------------------------ structures

    /// Place a 4x5 obsidian nether portal frame with lit `nether_portal` blocks and a safe landing pad.
    pub fn build_nether_portal(&mut self, origin: P) {
        let d = data();
        let obs = d.block("obsidian").unwrap();
        let portal = d.block("nether_portal").unwrap();
        let [ox, oy, oz] = origin;
        // Landing platform + clear headroom
        for dz in -2..=2 {
            for dx in -1..=4 {
                self.world.set(ox + dx, oy - 1, oz + dz, obs);
                for dy in 0..=4 {
                    self.world.set(ox + dx, oy + dy, oz + dz, d.b.air);
                }
            }
        }
        // Frame: x in 0..=3, y in 0..=4, z = 0
        for x in 0..=3 {
            self.world.set(ox + x, oy - 1, oz, obs);
            self.world.set(ox + x, oy + 3, oz, obs);
        }
        for y in 0..=2 {
            self.world.set(ox, oy + y, oz, obs);
            self.world.set(ox + 3, oy + y, oz, obs);
            for x in 1..=2 {
                self.world.set(ox + x, oy + y, oz, portal);
            }
        }
    }

    /// Simplified Nether Fortress: nether_bricks platform, blaze spawner + blazes, soul_sand + nether_wart, chest.
    pub fn build_nether_fortress(&mut self, origin: P) {
        let d = data();
        let brick = d.block("nether_bricks").unwrap_or(d.b.stone);
        let fence = d.block("nether_brick_fence").unwrap_or(brick);
        let soul_sand = d.block("soul_sand").unwrap_or(d.b.sand);
        let wart = d.block("nether_wart").unwrap_or(d.b.short_grass);
        let spawner = d.block("spawner").unwrap_or(brick);
        let [ox, oy, oz] = origin;

        // 11x11 platform with clear air above and pillars down
        for dz in -5..=5 {
            for dx in -5..=5 {
                self.world.set(ox + dx, oy - 1, oz + dz, brick);
                for dy in 0..=5 {
                    self.world.set(ox + dx, oy + dy, oz + dz, d.b.air);
                }
                if dx.abs() == 5 || dz.abs() == 5 {
                    if dx.abs() != 0 && dz.abs() != 0 {
                        self.world.set(ox + dx, oy, oz + dz, fence);
                    }
                }
            }
        }
        // Blaze spawner at center
        self.world.set(ox, oy, oz, spawner);
        // Soul sand + nether wart patch
        for dx in -3..=-2 {
            for dz in -3..=-2 {
                self.world.set(ox + dx, oy - 1, oz + dz, soul_sand);
                self.world.set(ox + dx, oy, oz + dz, wart);
            }
        }
        // Fortress loot chest
        let cp = [ox + 3, oy, oz + 3];
        self.world.set(cp[0], cp[1], cp[2], d.b.chest);
        if !self.chests.contains(&cp) {
            self.chests.push(cp);
        }
        let mut loot = Vec::new();
        for (name, n) in [("gold_ingot", 4u16), ("diamond", 2), ("iron_ingot", 3), ("nether_wart", 4)] {
            if let Some(it) = d.item(name) {
                loot.push((it, n, ItemState::default()));
            }
        }
        self.chest_inv.insert(cp, loot);

        // Spawn 2 blazes + 1 wither_skeleton
        if let Some(&bk) = d.mob_id.get("blaze") {
            for p in [[ox + 2, oy, oz], [ox - 2, oy, oz]] {
                let uid = self.uid();
                self.mobs.push(Mob::new(uid, bk, pf(p)));
            }
        }
        if let Some(&wk) = d.mob_id.get("wither_skeleton") {
            let uid = self.uid();
            self.mobs.push(Mob::new(uid, wk, pf([ox, oy, oz + 3])));
        }
        self.nether_fortress_placed = true;
    }

    /// Simplified Stronghold portal room: stone_bricks room, 12 `end_portal_frame` ring, lava beneath, silverfish.
    pub fn build_stronghold_portal_room(&mut self, origin: P, prefilled: usize) {
        let d = data();
        let sb = d.block("stone_bricks").unwrap_or(d.b.stone);
        let msb = d.block("mossy_stone_bricks").unwrap_or(sb);
        let frame = d.block("end_portal_frame").unwrap();
        let bars = d.block("iron_bars").unwrap_or(sb);
        let [ox, oy, oz] = origin;

        // 9x6x9 stone brick chamber
        for dy in -2i32..=5 {
            for dz in -4i32..=4 {
                for dx in -4i32..=4 {
                    let wall = dx.abs() == 4 || dz.abs() == 4 || dy == -2 || dy == 5;
                    let blk = if wall {
                        if (dx + dz + dy) & 3 == 0 { msb } else { sb }
                    } else if dy == -1 {
                        sb
                    } else {
                        d.b.air
                    };
                    self.world.set(ox + dx, oy + dy, oz + dz, blk);
                }
            }
        }
        // Decorative iron bars on walls
        self.world.set(ox - 4, oy + 2, oz, bars);
        self.world.set(ox + 4, oy + 2, oz, bars);

        // Lava pool inside 3x3 pit below portal frames
        for dz in -1..=1 {
            for dx in -1..=1 {
                self.world.set(ox + dx, oy - 1, oz + dz, d.b.lava);
                self.world.set(ox + dx, oy, oz + dz, d.b.air);
            }
        }

        // 12 end_portal_frame blocks in 5x5 ring (excluding corners)
        let mut ring = Vec::with_capacity(12);
        for dx in -1..=1 {
            ring.push([ox + dx, oy, oz - 2]);
            ring.push([ox + dx, oy, oz + 2]);
        }
        for dz in -1..=1 {
            ring.push([ox - 2, oy, oz + dz]);
            ring.push([ox + 2, oy, oz + dz]);
        }
        for (idx, p) in ring.iter().enumerate() {
            self.world.set(p[0], p[1], p[2], frame);
            self.portal_frames.insert(*p, idx < prefilled);
        }
        if prefilled >= 12 {
            let ep = d.block("end_portal").unwrap();
            for dz in -1..=1 {
                for dx in -1..=1 {
                    self.world.set(ox + dx, oy, oz + dz, ep);
                }
            }
        }
        // Spawn a silverfish
        if let Some(&sk) = d.mob_id.get("silverfish") {
            let uid = self.uid();
            self.mobs.push(Mob::new(uid, sk, pf([ox, oy, oz + 3])));
        }
        self.stronghold_pos = Some(origin);
    }

    /// Build the central End Island: 10 obsidian pillars + `end_crystal`s, exit bedrock fountain, obsidian spawn pad, and `ender_dragon`.
    pub fn build_end_island(&mut self) {
        let d = data();
        let obs = d.block("obsidian").unwrap();
        let bedrock = d.b.bedrock;
        let end_stone = d.block("end_stone").unwrap_or(d.b.stone);

        // Ensure core island surface is loaded around origin
        for cx in -3..=3 {
            for cz in -3..=3 {
                self.world.get(cx * 16, 60, cz * 16);
            }
        }
        // Safe obsidian spawn platform at (40, 60, 0) connected to island
        for dz in -2..=2 {
            for dx in -2..=2 {
                self.world.set(40 + dx, 60, dz, obs);
                for dy in 1..=4 {
                    self.world.set(40 + dx, 60 + dy, dz, d.b.air);
                }
            }
        }
        // Central bedrock exit fountain at (0, 60..=64, 0)
        for dz in -2i32..=2 {
            for dx in -2i32..=2 {
                let edge = dx.abs() == 2 || dz.abs() == 2;
                let corner = dx.abs() == 2 && dz.abs() == 2;
                self.world.set(dx, 60, dz, if corner { end_stone } else { bedrock });
                if edge && !corner {
                    self.world.set(dx, 61, dz, bedrock);
                } else if !edge {
                    self.world.set(dx, 61, dz, d.b.air);
                }
            }
        }
        for y in 61..=64 {
            self.world.set(0, y, 0, bedrock);
        }

        // 10 obsidian pillars in a circle (radius 30, heights 12..=30) with an end_crystal atop each
        let ck = d.mob_id.get("end_crystal").copied();
        for idx in 0..10 {
            let ang = (idx as f32) * std::f32::consts::TAU / 10.0;
            let px = (ang.cos() * 30.0).round() as i32;
            let pz = (ang.sin() * 30.0).round() as i32;
            let height = 12 + (idx * 2) as i32;
            for y in 58..=(60 + height) {
                for dz in -1..=1 {
                    for dx in -1..=1 {
                        self.world.set(px + dx, y, pz + dz, obs);
                    }
                }
            }
            self.world.set(px, 60 + height + 1, pz, bedrock);
            if let Some(k) = ck {
                let uid = self.uid();
                let mut crystal = Mob::new(uid, k, pf([px, 60 + height + 2, pz]));
                crystal.hp = 1.0;
                self.mobs.push(crystal);
            }
        }

        // Spawn Ender Dragon if not already defeated and none alive
        if !self.dragon_defeated {
            if let Some(&dk) = d.mob_id.get("ender_dragon") {
                if !self.mobs.iter().any(|m| m.kind == dk) {
                    let uid = self.uid();
                    let mut dragon = Mob::new(uid, dk, [0.0, 78.0, -20.0]);
                    dragon.aggro = true;
                    dragon.phase = 0; // circling
                    dragon.phase_t = 0.0;
                    self.mobs.push(dragon);
                }
            }
        }
        self.end_initialized = true;
    }

    /// Fill the central End exit portal fountain with `end_portal` blocks upon defeating the dragon.
    pub fn activate_end_exit_portal(&mut self) {
        let d = data();
        let ep = d.block("end_portal").unwrap();
        for dz in -1..=1 {
            for dx in -1..=1 {
                if dx == 0 && dz == 0 {
                    continue; // central bedrock column
                }
                self.world.set(dx, 61, dz, ep);
            }
        }
    }

    /// Place a 3x3 surface/cave lava pool at `origin` (helper for scenarios & tests).
    pub fn build_lava_pool(&mut self, origin: P) {
        let d = data();
        let [ox, oy, oz] = origin;
        for dz in -1..=1 {
            for dx in -1..=1 {
                self.world.set(ox + dx, oy, oz + dz, d.b.lava);
                self.world.set(ox + dx, oy + 1, oz + dz, d.b.air);
                if !d.blocks[self.world.get(ox + dx, oy - 1, oz + dz) as usize].solid {
                    self.world.set(ox + dx, oy - 1, oz + dz, d.b.stone);
                }
            }
        }
    }

    // ------------------------------------------------------------------ end portal frame activation

    /// Check if `frame_pos` belongs to a 12-frame 5x5 End Portal ring and activate the 3x3 `end_portal` when all 12 have eyes.
    /// Returns `(filled_count, activated)`.
    pub fn try_activate_end_portal(&mut self, frame_pos: P) -> (usize, bool) {
        let d = data();
        let frame = d.block("end_portal_frame").unwrap();
        let ep = d.block("end_portal").unwrap();
        let [px, py, pz] = frame_pos;

        for dz in -2..=2 {
            for dx in -2..=2 {
                let (cx, cz) = (px + dx, pz + dz);
                let mut ring = Vec::with_capacity(12);
                for i in -1..=1 {
                    ring.push([cx + i, py, cz - 2]);
                    ring.push([cx + i, py, cz + 2]);
                    ring.push([cx - 2, py, cz + i]);
                    ring.push([cx + 2, py, cz + i]);
                }
                if !ring.contains(&frame_pos) {
                    continue;
                }
                if ring.iter().all(|q| self.world.get(q[0], q[1], q[2]) == frame) {
                    let filled = ring
                        .iter()
                        .filter(|q| self.portal_frames.get(*q).copied().unwrap_or(false))
                        .count();
                    if filled == 12 {
                        for iz in -1..=1 {
                            for ix in -1..=1 {
                                self.world.set(cx + ix, py, cz + iz, ep);
                            }
                        }
                        self.events.push("end_portal activated".into());
                        return (12, true);
                    }
                    return (filled, false);
                }
            }
        }
        (1, false)
    }

    // ------------------------------------------------------------------ verbs: enter_portal, throw, barter

    pub fn enter_portal_at(&mut self, portal_pos: P) -> Res<()> {
        let d = data();
        let np = d.block("nether_portal").unwrap();
        let ep = d.block("end_portal").unwrap();
        let b = self.world.get(portal_pos[0], portal_pos[1], portal_pos[2]);
        if b != np && b != ep {
            return fail("no_target_known", "no active portal there");
        }
        self.goto(portal_pos, 2.5)?;
        self.spend(1.5)?;
        let cur = self.world.get(portal_pos[0], portal_pos[1], portal_pos[2]);
        if cur == np {
            match self.dim {
                Dimension::Overworld => {
                    let dest_pos = overworld_to_nether(portal_pos);
                    self.transition_dimension(Dimension::Nether, dest_pos);
                    if self.find_blocks(dest_pos, &[np], 16, 1).is_empty() {
                        self.build_nether_portal([dest_pos[0] - 1, dest_pos[1], dest_pos[2]]);
                    }
                    // Stand safely right in front of the arrival portal
                    self.p.pos = [dest_pos[0], dest_pos[1], dest_pos[2] + 1];
                    let seed = self.world.seed;
                    if !(890_000..=899_999).contains(&seed) && !self.nether_fortress_placed {
                        let fp = [dest_pos[0] + 48, dest_pos[1].clamp(44, 72), dest_pos[2] + 32];
                        self.build_nether_fortress(fp);
                    }
                    self.last_note = Some(format!(
                        "entered nether at ({},{},{})",
                        self.p.pos[0], self.p.pos[1], self.p.pos[2]
                    ));
                }
                Dimension::Nether => {
                    let approx = nether_to_overworld(portal_pos);
                    self.transition_dimension(Dimension::Overworld, approx);
                    // Search across all Y heights within XZ radius 16 to link back to existing Overworld portal
                    let existing = self.find_portal_in_column(approx[0], approx[2], 16, np);
                    let land = if let Some(p) = existing {
                        [p[0], p[1], p[2] + 1]
                    } else {
                        let gy = self.world.ground_y(approx[0], approx[2]).max(63);
                        let p = [approx[0], gy + 1, approx[2]];
                        self.build_nether_portal([p[0] - 1, p[1], p[2]]);
                        [p[0], p[1], p[2] + 1]
                    };
                    self.p.pos = land;
                    self.last_note = Some(format!(
                        "entered overworld at ({},{},{})",
                        self.p.pos[0], self.p.pos[1], self.p.pos[2]
                    ));
                }
                Dimension::End => return fail("invalid", "nether portals do not work in the end"),
            }
            self.progress += 1;
            return Ok(());
        }
        // End portal
        match self.dim {
            Dimension::Overworld => {
                let spawn_pad = [40, 61, 0];
                self.transition_dimension(Dimension::End, spawn_pad);
                if !self.end_initialized {
                    self.build_end_island();
                }
                self.p.pos = spawn_pad;
                self.last_note = Some("entered end at (40,61,0)".into());
            }
            Dimension::End => {
                let home = self.p.spawn;
                self.transition_dimension(Dimension::Overworld, home);
                self.events.push("escaped the end".into());
                self.last_note = Some(format!(
                    "returned to overworld at ({},{},{})",
                    home[0], home[1], home[2]
                ));
            }
            Dimension::Nether => return fail("invalid", "end portals do not work in the nether"),
        }
        self.progress += 1;
        Ok(())
    }

    /// Search all Y layers within XZ radius `r` around `(cx, cz)` for the nearest `block` (full-height portal linking).
    fn find_portal_in_column(&mut self, cx: i32, cz: i32, r: i32, target: BlockId) -> Option<P> {
        let mut best: Option<(i64, P)> = None;
        for z in (cz - r)..=(cz + r) {
            for x in (cx - r)..=(cx + r) {
                for y in YMIN..YMAX {
                    if self.world.get(x, y, z) == target {
                        // Prefer bottom-most block of the portal frame
                        if y > YMIN && self.world.get(x, y - 1, z) == target {
                            continue;
                        }
                        let d2 = i64::from(x - cx).pow(2) + i64::from(z - cz).pow(2);
                        if best.map_or(true, |(bd, _)| d2 < bd) {
                            best = Some((d2, [x, y, z]));
                        }
                    }
                }
            }
        }
        best.map(|(_, p)| p)
    }

    pub fn v_enter_portal(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let np = d.block("nether_portal").unwrap();
        let ep = d.block("end_portal").unwrap();
        let p = match a.get("at") {
            Some(v) => {
                let t = self.resolve(v)?;
                self.target_pos(&t)
                    .ok_or(Halt::Fail("no_target_known", "portal target gone".into()))?
            }
            None => {
                let me = self.p.pos;
                *self
                    .find_blocks(me, &[np, ep], 32, 1)
                    .first()
                    .ok_or(Halt::Fail("no_target_known", "no active portal within 32".into()))?
            }
        };
        self.enter_portal_at(p)
    }

    pub fn v_throw(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let ids = crate::actions::item_ids(a.get("item"));
        let Some(&it) = ids.iter().find(|i| self.count1(**i) > 0) else {
            return fail("missing_items", "required throwable item is missing");
        };
        match d.iname(it) {
            "ender_eye" => self.throw_ender_eye(it),
            "ender_pearl" => self.throw_ender_pearl(it, a),
            other => fail("invalid", format!("cannot throw {other}")),
        }
    }

    fn throw_ender_eye(&mut self, eye: ItemId) -> Res<()> {
        if self.dim != Dimension::Overworld {
            return fail("invalid", "ender_eye only locates strongholds in the overworld");
        }
        let sh = self
            .stronghold_pos
            .unwrap_or_else(|| default_stronghold_pos(self.world.seed));
        self.hold(eye);
        self.spend(1.0)?;
        self.take_items(&[eye], 1);

        let me = self.p.pos;
        let dx = sh[0] - me[0];
        let dz = sh[2] - me[2];
        let dist = ((dx * dx + dz * dz) as f32).sqrt();
        let ang = (dx as f32).atan2(-(dz as f32)).to_degrees();
        let ang = if ang < 0.0 { ang + 360.0 } else { ang };
        let dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
        let dir = if dist < 6.0 {
            "below"
        } else {
            dirs[((ang + 22.5) / 45.0) as usize % 8]
        };

        // 20% shatter chance like vanilla; otherwise drops nearby along flight vector
        let shattered = self.rng.chance(0.2);
        if shattered {
            self.events.push("ender_eye shattered".into());
        } else {
            let step = dist.min(3.0);
            let (ux, uz) = if dist > 0.1 {
                (dx as f32 / dist, dz as f32 / dist)
            } else {
                (0.0, 0.0)
            };
            let drop_pos = [
                me[0] + (ux * step).round() as i32,
                me[1],
                me[2] + (uz * step).round() as i32,
            ];
            self.spawn_drop(eye, 1, drop_pos, ItemState::default());
        }

        let note = format!(
            "stronghold {dir} ({dx:+},{dz:+}) ~{}m{}",
            dist.round() as i32,
            if shattered { " shattered" } else { "" }
        );
        self.events.push(note.clone());
        self.last_note = Some(note);
        self.progress += 1;
        Ok(())
    }

    fn throw_ender_pearl(&mut self, pearl: ItemId, a: &Args) -> Res<()> {
        let me = self.p.pos;
        let dest = if let Some(v) = a.get("at") {
            let t = self.resolve(v)?;
            let mut tp = self
                .target_pos(&t)
                .ok_or(Halt::Fail("no_target_known", "pearl target gone".into()))?;
            // Clamp throw distance to 48 blocks
            let dist = bdist(me, tp);
            if dist > 48.0 {
                let s = 48.0 / dist;
                tp = [
                    me[0] + ((tp[0] - me[0]) as f32 * s).round() as i32,
                    me[1] + ((tp[1] - me[1]) as f32 * s).round() as i32,
                    me[2] + ((tp[2] - me[2]) as f32 * s).round() as i32,
                ];
            }
            tp
        } else {
            let (dx, dy, dz) = match a.get("dir").and_then(Val::as_name).unwrap_or("north") {
                "south" => (0, 0, 12),
                "east" => (12, 0, 0),
                "west" => (-12, 0, 0),
                "up" => (0, 12, 0),
                "down" => (0, -8, 0),
                _ => (0, 0, -12),
            };
            [me[0] + dx, me[1] + dy, me[2] + dz]
        };

        self.hold(pearl);
        self.spend(0.8)?;
        self.take_items(&[pearl], 1);

        // Find nearest standable height near dest
        let land = (0..=8)
            .flat_map(|d| if d == 0 { vec![0] } else { vec![d, -d] })
            .map(|dy| [dest[0], (dest[1] + dy).clamp(YMIN + 1, YMAX - 3), dest[2]])
            .find(|p| self.world.standable(p[0], p[1], p[2]))
            .unwrap_or_else(|| {
                let gy = self.world.ground_y(dest[0], dest[2]);
                if gy > YMIN {
                    [dest[0], gy + 1, dest[2]]
                } else {
                    dest
                }
            });

        self.p.pos = land;
        self.load_area(2);
        self.last_note = Some(format!("teleported to ({},{},{})", land[0], land[1], land[2]));
        self.progress += 1;
        if !self.has_effect("slow_falling") {
            self.hurt(5.0, "ender_pearl", true)?;
        }
        Ok(())
    }

    pub fn v_barter(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let n = n_arg(a, "n", 1);
        if n == 0 {
            return Ok(());
        }
        let gold = d.item("gold_ingot").unwrap();
        if self.count1(gold) == 0 {
            return fail("missing_items", "needs gold_ingot to barter");
        }
        let pk = *d
            .mob_id
            .get("piglin")
            .ok_or(Halt::Fail("invalid", "piglin unavailable".into()))?;
        let uid = match a.get("with") {
            Some(v) => match self.resolve(v)? {
                Target::Mob(u) if self.mob_by_uid(u).is_some_and(|m| m.kind == pk) => u,
                _ => return fail("invalid", "barter requires a #piglin"),
            },
            None => self
                .nearest_mob("piglin", None)
                .ok_or(Halt::Fail("no_target_known", "no piglin nearby".into()))?,
        };
        self.approach(&Target::Mob(uid), 3.0)?;
        for _ in 0..n {
            if self.count1(gold) == 0 {
                return fail("missing_items", "ran out of gold_ingot");
            }
            if self.mob_by_uid(uid).is_none() {
                return fail("no_target_known", "piglin gone");
            }
            self.hold(gold);
            self.spend(1.5)?;
            self.take_items(&[gold], 1);
            let (item_name, count, potion) = barter_roll(&mut self.rng);
            if let Some(id) = d.item(item_name) {
                let state = ItemState {
                    potion: potion.map(str::to_string),
                    ..Default::default()
                };
                self.give_state(id, count, state);
            }
            self.progress += 1;
        }
        Ok(())
    }

    // ------------------------------------------------------------------ bed explosion (Nether/End)

    pub fn explode_bed(&mut self, bed: P) -> Res<()> {
        let d = data();
        self.goto(bed, 3.0)?;
        self.spend(0.4)?;
        // Destroy the bed
        self.world.set(bed[0], bed[1], bed[2], d.b.air);
        // Carve soft blocks in radius 2
        for dz in -2..=2 {
            for dy in -1..=2 {
                for dx in -2i32..=2 {
                    if dx * dx + dy * dy + dz * dz <= 5 {
                        let q = [bed[0] + dx, bed[1] + dy, bed[2] + dz];
                        let b = self.world.get(q[0], q[1], q[2]);
                        let info = &d.blocks[b as usize];
                        if info.hardness >= 0.0
                            && info.hardness < 20.0
                            && d.bname(b) != "end_stone"
                            && !d.is_liquid(b)
                            && !d.is_air(b)
                        {
                            self.world.set(q[0], q[1], q[2], d.b.air);
                        }
                    }
                }
            }
        }
        self.events.push("bed exploded".into());
        self.progress += 1;

        // Massive blast damage to nearby mobs (especially perched Ender Dragon!)
        let center = pf(bed);
        let targets: Vec<(u32, f32)> = self
            .mobs
            .iter()
            .filter(|m| m.kind != 255)
            .filter_map(|m| {
                let dist = fdist(m.pos, center);
                (dist <= 10.0).then_some((m.uid, (50.0 * (1.0 - dist / 10.0)).max(10.0)))
            })
            .collect();
        for (uid, dmg) in targets {
            if let Some(idx) = self.mobs.iter().position(|m| m.uid == uid) {
                self.damage_mob(idx, dmg, false);
            }
        }

        // Player blast damage (reduced by armor, halved by offhand shield)
        let pdist = fdist(pf(self.p.pos), center);
        let mut pdmg = (12.0 * (1.0 - pdist / 8.0)).max(0.0);
        if self.p.offhand.is_some_and(|id| d.iname(id) == "shield") {
            pdmg *= 0.5;
            self.wear_offhand(1);
        }
        if pdmg > 0.0 {
            self.hurt(pdmg, "bed", true)?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------ endgame mob AI & kill hooks

    /// Step an endgame mob (`blaze`, `enderman`, `piglin`, `ghast`, `ender_dragon`, `end_crystal`).
    /// Returns `Ok(true)` if handled here, `Ok(false)` to fall through to default `mobs_step` logic.
    pub fn step_endgame_mob(&mut self, i: usize, dt: f32) -> Res<bool> {
        let d = data();
        let kind = self.mobs[i].kind;
        let name = d.mobs[kind as usize].name.as_str();
        let pp = pf(self.p.pos);

        match name {
            "end_crystal" => {
                // Stationary; never moves or despawns
                Ok(true)
            }
            "piglin" => {
                let dist = fdist(self.mobs[i].pos, pp);
                if dist > 64.0 {
                    return Ok(false); // let caller handle despawn
                }
                if self.wearing_gold_armor() && !self.mobs[i].aggro {
                    return Ok(true); // pacified by gold armor!
                }
                Ok(false) // standard melee aggro
            }
            "enderman" => {
                // Neutral until provoked (`aggro == true`)
                if !self.mobs[i].aggro {
                    return Ok(true);
                }
                Ok(false) // chases & melee hits when aggro
            }
            "blaze" => {
                let pos = self.mobs[i].pos;
                let dist = fdist(pos, pp);
                if dist > 64.0 {
                    return Ok(false);
                }
                if dist < 20.0 && (self.mobs[i].aggro || self.los(pos, pp)) {
                    self.mobs[i].aggro = true;
                }
                if !self.mobs[i].aggro {
                    return Ok(true);
                }
                let mm = &mut self.mobs[i];
                mm.cd = (mm.cd - dt).max(0.0);
                let keep = 6.0;
                if dist > keep {
                    let step = (d.mobs[kind as usize].speed * dt).min(dist - keep);
                    for k in 0..3 {
                        mm.pos[k] += (pp[k] - mm.pos[k]) / dist * step;
                    }
                }
                let dist = fdist(mm.pos, pp);
                let mpos = mm.pos;
                if dist < 18.0 && mm.cd <= 0.0 {
                    mm.cd = 3.0;
                    if self.rng.chance(0.6) && !self.shield_blocks(mpos) {
                        if !self.has_effect("fire_resistance") {
                            self.p.fire = self.p.fire.max(5.0);
                            self.hurt(5.0, "#blaze", true)?;
                        }
                    }
                }
                Ok(true)
            }
            "ghast" => {
                let pos = self.mobs[i].pos;
                let dist = fdist(pos, pp);
                if dist > 80.0 {
                    return Ok(true);
                }
                if dist < 48.0 {
                    self.mobs[i].aggro = true;
                }
                if !self.mobs[i].aggro {
                    return Ok(true);
                }
                let mm = &mut self.mobs[i];
                mm.cd = (mm.cd - dt).max(0.0);
                let mpos = mm.pos;
                if dist < 40.0 && mm.cd <= 0.0 {
                    mm.cd = 3.5;
                    if self.rng.chance(0.5) && !self.shield_blocks(mpos) {
                        if !self.has_effect("fire_resistance") {
                            self.p.fire = self.p.fire.max(4.0);
                            self.hurt(6.0, "#ghast", true)?;
                        }
                    }
                }
                Ok(true)
            }
            "ender_dragon" => {
                let crystals = self.end_crystal_count();
                let mm = &mut self.mobs[i];
                mm.phase_t += dt;
                mm.cd = (mm.cd - dt).max(0.0);

                if mm.phase == 0 {
                    // Circling phase: orbit around (0, 78, 0) radius 22, heal from live crystals
                    let ang = mm.phase_t * 0.35;
                    mm.pos = [ang.cos() * 22.0, 78.0, ang.sin() * 22.0];
                    if crystals > 0 && mm.hp < 200.0 {
                        mm.hp = (mm.hp + 2.0 * dt).min(200.0);
                    }
                    let perch_after = if crystals == 0 { 10.0 } else { 20.0 };
                    if mm.phase_t >= perch_after {
                        mm.phase = 1;
                        mm.phase_t = 0.0;
                        mm.pos = [0.5, 62.0, 0.5];
                        self.events.push("ender_dragon perched at fountain".into());
                    } else if fdist(mm.pos, pp) < 28.0 && mm.cd <= 0.0 {
                        mm.cd = 4.5;
                        let mpos = mm.pos;
                        if self.rng.chance(0.35) && !self.shield_blocks(mpos) {
                            self.hurt(4.0, "#ender_dragon", true)?;
                        }
                    }
                } else {
                    // Perching phase at central fountain (0, 62, 0) — vulnerable to melee & beds!
                    mm.pos = [0.5, 62.0, 0.5];
                    let dist = fdist(mm.pos, pp);
                    let mpos = mm.pos;
                    let breath = dist < 5.0 && mm.cd <= 0.0;
                    if breath {
                        mm.cd = 3.0;
                    }
                    if mm.phase_t >= 12.0 {
                        mm.phase = 0;
                        mm.phase_t = 0.0;
                        mm.pos = [22.0, 78.0, 0.0];
                    }
                    if breath && !self.shield_blocks(mpos) {
                        self.hurt(3.0, "#ender_dragon", true)?;
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Hook called from `damage_mob` when a mob dies.
    pub fn on_endgame_mob_killed(&mut self, m: &Mob) {
        let d = data();
        let name = d.mobs[m.kind as usize].name.as_str();
        match name {
            "end_crystal" => {
                self.events.push("end_crystal destroyed".into());
                // Crystal tether explosion damages Ender Dragon if within 48m
                if let Some(&dk) = d.mob_id.get("ender_dragon") {
                    if let Some(di) = self.mobs.iter().position(|x| x.kind == dk) {
                        if fdist(self.mobs[di].pos, m.pos) <= 48.0 {
                            self.damage_mob(di, 10.0, false);
                        }
                    }
                }
            }
            "ender_dragon" => {
                self.dragon_defeated = true;
                self.p.xp += 12000;
                *self.stats.entry("dragon_kills").or_insert(0) += 1;
                self.activate_end_exit_portal();
                self.events.push("dragon defeated".into());
            }
            _ => {}
        }
    }
}

// ====================================================================== unit tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{Args, Stmt, Val};
    use serde_json::json;

    fn call(sim: &mut Sim, verb: &str, pairs: Vec<(&str, Val)>) -> crate::Outcome {
        let mut args = Args::default();
        for (k, v) in pairs {
            args.insert(k.to_string(), v);
        }
        let stmt = Stmt::Call { verb: verb.to_string(), args, until: None };
        sim.run_act(&stmt, None)
    }

    fn flat_arena(seed: u64) -> Sim {
        let mut sim = Sim::new(seed);
        sim.setup(&json!({"cmd": "peaceful", "on": true})).unwrap();
        sim.setup(&json!({"cmd": "spawning", "on": false})).unwrap();
        sim.setup(&json!({"cmd": "clear_mobs"})).unwrap();
        sim.setup(&json!({"cmd": "tp", "pos": [0, 155, 0]})).unwrap();
        sim.setup(&json!({"cmd": "fill", "block": "air", "from": [-12, 155, -12], "to": [12, 175, 12]})).unwrap();
        sim.setup(&json!({"cmd": "fill", "block": "grass_block", "from": [-12, 154, -12], "to": [12, 154, 12]})).unwrap();
        sim
    }

    #[test]
    fn water_lava_mixing_makes_obsidian() {
        let mut sim = flat_arena(42);
        sim.setup(&json!({"cmd": "setblock", "block": "lava", "pos": [2, 154, 0]})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "water_bucket", "n": 1})).unwrap();

        let out = call(&mut sim, "use", vec![
            ("item", Val::Name("water_bucket".into())),
            ("on", Val::Pos([crate::ast::Coord::Abs(3), crate::ast::Coord::Abs(154), crate::ast::Coord::Abs(0)])),
        ]);
        assert_eq!(out.status, "ok", "res: {}", out.res);
        // Water placed at (3, 155, 0); wait - lava is at (2, 154, 0), let's also test direct adjacent at same y!
        sim.setup(&json!({"cmd": "give", "item": "water_bucket", "n": 1})).unwrap();
        sim.setup(&json!({"cmd": "setblock", "block": "lava", "pos": [2, 155, 0]})).unwrap();
        let out2 = call(&mut sim, "use", vec![
            ("item", Val::Name("water_bucket".into())),
            ("on", Val::Pos([crate::ast::Coord::Abs(2), crate::ast::Coord::Abs(155), crate::ast::Coord::Abs(0)])),
        ]);
        assert_eq!(out2.status, "ok", "res: {}", out2.res);
        assert_eq!(data().bname(sim.world.get(2, 155, 0)), "obsidian");
    }

    #[test]
    fn nether_portal_8_to_1_transition_and_back() {
        let mut sim = flat_arena(42);
        // Place a lit nether portal at Overworld (80, 155, -64)
        sim.setup(&json!({"cmd": "tp", "pos": [80, 155, -62]})).unwrap();
        sim.setup(&json!({"cmd": "fill", "block": "grass_block", "from": [74, 154, -70], "to": [86, 154, -58]})).unwrap();
        sim.setup(&json!({"cmd": "fill", "block": "air", "from": [74, 155, -70], "to": [86, 165, -58]})).unwrap();
        sim.build_nether_portal([79, 155, -64]);

        let out = call(&mut sim, "enter_portal", vec![]);
        assert_eq!(out.status, "ok", "res: {}", out.res);
        assert_eq!(sim.dim, Dimension::Nether);
        assert_eq!(sim.p.pos[0], 10); // 80 / 8 == 10
        assert!((sim.p.pos[2] - (-8)).abs() <= 1); // -64 / 8 == -8, standing 1 block in front of portal
        assert!(sim.obs().contains("; dim nether"));

        // Return to Overworld
        let back = call(&mut sim, "enter_portal", vec![]);
        assert_eq!(back.status, "ok", "res: {}", back.res);
        assert_eq!(sim.dim, Dimension::Overworld);
        assert!((sim.p.pos[0] - 80).abs() <= 2);
        assert!((sim.p.pos[2] - (-64)).abs() <= 2);
        assert_eq!(sim.p.pos[1], 155);
        assert!(!sim.obs().contains("; dim "));
    }

    #[test]
    fn piglin_gold_pacification_and_barter() {
        let mut sim = flat_arena(77);
        sim.setup(&json!({"cmd": "peaceful", "on": false})).unwrap();
        sim.setup(&json!({"cmd": "armor", "item": "golden_helmet"})).unwrap();
        sim.setup(&json!({"cmd": "spawn", "mob": "piglin", "pos": [2, 155, 0]})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "gold_ingot", "n": 5})).unwrap();

        // Wait 4s next to piglin wearing gold helmet -> stays calm, takes 0 damage!
        let w = call(&mut sim, "wait", vec![("dur", Val::Dur(4.0))]);
        assert_eq!(w.status, "ok");
        assert_eq!(sim.p.hp, 20.0);

        // Barter 5 gold ingots
        let b = call(&mut sim, "barter", vec![("n", Val::Num(5.0))]);
        assert_eq!(b.status, "ok", "res: {}", b.res);
        assert_eq!(sim.count1(data().item("gold_ingot").unwrap()), 0);
        assert!(b.items.iter().any(|(_, delta)| *delta > 0), "expected barter loot: {:?}", b.items);
    }

    #[test]
    fn blaze_rod_drop_and_fire_resistance() {
        let mut sim = flat_arena(19);
        sim.setup(&json!({"cmd": "peaceful", "on": false})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "diamond_sword", "n": 1})).unwrap();
        sim.setup(&json!({"cmd": "effect", "effect": "fire_resistance", "dur": 120})).unwrap();
        sim.setup(&json!({"cmd": "spawn", "mob": "blaze", "pos": [2, 155, 0], "aggro": true})).unwrap();

        // Standing in lava with fire_resistance deals 0 damage
        sim.setup(&json!({"cmd": "setblock", "block": "lava", "pos": [0, 155, 0]})).unwrap();
        let w = call(&mut sim, "wait", vec![("dur", Val::Dur(2.0))]);
        assert_eq!(w.status, "ok");
        assert_eq!(sim.p.hp, 20.0);
        sim.setup(&json!({"cmd": "setblock", "block": "air", "pos": [0, 155, 0]})).unwrap();

        let f = call(&mut sim, "fight", vec![("target", Val::Entity("blaze".into(), None))]);
        assert_eq!(f.status, "ok", "res: {}", f.res);
        assert_eq!(sim.count1(data().item("blaze_rod").unwrap()), 1);
    }

    #[test]
    fn eye_of_ender_throw_bearing_and_stronghold_activation() {
        let mut sim = flat_arena(101);
        sim.setup(&json!({"cmd": "stronghold", "pos": [120, 24, -120]})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "ender_eye", "n": 15})).unwrap();

        let t = call(&mut sim, "throw", vec![("item", Val::Name("ender_eye".into()))]);
        assert_eq!(t.status, "ok", "res: {}", t.res);
        assert!(t.res.contains("stronghold NE"), "expected NE bearing in res: {}", t.res);

        // Build stronghold portal room with 11 pre-filled frames, fill the 12th!
        sim.setup(&json!({"cmd": "structure", "kind": "stronghold", "pos": [0, 155, -5], "filled": 11})).unwrap();
        sim.setup(&json!({"cmd": "tp", "pos": [0, 155, -2]})).unwrap();
        // The 12th frame in build_stronghold_portal_room is at [ox + 2, oy, oz + 1] = [2, 155, -4]
        let fill = call(&mut sim, "use", vec![
            ("item", Val::Name("ender_eye".into())),
            ("on", Val::Pos([crate::ast::Coord::Abs(2), crate::ast::Coord::Abs(155), crate::ast::Coord::Abs(-4)])),
        ]);
        assert_eq!(fill.status, "ok", "res: {}", fill.res);
        assert_eq!(data().bname(sim.world.get(0, 155, -5)), "end_portal");
        assert!(fill.events.iter().any(|e| e.contains("end_portal activated")));
    }

    #[test]
    fn end_crystal_shoot_and_dragon_kill_and_bed_explosion() {
        let mut sim = flat_arena(202);
        sim.setup(&json!({"cmd": "dimension", "dim": "end", "pos": [40, 61, 0]})).unwrap();
        sim.setup(&json!({"cmd": "structure", "kind": "end_island"})).unwrap();
        sim.setup(&json!({"cmd": "peaceful", "on": false})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "bow", "n": 1})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "arrow", "n": 64})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "diamond_sword", "n": 1})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "white_bed", "n": 6})).unwrap();
        sim.setup(&json!({"cmd": "armor", "item": "diamond_chestplate"})).unwrap();
        sim.setup(&json!({"cmd": "armor", "item": "diamond_leggings"})).unwrap();

        assert_eq!(sim.dim, Dimension::End);
        let c0 = sim.end_crystal_count();
        assert_eq!(c0, 10);
        assert!(sim.dragon_hp() > 0.0);

        // Shoot an end_crystal atop a tall obsidian pillar
        let sh = call(&mut sim, "shoot", vec![("target", Val::Entity("end_crystal".into(), None))]);
        assert_eq!(sh.status, "ok", "shoot crystal failed: {}", sh.res);
        assert_eq!(sim.end_crystal_count(), c0 - 1);

        // Force dragon to perch at fountain and blow up a bed right next to it!
        let dk = data().mob_id["ender_dragon"];
        let hp_before = sim.dragon_hp();
        if let Some(m) = sim.mobs.iter_mut().find(|m| m.kind == dk) {
            m.phase = 1;
            m.phase_t = 0.0;
            m.pos = [0.5, 62.0, 0.5];
        }
        sim.setup(&json!({"cmd": "tp", "pos": [3, 61, 0]})).unwrap();
        sim.setup(&json!({"cmd": "setblock", "block": "white_bed", "pos": [2, 61, 0]})).unwrap();
        let boom = call(&mut sim, "sleep", vec![]);
        assert_eq!(boom.status, "ok", "bed explosion failed: {}", boom.res);
        assert!(boom.events.iter().any(|e| e.contains("bed exploded")));
        assert!(sim.dragon_hp() < hp_before - 25.0, "expected heavy bed damage to dragon: before={hp_before}, after={}", sim.dragon_hp());

        // Finish off the perched dragon with sword
        if let Some(m) = sim.mobs.iter_mut().find(|m| m.kind == dk) {
            m.hp = 10.0;
            m.phase = 1;
            m.phase_t = 0.0;
            m.pos = [0.5, 62.0, 0.5];
        }
        let kill = call(&mut sim, "fight", vec![("target", Val::Entity("ender_dragon".into(), None))]);
        assert_eq!(kill.status, "ok", "dragon kill failed: {}", kill.res);
        assert!(sim.dragon_defeated);
        assert_eq!(sim.dragon_hp(), 0.0);
        assert!(kill.events.iter().any(|e| e.contains("dragon defeated")));
        assert_eq!(data().bname(sim.world.get(1, 61, 0)), "end_portal");
    }

    #[test]
    fn offhand_shield_directional_block() {
        let mut sim = flat_arena(303);
        sim.setup(&json!({"cmd": "peaceful", "on": false})).unwrap();
        sim.setup(&json!({"cmd": "time", "t": 14000})).unwrap();
        sim.setup(&json!({"cmd": "food", "v": 10})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "shield", "n": 1})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "iron_sword", "n": 1})).unwrap();

        // Equip shield -> goes to offhand, NOT main hand!
        let eq = call(&mut sim, "equip", vec![("item", Val::Name("shield".into()))]);
        assert_eq!(eq.status, "ok");
        assert_eq!(sim.p.offhand, data().item("shield"));
        assert!(sim.obs().contains("; offhand shield"));

        // Spawn skeleton to the EAST (previously hardcoded north would FAIL to block east!)
        sim.setup(&json!({"cmd": "spawn", "mob": "skeleton", "pos": [6, 155, 0], "aggro": true})).unwrap();
        let sh = call(&mut sim, "shield", vec![("dur", Val::Dur(6.0))]);
        assert_eq!(sh.status, "ok");
        assert_eq!(sim.p.hp, 20.0, "offhand shield should directionally block eastern skeleton");
    }

    #[test]
    fn end_void_death() {
        let mut sim = flat_arena(404);
        sim.setup(&json!({"cmd": "dimension", "dim": "end", "pos": [80, 61, 0]})).unwrap();
        // (80, *, 0) is open void in End -> waiting/settling drops into void and kills player
        let out = call(&mut sim, "wait", vec![("dur", Val::Dur(1.0))]);
        assert_eq!(out.cause.as_deref(), Some("died"), "expected void death: {}", out.res);
        assert_eq!(sim.dim, Dimension::Overworld, "respawn returns to Overworld");
    }

    #[test]
    fn brewed_potions_and_status_effects() {
        let mut sim = flat_arena(505);
        sim.setup(&json!({"cmd": "setblock", "block": "brewing_stand", "pos": [2, 155, 0]})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "potion", "n": 2})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "blaze_powder", "n": 2})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "nether_wart", "n": 2})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "phantom_membrane", "n": 1})).unwrap();
        sim.setup(&json!({"cmd": "give", "item": "ghast_tear", "n": 1})).unwrap();

        // Brew slow_falling and drink it -> fall 15 blocks with zero damage!
        let b1 = call(&mut sim, "brew", vec![("potion", Val::Name("slow_falling".into())), ("n", Val::Num(1.0))]);
        assert_eq!(b1.status, "ok", "brew slow_falling: {}", b1.res);
        let d1 = call(&mut sim, "use", vec![("item", Val::Name("potion".into()))]);
        assert_eq!(d1.status, "ok", "drink slow_falling: {}", d1.res);
        assert!(sim.has_effect("slow_falling"));

        sim.setup(&json!({"cmd": "tp", "pos": [0, 170, 0]})).unwrap();
        let w = call(&mut sim, "wait", vec![("dur", Val::Dur(1.0))]);
        assert_eq!(w.status, "ok");
        assert_eq!(sim.p.pos[1], 155);
        assert_eq!(sim.p.hp, 20.0, "slow_falling should prevent fall damage");

        // Brew regeneration, take damage, drink it -> heals HP even when hungry!
        let b2 = call(&mut sim, "brew", vec![("potion", Val::Name("regeneration".into())), ("n", Val::Num(1.0))]);
        assert_eq!(b2.status, "ok", "brew regeneration: {}", b2.res);
        sim.setup(&json!({"cmd": "food", "v": 10})).unwrap();
        sim.setup(&json!({"cmd": "hp", "v": 12})).unwrap();
        let d2 = call(&mut sim, "use", vec![("item", Val::Name("potion".into()))]);
        assert_eq!(d2.status, "ok", "drink regeneration: {}", d2.res);
        assert!(sim.has_effect("regeneration"));
        let w2 = call(&mut sim, "wait", vec![("dur", Val::Dur(10.0))]);
        assert_eq!(w2.status, "ok");
        assert!(sim.p.hp > 14.0, "regeneration should heal player: hp={}", sim.p.hp);
    }

    #[test]
    fn ender_pearl_teleport() {
        let mut sim = flat_arena(606);
        sim.setup(&json!({"cmd": "give", "item": "ender_pearl", "n": 1})).unwrap();
        let out = call(&mut sim, "throw", vec![
            ("item", Val::Name("ender_pearl".into())),
            ("at", Val::Pos([crate::ast::Coord::Abs(8), crate::ast::Coord::Abs(155), crate::ast::Coord::Abs(0)])),
        ]);
        assert_eq!(out.status, "ok", "pearl teleport: {}", out.res);
        assert_eq!(sim.p.pos, [8, 155, 0]);
        assert!(sim.p.hp < 20.0, "pearl deals teleport damage without slow_falling");
    }

    #[test]
    fn nether_fortress_structure_and_overworld_determinism() {
        // DiamondBench seed determinism check
        let mut a = Sim::new(890001);
        let mut b = Sim::new(890001);
        assert_eq!(a.obs(), b.obs());
        assert!(!a.obs().contains("; dim "));

        // Nether Fortress structure generation
        let mut sim = flat_arena(707);
        sim.setup(&json!({"cmd": "dimension", "dim": "nether", "pos": [0, 50, 0]})).unwrap();
        sim.setup(&json!({"cmd": "structure", "kind": "nether_fortress", "pos": [0, 50, 0]})).unwrap();
        assert_eq!(data().bname(sim.world.get(0, 50, 0)), "spawner");
        assert_eq!(data().bname(sim.world.get(0, 49, 0)), "nether_bricks");
        assert!(sim.nearest_mob("blaze", None).is_some());
    }
}

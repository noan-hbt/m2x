//! Simulation state, world clock, survival rules, mobs, conditions and target resolution.
use crate::ast::{Cond, Coord, Stmt, Val};
use crate::data::{data, BlockId, ItemId};
use crate::endgame::{DimState, Dimension};
use crate::path::{self, Ctx, Path, P};
use crate::rng::Rng;
use crate::world::{World, YMIN};
use crate::interactions::{Plant, Animal, ItemState};
use rustc_hash::{FxHashMap, FxHashSet};

pub const INV: usize = 36;
pub const DAY: u64 = 24000;

#[derive(Clone, Debug)]
pub struct Player {
    pub pos: P,
    pub hp: f32,
    pub food: f32,
    pub sat: f32,
    pub exh: f32,
    pub xp: u32,
    pub air: f32,
    pub inv: Vec<Option<(ItemId, u16)>>,
    pub item_state: Vec<ItemState>,
    pub held: usize,
    pub offhand: Option<ItemId>,
    pub offhand_state: ItemState,
    pub armor: [Option<ItemId>; 4],
    pub armor_state: [ItemState; 4],
    pub effects: FxHashMap<String, f32>,
    pub spawn: P,
    pub fire: f32,
    regen_t: f32,
    starve_t: f32,
}

#[derive(Clone, Debug)]
pub struct Mob {
    pub uid: u32,
    pub kind: u8, // index into data().mobs, 255 = player
    pub name: Option<String>,
    pub pos: [f32; 3],
    pub hp: f32,
    pub cd: f32,
    pub fuse: f32,
    pub aggro: bool,
    pub phase: u8,
    pub phase_t: f32,
    pub animal: Animal,
}

impl Mob {
    pub fn new(uid: u32, kind: u8, pos: [f32; 3]) -> Self {
        let hp = if kind == 255 { 20.0 } else { data().mobs[kind as usize].hp };
        Self { uid, kind, name: None, pos, hp, cd: 0.0, fuse: 0.0, aggro: false, phase: 0, phase_t: 0.0, animal: Animal::default() }
    }
}

#[derive(Clone, Debug)]
pub struct DropItem {
    pub uid: u32,
    pub item: ItemId,
    pub n: u16,
    pub pos: P,
    pub age: f32,
    pub state: ItemState,
}

pub type StoredStack = (ItemId, u16, ItemState);

#[derive(Clone, Debug)]
pub struct Blueprint {
    pub size: [i32; 3],
    /// local (x,y,z) -> block, in placement order
    pub cells: Vec<([i32; 3], BlockId)>,
}

#[derive(Clone, Debug, Default)]
pub struct Project {
    pub name: String,
    pub goal: String,
    pub done: bool,
    pub milestones: Vec<(String, String, Option<Cond>, bool)>,
}

/// Why an action stopped early.
#[derive(Clone, Debug)]
pub enum Halt {
    Until(usize),
    Died(String),
    Interrupted(String),
    Timeout,
    Fail(&'static str, String),
}

pub type Res<T> = Result<T, Halt>;

pub fn fail<T>(cause: &'static str, note: impl Into<String>) -> Res<T> {
    Err(Halt::Fail(cause, note.into()))
}

#[derive(Clone, Debug)]
pub enum Target {
    Pos(P),
    Mob(u32),
    Drop(u32),
}

#[derive(Clone, Debug, Default)]
pub struct Interrupts {
    pub hurt: bool,
    /// interrupt when a hostile gets closer than this (0 = off)
    pub hostile: f32,
    /// the hurt/hostile rule only applies from this tick on (wake-head labelling: u64::MAX = rule off)
    pub after: u64,
    /// probe mode (wake-head labelling, off by default): every new <d>/<ev> during an action is a candidate
    /// wake-up point, logged in `probe_log`; the action halts (`interrupted`, note `wake`) at point number `halt`
    /// (1-based, 0 = never) or once the clock reaches `at` (0 = off)
    pub probe: bool,
    pub halt: u32,
    pub at: u64,
}

#[derive(Clone)]
pub struct Sim {
    pub world: World,
    pub dim: Dimension,
    pub other_dims: FxHashMap<Dimension, DimState>,
    pub stronghold_pos: Option<P>,
    pub portal_frames: FxHashMap<P, bool>,
    pub dragon_defeated: bool,
    pub end_initialized: bool,
    pub nether_fortress_placed: bool,
    pub last_note: Option<String>,
    pub p: Player,
    pub mobs: Vec<Mob>,
    pub drops: Vec<DropItem>,
    pub(crate) xp_orbs: Vec<(P, u32, u64)>,
    /// known chests in $c order
    pub chests: Vec<P>,
    pub chest_inv: FxHashMap<P, Vec<StoredStack>>,
    /// positions where the player placed a block (bench metric: base size)
    pub placed: FxHashSet<P>,
    pub t: u64,
    pub elapsed: u64,
    pub plants: FxHashMap<P, Plant>,
    pub shield_dir: Option<[f32; 2]>,
    pub pending_fall: Option<i32>,
    pub rng: Rng,
    pub next_uid: u32,
    pub places: Vec<(String, P)>,
    pub routines: FxHashMap<String, Stmt>,
    pub blueprints: FxHashMap<String, Blueprint>,
    pub builds: FxHashMap<String, (P, u8)>,
    pub keep: Vec<ItemId>,
    pub notes: Vec<(Option<String>, String)>,
    pub projects: Vec<Project>,
    pub focus: Option<usize>,
    pub tasks: Vec<(String, bool)>,
    pub obs_blocks: Vec<(P, BlockId)>,
    pub obs_ents: Vec<Option<u32>>,
    pub obs_night: bool,
    pub obs_hp: f32,
    pub events: Vec<String>,
    pub chat: Vec<String>,
    pub rain: bool,
    pub last_ok: bool,
    pub idle: bool,
    pub activity: f32,
    pub progress: u32,
    pub untils: Vec<(usize, Cond, Vec<f64>)>,
    pub until_id: usize,
    pub deadline: Option<u64>,
    pub interrupts: Interrupts,
    pub hurt_flag: bool,
    /// probe mode: candidate points seen in the current action, their lines (tick, line), first unlogged event
    pub probe_n: u32,
    pub probe_log: Vec<(u64, String)>,
    pub probe_ev0: usize,
    /// probe mode: closest distance bucket reported per observed hostile (uid -> 0 far, 1 <=16, 2 <=8, 3 <=4)
    pub obs_hb: FxHashMap<u32, u8>,
    pub explored: FxHashSet<(i32, i32)>,
    pub stats: FxHashMap<&'static str, u64>,
    spawn_t: f32,
    pub difficulty_peaceful: bool,
    /// natural mob spawning (setup `spawning`; off in mirrored scenarios, like the server's gamerules)
    pub natural_spawn: bool,
    /// game ticks skipped without playing them (sleeping), not counted in action durations
    pub skipped: u64,
}

fn fdist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

pub fn pf(p: P) -> [f32; 3] {
    [p[0] as f32 + 0.5, p[1] as f32, p[2] as f32 + 0.5]
}

pub fn bdist(a: P, b: P) -> f32 {
    fdist(pf(a), pf(b))
}

impl Sim {
    pub fn new(seed: u64) -> Self {
        let mut world = World::new(seed);
        // spawn: first green land (pure heightmap check, no generation) spiralling out from the origin
        let mut spawn = [0, 80, 0];
        'outer: for r in 0..200 {
            for i in -r..=r {
                for (x, z) in [(i * 8, -r * 8), (i * 8, r * 8), (-r * 8, i * 8), (r * 8, i * 8)] {
                    let (h, bi) = crate::gen::terrain(seed, x, z);
                    let green = matches!(bi, crate::gen::PLAINS | crate::gen::FOREST | crate::gen::TAIGA) || r > 60;
                    if !green || h <= crate::gen::SEA {
                        continue;
                    }
                    let y = world.ground_y(x, z);
                    let b = world.get(x, y, z);
                    if !data().is_liquid(b) && !data().is_leaves(b) && world.standable(x, y + 1, z) {
                        spawn = [x, y + 1, z];
                        break 'outer;
                    }
                }
            }
        }
        let p = Player {
            pos: spawn,
            hp: 20.0,
            food: 20.0,
            sat: 5.0,
            exh: 0.0,
            xp: 0,
            air: 300.0,
            inv: vec![None; INV],
            item_state: vec![ItemState::default(); INV],
            held: 0,
            offhand: None,
            offhand_state: ItemState::default(),
            armor: [None; 4],
            armor_state: Default::default(),
            effects: FxHashMap::default(),
            spawn,
            fire: 0.0,
            regen_t: 0.0,
            starve_t: 0.0,
        };
        let mut s = Sim {
            world,
            dim: Dimension::Overworld,
            other_dims: FxHashMap::default(),
            stronghold_pos: None,
            portal_frames: FxHashMap::default(),
            dragon_defeated: false,
            end_initialized: false,
            nether_fortress_placed: false,
            last_note: None,
            p,
            mobs: Vec::new(),
            drops: Vec::new(),
            xp_orbs: Vec::new(),
            chests: Vec::new(),
            chest_inv: FxHashMap::default(),
            placed: FxHashSet::default(),
            t: 1000,
            elapsed: 0,
            plants: FxHashMap::default(),
            shield_dir: None,
            pending_fall: None,
            rng: Rng::new(seed),
            next_uid: 1,
            places: Vec::new(),
            routines: FxHashMap::default(),
            blueprints: FxHashMap::default(),
            builds: FxHashMap::default(),
            keep: Vec::new(),
            notes: Vec::new(),
            projects: Vec::new(),
            focus: None,
            tasks: Vec::new(),
            obs_blocks: Vec::new(),
            obs_ents: Vec::new(),
            obs_night: false,
            obs_hp: 20.0,
            events: Vec::new(),
            chat: Vec::new(),
            rain: false,
            last_ok: true,
            idle: true,
            activity: 0.0,
            progress: 0,
            untils: Vec::new(),
            until_id: 0,
            deadline: None,
            interrupts: Interrupts::default(),
            hurt_flag: false,
            probe_n: 0,
            probe_log: Vec::new(),
            probe_ev0: 0,
            obs_hb: FxHashMap::default(),
            explored: FxHashSet::default(),
            stats: FxHashMap::default(),
            spawn_t: 0.0,
            difficulty_peaceful: false,
            natural_spawn: true,
            skipped: 0,
        };
        s.load_area(2);
        s
    }

    pub fn uid(&mut self) -> u32 {
        self.next_uid += 1;
        self.next_uid
    }

    /// Generate columns around the player and adopt the passive mobs they spawned.
    pub fn load_area(&mut self, r: i32) {
        let (cx, cz) = (self.p.pos[0] >> 4, self.p.pos[2] >> 4);
        for dz in -r..=r {
            for dx in -r..=r {
                self.world.get((cx + dx) * 16, 64, (cz + dz) * 16);
            }
        }
        self.explored.insert((cx, cz));
        self.adopt_spawns();
    }

    /// Passive mobs created by terrain generation become entities.
    pub fn adopt_spawns(&mut self) {
        let sp = std::mem::take(&mut self.world.spawns);
        for (k, pos) in sp {
            let uid = self.uid();
            self.mobs.push(Mob::new(uid, k, pf(pos)));
        }
    }

    // ------------------------------------------------------------------ clock
    pub fn tod(&self) -> u64 {
        self.t % DAY
    }
    pub fn is_night(&self) -> bool {
        let d = self.tod();
        (13000..23000).contains(&d)
    }

    pub fn light(&mut self) -> u8 {
        crate::prof!("light");
        let [x, y, z] = self.p.pos;
        let mut l = 0u8;
        let sky_l: u8 = if self.is_night() { 4 } else { 15 };
        if self.world.sky(x, y, z) || self.world.sky(x, y + 1, z) {
            l = sky_l;
        } else {
            // sky light leaking in sideways (open ground within 3 blocks)
            'leak: for r in 1..=3i32 {
                for (dx, dz) in [(r, 0), (-r, 0), (0, r), (0, -r)] {
                    if self.world.sky(x + dx, y, z + dz) && data().passable(self.world.get(x + dx, y, z + dz)) {
                        l = sky_l.saturating_sub(r as u8);
                        break 'leak;
                    }
                }
            }
        }
        // block light from emitters within 7
        let d = data();
        for dy in -3..=3 {
            for dz in -7i32..=7 {
                for dx in -7i32..=7 {
                    let b = self.world.get(x + dx, y + dy, z + dz);
                    let e = d.blocks[b as usize].light;
                    if e > 0 {
                        let dist = (dx.abs() + dy.abs() + dz.abs()) as u8;
                        l = l.max(e.saturating_sub(dist));
                    }
                }
            }
        }
        l
    }

    /// Advance the world by `secs` of game time while the current action runs.
    pub fn spend(&mut self, secs: f32) -> Res<()> {
        let mut left = secs;
        while left > 1e-4 {
            let dt = left.min(1.0);
            left -= dt;
            self.step(dt)?;
        }
        Ok(())
    }

    fn step(&mut self, dt: f32) -> Res<()> {
        crate::prof!("step");
        let ticks = (dt * 20.0).round() as u64;
        self.t += ticks;
        self.elapsed += ticks;
        if !self.plants.is_empty() && self.elapsed % 200 < ticks {
            self.grow_plants();
        }
        let hp0 = self.p.hp;
        // hunger
        self.p.exh += self.activity * dt;
        while self.p.exh >= 4.0 {
            self.p.exh -= 4.0;
            if self.p.sat > 0.0 {
                self.p.sat = (self.p.sat - 1.0).max(0.0);
            } else {
                self.p.food = (self.p.food - 1.0).max(0.0);
            }
        }
        if self.p.food >= 18.0 && self.p.hp < 20.0 {
            let period = if self.p.food >= 20.0 && self.p.sat > 0.0 { 0.5 } else { 4.0 };
            self.p.regen_t += dt;
            while self.p.regen_t >= period && self.p.hp < 20.0 {
                self.p.regen_t -= period;
                self.p.hp = (self.p.hp + 1.0).min(20.0);
                self.p.exh += 6.0;
            }
        } else {
            self.p.regen_t = 0.0;
        }
        if self.p.food <= 0.0 {
            self.p.starve_t += dt;
            while self.p.starve_t >= 4.0 {
                self.p.starve_t -= 4.0;
                if self.p.hp > 10.0 {
                    self.hurt(1.0, "starve", false)?;
                }
            }
        }
        if self.difficulty_peaceful && self.p.hp < 20.0 {
            // peaceful: +1 HP per second on top of food regeneration (measured on the server)
            self.p.hp = (self.p.hp + dt).min(20.0);
        }
        // active status effects (fire_resistance, slow_falling, strength, regeneration, water_breathing, ...)
        if !self.p.effects.is_empty() {
            if self.has_effect("regeneration") && self.p.hp < 20.0 {
                self.p.hp = (self.p.hp + 0.4 * dt).min(20.0);
            }
            if self.has_effect("fire_resistance") {
                self.p.fire = 0.0;
            }
            if self.has_effect("water_breathing") {
                self.p.air = 300.0;
            }
            self.p.effects.retain(|_, rem| {
                *rem -= dt;
                *rem > 0.0
            });
        }
        // gravity: nothing under the feet any more (block mined or broken) -> fall
        self.settle()?;
        // End void check
        if self.dim == Dimension::End && self.p.pos[1] < YMIN {
            self.hurt(999.0, "void", false)?;
        }
        // environment
        let [x, y, z] = self.p.pos;
        let d = data();
        let feet = self.world.get(x, y, z);
        let head = self.world.get(x, y + 1, z);
        let fire_res = self.has_effect("fire_resistance");
        if feet == d.b.lava || head == d.b.lava {
            if !fire_res {
                self.p.fire = 8.0;
                self.hurt(4.0 * dt * 2.0, "lava", false)?;
            }
        }
        if (feet == d.b.fire || head == d.b.fire) && !fire_res {
            self.p.fire = 8.0;
        }
        if d.is_water(head) && !self.has_effect("water_breathing") {
            self.p.air -= 20.0 * dt;
            if self.p.air <= 0.0 {
                self.p.air = 0.0;
                self.hurt(2.0 * dt, "drowned", false)?;
            }
        } else {
            self.p.air = (self.p.air + 100.0 * dt).min(300.0);
        }
        if self.p.fire > 0.0 {
            if d.is_water(feet) || fire_res {
                self.p.fire = 0.0;
            } else {
                self.p.fire -= dt;
                self.hurt(1.0 * dt, "fire", false)?;
            }
        }
        if !self.world.spawns.is_empty() {
            self.adopt_spawns();
        }
        {
            crate::prof!("step.mobs");
            self.mobs_step(dt)?;
        }
        if !self.xp_orbs.is_empty() {
            self.pickup_experience();
        }
        // drops despawn after 5 min
        for dr in &mut self.drops {
            dr.age += dt;
        }
        self.drops.retain(|d| d.age < 300.0);
        if self.p.hp < hp0 {
            self.hurt_flag = true;
        }
        self.check_halts()
    }

    pub fn check_halts(&mut self) -> Res<()> {
        if self.p.hp <= 0.0 {
            return Err(Halt::Died("killed".into()));
        }
        if let Some(dl) = self.deadline {
            if self.t >= dl {
                return Err(Halt::Timeout);
            }
        }
        for i in (0..self.untils.len()).rev() {
            let (id, c, base) = self.untils[i].clone();
            let mut k = 0;
            if self.eval(&c, &base, &mut k) {
                return Err(Halt::Until(id));
            }
        }
        if self.interrupts.probe && !self.idle {
            let mut lines = Vec::new();
            if let Some(d) = self.delta_ex(true) {
                lines.push(d);
            }
            for e in &self.events[self.probe_ev0.min(self.events.len())..] {
                lines.push(format!("<ev> {e}"));
            }
            self.probe_ev0 = self.events.len();
            let mut halt = self.interrupts.at > 0 && self.t >= self.interrupts.at;
            if !lines.is_empty() {
                self.probe_n += 1;
                let t = self.t;
                self.probe_log.extend(lines.into_iter().map(|l| (t, l)));
                halt |= self.probe_n == self.interrupts.halt;
            }
            if halt {
                return Err(Halt::Interrupted("wake".into()));
            }
        }
        if self.t < self.interrupts.after {
            self.hurt_flag = false;
            return Ok(());
        }
        if self.interrupts.hurt && self.hurt_flag {
            self.hurt_flag = false;
            return Err(Halt::Interrupted("hurt".into()));
        }
        if self.interrupts.hostile > 0.0 && self.hostile_dist() < self.interrupts.hostile {
            return Err(Halt::Interrupted("danger".into()));
        }
        Ok(())
    }

    pub fn armor_points(&self) -> f32 {
        self.p.armor.iter().flatten().map(|a| data().armor.get(a).map_or(0, |x| x.1) as f32).sum()
    }

    /// Apply damage (armor-reduced when `armored`). Kills -> Halt::Died after respawn.
    /// Drop the player onto the first support below when the block under the feet is gone (fall damage as `walk`).
    pub fn settle(&mut self) -> Res<()> {
        crate::prof!("step.settle");
        let saved_fall = self.pending_fall.take();
        let d = data();
        let [x, y, z] = self.p.pos;
        let (feet, below) = (self.world.get(x, y, z), self.world.get(x, y - 1, z));
        if saved_fall.is_none() && (feet == d.b.lava || d.is_water(feet) ||
            d.is_water(below) || !d.passable(below)) {
            return Ok(());
        }
        let ny = saved_fall.unwrap_or_else(|| self.landing_y());
        if self.dim == Dimension::End && ny < YMIN {
            self.p.pos = [x, ny, z];
            self.hurt(999.0, "void", false)?;
            return Ok(());
        }
        let into_water = d.is_water(self.world.get(x, ny - 1, z)) || d.is_water(self.world.get(x, ny, z));
        self.p.pos = [x, ny, z];
        let fall = y - ny;
        if fall > 3 && !into_water && !self.has_effect("slow_falling") {
            self.hurt((fall - 3) as f32, "fall", false)?;
        }
        Ok(())
    }

    pub(crate) fn landing_y(&mut self) -> i32 {
        let d = data();
        let [x, y, z] = self.p.pos;
        let mut ny = y;
        while ny > YMIN {
            let b = self.world.get(x, ny - 1, z);
            if !d.passable(b) || d.is_liquid(b) || d.is_water(b) {
                break;
            }
            ny -= 1;
        }
        if self.dim == Dimension::End && ny == YMIN {
            let b = self.world.get(x, YMIN, z);
            if d.passable(b) && !d.is_liquid(b) {
                return YMIN - 1;
            }
        }
        ny
    }

    pub fn hurt(&mut self, dmg: f32, by: &str, armored: bool) -> Res<()> {
        let mut dmg = dmg;
        if armored {
            let a = self.armor_points();
            let def = (a - dmg / 2.0).max(a / 5.0).min(20.0);
            dmg *= 1.0 - def / 25.0;
        }
        if dmg <= 0.0 {
            return Ok(());
        }
        let before = self.p.hp;
        self.p.hp -= dmg;
        self.p.exh += 0.1;
        let lost = (before.ceil() - self.p.hp.max(0.0).ceil()) as i32;
        if lost > 0 && by != "starve" && by != "fire" && by != "lava" && by != "drowned" {
            self.events.push(format!("hurt {lost} by {by}"));
        }
        self.stats.entry("damage").and_modify(|v| *v += dmg.ceil() as u64).or_insert(dmg.ceil() as u64);
        if self.p.hp <= 0.0 {
            self.die(by);
            return Err(Halt::Died(by.trim_start_matches('#').to_string()));
        }
        Ok(())
    }

    fn die(&mut self, by: &str) {
        let pos = self.p.pos;
        for slot in 0..INV {
            if let Some((item, n)) = self.p.inv[slot].take() {
                let state = std::mem::take(&mut self.p.item_state[slot]);
                self.spawn_drop(item, n, pos, state);
            }
        }
        for slot in 0..self.p.armor.len() {
            if let Some(item) = self.p.armor[slot].take() {
                let state = std::mem::take(&mut self.p.armor_state[slot]);
                self.spawn_drop(item, 1, pos, state);
            }
        }
        if let Some(item) = self.p.offhand.take() {
            let state = std::mem::take(&mut self.p.offhand_state);
            self.spawn_drop(item, 1, pos, state);
        }
        self.events.push(format!("died {} at ({},{},{})", by.trim_start_matches('#'), pos[0], pos[1], pos[2]));
        *self.stats.entry("deaths").or_insert(0) += 1;
        self.p.hp = 20.0;
        self.p.food = 20.0;
        self.p.sat = 5.0;
        self.p.fire = 0.0;
        self.p.air = 300.0;
        self.p.xp = 0;
        self.p.effects.clear();
        if self.dim != Dimension::Overworld {
            self.transition_dimension(Dimension::Overworld, self.p.spawn);
        } else {
            self.p.pos = self.p.spawn;
            self.mobs.retain(|m| {
                m.kind == 255 || !data().mobs.get(m.kind as usize).map_or(false, |i| i.hostile)
            });
        }
    }

    // ------------------------------------------------------------------ mobs
    pub fn hostile_dist(&self) -> f32 {
        let pp = pf(self.p.pos);
        self.mobs
            .iter()
            .filter(|m| self.is_mob_threatening(m))
            .map(|m| fdist(m.pos, pp))
            .fold(999.0, f32::min)
    }

    /// Line of sight between two points through transparent blocks (DDA-ish sampling).
    pub fn los(&mut self, a: [f32; 3], b: [f32; 3]) -> bool {
        let d = data();
        let len = fdist(a, b);
        let n = (len * 2.0).ceil() as i32;
        for i in 1..n {
            let t = i as f32 / n as f32;
            let p = [a[0] + (b[0] - a[0]) * t, a[1] + 1.5 + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
            let blk = self.world.get(p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32);
            if d.blocks[blk as usize].solid && !d.blocks[blk as usize].transparent {
                return false;
            }
        }
        true
    }

    fn mobs_step(&mut self, dt: f32) -> Res<()> {
        let d = data();
        let pp = pf(self.p.pos);
        let night = self.is_night();
        let mut i = 0;
        let mut boom: Option<(usize, f32)> = None;
        while i < self.mobs.len() {
            let kind = self.mobs[i].kind;
            if kind == 255 {
                i += 1;
                continue;
            }
            if self.step_endgame_mob(i, dt)? {
                i += 1;
                continue;
            }
            let info = &d.mobs[kind as usize];
            if !info.hostile {
                if self.mobs[i].animal.active() {
                    self.animal_step(i, dt);
                }
                i += 1;
                continue;
            }
            let m = &self.mobs[i];
            let (pos, aggro) = (m.pos, m.aggro);
            let dist = fdist(pos, pp);
            // burn undead in daylight
            if !night && (info.name == "zombie" || info.name == "skeleton") {
                let mp = pos.map(|v| v.floor() as i32);
                if self.world.sky(mp[0], mp[1], mp[2]) {
                    self.mobs[i].hp -= 1.0 * dt;
                    if self.mobs[i].hp <= 0.0 {
                        self.mobs.remove(i);
                        continue;
                    }
                }
            }
            if dist > 64.0 {
                self.mobs.remove(i);
                continue;
            }
            let spider_calm = info.name == "spider" && !night && self.world.sky(self.p.pos[0], self.p.pos[1], self.p.pos[2]);
            let sees = dist < 16.0 && (aggro || self.los(pos, pp));
            if sees && !spider_calm {
                self.mobs[i].aggro = true;
            }
            if !self.mobs[i].aggro {
                i += 1;
                continue;
            }
            let mm = &mut self.mobs[i];
            mm.cd = (mm.cd - dt).max(0.0);
            let skel = info.name == "skeleton";
            let keep = if skel { 8.0 } else if info.name == "creeper" { 1.5 } else { 1.0 };
            if dist > keep {
                let step = (info.speed * dt).min(dist - keep);
                for k in 0..3 {
                    mm.pos[k] += (pp[k] - mm.pos[k]) / dist * step;
                }
            }
            let dist = fdist(mm.pos, pp);
            if info.name == "creeper" {
                if dist < 3.0 {
                    mm.fuse += dt;
                    if mm.fuse >= 1.5 {
                        boom = Some((i, dist));
                        break;
                    }
                } else {
                    mm.fuse = 0.0;
                }
            } else if skel {
                if dist < 15.0 && mm.cd <= 0.0 {
                    mm.cd = 2.0;
                    let hit = self.rng.chance(0.55);
                    if hit {
                        let dmg = self.rng.range(2, 4) as f32;
                        if !self.shield_blocks(pos) {
                            self.hurt(dmg, "#skeleton", true)?;
                        }
                    }
                }
            } else if dist < 1.6 && mm.cd <= 0.0 {
                mm.cd = 1.0;
                let dmg = if self.shield_blocks(pos) { info.dmg * 0.2 } else { info.dmg };
                let name = format!("#{}", info.name);
                self.hurt(dmg, &name, true)?;
            }
            i += 1;
        }
        if let Some((i, dist)) = boom {
            let m = self.mobs.remove(i);
            let c = [m.pos[0].floor() as i32, m.pos[1].floor() as i32, m.pos[2].floor() as i32];
            for dz in -2..=2 {
                for dy in -2..=2 {
                    for dx in -2i32..=2 {
                        if dx * dx + dy * dy + dz * dz <= 5 {
                            let b = self.world.get(c[0] + dx, c[1] + dy, c[2] + dz);
                            let info = &d.blocks[b as usize];
                            if info.hardness >= 0.0 && info.hardness < 20.0 && !d.is_liquid(b) && !d.is_air(b) {
                                self.world.set(c[0] + dx, c[1] + dy, c[2] + dz, d.b.air);
                            }
                        }
                    }
                }
            }
            let dmg = (22.0 * (1.0 - dist / 6.0)).max(0.0);
            self.hurt(dmg, "#creeper", true)?;
        }
        // spawning
        self.spawn_t += dt;
        if self.spawn_t >= 4.0 {
            self.spawn_t = 0.0;
            self.try_spawn();
        }
        Ok(())
    }

    fn try_spawn(&mut self) {
        if self.difficulty_peaceful || !self.natural_spawn || self.dim != Dimension::Overworld {
            return;
        }
        let d = data();
        let pp = pf(self.p.pos);
        let near = self.mobs.iter().filter(|m| m.kind != 255 && d.mobs[m.kind as usize].hostile && fdist(m.pos, pp) < 48.0).count();
        if near >= 5 {
            return;
        }
        let [px, py, pz] = self.p.pos;
        let night = self.is_night();
        let under = !self.world.sky(px, py, pz) && self.light() <= 7;
        if !night && !under {
            return;
        }
        if !self.rng.chance(if under { 0.25 } else { 0.5 }) {
            return;
        }
        let cave = under && !(night && self.rng.chance(0.6));
        for _ in 0..6 {
            let ang = self.rng.f() * std::f32::consts::TAU;
            let r = 24.0 + self.rng.f() * 16.0;
            let (x, z) = (px + (ang.cos() * r) as i32, pz + (ang.sin() * r) as i32);
            let y = if cave {
                let mut found = None;
                for dy in -8..=8 {
                    if self.world.standable(x, py + dy, z) && !self.world.sky(x, py + dy, z) {
                        found = Some(py + dy);
                        break;
                    }
                }
                match found {
                    Some(y) => y,
                    None => continue,
                }
            } else {
                let g = self.world.ground_y(x, z);
                let b = self.world.get(x, g, z);
                if d.is_liquid(b) || d.is_leaves(b) || !self.world.standable(x, g + 1, z) {
                    continue;
                }
                g + 1
            };
            let kinds = ["zombie", "zombie", "skeleton", "spider", "creeper"];
            let k = d.mob_id[kinds[self.rng.range(0, 4) as usize]];
            let uid = self.uid();
            self.mobs.push(Mob::new(uid, k, pf([x, y, z])));
            return;
        }
    }

    // ------------------------------------------------------------------ inventory
    pub fn count(&self, ids: &[ItemId]) -> u32 {
        self.p.inv.iter().flatten().filter(|(i, _)| ids.contains(i)).map(|(_, n)| *n as u32).sum::<u32>()
            + self.p.armor.iter().flatten().filter(|i| ids.contains(i)).count() as u32
            + self.p.offhand.iter().filter(|i| ids.contains(i)).count() as u32
    }
    pub fn count1(&self, id: ItemId) -> u32 {
        self.count(&[id])
    }
    pub fn free_slots(&self) -> usize {
        self.p.inv.iter().filter(|s| s.is_none()).count()
    }
    pub fn spawn_drop(&mut self, item: ItemId, n: u16, pos: P, state: ItemState) {
        let uid = self.uid();
        self.drops.push(DropItem { uid, item, n, pos, age: 0.0, state });
    }

    /// Add items and drop any that do not fit.
    pub fn give(&mut self, id: ItemId, n: u32) -> u32 {
        self.give_state(id, n, ItemState::default())
    }

    pub fn give_state(&mut self, id: ItemId, n: u32, state: ItemState) -> u32 {
        let left = self.insert_stack(id, n, &state);
        if left > 0 {
            self.spawn_drop(id, left.min(u16::MAX as u32) as u16, self.p.pos, state);
        }
        left
    }

    /// Add as much as fits, returning the amount that remains with the caller.
    pub(crate) fn insert_stack(&mut self, id: ItemId, n: u32, state: &ItemState) -> u32 {
        let stack = data().items[id as usize].stack as u32;
        let mut left = n;
        if stack > 1 {
            for (slot, item) in self.p.inv.iter_mut().enumerate() {
                if left == 0 { return 0; }
                if let Some((existing, count)) = item {
                    if *existing == id && (*count as u32) < stack && self.p.item_state[slot] == *state {
                        let k = (stack - *count as u32).min(left);
                        *count += k as u16;
                        left -= k;
                    }
                }
            }
        }
        for (slot, item) in self.p.inv.iter_mut().enumerate() {
            if left == 0 { break; }
            if item.is_none() {
                let k = stack.min(left);
                *item = Some((id, k as u16));
                self.p.item_state[slot] = state.clone();
                left -= k;
            }
        }
        left
    }

    pub(crate) fn take_stack(&mut self, slot: usize, limit: u16) -> Option<StoredStack> {
        let (id, count) = self.p.inv[slot]?;
        let n = count.min(limit);
        let state = if n == count {
            self.p.inv[slot] = None;
            std::mem::take(&mut self.p.item_state[slot])
        } else {
            self.p.inv[slot] = Some((id, count - n));
            self.p.item_state[slot].clone()
        };
        Some((id, n, state))
    }

    /// Remove up to n of any of `ids`; returns removed count.
    pub fn take_items(&mut self, ids: &[ItemId], n: u32) -> u32 {
        let mut left = n;
        // take from non-held slots first
        let held = self.p.held;
        let order: Vec<usize> = (0..INV).filter(|&i| i != held).chain(std::iter::once(held)).collect();
        for i in order {
            if left == 0 {
                break;
            }
            if let Some((id, c)) = self.p.inv[i] {
                if ids.contains(&id) {
                    let k = (c as u32).min(left);
                    left -= k;
                    let rest = c - k as u16;
                    self.p.inv[i] = if rest == 0 { None } else { Some((id, rest)) };
                    if rest == 0 { self.p.item_state[i] = ItemState::default(); }
                }
            }
        }
        n - left
    }
    pub fn held_item(&self) -> Option<ItemId> {
        self.p.inv[self.p.held].map(|x| x.0)
    }
    pub fn tools(&self) -> Vec<ItemId> {
        let d = data();
        let mut v: Vec<ItemId> = self.p.inv.iter().flatten().map(|x| x.0).filter(|i| {
            let n = d.iname(*i);
            n.ends_with("_pickaxe") || n.ends_with("_axe") || n.ends_with("_shovel") || n.ends_with("_hoe") || n == "shears" || n.ends_with("_sword")
        }).collect();
        v.sort();
        v.dedup();
        v
    }
    /// Hold item `id` (moves it into the hotbar if needed).
    pub fn hold(&mut self, id: ItemId) -> bool {
        if self.held_item() == Some(id) {
            return true;
        }
        let Some(slot) = self.p.inv.iter().position(|s| s.map_or(false, |x| x.0 == id)) else { return false };
        if slot < 9 {
            self.p.held = slot;
        } else {
            let h = self.p.held;
            self.p.inv.swap(h, slot);
            self.p.item_state.swap(h, slot);
        }
        true
    }
    /// Best tool for breaking `b` among the inventory (None = hand).
    pub fn best_tool(&self, b: BlockId) -> Option<ItemId> {
        let d = data();
        let mut best: Option<(f32, ItemId)> = None;
        for t in self.tools() {
            if let Some(time) = d.break_time(b, Some(t)) {
                let harvest = d.can_harvest(b, Some(t));
                let score = time - if harvest { 1000.0 } else { 0.0 };
                if best.map_or(true, |(s, _)| score < s) {
                    best = Some((score, t));
                }
            }
        }
        let hand = d.break_time(b, None).unwrap_or(f32::MAX) - if d.can_harvest(b, None) { 1000.0 } else { 0.0 };
        match best {
            Some((s, t)) if s < hand => Some(t),
            _ => None,
        }
    }

    // ------------------------------------------------------------------ positions / targets
    pub fn rel(&self, c: &[Coord; 3]) -> P {
        let mut out = [0; 3];
        for k in 0..3 {
            out[k] = match c[k] {
                Coord::Abs(v) => v,
                Coord::Rel(v) => self.p.pos[k] + v,
            };
        }
        out
    }

    pub fn place_pos(&self, name: &str) -> Option<P> {
        self.places.iter().rev().find(|(n, _)| n == name).map(|x| x.1)
    }

    pub fn facing_pos(&self, which: &str) -> P {
        let [x, y, z] = self.p.pos;
        match which {
            "below" => [x, y - 1, z],
            "above" => [x, y + 2, z],
            _ => [x, y, z - 1], // front = north (the bot has no yaw in v0)
        }
    }

    /// Nearest blocks matching `ids` around `c` (sections without them are skipped).
    pub fn find_blocks(&mut self, c: P, ids: &[BlockId], r: i32, max: usize) -> Vec<P> {
        crate::prof!("find_blocks");
        if ids.is_empty() {
            return Vec::new();
        }
        let mut found = Vec::new();
        for rr in [8, 16, r] {
            if rr > r && rr != r {
                continue;
            }
            found.clear();
            let (x0, x1, z0, z1) = (c[0] - rr, c[0] + rr, c[2] - rr, c[2] + rr);
            let (y0, y1) = ((c[1] - rr).max(YMIN), (c[1] + rr).min(crate::world::YMAX - 1));
            for cz in (z0 >> 4)..=(z1 >> 4) {
                for cx in (x0 >> 4)..=(x1 >> 4) {
                    let col = self.world.col(cx, cz);
                    for sy in ((y0 - YMIN) >> 4)..=((y1 - YMIN) >> 4) {
                        let sec = &col.secs[sy as usize];
                        use crate::world::Section;
                        let has = match &**sec {
                            Section::Uniform(b) => ids.contains(b),
                            Section::Pal { pal, .. } => pal.iter().any(|b| ids.contains(b)),
                            Section::Full(_) => true,
                        };
                        if !has {
                            continue;
                        }
                        let by = YMIN + sy * 16;
                        // paletted section: compare palette indices (u8) instead of decoding every block
                        let mut want = [false; 256];
                        if let Section::Pal { pal, .. } = &**sec {
                            for (k, b) in pal.iter().enumerate() {
                                want[k] = ids.contains(b);
                            }
                        }
                        for i in 0..4096usize {
                            let hit = match &**sec {
                                Section::Pal { idx, .. } => want[idx[i] as usize],
                                _ => ids.contains(&sec.get(i)),
                            };
                            if hit {
                                let (lx, lz, ly) = ((i & 15) as i32, ((i >> 4) & 15) as i32, (i >> 8) as i32);
                                let p = [cx * 16 + lx, by + ly, cz * 16 + lz];
                                if (p[0] - c[0]).abs() <= rr && (p[1] - c[1]).abs() <= rr && (p[2] - c[2]).abs() <= rr {
                                    found.push(p);
                                }
                            }
                        }
                    }
                }
            }
            if !found.is_empty() || rr >= r {
                break;
            }
        }
        found.sort_by_key(|p| {
            let delta = |i| i64::from(p[i]) - i64::from(c[i]);
            delta(0).pow(2) + delta(1).pow(2) + delta(2).pow(2)
        });
        found.truncate(max);
        found
    }

    pub fn mob_by_uid(&self, uid: u32) -> Option<&Mob> {
        self.mobs.iter().find(|m| m.uid == uid)
    }

    pub fn nearest_mob(&self, kind: &str, name: Option<&str>) -> Option<u32> {
        let d = data();
        let pp = pf(self.p.pos);
        let max_d = if matches!(kind, "ender_dragon" | "end_crystal" | "ghast") { 96.0 } else { 64.0 };
        self.mobs
            .iter()
            .filter(|m| {
                if kind == "player" {
                    m.kind == 255 && name.map_or(true, |n| m.name.as_deref() == Some(n))
                } else if kind == "hostile" {
                    self.is_mob_threatening(m)
                } else {
                    m.kind != 255 && d.mobs[m.kind as usize].name == kind
                }
            })
            .filter(|m| fdist(m.pos, pp) < max_d)
            .min_by(|a, b| fdist(a.pos, pp).partial_cmp(&fdist(b.pos, pp)).unwrap())
            .map(|m| m.uid)
    }

    pub fn mob_pos(&self, uid: u32) -> Option<P> {
        self.mob_by_uid(uid).map(|m| [m.pos[0].floor() as i32, m.pos[1].floor() as i32, m.pos[2].floor() as i32])
    }

    pub fn resolve(&mut self, v: &Val) -> Res<Target> {
        let d = data();
        match v {
            Val::Pos(c) => Ok(Target::Pos(self.rel(c))),
            Val::Place(n) => self.place_pos(n).map(Target::Pos).ok_or(Halt::Fail("no_target_known", format!("no place @{n}"))),
            Val::Entity(k, name) => {
                self.nearest_mob(k, name.as_deref()).map(Target::Mob).ok_or(Halt::Fail("no_target_known", format!("no {k} nearby")))
            }
            Val::Ref(c, i) => match c {
                'b' => self.obs_blocks.get(*i).map(|x| Target::Pos(x.0)).ok_or(Halt::Fail("invalid", format!("no $b{i}"))),
                'e' => match self.obs_ents.get(*i).copied().flatten() {
                    Some(u) if self.mob_by_uid(u).is_some() => Ok(Target::Mob(u)),
                    Some(u) if self.drops.iter().any(|x| x.uid == u) => Ok(Target::Drop(u)),
                    _ => fail("no_target_known", format!("$e{i} is gone")),
                },
                _ => self.chests.get(*i).map(|p| Target::Pos(*p)).ok_or(Halt::Fail("invalid", format!("no $c{i}"))),
            },
            Val::Name(n) | Val::Tag(n) => {
                let tag = matches!(v, Val::Tag(_));
                if !tag && matches!(n.as_str(), "front" | "below" | "above") {
                    return Ok(Target::Pos(self.facing_pos(n)));
                }
                if !tag && (d.mob_id.contains_key(n) || n == "hostile") {
                    return self.nearest_mob(n, None).map(Target::Mob).ok_or(Halt::Fail("no_target_known", format!("no {n} nearby")));
                }
                let ids = d.blocks_of(n, tag);
                if !ids.is_empty() {
                    let c = self.p.pos;
                    if let Some(p) = self.find_blocks(c, &ids, 32, 1).first() {
                        return Ok(Target::Pos(*p));
                    }
                }
                let items = d.items_of(n, tag);
                let pp = self.p.pos;
                if let Some(dr) = self.drops.iter().filter(|x| items.contains(&x.item)).min_by(|a, b| bdist(a.pos, pp).partial_cmp(&bdist(b.pos, pp)).unwrap()) {
                    return Ok(Target::Drop(dr.uid));
                }
                fail("no_target_known", format!("no {}{n} known nearby", if tag { "tag:" } else { "" }))
            }
            _ => fail("invalid", "bad target"),
        }
    }

    pub fn target_pos(&self, t: &Target) -> Option<P> {
        match t {
            Target::Pos(p) => Some(*p),
            Target::Mob(u) => self.mob_pos(*u),
            Target::Drop(u) => self.drops.iter().find(|d| d.uid == *u).map(|d| d.pos),
        }
    }

    // ------------------------------------------------------------------ movement
    pub fn path_to(&mut self, goal: P, within: f32, max_nodes: usize) -> Option<Path> {
        self.path_to_ex(goal, within, max_nodes, false)
    }

    /// `feet_only`: the goal is where the feet end up (goto a place/mob, like mineflayer's GoalNear);
    /// otherwise the head may be the part within reach (mining, using a block).
    pub fn path_to_ex(&mut self, goal: P, within: f32, max_nodes: usize, feet_only: bool) -> Option<Path> {
        crate::prof!("path");
        let tools = self.tools();
        let ctx = Ctx { tools: &tools, can_dig: true, max_nodes, keep: Some(&self.placed) };
        let mut g = |_: &mut World, p: P| bdist(p, goal) <= within || !feet_only && bdist([p[0], p[1] + 1, p[2]], goal) <= within;
        path::find(&mut self.world, self.p.pos, &mut g, goal, &ctx)
    }

    /// Walk a path, breaking blocks on the way (drops collected) and letting the world run.
    pub fn walk(&mut self, path: &Path) -> Res<()> {
        let d = data();
        self.activity = 0.35;
        let mut acc = 0.0;
        let mut prev = self.p.pos;
        for (p, digs) in &path.steps {
            for q in digs {
                let b = self.world.get(q[0], q[1], q[2]);
                if d.passable(b) {
                    continue;
                }
                let tool = self.best_tool(b);
                if let Some(t) = tool {
                    self.hold(t);
                }
                let t = d.break_time(b, tool).unwrap_or(1.0);
                acc += t;
                self.break_block(*q, tool);
            }
            let dy = p[1] - prev[1];
            acc += if dy > 0 { 0.45 } else if (p[0] - prev[0]).abs() + (p[2] - prev[2]).abs() == 2 { 0.33 } else { path::WALK };
            if dy < -3 && !self.has_effect("slow_falling") {
                self.hurt((-dy - 3) as f32, "fall", false)?;
            }
            prev = *p;
            self.p.pos = *p;
            if acc >= 1.0 {
                self.spend(acc)?;
                acc = 0.0;
            }
        }
        self.spend(acc)?;
        self.pickup_near(2);
        self.explored.insert((self.p.pos[0] >> 4, self.p.pos[2] >> 4));
        Ok(())
    }

    pub fn goto(&mut self, goal: P, within: f32) -> Res<()> {
        self.goto_ex(goal, within, false)
    }

    pub fn goto_ex(&mut self, goal: P, within: f32, feet_only: bool) -> Res<()> {
        if bdist(self.p.pos, goal) <= within {
            return Ok(());
        }
        let n = (bdist(self.p.pos, goal) * 150.0) as usize + 2000;
        match self.path_to_ex(goal, within, n.min(20000), feet_only) {
            Some(p) => {
                *self.stats.entry("path_nodes").or_insert(0) += p.steps.len() as u64;
                self.walk(&p)
            }
            None => fail("no_path", format!("no path to ({},{},{})", goal[0], goal[1], goal[2])),
        }
    }

    /// Break one block: drops go to the inventory when harvestable.
    pub fn break_block(&mut self, q: P, tool: Option<ItemId>) -> Vec<(ItemId, u32)> {
        let d = data();
        let b = self.world.get(q[0], q[1], q[2]);
        if let Some(got) = self.break_plant(q, b) {
            return got;
        }
        self.world.set(q[0], q[1], q[2], d.b.air);
        self.p.exh += 0.005;
        *self.stats.entry("blocks_broken").or_insert(0) += 1;
        let mut got = Vec::new();
        if !d.can_harvest(b, tool) {
            return got;
        }
        if d.is_ore(b) {
            let mut xp_rng = Rng::new(crate::rng::hash3(self.world.seed ^ self.elapsed, q[0], q[1], q[2]));
            self.p.xp += match d.bname(b).trim_start_matches("deepslate_") {
                "coal_ore" => xp_rng.range(0, 2) as u32,
                "redstone_ore" | "lapis_ore" | "nether_quartz_ore" => xp_rng.range(2, 5) as u32,
                "diamond_ore" | "emerald_ore" => xp_rng.range(3, 7) as u32,
                _ => 0,
            };
        }
        if b == d.b.gravel {
            // The two registry entries are alternatives in the same loot roll.
            let mut roll = self.rng.f();
            for drop in &d.blocks[b as usize].drops {
                if roll < drop.p {
                    self.give(drop.item, 1);
                    return vec![(drop.item, 1)];
                }
                roll -= drop.p;
            }
            return got;
        }
        for dr in &d.blocks[b as usize].drops {
            if self.rng.chance(dr.p) {
                let n = self.rng.range(dr.lo as i32, dr.hi as i32).max(1) as u32;
                self.give(dr.item, n);
                got.push((dr.item, n));
            }
        }
        if b == d.b.chest {
            if let Some(items) = self.chest_inv.remove(&q) {
                for (i, n, state) in items {
                    self.give_state(i, n as u32, state);
                }
            }
            self.chests.retain(|c| *c != q);
        }
        // the column above may hold a log/cactus etc. (no physics in v0: gravel/sand stay put)
        got
    }

    pub fn pickup_near(&mut self, r: i32) {
        if !self.xp_orbs.is_empty() {
            self.pickup_experience();
        }
        let pp = self.p.pos;
        let mut i = 0;
        while i < self.drops.len() {
            if bdist(self.drops[i].pos, pp) <= r as f32 + 0.5 {
                let dr = self.drops.remove(i);
                let left = self.insert_stack(dr.item, dr.n as u32, &dr.state);
                if left == 0 { continue; }
                self.drops.insert(i, DropItem { n: left as u16, ..dr });
            }
            i += 1;
        }
    }

    fn pickup_experience(&mut self) {
        self.xp_orbs.retain(|&(pos, xp, expires)| {
            if expires <= self.elapsed { return false; }
            if bdist(pos, self.p.pos) <= 2.0 {
                self.p.xp += xp;
                return false;
            }
            true
        });
    }

    // ------------------------------------------------------------------ conditions
    pub fn collect_rel(&mut self, c: &Cond, out: &mut Vec<f64>) {
        match c {
            Cond::Or(v) | Cond::And(v) => v.iter().for_each(|x| self.collect_rel(x, out)),
            Cond::Not(x) => self.collect_rel(x, out),
            Cond::Flag(_) => {}
            Cond::Metric { metric, arg, rel, .. } => {
                if *rel {
                    let v = self.metric(metric, arg.as_ref());
                    out.push(v);
                }
            }
        }
    }

    pub fn eval(&mut self, c: &Cond, base: &[f64], k: &mut usize) -> bool {
        match c {
            Cond::Or(v) => {
                let mut r = false;
                for x in v {
                    r |= self.eval(x, base, k);
                }
                r
            }
            Cond::And(v) => {
                let mut r = true;
                for x in v {
                    r &= self.eval(x, base, k);
                }
                r
            }
            Cond::Not(x) => !self.eval(x, base, k),
            Cond::Flag(f) => self.flag(f),
            Cond::Metric { metric, arg, cmp, value, rel } => {
                let v = self.metric(metric, arg.as_ref());
                let target = if *rel {
                    let b = base.get(*k).copied().unwrap_or(0.0);
                    *k += 1;
                    b + value
                } else {
                    *value
                };
                cmp.eval(v, target)
            }
        }
    }

    pub fn flag(&mut self, f: &str) -> bool {
        let d = data();
        let [x, y, z] = self.p.pos;
        match f {
            "night" => self.is_night(),
            "day" => !self.is_night(),
            "rain" => self.rain,
            "thunder" => false,
            "inv_full" => self.free_slots() == 0,
            "idle" => self.idle,
            "in_water" => d.is_water(self.world.get(x, y, z)),
            "in_lava" => self.world.get(x, y, z) == d.b.lava,
            "on_fire" => self.p.fire > 0.0,
            "sky" => self.world.sky(x, y, z),
            "ok" => self.last_ok,
            "in_overworld" => self.dim == Dimension::Overworld,
            "in_nether" => self.dim == Dimension::Nether,
            "in_end" => self.dim == Dimension::End,
            "dragon_alive" => self.dragon_hp() > 0.0,
            _ => false,
        }
    }

    pub fn metric(&mut self, m: &str, arg: Option<&Val>) -> f64 {
        let d = data();
        match m {
            "hp" => self.p.hp.ceil() as f64,
            "food" => self.p.food as f64,
            "sat" => self.p.sat as f64,
            "xp" => self.p.xp as f64,
            "armor" => self.armor_points() as f64,
            "air" => (self.p.air / 15.0).round() as f64,
            "y" => self.p.pos[1] as f64,
            "light" => self.light() as f64,
            "time" => ((self.tod() as f64 / 1000.0) + 6.0) % 24.0,
            "free_slots" => self.free_slots() as f64,
            "hostile" => self.hostile_dist() as f64,
            "chests" => self.chests.len() as f64,
            "dragon_hp" => self.dragon_hp(),
            "end_crystals" => self.end_crystal_count() as f64,
            "have" | "stored" => {
                let ids = match arg {
                    Some(Val::Name(n)) => d.items_of(n, false),
                    Some(Val::Tag(n)) => d.items_of(n, true),
                    _ => vec![],
                };
                if m == "have" {
                    self.count(&ids) as f64
                } else {
                    self.chests
                        .iter()
                        .filter_map(|c| self.chest_inv.get(c))
                        .flatten()
                        .filter(|(i, _, _)| ids.contains(i))
                        .map(|(_, n, _)| *n as f64)
                        .sum()
                }
            }
            "dist" => match arg.map(|a| self.resolve(a)) {
                Some(Ok(t)) => self.target_pos(&t).map_or(999.0, |p| bdist(p, self.p.pos) as f64),
                _ => 999.0,
            },
            "near" => {
                let kind = match arg {
                    Some(Val::Name(n)) => n.clone(),
                    Some(Val::Entity(k, _)) => k.clone(),
                    _ => return 0.0,
                };
                let pp = pf(self.p.pos);
                self.mobs
                    .iter()
                    .filter(|mm| mm.kind != 255 && (d.mobs[mm.kind as usize].name == kind || kind == "hostile" && d.mobs[mm.kind as usize].hostile))
                    .filter(|mm| fdist(mm.pos, pp) <= 16.0)
                    .count() as f64
            }
            "built" => match arg {
                Some(Val::Name(n)) => self.built_pct(n),
                _ => 0.0,
            },
            _ => 0.0,
        }
    }

    pub fn built_pct(&mut self, name: &str) -> f64 {
        let (Some(bp), Some(&(origin, facing))) = (self.blueprints.get(name).cloned(), self.builds.get(name)) else { return 0.0 };
        if bp.cells.is_empty() {
            return 100.0;
        }
        let mut ok = 0;
        for (l, b) in &bp.cells {
            let w = crate::build::to_world(*l, bp.size, origin, facing);
            let cur = self.world.get(w[0], w[1], w[2]);
            if cur == *b || data().is_air(cur) && data().is_air(*b) {
                ok += 1;
            }
        }
        (ok as f64 * 100.0 / bp.cells.len() as f64).floor()
    }
}

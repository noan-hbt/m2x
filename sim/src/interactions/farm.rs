use super::{above, below};
use crate::actions::{item_ids, n_arg};
use crate::ast::{Args, Val};
use crate::data::{data, BlockId, ItemId};
use crate::path::P;
use crate::sim::{bdist, fail, Halt, Res, Sim, Target};

const SIDES: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

#[derive(Clone, Copy)]
pub struct Plant {
    block: BlockId,
    pub age: u8,
    pub max: u8,
    due: u64,
}

fn crop(block: BlockId) -> Option<(&'static str, u8, &'static str)> {
    let d = data();
    d.interactions
        .crops
        .iter()
        .find_map(|(seed, (name, max, produce))| {
            (d.bname(block) == name).then_some((seed.as_str(), *max, produce.as_str()))
        })
}

impl Sim {
    pub(super) fn block_at(&mut self, [x, y, z]: P) -> BlockId {
        self.world.get(x, y, z)
    }

    pub fn set_plant_block(&mut self, [x, y, z]: P, block: BlockId) {
        let p = [x, y, z];
        self.plants.remove(&p);
        self.world.set(x, y, z, block);
        let d = data();
        let max = crop(block)
            .map(|(_, max, _)| max)
            .or_else(|| match d.bname(block) {
                "sugar_cane" => Some(3),
                name if name.ends_with("_sapling") => Some(2),
                _ => None,
            });
        if let Some(max) = max {
            let due = self.next_growth(p);
            self.plants.insert(
                p,
                Plant {
                    block,
                    age: 0,
                    max,
                    due,
                },
            );
        }
    }

    pub fn set_crop_age(&mut self, p: P, age: u8) -> Result<(), String> {
        let plant = self.plants.get_mut(&p).ok_or("age needs a crop")?;
        plant.age = age.min(plant.max);
        Ok(())
    }

    pub fn crop_age(&self, p: P, block: BlockId) -> Option<(u8, u8)> {
        crop(block).map(|(_, max, _)| {
            (
                self.plants
                    .get(&p)
                    .filter(|plant| plant.block == block)
                    .map_or(0, |plant| plant.age),
                max,
            )
        })
    }

    fn next_growth(&mut self, [x, y, z]: P) -> u64 {
        let irrigated = (-4..=4).any(|dx| {
            (-4..=4).any(|dz| {
                self.world.get(x + dx, y - 1, z + dz) == data().b.water
                    || self.world.get(x + dx, y, z + dz) == data().b.water
            })
        });
        self.elapsed
            + 20 * if irrigated {
                self.rng.range(60, 100) as u64
            } else {
                self.rng.range(120, 180) as u64
            }
    }

    fn cane_floor(&mut self, [x, y, z]: P) -> bool {
        let d = data();
        [d.b.sand, d.b.dirt, d.b.grass_block].contains(&self.block_at([x, y, z]))
            && SIDES
                .iter()
                .any(|&(dx, dz)| self.block_at([x + dx, y, z + dz]) == d.b.water)
    }

    fn plant_support(&mut self, block: BlockId, p: P) -> bool {
        let d = data();
        let floor = below(p);
        let support = self.block_at(floor);
        match d.bname(block) {
            "sugar_cane" => self.cane_floor(floor),
            name if name.ends_with("_sapling") => [d.b.dirt, d.b.grass_block].contains(&support),
            _ => d.bname(support) == "farmland",
        }
    }

    fn growth_light(&mut self, p: P) -> bool {
        let d = data();
        if !self.is_night() && self.world.sky(p[0], p[1], p[2]) {
            return true;
        }
        self.find_blocks(
            p,
            &[
                d.b.torch,
                d.block("wall_torch").unwrap(),
                d.block("lantern").unwrap(),
            ],
            5,
            8,
        )
        .into_iter()
        .any(|q| bdist(p, q) <= 5.0)
    }

    pub fn grow_plants(&mut self) {
        let mut due: Vec<_> = self
            .plants
            .iter()
            .filter_map(|(p, g)| (g.due <= self.elapsed).then_some((*p, *g)))
            .collect();
        due.sort_unstable_by_key(|(p, _)| *p);
        for (p, plant) in due {
            if self.block_at(p) != plant.block || !self.plant_support(plant.block, p) {
                if self.block_at(p) == plant.block {
                    self.world.set(p[0], p[1], p[2], data().b.air);
                }
                self.plants.remove(&p);
                continue;
            }
            if plant.age < plant.max && self.growth_light(p) {
                self.advance_plant(p, 1);
            }
            let next = self.next_growth(p);
            if let Some(g) = self.plants.get_mut(&p) {
                g.due = next;
            }
        }
    }

    fn advance_plant(&mut self, p: P, count: u8) -> bool {
        let d = data();
        let Some(plant) = self.plants.get(&p).copied() else {
            return false;
        };
        if plant.age == plant.max {
            return false;
        }
        let name = d.bname(plant.block);
        if name == "sugar_cane" {
            let y = p[1] + 1 + plant.age as i32;
            let q = [p[0], y, p[2]];
            if !d.is_air(self.block_at(q)) {
                return false;
            }
            self.world.set(q[0], q[1], q[2], plant.block);
            self.plants.get_mut(&p).unwrap().age += 1;
            if plant.age == 1 {
                self.plants.get_mut(&p).unwrap().age = plant.max;
            }
            return true;
        }
        let age = (plant.age + count).min(plant.max);
        if name.ends_with("_sapling") && age == plant.max {
            let wood = name.trim_end_matches("_sapling");
            let (Some(log), Some(leaves)) = (
                d.block(&format!("{wood}_log")),
                d.block(&format!("{wood}_leaves")),
            ) else {
                return false;
            };
            if (1..=4).any(|dy| !d.is_air(self.block_at([p[0], p[1] + dy, p[2]]))) {
                return false;
            }
            self.plants.remove(&p);
            for dy in 0..4 {
                self.world.set(p[0], p[1] + dy, p[2], log);
            }
            for dy in 2..=4 {
                for dx in -1..=1 {
                    for dz in -1..=1 {
                        let q = [p[0] + dx, p[1] + dy, p[2] + dz];
                        if d.is_air(self.block_at(q)) {
                            self.world.set(q[0], q[1], q[2], leaves);
                        }
                    }
                }
            }
        } else {
            self.plants.get_mut(&p).unwrap().age = age;
        }
        true
    }

    pub fn break_plant(&mut self, p: P, block: BlockId) -> Option<Vec<(ItemId, u32)>> {
        let d = data();
        let plant = if self.plants.is_empty() {
            None
        } else {
            self.plants.remove(&p)
        };
        if d.bname(block) == "sugar_cane" {
            let mut n = 0;
            let mut q = p;
            while self.block_at(q) == block {
                self.world.set(q[0], q[1], q[2], d.b.air);
                n += 1;
                q = above(q);
            }
            let mut base = p;
            while self.block_at(below(base)) == block {
                base = below(base);
            }
            if let Some(g) = self.plants.get_mut(&base) {
                g.age = (p[1] - base[1] - 1).max(0) as u8;
            }
            let id = d.item("sugar_cane").unwrap();
            self.give(id, n);
            return Some(vec![(id, n)]);
        }
        if d.bname(block) == "tall_grass" {
            for other in [below(p), above(p)] {
                if self.block_at(other) == block {
                    self.world.set(other[0], other[1], other[2], d.b.air);
                    break;
                }
            }
        }
        let (seed, max, produce) = crop(block)?;
        let mature = plant.is_some_and(|g| g.block == block && g.age >= max);
        self.world.set(p[0], p[1], p[2], d.b.air);
        let seed = d.item(seed).unwrap();
        let produce = d.item(produce).unwrap();
        let mut got = Vec::new();
        if !mature || seed != produce {
            let n = if mature {
                self.rng.range(1, 3) as u32
            } else {
                1
            };
            self.give(seed, n);
            got.push((seed, n));
        }
        if mature {
            let n = if seed == produce {
                self.rng.range(2, 5) as u32
            } else {
                1
            };
            self.give(produce, n);
            got.push((produce, n));
        }
        Some(got)
    }

    pub(super) fn plant(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let seed = self.owned_arg(a.get("seed"), "missing_items")?;
        let name = d.iname(seed);
        let block = if let Some((block, _, _)) = d.interactions.crops.get(name) {
            d.block(block)
        } else if name == "sugar_cane" || name.ends_with("_sapling") {
            d.block(name)
        } else {
            None
        }
        .ok_or(Halt::Fail("invalid", "item cannot be planted".into()))?;
        for target in self.posset(a.get("at"))? {
            self.require_count(seed, 1, "missing_items")?;
            let floor = if self.plant_support(block, target) {
                below(target)
            } else {
                target
            };
            let p = above(floor);
            if !d.is_air(self.block_at(p)) || !self.plant_support(block, p) {
                return fail("no_target_known", "needs empty space above suitable soil");
            }
            self.goto(floor, 3.5)?;
            if !d.is_air(self.block_at(p)) || !self.plant_support(block, p) {
                return fail("no_target_known", "needs empty space above suitable soil");
            }
            self.hold(seed);
            self.spend(0.4)?;
            self.take_items(&[seed], 1);
            self.set_plant_block(p, block);
            self.progress += 1;
        }
        Ok(())
    }

    pub(super) fn harvest(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let blocks = match a.get("crop") {
            Some(Val::Name(n)) => d.blocks_of(n, false),
            Some(Val::Tag(n)) => d.blocks_of(n, true),
            _ => Vec::new(),
        };
        let replant = a.get("replant").and_then(Val::as_name) == Some("yes");
        let n = n_arg(a, "n", 1);
        if n == 0 {
            return Ok(());
        }
        if blocks.is_empty() {
            return fail("invalid", "unknown crop");
        }
        let me = self.p.pos;
        let mut ready: Vec<_> = self
            .plants
            .iter()
            .filter_map(|(p, g)| {
                (g.age >= g.max
                    && blocks.contains(&g.block)
                    && crop(g.block).is_some()
                    && bdist(*p, me) <= 32.0)
                    .then_some((*p, g.block))
            })
            .collect();
        ready.sort_unstable_by(|(p, _), (q, _)| {
            bdist(*p, me).total_cmp(&bdist(*q, me)).then(p.cmp(q))
        });
        let mut harvested = 0;
        for (p, block) in ready {
            if self.block_at(p) != block {
                continue;
            }
            self.goto(p, 3.5)?;
            self.spend(0.5)?;
            if self.block_at(p) != block || !self.plant_support(block, p) {
                continue;
            }
            self.break_block(p, None);
            self.progress += 1;
            harvested += 1;
            if replant {
                let (seed, _, _) = crop(block).unwrap();
                let seed = self.require(seed, 1, "missing_items")?;
                self.take_items(&[seed], 1);
                self.set_plant_block(p, block);
            }
            if harvested == n {
                return Ok(());
            }
        }
        fail("no_target_known", "not enough mature crops nearby")
    }

    pub(super) fn bonemeal(&mut self, a: &Args) -> Res<()> {
        let bone = self.require("bone_meal", 1, "missing_items")?;
        let p = self.block_target(a.get("target"))?;
        self.fertilize(p, bone, false)
    }

    fn fertilize(&mut self, p: P, item: ItemId, bone: bool) -> Res<()> {
        let block = self.block_at(p);
        if !self.plants.contains_key(&p)
            && (crop(block).is_some() || data().bname(block).ends_with("_sapling"))
        {
            self.set_plant_block(p, block);
        }
        if !self
            .plants
            .get(&p)
            .is_some_and(|g| g.block == block && g.age < g.max)
            || data().bname(block) == "sugar_cane"
            || !self.plant_support(block, p)
        {
            return fail("no_target_known", "needs an immature crop or sapling");
        }
        self.goto(p, 3.5)?;
        self.spend(0.3)?;
        let growth = self.rng.range(2, 5) as u8;
        if !self.advance_plant(p, growth) {
            return fail("unreachable", "plant has no room to grow");
        }
        self.take_items(&[item], 1);
        self.progress += 1;
        if bone {
            self.reward(data().item("bone_meal").unwrap(), 2)?;
        }
        Ok(())
    }

    pub(super) fn use_item(&mut self, a: &Args) -> Res<()> {
        let d = data();
        // Allow `use nether_portal` / `use end_portal` directly as seamless portal entry
        if let Some(Val::Name(n)) = a.get("item") {
            if n == "nether_portal" || n == "end_portal" {
                let mut pa = Args::default();
                pa.insert("at".into(), Val::Name(n.clone()));
                return self.v_enter_portal(&pa);
            }
        }
        let ids = item_ids(a.get("item"));
        let is_air_hand = ids.len() == 1 && d.iname(ids[0]) == "air";
        let item = if is_air_hand {
            ids[0]
        } else {
            let tool = ids
                .iter()
                .any(|i| d.iname(*i).ends_with("_hoe") || d.iname(*i) == "flint_and_steel");
            self.owned_arg(
                a.get("item"),
                if tool {
                    "missing_tool"
                } else {
                    "missing_items"
                },
            )?
        };
        let name = d.iname(item);
        // Drinking a potion does not require an `on=` target
        if name == "potion" {
            return self.drink_potion(item);
        }
        // Throwing ender_eye / ender_pearl when `on=` is omitted
        if (name == "ender_eye" || name == "ender_pearl") && a.get("on").is_none() {
            return self.v_throw(a);
        }
        // Bartering via `use gold_ingot on=#piglin`
        if name == "gold_ingot" {
            if let Ok(Target::Mob(uid)) = self.select_target(a.get("on")) {
                if self.mob_by_uid(uid).is_some_and(|m| m.kind != 255 && d.mobs[m.kind as usize].name == "piglin") {
                    let mut ba = Args::default();
                    ba.insert("with".into(), a.get("on").unwrap().clone());
                    ba.insert("n".into(), Val::Num(1.0));
                    return self.v_barter(&ba);
                }
            }
        }
        let p = self.block_target(a.get("on"))?;
        if name == "bone_meal" || name == "bone" {
            return self.fertilize(p, item, name == "bone");
        }
        let block = self.block_at(p);
        // Seamless portal entry via `use air on=nether_portal` / `use air on=end_portal`
        if matches!(d.bname(block), "nether_portal" | "end_portal") {
            return self.enter_portal_at(p);
        }
        self.goto(p, 3.5)?;
        let block = self.block_at(p);
        let high = above(p);
        if !is_air_hand {
            self.hold(item);
        }
        match name {
            "ender_eye" => {
                if d.bname(block) != "end_portal_frame" {
                    return fail("no_target_known", "needs an end_portal_frame");
                }
                if self.portal_frames.get(&p).copied().unwrap_or(false) {
                    return fail("invalid", "end_portal_frame already has an eye");
                }
                self.spend(0.4)?;
                self.take_items(&[item], 1);
                self.portal_frames.insert(p, true);
                let (filled, activated) = self.try_activate_end_portal(p);
                self.last_note = Some(if activated {
                    "end_portal activated (12/12)".into()
                } else {
                    format!("end_portal_frame filled ({filled}/12)")
                });
            }
            name if name.ends_with("_hoe") => {
                if ![d.b.grass_block, d.b.dirt].contains(&block) || !d.is_air(self.block_at(high)) {
                    return fail("no_target_known", "needs bare dirt or grass");
                }
                self.spend(0.4)?;
                self.world
                    .set(p[0], p[1], p[2], d.block("farmland").unwrap());
                self.wear_held(1);
            }
            "bucket" => {
                let filled = match d.bname(block) {
                    "water" => "water_bucket",
                    "lava" => "lava_bucket",
                    _ => return fail("no_target_known", "needs a liquid source"),
                };
                self.spend(0.4)?;
                self.world.set(p[0], p[1], p[2], d.b.air);
                return self.exchange(item, 1, d.item(filled).unwrap(), 1);
            }
            "water_bucket" | "lava_bucket" | "flint_and_steel" => {
                // Pouring water directly on lava converts that lava source to obsidian
                if name == "water_bucket" && block == d.b.lava {
                    self.spend(0.4)?;
                    let obsidian = d.block("obsidian").unwrap();
                    self.world.set(p[0], p[1], p[2], obsidian);
                    if d.is_air(self.block_at(high)) {
                        self.world.set(high[0], high[1], high[2], d.b.water);
                        self.mix_water_lava(high);
                    }
                    return self.exchange(item, 1, d.item("bucket").unwrap(), 1);
                }
                let q = if d.is_air(block) { p } else { high };
                let supported = |sim: &mut Sim, p: P| {
                    let b = sim.block_at(p);
                    d.blocks[b as usize].solid || (name == "water_bucket" && b == d.b.lava)
                };
                let floor = supported(self, below(q));
                let attached = floor
                    || (name != "flint_and_steel"
                        && (supported(self, above(q))
                            || SIDES
                                .iter()
                                .any(|&(dx, dz)| supported(self, [q[0] + dx, q[1], q[2] + dz]))));
                if !d.is_air(self.block_at(q)) || !attached {
                    return fail("unreachable", "no space for placement");
                }
                self.spend(0.4)?;
                if name == "flint_and_steel" {
                    if !self.light_portal(q) {
                        self.world.set(q[0], q[1], q[2], d.block("fire").unwrap());
                    }
                    self.wear_held(1);
                } else if name == "water_bucket" {
                    self.world.set(q[0], q[1], q[2], d.b.water);
                    self.mix_water_lava(q);
                    return self.exchange(item, 1, d.item("bucket").unwrap(), 1);
                } else {
                    // lava_bucket placed next to water turns into cobblestone / stone
                    let touch_water_side = SIDES
                        .iter()
                        .any(|&(dx, dz)| d.is_water(self.block_at([q[0] + dx, q[1], q[2] + dz])));
                    let water_below = d.is_water(self.block_at(below(q)));
                    if touch_water_side {
                        self.world.set(q[0], q[1], q[2], d.block("cobblestone").unwrap());
                    } else if water_below {
                        let b = below(q);
                        self.world.set(b[0], b[1], b[2], d.b.stone);
                        self.world.set(q[0], q[1], q[2], d.b.lava);
                    } else {
                        self.world.set(q[0], q[1], q[2], d.b.lava);
                    }
                    return self.exchange(item, 1, d.item("bucket").unwrap(), 1);
                }
            }
            _ => return fail("invalid", "unsupported item interaction"),
        }
        self.progress += 1;
        Ok(())
    }

    /// Convert any lava blocks touching placed water at `q` into `obsidian`.
    fn mix_water_lava(&mut self, q: P) {
        let d = data();
        let obsidian = d.block("obsidian").unwrap();
        for (dx, dy, dz) in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
            let n = [q[0] + dx, q[1] + dy, q[2] + dz];
            if self.block_at(n) == d.b.lava {
                self.world.set(n[0], n[1], n[2], obsidian);
            }
        }
    }

    /// Drink a brewed potion from inventory, activating its status effect and returning a `glass_bottle`.
    fn drink_potion(&mut self, potion_id: ItemId) -> Res<()> {
        let d = data();
        let slot = self
            .p
            .inv
            .iter()
            .enumerate()
            .find_map(|(i, s)| {
                (s.is_some_and(|(id, _)| id == potion_id)
                    && self.p.item_state[i]
                        .potion
                        .as_deref()
                        .is_some_and(|k| k != "water" && k != "awkward"))
                .then_some(i)
            })
            .or_else(|| {
                self.p
                    .inv
                    .iter()
                    .position(|s| s.is_some_and(|(id, _)| id == potion_id))
            })
            .ok_or(Halt::Fail("missing_items", "no potion in inventory".into()))?;
        let kind = self.p.item_state[slot]
            .potion
            .clone()
            .unwrap_or_else(|| "water".to_string());
        self.spend(1.6)?;
        self.take_stack(slot, 1);
        match kind.as_str() {
            "fire_resistance" => self.apply_effect("fire_resistance", 180.0),
            "slow_falling" => self.apply_effect("slow_falling", 90.0),
            "strength" => self.apply_effect("strength", 180.0),
            "regeneration" => self.apply_effect("regeneration", 45.0),
            "healing" => self.p.hp = (self.p.hp + 6.0).min(20.0),
            "swiftness" => self.apply_effect("speed", 180.0),
            "night_vision" => self.apply_effect("night_vision", 180.0),
            "water_breathing" => self.apply_effect("water_breathing", 180.0),
            "water" | "awkward" => {}
            other => self.apply_effect(other, 60.0),
        }
        self.events.push(format!("drank {kind}"));
        self.last_note = Some(format!("drank {kind}"));
        if let Some(bottle) = d.item("glass_bottle") {
            self.reward(bottle, 1)?;
        } else {
            self.progress += 1;
        }
        Ok(())
    }

    fn light_portal(&mut self, p: P) -> bool {
        let d = data();
        let obsidian = d.block("obsidian").unwrap();
        let portal = d.block("nether_portal").unwrap();
        for (dx, dz) in [(1, 0), (0, 1)] {
            for offset in [0, -1] {
                let cell = |i, dy| {
                    [
                        p[0] + (offset + i) * dx,
                        p[1] + dy,
                        p[2] + (offset + i) * dz,
                    ]
                };
                if (0..2).all(|i| {
                    [-1, 3]
                        .into_iter()
                        .all(|dy| self.block_at(cell(i, dy)) == obsidian)
                }) && (0..3).all(|dy| {
                    [-1, 2]
                        .into_iter()
                        .all(|i| self.block_at(cell(i, dy)) == obsidian)
                }) && (0..3).all(|dy| (0..2).all(|i| d.is_air(self.block_at(cell(i, dy)))))
                {
                    for dy in 0..3 {
                        for i in 0..2 {
                            let [x, y, z] = cell(i, dy);
                            self.world.set(x, y, z, portal);
                        }
                    }
                    return true;
                }
            }
        }
        false
    }
}

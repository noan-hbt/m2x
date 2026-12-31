//! Stateful interactions shared by the farming, animal and station verbs.
mod animals;
mod farm;
mod stations;

pub use animals::Animal;
pub use farm::Plant;
pub use stations::level_points;

use crate::actions::{item_ids, n_arg};
use crate::ast::{Args, Val};
use crate::data::{data, ItemId};
use crate::path::P;
use crate::sim::{bdist, fail, pf, Halt, Res, Sim, Target};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ItemState {
    pub damage: u32,
    pub enchantments: Vec<(String, u32)>,
    pub potion: Option<String>,
}

fn above(p: P) -> P {
    [p[0], p[1] + 1, p[2]]
}
fn below(p: P) -> P {
    [p[0], p[1] - 1, p[2]]
}

impl Sim {
    pub(crate) fn interact(&mut self, verb: &str, a: &Args) -> Res<()> {
        match verb {
            "use" => self.use_item(a),
            "plant" => self.plant(a),
            "harvest" => self.harvest(a),
            "bonemeal" => self.bonemeal(a),
            "breed" | "feed" | "shear" | "milk" | "lead" | "tame" => self.animal_action(verb, a),
            "trade" => self.trade(a),
            "shoot" => self.shoot(a),
            "shield" => self.shield(a),
            "water_bucket_save" => self.bucket_save(),
            "extinguish" => self.extinguish(),
            _ => self.station_action(verb, a),
        }
    }

    fn require(&self, name: &str, n: u32, cause: &'static str) -> Res<ItemId> {
        let id = data()
            .item(name)
            .ok_or(Halt::Fail("invalid", format!("unknown item {name}")))?;
        self.require_count(id, n, cause)?;
        Ok(id)
    }

    fn require_count(&self, id: ItemId, n: u32, cause: &'static str) -> Res<()> {
        let available = self
            .p
            .inv
            .iter()
            .flatten()
            .filter(|(item, _)| *item == id)
            .map(|(_, n)| *n as u32)
            .sum::<u32>();
        if available < n {
            return fail(cause, format!("needs {n} {}", data().iname(id)));
        }
        Ok(())
    }

    fn owned_arg(&self, arg: Option<&Val>, cause: &'static str) -> Res<ItemId> {
        let ids = item_ids(arg);
        self.p
            .inv
            .iter()
            .flatten()
            .find_map(|(i, _)| ids.contains(i).then_some(*i))
            .ok_or(Halt::Fail(cause, "required item is missing".into()))
    }

    fn select_target(&mut self, arg: Option<&Val>) -> Res<Target> {
        self.resolve(arg.ok_or(Halt::Fail("no_target_known", "needs a target".into()))?)
    }

    fn block_target(&mut self, arg: Option<&Val>) -> Res<P> {
        match self.select_target(arg)? {
            Target::Pos(p) => Ok(p),
            _ => fail("invalid", "needs a block target"),
        }
    }

    fn mob_target(&mut self, arg: Option<&Val>) -> Res<u32> {
        match self.select_target(arg)? {
            Target::Mob(uid) => Ok(uid),
            _ => fail("invalid", "needs a creature target"),
        }
    }

    fn exchange(&mut self, from: ItemId, count: u32, into: ItemId, amount: u32) -> Res<()> {
        self.take_items(&[from], count);
        self.reward(into, amount)
    }

    fn reward(&mut self, item: ItemId, amount: u32) -> Res<()> {
        self.progress += 1;
        if self.give(item, amount) > 0 {
            return fail("inventory_full", "output dropped");
        }
        Ok(())
    }

    fn shoot(&mut self, a: &Args) -> Res<()> {
        let n = n_arg(a, "n", 1);
        if n == 0 {
            return Ok(());
        }
        let uid = self.mob_target(a.get("target"))?;
        let crossbow = data().item("crossbow").unwrap();
        let bow = self
            .require("bow", 1, "missing_tool")
            .or_else(|_| self.require("crossbow", 1, "missing_tool"))?;
        self.hold(bow);
        for _ in 0..n {
            let arrow = self.require("arrow", 1, "missing_items")?;
            let Some(m) = self.mob_by_uid(uid) else {
                return Ok(());
            };
            if m.kind == 255 {
                return fail("invalid", "will not shoot a player");
            }
            let mob_name = data().mobs[m.kind as usize].name.as_str();
            let elevated = matches!(mob_name, "end_crystal" | "ender_dragon" | "ghast");
            let max_range = if elevated { 64.0 } else { 24.0 };
            let mpos = m.pos;
            if bdist(self.p.pos, self.mob_pos(uid).unwrap()) > max_range
                || !self.shoot_los(mpos, elevated)
            {
                return fail("unreachable", "target outside clear bow range");
            }
            self.spend(if bow == crossbow { 1.5 } else { 1.1 })?;
            let Some(i) = self.mobs.iter().position(|m| m.uid == uid) else {
                return Ok(());
            };
            let mpos2 = self.mobs[i].pos;
            if bdist(self.p.pos, self.mob_pos(uid).unwrap()) > max_range
                || !self.shoot_los(mpos2, elevated)
            {
                return fail("unreachable", "target left clear bow range");
            }
            self.take_items(&[arrow], 1);
            self.wear_held(1);
            self.progress += 1;
            if self.damage_mob(i, if bow == crossbow { 9.0 } else { 8.0 }, true) {
                break;
            }
        }
        Ok(())
    }

    fn shoot_los(&mut self, target: [f32; 3], elevated: bool) -> bool {
        if !elevated {
            let aim = |mut p: [f32; 3]| {
                p[1] += 1.0;
                p
            };
            return self.los(aim(pf(self.p.pos)), aim(target));
        }
        let d = data();
        let a = {
            let mut p = pf(self.p.pos);
            p[1] += 1.6;
            p
        };
        let b = [target[0], target[1] + 0.5, target[2]];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let dz = b[2] - a[2];
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        if len <= 2.0 {
            return true;
        }
        let n = (len * 2.0).ceil() as i32;
        // Stop 1.5 blocks short of target so a crystal's obsidian/bedrock pedestal does not falsely occlude it.
        let max_t = ((len - 1.5) / len).max(0.0);
        for i in 1..n {
            let t = i as f32 / n as f32;
            if t >= max_t {
                break;
            }
            let p = [a[0] + dx * t, a[1] + dy * t, a[2] + dz * t];
            let blk = self.world.get(p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32);
            if d.blocks[blk as usize].solid && !d.blocks[blk as usize].transparent {
                return false;
            }
        }
        true
    }

    fn shield(&mut self, a: &Args) -> Res<()> {
        let shield = data()
            .item("shield")
            .ok_or(Halt::Fail("invalid", "unknown item shield".into()))?;
        if self.p.offhand != Some(shield) {
            self.require_count(shield, 1, "missing_tool")?;
            self.equip_offhand(shield);
        }
        let dir = match a.get("dir").and_then(Val::as_name) {
            Some("south") => [0.0, 1.0],
            Some("east") => [1.0, 0.0],
            Some("west") => [-1.0, 0.0],
            Some("north") => [0.0, -1.0],
            _ => {
                // Aim shield toward the nearest threatening hostile mob (fallback: north)
                let pp = pf(self.p.pos);
                self.mobs
                    .iter()
                    .filter(|m| self.is_mob_threatening(m))
                    .map(|m| {
                        let dx = m.pos[0] - pp[0];
                        let dy = m.pos[1] - pp[1];
                        let dz = m.pos[2] - pp[2];
                        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                        (dist, dx, dz)
                    })
                    .filter(|(dist, _, _)| *dist <= 32.0)
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .and_then(|(_, dx, dz)| {
                        let h = dx.hypot(dz);
                        (h > 1e-3).then_some([dx / h, dz / h])
                    })
                    .unwrap_or([0.0, -1.0])
            }
        };
        self.shield_dir = Some(dir);
        let result = self.spend(a.get("dur").and_then(Val::as_num).unwrap_or(3.0).max(0.0) as f32);
        self.shield_dir = None;
        result
    }

    pub fn wear_offhand(&mut self, n: u32) {
        let Some(item) = self.p.offhand else { return };
        let max = data().items[item as usize].durability;
        if max == 0 {
            return;
        }
        let unbreaking = self
            .p
            .offhand_state
            .enchantments
            .iter()
            .find(|(name, _)| name == "unbreaking")
            .map_or(0, |(_, level)| *level);
        if unbreaking > 0 && self.rng.range(0, unbreaking as i32) != 0 {
            return;
        }
        self.p.offhand_state.damage += n;
        if self.p.offhand_state.damage >= max {
            self.p.offhand = None;
            self.p.offhand_state = ItemState::default();
        }
    }

    pub fn shield_blocks(&mut self, pos: [f32; 3]) -> bool {
        let blocked = self.shield_dir.is_some_and(|[x, z]| {
            let p = pf(self.p.pos);
            x * (pos[0] - p[0]) + z * (pos[2] - p[2]) > 0.0
        });
        if blocked {
            self.wear_offhand(1);
        }
        blocked
    }

    fn bucket_save(&mut self) -> Res<()> {
        let bucket = self.require("water_bucket", 1, "missing_items")?;
        let d = data();
        let [x, y, z] = self.p.pos;
        let landing = self.landing_y();
        let floor = self.world.get(x, landing - 1, z);
        if landing >= y
            || !d.is_air(self.world.get(x, landing, z))
            || !d.blocks[floor as usize].solid
            || d.is_liquid(floor)
        {
            return fail("no_target_known", "no fall onto a dry landing");
        }
        self.world.set(x, landing, z, d.b.water);
        self.pending_fall = Some(landing);
        self.exchange(bucket, 1, d.item("bucket").unwrap(), 1)?;
        self.spend(0.25)
    }

    fn extinguish(&mut self) -> Res<()> {
        let d = data();
        if self.p.fire <= 0.0 {
            return fail("no_target_known", "not on fire");
        }
        let p = self.p.pos;
        if let Some(water) = self.find_blocks(p, &[d.b.water], 8, 1).first().copied() {
            self.goto(water, 0.0)?;
            if self.world.get(self.p.pos[0], self.p.pos[1], self.p.pos[2]) != d.b.water {
                return fail("unreachable", "cannot enter water");
            }
        } else {
            let bucket = self.require("water_bucket", 1, "missing_items")?;
            let b = self.world.get(p[0], p[1], p[2]);
            if b == d.b.lava || d.blocks[b as usize].solid {
                return fail("unreachable", "cannot place water here");
            }
            self.world.set(p[0], p[1], p[2], d.b.water);
            self.exchange(bucket, 1, d.item("bucket").unwrap(), 1)?;
        }
        self.p.fire = 0.0;
        self.spend(0.3)
    }
}

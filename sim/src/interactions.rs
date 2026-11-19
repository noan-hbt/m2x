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
            let aim = |mut p: [f32; 3]| {
                p[1] += 1.0;
                p
            };
            if bdist(self.p.pos, self.mob_pos(uid).unwrap()) > 24.0
                || !self.los(aim(pf(self.p.pos)), aim(m.pos))
            {
                return fail("unreachable", "target outside clear bow range");
            }
            self.spend(if bow == crossbow { 1.5 } else { 1.1 })?;
            let Some(i) = self.mobs.iter().position(|m| m.uid == uid) else {
                return Ok(());
            };
            if bdist(self.p.pos, self.mob_pos(uid).unwrap()) > 24.0
                || !self.los(aim(pf(self.p.pos)), aim(self.mobs[i].pos))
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

    fn shield(&mut self, a: &Args) -> Res<()> {
        let shield = self.require("shield", 1, "missing_tool")?;
        self.hold(shield);
        self.shield_dir = Some([0.0, -1.0]); // same north-facing convention as front
        let result = self.spend(a.get("dur").and_then(Val::as_num).unwrap_or(3.0).max(0.0) as f32);
        self.shield_dir = None;
        result
    }

    pub fn shield_blocks(&self, pos: [f32; 3]) -> bool {
        self.shield_dir.is_some_and(|[x, z]| {
            let p = pf(self.p.pos);
            x * (pos[0] - p[0]) + z * (pos[2] - p[2]) > 0.0
        })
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

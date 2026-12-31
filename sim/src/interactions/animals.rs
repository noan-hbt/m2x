use crate::actions::{item_ids, n_arg};
use crate::ast::Args;
use crate::data::{data, ItemId};
use crate::sim::{bdist, fail, pf, Halt, Mob, Res, Sim, Target};

const ADULT_AGE: u64 = 20 * 60 * 20;
const BREED_DELAY: u64 = 5 * 60 * 20;
const LOVE_TIME: u64 = 30 * 20;

#[derive(Clone, Debug, Default)]
pub struct Animal {
    pub adult_at: u64,
    love_until: u64,
    breed_at: u64,
    graze_at: u64,
    pub sheared: bool,
    pub tamed: bool,
    pub leashed: bool,
    pub profession: Option<String>,
}

impl Animal {
    pub fn active(&self) -> bool {
        self.leashed || self.tamed || self.sheared
    }
}

impl Sim {
    fn animal_near(&mut self, uid: u32) -> Res<usize> {
        self.approach(&Target::Mob(uid), 2.5)?;
        let i = self
            .mobs
            .iter()
            .position(|m| m.uid == uid)
            .ok_or(Halt::Fail("no_target_known", "animal gone".into()))?;
        if bdist(self.p.pos, self.mob_pos(uid).unwrap()) > 3.5 {
            return fail("unreachable", "animal out of reach");
        }
        Ok(i)
    }

    pub(crate) fn animal_step(&mut self, i: usize, dt: f32) {
        let elapsed = self.elapsed;
        let pp = pf(self.p.pos);
        let m = &self.mobs[i];
        let mp = m.pos;
        let [x, y, z] = mp.map(|v| v.floor() as i32);
        if m.animal.sheared && m.animal.graze_at <= elapsed {
            self.mobs[i].animal.graze_at = elapsed + 600;
            if self.world.get(x, y - 1, z) == data().b.grass_block {
                self.world.set(x, y - 1, z, data().b.dirt);
                self.mobs[i].animal.sheared = false;
            }
        }
        let animal = &self.mobs[i].animal;
        if !animal.leashed && !animal.tamed {
            return;
        }
        let (dx, dz) = (pp[0] - mp[0], pp[2] - mp[2]);
        let distance = dx.hypot(dz);
        if distance <= 2.0 || distance > 32.0 {
            return;
        }
        let step = (dt * 3.5).min(distance - 2.0);
        let (nx, nz) = (mp[0] + dx * step / distance, mp[2] + dz * step / distance);
        let (bx, bz) = (nx.floor() as i32, nz.floor() as i32);
        if let Some(ny) = [y, y + 1, y - 1]
            .into_iter()
            .find(|&ny| self.world.standable(bx, ny, bz))
        {
            self.mobs[i].pos = [nx, ny as f32, nz];
        } else if step > 0.7 {
            let (nx, nz) = (mp[0] + 0.7 * dx / distance, mp[2] + 0.7 * dz / distance);
            if self
                .world
                .standable(nx.floor() as i32, y, nz.floor() as i32)
            {
                self.mobs[i].pos = [nx, y as f32, nz];
            }
        }
    }

    pub(crate) fn damage_mob(&mut self, i: usize, damage: f32, ranged: bool) -> bool {
        let d = data();
        self.mobs[i].hp -= damage;
        self.mobs[i].aggro = true;
        if self.mobs[i].hp > 0.0 {
            return false;
        }
        let m = self.mobs.remove(i);
        let info = &d.mobs[m.kind as usize];
        let pos = m.pos.map(|v| v.floor() as i32);
        if m.animal.adult_at <= self.elapsed {
            for &(item, lo, hi) in &info.drops {
                if (m.animal.sheared && d.iname(item) == "white_wool")
                    || (info.name == "rabbit"
                        && d.iname(item) == "rabbit_foot"
                        && !self.rng.chance(0.1))
                {
                    continue;
                }
                let n = self.rng.range(lo as i32, hi as i32) as u16;
                if n == 0 {
                    continue;
                }
                if ranged && bdist(pos, self.p.pos) > 2.0 {
                    self.spawn_drop(item, n, pos, Default::default());
                } else {
                    self.give(item, n as u32);
                }
            }
            let xp = if info.hostile {
                5
            } else if info.name == "villager" {
                0
            } else {
                2
            };
            if !ranged || bdist(pos, self.p.pos) <= 2.0 {
                self.p.xp += xp;
            } else if xp > 0 {
                self.xp_orbs.push((pos, xp, self.elapsed + 6000));
            }
        }
        *self.stats.entry("kills").or_insert(0) += 1;
        self.on_endgame_mob_killed(&m);
        true
    }

    fn can_breed(&self, m: &Mob) -> bool {
        let kind = &data().mobs[m.kind as usize].name;
        m.animal.adult_at <= self.elapsed
            && m.animal.breed_at <= self.elapsed
            && (kind != "wolf" || m.animal.tamed)
    }

    fn pair(&mut self, i: usize, j: usize) {
        let (a, b) = (&self.mobs[i], &self.mobs[j]);
        let kind = a.kind;
        let pos = a.pos;
        let tamed = a.animal.tamed && b.animal.tamed;
        for k in [i, j] {
            self.mobs[k].animal.breed_at = self.elapsed + BREED_DELAY;
            self.mobs[k].animal.love_until = 0;
        }
        let uid = self.uid();
        let mut baby = Mob::new(uid, kind, pos);
        baby.animal.adult_at = self.elapsed + ADULT_AGE;
        baby.animal.tamed = tamed;
        if tamed {
            baby.hp = 40.0;
        }
        self.mobs.push(baby);
        self.p.xp += self.rng.range(1, 7) as u32;
    }

    fn breed(&mut self, a: &Args, uid: u32, foods: &[String]) -> Res<()> {
        let kind = self.mob_by_uid(uid).unwrap().kind;
        let food_ids: Vec<_> = foods.iter().filter_map(|name| data().item(name)).collect();
        let n = n_arg(a, "n", 1);
        for done in 0..n {
            let me = self.p.pos;
            let mut eligible: Vec<_> = self
                .mobs
                .iter()
                .filter(|m| {
                    m.kind == kind && self.can_breed(m) && m.animal.love_until <= self.elapsed
                })
                .filter_map(|m| {
                    let dist = bdist(self.mob_pos(m.uid)?, me);
                    (dist <= 32.0).then_some((m.uid, dist))
                })
                .collect();
            eligible.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            let first = if done == 0 {
                uid
            } else {
                eligible.first().map_or(0, |m| m.0)
            };
            if !eligible.iter().any(|m| m.0 == first) {
                return fail("no_target_known", "animal is too young or on cooldown");
            }
            let p = self.mob_pos(first).unwrap();
            let second = eligible
                .iter()
                .find(|m| m.0 != first && bdist(p, self.mob_pos(m.0).unwrap()) <= 6.0)
                .ok_or(Halt::Fail(
                    "no_target_known",
                    "needs a second nearby adult".into(),
                ))?
                .0;
            if self.count(&food_ids) < 2 {
                return fail("missing_items", "needs food for both animals");
            }
            self.animal_near(first)?;
            self.spend(0.5)?;
            self.animal_near(second)?;
            self.spend(0.5)?;
            let i = self.mobs.iter().position(|m| m.uid == first).unwrap();
            let j = self.mobs.iter().position(|m| m.uid == second).unwrap();
            if bdist(self.mob_pos(first).unwrap(), self.mob_pos(second).unwrap()) > 6.0 {
                return fail("unreachable", "animals separated");
            }
            self.take_items(&food_ids, 2);
            self.pair(i, j);
            self.progress += 1;
        }
        Ok(())
    }

    fn feed(&mut self, uid: u32, food: ItemId, foods: &[String]) -> Res<()> {
        if !foods.iter().any(|name| name == data().iname(food)) {
            return fail("invalid", "food does not suit this species");
        }
        let i = self.animal_near(uid)?;
        let m = &self.mobs[i];
        let kind = m.kind;
        let baby = m.animal.adult_at > self.elapsed;
        let wolf = data().mobs[kind as usize].name == "wolf";
        let heal = wolf && m.animal.tamed && m.hp < 40.0;
        if !baby && !heal && (!self.can_breed(m) || m.animal.love_until > self.elapsed) {
            return fail("no_target_known", "animal cannot be fed now");
        }
        self.hold(food);
        self.spend(0.4)?;
        let i = self.mobs.iter().position(|m| m.uid == uid).unwrap();
        self.take_items(&[food], 1);
        let m = &mut self.mobs[i];
        if baby {
            m.animal.adult_at -= m.animal.adult_at.saturating_sub(self.elapsed).div_ceil(10);
        } else if heal {
            m.hp = (m.hp + data().food.get(&food).map_or(2.0, |row| row.0)).min(40.0);
        } else {
            m.animal.love_until = self.elapsed + LOVE_TIME;
            let p = self.mob_pos(uid).unwrap();
            if let Some(j) = self.mobs.iter().position(|m| {
                m.uid != uid
                    && m.kind == kind
                    && m.animal.love_until > self.elapsed
                    && self.can_breed(m)
                    && bdist(self.mob_pos(m.uid).unwrap(), p) <= 6.0
            }) {
                self.pair(i, j);
            }
        }
        self.progress += 1;
        Ok(())
    }

    pub(super) fn animal_action(&mut self, verb: &str, a: &Args) -> Res<()> {
        if verb == "breed" && n_arg(a, "n", 1) == 0 {
            return Ok(());
        }
        let d = data();
        let uid = self.mob_target(a.get("target"))?;
        let m = self.mob_by_uid(uid).unwrap();
        let kind = d
            .mobs
            .get(m.kind as usize)
            .map_or("player", |m| m.name.as_str());
        let foods = d.interactions.feed.get(kind).map_or(&[][..], Vec::as_slice);
        match verb {
            "breed" if !foods.is_empty() => return self.breed(a, uid, foods),
            "feed" if !foods.is_empty() => {
                let ids = item_ids(a.get("item"));
                let food = self.owned_arg(a.get("item"), "missing_items")?;
                let food = ids
                    .into_iter()
                    .find(|&id| foods.iter().any(|n| n == d.iname(id)) && self.count1(id) > 0)
                    .unwrap_or(food);
                return self.feed(uid, food, foods);
            }
            "shear" if kind == "sheep" => {
                let tool = self.require("shears", 1, "missing_tool")?;
                if m.animal.sheared || m.animal.adult_at > self.elapsed {
                    return fail("no_target_known", "needs an unshorn adult sheep");
                }
                self.animal_near(uid)?;
                self.hold(tool);
                self.spend(0.4)?;
                let m = self.mobs.iter_mut().find(|m| m.uid == uid).unwrap();
                m.animal.sheared = true;
                m.animal.graze_at = self.elapsed + 600;
                self.wear_held(1);
                let wool = self.rng.range(1, 3) as u32;
                return self.reward(d.item("white_wool").unwrap(), wool);
            }
            "milk" if kind == "cow" => {
                let bucket = self.require("bucket", 1, "missing_items")?;
                if m.animal.adult_at > self.elapsed {
                    return fail("no_target_known", "needs an adult cow");
                }
                self.animal_near(uid)?;
                self.spend(0.4)?;
                return self.exchange(bucket, 1, d.item("milk_bucket").unwrap(), 1);
            }
            "lead" if !foods.is_empty() => {
                let leashed = m.animal.leashed;
                let lead = if leashed {
                    d.item("lead").unwrap()
                } else {
                    self.require("lead", 1, "missing_items")?
                };
                self.animal_near(uid)?;
                self.spend(0.4)?;
                self.mobs
                    .iter_mut()
                    .find(|m| m.uid == uid)
                    .unwrap()
                    .animal
                    .leashed = !leashed;
                if leashed {
                    return self.reward(lead, 1);
                }
                self.take_items(&[lead], 1);
                self.progress += 1;
            }
            "tame" if kind == "wolf" => {
                if m.animal.tamed {
                    return fail("no_target_known", "wolf is already tamed");
                }
                let bone = self.require("bone", 1, "missing_items")?;
                self.animal_near(uid)?;
                self.hold(bone);
                loop {
                    self.require_count(bone, 1, "missing_items")?;
                    self.spend(0.4)?;
                    self.take_items(&[bone], 1);
                    self.progress += 1;
                    if self.rng.chance(1.0 / 3.0) {
                        let m = self.mobs.iter_mut().find(|m| m.uid == uid).unwrap();
                        m.animal.tamed = true;
                        m.hp = 40.0;
                        break;
                    }
                }
            }
            _ => return fail("invalid", format!("cannot {verb} {kind}")),
        }
        Ok(())
    }

    pub(super) fn trade(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let n = n_arg(a, "n", 1);
        if n == 0 {
            return Ok(());
        }
        let uid = self.mob_target(a.get("with"))?;
        let m = self.mob_by_uid(uid).unwrap();
        if m.kind != d.mob_id["villager"] {
            return fail("invalid", "needs a villager");
        }
        if m.animal.adult_at > self.elapsed {
            return fail("no_target_known", "needs an adult villager");
        }
        let offer = a.get("offer").and_then(|v| v.as_num()).unwrap_or(-1.0);
        let rows = m
            .animal
            .profession
            .as_ref()
            .and_then(|p| d.interactions.trades.get(p));
        let Some((buy, cost, sell, amount)) = rows
            .and_then(|r| r.get(offer as usize))
            .filter(|_| offer >= 0.0)
        else {
            return fail("no_target_known", "offer unavailable");
        };
        self.animal_near(uid)?;
        for _ in 0..n {
            let buy = self.require(buy, *cost, "missing_items")?;
            self.spend(0.65)?;
            self.exchange(buy, *cost, d.item(sell).unwrap(), *amount)?;
            self.p.xp += 3;
        }
        Ok(())
    }
}

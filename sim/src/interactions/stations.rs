use super::ItemState;
use crate::actions::{item_ids, n_arg};
use crate::ast::{Args, Val};
use crate::data::{data, ItemId};
use crate::sim::{fail, Halt, Res, Sim};

pub fn level_points(level: u32) -> u32 {
    let l = u64::from(level);
    let xp = match l {
        0..=16 => l * (l + 6),
        17..=31 => (5 * l * l + 720 - 81 * l) / 2,
        _ => (9 * l * l + 4440 - 325 * l) / 2,
    };
    xp.min(u64::from(u32::MAX)) as u32
}

const ANVILS: &[&str] = &["anvil", "chipped_anvil", "damaged_anvil"];

impl Sim {
    pub fn xp_level(&self) -> u32 {
        let mut lo = 0;
        let mut hi = 32000;
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            if level_points(mid) <= self.p.xp {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }

    fn take_levels(&mut self, n: u32) {
        let l = self.xp_level();
        let progress = self.p.xp - level_points(l);
        let keep = l - n;
        let interval = level_points(l + 1) - level_points(l);
        let new_interval = level_points(keep + 1) - level_points(keep);
        self.p.xp = level_points(keep)
            + (u64::from(progress) * u64::from(new_interval) / u64::from(interval.max(1))) as u32;
    }

    pub(crate) fn wear_held(&mut self, n: u32) {
        let slot = self.p.held;
        let Some((item, _)) = self.p.inv[slot] else {
            return;
        };
        let max = data().items[item as usize].durability;
        if max == 0 {
            return;
        }
        let state = &mut self.p.item_state[slot];
        let unbreaking = state
            .enchantments
            .iter()
            .find(|(name, _)| name == "unbreaking")
            .map_or(0, |(_, level)| *level);
        if unbreaking > 0 && self.rng.range(0, unbreaking as i32) != 0 {
            return;
        }
        state.damage += n;
        if state.damage >= max {
            self.p.inv[slot] = None;
            *state = ItemState::default();
        }
    }

    fn item_slot(&self, id: ItemId) -> usize {
        self.p
            .inv
            .iter()
            .position(|s| s.is_some_and(|(i, _)| i == id))
            .unwrap()
    }

    pub(super) fn station_action(&mut self, verb: &str, a: &Args) -> Res<()> {
        match verb {
            "stonecut" => self.stonecut(a),
            "smith" => self.smith(a),
            "enchant" => self.enchant(a),
            "repair" => self.repair(a),
            "brew" => self.brew(a),
            _ => fail("invalid", "unknown station action"),
        }
    }

    fn stonecut(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let n = n_arg(a, "n", 1);
        if n == 0 {
            return Ok(());
        }
        let input = self.owned_arg(a.get("input"), "missing_items")?;
        let outputs = item_ids(a.get("output"));
        let row = d.interactions.stonecut.get(d.iname(input));
        let (output, amount) = outputs
            .into_iter()
            .find_map(|id| Some((id, *row?.get(d.iname(id))?)))
            .ok_or(Halt::Fail("invalid", "no such stonecutter recipe".into()))?;
        self.station(&["stonecutter"])?;
        for _ in 0..n {
            self.require_count(input, 1, "missing_items")?;
            self.spend(0.4)?;
            self.exchange(input, 1, output, amount)?;
        }
        Ok(())
    }

    fn smith(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let base = self.owned_arg(a.get("base"), "missing_items")?;
        let addition = self.owned_arg(a.get("addition"), "missing_items")?;
        let template = match a.get("template") {
            Some(v) => self.owned_arg(Some(v), "missing_items")?,
            None => self.require("netherite_upgrade_smithing_template", 1, "missing_items")?,
        };
        let gear = d.iname(base).strip_prefix("diamond_");
        let output = gear
            .and_then(|gear| d.item(&format!("netherite_{gear}")))
            .filter(|&id| d.items[id as usize].durability > 0);
        let Some(output) = output.filter(|_| {
            d.iname(addition) == "netherite_ingot"
                && d.iname(template) == "netherite_upgrade_smithing_template"
        }) else {
            return fail("invalid", "no such smithing recipe");
        };
        self.station(&["smithing_table"])?;
        self.spend(0.8)?;
        self.take_items(&[addition], 1);
        self.take_items(&[template], 1);
        let slot = self.item_slot(base);
        self.p.inv[slot] = Some((output, 1));
        self.progress += 1;
        Ok(())
    }

    fn enchant(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let item = self.owned_arg(a.get("item"), "missing_items")?;
        let level = n_arg(a, "level", 1);
        if !(1..=3).contains(&level) {
            return fail("invalid", "enchanting slot must be 1–3");
        }
        let options = d.interactions.enchant.get(d.iname(item)).ok_or(Halt::Fail(
            "invalid",
            "item cannot be enchanted at a table".into(),
        ))?;
        let slot = self.item_slot(item);
        if !self.p.item_state[slot].enchantments.is_empty() {
            return fail("invalid", "item is already enchanted");
        }
        self.station(&["enchanting_table"])?;
        let lapis = self.require("lapis_lazuli", level, "missing_items")?;
        if self.xp_level() < level {
            return fail("missing_items", "insufficient experience levels");
        }
        self.spend(1.0)?;
        self.take_items(&[lapis], level);
        self.take_levels(level);
        let i = self.rng.range(0, options.len() as i32 - 1) as usize;
        let (enchant, max) = &options[i];
        let strength = self.rng.range(1, (level + 1).min(*max) as i32) as u32;
        if d.iname(item) == "book" {
            self.take_items(&[item], 1);
            let out = d.item("enchanted_book").unwrap();
            return self.give_variant(
                out,
                ItemState {
                    enchantments: vec![(enchant.clone(), strength)],
                    ..Default::default()
                },
            );
        }
        self.p.item_state[slot]
            .enchantments
            .push((enchant.clone(), strength));
        self.progress += 1;
        Ok(())
    }

    fn repair(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let base = self.owned_arg(a.get("item"), "missing_items")?;
        let with = match a.get("with") {
            Some(v) => self.owned_arg(Some(v), "missing_items")?,
            None => base,
        };
        let max = d.items[base as usize].durability;
        if max == 0 || (base != with && !d.items[base as usize].repair_with.contains(&with)) {
            return fail("invalid", "no such anvil repair");
        }
        let slot = self.item_slot(base);
        let material = if with == base {
            self.p
                .inv
                .iter()
                .enumerate()
                .find_map(|(i, s)| (i != slot && s.is_some_and(|(id, _)| id == with)).then_some(i))
                .ok_or(Halt::Fail("missing_items", "needs a second copy".into()))?
        } else {
            self.item_slot(with)
        };
        let restore = if with == base {
            max - self.p.item_state[material].damage + max * 12 / 100
        } else {
            max / 4
        };
        let repaired = self.p.item_state[slot].damage.saturating_sub(restore);
        let mut state = self.p.item_state[slot].clone();
        if with == base {
            for (name, level) in &self.p.item_state[material].enchantments {
                if let Some((_, existing)) = state.enchantments.iter_mut().find(|(n, _)| n == name)
                {
                    *existing = (*existing).max(*level);
                } else {
                    state.enchantments.push((name.clone(), *level));
                }
            }
        }
        if repaired == state.damage && state.enchantments == self.p.item_state[slot].enchantments {
            return fail("invalid", "item does not need repair");
        }
        self.station(ANVILS)?;
        if self.xp_level() < 1 {
            return fail("missing_items", "insufficient experience levels");
        }
        self.spend(0.8)?;
        if let Some((_, count)) = &mut self.p.inv[material] {
            *count -= 1;
            if *count == 0 {
                self.p.inv[material] = None;
                self.p.item_state[material] = ItemState::default();
            }
        }
        self.take_levels(1);
        state.damage = repaired;
        self.p.item_state[slot] = state;
        self.progress += 1;
        Ok(())
    }

    fn give_variant(&mut self, item: ItemId, state: ItemState) -> Res<()> {
        self.progress += 1;
        if self.give_state(item, 1, state) > 0 {
            return fail("inventory_full", "output dropped");
        }
        Ok(())
    }

    fn brew(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let potion = a.get("potion").and_then(Val::as_name).unwrap_or("");
        let n = n_arg(a, "n", 1);
        if n == 0 {
            return Ok(());
        }
        let steps = d
            .interactions
            .brew
            .get(potion)
            .ok_or(Halt::Fail("invalid", "unknown potion recipe".into()))?;
        let at = self.station(&["brewing_stand"])?;
        let mut remaining = n;
        while remaining > 0 {
            let amount = remaining.min(3);
            let output = d.item("potion").unwrap();
            let direct = self.require("glass_bottle", amount, "missing_items").ok();
            let mut bottles: Vec<_> = self
                .p
                .inv
                .iter()
                .enumerate()
                .filter_map(|(slot, stack)| {
                    (stack.is_some_and(|(id, _)| id == output)
                        && self.p.item_state[slot]
                            .potion
                            .as_deref()
                            .is_none_or(|kind| kind == "water"))
                    .then_some(slot)
                })
                .take(amount as usize)
                .collect();
            let from_water = amount - bottles.len() as u32;
            if from_water > 0
                && direct.is_none()
                && self
                    .require("glass_bottle", from_water, "missing_items")
                    .is_err()
            {
                return fail("missing_items", "needs water bottles or glass bottles");
            }
            if from_water > 0 && self.find_blocks(at, &[d.b.water], 8, 1).is_empty() {
                return fail("missing_items", "needs water to fill glass bottles");
            }
            let fuel = if remaining == n {
                Some(self.require(
                    "blaze_powder",
                    if potion == "strength" { 2 } else { 1 },
                    "missing_items",
                )?)
            } else {
                None
            };
            let ingredients: Vec<_> = steps
                .iter()
                .map(|name| self.require(name, 1, "missing_items"))
                .collect::<Res<_>>()?;
            self.spend(20.0 * steps.len() as f32)?;
            if let Some(fuel) = fuel {
                self.take_items(&[fuel], 1);
            }
            for ingredient in ingredients {
                self.take_items(&[ingredient], 1);
            }
            for slot in bottles.drain(..) {
                self.p.item_state[slot].potion = Some(potion.to_owned());
                self.progress += 1;
            }
            if from_water > 0 {
                self.take_items(&[d.item("glass_bottle").unwrap()], from_water);
                for _ in 0..from_water {
                    self.give_variant(
                        output,
                        ItemState {
                            potion: Some(potion.to_owned()),
                            ..Default::default()
                        },
                    )?;
                }
            }
            remaining -= amount;
        }
        Ok(())
    }
}

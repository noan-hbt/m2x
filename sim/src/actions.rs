//! Executing DSL segments: <act> statements (verbs), <q> queries and <meta> statements.
use crate::ast::{Args, Cond, Expect, Segment, Stmt, Val};
use crate::build;
use crate::data::{data, BlockId, ItemId};
use crate::path::P;
use crate::sim::{bdist, fail, pf, Halt, Project, Res, Sim, Target, DAY};
use rustc_hash::FxHashMap;
use serde::Serialize;

#[derive(Serialize, Debug, Default, Clone)]
pub struct Outcome {
    pub status: String,
    pub dur: f64,
    pub cause: Option<String>,
    pub note: String,
    /// inventory delta, sorted, non-zero
    pub items: Vec<(String, i64)>,
    pub hp: f64,
    pub events: Vec<String>,
    /// indices of expect conditions that did not hold
    pub failed_expect: Vec<usize>,
    /// <res> line (without surprises)
    pub res: String,
}

pub(crate) fn n_arg(a: &Args, k: &str, def: u32) -> u32 {
    a.get(k).and_then(|v| v.as_num()).map_or(def, |x| x.max(0.0) as u32)
}

pub(crate) fn item_ids(v: Option<&Val>) -> Vec<ItemId> {
    let d = data();
    match v {
        Some(Val::Name(n)) => d.items_of(n, false),
        Some(Val::Tag(n)) => d.items_of(n, true),
        Some(Val::List(l)) => l.iter().flat_map(|x| item_ids(Some(x))).collect(),
        _ => vec![],
    }
}

fn val_label(v: Option<&Val>) -> String {
    match v {
        Some(Val::Name(n)) => n.clone(),
        Some(Val::Tag(n)) => format!("tag:{n}"),
        Some(Val::Ref(c, i)) => format!("${c}{i}"),
        Some(Val::Place(p)) => format!("@{p}"),
        Some(Val::Entity(k, n)) => n.as_ref().map_or(format!("#{k}"), |n| format!("#{k}.{n}")),
        _ => "?".into(),
    }
}

pub fn fmt_dur(s: f64) -> String {
    let s = s.round() as i64;
    if s < 120 {
        format!("{s}s")
    } else if s < 7200 {
        format!("{}m", (s + 30) / 60)
    } else {
        format!("{}h", (s + 1800) / 3600)
    }
}

const JUNK: [&str; 14] = [
    "dirt", "gravel", "granite", "diorite", "andesite", "tuff", "cobbled_deepslate", "rotten_flesh", "poisonous_potato",
    "netherrack", "sand", "flint", "wheat_seeds", "spider_eye",
];

impl Sim {
    fn inv_counts(&self) -> FxHashMap<ItemId, i64> {
        let mut m = FxHashMap::default();
        for (i, n) in self.p.inv.iter().flatten() {
            *m.entry(*i).or_insert(0) += *n as i64;
        }
        for i in self.p.armor.iter().flatten() {
            *m.entry(*i).or_insert(0) += 1;
        }
        if let Some(i) = self.p.offhand {
            *m.entry(i).or_insert(0) += 1;
        }
        m
    }

    /// Run one parsed segment. Returns what happened.
    pub fn run_segment(&mut self, seg: &Segment) -> Outcome {
        match seg {
            Segment::Act { stmt, expect } => self.run_act(stmt, expect.as_ref()),
            Segment::Q(stmt) => {
                let text = self.query(stmt);
                Outcome { status: "ok".into(), res: format!("<res q> {text}"), note: text, ..Default::default() }
            }
            Segment::Meta(stmt) => match self.meta(stmt) {
                Ok(note) => Outcome { status: "ok".into(), note, ..Default::default() },
                Err(e) => Outcome {
                    status: "failed".into(),
                    cause: Some("invalid".into()),
                    res: format!("<res> invalid 0s | {e}"),
                    note: e,
                    ..Default::default()
                },
            },
            Segment::Say { text, to } => {
                self.chat.push(match to {
                    Some(t) => format!("@{t} {text}"),
                    None => text.clone(),
                });
                Outcome { status: "ok".into(), ..Default::default() }
            }
            _ => Outcome { status: "ok".into(), ..Default::default() },
        }
    }

    pub fn run_act(&mut self, stmt: &Stmt, expect: Option<&Expect>) -> Outcome {
        let before = self.inv_counts();
        let hp0 = self.p.hp.ceil();
        let t0 = self.t;
        let sk0 = self.skipped;
        let ev0 = self.events.len();
        let bases: Vec<Vec<f64>> = expect
            .map(|e| {
                e.conds
                    .iter()
                    .map(|c| {
                        let mut b = Vec::new();
                        self.collect_rel(c, &mut b);
                        b
                    })
                    .collect()
            })
            .unwrap_or_default();
        self.idle = false;
        self.hurt_flag = false;
        self.progress = 0;
        self.last_note = None;
        self.probe_n = 0;
        self.probe_log.clear();
        self.probe_ev0 = self.events.len();
        let cap = self.t + 20 * 60 * 20; // 20 game minutes max per <act>
        let old_deadline = self.deadline.replace(cap);
        let r = self.exec(stmt);
        self.deadline = old_deadline;
        self.untils.clear();
        self.idle = true;
        self.activity = 0.0;
        let ok_note = self.last_note.take().unwrap_or_default();
        let (status, cause, note) = match r {
            Ok(()) | Err(Halt::Until(_)) => ("ok", None, ok_note),
            Err(Halt::Died(by)) => ("failed", Some("died".to_string()), format!("killed by {by}")),
            Err(Halt::Interrupted(c)) => ("interrupted", Some(if c == "danger" { "danger".to_string() } else { "interrupted".to_string() }), if c == "wake" { String::new() } else { c }),
            Err(Halt::Timeout) => (if self.progress > 0 { "partial" } else { "failed" }, Some("timeout".to_string()), String::new()),
            Err(Halt::Fail(c, n)) => (if self.progress > 0 && c != "invalid" { "partial" } else { "failed" }, Some(c.to_string()), n),
        };
        self.last_ok = status == "ok";
        let failed_expect = expect
            .map(|e| {
                (0..e.conds.len())
                    .filter(|&i| {
                        let mut k = 0;
                        !self.eval(&e.conds[i], &bases[i], &mut k)
                    })
                    .collect()
            })
            .unwrap_or_default();
        let after = self.inv_counts();
        let d = data();
        let mut items: Vec<(String, i64)> = Vec::new();
        for (i, n) in &after {
            let delta = n - before.get(i).copied().unwrap_or(0);
            if delta != 0 {
                items.push((d.iname(*i).to_string(), delta));
            }
        }
        for (i, n) in &before {
            if !after.contains_key(i) {
                items.push((d.iname(*i).to_string(), -n));
            }
        }
        items.sort_by(|a, b| (a.1 < 0).cmp(&(b.1 < 0)).then(b.1.abs().cmp(&a.1.abs())).then(a.0.cmp(&b.0)));
        let dur = (self.t - t0 - (self.skipped - sk0)) as f64 / 20.0;
        let hp = if cause.as_deref() == Some("died") { -hp0 as f64 } else { (self.p.hp.ceil() - hp0) as f64 };
        let mut res = format!("<res> {status} {}", fmt_dur(dur));
        if let Some(c) = &cause {
            res += &format!(" {c}");
        }
        if !items.is_empty() {
            let parts: Vec<String> =
                items.iter().map(|(n, k)| format!("{}{} {}", if *k > 0 { "+" } else { "-" }, n, k.abs())).collect();
            res += &format!(" | {}", parts.join(", "));
        }
        if hp != 0.0 {
            res += &format!(" | hp {}{}", if hp > 0.0 { "+" } else { "" }, hp);
        }
        if !note.is_empty() {
            res += &format!(" | {note}");
        }
        Outcome {
            status: status.into(),
            dur,
            cause,
            note,
            items,
            hp,
            events: self.events[ev0..].to_vec(),
            failed_expect,
            res,
        }
    }

    fn with_until(&mut self, until: &Option<Cond>, f: impl FnOnce(&mut Self) -> Res<()>) -> Res<()> {
        let Some(c) = until else { return f(self) };
        self.until_id += 1;
        let id = self.until_id;
        let mut base = Vec::new();
        self.collect_rel(c, &mut base);
        let mut k = 0;
        if self.eval(c, &base, &mut k) {
            return Ok(());
        }
        self.untils.push((id, c.clone(), base));
        let r = f(self);
        self.untils.retain(|u| u.0 != id);
        match r {
            Err(Halt::Until(i)) if i == id => Ok(()),
            r => r,
        }
    }

    pub fn exec(&mut self, s: &Stmt) -> Res<()> {
        match s {
            Stmt::Call { verb, args, until } => {
                let (verb, args) = (verb.clone(), args.clone());
                self.with_until(until, |me| me.call_timeout(&verb, &args))
            }
            Stmt::Seq { body, until } => {
                let body = body.clone();
                self.with_until(until, |me| {
                    for st in &body {
                        me.exec(st)?;
                    }
                    Ok(())
                })
            }
            Stmt::If { cond, then, els } => {
                let mut base = Vec::new();
                self.collect_rel(cond, &mut base);
                let mut k = 0;
                if self.eval(cond, &base, &mut k) {
                    self.exec(then)
                } else if let Some(e) = els {
                    self.exec(e)
                } else {
                    Ok(())
                }
            }
            Stmt::Repeat { n, body } => {
                for _ in 0..*n {
                    self.exec(body)?;
                }
                Ok(())
            }
            Stmt::Routine(name) => match self.routines.get(name).cloned() {
                Some(st) => self.exec(&st),
                None => fail("invalid", format!("unknown routine {name}")),
            },
            Stmt::Blueprint { .. } => fail("invalid", "blueprint belongs in <meta>"),
        }
    }

    fn call_timeout(&mut self, verb: &str, a: &Args) -> Res<()> {
        let Some(t) = a.get("timeout").and_then(|v| v.as_num()) else { return self.call(verb, a) };
        let dl = self.t + (t * 20.0) as u64;
        let old = self.deadline;
        self.deadline = Some(old.map_or(dl, |o| o.min(dl)));
        let r = self.call(verb, a);
        self.deadline = old;
        match r {
            Err(Halt::Timeout) if old.map_or(true, |o| self.t < o) => {
                if self.progress > 0 { fail("timeout", "") } else { Err(Halt::Timeout) }
            }
            r => r,
        }
    }

    // ================================================================== verbs
    fn call(&mut self, verb: &str, a: &Args) -> Res<()> {
        *self.stats.entry("actions").or_insert(0) += 1;
        match verb {
            "goto" => self.v_goto(a),
            "come_to" => {
                let t = self.resolve(a.get("to").ok_or(Halt::Fail("invalid", "come_to needs a player".into()))?)?;
                self.approach(&t, a.get("dist").and_then(|v| v.as_num()).unwrap_or(2.0) as f32)
            }
            "follow" => self.v_follow(a),
            "flee" | "avoid" => self.v_flee(a.get(if verb == "flee" { "from" } else { "target" }), a),
            "retreat" => match a.get("to") {
                Some(v) => {
                    let t = self.resolve(v)?;
                    self.approach(&t, 2.0)
                }
                None => self.v_flee(Some(&Val::Name("hostile".into())), a),
            },
            "explore" => self.v_explore(a),
            "wander" => self.v_wander(a),
            "mine" => self.v_mine(a),
            "chop" => self.v_chop(a),
            "dig" => self.v_dig(a),
            "break" => self.v_break(a),
            "collect" => self.v_collect(a),
            "strip_mine" => self.v_strip(a),
            "branch_mine" => self.v_branch(a),
            "descend" => self.v_descend(a),
            "ascend" => self.v_ascend(a),
            "pillar_up" => self.v_pillar(a),
            "bridge" => self.v_bridge(a),
            "swim_up" => self.v_swim_up(),
            "craft" => self.v_craft(a),
            "smelt" | "blast" | "smoke" => self.v_smelt(verb, a),
            "place" => self.v_place(a),
            "build" => self.v_build(a),
            "attack" | "fight" => self.v_fight(a, verb == "attack"),
            "eat" => self.v_eat(a),
            "sleep" | "set_spawn" => self.v_sleep(a, verb == "set_spawn"),
            "equip" => self.v_equip(a),
            "equip_best" => {
                self.equip_best();
                self.spend(0.3)
            }
            "drop" => self.v_drop(a),
            "toss_junk" => self.v_toss(a),
            "store" => self.v_store(a),
            "take" => self.v_take(a),
            "sort" => self.spend(1.0),
            "give" => self.v_give(a),
            "say" | "whisper" => {
                let t = match a.get("text") {
                    Some(Val::Text(t)) => t.clone(),
                    _ => String::new(),
                };
                self.chat.push(t);
                Ok(())
            }
            "wait" => {
                self.activity = 0.0;
                let d = a.get("dur").and_then(|v| v.as_num()).unwrap_or(5.0);
                self.spend(d as f32)
            }
            "stop" | "look" => self.spend(0.1),
            "fish" => self.v_fish(a),
            "throw" => self.v_throw(a),
            "barter" => self.v_barter(a),
            "enter_portal" => self.v_enter_portal(a),
            "use" | "plant" | "harvest" | "bonemeal" | "breed" | "feed" | "shear" | "milk" |
            "lead" | "tame" | "shoot" | "shield" | "water_bucket_save" | "extinguish" |
            "stonecut" | "smith" | "enchant" | "repair" | "brew" | "trade" => self.interact(verb, a),
            _ => fail("invalid", format!("{verb} is not simulated yet")),
        }
    }

    pub(crate) fn approach(&mut self, t: &Target, within: f32) -> Res<()> {
        for _ in 0..4 {
            let Some(p) = self.target_pos(t) else { return fail("no_target_known", "target gone") };
            if bdist(self.p.pos, p) <= within + 0.5 {
                return Ok(());
            }
            self.goto_ex(p, within, true)?;
            if !matches!(t, Target::Mob(_)) {
                return Ok(());
            }
        }
        Ok(())
    }

    fn v_goto(&mut self, a: &Args) -> Res<()> {
        let t = self.resolve(a.get("target").ok_or(Halt::Fail("invalid", "goto needs a target".into()))?)?;
        let within = a.get("dist").and_then(|v| v.as_num()).map(|x| x as f32).unwrap_or(match t {
            Target::Mob(_) => 2.0,
            _ => 1.0,
        });
        self.approach(&t, within)?;
        if let Target::Drop(_) = t {
            self.pickup_near(2);
        }
        Ok(())
    }

    fn v_follow(&mut self, a: &Args) -> Res<()> {
        let t = self.resolve(a.get("target").ok_or(Halt::Fail("invalid", "follow needs a target".into()))?)?;
        let within = a.get("dist").and_then(|v| v.as_num()).unwrap_or(3.0) as f32;
        let end = self.t + 20 * 60;
        let old = self.deadline;
        if a.get("timeout").is_none() {
            self.deadline = Some(old.map_or(end, |o| o.min(end)));
        }
        let r = (|| -> Res<()> {
            loop {
                self.approach(&t, within)?;
                self.spend(1.0)?;
            }
        })();
        self.deadline = old;
        match r {
            Err(Halt::Timeout) => Ok(()),
            r => r,
        }
    }

    fn v_flee(&mut self, from: Option<&Val>, a: &Args) -> Res<()> {
        let from = from.ok_or(Halt::Fail("invalid", "flee needs a target".into()))?;
        let t = self.resolve(from)?;
        let want = a.get("dist").and_then(|v| v.as_num()).unwrap_or(16.0) as f32;
        let Some(src) = self.target_pos(&t) else { return Ok(()) };
        let me = self.p.pos;
        let cur = bdist(me, src);
        if cur >= want {
            return Ok(());
        }
        let (mut vx, mut vz) = ((me[0] - src[0]) as f32, (me[2] - src[2]) as f32);
        let l = (vx * vx + vz * vz).sqrt().max(0.01);
        vx /= l;
        vz /= l;
        let run = want - cur + 6.0;
        for ang in [0.0f32, 0.5, -0.5, 1.0, -1.0, 1.6, -1.6] {
            let (c, s) = (ang.cos(), ang.sin());
            let (dx, dz) = (vx * c - vz * s, vx * s + vz * c);
            let gx = me[0] + (dx * (cur + run)) as i32;
            let gz = me[2] + (dz * (cur + run)) as i32;
            let gy = if self.world.sky(me[0], me[1], me[2]) { self.world.ground_y(gx, gz) + 1 } else { me[1] };
            let goal = [gx, gy, gz];
            if let Some(p) = self.path_to(goal, 4.0, 4000) {
                self.walk(&p)?;
                return Ok(());
            }
        }
        fail("no_path", "nowhere to run")
    }

    fn v_explore(&mut self, a: &Args) -> Res<()> {
        let r = n_arg(a, "radius", 48) as i32;
        let dirs: [(&str, i32, i32); 4] = [("north", 0, -1), ("south", 0, 1), ("east", 1, 0), ("west", -1, 0)];
        let want = a.get("dir").and_then(|v| v.as_name()).map(|s| s.to_string());
        let mut order: Vec<(i32, (i32, i32))> = dirs
            .iter()
            .filter(|d| want.as_deref().map_or(true, |w| w == d.0))
            .map(|&(_, dx, dz)| {
                let (cx, cz) = (self.p.pos[0] >> 4, self.p.pos[2] >> 4);
                let seen = (1..=r / 16 + 1).filter(|k| self.explored.contains(&(cx + dx * k, cz + dz * k))).count() as i32;
                (seen * 100 + self.rng.range(0, 50), (dx, dz))
            })
            .collect();
        order.sort();
        for (_, (dx, dz)) in order {
            let (gx, gz) = (self.p.pos[0] + dx * r, self.p.pos[2] + dz * r);
            let gy = if self.world.sky(self.p.pos[0], self.p.pos[1], self.p.pos[2]) {
                self.world.ground_y(gx, gz) + 1
            } else {
                self.p.pos[1]
            };
            if let Some(p) = self.path_to([gx, gy, gz], 8.0, 12000) {
                self.walk(&p)?;
                self.progress += 1;
                return Ok(());
            }
        }
        fail("no_path", "could not explore that way")
    }

    fn v_wander(&mut self, a: &Args) -> Res<()> {
        let r = n_arg(a, "radius", 8) as i32;
        let (gx, gz) = (self.p.pos[0] + self.rng.range(-r, r), self.p.pos[2] + self.rng.range(-r, r));
        let gy = self.world.ground_y(gx, gz) + 1;
        match self.path_to([gx, gy, gz], 3.0, 3000) {
            Some(p) => self.walk(&p),
            None => self.spend(1.0),
        }
    }

    // ------------------------------------------------------------------ gathering
    fn target_blocks(&mut self, v: Option<&Val>) -> Res<(Vec<BlockId>, Option<P>)> {
        let d = data();
        match v {
            Some(Val::Name(n)) => {
                let b = d.blocks_of(n, false);
                if b.is_empty() {
                    // allow item names that drop from a block: "mine coal" -> coal_ore
                    if let Some(it) = d.item(n) {
                        let src: Vec<BlockId> = (0..d.blocks.len() as BlockId)
                            .filter(|&b| d.blocks[b as usize].drops.iter().any(|x| x.item == it) && d.is_ore(b))
                            .collect();
                        if !src.is_empty() {
                            return Ok((src, None));
                        }
                    }
                    return fail("invalid", format!("{n} is not a block"));
                }
                Ok((b, None))
            }
            Some(Val::Tag(n)) => Ok((d.blocks_of(n, true), None)),
            Some(Val::Ref('b', i)) => {
                let (p, b) = *self.obs_blocks.get(*i).ok_or(Halt::Fail("invalid", format!("no $b{i}")))?;
                Ok((vec![b], Some(p)))
            }
            Some(Val::Pos(c)) => {
                let p = self.rel(c);
                let b = self.world.get(p[0], p[1], p[2]);
                Ok((vec![b], Some(p)))
            }
            _ => fail("invalid", "mine needs a block"),
        }
    }

    /// Walk to and break the block at `q` (expected id `b`), with the best tool.
    fn mine_at(&mut self, q: P, tool_kw: Option<ItemId>) -> Res<bool> {
        let d = data();
        let b = self.world.get(q[0], q[1], q[2]);
        if d.is_air(b) || d.is_liquid(b) {
            return Ok(false);
        }
        let tool = tool_kw.filter(|t| self.count1(*t) > 0).or_else(|| self.best_tool(b));
        if !d.can_harvest(b, tool) && !d.blocks[b as usize].drops.is_empty() {
            let need: Vec<&str> = d.blocks[b as usize].harvest.iter().take(1).map(|i| d.iname(*i)).collect();
            return fail("tool_too_weak", format!("{} needs {}", d.bname(b), need.join("/")));
        }
        self.goto(q, 4.0)?;
        let b2 = self.world.get(q[0], q[1], q[2]);
        if b2 != b {
            return Ok(!d.is_air(b) && d.is_air(b2)); // broken on the way
        }
        if let Some(t) = tool {
            self.hold(t);
        }
        self.activity = 0.1;
        let t = d.break_time(b, tool).ok_or(Halt::Fail("invalid", format!("{} is unbreakable", d.bname(b))))?;
        self.spend(t)?;
        self.break_block(q, tool);
        if tool.is_some() { self.wear_held(1); }
        self.settle()?; // mined the block under the feet
        // walk onto the drops
        self.pickup_near(5);
        Ok(true)
    }

    fn v_mine(&mut self, a: &Args) -> Res<()> {
        let (ids, fixed) = self.target_blocks(a.get("block"))?;
        let n = if fixed.is_some() { 1 } else { n_arg(a, "n", 1).max(1) };
        let n = n.min(n_arg(a, "max", u32::MAX));
        let tool = item_ids(a.get("tool")).first().copied();
        let center = match a.get("near") {
            Some(v) => {
                let t = self.resolve(v)?;
                self.target_pos(&t).unwrap_or(self.p.pos)
            }
            None => self.p.pos,
        };
        let mut skip: Vec<P> = Vec::new();
        let mut done = 0;
        let mut fails = 0;
        while done < n {
            let q = match fixed {
                Some(p) => p,
                None => {
                    let c = if a.contains_key("near") { center } else { self.p.pos };
                    let cand = self.find_blocks(c, &ids, 32, 64);
                    match cand.into_iter().find(|p| !skip.contains(p)) {
                        Some(p) => p,
                        None => {
                            let what = val_label(a.get("block"));
                            return fail("no_target_known", format!("no more {what} within 32"));
                        }
                    }
                }
            };
            match self.mine_at(q, tool) {
                Ok(true) => {
                    done += 1;
                    self.progress += 1;
                }
                Ok(false) => {
                    if fixed.is_some() {
                        return fail("no_target_known", "nothing to mine there");
                    }
                    skip.push(q);
                }
                Err(Halt::Fail("no_path", _)) if fixed.is_none() && fails < 4 => {
                    fails += 1;
                    skip.push(q);
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn v_chop(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let logs: Vec<BlockId> = match a.get("species") {
            Some(Val::Name(n)) => d.blocks_of(&format!("{}_log", n.trim_end_matches("_log")), false),
            Some(Val::Tag(n)) => d.blocks_of(n, true),
            _ => (0..d.blocks.len() as BlockId).filter(|&b| d.is_log(b) && !d.bname(b).ends_with("_stem")).collect(),
        };
        let n = n_arg(a, "n", 1).max(1);
        let mut skip = Vec::new();
        let mut misses = 0;
        let mut done = 0;
        while done < n {
            let start = match a.get("at") {
                Some(Val::Ref('b', i)) => self.obs_blocks.get(*i).map(|x| x.0).ok_or(Halt::Fail("invalid", format!("no $b{i}")))?,
                _ => {
                    let c = self.p.pos;
                    let cand = self.find_blocks(c, &logs, 32, 32);
                    // logs the bot placed (tower pillars...) are its base, not trees
                    match cand.into_iter().find(|p| !skip.contains(p) && !self.placed.contains(p)) {
                        Some(p) => p,
                        None => return fail("no_target_known", "no tree within 32"),
                    }
                }
            };
            let b = self.world.get(start[0], start[1], start[2]);
            if !d.is_log(b) {
                return fail("no_target_known", "no log there");
            }
            let mut base = start;
            while self.world.get(base[0], base[1] - 1, base[2]) == b {
                base[1] -= 1;
            }
            let mut trunk = vec![base];
            let mut top = base;
            while self.world.get(top[0], top[1] + 1, top[2]) == b && trunk.len() < 30 {
                top[1] += 1;
                trunk.push(top);
            }
            skip.extend(trunk.iter().copied());
            let mut got = 0;
            for q in trunk {
                match self.mine_at(q, None) {
                    Ok(true) => got += 1,
                    Ok(false) => {}
                    Err(Halt::Fail("no_path", _)) => break, // top of a tall trunk out of reach
                    Err(e) => return Err(e),
                }
            }
            if got == 0 {
                // an enclosed / out-of-reach tree: try the next one (a few times) before giving up
                misses += 1;
                if a.get("at").is_some() || misses >= 4 {
                    return fail("unreachable", "could not reach the trunk");
                }
                continue;
            }
            done += 1;
            self.progress += 1;
        }
        Ok(())
    }

    pub(crate) fn posset(&mut self, v: Option<&Val>) -> Res<Vec<P>> {
        Ok(match v {
            None => vec![self.facing_pos("front")],
            Some(Val::Pos(c)) => vec![self.rel(c)],
            Some(Val::Box(a, b)) => {
                let (a, b) = (self.rel(a), self.rel(b));
                let mut out = Vec::new();
                for y in (a[1].min(b[1])..=a[1].max(b[1])).rev() {
                    for z in a[2].min(b[2])..=a[2].max(b[2]) {
                        for x in a[0].min(b[0])..=a[0].max(b[0]) {
                            out.push([x, y, z]);
                        }
                    }
                }
                if out.len() > 4096 {
                    return fail("invalid", "area too large (max 4096 blocks)");
                }
                out
            }
            Some(Val::List(l)) => {
                let mut out = Vec::new();
                for x in l {
                    out.extend(self.posset(Some(x))?);
                }
                out
            }
            Some(Val::Name(n)) => vec![self.facing_pos(n)],
            Some(Val::Ref('b', i)) => vec![self.obs_blocks.get(*i).map(|x| x.0).ok_or(Halt::Fail("invalid", format!("no $b{i}")))?],
            Some(v) => {
                let t = self.resolve(v)?;
                vec![self.target_pos(&t).ok_or(Halt::Fail("no_target_known", "".into()))?]
            }
        })
    }

    fn v_dig(&mut self, a: &Args) -> Res<()> {
        let ps = self.posset(a.get("area"))?;
        for q in ps {
            if self.mine_at(q, None)? {
                self.progress += 1;
            }
        }
        Ok(())
    }

    fn v_break(&mut self, a: &Args) -> Res<()> {
        let ps = self.posset(a.get("at"))?;
        let mut any = false;
        for q in ps {
            if self.mine_at(q, None)? {
                self.progress += 1;
                any = true;
            }
        }
        if !any {
            return fail("no_target_known", "nothing to break");
        }
        Ok(())
    }

    fn v_collect(&mut self, a: &Args) -> Res<()> {
        let ids = item_ids(a.get("item"));
        let r = n_arg(a, "radius", 16) as f32;
        let mut n = 0;
        loop {
            let pp = self.p.pos;
            let Some(dr) = self
                .drops
                .iter()
                .filter(|d| (ids.is_empty() || ids.contains(&d.item)) && bdist(d.pos, pp) <= r)
                .min_by(|a, b| bdist(a.pos, pp).partial_cmp(&bdist(b.pos, pp)).unwrap())
                .cloned()
            else {
                break;
            };
            self.goto(dr.pos, 1.0)?;
            self.pickup_near(2);
            if self.drops.iter().any(|x| x.uid == dr.uid) {
                return fail("inventory_full", "item is still on the ground");
            }
            n += 1;
            self.progress += 1;
            if n > 64 {
                break;
            }
        }
        if n == 0 {
            return fail("no_target_known", "no such item on the ground");
        }
        Ok(())
    }

    fn dir_of(a: &Args) -> (i32, i32) {
        match a.get("dir").and_then(|v| v.as_name()).unwrap_or("north") {
            "south" => (0, 1),
            "east" => (1, 0),
            "west" => (-1, 0),
            _ => (0, -1),
        }
    }

    /// The bot's own base: blocks it placed, and containers / stations / beds. Tunnels never dig through
    /// them (same rule as the pathfinder); stairs (descend / ascend) only spare chests (their content).
    fn own_block(&self, q: P, b: BlockId) -> bool {
        self.placed.contains(&q) || Self::is_base_station(b)
    }

    fn is_base_station(b: BlockId) -> bool {
        let d = data();
        b == d.b.chest || b == d.b.furnace || b == d.b.crafting_table || d.bname(b).ends_with("_bed")
    }

    /// Tunnel `len` blocks 1x2 in (dx,dz), mining ores that touch the tunnel.
    fn tunnel(&mut self, dx: i32, dz: i32, len: i32) -> Res<u32> {
        let d = data();
        let mut ores = 0;
        for _ in 0..len {
            let [x, y, z] = self.p.pos;
            let (nx, nz) = (x + dx, z + dz);
            for q in [[nx, y, nz], [nx, y + 1, nz]] {
                let b = self.world.get(q[0], q[1], q[2]);
                if b == d.b.lava || self.world.get(q[0], q[1] + 1, q[2]) == d.b.lava {
                    return fail("danger", "lava ahead");
                }
                if !d.passable(b) && self.own_block(q, b) {
                    return fail("unreachable", "own base block ahead");
                }
                if !d.passable(b) {
                    self.mine_at(q, None)?;
                }
            }
            if !self.world.standable(nx, y, nz) {
                return fail("unreachable", "no floor ahead");
            }
            self.p.pos = [nx, y, nz];
            self.spend(crate::path::WALK)?;
            for (ox, oy, oz) in [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, -1, 0), (0, 2, 0), (1, 1, 0), (-1, 1, 0), (0, 1, 1), (0, 1, -1)] {
                let q = [nx + ox, y + oy, nz + oz];
                let b = self.world.get(q[0], q[1], q[2]);
                if d.is_ore(b) {
                    if let Ok(true) = self.mine_at(q, None) {
                        ores += 1;
                    }
                }
            }
        }
        Ok(ores)
    }

    fn v_strip(&mut self, a: &Args) -> Res<()> {
        let (dx, dz) = Self::dir_of(a);
        let len = n_arg(a, "len", 16) as i32;
        self.tunnel(dx, dz, len)?;
        self.progress += 1;
        Ok(())
    }

    fn v_branch(&mut self, a: &Args) -> Res<()> {
        let len = n_arg(a, "len", 24) as i32;
        let spacing = n_arg(a, "spacing", 3).max(2) as i32;
        let (dx, dz) = Self::dir_of(a);
        let mut walked = 0;
        while walked < len {
            self.tunnel(dx, dz, spacing)?;
            walked += spacing;
            let back = self.p.pos;
            for side in [1, -1] {
                self.tunnel(-dz * side, dx * side, 6)?;
                self.goto(back, 0.5)?;
            }
            self.progress += 1;
        }
        Ok(())
    }

    fn v_descend(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let to = a.get("to_y").and_then(|v| v.as_num()).map_or(self.p.pos[1] - 12, |v| v as i32);
        let shaft = a.get("mode").and_then(|v| v.as_name()) == Some("shaft");
        // staircase heading: north, unless the first step would dig one of the bot's chests
        let (mut dx, mut dz) = (0, -1);
        if !shaft {
            let [x, y, z] = self.p.pos;
            for (ex, ez) in [(0, -1), (1, 0), (0, 1), (-1, 0)] {
                let clear = [[x + ex, y + 1, z + ez], [x + ex, y, z + ez], [x + ex, y - 1, z + ez]].iter().all(|q| {
                    let b = self.world.get(q[0], q[1], q[2]);
                    b != d.b.chest
                });
                if clear {
                    (dx, dz) = (ex, ez);
                    break;
                }
            }
        }
        while self.p.pos[1] > to {
            let [x, y, z] = self.p.pos;
            let next = if shaft { [x, y - 1, z] } else { [x + dx, y - 1, z + dz] };
            let digs: Vec<P> = if shaft { vec![[x, y - 1, z]] } else { vec![[x + dx, y + 1, z + dz], [x + dx, y, z + dz], [x + dx, y - 1, z + dz]] };
            for q in &digs {
                let b = self.world.get(q[0], q[1], q[2]);
                if b == d.b.lava || self.world.get(q[0], q[1] - 1, q[2]) == d.b.lava {
                    return fail("danger", "lava below");
                }
                if b == d.b.chest {
                    return fail("unreachable", "own chest below");
                }
                if !d.passable(b) {
                    self.mine_at(*q, None)?;
                }
            }
            let below = self.world.get(next[0], next[1] - 1, next[2]);
            if d.is_liquid(below) {
                return fail("danger", "liquid below");
            }
            if !d.blocks[below as usize].solid {
                // broke into a cave: stop at the edge (do not step onto air), partial if the target y is not reached
                self.progress += 1;
                return fail("unreachable", format!("cave below at y={}", next[1] - 1));
            }
            self.p.pos = next;
            self.progress += 1;
            self.spend(0.3)?;
        }
        Ok(())
    }

    fn v_ascend(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let to = a.get("to_y").and_then(|v| v.as_num()).map(|v| v as i32);
        let mut steps = 0;
        loop {
            let [x, y, z] = self.p.pos;
            if to.map_or_else(|| self.world.sky(x, y, z), |t| y >= t) {
                return Ok(());
            }
            if steps > 200 {
                return fail("timeout", "");
            }
            let next = [x, y + 1, z - 1];
            for q in [[x, y + 2, z], [x, y + 1, z - 1], [x, y + 2, z - 1]] {
                let b = self.world.get(q[0], q[1], q[2]);
                if d.is_liquid(b) {
                    return fail("danger", "liquid above");
                }
                // only chests: digging up through its own floor must stay possible (else trapped under the base)
                if b == d.b.chest {
                    return fail("unreachable", "own chest above");
                }
                if !d.passable(b) {
                    self.mine_at(q, None)?;
                }
            }
            if !d.blocks[self.world.get(x, y, z - 1) as usize].solid {
                let Some(blk) = self.building_block(None) else { return fail("missing_items", "needs a block to step on") };
                self.take_items(&[blk], 1);
                self.world.set(x, y, z - 1, data().items[blk as usize].block.unwrap());
            }
            self.p.pos = next;
            steps += 1;
            self.progress += 1;
            self.spend(0.45)?;
        }
    }

    fn building_block(&self, want: Option<&Val>) -> Option<ItemId> {
        let d = data();
        if let Some(v) = want {
            return item_ids(Some(v)).into_iter().find(|i| self.count1(*i) > 0);
        }
        for n in ["cobblestone", "dirt", "cobbled_deepslate", "netherrack", "stone", "andesite", "diorite", "granite", "oak_planks", "sand"] {
            if let Some(i) = d.item(n) {
                if self.count1(i) > 0 {
                    return Some(i);
                }
            }
        }
        None
    }

    fn v_pillar(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let n = n_arg(a, "n", 1).max(1);
        for _ in 0..n {
            let Some(blk) = self.building_block(a.get("block")) else { return fail("missing_items", "no blocks to pillar with") };
            let [x, y, z] = self.p.pos;
            if !d.passable(self.world.get(x, y + 2, z)) {
                return fail("unreachable", "ceiling above");
            }
            self.take_items(&[blk], 1);
            self.world.set(x, y, z, d.items[blk as usize].block.unwrap_or(d.b.dirt));
            self.p.pos = [x, y + 1, z];
            self.progress += 1;
            self.spend(0.5)?;
        }
        Ok(())
    }

    fn v_bridge(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let (dx, dz) = Self::dir_of(a);
        let n = n_arg(a, "n", 1).max(1);
        for _ in 0..n {
            let [x, y, z] = self.p.pos;
            let (nx, nz) = (x + dx, z + dz);
            if !d.passable(self.world.get(nx, y, nz)) || !d.passable(self.world.get(nx, y + 1, nz)) {
                return fail("unreachable", "blocked");
            }
            if !d.blocks[self.world.get(nx, y - 1, nz) as usize].solid {
                let Some(blk) = self.building_block(a.get("block")) else { return fail("missing_items", "no blocks to bridge with") };
                self.take_items(&[blk], 1);
                self.world.set(nx, y - 1, nz, d.items[blk as usize].block.unwrap_or(d.b.dirt));
            }
            self.p.pos = [nx, y, nz];
            self.progress += 1;
            self.spend(0.8)?;
        }
        Ok(())
    }

    fn v_swim_up(&mut self) -> Res<()> {
        let d = data();
        let mut k = 0;
        while self.world.get(self.p.pos[0], self.p.pos[1] + 1, self.p.pos[2]) == d.b.water && k < 64 {
            self.p.pos[1] += 1;
            k += 1;
            self.spend(0.4)?;
        }
        Ok(())
    }

    fn v_fish(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let rod = d.item("fishing_rod").unwrap();
        if self.count1(rod) == 0 {
            return fail("missing_tool", "needs fishing_rod");
        }
        let c = self.p.pos;
        if self.find_blocks(c, &[d.b.water], 6, 1).is_empty() {
            return fail("no_target_known", "no water within 6");
        }
        self.hold(rod);
        for _ in 0..n_arg(a, "n", 1).max(1) {
            let wait = 5.0 + self.rng.f() * 25.0;
            self.spend(wait)?;
            let r = self.rng.f();
            let it = if r < 0.6 { "cod" } else if r < 0.85 { "salmon" } else if r < 0.95 { "stick" } else { "bowl" };
            self.give(d.item(it).unwrap(), 1);
            self.progress += 1;
        }
        Ok(())
    }

    // ------------------------------------------------------------------ crafting
    pub(crate) fn station(&mut self, names: &[&str]) -> Res<P> {
        let d = data();
        let ids: Vec<BlockId> = names.iter().filter_map(|n| d.block(n)).collect();
        let c = self.p.pos;
        match self.find_blocks(c, &ids, 24, 1).first() {
            Some(p) => {
                let p = *p;
                self.goto(p, 3.5)?;
                Ok(p)
            }
            None => fail("missing_tool", format!("needs a {} nearby", names[0])),
        }
    }

    fn v_craft(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let outs = item_ids(a.get("item"));
        if outs.is_empty() {
            return fail("invalid", "unknown item");
        }
        let want = n_arg(a, "n", 1).max(1);
        let recipes: Vec<&crate::data::Recipe> = outs.iter().filter_map(|o| d.recipes.get(o)).flatten().collect();
        if recipes.is_empty() {
            return fail("invalid", format!("{} cannot be crafted", val_label(a.get("item"))));
        }
        // planks of any species (mixed too) work for species-neutral outputs (chest, shield, stick...), as in game;
        // outputs named after a species (oak_door, birch_slab...) need that species' planks
        const WOODS: [&str; 11] = ["oak_", "spruce_", "birch_", "jungle_", "acacia_", "dark_oak_", "mangrove_", "cherry_",
                                   "pale_oak_", "bamboo_", "crimson_"];
        let planks: Vec<ItemId> = (0..d.items.len() as ItemId).filter(|&i| d.iname(i).ends_with("_planks")).collect();
        let neutral = |out: ItemId| !WOODS.iter().any(|w| d.iname(out).starts_with(w)) && !d.iname(out).starts_with("warped_");
        let group = |i: ItemId, out: ItemId| -> Vec<ItemId> {
            if neutral(out) && planks.contains(&i) { planks.clone() } else { vec![i] }
        };
        let mut made = 0u32;
        let mut at_table = false;
        while made < want {
            let r = recipes.iter().find(|r| r.inp.iter().all(|(i, c)| self.count(&group(*i, r.out)) >= *c as u32));
            let Some(r) = r else {
                let missing = |r: &crate::data::Recipe| -> u32 {
                    r.inp.iter().map(|(i, c)| (*c as u32).saturating_sub(self.count(&group(*i, r.out)))).sum()
                };
                let r0 = *recipes.iter().min_by_key(|r| missing(r)).unwrap();
                let miss: Vec<String> = r0
                    .inp
                    .iter()
                    .filter(|(i, c)| self.count1(*i) < *c as u32)
                    .map(|(i, c)| format!("{} {}", c - self.count1(*i).min(*c as u32) as u16, d.iname(*i)))
                    .collect();
                return fail("missing_items", format!("need {}", miss.join(", ")));
            };
            if r.table && !at_table {
                self.station(&["crafting_table"])?;
                at_table = true;
            }
            for (i, c) in &r.inp {
                let g = group(*i, r.out);
                self.take_items(&g, *c as u32);
            }
            // tools that are part of the recipe (e.g. buckets) are ignored in v0
            self.give(r.out, r.n as u32);
            made += r.n as u32;
            self.progress += 1;
            self.spend(0.5)?;
        }
        Ok(())
    }

    fn v_smelt(&mut self, verb: &str, a: &Args) -> Res<()> {
        let d = data();
        let ins = item_ids(a.get("input"));
        let Some(&inp) = ins.iter().find(|i| self.count1(**i) > 0).or(ins.first()) else { return fail("invalid", "unknown item") };
        let Some(&(out, is_food, is_ore)) = d.smelt.get(&inp) else {
            return fail("invalid", format!("{} cannot be smelted", d.iname(inp)));
        };
        if verb == "blast" && !is_ore || verb == "smoke" && !is_food {
            return fail("invalid", format!("{verb} does not take {}", d.iname(inp)));
        }
        let have = self.count1(inp);
        if have == 0 {
            return fail("missing_items", format!("need {}", d.iname(inp)));
        }
        let n = n_arg(a, "n", have).min(have).max(1);
        let fuels: Vec<ItemId> = match a.get("fuel") {
            Some(v) => item_ids(Some(v)),
            None => {
                let mut f: Vec<(f32, ItemId)> = self.p.inv.iter().flatten().filter_map(|(i, _)| d.fuel.get(i).map(|v| (*v, *i))).collect();
                f.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                f.into_iter().map(|x| x.1).filter(|i| *i != inp).collect()
            }
        };
        let mut need_units = n as f32;
        let mut burn: Vec<(ItemId, u32)> = Vec::new();
        for f in fuels {
            if need_units <= 0.0 {
                break;
            }
            let per = *d.fuel.get(&f).unwrap_or(&0.0);
            if per <= 0.0 {
                continue;
            }
            let k = ((need_units / per).ceil() as u32).min(self.count1(f));
            if k > 0 {
                burn.push((f, k));
                need_units -= k as f32 * per;
            }
        }
        if need_units > 0.0 && burn.is_empty() {
            return fail("missing_items", "need fuel (coal, charcoal, planks...)");
        }
        let n = if need_units > 0.0 { (n as f32 - need_units).floor().max(0.0) as u32 } else { n };
        let st = match verb {
            "blast" => "blast_furnace",
            "smoke" => "smoker",
            _ => "furnace",
        };
        self.station(&[st])?;
        for (f, k) in burn {
            self.take_items(&[f], k);
        }
        let per = if verb == "smelt" { 10.0 } else { 5.0 };
        self.activity = 0.0;
        for _ in 0..n {
            self.take_items(&[inp], 1);
            self.spend(per)?;
            self.give(out, 1);
            self.progress += 1;
        }
        self.p.xp += n / 2;
        if need_units > 0.0 {
            return fail("missing_items", "ran out of fuel");
        }
        Ok(())
    }

    // ------------------------------------------------------------------ world
    fn place_one(&mut self, q: P, blk: ItemId) -> Res<bool> {
        let d = data();
        let Some(bid) = d.items[blk as usize].block else { return fail("invalid", format!("{} cannot be placed", d.iname(blk))) };
        let cur = self.world.get(q[0], q[1], q[2]);
        if cur == bid {
            return Ok(false);
        }
        if !d.passable(cur) && !d.is_liquid(cur) {
            return fail("invalid", format!("({},{},{}) is occupied by {}", q[0], q[1], q[2], d.bname(cur)));
        }
        let support = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
            .iter()
            .any(|(x, y, z)| d.blocks[self.world.get(q[0] + x, q[1] + y, q[2] + z) as usize].solid);
        if !support {
            return fail("invalid", "nothing to place against");
        }
        if self.count1(blk) == 0 {
            return fail("missing_items", format!("need {}", d.iname(blk)));
        }
        let me = self.p.pos;
        if q == me || q == [me[0], me[1] + 1, me[2]] {
            if q == me && d.passable(self.world.get(me[0], me[1] + 2, me[2])) {
                self.p.pos[1] += 1; // jump-place
            } else {
                return fail("invalid", "would place inside the bot");
            }
        } else if bdist(me, q) > 4.5 {
            self.goto(q, 4.0)?;
        }
        self.take_items(&[blk], 1);
        self.world.set(q[0], q[1], q[2], bid);
        self.placed.insert(q);
        if bid == d.b.chest && !self.chests.contains(&q) {
            self.chests.push(q);
            self.chest_inv.insert(q, Vec::new());
        }
        self.spend(0.3)?;
        Ok(true)
    }

    fn v_place(&mut self, a: &Args) -> Res<()> {
        let ids = item_ids(a.get("block"));
        let Some(&blk) = ids.iter().find(|i| self.count1(**i) > 0).or(ids.first()) else { return fail("invalid", "unknown block") };
        let ps = match a.get("at") {
            Some(v) => self.posset(Some(v))?,
            None => vec![self.free_spot().ok_or(Halt::Fail("invalid", "no free spot around".into()))?],
        };
        for q in ps {
            if self.place_one(q, blk)? {
                self.progress += 1;
            }
        }
        Ok(())
    }

    /// A free adjacent cell with a floor (for `place` without `at=`).
    pub fn free_spot(&mut self) -> Option<P> {
        let d = data();
        let [x, y, z] = self.p.pos;
        for dy in [0, 1, -1] {
            for (dx, dz) in [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1), (2, 0), (0, 2), (-2, 0), (0, -2)] {
                let q = [x + dx, y + dy, z + dz];
                let cur = self.world.get(q[0], q[1], q[2]);
                let below = self.world.get(q[0], q[1] - 1, q[2]);
                if d.passable(cur) && !d.is_liquid(cur) && d.blocks[below as usize].solid {
                    return Some(q);
                }
            }
        }
        // no floor-backed spot (e.g. standing in a 1x2 pit): any free cell in reach against a solid face, as in the game
        for dy in [0, 1, 2, -1] {
            for (dx, dz) in [(1, 0), (0, 1), (-1, 0), (0, -1), (0, 0)] {
                let q = [x + dx, y + dy, z + dz];
                if q == [x, y, z] || q == [x, y + 1, z] {
                    continue;
                }
                let cur = self.world.get(q[0], q[1], q[2]);
                if !d.passable(cur) || d.is_liquid(cur) {
                    continue;
                }
                let faces = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)];
                if faces.iter().any(|(fx, fy, fz)| d.blocks[self.world.get(q[0] + fx, q[1] + fy, q[2] + fz) as usize].solid) {
                    return Some(q);
                }
            }
        }
        None
    }

    fn v_build(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let name = a.get("plan").and_then(|v| v.as_name()).ok_or(Halt::Fail("invalid", "build needs a plan".into()))?.to_string();
        let bp = self.blueprints.get(&name).cloned().ok_or(Halt::Fail("invalid", format!("unknown blueprint {name}")))?;
        let at = match a.get("at") {
            Some(Val::Pos(c)) => self.rel(c),
            Some(v) => {
                let t = self.resolve(v)?;
                self.target_pos(&t).unwrap_or(self.p.pos)
            }
            None => {
                let p = self.p.pos;
                [p[0] + 2, p[1], p[2] + 2]
            }
        };
        let facing = build::facing_id(a.get("facing").and_then(|v| v.as_name()).unwrap_or("north"));
        self.builds.insert(name.clone(), (at, facing));
        let mut missing: FxHashMap<ItemId, u32> = FxHashMap::default();
        let mut prev: Option<(P, BlockId)> = None;
        self.activity = 0.2;
        for (l, b) in &bp.cells {
            let q = build::to_world(*l, bp.size, at, facing);
            let cur = self.world.get(q[0], q[1], q[2]);
            if d.is_air(cur) && d.is_air(*b) {
                continue;
            }
            let upper_half = prev.map_or(false, |(pp, pb)| pb == *b && pp == [q[0], q[1] - 1, q[2]] && d.bname(*b).ends_with("_door"));
            prev = Some((q, *b));
            if cur == *b {
                continue;
            }
            if upper_half {
                self.world.set(q[0], q[1], q[2], *b);
                self.placed.insert(q);
                continue;
            }
            if !d.passable(cur) || d.is_air(*b) {
                if !d.is_air(cur) && !d.is_liquid(cur) {
                    self.mine_at(q, None)?;
                }
                if d.is_air(*b) {
                    continue;
                }
            }
            let Some(it) = d.blocks[*b as usize].item else { continue };
            if self.count1(it) == 0 {
                *missing.entry(it).or_insert(0) += 1;
                continue;
            }
            let me = self.p.pos;
            if q == me || q == [me[0], me[1] + 1, me[2]] {
                // step aside: the bot stands in the plan
                let p = self.path_to(q, 2.5, 2000);
                if let Some(p) = p {
                    if p.steps.last().map_or(false, |s| s.0 != q && s.0 != [q[0], q[1] - 1, q[2]]) {
                        self.walk(&p)?;
                    }
                }
            }
            if bdist(self.p.pos, q) > 4.5 {
                if self.goto(q, 4.0).is_err() {
                    *missing.entry(it).or_insert(0) += 0;
                    continue;
                }
            }
            self.take_items(&[it], 1);
            self.world.set(q[0], q[1], q[2], *b);
            self.placed.insert(q);
            if *b == d.b.chest && !self.chests.contains(&q) {
                self.chests.push(q);
                self.chest_inv.insert(q, Vec::new());
            }
            self.progress += 1;
            self.spend(0.3)?;
        }
        let miss: Vec<String> = missing.iter().filter(|x| *x.1 > 0).map(|(i, n)| format!("{n} {}", d.iname(*i))).collect();
        if !miss.is_empty() {
            return fail("missing_items", format!("missing {}", miss.join(", ")));
        }
        Ok(())
    }

    // ------------------------------------------------------------------ combat / survival
    fn best_weapon(&self) -> Option<ItemId> {
        let d = data();
        self.p
            .inv
            .iter()
            .flatten()
            .filter_map(|(i, _)| d.weapon.get(i).map(|w| (w.0 * w.1.min(1.6), *i)))
            .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
            .map(|x| x.1)
    }

    fn v_fight(&mut self, a: &Args, once: bool) -> Res<()> {
        let d = data();
        let t = self.resolve(a.get("target").ok_or(Halt::Fail("invalid", "fight needs a target".into()))?)?;
        let Target::Mob(uid) = t else { return fail("invalid", "not a creature") };
        if let Some(w) = self.best_weapon() {
            self.hold(w);
        }
        let (base_dmg, rate) = self.held_item().and_then(|i| d.weapon.get(&i).copied()).unwrap_or((1.0, 4.0));
        let dmg = base_dmg + if self.has_effect("strength") { 3.0 } else { 0.0 };
        let rate = rate.min(1.6).max(0.6);
        let mut swings = 0;
        loop {
            let Some(m) = self.mob_by_uid(uid).cloned() else { return Ok(()) };
            let mp = self.mob_pos(uid).unwrap();
            let mob_name = if m.kind == 255 { "player" } else { d.mobs[m.kind as usize].name.as_str() };
            let reach = if mob_name == "ender_dragon" { 6.0 } else if mob_name == "end_crystal" { 3.5 } else { 3.0 };
            if bdist(self.p.pos, mp) > reach {
                if mob_name == "ender_dragon" && m.phase == 0 {
                    return fail("unreachable", "ender_dragon is circling overhead; shoot it or wait for it to perch");
                }
                self.goto(mp, (reach - 1.0).max(2.0))?;
                continue;
            }
            self.activity = 0.3;
            self.spend(1.0 / rate)?;
            let Some(i) = self.mobs.iter().position(|x| x.uid == uid) else { return Ok(()) };
            if m.kind == 255 {
                return fail("invalid", "will not hit a player");
            }
            self.wear_held(1);
            swings += 1;
            if self.damage_mob(i, dmg, false) {
                self.progress += 1;
                return Ok(());
            }
            if once {
                return Ok(());
            }
            if swings > 200 {
                return fail("timeout", "");
            }
        }
    }

    fn v_eat(&mut self, a: &Args) -> Res<()> {
        let d = data();
        if self.p.food >= 20.0 {
            return fail("invalid", "not hungry");
        }
        let cands: Vec<ItemId> = match a.get("food") {
            Some(v) => item_ids(Some(v)),
            None => self.p.inv.iter().flatten().map(|x| x.0).filter(|i| d.food.contains_key(i)).collect(),
        };
        let gap = 20.0 - self.p.food;
        let best = cands
            .iter()
            .filter(|i| self.count1(**i) > 0 && d.food.contains_key(i))
            .max_by(|a, b| {
                let score = |i: &ItemId| {
                    let (p, s) = d.food[i];
                    let bad = matches!(d.iname(*i), "rotten_flesh" | "spider_eye" | "poisonous_potato" | "pufferfish");
                    p.min(gap) + s * 0.3 - if bad { 20.0 } else { 0.0 } - (p - gap).max(0.0) * 0.2
                };
                score(a).partial_cmp(&score(b)).unwrap()
            })
            .copied();
        let Some(f) = best else { return fail("missing_items", "no food") };
        self.hold(f);
        self.spend(1.6)?;
        self.take_items(&[f], 1);
        let (p, s) = d.food[&f];
        self.p.food = (self.p.food + p).min(20.0);
        self.p.sat = (self.p.sat + s).min(self.p.food);
        if d.iname(f) == "rotten_flesh" && self.rng.chance(0.8) {
            self.p.exh += 2.4; // hunger effect, roughly
        }
        self.progress += 1;
        Ok(())
    }

    fn v_sleep(&mut self, a: &Args, spawn_only: bool) -> Res<()> {
        let d = data();
        let beds = d.blocks_of("beds", true);
        let bed = match a.get("at") {
            Some(v) => {
                let t = self.resolve(v)?;
                self.target_pos(&t).ok_or(Halt::Fail("no_target_known", "".into()))?
            }
            None => {
                let c = self.p.pos;
                *self.find_blocks(c, &beds, 32, 1).first().ok_or(Halt::Fail("no_target_known", "no bed within 32".into()))?
            }
        };
        // Beds explode in Nether and End (usable against Ender Dragon!)
        if self.dim != crate::endgame::Dimension::Overworld {
            return self.explode_bed(bed);
        }
        if !spawn_only && !self.is_night() {
            return fail("invalid", "can only sleep at night");
        }
        self.goto(bed, 2.0)?;
        self.p.spawn = [bed[0], bed[1] + 1, bed[2]];
        if spawn_only {
            return Ok(());
        }
        if self.hostile_dist() < 8.0 {
            return fail("danger", "monsters nearby");
        }
        self.spend(5.0)?;
        let skip = DAY - self.tod();
        self.t += skip;
        self.skipped += skip;
        self.mobs.retain(|m| m.kind == 255 || !d.mobs[m.kind as usize].hostile);
        self.events.push("slept until morning".into());
        Ok(())
    }

    fn equip_best(&mut self) {
        let d = data();
        for slot in 0..4u8 {
            let cur = self.p.armor[slot as usize].map_or(0, |i| d.armor[&i].1);
            let best = self
                .p
                .inv
                .iter()
                .flatten()
                .filter_map(|(i, _)| d.armor.get(i).filter(|a| a.0 == slot).map(|a| (a.1, *i)))
                .max();
            if let Some((pts, it)) = best {
                if pts > cur {
                    self.equip_armor(slot as usize, it);
                }
            }
        }
        if let Some(w) = self.best_weapon() {
            self.hold(w);
        }
        if self.p.offhand.is_none() {
            if let Some(shield) = d.item("shield") {
                if self.p.inv.iter().flatten().any(|(i, _)| *i == shield) {
                    self.equip_offhand(shield);
                }
            }
        }
    }

    fn v_equip(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let ids = item_ids(a.get("item"));
        let Some(&it) = ids.iter().find(|i| self.count1(**i) > 0) else {
            return fail("missing_items", format!("no {}", val_label(a.get("item"))));
        };
        let slot_kw = a.get("slot").and_then(Val::as_name);
        if slot_kw == Some("offhand") || (slot_kw.is_none() && d.iname(it) == "shield") {
            if self.p.offhand == Some(it) {
                return Ok(());
            }
            self.equip_offhand(it);
        } else if let Some(&(slot, _)) = d.armor.get(&it) {
            if self.p.armor[slot as usize] == Some(it) {
                return Ok(());
            }
            self.equip_armor(slot as usize, it);
        } else {
            self.hold(it);
        }
        self.spend(0.3)
    }

    pub(crate) fn equip_offhand(&mut self, id: ItemId) {
        if let Some(index) = self.p.inv.iter().position(|s| s.is_some_and(|(item, _)| item == id)) {
            let (_, _, state) = self.take_stack(index, 1).unwrap();
            let old_state = std::mem::replace(&mut self.p.offhand_state, state);
            if let Some(old) = self.p.offhand.replace(id) {
                self.give_state(old, 1, old_state);
            }
        }
    }

    fn equip_armor(&mut self, slot: usize, id: ItemId) {
        if let Some(index) = self.p.inv.iter().position(|s| s.is_some_and(|(item, _)| item == id)) {
            let (_, _, state) = self.take_stack(index, 1).unwrap();
            let old_state = std::mem::replace(&mut self.p.armor_state[slot], state);
            if let Some(old) = self.p.armor[slot].replace(id) {
                self.give_state(old, 1, old_state);
            }
        }
    }

    fn v_drop(&mut self, a: &Args) -> Res<()> {
        let ids = item_ids(a.get("item"));
        let have = self.count(&ids);
        if have == 0 {
            return fail("missing_items", format!("no {}", val_label(a.get("item"))));
        }
        let n = n_arg(a, "n", have).min(have);
        self.drop_items(&ids, n);
        self.spend(0.3)
    }

    fn drop_items(&mut self, ids: &[ItemId], n: u32) {
        let mut left = n;
        let [x, y, z] = self.facing_pos("front");
        let held = self.p.held;
        for &id in ids {
            for slot in (0..crate::sim::INV).filter(|&slot| slot != held).chain(std::iter::once(held)) {
                if left == 0 { return; }
                if self.p.inv[slot].is_some_and(|(item, _)| item == id) {
                    let (item, count, state) = self.take_stack(slot, left.min(u16::MAX as u32) as u16).unwrap();
                    self.spawn_drop(item, count, [x, y, z - 1], state);
                    left -= count as u32;
                }
            }
        }
    }

    fn v_toss(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let mut keep = self.keep.clone();
        keep.extend(item_ids(a.get("keep")));
        let junk: Vec<ItemId> = JUNK.iter().filter_map(|n| d.item(n)).filter(|i| !keep.contains(i)).collect();
        let n = self.count(&junk);
        if n == 0 {
            return Ok(());
        }
        self.drop_items(&junk, n);
        self.progress += 1;
        self.spend(1.0)
    }

    fn chest_target(&mut self, v: Option<&Val>, needing: Option<&[ItemId]>) -> Res<P> {
        match v {
            Some(v) => {
                let t = self.resolve(v)?;
                let p = self.target_pos(&t).ok_or(Halt::Fail("no_target_known", "".into()))?;
                if self.world.get(p[0], p[1], p[2]) != data().b.chest {
                    // a place: nearest known chest to it
                    let c = self.chests.iter().copied().min_by(|a, b| bdist(*a, p).partial_cmp(&bdist(*b, p)).unwrap());
                    return c.filter(|c| bdist(*c, p) < 8.0).ok_or(Halt::Fail("no_target_known", "no chest there".into()));
                }
                if !self.chests.contains(&p) {
                    self.chests.push(p);
                    self.chest_inv.entry(p).or_default();
                }
                Ok(p)
            }
            None => {
                let me = self.p.pos;
                let mut known: Vec<P> = self.chests.clone();
                if let Some(ids) = needing {
                    known.retain(|c| self.chest_inv.get(c).map_or(false, |v| v.iter().any(|(i, _, _)| ids.contains(i))));
                }
                known.sort_by(|a, b| bdist(*a, me).partial_cmp(&bdist(*b, me)).unwrap());
                if let Some(c) = known.first() {
                    return Ok(*c);
                }
                if needing.is_some() {
                    return fail("no_target_known", "no known chest has it");
                }
                let ch = data().b.chest;
                let f = self.find_blocks(me, &[ch], 24, 1);
                let p = *f.first().ok_or(Halt::Fail("no_target_known", "no chest known".into()))?;
                self.chests.push(p);
                self.chest_inv.entry(p).or_default();
                Ok(p)
            }
        }
    }

    fn v_store(&mut self, a: &Args) -> Res<()> {
        let d = data();
        let c = self.chest_target(a.get("chest"), None)?;
        self.goto(c, 3.5)?;
        let filter = item_ids(a.get("filter"));
        let mut keep = self.keep.clone();
        keep.extend(item_ids(a.get("keep")));
        let held = self.held_item();
        let mut moved = 0;
        for slot in 0..crate::sim::INV {
            let Some((i, n)) = self.p.inv[slot] else { continue };
            let name = d.iname(i);
            let protected = keep.contains(&i)
                || Some(i) == held && filter.is_empty()
                || filter.is_empty()
                    && (d.weapon.contains_key(&i) || d.armor.contains_key(&i) || d.food.contains_key(&i) || name == "torch" || name.ends_with("_pickaxe") || name.ends_with("_axe") || name.ends_with("_shovel"));
            if protected || !filter.is_empty() && !filter.contains(&i) {
                continue;
            }
            let inv = self.chest_inv.entry(c).or_default();
            let stack = d.items[i as usize].stack;
            let mut left = n;
            let state = &self.p.item_state[slot];
            for s in inv.iter_mut() {
                if s.0 == i && s.1 < stack && left > 0 && s.2 == *state {
                    let k = (stack - s.1).min(left);
                    s.1 += k;
                    left -= k;
                }
            }
            while left > 0 && inv.len() < 27 {
                let k = left.min(stack);
                inv.push((i, k, state.clone()));
                left -= k;
            }
            moved += n - left;
            if left < n { self.take_stack(slot, n - left); }
        }
        self.spend(0.5 + moved as f32 * 0.01)?;
        if moved == 0 {
            return fail("invalid", "nothing to store (or chest full)");
        }
        self.progress += 1;
        Ok(())
    }

    fn v_take(&mut self, a: &Args) -> Res<()> {
        let ids = item_ids(a.get("item"));
        let c = self.chest_target(a.get("chest"), Some(&ids))?;
        self.goto(c, 3.5)?;
        let n = n_arg(a, "n", 64);
        let mut got = 0u32;
        let inv = self.chest_inv.remove(&c).unwrap_or_default();
        let mut rest = Vec::new();
        for (id, count, state) in inv {
            let mut left = count;
            if ids.contains(&id) && got < n {
                let take = (count as u32).min(n - got);
                let inserted = take - self.insert_stack(id, take, &state);
                got += inserted;
                left -= inserted as u16;
            }
            if left > 0 { rest.push((id, left, state)); }
        }
        self.chest_inv.insert(c, rest);
        self.spend(0.5)?;
        if got == 0 {
            return fail("missing_items", format!("chest has no {}", val_label(a.get("item"))));
        }
        self.progress += 1;
        Ok(())
    }

    fn v_give(&mut self, a: &Args) -> Res<()> {
        let t = self.resolve(a.get("to").ok_or(Halt::Fail("invalid", "give needs a player".into()))?)?;
        let ids = item_ids(a.get("item"));
        let have = self.count(&ids);
        if have == 0 {
            return fail("missing_items", format!("no {}", val_label(a.get("item"))));
        }
        self.approach(&t, 2.5)?;
        let n = n_arg(a, "n", 1).min(have);
        let mut left = n;
        for i in ids {
            left -= self.take_items(&[i], left);
        }
        self.events.push(format!("gave {n} {}", val_label(a.get("item"))));
        self.progress += 1;
        self.spend(0.5)
    }

    // ================================================================== queries
    pub fn query(&mut self, s: &Stmt) -> String {
        let d = data();
        let Stmt::Call { verb, args, .. } = s else { return "invalid query".into() };
        match verb.as_str() {
            "recipe" => {
                let outs = item_ids(args.get("item"));
                let mut lines = Vec::new();
                for o in &outs {
                    if let Some(rs) = d.recipes.get(o) {
                        for r in rs.iter().take(2) {
                            let ins: Vec<String> = r.inp.iter().map(|(i, c)| format!("{c} {}", d.iname(*i))).collect();
                            lines.push(format!("{} x{} <- {}{}", d.iname(*o), r.n, ins.join(" + "), if r.table { " (crafting_table)" } else { "" }));
                        }
                    }
                    if let Some((src, _)) = d.smelt.iter().find(|(_, v)| v.0 == *o) {
                        lines.push(format!("{} <- smelt {}", d.iname(*o), d.iname(*src)));
                    }
                }
                if lines.is_empty() { "no recipe".into() } else { lines.join(" ; ") }
            }
            "find" => {
                let ids = item_ids(args.get("item"));
                let mode = args.get("in").and_then(|v| v.as_name()).unwrap_or("any").to_string();
                let mut out = Vec::new();
                if mode != "world" {
                    for (k, c) in self.chests.clone().iter().enumerate() {
                        let n: u32 = self.chest_inv.get(c).map_or(0, |v| v.iter().filter(|(i, _, _)| ids.contains(i)).map(|x| x.1 as u32).sum());
                        if n > 0 {
                            out.push(format!("$c{k} {n} ({},{},{})", c[0], c[1], c[2]));
                        }
                    }
                }
                if mode != "chests" {
                    let mut blocks: Vec<BlockId> = ids.iter().filter_map(|i| d.items[*i as usize].block).collect();
                    for (b, info) in d.blocks.iter().enumerate() {
                        if d.is_ore(b as BlockId) && info.drops.iter().any(|x| ids.contains(&x.item)) {
                            blocks.push(b as BlockId);
                        }
                    }
                    let me = self.p.pos;
                    for p in self.find_blocks(me, &blocks, 32, n_arg(args, "n", 3) as usize) {
                        let b = self.world.get(p[0], p[1], p[2]);
                        out.push(format!("{} {}m ({},{},{})", d.bname(b), bdist(me, p).round(), p[0], p[1], p[2]));
                    }
                }
                if out.is_empty() { "nothing known".into() } else { out.join(" ; ") }
            }
            "scan" => {
                let r = n_arg(args, "radius", 16) as i32;
                let text = self.obs_lists(r, 12);
                text.join(" ; ")
            }
            "path_cost" => match args.get("target").map(|v| self.resolve(v)) {
                Some(Ok(t)) => match self.target_pos(&t) {
                    Some(p) => match self.path_to(p, 1.5, 20000) {
                        Some(path) => {
                            let digs: usize = path.steps.iter().map(|s| s.1.len()).sum();
                            format!("{}m {}s{}", bdist(self.p.pos, p).round(), path.cost.round(), if digs > 0 { format!(" dig {digs}") } else { String::new() })
                        }
                        None => "no_path".into(),
                    },
                    None => "no_target_known".into(),
                },
                _ => "no_target_known".into(),
            },
            "materials" => {
                let name = args.get("plan").and_then(|v| v.as_name()).unwrap_or("");
                let Some(bp) = self.blueprints.get(name).cloned() else { return format!("unknown blueprint {name}") };
                let mut need: FxHashMap<ItemId, u32> = FxHashMap::default();
                let mut prev: Option<([i32; 3], BlockId)> = None;
                for (l, b) in &bp.cells {
                    let upper = prev.map_or(false, |(pl, pb)| pb == *b && pl == [l[0], l[1] - 1, l[2]] && d.bname(*b).ends_with("_door"));
                    prev = Some((*l, *b));
                    if upper || d.is_air(*b) {
                        continue;
                    }
                    if let Some(i) = d.blocks[*b as usize].item {
                        *need.entry(i).or_insert(0) += 1;
                    }
                }
                let mut v: Vec<(ItemId, u32)> = need.into_iter().collect();
                v.sort_by(|a, b| b.1.cmp(&a.1));
                v.iter()
                    .map(|(i, n)| {
                        let have = self.count1(*i);
                        format!("{} {}/{}", d.iname(*i), have.min(*n), n)
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            }
            "recall" => {
                let q = match args.get("query") {
                    Some(Val::Text(t)) => t.to_lowercase(),
                    Some(Val::Name(n)) => n.to_lowercase(),
                    _ => String::new(),
                };
                let lim = args.get("n").and_then(|v| v.as_num()).unwrap_or(5.0) as usize;
                let hits: Vec<String> = self
                    .notes
                    .iter()
                    .rev()
                    .filter(|(k, v)| {
                        q.is_empty()
                            || k.as_deref().unwrap_or("").to_lowercase().contains(&q)
                            || v.to_lowercase().contains(&q)
                    })
                    .take(lim)
                    .map(|(k, v)| match k {
                        Some(key) if !key.is_empty() => format!("{key}: {v}"),
                        _ => v.clone(),
                    })
                    .collect();
                if hits.is_empty() { "nothing found".into() } else { hits.join(" ; ") }
            }
            v => format!("unknown query {v}"),
        }
    }

    // ================================================================== meta
    pub fn meta(&mut self, s: &Stmt) -> Result<String, String> {
        if let Stmt::Blueprint { name, size, body } = s {
            let bp = build::compile(*size, body)?;
            let n = bp.cells.len();
            self.blueprints.insert(name.clone(), bp);
            return Ok(format!("blueprint {name} {n} cells"));
        }
        let Stmt::Call { verb, args, .. } = s else { return Err("invalid meta".into()) };
        let name = |k: &str| args.get(k).and_then(|v| v.as_name()).map(|s| s.to_string());
        let text = |k: &str| match args.get(k) {
            Some(Val::Text(t)) => Some(t.clone()),
            Some(Val::Name(n)) => Some(n.clone()),
            _ => None,
        };
        match verb.as_str() {
            "mark" => {
                let n = name("name").ok_or("mark needs a name")?;
                let p = match args.get("at") {
                    Some(v) => {
                        let t = self.resolve(v).map_err(|_| "unknown target".to_string())?;
                        self.target_pos(&t).ok_or("unknown target")?
                    }
                    None => self.p.pos,
                };
                self.places.retain(|x| x.0 != n);
                self.places.push((n.clone(), p));
                Ok(format!("@{n} = ({},{},{})", p[0], p[1], p[2]))
            }
            "forget" => {
                let k = name("key").ok_or("forget needs a name")?;
                self.places.retain(|x| x.0 != k);
                self.routines.remove(&k);
                self.blueprints.remove(&k);
                self.notes.retain(|n| n.0.as_deref() != Some(&k));
                Ok(String::new())
            }
            "note" => {
                self.notes.push((name("key"), text("text").unwrap_or_default()));
                Ok(String::new())
            }
            "keep" => {
                self.keep = item_ids(args.get("items"));
                Ok(String::new())
            }
            "save_routine" => Err("save_routine must be passed through run_json (needs the raw body)".into()),
            "project" => {
                let cmd = name("cmd").unwrap_or_default();
                let n = name("name").unwrap_or_default();
                let idx = self.projects.iter().position(|p| p.name == n);
                match cmd.as_str() {
                    "new" => {
                        self.projects.push(Project { name: n, goal: text("goal").unwrap_or_default(), ..Default::default() });
                        self.focus = Some(self.projects.len() - 1);
                    }
                    "focus" => self.focus = Some(idx.ok_or("unknown project")?),
                    "done" | "drop" => {
                        let i = idx.ok_or("unknown project")?;
                        self.projects[i].done = true;
                        if self.focus == Some(i) {
                            self.focus = self.projects.iter().position(|p| !p.done);
                        }
                    }
                    _ => return Err("unknown project command".into()),
                }
                Ok(String::new())
            }
            "milestone" => {
                let cmd = name("cmd").unwrap_or_default();
                let n = name("name").unwrap_or_default();
                match cmd.as_str() {
                    "add" => {
                        let pi = match name("project") {
                            Some(p) => self.projects.iter().position(|x| x.name == p).ok_or("unknown project")?,
                            None => self.focus.ok_or("no project in focus")?,
                        };
                        let done_when = None; // conditions arrive as JSON: see run_json
                        self.projects[pi].milestones.push((n, text("text").unwrap_or_default(), done_when, false));
                    }
                    "done" => {
                        for p in &mut self.projects {
                            for m in &mut p.milestones {
                                if m.0 == n {
                                    m.3 = true;
                                }
                            }
                        }
                    }
                    _ => return Err("unknown milestone command".into()),
                }
                Ok(String::new())
            }
            "task" => {
                match name("cmd").as_deref() {
                    Some("add") => self.tasks.push((text("text").unwrap_or_default(), false)),
                    Some("done") => {
                        let i = args.get("n").or(args.get("i")).and_then(|v| v.as_num()).unwrap_or(0.0) as usize;
                        if let Some(t) = self.tasks.get_mut(i) {
                            t.1 = true;
                        }
                    }
                    _ => {}
                }
                Ok(String::new())
            }
            v => Err(format!("unknown meta {v}")),
        }
    }

    /// Location label for a position (place name if one is within 3 blocks).
    pub fn place_label(&self, p: P) -> Option<String> {
        self.places.iter().find(|(_, q)| bdist(*q, p) <= 3.0).map(|x| format!("@{}", x.0))
    }

    pub fn dist_dir(&self, p: [f32; 3]) -> String {
        let me = pf(self.p.pos);
        let (dx, dy, dz) = (p[0] - me[0], p[1] - me[1], p[2] - me[2]);
        let dist = (dx * dx + dy * dy + dz * dz).sqrt().round() as i32;
        let ang = dx.atan2(-dz).to_degrees();
        let ang = if ang < 0.0 { ang + 360.0 } else { ang };
        let dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
        let mut dir = if dx.abs() < 0.6 && dz.abs() < 0.6 { "" } else { dirs[((ang + 22.5) / 45.0) as usize % 8] }.to_string();
        if dy < -3.0 {
            dir = if dir.is_empty() { "below".into() } else { format!("below-{dir}") };
        } else if dy > 3.0 {
            dir = if dir.is_empty() { "above".into() } else { format!("above-{dir}") };
        }
        if dir.is_empty() {
            format!("{dist}m")
        } else {
            format!("{dist}m {dir}")
        }
    }
}

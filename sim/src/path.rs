//! A* over feet positions, mineflayer-pathfinder-like: walk, diagonal, step up, drop <= 3, swim on the surface,
//! and dig through blocks (cost = break time with the best tool). No scaffolding (same as agent.js).
use crate::data::{data, BlockId, ItemId};
use crate::world::World;
use rustc_hash::FxHashMap;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub type P = [i32; 3];

pub const WALK: f32 = 0.23; // s per block (sprint-walk mix, ~4.3 m/s)
const DIAG: f32 = 0.33;
const UP: f32 = 0.45;
const SWIM: f32 = 0.5;
/// heuristic weight (weighted A*: faster, paths within ~1.5x of optimal)
const HW: f32 = 1.5;
/// cap of a block's dig time in the heuristic (hand-digging stone would make it far too greedy)
const DIG_CAP: f32 = 2.0;

#[derive(Clone, Debug, Default)]
pub struct Path {
    /// nodes after the start, with the blocks to break before entering each
    pub steps: Vec<(P, Vec<P>)>,
    pub cost: f32,
}

/// Blocks to break before entering a node (at most 3: step-up head + feet + head, or dig-down with extra head).
#[derive(Copy, Clone, Default)]
struct Digs {
    n: u8,
    p: [P; 3],
}
impl Digs {
    #[inline]
    fn push(&mut self, q: P) {
        self.p[self.n as usize] = q;
        self.n += 1;
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.n == 0
    }
    fn to_vec(&self) -> Vec<P> {
        self.p[..self.n as usize].to_vec()
    }
}

#[derive(Copy, Clone, PartialEq)]
struct Node {
    f: f32,
    p: P,
}
impl Eq for Node {}
impl Ord for Node {
    fn cmp(&self, o: &Self) -> Ordering {
        o.f.partial_cmp(&self.f).unwrap_or(Ordering::Equal)
    }
}
impl PartialOrd for Node {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

pub struct Ctx<'a> {
    pub tools: &'a [ItemId],
    pub can_dig: bool,
    pub max_nodes: usize,
    /// blocks the bot placed itself (its base): never dug through
    pub keep: Option<&'a rustc_hash::FxHashSet<P>>,
}

/// Heuristic cost per block: walking, plus the expected digging when the straight line to the target
/// runs through solid ground (an ore deep in the rock), sampled once per search. Without it the search
/// flooded the rock around the start before digging towards the goal, and most mines underground ran out
/// of node budget (85% of the sim's time). A stronger weight digs straight through too often.
fn h_per_block(w: &mut World, start: P, h: P, c: &Ctx) -> f32 {
    let d = data();
    let n = dist(start, h).ceil().max(1.0) as i32;
    let mut cost = 0.0;
    for i in 1..n {
        let t = i as f32 / n as f32;
        let q = [0, 1, 2].map(|k| (start[k] as f32 + 0.5 + (h[k] - start[k]) as f32 * t).floor() as i32);
        let b = w.get(q[0], q[1], q[2]);
        if !d.passable(b) {
            cost += dig_cost(q, b, c).unwrap_or(0.0).min(DIG_CAP);
        }
    }
    (WALK + cost / n as f32) * HW
}

/// Best break time over the available tools (None = unbreakable / forbidden).
pub fn dig_time(b: BlockId, tools: &[ItemId]) -> Option<f32> {
    let d = data();
    if d.is_air(b) || d.passable(b) && !d.is_liquid(b) {
        return Some(0.0);
    }
    if d.is_liquid(b) {
        return None;
    }
    let mut best = d.break_time(b, None);
    for &t in tools {
        if let Some(x) = d.break_time(b, Some(t)) {
            best = Some(best.map_or(x, |y: f32| y.min(x)));
        }
    }
    best
}

/// dig_time, but the bot's own blocks and containers / stations are never dug by the pathfinder.
fn dig_cost(q: P, b: BlockId, c: &Ctx) -> Option<f32> {
    let d = data();
    if c.keep.map_or(false, |k| k.contains(&q)) || b == d.b.chest || b == d.b.furnace || b == d.b.crafting_table || d.bname(b).ends_with("_bed") {
        return None;
    }
    dig_time(b, c.tools)
}

fn dist(a: P, b: P) -> f32 {
    let (dx, dy, dz) = ((a[0] - b[0]) as f32, (a[1] - b[1]) as f32, (a[2] - b[2]) as f32);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Is moving into `p` safe to dig: no liquid or falling block right above.
fn dig_safe(w: &mut World, p: P) -> bool {
    let d = data();
    let above = w.get(p[0], p[1] + 1, p[2]);
    !d.is_liquid(above) && above != d.b.gravel && above != d.b.sand
}

/// cost to clear feet+head at (x,y,z) (and optionally a third block above head)
fn clear_cost(w: &mut World, p: P, extra_head: bool, c: &Ctx, digs: &mut Digs) -> Option<f32> {
    let d = data();
    let mut cost = 0.0;
    let ys: &[i32] = if extra_head { &[0, 1, 2] } else { &[0, 1] };
    for &dy in ys {
        let q = [p[0], p[1] + dy, p[2]];
        let b = w.get(q[0], q[1], q[2]);
        if d.passable(b) {
            if b == d.b.lava {
                return None;
            }
            continue;
        }
        if !c.can_dig || !dig_safe(w, q) {
            return None;
        }
        let t = dig_cost(q, b, c)?;
        cost += t;
        digs.push(q);
    }
    Some(cost)
}

fn floor_ok(w: &mut World, p: P) -> bool {
    let d = data();
    let b = w.get(p[0], p[1] - 1, p[2]);
    (d.blocks[b as usize].solid || d.is_water(b)) && b != d.b.cactus && b != d.b.lava
}

fn neighbours(w: &mut World, p: P, c: &Ctx, out: &mut Vec<(P, f32, Digs)>) {
    let d = data();
    let [x, y, z] = p;
    let in_water = d.is_water(w.get(x, y, z));
    for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        let (nx, nz) = (x + dx, z + dz);
        // flat
        let mut digs = Digs::default();
        if floor_ok(w, [nx, y, nz]) {
            if let Some(cc) = clear_cost(w, [nx, y, nz], false, c, &mut digs) {
                let swim = in_water || d.is_water(w.get(nx, y, nz));
                let free = digs.is_empty();
                out.push(([nx, y, nz], cc + if swim { SWIM } else { WALK }, digs));
                if free {
                    continue;
                }
            }
        }
        // step up (needs head room above current position)
        let mut digs = Digs::default();
        if floor_ok(w, [nx, y + 1, nz]) {
            let mut ok = true;
            let mut cc = 0.0;
            let hb = w.get(x, y + 2, z);
            if !d.passable(hb) {
                if c.can_dig && dig_safe(w, [x, y + 2, z]) {
                    match dig_cost([x, y + 2, z], hb, c) {
                        Some(t) => {
                            cc += t;
                            digs.push([x, y + 2, z]);
                        }
                        None => ok = false,
                    }
                } else {
                    ok = false;
                }
            }
            if ok {
                if let Some(c2) = clear_cost(w, [nx, y + 1, nz], false, c, &mut digs) {
                    let free = digs.is_empty();
                    out.push(([nx, y + 1, nz], cc + c2 + UP, digs));
                    if free {
                        continue;
                    }
                }
            }
        }
        // drop down 1..3 (open column)
        let fb = w.get(nx, y, nz);
        let hb = w.get(nx, y + 1, nz);
        if d.passable(fb) && d.passable(hb) && fb != d.b.lava {
            for k in 1..=3 {
                let q = [nx, y - k, nz];
                let b = w.get(q[0], q[1], q[2]);
                if b == d.b.lava {
                    break;
                }
                if !d.passable(b) {
                    break;
                }
                if floor_ok(w, q) {
                    out.push((q, WALK + 0.1 * k as f32, Digs::default()));
                    break;
                }
            }
        } else if c.can_dig {
            // dig a step down: clear (nx,y,nz),(nx,y-1,nz)? -> stand at (nx,y-1,nz) with head at (nx,y,nz)
            let q = [nx, y - 1, nz];
            if floor_ok(w, q) {
                let mut digs = Digs::default();
                // head room at (nx, y+1) is not needed when going down; clear feet+head of q
                if let Some(cc) = clear_cost(w, q, true, c, &mut digs) {
                    out.push((q, cc + WALK + 0.1, digs));
                }
            }
        }
    }
    // diagonals: only on flat open ground (both orthogonals clear)
    for (dx, dz) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let (nx, nz) = (x + dx, z + dz);
        let clear = |w: &mut World, a: i32, b: i32| {
            d.passable(w.get(a, y, b)) && d.passable(w.get(a, y + 1, b)) && w.get(a, y, b) != d.b.lava
        };
        if clear(w, nx, nz) && clear(w, x + dx, z) && clear(w, x, z + dz) && floor_ok(w, [nx, y, nz]) {
            out.push(([nx, y, nz], DIAG, Digs::default()));
        }
    }
    // dig straight down
    if c.can_dig && !in_water {
        let q = [x, y - 1, z];
        let b = w.get(q[0], q[1], q[2]);
        if !d.passable(b) && floor_ok(w, q) {
            let below = w.get(x, y - 2, z);
            if below != d.b.lava && !d.is_water(below) {
                if let Some(t) = dig_cost(q, b, c) {
                    out.push((q, t + 0.15, Digs { n: 1, p: [q, [0; 3], [0; 3]] }));
                }
            }
        }
    }
    // swim up
    if in_water {
        let up = w.get(x, y + 1, z);
        if d.is_water(up) || d.passable(up) && d.is_water(w.get(x, y + 2, z)) {
            out.push(([x, y + 1, z], SWIM, Digs::default()));
        }
    }
}

/// A* from `start` to any node where `goal(p)` holds. `h` = admissible-ish heuristic target.
pub fn find(w: &mut World, start: P, goal: &mut dyn FnMut(&mut World, P) -> bool, h: P, c: &Ctx) -> Option<Path> {
    if goal(w, start) {
        return Some(Path::default());
    }
    let mut open = BinaryHeap::new();
    let mut seen: FxHashMap<P, (f32, P, Digs)> = FxHashMap::default();
    seen.insert(start, (0.0, start, Digs::default()));
    let hk = h_per_block(w, start, h, c);
    open.push(Node { f: dist(start, h) * hk, p: start });
    let mut nb = Vec::with_capacity(16);
    let mut expanded = 0;
    let mut best: (f32, P) = (f32::MAX, start);
    while let Some(Node { f, p }) = open.pop() {
        let g = seen[&p].0;
        // a stale entry (the node was pushed again with a lower g, already expanded with it): re-expanding
        // it would insert nothing. Count it like before so the node budget, and so every result, is unchanged.
        let stale = p != start && f != g + dist(p, h) * hk;
        if goal(w, p) {
            return Some(rebuild(&seen, start, p, g));
        }
        let hd = dist(p, h);
        if hd < best.0 {
            best = (hd, p);
        }
        expanded += 1;
        if expanded > c.max_nodes {
            break;
        }
        if stale {
            continue;
        }
        nb.clear();
        neighbours(w, p, c, &mut nb);
        for (q, cost, digs) in nb.drain(..) {
            let ng = g + cost;
            if seen.get(&q).map_or(true, |e| ng < e.0) {
                seen.insert(q, (ng, p, digs));
                open.push(Node { f: ng + dist(q, h) * hk, p: q });
            }
        }
    }
    None
}

fn rebuild(seen: &FxHashMap<P, (f32, P, Digs)>, start: P, end: P, g: f32) -> Path {
    let mut steps = Vec::new();
    let mut p = end;
    while p != start {
        let (_, parent, digs) = &seen[&p];
        steps.push((p, digs.to_vec()));
        p = *parent;
    }
    steps.reverse();
    Path { steps, cost: g }
}

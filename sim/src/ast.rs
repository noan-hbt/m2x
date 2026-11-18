//! DSL AST (JSON from dsl/parse.py, spec §8) -> Rust types.
use rustc_hash::FxHashMap;
use serde_json::Value as J;

#[derive(Clone, Debug, PartialEq)]
pub enum Coord {
    Abs(i32),
    Rel(i32),
}

#[derive(Clone, Debug)]
pub enum Val {
    Name(String),
    Tag(String),
    Ref(char, usize),
    Place(String),
    Entity(String, Option<String>),
    Num(f64),
    Dur(f64),
    Text(String),
    Pos([Coord; 3]),
    Box([Coord; 3], [Coord; 3]),
    List(Vec<Val>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl Cmp {
    pub fn eval(self, a: f64, b: f64) -> bool {
        match self {
            Cmp::Lt => a < b,
            Cmp::Le => a <= b,
            Cmp::Gt => a > b,
            Cmp::Ge => a >= b,
            Cmp::Eq => (a - b).abs() < 1e-9,
            Cmp::Ne => (a - b).abs() >= 1e-9,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Cond {
    Or(Vec<Cond>),
    And(Vec<Cond>),
    Not(Box<Cond>),
    Flag(String),
    Metric { metric: String, arg: Option<Val>, cmp: Cmp, value: f64, rel: bool },
}

pub type Args = FxHashMap<String, Val>;

#[derive(Clone, Debug)]
pub enum Stmt {
    Call { verb: String, args: Args, until: Option<Cond> },
    Seq { body: Vec<Stmt>, until: Option<Cond> },
    If { cond: Cond, then: Box<Stmt>, els: Option<Box<Stmt>> },
    Repeat { n: u32, body: Box<Stmt> },
    Routine(String),
    Blueprint { name: String, size: [i32; 3], body: Vec<Prim> },
}

#[derive(Clone, Debug)]
pub struct Prim {
    pub verb: String,
    pub args: Args,
}

#[derive(Clone, Debug)]
pub struct Expect {
    pub conds: Vec<Cond>,
    pub within: f64,
}

#[derive(Clone, Debug)]
pub enum Segment {
    Act { stmt: Stmt, expect: Option<Expect> },
    Q(Stmt),
    Meta(Stmt),
    Say { text: String, to: Option<String> },
    Think(String),
    Eot,
}

type R<T> = Result<T, String>;

fn coord(v: &J) -> R<Coord> {
    if let Some(i) = v.as_i64() {
        return Ok(Coord::Abs(i as i32));
    }
    if let Some(s) = v.as_str() {
        if let Some(r) = s.strip_prefix('~') {
            return Ok(Coord::Rel(if r.is_empty() { 0 } else { r.parse().map_err(|_| format!("bad coord {s}"))? }));
        }
    }
    Err(format!("bad coord {v}"))
}

fn pos3(v: &J) -> R<[Coord; 3]> {
    let a = v.as_array().ok_or("pos not array")?;
    if a.len() != 3 {
        return Err("pos needs 3 coords".into());
    }
    Ok([coord(&a[0])?, coord(&a[1])?, coord(&a[2])?])
}

pub fn val(v: &J) -> R<Val> {
    if let Some(n) = v.as_f64() {
        return Ok(Val::Num(n));
    }
    let o = v.as_object().ok_or_else(|| format!("bad value {v}"))?;
    let s = |k: &str| o.get(k).and_then(|x| x.as_str()).map(|x| x.to_string());
    if let Some(n) = s("name") {
        return Ok(Val::Name(n));
    }
    if let Some(n) = s("tag") {
        return Ok(Val::Tag(n));
    }
    if let Some(n) = s("place") {
        return Ok(Val::Place(n));
    }
    if let Some(n) = s("entity") {
        return Ok(Val::Entity(n, s("ref")));
    }
    if let Some(r) = s("ref") {
        let i = o.get("i").and_then(|x| x.as_u64()).ok_or("ref without i")? as usize;
        return Ok(Val::Ref(r.chars().next().unwrap_or('b'), i));
    }
    if let Some(d) = o.get("dur").and_then(|x| x.as_f64()) {
        return Ok(Val::Dur(d));
    }
    if let Some(t) = s("text") {
        return Ok(Val::Text(t));
    }
    if let Some(p) = o.get("pos") {
        return Ok(Val::Pos(pos3(p)?));
    }
    if let Some(b) = o.get("box") {
        let a = b.as_array().ok_or("box not array")?;
        let p = |x: &J| x.get("pos").ok_or("box corner not pos").and_then(|p| pos3(p).map_err(|_| "bad box"));
        return Ok(Val::Box(p(&a[0])?, p(&a[1])?));
    }
    if let Some(l) = o.get("list").and_then(|x| x.as_array()) {
        return Ok(Val::List(l.iter().map(val).collect::<R<_>>()?));
    }
    Err(format!("unknown value {v}"))
}

pub fn cond(v: &J) -> R<Cond> {
    let o = v.as_object().ok_or("cond not object")?;
    if let Some(a) = o.get("or").and_then(|x| x.as_array()) {
        return Ok(Cond::Or(a.iter().map(cond).collect::<R<_>>()?));
    }
    if let Some(a) = o.get("and").and_then(|x| x.as_array()) {
        return Ok(Cond::And(a.iter().map(cond).collect::<R<_>>()?));
    }
    if let Some(c) = o.get("not") {
        return Ok(Cond::Not(Box::new(cond(c)?)));
    }
    if let Some(f) = o.get("flag").and_then(|x| x.as_str()) {
        return Ok(Cond::Flag(f.to_string()));
    }
    let metric = o.get("metric").and_then(|x| x.as_str()).ok_or("cond without metric")?.to_string();
    let cmp = match o.get("cmp").and_then(|x| x.as_str()).unwrap_or("") {
        "<" => Cmp::Lt,
        "<=" => Cmp::Le,
        ">" => Cmp::Gt,
        ">=" => Cmp::Ge,
        "==" => Cmp::Eq,
        "!=" => Cmp::Ne,
        c => return Err(format!("bad cmp {c}")),
    };
    Ok(Cond::Metric {
        metric,
        arg: o.get("arg").map(val).transpose()?,
        cmp,
        value: o.get("value").and_then(|x| x.as_f64()).ok_or("cond without value")?,
        rel: o.get("rel").and_then(|x| x.as_bool()).unwrap_or(false),
    })
}

fn args(o: &serde_json::Map<String, J>) -> R<Args> {
    let mut a = Args::default();
    if let Some(m) = o.get("args").and_then(|x| x.as_object()) {
        for (k, v) in m {
            if k == "cmd" {
                a.insert(k.clone(), Val::Name(v.as_str().unwrap_or("").to_string()));
            } else if k == "body" && v.get("op").is_some() || k == "done_when" {
                // statement / condition arguments: read from the raw JSON by the caller (lib.rs)
                continue;
            } else {
                a.insert(k.clone(), val(v)?);
            }
        }
    }
    Ok(a)
}

pub fn stmt(v: &J) -> R<Stmt> {
    let o = v.as_object().ok_or("stmt not object")?;
    let until = o.get("until").map(cond).transpose()?;
    match o.get("op").and_then(|x| x.as_str()).unwrap_or("") {
        "call" => Ok(Stmt::Call {
            verb: o.get("verb").and_then(|x| x.as_str()).ok_or("call without verb")?.to_string(),
            args: args(o)?,
            until,
        }),
        "seq" => Ok(Stmt::Seq {
            body: o.get("body").and_then(|x| x.as_array()).ok_or("seq body")?.iter().map(stmt).collect::<R<_>>()?,
            until,
        }),
        "if" => Ok(Stmt::If {
            cond: cond(o.get("cond").ok_or("if cond")?)?,
            then: Box::new(stmt(o.get("then").ok_or("if then")?)?),
            els: o.get("else").map(|e| stmt(e).map(Box::new)).transpose()?,
        }),
        "repeat" => Ok(Stmt::Repeat {
            n: o.get("n").and_then(|x| x.as_u64()).unwrap_or(1) as u32,
            body: Box::new(stmt(o.get("body").ok_or("repeat body")?)?),
        }),
        "routine" => Ok(Stmt::Routine(o.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string())),
        "blueprint" => {
            let size = o.get("size").and_then(|x| x.as_array()).ok_or("blueprint size")?;
            let sz = |i: usize| size.get(i).and_then(|x| x.as_i64()).unwrap_or(1) as i32;
            let body = o
                .get("body")
                .and_then(|x| x.as_array())
                .ok_or("blueprint body")?
                .iter()
                .map(|p| {
                    let po = p.as_object().ok_or("prim")?;
                    Ok(Prim {
                        verb: po.get("verb").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                        args: args(po)?,
                    })
                })
                .collect::<R<_>>()?;
            Ok(Stmt::Blueprint {
                name: o.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                size: [sz(0), sz(1), sz(2)],
                body,
            })
        }
        op => Err(format!("unknown op {op}")),
    }
}

/// The statement stored by `save_routine NAME STMT` (args.body is a stmt object).
pub fn routine_body(v: &J) -> Option<Stmt> {
    v.get("args")?.get("body").and_then(|b| stmt(b).ok())
}

pub fn expect(v: &J) -> R<Expect> {
    Ok(Expect {
        conds: v.get("conds").and_then(|x| x.as_array()).ok_or("expect conds")?.iter().map(cond).collect::<R<_>>()?,
        within: v.get("within").and_then(|x| x.as_f64()).unwrap_or(60.0),
    })
}

pub fn segment(v: &J) -> R<Segment> {
    let seg = v.get("seg").and_then(|x| x.as_str()).ok_or("no seg")?;
    let st = || v.get("stmt").ok_or("no stmt".to_string()).and_then(stmt);
    Ok(match seg {
        "act" => Segment::Act { stmt: st()?, expect: v.get("expect").map(expect).transpose()? },
        "q" => Segment::Q(st()?),
        "meta" => Segment::Meta(st()?),
        "say" => Segment::Say {
            text: v.get("text").and_then(|x| x.as_str()).unwrap_or("").into(),
            to: v.get("to").and_then(|x| x.as_str()).map(|s| s.into()),
        },
        "think" => Segment::Think(v.get("text").and_then(|x| x.as_str()).unwrap_or("").into()),
        "eot" => Segment::Eot,
        s => return Err(format!("unknown segment {s}")),
    })
}

impl Val {
    pub fn as_num(&self) -> Option<f64> {
        match self {
            Val::Num(n) => Some(*n),
            Val::Dur(d) => Some(*d),
            _ => None,
        }
    }
    pub fn as_name(&self) -> Option<&str> {
        match self {
            Val::Name(n) => Some(n),
            _ => None,
        }
    }
}

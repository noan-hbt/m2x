//! Python bindings (maturin, feature "python").
use crate::sim::Sim;
use crate::{run_json, Outcome};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

fn out_json(o: &Outcome) -> String {
    serde_json::to_string(o).unwrap()
}

#[pyclass(name = "Sim", module = "m2x_sim")]
#[derive(Clone)]
pub struct PySim {
    inner: Sim,
}

#[pymethods]
impl PySim {
    #[new]
    fn new(py: Python<'_>, seed: u64) -> Self {
        PySim { inner: py.allow_threads(|| Sim::new(seed)) }
    }

    /// Full <obs> sheet (renumbers $b/$e/$c).
    fn obs(&mut self) -> String {
        self.inner.obs()
    }

    /// <d> line since the last obs/delta, or None.
    fn delta(&mut self) -> Option<String> {
        self.inner.delta()
    }

    /// Run one segment (parse.py AST JSON or parse result JSON). Returns outcome JSON.
    fn run(&mut self, py: Python<'_>, seg_json: &str) -> String {
        let s = seg_json.to_string();
        let inner = &mut self.inner;
        py.allow_threads(|| out_json(&run_json(inner, &s)))
    }

    /// Scenario setup command (JSON object with "cmd").
    fn setup(&mut self, cmd_json: &str) -> PyResult<()> {
        let v: serde_json::Value = serde_json::from_str(cmd_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner.setup(&v).map_err(PyValueError::new_err)
    }

    fn state(&mut self) -> String {
        self.inner.state_json().to_string()
    }

    /// Drain <ev> lines.
    fn take_events(&mut self) -> Vec<String> {
        std::mem::take(&mut self.inner.events)
    }

    /// Probe mode: lines logged at the candidate wake-up points of the last action, as (tick, line).
    fn probe_log(&self) -> Vec<(u64, String)> {
        self.inner.probe_log.clone()
    }

    fn take_chat(&mut self) -> Vec<String> {
        std::mem::take(&mut self.inner.chat)
    }

    /// Cheap copy-on-write snapshot (use for branching replays).
    fn clone(&self) -> PySim {
        Clone::clone(self)
    }

    fn restore(&mut self, snap: &PySim) {
        self.inner = snap.inner.clone();
    }

    /// Block name at a position (generates the column if needed).
    fn block(&mut self, x: i32, y: i32, z: i32) -> String {
        let b = self.inner.world.get(x, y, z);
        crate::data::data().bname(b).to_string()
    }

    #[getter]
    fn t(&self) -> u64 {
        self.inner.t
    }
}

/// N independent worlds stepped in parallel (rayon, GIL released).
#[pyclass(name = "VecSim", module = "m2x_sim")]
pub struct PyVecSim {
    sims: Vec<Sim>,
}

#[pymethods]
impl PyVecSim {
    #[new]
    fn new(py: Python<'_>, seeds: Vec<u64>) -> Self {
        PyVecSim { sims: py.allow_threads(|| seeds.par_iter().map(|s| Sim::new(*s)).collect()) }
    }

    fn __len__(&self) -> usize {
        self.sims.len()
    }

    /// One segment per world (None = skip). Returns outcome JSON per world (None when skipped).
    fn run(&mut self, py: Python<'_>, segs: Vec<Option<String>>) -> PyResult<Vec<Option<String>>> {
        if segs.len() != self.sims.len() {
            return Err(PyValueError::new_err("need one segment per world"));
        }
        let sims = &mut self.sims;
        Ok(py.allow_threads(|| {
            sims.par_iter_mut().zip(segs.par_iter()).map(|(s, g)| g.as_ref().map(|g| out_json(&run_json(s, g)))).collect()
        }))
    }

    fn obs(&mut self, py: Python<'_>) -> Vec<String> {
        let sims = &mut self.sims;
        py.allow_threads(|| sims.par_iter_mut().map(|s| s.obs()).collect())
    }

    fn setup(&mut self, i: usize, cmd_json: &str) -> PyResult<()> {
        let v: serde_json::Value = serde_json::from_str(cmd_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.sims.get_mut(i).ok_or_else(|| PyValueError::new_err("bad index"))?.setup(&v).map_err(PyValueError::new_err)
    }

    fn get(&self, i: usize) -> PyResult<PySim> {
        Ok(PySim { inner: self.sims.get(i).ok_or_else(|| PyValueError::new_err("bad index"))?.clone() })
    }

    fn set(&mut self, i: usize, s: &PySim) -> PyResult<()> {
        *self.sims.get_mut(i).ok_or_else(|| PyValueError::new_err("bad index"))? = s.inner.clone();
        Ok(())
    }
}

#[pymodule]
fn m2x_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySim>()?;
    m.add_class::<PyVecSim>()?;
    Ok(())
}

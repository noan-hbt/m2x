//! Optional span timers (`--features prof`), zero cost otherwise. Inclusive times per span name.
#[cfg(feature = "prof")]
mod imp {
    use std::cell::RefCell;
    use std::time::Instant;
    thread_local! {
        static T: RefCell<rustc_hash::FxHashMap<&'static str, (u128, u64)>> = Default::default();
    }
    pub struct Guard(&'static str, Instant);
    impl Drop for Guard {
        fn drop(&mut self) {
            let ns = self.1.elapsed().as_nanos();
            T.with(|t| {
                let mut t = t.borrow_mut();
                let e = t.entry(self.0).or_insert((0, 0));
                e.0 += ns;
                e.1 += 1;
            });
        }
    }
    pub fn span(n: &'static str) -> Guard {
        Guard(n, Instant::now())
    }
    pub fn dump() -> Vec<(&'static str, u128, u64)> {
        T.with(|t| t.borrow().iter().map(|(k, v)| (*k, v.0, v.1)).collect())
    }
}
#[cfg(feature = "prof")]
pub use imp::*;

#[macro_export]
macro_rules! prof {
    ($n:expr) => {
        #[cfg(feature = "prof")]
        let _prof_guard = $crate::prof::span($n);
    };
}

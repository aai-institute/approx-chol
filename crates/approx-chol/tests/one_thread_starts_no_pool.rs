//! A build on the calling thread alone starts no rayon pool. Its own test binary: any other test's build would start the global pool first.

use approx_chol::input::CsrRef;
use approx_chol::{Config, Control, ScalingPolicy, Sgdd, Threads};

/// A grounded path of 64 vertices.
fn path() -> (Vec<u32>, Vec<u32>, Vec<f64>) {
    let n = 64u32;
    let (mut ptrs, mut cols, mut vals) = (vec![0u32], Vec::new(), Vec::new());
    for i in 0..n {
        let below = (i > 0).then(|| (i - 1, -1.0));
        let above = (i + 1 < n).then(|| (i + 1, -1.0));
        let diagonal = if i == 0 { 2.0 } else { 1.0 } + f64::from(u8::from(i + 1 < n));
        for (j, a) in below.into_iter().chain([(i, diagonal)]).chain(above) {
            cols.push(j);
            vals.push(a);
        }
        ptrs.push(cols.len() as u32);
    }
    (ptrs, cols, vals)
}

#[test]
fn a_one_thread_build_leaves_the_global_pool_unbuilt() {
    let (ptrs, cols, vals) = path();
    let csr = CsrRef::new(64, &ptrs, &cols, &vals).unwrap();
    let reduced = Sgdd::reduce(
        csr,
        ScalingPolicy::default(),
        Threads::ONE,
        Control::default(),
    );
    let factor = reduced
        .unwrap()
        .factor(Config::default(), Threads::ONE, Control::default());
    assert_eq!(factor.unwrap().components().len(), 1);
    let built = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global();
    assert!(built.is_ok(), "the build started rayon's global pool");
}

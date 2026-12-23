//! Its own binary: the bench's allocator counts every live byte, so nothing else may run beside it.

use approx_chol::input::Laplacian;
use approx_chol::{factorize, ApproxInverse, ColumnMajor, MatrixMut, Threads};
use inflight::parallel::testing::in_pool;

#[path = "integration/common/apart.rs"]
mod apart;
#[path = "../benches/common/peak.rs"]
mod peak;

use apart::Apart;
use peak::{at_most, peak_while};

/// 16 columns on one component of 4096 vertices: column slices take a pack's scratch for each of two solved at once, columns behind `read_column` alone, which run in turn, one pack's at any budget. Where memory holds one pack's alone, the slices run in turn too.
#[test]
fn only_a_block_solved_at_once_takes_scratch_for_it() {
    const N: usize = 4096;
    let (from, to): (Vec<u32>, Vec<u32>) = (1..N as u32).map(|i| (i - 1, i)).unzip();
    let factor: ApproxInverse = factorize(Laplacian::new(N, &from, &to).unwrap()).unwrap();
    let peak = |block: &mut dyn MatrixMut<f64>| {
        [Threads::ONE, Threads::All]
            .map(|threads| peak_while(|| factor.apply(block, threads).unwrap()).1)
    };
    let mut data = vec![1.0; 16 * N];
    let mut slices = ColumnMajor::new(&mut data, N).unwrap();
    let mut apart = Apart(vec![vec![1.0; N]; 16]);
    let column = N * size_of::<f64>();
    in_pool(4, || {
        let [in_turn, spread] = peak(&mut slices);
        assert!(spread > in_turn + 4 * column, "{in_turn}, {spread} bytes");
        let short = at_most(in_turn, || factor.apply(&mut slices, Threads::All));
        assert_eq!(short, Ok(()), "{in_turn} bytes hold one pack's");
        let [in_turn, spread] = peak(&mut apart);
        assert!(spread < in_turn + column, "{in_turn}, {spread} bytes");
    });
}

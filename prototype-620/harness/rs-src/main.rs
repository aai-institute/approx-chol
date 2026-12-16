//! One case, one Rust arm, one process: harness CASE.bin CASE ARM OUT.jsonl  (ARM: base | none | noop | count).
use std::io::{Read, Write};
use std::time::Instant;

use approx_chol::input::CsrRef;
use approx_chol::{factorize_with, Config, Control, ScalingPolicy, Threads};

const THREADS: usize = 4;

fn rusage() -> (u64, u64) {
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, &mut info as *mut _ as *mut _)
    };
    assert_eq!(rc, 0, "proc_pid_rusage");
    (info.ri_instructions, info.ri_lifetime_max_phys_footprint)
}

struct Phases(Vec<String>);
impl Phases {
    fn time<R>(&mut self, name: &str, f: impl FnOnce() -> R) -> R {
        let (i0, _) = rusage();
        let t = Instant::now();
        let r = f();
        let wall = t.elapsed().as_secs_f64();
        let (i1, peak) = rusage();
        self.0.push(format!(
            "\"{name}\": {{\"wall_s\": {wall}, \"peak_bytes\": {peak}, \"instructions\": {}}}",
            i1 - i0
        ));
        r
    }
}

fn words<T: Copy>(bytes: &[u8], at: &mut usize, n: usize, f: fn(&[u8]) -> T) -> Vec<T> {
    let w = std::mem::size_of::<T>();
    let v = bytes[*at..*at + n * w].chunks_exact(w).map(f).collect();
    *at += n * w;
    v
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (path, case, arm, out) = (&a[1], &a[2], a[3].as_str(), &a[4]);
    let load = {
        let mut l = [0f64; 3];
        unsafe { libc::getloadavg(l.as_mut_ptr(), 3) };
        l[0]
    };
    rayon::ThreadPoolBuilder::new().num_threads(THREADS).build_global().unwrap();
    let mut phases = Phases(Vec::new());
    let (n, ptr, idx, val, b, calls) = phases.time("setup", || {
        let mut bytes = Vec::new();
        std::fs::File::open(path).unwrap().read_to_end(&mut bytes).unwrap();
        let mut at = 0;
        let u8le = |c: &[u8]| u64::from_le_bytes(c.try_into().unwrap());
        let h = words(&bytes, &mut at, 3, u8le);
        let (n, nnz, calls) = (h[0] as usize, h[1] as usize, h[2] as usize);
        let u4le = |c: &[u8]| u32::from_le_bytes(c.try_into().unwrap());
        let f8le = |c: &[u8]| f64::from_le_bytes(c.try_into().unwrap());
        let ptr = words(&bytes, &mut at, n + 1, u4le);
        let idx = words(&bytes, &mut at, nnz, u4le);
        let val = words(&bytes, &mut at, nnz, f8le);
        let b = words(&bytes, &mut at, n, f8le);
        (n, ptr, idx, val, b, calls)
    });
    let input = CsrRef::new(n, &ptr, &idx, &val).unwrap();
    let (config, scaling) = (Config::default(), ScalingPolicy::default());
    #[allow(unused_mut)]
    let mut heard: Vec<(u64, Option<u64>)> = Vec::new();
    let factor = phases.time("factorize", || {
        let mut f = None;
        for _ in 0..calls {
            f = Some(match arm {
                "base" | "none" => factorize_with(input, config, scaling, Control::default()),
                #[cfg(feature = "tally")]
                "noop" => {
                    let bar = approx_chol::factorize_progress(n).on_progress(|_, _| {});
                    factorize_with(input, config, scaling, Control::listening(&bar))
                }
                #[cfg(feature = "tally")]
                "count" => {
                    let seen = std::sync::Mutex::new(Vec::new());
                    let bar = approx_chol::factorize_progress(n)
                        .on_progress(|d, t| seen.lock().unwrap().push((d, t)));
                    let f = factorize_with(input, config, scaling, Control::listening(&bar));
                    heard = seen.into_inner().unwrap();
                    f
                }
                _ => panic!("arm {arm}"),
            }
            .unwrap());
        }
        f.unwrap()
    });
    let mut x = b.clone();
    phases.time("apply", || factor.apply(&mut x[..], Threads::All).unwrap());
    if arm == "count" {
        let total = 2 * n as u64;
        assert!(heard.iter().all(|&(_, t)| t == Some(total)), "total moved");
        assert!(heard.windows(2).all(|w| w[0].0 < w[1].0), "done did not grow");
        assert_eq!(heard.last(), Some(&(total, Some(total))), "did not end at total");
        eprintln!("{case} count: {} calls, last {:?}", heard.len(), heard.last());
    }
    // FNV-1a over the bits of x.
    let sum = x.iter().flat_map(|v| v.to_bits().to_le_bytes()).fold(0xcbf29ce484222325u64, |h, byte| (h ^ byte as u64).wrapping_mul(0x100000001b3));
    let line = format!(
        "{{\"case\": \"{case}\", \"threads\": {THREADS}, \"arm\": \"{arm}\", \"load\": {:.1}, \"phases\": {{{}}}, \"checksum\": \"{sum:016x}\"}}\n",
        load,
        phases.0.join(", ")
    );
    std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap().write_all(line.as_bytes()).unwrap();
}

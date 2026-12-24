//! 사람들이 많이 사는 모양(몰림)을 잰다. 정의는 src/core/popularity.py 의 _shapes 와 같다.
use crate::ticket::*;
use rayon::prelude::*;

/// 특징의 수: 번호 45, 12 이하 7, 이웃 6, 합계 11, 줄 7, 세로 칸 7, 끝수 7, 같은 간격 7, 번호 차이 3
pub const WIDTH: usize = 100;
const STARTS: [usize; 7] = [45, 52, 58, 69, 76, 83, 90];
const GAPS: usize = 97;
/// 5등은 9개에 하나씩 뽑아 센다.
const SKIP: usize = 9;

/// 묶음마다 몇 번째 칸인지 일곱과, 번호 차이가 2, 7, 6이나 8인 쌍의 수
#[inline(always)]
fn shape(n: &[usize; 6], bits: u64) -> ([usize; 7], [usize; 3]) {
    let pairs = |gap: u32| (bits & bits >> gap).count_ones() as usize;
    let sum: usize = n.iter().sum();
    let [paper, ends] = n.iter().fold([0; 2], |all: [u64; 2], &x| [all[0] + PLACES[x][1], all[1] + PLACES[x][2]]);
    let (rows, columns, digits) = (part(paper, 0, 7), part(paper, 7, 7), part(ends, 0, 10));
    let mut left = differences(n, bits) & !1;
    let mut longest = 2;
    // 셋이 같은 간격으로 놓이려면 간격이 22 를 넘을 수 없다
    left &= (1 << 23) - 1;
    while left != 0 {
        longest = longest.max(chain(bits, left.trailing_zeros()));
        left &= left - 1;
    }
    let codes = [
        (bits & 0x1FFE).count_ones() as usize,
        pairs(1),
        (sum.saturating_sub(50) / 20).min(10),
        used(rows),
        most(columns),
        most(digits),
        longest,
    ];
    (codes, [pairs(2), pairs(7), pairs(6) + pairs(8)])
}

fn add(out: &mut [i64], n: &[usize; 6], bits: u64) {
    let (codes, gaps) = shape(n, bits);
    for &x in n {
        out[x - 1] += 1;
    }
    for (start, code) in STARTS.iter().zip(codes) {
        out[start + code] += 1;
    }
    for (total, gap) in out[GAPS..].iter_mut().zip(gaps) {
        *total += gap as i64;
    }
}

/// 회차 하나에서 2~5등으로 당첨되는 조합들의 특징을 더한 값 (4, WIDTH)
fn tiers(numbers: &[usize; 6], bonus: usize) -> Vec<i64> {
    let mut out = vec![0; 4 * WIDTH];
    let mine = pack(numbers);
    let rest: Vec<u64> = (1..=TOP).filter(|n| mine >> n & 1 == 0).map(|n| 1 << n).collect();
    let mut put = |tier: usize, bits: u64| add(&mut out[tier * WIDTH..][..WIDTH], &unpack(bits), bits);
    // 여섯 개에서 맞은 번호를 고르는 차례는 itertools.combinations 와 같다. 5등을 고르게 뽑는 자리가 이 차례로 정해진다.
    for &gone in numbers {
        for &other in &rest {
            put(if other == 1 << bonus { 0 } else { 1 }, mine & !(1 << gone) | other);
        }
    }
    let mut kept = 0;
    for a in 0..6 {
        for b in a + 1..6 {
            let four = mine & !(1 << numbers[a] | 1 << numbers[b]);
            for x in 0..39 {
                for y in x + 1..39 {
                    put(2, four | rest[x] | rest[y]);
                }
            }
            for c in b + 1..6 {
                let three = 1 << numbers[a] | 1 << numbers[b] | 1 << numbers[c];
                let mut wait = kept % SKIP;
                for x in 0..39 {
                    for y in x + 1..39 {
                        let mut z = y + 1 + wait;
                        while z < 39 {
                            put(3, three | rest[x] | rest[y] | rest[z]);
                            z += SKIP;
                        }
                        wait = z - 39;
                    }
                }
                kept += 1;
            }
        }
    }
    out
}

fn run<T: Sync, R: Send>(threads: usize, tasks: &[T], work: impl Fn(&T) -> R + Sync + Send) -> Result<Vec<R>, String> {
    crate::with_threads(threads, || tasks.par_iter().map(work).collect())
}

/// 회차마다 2~5등 조합들의 특징을 더한 값 (회차, 4, WIDTH)
pub fn tier_counts(draws: &[([usize; 6], usize)], threads: usize) -> Result<Vec<i64>, String> {
    Ok(run(threads, draws, |(numbers, bonus)| tiers(numbers, *bonus))?.concat())
}

/// 814만 조합을 사전순으로 block 개씩 끊어 특징을 더한 값 (토막, WIDTH)
pub fn block_counts(block: usize, threads: usize) -> Result<Vec<i64>, String> {
    let mut heads = Vec::new();
    let mut at = 0;
    for a in 1..=40 {
        for b in a + 1..=41 {
            heads.push((a, b, at));
            let left = TOP - b;
            at += left * (left - 1) * (left - 2) * (left - 3) / 24;
        }
    }
    let parts = run(threads, &heads, |&(a, b, start)| {
        let first = start / block;
        let (mut out, mut at) = (Vec::new(), start);
        for c in b + 1..=42 {
            for d in c + 1..=43 {
                for e in d + 1..=44 {
                    for f in e + 1..=45 {
                        let n = [a, b, c, d, e, f];
                        let slot = (at / block - first) * WIDTH;
                        if out.len() <= slot {
                            out.resize(slot + WIDTH, 0);
                        }
                        add(&mut out[slot..slot + WIDTH], &n, pack(&n));
                        at += 1;
                    }
                }
            }
        }
        (first, out)
    })?;
    let mut all = vec![0; at.div_ceil(block) * WIDTH];
    for (first, part) in parts {
        for (total, count) in all[first * WIDTH..].iter_mut().zip(part) {
            *total += count;
        }
    }
    Ok(all)
}

/// 조합마다의 몰림. 더하는 차례가 numpy 코드와 같아 끝자리까지 같다.
pub fn score(rows: &[[usize; 6]], constant: f32, weights: &[f32; WIDTH], floor: f32, threads: usize) -> Result<Vec<f32>, String> {
    let blocks: Vec<&[[usize; 6]]> = rows.chunks(50_000).collect();
    let parts = run(threads, &blocks, |rows| {
        let one = |n: &[usize; 6]| {
            let (codes, gaps) = shape(n, pack(n));
            let score = n.iter().fold(constant, |sum, x| sum + weights[x - 1]);
            let score = STARTS.iter().zip(codes).fold(score, |sum, (start, code)| sum + weights[start + code]);
            weights[GAPS..].iter().zip(gaps).fold(score, |sum, (weight, gap)| sum + weight * gap as f32).max(floor)
        };
        rows.iter().map(one).collect::<Vec<f32>>()
    })?;
    Ok(parts.concat())
}

//! 이미 낸 표들이 아직 덮지 못한 추첨을 가장 많이 새로 덮는 표. 세는 법은 src/core/diversity_selector.py 의 widest 와 같다.
//! 표 하나가 덮는 추첨은 번호가 4개 이상 같은 11,350개다.
use crate::near::{CHOOSE, TOTAL, around, rank};
use crate::ticket::{TOP, pack, unpack};
use rayon::prelude::*;

const FOURS: usize = CHOOSE[TOP][4] as usize;
const FIVES: usize = CHOOSE[TOP][5] as usize;
/// 네 개 묶음, 다섯 개 묶음마다의 수
type Tables = (Vec<i32>, Vec<i32>);

/// 여섯 번호에 든 네 개 묶음 15개와 다섯 개 묶음 6개의 자리
#[inline(always)]
fn groups(n: &[usize; 6]) -> ([usize; 15], [usize; 6]) {
    // 앞에서 0개, 1개, 2개를 뺐을 때 j 번째 번호가 보태는 값을 앞에서부터 더한 것
    let mut sums = [[0; 7]; 3];
    for (skipped, sums) in sums.iter_mut().enumerate() {
        for j in 0..6 {
            sums[j + 1] = sums[j] + if j < skipped { 0 } else { CHOOSE[n[j] - 1][j + 1 - skipped] };
        }
    }
    let [whole, one, two] = sums;
    let (mut four, mut five, mut next) = ([0; 15], [0; 6], 0);
    for a in 0..6 {
        five[a] = (whole[a] + one[6] - one[a + 1]) as usize;
        for b in a + 1..6 {
            four[next] = (whole[a] + one[b] - one[a + 1] + two[6] - two[b + 1]) as usize;
            next += 1;
        }
    }
    (four, five)
}

fn count((four, five): &mut Tables, n: &[usize; 6], step: i32) {
    let (fours, fives) = groups(n);
    fours.iter().for_each(|&place| four[place] += step);
    fives.iter().for_each(|&place| five[place] += step);
}

/// 표시가 mark 인 추첨들을 묶음마다 센다.
fn tally(covered: &[u8], mark: u8) -> Tables {
    let empty = || (vec![0; FOURS], vec![0; FIVES]);
    let starts: Vec<_> = (1..=TOP - 5).flat_map(|a| (a + 1..=TOP - 4).map(move |b| (a, b))).collect();
    let one = |mut tables: Tables, &(a, b): &(usize, usize)| {
        let mut place = rank(pack(&[a, b, b + 1, b + 2, b + 3, b + 4]));
        for c in b + 1..=TOP - 3 {
            for d in c + 1..=TOP - 2 {
                for e in d + 1..=TOP - 1 {
                    for f in e + 1..=TOP {
                        if covered[place] == mark {
                            count(&mut tables, &[a, b, c, d, e, f], 1);
                        }
                        place += 1;
                    }
                }
            }
        }
        tables
    };
    let add = |mut left: Tables, right: Tables| {
        left.0.iter_mut().zip(right.0).for_each(|(x, y)| *x += y);
        left.1.iter_mut().zip(right.1).for_each(|(x, y)| *x += y);
        left
    };
    starts.par_iter().fold(empty, one).reduce(empty, add)
}

/// 아직 덮이지 않은 추첨: 추첨마다의 표시와, 묶음마다 그 묶음을 품은 수
struct Open {
    covered: Vec<u8>,
    tables: Tables,
}

impl Open {
    fn new(issued: &[[usize; 6]]) -> Self {
        let mut covered = vec![0; TOTAL];
        for bits in issued.iter().flat_map(around) {
            covered[rank(bits)] = 1;
        }
        // 덮인 쪽과 안 덮인 쪽 가운데 적은 쪽을 센다.
        let done = covered.iter().filter(|&&mark| mark == 1).count();
        let tables = if done * 2 < TOTAL {
            let (all_four, all_five) = (CHOOSE[TOP - 4][2] as i32, CHOOSE[TOP - 5][1] as i32);
            let (mut four, mut five) = if done == 0 { (vec![0; FOURS], vec![0; FIVES]) } else { tally(&covered, 1) };
            four.iter_mut().for_each(|x| *x = all_four - *x);
            five.iter_mut().for_each(|x| *x = all_five - *x);
            (four, five)
        } else {
            tally(&covered, 0)
        };
        Self { covered, tables }
    }

    /// 이 표가 새로 덮는 추첨의 수. j 개 같은 추첨은 네 개 묶음을 C(j, 4)번, 다섯 개 묶음을 C(j, 5)번 세므로 1번이 되게 맞춘다.
    fn gain(&self, n: &[usize; 6]) -> i32 {
        let (fours, fives) = groups(n);
        let four: i32 = fours.iter().map(|&place| self.tables.0[place]).sum();
        let five: i32 = fives.iter().map(|&place| self.tables.1[place]).sum();
        four - 4 * five + 10 * (self.covered[rank(pack(n))] == 0) as i32
    }

    fn take(&mut self, n: &[usize; 6]) {
        for bits in around(n) {
            let mark = &mut self.covered[rank(bits)];
            if *mark == 0 {
                *mark = 1;
                count(&mut self.tables, &unpack(bits), -1);
            }
        }
    }
}

/// 새로 덮는 추첨의 수를 cost 로 나눈 값이 큰 keep 장 가운데 like 가 가장 큰 표를 하나씩 count 번 고른다.
/// apart 이면 고른 표끼리는 번호가 겹치지 않는다. 그런 표가 더 없을 때만 겹침을 허락한다. 값이 같으면 앞의 것이다.
pub fn widest(
    rows: &[[usize; 6]],
    cost: &[f64],
    like: &[f64],
    issued: &[[usize; 6]],
    count: usize,
    keep: usize,
    apart: bool,
) -> Vec<usize> {
    let bits: Vec<u64> = rows.iter().map(pack).collect();
    let (mut open, mut used, mut chosen) = (Open::new(issued), 0, Vec::new());
    while chosen.len() < count.min(rows.len()) {
        let mut left: Vec<usize> = (0..rows.len()).filter(|&i| apart && bits[i] & used == 0).collect();
        if left.is_empty() {
            left = (0..rows.len()).filter(|i| !chosen.contains(i)).collect();
        }
        let mut best: Vec<_> = left.into_par_iter().map(|i| (open.gain(&rows[i]) as f64 / cost[i], i)).collect();
        if best.len() > keep {
            best.select_nth_unstable_by(keep, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            best.truncate(keep);
        }
        let better = |a: &usize, b: &usize| like[*a].total_cmp(&like[*b]).then(b.cmp(a));
        let Some(pick) = best.into_iter().map(|(_, i)| i).max_by(better) else { break };
        open.take(&rows[pick]);
        used |= bits[pick];
        chosen.push(pick);
    }
    chosen
}

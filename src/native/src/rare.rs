//! 모습마다의 선을 넘는 값이 하나라도 있는 조합을 지운다. 지우는 규칙은 src/core/rare_patterns.py 의 rarest 와 같다.
use crate::near::rank;
use crate::ticket::*;
use rayon::prelude::*;

/// 지난 회차로 정해지는 모습
pub struct Past {
    /// (번호 묶음의 비트, 그 가운데 0~6개가 든 것이 얼마나 흔한가)
    pub sets: Vec<(u64, [f32; 7])>,
    /// 기간마다, 기간 안의 1등과 0~6개까지 같은 것이 얼마나 흔한가
    pub near: Vec<[f32; 7]>,
    /// near::level
    pub level: Vec<u8>,
}

/// 모습마다, 값마다 얼마나 흔한가(그 모습에서 가장 흔한 값이 1). 지우는 값은 0 이다.
pub struct Shares {
    /// 값마다 모습 95가지를 이어 놓는다. 자주 읽는 작은 값이 한데 모여 빠르다.
    table: Vec<[f32; PATTERNS]>,
    past: Past,
    /// 그 간격의 짝이 없는 모습의 (흔한 정도, 간격), 드문 것부터
    lone: Vec<(f32, u32)>,
    /// 칸마다 (8 - 드물어지는 개수). 개수에 더해 8 이 넘으면, 번호를 더 넣어도 드문 모습을 벗어날 수 없다.
    caps: Counts,
}

impl Shares {
    pub fn new(table: Vec<[f32; PATTERNS]>, past: Past) -> Self {
        let mut lone: Vec<_> = (2..TOP).map(|gap| (table[1][STEP + gap], gap as u32)).collect();
        lone.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut caps = [0; 4];
        let mut cap = |word: usize, slot: u32, pattern: usize| {
            let rare = (0..=6).rev().take_while(|&count| table[count][pattern] <= 0.0).count() as u64;
            if rare > 0 {
                let before = caps[word] >> (4 * slot) & 15;
                caps[word] += ((rare + 1).max(before) - before) << (4 * slot); // 드물어지는 개수 = 7 - rare
            }
        };
        COUNTED.iter().for_each(|&(word, slot, pattern)| cap(word, slot, pattern));
        CROWDED.iter().for_each(|&(word, first, size, pattern)| (first..first + size).for_each(|slot| cap(word, slot, pattern)));
        Self { table, past, lone, caps }
    }

    /// 어느 칸에 번호가 너무 많이 들어, 무엇을 더 넣어도 지워지는가
    #[inline(always)]
    fn crowded(&self, counts: &Counts) -> bool {
        counts.iter().zip(&self.caps).fold(0, |all, (count, cap)| all | (count + cap)) & EIGHTS != 0
    }

    /// 생김새 95가지 가운데 가장 드문 것. 지우는 값이 있으면 0
    #[inline(always)]
    fn least(&self, n: &[usize; 6], bits: u64, counts: &Counts) -> f32 {
        let mut least = 1.0f32;
        let paired = each(n, bits, counts, |pattern, value| {
            let share = self.table[value][pattern];
            least = least.min(share);
            share > 0.0
        });
        let Some(paired) = paired else { return 0.0 };
        if let Some((share, _)) = self.lone.iter().find(|(_, gap)| paired >> gap & 1 == 0) {
            least = least.min(*share);
        }
        least
    }

    /// least 에 지난 회차로 정해지는 모습까지 더한 것
    #[inline(always)]
    fn with_past(&self, bits: u64, least: f32) -> f32 {
        let of = |shares: &[f32; 7], count: usize| shares[count.min(6)];
        let sets = self.past.sets.iter().map(|(set, shares)| of(shares, (bits & set).count_ones() as usize));
        let least = sets.fold(least, f32::min);
        if least <= 0.0 || self.past.near.is_empty() {
            return least;
        }
        let level = self.past.level[rank(bits)];
        let near = self.past.near.iter().enumerate().map(|(i, shares)| of(shares, 3 + (level >> (2 * i) & 3) as usize));
        near.fold(least, f32::min)
    }

    fn common(&self, pattern: usize, value: usize) -> bool {
        self.table[value][pattern] > 0.0
    }

    /// 다음 번호 후보 가운데 (앞의 값 + 번호)가 드물지 않은 것의 비트
    fn after(&self, pattern: usize, before: usize) -> u64 {
        (1..=TOP).filter(|n| self.common(pattern, before + n)).fold(0, |bits, n| bits | 1 << n)
    }

    /// 드물지 않은 조합을 사전순으로 찾아 keep 에 넘긴다. 앞 번호만으로 드문 모습이 정해지면 그 밑은 만들지 않는다.
    fn scan<T: Send + Default>(&self, threads: usize, keep: impl Fn(&mut T, [usize; 6], f32) + Sync) -> Result<Vec<T>, String> {
        // 이 간격의 짝이 있으면 몇 개로 이어지든 드물다
        let bad =
            (2..TOP).filter(|&gap| (2..=6).all(|length| !self.common(STEP + gap, length))).fold(0u64, |all, gap| all | 1 << gap);
        // 이웃 간격이 이만큼 되면 드물다
        let wide = (1..TOP).rev().take_while(|&gap| !self.common(MAX_GAP, gap)).last().unwrap_or(TOP);
        let by_sum: Vec<u64> = (0..=TOP * 5).map(|before| self.after(SUM, before)).collect();
        let by_three: Vec<u64> = (0..=TOP * 2).map(|before| self.after(HIGH_THREE, before)).collect();
        let near = |last: usize| ((1u64 << (last + wide).min(TOP + 1)) - 1) & !((2 << last) - 1);
        let heads: Vec<(usize, usize)> = (1..=40).flat_map(|a| (a + 1..=41).map(move |b| (a, b))).collect();
        let work = |&(a, b): &(usize, usize)| {
            let mut out = T::default();
            let ends = (a + 1..=TOP)
                .filter(|f| self.common(RANGE, f - a) && self.common(EDGE_SUM, f + a))
                .fold(0u64, |all, f| all | 1 << f);
            let free_b = !(bad << a);
            if free_b & near(a) & 1 << b == 0 {
                return out;
            }
            let two = place(PLACES[a], b);
            let free_c = free_b & !(bad << b);
            for c in members(free_c & near(b)) {
                let three = place(two, c);
                if !self.common(LOW_THREE, a + b + c) || self.crowded(&three) {
                    continue;
                }
                let free_d = free_c & !(bad << c);
                for d in members(free_d & near(c)) {
                    let four = place(three, d);
                    if !self.common(MIDDLE_SUM, c + d) || self.crowded(&four) {
                        continue;
                    }
                    let free_e = free_d & !(bad << d);
                    for e in members(free_e & near(d)) {
                        let counts = place(four, e);
                        if self.crowded(&counts) {
                            continue;
                        }
                        let five = 1 << a | 1 << b | 1 << c | 1 << d | 1 << e;
                        let last = free_e & !(bad << e) & near(e) & ends & by_sum[a + b + c + d + e] & by_three[d + e];
                        for f in members(last) {
                            let (n, counts) = ([a, b, c, d, e, f], place(counts, f));
                            if self.crowded(&counts) {
                                continue;
                            }
                            let least = self.least(&n, five | 1 << f, &counts);
                            let least = if least > 0.0 { self.with_past(five | 1 << f, least) } else { 0.0 };
                            if least > 0.0 {
                                keep(&mut out, n, least);
                            }
                        }
                    }
                }
            }
            out
        };
        crate::with_threads(threads, || heads.par_iter().map(work).collect())
    }

    /// 남긴 조합(여섯 칸씩)과, 조합마다 가장 드문 모습이 얼마나 흔한가
    pub fn keep(&self, threads: usize) -> Result<(Vec<i8>, Vec<f32>), String> {
        let parts = self.scan(threads, |out: &mut (Vec<i8>, Vec<f32>), n, least| {
            out.0.extend(n.map(|x| x as i8));
            out.1.push(least);
        })?;
        let size = parts.iter().map(|part| part.1.len()).sum();
        let mut out = (Vec::with_capacity(size * 6), Vec::with_capacity(size));
        for (rows, shares) in parts {
            out.0.extend(rows);
            out.1.extend(shares);
        }
        Ok(out)
    }
}

/// 켜진 비트의 자리를 작은 것부터
fn members(mut bits: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let next = bits.trailing_zeros() as usize;
        bits &= bits.wrapping_sub(1);
        (next < 64).then_some(next)
    })
}

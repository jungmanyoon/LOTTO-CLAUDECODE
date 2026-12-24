//! 지난 1등과 번호가 4개, 5개, 6개 같은 조합. 세는 법은 src/core/stage_rules.py 의 _Near 와 같다.
use crate::ticket::{TOP, pack};
use rayon::prelude::*;

pub const TOTAL: usize = 8_145_060;
/// CHOOSE[n][k] = C(n, k)
pub const CHOOSE: [[u32; 7]; TOP + 1] = {
    let (mut out, mut n) = ([[0; 7]; TOP + 1], 0);
    while n <= TOP {
        out[n][0] = 1;
        let mut k = 1;
        while k < 7 && n > 0 {
            out[n][k] = out[n - 1][k - 1] + out[n - 1][k];
            k += 1;
        }
        n += 1;
    }
    out
};
/// 6개, 5개, 4개 같은 조합이 neighbours 에 놓인 자리와, 그 개수
const PLACES: [(std::ops::Range<usize>, u8); 3] = [(0..1, 6), (1..235, 5), (235..11_350, 4)];

/// 여섯 번호(비트)의 사전순 자리(0 부터)
#[inline(always)]
pub fn rank(mut bits: u64) -> usize {
    let mut after = 0;
    for left in (1..=6).rev() {
        after += CHOOSE[TOP - bits.trailing_zeros() as usize][left];
        bits &= bits - 1;
    }
    TOTAL - 1 - after as usize
}

/// 이 조합과 6개, 5개, 4개 같은 조합들(비트). 앞에서부터 1, 234, 11,115 개다.
pub fn around(ticket: &[usize; 6]) -> Vec<u64> {
    let bits = pack(ticket);
    let others: Vec<u64> = (1..=TOP).map(|x| 1 << x).filter(|bit| bits & bit == 0).collect();
    let mut out = Vec::with_capacity(11_350);
    out.push(bits);
    for a in ticket {
        out.extend(others.iter().map(|x| bits ^ 1 << a | x));
    }
    for (i, a) in ticket.iter().enumerate() {
        for b in &ticket[i + 1..] {
            let kept = bits ^ 1 << a ^ 1 << b;
            for (j, x) in others.iter().enumerate() {
                out.extend(others[j + 1..].iter().map(|y| kept | x | y));
            }
        }
    }
    out
}

/// around 의 자리
fn neighbours(ticket: &[usize; 6]) -> Vec<u32> {
    around(ticket).into_iter().map(|bits| rank(bits) as u32).collect()
}

/// 한 기간(최근 width 회, 0 이면 모든 회차)을 회차마다 센다.
/// (그 회차 1등이 기간 안의 1등과 가장 많이 같은 개수. 3 은 3개 이하, 기간 안의 1등과 4개, 5개, 6개 이상 같은 조합의 수)
fn period(near: &[Vec<u32>], width: usize) -> (Vec<i8>, Vec<[i64; 3]>) {
    let mut found = [4, 5, 6].map(|_| vec![0u8; TOTAL]);
    let (mut size, mut values, mut sizes) = ([0; 3], Vec::new(), vec![[0; 3]]);
    for (t, now) in near.iter().enumerate() {
        let own = now[0] as usize;
        values.push(3 + found.iter().filter(|count| count[own] > 0).count() as i8);
        for (range, same) in &PLACES {
            for (k, count) in found.iter_mut().enumerate().take(*same as usize - 3) {
                for &place in &now[range.clone()] {
                    let place = &mut count[place as usize];
                    size[k] += (*place == 0) as i64;
                    *place = place.saturating_add(1); // 모든 회차를 셀 때는 빼지 않으므로 넘쳐도 0 만 아니면 된다
                }
                if width > 0 && t >= width {
                    for &place in &near[t - width][range.clone()] {
                        let place = &mut count[place as usize];
                        *place -= 1;
                        size[k] -= (*place == 0) as i64;
                    }
                }
            }
        }
        sizes.push(size);
    }
    (values, sizes)
}

/// 회차마다, 기간마다의 period. 기간은 255 회까지만 셀 수 있다.
pub fn history(draws: &[[usize; 6]], widths: &[usize]) -> Vec<(Vec<i8>, Vec<[i64; 3]>)> {
    let near: Vec<_> = draws.par_iter().map(neighbours).collect();
    widths.par_iter().map(|&width| period(&near, width)).collect()
}

/// 조합의 자리마다, 기간별로 (기간 안의 1등과 가장 많이 같은 개수 - 3) 을 두 비트씩. 3개 이하는 0 이다.
pub fn level(draws: &[[usize; 6]], widths: &[usize]) -> Vec<u8> {
    let mut out = vec![0; TOTAL];
    let near: Vec<_> = draws.par_iter().map(neighbours).collect();
    for (range, same) in PLACES.into_iter().rev() {
        for (age, near) in near.iter().rev().enumerate() {
            let inside = widths.iter().enumerate().filter(|&(_, &width)| width == 0 || age < width);
            let mask = inside.fold(0u8, |mask, (i, _)| mask | 3 << (2 * i));
            let value = ((same - 3) * 0b0101_0101) & mask;
            for &place in &near[range.clone()] {
                let place = &mut out[place as usize];
                *place = *place & !mask | value;
            }
        }
    }
    out
}

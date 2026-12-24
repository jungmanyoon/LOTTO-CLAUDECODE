//! 조합 하나의 모습 95가지. 정의는 src/core/rare_patterns.py 의 VALUES 와 같고, 차례는 stage_rules.STATIC 과 같다.

pub const TOP: usize = 45;
/// 모습의 수
pub const PATTERNS: usize = 95;
/// 모습 값의 끝. 가장 큰 값은 간격 제곱합의 1,604 다.
pub const SIZE: usize = 1700;

// 모습의 차례
pub const SUM: usize = 0;
const ODD_COUNT: usize = 1;
pub const MAX_GAP: usize = 2;
pub const RANGE: usize = 3;
const STD_X10: usize = 4;
const AC_VALUE: usize = 5;
const PRIME_COUNT: usize = 6;
const DISTINCT_LAST_DIGITS: usize = 7;
const MAX_CONSECUTIVE: usize = 8;
const MAX_SAME_LAST_DIGIT: usize = 9;
const MAX_SECTION: usize = 10;
const DIGIT_SUM: usize = 11;
const LOW_COUNT: usize = 12;
const MAX_MULTIPLE: usize = 13;
const ARITHMETIC: usize = 14;
const GEOMETRIC_TRIPLES: usize = 15;
const MIN_GAP: usize = 16;
const GAP_SQUARES: usize = 17;
const ADJACENT: usize = 18;
const MIRROR: usize = 19;
const SQUARES_COUNT: usize = 20;
const SECTION15: usize = 21;
const SECTIONS_USED: usize = 22;
const END_DIGIT_SUM: usize = 23;
pub const MIDDLE_SUM: usize = 24;
pub const EDGE_SUM: usize = 25;
const MULTIPLE_3: usize = 26;
const MULTIPLE_4: usize = 27;
const MULTIPLE_5: usize = 28;
const MULTIPLE_7: usize = 29;
const RESIDUE3: usize = 30;
const RESIDUE4: usize = 31;
const SECTION_1: usize = 32;
/// 간격 g(2~44)의 모습은 STEP + g 번째다.
pub const STEP: usize = 37 - 2;
const DIGIT_SUM_RANGE: usize = 80;
const OUTLIERS: usize = 81;
const QUADRANT: usize = 82;
const GEOMETRIC: usize = 83;
const PAPER_ROW: usize = 84;
const PAPER_COLUMN: usize = 85;
const PAPER_ROWS: usize = 86;
const PAPER_COLUMNS: usize = 87;
const PAPER_BORDER: usize = 88;
const PARITY_TURNS: usize = 89;
const GAP_KINDS: usize = 90;
const DIGIT_RUN: usize = 91;
pub const LOW_THREE: usize = 92;
pub const HIGH_THREE: usize = 93;
const MIRRORED: usize = 94;

/// 모습의 이름. 파이썬 쪽이 차례가 같은지 확인하는 데 쓴다.
pub fn names() -> Vec<String> {
    let head = "sum odd_count max_gap range std_x10 ac_value prime_count distinct_last_digits max_consecutive max_same_last_digit \
                max_section_occupancy digit_sum low_count max_multiple_count max_arithmetic_length geometric_triples min_gap \
                gap_square_sum adjacent_pairs mirror_pairs square_count section15_max section10_distinct end_digit_sum middle_sum \
                edge_sum multiple_3 multiple_4 multiple_5 multiple_7 residue3_max residue4_max section_1 section_2 section_3 \
                section_4 section_5";
    let tail = "legacy_digit_sum_range legacy_outlier_count legacy_quadrant_max legacy_geometric_max paper_row_max paper_column_max \
                paper_rows paper_columns paper_border parity_turns gap_kinds digit_run low_three_sum high_three_sum mirrored_pairs";
    let steps = (2..TOP).map(|gap| format!("legacy_fixed_step_{gap}"));
    head.split_whitespace().map(String::from).chain(steps).chain(tail.split_whitespace().map(String::from)).collect()
}

/// 조건에 맞는 번호의 비트를 켠 정수
macro_rules! bits {
    ($n:ident => $test:expr) => {{
        let (mut bits, mut $n) = (0u64, 1usize);
        while $n <= TOP {
            if $test {
                bits |= 1 << $n;
            }
            $n += 1;
        }
        bits
    }};
}

const ODD: u64 = bits!(n => n % 2 == 1);
const LOW: u64 = bits!(n => n <= 22);
const PRIME: u64 = 1 << 2
    | 1 << 3
    | 1 << 5
    | 1 << 7
    | 1 << 11
    | 1 << 13
    | 1 << 17
    | 1 << 19
    | 1 << 23
    | 1 << 29
    | 1 << 31
    | 1 << 37
    | 1 << 41
    | 1 << 43;
const SQUARE: u64 = 1 << 1 | 1 << 4 | 1 << 9 | 1 << 16 | 1 << 25 | 1 << 36;
const BORDER: u64 = bits!(n => n <= 7 || n >= 43 || n % 7 <= 1);
const TIMES: [u64; 8] = {
    let (mut out, mut k) = ([0; 8], 3);
    while k < 8 {
        out[k] = bits!(n => n % k == 0);
        k += 1;
    }
    out
};
/// 앞뒤를 뒤집은 짝: 12와 21, 13과 31, 14와 41, 23과 32, 24와 42, 34와 43
const FLIPPED: [u64; 6] =
    [1 << 12 | 1 << 21, 1 << 13 | 1 << 31, 1 << 14 | 1 << 41, 1 << 23 | 1 << 32, 1 << 24 | 1 << 42, 1 << 34 | 1 << 43];

/// 번호가 든 칸을 4비트씩 놓은 정수 넷. 여섯 번호의 것을 더하면 칸마다의 개수가 된다.
/// 첫째: 공 색 5칸, 15개씩 3칸, 네 토막 4칸, 3으로 나눈 나머지 3칸 / 둘째: 용지 줄 7칸, 세로 7칸 / 셋째: 끝수 10칸, 4로 나눈 나머지 4칸
/// 넷째: 홀수, 22 이하, 소수, 제곱수, 3 4 5 7의 배수, 용지 테두리
pub type Counts = [u64; 4];
pub const PLACES: [Counts; TOP + 1] = {
    let kinds = [ODD, LOW, PRIME, SQUARE, TIMES[3], TIMES[4], TIMES[5], TIMES[7], BORDER];
    let (mut out, mut n) = ([[0; 4]; TOP + 1], 1);
    while n <= TOP {
        let quarter = if n > 33 { 3 } else { (n - 1) / 11 };
        out[n] = [
            1 << (4 * ((n - 1) / 10)) | 1 << (4 * (5 + (n - 1) / 15)) | 1 << (4 * (8 + quarter)) | 1 << (4 * (12 + n % 3)),
            1 << (4 * ((n - 1) / 7)) | 1 << (4 * (7 + (n - 1) % 7)),
            1 << (4 * (n % 10)) | 1 << (4 * (10 + n % 4)),
            0,
        ];
        let mut k = 0;
        while k < kinds.len() {
            out[n][3] |= (kinds[k] >> n & 1) << (4 * k);
            k += 1;
        }
        n += 1;
    }
    out
};
/// 번호마다 그보다 큰 배수들
const MULTIPLES: [u64; TOP + 1] = {
    let (mut out, mut a) = ([0; TOP + 1], 1);
    while a <= TOP {
        out[a] = bits!(n => n > a && n % a == 0);
        a += 1;
    }
    out
};
/// 가운데 번호마다, 양옆 두 번호를 곱하면 그 제곱이 되는 짝들
const BESIDE: [[u64; 5]; TOP + 1] = {
    let (mut out, mut b) = ([[0; 5]; TOP + 1], 1);
    while b <= TOP {
        let (mut a, mut k) = (1, 0);
        while a < b {
            if b * b % a == 0 && b * b / a <= TOP {
                out[b][k] = 1 << a | 1 << (b * b / a);
                k += 1;
            }
            a += 1;
        }
        b += 1;
    }
    out
};
/// 끝수의 비트 열 개에서 이어진 가장 긴 길이
const LONGEST: [u8; 1024] = {
    let (mut out, mut digits) = ([0; 1024], 0);
    while digits < 1024 {
        let mut left = digits;
        while left != 0 {
            left &= left >> 1;
            out[digits] += 1;
        }
        digits += 1;
    }
    out
};
/// 6 * 제곱합 - 합의 제곱 (표준편차의 6배의 제곱, 많아야 15,900) 마다 표준편차의 10배를 반올림한 값. 딱 가운데인 때는 없다.
static STD: [u8; 16_000] = {
    let (mut out, mut wide, mut value) = ([0; 16_000], 0, 0u32);
    while wide < 16_000 {
        while 100 * wide as u32 > 9 * (2 * value + 1) * (2 * value + 1) {
            value += 1;
        }
        out[wide] = value as u8;
        wide += 1;
    }
    out
};

/// 칸 묶음: (몇째 정수, 첫 칸, 칸 수, 모습). 그 모습의 값은 가장 많이 든 칸의 개수다.
pub const CROWDED: [(usize, u32, u32, usize); 8] = [
    (0, 0, 5, MAX_SECTION),
    (0, 5, 3, SECTION15),
    (0, 8, 4, QUADRANT),
    (0, 12, 3, RESIDUE3),
    (1, 0, 7, PAPER_ROW),
    (1, 7, 7, PAPER_COLUMN),
    (2, 0, 10, MAX_SAME_LAST_DIGIT),
    (2, 10, 4, RESIDUE4),
];
/// 칸 하나의 개수가 그대로 값인 모습: (몇째 정수, 칸, 모습)
pub const COUNTED: [(usize, u32, usize); 14] = [
    (0, 0, SECTION_1),
    (0, 1, SECTION_1 + 1),
    (0, 2, SECTION_1 + 2),
    (0, 3, SECTION_1 + 3),
    (0, 4, SECTION_1 + 4),
    (3, 0, ODD_COUNT),
    (3, 1, LOW_COUNT),
    (3, 2, PRIME_COUNT),
    (3, 3, SQUARES_COUNT),
    (3, 4, MULTIPLE_3),
    (3, 5, MULTIPLE_4),
    (3, 6, MULTIPLE_5),
    (3, 7, MULTIPLE_7),
    (3, 8, PAPER_BORDER),
];

const ONES: u64 = 0x1111_1111_1111_1111;
pub const EIGHTS: u64 = ONES * 8;

/// first 번째부터 size 개 칸
#[inline(always)]
pub fn part(counts: u64, first: u32, size: u32) -> u64 {
    counts >> (4 * first) & ((1 << (4 * size)) - 1)
}

/// 번호가 가장 많이 든 칸의 개수
#[inline(always)]
pub fn most(counts: u64) -> usize {
    let mut best = 1;
    while (counts + ONES * (7 - best)) & EIGHTS != 0 {
        best += 1;
    }
    best as usize
}

/// 번호가 든 칸의 수
#[inline(always)]
pub fn used(counts: u64) -> usize {
    ((counts + ONES * 7) & EIGHTS).count_ones() as usize
}

/// 같은 간격으로 이어진 가장 긴 개수. 그 간격의 짝이 있을 때만 부른다.
#[inline(always)]
pub fn chain(bits: u64, gap: u32) -> usize {
    let (mut joined, mut length, mut reach) = (bits & bits >> gap, 1, 2 * gap);
    while joined != 0 {
        length += 1;
        if reach >= TOP as u32 {
            break;
        }
        joined &= bits >> reach;
        reach += gap;
    }
    length
}

/// 번호끼리의 차이를 비트로 (0 도 켜진다)
#[inline(always)]
pub fn differences(n: &[usize; 6], bits: u64) -> u64 {
    n[..5].iter().fold(0, |all, &x| all | bits >> x)
}

/// 비트로 적은 조합을 오름차순 번호로
#[inline(always)]
pub fn unpack(mut bits: u64) -> [usize; 6] {
    std::array::from_fn(|_| {
        let n = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        n
    })
}

pub fn pack(n: &[usize; 6]) -> u64 {
    n.iter().fold(0, |bits, &x| bits | 1 << x)
}

/// 칸마다의 개수에 번호 하나를 더한다.
#[inline(always)]
pub fn place(counts: Counts, n: usize) -> Counts {
    std::array::from_fn(|i| counts[i] + PLACES[n][i])
}

/// 여섯 번호(오름차순)의 모습을 (모습, 값) 으로 see 에 차례로 넘긴다. see 가 false 를 돌려주면 멈추고 None 이다.
/// 많이 지우고 빨리 재는 모습부터 넘긴다. 짝이 없는 간격의 모습(값 1)은 넘기지 않고, 짝이 있는 간격들의 비트를 돌려준다.
#[inline(always)]
pub fn each(n: &[usize; 6], bits: u64, counts: &Counts, mut see: impl FnMut(usize, usize) -> bool) -> Option<u64> {
    macro_rules! look {
        ($pattern:expr, $value:expr) => {
            if !see($pattern, $value) {
                return None;
            }
        };
    }
    let sum: usize = n.iter().sum();
    look!(SUM, sum);
    look!(EDGE_SUM, n[0] + n[5]);
    look!(RANGE, n[5] - n[0]);
    look!(LOW_THREE, n[0] + n[1] + n[2]);
    look!(HIGH_THREE, n[3] + n[4] + n[5]);
    look!(MIDDLE_SUM, n[2] + n[3]);

    for (word, slot, pattern) in COUNTED {
        look!(pattern, (counts[word] >> (4 * slot) & 15) as usize);
    }
    let squares: usize = n.iter().map(|x| x * x).sum();
    look!(STD_X10, STD[6 * squares - sum * sum] as usize);
    let gaps: [usize; 5] = std::array::from_fn(|i| n[i + 1] - n[i]);
    look!(GAP_SQUARES, gaps.iter().map(|g| g * g).sum());
    look!(MIN_GAP, gaps.iter().fold(TOP, |a, &b| a.min(b)));
    look!(MAX_GAP, gaps.iter().fold(0, |a, &b| a.max(b)));
    // 가운데 네 번호로 정한 울타리(4배로 재서 정수로)를 벗어난 번호
    let (low, high) = (3 * n[1] + n[2], n[3] + 3 * n[4]);
    let width = high - low;
    look!(OUTLIERS, n.iter().filter(|&&x| 4 * x + width < low || 4 * x > high + width).count());
    let mut run = (bits, 0);
    while run.0 != 0 {
        run = (run.0 & run.0 >> 1, run.1 + 1);
    }
    look!(MAX_CONSECUTIVE, run.1);
    look!(ADJACENT, (bits & bits >> 1).count_ones() as usize);
    let tens: usize = n.iter().map(|x| x / 10).sum();
    look!(DIGIT_SUM, sum - 9 * tens);
    look!(END_DIGIT_SUM, sum - 10 * tens);
    look!(PARITY_TURNS, (0..5).map(|i| (n[i] ^ n[i + 1]) & 1).sum());
    for (word, first, size, pattern) in CROWDED {
        look!(pattern, most(part(counts[word], first, size)));
    }
    // 3, 4, 5, 7의 배수 가운데 가장 많은 것. 6의 배수는 3의 배수보다 많을 수 없다.
    look!(MAX_MULTIPLE, (4..8).fold(0, |a, slot| a.max(counts[3] >> (4 * slot) & 15)) as usize);
    look!(DISTINCT_LAST_DIGITS, used(part(counts[2], 0, 10)));
    let ends = (bits | bits >> 40) as usize;
    let ends = ends | ends >> 20;
    look!(DIGIT_RUN, LONGEST[(ends | ends >> 10) & 1023] as usize);
    look!(SECTIONS_USED, used(part(counts[0], 0, 5)));
    look!(PAPER_ROWS, used(part(counts[1], 0, 7)));
    look!(PAPER_COLUMNS, used(part(counts[1], 7, 7)));
    look!(GAP_KINDS, gaps.iter().fold(0u64, |all, g| all | 1 << g).count_ones() as usize);
    let added = n.iter().map(|x| x / 10 + x % 10);
    let ends = added.fold((usize::MAX, 0), |(a, b), v| (a.min(v), b.max(v)));
    look!(DIGIT_SUM_RANGE, ends.1 - ends.0);
    look!(MIRROR, n.iter().filter(|&&x| x <= 22 && bits >> (46 - x) & 1 == 1).count());
    look!(MIRRORED, FLIPPED.iter().filter(|&&pair| bits & pair == pair).count());

    let apart = differences(n, bits);
    look!(AC_VALUE, apart.count_ones() as usize - 6);
    let (mut left, mut longest) = (apart & !1, 2);
    while left != 0 {
        let gap = left.trailing_zeros();
        left &= left - 1;
        let length = if gap > 22 { 2 } else { chain(bits, gap) }; // 셋이 이어지려면 간격이 22 를 넘을 수 없다
        longest = longest.max(length);
        if gap > 1 {
            look!(STEP + gap as usize, length);
        }
    }
    look!(ARITHMETIC, longest);
    let beside = |&b: &usize| BESIDE[b].iter().filter(|&&pair| pair != 0 && bits & pair == pair).count();
    look!(GEOMETRIC_TRIPLES, n.iter().map(beside).sum());
    let mut powers = 0;
    for &a in &n[..5] {
        let mut left = bits & MULTIPLES[a];
        while left != 0 {
            let b = left.trailing_zeros() as usize;
            left &= left - 1;
            let (mut length, mut next) = (2, b * (b / a));
            while next <= TOP && bits >> next & 1 == 1 {
                length += 1;
                next *= b / a;
            }
            powers = powers.max(length);
        }
    }
    look!(GEOMETRIC, powers);
    Some(apart & !3)
}

/// 모습 95가지의 값
pub fn values(n: &[usize; 6]) -> [i16; PATTERNS] {
    let mut out = [0; PATTERNS];
    out[STEP + 2..DIGIT_SUM_RANGE].fill(1);
    each(n, pack(n), &n.iter().fold([0; 4], |counts, &x| place(counts, x)), |pattern, value| {
        out[pattern] = value as i16;
        true
    });
    out
}

//! numpy 로 오래 걸리던 계산을 옮긴 것. 부르는 쪽은 src/core/fast.py 다. 옮긴 내역은 PORTING.md 에 있다.
#![forbid(unsafe_code)]

mod crowd;
mod near;
mod rare;
mod ticket;
mod wide;

use numpy::ndarray::{Array2, Array3, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn bad(text: impl ToString) -> PyErr {
    PyValueError::new_err(text.to_string())
}

/// 스레드 수를 정해 놓고 일한다.
fn with_threads<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> Result<T, String> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build().map_err(|e| e.to_string())?;
    Ok(pool.install(work))
}

/// (M, 6) 배열을 오름차순 번호 여섯 개씩으로 읽는다. 1~45 의 서로 다른 번호가 아니면 오류다.
fn tickets(rows: ArrayView2<'_, i8>) -> PyResult<Vec<[usize; 6]>> {
    if rows.ncols() != 6 {
        return Err(bad("조합은 (M, 6) 배열이어야 합니다"));
    }
    let read = |row: numpy::ndarray::ArrayView1<'_, i8>| {
        let mut n: [usize; 6] = std::array::from_fn(|i| row[i].max(0) as usize);
        if !n.is_sorted() {
            n.sort_unstable();
        }
        let fine = n[0] >= 1 && n[5] <= ticket::TOP && n.windows(2).all(|pair| pair[0] < pair[1]);
        fine.then_some(n).ok_or_else(|| bad("번호는 1~45 의 서로 다른 여섯 개여야 합니다"))
    };
    rows.rows().into_iter().map(read).collect()
}

/// 모습 95가지의 표. 값마다 모습을 이어 놓는다.
fn by_value(table: ArrayView2<'_, f32>) -> PyResult<Vec<[f32; ticket::PATTERNS]>> {
    if table.dim() != (ticket::PATTERNS, ticket::SIZE) {
        return Err(bad(format!("모습의 표는 ({}, {}) 배열이어야 합니다", ticket::PATTERNS, ticket::SIZE)));
    }
    Ok(table.columns().into_iter().map(|column| std::array::from_fn(|i| column[i])).collect())
}

/// 개수 0~6 마다의 표 size 줄
fn by_count(table: ArrayView2<'_, f32>, size: usize) -> PyResult<Vec<[f32; 7]>> {
    if table.dim() != (size, 7) {
        return Err(bad(format!("개수의 표는 ({size}, 7) 배열이어야 합니다")));
    }
    Ok(table.rows().into_iter().map(|row| std::array::from_fn(|i| row[i])).collect())
}

/// 기간은 넷까지, 저마다 255회까지 셀 수 있다. 0 은 모든 회차다.
fn periods(widths: &[usize]) -> PyResult<()> {
    let fine = widths.len() <= 4 && widths.iter().all(|&width| width <= 255);
    fine.then_some(()).ok_or_else(|| bad("기간은 네 가지까지, 저마다 255회까지여야 합니다"))
}

fn two_d<T: numpy::Element>(py: Python<'_>, width: usize, flat: Vec<T>) -> PyResult<Bound<'_, PyArray2<T>>> {
    Ok(Array2::from_shape_vec((flat.len() / width, width), flat).map_err(bad)?.into_pyarray(py))
}

/// 조합 (K, 6) 과 조합마다의 값 (K,)
type Pool<'py> = (Bound<'py, PyArray2<i8>>, Bound<'py, PyArray1<f32>>);
/// 같은 개수 (R, 기간) 와 조합의 수 (R + 1, 기간, 3)
type Near<'py> = (Bound<'py, PyArray2<i8>>, Bound<'py, PyArray3<i64>>);

#[pymodule]
mod lotto_fast {
    use super::*;

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        m.add("PATTERNS", ticket::names())
    }

    /// 조합마다 모습 95가지의 값 (M, 95) int16
    #[pyfunction]
    fn pattern_values<'py>(py: Python<'py>, combos: PyReadonlyArray2<'py, i8>) -> PyResult<Bound<'py, PyArray2<i16>>> {
        let rows = tickets(combos.as_array())?;
        two_d(py, ticket::PATTERNS, py.detach(|| rows.iter().flat_map(ticket::values).collect()))
    }

    /// 표에서 0 인 값(지우는 값)이 하나도 없는 조합 (K, 6) int8 과, 조합마다 표에서 가장 작은 값 (K,) float32. 사전순이다.
    /// table: 생김새 95가지의 표. sets: 번호 묶음의 비트와 set_table: 묶음마다 든 개수의 표.
    /// draws: 지난 1등. widths: 기간(0 은 모두)과 near_table: 기간 안의 1등과 가장 많이 같은 개수의 표.
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn keep_common<'py>(
        py: Python<'py>,
        table: PyReadonlyArray2<'py, f32>,
        sets: Vec<u64>,
        set_table: PyReadonlyArray2<'py, f32>,
        draws: PyReadonlyArray2<'py, i8>,
        widths: Vec<usize>,
        near_table: PyReadonlyArray2<'py, f32>,
        threads: usize,
    ) -> PyResult<Pool<'py>> {
        periods(&widths)?;
        let (table, draws) = (by_value(table.as_array())?, tickets(draws.as_array())?);
        let set_table = by_count(set_table.as_array(), sets.len())?;
        let near = by_count(near_table.as_array(), widths.len())?;
        let find = || {
            let level = if widths.is_empty() { vec![] } else { with_threads(threads, || near::level(&draws, &widths))? };
            let past = rare::Past { sets: sets.into_iter().zip(set_table).collect(), near, level };
            rare::Shares::new(table, past).keep(threads)
        };
        let (rows, least) = py.detach(find).map_err(bad)?;
        Ok((two_d(py, 6, rows)?, least.into_pyarray(py)))
    }

    /// 회차마다, 기간(0 은 모두)마다: 그 회차 1등이 앞선 1등과 가장 많이 같은 개수 (R, 기간) int8. 3 은 3개 이하다.
    /// 그리고 앞선 1등과 4개, 5개, 6개 이상 같은 조합의 수 (R + 1, 기간, 3) int64. 마지막 줄은 다음 회차의 것이다.
    #[pyfunction]
    fn near_history<'py>(
        py: Python<'py>,
        draws: PyReadonlyArray2<'py, i8>,
        widths: Vec<usize>,
        threads: usize,
    ) -> PyResult<Near<'py>> {
        periods(&widths)?;
        let draws = tickets(draws.as_array())?;
        let found = py.detach(|| with_threads(threads, || near::history(&draws, &widths))).map_err(bad)?;
        let values = Array2::from_shape_fn((draws.len(), widths.len()), |(t, i)| found[i].0[t]);
        let sizes = Array3::from_shape_fn((draws.len() + 1, widths.len(), 3), |(t, i, k)| found[i].1[t][k]);
        Ok((values.into_pyarray(py), sizes.into_pyarray(py)))
    }

    /// 이미 낸 표 issued 가 덮지 못한 추첨을 많이 새로 덮는 표 count 장의 위치. 고르는 법은 wide::widest 에 있다.
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn widest(
        py: Python<'_>,
        rows: PyReadonlyArray2<'_, i8>,
        cost: Vec<f64>,
        like: Vec<f64>,
        issued: PyReadonlyArray2<'_, i8>,
        count: usize,
        keep: usize,
        apart: bool,
        threads: usize,
    ) -> PyResult<Vec<usize>> {
        let (rows, issued) = (tickets(rows.as_array())?, tickets(issued.as_array())?);
        if rows.len() != cost.len() || rows.len() != like.len() || keep == 0 {
            return Err(bad("cost 와 like 는 표마다 하나씩, keep 은 1 이상이어야 합니다"));
        }
        py.detach(|| with_threads(threads, || wide::widest(&rows, &cost, &like, &issued, count, keep, apart))).map_err(bad)
    }

    /// 회차마다 2~5등 조합들의 특징을 더한 값 (회차, 4, 특징) int64
    #[pyfunction]
    fn tier_counts<'py>(
        py: Python<'py>,
        numbers: PyReadonlyArray2<'py, i8>,
        bonus: Vec<usize>,
        threads: usize,
    ) -> PyResult<Bound<'py, PyArray3<i64>>> {
        let rows = tickets(numbers.as_array())?;
        if rows.len() != bonus.len() || rows.iter().zip(&bonus).any(|(n, b)| !(1..=ticket::TOP).contains(b) || n.contains(b)) {
            return Err(bad("보너스는 회차마다 하나씩, 당첨번호와 다른 1~45 여야 합니다"));
        }
        let draws: Vec<_> = rows.into_iter().zip(bonus).collect();
        let flat = py.detach(|| crowd::tier_counts(&draws, threads)).map_err(bad)?;
        Ok(Array3::from_shape_vec((draws.len(), 4, crowd::WIDTH), flat).map_err(bad)?.into_pyarray(py))
    }

    /// 814만 조합을 사전순으로 block 개씩 끊어 특징을 더한 값 (토막, 특징) int64
    #[pyfunction]
    fn block_counts(py: Python<'_>, block: usize, threads: usize) -> PyResult<Bound<'_, PyArray2<i64>>> {
        if block == 0 {
            return Err(bad("토막의 크기는 1 이상이어야 합니다"));
        }
        let flat = py.detach(|| crowd::block_counts(block, threads)).map_err(bad)?;
        two_d(py, crowd::WIDTH, flat)
    }

    /// 조합마다의 몰림 (M,) float32
    #[pyfunction]
    fn crowding<'py>(
        py: Python<'py>,
        combos: PyReadonlyArray2<'py, i8>,
        constant: f32,
        weights: PyReadonlyArray1<'py, f32>,
        floor: f32,
        threads: usize,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let rows = tickets(combos.as_array())?;
        let weights: [f32; crowd::WIDTH] =
            weights.as_array().to_vec().try_into().map_err(|_| bad(format!("계수는 {}개여야 합니다", crowd::WIDTH)))?;
        Ok(py.detach(|| crowd::score(&rows, constant, &weights, floor, threads)).map_err(bad)?.into_pyarray(py))
    }
}

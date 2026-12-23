//! NumPy 边界。输入视图按列复制时先安全初始化，非有限浮点值统一为 NaN。

use ndarray::{Array2, ArrayView2, ShapeBuilder};
use numpy::{PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use std::sync::Arc;

pub(super) fn view_to_fortran_f64(view: ArrayView2<'_, f64>) -> Array2<f64> {
    let (t, n) = view.dim();
    let mut f_arr = Array2::<f64>::zeros((t, n).f());
    if view.t().is_standard_layout() {
        if let (Some(src), Some(dst)) = (
            view.as_slice_memory_order(),
            f_arr.as_slice_memory_order_mut(),
        ) {
            if src.iter().all(|v| v.is_finite() || v.is_nan()) {
                dst.copy_from_slice(src);
            } else {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = if s.is_finite() { s } else { f64::NAN };
                }
            }
            return f_arr;
        }
    }
    for col in 0..n {
        let src_col = view.column(col);
        let mut dst_col = f_arr.column_mut(col);
        for row in 0..t {
            let v = src_col[row];
            dst_col[row] = if v.is_finite() { v } else { f64::NAN };
        }
    }
    f_arr
}

pub(super) fn view_to_fortran_bool(view: ArrayView2<'_, bool>) -> Array2<bool> {
    let (t, n) = view.dim();
    let mut f_arr = Array2::<bool>::from_elem((t, n).f(), false);
    if view.t().is_standard_layout() {
        if let (Some(src), Some(dst)) = (
            view.as_slice_memory_order(),
            f_arr.as_slice_memory_order_mut(),
        ) {
            dst.copy_from_slice(src);
            return f_arr;
        }
    }
    for col in 0..n {
        let src_col = view.column(col);
        let mut dst_col = f_arr.column_mut(col);
        for row in 0..t {
            dst_col[row] = src_col[row];
        }
    }
    f_arr
}

/// 零拷贝持有 `Arc<Array2<f64>>` 的 Python 容器对象，作为 `PyArray2::borrow_from_array_bound` 的生命周期宿主。
#[pyclass(frozen)]
pub struct PyArcMatrix {
    inner: Arc<Array2<f64>>,
}

#[inline]
pub(super) fn arc_matrix_to_pyarray<'py>(
    py: Python<'py>,
    mat_arc: Arc<Array2<f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let owner = Bound::new(py, PyArcMatrix { inner: mat_arc })?;
    // SAFETY: NumPy 将 frozen owner 作为 base 强引用，直至最后一个视图释放。
    // 即使 Engine 销毁或缓存淘汰，owner 的 Arc 仍保有同一块不可变内存，
    // 不会重分配。在任何 Python 调用者可见之前清除 WRITEABLE，不写入数据。
    let py_arr = unsafe {
        PyArray2::borrow_from_array_bound(owner.get().inner.as_ref(), owner.clone().into_any())
    };
    py_arr.readwrite().make_nonwriteable();
    Ok(py_arr)
}

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

#[pyfunction]
fn moving_average(data: Vec<f64>, window: usize) -> PyResult<Vec<f64>> {
    if window == 0 || window > data.len() {
        return Ok(vec![]);
    }
    let mut result = Vec::with_capacity(data.len() - window + 1);
    let mut current_sum: f64 = data[..window].iter().sum();
    result.push(current_sum / window as f64);

    for i in window..data.len() {
        current_sum += data[i] - data[i - window];
        result.push(current_sum / window as f64);
    }
    Ok(result)
}
#[pyfunction]
fn moving_average_np<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    window: usize,
) -> PyResult<Py<PyArray1<f64>>> {
    let slice = data.as_slice()?;
    if window == 0 || window > slice.len() {
        return Ok(Vec::<f64>::new().into_pyarray(py).unbind());
    }
    let inv_window = 1.0 / window as f64;
    let mut result = Vec::with_capacity(slice.len() - window + 1);
    let mut current_sum: f64 = slice[..window].iter().sum();
    result.push(current_sum * inv_window);

    for i in window..slice.len() {
        current_sum += slice[i] - slice[i - window];
        result.push(current_sum * inv_window);
    }
    Ok(result.into_pyarray(py).unbind())
}

#[pymodule]
fn rust_python(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(moving_average_np, m)?)?;
    m.add_function(wrap_pyfunction!(moving_average, m)?)?;
    Ok(())
}

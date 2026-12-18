//! Error conversion helpers from [`ketrs::Error`] to Python exceptions.

use ketrs::Error;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::{PyErr, PyResult};

/// Convert a [`ketrs::Error`] into the appropriate Python exception.
///
/// Runtime / convergence / GPU errors map to `RuntimeError`; all validation
/// and domain errors map to `ValueError`.
pub(crate) fn to_py_err(e: Error) -> PyErr {
    match e {
        Error::Gpu(_) | Error::NotConverged(_) => PyRuntimeError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// Extension trait for converting `Result<T, ketrs::Error>` into `PyResult<T>`.
pub(crate) trait IntoPyResult<T> {
    /// Convert a `ketrs::Error` into a `PyErr` via [`to_py_err`].
    fn py_err(self) -> PyResult<T>;
}

impl<T> IntoPyResult<T> for Result<T, Error> {
    #[inline]
    fn py_err(self) -> PyResult<T> {
        self.map_err(to_py_err)
    }
}

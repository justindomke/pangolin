//! Array-valued deterministic primitives and their reverse derivatives.
use nalgebra::DMatrix;
use pyo3::{exceptions::PyValueError, PyResult};
use statrs::function::gamma::ln_gamma;

pub fn error(message: &str) -> pyo3::PyErr {
    PyValueError::new_err(message.to_owned())
}
pub fn matrix(x: &[f64], rows: usize, cols: usize) -> DMatrix<f64> {
    DMatrix::from_row_slice(rows, cols, x)
}
pub fn flatten(x: &DMatrix<f64>) -> Vec<f64> {
    (0..x.nrows())
        .flat_map(|i| (0..x.ncols()).map(move |j| x[(i, j)]))
        .collect()
}
pub fn cholesky(x: &[f64], n: usize) -> PyResult<DMatrix<f64>> {
    let a = matrix(x, n, n);
    if !a.iter().all(|v| v.is_finite()) || !a.relative_eq(&a.transpose(), 1e-10, 1e-10) {
        return Err(error("Expected a symmetric positive-definite matrix"));
    }
    a.cholesky()
        .map(|c| c.l())
        .ok_or_else(|| error("Expected a positive-definite matrix"))
}
pub fn inverse(x: &DMatrix<f64>) -> PyResult<DMatrix<f64>> {
    x.clone()
        .try_inverse()
        .ok_or_else(|| error("Matrix is singular"))
}
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        x.exp() / (1.0 + x.exp())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Det {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Abs,
    Minimum,
    Maximum,
    Cos,
    Cosh,
    Sin,
    Sinh,
    Tan,
    Tanh,
    Arccos,
    Arcsin,
    Arctan,
    Arccosh,
    Arcsinh,
    Arctanh,
    Exp,
    InvLogit,
    Log,
    Loggamma,
    Logit,
    Step,
    Matmul,
    Inv,
    Cholesky,
    Transpose,
    Identity,
    Diag,
    DiagMatrix,
    Softmax,
    Sum(usize),
    Concatenate(usize),
    Index,
}
impl Det {
    pub(crate) fn is_scalar(self) -> bool {
        !matches!(
            self,
            Self::Matmul
                | Self::Inv
                | Self::Cholesky
                | Self::Transpose
                | Self::Diag
                | Self::DiagMatrix
                | Self::Softmax
                | Self::Sum(_)
                | Self::Concatenate(_)
                | Self::Index
                | Self::Identity
        )
    }
    pub fn parse(name: &str, data: &[f64]) -> Option<Self> {
        use Det::*;
        let axis = || match data {
            [a] if a.is_finite() && *a >= 0.0 && a.fract() == 0.0 => Some(*a as usize),
            _ => None,
        };
        Some(match name {
            "Add" => Add,
            "Sub" => Sub,
            "Mul" => Mul,
            "Div" => Div,
            "Pow" => Pow,
            "Abs" => Abs,
            "Minimum" => Minimum,
            "Maximum" => Maximum,
            "Cos" => Cos,
            "Cosh" => Cosh,
            "Sin" => Sin,
            "Sinh" => Sinh,
            "Tan" => Tan,
            "Tanh" => Tanh,
            "Arccos" => Arccos,
            "Arcsin" => Arcsin,
            "Arctan" => Arctan,
            "Arccosh" => Arccosh,
            "Arcsinh" => Arcsinh,
            "Arctanh" => Arctanh,
            "Exp" => Exp,
            "InvLogit" => InvLogit,
            "Log" => Log,
            "Loggamma" => Loggamma,
            "Logit" => Logit,
            "Step" => Step,
            "Matmul" => Matmul,
            "Inv" => Inv,
            "Cholesky" => Cholesky,
            "Transpose" => Transpose,
            "Identity" => Identity,
            "Diag" => Diag,
            "DiagMatrix" => DiagMatrix,
            "Softmax" => Softmax,
            "Sum" => Sum(axis()?),
            "Concatenate" => Concatenate(axis()?),
            "Index" => Index,
            _ => return None,
        })
    }
    pub fn shape(self, shapes: &[&[usize]]) -> PyResult<Vec<usize>> {
        use Det::*;
        if matches!(self, Index) {
            if shapes.is_empty()
                || shapes.len() != 1 + shapes[0].len()
                || shapes[1..].iter().any(|s| !s.is_empty())
            {
                return Err(error("Index requires one scalar index per dimension"));
            }
            return Ok(vec![]);
        }
        if let Concatenate(axis) = self {
            let first = shapes
                .first()
                .ok_or_else(|| error("Concatenate needs a parent"))?;
            if axis >= first.len()
                || shapes.iter().any(|s| {
                    s.len() != first.len()
                        || s[..axis] != first[..axis]
                        || s[axis + 1..] != first[axis + 1..]
                })
            {
                return Err(error("Invalid Concatenate shapes or axis"));
            }
            let mut out = first.to_vec();
            out[axis] = shapes.iter().map(|s| s[axis]).sum();
            return Ok(out);
        }
        let count = if matches!(
            self,
            Add | Sub | Mul | Div | Pow | Minimum | Maximum | Matmul
        ) {
            2
        } else {
            1
        };
        if shapes.len() != count {
            return Err(error("Wrong number of deterministic parents"));
        }
        let a = shapes[0];
        let out = match self {
            Identity => a.to_vec(),
            Softmax if a.len() == 1 => a.to_vec(),
            Sum(axis) if axis < a.len() => {
                let mut out = a.to_vec();
                out.remove(axis);
                out
            }
            Softmax | Sum(_) => return Err(error("Invalid array shape or axis")),
            Matmul => {
                let b = shapes[1];
                match (a, b) {
                    ([k], [l]) if k == l => vec![],
                    ([m, k], [l]) if k == l => vec![*m],
                    ([k], [l, n]) if k == l => vec![*n],
                    ([m, k], [l, n]) if k == l => vec![*m, *n],
                    _ => return Err(error("Incompatible Matmul shapes")),
                }
            }
            Inv | Cholesky if a.len() == 2 && a[0] == a[1] => a.to_vec(),
            Transpose if a.len() == 2 => vec![a[1], a[0]],
            Diag if a.len() == 2 && a[0] == a[1] => vec![a[0]],
            DiagMatrix if a.len() == 1 => vec![a[0], a[0]],
            Inv | Cholesky | Transpose | Diag | DiagMatrix => {
                return Err(error("Invalid array shape"))
            }
            _ if shapes.iter().all(|s| s.is_empty()) => vec![],
            _ => return Err(error("Scalar primitive requires scalar parents")),
        };
        Ok(out)
    }
    pub fn eval(self, p: &[&[f64]], shapes: &[&[usize]]) -> PyResult<Vec<f64>> {
        use Det::*;
        let a = p[0];
        let result = match self {
            Identity => a.to_vec(),
            Softmax => {
                let max = a.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut out: Vec<f64> = a.iter().map(|x| (x - max).exp()).collect();
                let total: f64 = out.iter().sum();
                for x in &mut out {
                    *x /= total;
                }
                out
            }
            Sum(axis) => {
                let outer: usize = shapes[0][..axis].iter().product();
                let inner: usize = shapes[0][axis + 1..].iter().product();
                let width = shapes[0][axis];
                let mut out = vec![0.0; outer * inner];
                for i in 0..outer {
                    for k in 0..width {
                        for j in 0..inner {
                            out[i * inner + j] += a[(i * width + k) * inner + j];
                        }
                    }
                }
                out
            }
            Concatenate(axis) => {
                let outer: usize = shapes[0][..axis].iter().product();
                let inner: usize = shapes[0][axis + 1..].iter().product();
                let mut out = Vec::with_capacity(p.iter().map(|v| v.len()).sum());
                for i in 0..outer {
                    for (v, shape) in p.iter().zip(shapes) {
                        let block = shape[axis] * inner;
                        out.extend_from_slice(&v[i * block..(i + 1) * block]);
                    }
                }
                out
            }
            Index => vec![a[index_offset(p, shapes[0])?]],
            Matmul => {
                let s = shapes[0];
                let t = shapes[1];
                let (m, k) = if s.len() == 1 {
                    (1, s[0])
                } else {
                    (s[0], s[1])
                };
                let n = if t.len() == 1 { 1 } else { t[1] };
                flatten(&(matrix(a, m, k) * matrix(p[1], k, n)))
            }
            Inv => flatten(&inverse(&matrix(a, shapes[0][0], shapes[0][1]))?),
            Cholesky => flatten(&cholesky(a, shapes[0][0])?),
            Transpose => flatten(&matrix(a, shapes[0][0], shapes[0][1]).transpose()),
            Diag => (0..shapes[0][0]).map(|i| a[i * shapes[0][0] + i]).collect(),
            DiagMatrix => {
                let n = a.len();
                let mut out = vec![0.0; n * n];
                for i in 0..n {
                    out[i * n + i] = a[i];
                }
                out
            }
            _ => {
                let x = a[0];
                let y = if p.len() > 1 { p[1][0] } else { 0.0 };
                vec![self.scalar(x, y)]
            }
        };
        if result.iter().any(|x| !x.is_finite()) {
            return Err(error("Non-finite deterministic value"));
        }
        Ok(result)
    }
    pub(crate) fn scalar(self, x: f64, y: f64) -> f64 {
        use Det::*;
        match self {
            Add => x + y,
            Sub => x - y,
            Mul => x * y,
            Div => x / y,
            Pow => x.powf(y),
            Abs => x.abs(),
            Minimum => x.min(y),
            Maximum => x.max(y),
            Cos => x.cos(),
            Cosh => x.cosh(),
            Sin => x.sin(),
            Sinh => x.sinh(),
            Tan => x.tan(),
            Tanh => x.tanh(),
            Arccos => x.acos(),
            Arcsin => x.asin(),
            Arctan => x.atan(),
            Arccosh => x.acosh(),
            Arcsinh => x.asinh(),
            Arctanh => x.atanh(),
            Exp => x.exp(),
            InvLogit => sigmoid(x),
            Log => x.ln(),
            Loggamma => ln_gamma(x),
            Logit => x.ln() - (-x).ln_1p(),
            Step => {
                if x == 0.0 {
                    0.5
                } else if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            _ => unreachable!(),
        }
    }
}

pub(crate) fn index_offset(p: &[&[f64]], shape: &[usize]) -> PyResult<usize> {
    let mut offset = 0;
    for (&size, index) in shape.iter().zip(&p[1..]) {
        let x = index[0];
        if !x.is_finite() || x.fract() != 0.0 || x < -(size as f64) || x >= size as f64 {
            return Err(error("Index out of bounds or non-integer"));
        }
        let i = if x < 0.0 {
            (x + size as f64) as usize
        } else {
            x as usize
        };
        offset = offset * size + i;
    }
    Ok(offset)
}

/// Polygamma on positive arguments, using a scaled Hurwitz-zeta expansion.
/// Scaling the sum avoids separately overflowing the factorial at high orders.
pub(crate) fn polygamma(order: usize, mut x: f64) -> PyResult<f64> {
    if !x.is_finite() || x <= 0.0 {
        return Err(error("Polygamma requires a positive finite argument"));
    }
    if order == 0 {
        return Ok(statrs::function::gamma::digamma(x));
    }
    let original = x;
    let s = order as f64 + 1.0;
    let mut sum = 0.0;
    while x < 16.0 + 2.0 * order as f64 {
        sum += (original / x).powf(s);
        x += 1.0;
    }
    let mut tail = x / (s - 1.0) + 0.5;
    let coefficients = [
        1.0 / 12.0,
        -1.0 / 720.0,
        1.0 / 30240.0,
        -1.0 / 1209600.0,
        1.0 / 47900160.0,
        -691.0 / 1307674368000.0,
    ];
    let mut rising = s;
    for (k, c) in coefficients.iter().enumerate() {
        if k > 0 {
            rising *= (s + 2.0 * k as f64 - 1.0) * (s + 2.0 * k as f64);
        }
        tail += c * rising * x.powf(-2.0 * k as f64 - 1.0);
    }
    sum += (original / x).powf(s) * tail;
    let magnitude = (ln_gamma(order as f64 + 1.0) - s * original.ln() + sum.ln()).exp();
    if !magnitude.is_finite() {
        return Err(error("Polygamma result is not finite"));
    }
    Ok(if order % 2 == 1 {
        magnitude
    } else {
        -magnitude
    })
}

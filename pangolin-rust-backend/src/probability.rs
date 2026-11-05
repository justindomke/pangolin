//! Scalar CDF/quantile rules and normalized truncation of reusable programs.
use crate::distributions::Dist;
use crate::evaluator::Evaluator;
use crate::tensor::error;
use pyo3::PyResult;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Open01};
use statrs::distribution::{ContinuousCDF, Normal};

pub fn probability(d: Dist, quantile: bool, p: &[&[f64]]) -> PyResult<f64> {
    d.validate(&p[1..])?;
    let x = p[0][0];
    if x.is_nan() || (quantile && !(0.0..=1.0).contains(&x)) {
        return Err(error("Invalid probability argument"));
    }
    if !quantile {
        let value = crate::cdf::value(d, p)?;
        if !value.is_finite() {
            return Err(error("Non-finite CDF value"));
        }
        return Ok(value.clamp(0.0, 1.0));
    }
    let value = match d {
        Dist::Normal => {
            let normal = Normal::new(0.0, 1.0).unwrap();
            if quantile {
                p[1][0] + p[2][0] * normal.inverse_cdf(x)
            } else {
                normal.cdf((x - p[1][0]) / p[2][0])
            }
        }
        Dist::Uniform => {
            let lo = p[1][0];
            let hi = p[2][0];
            if quantile {
                lo + x * (hi - lo)
            } else {
                ((x - lo) / (hi - lo)).clamp(0.0, 1.0)
            }
        }
        Dist::Exponential => {
            let rate = p[1][0];
            if quantile {
                -(-x).ln_1p() / rate
            } else if x <= 0.0 {
                0.0
            } else {
                -(-rate * x).exp_m1()
            }
        }
        _ => return Err(error("Unsupported CDF/quantile primitive")),
    };
    Ok(value)
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    Sample,
    LogProb,
    Cdf,
    Quantile,
}
#[derive(Clone)]
pub(crate) struct Truncation {
    pub(crate) cdf: usize,
    pub(crate) base: usize,
    pub(crate) lower: bool,
    pub(crate) upper: bool,
    pub(crate) mode: Mode,
}
impl Truncation {
    pub(crate) fn new(mode: &str, data: &[f64], programs: usize) -> PyResult<Self> {
        if data.len() != 4
            || data[..2]
                .iter()
                .any(|&i| i < 0.0 || i.fract() != 0.0 || i as usize >= programs)
            || data[2..].iter().any(|&i| i != 0.0 && i != 1.0)
        {
            return Err(error("Invalid truncation program"));
        }
        Ok(Self {
            cdf: data[0] as usize,
            base: data[1] as usize,
            lower: data[2] == 1.0,
            upper: data[3] == 1.0,
            mode: match mode {
                "sample" => Mode::Sample,
                "log_prob" => Mode::LogProb,
                "cdf" => Mode::Cdf,
                "quantile" => Mode::Quantile,
                _ => return Err(error("Invalid truncation mode")),
            },
        })
    }
    pub(crate) fn validate(&self, shapes: &[&[usize]], programs: &[Evaluator]) -> PyResult<()> {
        let prefix = usize::from(self.mode != Mode::Sample)
            + usize::from(self.lower)
            + usize::from(self.upper);
        if shapes.len() < prefix || shapes[..prefix].iter().any(|s| !s.is_empty()) {
            return Err(error("Truncation needs scalar bounds and query"));
        }
        let mut expected = vec![&[][..]];
        expected.extend_from_slice(&shapes[prefix..]);
        for i in [self.cdf, self.base] {
            if programs[i].input_shapes() != expected || !programs[i].output_shape().is_empty() {
                return Err(error("Truncation program shape mismatch"));
            }
        }
        Ok(())
    }
    pub(crate) fn evaluate(
        &self,
        p: &[&[f64]],
        programs: &mut [Evaluator],
        rng: Option<&mut StdRng>,
    ) -> PyResult<f64> {
        let query = usize::from(self.mode != Mode::Sample);
        let count = usize::from(self.lower) + usize::from(self.upper);
        let prefix = query + count;
        let params: Vec<Vec<f64>> = p[prefix..].iter().map(|v| v.to_vec()).collect();
        let lo = if self.lower {
            p[query][0]
        } else {
            f64::NEG_INFINITY
        };
        let hi = if self.upper {
            p[query + usize::from(self.lower)][0]
        } else {
            f64::INFINITY
        };
        if self.lower && !lo.is_finite() || self.upper && !hi.is_finite() || lo >= hi {
            return Err(error("Truncation bounds must be finite and ordered"));
        }
        let a = if self.lower {
            evaluate(&mut programs[self.cdf], lo, &params)?
        } else {
            0.0
        };
        let b = if self.upper {
            evaluate(&mut programs[self.cdf], hi, &params)?
        } else {
            1.0
        };
        if self.lower && !(a > 0.0 && a < 1.0) || self.upper && !(b > 0.0 && b < 1.0) {
            return Err(error("Truncation bounds must be strictly interior"));
        }
        let mass = b - a;
        if !(mass > 0.0 && mass.is_finite()) {
            return Err(error("Truncation interval has no representable mass"));
        }
        let x = if self.mode == Mode::Sample {
            Open01.sample(rng.ok_or_else(|| error("Sampling requires a random key"))?)
        } else {
            p[0][0]
        };
        if matches!(self.mode, Mode::Sample | Mode::Quantile) {
            if !(0.0..=1.0).contains(&x) {
                return Err(error("Quantile probability must lie in [0,1]"));
            }
            return evaluate(&mut programs[self.base], a + x * mass, &params);
        }
        // A transformed base's inverse is evaluated only inside the truncation interval.
        if x < lo || x > hi || self.mode == Mode::Cdf && (x == lo || x == hi) {
            return Ok(if self.mode == Mode::LogProb {
                f64::NEG_INFINITY
            } else if x <= lo {
                0.0
            } else {
                1.0
            });
        }
        let raw = evaluate(&mut programs[self.base], x, &params)?;
        Ok(if self.mode == Mode::LogProb {
            raw - mass.ln()
        } else {
            (raw - a) / mass
        })
    }
}
fn evaluate(program: &mut Evaluator, x: f64, params: &[Vec<f64>]) -> PyResult<f64> {
    let inputs = std::iter::once(vec![x])
        .chain(params.iter().cloned())
        .collect::<Vec<_>>();
    Ok(program.run(&inputs, None)?[0])
}

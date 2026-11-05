//! Primitive samplers, densities, and derivatives. Parameters follow Pangolin's IR.
use crate::tensor::{cholesky, error, flatten, inverse, matrix, sigmoid};
use nalgebra::{DMatrix, DVector};
use pyo3::PyResult;
use rand::{rngs::StdRng, Rng};
use rand_distr::{self as rd, Distribution};
use statrs::function::gamma::ln_gamma;
const LOG_2PI: f64 = 1.8378770664093453;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dist {
    Normal,
    NormalPrec,
    Lognormal,
    Cauchy,
    Bernoulli,
    BernoulliLogit,
    Beta,
    Binomial,
    Categorical,
    Uniform,
    BetaBinomial,
    Exponential,
    Gamma,
    Poisson,
    StudentT,
    Dirichlet,
    Multinomial,
    MultiNormal,
    Wishart,
}
impl Dist {
    pub fn parse(name: &str) -> Option<Self> {
        use Dist::*;
        Some(match name {
            "Normal" => Normal,
            "NormalPrec" => NormalPrec,
            "Lognormal" => Lognormal,
            "Cauchy" => Cauchy,
            "Bernoulli" => Bernoulli,
            "BernoulliLogit" => BernoulliLogit,
            "Beta" => Beta,
            "Binomial" => Binomial,
            "Categorical" => Categorical,
            "Uniform" => Uniform,
            "BetaBinomial" => BetaBinomial,
            "Exponential" => Exponential,
            "Gamma" => Gamma,
            "Poisson" => Poisson,
            "StudentT" => StudentT,
            "Dirichlet" => Dirichlet,
            "Multinomial" => Multinomial,
            "MultiNormal" => MultiNormal,
            "Wishart" => Wishart,
            _ => return None,
        })
    }
    pub fn shape(self, s: &[&[usize]]) -> PyResult<Vec<usize>> {
        use Dist::*;
        let arity = match self {
            Bernoulli | BernoulliLogit | Categorical | Exponential | Poisson | Dirichlet => 1,
            BetaBinomial | StudentT => 3,
            _ => 2,
        };
        if s.len() != arity {
            return Err(error("Wrong number of distribution parameters"));
        }
        let shape = match self {
            Categorical if s[0].len() == 1 && s[0][0] > 0 => vec![],
            Dirichlet if s[0].len() == 1 && s[0][0] > 0 => s[0].to_vec(),
            Multinomial if s[0].is_empty() && s[1].len() == 1 && s[1][0] > 0 => s[1].to_vec(),
            MultiNormal if s[0].len() == 1 && s[0][0] > 0 && s[1] == [s[0][0], s[0][0]] => {
                s[0].to_vec()
            }
            Wishart if s[0].is_empty() && s[1].len() == 2 && s[1][0] > 0 && s[1][0] == s[1][1] => {
                s[1].to_vec()
            }
            Categorical | Dirichlet | Multinomial | MultiNormal | Wishart => {
                return Err(error("Invalid distribution shapes"))
            }
            _ if s.iter().all(|x| x.is_empty()) => vec![],
            _ => return Err(error("Scalar distribution requires scalar parameters")),
        };
        Ok(shape)
    }
    // Return the checked matrix factor too, so evaluation need not factor it again.
    pub fn validate(self, p: &[&[f64]]) -> PyResult<Option<DMatrix<f64>>> {
        use Dist::*;
        if p.iter().any(|a| a.iter().any(|x| !x.is_finite())) {
            return Err(error("Distribution parameters must be finite"));
        }
        let positive = |i: usize| p[i].iter().all(|&x| x > 0.0);
        let probability = |i: usize| p[i][0] >= 0.0 && p[i][0] <= 1.0;
        let count =
            |i: usize| p[i][0] >= 0.0 && p[i][0].fract() == 0.0 && p[i][0] < u64::MAX as f64;
        let simplex = |i: usize| {
            p[i].iter().all(|&x| x >= 0.0) && (p[i].iter().sum::<f64>() - 1.0).abs() < 1e-6
        };
        let mut factor = None;
        let valid = match self {
            Normal | NormalPrec | Lognormal | Cauchy => positive(1),
            Bernoulli => probability(0),
            BernoulliLogit => true,
            Beta | Gamma => positive(0) && positive(1),
            Binomial => count(0) && probability(1),
            Categorical => simplex(0),
            Uniform => p[1][0] > p[0][0],
            BetaBinomial => count(0) && positive(1) && positive(2),
            Exponential | Poisson => positive(0),
            StudentT => positive(0) && positive(2),
            Dirichlet => positive(0),
            Multinomial => count(0) && simplex(1),
            MultiNormal => {
                factor = Some(cholesky(p[1], p[0].len())?);
                true
            }
            Wishart => {
                let n = (p[1].len() as f64).sqrt() as usize;
                factor = Some(cholesky(p[1], n)?);
                p[0][0] > n as f64 - 1.0
            }
        };
        if valid {
            Ok(factor)
        } else {
            Err(error(
                "Invalid distribution parameters (scale, rate, probability, or count)",
            ))
        }
    }
    pub fn sample(self, p: &[&[f64]], rng: &mut StdRng) -> PyResult<Vec<f64>> {
        use Dist::*;
        let factor = self.validate(p)?;
        // Constructors are fallible even after validation; propagate errors rather than panic.
        macro_rules! draw {
            ($d:expr) => {
                $d.map_err(|e| error(&e.to_string()))?.sample(rng)
            };
        }
        let a = p[0][0];
        Ok(match self {
            Normal => vec![draw!(rd::Normal::new(a, p[1][0]))],
            NormalPrec => vec![draw!(rd::Normal::new(a, 1.0 / p[1][0].sqrt()))],
            Lognormal => vec![draw!(rd::LogNormal::new(a, p[1][0]))],
            Cauchy => vec![draw!(rd::Cauchy::new(a, p[1][0]))],
            Bernoulli => vec![if rng.random::<f64>() < a { 1.0 } else { 0.0 }],
            BernoulliLogit => vec![if rng.random::<f64>() < sigmoid(a) {
                1.0
            } else {
                0.0
            }],
            Beta => vec![draw!(rd::Beta::new(a, p[1][0]))],
            Binomial => vec![draw!(rd::Binomial::new(a as u64, p[1][0])) as f64],
            Categorical => vec![categorical(p[0], rng) as f64],
            Uniform => vec![a + (p[1][0] - a) * rng.random::<f64>()],
            BetaBinomial => {
                let prob = draw!(rd::Beta::new(p[1][0], p[2][0]));
                vec![draw!(rd::Binomial::new(a as u64, prob)) as f64]
            }
            Exponential => vec![draw!(rd::Exp::new(a))],
            Gamma => vec![draw!(rd::Gamma::new(a, 1.0 / p[1][0]))],
            Poisson => vec![draw!(rd::Poisson::new(a))],
            StudentT => vec![p[1][0] + p[2][0] * draw!(rd::StudentT::new(a))],
            Dirichlet => {
                let mut out = Vec::with_capacity(p[0].len());
                for &alpha in p[0] {
                    out.push(draw!(rd::Gamma::new(alpha, 1.0)));
                }
                let total = out.iter().sum::<f64>();
                for x in &mut out {
                    *x /= total;
                }
                out
            }
            Multinomial => {
                let mut out = vec![0.0; p[1].len()];
                for _ in 0..a as u64 {
                    out[categorical(p[1], rng)] += 1.0;
                }
                out
            }
            MultiNormal => {
                let n = p[0].len();
                let l = factor.unwrap();
                let z = DVector::from_iterator(n, (0..n).map(|_| rng.sample(rd::StandardNormal)));
                (l * z + DVector::from_column_slice(p[0]))
                    .as_slice()
                    .to_vec()
            }
            Wishart => {
                let n = (p[1].len() as f64).sqrt() as usize;
                let l = factor.unwrap();
                let mut b = DMatrix::zeros(n, n);
                for i in 0..n {
                    b[(i, i)] = draw!(rd::ChiSquared::new(a - i as f64)).sqrt();
                    for j in 0..i {
                        b[(i, j)] = rng.sample(rd::StandardNormal);
                    }
                }
                let factor = l * b;
                flatten(&(&factor * factor.transpose()))
            }
        })
    }
    /// Evaluate a density; derivative programs are constructed separately.
    pub fn log_prob(self, x: &[f64], p: &[&[f64]]) -> PyResult<f64> {
        use Dist::*;
        let factor = self.validate(p)?;
        if x.iter().any(|v| v.is_nan()) {
            return Err(error("Values must be finite"));
        }
        let outside = || Ok(f64::NEG_INFINITY);
        match self {
            Categorical => {
                if !integer(x[0]) || x[0] >= p[0].len() as f64 {
                    return outside();
                }
                Ok(p[0][x[0] as usize].ln())
            }
            Dirichlet => {
                if x.iter().any(|&v| v <= 0.0) || (x.iter().sum::<f64>() - 1.0).abs() > 1e-6 {
                    return outside();
                }
                Ok(ln_gamma(p[0].iter().sum())
                    + x.iter()
                        .zip(p[0])
                        .map(|(&x, &a)| (a - 1.0) * x.ln() - ln_gamma(a))
                        .sum::<f64>())
            }
            Multinomial => {
                if x.iter().any(|&v| !integer(v)) || (x.iter().sum::<f64>() - p[0][0]).abs() > 1e-8
                {
                    return outside();
                }
                Ok(ln_gamma(p[0][0] + 1.0)
                    + x.iter()
                        .zip(p[1])
                        .map(|(&x, &prob)| xlogy(x, prob) - ln_gamma(x + 1.0))
                        .sum::<f64>())
            }
            MultiNormal => {
                let n = x.len();
                let l = factor.unwrap();
                let delta = DVector::from_iterator(n, x.iter().zip(p[0]).map(|(x, m)| x - m));
                let standardized = l
                    .solve_lower_triangular(&delta)
                    .ok_or_else(|| error("Singular covariance factor"))?;
                Ok(-0.5 * (n as f64 * LOG_2PI + standardized.norm_squared())
                    - l.diagonal().iter().map(|x| x.ln()).sum::<f64>())
            }
            Wishart => {
                let n = (x.len() as f64).sqrt() as usize;
                let Ok(lx) = cholesky(x, n) else {
                    return outside();
                };
                let ls = factor.unwrap();
                let df = p[0][0];
                let d = n as f64;
                let logx = 2.0 * lx.diagonal().iter().map(|x| x.ln()).sum::<f64>();
                let logs = 2.0 * ls.diagonal().iter().map(|x| x.ln()).sum::<f64>();
                let precision = inverse(&matrix(p[1], n, n))?;
                let multigamma = d * (d - 1.0) * std::f64::consts::PI.ln() / 4.0
                    + (0..n).map(|j| ln_gamma((df - j as f64) / 2.0)).sum::<f64>();
                Ok(0.5
                    * ((df - d - 1.0) * logx
                        - (&precision * matrix(x, n, n)).trace()
                        - df * (d * 2.0_f64.ln() + logs))
                    - multigamma)
            }
            _ => {
                let y = x[0];
                let a = p[0][0];
                let b = if p.len() > 1 { p[1][0] } else { 0.0 };
                let c = if p.len() > 2 { p[2][0] } else { 0.0 };
                let valid = match self {
                    Bernoulli | BernoulliLogit => y == 0.0 || y == 1.0,
                    Binomial | BetaBinomial => integer(y) && y <= a,
                    Poisson => integer(y),
                    Beta => y >= 0.0 && y <= 1.0,
                    Lognormal => y > 0.0,
                    Exponential | Gamma => y >= 0.0,
                    Uniform => y >= a && y <= b,
                    _ => y.is_finite(),
                };
                if !valid {
                    return outside();
                }
                Ok(match self {
                    Normal => normal(y, a, b),
                    NormalPrec => normal(y, a, 1.0 / b.sqrt()),
                    Lognormal => normal(y.ln(), a, b) - y.ln(),
                    Cauchy => -std::f64::consts::PI.ln() - b.ln() - ((y - a) / b).powi(2).ln_1p(),
                    Bernoulli => xlogy(y, a) + xlogy(1.0 - y, 1.0 - a),
                    BernoulliLogit => {
                        if y == 1.0 {
                            -softplus(-a)
                        } else {
                            -softplus(a)
                        }
                    }
                    Beta => xlogy(a - 1.0, y) + xlogy(b - 1.0, 1.0 - y) - logbeta(a, b),
                    Binomial => {
                        ln_gamma(a + 1.0) - ln_gamma(y + 1.0) - ln_gamma(a - y + 1.0)
                            + xlogy(y, b)
                            + xlogy(a - y, 1.0 - b)
                    }
                    Uniform => -(b - a).ln(),
                    BetaBinomial => {
                        ln_gamma(a + 1.0) - ln_gamma(y + 1.0) - ln_gamma(a - y + 1.0)
                            + logbeta(y + b, a - y + c)
                            - logbeta(b, c)
                    }
                    Exponential => a.ln() - a * y,
                    Gamma => a * b.ln() - ln_gamma(a) + xlogy(a - 1.0, y) - b * y,
                    Poisson => xlogy(y, a) - a - ln_gamma(y + 1.0),
                    StudentT => {
                        ln_gamma((a + 1.0) / 2.0)
                            - ln_gamma(a / 2.0)
                            - 0.5 * (a * std::f64::consts::PI).ln()
                            - c.ln()
                            - 0.5 * (a + 1.0) * (((y - b) / c).powi(2) / a).ln_1p()
                    }
                    _ => unreachable!(),
                })
            }
        }
    }
}

fn integer(x: f64) -> bool {
    x.is_finite() && x >= 0.0 && x.fract() == 0.0
}
fn categorical(p: &[f64], rng: &mut StdRng) -> usize {
    let mut u = rng.random::<f64>() * p.iter().sum::<f64>();
    for (i, v) in p.iter().enumerate() {
        u -= v;
        if u < 0.0 {
            return i;
        }
    }
    p.len() - 1
}

fn normal(y: f64, m: f64, s: f64) -> f64 {
    -0.5 * ((y - m) / s).powi(2) - s.ln() - 0.5 * LOG_2PI
}
fn logbeta(a: f64, b: f64) -> f64 {
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}
fn xlogy(a: f64, b: f64) -> f64 {
    if a == 0.0 && b == 0.0 {
        0.0
    } else {
        a * b.ln()
    }
}
fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

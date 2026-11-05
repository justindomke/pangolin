//! Scalar CDFs and parameter derivatives of incomplete beta/gamma functions.
use crate::distributions::Dist;
use crate::tensor::{error, polygamma, sigmoid};
use pyo3::PyResult;
use statrs::distribution::{
    Beta, Binomial, Cauchy, ContinuousCDF, DiscreteCDF, LogNormal, Normal, Poisson, StudentsT,
};
use statrs::function::gamma::ln_gamma;
use std::rc::Rc;

pub(crate) fn value(d: Dist, p: &[&[f64]]) -> PyResult<f64> {
    let x = p[0][0];
    let a = p[1][0];
    let b = p.get(2).map_or(0.0, |v| v[0]);
    macro_rules! cdf {
        ($dist:expr) => {
            $dist.map_err(|e| error(&e.to_string()))?.cdf(x)
        };
    }
    Ok(match d {
        Dist::Normal => cdf!(Normal::new(a, b)),
        Dist::NormalPrec => cdf!(Normal::new(a, 1.0 / b.sqrt())),
        Dist::Lognormal => cdf!(LogNormal::new(a, b)),
        Dist::Cauchy => cdf!(Cauchy::new(a, b)),
        Dist::Beta => cdf!(Beta::new(a, b)),
        // statrs rounds sufficiently small positive gamma arguments to zero.
        // The convergent series retains those small, nonzero lower tails.
        Dist::Gamma => derivative(d, p, &[0, 0, 0])?,
        Dist::StudentT => cdf!(StudentsT::new(b, p[3][0], a)),
        Dist::Uniform => ((x - a) / (b - a)).clamp(0.0, 1.0),
        Dist::Exponential => {
            if x <= 0.0 {
                0.0
            } else {
                -(-a * x).exp_m1()
            }
        }
        Dist::Bernoulli | Dist::BernoulliLogit => {
            if x < 0.0 {
                0.0
            } else if x < 1.0 {
                if d == Dist::BernoulliLogit {
                    sigmoid(-a)
                } else {
                    1.0 - a
                }
            } else {
                1.0
            }
        }
        Dist::Binomial => {
            if x < 0.0 {
                0.0
            } else if x >= a {
                1.0
            } else {
                Binomial::new(b, a as u64)
                    .map_err(|e| error(&e.to_string()))?
                    .cdf(x.floor() as u64)
            }
        }
        Dist::Poisson => {
            if x < 0.0 {
                0.0
            } else if x == f64::INFINITY {
                1.0
            } else {
                Poisson::new(a)
                    .map_err(|e| error(&e.to_string()))?
                    .cdf(x.floor() as u64)
            }
        }
        Dist::Categorical => {
            if x < 0.0 {
                0.0
            } else if x >= (p[1].len() - 1) as f64 {
                1.0
            } else {
                p[1][..=x.floor() as usize].iter().sum()
            }
        }
        Dist::BetaBinomial => derivative(d, p, &[0, 0, 0, 0])?,
        _ => {
            return Err(error(
                "Joint CDF is unsupported for this multivariate distribution",
            ))
        }
    })
}

// A small multivariate Taylor polynomial is used only inside special-function
// kernels. Coefficients include factorial denominators. Differentiating the
// convergent numerical series gives mixed derivatives without finite differences.
struct Grid {
    orders: Vec<usize>,
    degree: usize,
    products: Vec<(usize, usize, usize)>,
}
#[derive(Clone)]
struct Taylor {
    grid: Rc<Grid>,
    c: Vec<f64>,
}
impl Grid {
    fn new(orders: &[usize]) -> Rc<Self> {
        let size: usize = orders.iter().map(|v| v + 1).product();
        let indices: Vec<Vec<usize>> = (0..size)
            .map(|mut i| {
                orders
                    .iter()
                    .map(|n| {
                        let v = i % (n + 1);
                        i /= n + 1;
                        v
                    })
                    .collect()
            })
            .collect();
        let mut products = Vec::new();
        for (i, a) in indices.iter().enumerate() {
            for (j, b) in indices.iter().enumerate() {
                if a.iter().zip(b).zip(orders).all(|((a, b), n)| a + b <= *n) {
                    let mut stride = 1;
                    let mut out = 0;
                    for ((a, b), n) in a.iter().zip(b).zip(orders) {
                        out += (a + b) * stride;
                        stride *= n + 1;
                    }
                    products.push((out, i, j));
                }
            }
        }
        Rc::new(Self {
            orders: orders.to_vec(),
            degree: orders.iter().sum(),
            products,
        })
    }
    fn constant(self: &Rc<Self>, value: f64) -> Taylor {
        let mut c = vec![0.0; self.orders.iter().map(|n| n + 1).product()];
        c[0] = value;
        Taylor {
            grid: self.clone(),
            c,
        }
    }
}
impl Taylor {
    fn constant(&self, v: f64) -> Self {
        self.grid.constant(v)
    }
    fn scale(&self, v: f64) -> Self {
        Self {
            grid: self.grid.clone(),
            c: self.c.iter().map(|x| x * v).collect(),
        }
    }
    fn add(&self, b: &Self) -> Self {
        Self {
            grid: self.grid.clone(),
            c: self.c.iter().zip(&b.c).map(|(a, b)| a + b).collect(),
        }
    }
    fn sub(&self, b: &Self) -> Self {
        self.add(&b.scale(-1.0))
    }
    fn mul(&self, b: &Self) -> Self {
        let mut result = self.constant(0.0);
        for &(out, i, j) in &self.grid.products {
            result.c[out] += self.c[i] * b.c[j];
        }
        result
    }
    fn compose(&self, coefficients: &[f64]) -> Self {
        let mut u = self.clone();
        u.c[0] = 0.0;
        let mut result = self.constant(*coefficients.last().unwrap());
        for &c in coefficients[..coefficients.len() - 1].iter().rev() {
            result = result.mul(&u).add(&self.constant(c));
        }
        result
    }
    fn div(&self, b: &Self) -> Self {
        let mut c = vec![1.0 / b.c[0]];
        for k in 1..=self.grid.degree {
            c.push(-c[k - 1] / b.c[0]);
        }
        self.mul(&b.compose(&c))
    }
    fn ln(&self) -> Self {
        let mut c = vec![self.c[0].ln()];
        let mut power = 1.0;
        for k in 1..=self.grid.degree {
            power /= self.c[0];
            c.push(if k % 2 == 1 {
                power / k as f64
            } else {
                -power / k as f64
            });
        }
        self.compose(&c)
    }
    fn exp(&self) -> Self {
        let mut c = vec![self.c[0].exp()];
        for k in 1..=self.grid.degree {
            c.push(c[k - 1] / k as f64);
        }
        self.compose(&c)
    }
    fn powi(&self, mut n: u64) -> Self {
        let mut result = self.constant(1.0);
        let mut power = self.clone();
        while n > 0 {
            if n % 2 == 1 {
                result = result.mul(&power);
            }
            n /= 2;
            if n > 0 {
                power = power.mul(&power);
            }
        }
        result
    }
    fn lgamma(&self) -> PyResult<Self> {
        let mut c = vec![ln_gamma(self.c[0])];
        let mut factorial = 1.0;
        for k in 1..=self.grid.degree {
            factorial *= k as f64;
            c.push(polygamma(k - 1, self.c[0])? / factorial);
        }
        Ok(self.compose(&c))
    }
    fn converged(&self, previous: &Self) -> bool {
        self.c
            .iter()
            .zip(&previous.c)
            .all(|(a, b)| (a - b).abs() <= 2e-14 * (1.0 + a.abs()))
    }
    fn nonzero(self) -> Self {
        if self.c[0].abs() < 1e-200 {
            self.constant(1e-200)
        } else {
            self
        }
    }
}

fn beta_fraction(a: &Taylor, b: &Taylor, x: &Taylor) -> PyResult<Taylor> {
    let one = a.constant(1.0);
    let qab = a.add(b);
    let qap = a.add(&one);
    let qam = a.sub(&one);
    let mut c = one.clone();
    let mut d = one.sub(&qab.mul(x).div(&qap)).nonzero();
    d = one.div(&d);
    let mut h = d.clone();
    for m in 1..=10000 {
        let old = h.clone();
        let m = m as f64;
        let aa = b.sub(&a.constant(m)).mul(x).scale(m).div(
            &qam.add(&a.constant(2.0 * m))
                .mul(&a.add(&a.constant(2.0 * m))),
        );
        d = one.add(&aa.mul(&d)).nonzero();
        c = one.add(&aa.div(&c)).nonzero();
        d = one.div(&d);
        h = h.mul(&d).mul(&c);
        let aa = a
            .add(&a.constant(m))
            .mul(&qab.add(&a.constant(m)))
            .mul(x)
            .scale(-1.0)
            .div(
                &a.add(&a.constant(2.0 * m))
                    .mul(&qap.add(&a.constant(2.0 * m))),
            );
        d = one.add(&aa.mul(&d)).nonzero();
        c = one.add(&aa.div(&c)).nonzero();
        d = one.div(&d);
        h = h.mul(&d).mul(&c);
        if h.converged(&old) {
            return Ok(h);
        }
    }
    Err(error("Incomplete beta derivatives did not converge"))
}
fn beta_cdf(x: &Taylor, a: &Taylor, b: &Taylor) -> PyResult<Taylor> {
    let one = x.constant(1.0);
    if x.c[0] <= 0.0 {
        return Ok(x.constant(0.0));
    }
    if x.c[0] >= 1.0 {
        return Ok(one);
    }
    let log = a
        .add(b)
        .lgamma()?
        .sub(&a.lgamma()?)
        .sub(&b.lgamma()?)
        .add(&a.mul(&x.ln()))
        .add(&b.mul(&one.sub(x).ln()));
    let factor = log.exp();
    if x.c[0] < (a.c[0] + 1.0) / (a.c[0] + b.c[0] + 2.0) {
        Ok(factor.mul(&beta_fraction(a, b, x)?).div(a))
    } else {
        Ok(one.sub(&factor.mul(&beta_fraction(b, a, &one.sub(x))?).div(b)))
    }
}
fn gamma_cdf(x: &Taylor, a: &Taylor) -> PyResult<Taylor> {
    let one = x.constant(1.0);
    if x.c[0] <= 0.0 {
        return Ok(x.constant(0.0));
    }
    if !x.c[0].is_finite() {
        return Ok(one);
    }
    let factor = a.mul(&x.ln()).sub(x).sub(&a.lgamma()?).exp();
    if x.c[0] < a.c[0] + 1.0 {
        let mut term = one.div(a);
        let mut sum = term.clone();
        for k in 1..=10000 {
            let old = sum.clone();
            term = term.mul(x).div(&a.add(&x.constant(k as f64)));
            sum = sum.add(&term);
            if sum.converged(&old) {
                return Ok(factor.mul(&sum));
            }
        }
    } else {
        let mut b = x.add(&one).sub(a);
        let mut c = x.constant(1e200);
        let mut d = one.div(&b.clone().nonzero());
        let mut h = d.clone();
        for k in 1..=10000 {
            let old = h.clone();
            let an = a.sub(&x.constant(k as f64)).scale(k as f64);
            b = b.add(&x.constant(2.0));
            d = an.mul(&d).add(&b).nonzero();
            c = b.add(&an.div(&c)).nonzero();
            d = one.div(&d);
            h = h.mul(&d).mul(&c);
            if h.converged(&old) {
                return Ok(one.sub(&factor.mul(&h)));
            }
        }
    }
    Err(error("Incomplete gamma derivatives did not converge"))
}
fn student_cdf(x: &Taylor, df: &Taylor, location: &Taylor, scale: &Taylor) -> PyResult<Taylor> {
    let one = x.constant(1.0);
    let z = x.sub(location).div(scale);
    let ratio = z.mul(&z).div(df);
    if ratio.c[0] < 0.5 {
        // Integrate the binomial series for the density. This form is smooth at z=0.
        let exponent = df.add(&one).scale(0.5);
        let norm = exponent
            .lgamma()?
            .sub(&df.scale(0.5).lgamma()?)
            .sub(&df.scale(std::f64::consts::PI).ln().scale(0.5))
            .exp();
        let mut term = one.clone();
        let mut sum = term.clone();
        for k in 1..=10000 {
            let old = sum.clone();
            term = term
                .mul(&exponent.add(&x.constant((k - 1) as f64)))
                .mul(&ratio)
                .scale(-1.0 / k as f64);
            sum = sum.add(&term.scale(1.0 / (2 * k + 1) as f64));
            if sum.converged(&old) {
                return Ok(x.constant(0.5).add(&z.mul(&norm).mul(&sum)));
            }
        }
        return Err(error("StudentT CDF derivatives did not converge"));
    }
    let v = df.div(&df.add(&z.mul(&z)));
    let tail = beta_cdf(&v, &df.scale(0.5), &x.constant(0.5))?.scale(0.5);
    Ok(if z.c[0] < 0.0 { tail } else { one.sub(&tail) })
}
fn beta_binomial(x: f64, n: f64, a: &Taylor, b: &Taylor) -> PyResult<Taylor> {
    if x < 0.0 {
        return Ok(a.constant(0.0));
    }
    if x >= n {
        return Ok(a.constant(1.0));
    }
    let k = x.floor() as u64;
    let n = n as u64;
    let lower = k < n - k;
    let count = if lower { k } else { n - k - 1 };
    let (a, b) = if lower { (a, b) } else { (b, a) };
    let mut log_mass = b
        .add(&b.constant(n as f64))
        .lgamma()?
        .add(&a.add(b).lgamma()?)
        .sub(&b.lgamma()?)
        .sub(&a.add(b).add(&b.constant(n as f64)).lgamma()?);
    let mut log_sum = log_mass.clone();
    for j in 0..count {
        log_mass = log_mass
            .add(&a.add(&a.constant(j as f64)).ln())
            .sub(&b.add(&b.constant((n - j - 1) as f64)).ln())
            .add(&a.constant(((n - j) as f64 / (j + 1) as f64).ln()));
        let pivot = log_sum.c[0].max(log_mass.c[0]);
        let p = a.constant(pivot);
        log_sum = log_sum
            .sub(&p)
            .exp()
            .add(&log_mass.sub(&p).exp())
            .ln()
            .add(&p);
    }
    let sum = log_sum.exp();
    Ok(if lower {
        sum
    } else {
        a.constant(1.0).sub(&sum)
    })
}

/// Evaluate a mixed CDF partial. Orders refer to [value, distribution parameters...].
pub(crate) fn derivative(d: Dist, p: &[&[f64]], orders: &[usize]) -> PyResult<f64> {
    d.validate(&p[1..])?;
    if orders.len() != p.len() {
        return Err(error("Incorrect CDF derivative signature"));
    }
    let grid = Grid::new(orders);
    let mut stride = 1;
    let mut variables = Vec::new();
    for (i, &n) in orders.iter().enumerate() {
        let mut v = grid.constant(p[i][0]);
        if n > 0 {
            v.c[stride] = 1.0;
        }
        stride *= n + 1;
        variables.push(v);
    }
    let v = &variables;
    let result = match d {
        Dist::Beta => beta_cdf(&v[0], &v[1], &v[2])?,
        Dist::Gamma => gamma_cdf(&v[0].mul(&v[2]), &v[1])?,
        Dist::StudentT => {
            if !v[0].c[0].is_finite() {
                v[0].constant(if v[0].c[0] < 0.0 { 0.0 } else { 1.0 })
            } else {
                student_cdf(&v[0], &v[1], &v[2], &v[3])?
            }
        }
        Dist::BetaBinomial => {
            if orders[0] > 0 || orders[1] > 0 {
                return Ok(0.0);
            }
            beta_binomial(v[0].c[0], v[1].c[0], &v[2], &v[3])?
        }
        Dist::Binomial => {
            if orders[0] > 0 || orders[1] > 0 {
                return Ok(0.0);
            }
            let x = v[0].c[0];
            let n = v[1].c[0];
            let prob = &v[2];
            if x < 0.0 {
                return Ok(0.0);
            }
            if x >= n {
                return Ok(0.0);
            }
            let one = prob.constant(1.0);
            if prob.c[0] > 0.0 && prob.c[0] < 1.0 {
                beta_cdf(
                    &one.sub(prob),
                    &prob.constant(n - x.floor()),
                    &prob.constant(x.floor() + 1.0),
                )?
            } else {
                let upper = prob.c[0] == 1.0;
                let r = if upper { one.sub(prob) } else { prob.clone() };
                let k = if upper {
                    n as u64 - x.floor() as u64 - 1
                } else {
                    x.floor() as u64
                };
                let mut sum = prob.constant(0.0);
                let mut choose = 1.0;
                for j in 0..=k.min(grid.degree as u64) {
                    sum = sum.add(&r.powi(j).mul(&one.sub(&r).powi(n as u64 - j)).scale(choose));
                    choose *= (n - j as f64) / (j + 1) as f64;
                }
                if upper {
                    one.sub(&sum)
                } else {
                    sum
                }
            }
        }
        Dist::Poisson => {
            if orders[0] > 0 || v[0].c[0] < 0.0 || !v[0].c[0].is_finite() {
                return Ok(0.0);
            }
            let one = v[0].constant(1.0);
            one.sub(&gamma_cdf(&v[1], &v[0].constant(v[0].c[0].floor() + 1.0))?)
        }
        _ => return Err(error("Unsupported special-function CDF derivative")),
    };
    let mut answer = *result.c.last().unwrap();
    for &order in orders {
        for k in 2..=order {
            answer *= k as f64;
        }
    }
    if !answer.is_finite() {
        return Err(error("Non-finite CDF derivative"));
    }
    Ok(answer)
}

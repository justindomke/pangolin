//! Rules that emit differentiable native programs for primitive operations.
use super::{vjp_program, Builder};
use crate::distributions::Dist;
use crate::evaluator::{Instruction, Op};
use crate::tensor::{error, Det};
use pyo3::PyResult;

impl Builder {
    pub(super) fn density_formula(&mut self, d: Dist, p: &[usize]) -> PyResult<usize> {
        let x = p[0];
        let a = p[1];
        let one = self.constant(1.0);
        let two = self.constant(2.0);
        let half = self.constant(0.5);
        let log2pi = self.constant((2.0 * std::f64::consts::PI).ln());
        let result = match d {
            Dist::Normal | Dist::NormalPrec | Dist::Lognormal => {
                let b = p[2];
                let value = if matches!(d, Dist::Lognormal) {
                    e!(self, Log, x)
                } else {
                    x
                };
                let r = e!(self, Sub, value, a);
                let (quadratic, log_variance) = if matches!(d, Dist::NormalPrec) {
                    let log = e!(self, Log, b);
                    let negative = self.neg(log)?;
                    (e!(self, Mul, e!(self, Mul, r, r), b), negative)
                } else {
                    let z = e!(self, Div, r, b);
                    (e!(self, Mul, z, z), e!(self, Mul, two, e!(self, Log, b)))
                };
                let sum = e!(self, Add, log2pi, e!(self, Add, quadratic, log_variance));
                let negative_half = self.constant(-0.5);
                let normal = e!(self, Mul, negative_half, sum);
                if matches!(d, Dist::Lognormal) {
                    e!(self, Sub, normal, value)
                } else {
                    normal
                }
            }
            Dist::Cauchy => {
                let z = e!(self, Div, e!(self, Sub, x, a), p[2]);
                let pi = self.constant(std::f64::consts::PI);
                let log = e!(
                    self,
                    Add,
                    e!(self, Log, e!(self, Mul, pi, p[2])),
                    e!(self, Log, e!(self, Add, one, e!(self, Mul, z, z)))
                );
                self.neg(log)?
            }
            Dist::Bernoulli | Dist::Binomial => {
                let (n, prob) = if matches!(d, Dist::Bernoulli) {
                    (one, a)
                } else {
                    (a, p[2])
                };
                let likelihood = e!(
                    self,
                    Add,
                    e!(self, Mul, x, e!(self, Log, prob)),
                    e!(
                        self,
                        Mul,
                        e!(self, Sub, n, x),
                        e!(self, Log, e!(self, Sub, one, prob))
                    )
                );
                if matches!(d, Dist::Bernoulli) {
                    likelihood
                } else {
                    let choose = e!(
                        self,
                        Sub,
                        e!(
                            self,
                            Sub,
                            e!(self, Loggamma, e!(self, Add, n, one)),
                            e!(self, Loggamma, e!(self, Add, x, one))
                        ),
                        e!(self, Loggamma, e!(self, Add, e!(self, Sub, n, x), one))
                    );
                    e!(self, Add, choose, likelihood)
                }
            }
            Dist::BernoulliLogit => {
                let softplus = self.add(Op::Softplus, vec![a], vec![], vec![]);
                e!(self, Sub, e!(self, Mul, x, a), softplus)
            }
            Dist::Uniform => {
                let log = e!(self, Log, e!(self, Sub, p[2], a));
                self.neg(log)?
            }
            Dist::Exponential => e!(self, Sub, e!(self, Log, a), e!(self, Mul, a, x)),
            Dist::Gamma => e!(
                self,
                Sub,
                e!(
                    self,
                    Add,
                    e!(
                        self,
                        Sub,
                        e!(self, Mul, a, e!(self, Log, p[2])),
                        e!(self, Loggamma, a)
                    ),
                    e!(self, Mul, e!(self, Sub, a, one), e!(self, Log, x))
                ),
                e!(self, Mul, p[2], x)
            ),
            Dist::Poisson => e!(
                self,
                Sub,
                e!(self, Sub, e!(self, Mul, x, e!(self, Log, a)), a),
                e!(self, Loggamma, e!(self, Add, x, one))
            ),
            Dist::Beta => {
                let b = p[2];
                let norm = e!(
                    self,
                    Sub,
                    e!(
                        self,
                        Sub,
                        e!(self, Loggamma, e!(self, Add, a, b)),
                        e!(self, Loggamma, a)
                    ),
                    e!(self, Loggamma, b)
                );
                e!(
                    self,
                    Add,
                    norm,
                    e!(
                        self,
                        Add,
                        e!(self, Mul, e!(self, Sub, a, one), e!(self, Log, x)),
                        e!(
                            self,
                            Mul,
                            e!(self, Sub, b, one),
                            e!(self, Log, e!(self, Sub, one, x))
                        )
                    )
                )
            }
            Dist::BetaBinomial => {
                let alpha = p[2];
                let beta = p[3];
                let remaining = e!(self, Sub, a, x);
                let choose = e!(
                    self,
                    Sub,
                    e!(
                        self,
                        Sub,
                        e!(self, Loggamma, e!(self, Add, a, one)),
                        e!(self, Loggamma, e!(self, Add, x, one))
                    ),
                    e!(self, Loggamma, e!(self, Add, remaining, one))
                );
                let prior = e!(
                    self,
                    Sub,
                    e!(
                        self,
                        Add,
                        e!(self, Loggamma, alpha),
                        e!(self, Loggamma, beta)
                    ),
                    e!(self, Loggamma, e!(self, Add, alpha, beta))
                );
                let posterior = e!(
                    self,
                    Sub,
                    e!(
                        self,
                        Add,
                        e!(self, Loggamma, e!(self, Add, x, alpha)),
                        e!(self, Loggamma, e!(self, Add, remaining, beta))
                    ),
                    e!(self, Loggamma, e!(self, Add, a, e!(self, Add, alpha, beta)))
                );
                e!(self, Add, choose, e!(self, Sub, posterior, prior))
            }
            Dist::StudentT => {
                let z = e!(self, Div, e!(self, Sub, x, p[2]), p[3]);
                let pi = self.constant(std::f64::consts::PI);
                let exponent = e!(self, Mul, half, e!(self, Add, a, one));
                let norm = e!(
                    self,
                    Sub,
                    e!(self, Loggamma, exponent),
                    e!(self, Loggamma, e!(self, Mul, half, a))
                );
                let norm = e!(
                    self,
                    Sub,
                    norm,
                    e!(
                        self,
                        Add,
                        e!(self, Mul, half, e!(self, Log, e!(self, Mul, a, pi))),
                        e!(self, Log, p[3])
                    )
                );
                e!(
                    self,
                    Sub,
                    norm,
                    e!(
                        self,
                        Mul,
                        exponent,
                        e!(
                            self,
                            Log,
                            e!(self, Add, one, e!(self, Div, e!(self, Mul, z, z), a))
                        )
                    )
                )
            }
            Dist::Categorical => e!(self, Log, e!(self, Index, a, x)),
            Dist::Dirichlet => {
                let sum = self.sum_all(a);
                let lgamma = e!(self, Loggamma, a);
                let sum_lgamma = self.sum_all(lgamma);
                let terms = e!(self, Mul, e!(self, Sub, a, one), e!(self, Log, x));
                let sum_terms = self.sum_all(terms);
                e!(
                    self,
                    Add,
                    e!(self, Sub, e!(self, Loggamma, sum), sum_lgamma),
                    sum_terms
                )
            }
            Dist::Multinomial => {
                let lgamma = e!(self, Loggamma, e!(self, Add, x, one));
                let sum_lgamma = self.sum_all(lgamma);
                let terms = e!(self, Mul, x, e!(self, Log, p[2]));
                let sum_terms = self.sum_all(terms);
                e!(
                    self,
                    Add,
                    e!(
                        self,
                        Sub,
                        e!(self, Loggamma, e!(self, Add, a, one)),
                        sum_lgamma
                    ),
                    sum_terms
                )
            }
            Dist::MultiNormal => {
                let r = e!(self, Sub, x, a);
                let inverse = e!(self, Inv, p[2]);
                let score = e!(self, Matmul, inverse, r);
                let quadratic = e!(self, Matmul, r, score);
                let dim = self.constant(self.values[x].len() as f64);
                let logdet = self.add(Op::LogDet, vec![p[2]], vec![], vec![]);
                let sum = e!(
                    self,
                    Add,
                    e!(self, Add, e!(self, Mul, dim, log2pi), logdet),
                    quadratic
                );
                let negative_half = self.constant(-0.5);
                e!(self, Mul, negative_half, sum)
            }
            Dist::Wishart => {
                let n = self.instructions[x].shape[0];
                let dim = self.constant(n as f64);
                let logx = self.add(Op::LogDet, vec![x], vec![], vec![]);
                let logs = self.add(Op::LogDet, vec![p[2]], vec![], vec![]);
                let inverse = e!(self, Inv, p[2]);
                let product = e!(self, Matmul, inverse, x);
                let diagonal = e!(self, Diag, product);
                let trace = self.sum_all(diagonal);
                let logtwo = self.constant(2.0_f64.ln());
                let logpi = self.constant(std::f64::consts::PI.ln());
                let factor = self.constant((n * (n - 1)) as f64 / 4.0);
                let mut multigamma = e!(self, Mul, factor, logpi);
                for j in 0..n {
                    let j = self.constant(j as f64);
                    let term = e!(self, Loggamma, e!(self, Mul, half, e!(self, Sub, a, j)));
                    multigamma = e!(self, Add, multigamma, term);
                }
                let coefficient = e!(self, Sub, e!(self, Sub, a, dim), one);
                e!(
                    self,
                    Sub,
                    e!(
                        self,
                        Mul,
                        half,
                        e!(
                            self,
                            Sub,
                            e!(self, Sub, e!(self, Mul, coefficient, logx), trace),
                            e!(
                                self,
                                Mul,
                                a,
                                e!(self, Add, e!(self, Mul, dim, logtwo), logs)
                            )
                        )
                    ),
                    multigamma
                )
            }
        };
        Ok(result)
    }
    pub(super) fn scalar_partial(
        &mut self,
        instruction: &Instruction,
        output: usize,
        argnum: usize,
    ) -> PyResult<usize> {
        let p = &instruction.parents;
        let x = p[0];
        let one = self.constant(1.0);
        let op = match instruction.op {
            Op::Elementwise(d) => Op::Det(d),
            ref op => op.clone(),
        };
        match op {
            Op::Det(Det::Add | Det::Identity) => Ok(one),
            Op::Det(Det::Sub) => Ok(if argnum == 0 {
                one
            } else {
                self.constant(-1.0)
            }),
            Op::Det(Det::Mul) => Ok(p[1 - argnum]),
            Op::Det(Det::Div) => {
                if argnum == 0 {
                    self.det(Det::Div, &[one, p[1]])
                } else {
                    let ratio = self.det(Det::Div, &[output, p[1]])?;
                    self.neg(ratio)
                }
            }
            Op::Det(Det::Pow) => {
                if argnum == 0 {
                    let power = self.det(Det::Sub, &[p[1], one])?;
                    let value = self.det(Det::Pow, &[x, power])?;
                    self.det(Det::Mul, &[p[1], value])
                } else {
                    let log = self.det(Det::Log, &[x])?;
                    self.det(Det::Mul, &[output, log])
                }
            }
            Op::Det(Det::Exp) => Ok(output),
            Op::Det(Det::Log) => self.det(Det::Div, &[one, x]),
            Op::Det(Det::Sin) => self.det(Det::Cos, &[x]),
            Op::Det(Det::Cos) => {
                let a = e!(self, Sin, x);
                self.neg(a)
            }
            Op::Det(Det::Sinh) => self.det(Det::Cosh, &[x]),
            Op::Det(Det::Cosh) => self.det(Det::Sinh, &[x]),
            Op::Det(Det::Tan) => Ok(e!(self, Add, one, e!(self, Mul, output, output))),
            Op::Det(Det::Tanh) => Ok(e!(self, Sub, one, e!(self, Mul, output, output))),
            Op::Det(Det::InvLogit) => Ok(e!(self, Mul, output, e!(self, Sub, one, output))),
            Op::Det(Det::Logit) => Ok(e!(self, Div, one, e!(self, Mul, x, e!(self, Sub, one, x)))),
            Op::Det(Det::Arctan) => Ok(e!(self, Div, one, e!(self, Add, one, e!(self, Mul, x, x)))),
            Op::Det(Det::Arctanh) => {
                Ok(e!(self, Div, one, e!(self, Sub, one, e!(self, Mul, x, x))))
            }
            Op::Det(Det::Arcsin | Det::Arccos | Det::Arcsinh | Det::Arccosh) => {
                let square = e!(self, Mul, x, x);
                let inner = match op {
                    Op::Det(Det::Arcsin | Det::Arccos) => e!(self, Sub, one, square),
                    Op::Det(Det::Arcsinh) => e!(self, Add, one, square),
                    _ => e!(self, Sub, square, one),
                };
                let half = self.constant(-0.5);
                let result = e!(self, Pow, inner, half);
                if matches!(op, Op::Det(Det::Arccos)) {
                    self.neg(result)
                } else {
                    Ok(result)
                }
            }
            Op::Det(Det::Abs) => {
                let zero = self.constant(0.0);
                let pos = self.less(zero, x);
                let neg = self.less(x, zero);
                self.det(Det::Sub, &[pos, neg])
            }
            Op::Det(Det::Minimum | Det::Maximum) => {
                let a = self.less(x, p[1]);
                let b = self.less(p[1], x);
                let tie = e!(self, Sub, one, e!(self, Add, a, b));
                let half = self.constant(0.5);
                let tied = e!(self, Mul, half, tie);
                let first = matches!(op, Op::Det(Det::Minimum)) == (argnum == 0);
                Ok(e!(self, Add, if first { a } else { b }, tied))
            }
            Op::Det(Det::Step) => Ok(self.zeros(&self.instructions[x].shape.clone())),
            Op::Det(Det::Loggamma) => Ok(self.add(
                Op::Polygamma(0),
                vec![x],
                self.instructions[x].shape.clone(),
                vec![],
            )),
            Op::LogProb(Dist::Normal) | Op::Probability(Dist::Normal, _) => {
                let residual = self.det(Det::Sub, &[x, p[1]])?;
                let z = self.det(Det::Div, &[residual, p[2]])?;
                if matches!(instruction.op, Op::LogProb(_)) {
                    let score = self.det(Det::Div, &[z, p[2]])?;
                    match argnum {
                        0 => self.neg(score),
                        1 => Ok(score),
                        _ => {
                            let z2 = self.det(Det::Mul, &[z, z])?;
                            let top = self.det(Det::Sub, &[z2, one])?;
                            self.det(Det::Div, &[top, p[2]])
                        }
                    }
                } else {
                    let quantile = matches!(instruction.op, Op::Probability(_, true));
                    let z = if quantile {
                        let centered = self.det(Det::Sub, &[output, p[1]])?;
                        self.det(Det::Div, &[centered, p[2]])?
                    } else {
                        z
                    };
                    let z2 = self.det(Det::Mul, &[z, z])?;
                    let half = self.constant(-0.5);
                    let exponent = self.det(Det::Mul, &[half, z2])?;
                    let exponential = self.det(Det::Exp, &[exponent])?;
                    let scale = self.constant((2.0 * std::f64::consts::PI).sqrt());
                    let pdf = self.det(Det::Div, &[exponential, scale])?;
                    if quantile {
                        match argnum {
                            0 => self.det(Det::Div, &[p[2], pdf]),
                            1 => Ok(one),
                            _ => Ok(z),
                        }
                    } else {
                        let score = self.det(Det::Div, &[pdf, p[2]])?;
                        match argnum {
                            0 => Ok(score),
                            1 => self.neg(score),
                            _ => {
                                let g = self.det(Det::Mul, &[z, score])?;
                                self.neg(g)
                            }
                        }
                    }
                }
            }
            Op::Probability(Dist::Exponential, quantile) => {
                let rate = p[1];
                if quantile {
                    if argnum == 0 {
                        Ok(e!(
                            self,
                            Div,
                            one,
                            e!(self, Mul, rate, e!(self, Sub, one, x))
                        ))
                    } else {
                        let ratio = e!(self, Div, output, rate);
                        self.neg(ratio)
                    }
                } else {
                    let zero = self.constant(0.0);
                    let active = self.less(zero, x);
                    let safe_x = self.select(active, x, one);
                    let exponent = e!(self, Mul, safe_x, rate);
                    let exponent = self.neg(exponent)?;
                    let tail = e!(self, Exp, exponent);
                    let result = e!(self, Mul, if argnum == 0 { rate } else { safe_x }, tail);
                    Ok(self.select(active, result, zero))
                }
            }
            Op::Probability(Dist::Uniform, quantile) => {
                let width = e!(self, Sub, p[2], p[1]);
                if quantile {
                    return Ok(match argnum {
                        0 => width,
                        1 => e!(self, Sub, one, x),
                        _ => x,
                    });
                }
                let partial = match argnum {
                    0 => e!(self, Div, one, width),
                    1 => e!(self, Div, e!(self, Sub, output, one), width),
                    _ => {
                        let a = e!(self, Div, output, width);
                        self.neg(a)?
                    }
                };
                let low = self.less(p[1], x);
                let high = self.less(x, p[2]);
                let active = e!(self, Mul, low, high);
                let zero = self.constant(0.0);
                Ok(self.select(active, partial, zero))
            }
            _ => Err(error(
                "No program-generating derivative rule for this instruction",
            )),
        }
    }
    pub(super) fn pullback(
        &mut self,
        instruction: &Instruction,
        output: usize,
        g: usize,
        argnum: usize,
    ) -> PyResult<usize> {
        let p = &instruction.parents;
        let shape = self.instructions[p[argnum]].shape.clone();
        match &instruction.op {
            Op::CdfDerivative(d, orders) => {
                let mut orders = orders.clone();
                orders[argnum] += 1;
                let partial = self.add(Op::CdfDerivative(*d, orders), p.to_vec(), vec![], vec![]);
                self.det(Det::Mul, &[g, partial])
            }
            Op::Probability(d, false)
                if matches!(
                    d,
                    Dist::Gamma
                        | Dist::StudentT
                        | Dist::BetaBinomial
                        | Dist::Binomial
                        | Dist::Poisson
                ) || (*d == Dist::Beta && argnum > 0) =>
            {
                let mut orders = vec![0; p.len()];
                orders[argnum] = 1;
                let partial = self.add(Op::CdfDerivative(*d, orders), p.to_vec(), vec![], vec![]);
                self.det(Det::Mul, &[g, partial])
            }
            Op::Probability(d @ (Dist::NormalPrec | Dist::Lognormal | Dist::Cauchy), false) => {
                let mut body = Builder::default();
                let inputs: Vec<usize> = p
                    .iter()
                    .map(|_| body.add(Op::Input, vec![], vec![], vec![]))
                    .collect();
                let x = inputs[0];
                let result = match d {
                    Dist::NormalPrec => {
                        let power = body.constant(-0.5);
                        let scale = e!(body, Pow, inputs[2], power);
                        body.add(
                            Op::Probability(Dist::Normal, false),
                            vec![x, inputs[1], scale],
                            vec![],
                            vec![],
                        )
                    }
                    Dist::Lognormal => {
                        let zero = body.constant(0.0);
                        let one = body.constant(1.0);
                        let active = body.less(zero, x);
                        let safe = body.select(active, x, one);
                        let log = e!(body, Log, safe);
                        let value = body.add(
                            Op::Probability(Dist::Normal, false),
                            vec![log, inputs[1], inputs[2]],
                            vec![],
                            vec![],
                        );
                        body.select(active, value, zero)
                    }
                    _ => {
                        let z = e!(body, Div, e!(body, Sub, x, inputs[1]), inputs[2]);
                        let angle = e!(body, Arctan, z);
                        let pi = body.constant(std::f64::consts::PI);
                        let half = body.constant(0.5);
                        e!(body, Add, e!(body, Div, angle, pi), half)
                    }
                };
                let base = body.finish(inputs, result);
                let derivative = vjp_program(&base, argnum)?;
                let args: Vec<usize> = std::iter::once(g).chain(p.iter().copied()).collect();
                self.inline(&derivative, &args)
            }
            Op::Probability(Dist::Bernoulli | Dist::BernoulliLogit, false) => {
                if argnum == 0 {
                    return Ok(self.zeros(&shape));
                }
                let zero = self.constant(0.0);
                let one = self.constant(1.0);
                let nonnegative = e!(self, Sub, one, self.less(p[0], zero));
                let below_one = self.less(p[0], one);
                let active = e!(self, Mul, nonnegative, below_one);
                let local = if matches!(instruction.op, Op::Probability(Dist::BernoulliLogit, _)) {
                    let probability = e!(self, InvLogit, p[1]);
                    e!(self, Mul, probability, e!(self, Sub, one, probability))
                } else {
                    one
                };
                let local = e!(self, Mul, active, local);
                let local = self.neg(local)?;
                self.det(Det::Mul, &[g, local])
            }
            Op::Probability(Dist::Categorical, false) => {
                if argnum == 0 {
                    return Ok(self.zeros(&shape));
                }
                let n = self.instructions[p[1]].shape[0];
                let indices = self.add(
                    Op::Constant,
                    vec![],
                    vec![n],
                    (0..n).map(|i| i as f64).collect(),
                );
                let after = self.less(p[0], indices);
                let one = self.constant(1.0);
                let mask = e!(self, Sub, one, after);
                self.det(Det::Mul, &[g, mask])
            }
            Op::LogProb(Dist::MultiNormal) => {
                let inverse = e!(self, Inv, p[2]);
                let residual = e!(self, Sub, p[0], p[1]);
                let score = e!(self, Matmul, inverse, residual);
                let local = if argnum == 0 {
                    self.neg(score)?
                } else if argnum == 1 {
                    score
                } else {
                    let n = self.instructions[p[0]].shape[0];
                    let column = self.reshape(score, vec![n, 1]);
                    let row = self.reshape(score, vec![1, n]);
                    let outer = e!(self, Matmul, column, row);
                    let half = self.constant(0.5);
                    e!(self, Mul, half, e!(self, Sub, outer, inverse))
                };
                self.det(Det::Mul, &[g, local])
            }
            Op::CheckTruncation(_, _) | Op::CheckProbability => Ok(self.zeros(&shape)),
            Op::Orient => {
                if argnum == 0 {
                    self.det(Det::Mul, &[g, p[1]])
                } else {
                    Ok(self.zeros(&shape))
                }
            }
            Op::LogProb(d) if !matches!(d, Dist::Normal) => {
                if matches!(
                    d,
                    Dist::Bernoulli
                        | Dist::BernoulliLogit
                        | Dist::Binomial
                        | Dist::BetaBinomial
                        | Dist::Categorical
                        | Dist::Poisson
                        | Dist::Multinomial
                ) && argnum == 0
                    || matches!(d, Dist::Binomial | Dist::BetaBinomial | Dist::Multinomial)
                        && argnum == 1
                {
                    return Ok(self.zeros(&shape));
                }
                let mut body = Builder::default();
                let inputs: Vec<usize> = p
                    .iter()
                    .map(|i| {
                        body.add(
                            Op::Input,
                            vec![],
                            self.instructions[*i].shape.clone(),
                            vec![],
                        )
                    })
                    .collect();
                let result = body.density_formula(*d, &inputs)?;
                let base = body.finish(inputs, result);
                let derivative = vjp_program(&base, argnum)?;
                let args: Vec<usize> = std::iter::once(g).chain(p.iter().copied()).collect();
                self.inline(&derivative, &args)
            }
            Op::Probability(Dist::Beta, false) => {
                let zero = self.constant(0.0);
                let one = self.constant(1.0);
                let half = self.constant(0.5);
                let lower = self.less(zero, p[0]);
                let upper = self.less(p[0], one);
                let active = e!(self, Mul, lower, upper);
                let value = self.select(active, p[0], half);
                let lp = self.add(
                    Op::LogProb(Dist::Beta),
                    vec![value, p[1], p[2]],
                    vec![],
                    vec![],
                );
                let pdf = e!(self, Exp, lp);
                let pdf = self.select(active, pdf, zero);
                self.det(Det::Mul, &[g, pdf])
            }
            Op::Softplus => {
                let derivative = e!(self, InvLogit, p[0]);
                self.det(Det::Mul, &[g, derivative])
            }
            Op::LogDet => {
                let inverse = e!(self, Inv, p[0]);
                let transpose = e!(self, Transpose, inverse);
                self.det(Det::Mul, &[g, transpose])
            }
            Op::Linear(indices) => {
                Ok(self.linear(g, shape, indices.iter().map(|&(a, b)| (b, a)).collect()))
            }
            Op::Less => Ok(self.zeros(&shape)),
            Op::Select => {
                if argnum == 0 {
                    return Ok(self.zeros(&shape));
                }
                let zero = self.zeros(&shape);
                let args = if argnum == 1 {
                    vec![p[0], g, zero]
                } else {
                    vec![p[0], zero, g]
                };
                Ok(self.add(Op::Select, args, shape, vec![]))
            }
            Op::Polygamma(order) => {
                let d = self.add(Op::Polygamma(order + 1), vec![p[0]], shape, vec![]);
                self.det(Det::Mul, &[g, d])
            }
            Op::Scatter => {
                if argnum != 0 {
                    return Ok(self.zeros(&shape));
                }
                let mut args = vec![g];
                args.extend_from_slice(&p[1..]);
                self.det(Det::Index, &args)
            }
            Op::Det(Det::Index) => {
                if argnum != 0 {
                    return Ok(self.zeros(&shape));
                }
                let mut args = vec![g];
                args.extend_from_slice(&p[1..]);
                Ok(self.add(Op::Scatter, args, shape, vec![]))
            }
            Op::Det(Det::Identity) => Ok(g),
            Op::Det(Det::Transpose) => self.det(Det::Transpose, &[g]),
            Op::Det(Det::Diag) => self.det(Det::DiagMatrix, &[g]),
            Op::Det(Det::DiagMatrix) => self.det(Det::Diag, &[g]),
            Op::Det(Det::Softmax) => {
                let product = self.det(Det::Mul, &[output, g])?;
                let dot = self.sum_all(product);
                let centered = self.det(Det::Sub, &[g, dot])?;
                self.det(Det::Mul, &[output, centered])
            }
            Op::Det(Det::Inv) => {
                let transposed = self.det(Det::Transpose, &[output])?;
                let left = self.det(Det::Matmul, &[transposed, g])?;
                let product = self.det(Det::Matmul, &[left, transposed])?;
                self.neg(product)
            }
            Op::Det(Det::Cholesky) => {
                let n = shape[0];
                let lower = self.linear(
                    g,
                    shape.clone(),
                    (0..n)
                        .flat_map(|i| (0..=i).map(move |j| (i * n + j, i * n + j)))
                        .collect(),
                );
                let transpose = e!(self, Transpose, output);
                let product = e!(self, Matmul, transpose, lower);
                let triangular = self.linear(
                    product,
                    shape.clone(),
                    (0..n)
                        .flat_map(|i| (0..=i).map(move |j| (i * n + j, i * n + j)))
                        .collect(),
                );
                let weights: Vec<f64> = (0..n)
                    .flat_map(|i| (0..n).map(move |j| if i == j { 0.5 } else { 1.0 }))
                    .collect();
                let weights = self.add(Op::Constant, vec![], shape.clone(), weights);
                let phi = e!(self, Mul, triangular, weights);
                let inverse = e!(self, Inv, output);
                let inverse_t = e!(self, Transpose, inverse);
                let s = e!(self, Matmul, e!(self, Matmul, inverse_t, phi), inverse);
                let symmetric = e!(self, Add, s, e!(self, Transpose, s));
                let half = self.constant(0.5);
                self.det(Det::Mul, &[half, symmetric])
            }
            Op::Det(Det::Matmul) => {
                let a = self.instructions[p[0]].shape.clone();
                let b = self.instructions[p[1]].shape.clone();
                let (m, k) = if a.len() == 1 {
                    (1, a[0])
                } else {
                    (a[0], a[1])
                };
                let n = if b.len() == 1 { 1 } else { b[1] };
                let gradient = self.reshape(g, vec![m, n]);
                let result = if argnum == 0 {
                    let rhs = self.reshape(p[1], vec![k, n]);
                    let rhs = self.det(Det::Transpose, &[rhs])?;
                    self.det(Det::Matmul, &[gradient, rhs])?
                } else {
                    let lhs = self.reshape(p[0], vec![m, k]);
                    let lhs = self.det(Det::Transpose, &[lhs])?;
                    self.det(Det::Matmul, &[lhs, gradient])?
                };
                Ok(self.reshape(result, shape))
            }
            Op::Det(Det::Sum(axis)) => {
                let inner: usize = shape[axis + 1..].iter().product();
                let width = shape[*axis];
                let indices = (0..shape.iter().product())
                    .map(|i| (i, (i / (width * inner)) * inner + i % inner))
                    .collect();
                Ok(self.linear(g, shape, indices))
            }
            Op::Det(Det::Concatenate(axis)) => {
                let inner: usize = shape[axis + 1..].iter().product();
                let before: usize = p[..argnum]
                    .iter()
                    .map(|i| self.instructions[*i].shape[*axis])
                    .sum();
                let total = self.instructions[output].shape[*axis];
                let block = shape[*axis] * inner;
                let indices = (0..shape.iter().product())
                    .map(|i| (i, (i / block) * total * inner + before * inner + i % block))
                    .collect();
                Ok(self.linear(g, shape, indices))
            }
            _ => {
                let partial = self.scalar_partial(instruction, output, argnum)?;
                self.det(Det::Mul, &[g, partial])
            }
        }
    }
}

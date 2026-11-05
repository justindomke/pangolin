mod autodiff;
mod cdf;
mod distributions;
mod evaluator;
mod hmc;
mod mixed_hmc;
mod probability;
mod tensor;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[derive(Clone, Copy)]
enum Instruction {
    Constant(f64),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Exp(usize),
    Log(usize),
    Normal(usize, usize),
}

/// A topologically ordered scalar graph with reusable value and adjoint buffers.
#[pyclass(module = "_pangolin_rust")]
struct Plan {
    instructions: Vec<Instruction>,
    inputs: Vec<usize>,
    values: Vec<f64>,
    adjoints: Vec<f64>,
}

#[pymethods]
impl Plan {
    #[new]
    fn new(records: Vec<(String, Vec<usize>, f64)>, inputs: Vec<usize>) -> PyResult<Self> {
        let mut instructions = Vec::with_capacity(records.len());
        for (i, (name, parents, constant)) in records.into_iter().enumerate() {
            let arity = match name.as_str() {
                "Constant" => 0,
                "Exp" | "Log" => 1,
                "Add" | "Sub" | "Mul" | "Div" | "Normal" => 2,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "Unsupported instruction: {name}"
                    )))
                }
            };
            if parents.len() != arity || parents.iter().any(|&p| p >= i) {
                return Err(PyValueError::new_err(format!(
                    "Invalid parents for instruction {i}"
                )));
            }
            let instruction = match name.as_str() {
                "Constant" => {
                    if !constant.is_finite() {
                        return Err(PyValueError::new_err("Constants must be finite"));
                    }
                    Instruction::Constant(constant)
                }
                "Add" => Instruction::Add(parents[0], parents[1]),
                "Sub" => Instruction::Sub(parents[0], parents[1]),
                "Mul" => Instruction::Mul(parents[0], parents[1]),
                "Div" => Instruction::Div(parents[0], parents[1]),
                "Exp" => Instruction::Exp(parents[0]),
                "Log" => Instruction::Log(parents[0]),
                "Normal" => Instruction::Normal(parents[0], parents[1]),
                _ => unreachable!(),
            };
            instructions.push(instruction);
        }
        let mut supplied = vec![false; instructions.len()];
        for &i in &inputs {
            if i >= instructions.len()
                || supplied[i]
                || !matches!(instructions[i], Instruction::Normal(..))
            {
                return Err(PyValueError::new_err(
                    "Inputs must be distinct Normal instructions",
                ));
            }
            supplied[i] = true;
        }
        for (i, instruction) in instructions.iter().enumerate() {
            if matches!(instruction, Instruction::Normal(..)) && !supplied[i] {
                return Err(PyValueError::new_err(
                    "Every Normal instruction needs an input",
                ));
            }
        }
        let size = instructions.len();
        Ok(Self {
            instructions,
            inputs,
            values: vec![0.0; size],
            adjoints: vec![0.0; size],
        })
    }

    fn log_prob(&mut self, inputs: Vec<f64>) -> PyResult<f64> {
        self.forward(&inputs)
    }

    fn value_and_grad(&mut self, inputs: Vec<f64>) -> PyResult<(f64, Vec<f64>)> {
        let logp = self.forward(&inputs)?;
        self.backward();
        Ok((
            logp,
            self.inputs.iter().map(|&i| self.adjoints[i]).collect(),
        ))
    }

    /// Benchmark helper: dependent evaluations without crossing Python per step.
    fn benchmark_evaluations(
        &mut self,
        mut inputs: Vec<f64>,
        steps: usize,
        step_size: f64,
    ) -> PyResult<(Vec<f64>, f64)> {
        let mut total = 0.0;
        for _ in 0..steps {
            total += self.forward(&inputs)?;
            self.backward();
            for (value, &slot) in inputs.iter_mut().zip(&self.inputs) {
                *value += step_size * self.adjoints[slot];
            }
        }
        Ok((inputs, total))
    }
}

impl Plan {
    fn backward(&mut self) {
        self.adjoints.fill(0.0);
        for i in (0..self.instructions.len()).rev() {
            let d = self.adjoints[i];
            let v = &self.values;
            let g = &mut self.adjoints;
            // Each Normal contributes one density factor, independently of its
            // downstream adjoint. Shared parents accumulate contributions.
            match self.instructions[i] {
                Instruction::Normal(mean, scale) => {
                    let residual = (v[i] - v[mean]) / v[scale];
                    let score = residual / v[scale];
                    g[i] -= score;
                    g[mean] += score;
                    g[scale] += (residual * residual - 1.0) / v[scale];
                }
                _ if d == 0.0 => {}
                Instruction::Constant(_) => {}
                Instruction::Add(a, b) => {
                    g[a] += d;
                    g[b] += d;
                }
                Instruction::Sub(a, b) => {
                    g[a] += d;
                    g[b] -= d;
                }
                Instruction::Mul(a, b) => {
                    g[a] += d * v[b];
                    g[b] += d * v[a];
                }
                Instruction::Div(a, b) => {
                    g[a] += d / v[b];
                    g[b] -= d * v[i] / v[b];
                }
                Instruction::Exp(a) => {
                    g[a] += d * v[i];
                }
                Instruction::Log(a) => {
                    g[a] += d / v[a];
                }
            }
        }
    }

    fn forward(&mut self, inputs: &[f64]) -> PyResult<f64> {
        if inputs.len() != self.inputs.len() {
            return Err(PyValueError::new_err("Wrong number of inputs"));
        }
        for (&i, &value) in self.inputs.iter().zip(inputs) {
            if !value.is_finite() {
                return Err(PyValueError::new_err("Inputs must be finite"));
            }
            self.values[i] = value;
        }
        let mut logp = 0.0;
        for (i, instruction) in self.instructions.iter().enumerate() {
            let v = &self.values;
            let value = match *instruction {
                Instruction::Constant(value) => value,
                Instruction::Add(a, b) => v[a] + v[b],
                Instruction::Sub(a, b) => v[a] - v[b],
                Instruction::Mul(a, b) => v[a] * v[b],
                Instruction::Div(a, b) => v[a] / v[b],
                Instruction::Exp(a) => v[a].exp(),
                Instruction::Log(a) => v[a].ln(),
                Instruction::Normal(mean, scale) => {
                    if v[scale] <= 0.0 {
                        return Err(PyValueError::new_err("Normal scale must be positive"));
                    }
                    let residual = (v[i] - v[mean]) / v[scale];
                    logp += -0.5 * residual * residual
                        - v[scale].ln()
                        - 0.5 * (2.0 * std::f64::consts::PI).ln();
                    v[i]
                }
            };
            if !value.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "Non-finite value at instruction {i}"
                )));
            }
            self.values[i] = value;
        }
        Ok(logp)
    }
}

#[pymodule]
fn _pangolin_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Plan>()?;
    m.add_class::<evaluator::Evaluator>()
}

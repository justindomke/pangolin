//! Native programs with reusable map/scan bodies and reverse differentiation.
use crate::distributions::Dist;
use crate::probability::{probability, Truncation};
use crate::tensor::{error, Det};
use pyo3::prelude::*;
use rand::{rngs::StdRng, SeedableRng};

#[derive(Clone)]
pub(crate) enum Op {
    Input,
    Constant,
    Det(Det),
    Sample(Dist),
    LogProb(Dist),
    Probability(Dist, bool),
    CdfDerivative(Dist, Vec<usize>),
    Orient,
    Loop(Loop),
    Truncated(Truncation),
    Call(usize),
    Elementwise(Det),
    Linear(Vec<(usize, usize)>),
    Scatter,
    Select,
    Less,
    Polygamma(usize),
    Softplus,
    LogDet,
    CheckTruncation(bool, bool),
    CheckProbability,
}
#[derive(Clone)]
pub(crate) struct Instruction {
    pub(crate) op: Op,
    pub(crate) parents: Vec<usize>,
    pub(crate) shape: Vec<usize>,
}

#[derive(Clone)]
pub(crate) struct Loop {
    pub(crate) program: usize,
    pub(crate) length: usize,
    pub(crate) axes: Vec<Option<usize>>,
    pub(crate) scan: bool,
    pub(crate) density: bool,
}

#[pyclass(module = "_pangolin_rust")]
#[derive(Clone)]
pub struct Evaluator {
    pub(crate) instructions: Vec<Instruction>,
    pub(crate) inputs: Vec<usize>,
    pub(crate) outputs: Vec<usize>,
    pub(crate) factors: Vec<usize>,
    pub(crate) corrections: Vec<usize>,
    pub(crate) values: Vec<Vec<f64>>,
    pub(crate) programs: Vec<Evaluator>,
    pub(crate) expression_gradient: Option<Box<Evaluator>>,
    pub(crate) density_gradient: Option<(usize, Box<Evaluator>)>,
}
#[pymethods]
impl Evaluator {
    #[new]
    #[pyo3(signature=(records, inputs, outputs, factors, corrections, programs=Vec::new()))]
    fn new(
        records: Vec<(String, Vec<usize>, Vec<usize>, Vec<f64>)>,
        inputs: Vec<usize>,
        outputs: Vec<usize>,
        factors: Vec<usize>,
        corrections: Vec<usize>,
        programs: Vec<PyRef<'_, Evaluator>>,
    ) -> PyResult<Self> {
        let programs: Vec<Evaluator> = programs.iter().map(|p| (**p).clone()).collect();
        if programs.iter().any(|p| p.outputs.len() != 1) {
            return Err(error("A nested program must have exactly one output"));
        }
        let mut instructions: Vec<Instruction> = Vec::new();
        let mut values = Vec::new();
        for (i, (name, parents, shape, data)) in records.into_iter().enumerate() {
            if parents.iter().any(|&p| p >= i) {
                return Err(error("Parent must precede instruction"));
            }
            let shapes: Vec<&[usize]> = parents
                .iter()
                .map(|&p| instructions[p].shape.as_slice())
                .collect();
            let (op, expected) = if name == "Input" || name == "Constant" {
                if !parents.is_empty() {
                    return Err(error("Input/Constant cannot have parents"));
                }
                (
                    if name == "Input" {
                        Op::Input
                    } else {
                        Op::Constant
                    },
                    shape.clone(),
                )
            } else if name == "Call" {
                let [index] = data.as_slice() else {
                    return Err(error("Call needs one program index"));
                };
                if *index < 0.0 || index.fract() != 0.0 || *index as usize >= programs.len() {
                    return Err(error("Invalid Call program"));
                }
                let index = *index as usize;
                if programs[index].input_shapes() != shapes {
                    return Err(error("Call input shapes do not match"));
                }
                (Op::Call(index), programs[index].output_shape().to_vec())
            } else if name == "Map" || name == "Scan" {
                let density = data.get(2) == Some(&1.0);
                if data.len() != 3 + parents.len() - usize::from(density)
                    || data[..3].iter().any(|v| !v.is_finite() || v.fract() != 0.0)
                    || data[0] < 0.0
                    || data[0] as usize >= programs.len()
                    || data[1] < 1.0
                {
                    return Err(error("Invalid loop program"));
                }
                if data[2] != 0.0 && data[2] != 1.0
                    || data[3..]
                        .iter()
                        .any(|v| !v.is_finite() || v.fract() != 0.0 || *v < -1.0)
                {
                    return Err(error("Invalid loop axes or density flag"));
                }
                let spec = Loop {
                    program: data[0] as usize,
                    length: data[1] as usize,
                    axes: data[3..]
                        .iter()
                        .map(|&a| if a < 0.0 { None } else { Some(a as usize) })
                        .collect(),
                    scan: name == "Scan",
                    density,
                };
                spec.validate(&shapes, &shape, &programs[spec.program])?;
                (Op::Loop(spec), shape.clone())
            } else if let Some(mode) = name.strip_prefix("Truncated:") {
                let spec = Truncation::new(mode, &data, programs.len())?;
                spec.validate(&shapes, &programs)?;
                (Op::Truncated(spec), vec![])
            } else if name == "Orient" {
                if shapes.len() != 2 || shapes.iter().any(|s| !s.is_empty()) {
                    return Err(error("Orientation needs scalar probability and sign"));
                }
                (Op::Orient, vec![])
            } else if let Some(d) = name.strip_prefix("Sample:").and_then(Dist::parse) {
                (Op::Sample(d), d.shape(&shapes)?)
            } else if let Some(d) = name.strip_prefix("LogProb:").and_then(Dist::parse) {
                if shapes.is_empty() || d.shape(&shapes[1..])? != shapes[0] {
                    return Err(error("Wrong density value shape"));
                }
                (Op::LogProb(d), vec![])
            } else if name.starts_with("cdf:") || name.starts_with("quantile:") {
                let (mode, name) = name.split_once(':').unwrap();
                let d = Dist::parse(name).ok_or_else(|| error("Unknown probability operation"))?;
                if shapes.is_empty() || !shapes[0].is_empty() || !d.shape(&shapes[1..])?.is_empty()
                {
                    return Err(error("Probability operations require scalar outputs"));
                }
                (Op::Probability(d, mode == "quantile"), vec![])
            } else if let Some(d) = Det::parse(&name, &data) {
                (Op::Det(d), d.shape(&shapes)?)
            } else {
                return Err(error(&format!("Unsupported operation {name}")));
            };
            if shape != expected {
                return Err(error("Incorrect instruction shape"));
            }
            let size = shape
                .iter()
                .try_fold(1usize, |a, b| a.checked_mul(*b))
                .ok_or_else(|| error("Shape overflow"))?;
            if matches!(op, Op::Constant) {
                if data.len() != size || data.iter().any(|v| v.is_nan()) {
                    return Err(error("Invalid constant data"));
                }
                values.push(data);
            } else {
                values.push(vec![0.0; size]);
            }
            instructions.push(Instruction { op, parents, shape });
        }
        let size = instructions.len();
        if inputs
            .iter()
            .any(|&i| i >= size || !matches!(instructions[i].op, Op::Input))
            || outputs.iter().any(|&i| i >= size)
            || factors
                .iter()
                .chain(&corrections)
                .any(|&i| i >= size || !instructions[i].shape.is_empty())
        {
            return Err(error("Invalid input, output, or density indices"));
        }
        if factors
            .iter()
            .any(|&i| matches!(instructions[i].op, Op::Input | Op::Constant | Op::Sample(_)))
        {
            return Err(error("Invalid density factor"));
        }
        let mut supplied = vec![false; size];
        for &i in &inputs {
            if supplied[i] {
                return Err(error("Duplicate input"));
            }
            supplied[i] = true;
        }
        if instructions
            .iter()
            .enumerate()
            .any(|(i, op)| matches!(op.op, Op::Input) && !supplied[i])
        {
            return Err(error("Missing input"));
        }
        Ok(Self {
            instructions,
            inputs,
            outputs,
            factors,
            corrections,
            values,
            programs,
            expression_gradient: None,
            density_gradient: None,
        })
    }
    fn log_prob(&mut self, inputs: Vec<Vec<f64>>) -> PyResult<f64> {
        self.forward(&inputs, None)?;
        Ok(self.total())
    }
    /// Differentiate the leading continuous_count inputs; all input values remain required.
    #[pyo3(signature=(inputs, continuous_count=None))]
    fn value_and_grad(
        &mut self,
        inputs: Vec<Vec<f64>>,
        continuous_count: Option<usize>,
    ) -> PyResult<(f64, Vec<Vec<f64>>)> {
        let count = continuous_count.unwrap_or(self.inputs.len());
        self.prepare_density_gradient(count)?;
        let packed = self
            .density_gradient
            .as_mut()
            .unwrap()
            .1
            .run(&inputs, None)?;
        Ok((packed[0], self.unpack_gradients(&packed[1..], count)))
    }
    fn output_value_and_grad(&mut self, inputs: Vec<Vec<f64>>) -> PyResult<(f64, Vec<Vec<f64>>)> {
        if self.outputs.len() != 1 || !self.output_shape().is_empty() {
            return Err(error("Expected one scalar output"));
        }
        if self.expression_gradient.is_none() {
            self.expression_gradient = Some(Box::new(crate::autodiff::gradient_program(self)?));
        }
        let packed = self
            .expression_gradient
            .as_mut()
            .unwrap()
            .run(&inputs, None)?;
        Ok((
            packed[0],
            self.unpack_gradients(&packed[1..], self.inputs.len()),
        ))
    }
    fn differentiate(&self, argnum: usize) -> PyResult<Self> {
        crate::autodiff::vjp_program(self, argnum)
    }
    fn sample_hmc(
        &mut self,
        position: Vec<f64>,
        num_samples: usize,
        step_size: f64,
        seed: u64,
    ) -> PyResult<(Vec<Vec<f64>>, Vec<bool>, Vec<f64>, Vec<usize>, Vec<usize>)> {
        self.prepare_density_gradient(self.inputs.len())?;
        crate::hmc::sample(
            &mut self.density_gradient.as_mut().unwrap().1,
            position,
            num_samples,
            step_size,
            seed,
        )
    }
    /// Return draws, HMC acceptance flags/probabilities, step counts, gradient counts,
    /// and accepted discrete-proposal counts. Gradient counts include each refresh.
    /// multinomial_categories gives the event size per discrete input (zero for scalar proposals).
    /// A None support size selects the unbounded Poisson proposal for that entry.
    #[pyo3(signature=(initial, continuous_count, support_sizes, num_samples, step_size, seed, multinomial_categories=None))]
    fn sample_mixed_hmc(
        &mut self,
        initial: Vec<Vec<f64>>,
        continuous_count: usize,
        support_sizes: Vec<Option<usize>>,
        num_samples: usize,
        step_size: f64,
        seed: u64,
        multinomial_categories: Option<Vec<usize>>,
    ) -> PyResult<(
        Vec<Vec<f64>>,
        Vec<bool>,
        Vec<f64>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
    )> {
        if continuous_count > self.inputs.len() {
            return Err(error("Invalid continuous input count"));
        }
        let multinomial_categories =
            multinomial_categories.unwrap_or_else(|| vec![0; self.inputs.len() - continuous_count]);
        if multinomial_categories.len() != self.inputs.len() - continuous_count {
            return Err(error("Wrong number of multinomial category counts"));
        }
        if continuous_count > 0 && continuous_count == self.inputs.len() && support_sizes.is_empty()
        {
            self.forward(&initial, None)?;
            let position = initial.iter().flatten().copied().collect();
            let (draws, accepted, probabilities, lengths, gradients) =
                self.sample_hmc(position, num_samples, step_size, seed)?;
            return Ok((
                draws,
                accepted,
                probabilities,
                lengths,
                gradients,
                vec![0; num_samples],
            ));
        }
        if continuous_count == 0 {
            return crate::mixed_hmc::sample(
                self,
                None,
                initial,
                continuous_count,
                &support_sizes,
                &multinomial_categories,
                num_samples,
                step_size,
                seed,
            );
        }
        self.prepare_density_gradient(continuous_count)?;
        let (count, mut gradient) = self.density_gradient.take().unwrap();
        let result = crate::mixed_hmc::sample(
            self,
            Some(&mut gradient),
            initial,
            count,
            &support_sizes,
            &multinomial_categories,
            num_samples,
            step_size,
            seed,
        );
        self.density_gradient = Some((count, gradient));
        result
    }
    fn sample(&mut self, seed: u64, size: usize) -> PyResult<Vec<Vec<Vec<f64>>>> {
        if !self.inputs.is_empty() {
            return Err(error("Sampling evaluator cannot have supplied inputs"));
        }
        self.sample_given(vec![], seed, size)
    }
    /// Sample conditional on supplied rows, indexed by input RV, draw, and coordinate.
    fn sample_given(
        &mut self,
        inputs: Vec<Vec<Vec<f64>>>,
        seed: u64,
        size: usize,
    ) -> PyResult<Vec<Vec<Vec<f64>>>> {
        if inputs.len() != self.inputs.len() {
            return Err(error("Incorrect number of sampling inputs"));
        }
        for (rows, &slot) in inputs.iter().zip(&self.inputs) {
            if rows.len() != size
                || rows.iter().any(|row| {
                    row.len() != self.values[slot].len() || row.iter().any(|v| !v.is_finite())
                })
            {
                return Err(error(
                    "Sampling inputs must have matching shapes and finite values",
                ));
            }
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let mut out: Vec<Vec<Vec<f64>>> = self
            .outputs
            .iter()
            .map(|_| Vec::with_capacity(size))
            .collect();
        for draw in 0..size {
            for (rows, &slot) in inputs.iter().zip(&self.inputs) {
                self.values[slot].copy_from_slice(&rows[draw]);
            }
            self.execute(Some(&mut rng))?;
            for (out, &slot) in out.iter_mut().zip(&self.outputs) {
                out.push(self.values[slot].clone());
            }
        }
        Ok(out)
    }
}
impl Evaluator {
    /// Cache derivatives with respect to the leading count input RVs.
    fn prepare_density_gradient(&mut self, count: usize) -> PyResult<()> {
        if count > self.inputs.len() {
            return Err(error("Invalid continuous input count"));
        }
        if self
            .density_gradient
            .as_ref()
            .is_none_or(|(n, _)| *n != count)
        {
            self.density_gradient = Some((count, Box::new(self.density_gradient_program(count)?)));
        }
        Ok(())
    }
    fn density_gradient_program(&self, count: usize) -> PyResult<Self> {
        let mut objective = self.clone();
        let mut total = objective.instructions.len();
        objective.instructions.push(Instruction {
            op: Op::Constant,
            parents: vec![],
            shape: vec![],
        });
        objective.values.push(vec![0.0]);
        for (indices, operation) in [(&self.factors, Det::Add), (&self.corrections, Det::Sub)] {
            for &index in indices {
                objective.instructions.push(Instruction {
                    op: Op::Det(operation),
                    parents: vec![total, index],
                    shape: vec![],
                });
                objective.values.push(vec![0.0]);
                total = objective.instructions.len() - 1;
            }
        }
        objective.outputs = vec![total];
        crate::autodiff::gradient_program_for_inputs(&objective, &(0..count).collect::<Vec<_>>())
    }
    fn unpack_gradients(&self, packed: &[f64], count: usize) -> Vec<Vec<f64>> {
        let mut offset = 0;
        self.inputs
            .iter()
            .take(count)
            .map(|i| {
                let size = self.values[*i].len();
                let result = packed[offset..offset + size].to_vec();
                offset += size;
                result
            })
            .collect()
    }
    pub(crate) fn input_shapes(&self) -> Vec<&[usize]> {
        self.inputs
            .iter()
            .map(|&i| self.instructions[i].shape.as_slice())
            .collect()
    }
    pub(crate) fn output_shape(&self) -> &[usize] {
        &self.instructions[self.outputs[0]].shape
    }
    pub(crate) fn run(
        &mut self,
        inputs: &[Vec<f64>],
        rng: Option<&mut StdRng>,
    ) -> PyResult<Vec<f64>> {
        self.forward(inputs, rng)?;
        Ok(self.values[self.outputs[0]].clone())
    }
    pub(crate) fn total(&self) -> f64 {
        self.factors.iter().map(|&i| self.values[i][0]).sum::<f64>()
            - self
                .corrections
                .iter()
                .map(|&i| self.values[i][0])
                .sum::<f64>()
    }
    pub(crate) fn forward(
        &mut self,
        inputs: &[Vec<f64>],
        rng: Option<&mut StdRng>,
    ) -> PyResult<()> {
        if inputs.len() != self.inputs.len() {
            return Err(error("Wrong number of inputs"));
        }
        for (&slot, values) in self.inputs.iter().zip(inputs) {
            if values.len() != self.values[slot].len() {
                return Err(error("Wrong input shape"));
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(error("Inputs must be finite"));
            }
            self.values[slot].copy_from_slice(values);
        }
        self.execute(rng)
    }
    // Execute with input slots already loaded and checked.
    pub(crate) fn execute(&mut self, mut rng: Option<&mut StdRng>) -> PyResult<()> {
        for (i, instruction) in self.instructions.iter().enumerate() {
            if matches!(instruction.op, Op::Input | Op::Constant) {
                continue;
            }
            // All parents precede i, so the destination cannot alias an input.
            let (previous, current) = self.values.split_at_mut(i);
            let output = &mut current[0];
            // Most instructions have at most four parents. Keep their references
            // on the stack; variadic operations retain the general path.
            let mut parent_stack: [&[f64]; 4] = [&[]; 4];
            let mut shape_stack: [&[usize]; 4] = [&[]; 4];
            let heap;
            let (parents, shapes): (&[&[f64]], &[&[usize]]) =
                if instruction.parents.len() <= parent_stack.len() {
                    for (j, &p) in instruction.parents.iter().enumerate() {
                        parent_stack[j] = &previous[p];
                        shape_stack[j] = &self.instructions[p].shape;
                    }
                    (
                        &parent_stack[..instruction.parents.len()],
                        &shape_stack[..instruction.parents.len()],
                    )
                } else {
                    heap = (
                        instruction
                            .parents
                            .iter()
                            .map(|&p| previous[p].as_slice())
                            .collect::<Vec<_>>(),
                        instruction
                            .parents
                            .iter()
                            .map(|&p| self.instructions[p].shape.as_slice())
                            .collect::<Vec<_>>(),
                    );
                    (&heap.0, &heap.1)
                };
            match &instruction.op {
                Op::Input | Op::Constant => unreachable!(),
                Op::Det(d) if d.is_scalar() => {
                    output[0] = d.scalar(parents[0][0], parents.get(1).map_or(0.0, |p| p[0]));
                    if !output[0].is_finite() {
                        return Err(error("Non-finite deterministic value"));
                    }
                }
                Op::Det(Det::Identity) => {
                    output.copy_from_slice(parents[0]);
                    if output.iter().any(|v| !v.is_finite()) {
                        return Err(error("Non-finite deterministic value"));
                    }
                }
                Op::Det(d) => *output = d.eval(parents, shapes)?,
                Op::Sample(d) => {
                    *output = d.sample(
                        parents,
                        rng.as_deref_mut()
                            .ok_or_else(|| error("Cannot evaluate unsupplied random variable"))?,
                    )?
                }
                Op::LogProb(d) => {
                    output[0] = d.log_prob(parents[0], &parents[1..])?;
                }
                Op::Probability(d, q) => {
                    output[0] = probability(*d, *q, parents)?;
                }
                Op::CdfDerivative(d, orders) => {
                    output[0] = crate::cdf::derivative(*d, parents, orders)?;
                }
                Op::Orient => {
                    let sign = parents[1][0];
                    if sign != 1.0 && sign != -1.0 {
                        return Err(error("Bijector sign must be -1 or 1"));
                    }
                    output[0] = if sign > 0.0 {
                        parents[0][0]
                    } else {
                        1.0 - parents[0][0]
                    };
                }
                Op::Loop(spec) => spec.forward(
                    parents,
                    shapes,
                    &mut self.programs[spec.program],
                    output,
                    rng.as_deref_mut(),
                )?,
                Op::Truncated(spec) => {
                    output[0] = spec.evaluate(parents, &mut self.programs, rng.as_deref_mut())?;
                }
                Op::Call(index) => {
                    *output = self.programs[*index].run(
                        &parents.iter().map(|p| p.to_vec()).collect::<Vec<_>>(),
                        None,
                    )?
                }
                Op::Elementwise(d) => {
                    for (k, value) in output.iter_mut().enumerate() {
                        *value = d.scalar(parents[0][k], parents.get(1).map_or(0.0, |p| p[k]));
                    }
                    if output.iter().any(|v| !v.is_finite()) {
                        return Err(error("Non-finite deterministic value"));
                    }
                }
                Op::Linear(indices) => {
                    output.fill(0.0);
                    for &(out, source) in indices {
                        output[out] += parents[0][source];
                    }
                }
                Op::Scatter => {
                    output.fill(0.0);
                    let zero = vec![0.0; output.len()];
                    let mut args = vec![zero.as_slice()];
                    args.extend_from_slice(&parents[1..]);
                    let index = crate::tensor::index_offset(&args, &instruction.shape)?;
                    output[index] = parents[0][0];
                }
                Op::Select => {
                    for (k, value) in output.iter_mut().enumerate() {
                        *value = if parents[0][k] != 0.0 {
                            parents[1][k]
                        } else {
                            parents[2][k]
                        };
                    }
                }
                Op::Less => {
                    for (k, value) in output.iter_mut().enumerate() {
                        *value = if parents[0][k] < parents[1][k] {
                            1.0
                        } else {
                            0.0
                        };
                    }
                }
                Op::Polygamma(order) => {
                    for (value, &x) in output.iter_mut().zip(parents[0]) {
                        *value = crate::tensor::polygamma(*order, x)?;
                    }
                }
                Op::Softplus => {
                    for (value, &x) in output.iter_mut().zip(parents[0]) {
                        *value = x.max(0.0) + (-x.abs()).exp().ln_1p();
                    }
                }
                Op::LogDet => {
                    let l = crate::tensor::cholesky(parents[0], shapes[0][0])?;
                    output[0] = 2.0 * l.diagonal().iter().map(|v| v.ln()).sum::<f64>();
                }
                Op::CheckTruncation(lower, upper) => {
                    let a = parents[0][0];
                    let b = parents[1][0];
                    let lo = if *lower {
                        parents[2][0]
                    } else {
                        f64::NEG_INFINITY
                    };
                    let hi = if *upper {
                        parents[2 + usize::from(*lower)][0]
                    } else {
                        f64::INFINITY
                    };
                    if *lower && (!lo.is_finite() || !(a > 0.0 && a < 1.0))
                        || *upper && (!hi.is_finite() || !(b > 0.0 && b < 1.0))
                        || lo >= hi
                        || !(b - a > 0.0 && (b - a).is_finite())
                    {
                        return Err(error("Truncation bounds must be finite, ordered, strictly interior, and have representable mass"));
                    }
                    output[0] = 0.0;
                }
                Op::CheckProbability => {
                    if !(0.0..=1.0).contains(&parents[0][0]) {
                        return Err(error("Quantile probability must lie in [0,1]"));
                    }
                    output[0] = 0.0;
                }
            }
        }
        Ok(())
    }
}

// Load a mapped slice directly into a body input, without an intermediate array.
fn load_slice(
    source: &[f64],
    shape: &[usize],
    axis: Option<usize>,
    t: usize,
    target: &mut [f64],
) -> PyResult<()> {
    if let Some(a) = axis {
        let inner: usize = shape[a + 1..].iter().product();
        let outer: usize = shape[..a].iter().product();
        for i in 0..outer {
            let start = (i * shape[a] + t) * inner;
            target[i * inner..(i + 1) * inner].copy_from_slice(&source[start..start + inner]);
        }
    } else {
        target.copy_from_slice(source);
    }
    if target.iter().any(|v| !v.is_finite()) {
        return Err(error("Inputs must be finite"));
    }
    Ok(())
}
impl Loop {
    fn validate(&self, shapes: &[&[usize]], output: &[usize], body: &Evaluator) -> PyResult<()> {
        let shift = usize::from(self.density);
        let mut expected = Vec::new();
        let mut event = output.to_vec();
        if self.density {
            if !output.is_empty() || shapes[0].first() != Some(&self.length) {
                return Err(error("Invalid loop density shape"));
            }
            event = shapes[0][1..].to_vec();
            expected.push(event.clone());
        } else {
            if output.first() != Some(&self.length) {
                return Err(error("Invalid loop output shape"));
            }
            event.remove(0);
        }
        for (s, a) in shapes[shift..].iter().zip(&self.axes) {
            let mut shape = s.to_vec();
            if let Some(a) = a {
                if shape.get(*a) != Some(&self.length) {
                    return Err(error("Invalid mapped axis"));
                }
                shape.remove(*a);
            }
            expected.push(shape);
        }
        if body.input_shapes() != expected
            || body.output_shape()
                != if self.density {
                    &[][..]
                } else {
                    event.as_slice()
                }
        {
            return Err(error("Loop body shape mismatch"));
        }
        if self.scan
            && (self.axes.first() != Some(&None) || shapes.get(shift) != Some(&event.as_slice()))
        {
            return Err(error("Scan carry shape mismatch"));
        }
        Ok(())
    }
    fn forward(
        &self,
        p: &[&[f64]],
        shapes: &[&[usize]],
        body: &mut Evaluator,
        output: &mut [f64],
        mut rng: Option<&mut StdRng>,
    ) -> PyResult<()> {
        let shift = usize::from(self.density);
        let size = body.values[body.outputs[0]].len();
        // Shared inputs are fixed during this invocation, but may change on the next one.
        for (j, &axis) in self.axes.iter().enumerate() {
            if axis.is_none() && !(self.scan && j == 0) && self.length > 0 {
                load_slice(
                    p[j + shift],
                    shapes[j + shift],
                    None,
                    0,
                    &mut body.values[body.inputs[j + shift]],
                )?;
            }
        }
        let mut logp = 0.0;
        for t in 0..self.length {
            if self.density {
                load_slice(
                    p[0],
                    shapes[0],
                    Some(0),
                    t,
                    &mut body.values[body.inputs[0]],
                )?;
            }
            for (j, &axis) in self.axes.iter().enumerate() {
                let target = &mut body.values[body.inputs[j + shift]];
                if self.scan && j == 0 {
                    if t == 0 {
                        load_slice(p[shift], shapes[shift], None, 0, target)?;
                    } else if self.density {
                        // Density scans advance through the supplied path, not their log density.
                        load_slice(p[0], shapes[0], Some(0), t - 1, target)?;
                    } else {
                        load_slice(
                            &output[(t - 1) * size..t * size],
                            shapes[0],
                            None,
                            0,
                            target,
                        )?;
                    }
                } else if axis.is_some() {
                    load_slice(p[j + shift], shapes[j + shift], axis, t, target)?;
                }
            }
            body.execute(rng.as_deref_mut())?;
            let value = &body.values[body.outputs[0]];
            if self.density {
                logp += value[0];
            } else {
                output[t * size..(t + 1) * size].copy_from_slice(value);
            }
        }
        if self.density {
            output[0] = logp;
        }
        Ok(())
    }
}

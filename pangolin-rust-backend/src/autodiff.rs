//! Differentiate native programs during preparation, never during numerical evaluation.
use crate::distributions::Dist;
use crate::evaluator::{Evaluator, Instruction, Loop, Op};
use crate::probability::{Mode, Truncation};
use crate::tensor::{error, Det};
use pyo3::PyResult;
use std::collections::HashMap;

// Evaluate the argument expressions before borrowing the builder for the operation.
macro_rules! e {
    ($b:ident, $op:ident $(, $arg:expr)*) => {{ let args=[$($arg),*]; $b.det(Det::$op,&args)? }};
}

mod rules;

#[derive(Default)]
struct Builder {
    instructions: Vec<Instruction>,
    values: Vec<Vec<f64>>,
    programs: Vec<Evaluator>,
    shared: HashMap<(Pure, Vec<usize>, Vec<usize>), usize>,
}

#[derive(PartialEq, Eq, Hash)]
enum Pure {
    Constant(Vec<u64>),
    Det(Det),
    Elementwise(Det),
    Linear(Vec<(usize, usize)>),
    LogProb(Dist),
    Probability(Dist, bool),
    CdfDerivative(Dist, Vec<usize>),
    Polygamma(usize),
    LogDet,
    Softplus,
    Less,
    Select,
    Scatter,
    Orient,
}

impl Builder {
    fn add(&mut self, op: Op, parents: Vec<usize>, shape: Vec<usize>, data: Vec<f64>) -> usize {
        let key = match &op {
            Op::Constant => Some(Pure::Constant(data.iter().map(|v| v.to_bits()).collect())),
            Op::Det(d) => Some(Pure::Det(*d)),
            Op::Elementwise(d) => Some(Pure::Elementwise(*d)),
            Op::Linear(indices) => Some(Pure::Linear(indices.clone())),
            Op::LogProb(d) => Some(Pure::LogProb(*d)),
            Op::Probability(d, q) => Some(Pure::Probability(*d, *q)),
            Op::CdfDerivative(d, orders) => Some(Pure::CdfDerivative(*d, orders.clone())),
            Op::Polygamma(n) => Some(Pure::Polygamma(*n)),
            Op::LogDet => Some(Pure::LogDet),
            Op::Softplus => Some(Pure::Softplus),
            Op::Less => Some(Pure::Less),
            Op::Select => Some(Pure::Select),
            Op::Scatter => Some(Pure::Scatter),
            Op::Orient => Some(Pure::Orient),
            _ => None,
        }
        .map(|op| (op, parents.clone(), shape.clone()));
        if let Some(ref key) = key {
            if let Some(slot) = self.shared.get(key) {
                return *slot;
            }
        }
        let slot = self.instructions.len();
        if let Some(key) = key {
            self.shared.insert(key, slot);
        }
        self.instructions.push(Instruction {
            op,
            parents,
            shape: shape.clone(),
        });
        self.values.push(if data.is_empty() {
            vec![0.0; shape.iter().product()]
        } else {
            data
        });
        slot
    }
    fn constant(&mut self, value: f64) -> usize {
        self.add(Op::Constant, vec![], vec![], vec![value])
    }
    fn is_constant(&self, slot: usize, value: f64) -> bool {
        matches!(self.instructions[slot].op, Op::Constant)
            && self.values[slot].iter().all(|v| *v == value)
    }
    fn det(&mut self, op: Det, parents: &[usize]) -> PyResult<usize> {
        let shape = parents
            .iter()
            .map(|p| self.instructions[*p].shape.clone())
            .max_by_key(|s| s.len())
            .unwrap_or_default();
        // These identities also remove dependencies that vanish in higher derivatives.
        if matches!(op, Det::Add | Det::Mul) {
            if self.is_constant(parents[0], if matches!(op, Det::Mul) { 1.0 } else { 0.0 })
                && self.instructions[parents[1]].shape == shape
            {
                return Ok(parents[1]);
            }
            if self.is_constant(parents[1], if matches!(op, Det::Mul) { 1.0 } else { 0.0 })
                && self.instructions[parents[0]].shape == shape
            {
                return Ok(parents[0]);
            }
        }
        if matches!(op, Det::Mul)
            && (self.is_constant(parents[0], 0.0) || self.is_constant(parents[1], 0.0))
        {
            return Ok(self.zeros(&shape));
        }
        let scalar_op = op.is_scalar();
        if scalar_op && !shape.is_empty() {
            let args: Vec<usize> = parents
                .iter()
                .map(|&p| {
                    if self.instructions[p].shape.is_empty() {
                        self.linear(
                            p,
                            shape.clone(),
                            (0..shape.iter().product()).map(|i| (i, 0)).collect(),
                        )
                    } else {
                        p
                    }
                })
                .collect();
            if args.iter().any(|p| self.instructions[*p].shape != shape) {
                return Err(error("Elementwise shapes differ"));
            }
            return Ok(self.add(Op::Elementwise(op), args, shape, vec![]));
        }
        let shapes: Vec<&[usize]> = parents
            .iter()
            .map(|p| self.instructions[*p].shape.as_slice())
            .collect();
        let shape = op.shape(&shapes)?;
        Ok(self.add(Op::Det(op), parents.to_vec(), shape, vec![]))
    }
    fn zeros(&mut self, shape: &[usize]) -> usize {
        self.add(
            Op::Constant,
            vec![],
            shape.to_vec(),
            vec![0.0; shape.iter().product()],
        )
    }
    fn linear(&mut self, input: usize, shape: Vec<usize>, indices: Vec<(usize, usize)>) -> usize {
        self.add(Op::Linear(indices), vec![input], shape, vec![])
    }
    fn reshape(&mut self, input: usize, shape: Vec<usize>) -> usize {
        if self.instructions[input].shape == shape {
            return input;
        }
        let size: usize = shape.iter().product();
        self.linear(input, shape, (0..size).map(|i| (i, i)).collect())
    }
    fn sum_all(&mut self, input: usize) -> usize {
        let size = self.values[input].len();
        self.linear(input, vec![], (0..size).map(|i| (0, i)).collect())
    }
    fn broadcast(&mut self, input: usize, shape: &[usize]) -> usize {
        if self.instructions[input].shape == shape {
            input
        } else {
            self.linear(
                input,
                shape.to_vec(),
                (0..shape.iter().product()).map(|i| (i, 0)).collect(),
            )
        }
    }
    fn less(&mut self, x: usize, y: usize) -> usize {
        let shape = if self.instructions[x].shape.is_empty() {
            self.instructions[y].shape.clone()
        } else {
            self.instructions[x].shape.clone()
        };
        let x = self.broadcast(x, &shape);
        let y = self.broadcast(y, &shape);
        self.add(Op::Less, vec![x, y], shape, vec![])
    }
    fn select(&mut self, condition: usize, yes: usize, no: usize) -> usize {
        let shape = [condition, yes, no]
            .iter()
            .map(|p| self.instructions[*p].shape.clone())
            .max_by_key(|s| s.len())
            .unwrap_or_default();
        let args = [condition, yes, no]
            .iter()
            .map(|p| self.broadcast(*p, &shape))
            .collect();
        self.add(Op::Select, args, shape, vec![])
    }
    fn neg(&mut self, x: usize) -> PyResult<usize> {
        let minus_one = self.constant(-1.0);
        self.det(Det::Mul, &[minus_one, x])
    }
    fn inline(&mut self, program: &Evaluator, inputs: &[usize]) -> PyResult<usize> {
        let mut slots = vec![0; program.instructions.len()];
        for (&slot, &value) in program.inputs.iter().zip(inputs) {
            slots[slot] = value;
        }
        for (i, instruction) in program.instructions.iter().enumerate() {
            if matches!(instruction.op, Op::Input) {
                continue;
            }
            let parents: Vec<usize> = instruction.parents.iter().map(|p| slots[*p]).collect();
            slots[i] = match instruction.op {
                Op::Call(index) => self.inline(&program.programs[index], &parents)?,
                Op::Loop(ref spec) => {
                    if spec.density {
                        let body = program.programs[spec.program].clone();
                        let mut args = parents.clone();
                        let mut axes = vec![Some(0)];
                        if spec.scan {
                            args[1] = self.previous(args[1], args[0], spec.length)?;
                            axes.push(Some(0));
                            axes.extend_from_slice(&spec.axes[1..]);
                        } else {
                            axes.extend_from_slice(&spec.axes);
                        }
                        let mapped = self.loop_program(body, args, axes, spec.length, false);
                        self.det(Det::Sum(0), &[mapped])?
                    } else {
                        let mut spec = spec.clone();
                        let index = self.programs.len();
                        self.programs.push(program.programs[spec.program].clone());
                        spec.program = index;
                        self.add(Op::Loop(spec), parents, instruction.shape.clone(), vec![])
                    }
                }
                Op::Truncated(ref spec) => self.truncation(spec, &program.programs, &parents)?,
                _ => self.add(
                    instruction.op.clone(),
                    parents,
                    instruction.shape.clone(),
                    if matches!(instruction.op, Op::Constant) {
                        program.values[i].clone()
                    } else {
                        vec![]
                    },
                ),
            };
        }
        Ok(slots[program.outputs[0]])
    }
    fn truncation(
        &mut self,
        spec: &Truncation,
        programs: &[Evaluator],
        p: &[usize],
    ) -> PyResult<usize> {
        if spec.mode == Mode::Sample {
            return Err(error("Cannot differentiate a sampling instruction"));
        }
        let count = usize::from(spec.lower) + usize::from(spec.upper);
        let params = &p[1 + count..];
        let zero = self.constant(0.0);
        let one = self.constant(1.0);
        let mut a = zero;
        let mut b = one;
        if spec.lower {
            let args = std::iter::once(p[1])
                .chain(params.iter().copied())
                .collect::<Vec<_>>();
            a = self.inline(&programs[spec.cdf], &args)?;
        }
        if spec.upper {
            let args = std::iter::once(p[1 + usize::from(spec.lower)])
                .chain(params.iter().copied())
                .collect::<Vec<_>>();
            b = self.inline(&programs[spec.cdf], &args)?;
        }
        let mut bounds = vec![a, b];
        bounds.extend_from_slice(&p[1..1 + count]);
        self.add(
            Op::CheckTruncation(spec.lower, spec.upper),
            bounds,
            vec![],
            vec![],
        );
        let mass = e!(self, Sub, b, a);
        if spec.mode == Mode::Quantile {
            self.add(Op::CheckProbability, vec![p[0]], vec![], vec![]);
            let target = e!(self, Add, a, e!(self, Mul, p[0], mass));
            let args = std::iter::once(target)
                .chain(params.iter().copied())
                .collect::<Vec<_>>();
            return self.inline(&programs[spec.base], &args);
        }
        let mut query = p[0];
        let mut below = zero;
        let mut above = zero;
        if spec.lower {
            below = self.less(p[0], p[1]);
            query = self.select(below, p[1], query);
            if spec.mode == Mode::Cdf {
                let inside = self.less(p[1], p[0]);
                below = e!(self, Sub, one, inside);
            }
        }
        if spec.upper {
            let hi = p[1 + usize::from(spec.lower)];
            above = self.less(hi, p[0]);
            query = self.select(above, hi, query);
            if spec.mode == Mode::Cdf {
                let inside = self.less(p[0], hi);
                above = e!(self, Sub, one, inside);
            }
        }
        let args = std::iter::once(query)
            .chain(params.iter().copied())
            .collect::<Vec<_>>();
        let raw = self.inline(&programs[spec.base], &args)?;
        if spec.mode == Mode::LogProb {
            let result = e!(self, Sub, raw, e!(self, Log, mass));
            let outside = e!(self, Add, below, above);
            let infinity = self.constant(f64::NEG_INFINITY);
            Ok(self.select(outside, infinity, result))
        } else {
            let result = e!(self, Div, e!(self, Sub, raw, a), mass);
            let result = self.select(above, one, result);
            Ok(self.select(below, zero, result))
        }
    }
    fn previous(&mut self, start: usize, sequence: usize, length: usize) -> PyResult<usize> {
        let shape = self.instructions[start].shape.clone();
        let mut initial = vec![1];
        initial.extend_from_slice(&shape);
        let initial = self.reshape(start, initial);
        let mut prefix = vec![length - 1];
        prefix.extend_from_slice(&shape);
        let size = prefix.iter().product();
        let prefix = self.linear(sequence, prefix, (0..size).map(|i| (i, i)).collect());
        self.det(Det::Concatenate(0), &[initial, prefix])
    }
    fn move_axis(&mut self, input: usize, from: usize, to: usize) -> usize {
        if from == to {
            return input;
        }
        let original = self.instructions[input].shape.clone();
        let mut axes: Vec<usize> = (0..original.len()).collect();
        let axis = axes.remove(from);
        axes.insert(to, axis);
        let shape: Vec<usize> = axes.iter().map(|i| original[*i]).collect();
        let mut indices = Vec::new();
        for out in 0..shape.iter().product() {
            let mut rem = out;
            let mut coordinates = vec![0; shape.len()];
            for j in (0..shape.len()).rev() {
                coordinates[axes[j]] = rem % shape[j];
                rem /= shape[j];
            }
            let source = coordinates
                .iter()
                .zip(&original)
                .fold(0, |index, (coord, size)| index * size + coord);
            indices.push((out, source));
        }
        self.linear(input, shape, indices)
    }
    fn reverse_axis(&mut self, input: usize, axis: usize) -> usize {
        let shape = self.instructions[input].shape.clone();
        let width = shape[axis];
        if width <= 1 {
            return input;
        }
        let inner: usize = shape[axis + 1..].iter().product();
        let indices = (0..shape.iter().product())
            .map(|i| {
                (
                    i,
                    (i / (width * inner)) * width * inner
                        + (width - 1 - (i / inner) % width) * inner
                        + i % inner,
                )
            })
            .collect();
        self.linear(input, shape, indices)
    }
    fn loop_program(
        &mut self,
        body: Evaluator,
        parents: Vec<usize>,
        axes: Vec<Option<usize>>,
        length: usize,
        scan: bool,
    ) -> usize {
        let mut shape = vec![length];
        shape.extend_from_slice(body.output_shape());
        let program = self.programs.len();
        self.programs.push(body);
        self.add(
            Op::Loop(Loop {
                program,
                length,
                axes,
                scan,
                density: false,
            }),
            parents,
            shape,
            vec![],
        )
    }
    fn loop_pullbacks(
        &mut self,
        spec: &Loop,
        p: &[usize],
        output: usize,
        g: usize,
        wanted: &[bool],
    ) -> PyResult<Vec<Option<usize>>> {
        let mut results = vec![None; p.len()];
        if !wanted.iter().any(|v| *v) {
            return Ok(results);
        }
        let body = self.programs[spec.program].clone();
        // The reverse recurrence always needs the carry derivative, even when the
        // initial carry is not one of the requested differentiation inputs.
        let targets: Vec<usize> = (0..p.len())
            .filter(|i| wanted[*i] || spec.scan && *i == 0)
            .collect();
        let shapes: Vec<Vec<usize>> = targets
            .iter()
            .map(|i| body.input_shapes()[*i].to_vec())
            .collect();
        let sizes: Vec<usize> = shapes.iter().map(|s| s.iter().product()).collect();
        let packed_size: usize = sizes.iter().sum();
        let gradient = derivative_program(&body, &targets, false, true)?;
        let mapped = if !spec.scan {
            let mut axes = vec![Some(0)];
            axes.extend_from_slice(&spec.axes);
            let args = std::iter::once(g).chain(p.iter().copied()).collect();
            self.loop_program(gradient, args, axes, spec.length, false)
        } else {
            let mut backward = Builder {
                instructions: vec![],
                values: vec![],
                programs: vec![],
                shared: HashMap::new(),
            };
            let accumulator = backward.add(Op::Input, vec![], vec![packed_size], vec![]);
            let weight = backward.add(Op::Input, vec![], body.output_shape().to_vec(), vec![]);
            let body_inputs: Vec<usize> = body
                .input_shapes()
                .iter()
                .map(|s| backward.add(Op::Input, vec![], s.to_vec(), vec![]))
                .collect();
            let carry = backward.linear(
                accumulator,
                shapes[0].clone(),
                (0..sizes[0]).map(|i| (i, i)).collect(),
            );
            let cotangent = e!(backward, Add, weight, carry);
            let arguments = std::iter::once(cotangent)
                .chain(body_inputs.iter().copied())
                .collect::<Vec<_>>();
            let local = backward.inline(&gradient, &arguments)?;
            let mask: Vec<f64> = targets
                .iter()
                .zip(&sizes)
                .flat_map(|(&i, &size)| {
                    vec![
                        if i > 0 && spec.axes[i].is_none() {
                            1.0
                        } else {
                            0.0
                        };
                        size
                    ]
                })
                .collect();
            let mask = backward.add(Op::Constant, vec![], vec![packed_size], mask);
            let result = e!(backward, Add, local, e!(backward, Mul, mask, accumulator));
            let signature = std::iter::once(accumulator)
                .chain(std::iter::once(weight))
                .chain(body_inputs)
                .collect();
            let backward = backward.finish(signature, result);
            let initial = self.zeros(&[packed_size]);
            let weights = self.reverse_axis(g, 0);
            let previous = self.previous(p[0], output, spec.length)?;
            let previous = self.reverse_axis(previous, 0);
            let mut args = vec![initial, weights, previous];
            let mut axes = vec![None, Some(0), Some(0)];
            for (j, &input) in p.iter().enumerate().skip(1) {
                args.push(if let Some(axis) = spec.axes[j] {
                    self.reverse_axis(input, axis)
                } else {
                    input
                });
                axes.push(spec.axes[j]);
            }
            self.loop_program(backward, args, axes, spec.length, true)
        };
        let mut offset = 0;
        for ((&i, shape), &size) in targets.iter().zip(&shapes).zip(&sizes) {
            if wanted[i] {
                let result = if spec.scan && (i == 0 || spec.axes[i].is_none()) {
                    let start = (spec.length - 1) * packed_size + offset;
                    self.linear(
                        mapped,
                        shape.clone(),
                        (0..size).map(|j| (j, start + j)).collect(),
                    )
                } else {
                    let mut stacked = vec![spec.length];
                    stacked.extend_from_slice(shape);
                    let indices = (0..spec.length)
                        .flat_map(|t| {
                            (0..size).map(move |j| (t * size + j, t * packed_size + offset + j))
                        })
                        .collect();
                    let result = self.linear(mapped, stacked, indices);
                    let result = if spec.scan {
                        self.reverse_axis(result, 0)
                    } else {
                        result
                    };
                    match spec.axes[i] {
                        Some(axis) => self.move_axis(result, 0, axis),
                        None => self.det(Det::Sum(0), &[result])?,
                    }
                };
                results[i] = Some(result);
            }
            offset += size;
        }
        Ok(results)
    }
    fn finish(self, inputs: Vec<usize>, output: usize) -> Evaluator {
        // Retain the input signature, but do not execute unused primal or derivative instructions.
        let mut live = vec![false; self.instructions.len()];
        live[output] = true;
        for (i, instruction) in self.instructions.iter().enumerate() {
            if matches!(
                instruction.op,
                Op::LogProb(_)
                    | Op::Probability(_, _)
                    | Op::Orient
                    | Op::CheckTruncation(_, _)
                    | Op::CheckProbability
            ) {
                live[i] = true;
            }
        }
        for &i in &inputs {
            live[i] = true;
        }
        for i in (0..live.len()).rev() {
            if live[i] {
                for &p in &self.instructions[i].parents {
                    live[p] = true;
                }
            }
        }
        let mut slots = vec![0; live.len()];
        let mut instructions = Vec::new();
        let mut values = Vec::new();
        for (i, mut instruction) in self.instructions.into_iter().enumerate() {
            if !live[i] {
                continue;
            }
            slots[i] = instructions.len();
            instruction.parents = instruction.parents.iter().map(|p| slots[*p]).collect();
            instructions.push(instruction);
            values.push(self.values[i].clone());
        }
        Evaluator {
            instructions,
            values,
            inputs: inputs.iter().map(|i| slots[*i]).collect(),
            outputs: vec![slots[output]],
            factors: vec![],
            corrections: vec![],
            programs: self.programs,
            expression_gradient: None,
            density_gradient: None,
        }
    }
}

/// Return a program taking [cotangent, original inputs...] and producing input argnum's gradient.
/// Calls are expanded before differentiation; generated loops retain reusable program bodies.
pub(crate) fn vjp_program(program: &Evaluator, argnum: usize) -> PyResult<Evaluator> {
    if program.outputs.len() != 1 || argnum >= program.inputs.len() {
        return Err(error("Invalid VJP program or argument"));
    }
    derivative_program(program, &[argnum], false, false)
}

/// Preserve the input signature and return [scalar value, flattened input gradients].
/// The numerical APIs cache this program and unpack its output into the original shapes.
pub(crate) fn gradient_program(program: &Evaluator) -> PyResult<Evaluator> {
    gradient_program_for_inputs(program, &(0..program.inputs.len()).collect::<Vec<_>>())
}

/// Preserve every input while differentiating only the selected arguments.
pub(crate) fn gradient_program_for_inputs(
    program: &Evaluator,
    targets: &[usize],
) -> PyResult<Evaluator> {
    if targets.iter().any(|&i| i >= program.inputs.len()) {
        return Err(error("Invalid gradient argument"));
    }
    derivative_program(program, targets, true, true)
}

fn derivative_program(
    program: &Evaluator,
    targets: &[usize],
    with_value: bool,
    packed: bool,
) -> PyResult<Evaluator> {
    let mut b = Builder {
        instructions: vec![],
        values: vec![],
        programs: vec![],
        shared: HashMap::new(),
    };
    let cotangent = if with_value {
        b.constant(1.0)
    } else {
        b.add(Op::Input, vec![], program.output_shape().to_vec(), vec![])
    };
    let inputs: Vec<usize> = program
        .input_shapes()
        .iter()
        .map(|s| b.add(Op::Input, vec![], s.to_vec(), vec![]))
        .collect();
    let output = b.inline(program, &inputs)?;
    let count = b.instructions.len();
    let mut dependent = vec![false; count];
    for &argnum in targets {
        dependent[inputs[argnum]] = true;
    }
    for i in 0..count {
        dependent[i] |= b.instructions[i].parents.iter().any(|p| dependent[*p]);
    }
    let mut gradients = vec![None; count];
    gradients[output] = Some(cotangent);
    for i in (0..count).rev() {
        let Some(g) = gradients[i] else {
            continue;
        };
        let instruction = b.instructions[i].clone();
        let wanted: Vec<bool> = instruction.parents.iter().map(|p| dependent[*p]).collect();
        let contributions = if let Op::Loop(ref spec) = instruction.op {
            b.loop_pullbacks(spec, &instruction.parents, i, g, &wanted)?
        } else {
            instruction
                .parents
                .iter()
                .enumerate()
                .map(|(j, _)| {
                    if wanted[j] {
                        b.pullback(&instruction, i, g, j).map(Some)
                    } else {
                        Ok(None)
                    }
                })
                .collect::<PyResult<Vec<_>>>()?
        };
        for (&p, contribution) in instruction.parents.iter().zip(contributions) {
            let Some(contribution) = contribution else {
                continue;
            };
            gradients[p] = Some(match gradients[p] {
                None => contribution,
                Some(previous) => b.det(Det::Add, &[previous, contribution])?,
            });
        }
    }
    let mut results = vec![];
    if with_value {
        results.push(b.reshape(output, vec![1]));
    }
    for &argnum in targets {
        let result =
            gradients[inputs[argnum]].unwrap_or_else(|| b.zeros(program.input_shapes()[argnum]));
        results.push(if packed {
            let size = b.values[result].len();
            b.reshape(result, vec![size])
        } else {
            result
        });
    }
    let result = match results.len() {
        0 => b.zeros(&[0]),
        1 => results[0],
        _ => b.det(Det::Concatenate(0), &results)?,
    };
    let signature = if with_value {
        inputs
    } else {
        [vec![cotangent], inputs].concat()
    };
    Ok(b.finish(signature, result))
}

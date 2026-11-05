//! Fixed-step HMC using a prepared [log density, gradient...] program.
use crate::evaluator::Evaluator;
use crate::tensor::error;
use pyo3::PyResult;
use rand::{rngs::StdRng, Rng, SeedableRng};
use rand_distr::StandardNormal;

/// Current position, cached target values, and reusable transition buffers.
pub(crate) struct State {
    pub(crate) position: Vec<f64>,
    pub(crate) logp: f64,
    gradient: Vec<f64>,
    proposal: Vec<f64>,
    momentum: Vec<f64>,
    step_size: f64,
}

/// Transition diagnostics, excluding initialization or explicit cache refreshes.
pub(crate) struct Info {
    pub(crate) accepted: bool,
    pub(crate) acceptance_probability: f64,
    pub(crate) num_integration_steps: usize,
    pub(crate) num_gradient_evaluations: usize,
}

/// Initialize HMC at a finite position with a positive, finite step size.
pub(crate) fn init(program: &mut Evaluator, position: Vec<f64>, step_size: f64) -> PyResult<State> {
    let size: usize = program
        .inputs
        .iter()
        .map(|&i| program.values[i].len())
        .sum();
    if size == 0 {
        return Err(error("Need at least one latent coordinate"));
    }
    if position.len() != size {
        return Err(error("Initial position has the wrong size"));
    }
    if !step_size.is_finite() || step_size <= 0.0 {
        return Err(error("step_size must be finite and positive"));
    }
    let mut state = State {
        proposal: position.clone(),
        position,
        logp: 0.0,
        gradient: vec![0.0; size],
        momentum: vec![0.0; size],
        step_size,
    };
    refresh(program, &mut state)?;
    Ok(state)
}

/// Refresh density and gradient after another kernel changes the position or target inputs.
/// The program and position must retain their original input shapes.
pub(crate) fn refresh(program: &mut Evaluator, state: &mut State) -> PyResult<()> {
    if state.position.len() != state.gradient.len() {
        return Err(error("Position has the wrong size"));
    }
    let mut evaluations = 0;
    let result = evaluate(program, &state.position, &mut evaluations)?;
    state.logp = result[0];
    state.gradient.copy_from_slice(&result[1..]);
    Ok(())
}

/// Apply one Metropolis-corrected HMC transition, preserving the state on rejection.
/// Call refresh first if another kernel has changed the position or target inputs.
pub(crate) fn step(program: &mut Evaluator, state: &mut State, rng: &mut StdRng) -> Info {
    // Inverse-length probabilities allocate equal expected leapfrog work.
    let steps = match rng.random_range(0..31) {
        0..=24 => 5,
        25..=29 => 25,
        _ => 125,
    };
    for p in &mut state.momentum {
        *p = rng.sample(StandardNormal);
    }
    let initial_kinetic = 0.5 * state.momentum.iter().map(|p| p * p).sum::<f64>();
    state.proposal.copy_from_slice(&state.position);
    let mut evaluations = 0;
    let proposed = leapfrog(
        program,
        &mut state.proposal,
        &mut state.momentum,
        &state.gradient,
        state.step_size,
        steps,
        &mut evaluations,
    );
    let mut probability = 0.0;
    if let Ok(proposed_logp) = proposed {
        let kinetic = 0.5 * state.momentum.iter().map(|p| p * p).sum::<f64>();
        let ratio = proposed_logp - state.logp + initial_kinetic - kinetic;
        if kinetic.is_finite() && ratio.is_finite() {
            probability = ratio.min(0.0).exp();
        }
    }
    let accepted = rng.random::<f64>() < probability;
    if accepted {
        std::mem::swap(&mut state.position, &mut state.proposal);
        state.logp = proposed.unwrap();
        state
            .gradient
            .copy_from_slice(&program.values[program.outputs[0]][1..]);
    }
    Info {
        accepted,
        acceptance_probability: probability,
        num_integration_steps: steps,
        num_gradient_evaluations: evaluations,
    }
}

pub(crate) fn sample(
    program: &mut Evaluator,
    position: Vec<f64>,
    num_samples: usize,
    step_size: f64,
    seed: u64,
) -> PyResult<(Vec<Vec<f64>>, Vec<bool>, Vec<f64>, Vec<usize>, Vec<usize>)> {
    let mut state = init(program, position, step_size)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut draws = Vec::with_capacity(num_samples);
    let mut accepted = Vec::with_capacity(num_samples);
    let mut probabilities = Vec::with_capacity(num_samples);
    let mut lengths = Vec::with_capacity(num_samples);
    let mut gradient_counts = Vec::with_capacity(num_samples);
    for _ in 0..num_samples {
        let info = step(program, &mut state, &mut rng);
        draws.push(state.position.clone());
        accepted.push(info.accepted);
        probabilities.push(info.acceptance_probability);
        lengths.push(info.num_integration_steps);
        gradient_counts.push(info.num_gradient_evaluations);
    }
    Ok((draws, accepted, probabilities, lengths, gradient_counts))
}

// Input array shapes stay fixed; only their flattened contents change per step.
fn evaluate<'a>(
    program: &'a mut Evaluator,
    position: &[f64],
    evaluations: &mut usize,
) -> PyResult<&'a [f64]> {
    if position.iter().any(|v| !v.is_finite()) {
        return Err(error("Inputs must be finite"));
    }
    let mut offset = 0;
    for &slot in &program.inputs {
        let size = program.values[slot].len();
        program.values[slot].copy_from_slice(&position[offset..offset + size]);
        offset += size;
    }
    program.execute(None)?;
    *evaluations += 1;
    let result = &program.values[program.outputs[0]];
    if result.iter().any(|v| !v.is_finite()) {
        return Err(error(
            "HMC requires a finite log density and latent gradient",
        ));
    }
    Ok(result)
}

fn leapfrog(
    program: &mut Evaluator,
    position: &mut [f64],
    momentum: &mut [f64],
    gradient: &[f64],
    step_size: f64,
    steps: usize,
    evaluations: &mut usize,
) -> PyResult<f64> {
    for (p, g) in momentum.iter_mut().zip(gradient) {
        *p += 0.5 * step_size * g;
    }
    let mut logp = 0.0;
    for step in 0..steps {
        for (q, p) in position.iter_mut().zip(momentum.iter()) {
            *q += step_size * p;
        }
        let result = evaluate(program, position, evaluations)?;
        logp = result[0];
        let weight = if step + 1 == steps { 0.5 } else { 1.0 };
        for (p, g) in momentum.iter_mut().zip(&result[1..]) {
            *p += weight * step_size * g;
        }
    }
    Ok(logp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evaluator::{Instruction, Op};
    use crate::tensor::Det;

    // A packed [log density, gradient] evaluator for a one-dimensional Gaussian.
    fn gaussian(mean: f64) -> Evaluator {
        let scalar = |op, parents| Instruction {
            op,
            parents,
            shape: vec![1],
        };
        Evaluator {
            instructions: vec![
                scalar(Op::Input, vec![]),
                scalar(Op::Constant, vec![]),
                scalar(Op::Det(Det::Sub), vec![0, 1]),
                scalar(Op::Det(Det::Mul), vec![2, 2]),
                scalar(Op::Constant, vec![]),
                scalar(Op::Det(Det::Mul), vec![3, 4]),
                scalar(Op::Constant, vec![]),
                scalar(Op::Det(Det::Mul), vec![2, 6]),
                Instruction {
                    op: Op::Det(Det::Concatenate(0)),
                    parents: vec![5, 7],
                    shape: vec![2],
                },
            ],
            values: vec![
                vec![0.0],
                vec![mean],
                vec![0.0],
                vec![0.0],
                vec![-0.5],
                vec![0.0],
                vec![-1.0],
                vec![0.0],
                vec![0.0; 2],
            ],
            inputs: vec![0],
            outputs: vec![8],
            factors: vec![],
            corrections: vec![],
            programs: vec![],
            expression_gradient: None,
            density_gradient: None,
        }
    }

    #[test]
    fn refresh_matches_reinitialization_after_another_kernel_changes_the_target() {
        let mut program = gaussian(0.0);
        let mut state = init(&mut program, vec![0.25], 0.3).unwrap();
        let buffers = (
            state.gradient.as_ptr(),
            state.proposal.as_ptr(),
            state.momentum.as_ptr(),
        );
        // Stand in for an intervening kernel changing both the position and conditioning values.
        state.position[0] = 0.75;
        program.values[1][0] = 2.0;
        refresh(&mut program, &mut state).unwrap();
        assert_eq!(state.logp, -0.5 * 1.25 * 1.25);
        assert_eq!(state.gradient, vec![1.25]);
        assert_eq!(
            buffers,
            (
                state.gradient.as_ptr(),
                state.proposal.as_ptr(),
                state.momentum.as_ptr()
            )
        );

        let mut fresh_program = gaussian(2.0);
        let mut fresh_state = init(&mut fresh_program, vec![0.75], 0.3).unwrap();
        let mut rng = StdRng::seed_from_u64(17);
        let mut fresh_rng = StdRng::seed_from_u64(17);
        for _ in 0..20 {
            let actual = step(&mut program, &mut state, &mut rng);
            let expected = step(&mut fresh_program, &mut fresh_state, &mut fresh_rng);
            assert_eq!(state.position, fresh_state.position);
            assert_eq!(state.logp, fresh_state.logp);
            assert_eq!(state.gradient, fresh_state.gradient);
            assert_eq!(actual.accepted, expected.accepted);
            assert_eq!(
                actual.acceptance_probability,
                expected.acceptance_probability
            );
            assert_eq!(actual.num_integration_steps, expected.num_integration_steps);
            assert_eq!(
                actual.num_gradient_evaluations,
                expected.num_gradient_evaluations
            );
        }
    }

    #[test]
    fn intervening_density_evaluations_do_not_corrupt_the_cached_state() {
        let mut program = gaussian(0.0);
        let mut state = init(&mut program, vec![0.25], 0.3).unwrap();
        program.run(&[vec![9.0]], None).unwrap();
        let mut reference_program = gaussian(0.0);
        let mut reference = init(&mut reference_program, vec![0.25], 0.3).unwrap();
        step(&mut program, &mut state, &mut StdRng::seed_from_u64(21));
        step(
            &mut reference_program,
            &mut reference,
            &mut StdRng::seed_from_u64(21),
        );
        assert_eq!(state.position, reference.position);
        assert_eq!(state.logp, reference.logp);
        assert_eq!(state.gradient, reference.gradient);
    }
}

//! Sequential discrete Metropolis sweeps followed by the shared HMC transition.
use crate::evaluator::Evaluator;
use crate::hmc;
use crate::tensor::error;
use pyo3::PyResult;
use rand::{rngs::StdRng, Rng, SeedableRng};

const MAX_COUNT: f64 = 9007199254740991.0;

enum Proposal {
    Uniform {
        slot: usize,
        entry: usize,
        size: usize,
    },
    Poisson {
        slot: usize,
        entry: usize,
    },
    Multinomial {
        slot: usize,
        start: usize,
        categories: usize,
    },
}

/// Round a scale move, returning the original count if the reverse move fails.
fn scale_count(value: f64, scale: f64, multiply: bool) -> f64 {
    let (proposed, reverse) = if multiply {
        let proposed = (value * scale).round();
        (proposed, (proposed / scale).round())
    } else {
        let proposed = (value / scale).round();
        (proposed, (proposed * scale).round())
    };
    if reverse == value && (0.0..=MAX_COUNT).contains(&proposed) {
        proposed
    } else {
        value
    }
}

/// Evaluate the proposed state and update the cached density only on acceptance.
fn accept(program: &mut Evaluator, logp: &mut f64, rng: &mut StdRng) -> bool {
    let threshold = rng.random::<f64>().ln();
    if let Ok(value) = program.execute(None).map(|_| program.total()) {
        if value.is_finite() && threshold < value - *logp {
            *logp = value;
            return true;
        }
    }
    false
}

/// Sweep scalar entries and count vectors, caching only the accepted joint log density.
fn sweep(
    program: &mut Evaluator,
    proposals: &[Proposal],
    logp: &mut f64,
    rng: &mut StdRng,
) -> usize {
    let mut accepted = 0;
    for proposal in proposals {
        match *proposal {
            Proposal::Uniform { slot, entry, size } => {
                if size == 1 {
                    continue;
                }
                let old = program.values[slot][entry];
                let draw = rng.random_range(0..size - 1);
                program.values[slot][entry] = (draw + usize::from(draw >= old as usize)) as f64;
                if accept(program, logp, rng) {
                    accepted += 1;
                } else {
                    program.values[slot][entry] = old;
                }
            }
            Proposal::Poisson { slot, entry } => {
                let old = program.values[slot][entry];
                let proposed = if rng.random::<bool>() {
                    old + if rng.random::<bool>() { 1.0 } else { -1.0 }
                } else {
                    let scale = 2.0_f64.powf(rng.random::<f64>() * 0.5);
                    scale_count(old, scale, rng.random())
                };
                if proposed == old || !(0.0..=MAX_COUNT).contains(&proposed) {
                    continue;
                }
                program.values[slot][entry] = proposed;
                if accept(program, logp, rng) {
                    accepted += 1;
                } else {
                    program.values[slot][entry] = old;
                }
            }
            Proposal::Multinomial {
                slot,
                start,
                categories,
            } => {
                if categories < 2 {
                    continue;
                }
                for _ in 0..categories {
                    let first = rng.random_range(0..categories);
                    let second = rng.random_range(0..categories - 1);
                    let i = start + first;
                    let j = start + second + usize::from(second >= first);
                    let old_i = program.values[slot][i];
                    let old_j = program.values[slot][j];
                    let total = old_i + old_j;
                    if total == 0.0 {
                        continue;
                    }
                    let delta = if rng.random::<bool>() {
                        if rng.random::<bool>() {
                            1
                        } else {
                            -1
                        }
                    } else {
                        let width = total.sqrt().ceil().min(total) as i64;
                        rng.random_range(-width..=width)
                    } as f64;
                    if delta == 0.0 || old_i + delta < 0.0 || old_j - delta < 0.0 {
                        continue;
                    }
                    program.values[slot][i] = old_i + delta;
                    program.values[slot][j] = old_j - delta;
                    if accept(program, logp, rng) {
                        accepted += 1;
                    } else {
                        program.values[slot][i] = old_i;
                        program.values[slot][j] = old_j;
                    }
                }
            }
        }
    }
    accepted
}

/// Sample with continuous inputs first and discrete inputs afterward.
/// The gradient program returns [log density, continuous gradients] with the same full
/// input signature; it is None only when count is zero. Restore its signature on exit.
pub(crate) fn sample(
    density: &mut Evaluator,
    mut gradient: Option<&mut Evaluator>,
    initial: Vec<Vec<f64>>,
    count: usize,
    support_sizes: &[Option<usize>],
    multinomial_categories: &[usize],
    num_samples: usize,
    step_size: f64,
    seed: u64,
) -> PyResult<(
    Vec<Vec<f64>>,
    Vec<bool>,
    Vec<f64>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
)> {
    if !step_size.is_finite() || step_size <= 0.0 {
        return Err(error("step_size must be finite and positive"));
    }
    if count > density.inputs.len() {
        return Err(error("Invalid continuous input count"));
    }
    density.forward(&initial, None)?;
    let mut logp = density.total();
    if !logp.is_finite() {
        return Err(error("Initial joint log density must be finite"));
    }
    if multinomial_categories.len() != density.inputs.len() - count {
        return Err(error("Wrong number of multinomial category counts"));
    }
    let mut proposals = vec![];
    let mut sizes = support_sizes.iter();
    for (&slot, &categories) in density.inputs[count..].iter().zip(multinomial_categories) {
        if categories > 0 && density.instructions[slot].shape.last() != Some(&categories) {
            return Err(error(
                "Multinomial categories must match the last input axis",
            ));
        }
        let mut group_size = 0;
        for entry in 0..density.values[slot].len() {
            let size = *sizes
                .next()
                .ok_or_else(|| error("Wrong number of support sizes"))?;
            let value = density.values[slot][entry];
            if value.fract() != 0.0 || value < 0.0 || value > MAX_COUNT {
                return Err(error(
                    "Discrete initial values must be integers in their support",
                ));
            }
            let Some(size) = size else {
                if categories != 0 {
                    return Err(error("Multinomial support must be finite"));
                }
                proposals.push(Proposal::Poisson { slot, entry });
                continue;
            };
            if size == 0 || size as u128 > (1u128 << 53) {
                return Err(error(
                    "Support sizes must be positive integers at most 2**53",
                ));
            }
            if value >= size as f64 {
                return Err(error(
                    "Discrete initial values must be integers in their support",
                ));
            }
            if categories == 0 {
                proposals.push(Proposal::Uniform { slot, entry, size });
            } else if entry % categories == 0 {
                group_size = size;
                let sum: f64 = density.values[slot][entry..entry + categories].iter().sum();
                if sum != (size - 1) as f64 {
                    return Err(error("Multinomial initial counts must sum to N"));
                }
                proposals.push(Proposal::Multinomial {
                    slot,
                    start: entry,
                    categories,
                });
            } else if size != group_size {
                return Err(error("Multinomial entries must share the same fixed N"));
            }
        }
    }
    if sizes.next().is_some() {
        return Err(error("Wrong number of support sizes"));
    }
    let continuous: Vec<f64> = initial[..count].iter().flatten().copied().collect();
    let discrete_gradient_slots = if let Some(program) = gradient.as_deref_mut() {
        if program.inputs.len() != density.inputs.len()
            || program
                .inputs
                .iter()
                .zip(&density.inputs)
                .any(|(&g, &d)| program.values[g].len() != density.values[d].len())
        {
            return Err(error("Gradient input shapes must match the joint density"));
        }
        for (&slot, value) in program.inputs.iter().zip(&initial) {
            program.values[slot].copy_from_slice(value);
        }
        program.inputs.split_off(count)
    } else {
        vec![]
    };

    let result = (|| {
        let mut state = if let Some(program) = gradient.as_deref_mut() {
            Some(hmc::init(program, continuous, step_size)?)
        } else {
            None
        };
        let mut rng = StdRng::seed_from_u64(seed);
        let mut draws = Vec::with_capacity(num_samples);
        let mut accepted = Vec::with_capacity(num_samples);
        let mut probabilities = Vec::with_capacity(num_samples);
        let mut lengths = Vec::with_capacity(num_samples);
        let mut gradient_counts = Vec::with_capacity(num_samples);
        let mut discrete_accepted = Vec::with_capacity(num_samples);
        for _ in 0..num_samples {
            // HMC's program may hold a rejected proposal. Reload the retained position explicitly.
            if let Some(state) = state.as_ref() {
                let mut offset = 0;
                for &slot in &density.inputs[..count] {
                    let size = density.values[slot].len();
                    density.values[slot].copy_from_slice(&state.position[offset..offset + size]);
                    offset += size;
                }
            }
            discrete_accepted.push(sweep(density, &proposals, &mut logp, &mut rng));
            if let (Some(state), Some(program)) = (state.as_mut(), gradient.as_deref_mut()) {
                for (&slot, &source) in discrete_gradient_slots.iter().zip(&density.inputs[count..])
                {
                    program.values[slot].copy_from_slice(&density.values[source]);
                }
                hmc::refresh(program, state)?;
                let info = hmc::step(program, state, &mut rng);
                logp = state.logp;
                let mut draw = state.position.clone();
                draw.extend(
                    density.inputs[count..]
                        .iter()
                        .flat_map(|&i| density.values[i].iter().copied()),
                );
                draws.push(draw);
                accepted.push(info.accepted);
                probabilities.push(info.acceptance_probability);
                lengths.push(info.num_integration_steps);
                gradient_counts.push(info.num_gradient_evaluations + 1); // Include the refresh.
            } else {
                draws.push(
                    density
                        .inputs
                        .iter()
                        .flat_map(|&i| density.values[i].iter().copied())
                        .collect(),
                );
                accepted.push(false);
                probabilities.push(0.0);
                lengths.push(0);
                gradient_counts.push(0);
            }
        }
        Ok((
            draws,
            accepted,
            probabilities,
            lengths,
            gradient_counts,
            discrete_accepted,
        ))
    })();
    if let Some(program) = gradient {
        program.inputs.extend(discrete_gradient_slots);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_scale_moves_have_exact_reverses() {
        for value in (0..10000)
            .map(|v| v as f64)
            .chain([MAX_COUNT - 1.0, MAX_COUNT])
        {
            for scale in [1.0, 1.00001, 1.01, 1.1, 1.25, std::f64::consts::SQRT_2] {
                for multiply in [false, true] {
                    let proposed = scale_count(value, scale, multiply);
                    assert!(proposed >= 0.0 && proposed <= MAX_COUNT);
                    assert_eq!(proposed.fract(), 0.0);
                    if proposed != value {
                        assert_eq!(scale_count(proposed, scale, !multiply), value);
                    }
                }
            }
        }
        assert_eq!(scale_count(10.0, std::f64::consts::SQRT_2, true), 14.0);
        assert_eq!(scale_count(14.0, std::f64::consts::SQRT_2, false), 10.0);
        assert_eq!(scale_count(15.0, std::f64::consts::SQRT_2, false), 15.0);
    }
}

use opendp_derive::proven;

use crate::{
    error::{ErrorVariant, Fallible},
    traits::CInterval,
};

#[cfg(test)]
pub(crate) mod test;

/// Return a conservative approximate-DP delta bound for rho-zCDP.
///
/// The implementation is the existing fixed-order zCDP theorem: the search
/// chooses an order, while directed arithmetic keeps the returned delta an
/// upper bound.
#[proven(proof_path = "measures/zcdp/zcdp_delta.tex")]
pub(crate) fn zcdp_delta(rho: f64, epsilon: f64) -> Fallible<f64> {
    super::curves::logspace::log_to_delta_upper(zcdp_log_delta(rho, epsilon)?, 0.0)
}

// Only choose a candidate order. The selected fixed-order theorem certifies
// the bound independently of the search.
fn search_order(upper_log: f64, derivative_negative: impl Fn(f64, f64) -> bool) -> f64 {
    let mut lo = -52.0_f64;
    let mut hi = upper_log;
    loop {
        let mid = lo + (hi - lo) / 2.0;
        if mid == lo || mid == hi {
            break;
        }
        let t = mid.exp2();
        if derivative_negative(t, 1.0 + t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    1.0 + hi.exp2()
}

fn zcdp_order(rho: f64, epsilon: f64) -> f64 {
    // Bound the search to finite orders; also avoid unnecessarily large
    // log-delta intermediates when epsilon is close to f64::MAX.
    let cap = (f64::MAX / epsilon.max(1.0)).log2().min(1023.0);
    search_order(cap, |t, alpha| {
        // Half the derivative avoids overflow from 2 * alpha.
        (t * rho + rho / 2.0 - epsilon / 2.0 + (-alpha.recip()).ln_1p() / 2.0).is_sign_negative()
    })
}

fn zcdp_inverse_order(rho: f64, log_delta: f64) -> f64 {
    let sqrt_rho = rho.sqrt();
    search_order(1023.0, |t, _| {
        // The inverse objective has derivative rho + (ln(1+t)+log_delta)/t^2.
        // Compare square roots to avoid overflow in rho*t^2.
        t * sqrt_rho < (-log_delta - t.ln_1p()).max(0.0).sqrt()
    })
}

/// Log-native evaluation of the same fixed-order theorem as zcdp_delta.
pub(crate) fn zcdp_log_delta(rho: f64, epsilon: f64) -> Fallible<f64> {
    use crate::{measures::rdp_to_approxdp::rdp_log_delta0_on, traits::SInterval};

    if rho.is_nan() || epsilon.is_nan() {
        return fallible!(NumericError, "invalid zCDP conversion parameters");
    }
    if rho < 0.0 {
        return fallible!(FailedMap, "rho ({rho}) must be non-negative");
    }
    if epsilon < 0.0 {
        return fallible!(FailedMap, "epsilon ({epsilon}) must be non-negative");
    }
    if rho.is_infinite() {
        return Ok(0.0);
    }
    if rho == 0.0 || epsilon.is_infinite() {
        return Ok(f64::NEG_INFINITY);
    }

    let order = SInterval::point(zcdp_order(rho, epsilon))?;
    let gamma = (order.clone() * SInterval::point(rho)?)?;
    let bound = rdp_log_delta0_on(order, gamma, SInterval::point(epsilon)?)?;
    Ok(bound
        .min(SInterval::point(0.0)?)
        .upper_f64()?
        .max(-f64::MAX))
}

/// Invert the fixed-order zCDP theorem directly in log-delta space.
fn zcdp_epsilon_from_log_delta(rho: f64, log_delta: f64) -> Fallible<f64> {
    use crate::{measures::rdp_to_approxdp::rdp_epsilon0_log_on, traits::SInterval};

    if rho.is_nan() || log_delta.is_nan() {
        return fallible!(NumericError, "invalid zCDP conversion parameters");
    }
    if rho < 0.0 || log_delta > 0.0 {
        return fallible!(FailedMap, "invalid rho or log-delta budget");
    }
    if rho == 0.0 || log_delta == 0.0 {
        return Ok(0.0);
    }
    if rho.is_infinite() || log_delta.is_infinite() {
        return Ok(f64::INFINITY);
    }

    let order = SInterval::point(zcdp_inverse_order(rho, log_delta))?;
    let gamma = (order.clone() * SInterval::point(rho)?)?;
    let bound = rdp_epsilon0_log_on(order, gamma, SInterval::point(log_delta)?)?;
    match bound.upper_f64() {
        Ok(epsilon) => Ok(epsilon.max(0.0)),
        Err(error) if error.variant == ErrorVariant::Overflow => Ok(f64::INFINITY),
        Err(error) => Err(error),
    }
}

/// Evaluate nondecreasing log-delta budgets at independently certified orders.
pub(crate) fn zcdp_epsilon_batch(rho: f64, targets: &[f64]) -> Fallible<Vec<f64>> {
    let mut best = f64::INFINITY;
    targets
        .iter()
        .map(|&target| {
            best = best.min(zcdp_epsilon_from_log_delta(rho, target)?);
            Ok(best)
        })
        .collect()
}

/// Conservatively combine a converted approximate-DP delta with the source
/// delta carried by its input representation. Callers retain the semantic
/// distinction between RDP and zCDP source deltas; their arithmetic is shared.
pub(crate) fn add_source_delta(conversion_delta: f64, source_delta: f64) -> Fallible<f64> {
    check_delta(conversion_delta)?;
    check_delta(source_delta)?;

    if conversion_delta == 0.0 {
        return Ok(source_delta);
    }
    if source_delta == 0.0 {
        return Ok(conversion_delta);
    }

    Ok(
        (CInterval::point(conversion_delta)? + CInterval::point(source_delta)?)?
            .upper_f64()?
            .min(1.0),
    )
}

fn check_delta(delta: f64) -> Fallible<()> {
    if delta.is_nan() || delta < 0.0 || delta > 1.0 {
        return fallible!(FailedMap, "delta ({delta}) must be between zero and one");
    }
    Ok(())
}

//! Circuit parameters and the angles built from them.
//!
//! A [`Parameter`] is a handle created by
//! [`Circuit::parameter`](crate::Circuit::parameter). Rotation builders take
//! any `impl Into<Angle>`: a plain `f64`, a parameter, or any affine
//! combination such as `2.0 * theta - 0.5 * phi + 0.1`, which keeps gradients
//! exact.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// A circuit parameter: an index into the values passed to
/// [`Circuit::bind`](crate::Circuit::bind).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Parameter(pub(crate) usize);

impl Parameter {
    /// The parameter's position in the value vector.
    pub fn index(self) -> usize {
        self.0
    }
}

/// A rotation angle: a fixed value, a single-parameter affine form
/// `scale·θ + offset`, or a multi-parameter affine sum `Σ scaleᵢ·θᵢ + offset`.
#[derive(Clone, Debug, PartialEq)]
pub enum Angle {
    /// A fixed angle.
    Value(f64),
    /// `scale·θ + offset`.
    Linear {
        /// The parameter θ.
        parameter: Parameter,
        /// Multiplier on θ.
        scale: f64,
        /// Constant added.
        offset: f64,
    },
    /// `Σ scaleᵢ·θᵢ + offset` over two or more distinct parameters.
    LinearSum {
        /// Sorted `(parameter, scale)` pairs with nonzero scales.
        terms: Vec<(Parameter, f64)>,
        /// Constant added.
        offset: f64,
    },
}

impl Angle {
    /// Construct a canonical [`Angle`] from `(parameter, scale)` terms and a
    /// constant `offset`, merging duplicate parameters and dropping exact zeros.
    pub fn from_linear_terms(
        terms: impl IntoIterator<Item = (Parameter, f64)>,
        offset: f64,
    ) -> Self {
        let mut combined: Vec<(Parameter, f64)> = terms.into_iter().collect();
        combined.sort_by_key(|&(p, _)| p);
        let mut merged: Vec<(Parameter, f64)> = Vec::with_capacity(combined.len());
        for (p, s) in combined {
            if let Some(last) = merged.last_mut()
                && last.0 == p
            {
                last.1 += s;
            } else {
                merged.push((p, s));
            }
        }
        merged.retain(|&(_, s)| s != 0.0);
        match merged.as_slice() {
            [] => Angle::Value(offset),
            &[(parameter, scale)] => Angle::Linear {
                parameter,
                scale,
                offset,
            },
            _ => Angle::LinearSum {
                terms: merged,
                offset,
            },
        }
    }

    /// Constant offset term of the angle.
    pub fn offset(&self) -> f64 {
        match self {
            Angle::Value(v) => *v,
            Angle::Linear { offset, .. } | Angle::LinearSum { offset, .. } => *offset,
        }
    }

    /// All `(parameter, scale)` terms of this angle, sorted by parameter index.
    pub fn terms(&self) -> Vec<(Parameter, f64)> {
        match self {
            Angle::Value(_) => Vec::new(),
            &Angle::Linear {
                parameter, scale, ..
            } => vec![(parameter, scale)],
            Angle::LinearSum { terms, .. } => terms.clone(),
        }
    }

    /// The angle for the given parameter values.
    ///
    /// # Panics
    /// Panics if any referenced [`Parameter`] has an index `>= values.len()`.
    pub fn evaluate(&self, values: &[f64]) -> f64 {
        match self {
            Angle::Value(v) => *v,
            Angle::Linear {
                parameter,
                scale,
                offset,
            } => {
                assert!(
                    parameter.0 < values.len(),
                    "parameter index {} out of range for {} values",
                    parameter.0,
                    values.len()
                );
                scale * values[parameter.0] + offset
            }
            Angle::LinearSum { terms, offset } => {
                terms
                    .iter()
                    .map(|&(p, s)| {
                        assert!(
                            p.0 < values.len(),
                            "parameter index {} out of range for {} values",
                            p.0,
                            values.len()
                        );
                        s * values[p.0]
                    })
                    .sum::<f64>()
                    + offset
            }
        }
    }

    fn scale_by(self, k: f64) -> Angle {
        if k == 0.0 {
            let all_finite = match &self {
                Angle::Value(v) => v.is_finite(),
                Angle::Linear { scale, offset, .. } => scale.is_finite() && offset.is_finite(),
                Angle::LinearSum { terms, offset } => {
                    offset.is_finite() && terms.iter().all(|&(_, s)| s.is_finite())
                }
            };
            return Angle::Value(if all_finite { 0.0 } else { f64::NAN });
        }
        match self {
            Angle::Value(v) => Angle::Value(v * k),
            Angle::Linear {
                parameter,
                scale,
                offset,
            } => Angle::Linear {
                parameter,
                scale: scale * k,
                offset: offset * k,
            },
            Angle::LinearSum { mut terms, offset } => {
                for (_, s) in &mut terms {
                    *s *= k;
                }
                Angle::LinearSum {
                    terms,
                    offset: offset * k,
                }
            }
        }
    }

    fn add_angle(self, other: Angle) -> Angle {
        match (self, other) {
            (Angle::Value(a), Angle::Value(b)) => Angle::Value(a + b),
            (
                Angle::Linear {
                    parameter,
                    scale,
                    offset,
                },
                Angle::Value(k),
            )
            | (
                Angle::Value(k),
                Angle::Linear {
                    parameter,
                    scale,
                    offset,
                },
            ) => Angle::Linear {
                parameter,
                scale,
                offset: offset + k,
            },
            (Angle::LinearSum { terms, offset }, Angle::Value(k))
            | (Angle::Value(k), Angle::LinearSum { terms, offset }) => Angle::LinearSum {
                terms,
                offset: offset + k,
            },
            (a, b) => {
                let offset = a.offset() + b.offset();
                let mut terms = a.terms();
                terms.extend(b.terms());
                Angle::from_linear_terms(terms, offset)
            }
        }
    }
}

impl From<f64> for Angle {
    fn from(v: f64) -> Self {
        Angle::Value(v)
    }
}

impl From<Parameter> for Angle {
    fn from(parameter: Parameter) -> Self {
        Angle::Linear {
            parameter,
            scale: 1.0,
            offset: 0.0,
        }
    }
}

impl Mul<f64> for Angle {
    type Output = Angle;
    fn mul(self, k: f64) -> Angle {
        self.scale_by(k)
    }
}

impl Mul<Angle> for f64 {
    type Output = Angle;
    fn mul(self, a: Angle) -> Angle {
        a.scale_by(self)
    }
}

impl Div<f64> for Angle {
    type Output = Angle;
    fn div(self, k: f64) -> Angle {
        self.scale_by(1.0 / k)
    }
}

impl Add<f64> for Angle {
    type Output = Angle;
    fn add(self, k: f64) -> Angle {
        self.add_angle(Angle::Value(k))
    }
}

impl Add<Angle> for f64 {
    type Output = Angle;
    fn add(self, a: Angle) -> Angle {
        Angle::Value(self).add_angle(a)
    }
}

impl Add<Angle> for Angle {
    type Output = Angle;
    fn add(self, other: Angle) -> Angle {
        self.add_angle(other)
    }
}

impl Add<Parameter> for Angle {
    type Output = Angle;
    fn add(self, p: Parameter) -> Angle {
        self.add_angle(Angle::from(p))
    }
}

impl Add<Angle> for Parameter {
    type Output = Angle;
    fn add(self, a: Angle) -> Angle {
        Angle::from(self).add_angle(a)
    }
}

impl Add<Parameter> for Parameter {
    type Output = Angle;
    fn add(self, other: Parameter) -> Angle {
        Angle::from(self).add_angle(Angle::from(other))
    }
}

impl Sub<f64> for Angle {
    type Output = Angle;
    fn sub(self, k: f64) -> Angle {
        self.add_angle(Angle::Value(-k))
    }
}

impl Sub<Angle> for f64 {
    type Output = Angle;
    fn sub(self, a: Angle) -> Angle {
        Angle::Value(self).add_angle(-a)
    }
}

impl Sub<Angle> for Angle {
    type Output = Angle;
    fn sub(self, other: Angle) -> Angle {
        self.add_angle(-other)
    }
}

impl Sub<Parameter> for Angle {
    type Output = Angle;
    fn sub(self, p: Parameter) -> Angle {
        self.add_angle(-Angle::from(p))
    }
}

impl Sub<Angle> for Parameter {
    type Output = Angle;
    fn sub(self, a: Angle) -> Angle {
        Angle::from(self).add_angle(-a)
    }
}

impl Sub<Parameter> for Parameter {
    type Output = Angle;
    fn sub(self, other: Parameter) -> Angle {
        Angle::from(self).add_angle(-Angle::from(other))
    }
}

impl Neg for Angle {
    type Output = Angle;
    fn neg(self) -> Angle {
        self.scale_by(-1.0)
    }
}

impl Mul<f64> for Parameter {
    type Output = Angle;
    fn mul(self, k: f64) -> Angle {
        Angle::from(self) * k
    }
}

impl Mul<Parameter> for f64 {
    type Output = Angle;
    fn mul(self, p: Parameter) -> Angle {
        Angle::from(p) * self
    }
}

impl Div<f64> for Parameter {
    type Output = Angle;
    fn div(self, k: f64) -> Angle {
        Angle::from(self) / k
    }
}

impl Add<f64> for Parameter {
    type Output = Angle;
    fn add(self, k: f64) -> Angle {
        Angle::from(self) + k
    }
}

impl Add<Parameter> for f64 {
    type Output = Angle;
    fn add(self, p: Parameter) -> Angle {
        self + Angle::from(p)
    }
}

impl Sub<f64> for Parameter {
    type Output = Angle;
    fn sub(self, k: f64) -> Angle {
        Angle::from(self) - k
    }
}

impl Sub<Parameter> for f64 {
    type Output = Angle;
    fn sub(self, p: Parameter) -> Angle {
        self - Angle::from(p)
    }
}

impl Neg for Parameter {
    type Output = Angle;
    fn neg(self) -> Angle {
        -Angle::from(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_forms_evaluate() {
        let theta = Parameter(1);
        let values = [0.0, 3.0];
        assert_eq!((2.0 * theta + 0.5).evaluate(&values), 6.5);
        assert_eq!((-theta).evaluate(&values), -3.0);
        assert_eq!((theta - 1.0).evaluate(&values), 2.0);
        assert_eq!(Angle::from(0.25).evaluate(&values), 0.25);
    }

    #[test]
    fn multi_parameter_linear_forms() {
        let a = Parameter(0);
        let b = Parameter(1);
        let values = [2.0, -3.0];
        let expr = 2.0 * a - 0.5 * b + 0.25;
        assert_eq!(expr.evaluate(&values), 2.0 * 2.0 - 0.5 * (-3.0) + 0.25);
        assert_eq!(((a + b) - a), Angle::from(b));
        assert_eq!((a - a), Angle::Value(0.0));
        assert_eq!((0.0 * (a + b)), Angle::Value(0.0));
        assert_eq!((1.0 - (a + 2.0 * b)).evaluate(&values), 1.0 - (2.0 - 6.0));
    }
}

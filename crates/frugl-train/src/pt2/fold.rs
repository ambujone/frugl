//! The values in a graph of PyTorch that depend on neither the tokens nor
//! the params: positions, masks and tables. They are computed here, so that
//! the program can name them.

use super::Sizes;

/// Row-major values.
#[derive(Clone, PartialEq, Debug)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

impl Array {
    /// The array of `shape` with `f` of each index.
    pub fn new(shape: &[usize], mut f: impl FnMut(&[usize]) -> f64) -> Array {
        let n = shape.iter().product();
        let mut at = vec![0; shape.len()];
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(f(&at));
            for k in (0..at.len()).rev() {
                at[k] += 1;
                if at[k] < shape[k] {
                    break;
                }
                at[k] = 0;
            }
        }
        Array {
            shape: shape.to_vec(),
            data,
        }
    }

    /// The value at `at`, an index into a shape that this one broadcasts to,
    /// or NaN if it does not.
    pub fn get(&self, at: &[usize]) -> f64 {
        let Some(skip) = at.len().checked_sub(self.shape.len()) else {
            return f64::NAN;
        };
        let mut place = 0;
        for (&d, &i) in self.shape.iter().zip(&at[skip..]).filter(|(d, _)| **d != 1) {
            if i >= d {
                return f64::NAN;
            }
            place = place * d + i;
        }
        self.data[place]
    }

    pub fn map(&self, f: impl Fn(f64) -> f64) -> Array {
        Array {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| f(v)).collect(),
        }
    }

    /// The one value that all elements have.
    pub fn same(&self) -> Option<f64> {
        let v = *self.data.first()?;
        self.data.iter().all(|&x| x == v).then_some(v)
    }

    /// The array without what it repeats along an axis, which gets the size 1.
    pub fn once(&self) -> Array {
        let mut a = self.clone();
        for d in 0..a.shape.len() {
            let row: usize = a.shape[d + 1..].iter().product();
            let block = row * a.shape[d];
            if block > row
                && a.data
                    .chunks(block)
                    .all(|b| b.chunks(row).all(|r| r == &b[..row]))
            {
                a.data = a
                    .data
                    .chunks(block)
                    .flat_map(|b| b[..row].to_vec())
                    .collect();
                a.shape[d] = 1;
            }
        }
        a
    }

    /// Whether the array shows the last axis of `[.., T, T]` its own place
    /// and the ones before it, by a test of its values. Gives the window: how
    /// many places it shows at most.
    pub fn causal(
        &self,
        shows: impl Fn(f64) -> bool,
        hides: impl Fn(f64) -> bool,
    ) -> Option<usize> {
        let &[.., q, t] = &self.shape[..] else {
            return None;
        };
        if q != t || t < 2 {
            return None;
        }
        // The last row shows as many as the window has.
        let last = &self.data[(t - 1) * t..t * t];
        let window = last.iter().filter(|&&v| shows(v)).count();
        let fits = |(i, &v): (usize, &f64)| {
            let (row, col) = (i / t % t, i % t);
            match col <= row && row - col < window {
                true => shows(v),
                false => hides(v),
            }
        };
        self.data
            .iter()
            .enumerate()
            .all(fits)
            .then_some(window)
            .filter(|&w| w > 0)
    }

    /// An expression for the values if they are one number, count up from 0
    /// or are a geometric series, as the angles of rotary positions are. The
    /// expression has the shape of the values without its axes of size 1.
    pub fn expression(&self, sizes: &Sizes) -> Option<String> {
        if let Some(v) = self.same() {
            return Some(number(v));
        }
        if self.shape.iter().filter(|&&d| d > 1).count() != 1 {
            return None;
        }
        let v = &self.data;
        let n = v.len();
        if v.iter().enumerate().all(|(i, &x)| x == i as f64) {
            return Some(format!("arange({})", sizes.text(n)));
        }
        // Up to the rounding of f32, in which PyTorch made them.
        let near = |f: &dyn Fn(f64) -> f64| {
            let same = |(i, &x): (usize, &f64)| (f(i as f64) - x).abs() <= 3e-7 * x.abs();
            v.iter().enumerate().all(same)
        };
        if v.iter().any(|&x| x <= 0.0 || x.is_infinite()) {
            return None;
        }
        let step = (v[n - 1] / v[0]).ln() / (n - 1) as f64;
        let mut base = (-step * n as f64).exp();
        let whole = (base - base.round()).abs() < 1e-3 * base;
        if whole {
            base = base.round();
        }
        // Any two numbers are a series.
        if n == 2 && !whole {
            return None;
        }
        if base <= 0.0 || !near(&|i| v[0] * (-base.ln() * i / n as f64).exp()) {
            return None;
        }
        let series = format!("exp(arange({n}) * (-log({}) / {n}))", number(base));
        Some(match v[0] == 1.0 {
            true => series,
            false => format!("{} * {series}", number(v[0])),
        })
    }
}

/// `v` as a float of a program, with the fewest digits that give the f32.
pub fn number(v: f64) -> String {
    if v.is_infinite() {
        return if v > 0.0 { "-log(0.0)" } else { "log(0.0)" }.into();
    }
    if v.abs() == f32::MAX as f64 {
        // Its fewest digits round up, to more than PyTorch takes as an f32.
        return if v > 0.0 {
            "3.4028234e38"
        } else {
            "-3.4028234e38"
        }
        .into();
    }
    if v as f32 as f64 == v {
        format!("{:?}", v as f32)
    } else {
        format!("{v:?}")
    }
}

/// The shape that `shapes` broadcast to.
pub fn broadcast(shapes: &[&[usize]]) -> Option<Vec<usize>> {
    let rank = shapes.iter().map(|s| s.len()).max()?;
    let mut out = vec![1; rank];
    for s in shapes {
        for (o, &d) in out[rank - s.len()..].iter_mut().zip(*s) {
            match (*o, d) {
                (_, 1) => {}
                (1, _) => *o = d,
                (o, d) if o == d => {}
                _ => return None,
            }
        }
    }
    Some(out)
}

/// Joins `parts` along `axis`.
pub fn concat(parts: &[&Array], axis: usize, shape: &[usize]) -> Array {
    Array::new(shape, |at| {
        let mut at = at.to_vec();
        for p in parts {
            if at[axis] < p.shape[axis] {
                return p.get(&at);
            }
            at[axis] -= p.shape[axis];
        }
        f64::NAN
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_number_is_not_rounded_up() {
        for v in [f32::MAX, f32::MIN] {
            let text = number(v as f64);
            assert_eq!(text.parse::<f32>(), Ok(v));
            assert!(text.parse::<f64>().unwrap().abs() <= f32::MAX as f64);
        }
    }

    #[test]
    fn a_mask_that_hides_all_is_not_causal() {
        let seen = |a: Array| a.causal(|v| v == 1.0, |v| v == 0.0);
        assert_eq!(seen(Array::new(&[3, 3], |_| 0.0)), None);
        let window = |w: usize| {
            Array::new(&[3, 3], move |i| {
                (i[1] <= i[0] && i[0] < i[1] + w) as u8 as f64
            })
        };
        assert_eq!(seen(window(2)), Some(2));
        assert_eq!(seen(window(3)), Some(3));
    }

    #[test]
    fn only_a_series_has_an_expression() {
        let series = Array::new(&[4], |i| 2f64.powi(i[0] as i32));
        assert!(series.expression(&Sizes::default()).is_some());
        let mut hole = series.clone();
        hole.data[2] = f64::INFINITY;
        assert_eq!(hole.expression(&Sizes::default()), None);
    }
}

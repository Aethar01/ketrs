//! Pure-Rust Ross–Selinger optimal Clifford+T synthesis (`gridsynth`,
//! arXiv:1403.2975) for axial `Rz(θ)` rotations.
//!
//! Synthesizes any `Rz(θ)` to operator-norm accuracy `<= eps` (up to global
//! phase) using `~3.02 · log₂(1 / eps) + O(1)` T gates in sub-millisecond time
//! with zero external dependencies and stack-allocated `i128` arithmetic.

use super::clifford_t::CTGate;
use crate::gate::Matrix2;
use num_complex::Complex64 as C64;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, FRAC_PI_8, SQRT_2, TAU};

const LAMBDA_F64: f64 = 1.0 + SQRT_2;

/// Double-double (`hi + lo`, ~106-bit / 32-digit significand) for cancellation-free
/// lattice-center and `Z[√2]` real-embedding arithmetic down to `eps = 1e-10`.
#[derive(Clone, Copy, Debug)]
struct Dd(f64, f64);

const DD_SQRT2: Dd = Dd(SQRT_2, -9.667_293_313_452_913e-17);
const DD_FRAC_1_SQRT2: Dd = Dd(FRAC_1_SQRT_2, -4.833_646_656_726_457e-17);
const DD_LAMBDA: Dd = Dd(2.414_213_562_373_095, 1.253_716_717_905_021_8e-16);

impl Dd {
    #[inline]
    fn from_f64(x: f64) -> Self {
        Self(x, 0.0)
    }

    #[inline]
    fn from_i128(n: i128) -> Self {
        let hi = n as f64;
        let lo = (n - (hi as i128)) as f64;
        Self::quick_two_sum(hi, lo)
    }

    #[inline]
    fn quick_two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let e = b - (s - a);
        Self(s, e)
    }

    #[inline]
    fn two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let v = s - a;
        let e = (a - (s - v)) + (b - v);
        Self(s, e)
    }

    #[inline]
    fn two_prod(a: f64, b: f64) -> Self {
        let p = a * b;
        let e = a.mul_add(b, -p);
        Self(p, e)
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        let Self(s, e) = Self::two_sum(self.0, o.0);
        Self::two_sum(s, e + self.1 + o.1)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        self.add(Self(-o.0, -o.1))
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        let Self(p, e) = Self::two_prod(self.0, o.0);
        Self::quick_two_sum(p, e + self.0 * o.1 + self.1 * o.0)
    }

    #[inline]
    fn to_f64(self) -> f64 {
        self.0 + self.1
    }

    #[inline]
    fn round_i128(self) -> i128 {
        self.add(Self::from_f64(0.5)).floor_i128()
    }

    #[inline]
    fn floor_i128(self) -> i128 {
        let f0 = self.0.floor();
        if f0 == self.0 {
            (f0 as i128).saturating_add(self.1.floor() as i128)
        } else {
            f0 as i128
        }
    }

    #[inline]
    fn ceil_i128(self) -> i128 {
        let c0 = self.0.ceil();
        if c0 == self.0 {
            (c0 as i128).saturating_add(self.1.ceil() as i128)
        } else {
            c0 as i128
        }
    }

    #[inline]
    fn recip(self) -> Self {
        let q1 = 1.0 / self.0;
        let r = Self::from_f64(1.0).sub(self.mul(Self::from_f64(q1)));
        let q2 = r.0 / self.0;
        Self::quick_two_sum(q1, q2)
    }

    #[inline]
    fn sqrt(self) -> Self {
        if self.0 <= 0.0 {
            return Self(0.0, 0.0);
        }
        // One Newton step in double-double gives full 106-bit accuracy.
        let x0 = Self::from_f64(self.0.sqrt());
        let diff = self.sub(x0.mul(x0));
        let half_inv = Self::from_f64(0.5 / x0.0);
        x0.add(diff.mul(half_inv))
    }

    fn powi(mut self, p: i32) -> Self {
        if p == 0 {
            return Self::from_f64(1.0);
        }
        let neg = p < 0;
        let mut e = p.unsigned_abs();
        let mut acc = Self::from_f64(1.0);
        while e > 0 {
            if (e & 1) == 1 {
                acc = acc.mul(self);
            }
            e >>= 1;
            if e > 0 {
                self = self.mul(self);
            }
        }
        if neg { acc.recip() } else { acc }
    }
}

/// Element `a + b·√2 ∈ Z[√2]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ZRoot2 {
    a: i128,
    b: i128,
}

impl ZRoot2 {
    const ZERO: Self = Self { a: 0, b: 0 };
    const ONE: Self = Self { a: 1, b: 0 };
    const LAMBDA: Self = Self { a: 1, b: 1 }; // 1 + √2
    const LAMBDA_INV: Self = Self { a: -1, b: 1 }; // √2 - 1

    #[inline]
    const fn new(a: i128, b: i128) -> Self {
        Self { a, b }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.a + o.a, self.b + o.b)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.a - o.a, self.b - o.b)
    }

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.a, -self.b)
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(self.a * o.a + 2 * self.b * o.b, self.a * o.b + self.b * o.a)
    }

    #[inline]
    fn checked_add(self, o: Self) -> Option<Self> {
        Some(Self::new(
            self.a.checked_add(o.a)?,
            self.b.checked_add(o.b)?,
        ))
    }

    #[inline]
    fn checked_mul(self, o: Self) -> Option<Self> {
        let a = self
            .a
            .checked_mul(o.a)?
            .checked_add(2i128.checked_mul(self.b.checked_mul(o.b)?)?)?;
        let b = self
            .a
            .checked_mul(o.b)?
            .checked_add(self.b.checked_mul(o.a)?)?;
        Some(Self::new(a, b))
    }

    #[inline]
    fn conj_sqrt2(self) -> Self {
        Self::new(self.a, -self.b)
    }

    /// Algebraic norm `a² - 2 b² ∈ Z`.
    #[inline]
    fn norm(self) -> Option<i128> {
        let a2 = self.a.checked_mul(self.a)?;
        let b2 = self.b.checked_mul(self.b)?.checked_mul(2)?;
        a2.checked_sub(b2)
    }

    /// Real embedding `a + b·√2` in 106-bit double-double precision.
    #[inline]
    fn to_dd(self) -> Dd {
        Dd::from_i128(self.a).add(Dd::from_i128(self.b).mul(DD_SQRT2))
    }

    /// Real embedding `a + b·√2`.
    #[inline]
    fn to_f64(self) -> f64 {
        self.to_dd().to_f64()
    }

    /// Galois-conjugate embedding `a - b·√2`.
    #[inline]
    fn conj_f64(self) -> f64 {
        self.conj_sqrt2().to_dd().to_f64()
    }

    /// Exact integer positivity check `a + b·√2 > 0` without float rounding error.
    #[inline]
    fn is_nonneg(self) -> bool {
        if self.a >= 0 && self.b >= 0 {
            return true;
        }
        if self.a < 0 && self.b <= 0 {
            return false;
        }
        let a2 = self.a.unsigned_abs().checked_mul(self.a.unsigned_abs());
        let b2 = self
            .b
            .unsigned_abs()
            .checked_mul(self.b.unsigned_abs())
            .and_then(|v| v.checked_mul(2));
        match (a2, b2) {
            (Some(a2), Some(b2)) => {
                if self.a >= 0 {
                    a2 >= b2
                } else {
                    b2 >= a2
                }
            }
            _ => self.to_f64() >= 0.0,
        }
    }

    #[inline]
    fn is_doubly_nonneg(self) -> bool {
        self.is_nonneg() && self.conj_sqrt2().is_nonneg()
    }

    /// Exact division `self / rhs` in `Z[√2]` if `rhs` divides `self`.
    fn div_exact(self, rhs: Self) -> Option<Self> {
        let n = rhs.norm()?;
        if n == 0 {
            return None;
        }
        let conj = rhs.conj_sqrt2();
        let na = self
            .a
            .checked_mul(conj.a)?
            .checked_add(2i128.checked_mul(self.b.checked_mul(conj.b)?)?)?;
        let nb = self
            .a
            .checked_mul(conj.b)?
            .checked_add(self.b.checked_mul(conj.a)?)?;
        if na % n == 0 && nb % n == 0 {
            Some(Self::new(na / n, nb / n))
        } else {
            None
        }
    }
}

/// Element `a + b·ω + c·ω² + d·ω³ ∈ Z[ω]` where `ω = e^{iπ/4}`, `ω⁴ = -1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ZOmega {
    a: i128,
    b: i128,
    c: i128,
    d: i128,
}

impl ZOmega {
    const ZERO: Self = Self {
        a: 0,
        b: 0,
        c: 0,
        d: 0,
    };
    const ONE: Self = Self {
        a: 1,
        b: 0,
        c: 0,
        d: 0,
    };
    #[cfg(test)]
    const I: Self = Self {
        a: 0,
        b: 0,
        c: 1,
        d: 0,
    };
    #[cfg(test)]
    const OMEGA: Self = Self {
        a: 0,
        b: 1,
        c: 0,
        d: 0,
    };

    #[inline]
    const fn new(a: i128, b: i128, c: i128, d: i128) -> Self {
        Self { a, b, c, d }
    }

    #[inline]
    const fn from_zroot2(z: ZRoot2) -> Self {
        // √2 = ω - ω³
        Self::new(z.a, z.b, 0, -z.b)
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.a + o.a, self.b + o.b, self.c + o.c, self.d + o.d)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.a - o.a, self.b - o.b, self.c - o.c, self.d - o.d)
    }

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.a, -self.b, -self.c, -self.d)
    }

    /// Multiply by `ω^m` (`m ∈ 0..8`).
    #[inline]
    fn mul_omega_pow(self, m: u8) -> Self {
        match m & 7 {
            0 => self,
            1 => Self::new(-self.d, self.a, self.b, self.c),
            2 => Self::new(-self.c, -self.d, self.a, self.b),
            3 => Self::new(-self.b, -self.c, -self.d, self.a),
            4 => self.neg(),
            5 => Self::new(self.d, -self.a, -self.b, -self.c),
            6 => Self::new(self.c, self.d, -self.a, -self.b),
            7 => Self::new(self.b, self.c, self.d, -self.a),
            _ => unreachable!(),
        }
    }

    /// Hermitian norm squared `|self|² = self · self* ∈ Z[√2]` (checked against `i128` overflow).
    #[inline]
    fn checked_norm_sqr(self) -> Option<ZRoot2> {
        let a = self
            .a
            .checked_mul(self.a)?
            .checked_add(self.b.checked_mul(self.b)?)?
            .checked_add(self.c.checked_mul(self.c)?)?
            .checked_add(self.d.checked_mul(self.d)?)?;
        let b = self
            .a
            .checked_mul(self.b)?
            .checked_add(self.b.checked_mul(self.c)?)?
            .checked_add(self.c.checked_mul(self.d)?)?
            .checked_sub(self.d.checked_mul(self.a)?)?;
        Some(ZRoot2::new(a, b))
    }

    /// Hermitian norm squared `|self|² = self · self* ∈ Z[√2]`.
    #[inline]
    fn norm_sqr(self) -> ZRoot2 {
        let a = self.a * self.a + self.b * self.b + self.c * self.c + self.d * self.d;
        let b = self.a * self.b + self.b * self.c + self.c * self.d - self.d * self.a;
        ZRoot2::new(a, b)
    }

    #[cfg(test)]
    #[inline]
    fn to_c64(self) -> C64 {
        let re = self.a as f64 + ((self.b - self.d) as f64) * FRAC_1_SQRT_2;
        let im = self.c as f64 + ((self.b + self.d) as f64) * FRAC_1_SQRT_2;
        C64::new(re, im)
    }

    /// Complex embedding `(Re(self), Im(self))` in 106-bit double-double precision.
    #[inline]
    fn to_dd_re_im(self) -> (Dd, Dd) {
        let re = Dd::from_i128(self.a).add(Dd::from_i128(self.b - self.d).mul(DD_FRAC_1_SQRT2));
        let im = Dd::from_i128(self.c).add(Dd::from_i128(self.b + self.d).mul(DD_FRAC_1_SQRT2));
        (re, im)
    }

    /// Galois `√2 ↦ -√2` conjugate embedding `(Re(self•), Im(self•))` in 106-bit double-double.
    #[inline]
    fn bullet_dd_re_im(self) -> (Dd, Dd) {
        let re = Dd::from_i128(self.a).sub(Dd::from_i128(self.b - self.d).mul(DD_FRAC_1_SQRT2));
        let im = Dd::from_i128(self.c).sub(Dd::from_i128(self.b + self.d).mul(DD_FRAC_1_SQRT2));
        (re, im)
    }

    #[inline]
    fn checked_mul(self, o: Self) -> Option<Self> {
        let m = |x: i128, y: i128| x.checked_mul(y);
        let a = m(self.a, o.a)?
            .checked_sub(m(self.b, o.d)?)?
            .checked_sub(m(self.c, o.c)?)?
            .checked_sub(m(self.d, o.b)?)?;
        let b = m(self.a, o.b)?
            .checked_add(m(self.b, o.a)?)?
            .checked_sub(m(self.c, o.d)?)?
            .checked_sub(m(self.d, o.c)?)?;
        let c = m(self.a, o.c)?
            .checked_add(m(self.b, o.b)?)?
            .checked_add(m(self.c, o.a)?)?
            .checked_sub(m(self.d, o.d)?)?;
        let d = m(self.a, o.d)?
            .checked_add(m(self.b, o.c)?)?
            .checked_add(m(self.c, o.b)?)?
            .checked_add(m(self.d, o.a)?)?;
        Some(Self::new(a, b, c, d))
    }

    /// Exact division by `√2 = ω - ω³` if `a ≡ c (mod 2)` and `b ≡ d (mod 2)`.
    #[inline]
    fn div_sqrt2(self) -> Option<Self> {
        if ((self.a ^ self.c) & 1) == 0 && ((self.b ^ self.d) & 1) == 0 {
            Some(Self::new(
                (self.b - self.d) / 2,
                (self.a + self.c) / 2,
                (self.b + self.d) / 2,
                (self.c - self.a) / 2,
            ))
        } else {
            None
        }
    }

    /// Euclidean division (nearest quotient `q ∈ Z[ω]` minimizing `N(self - q·rhs)`).
    ///
    /// Computes the quotient coordinates via 106-bit double-double complex
    /// division on both Galois embeddings `(self/rhs, self•/rhs•)` so it never
    /// overflows `i128` even for 120-bit primes `p` (where `N_{Z[ω]/Z}(π) = p²`),
    /// then evaluates the exact integer remainder `self - q · rhs`.
    fn div_rem(self, rhs: Self) -> Option<(Self, Self)> {
        let (ar, ai) = self.to_dd_re_im();
        let (br, bi) = rhs.to_dd_re_im();
        let denom1 = br.mul(br).add(bi.mul(bi));
        if denom1.0 <= 0.0 {
            return None;
        }
        let inv1 = denom1.recip();
        let z1_re = ar.mul(br).add(ai.mul(bi)).mul(inv1);
        let z1_im = ai.mul(br).sub(ar.mul(bi)).mul(inv1);

        let (abr, abi) = self.bullet_dd_re_im();
        let (bbr, bbi) = rhs.bullet_dd_re_im();
        let denom2 = bbr.mul(bbr).add(bbi.mul(bbi));
        if denom2.0 <= 0.0 {
            return None;
        }
        let inv2 = denom2.recip();
        let z2_re = abr.mul(bbr).add(abi.mul(bbi)).mul(inv2);
        let z2_im = abi.mul(bbr).sub(abr.mul(bbi)).mul(inv2);

        let half = Dd::from_f64(0.5);
        let qa = z1_re.add(z2_re).mul(half).round_i128();
        let qc = z1_im.add(z2_im).mul(half).round_i128();
        let p = z1_re.sub(z2_re).mul(DD_FRAC_1_SQRT2);
        let q = z1_im.sub(z2_im).mul(DD_FRAC_1_SQRT2);
        let qb = p.add(q).mul(half).round_i128();
        let qd = q.sub(p).mul(half).round_i128();

        let quot = Self::new(qa, qb, qc, qd);
        let prod = quot.checked_mul(rhs)?;
        let r = Self::new(
            self.a.checked_sub(prod.a)?,
            self.b.checked_sub(prod.b)?,
            self.c.checked_sub(prod.c)?,
            self.d.checked_sub(prod.d)?,
        );
        Some((quot, r))
    }

    /// Euclidean GCD in `Z[ω]` (which is a Euclidean domain).
    fn gcd(mut a: Self, mut b: Self) -> Option<Self> {
        for _ in 0..256 {
            if b == Self::ZERO {
                return Some(a);
            }
            let (_, r) = a.div_rem(b)?;
            a = b;
            b = r;
        }
        None
    }

    /// Balance `self` by powers of `λ = 1 + √2` so `|self|²` and `(|self|²)•`
    /// have comparable magnitude (preventing unit blow-up during factorization).
    fn balance_unit(mut self) -> Self {
        let lam = Self::from_zroot2(ZRoot2::LAMBDA);
        let lam_inv = Self::from_zroot2(ZRoot2::LAMBDA_INV);
        for _ in 0..64 {
            let (re, im) = self.to_dd_re_im();
            let (bre, bim) = self.bullet_dd_re_im();
            let n1 = re.mul(re).add(im.mul(im)).to_f64();
            let n2 = bre.mul(bre).add(bim.mul(bim)).to_f64();
            if n1 > n2 * (LAMBDA_F64 * LAMBDA_F64) {
                if let Some(next) = self.checked_mul(lam_inv) {
                    self = next;
                } else {
                    break;
                }
            } else if n2 > n1 * (LAMBDA_F64 * LAMBDA_F64) {
                if let Some(next) = self.checked_mul(lam) {
                    self = next;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        self
    }
}

// ---------------------------------------------------------------------------
// 128-bit modular arithmetic, Miller–Rabin primality, and Tonelli–Shanks
// ---------------------------------------------------------------------------

/// `(a * b) % m` without overflow for any `u128` (`m > 0`).
fn mul_mod_u128(mut a: u128, mut b: u128, m: u128) -> u128 {
    a %= m;
    b %= m;
    if let Some(p) = a.checked_mul(b) {
        return p % m;
    }
    let mut res = 0u128;
    while b > 0 {
        if (b & 1) != 0 {
            res = if res >= m - a { res - (m - a) } else { res + a };
        }
        b >>= 1;
        if b > 0 {
            a = if a >= m - a { a - (m - a) } else { a + a };
        }
    }
    res
}

fn pow_mod_u128(mut base: u128, mut exp: u128, m: u128) -> u128 {
    let mut res = 1u128 % m;
    base %= m;
    while exp > 0 {
        if (exp & 1) != 0 {
            res = mul_mod_u128(res, base, m);
        }
        exp >>= 1;
        if exp > 0 {
            base = mul_mod_u128(base, base, m);
        }
    }
    res
}

/// Probabilistic Miller–Rabin primality test with 12 strong bases (deterministic
/// for all 64-bit integers and virtually exact for 120-bit integers).
fn is_probable_prime(n: u128) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL: [u128; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &p in &SMALL {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    let mut d = n - 1;
    let s = d.trailing_zeros();
    d >>= s;
    for &a in &SMALL {
        if a >= n {
            continue;
        }
        let mut x = pow_mod_u128(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = mul_mod_u128(x, x, n);
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

/// Find `r` with `r² ≡ a (mod p)` for an odd prime `p`, using Tonelli–Shanks.
fn sqrt_mod_prime(a: u128, p: u128) -> Option<u128> {
    let a = a % p;
    if a == 0 {
        return Some(0);
    }
    if pow_mod_u128(a, (p - 1) >> 1, p) != 1 {
        return None;
    }
    if p & 3 == 3 {
        return Some(pow_mod_u128(a, (p + 1) >> 2, p));
    }
    let mut q = p - 1;
    let mut s = 0u32;
    while (q & 1) == 0 {
        q >>= 1;
        s += 1;
    }
    let mut z = 2u128;
    while pow_mod_u128(z, (p - 1) >> 1, p) != p - 1 {
        z += 1;
        if z >= p || z > 10_000 {
            return None;
        }
    }
    let mut m = s;
    let mut c = pow_mod_u128(z, q, p);
    let mut t = pow_mod_u128(a, q, p);
    let mut r = pow_mod_u128(a, (q + 1) >> 1, p);
    while t != 1 {
        let mut i = 1u32;
        let mut tmp = mul_mod_u128(t, t, p);
        while tmp != 1 {
            tmp = mul_mod_u128(tmp, tmp, p);
            i += 1;
            if i >= m {
                return None;
            }
        }
        let b = pow_mod_u128(c, 1u128 << (m - i - 1), p);
        m = i;
        c = mul_mod_u128(b, b, p);
        t = mul_mod_u128(t, c, p);
        r = mul_mod_u128(r, b, p);
    }
    Some(r)
}

fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let shift = (128 - n.leading_zeros()).div_ceil(2);
    let mut x = 1u128 << shift;
    loop {
        let nx = (x + n / x) >> 1;
        if nx >= x {
            return x;
        }
        x = nx;
    }
}

/// Overflow-free Cornacchia/Euclidean splitting of an odd prime `p ≡ ±1 (mod 8)`
/// in `Z[√2]` given `s² ≡ 2 (mod p)`: returns `π = x + y√2` with `|x² - 2y²| = p`
/// and `|x|, |y| <= O(√p)` (works for any prime up to `2^125`).
fn split_prime_zroot2(p: u128, s: u128) -> Option<ZRoot2> {
    let lim = isqrt_u128(p) as i128;
    let s = s.min(p - s) as i128;
    let mut r0 = p as i128;
    let mut r1 = s;
    let mut t0 = 0i128;
    let mut t1 = 1i128;
    while r1 > lim {
        let q = r0 / r1;
        let nr = r0 - q * r1;
        let nt = t0 - q * t1;
        r0 = r1;
        r1 = nr;
        t0 = t1;
        t1 = nt;
    }
    let pi = ZRoot2::new(r1, t1);
    let n = pi.norm()?;
    if n.unsigned_abs() == p {
        Some(pi)
    } else {
        None
    }
}

/// Overflow-free Cornacchia splitting of an odd prime `p ≡ 1 (mod 4)` in `Z[i]`
/// given `h² ≡ -1 (mod p)`: returns `x + y·i ∈ Z[ω]` with `x² + y² = p` and
/// `|x|, |y| < √p` (works for any prime up to `2^125`).
fn split_prime_zi(p: u128, h: u128) -> Option<ZOmega> {
    let lim = isqrt_u128(p) as i128;
    let h = h.min(p - h) as i128;
    let mut r0 = p as i128;
    let mut r1 = h;
    let mut t0 = 0i128;
    let mut t1 = 1i128;
    while r1 > lim {
        let q = r0 / r1;
        let nr = r0 - q * r1;
        let nt = t0 - q * t1;
        r0 = r1;
        r1 = nr;
        t0 = t1;
        t1 = nt;
    }
    let sum = (r1 as u128)
        .checked_mul(r1 as u128)?
        .checked_add(t1.unsigned_abs().checked_mul(t1.unsigned_abs())?)?;
    if sum == p {
        Some(ZOmega::new(r1, 0, t1, 0))
    } else {
        None
    }
}

/// Overflow-free Cornacchia splitting of an odd prime `p ≡ 3 (mod 8)` in `Z[i√2]`
/// given `h² ≡ -2 (mod p)`: returns `x + y·i√2 ∈ Z[ω]` with `x² + 2y² = p`.
fn split_prime_zisqrt2(p: u128, h: u128) -> Option<ZOmega> {
    let lim = isqrt_u128(p) as i128;
    let h = h.min(p - h) as i128;
    let mut r0 = p as i128;
    let mut r1 = h;
    let mut t0 = 0i128;
    let mut t1 = 1i128;
    while r1 > lim {
        let q = r0 / r1;
        let nr = r0 - q * r1;
        let nt = t0 - q * t1;
        r0 = r1;
        r1 = nr;
        t0 = t1;
        t1 = nt;
    }
    let sum = (r1 as u128).checked_mul(r1 as u128)?.checked_add(
        t1.unsigned_abs()
            .checked_mul(t1.unsigned_abs())?
            .checked_mul(2)?,
    )?;
    if sum == p {
        // i√2 = ω + ω³
        Some(ZOmega::new(r1, t1, 0, t1))
    } else if sum == p.checked_mul(2)? && (r1 & 1) == 0 {
        // r1² + 2 t1² = 2p => t1² + 2 (r1/2)² = p
        let half_r = r1 / 2;
        Some(ZOmega::new(t1, half_r, 0, half_r))
    } else {
        None
    }
}

/// Solve `|t|² = xi` in `Z[ω]` for a doubly non-negative `xi ∈ Z[√2]` when
/// `N(xi)` factors easily (small primes + at most one large prime `p ≡ 1 (mod 4)`).
/// Returns `None` quickly if `N(xi)` is not easy or `xi` is not a norm.
fn solve_norm_equation(xi: ZRoot2) -> Option<ZOmega> {
    if !xi.is_doubly_nonneg() {
        return None;
    }
    if xi == ZRoot2::ZERO {
        return Some(ZOmega::ZERO);
    }
    let norm_i = xi.norm()?;
    if norm_i <= 0 {
        return None;
    }
    let mut n = norm_i as u128;

    // Extract small prime factors first (reject immediately if an unsolvable odd
    // exponent of p ≡ 7 (mod 8) or odd exponent of inert p ≡ 3, 5 (mod 8) occurs).
    let mut factors: Vec<(u128, u32)> = Vec::new();
    let tz = n.trailing_zeros();
    if tz > 0 {
        factors.push((2, tz));
        n >>= tz;
    }
    // Small primes up to 500 catch almost all smooth cofactors cheaply.
    let mut p = 3u128;
    while p * p <= n && p <= 500 {
        if n.is_multiple_of(p) {
            let mut e = 0u32;
            while n.is_multiple_of(p) {
                n /= p;
                e += 1;
            }
            // Primes p ≡ 7 (mod 8) are inert in Z[ω]/Z[√2], so any prime above
            // them must divide xi to an even power (hence e must be even).
            if (p & 7) == 7 && (e & 1) == 1 {
                return None;
            }
            // Primes p ≡ 3 or 5 (mod 8) are inert in Z[√2], so p | xi => p² | N(xi).
            if ((p & 7) == 3 || (p & 7) == 5) && (e & 1) == 1 {
                return None;
            }
            factors.push((p, e));
        }
        p += 2;
    }

    if n > 1 {
        // Fast filter: only accept a large cofactor if it's prime ≡ 1 (mod 8)
        // (guaranteed to split completely in Z[ω]!).
        if (n & 7) != 1 || !is_probable_prime(n) {
            return None;
        }
        factors.push((n, 1));
    }

    // Now build `t` factor by factor in `Z[ω]`.
    let mut rem = xi;
    let mut t = ZOmega::ONE;

    for (prime, _exp) in factors {
        let p_i = prime as i128;
        if prime == 2 {
            // Pull out factors of `2 = |1 + i|²` and `2 + √2 = |1 + ω|²`.
            while rem.a % 2 == 0 && rem.b % 2 == 0 {
                rem = ZRoot2::new(rem.a / 2, rem.b / 2);
                t = t.checked_mul(ZOmega::new(1, 0, 1, 0))?; // 1 + i
            }
            // If `√2` still divides `rem`, multiply by `(1 + ω)` (`|1+ω|² = 2 + √2 = √2·λ`).
            let two_plus_s2 = ZRoot2::new(2, 1);
            if let Some(q) = rem.div_exact(two_plus_s2) {
                rem = q;
                t = t.checked_mul(ZOmega::new(1, 1, 0, 0))?;
            }
            continue;
        }

        // First pull out rational powers `p | rem` (`p | rem.a && p | rem.b`).
        let mut rat_exp = 0u32;
        while rem.a % p_i == 0 && rem.b % p_i == 0 {
            rem = ZRoot2::new(rem.a / p_i, rem.b / p_i);
            rat_exp += 1;
        }
        if rat_exp > 0 {
            match prime & 7 {
                7 => {
                    // Inert in Z[ω]/Z[√2]; rational power must be even (factor is p^{rat_exp/2}).
                    if (rat_exp & 1) == 1 {
                        return None;
                    }
                    let half = rat_exp / 2;
                    for _ in 0..half {
                        t = t.checked_mul(ZOmega::new(p_i, 0, 0, 0))?;
                    }
                }
                1 | 5 => {
                    // Splits in Z[i]: find h² ≡ -1 (mod p), Cornacchia gives x + y·i with x² + y² = p.
                    let h = sqrt_mod_prime(prime - 1, prime)?;
                    let g = split_prime_zi(prime, h)?;
                    for _ in 0..rat_exp {
                        t = t.checked_mul(g)?;
                    }
                }
                3 => {
                    // Splits in Z[i√2]: find h² ≡ -2 (mod p), Cornacchia gives x + y·i√2 with x² + 2y² = p.
                    let h = sqrt_mod_prime(prime - 2, prime)?;
                    let g = split_prime_zisqrt2(prime, h)?;
                    for _ in 0..rat_exp {
                        t = t.checked_mul(g)?;
                    }
                }
                _ => return None,
            }
        }

        // Now handle non-rational prime factors `π | rem` in `Z[√2]` (only for p ≡ 1 or 7 mod 8).
        let rem_norm = rem.norm()?.unsigned_abs();
        if !rem_norm.is_multiple_of(prime) {
            continue;
        }
        let mut split_exp = 0u32;
        let mut tmp_n = rem_norm;
        while tmp_n.is_multiple_of(prime) {
            tmp_n /= prime;
            split_exp += 1;
        }
        if (prime & 7) == 7 {
            // Inert in Z[ω]/Z[√2]: must have even exponent.
            if (split_exp & 1) == 1 {
                return None;
            }
            let s = sqrt_mod_prime(2, prime)?;
            let pi1 = split_prime_zroot2(prime, s)?;
            let pi = if rem.div_exact(pi1).is_some() {
                pi1
            } else {
                pi1.conj_sqrt2()
            };
            let pi_sq = pi.checked_mul(pi)?;
            for _ in 0..(split_exp / 2) {
                rem = rem.div_exact(pi_sq)?;
                t = t.checked_mul(ZOmega::from_zroot2(pi))?;
            }
        } else if (prime & 7) == 1 {
            // Splits completely in Z[ω]: split p in Z[√2] and Z[i] via overflow-free
            // Cornacchia, then take gcd in Z[ω] and balance unit magnitude.
            let s = sqrt_mod_prime(2, prime)?;
            let pi1 = split_prime_zroot2(prime, s)?;
            let pi = if rem.div_exact(pi1).is_some() {
                pi1
            } else {
                pi1.conj_sqrt2()
            };
            let h = sqrt_mod_prime(prime - 1, prime)?;
            let gamma = split_prime_zi(prime, h)?;
            let g = ZOmega::gcd(ZOmega::from_zroot2(pi), gamma)?.balance_unit();
            let g_norm = g.checked_norm_sqr()?;
            for _ in 0..split_exp {
                rem = rem.div_exact(g_norm)?;
                t = t.checked_mul(g)?;
            }
        } else {
            return None;
        }
    }

    // `rem` is now a unit `±λ^{2m}` in `Z[√2]`. Balance `t` and shift by `λ^m`
    // until `|t|² == xi` identically.
    t = t.balance_unit();
    let mut ratio = xi.div_exact(t.checked_norm_sqr()?)?;
    let mut shifts = 0i32;
    while ratio != ZRoot2::ONE {
        if shifts.abs() > 120 {
            return None;
        }
        if ratio.to_f64() > 1.5 {
            // Divide ratio by λ² = 3 + 2√2, multiply t by λ.
            ratio = ratio.checked_mul(ZRoot2::new(3, -2))?;
            t = t.checked_mul(ZOmega::from_zroot2(ZRoot2::LAMBDA))?;
            shifts += 1;
        } else if ratio.to_f64() < 0.7 {
            ratio = ratio.checked_mul(ZRoot2::new(3, 2))?;
            t = t.checked_mul(ZOmega::from_zroot2(ZRoot2::LAMBDA_INV))?;
            shifts -= 1;
        } else {
            return None;
        }
    }
    if t.checked_norm_sqr()? == xi {
        Some(t)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// 2D Lattice Grid Operator & Ellipse Uprighting (Ross–Selinger Section 5)
// ---------------------------------------------------------------------------

/// `2×2` grid operator in `GL_2(Z[1/√2])` stored as `2×2` entries in `Z[√2]`
/// divided by `2`: `M = (1/2) [[m00, m01], [m10, m11]]` (exact representation
/// of `R, A, B, X, Z, S, K` and all their products, with `det = ±1`).
///
/// Every entry of `R, A, B, X, Z, S, K` lies in `(1/√2) Z[√2]`, which is exact
/// in `Z[√2] / 2` because `1/√2 = (0 + 1·√2) / 2`.
#[derive(Clone, Copy, Debug)]
struct GridOp {
    /// Matrix entries scaled by `2`: actual entry is `m[r][c] / 2`.
    m: [[ZRoot2; 2]; 2],
    /// `true` iff `det(M) == -1` (tracked incrementally so `inv()` needs no multiplications).
    det_neg: bool,
}

impl GridOp {
    const IDENTITY: Self = Self {
        m: [
            [ZRoot2::new(2, 0), ZRoot2::ZERO],
            [ZRoot2::ZERO, ZRoot2::new(2, 0)],
        ],
        det_neg: false,
    };

    const X: Self = Self {
        m: [
            [ZRoot2::ZERO, ZRoot2::new(2, 0)],
            [ZRoot2::new(2, 0), ZRoot2::ZERO],
        ],
        det_neg: true,
    };

    /// `R = (1/√2) [[1, -1], [1, 1]]` -> `2R = [[√2, -√2], [√2, √2]]`, `det = +1`.
    const R: Self = Self {
        m: [
            [ZRoot2::new(0, 1), ZRoot2::new(0, -1)],
            [ZRoot2::new(0, 1), ZRoot2::new(0, 1)],
        ],
        det_neg: false,
    };

    /// `K = (1/√2) [[1 - √2, -1], [1 + √2, 1]]`, `det = +1`.
    /// `2K = [[-2 + √2, -√2], [2 + √2, √2]]`.
    const K: Self = Self {
        m: [
            [ZRoot2::new(-2, 1), ZRoot2::new(0, -1)],
            [ZRoot2::new(2, 1), ZRoot2::new(0, 1)],
        ],
        det_neg: false,
    };

    /// Upper-triangular shear `[[1, n√2 - 2m], [0, 1]]`, `det = +1`.
    fn shear(m_int: i128, n_int: i128) -> Self {
        Self {
            m: [
                [ZRoot2::new(2, 0), ZRoot2::new(-4 * m_int, 2 * n_int)],
                [ZRoot2::ZERO, ZRoot2::new(2, 0)],
            ],
            det_neg: false,
        }
    }

    /// Diagonal shift `S^p = diag(λ^p, λ^{-p})` (for small `|p|`), `det = +1`.
    fn shift(p: i32) -> Self {
        let pow_z = |mut base: ZRoot2, mut e: u32| -> ZRoot2 {
            let mut acc = ZRoot2::ONE;
            while e > 0 {
                if (e & 1) == 1 {
                    acc = acc.mul(base);
                }
                e >>= 1;
                if e > 0 {
                    base = base.mul(base);
                }
            }
            acc
        };
        let (d0, d1) = if p >= 0 {
            (
                pow_z(ZRoot2::LAMBDA, p as u32),
                pow_z(ZRoot2::LAMBDA_INV, p as u32),
            )
        } else {
            (
                pow_z(ZRoot2::LAMBDA_INV, (-p) as u32),
                pow_z(ZRoot2::LAMBDA, (-p) as u32),
            )
        };
        Self {
            m: [
                [ZRoot2::new(2 * d0.a, 2 * d0.b), ZRoot2::ZERO],
                [ZRoot2::ZERO, ZRoot2::new(2 * d1.a, 2 * d1.b)],
            ],
            det_neg: false,
        }
    }

    fn mul(self, rhs: Self) -> Option<Self> {
        let mut out = [[ZRoot2::ZERO; 2]; 2];
        for r in 0..2 {
            for c in 0..2 {
                let mut acc = ZRoot2::ZERO;
                for k in 0..2 {
                    let a = self.m[r][k];
                    let b = rhs.m[k][c];
                    let p_a =
                        a.a.checked_mul(b.a)?
                            .checked_add(2i128.checked_mul(a.b.checked_mul(b.b)?)?)?;
                    let p_b = a.a.checked_mul(b.b)?.checked_add(a.b.checked_mul(b.a)?)?;
                    acc = ZRoot2::new(acc.a.checked_add(p_a)?, acc.b.checked_add(p_b)?);
                }
                debug_assert!(acc.a % 2 == 0 && acc.b % 2 == 0);
                out[r][c] = ZRoot2::new(acc.a / 2, acc.b / 2);
            }
        }
        Some(Self {
            m: out,
            det_neg: self.det_neg ^ rhs.det_neg,
        })
    }

    /// Exact inverse `G^{-1}` (using tracked `det(G) ∈ {-1, +1}`, zero multiplications).
    fn inv(self) -> Self {
        let sign = |z: ZRoot2| if self.det_neg { z.neg() } else { z };
        Self {
            m: [
                [sign(self.m[1][1]), sign(self.m[0][1].neg())],
                [sign(self.m[1][0].neg()), sign(self.m[0][0])],
            ],
            det_neg: self.det_neg,
        }
    }

    /// Real embedding `M ∈ GL_2(R)` in 106-bit double-double precision.
    fn to_dd(self) -> [[Dd; 2]; 2] {
        let half = Dd::from_f64(0.5);
        [
            [
                self.m[0][0].to_dd().mul(half),
                self.m[0][1].to_dd().mul(half),
            ],
            [
                self.m[1][0].to_dd().mul(half),
                self.m[1][1].to_dd().mul(half),
            ],
        ]
    }

    /// Real embedding `M ∈ GL_2(R)` and Galois conjugate `M• ∈ GL_2(R)`.
    fn to_f64_pair(self) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
        let a = [
            [self.m[0][0].to_f64() * 0.5, self.m[0][1].to_f64() * 0.5],
            [self.m[1][0].to_f64() * 0.5, self.m[1][1].to_f64() * 0.5],
        ];
        let b = [
            [self.m[0][0].conj_f64() * 0.5, self.m[0][1].conj_f64() * 0.5],
            [self.m[1][0].conj_f64() * 0.5, self.m[1][1].conj_f64() * 0.5],
        ];
        (a, b)
    }

    /// Apply `G` to a lattice point `u ∈ Z[ω]` (viewing `u = (x, y)` in `Z[1/√2]²`).
    fn apply_zomega(self, u: ZOmega) -> Option<ZOmega> {
        // u = (a + (b-d)/√2) + i(c + (b+d)/√2)
        // Scaled by 2: 2x = 2a + (b-d)√2, 2y = 2c + (b+d)√2.
        let x2 = ZRoot2::new(u.a.checked_mul(2)?, u.b.checked_sub(u.d)?);
        let y2 = ZRoot2::new(u.c.checked_mul(2)?, u.b.checked_add(u.d)?);
        // 4 x' = (2 m00)(2x) + (2 m01)(2y), divide by 2 => 2 x'
        let nx4 = self.m[0][0]
            .checked_mul(x2)?
            .checked_add(self.m[0][1].checked_mul(y2)?)?;
        let ny4 = self.m[1][0]
            .checked_mul(x2)?
            .checked_add(self.m[1][1].checked_mul(y2)?)?;
        debug_assert!(nx4.a % 4 == 0 && ny4.a % 4 == 0);
        debug_assert!(nx4.b % 2 == 0 && ny4.b % 2 == 0);
        let a = nx4.a / 4;
        let c = ny4.a / 4;
        let p = nx4.b / 2; // b - d
        let q = ny4.b / 2; // b + d
        debug_assert!(((p ^ q) & 1) == 0);
        let b = (p + q) / 2;
        let d = (q - p) / 2;
        Some(ZOmega::new(a, b, c, d))
    }
}

/// Unit-determinant `2×2` factor matrix `F` (`|det F| = 1`) representing the
/// ellipse `||F v||² <= scale²` (equivalently `v^T (F^T F) v <= scale²`).
///
/// Storing the Cholesky/QR factor `F` instead of `D = F^T F` keeps condition
/// numbers at `O(1 / sqrt(eps))` (`~2e5` at `eps = 1e-10`) instead of
/// `O(1 / eps²)` (`~1e20`), completely eliminating `f64` cancellation in `det`.
#[derive(Clone, Copy, Debug)]
struct EllipseFactor {
    f: [[f64; 2]; 2],
}

impl EllipseFactor {
    const IDENTITY: Self = Self {
        f: [[1.0, 0.0], [0.0, 1.0]],
    };

    /// Right-multiply `F -> F · G` (corresponding to `D -> G^T D G`).
    #[inline]
    fn mul_right(self, g: [[f64; 2]; 2]) -> Self {
        let f = self.f;
        Self {
            f: [
                [
                    f[0][0] * g[0][0] + f[0][1] * g[1][0],
                    f[0][0] * g[0][1] + f[0][1] * g[1][1],
                ],
                [
                    f[1][0] * g[0][0] + f[1][1] * g[1][0],
                    f[1][0] * g[0][1] + f[1][1] * g[1][1],
                ],
            ],
        }
    }

    /// Quadratic form entries `(a, b, d)` of `D = F^T F` (exact `det D == 1`).
    #[inline]
    fn gram(self) -> (f64, f64, f64) {
        let f = self.f;
        let a = f[0][0] * f[0][0] + f[1][0] * f[1][0];
        let b = f[0][0] * f[0][1] + f[1][0] * f[1][1];
        let d = f[0][1] * f[0][1] + f[1][1] * f[1][1];
        (a, b, d)
    }

    /// `tr(F^T F) = ||F||_F² >= 2` (equals 2 iff `F` is orthogonal).
    #[inline]
    fn trace(self) -> f64 {
        let f = self.f;
        f[0][0] * f[0][0] + f[0][1] * f[0][1] + f[1][0] * f[1][0] + f[1][1] * f[1][1]
    }

    /// Axis-aligned bounding-box half-widths `(dx, dy)` of `||F v|| <= scale`.
    /// Since `|det F| = 1`, `(D^{-1})_{00} = d` and `(D^{-1})_{11} = a`, so
    /// `dx = scale * sqrt(d)` and `dy = scale * sqrt(a)` with zero cancellation!
    #[inline]
    fn bbox_half_widths(self, scale: f64) -> (f64, f64) {
        let (a, _, d) = self.gram();
        (scale * d.sqrt(), scale * a.sqrt())
    }
}

/// Find a unimodular grid operator `G` that uprights the pair of unit-det
/// ellipse factors `(f1, f2)` so `||F1 G||_F² + ||F2 G•||_F²` is `O(1)`.
/// Returns `(G, F1·G, F2·G•)`.
fn upright_ellipses(
    mut f1: EllipseFactor,
    mut f2: EllipseFactor,
) -> (GridOp, EllipseFactor, EllipseFactor) {
    let mut g = GridOp::IDENTITY;

    for _ in 0..96 {
        let cur_cost = f1.trace() + f2.trace();
        if cur_cost < 4.5 {
            break;
        }
        let mut best_step: Option<(GridOp, EllipseFactor, EllipseFactor, f64)> = None;
        let mut consider = |step: GridOp| {
            let (m1, m2) = step.to_f64_pair();
            let nf1 = f1.mul_right(m1);
            let nf2 = f2.mul_right(m2);
            let cost = nf1.trace() + nf2.trace();
            if cost < cur_cost * (1.0 - 1e-6) && best_step.as_ref().is_none_or(|b| cost < b.3) {
                best_step = Some((step, nf1, nf2, cost));
            }
        };

        let (a1, b1, d1) = f1.gram();
        let (a2, b2, d2) = f2.gram();

        // 1. Shift `S^p` balancing `f1` and `f2` aspect ratios (`z1 - 2p ln λ = z2 + 2p ln λ`).
        let z1 = 0.5 * (d1 / a1.max(1e-300)).ln();
        let z2 = 0.5 * (d2 / a2.max(1e-300)).ln();
        let p_opt = ((z1 - z2) / (4.0 * LAMBDA_F64.ln())).round() as i32;
        for dp in -2..=2 {
            let p = (p_opt + dp).clamp(-24, 24);
            if p != 0 {
                consider(GridOp::shift(p));
            }
        }

        // 2. Simultaneous upper-triangular shear `A^m B^n` killing `(b1, b2)`.
        let s1 = -b1 / a1.max(1e-300);
        let s2 = -b2 / a2.max(1e-300);
        let m0 = (-(s1 + s2) * 0.25).round() as i128;
        let n0 = ((s1 - s2) / (2.0 * SQRT_2)).round() as i128;
        for dm in -1..=1 {
            for dn in -1..=1 {
                let (m, n) = (m0 + dm, n0 + dn);
                if (m != 0 || n != 0) && m.abs() < 1_000_000_000 && n.abs() < 1_000_000_000 {
                    consider(GridOp::shear(m, n));
                }
            }
        }

        // 3. Lower-triangular shear `X · A^m B^n · X`.
        let ls1 = -b1 / d1.max(1e-300);
        let ls2 = -b2 / d2.max(1e-300);
        let lm0 = (-(ls1 + ls2) * 0.25).round() as i128;
        let ln0 = ((ls1 - ls2) / (2.0 * SQRT_2)).round() as i128;
        for dm in -1..=1 {
            for dn in -1..=1 {
                let (m, n) = (lm0 + dm, ln0 + dn);
                if (m != 0 || n != 0)
                    && m.abs() < 1_000_000_000
                    && n.abs() < 1_000_000_000
                    && let Some(xs) = GridOp::X
                        .mul(GridOp::shear(m, n))
                        .and_then(|t| t.mul(GridOp::X))
                {
                    consider(xs);
                }
            }
        }

        // 4. Elementary `K` / `X·K` / `K·X` / `R`, each also paired with its
        //    optimal shift `prefix · S^p` so aligned ellipses aren't trapped in
        //    a local trace minimum, plus 45°-rotated shear `R · A^m B^n`.
        let mut prefixes = [
            GridOp::K,
            GridOp::R,
            GridOp::X,
            GridOp::IDENTITY,
            GridOp::IDENTITY,
        ];
        let mut n_pref = 3usize;
        if let Some(xk) = GridOp::X.mul(GridOp::K) {
            prefixes[n_pref] = xk;
            n_pref += 1;
        }
        if let Some(kx) = GridOp::K.mul(GridOp::X) {
            prefixes[n_pref] = kx;
            n_pref += 1;
        }
        for &pref in &prefixes[..n_pref] {
            consider(pref);
            let (pm1, pm2) = pref.to_f64_pair();
            let pf1 = f1.mul_right(pm1);
            let pf2 = f2.mul_right(pm2);
            let (pa1, _, pd1) = pf1.gram();
            let (pa2, _, pd2) = pf2.gram();
            let pz1 = 0.5 * (pd1 / pa1.max(1e-300)).ln();
            let pz2 = 0.5 * (pd2 / pa2.max(1e-300)).ln();
            let pp_opt = ((pz1 - pz2) / (4.0 * LAMBDA_F64.ln())).round() as i32;
            for dp in -1..=1 {
                let p = (pp_opt + dp).clamp(-24, 24);
                if p != 0
                    && let Some(step) = pref.mul(GridOp::shift(p))
                {
                    consider(step);
                }
            }
        }
        // Try `R` followed by its optimal upper shear (since `R` alone is orthogonal).
        {
            let (rm1, rm2) = GridOp::R.to_f64_pair();
            let rf1 = f1.mul_right(rm1);
            let rf2 = f2.mul_right(rm2);
            let (ra1, rb1, _) = rf1.gram();
            let (ra2, rb2, _) = rf2.gram();
            let rs1 = -rb1 / ra1.max(1e-300);
            let rs2 = -rb2 / ra2.max(1e-300);
            let rm0 = (-(rs1 + rs2) * 0.25).round() as i128;
            let rn0 = ((rs1 - rs2) / (2.0 * SQRT_2)).round() as i128;
            for dm in -1..=1 {
                for dn in -1..=1 {
                    let (m, n) = (rm0 + dm, rn0 + dn);
                    if m.abs() < 1_000_000_000
                        && n.abs() < 1_000_000_000
                        && let Some(step) = GridOp::R.mul(GridOp::shear(m, n))
                    {
                        consider(step);
                    }
                }
            }
        }

        if let Some((step, nf1, nf2, _)) = best_step {
            if let Some(next_g) = g.mul(step) {
                g = next_g;
                f1 = nf1;
                f2 = nf2;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    (g, f1, f2)
}

/// Multiply `(x0, x1)` representing `x0 + x1/√2` by `λ^p` (`λ = 1 + √2`).
fn scale_z_half_sqrt2(mut x0: i128, mut x1: i128, p: i32) -> Option<(i128, i128)> {
    if p > 0 {
        for _ in 0..p {
            let nx0 = x0.checked_add(x1)?;
            let nx1 = x0.checked_mul(2)?.checked_add(x1)?;
            x0 = nx0;
            x1 = nx1;
        }
    } else if p < 0 {
        for _ in 0..(-p) {
            let nx0 = x1.checked_sub(x0)?;
            let nx1 = x0.checked_mul(2)?.checked_sub(x1)?;
            x0 = nx0;
            x1 = nx1;
        }
    }
    Some((x0, x1))
}

/// Enumerate integers `(x0, x1)` with `x0 + x1/√2 ∈ [lo, hi]` and
/// `x0 - x1/√2 ∈ [blo, bhi]`, outward from the interval center using exact
/// `λ^p` scaling in 106-bit double-double precision so the loop takes
/// `O(sqrt((hi - lo) * (bhi - blo)))` time with zero cancellation even at
/// `eps = 1e-10`.
fn enum_1d_grid(lo: Dd, hi: Dd, blo: Dd, bhi: Dd, max_pts: usize, out: &mut Vec<(i128, i128)>) {
    out.clear();
    let w = hi.sub(lo).to_f64();
    let bw = bhi.sub(blo).to_f64();
    if w < 0.0 || bw < 0.0 || !w.is_finite() || !bw.is_finite() {
        return;
    }
    let w = w.max(1e-30);
    let bw = bw.max(1e-30);
    // Scale by λ^p so both intervals have comparable width `sqrt(w * bw)`.
    let p = ((bw / w).ln() / (2.0 * LAMBDA_F64.ln())).round() as i32;
    let p = p.clamp(-40, 40);
    let lp = DD_LAMBDA.powi(p);
    let (slo, shi) = (lo.mul(lp), hi.mul(lp));
    // Conjugate multiplier is `(-1/λ)^p`.
    let cp_mag = DD_LAMBDA.powi(-p);
    let cp = if (p & 1) != 0 {
        Dd(-cp_mag.0, -cp_mag.1)
    } else {
        cp_mag
    };
    let (sblo, sbhi) = if cp.to_f64() >= 0.0 {
        (blo.mul(cp), bhi.mul(cp))
    } else {
        (bhi.mul(cp), blo.mul(cp))
    };

    // √2·x1 = (x - x•) ∈ [slo - sbhi, shi - sblo]
    let x1_min = slo
        .sub(sbhi)
        .mul(DD_FRAC_1_SQRT2)
        .floor_i128()
        .saturating_sub(1);
    let x1_max = shi
        .sub(sblo)
        .mul(DD_FRAC_1_SQRT2)
        .ceil_i128()
        .saturating_add(1);
    let span = x1_max.saturating_sub(x1_min);
    if !(0..=2_000_000).contains(&span) {
        return;
    }

    // Enumerate `sx1` outward from the midpoint so that even on highly
    // anisotropic near-Clifford strips we collect the central lattice points
    // first rather than a far-tail prefix.
    let mid = x1_min + span / 2;
    let max_d = (mid - x1_min).max(x1_max - mid);
    let mut emit_row = |sx1: i128| -> bool {
        let s = Dd::from_i128(sx1).mul(DD_FRAC_1_SQRT2);
        let a_lo = slo.sub(s);
        let b_lo = sblo.add(s);
        let x0_lo = a_lo.ceil_i128().max(b_lo.ceil_i128());
        let a_hi = shi.sub(s);
        let b_hi = sbhi.add(s);
        let x0_hi = a_hi.floor_i128().min(b_hi.floor_i128());
        for sx0 in x0_lo..=x0_hi {
            if let Some((x0, x1)) = scale_z_half_sqrt2(sx0, sx1, -p) {
                out.push((x0, x1));
                if out.len() >= max_pts {
                    return true;
                }
            }
        }
        false
    };
    if emit_row(mid) {
        return;
    }
    for d in 1..=max_d {
        if mid + d <= x1_max && emit_row(mid + d) {
            return;
        }
        if mid - d >= x1_min && emit_row(mid - d) {
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// Exact Kliuchnikov–Maslov–Mosca synthesis of `(u, t, k)` into Clifford+T
// ---------------------------------------------------------------------------

/// `sde_sqrt2(|u|² / 2^k)`: smallest `s >= 0` such that `(√2)^s · (|u|² / 2^k) ∈ Z[√2]`.
/// Assumes `u, t` are already reduced so `√2` does not divide both.
fn sde_sqrt2(u: ZOmega, k: u32) -> u32 {
    if k == 0 {
        return 0;
    }
    let n = u.norm_sqr();
    if n == ZRoot2::ZERO {
        return 0;
    }
    // Count how many powers of `2` divide `(n.a, n.b)`.
    let mut a = n.a;
    let mut b = n.b;
    let mut s = 2 * k;
    while s >= 2 && (a & 1) == 0 && (b & 1) == 0 {
        a /= 2;
        b /= 2;
        s -= 2;
    }
    if s >= 1 && (a & 1) == 0 {
        s -= 1;
    }
    s
}

/// Reduce `(u, t, k)` by dividing out any common factors of `√2` (decrementing `k`).
fn reduce_pair(mut u: ZOmega, mut t: ZOmega, mut k: u32) -> (ZOmega, ZOmega, u32) {
    while k > 0 {
        if let (Some(u2), Some(t2)) = (u.div_sqrt2(), t.div_sqrt2()) {
            u = u2;
            t = t2;
            k -= 1;
        } else {
            break;
        }
    }
    (u, t, k)
}

/// Exact KMM decomposition of `U = (1 / √2^k) [[u, -t*], [t, u*]]` with
/// `|u|² + |t|² = 2^k` into chronological Clifford+T gates (up to global phase).
fn synthesize_exact_zomega(u: ZOmega, t: ZOmega, k: u32) -> Option<Vec<CTGate>> {
    let (mut u, mut t, mut k) = reduce_pair(u, t, k);
    let mut left_ops: Vec<CTGate> = Vec::with_capacity((k as usize) * 4 + 8);

    // Each iteration finds `m ∈ 0..4` such that `H · T^{-m} · U` strictly
    // reduces `sde_sqrt2(|u|² / 2^k)` (KMM Lemma 2), so `U = T^m · H · U'`.
    // In chronological order (`gates[0]` applied first), `T^m · H` goes on the
    // LEFT of `U'`, so we push `H`, then `T^m` in reverse at the end!
    let mut left_blocks: Vec<u8> = Vec::with_capacity((k as usize) * 2 + 4);

    let mut s = sde_sqrt2(u, k);
    let max_steps = 4 * (k as usize) + 32;
    let mut guard = 0usize;
    while s > 0 {
        guard += 1;
        if guard > max_steps {
            return None;
        }
        let mut chosen = None;
        for m in 0u8..4 {
            // Apply H · T^{-m} to column (u, t)^T:
            // u' = (u + ω^{-m} t) / √2, t' = (u - ω^{-m} t) / √2, denom √2^{k+1}.
            let tm = t.mul_omega_pow((8 - m) & 7);
            let nu = u.add(tm);
            let nt = u.sub(tm);
            let (ru, rt, rk) = reduce_pair(nu, nt, k + 1);
            let ns = sde_sqrt2(ru, rk);
            if ns < s {
                chosen = Some((m, ru, rt, rk, ns));
                break;
            }
        }
        let (m, ru, rt, rk, ns) = chosen?;
        left_blocks.push(m);
        u = ru;
        t = rt;
        k = rk;
        s = ns;
    }

    // Now `k == 0` and `|u|² + |t|² == 1`, so `U_base = [[u, -t*], [t, u*]]`
    // is either diagonal (`|u| == 1, t == 0`) or anti-diagonal (`u == 0, |t| == 1`).
    let find_omega_pow =
        |z: ZOmega| -> Option<u8> { (0u8..8).find(|&r| ZOmega::ONE.mul_omega_pow(r) == z) };

    // Track `det(M† · U) = det(M)^{-1} · 1 = (-1)^{#H} · ω^{-Σ m_j} = ω^{det_pow}`
    // since `det(H) = -1 = ω^4`, `det(T^m) = ω^m`, and `det(U) = 1`.
    let sum_m: i32 = left_blocks.iter().map(|&m| m as i32).sum();
    let det_pow = ((4 * left_blocks.len() as i32) - sum_m).rem_euclid(8);

    if t == ZOmega::ZERO {
        // M† U = diag(ω^r, ω^{det_pow - r}) = ω^r · T^{(det_pow - 2r) mod 8}.
        let r = find_omega_pow(u)? as i32;
        let zpow = (det_pow - 2 * r).rem_euclid(8) as u8;
        push_z_power(zpow, &mut left_ops);
    } else if u == ZOmega::ZERO {
        // M† U = [[0, -ω^{det_pow - r}], [ω^r, 0]]
        //      = ω^r · X · T^{(det_pow + 4 - 2r) mod 8}.
        let r = find_omega_pow(t)? as i32;
        let zpow = (det_pow + 4 - 2 * r).rem_euclid(8) as u8;
        push_z_power(zpow, &mut left_ops);
        left_ops.push(CTGate::X);
    } else {
        return None;
    }

    // Reconstruct `U = (T^{m_0} H) (T^{m_1} H) ... U_base`.
    // In chronological order (`gates[0]` applied first): `U_base`, then for each
    // `m` in reverse: `H`, then `T^m`!
    for &m in left_blocks.iter().rev() {
        left_ops.push(CTGate::H);
        push_z_power(m, &mut left_ops);
    }
    Some(left_ops)
}

fn push_z_power(k: u8, out: &mut Vec<CTGate>) {
    match k & 7 {
        0 => {}
        1 => out.push(CTGate::T),
        2 => out.push(CTGate::S),
        3 => {
            out.push(CTGate::S);
            out.push(CTGate::T);
        }
        4 => out.push(CTGate::Z),
        5 => {
            out.push(CTGate::Z);
            out.push(CTGate::T);
        }
        6 => out.push(CTGate::Sdg),
        7 => out.push(CTGate::Tdg),
        _ => unreachable!(),
    }
}

/// Search for `(u, t, k)` approximating `Rz(theta)` to operator-norm accuracy
/// `<= eps` using Ross–Selinger's uprighted 2D grid enumeration.
fn find_solution(theta: f64, eps: f64) -> Option<(ZOmega, ZOmega, u32)> {
    // Target point on unit circle: z0 = e^{-i θ / 2} = (cos(θ/2), -sin(θ/2)),
    // renormalized to exact 106-bit unit length so the cap center lies inside
    // the O(eps²) thin cap even at eps = 1e-10 (where eps² ~ 1e-20 < f64::EPSILON).
    let (s_half, c_half) = (theta * 0.5).sin_cos();
    let ux_raw = Dd::from_f64(c_half);
    let uy_raw = Dd::from_f64(-s_half);
    let inv_norm = ux_raw.mul(ux_raw).add(uy_raw.mul(uy_raw)).sqrt().recip();
    let ux_dd = ux_raw.mul(inv_norm);
    let uy_dd = uy_raw.mul(inv_norm);
    let ux = ux_dd.to_f64();
    let uy = uy_dd.to_f64();
    // Tangent unit vector perpendicular to (ux, uy): (-uy, ux).
    let tx = -uy;
    let ty = ux;

    // Circular segment A = { z : |z| <= 1, Re(z · z0*) >= 1 - eps² / 2 }.
    // Tight enclosing ellipse around A (factor √2 guarantees the chord endpoints
    // lie strictly inside the ellipse):
    // Center along radial axis: c_r = 1 - eps² / 4 (in 106-bit double-double!)
    // Radial semi-axis: a_r = 0.25 * eps² * √2
    // Tangential semi-axis: a_t = eps * √2
    let c_r_dd = Dd::from_f64(1.0).sub(Dd::from_f64(0.25 * eps * eps));
    let a_r = 0.25 * eps * eps * SQRT_2;
    let a_t = eps * SQRT_2;

    // Unit-determinant ellipse factor `F1 = sqrt(a_r * a_t) * diag(1/a_r, 1/a_t) * [u; t]`
    // so `||F1 (v - c)|| <= scale1` with `scale1 = sqrt(a_r * a_t)` and `|det F1| == 1`!
    let scale1 = (a_r * a_t).sqrt();
    let s_r = scale1 / a_r; // sqrt(a_t / a_r) = O(1 / sqrt(eps))
    let s_t = scale1 / a_t; // sqrt(a_r / a_t) = O(sqrt(eps))
    let f1_unit = EllipseFactor {
        f: [[s_r * ux, s_r * uy], [s_t * tx, s_t * ty]],
    };
    let f2_unit = EllipseFactor::IDENTITY;

    // Upright once (invariant to scalar scaling r = 2^{k/2}!).
    let (g, tf1, tf2) = upright_ellipses(f1_unit, f2_unit);
    let (hw1_x, hw1_y) = tf1.bbox_half_widths(scale1);
    let (hw2_x, hw2_y) = tf2.bbox_half_widths(1.0);

    // Compute uprighted center `G^{-1} (c_r * u)` in 106-bit double-double precision!
    let inv_g_dd = g.inv().to_dd();
    let cu_x = c_r_dd.mul(ux_dd);
    let cu_y = c_r_dd.mul(uy_dd);
    let cx_unit = inv_g_dd[0][0].mul(cu_x).add(inv_g_dd[0][1].mul(cu_y));
    let cy_unit = inv_g_dd[1][0].mul(cu_x).add(inv_g_dd[1][1].mul(cu_y));

    // Starting exponent `k`: theoretical threshold is `ceil(1.5 * log2(1/eps))`.
    let k_start = ((1.5 * (-eps.log2())).floor() as i32).max(1) as u32;
    let k_max = (k_start + 16).min(61);

    let mut xs = Vec::with_capacity(256);
    let mut ys = Vec::with_capacity(256);

    for k in k_start..=k_max {
        let two_k = 1i128 << k;
        let r = (2.0f64).powf(0.5 * (k as f64));
        // Exact double-double `r = 2^{k/2} = 2^{k/2} * (√2 if k odd else 1)`.
        let r_dd = if (k & 1) == 0 {
            Dd::from_f64((1u64 << (k / 2)) as f64)
        } else {
            Dd::from_f64((1u64 << (k / 2)) as f64).mul(DD_SQRT2)
        };
        let cx = cx_unit.mul(r_dd);
        let cy = cy_unit.mul(r_dd);
        let max_gap = 0.495 * eps * eps * r;

        // Enumerate the narrower 1D projection first; if it has no lattice points,
        // skip the wider axis immediately. Otherwise grant the wider axis an
        // adaptive budget inversely proportional to the narrow count (critical
        // for tiny angles near multiples of π/4 where one axis has O(1) points
        // and the other spans thousands).
        let pad = 1.05;
        let dx1 = Dd::from_f64(hw1_x * r * pad);
        let dx2 = Dd::from_f64(hw2_x * r * pad);
        let dy1 = Dd::from_f64(hw1_y * r * pad);
        let dy2 = Dd::from_f64(hw2_y * r * pad);
        let x_narrower = hw1_x * hw2_x <= hw1_y * hw2_y;
        if x_narrower {
            enum_1d_grid(
                cx.sub(dx1),
                cx.add(dx1),
                Dd(-dx2.0, -dx2.1),
                dx2,
                8192,
                &mut xs,
            );
            if xs.is_empty() {
                continue;
            }
            let y_budget = (65_536 / xs.len().max(1)).clamp(4096, 65_536);
            enum_1d_grid(
                cy.sub(dy1),
                cy.add(dy1),
                Dd(-dy2.0, -dy2.1),
                dy2,
                y_budget,
                &mut ys,
            );
            if ys.is_empty() {
                continue;
            }
        } else {
            enum_1d_grid(
                cy.sub(dy1),
                cy.add(dy1),
                Dd(-dy2.0, -dy2.1),
                dy2,
                8192,
                &mut ys,
            );
            if ys.is_empty() {
                continue;
            }
            let x_budget = (65_536 / ys.len().max(1)).clamp(4096, 65_536);
            enum_1d_grid(
                cx.sub(dx1),
                cx.add(dx1),
                Dd(-dx2.0, -dx2.1),
                dx2,
                x_budget,
                &mut xs,
            );
            if xs.is_empty() {
                continue;
            }
        }

        // Partition `ys` by parity of `y1` so we only pair matching parities (`x1 ≡ y1 mod 2`).
        type PairVec = Vec<(i128, i128)>;
        let (ys_even, ys_odd): (PairVec, PairVec) =
            ys.iter().copied().partition(|&(_, y1)| (y1 & 1) == 0);

        let mut checked = 0usize;
        for &(x0, x1) in &xs {
            let matching_ys = if (x1 & 1) == 0 { &ys_even } else { &ys_odd };
            for &(y0, y1) in matching_ys {
                // Reconstruct `u_tilde ∈ Z[ω]` from `(x0, x1), (y0, y1)` and map back via `G`.
                let u_tilde = ZOmega::new(x0, (x1 + y1) / 2, y0, (y1 - x1) / 2);
                let Some(u) = g.apply_zomega(u_tilde) else {
                    continue;
                };

                // Exact integer check: `xi = 2^k - |u|²` doubly nonnegative (guarantees
                // `|u| <= r` and `|u•| <= r` with zero floating-point error).
                let Some(u_norm) = u.checked_norm_sqr() else {
                    continue;
                };
                let xi = ZRoot2::new(two_k, 0).sub(u_norm);
                if !xi.is_doubly_nonneg() {
                    continue;
                }

                // Exact 106-bit cap distance check `r - Re(u · z0*) <= 0.495 * eps² * r`
                // (cancellation-free down to `eps = 1e-10`!).
                let u_re = Dd::from_i128(u.a).add(Dd::from_i128(u.b - u.d).mul(DD_FRAC_1_SQRT2));
                let u_im = Dd::from_i128(u.c).add(Dd::from_i128(u.b + u.d).mul(DD_FRAC_1_SQRT2));
                let proj = u_re.mul(ux_dd).add(u_im.mul(uy_dd));
                let gap = r_dd.sub(proj).to_f64();
                if gap > max_gap {
                    continue;
                }

                checked += 1;
                if let Some(t) = solve_norm_equation(xi) {
                    debug_assert_eq!(u.norm_sqr().add(t.norm_sqr()), ZRoot2::new(two_k, 0));
                    return Some((u, t, k));
                }
                if checked > 20_000 {
                    break;
                }
            }
            if checked > 20_000 {
                break;
            }
        }
    }
    None
}

/// Synthesize `Rz(theta)` to operator-norm accuracy `<= eps` (up to global
/// phase), returning `(gates, global_phase)` in chronological application order.
///
/// Returns `None` only if `eps` is outside the supported `i128` gridsynth
/// window (callers can fall back to Solovay–Kitaev).
pub(super) fn synthesize_rz_gridsynth(theta: f64, eps: f64) -> Option<(Vec<CTGate>, f64)> {
    if !(theta.is_finite() && eps.is_finite() && (1e-11..=0.5).contains(&eps)) {
        return None;
    }

    // Reduce `theta` modulo `2π` via libm `sin_cos` + `atan2` so huge angles
    // (e.g. `1e15`) match `rz_matrix(theta)` to ~1 ULP instead of drifting
    // against 53-bit `TAU`.
    let (st, ct) = theta.sin_cos();
    let wrapped = st.atan2(ct).rem_euclid(TAU);
    let q_exact = (wrapped / FRAC_PI_4).floor();
    let q = (q_exact as i64).rem_euclid(8) as u8;
    let mut rem = wrapped - q_exact * FRAC_PI_4;
    if rem < 0.0 {
        rem = 0.0;
    }

    // If `rem` is already within `eps` of `0` or `π/4`, emit exact Z-axis gates directly!
    if rem <= eps {
        let mut gates = Vec::with_capacity(2);
        push_z_power(q, &mut gates);
        let gamma = exact_phase_rz(theta, &gates);
        return Some((gates, gamma));
    }
    if (FRAC_PI_4 - rem) <= eps {
        let mut gates = Vec::with_capacity(2);
        push_z_power((q + 1) & 7, &mut gates);
        let gamma = exact_phase_rz(theta, &gates);
        return Some((gates, gamma));
    }

    // Reflect `(π/8, π/4)` to `(0, π/8]` via `Rz(π/4 - δ) = T · X · Rz(δ) · X`!
    let reflect = rem > FRAC_PI_8;
    let angle = if reflect { FRAC_PI_4 - rem } else { rem };

    let mut core = if let Some((u, t, k)) = find_solution(angle, eps) {
        synthesize_exact_zomega(u, t, k)?
    } else {
        // Near-Clifford angles inside the Z[ω] Diophantine repulsion zone
        // (e.g. `angle ~ few * eps` at `eps <= 1e-9`) have no low-`k` direct
        // approximation. Split `Rz(angle) = Rz(α) · Rz(angle - α)` with `α`
        // away from all multiples of π/4 so both halves synthesize directly.
        let half_eps = eps * 0.49;
        if half_eps < 5e-12 {
            return None;
        }
        let alpha = if (angle - 0.2).abs() < 0.05 {
            0.12
        } else {
            0.2
        };
        let (u1, t1, k1) = find_solution(alpha, half_eps)?;
        let g1 = synthesize_exact_zomega(u1, t1, k1)?;
        let b = angle - alpha;
        let (u2, t2, k2) = find_solution(b.abs(), half_eps)?;
        let mut g2 = synthesize_exact_zomega(u2, t2, k2)?;
        // Chronological: Rz(b) then Rz(alpha); for b < 0, Rz(b) = X · Rz(-b) · X.
        let mut combined = Vec::with_capacity(g1.len() + g2.len() + 2);
        if b < 0.0 {
            combined.push(CTGate::X);
            combined.append(&mut g2);
            combined.push(CTGate::X);
        } else {
            combined.append(&mut g2);
        }
        combined.extend_from_slice(&g1);
        combined
    };

    // Build chronological sequence:
    // If reflected: `T^{(q+1)} · X · core · X` -> `[X, core..., X, T^{q+1}]`
    // Else: `T^q · core` -> `[core..., T^q]`
    let mut gates = Vec::with_capacity(core.len() + 4);
    if reflect {
        gates.push(CTGate::X);
        gates.append(&mut core);
        gates.push(CTGate::X);
        push_z_power((q + 1) & 7, &mut gates);
    } else {
        gates.append(&mut core);
        push_z_power(q, &mut gates);
    }

    // Final exact verification of operator-norm error!
    let target_m = rz_matrix(theta);
    let synth_m = eval_matrix(&gates);
    let tr = synth_m[0][0].conj() * target_m[0][0]
        + synth_m[1][0].conj() * target_m[1][0]
        + synth_m[0][1].conj() * target_m[0][1]
        + synth_m[1][1].conj() * target_m[1][1];
    let gamma = tr.arg();
    let ph = C64::cis(gamma);
    let op_err = op_norm_diff(&target_m, &synth_m, ph);
    if op_err <= eps * (1.0 + 1e-9) {
        Some((gates, gamma))
    } else {
        None
    }
}

fn rz_matrix(theta: f64) -> Matrix2 {
    [
        [C64::cis(-theta * 0.5), C64::new(0.0, 0.0)],
        [C64::new(0.0, 0.0), C64::cis(theta * 0.5)],
    ]
}

fn eval_matrix(gates: &[CTGate]) -> Matrix2 {
    let mut m: Matrix2 = [
        [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
        [C64::new(0.0, 0.0), C64::new(1.0, 0.0)],
    ];
    for &g in gates {
        let gm = g.to_gate().matrix();
        m = [
            [
                gm[0][0] * m[0][0] + gm[0][1] * m[1][0],
                gm[0][0] * m[0][1] + gm[0][1] * m[1][1],
            ],
            [
                gm[1][0] * m[0][0] + gm[1][1] * m[1][0],
                gm[1][0] * m[0][1] + gm[1][1] * m[1][1],
            ],
        ];
    }
    m
}

fn exact_phase_rz(theta: f64, gates: &[CTGate]) -> f64 {
    let target_m = rz_matrix(theta);
    let synth_m = eval_matrix(gates);
    let tr = synth_m[0][0].conj() * target_m[0][0]
        + synth_m[1][0].conj() * target_m[1][0]
        + synth_m[0][1].conj() * target_m[0][1]
        + synth_m[1][1].conj() * target_m[1][1];
    tr.arg()
}

fn op_norm_diff(a: &Matrix2, b: &Matrix2, phase: C64) -> f64 {
    let d = [
        [a[0][0] - phase * b[0][0], a[0][1] - phase * b[0][1]],
        [a[1][0] - phase * b[1][0], a[1][1] - phase * b[1][1]],
    ];
    let m00 = d[0][0].norm_sqr() + d[1][0].norm_sqr();
    let m11 = d[0][1].norm_sqr() + d[1][1].norm_sqr();
    let m01 = d[0][0].conj() * d[0][1] + d[1][0].conj() * d[1][1];
    let tr = m00 + m11;
    let disc = ((m00 - m11) * (m00 - m11) + 4.0 * m01.norm_sqr()).sqrt();
    (0.5 * (tr + disc)).max(0.0).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn grid_operators_preserve_zomega_lattice() {
        let basis = [
            ZOmega::ONE,
            ZOmega::OMEGA,
            ZOmega::I,
            ZOmega::new(0, 0, 0, 1),
        ];
        for g in [
            GridOp::X,
            GridOp::R,
            GridOp::K,
            GridOp::shift(3),
            GridOp::shift(-2),
            GridOp::shear(2, -3),
        ] {
            let (m1, m2) = g.to_f64_pair();
            let det1 = m1[0][0] * m1[1][1] - m1[0][1] * m1[1][0];
            let det2 = m2[0][0] * m2[1][1] - m2[0][1] * m2[1][0];
            assert!((det1.abs() - 1.0).abs() < 1e-12, "det1={det1}");
            assert!((det2.abs() - 1.0).abs() < 1e-12, "det2={det2}");
            for &b in &basis {
                let mapped = g.apply_zomega(b).expect("grid op apply");
                let bc = b.to_c64();
                let exp_re = m1[0][0] * bc.re + m1[0][1] * bc.im;
                let exp_im = m1[1][0] * bc.re + m1[1][1] * bc.im;
                let mc = mapped.to_c64();
                assert!((mc.re - exp_re).abs() < 1e-11 && (mc.im - exp_im).abs() < 1e-11);
            }
        }
    }

    #[test]
    fn gridsynth_optimal_t_count_and_accuracy() {
        let angles = [
            0.1234567,
            0.7,
            1.2345678,
            -2.5182818,
            0.00314159,
            PI / 7.0,
            PI / 13.0,
            2.1,
        ];
        for eps in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10] {
            let mut total_t = 0usize;
            for &a in &angles {
                let (gates, gamma) = synthesize_rz_gridsynth(a, eps)
                    .unwrap_or_else(|| panic!("gridsynth failed for a={a}, eps={eps}"));
                let t_cnt = gates
                    .iter()
                    .filter(|g| matches!(g, CTGate::T | CTGate::Tdg))
                    .count();
                total_t += t_cnt;
                let target_m = rz_matrix(a);
                let synth_m = eval_matrix(&gates);
                let err = op_norm_diff(&target_m, &synth_m, C64::cis(gamma));
                assert!(
                    err <= eps * (1.0 + 1e-9),
                    "a={a} eps={eps}: err={err:.3e} (T={t_cnt})"
                );
            }
            let avg_t = total_t as f64 / angles.len() as f64;
            let bound = 3.6 * (-eps.log2()) + 16.0;
            assert!(
                avg_t <= bound,
                "eps={eps}: avg T-count {avg_t:.1} exceeded optimal bound {bound:.1}"
            );
        }

        // Edge cases: near-Clifford angles at tight eps, exact multiples, and huge angles.
        let edge_cases = [
            (2e-9, 1e-9),
            (1e-9, 1e-10),
            (FRAC_PI_4 - 1e-9, 1e-10),
            (0.0, 1e-10),
            (FRAC_PI_8, 1e-10),
            (FRAC_PI_4, 1e-10),
            (-1e9 + 0.3, 1e-8),
            (1e10, 1e-8),
            (1e15, 1e-6),
        ];
        for (a, eps) in edge_cases {
            let (gates, gamma) = synthesize_rz_gridsynth(a, eps)
                .unwrap_or_else(|| panic!("gridsynth edge failed for a={a}, eps={eps}"));
            let target_m = rz_matrix(a);
            let synth_m = eval_matrix(&gates);
            let err = op_norm_diff(&target_m, &synth_m, C64::cis(gamma));
            assert!(
                err <= eps * (1.0 + 1e-9),
                "edge a={a} eps={eps}: err={err:.3e}"
            );
        }
    }
}

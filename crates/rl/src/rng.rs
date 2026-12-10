//! Deterministic, zero-dependency PRNG (SplitMix64 + Xoshiro256++) for reproducible
//! weight initialization, Gumbel noise sampling, and HER mini-batch sampling.

/// SplitMix64 generator used to seed `DeterministicRng` from a single `u64`.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Fast deterministic `Xoshiro256++` PRNG.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    s: [u64; 4],
}

impl DeterministicRng {
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [0u64; 4];
        for slot in &mut s {
            *slot = sm.next_u64();
        }
        // Guard against the all-zero absorbing state.
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Uniform `f64` in `[0, 1)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform `f32` in `(0, 1)` strictly bounded away from `0` and `1` (safe for `ln`).
    #[inline]
    pub fn next_open01_f32(&mut self) -> f32 {
        let u = ((self.next_u64() >> 40) as f32 + 0.5) * (1.0 / ((1u32 << 24) as f32));
        u.clamp(1e-7, 1.0 - 1e-7)
    }

    /// Uniform `f32` in `[-1, 1]`.
    #[inline]
    pub fn next_sym_f32(&mut self) -> f32 {
        (self.next_f64() * 2.0 - 1.0) as f32
    }

    /// Uniform `usize` in `[0, upper)` (unbiased rejection sampling).
    #[inline]
    pub fn gen_range_usize(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        let bound = upper as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % bound) as usize;
            }
        }
    }

    /// Sample standard Gumbel(0, 1) variate: `-ln(-ln(u))`.
    #[inline]
    pub fn sample_gumbel(&mut self) -> f32 {
        let u = self.next_open01_f32() as f64;
        (-(-u.ln()).ln()) as f32
    }
}

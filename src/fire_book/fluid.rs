//! The small 2-D fluid the burning books are drawn with: a collocated grid,
//! semi-Lagrangian advection and a red-black pressure solve, plus the value
//! noise that stirs it.
//!
//! Everything here is `+ - * /`, `sqrt`, `floor` and comparisons on `f32` and
//! integer hashing - the operations IEEE 754 defines to the last bit - so a
//! browser bakes the bytes a desktop does. No `sin`, no `exp`, no `powf`, and
//! no `mul_add`.

/// Integer lattice hash to `[0, 1)`.
fn hash(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut h = seed
        ^ (x as u32).wrapping_mul(0x9E37_79B1)
        ^ (y as u32).wrapping_mul(0x85EB_CA77)
        ^ (z as u32).wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h >> 8) as f32 / 16_777_216.0
}

/// `3t^2 - 2t^3` on a `t` already within `[0, 1]`.
pub(super) fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Smoothstep of `x` from `a` to `b`.
pub(super) fn step01(a: f32, b: f32, x: f32) -> f32 {
    smooth(((x - a) / (b - a)).clamp(0.0, 1.0))
}

/// Value noise in `[-1, 1]`.
pub(super) fn noise3(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let (fx, fy, fz) = (x.floor(), y.floor(), z.floor());
    let (ix, iy, iz) = (fx as i32, fy as i32, fz as i32);
    let (tx, ty, tz) = (smooth(x - fx), smooth(y - fy), smooth(z - fz));
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let at = |dx: i32, dy: i32, dz: i32| hash(ix + dx, iy + dy, iz + dz, seed);
    let plane = |dz: i32| {
        mix(
            mix(at(0, 0, dz), at(1, 0, dz), tx),
            mix(at(0, 1, dz), at(1, 1, dz), tx),
            ty,
        )
    };
    mix(plane(0), plane(1), tz) * 2.0 - 1.0
}

/// Bilinear read at grid point `(x, y)`, held to the grid.
pub(super) fn bilinear(f: &[f32], nx: usize, ny: usize, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, nx as f32 - 1.001);
    let y = y.clamp(0.0, ny as f32 - 1.001);
    let (i, j) = (x as usize, y as usize);
    let (tx, ty) = (x - i as f32, y - j as f32);
    let k = j * nx + i;
    let a = f[k] + (f[k + 1] - f[k]) * tx;
    let b = f[k + nx] + (f[k + nx + 1] - f[k + nx]) * tx;
    a + (b - a) * ty
}

/// Catmull-Rom read held inside its four neighbours: keeps a flame's edge
/// from washing out over many steps.
fn cubic(f: &[f32], nx: usize, ny: usize, x: f32, y: f32) -> f32 {
    if x < 1.0 || y < 1.0 || x >= nx as f32 - 2.0 || y >= ny as f32 - 2.0 {
        return bilinear(f, nx, ny, x, y);
    }
    let (i, j) = (x as usize, y as usize);
    let (tx, ty) = (x - i as f32, y - j as f32);
    let weights = |t: f32| {
        let t2 = t * t;
        let t3 = t2 * t;
        [
            0.5 * (-t + 2.0 * t2 - t3),
            0.5 * (2.0 - 5.0 * t2 + 3.0 * t3),
            0.5 * (t + 4.0 * t2 - 3.0 * t3),
            0.5 * (t3 - t2),
        ]
    };
    let (wx, wy) = (weights(tx), weights(ty));
    let mut s = 0.0;
    for (b, row) in wy.iter().enumerate() {
        let k = (j + b - 1) * nx + i - 1;
        s += row * (wx[0] * f[k] + wx[1] * f[k + 1] + wx[2] * f[k + 2] + wx[3] * f[k + 3]);
    }
    let k = j * nx + i;
    let (a, b, c, d) = (f[k], f[k + 1], f[k + nx], f[k + nx + 1]);
    s.clamp(a.min(b).min(c.min(d)), a.max(b).max(c.max(d)))
}

/// Two passes of a box blur each way, `r` texels either side.
pub(super) fn blur(f: &[f32], nx: usize, ny: usize, r: usize) -> Vec<f32> {
    let mut a = f.to_vec();
    let mut b = vec![0.0f32; f.len()];
    let n = 1.0 / (2 * r + 1) as f32;
    for _ in 0..2 {
        for j in 0..ny {
            for i in 0..nx {
                let mut s = 0.0;
                for k in i.saturating_sub(r)..(i + r + 1).min(nx) {
                    s += a[j * nx + k];
                }
                b[j * nx + i] = s * n;
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                let mut s = 0.0;
                for k in j.saturating_sub(r)..(j + r + 1).min(ny) {
                    s += b[k * nx + i];
                }
                a[j * nx + i] = s * n;
            }
        }
    }
    a
}

/// The flow: speeds in grid cells a step, row 0 at the foot.
pub(super) struct Fluid {
    nx: usize,
    ny: usize,
    /// Speed sideways.
    pub u: Vec<f32>,
    /// Speed upward.
    pub v: Vec<f32>,
    pressure: Vec<f32>,
    divergence: Vec<f32>,
    curl: Vec<f32>,
    /// Scratch, `nx * ny`; callers may borrow it between steps.
    pub scratch: Vec<f32>,
    scratch2: Vec<f32>,
}

impl Fluid {
    pub fn new(nx: usize, ny: usize) -> Self {
        let zero = || vec![0.0f32; nx * ny];
        Self {
            nx,
            ny,
            u: zero(),
            v: zero(),
            pressure: zero(),
            divergence: zero(),
            curl: zero(),
            scratch: zero(),
            scratch2: zero(),
        }
    }

    /// Give back the small whirls the coarse grid eats (vorticity
    /// confinement), by `strength`.
    pub fn confine(&mut self, strength: f32, dt: f32) {
        let (nx, ny) = (self.nx, self.ny);
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let k = j * nx + i;
                self.curl[k] =
                    0.5 * (self.v[k + 1] - self.v[k - 1] - self.u[k + nx] + self.u[k - nx]);
            }
        }
        for j in 2..ny - 2 {
            for i in 2..nx - 2 {
                let k = j * nx + i;
                let gx = 0.5 * (self.curl[k + 1].abs() - self.curl[k - 1].abs());
                let gy = 0.5 * (self.curl[k + nx].abs() - self.curl[k - nx].abs());
                let m = (gx * gx + gy * gy).sqrt() + 1e-5;
                let c = self.curl[k];
                self.u[k] += dt * strength * (gy / m) * c;
                self.v[k] -= dt * strength * (gx / m) * c;
            }
        }
    }

    /// Make the flow keep its volume. `floor`: the bottom row is ground, with
    /// no flow through it. `swell`: gas there grows by its heat squared times
    /// the factor.
    pub fn project(&mut self, sweeps: usize, floor: bool, swell: Option<(&[f32], f32)>) {
        let (nx, ny) = (self.nx, self.ny);
        if floor {
            for i in 0..nx {
                self.v[i] = 0.0;
                self.v[nx + i] = self.v[nx + i].max(0.0);
            }
        }
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let k = j * nx + i;
                self.divergence[k] =
                    0.5 * (self.u[k + 1] - self.u[k - 1] + self.v[k + nx] - self.v[k - nx]);
            }
        }
        if let Some((heat, by)) = swell {
            for (d, h) in self.divergence.iter_mut().zip(heat) {
                *d -= by * *h * *h;
            }
        }
        // Red-black over-relaxation, warm-started from the last step's
        // pressure. The sides are open (the border stays at zero); a floor
        // mirrors its neighbour.
        const OMEGA: f32 = 1.75;
        for _ in 0..sweeps {
            for colour in 0..2usize {
                if floor {
                    for i in 0..nx {
                        self.pressure[i] = self.pressure[nx + i];
                    }
                }
                for j in 1..ny - 1 {
                    let mut i = 1 + ((j + colour) & 1);
                    while i < nx - 1 {
                        let k = j * nx + i;
                        let p = &self.pressure;
                        let settled = 0.25
                            * (p[k - 1] + p[k + 1] + p[k - nx] + p[k + nx] - self.divergence[k]);
                        self.pressure[k] += OMEGA * (settled - self.pressure[k]);
                        i += 2;
                    }
                }
            }
        }
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let k = j * nx + i;
                self.u[k] -= 0.5 * (self.pressure[k + 1] - self.pressure[k - 1]);
                self.v[k] -= 0.5 * (self.pressure[k + nx] - self.pressure[k - nx]);
            }
        }
    }

    /// Carry the flow along itself, keeping `keep` of it, in a draught of
    /// `up` cells a step.
    pub fn advect_velocity(&mut self, dt: f32, keep: f32, up: f32) {
        let (nx, ny) = (self.nx, self.ny);
        for j in 0..ny {
            for i in 0..nx {
                let k = j * nx + i;
                let x = i as f32 - dt * self.u[k];
                let y = j as f32 - dt * (self.v[k] + up);
                self.scratch[k] = keep * bilinear(&self.u, nx, ny, x, y);
                self.scratch2[k] = keep * bilinear(&self.v, nx, ny, x, y);
            }
        }
        // A touch of friction: a collocated grid else grows a ripple one cell
        // wide that the pressure cannot see.
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let k = j * nx + i;
                let rub =
                    |f: &[f32]| 0.80 * f[k] + 0.05 * (f[k - 1] + f[k + 1] + f[k - nx] + f[k + nx]);
                self.u[k] = rub(&self.scratch);
                self.v[k] = rub(&self.scratch2);
            }
        }
    }

    /// Carry `f` along the flow; what comes in over the edge is nothing.
    pub fn advect(&mut self, f: &mut Vec<f32>, dt: f32, up: f32) {
        let (nx, ny) = (self.nx, self.ny);
        for j in 0..ny {
            for i in 0..nx {
                let k = j * nx + i;
                let x = i as f32 - dt * self.u[k];
                let y = j as f32 - dt * (self.v[k] + up);
                let outside = x < 0.0 || y < 0.0 || x > nx as f32 - 1.0 || y > ny as f32 - 1.0;
                self.scratch[k] = if outside { 0.0 } else { cubic(f, nx, ny, x, y) };
            }
        }
        core::mem::swap(f, &mut self.scratch);
    }
}

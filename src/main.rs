use minifb::{Key, MouseButton, MouseMode, Window, WindowOptions};

const CELL_SIZE: usize = 10;
const N: usize = 80;

const WIDTH: usize = CELL_SIZE * N;
const HEIGHT: usize = CELL_SIZE * N;

const STRIDE: usize = N + 2;
const SIZE: usize = STRIDE * STRIDE;

const SOLVER_ITERS: usize = 10;
const SUBSTEPS: usize = 3;

const EXPOSURE: f32 = 2.5;
const GAMMA: f32 = 2.2;

struct Fluid {
    density: Vec<f32>,
    s: Vec<f32>,
    vx: Vec<f32>,
    vy: Vec<f32>,
    vx0: Vec<f32>,
    vy0: Vec<f32>,
}

impl Fluid {
    fn new() -> Self {
        Self {
            density: vec![0.0; SIZE],
            s: vec![0.0; SIZE],
            vx: vec![0.0; SIZE],
            vy: vec![0.0; SIZE],
            vx0: vec![0.0; SIZE],
            vy0: vec![0.0; SIZE],
        }
    }

    fn step(&mut self, diff: f32, visc: f32, dt: f32) {
        diffuse(1, &mut self.vx0, &self.vx, visc, dt);
        diffuse(2, &mut self.vy0, &self.vy, visc, dt);
        project(&mut self.vx0, &mut self.vy0, &mut self.vx, &mut self.vy);

        advect(&mut self.vx, &self.vx0, &self.vx0, &self.vy0, dt);
        advect(&mut self.vy, &self.vy0, &self.vx0, &self.vy0, dt);
        project(&mut self.vx, &mut self.vy, &mut self.vx0, &mut self.vy0);

        diffuse(0, &mut self.s, &self.density, diff, dt);
        advect(&mut self.density, &self.s, &self.vx, &self.vy, dt);
    }
}

fn main() {
    let mut window = Window::new(".", WIDTH, HEIGHT, WindowOptions::default()).unwrap();

    let mut buffer = vec![0u32; WIDTH * HEIGHT];
    let mut grid = vec![0u32; WIDTH * HEIGHT];

    for x in (0..WIDTH).step_by(CELL_SIZE) {
        for y in 0..HEIGHT {
            grid[y * WIDTH + x] = 0x202020;
        }
    }

    let mut fluid = Fluid::new();

    let dt = 0.03;
    let diffusion = 0.0001;
    let viscosity = 0.0001;

    while window.is_open() && !window.is_key_down(Key::Escape) {
        buffer.copy_from_slice(&grid);

        for _ in 0..SUBSTEPS {
            fluid.step(diffusion, viscosity, dt);
        }

        if window.get_mouse_down(MouseButton::Left) {
            if let Some((mx, my)) = window.get_mouse_pos(MouseMode::Clamp) {
                let x = (mx as usize / CELL_SIZE).clamp(1, N);
                let y = (my as usize / CELL_SIZE).clamp(1, N);
                let idx = x + STRIDE * y;

                fluid.density[idx] += 1.0;
                fluid.vx[idx] += 10.0;
            }
        }

        for y in 1..=N {
            let py = (y - 1) * CELL_SIZE;
            let row = y * STRIDE;
            for x in 1..=N {
                let idx = row + x;
                let d = fluid.density[idx];
                if d < 0.001 {
                    continue;
                }

                let d = fluid.density[idx];

                let brightness = 1.0 - (-d * EXPOSURE).exp();

                let brightness = brightness.powf(1.0 / GAMMA);

                let c = (brightness.clamp(0.0, 1.0) * 255.0) as u32;

                let color = (c << 16) | (c << 8) | c;

                let px = (x - 1) * CELL_SIZE;

                for dy in 0..CELL_SIZE {
                    let start = (py + dy) * WIDTH + px;
                    buffer[start..start + CELL_SIZE].fill(color);
                }
            }
        }

        window.update_with_buffer(&buffer, WIDTH, HEIGHT).unwrap();
    }
}

fn advect(d: &mut [f32], d0: &[f32], vx: &[f32], vy: &[f32], dt: f32) {
    let dt0 = dt * N as f32;

    for j in 1..=N {
        let row = j * STRIDE;
        for i in 1..=N {
            let idx = row + i;

            let mut x = i as f32 - dt0 * vx[idx];
            let mut y = j as f32 - dt0 * vy[idx];

            x = x.clamp(0.5, N as f32 + 0.5);
            y = y.clamp(0.5, N as f32 + 0.5);

            let i0 = x as usize;
            let j0 = y as usize;

            let i1 = i0 + 1;
            let j1 = j0 + 1;

            let s1 = x - i0 as f32;
            let s0 = 1.0 - s1;
            let t1 = y - j0 as f32;
            let t0 = 1.0 - t1;

            let idx00 = i0 + STRIDE * j0;
            let idx01 = i0 + STRIDE * j1;
            let idx10 = i1 + STRIDE * j0;
            let idx11 = i1 + STRIDE * j1;

            d[idx] =
                s0 * (t0 * d0[idx00] + t1 * d0[idx01]) + s1 * (t0 * d0[idx10] + t1 * d0[idx11]);
        }
    }
}

fn diffuse(b: i32, x: &mut [f32], x0: &[f32], diff: f32, dt: f32) {
    let a = dt * diff * (N * N) as f32;

    for _ in 0..SOLVER_ITERS {
        for j in 1..=N {
            let row = j * STRIDE;
            for i in 1..=N {
                let idx = row + i;
                x[idx] = (x0[idx]
                    + a * (x[idx - 1] + x[idx + 1] + x[idx - STRIDE] + x[idx + STRIDE]))
                    / (1.0 + 4.0 * a);
            }
        }
        set_bnd(b, x);
    }
}

fn project(vx: &mut [f32], vy: &mut [f32], p: &mut [f32], div: &mut [f32]) {
    for j in 1..=N {
        let row = j * STRIDE;
        for i in 1..=N {
            let idx = row + i;
            div[idx] =
                -0.5 * (vx[idx + 1] - vx[idx - 1] + vy[idx + STRIDE] - vy[idx - STRIDE]) / N as f32;
            p[idx] = 0.0;
        }
    }

    set_bnd(0, div);
    set_bnd(0, p);

    for _ in 0..SOLVER_ITERS {
        for j in 1..=N {
            let row = j * STRIDE;
            for i in 1..=N {
                let idx = row + i;
                p[idx] =
                    (div[idx] + p[idx - 1] + p[idx + 1] + p[idx - STRIDE] + p[idx + STRIDE]) / 4.0;
            }
        }
        set_bnd(0, p);
    }

    for j in 1..=N {
        let row = j * STRIDE;
        for i in 1..=N {
            let idx = row + i;
            vx[idx] -= 0.5 * (p[idx + 1] - p[idx - 1]) * N as f32;
            vy[idx] -= 0.5 * (p[idx + STRIDE] - p[idx - STRIDE]) * N as f32;
        }
    }

    set_bnd(1, vx);
    set_bnd(2, vy);
}

fn set_bnd(b: i32, x: &mut [f32]) {
    for i in 1..=N {
        x[i] = if b == 2 {
            -x[i + STRIDE]
        } else {
            x[i + STRIDE]
        };
        x[i + STRIDE * (N + 1)] = if b == 2 {
            -x[i + STRIDE * N]
        } else {
            x[i + STRIDE * N]
        };
        x[STRIDE * i] = if b == 1 {
            -x[STRIDE * i + 1]
        } else {
            x[STRIDE * i + 1]
        };
        x[STRIDE * i + N + 1] = if b == 1 {
            -x[STRIDE * i + N]
        } else {
            x[STRIDE * i + N]
        };
    }
}

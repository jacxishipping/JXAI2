//! Diagnostic ABBA measurements; not a release performance acceptance gate.
use rci_quant::{QuantFormat, QuantMatrix, optimized::QuantExecutor};
use std::{hint::black_box, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    for format in [QuantFormat::Q4_0, QuantFormat::Q8_0] {
        let (rows, columns) = (256, 1024);
        let mut bytes = vec![0u8; rows * format.row_bytes(columns)?];
        for (index, block) in bytes.chunks_exact_mut(format.block_bytes()).enumerate() {
            block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
            for (i, b) in block[2..].iter_mut().enumerate() {
                *b = ((index * 11 + i * 17) % 256) as u8;
            }
        }
        let matrix = QuantMatrix::new(format, rows, columns, &bytes)?;
        let input: Vec<_> = (0..columns).map(|i| (i % 19) as f32 / 19. - 0.5).collect();
        let mut output = vec![0.; rows];
        let scalar = QuantExecutor::scalar();
        let native = QuantExecutor::new();
        for executor in [&scalar, &native] {
            for _ in 0..10 {
                executor.gemv(&matrix, &input, &mut output)?;
                black_box(&output);
            }
        }
        for round in 0..8 {
            for executor in if round % 2 == 0 {
                [&scalar, &native]
            } else {
                [&native, &scalar]
            } {
                let start = Instant::now();
                for _ in 0..100 {
                    executor.gemv(
                        black_box(&matrix),
                        black_box(&input),
                        black_box(&mut output),
                    )?;
                    black_box(&output);
                }
                println!(
                    "{format:?},{:?},{round},{}",
                    executor.backend(&matrix),
                    start.elapsed().as_nanos() / 100
                );
            }
        }
    }

    let format = QuantFormat::Q4_0;
    let (rows, columns) = (256, 1024);
    let mut bytes = vec![0u8; rows * format.row_bytes(columns)?];
    for block in bytes.chunks_exact_mut(format.block_bytes()) {
        block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
        block[2..].fill(0x97);
    }
    let matrix = QuantMatrix::new(format, rows, columns, &bytes)?;
    let executor = QuantExecutor::new();
    for tokens in [4, 16] {
        let input = vec![0.125; tokens * columns];
        let mut out = vec![0.; tokens * rows];
        for tiled in [false, true] {
            for _ in 0..10 {
                if tiled {
                    executor.gemm_tiled(&matrix, tokens, &input, &mut out)?;
                } else {
                    executor.gemm(&matrix, tokens, &input, &mut out)?;
                }
                black_box(&out);
            }
        }
        for round in 0..8 {
            for tiled in if round % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let start = Instant::now();
                for _ in 0..20 {
                    if tiled {
                        executor.gemm_tiled(
                            black_box(&matrix),
                            tokens,
                            black_box(&input),
                            black_box(&mut out),
                        )?;
                    } else {
                        executor.gemm(
                            black_box(&matrix),
                            tokens,
                            black_box(&input),
                            black_box(&mut out),
                        )?;
                    }
                    black_box(&out);
                }
                println!(
                    "GEMM_Q4_0_{tokens},{tiled},{round},{}",
                    start.elapsed().as_nanos() / 20
                );
            }
        }
    }
    Ok(())
}

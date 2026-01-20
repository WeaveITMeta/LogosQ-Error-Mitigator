//! Benchmarks for LogosQ Error Mitigator

use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId};
use logosq_error_mitigator::*;
use std::collections::HashMap;

fn bench_zne_extrapolation(c: &mut Criterion) {
    let mut group = c.benchmark_group("zne_extrapolation");
    
    group.bench_function("linear_2_points", |b| {
        let zne = ZeroNoiseExtrapolation::new()
            .with_extrapolator(Extrapolator::Linear);
        let data = vec![(1.0, 0.8), (2.0, 0.6)];
        
        b.iter(|| {
            black_box(zne.extrapolate(&data).unwrap())
        });
    });
    
    group.bench_function("richardson_3_points", |b| {
        let zne = ZeroNoiseExtrapolation::new()
            .with_extrapolator(Extrapolator::Richardson);
        let data = vec![(1.0, 0.9), (2.0, 0.7), (3.0, 0.5)];
        
        b.iter(|| {
            black_box(zne.extrapolate(&data).unwrap())
        });
    });
    
    group.bench_function("exponential_5_points", |b| {
        let zne = ZeroNoiseExtrapolation::new()
            .with_extrapolator(Extrapolator::Exponential);
        let data = vec![
            (1.0, 0.9), (1.5, 0.8), (2.0, 0.7), (2.5, 0.6), (3.0, 0.5)
        ];
        
        b.iter(|| {
            black_box(zne.extrapolate(&data).unwrap())
        });
    });
    
    group.finish();
}

fn bench_calibration_matrix_creation(c: &mut Criterion) {
    let mut group = c.benchmark_group("calibration_matrix");
    
    for num_qubits in [1, 2, 3].iter() {
        group.bench_with_input(
            BenchmarkId::new("qubits", num_qubits),
            num_qubits,
            |b, &n| {
                b.iter(|| {
                    black_box(CalibrationMatrix::identity(n))
                });
            },
        );
    }
    
    group.finish();
}

fn bench_calibration_matrix_inverse(c: &mut Criterion) {
    let mut group = c.benchmark_group("calibration_inverse");
    
    // 1-qubit (2x2 matrix)
    group.bench_function("1_qubit", |b| {
        let matrix = vec![
            vec![0.98, 0.02],
            vec![0.03, 0.97],
        ];
        let refs: Vec<&[f64]> = matrix.iter().map(|r| r.as_slice()).collect();
        let cal = CalibrationMatrix::from_confusion_matrix(&refs).unwrap();
        let probs = vec![0.5, 0.5];
        
        b.iter(|| {
            black_box(cal.apply_inverse(&probs).unwrap())
        });
    });
    
    // 2-qubit (4x4 matrix)
    group.bench_function("2_qubit", |b| {
        let cal = CalibrationMatrix::identity(2);
        let probs = vec![0.25, 0.25, 0.25, 0.25];
        
        b.iter(|| {
            black_box(cal.apply_inverse(&probs).unwrap())
        });
    });
    
    group.finish();
}

fn bench_measurement_mitigation(c: &mut Criterion) {
    let mut group = c.benchmark_group("measurement_mitigation");
    
    group.bench_function("1_qubit_apply", |b| {
        let matrix = vec![
            vec![0.95, 0.05],
            vec![0.05, 0.95],
        ];
        let refs: Vec<&[f64]> = matrix.iter().map(|r| r.as_slice()).collect();
        let cal = CalibrationMatrix::from_confusion_matrix(&refs).unwrap();
        let mitigator = MeasurementMitigator::new(cal);
        let counts = vec![("0", 500), ("1", 500)];
        
        b.iter(|| {
            black_box(mitigator.apply(&counts).unwrap())
        });
    });
    
    group.finish();
}

fn bench_fidelity_calculation(c: &mut Criterion) {
    let mut group = c.benchmark_group("fidelity");
    
    for num_states in [2, 4, 8, 16, 32].iter() {
        group.bench_with_input(
            BenchmarkId::new("states", num_states),
            num_states,
            |b, &n| {
                let p: Vec<f64> = (0..n).map(|_| 1.0 / n as f64).collect();
                let q: Vec<f64> = (0..n).map(|_| 1.0 / n as f64).collect();
                
                b.iter(|| {
                    black_box(fidelity(&p, &q).unwrap())
                });
            },
        );
    }
    
    group.finish();
}

fn bench_tvd_calculation(c: &mut Criterion) {
    let mut group = c.benchmark_group("total_variation_distance");
    
    for num_states in [2, 4, 8, 16, 32].iter() {
        group.bench_with_input(
            BenchmarkId::new("states", num_states),
            num_states,
            |b, &n| {
                let p: Vec<f64> = (0..n).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
                let q: Vec<f64> = (0..n).map(|_| 1.0 / n as f64).collect();
                
                b.iter(|| {
                    black_box(total_variation_distance(&p, &q).unwrap())
                });
            },
        );
    }
    
    group.finish();
}

fn bench_quasi_probability_gamma(c: &mut Criterion) {
    let mut group = c.benchmark_group("quasi_probability_gamma");
    
    for num_ops in [4, 16, 64, 256].iter() {
        group.bench_with_input(
            BenchmarkId::new("operations", num_ops),
            num_ops,
            |b, &n| {
                let ops: Vec<String> = (0..n).map(|i| format!("op_{}", i)).collect();
                let coeffs: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.1 } else { -0.05 }).collect();
                let rep = QuasiProbabilityRepresentation::new(ops, coeffs);
                
                b.iter(|| {
                    black_box(rep.gamma())
                });
            },
        );
    }
    
    group.finish();
}

fn bench_error_mitigator_composite(c: &mut Criterion) {
    c.bench_function("composite_mitigator_overhead", |b| {
        let mitigator = ErrorMitigator::new()
            .with_strategy(MitigationStrategy::ZNE {
                scale_factors: vec![1.0, 1.5, 2.0],
            })
            .with_strategy(MitigationStrategy::PEC { gamma: 1.5 })
            .with_strategy(MitigationStrategy::MeasurementCorrection);
        
        b.iter(|| {
            black_box(mitigator.total_overhead())
        });
    });
    
    c.bench_function("composite_mitigator_expectation", |b| {
        let mitigator = ErrorMitigator::new()
            .with_strategy(MitigationStrategy::ZNE {
                scale_factors: vec![1.0, 2.0],
            });
        
        b.iter(|| {
            black_box(mitigator.mitigate_expectation(0.85).unwrap())
        });
    });
}

fn bench_noise_rate_estimation(c: &mut Criterion) {
    c.bench_function("estimate_noise_rate", |b| {
        b.iter(|| {
            black_box(estimate_noise_rate(1.0, 0.85))
        });
    });
}

fn bench_hardware_calibration_conversion(c: &mut Criterion) {
    c.bench_function("calibration_to_noise_params", |b| {
        let calibration = HardwareCalibration {
            device: "test".to_string(),
            readout_errors: vec![0.02; 127],
            t1_times: vec![100.0; 127],
            t2_times: vec![80.0; 127],
            single_qubit_errors: vec![0.001; 127],
            two_qubit_errors: vec![],
        };
        
        b.iter(|| {
            black_box(calibration.to_noise_model_params())
        });
    });
    
    c.bench_function("calibration_to_matrix", |b| {
        let calibration = HardwareCalibration {
            device: "test".to_string(),
            readout_errors: vec![0.02],
            t1_times: vec![100.0],
            t2_times: vec![80.0],
            single_qubit_errors: vec![0.001],
            two_qubit_errors: vec![],
        };
        
        b.iter(|| {
            black_box(calibration.to_calibration_matrix().unwrap())
        });
    });
}

criterion_group!(
    benches,
    bench_zne_extrapolation,
    bench_calibration_matrix_creation,
    bench_calibration_matrix_inverse,
    bench_measurement_mitigation,
    bench_fidelity_calculation,
    bench_tvd_calculation,
    bench_quasi_probability_gamma,
    bench_error_mitigator_composite,
    bench_noise_rate_estimation,
    bench_hardware_calibration_conversion,
);

criterion_main!(benches);

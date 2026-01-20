//! Integration tests for LogosQ Error Mitigator

use logosq_error_mitigator::*;
use std::collections::HashMap;

#[test]
fn test_zne_creation() {
    let zne = ZeroNoiseExtrapolation::new()
        .with_scale_factors(&[1.0, 2.0, 3.0])
        .with_extrapolator(Extrapolator::Richardson)
        .with_noise_scaling(NoiseScaling::UnitaryFolding);
    
    assert_eq!(zne.scale_factors().len(), 3);
}

#[test]
fn test_zne_linear_extrapolation() {
    let zne = ZeroNoiseExtrapolation::new()
        .with_extrapolator(Extrapolator::Linear);

    // Linear data: y = -0.2x + 1.0
    let data = vec![(1.0, 0.8), (2.0, 0.6)];
    let result = zne.extrapolate(&data).unwrap();

    // At x=0, y should be 1.0
    assert!((result - 1.0).abs() < 0.01);
}

#[test]
fn test_zne_richardson_extrapolation() {
    let zne = ZeroNoiseExtrapolation::new()
        .with_extrapolator(Extrapolator::Richardson);

    let data = vec![(1.0, 0.9), (2.0, 0.7), (3.0, 0.5)];
    let result = zne.extrapolate(&data).unwrap();

    // Should extrapolate towards higher value
    assert!(result > 0.9);
}

#[test]
fn test_zne_polynomial_extrapolation() {
    let zne = ZeroNoiseExtrapolation::new()
        .with_extrapolator(Extrapolator::Polynomial { degree: 2 });

    let data = vec![(1.0, 0.9), (2.0, 0.7), (3.0, 0.5)];
    let result = zne.extrapolate(&data).unwrap();

    // Should produce a reasonable result
    assert!(result.is_finite());
}

#[test]
fn test_zne_exponential_extrapolation() {
    let zne = ZeroNoiseExtrapolation::new()
        .with_extrapolator(Extrapolator::Exponential);

    let data = vec![(1.0, 0.9), (2.0, 0.7), (3.0, 0.5)];
    let result = zne.extrapolate(&data).unwrap();

    assert!(result.is_finite());
}

#[test]
fn test_zne_insufficient_data() {
    let zne = ZeroNoiseExtrapolation::new();

    let data = vec![(1.0, 0.9)]; // Only 1 point
    let result = zne.extrapolate(&data);

    assert!(result.is_err());
}

#[test]
fn test_zne_overhead() {
    let zne = ZeroNoiseExtrapolation::new()
        .with_scale_factors(&[1.0, 1.5, 2.0, 2.5, 3.0]);
    
    assert_eq!(zne.overhead(), 5.0);
}

#[test]
fn test_pec_creation() {
    let pec = ProbabilisticErrorCancellation::new()
        .with_num_samples(2000);
    
    assert_eq!(pec.name(), "Probabilistic Error Cancellation");
}

#[test]
fn test_pec_with_representation() {
    let rep = QuasiProbabilityRepresentation::new(
        vec!["I".to_string(), "X".to_string(), "Y".to_string(), "Z".to_string()],
        vec![1.0, 0.1, -0.05, 0.05],
    );
    
    let pec = ProbabilisticErrorCancellation::new()
        .add_representation("CNOT", rep);
    
    // Should not panic
}

#[test]
fn test_quasi_probability_gamma() {
    let rep = QuasiProbabilityRepresentation::new(
        vec!["I".to_string(), "X".to_string()],
        vec![1.2, -0.2],
    );
    
    // gamma = |1.2| + |-0.2| = 1.4
    assert!((rep.gamma() - 1.4).abs() < 1e-10);
}

#[test]
fn test_pec_overhead() {
    let rep = QuasiProbabilityRepresentation::new(
        vec!["I".to_string(), "X".to_string()],
        vec![1.2, -0.2],
    );
    
    let pec = ProbabilisticErrorCancellation::new()
        .add_representation("gate", rep);
    
    // overhead = gamma^2 = 1.4^2 = 1.96
    assert!((pec.overhead() - 1.96).abs() < 0.01);
}

#[test]
fn test_calibration_matrix_identity() {
    let cal = CalibrationMatrix::identity(2);
    
    assert_eq!(cal.num_qubits(), 2);
    assert_eq!(cal.num_states(), 4);
}

#[test]
fn test_calibration_matrix_from_confusion() {
    let matrix = vec![
        vec![0.98, 0.02],
        vec![0.03, 0.97],
    ];
    let refs: Vec<&[f64]> = matrix.iter().map(|r| r.as_slice()).collect();
    
    let cal = CalibrationMatrix::from_confusion_matrix(&refs).unwrap();
    
    assert_eq!(cal.num_qubits(), 1);
    assert_eq!(cal.num_states(), 2);
}

#[test]
fn test_calibration_matrix_apply_inverse() {
    let matrix = vec![
        vec![0.95, 0.05],
        vec![0.05, 0.95],
    ];
    let refs: Vec<&[f64]> = matrix.iter().map(|r| r.as_slice()).collect();
    let cal = CalibrationMatrix::from_confusion_matrix(&refs).unwrap();

    let probs = vec![0.5, 0.5];
    let mitigated = cal.apply_inverse(&probs).unwrap();

    // Should be close to original for near-identity matrix
    assert!((mitigated[0] - 0.5).abs() < 0.1);
    assert!((mitigated[1] - 0.5).abs() < 0.1);
}

#[test]
fn test_measurement_mitigator_creation() {
    let cal = CalibrationMatrix::identity(1);
    let mitigator = MeasurementMitigator::new(cal);
    
    assert_eq!(mitigator.name(), "Measurement Error Mitigation");
}

#[test]
fn test_measurement_mitigator_apply() {
    let matrix = vec![
        vec![0.95, 0.05],
        vec![0.05, 0.95],
    ];
    let refs: Vec<&[f64]> = matrix.iter().map(|r| r.as_slice()).collect();
    let cal = CalibrationMatrix::from_confusion_matrix(&refs).unwrap();
    let mitigator = MeasurementMitigator::new(cal);

    let counts = vec![("0", 450), ("1", 550)];
    let result = mitigator.apply(&counts).unwrap();

    assert!(result.contains_key("0"));
    assert!(result.contains_key("1"));
}

#[test]
fn test_error_mitigator_creation() {
    let mitigator = ErrorMitigator::new()
        .with_strategy(MitigationStrategy::ZNE {
            scale_factors: vec![1.0, 2.0, 3.0],
        })
        .with_strategy(MitigationStrategy::MeasurementCorrection);
    
    // Should not panic
}

#[test]
fn test_error_mitigator_with_calibration() {
    let cal = CalibrationMatrix::identity(1);
    let mitigator = ErrorMitigator::new()
        .with_calibration(cal)
        .with_strategy(MitigationStrategy::MeasurementCorrection);
    
    // Should not panic
}

#[test]
fn test_error_mitigator_total_overhead() {
    let mitigator = ErrorMitigator::new()
        .with_strategy(MitigationStrategy::ZNE {
            scale_factors: vec![1.0, 2.0, 3.0],
        })
        .with_strategy(MitigationStrategy::PEC { gamma: 1.5 });
    
    // overhead = 3 * 1.5^2 = 3 * 2.25 = 6.75
    assert!((mitigator.total_overhead() - 6.75).abs() < 0.01);
}

#[test]
fn test_error_mitigator_mitigate_expectation() {
    let mitigator = ErrorMitigator::new()
        .with_strategy(MitigationStrategy::ZNE {
            scale_factors: vec![1.0, 2.0],
        });
    
    let result = mitigator.mitigate_expectation(0.85).unwrap();
    
    // ZNE passes through for single value
    assert_eq!(result, 0.85);
}

#[test]
fn test_fidelity_identical() {
    let p = vec![0.5, 0.5];
    let q = vec![0.5, 0.5];
    
    let f = fidelity(&p, &q).unwrap();
    assert!((f - 1.0).abs() < 1e-10);
}

#[test]
fn test_fidelity_orthogonal() {
    let p = vec![1.0, 0.0];
    let q = vec![0.0, 1.0];
    
    let f = fidelity(&p, &q).unwrap();
    assert!((f - 0.0).abs() < 1e-10);
}

#[test]
fn test_fidelity_dimension_mismatch() {
    let p = vec![0.5, 0.5];
    let q = vec![0.33, 0.33, 0.34];
    
    let result = fidelity(&p, &q);
    assert!(result.is_err());
}

#[test]
fn test_total_variation_distance_identical() {
    let p = vec![0.5, 0.5];
    let q = vec![0.5, 0.5];
    
    let tvd = total_variation_distance(&p, &q).unwrap();
    assert!((tvd - 0.0).abs() < 1e-10);
}

#[test]
fn test_total_variation_distance_orthogonal() {
    let p = vec![1.0, 0.0];
    let q = vec![0.0, 1.0];
    
    let tvd = total_variation_distance(&p, &q).unwrap();
    assert!((tvd - 1.0).abs() < 1e-10);
}

#[test]
fn test_estimate_noise_rate() {
    let ideal = 1.0;
    let noisy = 0.9;
    
    let rate = estimate_noise_rate(ideal, noisy);
    assert!((rate - 0.1).abs() < 1e-10);
}

#[test]
fn test_estimate_noise_rate_zero_ideal() {
    let rate = estimate_noise_rate(0.0, 0.1);
    assert_eq!(rate, 0.0);
}

#[test]
fn test_hardware_calibration_to_noise_params() {
    let calibration = HardwareCalibration {
        device: "test".to_string(),
        readout_errors: vec![0.02, 0.03],
        t1_times: vec![100.0, 95.0],
        t2_times: vec![80.0, 75.0],
        single_qubit_errors: vec![0.001, 0.0015],
        two_qubit_errors: vec![(0, 1, 0.01)],
    };
    
    let params = calibration.to_noise_model_params();
    
    assert!(params.t1_us > 0.0);
    assert!(params.t2_us > 0.0);
    assert!(params.depolarizing_rate > 0.0);
    assert!(params.readout_error > 0.0);
}

#[test]
fn test_hardware_calibration_to_matrix() {
    let calibration = HardwareCalibration {
        device: "test".to_string(),
        readout_errors: vec![0.02],
        t1_times: vec![100.0],
        t2_times: vec![80.0],
        single_qubit_errors: vec![0.001],
        two_qubit_errors: vec![],
    };
    
    let cal_matrix = calibration.to_calibration_matrix().unwrap();
    assert_eq!(cal_matrix.num_qubits(), 1);
}

#[test]
fn test_mitigation_error_display() {
    let err = MitigationError::InsufficientData { required: 3, provided: 1 };
    assert!(err.to_string().contains("3"));
    assert!(err.to_string().contains("1"));
    
    let err = MitigationError::InvalidScaleFactor { value: 0.5 };
    assert!(err.to_string().contains("0.5"));
    
    let err = MitigationError::SingularMatrix;
    assert!(err.to_string().contains("singular"));
    
    let err = MitigationError::InvalidProbability { value: 1.5 };
    assert!(err.to_string().contains("1.5"));
}

#[test]
fn test_noise_scaling_variants() {
    let _pulse = NoiseScaling::PulseStretching;
    let _folding = NoiseScaling::UnitaryFolding;
    let _prob = NoiseScaling::ProbabilisticScaling;
}

#[test]
fn test_extrapolator_variants() {
    let _linear = Extrapolator::Linear;
    let _poly = Extrapolator::Polynomial { degree: 2 };
    let _richardson = Extrapolator::Richardson;
    let _exp = Extrapolator::Exponential;
}

#[test]
fn test_mitigation_strategy_custom() {
    let strategy = MitigationStrategy::Custom {
        name: "test".to_string(),
        mitigate_fn: |x| x * 1.1,
        overhead: 1.0,
    };
    
    let mitigator = ErrorMitigator::new().with_strategy(strategy);
    let result = mitigator.mitigate_expectation(1.0).unwrap();
    
    assert!((result - 1.1).abs() < 1e-10);
}

#[cfg(not(feature = "ai"))]
#[test]
fn test_neural_mitigator_without_feature() {
    let result = NeuralMitigator::load("test.pt");
    assert!(result.is_err());
}

#[test]
fn test_zne_with_realistic_data() {
    let zne = ZeroNoiseExtrapolation::new()
        .with_scale_factors(&[1.0, 1.5, 2.0])
        .with_extrapolator(Extrapolator::Richardson);
    
    // Simulate VQE energy at different noise levels
    // Ideal energy: -1.137 Ha
    // Noise causes energy to drift towards 0
    let data = vec![
        (1.0, -0.95),   // 1x noise
        (1.5, -0.85),   // 1.5x noise
        (2.0, -0.75),   // 2x noise
    ];
    
    let mitigated = zne.extrapolate(&data).unwrap();
    
    // Should extrapolate to a more negative value (closer to ideal)
    assert!(mitigated < -0.95);
}

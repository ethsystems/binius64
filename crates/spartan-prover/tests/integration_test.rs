// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use binius_field::{Ghash128b as B128, Random, arch::OptimalPackedB128};
use binius_hash::StdHashSuite;
use binius_iop_prover::prover_rand::ProverRand;
use binius_spartan_frontend::{
	circuit_builder::{CircuitBuilder, ConstraintBuilder, InstanceGenerator, WitnessGenerator},
	circuits::powers,
	compiler::compile,
};
use binius_spartan_prover::Prover;
use binius_spartan_verifier::{Verifier, config::StdChallenger};
use binius_transcript::ProverTranscript;
use rand::{SeedableRng, rngs::StdRng};

// Build a power7 circuit: assert that x^7 = y
fn power7_circuit<Builder: CircuitBuilder>(
	builder: &mut Builder,
	x_wire: Builder::Wire,
	y_wire: Builder::Wire,
) {
	let powers_vec = powers(builder, x_wire, 7);
	let x7 = powers_vec[6]; // x^7 is the 7th element (0-indexed)
	builder.assert_eq(x7, y_wire);
}

#[test]
fn test_power7_circuit_prover_verifier() {
	// Build the constraint system
	let mut constraint_builder = ConstraintBuilder::new();
	let x_wire = constraint_builder.alloc_inout();
	let y_wire = constraint_builder.alloc_inout();
	power7_circuit(&mut constraint_builder, x_wire, y_wire);
	let (cs, layout) = compile(constraint_builder);

	// Setup prover and verifier
	let log_inv_rate = 1;
	let verifier =
		Verifier::<_, StdHashSuite>::setup(cs, log_inv_rate).expect("verifier setup failed");
	let prover =
		Prover::<OptimalPackedB128, StdHashSuite>::setup(&verifier).expect("prover setup failed");

	let cs = verifier.constraint_system();
	let layout = layout.with_blinding(*cs.blinding_info());

	// Choose test values: x = random, y = x^7
	let mut rng = StdRng::seed_from_u64(0);
	let x_val = B128::random(&mut rng);
	let y_val = x_val * x_val * x_val * x_val * x_val * x_val * x_val; // x^7

	// Generate witness
	let mut witness_gen = WitnessGenerator::new(&layout);
	let x_assigned = witness_gen.write_inout(x_wire, x_val);
	let y_assigned = witness_gen.write_inout(y_wire, y_val);
	power7_circuit(&mut witness_gen, x_assigned, y_assigned);
	let witness = witness_gen.build().expect("failed to build witness");

	// Validate witness satisfies constraints
	cs.validate(&witness);

	// The verifier reconstructs the public vector (constants + inout) itself by re-running the
	// circuit with an InstanceGenerator; under W1 the power chain is private, so this must match
	// the witness's public segment.
	let mut instance_gen = InstanceGenerator::new(&layout);
	let x_instance = instance_gen.write_inout(x_wire, x_val);
	let y_instance = instance_gen.write_inout(y_wire, y_val);
	power7_circuit(&mut instance_gen, x_instance, y_instance);
	let public = instance_gen.build();
	assert_eq!(public, witness.public(), "InstanceGenerator public must match witness public");

	// Generate proof
	let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
	prover
		.prove(&witness, ProverRand::new([0; 32]), &mut prover_transcript)
		.expect("prove failed");

	// Verify proof
	let mut verifier_transcript = prover_transcript.into_verifier();
	verifier
		.verify(&public, &mut verifier_transcript)
		.expect("verify failed");
	verifier_transcript.finalize().expect("finalize failed");
}

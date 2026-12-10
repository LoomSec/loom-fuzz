use loom_fuzz_rl::{
    compute_log_prior, hop_distances_to_neg_prior, masked_softmax, ActionTarget, AdamWConfig,
    AdamWOptimizer, DeterministicRng, EpisodeStep, EpisodeTrajectory, GoalSpec, GumbelPuct,
    GumbelPuctConfig, HerConfig, HerReplayBuffer, RelMpnn, SampleSource, UnsatCoreCone,
    UnsatMaskState, DEFAULT_UNREACHABLE_PENALTY, D_DYN_IN, D_STATIC_IN, NUM_EDGE_RELS,
    NUM_NODE_TYPES,
};
use std::collections::HashMap;
use std::time::Instant;

fn build_synthetic_hypergraph(
    num_nodes: usize,
    edges_per_node: usize,
    seed: u64,
) -> (Vec<u8>, Vec<[f32; D_STATIC_IN]>, Vec<(u32, u32, u8)>) {
    let mut rng = DeterministicRng::from_seed(seed);
    let mut node_types = Vec::with_capacity(num_nodes);
    let mut node_features = Vec::with_capacity(num_nodes);
    for i in 0..num_nodes {
        node_types.push((i % NUM_NODE_TYPES) as u8);
        let mut feat = [0.0f32; D_STATIC_IN];
        for f in &mut feat {
            *f = rng.next_sym_f32();
        }
        node_features.push(feat);
    }

    let mut edges = Vec::with_capacity(num_nodes * edges_per_node);
    for src in 0..num_nodes {
        for e in 0..edges_per_node {
            let dst = rng.gen_range_usize(num_nodes);
            let rel = ((src + e) % NUM_EDGE_RELS) as u8;
            edges.push((src as u32, dst as u32, rel));
        }
    }
    (node_types, node_features, edges)
}

#[test]
fn test_mpnn_param_count_and_day0_zero_init() {
    let model = RelMpnn::new(42);
    let count = model.param_count();
    assert!(
        (1_000_000..=2_000_000).contains(&count),
        "param count {count} outside [1.0M, 2.0M]"
    );
    // Specifically verify ~1.4M-1.6M target band (~6 MB checkpoint).
    assert!(
        (1_400_000..=1_650_000).contains(&count),
        "param count {count} outside ~1.4M-1.6M target"
    );

    let (types, feats, edges) = build_synthetic_hypergraph(48, 3, 7);
    let static_emb = model.encode_static(&types, &feats, &edges);

    let dirty = vec![
        (1u32, [0.5f32; D_DYN_IN]),
        (5u32, [-0.25f32; D_DYN_IN]),
        (13u32, [1.0f32; D_DYN_IN]),
    ];
    let actions = vec![
        ActionTarget::Node(0),
        ActionTarget::Node(4),
        ActionTarget::Node(8),
        ActionTarget::Node(12),
        ActionTarget::CommitTx,
    ];

    for goal in [GoalSpec::Econ, GoalSpec::Node(3), GoalSpec::Node(15)] {
        let out = model.forward_dynamic(&static_emb, &dirty, goal, &actions);
        assert_eq!(out.action_logits.len(), actions.len());
        for (i, &ell) in out.action_logits.iter().enumerate() {
            assert_eq!(
                ell, 0.0,
                "Day-0 pointer logit[{i}] must be identically 0.0, got {ell}"
            );
        }
        assert_eq!(out.value_logit, 0.0, "Day-0 value logit must be 0.0");
        assert!(
            (out.value - 0.5).abs() < 1e-7,
            "Day-0 value must be 0.5, got {}",
            out.value
        );
    }

    // Also verify Day-0 prior equals exact `-d` when ell == 0.
    let hops = vec![0u32, 1, 2, 4, u32::MAX];
    let out_econ = model.forward_dynamic(&static_emb, &dirty, GoalSpec::Econ, &actions);
    let log_prior = compute_log_prior(&hops, &out_econ.action_logits, DEFAULT_UNREACHABLE_PENALTY);
    assert_eq!(log_prior, vec![0.0, -1.0, -2.0, -4.0, -DEFAULT_UNREACHABLE_PENALTY]);
}

#[test]
fn test_mpnn_200_node_dynamic_forward_latency() {
    let model = RelMpnn::new(1337);
    let (types, feats, edges) = build_synthetic_hypergraph(200, 3, 99);
    let static_emb = model.encode_static(&types, &feats, &edges);

    // Realistic per-step dirty slot/guard delta (4 dirty nodes -> ~25 1-hop affected nodes, 24 legal actions).
    let dirty: Vec<(u32, [f32; D_DYN_IN])> = (0..4)
        .map(|i| ((i * 41 + 1) as u32, [(i as f32 + 1.0) * 0.1; D_DYN_IN]))
        .collect();
    let mut actions: Vec<ActionTarget> = (0..23).map(|i| ActionTarget::Node((i * 4) as u32)).collect();
    actions.push(ActionTarget::CommitTx);

    // Warmup
    for _ in 0..20 {
        let _ = model.forward_dynamic(&static_emb, &dirty, GoalSpec::Econ, &actions);
    }

    // Measure 5 blocks of 100 iterations and take median block latency to avoid OS preemption spikes.
    let mut block_us = Vec::with_capacity(5);
    let mut acc = 0.0f32;
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..100 {
            let out = model.forward_dynamic(&static_emb, &dirty, GoalSpec::Econ, &actions);
            acc += out.value;
        }
        block_us.push((t0.elapsed().as_secs_f64() * 1e6) / 100.0);
    }
    block_us.sort_by(|a, b| a.total_cmp(b));
    let median_us = block_us[block_us.len() / 2];
    eprintln!(
        "[bench] 200-node RelMpnn forward_dynamic median latency = {median_us:.2} us (blocks={block_us:.1?}, acc={acc:.1}, params={})",
        model.param_count()
    );
    #[cfg(not(debug_assertions))]
    assert!(
        median_us < 250.0,
        "200-node forward_dynamic latency {median_us:.2} us exceeded 250 us gate!"
    );
    #[cfg(debug_assertions)]
    assert!(median_us.is_finite() && acc.is_finite());
}

#[test]
fn test_mpnn_finite_difference_gradient_check_full_static_and_dynamic() {
    let mut model = RelMpnn::new(2026);
    let mut rng = DeterministicRng::from_seed(555);

    // Perturb zero-initialized output heads to well-conditioned O(0.8) scale so gradients flow
    // cleanly into ALL upstream weights without saturating sigmoid/softmax.
    let n_params = model.param_count();
    let tail_start = n_params - 200;
    for p in &mut model.params_mut()[tail_start..] {
        if *p == 0.0 {
            *p = rng.next_sym_f32() * 0.8;
        }
    }

    // Small 8-node hypergraph covering all 4 node types and all 6 edge relations.
    let (types, feats, edges) = build_synthetic_hypergraph(8, 3, 123);
    let dirty = vec![
        (1u32, [0.3, -0.4, 0.8, 0.1, 1.0, 0.0, 0.5, -0.2, 0.7, 0.0, 1.0, 0.2]),
        (5u32, [-0.6, 0.2, 0.1, 0.9, 0.0, 1.0, -0.3, 0.4, 0.0, 1.0, 0.0, -0.5]),
    ];
    let actions = vec![
        ActionTarget::Node(0),
        ActionTarget::Node(1), // dirty action node
        ActionTarget::Node(4),
        ActionTarget::Node(7),
        ActionTarget::CommitTx,
    ];
    let prior_neg_dist = vec![0.0f32, -1.0, -2.0, -3.0, -1.0];
    let target_pi = vec![0.10f32, 0.45, 0.15, 0.20, 0.10];
    let target_z = 1.0f32;

    // Verify fast inference path (`forward_dynamic`) matches training path (`forward_dynamic_with_cache`).
    {
        let se = model.encode_static(&types, &feats, &edges);
        for goal in [GoalSpec::Econ, GoalSpec::Node(5), GoalSpec::Node(3)] {
            let fast_out = model.forward_dynamic(&se, &dirty, goal, &actions);
            let (ref_out, _) = model.forward_dynamic_with_cache(&se, &dirty, goal, &actions);
            assert!(
                (fast_out.value - ref_out.value).abs() < 1e-5,
                "fast vs ref value mismatch: {} vs {}",
                fast_out.value,
                ref_out.value
            );
            for (a, b) in fast_out.action_logits.iter().zip(ref_out.action_logits.iter()) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "fast vs ref logit mismatch: {a} vs {b}"
                );
            }
        }
    }

    // Test both GoalSpec::Econ and GoalSpec::Node(goal_idx) (both affected and unaffected).
    for goal in [GoalSpec::Econ, GoalSpec::Node(5), GoalSpec::Node(3)] {
        let (static_emb, static_cache) = model.encode_static_with_cache(&types, &feats, &edges);
        let mut grads = vec![0.0f32; n_params];
        let _loss = model.loss_and_backward(
            &static_emb,
            Some(&static_cache),
            &dirty,
            goal,
            &actions,
            Some(&prior_neg_dist),
            &target_pi,
            target_z,
            1.0,
            &mut grads,
        );

        // Select the strongest-gradient parameter inside each contiguous slice of the flat
        // parameter vector (64 equal buckets spanning all 3 static MPNN layers, dynamic head,
        // context encoder, goal embeddings, pointer head, and value head) PLUS explicit
        // indices in static input projection, biases, and output heads.
        let mut check_indices = Vec::new();
        let num_buckets = 48usize;
        let bucket_size = n_params / num_buckets;
        for b in 0..num_buckets {
            let start = b * bucket_size;
            let end = if b + 1 == num_buckets { n_params } else { (b + 1) * bucket_size };
            let mut best_idx = start;
            let mut best_abs = -1.0f32;
            for idx in start..end {
                let a = grads[idx].abs();
                if a > best_abs {
                    best_abs = a;
                    best_idx = idx;
                }
            }
            check_indices.push(best_idx);
        }
        // Explicitly cover static input tensors (node_type_emb, static_proj_w/b, in_ln_gamma/beta)
        // and output head weights/biases by picking the max-gradient index in each small tensor.
        let small_ranges = [
            (0usize, 1024usize),                 // node_type_emb
            (1024, 5120),                        // static_proj_w
            (5120, 5376),                        // static_proj_b
            (5376, 5632),                        // in_ln_gamma
            (5632, 5888),                        // in_ln_beta
            (n_params - 65, n_params),           // val_out_w + val_out_b
            (n_params - 65 - 64 - 64 * 64 - 65, n_params - 65 - 64 - 64 * 64), // ptr_out_w + ptr_bias
        ];
        for (start, end) in small_ranges {
            let mut best_idx = start;
            let mut best_abs = -1.0f32;
            for idx in start..end {
                let a = grads[idx].abs();
                if a > best_abs {
                    best_abs = a;
                    best_idx = idx;
                }
            }
            if !check_indices.contains(&best_idx) {
                check_indices.push(best_idx);
            }
        }

        let eps = 3e-3f32;
        let mut checked_nonzero = 0usize;
        let mut max_rel_err = 0.0f32;

        for &idx in &check_indices {
            let orig = model.params()[idx];

            model.params_mut()[idx] = orig + eps;
            let se_p = model.encode_static(&types, &feats, &edges);
            let mut dummy_g = vec![0.0f32; n_params];
            let l_plus = model
                .loss_and_backward(
                    &se_p,
                    None,
                    &dirty,
                    goal,
                    &actions,
                    Some(&prior_neg_dist),
                    &target_pi,
                    target_z,
                    0.0,
                    &mut dummy_g,
                )
                .total_f64;

            model.params_mut()[idx] = orig - eps;
            let se_m = model.encode_static(&types, &feats, &edges);
            let l_minus = model
                .loss_and_backward(
                    &se_m,
                    None,
                    &dirty,
                    goal,
                    &actions,
                    Some(&prior_neg_dist),
                    &target_pi,
                    target_z,
                    0.0,
                    &mut dummy_g,
                )
                .total_f64;

            model.params_mut()[idx] = orig;

            let numerical = ((l_plus - l_minus) / (2.0 * eps as f64)) as f32;
            let analytical = grads[idx];
            if numerical.abs() > 1e-4 || analytical.abs() > 1e-4 {
                checked_nonzero += 1;
            }
            let rel_err = (analytical - numerical).abs() / numerical.abs().max(1e-4);
            if rel_err > max_rel_err {
                max_rel_err = rel_err;
            }
            assert!(
                rel_err < 1e-2,
                "Grad check failed for goal={goal:?} param[{idx}]: analytical={analytical:.6}, numerical={numerical:.6}, rel_err={rel_err:.6}"
            );
        }

        assert!(
            checked_nonzero >= 15,
            "Expected >= 15 non-zero checked params for goal={goal:?}, got {checked_nonzero}"
        );
        eprintln!(
            "[grad-check] goal={goal:?}: checked {} params ({checked_nonzero} non-zero), max_rel_err={max_rel_err:.5}",
            check_indices.len()
        );
    }
}

#[test]
fn test_adamw_training_and_checkpoint_roundtrip() {
    let mut model = RelMpnn::new(77);
    let mut opt = AdamWOptimizer::new(AdamWConfig {
        lr: 2e-3,
        ..AdamWConfig::default()
    });

    let (types, feats, edges) = build_synthetic_hypergraph(24, 3, 88);
    let dirty = vec![(2u32, [0.4f32; D_DYN_IN]), (7u32, [-0.5f32; D_DYN_IN])];
    let actions = vec![
        ActionTarget::Node(0),
        ActionTarget::Node(4),
        ActionTarget::Node(8),
        ActionTarget::CommitTx,
    ];
    let hops = vec![2u32, 1, 3, 2];
    let neg_d = hop_distances_to_neg_prior(&hops, DEFAULT_UNREACHABLE_PENALTY);
    let target_pi = vec![0.05f32, 0.80, 0.05, 0.10];

    let mut grads = vec![0.0f32; model.param_count()];
    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;

    for step in 0..12 {
        grads.fill(0.0);
        let (se, sc) = model.encode_static_with_cache(&types, &feats, &edges);
        let lb = model.loss_and_backward(
            &se,
            Some(&sc),
            &dirty,
            GoalSpec::Econ,
            &actions,
            Some(&neg_d),
            &target_pi,
            1.0,
            1.0,
            &mut grads,
        );
        if step == 0 {
            first_loss = lb.total;
        }
        last_loss = lb.total;
        opt.step(&mut model, &mut grads);
    }

    assert!(
        last_loss < first_loss * 0.5,
        "Expected AdamW loss to decrease substantially: first={first_loss:.4}, last={last_loss:.4}"
    );

    // Binary .loom_mpnn checkpoint save/load roundtrip (bit-exact!).
    let mut tmp_path = std::env::temp_dir();
    tmp_path.push(format!("test_loom_rl_{}.loom_mpnn", std::process::id()));
    model.save_binary(&tmp_path).expect("save checkpoint");
    let reloaded = RelMpnn::load_binary(&tmp_path).expect("load checkpoint");
    let _ = std::fs::remove_file(&tmp_path);

    assert_eq!(model.params(), reloaded.params(), "checkpoint weights not bit-exact");
    let se_orig = model.encode_static(&types, &feats, &edges);
    let se_load = reloaded.encode_static(&types, &feats, &edges);
    let out_orig = model.forward_dynamic(&se_orig, &dirty, GoalSpec::Econ, &actions);
    let out_load = reloaded.forward_dynamic(&se_load, &dirty, GoalSpec::Econ, &actions);
    assert_eq!(out_orig.action_logits, out_load.action_logits);
    assert_eq!(out_orig.value, out_load.value);

    // Corrupted checkpoint must fail closed.
    let mut bad_bytes = model.to_bytes();
    let last = bad_bytes.len() - 1;
    bad_bytes[last] ^= 0xFF;
    assert!(
        RelMpnn::from_bytes(&bad_bytes).is_err(),
        "corrupted checksum must be rejected"
    );
}

#[test]
fn test_gumbel_puct_sequential_halving_and_policy_improvement() {
    // 8 actions: action 5 has highest true value 0.95 despite worse Day-0 hop distance (3 vs 1).
    let hops = vec![1u32, 1, 2, 2, 2, 3, 4, u32::MAX];
    let zero_ell = vec![0.0f32; hops.len()];
    let log_prior = compute_log_prior(&hops, &zero_ell, DEFAULT_UNREACHABLE_PENALTY);
    let true_q = [0.10f32, 0.15, 0.20, 0.25, 0.30, 0.95, 0.05, 0.01];
    let legal_mask = vec![true, true, true, true, true, true, true, false];

    let prior_pi = masked_softmax(&log_prior, &legal_mask);
    let prior_ev: f32 = prior_pi.iter().zip(true_q.iter()).map(|(p, q)| p * q).sum();

    let planner = GumbelPuct::new(GumbelPuctConfig {
        sim_budget: 32,
        max_considered_actions: 8,
        c_visit: 50.0,
        c_scale: 1.0,
        gumbel_scale: 0.5,
    });
    let mut rng = DeterministicRng::from_seed(9001);
    let res = planner.search_root(&log_prior, &legal_mask, 0.2, &mut rng, |a| true_q[a]);

    assert_eq!(res.total_sims, 32);
    assert_eq!(res.best_action, Some(5), "Sequential halving should discover high-Q action 5");
    assert_eq!(res.pi_gumbel[7], 0.0, "Masked action must have 0 probability");
    let pi_sum: f32 = res.pi_gumbel.iter().sum();
    assert!((pi_sum - 1.0).abs() < 1e-5, "pi_gumbel must sum to 1.0, got {pi_sum}");

    let improved_ev: f32 = res.pi_gumbel.iter().zip(true_q.iter()).map(|(p, q)| p * q).sum();
    assert!(
        improved_ev > prior_ev + 0.3,
        "Expected monotonic policy improvement: prior_ev={prior_ev:.4}, improved_ev={improved_ev:.4}"
    );

    // Dead subtree (all actions masked) -> best_action == None.
    let dead = planner.search_root(&log_prior, &vec![false; hops.len()], 0.2, &mut rng, |_| 0.0);
    assert_eq!(dead.best_action, None);
    assert_eq!(dead.total_sims, 0);
}

#[test]
fn test_sound_cross_contract_unsat_sibling_masking_boundary() {
    // 1. UNSOUND case: UNSAT core contains an unsharded external ReturnData leaf (is_100pct_sharded_closed == false).
    let mut unsound_state = UnsatMaskState::new();
    let accepted = unsound_state.record_unsat(UnsatCoreCone {
        read_slots: vec![10, 20],
        is_100pct_sharded_closed: false,
    });
    assert!(
        !accepted,
        "Must STRICTLY refuse hard-masking when is_100pct_sharded_closed == false"
    );
    assert_eq!(unsound_state.active_cone_count(), 0);
    assert!(
        !unsound_state.is_action_masked(&[99]),
        "Disjoint sibling must NOT be masked when core is unsharded/open"
    );
    assert!(
        !unsound_state.is_action_masked(&[]),
        "Zero-write sibling must NOT be masked when core is unsharded/open"
    );

    // 2. SOUND case: 100% closed sharded (ContractId, SlotFamily) leaves.
    let mut sound_state = UnsatMaskState::new();
    let accepted = sound_state.record_unsat(UnsatCoreCone {
        read_slots: vec![20, 10, 20],
        is_100pct_sharded_closed: true,
    });
    assert!(accepted, "Must accept 100% sharded closed UNSAT core");
    assert_eq!(sound_state.active_cone_count(), 1);

    let writes_disjoint: &[u32] = &[30, 40];
    let writes_empty: &[u32] = &[];
    let writes_intersect: &[u32] = &[99, 20];
    assert!(sound_state.is_action_masked(writes_disjoint));
    assert!(sound_state.is_action_masked(writes_empty));
    assert!(!sound_state.is_action_masked(writes_intersect));

    let legal = sound_state.filter_legal_actions(&[writes_disjoint, writes_empty, writes_intersect]);
    assert_eq!(legal, vec![false, false, true]);

    // Transition writing unrelated slots must NOT lift the mask.
    assert_eq!(sound_state.on_transition_writes(&[30, 40, 50]), 0);
    assert!(sound_state.is_action_masked(writes_disjoint));

    // Transition writing >= 1 slot in read_slots (slot 10) MUST lift the mask!
    assert_eq!(sound_state.on_transition_writes(&[77, 10]), 1);
    assert_eq!(sound_state.active_cone_count(), 0);
    assert!(!sound_state.is_action_masked(writes_disjoint));
}

#[test]
fn test_depth_ge2_cross_morphism_causal_cone_her_filtering() {
    let mut buf = HerReplayBuffer::new(HerConfig::default());

    // Depth-1 provable UNSAT table at W_0:
    // - Guard 100: UNSAT at depth 1, read cone = [1, 2]
    // - Guard 101: UNSAT at depth 1, read cone = [50, 60]
    // - Guard 102: UNSAT at depth 1, read cone = [7] (will be flipped trivially at k=0 -> rejected!)
    // - Guard 200: NOT in depth1_unsat_cones (satisfiable at depth 1 -> rejected!)
    let mut depth1_unsat_cones: HashMap<u32, Vec<u32>> = HashMap::new();
    depth1_unsat_cones.insert(100, vec![1, 2]);
    depth1_unsat_cones.insert(101, vec![50, 60]);
    depth1_unsat_cones.insert(102, vec![7]);

    let make_step = |writes: Vec<u32>, flipped: Vec<u32>, taken: usize| EpisodeStep {
        state_delta: vec![(0, [0.1; D_DYN_IN])],
        goal: GoalSpec::Econ,
        legal_actions: vec![ActionTarget::Node(0), ActionTarget::Node(1), ActionTarget::CommitTx],
        prior_hop_distances: vec![1, 2, 3],
        pi_gumbel: vec![0.5, 0.3, 0.2],
        action_taken: taken,
        writes_slots: writes,
        flipped_guards: flipped,
    };

    // Episode 1 (economic failure, 3 steps):
    // - step 0 (k=0): writes [2, 9], flips Guard 102 (depth 1 -> MUST BE REJECTED!)
    // - step 1 (k=1): writes [50], flips Guard 101 (prefix 0..1 wrote [2,9], disjoint from [50,60] -> NON-CAUSAL, MUST BE REJECTED!)
    //                 also flips Guard 200 (not in depth1_unsat_cones -> MUST BE REJECTED!)
    // - step 2 (k=2): writes [99], flips Guard 100 (prefix 0..2 wrote [2,9,50] intersecting [1,2] -> ACCEPTED! Relabels steps 0..=2!)
    //                 also re-flips Guard 102 (already first flipped at k=0 -> MUST NOT BE ACCEPTED!)
    let ep_fail = EpisodeTrajectory {
        bundle_id: 1,
        steps: vec![
            make_step(vec![2, 9], vec![102], 0),
            make_step(vec![50], vec![101, 200], 1),
            make_step(vec![99], vec![100, 102], 2),
        ],
        econ_win: false,
        refuted_dead_subtree: true,
    };

    let stats1 = buf.ingest_episode(&ep_fail, &depth1_unsat_cones);
    assert_eq!(stats1.econ_win_samples, 0);
    assert_eq!(stats1.econ_fail_samples, 3);
    assert_eq!(stats1.rejected_depth1_trivial, 1, "Guard 102 at k=0 must be rejected");
    assert_eq!(stats1.rejected_not_in_unsat_cones, 1, "Guard 200 must be rejected");
    assert_eq!(stats1.rejected_non_causal, 1, "Guard 101 non-causal flip must be rejected");
    assert_eq!(stats1.her_accepted_guards, 1, "Only Guard 100 should be accepted");
    assert_eq!(stats1.her_samples, 3, "Prefix steps 0..=2 relabeled for Guard 100");

    // Verify all samples in buffer are strictly binary z in {0.0, 1.0} and HER samples target Guard 100.
    let her_samples: Vec<_> = buf
        .samples()
        .iter()
        .filter(|s| matches!(s.source, SampleSource::HerDepthGe2 { .. }))
        .collect();
    assert_eq!(her_samples.len(), 3);
    for (idx, s) in her_samples.iter().enumerate() {
        assert_eq!(s.goal, GoalSpec::Node(100));
        assert_eq!(s.target_z, 1.0);
        assert_eq!(
            s.source,
            SampleSource::HerDepthGe2 {
                guard_id: 100,
                flip_depth: 3,
            }
        );
        // Relabeled policy targets action_taken (idx = 0, 1, 2).
        let mut expected_pi = vec![0.0f32; 3];
        expected_pi[idx] = 1.0;
        assert_eq!(s.pi_gumbel, expected_pi);
    }

    // Episode 2 (economic win, 2 steps): emits (Econ, z = 1.0).
    let ep_win = EpisodeTrajectory {
        bundle_id: 1,
        steps: vec![make_step(vec![1], vec![], 0), make_step(vec![], vec![], 2)],
        econ_win: true,
        refuted_dead_subtree: false,
    };
    let stats2 = buf.ingest_episode(&ep_win, &depth1_unsat_cones);
    assert_eq!(stats2.econ_win_samples, 2);
    assert_eq!(stats2.econ_fail_samples, 0);
    assert_eq!(stats2.her_samples, 0);

    // Every sample in replay buffer has strictly binary z in {0.0, 1.0}.
    for s in buf.samples() {
        assert!(s.target_z == 0.0 || s.target_z == 1.0);
    }

    // Balanced mini-batch sampling draws both positives and negatives.
    let mut rng = DeterministicRng::from_seed(42);
    let batch = buf.sample_balanced_batch(8, &mut rng);
    assert_eq!(batch.len(), 8);
    let pos = batch.iter().filter(|s| s.target_z == 1.0).count();
    let neg = batch.iter().filter(|s| s.target_z == 0.0).count();
    assert_eq!(pos, 4);
    assert_eq!(neg, 4);
}

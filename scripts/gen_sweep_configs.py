import os, yaml

base = {
    'model': {
        'id': 'Qwen/Qwen3-1.7B',
        'dtype': 'float16',
        'device_map': 'auto',
        'trust_remote_code': True,
        'enable_thinking': False,
    },
    'runtime': {
        'device': 'cuda',
        'seed': 42,
        'batch_size': 1,
        'max_length': 512,
        'calib_limit': 40,
        'eval_limit': 20,
        'save_logits_to_cpu': True,
        'clear_cuda_cache': True,
    },
    'quant': {
        'preserve_modules': ['norm', 'lm_head'],
        'search_order': ['gate_proj', 'up_proj', 'v_proj', 'o_proj', 'down_proj', 'q_proj', 'k_proj'],
        'min_bits': {
            'embed_tokens': 16, 'lm_head': 16,
            'q_proj': 6, 'k_proj': 8, 'v_proj': 4,
            'o_proj': 4, 'gate_proj': 3, 'up_proj': 3, 'down_proj': 4,
        },
    },
    'certificate': {
        'min_linf_bound_safe_rate': None,
    },
    'paths': {
        'calib_prompts': 'data/calib_prompts_long.jsonl',
        'eval_prompts': 'data/eval_prompts_long.jsonl',
        'outputs': 'outputs/qwen3_1_7b_sweep',
    },
}

configs = {
    'safe_gs64': {
        'quant': {'bits': [4, 6, 8], 'group_size': 64},
        'certificate': {
            'min_direct_decision_cert_rate': 0.990,
            'min_token_agreement': 0.990,
            'min_direct_decision_wilson_lower': 0.985,
            'min_token_agreement_wilson_lower': 0.985,
            'max_ppl_delta': 0.03,
        },
    },
    'balanced_gs64': {
        'quant': {'bits': [3, 4, 6, 8], 'group_size': 64},
        'certificate': {
            'min_direct_decision_cert_rate': 0.990,
            'min_token_agreement': 0.990,
            'min_direct_decision_wilson_lower': 0.975,
            'min_token_agreement_wilson_lower': 0.975,
            'max_ppl_delta': 0.05,
        },
    },
    'aggressive_gs64': {
        'quant': {'bits': [3, 4, 6, 8], 'group_size': 64},
        'certificate': {
            'min_direct_decision_cert_rate': 0.985,
            'min_token_agreement': 0.985,
            'min_direct_decision_wilson_lower': 0.970,
            'min_token_agreement_wilson_lower': 0.970,
            'max_ppl_delta': 0.08,
        },
    },
    'aggressive_gs128': {
        'quant': {'bits': [3, 4, 6, 8], 'group_size': 128},
        'certificate': {
            'min_direct_decision_cert_rate': 0.985,
            'min_token_agreement': 0.985,
            'min_direct_decision_wilson_lower': 0.970,
            'min_token_agreement_wilson_lower': 0.970,
            'max_ppl_delta': 0.08,
        },
    },
    'mlp3_safe_attn': {
        'quant': {
            'bits': [3, 4, 6, 8],
            'group_size': 64,
            'min_bits': {
                'embed_tokens': 16, 'lm_head': 16,
                'q_proj': 6, 'k_proj': 8, 'v_proj': 4,
                'o_proj': 4, 'gate_proj': 3, 'up_proj': 3, 'down_proj': 4,
            },
        },
        'certificate': {
            'min_direct_decision_cert_rate': 0.990,
            'min_token_agreement': 0.990,
            'min_direct_decision_wilson_lower': 0.975,
            'min_token_agreement_wilson_lower': 0.975,
            'max_ppl_delta': 0.05,
        },
    },
    'mlp3_attn6': {
        'quant': {
            'bits': [3, 4, 6, 8],
            'group_size': 64,
            'min_bits': {
                'embed_tokens': 16, 'lm_head': 16,
                'q_proj': 6, 'k_proj': 6, 'v_proj': 4,
                'o_proj': 4, 'gate_proj': 3, 'up_proj': 3, 'down_proj': 4,
            },
        },
        'certificate': {
            'min_direct_decision_cert_rate': 0.985,
            'min_token_agreement': 0.985,
            'min_direct_decision_wilson_lower': 0.970,
            'min_token_agreement_wilson_lower': 0.970,
            'max_ppl_delta': 0.08,
        },
    },
    'no3bit_balanced': {
        'quant': {
            'bits': [4, 6, 8],
            'group_size': 128,
            'min_bits': {
                'embed_tokens': 16, 'lm_head': 16,
                'q_proj': 6, 'k_proj': 8, 'v_proj': 4,
                'o_proj': 4, 'gate_proj': 4, 'up_proj': 4, 'down_proj': 4,
            },
        },
        'certificate': {
            'min_direct_decision_cert_rate': 0.990,
            'min_token_agreement': 0.990,
            'min_direct_decision_wilson_lower': 0.975,
            'min_token_agreement_wilson_lower': 0.975,
            'max_ppl_delta': 0.05,
        },
    },
    'quality_first': {
        'quant': {
            'bits': [4, 6, 8],
            'group_size': 64,
            'min_bits': {
                'embed_tokens': 16, 'lm_head': 16,
                'q_proj': 6, 'k_proj': 8, 'v_proj': 4,
                'o_proj': 4, 'gate_proj': 4, 'up_proj': 4, 'down_proj': 4,
            },
        },
        'certificate': {
            'min_direct_decision_cert_rate': 0.995,
            'min_token_agreement': 0.995,
            'min_direct_decision_wilson_lower': 0.990,
            'min_token_agreement_wilson_lower': 0.990,
            'max_ppl_delta': 0.03,
        },
    },
}

os.makedirs('configs/sweeps', exist_ok=True)
for name, overrides in configs.items():
    cfg = {}
    cfg.update(base)
    for k, v in overrides.items():
        if isinstance(v, dict):
            merged = dict(cfg.get(k, {}))
            merged.update(v)
            cfg[k] = merged
        else:
            cfg[k] = v
    path = f'configs/sweeps/{name}.yaml'
    with open(path, 'w') as f:
        yaml.dump(cfg, f, default_flow_style=False)
    bits = cfg["quant"]["bits"]
    gs = cfg["quant"]["group_size"]
    wl = cfg["certificate"].get("min_direct_decision_wilson_lower", "null")
    print(f"Created {path}: bits={bits}, gs={gs}, wilson_lower={wl}")

"""Resolve grouped architecture settings while accepting legacy checkpoints."""


def resolve_model_config(model):
    """Return the selected architecture in the legacy decoder argument format.

    Grouped values take precedence over legacy flat values. The source config
    is not mutated, so saved args retain the user's grouped configuration.
    """
    resolved = dict(model)
    model_type = str(model.get('model_type', 'gru')).lower()
    if model_type not in ('gru', 'tcn'):
        raise ValueError(f'Invalid model type: {model_type}')
    resolved['model_type'] = model_type
    mappings = {
        'gru': {
            'n_units': 'n_units', 'n_layers': 'n_layers',
            'dropout': 'rnn_dropout', 'trainable': 'rnn_trainable',
            'patch_size': 'patch_size', 'patch_stride': 'patch_stride',
            'frame_embed_dim': 'gru_frame_embed_dim',
        },
        'tcn': {
            'hidden_dim': 'tcn_hidden_dim', 'num_blocks': 'tcn_num_blocks',
            'kernel_size': 'kernel_size', 'dropout': 'tcn_dropout',
            'expansion_factor': 'tcn_expansion_factor',
            'trainable': 'rnn_trainable', 'patch_size': 'tcn_patch_size',
            'patch_stride': 'tcn_patch_stride',
            'frame_embed_dim': 'tcn_frame_embed_dim',
            'norm1_type': 'tcn_norm1_type',
            'use_glu': 'tcn_use_glu',
            'residual_fusion': 'tcn_residual_fusion',
            'use_gilr': 'tcn_use_gilr',
        },
    }
    group = model.get(model_type, {})
    for key, legacy_key in mappings[model_type].items():
        if key in group:
            resolved[legacy_key] = group[key]
    return resolved

def resolve_tcn_norm1(config, state=None):
    """Identify pre-option checkpoints from the parameter names of the first block."""
    if 'tcn_norm1_type' in config:
        return config['tcn_norm1_type']
    if state is not None and any(k.endswith('residual_blocks.0.norm1.norm.weight') for k in state):
        return 'layer'
    return 'batch'

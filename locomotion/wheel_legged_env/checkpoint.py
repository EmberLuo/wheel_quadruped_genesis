"""Genesis 1.7 SceneCheckpoint arrays and Go2W state, safe for weights_only=True."""
import io
import torch


ENV_BUFFERS = ('obs_buf', 'episode_length_buf', 'episode_lengths', 'terrain_buf', 'commands',
               'command_ranges', 'heading', 'travel_budget', 'speed_stats', 'speed_clock', 'stair_level', 'on_stairs', 'tile_type')
IO_BUFFERS = ('history', 'filtered_actions', 'previous_filtered', 'applied_actions', 'nominal')


def capture(env):
    description = io.BytesIO()
    env.scene.export(description)
    scene = env.scene.__getstate__()
    sim = scene.sim
    return {
        'description': description.getvalue(),
        'digest': scene.digest,
        'contacts': env.contact_force.clone(),
        'steps': sim.steps,
        'modified': sim.solvers_is_modified,
        'stale': sim.solvers_is_input_stale,
        'solvers': {name: {k: torch.as_tensor(v) for k, v in solver.arrays.items()}
                    for name, solver in sim.solvers.items()},
        'env': {k: getattr(env, k).clone() for k in ENV_BUFFERS},
        'io': {k: getattr(env.io, k).clone() for k in IO_BUFFERS},
        'sums': {k: v.clone() for k, v in env.episode_sums.items()},
    }


def restore(env, state):
    scene = env.scene.__getstate__()
    sim = scene.sim
    if scene.digest != state['digest'] or sim.steps.shape != state['steps'].shape:
        raise ValueError('Scene or batch changed. Use --warm-start to transfer only policy and optimizer.')
    sim.steps.copy_(state['steps'])
    sim.solvers_is_modified = state['modified']
    sim.solvers_is_input_stale = state['stale']
    for name, solver in sim.solvers.items():
        saved = state['solvers'][name]
        if saved.keys() != solver.arrays.keys():
            raise ValueError(f'Incompatible Genesis solver state for {name}')
        for key, value in solver.arrays.items():
            torch.as_tensor(value).copy_(saved[key])
    env.scene.__setstate__(scene)
    # Genesis does not expose contact forces until the first post-restore step.
    contacts = env.contact_force
    env._read_state()
    if 'contacts' in state:
        env.contact_force = state['contacts'].to(env.device).clone()
    elif env.contact_force is None:
        if env.num_privileged_obs:
            raise ValueError('Missing saved critic contacts. Use --warm-start.')
        env.contact_force = torch.zeros_like(contacts)
    for key in ENV_BUFFERS:
        if key in ('stair_level', 'on_stairs', 'tile_type') and key not in state['env'] and not env.grid:
            continue
        getattr(env, key).copy_(state['env'][key])
    for key in IO_BUFFERS:
        getattr(env.io, key).copy_(state['io'][key])
    env.episode_sums = state['sums']
    # Earlier snapshots only stored unscaled terms. Reconstruct unfinished returns.
    if 'return' not in env.episode_sums and env.episode_sums:
        total = torch.zeros_like(env.rew_buf)
        for key, (_, scale) in env.reward_functions.terms.items():
            total.add_(env.episode_sums[key], alpha=scale)
        env.episode_sums['return'] = total

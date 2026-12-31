"""Genesis 1.7 SceneCheckpoint arrays and Go2W state, safe for weights_only=True."""
import io
import torch


GAIT_BUFFERS = ('last_loaded', 'foot_air_time', 'foot_contact_time', 'foot_air_ema', 'swing_peak_gap', 'swing_start_y')
ENV_BUFFERS = ('obs_buf', 'episode_length_buf', 'episode_lengths', 'commands',
               'command_ranges', 'heading', 'direct_yaw', 'travel_budget', 'speed_stats', 'speed_clock')
OPTIONAL_BUFFERS = GAIT_BUFFERS + ('direct_yaw',)
GRID_BUFFERS = ('tile_type', 'stair_level', 'frontier', 'route_limit', 'braking', 'stop_ticks', 'had_contact',
                'route_variant', 'route_open_loop', 'route_progress_x', 'stall_ticks')
IO_BUFFERS = ('history', 'filtered_actions', 'previous_filtered', 'applied_actions', 'nominal')


def _env_buffers(env):
    # Only PNG terrain resamples the terrain mask on reset. Fixed grid masks are derived.
    lateral = ('lateral_bins', 'lateral_stats') if env.command_manager.has_lateral else ()
    return ENV_BUFFERS + GAIT_BUFFERS + lateral + (GRID_BUFFERS if env.grid else ('terrain_buf',))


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
        'env': {k: getattr(env, k).clone() for k in _env_buffers(env)},
        'io': {k: getattr(env.io, k).clone() for k in IO_BUFFERS},
        'sums': {k: v.clone() for k, v in env.episode_sums.items()},
    }


def restore(env, state):
    scene = env.scene.__getstate__()
    sim = scene.sim
    if scene.digest != state['digest'] or sim.steps.shape != state['steps'].shape:
        raise ValueError('Scene or batch changed. Use --warm-start to transfer only policy and optimizer.')
    # The scene digest checks the geometry, but cannot detect changed assignment weights.
    if env.grid and not torch.equal(env.tile_type, state['env']['tile_type'].to(env.device)):
        raise ValueError('Terrain assignment changed. Use --warm-start to start new episodes.')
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
    for key in _env_buffers(env):
        if key in OPTIONAL_BUFFERS and key not in state['env']:
            if key == 'direct_yaw':
                env.direct_yaw.zero_()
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

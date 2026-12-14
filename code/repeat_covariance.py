"""Compare output-consistency penalties with matched trace and a shared decoder."""
import numpy as np


CONDITIONS = ('ridge', 'isotropic', 'matched', 'shuffled', 'oracle')


def second_moment(differences):
    return differences.T @ differences / len(differences)


def matched_differences(x):
    return np.concatenate([x[:, a] - x[:, b] for a in range(x.shape[1])
                           for b in range(a + 1, x.shape[1])])


def shuffled_differences(x, rng):
    order = rng.permutation(len(x))
    shifted = np.roll(order, -1)
    return np.concatenate([x[order, a] - x[shifted, b] for a in range(x.shape[1])
                           for b in range(a + 1, x.shape[1])])


def fit_covariance_decoders(train, targets, validation, validation_targets, alphas,
                            rng, strength=0.1, noise_covariance=None, clip=None):
    """Use images × repeats × voxels and one target feature vector per image."""
    mean = train.mean(axis=(0, 1), dtype=np.float64)
    scale = train.std(axis=(0, 1), dtype=np.float64).clip(min=1e-6)
    train = (train - mean) / scale
    trial = (validation - mean) / scale
    target_mean = targets.mean(axis=0, dtype=np.float64)
    design = train.reshape(-1, train.shape[-1])
    targets = np.repeat(targets - target_mean, train.shape[1], axis=0)
    normal = second_moment(design)
    rhs = design.T @ targets / len(design)
    eye = np.eye(design.shape[1])
    baseline_fits = {alpha: np.linalg.solve(normal + alpha * eye, rhs) for alpha in alphas}

    def validation_error(weights):
        predicted = trial @ weights + target_mean
        if clip is not None:
            predicted = predicted.clip(*clip)
        return np.square(predicted - validation_targets).mean()

    alpha = min(baseline_fits, key=lambda a: validation_error(baseline_fits[a]))
    penalties = {'isotropic': eye, 'matched': second_moment(matched_differences(train)),
                 'shuffled': second_moment(shuffled_differences(train, rng))}
    if noise_covariance is not None:
        penalties['oracle'] = noise_covariance / np.outer(scale, scale)
    weights = {'ridge': baseline_fits[alpha]}
    for name, moment in penalties.items():
        normalized = moment / (np.trace(moment) / len(moment))
        weights[name] = np.linalg.solve(normal + alpha * eye + strength * normalized, rhs)
    return mean, scale, target_mean, weights, alpha, penalties

import numpy as np
from scipy.signal import periodogram
from scipy.stats import entropy, kurtosis, skew
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.stattools import acf, adfuller


def extract_features(context, fallbacks):
    data = np.asarray(context, dtype=np.float64)
    if data.ndim != 2 or not data.size or not np.isfinite(data).all():
        raise ValueError("Expected a nonempty, finite context with shape (time, channels)")
    acfs, stationary, autoreg, residuals, powers = [], [], [], [], []
    for series in data.T:
        varying = np.ptp(series) > 0
        acfs.append(acf(series, nlags=10, fft=True)[1] if varying else np.nan)
        try:
            if not varying:
                raise ValueError("constant")
            stationary.append(adfuller(series)[1] < 0.05)
        except (ValueError, np.linalg.LinAlgError, ZeroDivisionError):
            stationary.append(0.0)
            fallbacks["adfuller"] += 1
        try:
            if not varying or len(series) < 4:
                raise ValueError("constant or short")
            fit = AutoReg(series, lags=1).fit()
            autoreg.append(fit.params[1])
            residuals.append(np.std(fit.resid))
        except (ValueError, IndexError, np.linalg.LinAlgError, ZeroDivisionError):
            autoreg.append(0.0)
            residuals.append(0.0)
            fallbacks["autoreg"] += 1
        frequencies, power = periodogram(series)
        powers.append(power)
    power = np.asarray(powers)
    rates = np.diff(data, axis=0) / np.where(data[:-1] == 0, np.nan, data[:-1])
    covariance = np.cov(data, rowvar=False) if len(data) > 1 else np.nan
    variation = np.sqrt(np.square(np.diff(power, axis=0)).sum(axis=1))
    features = {
        "mean": np.mean(data, axis=0).mean(),
        "std": np.std(data, axis=0).mean(),
        "min": np.min(data, axis=0).mean(),
        "max": np.max(data, axis=0).mean(),
        "skewness": np.nanmean(skew(data, axis=0)),
        "kurtosis": np.nanmean(kurtosis(data, axis=0)),
        "autocorrelation_mean": np.nanmean(acfs),
        "stationarity": np.mean(stationary),
        "rate_of_change_mean": np.nanmean(rates),
        "rate_of_change_std": np.nanstd(rates),
        "autoreg_coef_mean": np.mean(autoreg),
        "residual_std_mean": np.mean(residuals),
        "frequency_mean": power.mean(),
        "frequency_peak": frequencies[np.argmax(power, axis=1)].mean(),
        "spectral_entropy": np.nanmean(entropy(power, axis=1)),
        "spectral_variation": variation.sum() / len(power),
        "spectral_skewness": np.nanmean(skew(power, axis=1)),
        "spectral_kurtosis": np.nanmean(kurtosis(power, axis=1)),
        "covariance_mean": np.mean(covariance),
        "covariance_max": np.max(covariance),
        "covariance_min": np.min(covariance),
        "covariance_std": np.std(covariance),
    }
    for name, value in features.items():
        if not np.isfinite(value):
            fallbacks[name] += 1
            features[name] = 0.0
    return features

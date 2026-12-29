import numpy as np

class PTPHop:
    """Single PTP hop with propagation delay and timestamping noise."""
    def __init__(self, prop_delay_ns=1e6, jitter_std_ns=50.0, seed=None):
        self.prop_delay_ns = prop_delay_ns
        self.jitter_std_ns = jitter_std_ns
        self.rng = np.random.RandomState(seed)
        
    def transfer(self, true_time_ns) -> float:
        """returns offset estimate (ns)"""
        return true_time_ns + self.rng.randn() * self.jitter_std_ns

class PTPChain:
    """Multi-hop PTP chain: grandmaster -> n relay hops -> slave."""
    def __init__(self, n_hops=3, prop_delay_ns=1e6, jitter_std_ns=50.0, rho=0.9, seed=None):
        self.n_hops = n_hops
        self.prop_delay_ns = prop_delay_ns
        self.jitter_std_ns = jitter_std_ns
        self.rho = rho
        self.rng = np.random.RandomState(seed)
        self.prev_noise = 0.0

    def measure(self, true_bias_ns) -> float:
        """returns composite PTP offset measurement (ns)"""
        w_k = self.rng.randn()
        n_k = self.rho * self.prev_noise + np.sqrt(1 - self.rho**2) * self.jitter_std_ns * w_k
        self.prev_noise = n_k
        return true_bias_ns + n_k

    def measure_series(self, true_bias_series: np.ndarray) -> np.ndarray:
        out = np.zeros_like(true_bias_series, dtype=float)
        for i, val in enumerate(true_bias_series):
            out[i] = self.measure(val)
        return out

class PTPPacketLoss:
    """Simulate packet loss: returns NaN with probability p_loss."""
    def __init__(self, p_loss=0.05, seed=None):
        self.p_loss = p_loss
        self.rng = np.random.RandomState(seed)

    def apply(self, measurement: float) -> float:
        if self.rng.rand() < self.p_loss:
            return np.nan
        return measurement

def simulate_ptp_network(true_bias, n_hops=3, sigma_ptp=500.0, rho=0.9, p_loss=0.05, seed=42):
    """Convenience function to simulate PTP network measurements."""
    chain = PTPChain(n_hops=n_hops, prop_delay_ns=1e6, jitter_std_ns=sigma_ptp, rho=rho, seed=seed)
    loss = PTPPacketLoss(p_loss=p_loss, seed=(seed + 1 if seed is not None else None))
    
    if isinstance(true_bias, (list, np.ndarray)):
        measurements = chain.measure_series(np.array(true_bias))
        return np.array([loss.apply(m) for m in measurements])
    else:
        return loss.apply(chain.measure(true_bias))

if __name__ == '__main__':
    # Smoke test
    bias_series = np.linspace(0, 100, 10)
    measurements = simulate_ptp_network(bias_series, n_hops=3, sigma_ptp=500.0)
    print("Measurements:", measurements)
    print("Smoke test passed.")
